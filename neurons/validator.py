import time
import torch
from PIL import Image
import bittensor as bt
from transformers import CLIPProcessor, CLIPModel
from template.base.validator import BaseValidatorNeuron
from template.protocol import OptimizePrompt
import numpy as np
import requests
from io import BytesIO
import torch.nn.functional as F
from torchvision import transforms
from lpips import LPIPS
from openai import OpenAI
import asyncio
from google import genai
from google.genai import types
import nest_asyncio
import json
import os
from dotenv import load_dotenv

nest_asyncio.apply()
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY_CONSTANT = "your_openai_api_key_here"

device = "cuda" if torch.cuda.is_available() else "cpu"

# JSON schema
OPTIMIZE_PROMPT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "product_name": {"type": "string"},
        "price": {"type": "number"},
        "category": {"type": "string"},
        "features": {
            "type": "array",
            "items": {"type": "string"}
        }
    },
    "required": ["product_name", "price", "category", "features"]
}

# Init LPIPS
lpips_model = LPIPS(net='vgg').to(device)
lpips_model.eval()

# Init CLIP
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

client = OpenAI(api_key=OPENAI_API_KEY_CONSTANT)


class Validator(BaseValidatorNeuron):
    def __init__(self, config=None):
        super().__init__(config=config)
        bt.logging.info("Validator initialized.")
        self.load_state()

    # =============================
    # SEND REQUEST TO MINERS
    # =============================
    async def optimize_prompt_init(self, system_prompt: str, json_schema: dict, sample_user_query: str):
        try:
            synapse = OptimizePrompt(
                system_prompt=system_prompt,
                json_schema=json_schema,
                sample_user_query=sample_user_query,
                output=None
            )
            
            bt.logging.info("Sending synapse to miners...")
            bt.logging.info(f"  - System prompt: {system_prompt[:100]}...")
            bt.logging.info(f"  - Sample query: {sample_user_query[:100]}...")

            responses = await self.dendrite.forward(
                axons=self.metagraph.axons,
                synapse=synapse,
                timeout=180,
            )
            
            bt.logging.info(f"Received {len(responses)} responses from miners")
            
            return responses
        except Exception as e:
            bt.logging.error(f"Init error: {e}", exc_info=True)
            raise

    # =============================
    # GEMINI CALL (FIXED)
    # =============================
    async def generate_output_optimize_prompt(self, prompt: str) -> dict:
        """Always return a dictionary."""
        api_key = GEMINI_API_KEY
        if not api_key:
            bt.logging.error("Missing GEMINI_API_KEY")
            return {}

        gemini_client = genai.Client(api_key=api_key)

        prompt_str = (
            "Extract structured product data.\n\n"
            f"User Query:\n{prompt}\n\n"
            "Return only valid JSON according to schema."
        )

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=OPTIMIZE_PROMPT_JSON_SCHEMA
        )

        try:
            response = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt_str],
                config=config
            )

            try:
                return json.loads(response.text)
            except Exception:
                bt.logging.error("Gemini returned non-JSON.")
                return {}

        except Exception as e:
            bt.logging.error(f"Gemini API failed: {e}")
            return {}

    
    def optimize_prompt_reward(self, miner_output: dict) -> float:
        """Reward based on correct schema."""
        # if not isinstance(miner_output, dict):
        #     bt.logging.warning(f"Invalid output type: {type(miner_output)}")
        #     return 0.0
        bt.logging.info(f"Validating output: {miner_output}")
        required = ["product_name", "price", "category", "features"]
        
        
        if not all(k in miner_output for k in required):
            missing = [k for k in required if k not in miner_output]
            bt.logging.warning(f"Missing required fields: {missing}")
            return 0.0
        
        
        try:
            score = 0.0
            
            # Each field worth 0.25 points
            if isinstance(miner_output["product_name"], str) and len(miner_output["product_name"]) > 0:
                score += 0.25
            
            if isinstance(miner_output["price"], (int, float)) and miner_output["price"] > 0:
                score += 0.25
            
            if isinstance(miner_output["category"], str) and len(miner_output["category"]) > 0:
                score += 0.25
            
            if isinstance(miner_output["features"], list) and len(miner_output["features"]) > 0:
                # Check that features are strings
                if all(isinstance(f, str) for f in miner_output["features"]):
                    score += 0.25
            
            return score
            
        except Exception as e:
            bt.logging.error(f"Error validating output: {e}")
            return 0.0

  
    async def forward(self):
        try:
            # Sample queries to test miners
            sample_queries = [
                "Wireless Bluetooth Headphones - Price: $89.99, Category: Electronics, Features: Noise cancellation, 30-hour battery, wireless charging",
                "Smart LED Light Bulb - Price: $24.99, Category: Home, Features: WiFi enabled, voice control, energy efficient, RGB colors"
            ]
            
            # Pick one query for this round
            test_query = sample_queries[0]
            
            bt.logging.info("=" * 80)
            bt.logging.info("STARTING VALIDATION ROUND")
            bt.logging.info("=" * 80)
            
            responses = await self.optimize_prompt_init(
                system_prompt="""Extract product information and return as JSON with fields: product_name, price, category, features.""",
                json_schema=OPTIMIZE_PROMPT_JSON_SCHEMA,
                sample_user_query=test_query
            )

            rewards = {}
            miner_uids = []

            bt.logging.info(f"\nProcessing {len(responses)} miner responses...")
            bt.logging.info("-" * 80)

            for uid, response in enumerate(responses):
                bt.logging.info(f"\n[Miner {uid}] Processing response...")
                
                # Debug response type
                bt.logging.debug(f"[Miner {uid}] Response type: {type(response)}")
                
                # Check if response is None
                if response is None:
                    bt.logging.warning(f"[Miner {uid}] ✗ Response is None")
                    rewards[uid] = 0.0
                    miner_uids.append(uid)
                    continue
                
                # Handle both synapse objects and dictionaries
                miner_output = None
                
                # Case 1: Response is a synapse object with .output attribute
                if hasattr(response, 'output'):
                    miner_output = response.output
                    bt.logging.info(f"[Miner {uid}] Response is synapse object")
                
                # Case 2: Response is a dictionary (serialized synapse)
                elif isinstance(response, dict):
                    bt.logging.info(f"[Miner {uid}] Response is dictionary")
                    # Check if it has 'output' key
                    if 'output' in response:
                        miner_output = response['output']
                    else:
                        bt.logging.warning(f"[Miner {uid}] Dict has no 'output' key. Keys: {list(response.keys())}")
                        rewards[uid] = 0.0
                        miner_uids.append(uid)
                        continue
                
                # Case 3: Unknown type
                else:
                    bt.logging.warning(f"[Miner {uid}] ✗ Unknown response type: {type(response)}")
                    bt.logging.warning(f"[Miner {uid}] Response attributes: {dir(response)}")
                    rewards[uid] = 0.0
                    miner_uids.append(uid)
                    continue
                
                # Check if output is None
                if miner_output is None:
                    bt.logging.warning(f"[Miner {uid}] ✗ Output is None")
                    rewards[uid] = 0.0
                    miner_uids.append(uid)
                    continue
                
                # Log output details
                bt.logging.info(f"[Miner {uid}] Output type: {type(miner_output)}")
                bt.logging.info(f"[Miner {uid}] Output content: {miner_output}")

                # Calculate reward based on the output
                reward = self.optimize_prompt_reward(miner_output)
                rewards[uid] = reward
                miner_uids.append(uid)
                
                if reward > 0:
                    bt.logging.info(f"[Miner {uid}] ✓ Reward: {reward:.4f}")
                else:
                    bt.logging.warning(f"[Miner {uid}] ✗ Reward: {reward:.4f}")

            bt.logging.info("-" * 80)
            bt.logging.info(f"\nRewards summary:")
            for uid in miner_uids:
                bt.logging.info(f"  Miner {uid}: {rewards[uid]:.4f}")

            # Update scores
            if miner_uids:
                self.update_scores(rewards, miner_uids)
                bt.logging.info(f"\n✓ Updated scores for {len(miner_uids)} miners")
            else:
                bt.logging.warning("\n✗ No valid miner responses to score")
            
            bt.logging.info("=" * 80)
            bt.logging.info("VALIDATION ROUND COMPLETE")
            bt.logging.info("=" * 80)
            
            await asyncio.sleep(5)
            return responses

        except Exception as e:
            bt.logging.error(f"Validator forward crashed: {e}", exc_info=True)
            raise


    def get_rewards(self, reference_path: str, candidate_path: str) -> float:
        try:
            def load_image(path):
                if path.startswith("http"):
                    response = requests.get(path, timeout=10)
                    response.raise_for_status()
                    return Image.open(BytesIO(response.content)).convert("RGB")
                return Image.open(path).convert("RGB")

            ref_img = load_image(reference_path)
            cand_img = load_image(candidate_path)

            inputs = clip_processor(images=[ref_img, cand_img], return_tensors="pt").to(device)
            with torch.no_grad():
                feats = clip_model.get_image_features(**inputs)
                feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
                cosine_sim = torch.matmul(feats[0], feats[1]).item()
                clip_score = (cosine_sim + 1) / 2

            preprocess = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
            ])

            ref_t = preprocess(ref_img).unsqueeze(0).to(device)
            cand_t = preprocess(cand_img).unsqueeze(0).to(device)

            with torch.no_grad():
                perceptual_diff = lpips_model(ref_t, cand_t).item()
            perceptual_score = max(0.0, 1 - perceptual_diff)

            combined = 0.7 * clip_score + 0.3 * perceptual_score
            return float(np.clip(combined ** 3, 0.0001, 1.0))

        except Exception as e:
            bt.logging.error(f"Reward calc failed: {e}")
            return 0.0

    # =============================
    # SCORE UPDATE
    # =============================
    def update_scores(self, rewards: dict, miner_uids: list):
        for uid in miner_uids:
            if uid in rewards:
                self.scores[uid] = rewards[uid]
        self.set_weights()


if __name__ == "__main__":
    with Validator() as validator:
        bt.logging.info("Validator running...")
        while True:
            time.sleep(5)