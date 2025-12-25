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
import asyncio
import json
import os
from dotenv import load_dotenv
from typing import Tuple, Dict
import tiktoken

load_dotenv()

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

# Token counter
try:
    encoding = tiktoken.get_encoding("cl100k_base")
except:
    encoding = None


class RewardCalculator:
    """Advanced reward calculation with multiple scoring mechanisms."""
    
    def __init__(self):
        self.encoding = encoding
    
    # ========================
    # 1. SCHEMA VALIDATION
    # ========================
    def check_schema_compliance(self, miner_output: dict) -> Tuple[float, Dict]:
        """
        Validate JSON schema compliance.
        Returns: (score, details)
        """
        required_fields = ["product_name", "price", "category", "features"]
        details = {
            "required_fields_present": False,
            "all_fields_valid": False,
            "missing_fields": [],
            "invalid_fields": []
        }
        
        # Check if all required fields present
        missing = [f for f in required_fields if f not in miner_output]
        if missing:
            details["missing_fields"] = missing
            bt.logging.warning(f"Missing fields: {missing}")
            return 0.0, details
        
        details["required_fields_present"] = True
        score = 0.0
        
        # Validate product_name
        if isinstance(miner_output.get("product_name"), str):
            if len(miner_output["product_name"].strip()) > 0:
                score += 0.25
                bt.logging.info("✓ product_name valid")
            else:
                details["invalid_fields"].append("product_name is empty")
        else:
            details["invalid_fields"].append("product_name is not a string")
        
        # Validate price
        if isinstance(miner_output.get("price"), (int, float)):
            if miner_output["price"] > 0:
                score += 0.25
                bt.logging.info("✓ price valid")
            else:
                details["invalid_fields"].append("price must be positive")
        else:
            details["invalid_fields"].append("price is not a number")
        
        # Validate category
        if isinstance(miner_output.get("category"), str):
            if len(miner_output["category"].strip()) > 0:
                score += 0.25
                bt.logging.info("✓ category valid")
            else:
                details["invalid_fields"].append("category is empty")
        else:
            details["invalid_fields"].append("category is not a string")
        
        # Validate features
        if isinstance(miner_output.get("features"), list):
            if len(miner_output["features"]) > 0:
                if all(isinstance(f, str) and len(f.strip()) > 0 for f in miner_output["features"]):
                    score += 0.25
                    bt.logging.info(f"✓ features valid ({len(miner_output['features'])} items)")
                else:
                    details["invalid_fields"].append("features contain empty or non-string items")
            else:
                details["invalid_fields"].append("features array is empty")
        else:
            details["invalid_fields"].append("features is not a list")
        
        details["all_fields_valid"] = score == 1.0
        return score, details
    
    # ========================
    # 2. TOKEN COUNT ANALYSIS
    # ========================
    def analyze_token_count(self, miner_output: dict) -> Tuple[float, Dict]:
        """
        Reward based on token efficiency.
        Optimal range: 50-150 tokens.
        Returns: (score, details)
        """
        details = {
            "token_count": 0,
            "efficiency_score": 0.0,
            "comment": ""
        }
        
        if self.encoding is None:
            bt.logging.warning("Token encoder not available")
            return 0.5, details
        
        try:
            # Convert output to JSON string
            json_str = json.dumps(miner_output)
            tokens = len(self.encoding.encode(json_str))
            details["token_count"] = tokens
            
            # Scoring logic
            # Ideal range: 50-150 tokens
            if tokens < 30:
                score = 0.3
                details["comment"] = "Too brief - missing detail"
            elif tokens < 50:
                score = 0.6
                details["comment"] = "Below optimal range"
            elif tokens <= 150:
                score = 1.0
                details["comment"] = "Optimal token count"
            elif tokens <= 250:
                score = 0.8
                details["comment"] = "Slightly verbose"
            else:
                score = 0.5
                details["comment"] = "Too verbose/inefficient"
            
            details["efficiency_score"] = score
            bt.logging.info(f"Token count: {tokens} | Score: {score:.2f}")
            return score, details
            
        except Exception as e:
            bt.logging.error(f"Token analysis error: {e}")
            return 0.5, details
    
    # ========================
    # 3. SEMANTIC VALIDATION
    # ========================
    def validate_semantic_quality(self, miner_output: dict) -> Tuple[float, Dict]:
        """
        Validate semantic quality and reasonableness of extracted data.
        Returns: (score, details)
        """
        details = {
            "product_name_quality": 0.0,
            "price_quality": 0.0,
            "category_quality": 0.0,
            "features_quality": 0.0,
            "coherence_score": 0.0,
            "issues": []
        }
        
        score = 0.0
        
        # 1. Product Name Quality
        product_name = miner_output.get("product_name", "")
        if isinstance(product_name, str):
            # Check if name has reasonable length (3-100 chars) and contains keywords
            if 3 <= len(product_name) <= 100:
                # Check for descriptive keywords
                words = product_name.lower().split()
                if len(words) >= 2:  # At least 2 words
                    details["product_name_quality"] = 1.0
                    score += 0.25
                    bt.logging.info("✓ Product name is descriptive")
                else:
                    details["product_name_quality"] = 0.7
                    score += 0.175
                    details["issues"].append("Product name too short")
            else:
                details["product_name_quality"] = 0.4
                details["issues"].append("Product name length out of range")
        
        # 2. Price Quality
        price = miner_output.get("price")
        if isinstance(price, (int, float)):
            # Check if price is in reasonable range (0.01 - 1,000,000)
            if 0.01 <= price <= 1000000:
                details["price_quality"] = 1.0
                score += 0.25
                bt.logging.info(f"✓ Price is reasonable: ${price}")
            else:
                details["price_quality"] = 0.3
                score += 0.075
                details["issues"].append(f"Price out of reasonable range: {price}")
        
        # 3. Category Quality
        category = miner_output.get("category", "")
        if isinstance(category, str):
            # Check if category is a known/reasonable category (1-50 chars)
            if 1 <= len(category) <= 50 and len(category.split()) <= 3:
                details["category_quality"] = 1.0
                score += 0.25
                bt.logging.info(f"✓ Category is valid: {category}")
            else:
                details["category_quality"] = 0.5
                score += 0.125
                details["issues"].append("Category format suspicious")
        
        # 4. Features Quality
        features = miner_output.get("features", [])
        if isinstance(features, list) and len(features) > 0:
            quality_features = 0
            for feature in features:
                if isinstance(feature, str):
                    # Each feature should be 5-150 chars and not be empty
                    if 5 <= len(feature) <= 150:
                        quality_features += 1
                    else:
                        details["issues"].append(f"Feature out of length range: '{feature}'")
            
            feature_quality_ratio = quality_features / len(features)
            details["features_quality"] = feature_quality_ratio
            score += 0.25 * feature_quality_ratio
            bt.logging.info(f"✓ Features quality: {feature_quality_ratio:.2%}")
        
        # 5. Coherence Check
        # Verify that features relate to the product type
        coherence = self._check_coherence(miner_output)
        details["coherence_score"] = coherence
        
        bt.logging.info(f"Semantic validation score: {score:.4f}")
        return score, details
    
    def _check_coherence(self, miner_output: dict) -> float:
        """Check if features are coherent with product category."""
        try:
            product_name = miner_output.get("product_name", "").lower()
            category = miner_output.get("category", "").lower()
            features = [f.lower() for f in miner_output.get("features", [])]
            
            # Simple coherence check: features should relate to product
            combined_context = f"{product_name} {category}"
            
            related_features = 0
            for feature in features:
                # Check if feature keywords appear in context or are generic
                feature_words = feature.split()
                if any(word in combined_context for word in feature_words) or \
                   any(word in ['battery', 'wireless', 'color', 'price', 'quality', 'durable'] 
                       for word in feature_words):
                    related_features += 1
            
            coherence = related_features / max(len(features), 1)
            bt.logging.info(f"Coherence score: {coherence:.2%}")
            return coherence
        except Exception as e:
            bt.logging.error(f"Coherence check error: {e}")
            return 0.5
    
    # ========================
    # 4. COMBINED REWARD SCORE
    # ========================
    def calculate_combined_reward(self, miner_output: dict) -> Tuple[float, Dict]:
        """
        Calculate combined reward from all scoring mechanisms.
        
        Weights:
        - Schema Compliance: 40%
        - Token Efficiency: 20%
        - Semantic Quality: 40%
        
        Returns: (final_score, all_details)
        """
        all_details = {
            "schema": {},
            "tokens": {},
            "semantic": {},
            "breakdown": {},
            "final_score": 0.0
        }
        
        # 1. Schema Compliance (40%)
        schema_score, schema_details = self.check_schema_compliance(miner_output)
        all_details["schema"] = schema_details
        
        # 2. Token Efficiency (20%)
        token_score, token_details = self.analyze_token_count(miner_output)
        all_details["tokens"] = token_details
        
        # 3. Semantic Quality (40%)
        semantic_score, semantic_details = self.validate_semantic_quality(miner_output)
        all_details["semantic"] = semantic_details
        
        # Calculate weighted score
        final_score = (
            schema_score * 0.4 +
            token_score * 0.2 +
            semantic_score * 0.4
        )
        
        all_details["breakdown"] = {
            "schema_score": round(schema_score, 4),
            "token_score": round(token_score, 4),
            "semantic_score": round(semantic_score, 4),
            "weights": {"schema": 0.4, "token": 0.2, "semantic": 0.4}
        }
        all_details["final_score"] = round(final_score, 4)
        
        return final_score, all_details


class Validator(BaseValidatorNeuron):
    def __init__(self, config=None):
        super().__init__(config=config)
        bt.logging.info("Validator initialized.")
        self.reward_calculator = RewardCalculator()
        self.load_state()

    # SEND REQUEST TO MINERS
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

    
    def optimize_prompt_reward(self, miner_output: dict) -> Tuple[float, Dict]:
        """
        Advanced reward calculation using multiple scoring mechanisms.
        Returns: (reward_score, details)
        """
        try:
            bt.logging.info("Calculating advanced reward...")
            if not miner_output:
                bt.logging.warning("Miner output is empty for reward calculation.")
                return 0.0, {"error": "Empty output"}
            
            bt.logging.info(f"Miner output received for reward calculation.")
            
            # THIS WAS THE BUG - Actually call the reward calculator!
            reward_score, details = self.reward_calculator.calculate_combined_reward(miner_output)
            
            return reward_score, details
            
        except Exception as e:
            bt.logging.error(f"Error calculating reward: {e}")
            return 0.0, {"error": str(e)}

  
    async def forward(self):
        try:
            sample_queries = [
                "Extract all dates, amounts, and vendor names from the invoice below.",
                "Smart LED Light Bulb - Price: $24.99, Category: Home, Features: WiFi enabled, voice control, energy efficient, RGB colors"
            ]
            
            test_query = sample_queries[0]  # Using the invoice extraction query as shown in logs
            
            bt.logging.info("=" * 80)
            bt.logging.info("STARTING VALIDATION ROUND")
            bt.logging.info("=" * 80)
            
            responses = await self.optimize_prompt_init(
                system_prompt="""You are an information extraction engine.

Your task is to extract product information from the user input and return only valid JSON that strictly conforms to the provided schema.

Rules:

Output must be valid, parseable JSON and nothing else (no explanations, no markdown).

Populate all fields defined in the schema: product_name, price, category, features.

If a field is not explicitly stated, infer it only when highly confident; otherwise set it to null.

Normalize values where possible (e.g., numeric price, concise feature list).

Do not hallucinate products, prices, or features.

Ensure the output passes JSON schema validation without modification.

Focus on accuracy, consistency, and schema compliance.""",
                json_schema=OPTIMIZE_PROMPT_JSON_SCHEMA,
                sample_user_query=test_query
            )

            rewards = {}
            miner_uids = []

            bt.logging.info(f"\nTotal responses: {len(responses)}")
            bt.logging.info("-" * 80)

            for uid, response in enumerate(responses):
                bt.logging.info(f"\n[Miner {uid}] Processing response...")
                
                if response is None:
                    bt.logging.warning(f"[Miner {uid}] ✗ Response is None")
                    rewards[uid] = 0.0
                    miner_uids.append(uid)
                    continue
                
                # Handle different response formats
                # Case 1: Response is a dict directly (as seen in Miner 6)
                if isinstance(response, dict):
                    miner_output = response
                    bt.logging.info(f"[Miner {uid}] Response is dict directly")
                # Case 2: Response has an 'output' attribute
                elif hasattr(response, 'output'):
                    miner_output = response.output
                    bt.logging.info(f"[Miner {uid}] Response has 'output' attribute")
                # Case 3: Response might be the synapse object, check for output field
                else:
                    bt.logging.warning(f"[Miner {uid}] Unexpected response format")
                    miner_output = None
                
                if miner_output is None:
                    bt.logging.warning(f"[Miner {uid}] ✗ Output is None")
                    rewards[uid] = 0.0
                    miner_uids.append(uid)
                    continue
                
                # Log output
                bt.logging.info(f"[Miner {uid}] ✓ Output received!")
                bt.logging.info(f"[Miner {uid}] Output type: {type(miner_output)}")
                
                # Try to parse if it's a string
                if isinstance(miner_output, str):
                    bt.logging.info(f"[Miner {uid}] Output is string, attempting JSON parse...")
                    try:
                        miner_output = json.loads(miner_output)
                        bt.logging.info(f"[Miner {uid}] ✓ Successfully parsed JSON")
                    except json.JSONDecodeError as e:
                        bt.logging.error(f"[Miner {uid}] ✗ JSON decode error: {e}")
                        rewards[uid] = 0.0
                        miner_uids.append(uid)
                        continue
                
                # Display output
                if isinstance(miner_output, dict):
                    bt.logging.info(f"[Miner {uid}] Output content:")
                    for key, value in miner_output.items():
                        bt.logging.info(f"  - {key}: {value}")
                else:
                    bt.logging.info(f"[Miner {uid}] Output (non-dict): {miner_output}")
                
                # Calculate advanced reward
                reward, details = self.optimize_prompt_reward(miner_output)
                rewards[uid] = reward
                
                miner_uids.append(uid)
                
                # Log reward breakdown
                bt.logging.info(f"\n[Miner {uid}] Reward Breakdown:")
                bt.logging.info(f"  Schema Score: {details.get('breakdown', {}).get('schema_score', 0):.4f}")
                bt.logging.info(f"  Token Score: {details.get('breakdown', {}).get('token_score', 0):.4f}")
                bt.logging.info(f"  Semantic Score: {details.get('breakdown', {}).get('semantic_score', 0):.4f}")
                bt.logging.info(f"  Final Reward: {reward:.4f}") 
                
                if details.get('semantic', {}).get('issues'):
                    bt.logging.info(f"  Issues: {details['semantic']['issues']}")

            self.update_scores(rewards, miner_uids)            
            bt.logging.info("Validation round complete. Sleeping before next round...")
            
            await asyncio.sleep(5)
            return responses

        except Exception as e:
            bt.logging.error(f"Validator forward crashed: {e}", exc_info=True)
            raise

   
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