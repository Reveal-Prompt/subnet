# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# Copyright © 2025 Prashant

import time
import torch
from PIL import Image
import bittensor as bt
from transformers import CLIPProcessor, CLIPModel
from template.base.validator import BaseValidatorNeuron
from template.protocol import ReversePrompt
import numpy as np
import requests
from io import BytesIO
import torch.nn.functional as F
from torchvision import transforms
from lpips import LPIPS  # perceptual similarity
device = "cuda" if torch.cuda.is_available() else "cpu"

# initialize LPIPS model once
lpips_model = LPIPS(net='vgg').to(device)
lpips_model.eval()

# ---------- Setup CLIP Model once ----------
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda" if torch.cuda.is_available() else "cpu")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
device = "cuda" if torch.cuda.is_available() else "cpu"


class Validator(BaseValidatorNeuron):
    def __init__(self, config=None):
        super().__init__(config=config)
        bt.logging.info("Validator Initialized")
        self.load_state()

    # ------------------------- #
    # Generate image using OpenAI
    # ------------------------- #
    def generateimage(self, prompt: str) -> str:
        """
        Generates a base image (reference) for evaluation.
        Replace this with your preferred model or generator logic.
        """
        # For testing: using a static image URL
        # Later: replace with DALL-E, Gemini, or custom subnet generation

        # similar smiley 
        image_url = "https://images.pexels.com/photos/1498332/pexels-photo-1498332.jpeg?cs=srgb&dl=pexels-reafonbgates-1498332.jpg&fm=jpg"

        # image_url = "https://as1.ftcdn.net/v2/jpg/02/95/26/46/500_F_295264675_clwKZxogAhxLS9sD163Tgkz1WMHsq1RJ.jpg"
        # image_url = "https://img.freepik.com/premium-psd/digital-marketing-agency-corporate-social-media-posts-banner-instagram-post-template_612040-1873.jpg"
        bt.logging.info(f"Generated base image for prompt: {prompt}")
        return image_url


    # ------------------------- #
    # Forward Pass
    # ------------------------- #
    async def forward(self):
        """
        1. Generate a reference image
        2. Send ReversePrompt to miners
        3. Compute CLIP reward per miner response
        4. Update scores
        """
        prompt = "Create a picture of a nano banana dish in a fancy restaurant with a Gemini theme"
        ref_image_url = self.generateimage(prompt)
        # bt.logging.info(f"Reference image URL: {ref_image_url}")

        breakpoint()
        # Send the prompt to miners
        responses = await self.dendrite.forward(
            axons=self.metagraph.axons,
            synapse=ReversePrompt(path_to_image=ref_image_url),
            timeout=10,
        )
        # similar smiley
        response_url = "https://i.etsystatic.com/34157985/r/il/73be71/5424486437/il_570xN.5424486437_83zw.jpg"
        # response_url = "https://as1.ftcdn.net/v2/jpg/02/95/26/46/500_F_295264675_clwKZxogAhxLS9sD163Tgkz1WMHsq1RJ.jpg"

        # response_url = "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRVIAuClGIVG7Eira7nHUU-t7IdYajgPzajXUiAh6UeXiBApBxPZlW8Z6gniQpS8RoHEjk&usqp=CAU"
        # response_url = "https://i.guim.co.uk/img/media/6bb1314dbe7b5b178616018f3096c0477790956f/0_982_5000_3000/master/5000.jpg?width=465&dpr=1&s=none&crop=none"
        # response_url = "https://amateurphotographer.com/wp-content/uploads/sites/7/2023/05/GettyImages-smartphone-portrait-1390308537.jpg?w=900"

        # bt.logging.info(f"Received {responses} responses from miners")

        # Compute rewards for each miner
        rewards = {}
        miner_uids = []
        for uid, resp in enumerate(responses):
            if resp==None:
                rewards[uid] = 0.0
                continue

            breakpoint()
            # reward = self.get_rewards(ref_image_url, resp.image_url)
            reward = self.get_rewards(ref_image_url, response_url)
            bt.logging.info(f"UID {uid} response image URL: {ref_image_url}, reward: {reward}")
            rewards[uid] = reward
            miner_uids.append(uid)
        

        bt.logging.info(f"Computed rewards: {rewards}")

        breakpoint()

        # Build both a numeric array (for checks) and a dict (for update_scores)
        if isinstance(rewards, dict):
            # Ensure ordering and missing keys handled using miner_uids
            rewards_list = [float(rewards.get(uid, 0.0)) for uid in miner_uids]
            rewards_array = np.array(rewards_list, dtype=float)
            rewards_for_update = dict(zip(miner_uids, rewards_list))
        else:
            # rewards is a list/iterable/np-array-like
            rewards_array = np.array(rewards, dtype=float)

            if miner_uids is not None and len(miner_uids) == rewards_array.shape[0]:
                rewards_for_update = dict(zip(miner_uids, rewards_array.tolist()))
            else:
                # Fall back: index keys (0..n-1)
                rewards_for_update = {i: float(v) for i, v in enumerate(rewards_array.tolist())}

        # NaN handling on the numeric array
        if np.isnan(rewards_array).any():
            self.logger.warning("NaN values detected in rewards.")
            rewards_array = np.nan_to_num(rewards_array, nan=0.0)
            # update the dict accordingly
            # if miner_uids alignment exists, update values; otherwise update by index
            if miner_uids is not None and len(miner_uids) == rewards_array.shape[0]:
                rewards_for_update = dict(zip(miner_uids, rewards_array.tolist()))
            else:
                rewards_for_update = {i: float(v) for i, v in enumerate(rewards_array.tolist())}

        # Finally call update_scores with the dict that has UID -> float
        self.update_scores(rewards_for_update, miner_uids)
        # Wait briefly before next round
        time.sleep(5)
        return responses

    def get_rewards(self, reference_path: str, candidate_path: str) -> float:
        """
        Calculates CLIP cosine similarity between reference image and candidate image.
        Works with both local file paths and web image URLs.
        Returns reward in [0, 1].
        """
        try:
            def load_image(path):
                if path.startswith("http://") or path.startswith("https://"):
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

                # Normalize cosine similarity to [0,1]
                clip_score = (cosine_sim + 1) / 2

                # 2. LPIPS (perceptual distance) — lower = more visually similar
                preprocess = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor()
                ])
                ref_t = preprocess(ref_img).unsqueeze(0).to(device)
                cand_t = preprocess(cand_img).unsqueeze(0).to(device)

                with torch.no_grad():
                    perceptual_diff = lpips_model(ref_t, cand_t).item()

                # Convert LPIPS (0=identical, >0.5=visually different) to a similarity score
                perceptual_score = max(0.0, 1 - perceptual_diff)
                print(f"Perceptual score: {perceptual_score}")
                # 3. Combined weighted reward
                # CLIP for semantic relevance, LPIPS for visual consistency
                combined = 0.7 * clip_score + 0.3 * perceptual_score
                print(f"Combined score: {combined}")
                # 4. Sharpen the curve — reduce high reward for low-quality matches
                # Exponentially emphasize high similarity only
                reward = combined ** 3  
                print(f"Final reward before clipping: {reward}")
                # Clip reward safely between 0 and 1
                reward = float(np.clip(reward, 0.0001, 1.0))

                return reward

        except Exception as e:
            bt.logging.error(f"Reward computation failed: {e}")
            return 0.0
    # ------------------------- #
    # Update Miner Scores
    # ------------------------- #
    def update_scores(self, rewards: dict, miner_uids: list):
        """
        Update the scores of miners using computed rewards.
        """
        for uid, score in zip(miner_uids, rewards.values()):
            self.scores[uid] = score  # exponential moving avg
            bt.logging.info(f"Updated miner {uid} score -> {self.scores[uid]:.4f}")

        # Push weights to subtensor at the end of an epoch
        self.set_weights()



# ------------------------- #
# Main Loop
# ------------------------- #
if __name__ == "__main__":
    with Validator() as validator:
        while True:
            bt.logging.info(f"Validator running... {time.time()}")
            try:
                validator.run()
            except Exception as e:
                bt.logging.error(f"Validator error: {e}")
            time.sleep(5)
