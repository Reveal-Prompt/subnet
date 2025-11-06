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
        image_url = "https://img.freepik.com/premium-psd/digital-marketing-agency-corporate-social-media-posts-banner-instagram-post-template_612040-1873.jpg"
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
        bt.logging.info(f"Reference image URL: {ref_image_url}")

        # Send the prompt to miners
        responses = await self.dendrite.forward(
            axons=self.metagraph.axons,
            synapse=ReversePrompt(path_to_image=ref_image_url),
            timeout=10,
        )

        bt.logging.info(f"Received {len(responses)} responses from miners")

        # Compute rewards for each miner
        rewards = {}
        miner_uids = []
        for uid, resp in enumerate(responses):
            if not resp or not getattr(resp, "image_url", None):
                rewards[uid] = 0.0
                continue

            reward = self.get_reward(ref_image_url, resp.image_url)
            rewards[uid] = reward
            miner_uids.append(uid)

        bt.logging.info(f"Computed rewards: {rewards}")



        if isinstance(rewards, dict):
            rewards = np.array(list(rewards.values()), dtype=float)
        else:
            rewards = np.array(rewards, dtype=float)

        # Update miner scores
        self.update_scores(rewards, miner_uids)

        # Wait briefly before next round
        time.sleep(5)
        return responses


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
