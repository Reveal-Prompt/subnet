import numpy as np
from typing import List
import bittensor as bt
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

# Assume these are initialized globally once
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def reward(query: int, response: int) -> float:
    """
    Simple reward: returns 1 if response == query * 2 else 0
    """
    result = 1.0 if response == query * 2 else 0.0
    bt.logging.info(f"Evaluating reward: query={query}, response={response}, reward={result}")
    return result


def get_rewards(self, reference_path: str, candidate_path: str) -> float:
    """
    Compute CLIP-based image similarity reward between reference and candidate images.
    """
    bt.logging.info(f"Starting reward computation for reference: {reference_path}, candidate: {candidate_path}")
    try:
        ref_img = Image.open(reference_path).convert("RGB")
        cand_img = Image.open(candidate_path).convert("RGB")
        bt.logging.debug("Images successfully loaded and converted to RGB.")

        inputs = clip_processor(images=[ref_img, cand_img], return_tensors="pt").to(device)
        bt.logging.debug("Images preprocessed for CLIP model.")

        with torch.no_grad():
            feats = clip_model.get_image_features(**inputs)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            cosine_sim = torch.matmul(feats[0], feats[1]).item()

        reward = (cosine_sim + 1) / 2  # normalize to [0,1]
        bt.logging.info(f"Computed cosine similarity: {cosine_sim:.4f}, normalized reward: {reward:.4f}")
        return reward

    except FileNotFoundError as fnf:
        bt.logging.error(f"File not found during reward computation: {fnf}")
        return 0.0
    except Exception as e:
        bt.logging.error(f"Unexpected error in reward computation: {e}", exc_info=True)
        return 0.0


def update_scores(self, rewards: dict, miner_uids: list):
    """
    Update miner scores with exponential moving average based on new rewards.
    """
    bt.logging.info("Starting score update for miners.")
    try:
        for uid, score in zip(miner_uids, rewards.values()):
            old_score = self.scores.get(uid, 0.0)
            new_score = 0.9 * old_score + 0.1 * score
            self.scores[uid] = new_score
            bt.logging.debug(f"Miner {uid}: old_score={old_score:.4f}, new_score={new_score:.4f}")

        self.set_weights()
        bt.logging.info("All miner scores updated successfully.")

    except Exception as e:
        bt.logging.error(f"Error while updating miner scores: {e}", exc_info=True)
