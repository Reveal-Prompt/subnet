# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# TODO(developer): Set your name
# Copyright © 2023 <your name>

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
import numpy as np
from typing import List
import bittensor as bt


def reward(query: int, response: int) -> float:
    """
    Reward the miner response to the dummy request. This method returns a reward
    value for the miner, which is used to update the miner's score.

    Returns:
    - float: The reward value for the miner.
    """
    bt.logging.info(
        f"In rewards, query val: {query}, response val: {response}, rewards val: {1.0 if response == query * 2 else 0}"
    )
    return 1.0 if response == query * 2 else 0

    # ------------------------- #
    # Reward Function using CLIP Similarity
    # ------------------------- #
def get_rewards(self, reference_path: str, candidate_path: str) -> float:
    """
    Calculates CLIP cosine similarity between reference image and candidate image.
    Returns reward in [0, 1].
    """
    try:
        ref_img = Image.open(reference_path).convert("RGB")
        cand_img = Image.open(candidate_path).convert("RGB")

        inputs = clip_processor(images=[ref_img, cand_img], return_tensors="pt").to(device)

        with torch.no_grad():
            feats = clip_model.get_image_features(**inputs)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            cosine_sim = torch.matmul(feats[0], feats[1]).item()

        reward = (cosine_sim + 1) / 2  # normalize to [0,1]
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
        self.scores[uid] = 0.9 * self.scores.get(uid, 0.0) + 0.1 * score  # exponential moving avg
        bt.logging.info(f"Updated miner {uid} score -> {self.scores[uid]:.4f}")

    # Push weights to subtensor at the end of an epoch
    self.set_weights()

