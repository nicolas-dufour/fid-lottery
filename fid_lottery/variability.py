"""Per-noise variability of the 25 released networks over a pool of 10 million noises.

Noise k of the pool is the k-th (4, 32, 32) draw of ``torch.randn`` on the CPU from a
generator seeded with NOISE_SEED, paired with class label k of the released label file
(10,000 noises per class, shuffled). Its variability is how much the 25 networks disagree
when they all start from it:

    variability_k = sum over the 2048 Inception-v3 pool dims of the unbiased variance,
                    across the 25 networks, of the features of their image for noise k.

This equals half the mean squared distance between the features of two different networks.

The images were sampled (50 Euler steps, no guidance) in batches of POOL_BATCH consecutive
noises starting at multiples of POOL_BATCH. bfloat16 results depend slightly on the batch a
noise is sampled in, so the released values are reproduced exactly only with those batches.
"""

from __future__ import annotations

import numpy as np
import torch

from .pipeline import REPO_ID, fetch

NOISE_SEED = 12345
NUM_NOISES = 10_000_000
POOL_BATCH = 200
LATENT_SHAPE = (4, 32, 32)


def load_variability(
    model: str = "sit_b_2", step: int = 400_000, repo_id: str = REPO_ID
) -> tuple[np.ndarray, np.ndarray]:
    """(variability, labels) of the noise pool, two arrays of length NUM_NOISES."""
    data = np.load(fetch(repo_id, f"variability/{model}_step_{step}.npz"))
    return data["variability"], data["label"].astype(np.int64)


def pool_noise(indices, chunk: int = 100_000) -> torch.Tensor:
    """(len(indices), 4, 32, 32) noises of the pool, in the order of ``indices``.

    The generator cannot skip ahead, so this draws the stream up to max(indices):
    about 5 minutes on one CPU core for the end of the pool.
    """
    indices = torch.as_tensor(indices, dtype=torch.long).flatten()
    if len(indices) and (indices.min() < 0 or indices.max() >= NUM_NOISES):
        raise IndexError(f"noise indices must lie in [0, {NUM_NOISES})")
    out = torch.empty(len(indices), *LATENT_SHAPE)
    sorted_idx, order = torch.sort(indices)
    generator = torch.Generator().manual_seed(NOISE_SEED)
    start, pos = 0, 0
    while pos < len(sorted_idx):
        block = torch.randn(chunk, *LATENT_SHAPE, generator=generator)
        end = int(torch.searchsorted(sorted_idx, start + chunk))
        out[order[pos:end]] = block[sorted_idx[pos:end] - start]
        start, pos = start + chunk, end
    return out
