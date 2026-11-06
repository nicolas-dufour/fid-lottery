"""Recompute the per-noise variability of the 25 released networks and compare it with the
released values (variability/sit_b_2_step_400000.npz on the Hub).

    python compute_variability.py --first 0 --count 200
    torchrun --nproc_per_node=8 compute_variability.py --indices 6434579 6337701

Every network samples every chosen noise of the pool (50 Euler steps, no guidance), and the
variability of a noise is the summed unbiased variance, across the 25 networks, of the
Inception-v3 pool features of their images. Each noise is sampled within its batch of the
pool (the POOL_BATCH consecutive noises around it), as when the released values were
computed, so the results reproduce them. Each GPU runs its share of the 25 networks.
"""

import argparse
import json
import os

import torch
import torch.distributed as dist
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

from fid_lottery import (
    POOL_BATCH,
    REPO_ID,
    TRAINING_SEEDS,
    decode,
    load_sit,
    load_variability,
    load_vae,
    pool_noise,
    sample_latents,
)


@torch.no_grad()
def inception_features(net, vae, inception, noise, labels, batch_size=POOL_BATCH, num_steps=50):
    """(N, 2048) Inception pool features of the images ``net`` generates from ``noise``."""
    feats = []
    for x, y in zip(noise.split(batch_size), labels.split(batch_size)):
        latents = sample_latents(net, y, noise=x, num_steps=num_steps)
        feats.append(inception(decode(vae, latents))[0].reshape(len(y), -1))
    return torch.cat(feats)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--indices", type=int, nargs="+", help="noise indices in the pool")
    which.add_argument("--first", type=int, help="first index of a range of noises")
    ap.add_argument("--count", type=int, default=POOL_BATCH, help="length of the range (with --first)")
    ap.add_argument("--repo-id", default=REPO_ID, help="Hub repo id or local copy of it")
    ap.add_argument("--out", default=None, help="optional JSON file for the per-noise results")
    args = ap.parse_args()

    # TF32 matmuls (used in the VAE decoder), as when the released values were computed.
    torch.set_float32_matmul_precision("high")
    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1

    indices = args.indices if args.indices is not None else list(range(args.first, args.first + args.count))
    released, pool_labels = load_variability(repo_id=args.repo_id)
    # Sample the whole pool batch of every requested noise.
    sampled = [b * POOL_BATCH + j for b in sorted({k // POOL_BATCH for k in indices}) for j in range(POOL_BATCH)]
    noise = pool_noise(sampled)
    labels = torch.from_numpy(pool_labels[sampled]).to(device)

    vae = load_vae(device)
    inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).eval().to(device)
    s1 = torch.zeros(len(sampled), 2048, dtype=torch.float64, device=device)
    s2 = torch.zeros_like(s1)
    for seed in TRAINING_SEEDS[rank::world]:
        net = load_sit(seed, repo_id=args.repo_id, device=device)
        f = inception_features(net, vae, inception, noise, labels).double()
        s1 += f
        s2 += f * f
        if rank == 0:
            print(f"network {seed} done", flush=True)
    if distributed:
        dist.all_reduce(s1)
        dist.all_reduce(s2)

    if rank == 0:
        n = len(TRAINING_SEEDS)
        variability = ((s2 - s1 * s1 / n) / (n - 1)).sum(1).cpu()
        position = {k: i for i, k in enumerate(sampled)}
        rows = [
            {"index": k, "label": int(pool_labels[k]),
             "variability": float(variability[position[k]]), "released": float(released[k])}
            for k in indices
        ]
        print(f"{'index':>8} {'label':>5} {'variability':>12} {'released':>12}")
        for r in rows[:20]:
            print(f"{r['index']:>8} {r['label']:>5} {r['variability']:>12.5f} {r['released']:>12.5f}")
        if len(rows) > 20:
            print(f"... {len(rows) - 20} more")
        rel = max(abs(r["variability"] - r["released"]) / r["released"] for r in rows)
        print(f"max relative difference to the released values: {rel:.2e}")
        if args.out:
            with open(args.out, "w") as f:
                json.dump({**vars(args), "max_rel_diff": rel, "noises": rows}, f, indent=1)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
