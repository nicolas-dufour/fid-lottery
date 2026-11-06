"""FID-50K of a released SiT network, following the paper's protocol.

50 images per ImageNet class, 50 Euler steps, EMA weights, no guidance, Inception-v3
(torch-fidelity "inception-v3-compat") pool features, against the ImageNet train-set
reference statistics shipped with the checkpoints.

    python evaluate_fid.py --seed 3279
    torchrun --nproc_per_node=8 evaluate_fid.py --seed 3279 --sampling-seed 1

The sampling seed sets the noise; results do not depend on the number of GPUs.
"""

import argparse
import json
import os

import numpy as np
import scipy.linalg
import torch
import torch.distributed as dist
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
from tqdm import tqdm

from fid_lottery import REPO_ID, decode, fetch, load_sit, load_vae, sample_latents


def frechet_distance(mu1, sigma1, mu2, sigma2):
    covmean, _ = scipy.linalg.sqrtm(sigma1 @ sigma2, disp=False)
    covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True, help="training seed of the network")
    ap.add_argument("--repo-id", default=REPO_ID, help="Hub repo id or local copy of it")
    ap.add_argument("--model", default="sit_b_2")
    ap.add_argument("--step", type=int, default=400_000)
    ap.add_argument("--sampling-seed", type=int, default=0)
    ap.add_argument("--num-samples", type=int, default=50_000)
    ap.add_argument("--num-classes", type=int, default=1000)
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=250)
    ap.add_argument("--out", default=None, help="optional JSON file for the result")
    args = ap.parse_args()

    # TF32 matmuls (used in the VAE decoder), as in the paper's evaluation.
    torch.set_float32_matmul_precision("high")
    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1

    net = load_sit(args.seed, model=args.model, step=args.step, repo_id=args.repo_id, device=device)
    vae = load_vae(device)
    inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"]).eval().to(device)

    # Class-balanced labels: num_samples // num_classes per class, remainder from class 0 up.
    per_class, rem = divmod(args.num_samples, args.num_classes)
    labels = torch.cat([
        torch.arange(args.num_classes).repeat_interleave(per_class), torch.arange(rem)
    ])

    num_batches = -(-args.num_samples // args.batch_size)
    s1 = torch.zeros(2048, dtype=torch.float64, device=device)
    s2 = torch.zeros(2048, 2048, dtype=torch.float64, device=device)
    for k in tqdm(range(rank, num_batches, world), disable=rank != 0, desc="FID samples"):
        batch_labels = labels[k * args.batch_size:(k + 1) * args.batch_size].to(device)
        gen = torch.Generator().manual_seed(args.sampling_seed * 1_000_003 + k)
        noise = torch.randn(len(batch_labels), 4, 32, 32, generator=gen)
        x = sample_latents(net, batch_labels, noise=noise, num_steps=args.num_steps, cfg=args.cfg)
        with torch.no_grad():
            feats = inception(decode(vae, x))[0].reshape(len(batch_labels), -1).double()
        s1 += feats.sum(0)
        s2 += feats.T @ feats
    if distributed:
        dist.all_reduce(s1)
        dist.all_reduce(s2)

    if rank == 0:
        n = args.num_samples
        mu = (s1 / n).cpu().numpy()
        sigma = ((s2 - n * torch.outer(s1 / n, s1 / n)) / (n - 1)).cpu().numpy()
        ref = np.load(fetch(args.repo_id, "fid_stats/imagenet256_train_inception.npz"))
        fid = frechet_distance(ref["mu"], ref["sigma"], mu, sigma)
        result = {**vars(args), "fid": fid}
        print(json.dumps(result))
        if args.out:
            with open(args.out, "w") as f:
                json.dump(result, f, indent=2)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
