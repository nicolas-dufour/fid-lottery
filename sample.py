"""Sample a grid of images: one row per training seed, one column per class.

Every row starts from the same noise, so the differences between rows come only from
the training seed.

    python sample.py --seeds 3279 66238 97197 --classes 88 207 279 360 387 974 --out grid.png
"""

import argparse

import torch
from PIL import Image

from fid_lottery import REPO_ID, TRAINING_SEEDS, decode, load_sit, load_vae, sample_latents


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=TRAINING_SEEDS[:4],
                    help=f"training seeds, any of {TRAINING_SEEDS}")
    ap.add_argument("--repo-id", default=REPO_ID, help="Hub repo id or local copy of it")
    ap.add_argument("--model", default="sit_b_2", help="sit_s_2, sit_b_2, sit_l_2 or sit_xl_2")
    ap.add_argument("--step", type=int, default=400_000)
    ap.add_argument("--classes", type=int, nargs="+", default=[88, 207, 279, 360, 387, 417, 974, 979])
    ap.add_argument("--cfg", type=float, default=0.0, help="guidance weight w (0 = unguided)")
    ap.add_argument("--num-steps", type=int, default=50)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--out", default="samples.png")
    args = ap.parse_args()

    device = "cuda"
    vae = load_vae(device)
    labels = torch.tensor(args.classes, device=device)
    generator = torch.Generator(device).manual_seed(args.noise_seed)
    noise = torch.randn(len(labels), 4, 32, 32, generator=generator, device=device)

    rows = []
    for seed in args.seeds:
        net = load_sit(seed, model=args.model, step=args.step, repo_id=args.repo_id, device=device)
        x = sample_latents(net, labels, noise=noise, num_steps=args.num_steps, cfg=args.cfg)
        rows.append(decode(vae, x))
    grid = torch.stack(rows)  # (rows, cols, 3, H, W)
    r, c, _, h, w = grid.shape
    grid = grid.permute(0, 3, 1, 4, 2).reshape(r * h, c * w, 3)
    Image.fromarray(grid.cpu().numpy()).save(args.out)
    print(f"saved {args.out} ({r} seeds x {c} classes)")


if __name__ == "__main__":
    main()
