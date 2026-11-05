"""Loading the released checkpoints, sampling, and decoding to images."""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .sit import SiT

REPO_ID = "nicolas-dufour/fid-lottery"
VAE_ID = "stabilityai/sd-vae-ft-ema"

# The 25 training seeds of the SiT-B/2 panel.
TRAINING_SEEDS = [
    3279, 3479, 3906, 4166, 11396, 12281, 13435, 14593, 18290, 28658, 29257, 30496, 32099,
    36049, 55303, 66238, 71483, 73564, 77398, 78908, 83811, 88697, 96531, 97081, 97197,
]

# Per-channel statistics of the SD-VAE latents on ImageNet 256 x 256. The model works
# on x = 0.5 * (z - LATENT_MEAN) / LATENT_STD.
LATENT_STD = torch.tensor([4.8017, 5.3562, 3.9487, 3.9724])
LATENT_MEAN = torch.tensor([0.9850, -0.4771, 0.3190, 0.5422])


def fetch(repo_id: str, filename: str) -> str:
    """Path to ``filename`` from a Hub repo id, or from a local copy of the repo."""
    if os.path.isdir(repo_id):
        return os.path.join(repo_id, filename)
    return hf_hub_download(repo_id, filename)


def load_sit(
    seed: int,
    model: str = "sit_b_2",
    step: int = 400_000,
    repo_id: str = REPO_ID,
    device: str | torch.device = "cpu",
) -> SiT:
    """Download and build one released network (EMA weights)."""
    folder = f"{model}/step_{step}"
    with open(fetch(repo_id, f"{model}/config.json")) as f:
        config = json.load(f)
    net = SiT(**config)
    state = load_file(fetch(repo_id, f"{folder}/seed_{seed}.safetensors"))
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False).to(device)


def load_vae(device: str | torch.device = "cpu"):
    from diffusers import AutoencoderKL

    return AutoencoderKL.from_pretrained(VAE_ID).eval().requires_grad_(False).to(device)


@torch.no_grad()
def sample_latents(
    net: SiT,
    labels: torch.Tensor,
    noise: torch.Tensor | None = None,
    num_steps: int = 50,
    cfg: float = 0.0,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Euler integration of the flow ODE from noise (t = 0) to data (t = 1).

    Args:
        labels: (B,) integer ImageNet classes.
        noise: optional (B, 4, 32, 32) starting noise; drawn from ``generator`` otherwise.
        cfg: classifier-free guidance weight w, v = (1 + w) v(x | c) - w v(x | null).
            The paper's FIDs are unguided (cfg = 0).
        dtype: autocast dtype for the network (the paper samples in bfloat16).
    """
    device = labels.device
    if noise is None:
        shape = (labels.shape[0], net.in_channels, net.input_size, net.input_size)
        noise = torch.randn(shape, generator=generator, device=generator.device if generator else device)
    x = noise.to(device=device, dtype=torch.float32)
    y = F.one_hot(labels, net.num_classes).float()
    if cfg > 0:
        y = torch.cat([y, torch.zeros_like(y)])

    s = 1 - torch.arange(num_steps + 1, dtype=torch.float32, device=device) / num_steps
    ts = torch.clamp(1 - s, min=1e-9)
    for t_now, t_next in zip(ts[:-1], ts[1:]):
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            if cfg > 0:
                v_cond, v_uncond = net(
                    torch.cat([x, x]), t_now.expand(2 * x.shape[0]), y
                ).chunk(2)
                v = v_cond * (1 + cfg) - v_uncond * cfg
            else:
                v = net(x, t_now.expand(x.shape[0]), y)
        x = x - v * (t_next - t_now)
    return x


@torch.no_grad()
def decode(vae, x: torch.Tensor, max_batch_size: int = 64) -> torch.Tensor:
    """Normalised latents -> (B, 3, 256, 256) uint8 images."""
    scale = (0.5 / LATENT_STD).to(x.device).view(1, -1, 1, 1)
    bias = (-LATENT_MEAN.to(x.device).view(1, -1, 1, 1)) * scale
    z = (x - bias) / scale
    images = []
    for chunk in z.split(max_batch_size):
        img = vae.decode(chunk).sample
        images.append(torch.clip((img * 0.5 + 0.5) * 255.0, 0, 255).to(torch.uint8))
    return torch.cat(images)
