# The FID Lottery: released checkpoints

Code to load and sample the networks released with

> **The FID Lottery: Quantifying Hidden Randomness in Generative-Model Evaluation**<br>
> Nicolas Dufour, Alexei A. Efros, Patrick Pérez<br>
> [arXiv:2606.20536](https://arxiv.org/abs/2606.20536) · [project page](https://kyutai.org/fid-lottery)

We release **25 SiT-B/2 networks trained on class-conditional ImageNet 256×256 with the
same recipe and different training seeds**, each at 400k training steps. They are the
SiT-B/2 @ 400k cell of the paper's training-seed × generation-seed panel. Their FID-50K
spans 34.01 to 35.45 even though only the seed differs. We also release how much these
networks disagree on each of 10 million starting noises ([per-noise variability](#per-noise-variability)),
and one network of each size, SiT-S/2 to SiT-XL/2, at 500k, 1M, 1.5M and 2M training steps
([other sizes](#other-sizes-and-training-lengths)).

Weights are on the Hugging Face Hub: [`nicolas-dufour/fid-lottery`](https://huggingface.co/nicolas-dufour/fid-lottery).

## Install

```bash
pip install -e .
```

## Usage

```python
import torch
from fid_lottery import TRAINING_SEEDS, decode, load_sit, load_vae, sample_latents

net = load_sit(seed=66238, device="cuda")  # any of TRAINING_SEEDS
vae = load_vae("cuda")

labels = torch.tensor([207, 360, 387, 974], device="cuda")
x = sample_latents(net, labels, num_steps=50, cfg=0.0,
                   generator=torch.Generator("cuda").manual_seed(0))
images = decode(vae, x)  # (4, 3, 256, 256) uint8
```

`cfg` is the classifier-free guidance weight *w*, with
v = (1 + *w*) v(x | c) − *w* v(x | ∅). The FIDs below are unguided (*w* = 0).

**Same noise, different training seeds.** One row per training seed, one column per class:

```bash
python sample.py --seeds 66238 97197 77398 3479 --classes 88 207 279 360 387 417 974 979 --out grid.png
```

**FID-50K** under the paper's protocol (50 images per class, 50 Euler steps, EMA
weights, no guidance, Inception-v3 pool features against ImageNet train statistics):

```bash
torchrun --nproc_per_node=8 evaluate_fid.py --seed 66238 --sampling-seed 0
```

The sampling seed sets the noise. Results do not depend on the number of GPUs.

## Released networks

FID-50K at 400k steps, as mean ± standard deviation over 10 generation seeds per network:

| training seed | FID-50K | training seed | FID-50K | training seed | FID-50K |
|---:|---:|---:|---:|---:|---:|
| 3279 | 34.49 ± 0.14 | 28658 | 35.22 ± 0.14 | 77398 | 35.43 ± 0.15 |
| 3479 | 35.45 ± 0.16 | 29257 | 35.20 ± 0.12 | 78908 | 34.23 ± 0.13 |
| 3906 | 34.51 ± 0.15 | 30496 | 35.03 ± 0.15 | 83811 | 35.41 ± 0.17 |
| 4166 | 34.98 ± 0.17 | 32099 | 34.61 ± 0.14 | 88697 | 34.97 ± 0.19 |
| 11396 | 34.56 ± 0.15 | 36049 | 34.75 ± 0.18 | 96531 | 34.75 ± 0.16 |
| 12281 | 34.53 ± 0.13 | 55303 | 34.21 ± 0.16 | 97081 | 34.88 ± 0.14 |
| 13435 | 34.80 ± 0.13 | 66238 | 34.01 ± 0.15 | 97197 | 34.07 ± 0.15 |
| 14593 | 34.74 ± 0.16 | 71483 | 35.25 ± 0.16 |  |  |
| 18290 | 34.61 ± 0.15 | 73564 | 34.28 ± 0.13 |  |  |

Across the 25 networks the mean is 34.76. The standard deviation of the per-network means
is 0.42, while redrawing samples from a fixed network moves FID by 0.15.

## Other sizes and training lengths

The paper's scaling panel trains 25 networks of each size for 2M steps. From it we release
the network with training seed 3279 of each size at 500k, 1M, 1.5M and 2M steps:

```python
net = load_sit(seed=3279, model="sit_xl_2", step=2_000_000, device="cuda")
```

```bash
python sample.py --model sit_l_2 --step 1000000 --seeds 3279
torchrun --nproc_per_node=8 evaluate_fid.py --model sit_xl_2 --step 2000000 --seed 3279
```

FID-50K of the released networks, as mean ± standard deviation over 10 generation seeds:

| model | `model=` | parameters | 500k | 1M | 1.5M | 2M |
|---|---|---:|---:|---:|---:|---:|
| SiT-S/2 | `sit_s_2` | 33M | 54.91 ± 0.18 | 46.95 ± 0.19 | 43.27 ± 0.21 | 41.35 ± 0.20 |
| SiT-B/2 | `sit_b_2` | 130M | 31.79 ± 0.17 | 26.27 ± 0.18 | 24.29 ± 0.13 | 23.23 ± 0.18 |
| SiT-L/2 | `sit_l_2` | 458M | 19.45 ± 0.13 | 16.16 ± 0.11 | 15.27 ± 0.10 | 14.98 ± 0.10 |
| SiT-XL/2 | `sit_xl_2` | 675M | 18.49 ± 0.11 | 15.33 ± 0.11 | 14.63 ± 0.16 | 14.45 ± 0.12 |

For comparison, the mean and standard deviation of FID-50K across the networks of the panel
(25 per cell, except 20 for SiT-S/2 and 21 for SiT-B/2 at 2M):

| model | 500k | 1M | 1.5M | 2M |
|---|---:|---:|---:|---:|
| SiT-S/2 | 54.49 ± 0.49 | 46.54 ± 0.46 | 43.13 ± 0.43 | 41.29 ± 0.75 |
| SiT-B/2 | 32.14 ± 0.34 | 26.51 ± 0.23 | 24.42 ± 0.18 | 23.29 ± 0.27 |
| SiT-L/2 | 19.09 ± 0.32 | 15.95 ± 0.23 | 15.04 ± 0.20 | 14.78 ± 0.24 |
| SiT-XL/2 | 18.02 ± 0.30 | 15.19 ± 0.21 | 14.51 ± 0.19 | 14.46 ± 0.20 |

## Per-noise variability

Starting the 25 networks from the same noise and class shows how much the training seed
alone changes an image. We did this for a pool of 10 million (noise, class) pairs, 10,000 per
class, and measured the **variability** of each noise: the unbiased variance across the 25
networks of the Inception-v3 pool features of their images, summed over the 2048 dimensions
(equivalently, half the mean squared feature distance between two networks). It ranges from
1.35 to 251 over the pool, with a median of 56.6.

The values are on the Hub in `variability/sit_b_2_step_400000.npz` (arrays `variability` and
`label`). Noise *k* of the pool is the *k*-th (4, 32, 32) draw of `torch.randn` on the CPU from
a generator seeded with 12345, and its class is `label[k]`:

```python
from fid_lottery import load_variability, pool_noise

variability, labels = load_variability()
k = int(variability.argmin())  # the noise the 25 networks agree on most
noise = pool_noise([k])        # (1, 4, 32, 32)
label = labels[k]
```

`pool_noise` draws the stream up to the largest requested index, which takes about 5 minutes on
one CPU core for the end of the pool. To recompute variabilities with the released networks and
compare them with the released values:

```bash
torchrun --nproc_per_node=8 compute_variability.py --indices 6434579 6337701
```

The released values were computed in batches of 200 consecutive noises starting at multiples
of 200, and bfloat16 results depend slightly on the batch, so `compute_variability.py` samples
each requested noise within its batch. This reproduces the released values (relative difference
below 1e-6, from float rounding of the variance). A noise sampled in a different batch can see
its variability move by up to about 0.6%.

## Model and training

| | |
|---|---|
| network | SiT-B/2: 12 blocks, width 768, 12 heads, patch 2, adaLN-Zero, 130M parameters |
| other sizes | SiT-S/2: 12 blocks, width 384, 6 heads · SiT-L/2: 24 blocks, width 1024, 16 heads · SiT-XL/2: 28 blocks, width 1152, 16 heads; same recipe |
| input | `stabilityai/sd-vae-ft-ema` latents (4×32×32), per-channel normalised |
| objective | flow matching, x_t = t·x + (1−t)·ε, velocity target ε − x, logit-normal(0, 1) time sampling |
| conditioning | one-hot ImageNet class, 10% label dropout for guidance |
| optimiser | AdamW, lr 1e-4, β = (0.9, 0.999), no weight decay, constant schedule, batch size 256, bf16 mixed precision |
| weights | EMA, decay 0.9999 |
| sampling | Euler, 50 steps from t = 0 (noise) to t = 1 (data), bf16 |

## Citation

```bibtex
@article{dufour2026fidlottery,
  title   = {The {FID} Lottery: Quantifying Hidden Randomness in Generative-Model Evaluation},
  author  = {Dufour, Nicolas and Efros, Alexei A. and P{\'e}rez, Patrick},
  journal = {arXiv preprint arXiv:2606.20536},
  year    = {2026}
}
```

## License

Code: MIT. The VAE is `stabilityai/sd-vae-ft-ema`, under its own license.
