# The FID Lottery: released checkpoints

Code to load and sample the networks released with

> **The FID Lottery: Quantifying Hidden Randomness in Generative-Model Evaluation**<br>
> Nicolas Dufour, Alexei A. Efros, Patrick Pérez<br>
> [arXiv:2606.20536](https://arxiv.org/abs/2606.20536) · [project page](https://kyutai.org/fid-lottery)

We release **25 SiT-B/2 networks trained on class-conditional ImageNet 256×256 with the
same recipe and different training seeds**, each at 400k training steps. They are the
SiT-B/2 @ 400k cell of the paper's training-seed × generation-seed panel. Their FID-50K
spans 34.01 to 35.45 even though only the seed differs. We also release how much these
networks disagree on each of 10 million starting noises ([per-noise variability](#per-noise-variability)).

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
