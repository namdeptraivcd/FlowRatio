"""Prior noise x_T from a per-image seed.

The dataset stores one int64 seed per image instead of the noise tensor.  x_T is defined as the float32
N(0, I) draw of a CPU generator seeded with that seed, rounded to the sampler dtype (bf16): exactly the
tensor passed to the pipeline as `latents=`.  CPU generators give the same numbers on every machine for a
given PyTorch version; `noise_sum` (float64 sum of the rounded tensor) is stored to verify this at train time.
"""
from __future__ import annotations

import torch

SEED_STRIDE = 1_000_000_000          # seed = base_seed * SEED_STRIDE + global image index


def latent_shape(resolution: int, channels: int = 16, vae_factor: int = 8):
    return (channels, resolution // vae_factor, resolution // vae_factor)


def image_seed(base_seed: int, prompt_index: int, k: int, K: int) -> int:
    """Unique seed of image k of prompt `prompt_index` (global index, so shards never collide)."""
    return int(base_seed) * SEED_STRIDE + int(prompt_index) * int(K) + int(k)


def make_noise(seed: int, shape, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(tuple(shape), generator=g, dtype=torch.float32).to(dtype)


def make_noise_batch(seeds, shape, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.stack([make_noise(s, shape, dtype) for s in seeds])


def noise_sum(x: torch.Tensor) -> float:
    return float(x.double().sum())
