"""Noise-tracked pair dataset written by gen_pairs.py (one directory per shard).

Shard files: info.json, progress.json, prompts.jsonl, prompt_embeds.npy (N, L, D) fp16, pooled.npy (N, P) fp16,
x0_w.npy / x0_l.npy (N, C, h, w) fp16 (scaled latents), seed_w.npy / seed_l.npy (N,) int64,
noise_sum_w.npy / noise_sum_l.npy (N,) float64, rewards.npy (N, K, M) float32, delta_r.npy (N,) float32.
Prior noises are regenerated from the seeds (pv01.noise.make_noise), never stored.
"""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
import zlib

import numpy as np
import torch

from .noise import make_noise, noise_sum
from .artifacts import checkpoint_identity, read_json


def shard_dirs(spec: str):
    dirs = sorted(sum((glob.glob(s) for s in spec.split(",")), []))
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "info.json"))]
    assert dirs, f"no shard directories match {spec}"
    return dirs


def is_val(global_index: int, val_permille: int) -> bool:
    return zlib.crc32(str(int(global_index)).encode()) % 1000 < val_permille


def read_pair_score_gaps(spec, score_dir, metrics, val_permille):
    """Load pair differences and the exact split used by training."""
    score_dir = Path(score_dir)
    manifest = read_json(score_dir / "manifest.json")["shards"]
    signed = {}
    train_masks = {}
    original_labels = {}
    for directory in shard_dirs(spec):
        shard = Path(directory)
        if manifest.get(shard.name) != checkpoint_identity(shard):
            raise ValueError(f"Reward scores do not match the pair data at {shard}")
        n = int(read_json(shard / "progress.json")["done"])
        with (shard / "prompts.jsonl").open(encoding="utf-8") as f:
            indices = [json.loads(line)["index"] for line in f][:n]
        if len(indices) != n:
            raise ValueError(f"Missing prompt indices in {shard}")
        train_masks[directory] = np.array([not is_val(gidx, val_permille) for gidx in indices], dtype=bool)
        original = np.load(shard / "delta_r.npy", mmap_mode="r")[:n].astype(np.float64)
        if original.shape != (n,) or not np.all(np.isfinite(original) & (original >= 0)):
            raise ValueError(f"Invalid original reward gaps at {shard}")
        original_labels[directory] = original
        columns = []
        for metric in metrics:
            path = score_dir / shard.name / f"{metric}.npy"
            scores = np.load(path, allow_pickle=False).astype(np.float64)
            if scores.shape != (n, 2) or not np.isfinite(scores).all():
                raise ValueError(f"Expected {n} finite winner/loser score pairs in {path}")
            columns.append(scores[:, 0] - scores[:, 1])
        signed[directory] = np.stack(columns, axis=1)
    return signed, train_masks, original_labels


def mixed_reward_gaps(spec, score_dir, recipe, val_permille, dr_scale):
    """Make signed mixed targets. Score arrays are ordered by the original HPS winner/loser."""
    weights = {}
    for token in recipe.split(","):
        metric, sep, value = token.strip().partition(":")
        if not sep or not metric.isidentifier() or metric in weights:
            raise ValueError(f"Expected distinct metric:weight items, got {token!r}")
        weight = float(value)
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Reward weight for {metric} must be positive and finite")
        weights[metric] = weight

    signed, train_masks, original_labels = read_pair_score_gaps(spec, score_dir, weights, val_permille)
    original_train = [values[train_masks[d]] * dr_scale for d, values in original_labels.items()]
    train_gaps = np.concatenate([gaps[train_masks[d]] for d, gaps in signed.items()])
    if not len(train_gaps):
        raise ValueError("Reward mixing requires a nonempty training split")
    scales = np.sqrt(np.mean(train_gaps ** 2, axis=0))
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Each mixed reward needs finite, nonzero RMS pair gaps")
    coefficients = np.array(list(weights.values()), dtype=np.float64)
    coefficients /= coefficients.max()
    coefficients /= coefficients.sum() * scales
    mix_rms = float(np.sqrt(np.mean((train_gaps @ coefficients) ** 2)))
    label_rms = float(np.sqrt(np.mean(np.concatenate(original_train) ** 2)))
    if not (math.isfinite(mix_rms) and math.isfinite(label_rms) and mix_rms > 0 and label_rms > 0):
        raise ValueError("Mixed and original labels need nonzero, finite RMS gaps")
    rescale = label_rms / mix_rms
    gaps = {d: (rescale * (g @ coefficients)).astype(np.float32) for d, g in signed.items()}
    if any(not np.isfinite(g).all() for g in gaps.values()):
        raise ValueError("Rescaled mixed reward gaps are non-finite")
    metadata = dict(weights=weights, scales=dict(zip(weights, scales.tolist())), rescale=rescale,
                    flipped=sum(int((g < 0).sum()) for g in gaps.values()),
                    train_flipped=sum(int((g[train_masks[d]] < 0).sum()) for d, g in gaps.items()))
    return gaps, metadata


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, spec: str, split: str = "train", val_permille: int = 20, dr_scale: float = 100.0,
                 min_delta_r: float = 0.0, check_noise: int = 8, limit: int | None = None, reward_gaps=None):
        self.dirs = shard_dirs(spec)
        self.info = json.load(open(os.path.join(self.dirs[0], "info.json")))
        self.shape = tuple(self.info["latent_shape"])
        self.noise_dtype = getattr(torch, self.info.get("noise_dtype", "bfloat16"))    # dtype the sampler started from
        self.dr_scale = dr_scale
        self.sh, self.index = [], []
        for k, d in enumerate(self.dirs):
            prog = json.load(open(os.path.join(d, "progress.json")))
            n = int(prog["done"])
            ld = lambda name, d=d: np.load(os.path.join(d, name), mmap_mode="r")
            s = dict(x0_w=ld("x0_w.npy"), x0_l=ld("x0_l.npy"), seed_w=ld("seed_w.npy"), seed_l=ld("seed_l.npy"),
                     nsum_w=ld("noise_sum_w.npy"), nsum_l=ld("noise_sum_l.npy"), pe=ld("prompt_embeds.npy"),
                     po=ld("pooled.npy"), dr=np.array(ld("delta_r.npy")[:n]) * dr_scale,
                     gidx=[json.loads(l)["index"] for l in open(os.path.join(d, "prompts.jsonl"))])
            if reward_gaps is not None:
                signed = reward_gaps[d]
                if signed.shape != (n,) or not np.isfinite(signed).all():
                    raise ValueError(f"Invalid mixed reward gaps for {d}")
                s.update(dr=np.abs(signed), flipped=signed < 0)
            self.sh.append(s)
            for i in range(n):
                if (split == "val") == is_val(s["gidx"][i], val_permille) and s["dr"][i] >= min_delta_r:
                    self.index.append((k, i))
        if limit:
            self.index = self.index[:limit]
        for j in range(min(check_noise, len(self.index))):        # the seeds must reproduce the sampler noise
            k, i = self.index[j]
            for side in ("w", "l"):
                got = noise_sum(make_noise(int(self.sh[k][f"seed_{side}"][i]), self.shape, self.noise_dtype))
                want = float(self.sh[k][f"nsum_{side}"][i])
                if got != want:
                    raise RuntimeError(f"noise regenerated from seed differs from the generation run ({got} vs {want}); "
                                       "use the same PyTorch version as gen_pairs.py")

    def delta_r(self):
        return np.array([self.sh[k]["dr"][i] for k, i in self.index], dtype=np.float64)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, j):
        k, i = self.index[j]
        s = self.sh[k]
        w, l = ("l", "w") if "flipped" in s and s["flipped"][i] else ("w", "l")
        f = lambda a: torch.from_numpy(np.array(a, dtype=np.float32))
        return dict(x0_w=f(s[f"x0_{w}"][i]), x0_l=f(s[f"x0_{l}"][i]),
                    xT_w=make_noise(int(s[f"seed_{w}"][i]), self.shape, self.noise_dtype).float(),
                    xT_l=make_noise(int(s[f"seed_{l}"][i]), self.shape, self.noise_dtype).float(),
                    prompt_embeds=f(s["pe"][i]), pooled=f(s["po"][i]), dr=torch.tensor(float(s["dr"][i])),
                    gidx=torch.tensor(int(s["gidx"][i])))
