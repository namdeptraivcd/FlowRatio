"""Prompt freezing and pair-shard verification helpers for the FLUX.1-dev v0.3.3 pipeline."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .artifacts import read_json, write_json
from .noise import image_seed, latent_shape


PAPER_METRICS = ("pickscore", "hpsv2", "imagereward", "aesthetic", "clip_linear_dpo")


def freeze_prompts(out: Path, count: int, content: bytes, manifest: dict) -> Path:
    """Write and verify the frozen OPDv1 prompt list and selection manifest."""
    path = out / f"opdv1_{count}.txt"
    record = out / "prompt_selection.json"
    if record.is_file() and read_json(record) != manifest:
        raise ValueError(f"{record}: frozen prompt selection changed; use a different --runs")
    if path.is_file() and path.read_bytes() != content:
        raise ValueError(f"{path}: frozen prompt file was modified")
    if not path.is_file():
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
                tmp = Path(f.name)
                f.write(content)
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    if not record.is_file():
        write_json(record, manifest)
    return path


def check_shard(out: Path, manifest: dict, prompts: list[str], shard: int) -> dict:
    """Verify layout, prompt/seed alignment, rewards, and retained PNGs for a pair shard."""
    cfg = manifest["generation"]
    indices = list(range(shard, len(prompts), cfg["num_shards"]))
    n = len(indices)
    path = out / "pairs" / f"shard_{shard:02d}"
    info = read_json(path / "info.json")
    progress = read_json(path / "progress.json")
    expected_rows = [{"index": index, "prompt": prompts[index]} for index in indices]
    rows_digest = sha256(json.dumps(expected_rows).encode()).hexdigest()
    actual_rows = [json.loads(row) for row in (path / "prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    expected_shape = latent_shape(cfg["resolution"])
    if (not info.get("complete") or info["shard"] != shard or info["n"] != n or
            any(info.get(k) != value for k, value in cfg.items()) or
            progress != {"done": n, "text_done": n} or actual_rows != expected_rows or
            info.get("resume_config", {}).get("prompts_sha256") != rows_digest or
            info["noise_dtype"] != "bfloat16" or tuple(info["latent_shape"]) != expected_shape or
            info["reward_names"] != ["hpsv2"] or info["label_index"] != 0):
        raise ValueError(f"{path}: incomplete or inconsistent pair shard")
    grid = np.asarray(info["t_grid"], dtype=np.float64)
    if (grid.shape != (cfg["steps"],) or not np.all(np.isfinite(grid)) or
            not np.all((grid > 0) & (grid <= 1)) or np.any(np.diff(grid) >= 0)):
        raise ValueError(f"{path}: invalid Euler timestep grid")

    arrays = {}

    def require_array(name, shape, dtype):
        file = path / f"{name}.npy"
        ar = np.load(file, mmap_mode="r", allow_pickle=False)
        if ar.shape != shape or ar.dtype != np.dtype(dtype):
            raise ValueError(f"{file}: expected array {shape} / {np.dtype(dtype)}")
        stat = file.stat()
        arrays[name] = [stat.st_size, stat.st_mtime_ns]
        return ar

    require_array("prompt_embeds", (n, *info["embed_shape"]), np.float16)
    require_array("pooled", (n, info["pooled_dim"]), np.float16)
    seeds = []
    for side in ("w", "l"):
        require_array(f"x0_{side}", (n, *expected_shape), np.float16)
        seeds.append(require_array(f"seed_{side}", (n,), np.int64))
        sums = require_array(f"noise_sum_{side}", (n,), np.float64)
        if not np.isfinite(sums).all():
            raise ValueError(f"{path}: invalid noise checksum")
    k = cfg["k"]
    original = np.asarray([image_seed(cfg["base_seed"], i, 0, k) for i in indices], dtype=np.int64)
    if not (np.array_equal(np.minimum(*seeds), original) and np.array_equal(np.maximum(*seeds), original + 1)):
        raise ValueError(f"{path}: pair noise seeds do not match the frozen global indices")
    rewards = require_array("rewards", (n, k, 1), np.float32)[:, :, 0]
    delta = require_array("delta_r", (n,), np.float32)
    winner_index = seeds[0] - original
    scores_w = rewards[np.arange(n), winner_index]
    scores_l = rewards[np.arange(n), 1 - winner_index]
    if not (np.isfinite(rewards).all() and np.all(delta >= 0) and np.array_equal(delta, scores_w - scores_l)):
        raise ValueError(f"{path}: stored labels, pair order and HPSv2.1 scores disagree")
    for i in range(n):
        for side in ("w", "l"):
            png = path / f"{i:06d}_{side}.png"
            if not png.is_file() or png.stat().st_size < 24:
                raise ValueError(f"{png}: missing or empty retained training image")
    return {"pairs": n, "prompts_sha256": rows_digest, "array_stats": arrays,
            "t_grid": grid.tolist(), "torch": info["torch"]}
