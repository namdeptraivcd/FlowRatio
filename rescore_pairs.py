"""Export winner/loser rewards from generation caches or saved pair PNGs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from filelock import FileLock
from PIL import Image
import torch

from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.data import shard_dirs
from pv01.noise import image_seed
from pv01.rewards import FACTORY, build_scorers


def write_array(path, scores):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            np.save(stream, scores, allow_pickle=False)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def score_shard(shard, prompts, scorer, batch):
    result = np.empty((len(prompts), 2), dtype=np.float32)
    for start in range(0, len(prompts), batch):
        stop = min(start + batch, len(prompts))
        images, text = [], []
        for i in range(start, stop):
            for side in ("w", "l"):
                with Image.open(shard / f"{i:06d}_{side}.png") as image:
                    images.append(image.convert("RGB"))
                text.append(prompts[i])
        values = np.asarray(scorer(images, text), dtype=np.float32)
        if values.shape != (2 * (stop - start),) or not np.isfinite(values).all():
            raise ValueError(f"Invalid scores at {shard}, pairs {start}:{stop}")
        result[start:stop] = values.reshape(-1, 2)
    return result


def generated_scores(shard, info, rows, metric):
    """Map generation-order scores back to the stored winner and loser seeds."""
    n, k = len(rows), info["k"]
    names = info["reward_names"]
    raw = np.load(shard / "rewards.npy", mmap_mode="r", allow_pickle=False)
    if raw.shape != (n, k, len(names)):
        raise ValueError(f"Invalid generated reward array at {shard}")
    base_seeds = np.array([image_seed(info["base_seed"], row["index"], 0, k) for row in rows], dtype=np.int64)
    seeds = np.stack([np.load(shard / f"seed_{side}.npy", allow_pickle=False) for side in ("w", "l")], axis=1)
    if seeds.shape != (n, 2) or not np.issubdtype(seeds.dtype, np.integer):
        raise ValueError(f"Invalid winner/loser seed arrays at {shard}")
    positions = seeds - base_seeds[:, None]
    if not np.all((0 <= positions) & (positions < k)) or np.any(positions[:, 0] == positions[:, 1]):
        raise ValueError(f"Stored winner/loser seeds do not match the generated candidates at {shard}")
    values = raw[np.arange(n)[:, None], positions, names.index(metric)]
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite generated {metric} scores in {shard}")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="original completed pair shards")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scorers", default="hpsv2,pickscore,imagereward,aesthetic,clip")
    parser.add_argument("--batch", type=int, default=8, help="pairs per scoring batch")
    parser.add_argument("--require_cuda", action="store_true")
    a = parser.parse_args(argv)
    names = a.scorers.split(",")
    if a.batch < 1 or len(set(names)) != len(names) or not set(names) <= FACTORY.keys():
        parser.error("use a positive batch and distinct scorer names from " + ", ".join(FACTORY))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.require_cuda and device != "cuda":
        raise RuntimeError("Reward scoring requires CUDA")

    out = a.out.resolve()
    shards = [Path(d).resolve() for d in shard_dirs(a.data)]
    destinations = [(out / shard.name).resolve() for shard in shards]
    if len({p.name for p in shards}) != len(shards) or any(
        destination.is_relative_to(shard) for destination in (out, *destinations) for shard in shards
    ):
        raise ValueError("Use uniquely named source shards and a separate output directory")
    source_rows = {}
    shard_info = {}
    for shard in shards:
        info = read_json(shard / "info.json")
        done = int(read_json(shard / "progress.json")["done"])
        with (shard / "prompts.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if not info.get("complete") or done != info["n"] or done != len(rows):
            raise ValueError(f"Expected a complete pair shard at {shard}")
        source_rows[shard] = rows
        shard_info[shard] = info

    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".rescore.lock", timeout=0):
        manifest = out / "manifest.json"
        source = dict(shards={shard.name: checkpoint_identity(shard) for shard in shards})
        if manifest.exists():
            if read_json(manifest) != source:
                raise ValueError(f"{out}: source pair artifacts changed, choose a separate --out")
        else:
            write_json(manifest, source)
        for metric in names:
            missing = []
            for shard in shards:
                path = out / shard.name / f"{metric}.npy"
                if path.exists():
                    values = np.load(path, allow_pickle=False)
                    if values.shape != (len(source_rows[shard]), 2) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid score cache {path}")
                elif metric in shard_info[shard].get("reward_names", ()):
                    values = generated_scores(shard, shard_info[shard], source_rows[shard], metric)
                    path.parent.mkdir(exist_ok=True)
                    write_array(path, values)
                    print(f"{metric}: reused scores for {len(values)} pairs in {shard.name}", flush=True)
                else:
                    missing.append((shard, path))
            if not missing:
                continue
            scorer = build_scorers([metric], device, required=[metric])[metric]
            try:
                for shard, path in missing:
                    path.parent.mkdir(exist_ok=True)
                    values = score_shard(shard, [row["prompt"] for row in source_rows[shard]], scorer, a.batch)
                    write_array(path, values)
                    print(f"{metric}: scored {len(values)} pairs in {shard.name}", flush=True)
            finally:
                close = getattr(scorer, "close", None)
                if close is not None:
                    close()
                del scorer
                if device == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
