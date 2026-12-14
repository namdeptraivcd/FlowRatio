"""Build the training prompt set the PNAPO way (App. E.1), cheaply.

  python prepare_prompts.py --source diffusiondb --n_target 20000 --exclude hpdv2,opdv1 \
      --out data/prompts/diffusiondb_20k.jsonl            # ~10 min on one GPU (pool of 200k)
  python prepare_prompts.py --source diffusiondb --n_target 5000 --clusters 50 --per_cluster 100 \
      --pool 50000 --exclude hpdv2,opdv1 --out data/prompts/diffusiondb_5k.jsonl   # pilot

Steps: (1) DiffusionDB metadata (2M) with its Detoxify column prompt_nsfw < 0.1 (no Detoxify run needed),
(2) exact dedup + length filter + exclusion of every evaluation prompt (HPDv2 test, OPDv1),
(3) random candidate pool, CLIP ViT-H text embeddings, spherical k-means,
(4) greedy per-cluster selection with Jaccard <= 0.8 and cosine <= 0.8, `per_cluster` prompts per cluster.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile

import torch

from pv01.prompts import (clean, embed_clip_text, embed_fake, exclusion_keys, kmeans_cosine, load_prompt_file,
                          select_diverse)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="diffusiondb", help="diffusiondb | pickapic | path to .txt/.jsonl")
    ap.add_argument("--metadata-parquet", help="local DiffusionDB metadata.parquet for --source diffusiondb")
    ap.add_argument("--n_target", type=int, default=20000)
    ap.add_argument("--clusters", type=int, default=100)
    ap.add_argument("--per_cluster", type=int, default=200)
    ap.add_argument("--pool", type=int, default=200000, help="random candidates embedded and clustered")
    ap.add_argument("--nsfw_max", type=float, default=0.1)
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--cosine", type=float, default=0.8)
    ap.add_argument("--exclude", default="hpdv2,opdv1", help="evaluation prompt sets never used for training")
    ap.add_argument("--embedder", default="clip", choices=["clip", "fake"])
    ap.add_argument("--require_cuda", action="store_true")
    ap.add_argument("--require_count", action="store_true", help="fail if fewer than n_target prompts pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def load_source(a):
    if a.source == "diffusiondb":
        import pandas as pd
        from huggingface_hub import hf_hub_download
        path = a.metadata_parquet or hf_hub_download("poloclub/diffusiondb", "metadata.parquet", repo_type="dataset")
        df = pd.read_parquet(path, columns=["prompt", "prompt_nsfw"])
        n0 = len(df)
        df = df[df["prompt_nsfw"] < a.nsfw_max]
        print(f"DiffusionDB: {n0} rows, {len(df)} with prompt_nsfw < {a.nsfw_max}")
        return df["prompt"].tolist()
    if a.source == "pickapic":
        from datasets import load_dataset
        return load_dataset("yuvalkirstain/pickapic_v2_no_images", split="train", columns=["caption"])["caption"]
    return load_prompt_file(a.source)


def main():
    a = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.require_cuda and dev != "cuda":
        raise RuntimeError("Prompt embedding and clustering require CUDA")
    ex = exclusion_keys(a.exclude)
    prompts = clean(load_source(a), exclude=ex)
    print(f"{len(prompts)} prompts after exact dedup, length filter and excluding {len(ex)} evaluation prompts")
    random.Random(a.seed).shuffle(prompts)
    pool = prompts[: a.pool]
    if not pool:
        raise ValueError("No usable prompts remain after filtering")
    emb = embed_clip_text(pool, dev) if a.embedder == "clip" else embed_fake(pool)
    emb = emb.float().to(dev)
    labels = kmeans_cosine(emb, a.clusters, seed=a.seed)
    keep, labels = select_diverse(pool, emb, labels, a.per_cluster, a.n_target, a.jaccard, a.cosine, a.seed)
    if a.require_count and len(keep) != a.n_target:
        raise ValueError(f"Selected {len(keep)}/{a.n_target} prompts; increase --pool")
    parent = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(parent, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent, delete=False) as f:
        for i in keep:
            f.write(json.dumps({"prompt": pool[i], "cluster": int(labels[i])}) + "\n")
    os.replace(f.name, a.out)
    print(f"wrote {len(keep)} prompts -> {a.out}")


if __name__ == "__main__":
    main()
