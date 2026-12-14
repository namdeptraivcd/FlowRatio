"""Prompt loading, exclusion and PNAPO-style diversity selection (dedup + cluster-balanced sampling).

PNAPO (App. E.1): Detoxify NSFW < 0.1, Jaccard > 0.8 and CLIP ViT-H cosine > 0.8 deduplication, KNN clustering
(K = 100) with 200 prompts per cluster -> 20k prompts.  Cheaper equivalent used here: draw a random candidate pool,
cluster it, then select greedily inside each cluster, checking Jaccard / cosine only against prompts already kept in
that cluster (near-duplicates fall in the same cluster), and stop at 200.  No all-pairs deduplication of 1.8M prompts.
"""
from __future__ import annotations

import json
import re

import numpy as np
import torch


def normalize(p) -> str:
    return " ".join(str(p).split())


def key(p) -> str:
    return normalize(p).lower()


def words(p) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9]+", key(p)))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / max(1, len(a | b))


def load_prompt_file(path: str):
    with open(path, encoding="utf-8-sig") as f:
        if path.endswith(".jsonl"):
            return [json.loads(l)["prompt"] for l in f if l.strip()]
        return [l.rstrip("\n") for l in f if l.strip()]


def load_named(name: str):
    """Load benchmark prompts using the text files or Parquet prompt columns."""
    if name == "hpdv2":
        from huggingface_hub import hf_hub_download

        prompts = []
        for category in ("anime", "concept-art", "paintings", "photo"):
            path = hf_hub_download("zhwang/HPDv2", f"{category}.json", subfolder="benchmark", repo_type="dataset")
            with open(path, encoding="utf-8") as f:
                prompts.extend(json.load(f))
        return prompts
    if name == "opdv1":
        from huggingface_hub import HfFileSystem
        from pyarrow.parquet import ParquetFile

        fs = HfFileSystem()
        folder = "datasets/data-is-better-together/open-image-preferences-v1-binarized/data"
        files = sorted(fs.glob(f"{folder}/train-*.parquet"))
        if not files:
            raise RuntimeError("No OPDv1 training-split Parquet files found")
        prompts = []
        for path in files:
            with fs.open(path, "rb", block_size=1 << 16) as f:
                prompts.extend(ParquetFile(f).read(columns=["prompt"]).column("prompt").to_pylist())
        return prompts
    return load_prompt_file(name)


def exclusion_keys(spec: str) -> set:
    out = set()
    for name in [x for x in spec.split(",") if x]:
        out |= {key(p) for p in load_named(name)}
    return out


def clean(prompts, exclude: set = frozenset(), min_chars=8, max_chars=400, min_words=3):
    seen, out = set(exclude), []
    for p in prompts:
        p = normalize(p)
        k = p.lower()
        if min_chars <= len(p) <= max_chars and len(p.split()) >= min_words and k not in seen:
            seen.add(k)
            out.append(p)
    return out


@torch.no_grad()
def kmeans_cosine(X: torch.Tensor, k: int, iters: int = 25, seed: int = 0):
    """Spherical k-means on L2-normalised rows.  Returns labels (N,)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(X.shape[0], generator=g)[:k].to(X.device)].clone()
    for _ in range(iters):
        lab = torch.cat([(X[i:i + 65536] @ C.T).argmax(1) for i in range(0, X.shape[0], 65536)])
        for c in range(k):
            m = lab == c
            if m.any():
                C[c] = torch.nn.functional.normalize(X[m].mean(0), dim=0)
    return lab


def select_diverse(prompts, emb: torch.Tensor, labels: torch.Tensor, per_cluster: int, n_target: int,
                   jac_thr: float = 0.8, cos_thr: float = 0.8, seed: int = 0):
    """Greedy per-cluster selection; a prompt is kept if its Jaccard (word sets) and cosine (embeddings) to every
    prompt already kept in its cluster are <= the thresholds.  Tops up from leftovers if clusters are small."""
    rng = np.random.default_rng(seed)
    W = [words(p) for p in prompts]
    labels = labels.cpu().numpy()
    kept, kept_by_c, used = [], {}, np.zeros(len(prompts), bool)

    def ok(i, c):
        ks = kept_by_c.get(c, [])
        if not ks:
            return True
        if float((emb[ks] @ emb[i]).max()) > cos_thr:
            return False
        return all(jaccard(W[i], W[j]) <= jac_thr for j in ks)

    for c in np.unique(labels):
        for i in rng.permutation(np.nonzero(labels == c)[0]):
            if len(kept_by_c.get(c, [])) >= per_cluster:
                break
            used[i] = True
            if ok(i, c):
                kept_by_c.setdefault(c, []).append(int(i))
                kept.append(int(i))
    for i in rng.permutation(np.nonzero(~used)[0]):      # top-up
        if len(kept) >= n_target:
            break
        c = labels[i]
        if ok(i, c):
            kept_by_c.setdefault(c, []).append(int(i))
            kept.append(int(i))
    return kept[:n_target], labels


@torch.no_grad()
def embed_clip_text(prompts, device, batch: int = 128):
    """CLIP ViT-H-14 text embeddings (the encoder PNAPO uses for semantic dedup), L2-normalised, fp16."""
    from transformers import AutoTokenizer, CLIPTextModelWithProjection
    mid = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    tok = AutoTokenizer.from_pretrained(mid)
    model = CLIPTextModelWithProjection.from_pretrained(
        mid, torch_dtype=torch.float16 if str(device).startswith("cuda") else torch.float32)
    model = model.to(device).eval()
    out = []
    for i in range(0, len(prompts), batch):
        t = tok(prompts[i:i + batch], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        out.append(torch.nn.functional.normalize(model(**t).text_embeds.float(), dim=-1).half())
    return torch.cat(out)


def embed_fake(prompts, dim: int = 64):
    """Bag-of-words random projection (tests only)."""
    E = np.zeros((len(prompts), dim), np.float32)
    for i, p in enumerate(prompts):
        for w in words(p):
            E[i] += np.random.default_rng(abs(hash(w)) % (2**32)).standard_normal(dim)
    return torch.nn.functional.normalize(torch.from_numpy(E), dim=-1)
