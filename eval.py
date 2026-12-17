"""PNAPO evaluation protocol: guidance 1, 50 Euler steps, fixed seeds -> median reward scores and win rates.

  python eval.py --prompts hpdv2,data/opd/test/meta.jsonl --n 400 --seeds 0 \
      --methods base runs/turn1/pnapo/final runs/turn1/v01/final --names base pnapo v01 --out eval/turn1
  # all supplied prompts and Table 2 win-rate orientation: --n 0 --table-reference pnapo
  # Linear-DPO scorers: --linear-dpo-five --table-reference flowratio_v02 [--drift]
  # several GPUs: add --shard i --num_shards 8 to each process, then run once with --summarize

Cost savings: images and scores are cached per (protocol, method, prompt, seed), so the base model is generated once
and reused by every later run and checkpoint with the same --out; the head-to-head pnapo vs v01 needs no extra images.
Initial noises come from pv01.noise.make_noise (seed 2e9 + 1000 i + s), identical for all methods and machines.
Win rate = P(score_A > score_B) over (prompt, seed), ties count 1/2; 95% CI by bootstrap over prompts.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01 import flux
from pv01.noise import latent_shape, make_noise_batch
from pv01.prompts import load_named
from pv01.rewards import build_scorers
from pv01.sd3 import load_pipeline, local_lora_kwargs

EVAL_SEED0 = 2_000_000_000
PAPER_METRICS = {
    "pickscore": ("PickScore", 1, 2),
    "hpsv2": ("HPSv2.1", 100, 2),
    "imagereward": ("ImageReward", 1, 3),
    "aesthetic": ("Aesthetic", 1, 3),
    "clip": ("CLIPScore", 1, 2),
}
TABLE_DISPLAY_METRICS = {
    **PAPER_METRICS,
    "clip_linear_dpo": ("CLIP ViT-H/14", 100, 2),
    "hpsv2_0_fp32": ("HPSv2.0 FP32", 100, 2),
}
LINEAR_DPO_METRICS = {
    "pickscore_cosine": "PickScore",
    "hpsv2_0_fp32": "HPSv2.0 FP32",
    "aesthetic_linear_dpo": "Aesthetic",
    "clip_linear_dpo": "CLIP ViT-H/14",
    "imagereward": "ImageReward",
    "hpsv3": "HPSv3",
}
LINEAR_DPO_FIVE_METRICS = {name: label for name, label in LINEAR_DPO_METRICS.items() if name != "hpsv3"}
LINEAR_DPO_DISPLAY_SCALES = {"pickscore_cosine": (100, 2)}
DRIFT_METRIC = "1 - cosine(CLIP ViT-L/14 image embeddings)"


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--require_cuda", action="store_true")
    ap.add_argument("--prompts", default="hpdv2", help="comma list: hpdv2 | opdv1 | .txt | .jsonl")
    ap.add_argument("--n", type=int, default=400, help="prompts per set (fixed random subset); 0 uses all rows")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=["base"], help="base | LoRA dir | full transformer dir")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--cfg", type=float)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--resolution", type=int)
    ap.add_argument("--max_sequence_length", type=int, default=256)
    ap.add_argument("--precision", choices=["bf16", "fp16"], help="rendering precision")
    ap.add_argument("--batch", type=int)
    ap.add_argument("--score-batch", type=int, help="reward batch size, defaults to --batch")
    ap.add_argument("--scorers", help="comma-separated reward names")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--summarize", action="store_true", help="only merge cached scores into summary.json/.md")
    action.add_argument("--score-only", action="store_true", help="require cached PNGs and compute missing scores")
    ap.add_argument("--strict", action="store_true", help="require every requested score, prompt and seed")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--table-reference", help="method whose wins are reported against each row")
    ap.add_argument("--table-metrics", help="comma-separated score keys for the Table 2 layout")
    ap.add_argument("--report-means", action="store_true", help="include a mean table alongside the median table")
    profiles = ap.add_mutually_exclusive_group()
    profiles.add_argument("--linear-dpo", action="store_true", help="SD3 Linear-DPO render defaults and six-metric report")
    profiles.add_argument("--linear-dpo-five", action="store_true", help="Linear-DPO report for the five local scorers")
    ap.add_argument("--drift", action="store_true", help="measure image-only CLIP ViT-L/14 drift against base")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    names = method_names(a)
    a.linear_dpo_metrics = LINEAR_DPO_METRICS if a.linear_dpo else LINEAR_DPO_FIVE_METRICS if a.linear_dpo_five else {}
    if a.model is None:
        a.model = ("stabilityai/stable-diffusion-3-medium-diffusers" if a.linear_dpo_metrics
                   else "stabilityai/stable-diffusion-3.5-medium")
    if a.cfg is None:
        a.cfg = 7.0 if a.linear_dpo_metrics else 1.0
    if a.resolution is None:
        a.resolution = 1024 if a.linear_dpo_metrics else 512
    if a.batch is None:
        a.batch = 1 if a.linear_dpo_metrics else 16
    if a.precision is None:
        a.precision = "fp16" if a.linear_dpo_metrics else "bf16"
    if a.scorers is None:
        a.scorers = ",".join(a.linear_dpo_metrics or PAPER_METRICS)
    if a.linear_dpo_metrics:
        a.strict = True
    if a.drift and (len(names) < 2 or "base" not in names or a.methods[names.index("base")] != "base"):
        ap.error("--drift requires the unmodified base model named base and at least one comparator")
    if a.n < 0 or a.batch < 1 or a.bootstrap < 1 or not 0 <= a.shard < a.num_shards:
        ap.error("use n >= 0, positive batch and bootstrap counts, and 0 <= shard < num_shards")
    if a.score_batch is not None and a.score_batch < 1:
        ap.error("--score-batch must be positive")
    if len(set(names)) != len(names) or len(set(a.seeds)) != len(a.seeds):
        ap.error("method names and seeds must be unique")
    if a.table_reference is not None and a.table_reference not in names:
        ap.error("--table-reference must name one of the methods")
    metrics = a.scorers.split(",")
    if any(not metric for metric in metrics) or len(set(metrics)) != len(metrics):
        ap.error("--scorers must be a comma-separated list of unique metric names")
    if not a.linear_dpo_metrics.keys() <= set(metrics) or (a.linear_dpo_five and set(metrics) != a.linear_dpo_metrics.keys()):
        ap.error("Linear-DPO profile requires " + ",".join(a.linear_dpo_metrics))
    if a.table_metrics is not None:
        a.table_metrics = a.table_metrics.split(",")
        if (not a.table_reference or a.linear_dpo_metrics or not set(a.table_metrics) <= set(metrics)
                or len(set(a.table_metrics)) != len(a.table_metrics)):
            ap.error("--table-metrics requires --table-reference and distinct values from --scorers")
    if a.report_means and (not a.table_reference or a.linear_dpo_metrics):
        ap.error("--report-means requires Table 2 reporting")
    return a


def method_names(a):
    if a.names:
        assert len(a.names) == len(a.methods)
        return a.names
    return ["base" if m == "base" else "_".join(m.rstrip("/").split("/")[-3:]) for m in a.methods]


def load_eval_prompts(a):
    items = []
    for spec in [x for x in a.prompts.split(",") if x]:
        ps = load_named(spec)
        tag = os.path.splitext(os.path.basename(spec))[0]
        if a.n:
            idx = list(range(len(ps)))
            random.Random(0).shuffle(idx)
            ps = [ps[i] for i in sorted(idx[: a.n])]
        items += [(tag, p) for p in ps]
    if not items:
        raise ValueError("No evaluation prompts were loaded")
    return items


def proto_dir(a):
    return os.path.join(a.out, f"cfg{a.cfg:g}_steps{a.steps}_res{a.resolution}")


def default_encode(pipe, a, device):
    def enc(prompts):
        if getattr(a, "model", None) == flux.MODEL:
            pe, po = flux.encode(pipe, prompts, device, a.max_sequence_length)
            return dict(prompt_embeds=pe, pooled_prompt_embeds=po)
        pe, npe, po, npo = pipe.encode_prompt(prompt=prompts, prompt_2=None, prompt_3=None, device=device,
                                              num_images_per_prompt=1, do_classifier_free_guidance=a.cfg > 1,
                                              max_sequence_length=a.max_sequence_length)
        kw = dict(prompt_embeds=pe, pooled_prompt_embeds=po)
        if a.cfg > 1:
            kw.update(negative_prompt_embeds=npe, negative_pooled_prompt_embeds=npo)
        return kw
    return enc


def check_cache(path, identity, reader=read_json, *, legacy_manifest=None):
    with FileLock(str(path) + ".lock"):
        if path.exists():
            if reader(path) != identity:
                raise ValueError(f"{path.parent}: evaluation inputs changed; use a new --out or method name")
        else:
            if legacy_manifest is not None and legacy_manifest.exists():
                raise ValueError(f"{path.parent}: existing cache has no model identity; use a new --out")
            write_json(path, identity)


def read_protocol(path):
    identity = read_json(path)
    identity.pop("scorers", None)  # Older manifests included metrics in the rendering cache key.
    return identity


def protocol_identity(a, items):
    identity = dict(model=checkpoint_identity(a.model, a.revision), seeds=a.seeds, num_shards=a.num_shards,
                    sequence_length=a.max_sequence_length, torch=str(torch.__version__),
                    prompts_sha256=hashlib.sha256(json.dumps(items).encode()).hexdigest())
    if a.precision != "bf16":
        identity["precision"] = a.precision
    return identity


def write_score_rows(path, records):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            for key in sorted(records):
                f.write(json.dumps(records[key]) + "\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def image_path(odir, i, seed):
    return odir / f"{i:05d}_{seed}.png"


def load_images(paths):
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return images


def drift_image_identity(odir, jobs, scorer_identity):
    images = []
    for i, seed in jobs:
        stat = image_path(odir, i, seed).stat()
        images.append((i, seed, stat.st_size, stat.st_mtime_ns))
    return hashlib.sha256(json.dumps([scorer_identity, images]).encode()).hexdigest()


def read_drift_features(path, identity):
    if not path.exists():
        return None
    with np.load(path) as cache:
        if cache["identity"].item() == identity:
            return cache["features"]
    return None


def write_drift_features(path, identity, features):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            np.savez(f, identity=identity, features=features)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def cache_drift_features(a, root, names, jobs, device):
    from pv01.rewards import CLIPImageFeatures

    if not jobs:
        return
    embedder = None
    batch = a.score_batch or a.batch
    for name in names:
        odir = root / name
        path = odir / f"clip_image_features.shard{a.shard}.npz"
        with FileLock(str(path) + ".lock"):
            identity = drift_image_identity(odir, jobs, CLIPImageFeatures.cache_identity)
            if read_drift_features(path, identity) is not None:
                continue
            if embedder is None:
                embedder = CLIPImageFeatures(device)
            features = []
            for c in range(0, len(jobs), batch):
                chunk = jobs[c:c + batch]
                ims = load_images([image_path(odir, i, seed) for i, seed in chunk])
                values = np.asarray(embedder(ims), dtype=np.float32)
                if values.ndim != 2 or values.shape[0] != len(chunk) or not np.isfinite(values).all():
                    raise RuntimeError(f"Invalid CLIP image embeddings in {odir}")
                magnitudes = np.linalg.norm(values, axis=1, keepdims=True)
                if not np.all(np.isfinite(magnitudes) & (magnitudes > 0)):
                    raise RuntimeError(f"Invalid CLIP image embedding norms in {odir}")
                features.append(values / magnitudes)
            write_drift_features(path, identity, np.concatenate(features))
            print(f"[{name}/clip_image_features] {len(jobs)} images embedded", flush=True)


def paired_drift(a, root, names, items):
    from pv01.rewards import CLIPImageFeatures

    distances = {name: {} for name in names if name != "base"}
    for shard in range(a.num_shards):
        jobs = shard_jobs(a, items, shard)
        if not jobs:
            continue
        features = {}
        for name in names:
            odir = root / name
            path = odir / f"clip_image_features.shard{shard}.npz"
            identity = drift_image_identity(odir, jobs, CLIPImageFeatures.cache_identity)
            values = read_drift_features(path, identity)
            if values is None or values.ndim != 2 or len(values) != len(jobs) or not np.isfinite(values).all():
                raise ValueError(f"{path}: missing, stale or invalid CLIP image embeddings; run evaluation with --drift")
            features[name] = values
        for name in distances:
            if features[name].shape != features["base"].shape:
                raise ValueError(f"{name}: CLIP image embedding shape differs from base")
            cosines = np.sum(features[name] * features["base"], axis=1, dtype=np.float64)
            distances[name].update(zip(jobs, 1 - np.clip(cosines, -1.0, 1.0)))
    return distances


def shard_jobs(a, items, shard):
    return [(i, s) for i in range(len(items)) for s in a.seeds if i % a.num_shards == shard]


def score_cached_images(a, scorers, device, items, jobs, pending):
    names = a.scorers.split(",") if scorers is None else list(scorers)
    batch = a.score_batch or a.batch
    for metric in names:
        work = []
        for odir, score_file, records, _, _, method in pending:
            missing = [job for job in jobs if metric not in records.get(job, {})]
            if missing:
                work.append((odir, score_file, records, method, missing))
        if not work:
            continue

        scorer = (build_scorers([metric], device, required=[metric] if a.strict else ()).get(metric)
                  if scorers is None else scorers[metric])
        if scorer is None:
            continue
        score_paths = getattr(scorer, "score_paths", None)
        try:
            for odir, score_file, records, method, missing in work:
                for c in range(0, len(missing), batch):
                    chunk = missing[c:c + batch]
                    paths = [image_path(odir, i, s) for i, s in chunk]
                    prompts = [items[i][1] for i, _ in chunk]
                    scores = (score_paths([str(path) for path in paths], prompts) if score_paths is not None
                              else scorer(load_images(paths), prompts))
                    scores = np.asarray(scores, dtype=np.float64)
                    if scores.shape != (len(chunk),) or not np.isfinite(scores).all():
                        raise RuntimeError(f"Invalid {metric} scores in {odir}")
                    for (i, s), score in zip(chunk, scores):
                        row = records.setdefault((i, s), {"i": i, "s": s, "set": items[i][0]})
                        row[metric] = float(score)
                    done = min(c + batch, len(missing))
                    if (c // batch + 1) % 100 == 0 or done == len(missing):
                        write_score_rows(score_file, records)
                        print(f"[{method}/{metric}] {done}/{len(missing)} images scored", flush=True)
        finally:
            if hasattr(scorer, "close"):
                scorer.close()
        del scorer, score_paths
        if scorers is None and torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


def generate_and_score(a, pipe=None, scorers=None, device=None, encode_fn=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.require_cuda and torch.device(device).type != "cuda":
        raise RuntimeError("Evaluation requires CUDA")
    items = load_eval_prompts(a)
    root = Path(proto_dir(a))
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = root / "protocol.json"
    prompts_path = root / "prompts.json"
    check_cache(protocol_path, protocol_identity(a, items), reader=read_protocol, legacy_manifest=prompts_path)
    write_json(prompts_path, items)
    owns_pipe = pipe is None
    jobs = shard_jobs(a, items, a.shard)
    pending = []
    for spec, name in zip(a.methods, method_names(a)):
        odir = root / name
        odir.mkdir(exist_ok=True)
        check_cache(odir / "checkpoint.json", checkpoint_identity(spec))
        todo = [(i, s) for i, s in jobs if not image_path(odir, i, s).exists()]
        if a.score_only and todo:
            raise FileNotFoundError(f"--score-only: {name} is missing {len(todo)} cached images in {odir}")
        score_file = odir / f"scores.shard{a.shard}.jsonl"
        records = {}
        if score_file.exists():
            with open(score_file, encoding="utf-8") as f:
                for row in map(json.loads, f):
                    records[row["i"], row["s"]] = row
        invalidated = set(todo).intersection(records)
        if invalidated:
            for key in invalidated:
                del records[key]
            write_score_rows(score_file, records)
        pending.append((odir, score_file, records, todo, spec, name))

    render = any(todo for _, _, _, todo, _, _ in pending)
    if render:
        if pipe is None:
            pipe = load_pipeline(a.model, a.revision, device, dtype=torch.float16 if a.precision == "fp16" else torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)
        encode_fn = encode_fn or default_encode(pipe, a, device)
        base_tr = pipe.transformer
        dtype = next(base_tr.parameters()).dtype
        shape = latent_shape(a.resolution)

    for odir, _, _, todo, spec, name in pending:
        if todo:
            pipe.transformer = base_tr
            if hasattr(pipe, "unload_lora_weights"):
                pipe.unload_lora_weights()
            if spec != "base":
                if os.path.exists(os.path.join(spec, "config.json")):          # full fine-tune
                    from diffusers import SD3Transformer2DModel
                    if owns_pipe:
                        base_tr.to("cpu")
                    pipe.transformer = SD3Transformer2DModel.from_pretrained(spec, torch_dtype=dtype).to(device)
                else:
                    base_tr.to(device)
                    pipe.load_lora_weights(spec, **local_lora_kwargs(spec))
            else:
                base_tr.to(device)
            for c in range(0, len(todo), a.batch):
                chunk = todo[c:c + a.batch]
                lat = make_noise_batch([EVAL_SEED0 + 1000 * i + s for i, s in chunk], shape, dtype).to(device)
                if a.model == flux.MODEL:
                    lat = flux.pack(lat)
                with torch.no_grad():
                    kw = encode_fn([items[i][1] for i, _ in chunk])
                    ims = pipe(latents=lat, num_inference_steps=a.steps, guidance_scale=a.cfg,
                               height=a.resolution, width=a.resolution, **kw).images
                for (i, s), im in zip(chunk, ims):
                    path = image_path(odir, i, s)
                    tmp = path.with_suffix(".tmp")
                    im.save(tmp, format="PNG")
                    os.replace(tmp, path)
                print(f"[{name}] {min(c + a.batch, len(todo))}/{len(todo)} images", flush=True)
    if render:
        pipe.transformer = base_tr
        if owns_pipe:
            del pipe, base_tr, encode_fn
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    score_cached_images(a, scorers, device, items, jobs, pending)
    if a.drift:
        cache_drift_features(a, root, method_names(a), jobs, device)


def win_rate(a_scores, b_scores):
    return float(np.mean((a_scores > b_scores) + 0.5 * (a_scores == b_scores)))


def model_labels(a):
    labels = {"pnapo": "PNAPO", "flowratio": "FlowRatio", "flowratio_v02": "FlowRatio v0.2", "v02": "FlowRatio v0.2",
              "flowratio_v03": "FlowRatio v0.3", "v03": "FlowRatio v0.3", "flowratio_v04": "FlowRatio v0.4",
              "flowratio_v031": "FlowRatio v0.3.1",
              "flowratio_v032": "FlowRatio v0.3.2",
              "flowratio_v033": "FlowRatio v0.3.3",
              "v031_690": "FlowRatio v0.3.1 (step 690)", "v031_1150": "FlowRatio v0.3.1 (step 1150)",
              "flowratio_v03_1ep": "FlowRatio v0.3 (~1 epoch)",
              "flowratio_v03_3ep": "FlowRatio v0.3 (3 epochs)", "flowratio_v03_5ep": "FlowRatio v0.3 (5 epochs)"}
    if Path(a.model).name == "stable-diffusion-3-medium-diffusers":
        labels["base"] = "SD3-M"
    elif a.model == flux.MODEL:
        labels["base"] = "FLUX.1-dev"
    return labels


def table_lines(a, out, sets, names):
    reference = a.table_reference
    method_labels = model_labels(a)
    reference_label = method_labels.get(reference, reference)
    metrics = a.table_metrics or [metric for metric in PAPER_METRICS if metric in out["metrics"]]
    if a.table_metrics is None:
        metrics.extend(metric for metric in out["metrics"] if metric not in PAPER_METRICS)
    formats = {metric: TABLE_DISPLAY_METRICS.get(metric, (metric, 1, 3)) for metric in out["metrics"]}
    labels = [formats[metric][0] for metric in metrics]
    columns = ["Method"] + [f"{label} {field}" for label in labels for field in ("Score", "WR")]
    section = [
        "## Table 2 comparison",
        "",
        f"Score is the median. WR is the percentage of paired comparisons won by `{reference_label}` "
        "against the row method, with ties counted as half a win.",
        "",
    ]
    scaled = [label for label, scale, _ in formats.values() if scale == 100]
    if scaled:
        section.extend([f"The score tables display {', '.join(scaled)} on the ×100 scale.", ""])
    if a.report_means:
        section.extend([f"Images use {a.resolution} × {a.resolution} pixels, CFG {a.cfg:g}, {a.steps} steps, "
                        f"{a.precision.upper()} and text length {a.max_sequence_length}.", ""])
    for st in sets:
        label = "OPDv1" if st.startswith("opdv1") else "HPDv2" if st.startswith("hpdv2") else st
        section += [f"### {label} ({out['prompt_counts'][st]:,} prompts)", "",
                    "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for name in names:
            row = [method_labels.get(name, name)]
            for metric in metrics:
                _, scale, digits = formats[metric]
                values = out["median"][st]
                median = values[name][metric]
                score = f"{median * scale:.{digits}f}"
                if median == max(v[metric] for v in values.values()):
                    score = f"**{score}**"
                wr = "—"
                if name != reference:
                    rates = out["win_rate"][st]
                    direct = rates.get(f"{reference} vs {name}")
                    rate = direct[metric]["wr"] if direct is not None else 1 - rates[f"{name} vs {reference}"][metric]["wr"]
                    wr = f"{100 * rate:.1f}%"
                row.extend((score, wr))
            section.append("| " + " | ".join(row) + " |")
        section.append("")
        if a.report_means:
            columns = ["Method", *(metric[0] for metric in formats.values())]
            section.extend(["#### Mean scores", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
            for name in names:
                means = out["mean"][st][name]
                cells = [f"{means[metric] * scale:.{digits}f}" for metric, (_, scale, digits) in formats.items()]
                section.append("| " + " | ".join([method_labels.get(name, name), *cells]) + " |")
            section.append("")
    return section


def strict_win_counts(reference_scores, comparator_scores):
    wins = int(np.count_nonzero(reference_scores > comparator_scores))
    ties = int(np.count_nonzero(reference_scores == comparator_scores))
    n = len(reference_scores)
    return dict(wins=wins, ties=ties, n=n, wr=wins / n)


def linear_dpo_lines(a, out, sets, names):
    labels = model_labels(a)
    report = out["linear_dpo"]
    reference = report["reference"]
    metrics = list(report["metrics"])
    columns = " | ".join(report["metrics"].values())
    mean_columns = " | ".join(
        f"{label} ×{LINEAR_DPO_DISPLAY_SCALES[metric][0]}" if metric in LINEAR_DPO_DISPLAY_SCALES else label
        for metric, label in report["metrics"].items()
    )
    separator = "|---|" + "---|" * len(metrics)
    lines = [
        "## Linear-DPO metrics", "",
        f"Images use {a.resolution} × {a.resolution} pixels, CFG {a.cfg:g}, {a.steps} steps, "
        f"{a.precision.upper()}, text length {a.max_sequence_length}, and shared per-prompt noise.", "",
        "The table displays PickScore as cosine similarity ×100. The JSON report retains the raw cosine. "
        "ImageReward is the signed score returned by ImageReward v1.0.", "",
    ]
    for st in sets:
        lines += [f"### {st} mean scores ({out['prompt_counts'][st]:,} prompts)", "", f"| Method | {mean_columns} |", separator]
        for name in names:
            means = out["mean"][st][name]
            cells = []
            for metric in metrics:
                scale, digits = LINEAR_DPO_DISPLAY_SCALES.get(metric, (1, 4))
                cells.append(f"{means[metric] * scale:.{digits}f}")
            lines.append("| " + " | ".join([labels.get(name, name), *cells]) + " |")
        lines.extend(["", f"### {labels.get(reference, reference)} wins against each method", "",
                      "Each cell shows strict wins / paired images, followed by the win rate. Ties add zero wins.", "",
                      f"| Comparator | {columns} |", separator])
        for name, counts in report["wins"][st].items():
            cells = [f"{counts[m]['wins']:,}/{counts[m]['n']:,} ({100 * counts[m]['wr']:.1f}%)" for m in metrics]
            lines.append("| " + " | ".join([labels.get(name, name)] + cells) + " |")
        lines.append("")
    return lines


def drift_lines(a, out, sets):
    labels = model_labels(a)
    lines = ["## Image drift from the base model", "",
             f"Drift is the mean paired {DRIFT_METRIC} using the same prompts and noise.", "",
             "| Prompt set | Method | Mean drift |", "|---|---|---|"]
    for st in sets:
        lines.extend(f"| {st} | {labels.get(name, name)} | {value:.6f} |" for name, value in out["drift"][st].items())
    return lines + [""]


def summarize(a):
    root = Path(proto_dir(a))
    names = method_names(a)
    records = {}
    for name in names:
        scores = records[name] = {}
        for file in sorted((root / name).glob("scores.shard*.jsonl")):
            with file.open(encoding="utf-8") as f:
                for row in map(json.loads, f):
                    key = (row["i"], row["s"])
                    if a.strict and key in scores:
                        raise ValueError(f"{name}: duplicate scores for {key} in {file}")
                    scores[key] = row
    common = sorted(set.intersection(*(set(scores) for scores in records.values())))
    if not common:
        raise ValueError("No (prompt, seed) has been scored for every method yet")

    if a.strict or a.drift:
        items = load_eval_prompts(a)
        if read_protocol(root / "protocol.json") != protocol_identity(a, items):
            raise ValueError(f"{root}: cached evaluation protocol differs from the requested summary")
        for name, spec in zip(names, a.methods):
            if read_json(root / name / "checkpoint.json") != checkpoint_identity(spec):
                raise ValueError(f"{name}: checkpoint differs from the cached scores")
    if a.strict:
        expected = {(i, s) for i in range(len(items)) for s in a.seeds}
        metrics = a.scorers.split(",")
        requested = set(metrics)
        for name, scores in records.items():
            if set(scores) != expected or any(
                row["set"] != items[i][0] or not requested.issubset(row)
                or not all(np.isfinite(row[metric]) for metric in metrics)
                for (i, _), row in scores.items()
            ):
                raise ValueError(f"{name}: expected {len(expected)} complete scores for {a.scorers}")
    else:
        candidates = [k for k in records[names[0]][common[0]] if k not in ("i", "s", "set")]
        metrics = [m for m in candidates if all(m in scores[k] for scores in records.values() for k in common)]
        if not metrics:
            raise ValueError("No metric is present in every compared score record")

    benchmarks = sorted({records[names[0]][k]["set"] for k in common})
    sets = benchmarks if "all" in benchmarks else benchmarks + ["all"]
    rng = np.random.default_rng(0)
    out = {"n_images_per_method": len(common), "metrics": metrics, "prompt_counts": {},
           "median": {}, "mean": {}, "win_rate": {}}
    merged_fields = ["prompt_counts", "median", "mean", "win_rate"]
    if a.linear_dpo_metrics:
        reference = a.table_reference or ("base" if "base" in names else names[0])
        render = dict(resolution=a.resolution, cfg=a.cfg, steps=a.steps, precision=a.precision,
                      max_sequence_length=a.max_sequence_length, seeds=a.seeds, noise="shared per prompt and seed")
        out["linear_dpo"] = dict(reference=reference, metrics=a.linear_dpo_metrics, render=render, wins={},
                                 display_scales={name: scale for name, (scale, _) in LINEAR_DPO_DISPLAY_SCALES.items()})
    if a.drift:
        distances = paired_drift(a, root, names, items)
        out["drift_metric"] = DRIFT_METRIC
        out["drift"] = {}
        merged_fields.append("drift")
    pairs = [(x, "base") for x in names if x != "base" and "base" in names]
    pairs += [(x, y) for ii, x in enumerate(names) for y in names[ii + 1:] if "base" not in (x, y)]
    for st in sets:
        if st == "all" and len(benchmarks) == 1 and benchmarks[0] != "all":
            for field in merged_fields:
                out[field][st] = out[field][benchmarks[0]]
            if a.linear_dpo_metrics:
                wins = out["linear_dpo"]["wins"]
                wins[st] = wins[benchmarks[0]]
            continue
        keys = [k for k in common if st == "all" or records[names[0]][k]["set"] == st]
        prompts, starts, counts = np.unique([i for i, _ in keys], return_index=True, return_counts=True)
        out["prompt_counts"][st] = len(prompts)
        arr = {n: {m: np.array([records[n][k][m] for k in keys]) for m in metrics} for n in names}
        out["median"][st] = {n: {m: float(np.median(arr[n][m])) for m in metrics} for n in names}
        out["mean"][st] = {n: {m: float(np.mean(arr[n][m])) for m in metrics} for n in names}
        if a.linear_dpo_metrics:
            out["linear_dpo"]["wins"][st] = {
                name: {m: strict_win_counts(arr[reference][m], arr[name][m]) for m in a.linear_dpo_metrics}
                for name in names if name != reference
            }
        if a.drift:
            out["drift"][st] = {name: float(np.mean([values[k] for k in keys])) for name, values in distances.items()}
        boots = rng.integers(len(prompts), size=(a.bootstrap, len(prompts)), dtype=np.int32)
        sample_sizes = counts[boots].sum(axis=1)
        out["win_rate"][st] = {}
        for x, y in pairs:
            res = {}
            for m in metrics:
                ax, ay = arr[x][m], arr[y][m]
                wins = (ax > ay) + 0.5 * (ax == ay)
                prompt_wins = np.add.reduceat(wins, starts)
                bs = prompt_wins[boots].sum(axis=1) / sample_sizes
                res[m] = dict(wr=win_rate(ax, ay), ci=np.quantile(bs, [0.025, 0.975]).tolist())
            out["win_rate"][st][f"{x} vs {y}"] = res
    if a.table_reference:
        out["table_reference"] = a.table_reference
    write_json(root / "summary.json", out)
    lines = [f"# Evaluation report ({len(common):,} images per method)", ""]
    if a.linear_dpo_metrics:
        lines.extend(linear_dpo_lines(a, out, benchmarks, names))
    elif a.table_reference:
        lines.extend(table_lines(a, out, benchmarks, names))
    if a.drift:
        lines.extend(drift_lines(a, out, benchmarks))
    for st in sets:
        if st == "all" and len(benchmarks) == 1 and benchmarks[0] != "all":
            continue
        lines += [f"## {st} raw median scores", "", "| method | " + " | ".join(metrics) + " |",
                  "|---|" + "---|" * len(metrics)]
        lines += [f"| {n} | " + " | ".join(f"{out['median'][st][n][m]:.4g}" for m in metrics) + " |" for n in names]
        lines += ["", f"## {st} paired win rates with 95% confidence intervals", "",
                  "Ties count as half a win in these bootstrap estimates.", "", "| pair | " + " | ".join(metrics) + " |",
                  "|---|" + "---|" * len(metrics)]
        for pr, res in out["win_rate"][st].items():
            lines.append(f"| {pr} | " + " | ".join(f"{100 * res[m]['wr']:.1f} [{100 * res[m]['ci'][0]:.1f}, "
                                                   f"{100 * res[m]['ci'][1]:.1f}]" for m in metrics) + " |")
        lines.append("")
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return out


if __name__ == "__main__":
    args = parse()
    if not args.summarize:
        generate_and_score(args)
    if args.summarize or args.num_shards == 1:
        summarize(args)
