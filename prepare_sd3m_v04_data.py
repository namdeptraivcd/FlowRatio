"""Freeze a PNAPO-style SD3-M dataset and generate reusable noise-tracked pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

from filelock import FileLock, Timeout

from pv01.artifacts import read_json, write_json
from run_sd3m_pilot import BENCHMARKS, MODEL, REVISION, gpu_ids, run_processes


PAIR_COUNT = 15000
GEN_STEPS = 50
GEN_RESOLUTION = 512
SEQUENCE_LENGTH = 128
DEFAULT_SHARDS = 12
PROMPTS = "train_prompts.jsonl"
DATASET = "dataset.json"
COMPLETE = "dataset-complete.json"
BENCHMARK_COUNTS = {"hpdv2": 3169, "opdv1": 7459}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="persistent v0.4 run directory")
    ap.add_argument("--benchmark-source", type=Path, help="pilot directory with complete hpdv2.txt and opdv1.txt")
    ap.add_argument("--prepared-from", type=Path, help="copy a subset of an existing prompt file for preflight only")
    ap.add_argument("--metadata-parquet", type=Path, help="explicit path to cached DiffusionDB metadata.parquet")
    ap.add_argument("--stage", choices=("all", "prompts", "pairs", "check"), default="all")
    ap.add_argument("--pair-count", type=int, default=PAIR_COUNT)
    ap.add_argument("--prompt-pool", type=int, default=150000)
    ap.add_argument("--num-shards", type=int, default=DEFAULT_SHARDS)
    ap.add_argument("--shard", type=int, help="run only this shard; call --stage check once all are finished")
    ap.add_argument("--gpus", type=int, help="maximum GPUs to use when generating locally on one node")
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.out = a.out.resolve()
    for name in ("benchmark_source", "prepared_from", "metadata_parquet"):
        path = getattr(a, name)
        if path is not None:
            setattr(a, name, path.resolve())
    if a.stage in ("all", "prompts"):
        if not 1 <= a.num_shards <= a.pair_count <= a.prompt_pool:
            ap.error("use 1 <= --num-shards <= --pair-count <= --prompt-pool")
        if a.prepared_from is not None and a.pair_count >= PAIR_COUNT:
            ap.error("--prepared-from is for smaller preflights")
    if a.gen_batch < 2 or a.gen_batch % 2 or a.seed < 0 or (a.gpus is not None and a.gpus < 1):
        ap.error("use a positive even generation batch, nonnegative seed and at least one GPU")
    if a.shard is not None and (a.stage not in ("all", "pairs") or a.shard < 0):
        ap.error("--shard requires the all or pairs stage and a nonnegative shard index")
    if any(ch in str(a.out) for ch in ",[*?"):
        ap.error("--out must be a literal path usable in a comma-separated glob")
    return a


def digest(data):
    return hashlib.sha256(data).hexdigest()


def install_text(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path}: frozen content differs from the source")
        return
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def benchmark_paths(out):
    return {name: out / "benchmarks" / f"{name}.txt" for name in BENCHMARKS}


def benchmark_info(out):
    from pv01.prompts import key, load_prompt_file

    identities, keys = {}, set()
    for name, path in benchmark_paths(out).items():
        prompts = load_prompt_file(str(path))
        unique = {key(prompt) for prompt in prompts}
        if len(prompts) != BENCHMARK_COUNTS[name] or len(unique) != len(prompts) or "" in unique:
            raise ValueError(f"{path}: expected {BENCHMARK_COUNTS[name]} unique held-out prompts")
        keys.update(unique)
        identities[name] = {"count": len(prompts), "sha256": digest(path.read_bytes())}
    return identities, keys


def training_prompts(out, pair_count, held_out):
    from pv01.prompts import key, load_prompt_file

    path = out / PROMPTS
    prompts = load_prompt_file(str(path))
    unique = {key(p) for p in prompts}
    if len(prompts) != pair_count or len(unique) != pair_count or "" in unique:
        raise ValueError(f"{path}: expected {pair_count} unique training prompts")
    if unique & held_out:
        raise ValueError(f"{path}: training prompts overlap a held-out benchmark")
    return prompts, digest(path.read_bytes())


def pair_config(a):
    return {
        "model": MODEL, "revision": REVISION, "lora": "none", "k": 2, "n_prompts": a.pair_count,
        "offset": 0, "cfg": 1.0, "steps": GEN_STEPS, "resolution": GEN_RESOLUTION,
        "max_sequence_length": SEQUENCE_LENGTH, "batch_images": a.gen_batch, "text_batch": 8,
        "vae_batch": min(4, a.gen_batch), "label_reward": "hpsv2", "extra_rewards": "",
        "base_seed": a.seed, "num_shards": a.num_shards, "save_png_first": a.pair_count, "compile": False,
    }


def metadata_source(a):
    if a.metadata_parquet is not None:
        path = a.metadata_parquet
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download("poloclub/diffusiondb", "metadata.parquet", repo_type="dataset"))
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty DiffusionDB metadata at {path}")
    return path


def prepare(a):
    a.out.mkdir(parents=True, exist_ok=True)
    with FileLock(a.out / ".dataset-prompts.lock", timeout=0):
        return _prepare(a)


def _prepare(a):
    config = pair_config(a)
    manifest_file = a.out / DATASET
    # Profiles are frozen independently of GPU allocation; shards can resume on any selected device.
    selection = {
        "prepared_from": str(a.prepared_from) if a.prepared_from is not None else None,
        "seed": a.seed, "pool": a.prompt_pool, "clusters": min(100, a.pair_count),
        "nsfw_max": 0.1, "jaccard_max": 0.8, "cosine_max": 0.8,
    }
    paths = benchmark_paths(a.out)
    if a.benchmark_source:
        (a.out / "benchmarks").mkdir(exist_ok=True)
        for name, path in paths.items():
            install_text(path, (a.benchmark_source / f"{name}.txt").read_bytes())
    elif not all(path.is_file() for path in paths.values()):
        raise ValueError("Provide --benchmark-source with the complete pilot benchmarks")
    benchmarks, held_out = benchmark_info(a.out)
    path = a.out / PROMPTS
    if manifest_file.is_file():
        manifest, prompts = load_frozen(a.out)
        if (manifest["generation"] != config or manifest["selection"] != selection or
                a.metadata_parquet is not None and Path(manifest["source"]["path"]).resolve() != a.metadata_parquet):
            raise ValueError(f"{manifest_file}: dataset configuration changed; use a separate --out")
        return manifest, prompts

    plan_file = a.out / ".prompt-selection.json"
    if a.prepared_from is not None:
        prepared = (a.prepared_from / PROMPTS).read_bytes().splitlines(keepends=True)[:a.pair_count]
        source = {"path": str(a.prepared_from / PROMPTS), "sha256": digest(b"".join(prepared))}
    elif plan_file.is_file():
        source = read_json(plan_file)["source"]
        metadata = Path(source["path"])
        stat = metadata.stat()
        if (a.metadata_parquet is not None and metadata.resolve() != a.metadata_parquet.resolve()) or (
            stat.st_size != source["bytes"] or stat.st_mtime_ns != source["mtime_ns"]
        ):
            raise ValueError(f"{metadata}: source changed since prompt preparation started")
    else:
        metadata = metadata_source(a)
        stat = metadata.stat()
        source = {"path": str(metadata.absolute()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    pending = {"generation": config, "selection": selection, "benchmarks": benchmarks, "source": source}
    if plan_file.exists() and read_json(plan_file) != pending:
        raise ValueError(f"{plan_file}: prompt preparation settings changed; use a separate --out")
    if path.exists() and not plan_file.is_file():
        raise ValueError(f"{path}: existing prompts have no selection provenance")
    if not plan_file.exists():
        write_json(plan_file, pending)
    if a.prepared_from is not None:
        install_text(path, b"".join(prepared))
    elif not path.is_file():
        runner = ["prepare_prompts.py", "--source", "diffusiondb", "--metadata-parquet", source["path"],
                  "--n_target", a.pair_count, "--clusters", selection["clusters"],
                  "--per_cluster", math.ceil(a.pair_count / selection["clusters"]),
                  "--pool", a.prompt_pool, "--exclude", ",".join(str(p) for p in paths.values()),
                  "--seed", a.seed, "--require_cuda", "--require_count", "--out", path]
        (a.out / "logs").mkdir(exist_ok=True)
        run_processes(a, "dataset_prompts", [runner], gpu_ids(1))
    prompts, prompt_digest = training_prompts(a.out, a.pair_count, held_out)
    manifest = {"schema": 1, **pending, "prompts_sha256": prompt_digest}
    write_json(manifest_file, manifest)
    print(f"Frozen {len(prompts):,} training prompts at {path}", flush=True)
    return manifest, prompts


def load_frozen(out):
    path = out / DATASET
    manifest = read_json(path)
    cfg = manifest["generation"]
    if manifest["schema"] != 1 or cfg["model"] != MODEL or cfg["revision"] != REVISION:
        raise ValueError(f"{path}: unsupported dataset or unexpected SD3-M checkpoint")
    benchmarks, held_out = benchmark_info(out)
    prompts, prompt_digest = training_prompts(out, cfg["n_prompts"], held_out)
    if benchmarks != manifest["benchmarks"] or prompt_digest != manifest["prompts_sha256"]:
        raise ValueError(f"{path}: frozen training or benchmark prompts changed")
    return manifest, prompts


def generation_command(out, config, shard):
    command = [
        "gen_pairs.py", "--require_cuda", "--prompts", out / PROMPTS, "--out", out / "pairs",
        "--shard", shard,
    ]
    for name, value in config.items():
        if name == "compile":
            if value:
                command.append("--compile")
        else:
            command.extend((f"--{name}", value))
    return command


def check_shard(out, manifest, prompts, shard):
    """Verify layout, prompt/seed alignment, and stored images before training or rescoring."""
    import numpy as np

    from pv01.noise import image_seed, latent_shape

    cfg = manifest["generation"]
    indices = list(range(shard, len(prompts), cfg["num_shards"]))
    n = len(indices)
    path = out / "pairs" / f"shard_{shard:02d}"
    info = read_json(path / "info.json")
    progress = read_json(path / "progress.json")
    expected_rows = [{"index": index, "prompt": prompts[index]} for index in indices]
    rows_digest = digest(json.dumps(expected_rows).encode())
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


def check_dataset(out, expected_pairs=None):
    """Finalize a reusable dataset only once every shard is complete."""
    out = Path(out).resolve()
    manifest, prompts = load_frozen(out)
    if expected_pairs is not None and len(prompts) != expected_pairs:
        raise ValueError(f"{out}: expected {expected_pairs:,} training pairs")
    count = manifest["generation"]["num_shards"]
    expected_names = [f"shard_{i:02d}" for i in range(count)]
    if sorted(p.name for p in (out / "pairs").glob("shard_*")) != sorted(expected_names):
        raise ValueError(f"{out / 'pairs'}: expected exactly {count} configured shards")
    shards = {name: check_shard(out, manifest, prompts, i) for i, name in enumerate(expected_names)}
    first = next(iter(shards.values()))
    if any(s["t_grid"] != first["t_grid"] or s["torch"] != first["torch"] for s in shards.values()):
        raise ValueError(f"{out}: pair shard timestep grids or PyTorch versions differ")
    complete = {"dataset_sha256": digest((out / DATASET).read_bytes()), "pair_count": len(prompts),
                "image_count": 2 * len(prompts), "shards": shards}
    path = out / COMPLETE
    with FileLock(out / ".dataset-finalize.lock"):
        if path.is_file() and read_json(path) != complete:
            raise ValueError(f"{path}: frozen pair artifacts changed")
        if not path.is_file():
            write_json(path, complete)
    print(f"Verified {len(prompts):,} complete noise-tracked pairs and {2 * len(prompts):,} stored PNGs in {out / 'pairs'}",
          flush=True)
    return manifest


def generate(a, manifest, prompts):
    config = manifest["generation"]
    size = config["num_shards"]
    if a.shard is not None and a.shard >= size:
        raise ValueError(f"Invalid shard {a.shard} for the frozen dataset with {size} shards")
    shards = [a.shard] if a.shard is not None else list(range(size))
    (a.out / "logs").mkdir(exist_ok=True)
    devices = gpu_ids(a.gpus or 1)
    for offset in range(0, len(shards), len(devices)):
        selected = shards[offset:offset + len(devices)]
        # A Slurm array owns one lock per shard and each worker has a distinct log.
        from contextlib import ExitStack

        with ExitStack() as locks:
            for shard in selected:
                locks.enter_context(FileLock(a.out / f".dataset-shard-{shard:02d}.lock", timeout=0))
            commands = [generation_command(a.out, config, shard) for shard in selected]
            run_processes(a, f"dataset_pairs_shard_{selected[0]:02d}", commands, devices[:len(selected)])
            for shard in selected:
                check_shard(a.out, manifest, prompts, shard)
    if a.shard is None:
        check_dataset(a.out)


def main(argv=None):
    a = parse(argv)
    if a.dry_run:
        import shlex

        cfg = pair_config(a)
        if a.stage in ("all", "pairs"):
            command = generation_command(a.out, cfg, a.shard or 0)
            print(shlex.join(map(str, command)))
        print(f"{a.stage}: {cfg['n_prompts']:,} pairs in {cfg['num_shards']} shards at {a.out}")
        return
    if a.stage == "check":
        check_dataset(a.out)
        return
    manifest, prompts = prepare(a) if a.stage in ("all", "prompts") else load_frozen(a.out)
    if a.stage in ("all", "pairs"):
        generate(a, manifest, prompts)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, Timeout) as exc:
        raise SystemExit(str(exc)) from exc
