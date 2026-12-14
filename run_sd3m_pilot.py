"""Run a paired PNAPO / FlowRatio pilot on one node with CUDA GPUs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
from shutil import copyfile
import subprocess
import sys
import time

from pv01.artifacts import read_json, write_json


MODEL = "stabilityai/stable-diffusion-3-medium-diffusers"
REVISION = "ea42f8cef0f178587cf766dc8129abd379c90671"
BENCHMARKS = ("hpdv2", "opdv1")
EVAL_METRICS = ("pickscore", "hpsv2", "imagereward", "aesthetic", "clip")
REPO = Path(__file__).resolve().parent


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("runs/sd3m_pilot_5k"))
    ap.add_argument("--images", type=int, default=5000, help="training images (two per prompt)")
    ap.add_argument("--gpus", type=int, default=None, help="number of visible GPUs to use; default: all")
    ap.add_argument("--revision", default=REVISION, help="SD3 Medium checkpoint revision shared by all stages")
    ap.add_argument("--stage", choices=("all", "prompts", "pairs", "fit", "train", "eval"), default="all",
                    help="fit produces pairs and trains, without running evaluation")
    ap.add_argument("--dry-run", action="store_true", help="print commands without accessing GPUs or writing artifacts")
    ap.add_argument("--prepared-from", type=Path, help="use a subset of prompts from an existing run (e.g. for smoke testing)")
    ap.add_argument("--prompt-pool", type=int, default=25000)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--gen-steps", type=int, default=28)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--gen-batch", type=int, default=4)
    ap.add_argument("--eval-batch", type=int, default=2)
    ap.add_argument("--previews-only", action="store_true", help="save 8 PNG pairs per shard, plus all training latents")
    ap.add_argument("--train-steps", type=int, default=300)
    ap.add_argument("--grad-accum", type=int, default=None, help="default: approximately 16 pairs per update")
    ap.add_argument("--finetune", choices=("lora", "full"), default="lora")
    ap.add_argument("--flowratio", choices=("v01", "v01_dyn"), default="v01")
    ap.add_argument("--eval-per-set", type=int, default=100, help="prompts per benchmark, or 0 for all")
    ap.add_argument("--eval-sets", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    ap.add_argument("--eval-scorers", default="hpsv2,pickscore",
                    help=f"comma-separated metrics from {','.join(EVAL_METRICS)}")
    ap.add_argument("--eval-subdir", default="eval", help="evaluation output directory name under --out")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.images < 4 or a.images % 2 or a.prompt_pool < a.images // 2:
        ap.error("--images must be even and at least 4, and --prompt-pool must cover all prompts")
    if (a.resolution < 16 or a.resolution % 16 or a.gen_batch < 2 or
            min(a.gen_steps, a.eval_steps, a.eval_batch, a.train_steps) < 1):
        ap.error("Use a positive step and batch count, a generation batch at least 2, and resolution divisible by 16")
    scorers = a.eval_scorers.split(",")
    if a.eval_per_set < 0 or len(set(a.eval_sets)) != len(a.eval_sets):
        ap.error("--eval-per-set must be nonnegative and --eval-sets must not contain duplicates")
    if len(set(scorers)) != len(scorers) or not set(scorers).issubset(EVAL_METRICS):
        ap.error(f"--eval-scorers must be a list of distinct metrics from {','.join(EVAL_METRICS)}")
    if not a.eval_subdir or a.eval_subdir in (".", "..") or any(c in a.eval_subdir for c in "/\\:"):
        ap.error("--eval-subdir must be a directory name under --out")
    if any(v is not None and v < 1 for v in (a.gpus, a.grad_accum)) or (a.lr is not None and a.lr <= 0):
        ap.error("--gpus, --grad-accum and --lr must be positive")
    a.out = a.out.resolve()
    if a.prepared_from is not None:
        a.prepared_from = a.prepared_from.resolve()
        if a.prepared_from == a.out:
            ap.error("--prepared-from must refer to a different run")
    if "," in str(a.out):
        ap.error("--out must not contain commas")
    return a


def gpu_ids(requested):
    import torch

    count = torch.cuda.device_count()
    if count == 0 or (requested is not None and requested > count):
        raise RuntimeError(f"Found {count} CUDA GPUs in PyTorch; this pilot needs CUDA and will not run on CPU")
    count = requested or count
    if count > 1 and not torch.distributed.is_nccl_available():
        raise RuntimeError("Multi-GPU training needs a PyTorch build with NCCL; use one GPU or run on Linux")
    for i in range(count):
        if torch.cuda.get_device_capability(i)[0] < 8:
            raise RuntimeError(f"{torch.cuda.get_device_name(i)} lacks native BF16 required by the pilot")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    return mask.split(",")[:count] if mask is not None else [str(i) for i in range(count)]


def run_processes(a, label, commands, masks):
    children = []
    try:
        for i, (args, devices) in enumerate(zip(commands, masks)):
            cmd = [sys.executable, "-u", *map(str, args)]
            if a.dry_run:
                print(f"[CUDA_VISIBLE_DEVICES={devices}] {shlex.join(cmd)}")
                continue
            log = a.out / "logs" / f"{label}_{i:02d}.log"
            print(f"{label} GPU(s) {devices} → {log}", flush=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, PYTHONUTF8="1")
            with log.open("ab") as f:
                proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
            children.append((proc, log))
        while children:
            for proc, log in children:
                code = proc.poll()
                if code not in (None, 0):
                    detail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-16:])
                    raise RuntimeError(f"{label} exited with code {code}. Log: {log}\n{detail}")
            children = [(proc, log) for proc, log in children if proc.poll() is None]
            if children:
                time.sleep(0.5)
    finally:
        for proc, _ in children:
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in children:
            proc.wait()


def cache_benchmarks(paths):
    from pv01.prompts import key, load_named, normalize

    seen = set()
    for name, path in zip(BENCHMARKS, paths):
        if path.exists():
            seen.update(key(p) for p in path.read_text(encoding="utf-8").splitlines())
            continue
        prompts = []
        for raw in load_named(name):
            prompt = normalize(raw)
            k = key(prompt)
            if prompt and k not in seen:
                seen.add(k)
                prompts.append(prompt)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(f"{p}\n" for p in prompts), encoding="utf-8")
        tmp.replace(path)


def reuse_prompts(source, path, benchmarks, count):
    if not path.exists():
        with (source / path.name).open(encoding="utf-8") as f:
            rows = [line for _, line in zip(range(count), f)]
        if len(rows) != count:
            raise ValueError(f"{source}: fewer than {count} prepared training prompts")
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(rows), encoding="utf-8")
        tmp.replace(path)
    for benchmark in benchmarks:
        if not benchmark.exists():
            tmp = benchmark.with_suffix(".tmp")
            copyfile(source / benchmark.name, tmp)
            tmp.replace(benchmark)


def check_prompts(a, prompt_file, benchmarks):
    from pv01.prompts import key, load_prompt_file

    prompts = load_prompt_file(str(prompt_file))
    keys = {key(p) for p in prompts}
    if len(prompts) != a.images // 2 or len(keys) != len(prompts):
        raise ValueError(f"{prompt_file}: expected {a.images // 2} unique prompts")
    for path in benchmarks:
        test = {key(p) for p in load_prompt_file(str(path))}
        minimum = max(1, a.eval_per_set) if path.stem in a.eval_sets else 1
        if len(test) < minimum or keys.intersection(test):
            raise ValueError(f"{path}: too few held-out prompts or overlap with train prompts")


def check_pairs(a, pairs, n_gpu):
    n = a.images // 2
    for i in range(n_gpu):
        shard = pairs / f"shard_{i:02d}"
        info = read_json(shard / "info.json")
        progress = read_json(shard / "progress.json")
        expected = len(range(i, n, n_gpu))
        if (not info.get("complete") or info["n"] != expected or progress["done"] != expected or
                info["k"] != 2 or info["model"] != MODEL or info.get("revision") != a.revision):
            raise ValueError(f"{shard}: incomplete or inconsistent generation; run the pairs stage")
        if not a.previews_only and len(list(shard.glob("*_[wl].png"))) != 2 * expected:
            raise ValueError(f"{shard}: expected {2 * expected} decoded PNGs")


def train_group(a, devices, pairs, model_args, methods):
    group = "joint" if len(methods) > 1 else methods[0]
    group_dir = a.out / "train" / group
    complete = group_dir / "complete.json"
    if not a.dry_run and complete.exists():
        trained = {m: a.out / p for m, p in read_json(complete).items()}
        check_checkpoints(a, trained)
        return trained
    if a.stage == "eval" and not a.dry_run:
        raise ValueError(f"{group_dir}: finish training before evaluation")
    attempt = group_dir / "attempt_00"
    if not a.dry_run:
        group_dir.mkdir(parents=True, exist_ok=True)
        attempt = group_dir / f"attempt_{len(list(group_dir.glob('attempt_*'))):02d}"
        attempt.mkdir()
    lr = a.lr if a.lr is not None else (1e-6 if a.finetune == "full" else 3e-5)
    world = len(devices)
    prefix = ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(world)] if world > 1 else []
    command = [
        *prefix, "train.py", *model_args, "--data", pairs / "shard_*", "--out", attempt,
        "--methods", ",".join(methods), "--finetune", a.finetune, "--lr", lr, "--seed", a.seed, "--beta", 5000,
        "--max_steps", a.train_steps, "--warmup", max(1, a.train_steps // 4), "--n1", a.train_steps // 2,
        "--n2", a.train_steps, "--batch_pairs", 1, "--grad_accum", a.grad_accum, "--gradient_checkpointing",
        "--val_every", a.train_steps, "--log_every", min(10, a.train_steps), "--val_pairs", 16,
        "--val_batch_pairs", 1, "--num_workers", 0, "--save_every", 0,
    ]
    run_processes(a, f"train_{group}_{attempt.name}", [command], [",".join(devices)])
    trained = {m: attempt / m / "final" for m in methods}
    if not a.dry_run:
        check_checkpoints(a, trained)
        write_json(complete, {m: str(p.relative_to(a.out)) for m, p in trained.items()})
    return trained


def check_checkpoints(a, paths):
    for path in paths.values():
        if a.finetune == "lora":
            ready = (path / "pytorch_lora_weights.safetensors").is_file()
        else:
            ready = (path / "config.json").is_file() and any(path.glob("*.safetensors"))
        if not ready:
            raise ValueError(f"{path}: missing final weights")


def run_pipeline(a, devices):
    n_gpu = len(devices)
    n = a.images // 2
    if n_gpu > n:
        raise ValueError("Use no more GPUs than the number of training prompts")
    if a.stage in ("all", "eval") and a.eval_per_set and n_gpu > a.eval_per_set * len(a.eval_sets):
        raise ValueError("Use no more GPUs than the number of evaluation prompts")
    a.grad_accum = a.grad_accum or max(1, round(16 / n_gpu))
    if not a.dry_run:
        config = {k: v for k, v in vars(a).items()
                  if k not in ("out", "stage", "dry_run", "gpus", "prepared_from") and not k.startswith("eval_")}
        config.update(model=MODEL, gpus=n_gpu)
        if a.prepared_from is not None:
            config["prepared_from"] = str(a.prepared_from)
        a.out.mkdir(parents=True, exist_ok=True)
        manifest = a.out / "run.json"
        if manifest.exists():
            existing = {k: v for k, v in read_json(manifest).items() if not k.startswith("eval_")}
            if existing != config:
                raise ValueError(f"{a.out}: run configuration changed; use a new --out")
        else:
            if any(p.name != ".pilot.lock" for p in a.out.iterdir()):
                raise ValueError(f"{a.out}: expected an empty directory for a new run")
            write_json(manifest, config)
        (a.out / "logs").mkdir(exist_ok=True)
    prompts = a.out / "train_prompts.jsonl"
    benchmarks = [a.out / f"{s}.txt" for s in BENCHMARKS]
    held_out = ",".join(map(str, benchmarks))
    eval_prompts = ",".join(str(a.out / f"{name}.txt") for name in a.eval_sets)
    model_args = ["--model", MODEL, "--revision", a.revision, "--require_cuda"]
    pairs = a.out / "pairs"

    if a.stage in ("all", "prompts", "fit"):
        if not a.dry_run:
            if a.prepared_from is None:
                cache_benchmarks(benchmarks)
            else:
                reuse_prompts(a.prepared_from, prompts, benchmarks, n)
        if a.prepared_from is None and (a.dry_run or not prompts.exists()):
            clusters = min(100, n)
            command = ["prepare_prompts.py", "--source", "diffusiondb", "--n_target", n, "--clusters", clusters,
                       "--per_cluster", (n + clusters - 1) // clusters, "--pool", a.prompt_pool, "--exclude", held_out,
                       "--seed", a.seed, "--require_cuda", "--require_count", "--out", prompts]
            run_processes(a, "prompts", [command], devices[:1])
    if not a.dry_run:
        check_prompts(a, prompts, benchmarks)

    if a.stage in ("all", "pairs", "fit"):
        command = ["gen_pairs.py", *model_args, "--prompts", prompts, "--n_prompts", n, "--k", 2, "--cfg", 1,
                   "--steps", a.gen_steps, "--resolution", a.resolution, "--batch_images", a.gen_batch,
                   "--text_batch", 8, "--vae_batch", min(4, a.gen_batch), "--label_reward", "hpsv2",
                   "--base_seed", a.seed, "--save_png_first", 8 if a.previews_only else n,
                   "--out", pairs, "--num_shards", n_gpu]
        run_processes(a, "pairs", [command + ["--shard", i] for i in range(n_gpu)], devices)
        if not a.dry_run:
            check_pairs(a, pairs, n_gpu)
        run_processes(a, "inspect", [["inspect_pairs.py", "--data", pairs / "shard_*"]], devices[:1])
    if a.stage in ("prompts", "pairs"):
        return
    if not a.dry_run and a.stage != "eval":
        check_pairs(a, pairs, n_gpu)
    methods = ["pnapo", a.flowratio]
    groups = [methods] if a.finetune == "lora" else [[m] for m in methods]
    trained = {}
    for group in groups:
        trained.update(train_group(a, devices, pairs, model_args, group))
    if a.stage in ("train", "fit"):
        return

    output = a.out / a.eval_subdir
    command = ["eval.py", *model_args, "--prompts", eval_prompts, "--n", a.eval_per_set, "--seeds", 0,
               "--methods", "base", trained[a.flowratio], trained["pnapo"], "--names", "base", "flowratio", "pnapo",
               "--cfg", 1, "--steps", a.eval_steps, "--resolution", a.resolution, "--max_sequence_length", 128,
               "--batch", a.eval_batch, "--scorers", a.eval_scorers, "--table-reference", "pnapo",
               "--strict", "--out", output]
    run_processes(a, "eval", [command + ["--num_shards", n_gpu, "--shard", i] for i in range(n_gpu)], devices)
    if n_gpu > 1:
        run_processes(a, "summary", [command + ["--num_shards", n_gpu, "--summarize"]], devices[:1])
    print(f"Summary: {output / f'cfg1_steps{a.eval_steps}_res{a.resolution}' / 'summary.md'}")


def run(a):
    if a.dry_run:
        run_pipeline(a, [str(i) for i in range(a.gpus or 1)])
        return
    from filelock import FileLock, Timeout

    devices = gpu_ids(a.gpus)
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(a.out / ".pilot.lock", timeout=0):
            run_pipeline(a, devices)
    except Timeout as exc:
        raise RuntimeError(f"Another pilot process is using {a.out}") from exc


if __name__ == "__main__":
    try:
        run(parse())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
