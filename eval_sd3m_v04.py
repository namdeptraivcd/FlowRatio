"""Evaluate SD3-M, PNAPO, and FlowRatio v0.4 on a frozen OPDv1 subset."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import random
import shlex
import tempfile

from filelock import FileLock, Timeout

from pv01.artifacts import read_json, write_json
from run_sd3m_pilot import MODEL, REVISION


N_SOURCE = 7459
N_EVAL = 2000
PROMPT_SEED = 0
NAMES = ("base", "pnapo", "flowratio_v04")
PAPER_METRICS = ("pickscore", "hpsv2", "imagereward", "aesthetic", "clip_linear_dpo")
SCORERS = (*PAPER_METRICS, "hpsv2_0_fp32")
PROTOCOL = "cfg7_steps50_res512"


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="the canonical full OPDv1 prompt file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pnapo", type=Path, help="PNAPO LoRA checkpoint directory")
    parser.add_argument("--flowratio-v04", type=Path, help="FlowRatio v0.4 LoRA checkpoint directory")
    parser.add_argument("--stage", choices=("prepare", "score", "summarize", "all"), default="all")
    parser.add_argument("--arms", nargs="+", choices=NAMES, help="score only the listed models")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--score-batch", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--count", type=int, default=N_EVAL, help="fewer than 2000 for a smoke test in a distinct --out")
    parser.add_argument("--dry-run", action="store_true", help="validate source and print commands without CUDA or writes")
    args = parser.parse_args(argv)
    args.input, args.out = args.input.resolve(), args.out.resolve()
    if not 0 <= args.shard < args.num_shards <= args.count <= N_EVAL or min(args.batch, args.score_batch) < 1:
        parser.error("require positive batch sizes and 0 <= shard < num_shards <= count <= 2000")
    if args.stage != "score" and (args.arms is not None or args.shard != 0):
        parser.error("--arms and --shard apply to --stage score")
    if args.stage == "all" and args.num_shards != 1:
        parser.error("run --stage score per shard and --stage summarize for multiple shards")
    if args.arms and len(args.arms) != len(set(args.arms)):
        parser.error("--arms must be distinct")
    if args.input.suffix not in (".txt", ".jsonl") or args.input.is_relative_to(args.out) or "," in str(args.out):
        parser.error("use a .txt or .jsonl prompt file outside --out, and an output path without commas")
    return args


def sample_prompts(path, count):
    from pv01.prompts import load_prompt_file, normalize

    prompts = [normalize(prompt) for prompt in load_prompt_file(str(path))]
    keys = {prompt.lower() for prompt in prompts}
    if len(prompts) != N_SOURCE or len(keys) != N_SOURCE or "" in keys:
        raise ValueError(f"{path}: expected {N_SOURCE:,} unique OPDv1 prompts")
    indices = sorted(random.Random(PROMPT_SEED).sample(range(N_SOURCE), N_EVAL))[:count]
    content = "".join(f"{prompts[i]}\n" for i in indices).encode("utf-8")
    source = "".join(f"{prompt}\n" for prompt in prompts).encode("utf-8")
    manifest = dict(dataset="OPDv1", n_source=N_SOURCE, n_prompts=count, sampling_seed=PROMPT_SEED,
                    source_sha256=sha256(source).hexdigest(), selected_sha256=sha256(content).hexdigest(),
                    source_indices=indices)
    return content, manifest


def freeze_prompts(args, content, manifest):
    path = args.out / f"opdv1_{args.count}.txt"
    record = args.out / "prompt_selection.json"
    if record.is_file() and read_json(record) != manifest:
        raise ValueError(f"{record}: frozen prompt selection changed; use a different --out")
    if path.is_file() and path.read_bytes() != content:
        raise ValueError(f"{path}: frozen prompt file was modified")
    if not args.dry_run:
        if not path.is_file():
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=args.out, delete=False) as f:
                    tmp = Path(f.name)
                    f.write(content)
                os.replace(tmp, path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
        if not record.is_file():
            write_json(record, manifest)
    return path


def eval_command(args, prompts, names, *, extra_checkpoints=None, reference="flowratio_v04"):
    checkpoints = {"base": "base", "pnapo": args.pnapo, "flowratio_v04": args.flowratio_v04}
    if extra_checkpoints:
        checkpoints.update(extra_checkpoints)
    methods = []
    for name in names:
        path = checkpoints[name]
        if name != "base":
            if path is None:
                raise ValueError(f"Pass a checkpoint with --{name.replace('_', '-')}")
            path = path.resolve()
            weights = path / "pytorch_lora_weights.safetensors"
            if not args.dry_run and (not weights.is_file() or weights.stat().st_size == 0):
                raise ValueError(f"{path}: expected a nonempty SD3-M LoRA checkpoint")
        methods.append(str(path))
    if len(set(methods)) != len(methods):
        raise ValueError("The PNAPO and FlowRatio evaluation arms need distinct checkpoint paths")
    command = ["--model", MODEL, "--revision", REVISION, "--require_cuda", "--strict",
               "--prompts", str(prompts), "--n", "0", "--seeds", "0", "--cfg", "7", "--steps", "50",
               "--resolution", "512", "--precision", "bf16", "--max_sequence_length", "128",
               "--shard", str(args.shard), "--num_shards", str(args.num_shards),
               "--batch", str(args.batch), "--score-batch", str(args.score_batch), "--scorers", ",".join(SCORERS),
               "--methods", *methods, "--names", *names, "--out", str(args.out)]
    if args.stage in ("all", "summarize"):
        command.extend(["--table-reference", reference, "--table-metrics", ",".join(PAPER_METRICS), "--report-means"])
    return command


def run(args):
    content, manifest = sample_prompts(args.input, args.count)
    names = args.arms or NAMES
    if args.dry_run:
        prompts = freeze_prompts(args, content, manifest)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.out / ".prompt_selection.lock")):
            prompts = freeze_prompts(args, content, manifest)
    print(f"Frozen {args.count:,} OPDv1 prompts at {prompts} ({manifest['selected_sha256']})", flush=True)
    if args.stage == "prepare":
        return
    command = eval_command(args, prompts, names)
    print(shlex.join(["eval.py", *command]), flush=True)
    if args.dry_run:
        return

    import eval as evaluator

    render = evaluator.parse(command)
    root = Path(evaluator.proto_dir(render))
    root.mkdir(exist_ok=True)
    identity = dict(resolution=render.resolution, cfg=render.cfg, steps=render.steps, precision=render.precision,
                    t5_tokens=render.max_sequence_length, seed=render.seeds, num_shards=args.num_shards,
                    render_batch=args.batch, score_batch=args.score_batch, scorers=list(SCORERS),
                    selected_sha256=manifest["selected_sha256"])
    evaluator.check_cache(root / "v04_evaluation.json", identity)
    shards = range(args.num_shards) if args.stage == "summarize" else (args.shard,)
    with ExitStack() as locks:
        for name in sorted(names):
            for shard in shards:
                locks.enter_context(FileLock(str(root / f".{name}.shard{shard}.lock"), timeout=0))
        if args.stage != "summarize":
            evaluator.generate_and_score(render)
        if args.stage in ("all", "summarize"):
            for name in names:
                files = [evaluator.image_path(root / name, i, 0) for i in range(args.count)]
                if any(not path.is_file() or path.stat().st_size == 0 for path in files):
                    raise ValueError(f"{root / name}: expected {args.count:,} complete PNGs")
            evaluator.summarize(render)
            print(f"Summary: {root / 'summary.md'}", flush=True)


def main(argv=None):
    try:
        run(parse(argv))
    except (ValueError, RuntimeError, OSError, Timeout) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
