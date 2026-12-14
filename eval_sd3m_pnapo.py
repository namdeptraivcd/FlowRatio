"""Compare SD3-M checkpoints on the frozen OPDv1 prompts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock, Timeout

from eval_sd3m_v04 import N_EVAL, PAPER_METRICS, freeze_prompts
from pv01.artifacts import read_json
from run_sd3m_pilot import MODEL, REVISION
from run_sd3m_v04 import published_checkpoint, verify_weights


NAMES = ("base", "pnapo", "flowratio_v03_3ep")
FIRST_EPOCH_NAME = "flowratio_v03_1ep"
FIVE_EPOCH_NAME = "flowratio_v03_5ep"
RESOLUTION = 1024
CFG = 1.0
STEPS = 50
T5_TOKENS = 256
RENDER_BATCH = 2
SCORE_BATCH = 8


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="completed PNAPO run and frozen OPDv1 subset")
    parser.add_argument("--trial", type=Path, required=True, help="FlowRatio v0.3 three-epoch run")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--five-epoch-trial", type=Path, help="compare a new run against the completed three-epoch evaluation")
    comparison.add_argument("--sd3m-default-base", type=Path, help="reuse a completed Base eval at CFG 7, Euler 28 steps, FP16")
    parser.add_argument("--include-first-epoch", action="store_true",
                        help="evaluate the first-epoch checkpoint and reuse all three previous comparison arms")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "score", "summarize", "all"), required=True)
    parser.add_argument("--arm", choices=NAMES)
    args = parser.parse_args()
    args.source, args.trial, args.out = (p.resolve() for p in (args.source, args.trial, args.out))
    if (args.stage == "score") != (args.arm is not None):
        parser.error("pass --arm exactly when running --stage score")
    if (args.out.is_relative_to(args.source) or args.source.is_relative_to(args.out)
            or args.trial.is_relative_to(args.out) or args.out.is_relative_to(args.trial / "eval")
            or "," in str(args.out)):
        parser.error("choose a separate output directory for the PNAPO evaluation")
    if args.sd3m_default_base is not None:
        args.sd3m_default_base = args.sd3m_default_base.resolve()
        if args.stage == "score":
            parser.error("--sd3m-default-base requires --stage prepare, summarize, or all")
    if args.include_first_epoch and args.sd3m_default_base is None:
        parser.error("--include-first-epoch requires the completed CFG 7 comparison as --sd3m-default-base")
    if args.five_epoch_trial is not None:
        args.five_epoch_trial = args.five_epoch_trial.resolve()
        if args.stage == "score":
            parser.error("--five-epoch-trial requires --stage prepare, summarize, or all")
        if any(args.five_epoch_trial.is_relative_to(path) or path.is_relative_to(args.five_epoch_trial)
               for path in (args.trial, args.source)):
            parser.error("--five-epoch-trial must be independent of both completed runs")
        if not args.out.is_relative_to(args.five_epoch_trial) or args.out == args.five_epoch_trial:
            parser.error("choose a separate evaluation directory inside --five-epoch-trial")
    return args


def evaluation_prompts(args):
    filename = f"opdv1_{N_EVAL}.txt"
    manifest = read_json(args.source / "eval" / "prompt_selection.json")
    content = (args.source / "eval" / filename).read_bytes()
    if (manifest["n_prompts"] != N_EVAL or len(content.splitlines()) != N_EVAL
            or sha256(content).hexdigest() != manifest["selected_sha256"]
            or (args.trial / "eval" / filename).read_bytes() != content):
        raise ValueError("Expected the same 2,000 frozen OPDv1 prompts in both input runs")
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(args.out / ".prompts.lock"):
        path = freeze_prompts(SimpleNamespace(out=args.out, count=N_EVAL, dry_run=False), content, manifest)
    return path, manifest["selected_sha256"]


def method_path(args, name):
    if name == "base":
        return "base"
    if name == "pnapo":
        return str(published_checkpoint(SimpleNamespace(out=args.source), "pnapo"))
    trial, epochs = (args.five_epoch_trial, 5) if name == FIVE_EPOCH_NAME else (args.trial, 3)
    receipt = read_json(trial / "train" / "flowratio_v03" / "complete.json")
    flags = receipt["inputs"]["args"]
    digest = sha256((args.source / "dataset-complete.json").read_bytes()).hexdigest()
    if (receipt["inputs"]["dataset_sha256"] != digest or "--max_epochs" not in flags
            or flags[flags.index("--max_epochs") + 1] != str(epochs)):
        raise ValueError(f"Expected the published {epochs}-epoch v0.3 checkpoint from the same training dataset")
    checkpoint = published_checkpoint(SimpleNamespace(out=trial), "flowratio_v03")
    if name == FIRST_EPOCH_NAME:
        metadata = read_json(checkpoint.parent.parent / "args.json")
        pairs_per_update = metadata["batch_pairs"] * metadata["grad_accum"] * metadata["world"]
        step = (metadata["pairs_per_epoch"] + pairs_per_update - 1) // pairs_per_update
        checkpoint = checkpoint.with_name(f"checkpoint-{step}")
        verify_weights(checkpoint)
    return str(checkpoint)


def sampling_config(digest, cfg=CFG, steps=STEPS, precision="bf16", seed=0, reference="pnapo"):
    import eval as evaluator

    return dict(model=MODEL, revision=REVISION, prompt_sha256=digest, resolution=RESOLUTION, cfg=cfg,
                  steps=steps, scheduler="FlowMatchEulerDiscreteScheduler", scheduler_shift=3.0,
                  precision=precision, t5_tokens=T5_TOKENS, seed_offset=seed, prompt_noise_seed_base=evaluator.EVAL_SEED0,
                  render_batch=RENDER_BATCH, score_batch=SCORE_BATCH, scorers=list(PAPER_METRICS),
                  reference=reference, resolution_source="SD3-M Diffusers default")


def render_args(out, prompts, methods, config, report=True):
    import eval as evaluator

    command = ["--model", MODEL, "--revision", REVISION, "--require_cuda", "--strict",
               "--prompts", str(prompts), "--n", "0", "--seeds", str(config["seed_offset"]),
               "--cfg", str(config["cfg"]), "--steps", str(config["steps"]), "--resolution", str(RESOLUTION),
               "--precision", config["precision"], "--max_sequence_length", str(T5_TOKENS),
               "--batch", str(RENDER_BATCH), "--score-batch", str(SCORE_BATCH), "--scorers", ",".join(PAPER_METRICS),
               "--methods", *map(str, methods.values()), "--names", *methods, "--out", str(out)]
    if report:
        command.extend(("--table-reference", config["reference"], "--table-metrics", ",".join(PAPER_METRICS), "--report-means"))
    return evaluator.parse(command)


def run(args):
    import eval as evaluator

    prompts, digest = evaluation_prompts(args)
    default_sampling = args.sd3m_default_base is not None
    cfg, steps, precision = (7.0, 28, "fp16") if default_sampling else (CFG, STEPS, "bf16")
    config = sampling_config(digest, cfg, steps, precision)
    if default_sampling:
        config["base_eval"] = str(args.sd3m_default_base)
    if args.include_first_epoch:
        config["include_first_epoch"] = True
    evaluator.check_cache(args.out / "eval_config.json", config)
    if args.stage == "prepare" and args.five_epoch_trial is None and not default_sampling:
        method_path(args, "pnapo")
        print(f"Verified {N_EVAL:,} frozen OPDv1 prompts at {prompts} ({digest})", flush=True)
        return

    names = (args.arm,) if args.stage == "score" else NAMES
    if args.include_first_epoch:
        names = (*names, FIRST_EPOCH_NAME)
    if args.five_epoch_trial is not None and args.stage != "prepare":
        names = (*names, FIVE_EPOCH_NAME)
    render = render_args(args.out, prompts, {name: method_path(args, name) for name in names}, config,
                         report=args.stage in ("summarize", "all"))
    root = Path(evaluator.proto_dir(render))
    root.mkdir(exist_ok=True)
    with ExitStack() as locks:
        for name in sorted(names):
            locks.enter_context(FileLock(root / f".{name}.lock", timeout=0))
        if default_sampling or args.five_epoch_trial is not None:
            from pv01.eval_reuse import reuse_images

            if default_sampling:
                reuse_names = NAMES if args.include_first_epoch else ("base",)
                cached = reuse_images(render, args.sd3m_default_base, reuse_names, require_scores=True)
            else:
                previous = args.trial / "eval_pnapo_opdv1_2k"
                if read_json(previous / "eval_config.json") != config:
                    raise ValueError(f"{previous}: expected the completed evaluation with the same settings")
                cached = reuse_images(render, previous / root.name, NAMES, require_scores=True)
            print(f"Reused verified evaluation images and scores: {cached}", flush=True)
        if args.stage in ("score", "all"):
            evaluator.generate_and_score(render)
        if args.stage in ("summarize", "all"):
            for name in names:
                if any(not evaluator.image_path(root / name, i, 0).is_file() for i in range(N_EVAL)):
                    raise ValueError(f"{name}: expected {N_EVAL:,} cached images")
            evaluator.summarize(render)
            print(f"Summary: {root / 'summary.md'}", flush=True)
            if default_sampling:
                from report_opdv1_ci import run as report_median_ci

                report_median_ci(root)


if __name__ == "__main__":
    try:
        run(parse())
    except (OSError, ValueError, Timeout) as exc:
        raise SystemExit(str(exc)) from exc
