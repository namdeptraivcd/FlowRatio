"""Train FlowRatio v0.3.2 or v0.3.3 and evaluate the fixed endpoint on OPDv1 without a dev sweep."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock
import numpy as np

import eval as ev
from eval_sd3m_pnapo import FIRST_EPOCH_NAME, NAMES, evaluation_prompts, method_path, render_args, sampling_config
from eval_sd3m_v04 import N_EVAL, PAPER_METRICS
from prepare_sd3m_v04_data import check_dataset
from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.data import is_val
from pv01.eval_reuse import _check_png, reuse_images
from report_opdv1_ci import bootstrap_scores, load_scores, run as report_intervals
from run_sd3m_v031 import ARM as V031_ARM, TEST_DIR, checkpoints as v031_checkpoints
from run_sd3m_v04 import MODEL_ARGS, publication, published_checkpoint, run_command, verify_weights


RUN = "sd3m_flowratio_v032_15k_cfg1_opdv1_2k"
CFG7_RUN = "sd3m_flowratio_v032_15k_cfg7_opdv1_2k"
ARM = "flowratio_v032"
V033_ARM = "flowratio_v033"
V033_RUN = "sd3m_flowratio_v033_15k_cfg1_opdv1_2k"
CFG7_TEST_DIR = "eval_cfg7_opdv1_2k"
PAIRS, TRAIN_PAIRS = 15_000, 14_718
BATCH_PAIRS, GRAD_ACCUM = 2, 16
REPETITIONS = 10_000


def epoch_checkpoints(epochs):
    updates = math.ceil(TRAIN_PAIRS / (BATCH_PAIRS * GRAD_ACCUM))
    return tuple(updates * epoch for epoch in range(1, epochs + 1))


def training_args(source, group, guidance=1, epochs=1, method="v032"):
    if method == "v033":
        if guidance != 1 or epochs < 2:
            raise ValueError("v033 needs CFG 1 and at least two epochs for the hold and decay schedule")
        schedule = ["--lr", "3e-5", "--min_lr", "5e-6", "--warmup", "50"]
        winner = ["--n_t", "4", "--t_mode", "uniform", "--winner_cap", "0.15", "--winner_decay", "0.9"]
    elif method == "v032":
        schedule = ["--lr", "2e-5", "--min_lr", "4e-6", "--warmup", "30", "--hold_steps", "230"]
        winner = ["--n_t", "2", "--t_mode", "uniform", "--winner_cap", "0.20", "--winner_cfg", str(guidance),
                  "--winner_huber", "2.0"]
        if guidance != 1:
            winner += ["--null_condition", str(group / "null_condition.safetensors")]
    else:
        raise ValueError(f"Unknown fixed-endpoint method {method}")
    end = epoch_checkpoints(epochs)[-1]
    return [*MODEL_ARGS, "--data", str(source / "pairs" / "shard_*"), "--methods", method,
            "--out", str(group / "attempt_00"), "--finetune", "lora", "--rank", "32", "--lora_alpha", "32",
            "--batch_pairs", str(BATCH_PAIRS), "--grad_accum", str(GRAD_ACCUM), "--max_epochs", str(epochs),
            *schedule, "--beta", "5000", "--dr_scale", "100", *winner,
            "--val_permille", "20", "--val_pairs", "32", "--val_batch_pairs", "1", "--val_every", str(end),
            "--save_every", str(end), "--save_each_epoch", "--seed", "0",
            "--gradient_checkpointing", "--num_workers", "0", "--resume"]


def prepare(runs, out, guidance=1, epochs=1, method="v032"):
    """Validate training inputs and install the matching comparison arms without CUDA."""
    from train import parse, parse_methods

    source = runs / "sd3m_flowratio_v04_opdv1_2k"
    previous = runs / "sd3m_flowratio_v03_15k_3ep_opdv1_2k"
    trial = runs / "sd3m_flowratio_v031_15k_opdv1_2k"
    dataset_sha = sha256((source / "dataset-complete.json").read_bytes()).hexdigest()
    if read_json(publication(SimpleNamespace(out=source), "pnapo"))["inputs"]["dataset_sha256"] != dataset_sha:
        raise ValueError("PNAPO and FlowRatio must use identical training pairs")
    arm = f"flowratio_{method}"
    group = out / "train" / arm
    args = training_args(source, group, guidance, epochs, method)
    parsed = parse(args)
    end = epoch_checkpoints(epochs)[-1]
    eligible = sum(not is_val(i, parsed.val_permille) for i in range(PAIRS))
    if (tuple(parse_methods(parsed.methods, parsed)) != (method,) or eligible != TRAIN_PAIRS
            or eligible % parsed.batch_pairs or (parsed.batch_pairs, parsed.grad_accum) != (BATCH_PAIRS, GRAD_ACCUM)
            or parsed.max_epochs != epochs or not parsed.save_each_epoch or parsed.val_every != end):
        raise ValueError(f"Expected one {method} LoRA, {TRAIN_PAIRS:,} pairs per epoch and {end:,} optimizer updates")
    check_dataset(source, expected_pairs=PAIRS)
    group.mkdir(parents=True, exist_ok=True)
    inputs = dict(args=args, dataset_sha256=dataset_sha)
    ev.check_cache(group / "inputs.json", inputs)

    old = SimpleNamespace(source=source, trial=previous, out=out / (TEST_DIR if guidance == 1 else CFG7_TEST_DIR))
    prompts, digest = evaluation_prompts(old)
    steps, precision = (50, "bf16") if guidance == 1 else (28, "fp16")
    config = sampling_config(digest, cfg=float(guidance), steps=steps, precision=precision, reference=arm)
    ev.check_cache(old.out / "eval_config.json", config)
    paths = v031_checkpoints(SimpleNamespace(source=source, out=trial))
    baselines = {name: method_path(old, name) for name in NAMES}
    if guidance == 1:
        selected = read_json(trial / "selection.json")
        if selected["step"] != 1150 or selected["identity"] != checkpoint_identity(paths[1150]):
            raise ValueError("Expected the selected v0.3.1 CFG 1 checkpoint at step 1150")
        baselines[V031_ARM] = paths[1150]
        caches = [(trial / TEST_DIR, tuple(baselines))]
    else:
        baselines[FIRST_EPOCH_NAME] = method_path(old, FIRST_EPOCH_NAME)
        v031 = {f"v031_{step}": paths[step] for step in (690, 1150)}
        caches = [(previous / "eval_sd3m_default_1ep_opdv1_2k", tuple(baselines)), (trial / CFG7_TEST_DIR, tuple(v031))]
        baselines.update(v031)
    cfg = render_args(old.out, prompts, baselines, config, report=False)
    root = Path(ev.proto_dir(cfg))
    for folder, names in caches:
        saved = read_json(folder / "eval_config.json")
        if (any(saved.get(k) != v for k, v in config.items() if k != "reference")
                or (folder / prompts.name).read_bytes() != prompts.read_bytes()):
            raise ValueError(f"Expected identical frozen CFG {guidance} prompts, sampling and scorers at {folder}")
        reused = reuse_images(cfg, folder / root.name, names, require_scores=True)
        if reused != dict.fromkeys(names, N_EVAL):
            raise ValueError(f"Incomplete comparison cache at {folder}")
        print(f"Reused verified images and scores {reused}", flush=True)
    print(f"Prepared {TRAIN_PAIRS:,} train pairs for {epochs} epochs. "
          f"Only {N_EVAL:,} new images at update {end}.", flush=True)
    return inputs, prompts, config, baselines


def train(out, inputs):
    job = SimpleNamespace(out=out, dry_run=False)
    args = inputs["args"]
    method = args[args.index("--methods") + 1]
    arm = f"flowratio_{method}"
    receipt = publication(job, arm)
    group = receipt.parent
    run = group / "attempt_00"
    adapter = run / method
    epochs = int(args[args.index("--max_epochs") + 1])
    checkpoints = {str(step): adapter / f"checkpoint-{step}" for step in epoch_checkpoints(epochs)}
    end = epoch_checkpoints(epochs)[-1]
    if receipt.exists():
        saved = read_json(receipt)
        if saved["inputs"] != inputs or saved["checkpoints"] != {
            step: checkpoint_identity(path) for step, path in checkpoints.items()
        }:
            raise ValueError(f"Completed {method} checkpoints or inputs have changed")
        return published_checkpoint(job, arm)

    if "--null_condition" in args:
        pairs = Path(args[args.index("--data") + 1]).parent
        condition = Path(args[args.index("--null_condition") + 1])
        run_command(job, "-m", "pv01.v032_condition", "--data", pairs, "--out", condition)
        if not condition.stat().st_size:
            raise ValueError(f"{condition}: missing null conditioning")
    run_command(job, "train.py", *args)
    metadata = read_json(run / "args.json")
    with (run / "log.jsonl").open(encoding="utf-8") as stream:
        last = json.loads(stream.readlines()[-1])
    if (metadata["n_train"] != TRAIN_PAIRS or metadata["max_epochs"] != epochs or metadata["max_steps"] != end
            or last["step"] != end or last.get("pairs_seen") != epochs * TRAIN_PAIRS):
        raise ValueError(f"Training did not complete exactly {epochs} passes")
    if arm == V033_ARM and (metadata["row_sampling"] != "both_tracked_without_replacement"
                            or metadata["winner_rule"] != "batch_signed_ema"
                            or metadata["hold_steps"] != epoch_checkpoints(epochs)[0]
                            or not (adapter / "final").samefile(checkpoints[str(end)])):
        raise ValueError("Unexpected v033 training protocol or endpoint")
    verify_weights(adapter / "final")
    if set(adapter.glob("checkpoint-*")) != set(checkpoints.values()):
        raise ValueError(f"Expected {epochs} epoch checkpoints in {adapter}")
    for checkpoint in checkpoints.values():
        verify_weights(checkpoint)
        if not (checkpoint / "training_state.pt").stat().st_size:
            raise ValueError(f"Missing resumable training state at {checkpoint}")
    write_json(receipt, dict(inputs=inputs, adapter=adapter.relative_to(group).as_posix(),
                             final=checkpoint_identity(adapter / "final"),
                             checkpoints={step: checkpoint_identity(path) for step, path in checkpoints.items()}))
    return published_checkpoint(job, arm)


def comparison_report(root, summary, repetitions, config, end):
    """Paired wins on the frozen panel, with simultaneous intervals for the five PNAPO comparisons."""
    _, _, scores = load_scores(root)
    arm = config["reference"]
    label = ev.model_labels(SimpleNamespace(model=config["model"]))[arm]
    delta = scores[arm] - scores["pnapo"]
    wins = (delta > 0) + .5 * (delta == 0)
    rates = wins.mean(axis=0)
    draws = bootstrap_scores({"wr": wins}, repetitions, np.mean)["wr"]
    tail = .025 / len(PAPER_METRICS)
    lower, upper = np.quantile(draws, [tail, 1 - tail], axis=0)
    results = summary["win_rate"]["all"][f"{arm} vs pnapo"]
    lines = [f"# {label} vs PNAPO", "",
             f"Fixed update {end} on {len(wins):,} paired OPDv1 prompts. CFG {config['cfg']:g}, "
             f"Euler {config['steps']} steps, 1024 × 1024, {config['precision'].upper()}, T5 256.",
             "WR counts FlowRatio wins, with ties worth half a win. The last column uses Bonferroni correction",
             f"across five metrics. Intervals use {repetitions:,} paired prompt bootstrap samples.", "",
             "| Metric | WR | 95% CI | Simultaneous 95% CI |", "|---|---:|---:|---:|"]
    metrics = {}
    for j, name in enumerate(PAPER_METRICS):
        entry = results[name]
        if not math.isclose(entry["wr"], float(rates[j])):
            raise ValueError(f"Inconsistent WR direction for {name}")
        metrics[name] = dict(entry, family_ci95=[float(lower[j]), float(upper[j])])
        lo, hi = entry["ci"]
        lines.append(f"| {ev.TABLE_DISPLAY_METRICS[name][0]} | {rates[j]:.2%} | "
                     f"[{lo:.2%}, {hi:.2%}] | [{lower[j]:.2%}, {upper[j]:.2%}] |")
    mean_ci = np.quantile(draws.mean(axis=1), [.025, .975])
    extra = {}
    if arm == V033_ARM:
        above = [name for name, rate in zip(PAPER_METRICS, rates) if rate > .6]
        goal = bool(rates.min() > .5 and above)
        ref = "flowratio_v03_3ep"
        direct = summary["win_rate"]["all"][f"{arm} vs {ref}"]
        diff = scores[arm] - scores[ref]
        paired = (diff > 0) + .5 * (diff == 0)
        if not np.allclose(paired.mean(0), [direct[m]["wr"] for m in PAPER_METRICS]):
            raise ValueError("Inconsistent win direction vs v0.3")
        ci = np.quantile(bootstrap_scores({"wr": paired}, repetitions, np.mean)["wr"].mean(1), [.025, .975])
        extra = dict(metrics_above_60=above, goal_met=goal, wr_vs_v03=direct,
                     average_wr_vs_v03=float(paired.mean()), average_ci95_vs_v03=ci.tolist())
        lines += ["", f"- Metrics above 60% against PNAPO: {len(above)}",
                  f"- All five above 50% and at least one above 60%: {'yes' if goal else 'no'}"]
    lines += ["", f"- Mean WR across metrics {rates.mean():.2%} (95% CI [{mean_ci[0]:.2%}, {mean_ci[1]:.2%}])",
              f"- Minimum WR {rates.min():.2%} (simultaneous bounds [{lower.min():.2%}, {upper.min():.2%}])"]
    if arm == V033_ARM:
        lines += ["", f"## {label} vs FlowRatio v0.3 (3 epochs)", "",
                  "| Metric | WR | 95% CI |", "|---|---:|---:|"]
        for name in PAPER_METRICS:
            lo, hi = direct[name]["ci"]
            lines.append(f"| {ev.TABLE_DISPLAY_METRICS[name][0]} | {direct[name]['wr']:.2%} | [{lo:.2%}, {hi:.2%}] |")
        lines += ["", f"Mean WR {paired.mean():.2%} (95% CI [{ci[0]:.2%}, {ci[1]:.2%}])"]
    lines += ["", "[Means](mean-ci.md) · [Medians](median-ci.md) · [All paired comparisons](summary.md)"]
    (root / "vs-pnapo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(wr_vs_pnapo=metrics, average_wr=float(rates.mean()), minimum_wr=float(rates.min()),
                average_ci95=mean_ci.tolist(), minimum_ci95=[float(lower.min()), float(upper.min())],
                all_above_50=bool(rates.min() > .5), all_lower_bounds_above_50=bool(lower.min() > .5), **extra)


def evaluate(out, final, prompts, config, baselines, epochs=1):
    # Never pass any comparator to the GPU. Missing or corrupted cached scores must fail strict summary.
    arm = config["reference"]
    new = render_args(prompts.parent, prompts, {arm: final}, config, report=False)
    ev.generate_and_score(new)
    root = Path(ev.proto_dir(new))
    for i in range(N_EVAL):
        _check_png(ev.image_path(root / arm, i, 0), new.resolution)
    full = render_args(prompts.parent, prompts, {arm: final, **baselines}, config)
    full.bootstrap = REPETITIONS
    summary = ev.summarize(full)
    if summary["n_images_per_method"] != N_EVAL or tuple(summary["metrics"]) != PAPER_METRICS:
        raise ValueError("Expected exactly 2,000 scores per method for all five metrics")
    report_intervals(root, repetitions=REPETITIONS)
    end = epoch_checkpoints(epochs)[-1]
    result = comparison_report(root, summary, REPETITIONS, config, end)
    write_json(out / "complete.json", dict(step=end, epochs=epochs, checkpoint=str(final), n_test=N_EVAL,
               summary=str(root / "summary.md"), mean_ci=str(root / "mean-ci.md"), median_ci=str(root / "median-ci.md"),
               comparison=str(root / "vs-pnapo.md"), **result))
    print(f"Finished. Average WR {result['average_wr']:.2%}, minimum WR {result['minimum_wr']:.2%}. "
          f"Report at {root / 'vs-pnapo.md'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path, help="parent of the existing SD3-M experiment directories")
    parser.add_argument("--cfg", type=int, choices=(1, 7), default=1, help="guidance for winner protection and evaluation")
    parser.add_argument("--method", choices=("v032", "v033"), default="v032")
    parser.add_argument("--epochs", type=int, choices=(1, 2, 3), default=1, help="full passes over the training pairs")
    parser.add_argument("--prepare-only", action="store_true", help="check and reuse all inputs on CPU, then exit")
    args = parser.parse_args(argv)
    runs = args.runs.resolve()
    name = RUN if args.cfg == 1 else CFG7_RUN
    if args.method == "v033":
        if args.cfg != 1 or args.epochs < 2:
            parser.error("v033 requires --cfg 1 and --epochs 2 or 3")
        name = V033_RUN
    if args.epochs > 1:
        name = f"{name}_{args.epochs}ep"
    out = runs / name
    out.mkdir(exist_ok=True)
    with FileLock(out / ".train-eval.lock", timeout=0):
        inputs, prompts, config, baselines = prepare(runs, out, args.cfg, args.epochs, args.method)
        if not args.prepare_only:
            final = train(out, inputs)
            evaluate(out, final, prompts, config, baselines, args.epochs)


if __name__ == "__main__":
    main()
