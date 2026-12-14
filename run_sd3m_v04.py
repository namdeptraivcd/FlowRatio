"""Run the persistent SD3-M FlowRatio v0.4 experiment one stage at a time."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shlex
from statistics import fmean
import subprocess
import sys

from filelock import FileLock

from pv01.artifacts import checkpoint_identity, read_json, write_json
from run_sd3m_pilot import MODEL, REPO, REVISION


RESCORE = "hpsv2,pickscore,imagereward,clip,aesthetic,hpsv2_0_fp32,clip_linear_dpo"
MODEL_ARGS = ["--model", MODEL, "--revision", REVISION, "--require_cuda"]


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--v03-summary", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=(
        "prepare", "prompts", "pairs", "check", "plan", "train-pnapo", "train-flowratio", "eval-base", "eval",
    ))
    parser.add_argument("--pair-count", type=int, default=15_000)
    parser.add_argument("--num-shards", type=int, default=12)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--prepared-from", type=Path, help="use an existing training prompt prefix for a preflight")
    parser.add_argument("--train-steps", type=int, default=600)
    parser.add_argument("--pairs-per-update", type=int, default=32)
    parser.add_argument("--flow-t-mode", choices=("uniform", "grid"), default="uniform")
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args(argv)
    a.out, a.pilot, a.v03_summary = (p.resolve() for p in (a.out, a.pilot, a.v03_summary))
    if min(a.num_shards, a.train_steps, a.pairs_per_update) < 1 or a.pair_count < a.num_shards:
        parser.error("require positive steps and batch, and at least one pair per shard")
    if a.shard is not None and (a.stage != "pairs" or not 0 <= a.shard < a.num_shards):
        parser.error("--shard must index a pair shard")
    if a.out.is_relative_to(a.pilot) or a.pilot.is_relative_to(a.out):
        parser.error("--out must be independent of the pilot directory")
    if any(ch in str(a.out) for ch in ",[*?"):
        parser.error("--out cannot contain commas or glob characters")
    return a


def run_command(a, script, *args):
    command = [sys.executable, "-u", script, *map(str, args)]
    print(shlex.join(command), flush=True)
    if not a.dry_run:
        subprocess.run(command, cwd=REPO, check=True)


def dataset(a, stage):
    args = ["--out", a.out, "--benchmark-source", a.pilot, "--stage", stage,
            "--pair-count", a.pair_count, "--num-shards", a.num_shards]
    if a.prepared_from is not None:
        args.extend(("--prepared-from", a.prepared_from.resolve()))
    if a.shard is not None and stage == "pairs":
        args.extend(("--shard", a.shard))
    run_command(a, "prepare_sd3m_v04_data.py", *args)


def eval_stage(a, stage, *, pnapo=None, flowratio=None):
    args = ["--input", a.pilot / "opdv1.txt", "--out", a.out / "eval", "--stage", stage]
    if pnapo is not None:
        args.extend(("--pnapo", pnapo))
    if flowratio is not None:
        args.extend(("--flowratio-v04", flowratio))
    if a.stage == "eval-base":
        args.extend(("--arms", "base"))
    run_command(a, "eval_sd3m_v04.py", *args)


def publication(a, method):
    return a.out / "train" / method / "complete.json"


def published_checkpoint(a, method):
    root = publication(a, method).parent
    record = read_json(publication(a, method))
    directory = (root / record["adapter"]).resolve()
    if not directory.is_relative_to(root) or checkpoint_identity(directory / "final") != record["final"]:
        raise ValueError(f"{method}: the final training checkpoint has changed")
    verify_weights(directory / "final")
    return directory / "final"


def verify_weights(path):
    weights = path / "pytorch_lora_weights.safetensors"
    if not weights.is_file() or not weights.stat().st_size:
        raise ValueError(f"{path}: missing LoRA weights")


def historical_prior(a):
    """Estimate old gains on OPDv1 prompts outside the frozen v0.4 evaluation."""
    old = a.v03_summary.parent
    config = read_json(a.v03_summary)
    prompts = [prompt for tag, prompt in read_json(old / "prompts.json") if tag == "opdv1"]
    frozen = (a.out / "eval" / "opdv1_2000.txt").read_text(encoding="utf-8").splitlines()
    canon = lambda prompt: " ".join(prompt.split()).casefold()
    frozen = {canon(prompt) for prompt in frozen}
    if len(prompts) != 7459 or len({canon(p) for p in prompts}) != 7459 or len(frozen) != 2000:
        raise ValueError("Expected 7,459 historical prompts and 2,000 frozen evaluation prompts")
    wanted = {(i, 0) for i, prompt in enumerate(prompts) if canon(prompt) not in frozen}
    if len(wanted) != 5459:
        raise ValueError("Frozen prompts must be a subset of the historical OPDv1 prompts")
    metrics = tuple(config["mean"]["opdv1"]["base"])
    scores = {}
    for name in ("base", "pnapo", "flowratio_v03"):
        by_prompt = {}
        for path in sorted((old / name).glob("scores.shard*.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row["i"], row["s"]
                    if key not in wanted:
                        continue
                    if key in by_prompt or row["set"] != "opdv1" or any(
                        metric not in row or not math.isfinite(row[metric]) for metric in metrics
                    ):
                        raise ValueError(f"Invalid historical score at {path}, prompt {key}")
                    by_prompt[key] = row
        if by_prompt.keys() != wanted:
            raise ValueError(f"{name} lacks a complete score cache for the calibration prompts")
        scores[name] = by_prompt
    means = {name: {metric: fmean(row[metric] for row in rows.values()) for metric in metrics}
             for name, rows in scores.items()}
    base, pnapo, flow = (scores[name] for name in ("base", "pnapo", "flowratio_v03"))
    projected = {}
    for k in (1.0, 1.1, 1.2, 1.3, 1.5):
        projected[str(k)] = {
            metric: fmean(
                1.0 if d > 0 else 0.5 if d == 0 else 0.0
                for key in wanted
                for d in (base[key][metric] + k * (flow[key][metric] - base[key][metric]) - pnapo[key][metric],)
            ) for metric in metrics
        }
    prior = dict(n_images_per_method=len(wanted), prompt_counts={"opdv1": len(wanted)},
                 mean={"opdv1": means}, linear_dpo={"render": config["linear_dpo"]["render"]},
                 source=checkpoint_identity(a.v03_summary), projected_wr_vs_pnapo=projected,
                 scope="OPDv1 prompts outside the frozen 2,000-prompt evaluation; v0.3 CFG 1 prior")
    output = a.out / "v03-calibration.json"
    if not a.dry_run and (not output.is_file() or read_json(output) != prior):
        write_json(output, prior)
    print(f"Calibrating on {len(wanted):,} historical prompts outside the new evaluation", flush=True)
    return output


def run_train(a, method, *, data_source=None, max_epochs=None):
    from train import parse as parse_train, parse_methods

    if data_source is None:
        data_source = a.out
        dataset(a, "check")
    else:
        from prepare_sd3m_v04_data import check_dataset

        if not (data_source / "dataset-complete.json").is_file():
            raise ValueError(f"{data_source}: expected an existing completed dataset")
        check_dataset(data_source, expected_pairs=a.pair_count)
    train_steps = a.train_steps
    interval = max(1, train_steps // 4)
    budget = ["--max_steps", str(train_steps)]
    if max_epochs is not None:
        from pv01.data import is_val

        eligible = sum(not is_val(i, 20) for i in range(a.pair_count))
        interval = math.ceil(eligible / a.pairs_per_update)
        train_steps = math.ceil(max_epochs * eligible / a.pairs_per_update)
        budget = ["--max_epochs", str(max_epochs)]
    v031 = method == "flowratio_v031"
    if v031:
        if (a.pair_count, max_epochs, a.pairs_per_update, train_steps) != (15000, 3, 32, 1380):
            raise ValueError("Expected the 15K, 3 epoch, 32 pair v0.3.1 recipe")
        interval = 230
    batch = 2 if v031 else 1
    args = ["--data", str(data_source / "pairs" / "shard_*"), "--finetune", "lora",
            "--rank", "32", "--lora_alpha", "32", "--lr", "3e-5", "--beta", "5000",
            *budget, "--warmup", "50" if v031 else str(min(30, train_steps)),
            "--batch_pairs", str(batch), "--grad_accum", str(a.pairs_per_update // batch),
            "--save_every", str(interval), "--val_every", "115" if v031 else str(interval), "--val_permille", "20",
            "--val_pairs", "64", "--val_batch_pairs", "1", "--dr_scale", "100", "--seed", "0",
            "--gradient_checkpointing", "--num_workers", "0"]
    if method == "flowratio_v04":
        plan = a.out / "mix-plan.json"
        selected = read_json(plan)["selected"]
        args.extend(("--methods", f"v04:amul={float(selected['amul']):.10g}",
                     "--n_t", "2", "--t_mode", a.flow_t_mode, "--reward_mix", selected["reward_mix"],
                     "--reward_scores", str(a.out / "reward-scores")))
    elif method == "flowratio_v03":
        args.extend(("--methods", "v03", "--n_t", "2", "--t_mode", "uniform"))
    elif v031:
        args.extend(("--methods", "v031", "--n_t", "4", "--t_mode", "uniform", "--resume",
                     "--winner_cap", "0.15", "--winner_decay", "0.9", "--min_lr", "5e-6"))
    elif method == "pnapo":
        # Preserve PNAPO's annealing over the second half of the shorter run.
        args.extend(("--methods", "pnapo", "--n_t", "1",
                     "--n1", str(train_steps // 2), "--n2", str(train_steps)))
    else:
        raise ValueError(f"Unsupported training method: {method}")

    receipt = publication(a, method)
    group = receipt.parent
    complete = data_source / "dataset-complete.json"
    identity = {"args": [*MODEL_ARGS, *args], "dataset_sha256": sha256(complete.read_bytes()).hexdigest()}
    if method == "flowratio_v04":
        identity["plan_sha256"] = sha256(plan.read_bytes()).hexdigest()
    if a.dry_run:
        run_command(a, "train.py", *MODEL_ARGS, *args, "--out", group / "attempt_00")
        return
    group.mkdir(parents=True, exist_ok=True)
    with FileLock(group / ".train.lock", timeout=0):
        if receipt.is_file():
            if read_json(receipt)["inputs"] != identity:
                raise ValueError(f"{group}: training inputs changed; use a new output directory")
            print(f"Using completed checkpoint {published_checkpoint(a, method)}", flush=True)
            return
        if v031:
            from eval import check_cache
            check_cache(group / "inputs.json", identity)
            run = group / "attempt_00"
            run.mkdir(exist_ok=True)
        else:
            run = next(group / f"attempt_{i:02d}" for i in range(1000) if not (group / f"attempt_{i:02d}").exists())
            run.mkdir()
        train_args = [*MODEL_ARGS, *args, "--out", str(run)]
        parsed = parse_train(train_args)
        adapter = run / next(iter(parse_methods(parsed.methods, parsed)))
        run_command(a, "train.py", *train_args)
        if max_epochs is not None:
            metadata = read_json(run / "args.json")
            with (run / "log.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    last = json.loads(line)
            if (metadata["n_train"] != eligible or metadata["max_epochs"] != max_epochs
                    or last["step"] != train_steps or last.get("pairs_seen") != max_epochs * eligible):
                raise ValueError(f"{run}: training did not process the planned complete passes")
        checkpoints = {}
        for step in range(interval, train_steps + int(v031), interval):
            folder = adapter / f"checkpoint-{step}"
            verify_weights(folder)
            if v031:
                if not (folder / "training_state.pt").stat().st_size:
                    raise ValueError(f"{folder}: missing optimizer or RNG state")
                checkpoints[str(step)] = checkpoint_identity(folder)
        verify_weights(adapter / "final")
        write_json(receipt, dict(inputs=identity, adapter=adapter.relative_to(group).as_posix(),
                                 final=checkpoint_identity(adapter / "final"),
                                 **({"checkpoints": checkpoints} if v031 else {})))


def perform(a):
    if a.stage == "prepare":
        eval_stage(a, "prepare")
    elif a.stage == "prompts":
        eval_stage(a, "prepare")
        dataset(a, "prompts")
    elif a.stage in ("pairs", "check"):
        dataset(a, a.stage)
    elif a.stage == "plan":
        dataset(a, "check")
        summary = historical_prior(a)
        run_command(a, "rescore_pairs.py", "--data", a.out / "pairs" / "shard_*", "--out",
                    a.out / "reward-scores", "--scorers", RESCORE, "--batch", 8, "--require_cuda")
        run_command(a, "plan_mix.py", "--data", a.out / "pairs" / "shard_*", "--reward-scores",
                    a.out / "reward-scores", "--summary", summary, "--out", a.out / "mix-plan.json")
    elif a.stage == "train-pnapo":
        run_train(a, "pnapo")
    elif a.stage == "train-flowratio":
        run_train(a, "flowratio_v04")
    elif a.stage == "eval-base":
        eval_stage(a, "score")
    else:
        eval_stage(a, "all", pnapo=published_checkpoint(a, "pnapo"),
                   flowratio=published_checkpoint(a, "flowratio_v04"))


if __name__ == "__main__":
    try:
        perform(parse())
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        raise SystemExit(str(e)) from e
