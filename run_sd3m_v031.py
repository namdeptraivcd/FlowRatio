"""One SD3-M v0.3.1 experiment with disjoint development and final OPDv1 prompts."""
from __future__ import annotations

import argparse
from hashlib import sha256
import math
from pathlib import Path
import random
from statistics import fmean
from types import SimpleNamespace

from filelock import FileLock
import numpy as np

import eval as ev
from eval_sd3m_pnapo import NAMES, evaluation_prompts, method_path, render_args, sampling_config
from eval_sd3m_v04 import N_EVAL, PAPER_METRICS, freeze_prompts, sample_prompts
from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.eval_reuse import reuse_images
from pv01.prompts import key, load_prompt_file, normalize
from report_opdv1_ci import load_scores, run as report_medians
from run_sd3m_v04 import published_checkpoint, publication, run_train, verify_weights

ARM = "flowratio_v031"
STEPS = tuple(range(230, 1381, 230))
N_DEV = 512
DEV_SEED = 31
TEST_DIR = "eval_pnapo_opdv1_2k"
DEV_DIR = "dev_opdv1_512"


def development_prompts(source, test_path):
    """Derive the development split from the same canonical 7,459-prompt file."""
    canonical = source / "benchmarks" / "opdv1.txt"
    content, frozen = sample_prompts(canonical, N_EVAL)
    if content != test_path.read_bytes() or read_json(test_path.parent / "prompt_selection.json") != frozen:
        raise ValueError("The canonical OPDv1 list does not reproduce the frozen 2,000 test prompts")
    prompts = [normalize(p) for p in load_prompt_file(str(canonical))]
    excluded = set(frozen["source_indices"])
    pool = [i for i in range(len(prompts)) if i not in excluded]
    indices = sorted(random.Random(DEV_SEED).sample(pool, N_DEV))
    dev = [prompts[i] for i in indices]
    blocked = {key(p) for p in load_prompt_file(str(source / "train_prompts.jsonl"))}
    test = {key(prompts[i]) for i in excluded}
    dev_keys = {key(p) for p in dev}
    if len(dev_keys) != N_DEV or dev_keys & test or (dev_keys | test) & blocked:
        raise ValueError("Training, development and final evaluation prompts must be disjoint")
    data = "".join(f"{p}\n" for p in dev).encode()
    manifest = dict(dataset="OPDv1", split="dev", n_prompts=N_DEV, sampling_seed=DEV_SEED,
                    source_sha256=frozen["source_sha256"], excluded_test_sha256=frozen["selected_sha256"],
                    selected_sha256=sha256(data).hexdigest(), source_indices=indices)
    return data, manifest


def setup(a):
    out = a.out / TEST_DIR
    old = SimpleNamespace(source=a.source, trial=a.previous, out=out)
    prompts, digest = evaluation_prompts(old)
    previous = a.previous / TEST_DIR
    if read_json(previous / "eval_config.json") != sampling_config(digest):
        raise ValueError("The previous CFG 1 evaluation has a different protocol")
    dataset_sha = sha256((a.source / "dataset-complete.json").read_bytes()).hexdigest()
    if read_json(publication(SimpleNamespace(out=a.source), "pnapo"))["inputs"]["dataset_sha256"] != dataset_sha:
        raise ValueError("PNAPO was trained on another dataset")
    baselines = {name: method_path(old, name) for name in NAMES}
    test_config = sampling_config(digest, reference=ARM)
    ev.check_cache(out / "eval_config.json", test_config)
    data, manifest = development_prompts(a.source, prompts)
    dev = a.out / DEV_DIR
    dev.mkdir(exist_ok=True)
    dev_path = freeze_prompts(SimpleNamespace(count=N_DEV, out=dev, dry_run=False), data, manifest)
    dev_config = sampling_config(manifest["selected_sha256"], seed=1)
    ev.check_cache(dev / "eval_config.json", dev_config)
    return baselines, prompts, test_config, dev_path, dev_config


def checkpoints(a):
    root = published_checkpoint(a, ARM).parent
    receipt = read_json(publication(a, ARM))
    if receipt["inputs"]["dataset_sha256"] != sha256((a.source / "dataset-complete.json").read_bytes()).hexdigest():
        raise ValueError("v0.3.1 and PNAPO must have identical training data")
    paths = {}
    for step in STEPS:
        folder = root / f"checkpoint-{step}"
        verify_weights(folder)
        if (receipt["checkpoints"][str(step)] != checkpoint_identity(folder)
                or not (folder / "training_state.pt").is_file()):
            raise ValueError(f"Incomplete or modified checkpoint at {folder}")
        paths[step] = folder
    return paths


def choose(summary, paths):
    """Use only development WR. Break maximin ties by mean WR, then earlier update."""
    if summary["n_images_per_method"] != N_DEV or set(summary["metrics"]) != set(PAPER_METRICS):
        raise ValueError("Checkpoint selection requires the complete development panel")
    rows = {}
    for step in paths:
        pair = summary["win_rate"]["all"][f"v031_{step} vs pnapo"]
        rates = {m: pair[m]["wr"] for m in PAPER_METRICS}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in rates.values()):
            raise ValueError("Invalid development win rates")
        rows[str(step)] = dict(wr=rates, minimum=min(rates.values()), mean=fmean(rates.values()))
    best = max(paths, key=lambda s: (rows[str(s)]["minimum"], rows[str(s)]["mean"], -s))
    return dict(step=best, checkpoint=str(paths[best]), identity=checkpoint_identity(paths[best]),
                rule="max minimum WR vs PNAPO, then mean WR, then earlier step", candidates=rows)


def evaluate(args, count):
    ev.generate_and_score(args)
    root = Path(ev.proto_dir(args))
    for name in args.names:
        if any(not ev.image_path(root / name, i, args.seeds[0]).is_file() for i in range(count)):
            raise ValueError(f"{name}: expected {count} PNG images")
    summary = ev.summarize(args)
    if summary["n_images_per_method"] != count:
        raise ValueError("Incorrect prompt count")
    return summary


def comparison_report(root, chosen, results):
    """Also provide 95% family-wise intervals across the five PNAPO comparisons."""
    _, _, scores = load_scores(root)
    diff = scores[ARM] - scores["pnapo"]
    wins = (diff > 0) + .5 * (diff == 0)
    n = len(wins)
    rng = np.random.default_rng(0)
    means = np.concatenate([wins[rng.integers(n, size=(100, n), dtype=np.int32)].mean(1) for _ in range(100)])
    tail = .025 / len(PAPER_METRICS)
    lower, upper = np.quantile(means, [tail, 1 - tail], axis=0)
    lines = ["# FlowRatio v0.3.1 vs PNAPO", "",
             f"Checkpoint {chosen['step']} was selected on {N_DEV} independent development prompts.",
             f"Test results use {n:,} paired OPDv1 prompts at CFG 1, 1024 × 1024 and 50 Euler steps.",
             "Ties count as half a win. The last column uses Bonferroni correction across five metrics.", "",
             "| Metric | Win rate | 95% CI | Family-wise 95% CI |", "|---|---:|---:|---:|"]
    for j, metric in enumerate(PAPER_METRICS):
        entry = results[metric]
        if not math.isclose(entry["wr"], float(wins[:, j].mean())):
            raise ValueError(f"Inconsistent win direction for {metric}")
        lo, hi = entry["ci"]
        entry["family_ci95"] = [float(lower[j]), float(upper[j])]
        lines.append(f"| {ev.TABLE_DISPLAY_METRICS[metric][0]} | {entry['wr']:.1%} | "
                     f"[{lo:.1%}, {hi:.1%}] | [{lower[j]:.1%}, {upper[j]:.1%}] |")
    lines += ["", "[Median scores and intervals](median-ci.md) · [All comparisons](summary.md)"]
    (root / "vs-pnapo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(a):
    if a.stage == "train":
        a.pair_count, a.train_steps, a.pairs_per_update, a.dry_run = 15000, 1380, 32, False
        run_train(a, ARM, data_source=a.source, max_epochs=3)
        checkpoints(a)
        return

    baselines, prompts, test_config, dev_path, dev_config = setup(a)
    if a.stage == "prepare":
        from prepare_sd3m_v04_data import check_dataset
        check_dataset(a.source, expected_pairs=15000)
        cfg = render_args(prompts.parent, prompts, baselines, test_config, report=False)
        reused = reuse_images(cfg, a.previous / TEST_DIR / Path(ev.proto_dir(cfg)).name, NAMES, require_scores=True)
        print(f"Validated 15K pairs, {N_DEV} development and {N_EVAL} frozen test prompts. Reused {reused}")
        return

    paths = checkpoints(a)
    selection = a.out / "selection.json"
    if a.stage == "select":
        methods = {f"v031_{step}": folder for step, folder in paths.items()}
        methods["pnapo"] = baselines["pnapo"]
        cfg = render_args(dev_path.parent, dev_path, methods, dev_config, report=False)
        summary = evaluate(cfg, N_DEV)
        chosen = choose(summary, paths)
        chosen["dev_config"] = dev_config
        ev.check_cache(selection, chosen)
        print(f"Selected {chosen['checkpoint']} on the {N_DEV} development prompts", flush=True)
        return

    chosen = read_json(selection)
    selected = paths[chosen["step"]]
    if chosen["identity"] != checkpoint_identity(selected) or chosen["dev_config"] != dev_config:
        raise ValueError("Checkpoint or development settings changed after selection")
    cfg = render_args(prompts.parent, prompts, {ARM: selected, **baselines}, test_config)
    cfg.bootstrap = 10_000
    root = Path(ev.proto_dir(cfg))
    reuse_images(cfg, a.previous / TEST_DIR / root.name, NAMES, require_scores=True)
    summary = evaluate(cfg, N_EVAL)
    report_medians(root)
    results = summary["win_rate"]["all"][f"{ARM} vs pnapo"]
    comparison_report(root, chosen, results)
    write_json(a.out / "complete.json", dict(selected_step=chosen["step"], checkpoint=str(selected),
               summary=str(root / "summary.md"), median_ci=str(root / "median-ci.md"), n_test=N_EVAL,
               comparison=str(root / "vs-pnapo.md"),
               wr_vs_pnapo=results, all_reach_60_percent=all(results[m]["wr"] >= .6 for m in PAPER_METRICS)))
    print(f"Completed {ARM}, selected step {chosen['step']}. Report at {root / 'summary.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="15K pairs and PNAPO run")
    parser.add_argument("--previous", type=Path, required=True, help="completed CFG 1 v0.3 3-epoch comparison")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=("prepare", "train", "select", "test"))
    a = parser.parse_args()
    a.source, a.previous, a.out = (p.resolve() for p in (a.source, a.previous, a.out))
    if (any(a.out.is_relative_to(p) or p.is_relative_to(a.out) for p in (a.source, a.previous))
            or any(ch in str(a.out) + str(a.source) for ch in ",[*?")):
        parser.error("Provide a separate output directory and literal input paths")
    a.out.mkdir(parents=True, exist_ok=True)
    with FileLock(a.out / ".stage.lock", timeout=0):
        run(a)


if __name__ == "__main__":
    main()
