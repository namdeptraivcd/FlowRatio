"""Compute percentile bootstrap intervals for OPDv1 median and mean scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from eval import TABLE_DISPLAY_METRICS, model_labels
from eval_sd3m_v04 import PAPER_METRICS
from pv01.artifacts import read_json, write_json


def load_scores(root, *, base_only=False):
    summary = read_json(root / "summary.json")
    protocol = read_json(root / "protocol.json")
    prompts = read_json(root / "prompts.json")
    if (len(protocol["seeds"]) != 1 or len(prompts) != summary["n_images_per_method"]
            or not prompts or any(not tag.startswith("opdv1") for tag, _ in prompts)):
        raise ValueError(f"{root}: expected one complete OPDv1 score row per prompt")
    if not set(PAPER_METRICS) <= set(summary["metrics"]):
        raise ValueError(f"{root}: expected all five OPDv1 metrics")
    names = ("base",) if base_only else tuple(summary["median"]["all"])
    seed = protocol["seeds"][0]
    scores = {}
    for name in names:
        rows = {}
        for shard in sorted((root / name).glob("scores.shard*.jsonl")):
            with shard.open(encoding="utf-8") as stream:
                for row in map(json.loads, stream):
                    i = row["i"]
                    if (not 0 <= i < len(prompts) or i in rows
                            or row["s"] != seed or row["set"] != prompts[i][0]):
                        raise ValueError(f"{shard}: unexpected or duplicate score row {i}")
                    rows[i] = [row[metric] for metric in PAPER_METRICS]
        if len(rows) != len(prompts):
            raise ValueError(f"{root / name}: expected {len(prompts):,} score rows")
        values = np.asarray([rows[i] for i in range(len(prompts))], dtype=np.float64)
        expected = [summary["median"]["all"][name][metric] for metric in PAPER_METRICS]
        if not np.isfinite(values).all() or not np.array_equal(np.median(values, axis=0), expected):
            raise ValueError(f"{root / name}: cached scores differ from summary")
        if "mean" in summary:
            means = [summary["mean"]["all"][name][metric] for metric in PAPER_METRICS]
            if not np.allclose(values.mean(axis=0), means, rtol=1e-10, atol=1e-12):
                raise ValueError(f"{root / name}: cached means differ from summary")
        scores[name] = values
    return prompts, protocol, scores


def bootstrap_scores(scores, repetitions, statistic):
    n_prompts = len(next(iter(scores.values())))
    draws = {name: np.empty((repetitions, len(PAPER_METRICS))) for name in scores}
    rng = np.random.default_rng(0)
    for start in range(0, repetitions, 128):
        stop = min(start + 128, repetitions)
        indices = rng.integers(n_prompts, size=(stop - start, n_prompts), dtype=np.int32)
        for name, values in scores.items():
            draws[name][start:stop] = statistic(values[indices], axis=1)
    return draws


def intervals(estimates, draws, field="median"):
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    return {m: {field: float(value), "ci95": [float(lower), float(upper)]}
            for m, value, lower, upper in zip(PAPER_METRICS, estimates, lo, hi)}


def format_row(label, estimates, field="median"):
    cells = [label]
    for metric in PAPER_METRICS:
        _, scale, digits = TABLE_DISPLAY_METRICS[metric]
        point = estimates[metric]
        lo, hi = point["ci95"]
        cells.append(f"{point[field] * scale:.{digits}f} [{lo * scale:.{digits}f}, {hi * scale:.{digits}f}]")
    return "| " + " | ".join(cells) + " |"


def run(root, baseline=None, repetitions=10_000):
    prompts, protocol, scores = load_scores(root)
    labels = model_labels(SimpleNamespace(model=protocol["model"]["id"]))
    if baseline is not None:
        other_prompts, other_protocol, other = load_scores(baseline, base_only=True)
        if (other_prompts != prompts or other_protocol["seeds"] != protocol["seeds"]
                or other_protocol["model"] != protocol["model"] or "base" not in scores):
            raise ValueError("Both Base evaluations must use the same model, prompts, and per-prompt seeds")
        scores["base_control"] = other["base"]
        labels["base"] = f"SD3-M Base ({root.name})"
        labels["base_control"] = f"SD3-M Base ({baseline.name})"

    for field, statistic in (("median", np.median), ("mean", np.mean)):
        write_report(root, baseline, scores, labels, repetitions, field, statistic)


def write_report(root, baseline, scores, labels, repetitions, field, statistic):
    n = len(next(iter(scores.values())))
    points = {name: statistic(values, axis=0) for name, values in scores.items()}
    draws = bootstrap_scores(scores, repetitions, statistic)
    estimates = {name: intervals(points[name], draws[name], field) for name in scores}
    result = dict(n_prompts=n, bootstrap_repetitions=repetitions, confidence_level=0.95, scores=estimates)

    columns = ["Model", *(TABLE_DISPLAY_METRICS[m][0] for m in PAPER_METRICS)]
    lines = [
        f"# OPDv1 {field} scores with 95% confidence intervals ({n:,} prompts)",
        "",
        f"Each cell shows the {field} and its 95% percentile interval from {repetitions:,} prompt bootstrap resamples.",
        "HPSv2.1 and CLIP ViT-H/14 are displayed on the ×100 scale.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
        *(format_row(labels.get(name, name), values, field) for name, values in estimates.items()),
    ]
    if baseline is not None:
        delta = intervals(points["base"] - points["base_control"], draws["base"] - draws["base_control"], field)
        result["baseline_eval"] = str(baseline)
        result[f"paired_{field}_difference"] = delta
        lines.append(format_row(f"Change in {field} vs previous Base", delta, field))
        lines.extend(["", "The change uses the same resampled prompt indices in both Base runs."])
    write_json(root / f"{field}-ci.json", result)
    report = root / f"{field}-ci.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {report}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--baseline-eval", type=Path, help="compare with the Base scores from a previous run")
    args = parser.parse_args()
    try:
        run(args.eval_dir.resolve(), args.baseline_eval.resolve() if args.baseline_eval else None)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
