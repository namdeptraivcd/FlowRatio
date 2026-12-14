"""Select a v0.4 reward mixture using paired training rewards and historical OPDv1 gains."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.data import read_pair_score_gaps


TARGET_METRICS = ("hpsv2", "pickscore", "imagereward", "clip")
# Keys in the historical summary and in the per-pair score cache.
EVAL_METRICS = {
    "hpsv2_0_fp32": "hpsv2_0_fp32",
    "imagereward": "imagereward",
    "pickscore_cosine": "pickscore",
    "aesthetic_linear_dpo": "aesthetic",
    "clip_linear_dpo": "clip_linear_dpo",
}
MIN_BASE_CORRELATION = 0.05
MIN_AMUL_IMPROVEMENT = 0.005


def candidate_weights():
    """Enumerate mixtures in tenths, retaining both HPS and ImageReward."""
    for hps in range(1, 10):
        for image_reward in range(1, 11 - hps):
            remaining = 10 - hps - image_reward
            for pickscore in range(remaining + 1):
                yield (hps, pickscore, image_reward, remaining - pickscore)


def historical_gains(summary):
    mean = summary["mean"]["opdv1"]
    base, flowratio, pnapo = (mean[name] for name in ("base", "flowratio_v03", "pnapo"))
    gains = np.array([[scores[key] - base[key] for key in EVAL_METRICS] for scores in (flowratio, pnapo)])
    if not np.all(np.isfinite(gains) & (gains > 0)):
        raise ValueError("The v0.4 plan requires positive, finite historical v0.3 and PNAPO gains on all five metrics")
    return gains


def metric_values(values):
    return {key: float(value) if np.isfinite(value) else None for key, value in zip(EVAL_METRICS, values)}


def select_plan(gaps, metric_names, gains, *, amul0=.5, gain_margin=.15, amul_min=.38, amul_max=.50):
    # Exchanging pair order negates all gaps together. The uncentered second moments
    # recover the moments of randomly ordered differences even after HPS winner sorting.
    target = gaps[:, [metric_names.index(name) for name in TARGET_METRICS]]
    observed = gaps[:, [metric_names.index(name) for name in EVAL_METRICS.values()]]
    target_rms = np.sqrt(np.mean(target ** 2, axis=0))
    observed_rms = np.sqrt(np.mean(observed ** 2, axis=0))
    if not (np.all(np.isfinite(target_rms) & (target_rms > 0))
            and np.all(np.isfinite(observed_rms) & (observed_rms > 0))):
        raise ValueError("Planning scores must have positive finite pair RMS for each metric")
    normalized = target / target_rms
    cross = observed.T @ normalized / len(gaps)
    energy = normalized.T @ normalized / len(gaps)
    baseline = cross[:, 0]  # v0.3 used the original HPSv2.1 labels
    correlation = baseline / observed_rms
    stable = correlation >= MIN_BASE_CORRELATION

    def evaluate(counts):
        weights = np.array(counts, dtype=float) / 10
        variance = weights @ energy @ weights
        direction = cross @ weights / np.sqrt(variance) if variance > 1e-12 else np.full(len(EVAL_METRICS), np.nan)
        gain_scale = np.divide(direction, baseline, out=np.full(len(EVAL_METRICS), np.nan),
                               where=stable & (baseline != 0))
        # Only stable positive estimates are usable for all five metrics, including
        # Aesthetic and CLIP-H, which are excluded from TARGET_METRICS.
        constraint = amul0 * gains[0] * gain_scale / ((1 + gain_margin) * gains[1])
        ceiling = float(constraint.min()) if np.all(np.isfinite(constraint) & (constraint > 0)) else None
        limits = metric_values(constraint)
        return {
            "reward_mix": ",".join(f"{name}:{weight:.1f}" for name, weight in zip(TARGET_METRICS, weights) if weight),
            "u_star": ceiling,
            "constraint_by_metric": limits,
            "gain_direction_multiplier": metric_values(gain_scale),
        }, gain_scale

    retained, _ = evaluate((10, 0, 0, 0))
    retained_ceiling = retained["u_star"]
    # Retaining the HPS direction makes the ratio exactly one even if a baseline
    # covariance is close to zero. It does not require estimating a new direction.
    ratios = np.ones(len(EVAL_METRICS))
    if retained_ceiling is None:
        limits = amul0 * gains[0] / ((1 + gain_margin) * gains[1])
        retained_ceiling = float(limits.min())
        retained.update(u_star=retained_ceiling, constraint_by_metric=metric_values(limits),
                        gain_direction_multiplier=metric_values(ratios))
    ranked = sorted((evaluate(counts) for counts in candidate_weights()),
                    key=lambda item: item[0]["u_star"] or -1, reverse=True)
    best, best_ratios = ranked[0]
    if best["u_star"] is None:
        choice, reason = retained, "no stable candidate with positive projected gains on every metric"
    elif best["u_star"] < amul_min:
        choice, reason = retained, "all mixed candidates need a smaller amul than the conservative lower bound"
    elif best["u_star"] < retained_ceiling + MIN_AMUL_IMPROVEMENT:
        choice, reason = retained, "no mixed candidate improves materially over the retained HPS direction"
    else:
        choice, reason, ratios = best, None, best_ratios

    amul = float(np.clip(choice["u_star"], amul_min, amul_max))
    achieved = amul0 / amul * gains[0] * ratios
    selected = dict(choice, amul=amul, predicted_gain=metric_values(achieved),
                    gain_vs_pnapo=metric_values(achieved / gains[1]),
                    predicted_gain_margin_met=bool(np.all(achieved >= (1 + gain_margin) * gains[1] - 1e-12)),
                    kl_multiplier=(amul0 / amul) ** 2, fallback=reason)
    return {
        "selected": selected,
        "retained": retained,
        "candidates": [candidate for candidate, _ in ranked],
        "calibration": {
            "n_training_pairs": len(gaps),
            "target_metrics": list(TARGET_METRICS),
            "target_rms": dict(zip(TARGET_METRICS, target_rms.tolist())),
            "baseline_pair_correlation": metric_values(correlation),
            "unstable_metrics": [name for name, good in zip(EVAL_METRICS, stable) if not good],
            "min_baseline_correlation": MIN_BASE_CORRELATION,
            "min_amul_improvement": MIN_AMUL_IMPROVEMENT,
        },
        "comparison": {"v03_gain": metric_values(gains[0]), "pnapo_gain": metric_values(gains[1]),
                       "v03_reward_mix": "hpsv2:1", "v03_amul": amul0, "gain_margin": gain_margin,
                       "amul_bounds": [amul_min, amul_max]},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="glob matching complete pair shards")
    parser.add_argument("--reward-scores", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True, help="v0.3 OPDv1 summary.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-permille", type=int, default=20)
    parser.add_argument("--gain-margin", type=float, default=.15)
    parser.add_argument("--amul0", type=float, default=.5)
    parser.add_argument("--amul-min", type=float, default=.38)
    parser.add_argument("--amul-max", type=float, default=.50)
    a = parser.parse_args(argv)
    if not (0 <= a.val_permille < 1000 and np.isfinite(a.gain_margin) and a.gain_margin >= 0
            and np.isfinite(a.amul0) and 0 < a.amul_min <= a.amul_max <= a.amul0):
        parser.error("require a valid train split, a nonnegative finite gain margin, and 0 < amul-min <= amul-max <= amul0")
    metric_names = list(dict.fromkeys((*TARGET_METRICS, *EVAL_METRICS.values())))
    signed, masks, _ = read_pair_score_gaps(a.data, a.reward_scores, metric_names, a.val_permille)
    gaps = np.concatenate([values[masks[d]] for d, values in signed.items()], axis=0)
    if not len(gaps):
        raise ValueError("The reward plan requires a nonempty training split")
    summary = read_json(a.summary)
    plan = select_plan(gaps, metric_names, historical_gains(summary), amul0=a.amul0,
                       gain_margin=a.gain_margin, amul_min=a.amul_min, amul_max=a.amul_max)
    plan["comparison"].update(summary=checkpoint_identity(a.summary),
                              historical_images=summary.get("n_images_per_method"),
                              historical_render=summary.get("linear_dpo", {}).get("render"))
    plan["calibration"].update(data=a.data, sidecars=checkpoint_identity(a.reward_scores / "manifest.json"),
                               val_permille=a.val_permille)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, plan)
    selected = plan["selected"]
    print(f"v0.4 plan: {selected['reward_mix']}, amul={selected['amul']:.6g}")
    if selected["fallback"]:
        print(f"Retained HPS direction: {selected['fallback']}")
    print(f"Predicted margin met on all metrics: {selected['predicted_gain_margin_met']}. Plan saved to {a.out}")


if __name__ == "__main__":
    main()
