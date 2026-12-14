"""Sanity checks and statistics of a generated pair dataset (run before training).

  python inspect_pairs.py --data "data/pairs_r512_s50/shard_*"
Prints: pairs per shard, reward / delta_r quantiles (x dr_scale), PNAPO's f(delta_r), v0.1's soft labels,
FlowRatio v0.2 pair-KL calibration, share of near-ties, seed -> noise reproducibility, disk usage.
"""
import argparse
import json
import math
import os

import numpy as np

from pv01.data import PairDataset, shard_dirs
from pv01.losses import alpha_for_pair_kl, auto_tau, pair_kl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dr_scale", type=float, default=100.0)
    ap.add_argument("--median_p", type=float, default=0.8)
    a = ap.parse_args()
    dirs = shard_dirs(a.data)
    total, size = 0, 0
    for d in dirs:
        prog = json.load(open(os.path.join(d, "progress.json")))
        info = json.load(open(os.path.join(d, "info.json")))
        n = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
        size += n
        total += prog["done"]
        print(f"{d}: {prog['done']}/{info['n']} pairs, complete={info.get('complete', False)}, {n / 2**30:.2f} GiB")
    ds = PairDataset(a.data, "train", dr_scale=a.dr_scale, check_noise=32)
    va = PairDataset(a.data, "val", dr_scale=a.dr_scale, check_noise=0)
    dr = ds.delta_r()
    q = np.quantile(dr, [0.1, 0.25, 0.5, 0.75, 0.9])
    tau = auto_tau(dr, a.median_p)
    f = 2 / (1 + np.exp(-dr)) - 1
    print(f"\npairs: train {len(ds)}, val {len(va)}, total {total};  disk {size / 2**30:.2f} GiB")
    print(f"delta_r x{a.dr_scale:g} quantiles 10/25/50/75/90%: " + " / ".join(f"{x:.3f}" for x in q))
    print(f"PNAPO f(delta_r) = 2 sigmoid(dr) - 1: median {np.median(f):.3f}, mean {f.mean():.3f}"
          f"  -> typical effective beta = beta x {np.median(f):.3f} x g(n)")
    print(f"v0.1 soft labels: tau = {tau:.4f} (median p = {a.median_p}), p quantiles 10/50/90%: "
          + " / ".join(f"{x:.3f}" for x in 1 / (1 + np.exp(-np.quantile(dr, [0.1, 0.5, 0.9]) / tau))))
    print(f"Pair-KL (train split, nats): alpha=1 -> {pair_kl(dr, 1.0):.4f}, pilot tau -> {pair_kl(dr, tau):.4f}")
    for target in (0.20, 0.35, 0.50):
        try:
            alpha = alpha_for_pair_kl(dr, target)
        except ValueError as exc:
            print(f"  target {target:.2f}: {exc}")
        else:
            print(f"  target {target:.2f}: alpha={alpha:.6g}, achieved={pair_kl(dr, alpha):.6f}")
    print(f"near-ties (delta_r < 0.1): {100 * np.mean(dr < 0.1):.1f}%;  seeds reproduce the sampler noise: OK")
    print("t grid used by the sampler (first/last): "
          f"{ds.info.get('t_grid', [math.nan])[0]:.4f} ... {ds.info.get('t_grid', [math.nan])[-1]:.4f}")


if __name__ == "__main__":
    main()
