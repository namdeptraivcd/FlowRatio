"""Train PNAPO and FlowRatio on the same noise-tracked pairs (one LoRA adapter per method).

  torchrun --nproc_per_node 8 train.py --data "data/pairs_s50/shard_*" --out runs/turn1 --methods pnapo,v01

Per micro-batch: timesteps (and xi) shared by all methods, one reference forward per distinct state set (adapters off),
then for every method: activate its adapter, forward, backward.  Each adapter has its own AdamW and its gradients are
all-reduced across ranks by hand (no DDP wrapper, so switching adapters is safe).  Methods therefore see identical
pairs, t and noise (a paired comparison) for less compute than separate runs.

Method registry (--methods, comma separated):
  pnapo        PNAPO Eq. (10): margin -beta(dr,n)(s_w - s_l), dynamic beta f(dr) g(n), x_t on the x0-xT chord
  pnapo_fixed  PNAPO with fixed beta (Table 5 ablation)
  v01          FlowRatio v0.1: M = 2 beta(<g,D>_w - <g,D>_l), soft label p = sigmoid(dr / tau), chord (rho = 1)
  v01_dyn      v0.1 margin with PNAPO's dynamic beta and p = 1 (isolates the removed quadratic term)
  v01_r        v0.1 on the noise bridge rho = --rho_r < 1, refresh noise shared by winner and loser
  dpo          Diffusion/Flow-DPO baseline: fresh noise (rho = 0), fixed beta
  fr           FlowRatio v0.2, default linear margin with a soft target
  pnapo_soft   FlowRatio v0.2 with the full surrogate log-ratio (lambda = 1) and a soft target
  v03          FlowRatio v0.3 shared tracked start, per-chord weights and doubled squared target
  v031         v0.3 with two trajectory draws and a bounded winner correction (single GPU, --n_t 4)
  v032         v0.3 with per-pair winner preservation (CFG 1 by default, single GPU, --n_t 2)
  v033         v0.3 using both tracked starts per pair and the v031 batch winner correction (CFG 1, --n_t 4)
  v04          v0.3 geometry with mixed reward from --reward_mix and target scaling from plan_mix.py
Per-method overrides (one adapter / optimizer each, so a small sweep also shares data and reference forwards):
  --methods "pnapo,v01,v01:lr=1e-5,pnapo:beta=2500"      keys: lr, beta, rho, tau
  --methods "fr:kl=0.35:loss=sq:agg=traj" --n_t 2        v0.2 trajectory squared loss with calibrated target KL
  --methods "v03,v03:tsw=0.6:start=fresh" --n_t 2         shared tracked row and hybrid fresh-start variants
--finetune full trains ONE method on all weights (PNAPO's SD3-M setting: lr 1e-6), with a frozen copy as reference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

from pv01 import flux, v031
from pv01.artifacts import read_json, write_json
from pv01.data import PairDataset, mixed_reward_gaps
from pv01.losses import (alpha_for_pair_kl, auto_tau, bridge_noise, dmean, edit_stats, fr_margin, fr_objective,
                         interpolate, pair_kl, pnapo_f, pnapo_g, pnapo_loss, s_score, sample_t, sample_t_strat,
                         sampler_times, shared_start_noises, soft_labels, v01_loss)
from pv01.sd3 import LORA_TARGETS, adapters_disabled, velocity

ROW_FLOWRATIO = dict(kind="fr", rho=1.0, label="soft", lam=0.0, loss="sq", kl=0.35,
                     agg="traj", tsw=0.0, start="row", wt=True)

METHODS = {
    "pnapo": dict(kind="pnapo", rho=1.0, dyn=True),
    "pnapo_fixed": dict(kind="pnapo", rho=1.0, dyn=False),
    "v01": dict(kind="v01", rho=1.0, label="soft"),
    "v01_dyn": dict(kind="v01", rho=1.0, label="dyn"),
    "v01_r": dict(kind="v01", rho="rho_r", label="soft"),
    "dpo": dict(kind="pnapo", rho=0.0, dyn=False),
    "fr": dict(kind="fr", rho=1.0, label="soft", lam=0.0),
    "pnapo_soft": dict(kind="fr", rho=1.0, label="soft", lam=1.0),
    "v03": dict(ROW_FLOWRATIO, amul=0.5),
    "v031": dict(ROW_FLOWRATIO, amul=0.5),
    "v032": dict(ROW_FLOWRATIO, amul=0.5),
    "v033": dict(ROW_FLOWRATIO, amul=0.5),
    "v04": dict(ROW_FLOWRATIO, amul=0.43),
}

FR_DEFAULTS = dict(alpha=None, kl=None, loss="logistic", wt=False, agg="per_t", sba_s=4.0,
                   amul=1.0, tsw=1.0, start="row")


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--require_cuda", action="store_true")
    ap.add_argument("--transformer_config", default=None, help="tests: tiny random transformer config (json)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="pnapo,v01")
    ap.add_argument("--finetune", default="lora", choices=["lora", "full"])
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5, help="LoRA default; PNAPO full fine-tune uses 1e-6")
    ap.add_argument("--warmup", type=int, default=500)
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--max_steps", type=int, default=2000)
    budget.add_argument("--max_epochs", type=int, help="stop after this many passes of the training batches")
    ap.add_argument("--batch_pairs", type=int, default=1, help="pairs per GPU per micro-step")
    ap.add_argument("--grad_accum", type=int, default=8, help="PNAPO: 8 GPUs x 1 pair x 8 = 64 pairs / step")
    ap.add_argument("--beta", type=float, default=5000.0, help="PNAPO SD3-M value (dimension-mean convention)")
    ap.add_argument("--dr_scale", type=float, default=100.0, help="delta_r units: HPSv2.1 x 100, as in PNAPO tables")
    ap.add_argument("--min_delta_r", type=float, default=0.0, help="drop pairs with scaled delta_r below this")
    ap.add_argument("--reward_mix", help="optional metric:weight list, e.g. hpsv2:1,pickscore:1,imagereward:1")
    ap.add_argument("--reward_scores", help="score directory from rescore_pairs.py for --reward_mix")
    ap.add_argument("--n1", type=int, default=1000)
    ap.add_argument("--n2", type=int, default=2000)
    ap.add_argument("--v01_tau", type=float, default=-1.0, help="< 0: auto, median soft label = --v01_median_p")
    ap.add_argument("--v01_median_p", type=float, default=0.8)
    ap.add_argument("--v01_loss", default="logistic", choices=["logistic", "sba"])
    ap.add_argument("--rho_r", type=float, default=0.9)
    ap.add_argument("--t_mode", default="uniform", choices=["uniform", "grid", "logit_normal"])
    ap.add_argument("--t_min", type=float, default=1e-3)
    ap.add_argument("--n_t", type=int, default=1, help="time strata per pair for FlowRatio trajectory training")
    ap.add_argument("--wt_pairs", type=int, default=32, help="training pairs to calibrate the time weights")
    ap.add_argument("--wt_bins", type=int, default=16, help="timestep bins for reference residual calibration")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--winner_cap", type=float, default=0.15, help="auxiliary/main gradient norm cap before clipping")
    ap.add_argument("--winner_decay", type=float, default=0.9, help="v031/v033 winner EMA decay per update")
    ap.add_argument("--min_lr", type=float, default=5e-6, help="cosine floor after the LR plateau")
    ap.add_argument("--resume", action="store_true", help="v031/v032/v033 and FLUX PNAPO: resume optimizer state")
    ap.add_argument("--hold_steps", type=int, help="v032: last update on the LR plateau, including warmup")
    ap.add_argument("--winner_cfg", type=float, help="v032: winner guidance, default 1 (conditional only)")
    ap.add_argument("--winner_huber", type=float, help="v032: Huber transition in beta-scaled units")
    ap.add_argument("--null_condition", help="v032: cached empty SD3 prompt, only for --winner_cfg > 1")
    ap.add_argument("--mixed_precision", default="bf16", choices=["bf16", "no"])
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--val_permille", type=int, default=20)
    ap.add_argument("--val_pairs", type=int, default=64)
    ap.add_argument("--val_batch_pairs", type=int, default=8)
    ap.add_argument("--val_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--save_each_epoch", action="store_true", default=argparse.SUPPRESS,
                    help="Finish the partial batch at every epoch boundary and checkpoint there")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if min(a.max_steps, a.batch_pairs, a.grad_accum) < 1 or (a.max_epochs is not None and a.max_epochs < 1):
        ap.error("require positive training steps, epochs, batch size and gradient accumulation")
    if a.n_t < 1 or a.wt_pairs < 1 or a.wt_bins < 2 or not 0 <= a.t_min < 1:
        ap.error("require n_t >= 1, wt_pairs >= 1, wt_bins >= 2, and 0 <= t_min < 1")
    if a.n_t > 1 and a.t_mode == "logit_normal":
        ap.error("stratified timesteps require --t_mode uniform or grid")
    if bool(a.reward_mix) != bool(a.reward_scores):
        ap.error("use --reward_mix and --reward_scores together")
    names = {tok.strip().split(":")[0] for tok in a.methods.split(",")}
    epoch_pnapo = a.methods == "pnapo" and bool(a.max_epochs) and getattr(a, "save_each_epoch", False)
    if a.model == flux.MODEL:
        if (a.methods not in ("v033", "pnapo") or a.finetune != "lora" or a.reward_mix
                or not a.max_epochs or not getattr(a, "save_each_epoch", False)
                or not 0 < a.min_lr <= a.lr or a.warmup < 0 or a.val_every < 1 or a.val_pairs < 1
                or (epoch_pnapo and a.n_t != 1)):
            ap.error("FLUX requires v033 or pnapo LoRA, epoch saves, a valid cosine floor and original labels")
    if epoch_pnapo:
        if (a.finetune != "lora" or a.reward_mix or a.n_t != 1
                or not 0 < a.min_lr <= a.lr or a.warmup < 0 or a.val_every < 1 or a.val_pairs < 1):
            ap.error("epoch-checkpointed PNAPO requires one LoRA, --n_t 1, a valid cosine floor and original labels")
    extra = ("winner_cfg", "winner_huber", "null_condition", "hold_steps")
    if "v032" in names:
        if (a.methods != "v032" or a.n_t != 2 or a.t_mode != "uniform" or a.finetune != "lora"
                or a.reward_mix or not a.max_epochs or a.save_every < 1 or a.val_every < 1 or a.val_pairs < 1):
            ap.error("v032 requires a single LoRA, --n_t 2, uniform time, original rewards, --max_epochs and saves")
        if a.winner_cfg is None:
            a.winner_cfg = 1.0
        if (a.winner_huber is None or a.hold_steps is None
                or not (0 < a.min_lr <= a.lr and 0 <= a.winner_cap <= 1 and 0 <= a.warmup <= a.hold_steps
                        and 1 <= a.winner_cfg < math.inf and 0 < a.winner_huber < math.inf)):
            ap.error("v032 requires valid LR/hold steps, cap, --winner_cfg and --winner_huber")
        if (a.winner_cfg > 1) != bool(a.null_condition):
            ap.error("v032 requires --null_condition only when --winner_cfg > 1")
    else:
        # Keep serialized arguments for existing experiments unchanged on resume.
        if any(getattr(a, k) is not None for k in extra):
            ap.error("guided winner settings require v032")
        for k in extra:
            delattr(a, k)
    if names & {"v031", "v033"}:
        if (a.methods not in ("v031", "v033") or a.n_t != 4 or a.t_mode != "uniform" or a.finetune != "lora"
                or a.reward_mix or not a.max_epochs or a.save_every < 1 or a.val_every < 1 or a.val_pairs < 1):
            ap.error("v031/v033 require one LoRA, --n_t 4, uniform time, original rewards, --max_epochs and saves")
        if not (0 < a.min_lr <= a.lr and 0 <= a.winner_cap <= 1 and 0 <= a.winner_decay < 1 and a.warmup >= 0):
            ap.error("invalid batch winner LR, warmup, cap or decay")
    elif a.resume and a.methods != "v032" and not epoch_pnapo:
        ap.error("--resume requires v031, v032, v033 or epoch-checkpointed PNAPO")
    if getattr(a, "save_each_epoch", False) and a.methods not in ("v032", "v033") and not epoch_pnapo:
        ap.error("--save_each_epoch requires v032, v033 or epoch-checkpointed PNAPO")
    return a


def parse_methods(spec: str, a):
    """'pnapo,v01:lr=1e-5:beta=2500' -> {adapter_name: spec dict}."""
    out = {}
    for tok in [x.strip() for x in spec.split(",") if x.strip()]:
        base, *kvs = tok.split(":")
        if base not in METHODS:
            raise ValueError(f"unknown method {base}; choose from {', '.join(METHODS)}")
        sp = dict(METHODS[base], base=base, lr=a.lr, beta=a.beta, tau=None)
        if sp["rho"] == "rho_r":
            sp["rho"] = a.rho_r
        overrides = {}
        for item in kvs:
            key, sep, value = item.partition("=")
            if not sep or not value or key in overrides:
                raise ValueError(f"invalid or duplicate override {item!r} in {tok}")
            overrides[key] = value
        if sp["kind"] == "fr" or set(overrides) & (FR_DEFAULTS.keys() | {"lam", "label"}):
            lam = sp.get("lam", float(sp["kind"] == "pnapo"))
            label = sp.get("label", "dyn" if sp.get("dyn") else "hard")
            sp = dict(FR_DEFAULTS | sp, kind="fr", lam=lam, label=label)
            if base in ("v03", "v04") and ("alpha" in overrides or "tau" in overrides) and "kl" not in overrides:
                sp["kl"] = None
        for key, value in overrides.items():
            if key in ("lr", "beta", "rho", "tau", "alpha", "kl", "lam", "sba_s", "tsw", "amul"):
                sp[key] = float(value)
                if not math.isfinite(sp[key]):
                    raise ValueError(f"{key} must be finite in {tok}")
            elif key in ("loss", "agg", "label", "start"):
                sp[key] = value
            elif key == "wt" and value in ("0", "1"):
                sp[key] = value == "1"
            else:
                raise ValueError(f"unknown or invalid override {key}={value!r} in {tok}")
        if sp["lr"] <= 0 or sp["beta"] <= 0 or not 0 <= sp["rho"] <= 1:
            raise ValueError(f"require lr > 0, beta > 0, and 0 <= rho <= 1 in {tok}")
        if sp["tau"] is not None and sp["tau"] <= 0:
            raise ValueError(f"tau must be positive in {tok}")
        if sp["kind"] == "fr":
            if not 0 <= sp["lam"] <= 1 or sp["sba_s"] <= 0:
                raise ValueError(f"require 0 <= lam <= 1 and sba_s > 0 in {tok}")
            if not 0 <= sp["tsw"] <= 1 or sp["amul"] <= 0 or sp["start"] not in ("row", "fresh"):
                raise ValueError(f"require 0 <= tsw <= 1, amul > 0 and start=row or fresh in {tok}")
            if sp["tsw"] < 1 and sp["rho"] != 1:
                raise ValueError(f"{tok}: shared-start switching uses tracked chords (rho=1) below tsw")
            if sp["label"] not in ("soft", "hard", "dyn") or sp["agg"] not in ("per_t", "traj"):
                raise ValueError(f"invalid label or aggregation in {tok}")
            target_keys = [key for key in ("alpha", "tau", "kl") if sp[key] is not None]
            if sp["loss"] not in ("logistic", "sq", "sba"):
                raise ValueError(f"unknown loss in {tok}")
            if sp["label"] != "soft" and (sp["loss"] != "logistic" or target_keys or sp["amul"] != 1):
                raise ValueError(f"{tok}: hard and dynamic labels require logistic loss and no finite target")
            if len(target_keys) > 1 or any(sp[key] <= 0 for key in target_keys):
                raise ValueError(f"{tok}: specify at most one positive alpha, tau or kl")
        name = re.sub(r"[^A-Za-z0-9_]", "_", tok.replace(".", "p"))
        if name in out:
            raise ValueError(f"duplicate adapter name for {tok}")
        out[name] = sp
    if not out:
        raise ValueError("at least one training method is required")
    return out


def interpolate_weights(t, centers, weights):
    """Linearly interpolate an evenly spaced calibration table with constant endpoints."""
    position = ((t - centers[0]) / (centers[1] - centers[0])).clamp(0, len(centers) - 1)
    left = position.floor().long()
    right = (left + 1).clamp(max=len(centers) - 1)
    return torch.lerp(weights[left], weights[right], position - left)


def setup_dist(require_cuda=False):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    has_cuda = torch.cuda.is_available()
    if require_cuda and not has_cuda:
        raise RuntimeError("Training requires CUDA")
    local = int(os.environ.get("LOCAL_RANK", "0"))
    dev = torch.device(f"cuda:{local}") if has_cuda else torch.device("cpu")
    if has_cuda:
        torch.cuda.set_device(dev)
    if world > 1:
        backend = "nccl" if has_cuda else "gloo"
        torch.distributed.init_process_group(backend)
        rank = torch.distributed.get_rank()
    else:
        rank = 0
    return rank, world, dev


def allreduce_mean(params, world):
    if world == 1:
        return
    grads = [p.grad for p in params if p.grad is not None]
    for i in range(0, len(grads), 64):                      # buckets of tensors
        chunk = grads[i:i + 64]
        flat = torch.cat([g.reshape(-1) for g in chunk])
        torch.distributed.all_reduce(flat)
        flat /= world
        o = 0
        for g in chunk:
            g.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()


def load_transformer(a, dtype):
    if a.model == flux.MODEL:
        from diffusers import FluxTransformer2DModel as Transformer
    else:
        from diffusers import SD3Transformer2DModel as Transformer
    if a.transformer_config:
        torch.manual_seed(1234)                              # identical tiny weights in every process
        return Transformer.from_config(json.load(open(a.transformer_config))).to(dtype)
    return Transformer.from_pretrained(a.model, subfolder="transformer", revision=a.revision, torch_dtype=dtype)


def main(argv=None):
    a = parse(argv)
    specs = parse_methods(a.methods, a)
    if any(spec["base"] == "v04" for spec in specs.values()) and not a.reward_mix:
        raise ValueError("FlowRatio v0.4 requires --reward_mix and --reward_scores from its plan")
    rank, world, dev = setup_dist(a.require_cuda)
    batch_winner = a.methods in ("v031", "v033")
    balanced_rows = a.methods == "v033"
    use_v032 = a.methods == "v032"
    save_each_epoch = getattr(a, "save_each_epoch", False)
    use_null = use_v032 and a.winner_cfg > 1
    guarded = batch_winner or use_v032
    is_flux = a.model == flux.MODEL
    epoch_pnapo = a.methods == "pnapo" and bool(a.max_epochs) and save_each_epoch
    predict = flux.velocity if is_flux else velocity
    checkpointed = guarded or is_flux or epoch_pnapo
    if checkpointed and world != 1:
        raise ValueError(f"{a.methods} requires one process for resumable updates")
    methods = list(specs)
    state_keys = {}
    for m, spec in specs.items():
        tsw = spec.get("tsw", 1.0)
        state_keys[m] = (spec["rho"], tsw, spec["start"] if tsw < 1.0 else None)
    shared_starts = {start for _, _, start in state_keys.values()}
    bridge_draws = any(rho < 1.0 for rho, _, _ in state_keys.values())
    if a.finetune == "full":
        assert len(methods) == 1, "--finetune full trains one method per run"
    assert a.finetune == "full" or a.rank == a.lora_alpha, "saved LoRA files carry no alpha: keep lora_alpha == rank"
    amp = a.mixed_precision == "bf16" and dev.type == "cuda"
    wdtype = torch.bfloat16 if amp else torch.float32
    os.makedirs(a.out, exist_ok=True)

    # ------------------------------------------------------------------ data
    reward_gaps, mix_info = None, None
    if a.reward_mix:
        reward_gaps, mix_info = mixed_reward_gaps(a.data, a.reward_scores, a.reward_mix, a.val_permille, a.dr_scale)
    ds = PairDataset(a.data, "train", a.val_permille, a.dr_scale, a.min_delta_r, reward_gaps=reward_gaps)
    val = PairDataset(a.data, "val", a.val_permille, a.dr_scale, 0.0, limit=a.val_pairs, reward_gaps=reward_gaps)
    global_micro_batch = world * a.batch_pairs
    usable_pairs = (len(ds) // global_micro_batch) * global_micro_batch
    if not usable_pairs:
        raise ValueError(f"Training needs at least {global_micro_batch} eligible train pairs")
    if (balanced_rows or is_flux or epoch_pnapo) and usable_pairs != len(ds):
        raise ValueError("The microbatch size must divide the number of training pairs")
    total_micro = a.max_steps * a.grad_accum
    micro_per_epoch = usable_pairs // global_micro_batch
    updates_per_epoch = math.ceil(micro_per_epoch / a.grad_accum)
    if a.max_epochs is not None:
        total_micro = a.max_epochs * micro_per_epoch
        a.max_steps = (total_micro + a.grad_accum - 1) // a.grad_accum
        if save_each_epoch:
            a.max_steps = a.max_epochs * updates_per_epoch
    if batch_winner or is_flux or epoch_pnapo:
        hold_steps = updates_per_epoch
        if a.warmup > hold_steps:
            raise ValueError(f"{a.methods} warmup must finish within the first epoch")
    if use_v032:
        from pv01.v032 import GuidedWinnerControl, winner_confidence
        hold_steps = a.hold_steps
    if use_v032 or balanced_rows or is_flux or epoch_pnapo:
        if (use_v032 and hold_steps >= a.max_steps) or not len(val):
            raise ValueError(f"{a.methods} requires a valid schedule and nonempty held-out validation data")
        if ds.info["model"] != a.model or ds.info["revision"] != a.revision:
            raise ValueError(f"{a.methods} conditioning and training must use the original model and revision")
        if use_null:
            from pv01.v032_condition import load_condition
            null_pe, null_po = load_condition(a.null_condition, ds.info, dev)
        else:
            for directory in ds.dirs:
                info = read_json(Path(directory) / "info.json")
                if (info.get("cfg"), info.get("model"), info.get("revision")) != (1., a.model, a.revision):
                    raise ValueError(f"{directory}: expected CFG 1 pairs from the same model and revision")
                if is_flux and (not info.get("complete") or info.get("lora") != "none"
                                or info.get("label_reward") != "hpsv2"):
                    raise ValueError(f"{directory}: expected complete FLUX base pairs ranked by HPSv2.1")
    grid = ds.info.get("t_grid")
    if a.t_mode == "grid":
        if any(read_json(Path(directory) / "info.json").get("t_grid") != grid for directory in ds.dirs[1:]):
            raise ValueError("Sampler t_grid differs between training shards")
        grid = sampler_times(grid, a.t_min)
    dr_all = ds.delta_r()
    tau = a.v01_tau if a.v01_tau > 0 else auto_tau(dr_all, a.v01_median_p)
    for spec in specs.values():
        if spec["kind"] == "fr" and spec["label"] == "soft":
            alpha = (alpha_for_pair_kl(dr_all, spec["kl"]) if spec["kl"] is not None
                     else spec["alpha"] or spec["tau"] or tau)
            spec.update(alpha=alpha, pair_kl=pair_kl(dr_all, alpha))
            if spec["amul"] != 1:
                effective_alpha = alpha * spec["amul"]
                if not math.isfinite(effective_alpha) or effective_alpha <= 0:
                    raise ValueError("Effective alpha must be positive and finite")
                spec.update(effective_alpha=effective_alpha, target_pair_kl=pair_kl(dr_all, effective_alpha))
    stats = dict(n_train=len(ds), n_val=len(val), tau=tau, dr_median=float(np.median(dr_all)),
                 dr_q10=float(np.quantile(dr_all, 0.1)), dr_q90=float(np.quantile(dr_all, 0.9)),
                 f_dr_median=float(2 / (1 + math.exp(-float(np.median(dr_all)))) - 1))
    if a.max_epochs is not None:
        stats.update(pairs_per_epoch=usable_pairs, planned_pair_exposures=total_micro * global_micro_batch)
    if use_v032:
        # Alpha before the v03 margin multiplier measures training-label confidence.
        # A global normalizer preserves relative trust across accumulation boundaries.
        confidence_alpha = specs["v032"]["alpha"]
        mean_confidence = float(winner_confidence(torch.from_numpy(dr_all), confidence_alpha, 1.).mean())
        if not math.isfinite(mean_confidence) or mean_confidence <= 0:
            raise ValueError("v032 needs nonzero training reward gaps")
        stats.update(winner_confidence_alpha=confidence_alpha, winner_confidence_mean=mean_confidence)

    # ------------------------------------------------------------------ model
    tr = load_transformer(a, wdtype)
    ref_model = None
    params = {}
    if a.finetune == "lora":
        from peft import LoraConfig
        tr.requires_grad_(False)
        for m in methods:
            torch.manual_seed(a.seed)                                      # same initialization across methods and ranks
            tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.lora_alpha, init_lora_weights="gaussian",
                                      target_modules=flux.LORA_TARGETS if is_flux else LORA_TARGETS), adapter_name=m)
        for m in methods:
            params[m] = [p for n, p in tr.named_parameters() if "lora_" in n and f".{m}." in n]
            for p in params[m]:
                p.data = p.data.float()
            assert params[m], f"no LoRA parameters found for adapter {m}"
    else:
        ref_model = load_transformer(a, wdtype).to(dev).eval().requires_grad_(False)
        tr = tr.float()
        params[methods[0]] = list(tr.parameters())
    tr.to(dev)
    if world > 1:                                                          # ranks start from identical weights
        with torch.no_grad():
            for m in methods:
                for p in params[m]:
                    torch.distributed.broadcast(p.data, src=0)
    if a.gradient_checkpointing:
        tr.enable_gradient_checkpointing()
    opts = {m: torch.optim.AdamW(params[m], lr=specs[m]["lr"], betas=(0.9, 0.999), weight_decay=0.0,
                                eps=1e-8, foreach=False if a.finetune == "full" else None)
            for m in methods}
    warm = lambda step: min(1.0, (step + 1) / max(1, a.warmup))           # PNAPO: linear warmup, then constant
    control = None
    if batch_winner:
        control = v031.WinnerControl(params[a.methods], a.beta, a.winner_cap, a.winner_decay)
    if use_v032:
        control = GuidedWinnerControl(params["v032"], a.beta, a.winner_cap, a.winner_cfg, a.winner_huber)

    def policy(m, X, T, pe, po):
        if a.finetune == "lora":
            tr.set_adapter(m)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return predict(tr, X, T, pe, po, wdtype).float()

    @torch.no_grad()
    def reference(X, T, pe, po):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            if ref_model is not None:
                return predict(ref_model, X, T, pe, po, wdtype).float()
            with adapters_disabled(tr):
                return predict(tr, X, T, pe, po, wdtype).float()

    def states(b, t, ew, el):
        xtw, xtl = interpolate(b["x0_w"], ew, t), interpolate(b["x0_l"], el, t)
        return torch.cat([xtw, xtl]), (ew - b["x0_w"], el - b["x0_l"])

    @torch.no_grad()
    def calibrate_weights(rho, include_cross):
        edges = torch.linspace(a.t_min, 1.0, a.wt_bins + 1, device=dev)
        centers = (edges[:-1] + edges[1:]) * 0.5
        energy = torch.zeros_like(centers)
        cross_energy = torch.zeros_like(centers) if include_cross else None
        count = min(a.wt_pairs, len(ds))
        if rank == 0:
            generator = torch.Generator().manual_seed(a.seed)
            indices = torch.randperm(len(ds), generator=generator)[:count].tolist()
            for i in range(0, count, a.batch_pairs):
                items = [ds[j] for j in indices[i:i + a.batch_pairs]]
                batch = {key: torch.stack([item[key] for item in items]).to(dev) for key in items[0]}
                xi = torch.randn(batch["x0_w"].shape, generator=generator).to(dev) if rho < 1 else None
                ew, el = (bridge_noise(batch[key], rho, xi) for key in ("xT_w", "xT_l"))
                pe = batch["prompt_embeds"].repeat(2, 1, 1)
                po = batch["pooled"].repeat(2, 1)
                for j, center in enumerate(centers):
                    t = center.expand(len(items))
                    x, velocities = states(batch, t, ew, el)
                    resid = torch.cat(velocities) - reference(x, t.repeat(2), pe, po)
                    energy[j] += dmean(resid.square()).sum()
                    if cross_energy is not None:
                        x, velocities = states(batch, t, el, ew)
                        resid = torch.cat(velocities) - reference(x, t.repeat(2), pe, po)
                        cross_energy[j] += dmean(resid.square()).sum()
            energy /= 2 * count
            if cross_energy is not None:
                cross_energy /= 2 * count
        if world > 1:
            torch.distributed.broadcast(energy, src=0)
            if cross_energy is not None:
                torch.distributed.broadcast(cross_energy, src=0)
        if not torch.isfinite(energy).all() or (cross_energy is not None and not torch.isfinite(cross_energy).all()):
            raise RuntimeError(f"Non-finite reference residual during time calibration (rho={rho})")
        if a.t_mode == "grid":
            probes = grid.to(dev)
        elif a.t_mode == "logit_normal":
            probes = sample_t(65536, a.t_mode, torch.Generator().manual_seed(a.seed), t_min=a.t_min).to(dev)
        else:
            probes = None  # evenly spaced centers with constant endpoint extension integrate to the mean

        def mean_weight(weights):
            return weights.mean() if probes is None else interpolate_weights(probes, centers, weights).mean()

        inverse = energy.clamp_min(1e-12).reciprocal()
        norm = mean_weight(inverse)
        own_weight = inverse / norm
        clipped = own_weight.clamp(0.2, 5.0)
        legacy = dict(t=centers, weight=clipped / mean_weight(clipped), residual_energy=energy)
        by_type = None
        if cross_energy is not None:
            # Both chord types use the same normalizer. Renormalizing them separately erases the variance ratio.
            by_type = dict(t=centers, weight=own_weight, residual_energy=energy,
                           w_cross=cross_energy.clamp_min(1e-12).reciprocal() / norm,
                           residual_energy_cross=cross_energy)
        return legacy, by_type

    weighted_rhos = sorted({s["rho"] for s in specs.values() if s.get("wt")})
    cross_rhos = {s["rho"] for s in specs.values() if s.get("wt") and s.get("tsw", 1.0) < 1.0}
    was_training = tr.training
    if weighted_rhos:
        tr.eval()
    meta_path = Path(a.out) / "args.json"
    if guarded and a.resume and meta_path.is_file():
        # A retry must use the original per-chord calibration, including its exact FP32 rounding.
        saved = read_json(meta_path)["wt_table"][a.methods]
        weights = {a.methods: {k: torch.tensor(v, device=dev, dtype=torch.float32) for k, v in saved.items()}}
    else:
        tables = {rho: calibrate_weights(rho, rho in cross_rhos) for rho in weighted_rhos}
        weights = {m: tables[s["rho"]][int(s["tsw"] < 1.0)] for m, s in specs.items() if s.get("wt")}
    tr.train(was_training)

    def method_loss(m, b, v_th, v_rf, vb, step, t, masks):
        s = specs[m]
        vtw, vtl = v_th.chunk(2)
        vrw, vrl = v_rf.chunk(2)
        dr = b["dr"].repeat(a.n_t)
        dyn = pnapo_f(dr) * pnapo_g(step, a.n1, a.n2)
        if s["kind"] == "pnapo":
            beta_eff = s["beta"] * (dyn if s["dyn"] else torch.ones_like(dr))
            loss, d = pnapo_loss(vtw, vrw, vtl, vrl, vb[0], vb[1], beta_eff)
            d["beta_eff"] = beta_eff
        elif s["kind"] == "v01":
            if s["label"] == "soft":
                beta_m, p = s["beta"], soft_labels(dr, s["tau"] or tau)
            elif s["label"] == "dyn":
                beta_m, p = s["beta"] * dyn, torch.ones_like(dr)
            else:
                beta_m, p = s["beta"], torch.ones_like(dr)
            loss, d = v01_loss(vtw, vrw, vtl, vrl, vb[0], vb[1], beta_m, p, a.v01_loss)
            d["p"] = p
        else:
            beta_eff = s["beta"] * dyn if s["label"] == "dyn" else s["beta"]
            weight = 1.0
            if s["wt"]:
                table = weights[m]
                own = interpolate_weights(t, table["t"], table["weight"])
                weight = own
                if masks is not None:
                    _, cross_w, cross_l = masks
                    cross = interpolate_weights(t, table["t"], table["w_cross"])
                    weight = (torch.where(cross_w, cross, own), torch.where(cross_l, cross, own))
            margin, d = fr_margin(vtw, vrw, vtl, vrl, vb[0], vb[1], beta_eff, s["lam"], weight)
            margins = margin.reshape(a.n_t, -1)
            target = (b["dr"] / s.get("effective_alpha", s["alpha"]) if s["label"] == "soft"
                      else torch.full_like(b["dr"], float("inf")))
            loss = fr_objective(margins, target, s["loss"], s["agg"], s["sba_s"])
            d["margin"] = margins.mean(0) if s["agg"] == "traj" else margin
            if batch_winner:
                ma, mb = margins.reshape(2, 2, -1).mean(1)
                diff_sq = (ma.detach() - mb.detach()).square()
                if balanced_rows:
                    # Complementary rows are dependent. Their gap is not an iid variance estimate.
                    d["row_gap_sq"] = diff_sq
                else:
                    d["margin_var_est"] = diff_sq / 4
            if guarded:
                d["s_w"] = s_score(vtw.detach(), vrw, vb[0])
                d["s_l"] = s_score(vtl.detach(), vrl, vb[1])
            if s["label"] == "soft":
                d["target"] = target
                d["p"] = target.sigmoid()
                d["fit"] = (d["margin"].reshape(-1, target.numel()) - target).abs()
            if masks is not None:
                d["shared_frac"] = masks[0].float()
                d["cross_frac"] = 0.5 * (masks[1].float() + masks[2].float())
        d.update(edit_stats(vtw, vrw, vtl, vrl, vb[0], vb[1], s["beta"]))
        d["acc"] = (d["margin"] > 0).float()
        return loss.mean(), d

    @torch.no_grad()
    def validate(step):
        """Fixed held-out pairs, t in {.1,.3,.5,.7,.9}, chord states: implicit-reward accuracy of every adapter."""
        out = {}
        ts = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9])
        for m in methods:
            acc_dpo, acc_adv, sw, sl, dv, acc_row = [], [], [], [], [], []
            winner_gaps = []
            for i in range(0, len(val), a.val_batch_pairs):
                items = [val[j] for j in range(i, min(i + a.val_batch_pairs, len(val)))]
                b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
                winner_ts = []
                for tv in ts:
                    t = torch.full((len(items),), float(tv), device=dev)
                    X, vb = states(b, t, b["xT_w"], b["xT_l"])
                    T2, pe2, po2 = t.repeat(2), b["prompt_embeds"].repeat(2, 1, 1), b["pooled"].repeat(2, 1)
                    vrw, vrl = reference(X, T2, pe2, po2).chunk(2)
                    vtw, vtl = policy(m, X, T2, pe2, po2).chunk(2)
                    e = edit_stats(vtw, vrw, vtl, vrl, vb[0], vb[1], a.beta)
                    acc_dpo.append((e["dpo_margin"] > 0).float())
                    acc_adv.append((e["adv_margin"] > 0).float())
                    dv.append(e["dv_rms"])
                    sw.append(s_score(vtw, vrw, vb[0]))
                    sl.append(s_score(vtl, vrl, vb[1]))
                    if use_null:
                        # Reuse the original winner forward. Only the null branch is extra.
                        null_args = (X[:len(items)], t, null_pe.expand(len(items), -1, -1),
                                     null_po.expand(len(items), -1))
                        ref_u = reference(*null_args)
                        pred_u = policy(m, *null_args)
                        ref_g = a.winner_cfg * vrw + (1 - a.winner_cfg) * ref_u
                        edit = a.winner_cfg * (vtw - vrw) + (1 - a.winner_cfg) * (pred_u - ref_u)
                        winner_ts.append(dmean(edit.square() - 2 * (vb[0] - ref_g) * edit))
                    elif use_v032:
                        # All required tensors are already present on the tracked conditional chord.
                        edit = vtw - vrw
                        winner_ts.append(dmean(edit.square() - 2 * (vb[0] - vrw) * edit))
                    if specs[m].get("tsw", 1.0) < 1.0:
                        ew, el, *_ = shared_start_noises(b["xT_w"], b["xT_l"], t, 0.0, "row",
                                                         choose_w=b["gidx"].remainder(2) == 0)
                        X, vb = states(b, t, ew, el)
                        vrw, vrl = reference(X, T2, pe2, po2).chunk(2)
                        vtw, vtl = policy(m, X, T2, pe2, po2).chunk(2)
                        margin, _ = fr_margin(vtw, vrw, vtl, vrl, *vb, 1.0, specs[m]["lam"])
                        acc_row.append((margin > 0).float())
                if winner_ts:
                    winner_gaps.append(torch.stack(winner_ts).mean(0))
            cat = lambda x: float(torch.cat(x).mean()) if x else float("nan")
            out[m] = dict(val_acc_dpo=cat(acc_dpo), val_acc_adv=cat(acc_adv), val_s_w=cat(sw), val_s_l=cat(sl),
                          val_dv_rms=cat(dv))
            if acc_row:
                out[m]["val_acc_row"] = cat(acc_row)
            if winner_gaps:
                gaps = torch.cat(winner_gaps)
                out[m].update(val_winner_gap=float(gaps.mean()), val_winner_bad_frac=float((gaps > 0).float().mean()))
                if use_null:
                    out[m].update(val_s_w_guided=float(gaps.mean()), val_guided_bad_frac=float((gaps > 0).float().mean()))
        return out

    logf = open(os.path.join(a.out, "log.jsonl"), "a") if rank == 0 else None

    def log(d):
        if rank == 0:
            print(json.dumps(d), flush=True)
            logf.write(json.dumps(d) + "\n")
            logf.flush()

    def save_adapter(m, path):
        if is_flux:
            from diffusers import FluxPipeline as Pipeline
        else:
            from diffusers import StableDiffusion3Pipeline as Pipeline
        from peft.utils import get_peft_model_state_dict
        adapter_state = {k: v for k, v in tr.state_dict().items() if "lora_" in k and f".{m}." in k}
        sd = get_peft_model_state_dict(tr, state_dict=adapter_state, adapter_name=m)
        Pipeline.save_lora_weights(path, transformer_lora_layers=sd)

    def save(tag):
        if world > 1:
            torch.distributed.barrier()
        if rank == 0:
            for m in methods:
                path = os.path.join(a.out, m, tag)
                os.makedirs(path, exist_ok=True)
                if a.finetune == "lora":
                    save_adapter(m, path)
                else:
                    tr.save_pretrained(path)
        if world > 1:
            torch.distributed.barrier()

    if rank == 0:
        wt_table = {name: {key: value.tolist() for key, value in table.items()} for name, table in weights.items()}
        metadata = vars(a) | {"specs": specs, "world": world, **stats, "data_info": ds.info, "wt_table": wt_table}
        if mix_info is not None:
            metadata["reward_mix"] = dict(recipe=a.reward_mix, **mix_info)
        if checkpointed:
            metadata.pop("resume")
            metadata.update(hold_steps=hold_steps, lr_schedule="warmup_hold_cosine",
                            draws=2 if batch_winner else 1, strata_per_draw=2 if guarded else a.n_t)
            if is_flux:
                metadata.update(guidance_scale=flux.GUIDANCE, lora_targets=flux.LORA_TARGETS)
            if balanced_rows:
                metadata.update(row_sampling="both_tracked_without_replacement", winner_rule="batch_signed_ema")
            if use_v032:
                metadata.pop("winner_decay")
                if use_null:
                    from hashlib import sha256
                    metadata.update(winner_rule="confidence_weighted_per_pair_guided_huber",
                                    null_condition_sha256=sha256(Path(a.null_condition).read_bytes()).hexdigest())
                else:
                    metadata.pop("null_condition")
                    metadata.update(winner_rule="confidence_weighted_per_pair_huber")
            if meta_path.exists():
                old = read_json(meta_path)
                if not a.resume or old != json.loads(json.dumps(metadata, default=str)):
                    raise ValueError(f"{meta_path}: use --resume with the same inputs or a new output directory")
            elif (Path(a.out) / a.methods).exists():
                raise ValueError(f"Missing run metadata in {a.out}")
        if not checkpointed or not meta_path.exists():
            write_json(meta_path, json.loads(json.dumps(metadata, default=str)))

    # ------------------------------------------------------------------ loop
    gen = torch.Generator().manual_seed(a.seed * 1000 + rank)        # t, xi: shared by methods, differ by rank
    starts_gen = torch.Generator().manual_seed(a.seed * 1000 + rank + 1_000_000)
    step, micro, epoch, skip = 0, 0, 0, 0
    if checkpointed:
        adapter_dir = Path(a.out) / a.methods
        latest = max(adapter_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), default=None)
        if latest is not None:
            step, micro = v031.restore_checkpoint(latest, tr, opts[a.methods], control, gen, starts_gen, dev, a.methods)
            if save_each_epoch:
                completed_epochs, remainder = divmod(step, updates_per_epoch)
                valid_position = remainder == 0 and micro == completed_epochs * micro_per_epoch
            else:
                valid_position = micro == min(total_micro, step * a.grad_accum)
            if not 0 < step <= a.max_steps or not valid_position:
                raise ValueError(f"Invalid update or sampler position in {latest}")
            epoch, skip = divmod(micro * global_micro_batch, usable_pairs)
            log({"step": step, "resume_from": str(latest), "pairs_seen": micro * global_micro_batch})
    if not step:
        log({"step": 0, **stats, **({} if use_v032 or balanced_rows or is_flux or epoch_pnapo else {"val": validate(0) if rank == 0 else {}})})
    t0, agg = time.time(), {}
    trajectory_samples = []
    tr.train()
    while step < a.max_steps:
        perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed + epoch)).tolist()
        dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, perm[skip + rank:usable_pairs:world]), batch_size=a.batch_pairs,
                                         shuffle=False, drop_last=True, num_workers=a.num_workers,
                                         pin_memory=dev.type == "cuda", persistent_workers=False,
                                         generator=torch.Generator().manual_seed(a.seed + epoch) if checkpointed else None)
        skip = 0
        for b in dl:
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            B = b["x0_w"].shape[0]
            xi, choose_w = None, None
            if batch_winner:
                t, choose_w = v031.trajectory_draws(B, gen, starts_gen, a.t_min, balanced=balanced_rows)
                t, choose_w = t.to(dev), choose_w.to(dev)
            else:
                t = (sample_t(B, a.t_mode, gen, "cpu", grid, a.t_min) if a.n_t == 1
                     else sample_t_strat(B, a.n_t, gen, t_min=a.t_min,
                                         grid=grid if a.t_mode == "grid" else None).flatten()).to(dev)
            if bridge_draws or "fresh" in shared_starts:
                xi = torch.randn(b["x0_w"].shape, generator=gen if bridge_draws else starts_gen).to(dev)
            if "row" in shared_starts and not batch_winner:
                choose_w = (torch.rand(B, generator=starts_gen) < 0.5).repeat(a.n_t).to(dev)
            timed = b if a.n_t == 1 else {key: value.repeat(a.n_t, *([1] * (value.ndim - 1)))
                                        for key, value in b.items()}
            if xi is not None and a.n_t > 1:
                xi = xi.repeat(a.n_t, *([1] * (xi.ndim - 1)))
            T2, pe2, po2 = t.repeat(2), timed["prompt_embeds"].repeat(2, 1, 1), timed["pooled"].repeat(2, 1)
            cache = {}
            if save_each_epoch:
                update_in_epoch = step - epoch * updates_per_epoch
                accumulation_size = min(a.grad_accum, micro_per_epoch - update_in_epoch * a.grad_accum)
            else:
                accumulation_size = min(a.grad_accum, total_micro - step * a.grad_accum)
            for m in methods:
                key = state_keys[m]
                if key not in cache:                               # one reference forward per state set
                    rho, tsw, start = key
                    ew, el, masks = timed["xT_w"], timed["xT_l"], None
                    if start is not None:
                        ew, el, *masks = shared_start_noises(ew, el, t, tsw, start, choose_w=choose_w, fresh=xi)
                    else:
                        ew, el = bridge_noise(ew, rho, xi), bridge_noise(el, rho, xi)
                    X, vb = states(timed, t, ew, el)
                    cache[key] = (X, vb, reference(X, T2, pe2, po2), masks)
                X, vb, v_rf, masks = cache[key]
                v_th = policy(m, X, T2, pe2, po2)
                loss, d = method_loss(m, b, v_th, v_rf, vb, step, t, masks)
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"{m}: non-finite loss at optimizer step {step}, microbatch {micro}")
                (loss / accumulation_size).backward()
                if guarded:
                    # Original tracked winner chord, even if the paired estimate crossed rows.
                    n = 2 * B
                    tw = t[:n]
                    x0, noise = timed["x0_w"][:n], timed["xT_w"][:n]
                    xw = interpolate(x0, noise, tw)
                    if use_null:
                        # Paired guidance on the *same* winner states. The main v03
                        # density-ratio objective above still uses the logged condition.
                        args_w = (xw.repeat(2, 1, 1, 1), tw.repeat(2),
                                  torch.cat((pe2[:n], null_pe.expand(n, -1, -1))),
                                  torch.cat((po2[:n], null_po.expand(n, -1))))
                        rc, ru = reference(*args_w).chunk(2)
                        pc, pu = policy(m, *args_w).chunk(2)
                    else:
                        rc = reference(xw, tw, pe2[:n], po2[:n])
                        pc = policy(m, xw, tw, pe2[:n], po2[:n])
                        pu = ru = None
                    if use_v032:
                        confidence = winner_confidence(b["dr"], confidence_alpha, mean_confidence)
                        control.collect(pc, rc, pu, ru, noise - x0, accumulation_size, confidence)
                    else:
                        control.collect(s_score(pc, rc, noise - x0), accumulation_size)
                    trajectory_samples.append(torch.stack([d["margin"].detach(), d["target"]]))
                agg.setdefault(m, {}).setdefault("loss", []).append(loss_value)
                for k, v in d.items():
                    agg[m].setdefault(k, []).append(float(v.detach().float().mean()))
            micro += 1
            if save_each_epoch:
                micro_in_epoch = micro - epoch * micro_per_epoch
                end_of_epoch = micro_in_epoch == micro_per_epoch
                if not end_of_epoch and micro_in_epoch % a.grad_accum:
                    continue
                save_now = end_of_epoch
            else:
                if micro % a.grad_accum and micro < total_micro:
                    continue
                save_now = a.save_every > 0 and (step + 1) % a.save_every == 0
            lr = warm(step)
            for m in methods:
                allreduce_mean(params[m], world)
                if guarded:
                    for k, value in control.combine().items():
                        agg[m].setdefault(k, []).append(value)
                gn = torch.nn.utils.clip_grad_norm_(params[m], a.grad_clip, error_if_nonfinite=True)
                agg[m].setdefault("grad_norm", []).append(float(gn))
                for g in opts[m].param_groups:
                    g["lr"] = (v031.learning_rate(step + 1, a.lr, a.warmup, hold_steps, a.max_steps, a.min_lr)
                               if checkpointed else specs[m]["lr"] * lr)
                opts[m].step()
                opts[m].zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0:
                if guarded:
                    samples = torch.cat(trajectory_samples, 1).float()
                    centered = samples - samples.mean(1, keepdim=True)
                    normalized = torch.nn.functional.normalize(centered, dim=1)
                    agg[a.methods]["margin_target_corr"] = [float(normalized[0] @ normalized[1])]
                    trajectory_samples.clear()
                log({"step": step, "warmup": round(lr, 4), "sec_per_step": round((time.time() - t0) / a.log_every, 3),
                     **({"lr": opts[a.methods].param_groups[0]["lr"]} if checkpointed else {}),
                     **{m: {k: round(float(np.mean(v)), 6) for k, v in agg[m].items()} for m in methods}})
                t0, agg = time.time(), {}
            if step % a.val_every == 0 or step == a.max_steps:
                record = {"step": step, "val": validate(step) if rank == 0 else {}}
                if a.max_epochs is not None:
                    record["pairs_seen"] = micro * global_micro_batch
                log(record)
            if checkpointed and (save_now or step == a.max_steps):
                v031.save_checkpoint(adapter_dir, lambda p: save_adapter(a.methods, p), opts[a.methods],
                                     control, step, micro, gen, starts_gen, dev)
                print(f"Saved {a.methods} checkpoint-{step} after {micro * global_micro_batch} pairs", flush=True)
            elif save_now and step < a.max_steps:
                save(f"checkpoint-{step}")
            if step >= a.max_steps:
                break
        epoch += 1
    if world > 1:                                                  # all ranks must hold identical weights
        for m in methods:
            c = torch.stack([sum(p.detach().double().sum() for p in params[m])]).to(dev)
            allc = [torch.zeros_like(c) for _ in range(world)]
            torch.distributed.all_gather(allc, c)
            assert all(torch.allclose(x, allc[0], rtol=1e-6, atol=1e-6) for x in allc), f"ranks out of sync ({m})"
    if use_v032 or balanced_rows or is_flux or epoch_pnapo:
        # Publish the usual final/ path without duplicating the last adapter.
        link = adapter_dir / "final"
        target = adapter_dir / f"checkpoint-{step}"
        if not link.exists():
            link.symlink_to(target.name, target_is_directory=True)
        elif not link.samefile(target):
            raise ValueError(f"Unexpected final adapter at {link}")
    else:
        save("final")
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
