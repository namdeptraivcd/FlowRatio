"""Build 15k fresh FLUX pairs, train both LoRAs, and optionally evaluate on OPDv1.

Pick the GPU profile with --profile. Both profiles train with identical hyperparameters; h200 only raises the
batch sizes of pair generation, rendering and scoring to use the extra memory of a 141 GB card.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
import torch

import eval as ev
import gen_pairs
from pv01 import flux
from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01.data import is_val
from pv01.prompts import key, load_prompt_file
from pv01.verify import PAPER_METRICS, check_shard, freeze_prompts
import report_opdv1_ci as ci
import train


RUN = "flux1dev_fresh_15k_v033_pnapo_cfg1_2ep"
ASSETS = Path(__file__).resolve().parent / "assets" / "flux1dev"
TRAIN_HASH = "0799d2cbc0b31cdfb18a2dc18bb7ed5da6ad77f72fd5fa2e593f47a860773cf2"
TEST_HASH = "dbcb41b5108e89c97561a0e4cbd0fd31e19cb0d969d20fa3e2592710a762c559"
SELECTION_HASH = "f739ff8d5eef6eb6dc761d12e84bfb46eddcf1a957e138778b8b8069edd0e8ac"
N, TEST, HOLDOUT, ACCUM, EPOCHS = 15000, 2000, 20, 8, 2
TRAIN = sum(not is_val(i, HOLDOUT) for i in range(N))
UPDATES = math.ceil(TRAIN / ACCUM)
END = UPDATES * EPOCHS
ARMS = ("pnapo", "v033")
COMMON = ["--model", flux.MODEL, "--revision", flux.REVISION, "--require_cuda"]


@dataclass(frozen=True)
class Profile:
    """Throughput settings only. Changing them never touches the training hyperparameters."""
    description: str
    min_memory_gib: float   # refuse to start on a smaller card instead of failing with OOM hours later
    pair_images: int        # images per FLUX sampling batch during pair generation (two per prompt)
    text_batch: int         # prompts per T5/CLIP encoding batch
    vae_batch: int          # latents per VAE decode batch
    render_batch: int       # 1024 px evaluation images per FLUX sampling batch
    score_batch: int        # images per reward-model batch during evaluation


PROFILES = {
    "h100": Profile("H100 80 GB (reference run)", 0, pair_images=8, text_batch=8, vae_batch=4,
                    render_batch=2, score_batch=8),
    "h200": Profile("H200 141 GB", 120, pair_images=16, text_batch=16, vae_batch=8,
                    render_batch=4, score_batch=16),
}

# Peak LR, LR at the end of epoch 2, and method-specific trainer flags.
ARM_SETTINGS = {
    "pnapo": ("1e-6", "2e-7", ["--n_t", "1", "--n1", str(UPDATES), "--n2", str(END)]),
    "v033": ("2e-6", "4e-7", ["--n_t", "4", "--winner_cap", "0.15", "--winner_decay", "0.9"]),
}


def verified_input(name, expected):
    data = (ASSETS / name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {name}. Restore the original file with LF line endings.")
    return data


def freeze_inputs(out):
    dest = out / "train_prompts.jsonl"
    data = verified_input(dest.name, TRAIN_HASH)
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)
    if dest.read_bytes() != data:
        raise ValueError(f"Unexpected training file {dest}")
    folder = out / "eval_pnapo_opdv1_2k"
    folder.mkdir(exist_ok=True)
    content = verified_input("opdv1_2000.txt", TEST_HASH)
    selection = json.loads(verified_input("prompt_selection.json", SELECTION_HASH))
    test = freeze_prompts(folder, TEST, content, selection)
    prompts = load_prompt_file(str(dest))
    keys = set(map(key, prompts))
    if len(prompts) != N or len(keys) != N or "" in keys or keys.intersection(map(key, load_prompt_file(str(test)))):
        raise ValueError("Missing, duplicate or overlapping training prompts")
    return prompts, dest, test


def check_assets(evaluate, download=False):
    from diffusers import FluxPipeline, FlowMatchEulerDiscreteScheduler
    from safetensors import safe_open
    from transformers import CLIPTokenizer, T5TokenizerFast
    from scripts.prepare_h100_metrics import prepare_metrics
    from pv01.rewards import LINEAR_DPO_CLIP_REPO, LINEAR_DPO_CLIP_REVISION, LINEAR_DPO_CLIP_WEIGHTS
    from huggingface_hub import hf_hub_download, snapshot_download

    if download:
        components = ["scheduler", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "transformer", "vae"]
        patterns = [f"{part}/*.{ext}" for part in components for ext in ("json", "txt", "model", "safetensors")]
        snapshot_download(flux.MODEL, revision=flux.REVISION, allow_patterns=["model_index.json", *patterns],
                          max_workers=2)
    if evaluate:
        prepare_metrics(local_files_only=not download)
        hf_hub_download(LINEAR_DPO_CLIP_REPO, LINEAR_DPO_CLIP_WEIGHTS,
                        revision=LINEAR_DPO_CLIP_REVISION, local_files_only=not download, token=False)
    else:
        hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt", local_files_only=not download, token=False)
    from hpsv2.src.open_clip import get_tokenizer
    get_tokenizer("ViT-H-14")(["FLUX"])
    path = Path(FluxPipeline.download(flux.MODEL, revision=flux.REVISION, local_files_only=True))
    cfg = read_json(path / "transformer/config.json")
    if not cfg["guidance_embeds"] or cfg["in_channels"] != 64 or cfg["joint_attention_dim"] != 4096:
        raise ValueError("Expected FLUX.1-dev with guidance embedding and packed 16-channel latent grids")
    FlowMatchEulerDiscreteScheduler.from_pretrained(path / "scheduler", local_files_only=True)
    CLIPTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
    T5TokenizerFast.from_pretrained(path / "tokenizer_2", local_files_only=True)
    for component in ("transformer", "text_encoder", "text_encoder_2", "vae"):
        directory = path / component
        read_json(directory / "config.json")
        prefix = "model" if component.startswith("text") else "diffusion_pytorch_model"
        index = directory / (prefix + ".safetensors.index.json")
        shards = set(read_json(index)["weight_map"].values()) if index.exists() else {prefix + ".safetensors"}
        for file in shards:
            with safe_open(directory / file, framework="pt", device="cpu") as f:
                if not f.keys():
                    raise ValueError(f"Empty weights in {directory / file}")
    print(f"Offline model ready at {path}", flush=True)


def check_gpu(name):
    """Require a BF16 CUDA device large enough for the chosen profile."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a BF16 CUDA device")
    props = torch.cuda.get_device_properties(0)
    memory = props.total_memory / 2**30
    need = PROFILES[name].min_memory_gib
    if memory < need:
        raise RuntimeError(f"--profile {name} needs at least {need:g} GiB of GPU memory, but {props.name} has "
                           f"{memory:.0f} GiB. Use --profile h100 on 80 GB cards.")
    print(f"GPU: {props.name}, {memory:.0f} GiB, profile {name}", flush=True)


def generation_args(out, prompts, profile):
    return [*COMMON, "--out", str(out / "pairs"), "--prompts", str(prompts),
            "--n_prompts", str(N), "--save_png_first", str(N), "--base_seed", "0", "--k", "2",
            "--cfg", "1", "--steps", "50", "--resolution", "512", "--max_sequence_length", "128",
            "--batch_images", str(profile.pair_images), "--text_batch", str(profile.text_batch),
            "--vae_batch", str(profile.vae_batch), "--label_reward", "hpsv2"]


def train_args(out, arm):
    peak_lr, min_lr, extra = ARM_SETTINGS[arm]
    return [*COMMON, "--data", str(out / "pairs/shard_00"), "--out", str(out / "train" / arm), "--methods", arm,
            "--finetune", "lora", "--rank", "32", "--lora_alpha", "32", "--beta", "2000",
            "--lr", peak_lr, "--min_lr", min_lr, "--warmup", "500", "--batch_pairs", "1",
            "--grad_accum", str(ACCUM), "--max_epochs", str(EPOCHS), "--dr_scale", "100",
            "--t_mode", "uniform", *extra, "--val_permille", str(HOLDOUT), "--val_pairs", "32",
            "--val_batch_pairs", "1", "--val_every", str(END), "--save_each_epoch", "--resume",
            "--mixed_precision", "bf16", "--gradient_checkpointing", "--num_workers", "0", "--seed", "0"]


def evaluation_args(out, test, profile):
    final = {arm: str(out / "train" / arm / arm / "final") for arm in ARMS}
    metrics = ",".join(PAPER_METRICS)
    return [*COMMON, "--prompts", str(test), "--out", str(test.parent), "--n", "0", "--seeds", "0",
            "--methods", final["v033"], "base", final["pnapo"], "--names", "flowratio_v033", "base", "pnapo",
            "--resolution", "1024", "--steps", "50", "--cfg", "1", "--max_sequence_length", "256",
            "--batch", str(profile.render_batch), "--score-batch", str(profile.score_batch), "--precision", "bf16",
            "--strict", "--scorers", metrics, "--table-reference", "flowratio_v033", "--table-metrics", metrics,
            "--report-means", "--bootstrap", "10000"]


def plan(out, prompts, test, profile="h100"):
    """Return the frozen command lines. The h100 plan is byte-identical to the original reference run."""
    spec = PROFILES[profile]
    jobs = {arm: train_args(out, arm) for arm in ARMS}
    for argv in jobs.values():
        train.parse(argv)
    evaluation = evaluation_args(out, test, spec)
    if len(ev.load_eval_prompts(ev.parse(evaluation))) != TEST:
        raise ValueError("Wrong evaluation prompt count")
    return dict(train_hash=TRAIN_HASH, test_hash=TEST_HASH, train_pairs=TRAIN, updates_per_epoch=UPDATES,
                generate=generation_args(out, prompts, spec), train=jobs, evaluate=evaluation)


def freeze_plan(out, config):
    try:
        ev.check_cache(out / "plan.json", config)
    except ValueError as error:
        raise ValueError(f"{out / 'plan.json'} was written with other settings (LR schedule or --profile). Resume "
                         f"with the profile that started this run, or choose a new --runs directory.") from error


def launch(script, args):
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(name, None)
    subprocess.run([sys.executable, "-u", str(Path(__file__).with_name(script)), *args], check=True, env=env)


def train_arm(out, arm, args):
    folder = out / "train" / arm
    adapter = folder / arm
    receipt = folder / "completed.json"
    if not receipt.exists():
        launch("train.py", args)
    meta = read_json(folder / "args.json")
    with (folder / "log.jsonl").open(encoding="utf-8") as f:
        last = json.loads(f.readlines()[-1])
    checkpoints = [adapter / f"checkpoint-{UPDATES * i}" for i in range(1, EPOCHS + 1)]
    if (meta["n_train"] != TRAIN or meta["max_steps"] != END or last["step"] != END
            or last["pairs_seen"] != EPOCHS * TRAIN or not (adapter / "final").samefile(checkpoints[-1])):
        raise ValueError(f"Incomplete training for {arm}")
    for checkpoint in checkpoints:
        for file in ("pytorch_lora_weights.safetensors", "training_state.pt"):
            if not (checkpoint / file).stat().st_size:
                raise ValueError(f"Missing {checkpoint / file}")
    ev.check_cache(receipt, dict(args=args, checkpoints=[checkpoint_identity(p) for p in checkpoints]))


def evaluate(out, argv):
    launch("eval.py", argv)
    cfg = ev.parse(argv)
    root = Path(ev.proto_dir(cfg))
    ci.run(root, repetitions=cfg.bootstrap)
    summary = read_json(root / "summary.json")
    if summary["n_images_per_method"] != TEST or set(summary["mean"]["all"]) != set(cfg.names):
        raise ValueError("Incomplete OPDv1 evaluation")
    write_json(out / "completed.json", dict(report=str(root / "summary.md"), images_per_model=TEST,
                                           win_rate=summary["win_rate"]["all"]))
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="parent directory for the experiment")
    parser.add_argument("--stage", choices=("pairs", "train", "all"), default="train",
                        help="stop after data generation, both LoRAs (default), or the OPDv1 report")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="h100",
                        help="GPU throughput profile; keep the same value for every resume of a run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="verify inputs and offline cache on CPU, then exit")
    mode.add_argument("--download", action="store_true", help="download required weights, verify and exit on CPU")
    args = parser.parse_args()
    out = args.runs.resolve() / RUN
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / "pipeline.lock"), timeout=0):
        if not (out / "plan.json").exists() and any((out / name).exists() for name in ("pairs", "train")):
            raise ValueError(f"Untracked data in {out}. Use an empty --runs directory for a fresh experiment.")
        texts, prompts, test = freeze_inputs(out)
        config = plan(out, prompts, test, args.profile)
        generation = vars(gen_pairs.parse(config["generate"]))
        freeze_plan(out, config)
        print(f"Experiment: {out} (profile {args.profile}: {PROFILES[args.profile].description})", flush=True)
        check_assets(args.stage == "all", download=args.download)
        print(f"{N} pairs, {TRAIN} train, {N - TRAIN} held out, {END} updates per arm, {TEST} test prompts", flush=True)
        if args.prepare_only or args.download:
            return
        check_gpu(args.profile)
        print("[1/4] Generating FLUX pairs and HPSv2.1 labels", flush=True)
        launch("gen_pairs.py", config["generate"])
        audit = check_shard(out, {"generation": generation}, texts, 0)
        ev.check_cache(out / "pairs_verified.json", audit)
        if args.stage == "pairs":
            return
        for i, arm in enumerate(ARMS, 2):
            print(f"[{i}/4] Training {arm}", flush=True)
            train_arm(out, arm, config["train"][arm])
        if args.stage == "train":
            print(f"Both LoRAs ready in {out / 'train'}", flush=True)
            return
        print("[4/4] Rendering and scoring FLUX, PNAPO and FlowRatio", flush=True)
        root = evaluate(out, config["evaluate"])
        print(f"Completed. Report in {root / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
