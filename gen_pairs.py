"""Noise-tracked preference pairs (PNAPO Step 2-3), generated cheaply.

For every prompt: K seeds -> prior noises x_T (regenerable, only the seeds are stored) -> deterministic Euler ODE of
the model with guidance 1 -> latents x_0 -> decode -> reward (HPSv2.1) -> winner = argmax, loser = argmin.

  # one process per GPU, resumable (re-run the same command after a preemption)
  for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python gen_pairs.py --prompts data/prompts/diffusiondb_20k.jsonl \
      --shard $i --num_shards 8 --out data/pairs_s50 & done; wait

Cost levers (see README): guidance 1 (1 NFE / step, and the trajectory is the ODE of the conditional velocity used in
training), K = 2, text encoders run once then freed, seeds instead of noise tensors, batched rewards loaded once,
resolution / steps for pilots.  PNAPO's recipe: 20k prompts, K = 2, Euler, guidance 1, 50 steps, HPSv2.1.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time

import numpy as np
import torch

from pv01.artifacts import checkpoint_identity, read_json, write_json
from pv01 import flux
from pv01.noise import image_seed, latent_shape, make_noise_batch, noise_sum
from pv01.prompts import exclusion_keys, key, load_prompt_file
from pv01.rewards import build_scorers
from pv01.sd3 import load_pipeline, local_lora_kwargs


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stabilityai/stable-diffusion-3.5-medium")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--require_cuda", action="store_true")
    ap.add_argument("--lora", default="none", help="generate with a fine-tuned LoRA (self-improvement rounds)")
    ap.add_argument("--prompts", required=True, help=".jsonl (from prepare_prompts.py) or .txt")
    ap.add_argument("--n_prompts", type=int, default=20000)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--exclude", default="", help="extra safety: drop these evaluation prompts (e.g. hpdv2,opdv1)")
    ap.add_argument("--k", type=int, default=2, help="images per prompt; pair = argmax vs argmin reward")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--max_sequence_length", type=int, default=128, help="the SAME value is used at train time")
    ap.add_argument("--batch_images", type=int, default=32)
    ap.add_argument("--text_batch", type=int, default=64)
    ap.add_argument("--vae_batch", type=int, default=16)
    ap.add_argument("--label_reward", default="hpsv2")
    ap.add_argument("--extra_rewards", default="", help="comma list scored on every image for analysis, e.g. pickscore")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--base_seed", type=int, default=0)
    ap.add_argument("--save_png_first", type=int, default=32, help="save the first N pairs as PNG for inspection")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def _mm(path, shape, dtype):
    """Open an existing array for resuming, or create it.  Returns (array, created)."""
    if os.path.exists(path):
        arr = np.load(path, mmap_mode="r+")
        if arr.shape != tuple(shape) or arr.dtype != np.dtype(dtype):
            raise ValueError(f"{path}: array layout differs from the requested run")
        return arr, False
    return np.lib.format.open_memmap(path, "w+", dtype, tuple(shape)), True


def default_encode_fn(pipe, a, device):
    @torch.no_grad()
    def enc(prompts):
        if getattr(a, "model", None) == flux.MODEL:
            return flux.encode(pipe, prompts, device, a.max_sequence_length)
        pe, _, po, _ = pipe.encode_prompt(prompt=prompts, prompt_2=None, prompt_3=None, device=device,
                                          num_images_per_prompt=1, do_classifier_free_guidance=False,
                                          max_sequence_length=a.max_sequence_length)
        return pe, po
    return enc


def run(a, pipe=None, encode_fn=None, scorers=None, device=None):
    is_flux = a.model == flux.MODEL
    if is_flux and (a.cfg != flux.GUIDANCE or a.resolution % 16 or a.max_sequence_length > 512):
        raise ValueError("Use FLUX guidance 1, resolution divisible by 16 and at most 512 T5 tokens")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.require_cuda and torch.device(device).type != "cuda":
        raise RuntimeError("Pair generation requires CUDA")
    if not (0 <= a.shard < a.num_shards) or a.k < 2:
        raise ValueError("Use a valid shard index and at least two images per prompt")
    allp = load_prompt_file(a.prompts)
    ex = exclusion_keys(a.exclude) if a.exclude else set()
    sel = [i for i in range(a.offset, min(a.offset + a.n_prompts, len(allp))) if key(allp[i]) not in ex]
    mine = sel[a.shard::a.num_shards]                       # global prompt indices of this shard
    N, K, shape = len(mine), a.k, latent_shape(a.resolution)
    if not mine:
        raise ValueError(f"Shard {a.shard} has no prompts; check exclusions, offset and shard count")
    d = os.path.join(a.out, f"shard_{a.shard:02d}")
    os.makedirs(d, exist_ok=True)
    prog_path = os.path.join(d, "progress.json")
    prog = read_json(prog_path) if os.path.exists(prog_path) else {"text_done": 0, "done": 0}
    info_path = os.path.join(d, "info.json")
    old_info = read_json(info_path) if os.path.exists(info_path) else {}
    rows = [{"index": i, "prompt": allp[i]} for i in mine]
    prompts_path = os.path.join(d, "prompts.jsonl")
    settings = {k: v for k, v in vars(a).items() if k not in ("out", "prompts", "exclude", "require_cuda")}
    resume_config = dict(settings, torch=str(torch.__version__),
                         model_identity=checkpoint_identity(a.model, a.revision),
                         lora_identity=checkpoint_identity(a.lora),
                         prompts_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    if old_info:
        existing = old_info.get("resume_config")
        if existing is None:
            with open(prompts_path, encoding="utf-8") as f:
                same_prompts = [json.loads(line) for line in f] == rows
            same_args = all(old_info.get(k) == v for k, v in settings.items())
            matches = same_prompts and same_args and old_info.get("torch") == str(torch.__version__)
        else:
            matches = existing == resume_config
        if not matches:
            raise ValueError(f"{d}: generation settings or prompts changed; use a new --out")
        if old_info.get("complete") and prog["done"] == N:
            print(f"[shard {a.shard}] complete ({N} pairs)", flush=True)
            return d

    if pipe is None:
        pipe = load_pipeline(a.model, a.revision, device)
        if a.lora != "none":
            pipe.load_lora_weights(a.lora, **local_lora_kwargs(a.lora))
            pipe.fuse_lora()
        if a.compile:
            pipe.transformer = torch.compile(pipe.transformer)
    pipe.set_progress_bar_config(disable=True)
    dtype = next(pipe.transformer.parameters()).dtype
    encode_fn = encode_fn or default_encode_fn(pipe, a, device)

    # ---------------- phase A: text embeddings once (also reused for training), then free the encoders
    pe0, po0 = encode_fn([allp[mine[0]]])
    L, D, P = pe0.shape[1], pe0.shape[2], po0.shape[1]
    PE, fresh = _mm(os.path.join(d, "prompt_embeds.npy"), (N, L, D), np.float16)
    PO, _ = _mm(os.path.join(d, "pooled.npy"), (N, P), np.float16)
    if fresh:
        prog["text_done"] = 0
    if not old_info or not os.path.exists(prompts_path):
        with open(prompts_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    info = dict(vars(a), n=N, latent_shape=list(shape), embed_shape=[L, D], pooled_dim=P,
                scaling_factor=float(pipe.vae.config.scaling_factor),
                shift_factor=float(getattr(pipe.vae.config, "shift_factor", 0.0) or 0.0), torch=torch.__version__,
                noise_dtype=str(dtype).replace("torch.", ""), resume_config=resume_config)
    if "t_grid" in old_info:
        info["t_grid"] = old_info["t_grid"]
    write_json(info_path, info)
    t0 = time.time()
    for i in range(prog["text_done"], N, a.text_batch):
        pe, po = encode_fn([allp[g] for g in mine[i:i + a.text_batch]])
        PE[i:i + len(pe)], PO[i:i + len(pe)] = pe.float().cpu().numpy(), po.float().cpu().numpy()
        PE.flush(); PO.flush()
        prog["text_done"] = i + len(pe)
        write_json(prog_path, prog)
    if a.cfg > 1:
        npe, npo = encode_fn([""])
        np.save(os.path.join(d, "null_prompt_embeds.npy"), npe[0].float().cpu().numpy().astype(np.float16))
        np.save(os.path.join(d, "null_pooled.npy"), npo[0].float().cpu().numpy().astype(np.float16))
    print(f"[shard {a.shard}] text embeddings: {N} prompts in {time.time() - t0:.0f}s", flush=True)
    for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        if getattr(pipe, name, None) is not None:
            setattr(pipe, name, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- phase B: noise-tracked images, rewards, pairs
    if scorers is None:
        extra = [x for x in a.extra_rewards.split(",") if x and x != a.label_reward]
        scorers = build_scorers([a.label_reward] + extra, device, required=[a.label_reward])
    names = list(scorers)
    M = len(names)
    XW, fresh = _mm(os.path.join(d, "x0_w.npy"), (N, *shape), np.float16)
    if fresh:
        prog["done"] = 0
    XL, _ = _mm(os.path.join(d, "x0_l.npy"), (N, *shape), np.float16)
    SW, _ = _mm(os.path.join(d, "seed_w.npy"), (N,), np.int64)
    SL, _ = _mm(os.path.join(d, "seed_l.npy"), (N,), np.int64)
    NW, _ = _mm(os.path.join(d, "noise_sum_w.npy"), (N,), np.float64)
    NL, _ = _mm(os.path.join(d, "noise_sum_l.npy"), (N,), np.float64)
    RA, _ = _mm(os.path.join(d, "rewards.npy"), (N, K, M), np.float32)
    DR, _ = _mm(os.path.join(d, "delta_r.npy"), (N,), np.float32)
    info["reward_names"], info["label_index"] = names, names.index(a.label_reward)
    null = None
    if a.cfg > 1:
        null = (torch.from_numpy(np.load(os.path.join(d, "null_prompt_embeds.npy"))).to(device, dtype),
                torch.from_numpy(np.load(os.path.join(d, "null_pooled.npy"))).to(device, dtype))
    sc, sh = info["scaling_factor"], info["shift_factor"]
    B = max(1, a.batch_images // K)
    t0, n0 = time.time(), prog["done"]
    for i in range(prog["done"], N, B):
        b = min(B, N - i)
        seeds = [image_seed(a.base_seed, mine[i + j], k, K) for j in range(b) for k in range(K)]
        xT = make_noise_batch(seeds, shape, dtype)                       # exactly what the ODE starts from
        pe = torch.from_numpy(np.asarray(PE[i:i + b])).to(device, dtype).repeat_interleave(K, 0)
        po = torch.from_numpy(np.asarray(PO[i:i + b])).to(device, dtype).repeat_interleave(K, 0)
        kw = {}
        if null is not None:
            kw = dict(negative_prompt_embeds=null[0][None].expand(b * K, -1, -1),
                      negative_pooled_prompt_embeds=null[1][None].expand(b * K, -1))
        with torch.no_grad():
            initial = flux.pack(xT) if is_flux else xT
            x0 = pipe(prompt_embeds=pe, pooled_prompt_embeds=po, latents=initial.to(device), num_inference_steps=a.steps,
                      guidance_scale=a.cfg, height=a.resolution, width=a.resolution, output_type="latent", **kw).images
            if is_flux:
                x0 = flux.unpack(x0, *shape[-2:])
                if x0.shape != xT.shape or not torch.isfinite(x0).all():
                    raise ValueError("Invalid FLUX latent batch")
            if "t_grid" not in info:
                info["t_grid"] = [float(s) for s in pipe.scheduler.sigmas[:-1]]
                write_json(info_path, info)
            ims = []
            for s in range(0, b * K, a.vae_batch):
                z = x0[s:s + a.vae_batch].to(pipe.vae.dtype) / sc + sh
                ims += pipe.image_processor.postprocess(pipe.vae.decode(z).sample, output_type="pil")
        prs = [allp[mine[i + j]] for j in range(b) for _ in range(K)]
        R = np.stack([np.asarray(scorers[n](ims, prs), dtype=np.float32) for n in names], -1).reshape(b, K, M)
        if not np.isfinite(R).all():
            raise RuntimeError(f"Non-finite reward in shard {a.shard}, starting at pair {i}")
        x0n = x0.float().cpu().numpy().astype(np.float16)
        for j in range(b):
            r = R[j, :, info["label_index"]]
            iw, il = int(r.argmax()), int(r.argmin())
            if iw == il:                                                    # ties (K = 2, equal scores)
                il = (iw + 1) % K
            XW[i + j], XL[i + j] = x0n[j * K + iw], x0n[j * K + il]
            SW[i + j], SL[i + j] = seeds[j * K + iw], seeds[j * K + il]
            NW[i + j], NL[i + j] = noise_sum(xT[j * K + iw]), noise_sum(xT[j * K + il])
            RA[i + j], DR[i + j] = R[j], float(r[iw] - r[il])
            if i + j < a.save_png_first:
                ims[j * K + iw].save(os.path.join(d, f"{i + j:06d}_w.png"))
                ims[j * K + il].save(os.path.join(d, f"{i + j:06d}_l.png"))
        for arr in (XW, XL, SW, SL, NW, NL, RA, DR):
            arr.flush()
        prog["done"] = i + b                                                # data flushed before progress moves
        write_json(prog_path, prog)
        el = time.time() - t0
        rate = (prog["done"] - n0) * K / max(el, 1e-6)
        if (i // B) % 20 == 0 or prog["done"] == N:
            print(f"[shard {a.shard}] {prog['done']}/{N} prompts, {rate:.2f} img/s, "
                  f"ETA {(N - prog['done']) * K / max(rate, 1e-6) / 60:.1f} min", flush=True)
    info["complete"] = True
    write_json(info_path, info)
    return d


if __name__ == "__main__":
    a = parse()
    if a.compile:
        torch._dynamo.config.cache_size_limit = 64
    run(a)
