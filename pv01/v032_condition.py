"""Cache SD3's empty text conditioning separately from the read-only CFG 1 pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from filelock import FileLock
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .artifacts import read_json
from .data import shard_dirs


def _metadata(info):
    fields = ("model", "revision", "max_sequence_length", "embed_shape", "pooled_dim")
    source = {key: info[key] for key in fields}
    return {"format": "sd3-empty-bf16-v1", "prompt": "", "source": json.dumps(source, sort_keys=True)}


def _check(tensors, info):
    expected = {"prompt_embeds": (1, *info["embed_shape"]), "pooled": (1, info["pooled_dim"])}
    if tensors.keys() != expected.keys():
        raise ValueError("Empty conditioning requires both prompt_embeds and pooled")
    for name, shape in expected.items():
        t = tensors[name]
        if t.shape != shape or t.dtype != torch.float16 or not torch.isfinite(t).all():
            raise ValueError(f"Invalid empty {name}, expected finite float16 tensor of shape {shape}")


def write_condition(path, info, prompt_embeds, pooled):
    """Publish both tensors atomically, using the same on-disk precision as gen_pairs."""
    path = Path(path)
    tensors = {name: value.detach().to(device="cpu", dtype=torch.float16).contiguous()
               for name, value in (("prompt_embeds", prompt_embeds), ("pooled", pooled))}
    _check(tensors, info)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / "condition.safetensors"
        save_file(tensors, str(tmp), metadata=_metadata(info))
        tmp.replace(path)


def load_condition(path, info, device):
    """Return [1, L, D] and [1, P] float32 tensors, matching PairDataset.__getitem__."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if f.metadata() != _metadata(info):
            raise ValueError(f"{path}: empty conditioning does not match the training model or pair metadata")
        tensors = {key: f.get_tensor(key) for key in f.keys()}
    _check(tensors, info)
    return tuple(tensors[key].to(device=device, dtype=torch.float32) for key in ("prompt_embeds", "pooled"))


@torch.no_grad()
def _encode(info):
    if not torch.cuda.is_available():
        raise RuntimeError("Encoding SD3 empty conditioning requires CUDA")
    from diffusers import StableDiffusion3Pipeline

    pipe = StableDiffusion3Pipeline.from_pretrained(
        info["model"], revision=info["revision"], torch_dtype=torch.bfloat16,
        transformer=None, vae=None, local_files_only=True,
    ).to(device="cuda", dtype=torch.bfloat16)
    # With default clip_skip, encoding [""] once is the same empty CLIP + T5
    # branch as SD3's CFG encoder. No positive prompt or second pass is needed.
    pe, _, po, _ = pipe.encode_prompt(
        prompt=[""], prompt_2=None, prompt_3=None, device="cuda", num_images_per_prompt=1,
        do_classifier_free_guidance=False, max_sequence_length=info["max_sequence_length"],
    )
    return pe, po


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="pairs directory or training shard glob")
    parser.add_argument("--out", type=Path, required=True, help="output .safetensors file")
    a = parser.parse_args(argv)
    data = Path(a.data)
    spec = str(data / "shard_*") if data.is_dir() and not (data / "info.json").exists() else a.data
    shards = [read_json(Path(d) / "info.json") for d in shard_dirs(spec)]
    info = shards[0]
    if (not info["model"] or not info["revision"] or info["max_sequence_length"] != 128
            or any(s["noise_dtype"] != "bfloat16" or s["lora"] != "none" for s in shards)):
        raise ValueError("Expected frozen SD3 pairs with a pinned revision, BF16 and T5 length 128")
    if any(_metadata(s) != _metadata(info) for s in shards[1:]):
        raise ValueError("Pair shards have different text conditioning metadata")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(a.out) + ".lock"):
        if a.out.exists():
            load_condition(a.out, info, "cpu")
            print(f"Using cached empty conditioning at {a.out}", flush=True)
            return
        write_condition(a.out, info, *_encode(info))
        print(f"Saved SD3 empty conditioning at {a.out}", flush=True)


if __name__ == "__main__":
    main()
