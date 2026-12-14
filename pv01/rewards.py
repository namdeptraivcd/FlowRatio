"""Batched reward models, each loaded ONCE.  scorer(images: list[PIL], prompts: list[str]) -> np.ndarray (N,).

hpsv2.score() (v1.2.0) reloads the whole HPS checkpoint on every call; scoring 40k images that way costs more than
generating them.  HPSv21 below builds the same ViT-H-14 once and scores whole batches.  Check parity once with
`python -m pv01.rewards --parity img.png "prompt"` (needs the hpsv2 package).
Raw scales: HPSv2.1 ~0.25-0.35 (PNAPO tables report x100), PickScore ~20-23, CLIP 100 cos, ImageReward ~[-2, 2],
LAION aesthetic ~[4, 8].
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


CLIP_L_REPO = "openai/clip-vit-large-patch14"
CLIP_L_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
LINEAR_DPO_HPS_REPO = "xswu/HPSv2"
LINEAR_DPO_HPS_REVISION = "697403c78157020a1ae59d23f111aa58ced35b0a"
LINEAR_DPO_HPS_WEIGHTS = "HPS_v2_compressed.pt"
LINEAR_DPO_CLIP_REPO = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
LINEAR_DPO_CLIP_REVISION = "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
LINEAR_DPO_CLIP_WEIGHTS = "open_clip_pytorch_model.bin"


class HPSv21:
    def __init__(self, device, checkpoint: str | None = None):
        self.dev = device
        try:                                    # the exact model code hpsv2 uses
            from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
            model, _, pre = create_model_and_transforms(
                "ViT-H-14", None, precision="amp", device=device, jit=False, force_quick_gelu=False,
                force_custom_text=False, force_patch_dropout=False, force_image_size=None, pretrained_image=False,
                image_mean=None, image_std=None, light_augmentation=True, aug_cfg={}, output_dict=True,
                with_score_predictor=False, with_region_predictor=False)
        except ImportError:                     # plain open_clip, same architecture
            import open_clip
            from open_clip import get_tokenizer
            model, _, pre = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None, precision="amp",
                                                                  device=device)
        if checkpoint is None:
            from huggingface_hub import hf_hub_download
            checkpoint = hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt")
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state.get("state_dict", state))
        self.model, self.pre, self.tok = model.to(device).eval(), pre, get_tokenizer("ViT-H-14")

    @torch.no_grad()
    def __call__(self, ims, prompts):
        x = torch.stack([self.pre(im) for im in ims]).to(self.dev)
        tx = self.tok(list(prompts)).to(self.dev)
        with torch.autocast("cuda", enabled=str(self.dev).startswith("cuda")):
            fi = F.normalize(self.model.encode_image(x).float(), dim=-1)
            ft = F.normalize(self.model.encode_text(tx).float(), dim=-1)
        return (fi * ft).sum(-1).cpu().numpy()


class _ClipLike:
    def __init__(self, device, proc_id, model_id, scale_by_logit, cosine_scale=100.0):
        from transformers import AutoModel, AutoProcessor
        self.dev, self.scale_by_logit = device, scale_by_logit
        self.cosine_scale = cosine_scale
        self.proc = AutoProcessor.from_pretrained(proc_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def __call__(self, ims, prompts):
        im = self.proc(images=ims, return_tensors="pt").to(self.dev)
        tx = self.proc(text=list(prompts), padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.dev)
        fi = self.model.get_image_features(**im)
        ft = self.model.get_text_features(**tx)
        fi = F.normalize(getattr(fi, "pooler_output", fi).float(), dim=-1)
        ft = F.normalize(getattr(ft, "pooler_output", ft).float(), dim=-1)
        s = (fi * ft).sum(-1)
        s = s * self.model.logit_scale.exp().float() if self.scale_by_logit else self.cosine_scale * s
        return s.cpu().numpy()


def PickScore(device):
    return _ClipLike(device, "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "yuvalkirstain/PickScore_v1", True)


def CLIPScore(device):
    return _ClipLike(device, "openai/clip-vit-large-patch14", "openai/clip-vit-large-patch14", False)


def PickScoreCosine(device):
    return _ClipLike(device, LINEAR_DPO_CLIP_REPO, "yuvalkirstain/PickScore_v1", False, cosine_scale=1.0)


def _linear_dpo_clip_pixels(im, size):
    from torchvision.transforms import InterpolationMode, functional as transforms
    from open_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

    pixels = transforms.to_tensor(im.convert("RGB"))
    height, width = pixels.shape[-2:]
    scale = size / max(height, width)
    if scale != 1.0:
        height, width = (round(dim * scale) for dim in (height, width))
        pixels = transforms.resize(pixels, [height, width], InterpolationMode.BICUBIC)
        pad_h, pad_w = size - height, size - width
        pixels = transforms.pad(pixels, [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2])
    return transforms.normalize(pixels, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD)


class _LinearDPOViTH:
    """Paired cosine with the tensor-first preprocessing used by Linear-DPO's OpenCLIP fork."""

    def __init__(self, device, repo, revision, filename, autocast=False):
        import open_clip
        from huggingface_hub import hf_hub_download

        self.dev = torch.device(device)
        self.autocast = autocast and self.dev.type == "cuda"
        checkpoint = hf_hub_download(repo, filename, revision=revision)
        self.model = open_clip.create_model("ViT-H-14", pretrained=checkpoint).to(device).eval()
        self.tok = open_clip.get_tokenizer("ViT-H-14")
        self.size = self.model.visual.image_size[0]

    @torch.inference_mode()
    def __call__(self, ims, prompts):
        images = torch.stack([_linear_dpo_clip_pixels(im, self.size) for im in ims]).to(self.dev)
        texts = self.tok(list(prompts)).to(self.dev)
        with torch.autocast("cuda", enabled=self.autocast):
            fi = self.model.encode_image(images, normalize=True)
            ft = self.model.encode_text(texts, normalize=True)
            scores = torch.bmm(fi.unsqueeze(1), ft.unsqueeze(2)).flatten()
        return scores.float().cpu().numpy()


def HPSv20(device):
    """Mixed-precision scorer used by the original OPDv1 evaluation cache."""
    return _LinearDPOViTH(device, LINEAR_DPO_HPS_REPO, LINEAR_DPO_HPS_REVISION, LINEAR_DPO_HPS_WEIGHTS,
                         autocast=True)


def HPSv20LinearDPO(device):
    """Linear-DPO's validator passes PIL images, whose HPSv2.0 path runs in FP32."""
    return _LinearDPOViTH(device, LINEAR_DPO_HPS_REPO, LINEAR_DPO_HPS_REVISION, LINEAR_DPO_HPS_WEIGHTS)


def CLIPLinearDPO(device):
    return _LinearDPOViTH(device, LINEAR_DPO_CLIP_REPO, LINEAR_DPO_CLIP_REVISION, LINEAR_DPO_CLIP_WEIGHTS)


class CLIPImageFeatures:
    """L2-normalized OpenAI CLIP ViT-L/14 projected image embeddings."""

    cache_identity = f"{CLIP_L_REPO}:image_projection:l2:v1"

    def __init__(self, device):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.dev = device
        self.processor = CLIPImageProcessor.from_pretrained(CLIP_L_REPO, revision=CLIP_L_REVISION)
        self.model = CLIPVisionModelWithProjection.from_pretrained(CLIP_L_REPO, revision=CLIP_L_REVISION)
        self.model = self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, ims):
        images = self.processor(images=ims, return_tensors="pt").to(self.dev)
        features = self.model(**images).image_embeds
        return F.normalize(features.float(), dim=-1).cpu().numpy()


class HPSv3:
    """Official local HPSv3 7B inference in the optional isolated runtime."""

    def __init__(self, device):
        self.worker = None
        python = os.environ.get("HPSV3_PYTHON")
        if python:
            self.worker = subprocess.Popen(
                [python, "-u", "-m", "pv01.hpsv3_worker", str(device)],
                cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                encoding="utf-8",
            )
            try:
                if self._receive() != {"ready": True}:
                    raise RuntimeError("Unexpected response from the HPSv3 worker")
            except Exception:
                self.close()
                raise
        else:
            from .hpsv3_worker import load_inferencer

            self.inferencer = load_inferencer(device)

    def _receive(self):
        line = self.worker.stdout.readline()
        if not line:
            raise RuntimeError("HPSv3 worker exited. See its stderr for the initialization or inference error.")
        return json.loads(line)

    def score_paths(self, paths, prompts):
        if self.worker is None:
            from .hpsv3_worker import paired_scores

            scores = paired_scores(self.inferencer, paths, prompts)
        else:
            request = dict(paths=[str(Path(path).resolve()) for path in paths], prompts=list(prompts))
            self.worker.stdin.write(json.dumps(request) + "\n")
            self.worker.stdin.flush()
            scores = self._receive()["scores"]
        return np.asarray(scores, dtype=np.float32)

    def __call__(self, ims, prompts):
        if self.worker is None:
            return self.score_paths(ims, prompts)
        with tempfile.TemporaryDirectory(prefix="pnapo-hpsv3-") as directory:
            paths = [Path(directory) / f"{i}.png" for i in range(len(ims))]
            for image, path in zip(ims, paths):
                image.save(path)
            return self.score_paths(paths, prompts)

    def close(self):
        if self.worker is not None:
            self.worker.stdin.close()
            try:
                self.worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            self.worker.stdout.close()
            self.worker = None


class ImageRewardScore:
    def __init__(self, device):
        import ImageReward as RM
        from huggingface_hub import hf_hub_download

        self.dev = device
        weights = hf_hub_download("THUDM/ImageReward", "ImageReward.pt")
        config = hf_hub_download("THUDM/ImageReward", "med_config.json")
        self.rm = RM.load(weights, device=device, med_config=config)

    @torch.no_grad()
    def __call__(self, ims, prompts):
        tokens = self.rm.blip.tokenizer(list(prompts), padding="max_length", truncation=True,
                                        max_length=35, return_tensors="pt").to(self.dev)
        images = torch.stack([self.rm.preprocess(im) for im in ims]).to(self.dev)
        scores = self.rm.score_gard(tokens.input_ids, tokens.attention_mask, images)
        return scores.flatten().float().cpu().numpy()


class Aesthetic:
    """LAION improved aesthetic predictor: MLP on L2-normalised CLIP ViT-L/14 image embeddings."""
    WEIGHTS = "sac+logos+ava1-l14-linearMSE.pth"
    URL = ("https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/"
           "6934dd81792f086e613a121dbce43082cb8be85e/sac%2Blogos%2Bava1-l14-linearMSE.pth")
    SHA256 = "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0"

    @classmethod
    def checkpoint(cls):
        weights = os.path.join(torch.hub.get_dir(), cls.WEIGHTS)
        if not os.path.isfile(weights):
            os.makedirs(os.path.dirname(weights), exist_ok=True)
            torch.hub.download_url_to_file(cls.URL, weights, hash_prefix=cls.SHA256)
        return weights

    def __init__(self, device, weights: str | None = None):
        from transformers import CLIPModel, CLIPProcessor
        self.dev = device
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()

        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.Linear(768, 1024), torch.nn.Dropout(0.2), torch.nn.Linear(1024, 128), torch.nn.Dropout(0.2),
                    torch.nn.Linear(128, 64), torch.nn.Dropout(0.1), torch.nn.Linear(64, 16), torch.nn.Linear(16, 1))

            def forward(self, x):
                return self.layers(x)
        self.mlp = MLP()
        self.mlp.load_state_dict(torch.load(weights or self.checkpoint(), map_location="cpu", weights_only=True))
        self.mlp = self.mlp.to(device).eval()

    @torch.no_grad()
    def __call__(self, ims, prompts):
        im = self.proc(images=ims, return_tensors="pt").to(self.dev)
        features = self.clip.get_image_features(**im)
        fi = F.normalize(getattr(features, "pooler_output", features).float(), dim=-1)
        return self.mlp(fi).squeeze(-1).cpu().numpy()


class FakeReward:
    """For CPU tests only: mean brightness."""

    def __init__(self, device=None):
        pass

    def __call__(self, ims, prompts):
        return np.array([np.asarray(im, dtype=np.float32).mean() / 255.0 for im in ims], dtype=np.float32)


FACTORY = {"hpsv2": HPSv21, "pickscore": PickScore, "clip": CLIPScore, "imagereward": ImageRewardScore,
           "aesthetic": Aesthetic, "fake": FakeReward, "hpsv2_0": HPSv20, "hpsv3": HPSv3,
           "hpsv2_0_fp32": HPSv20LinearDPO, "pickscore_cosine": PickScoreCosine,
           "clip_linear_dpo": CLIPLinearDPO, "aesthetic_linear_dpo": Aesthetic}


def build_scorers(names, device, required=()):
    out = {}
    for n in [x for x in names if x]:
        try:
            out[n] = FACTORY[n](device)
        except Exception as e:  # noqa: BLE001
            if n in required:
                raise
            print(f"[rewards] {n} unavailable, skipped: {e}")
    return out


def _parity():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", nargs=2, metavar=("IMAGE", "PROMPT"))
    a = ap.parse_args()
    from PIL import Image
    import hpsv2
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    im = Image.open(a.parity[0]).convert("RGB")
    ref = float(hpsv2.score(a.parity[0], a.parity[1], hps_version="v2.1")[0])
    got = float(HPSv21(dev)([im], [a.parity[1]])[0])
    print(f"hpsv2.score = {ref:.5f}   batched HPSv21 = {got:.5f}   |diff| = {abs(ref - got):.2e}")


if __name__ == "__main__":
    _parity()
