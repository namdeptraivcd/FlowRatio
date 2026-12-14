"""Cache the paper-table evaluation models before submitting a GPU job."""
import argparse
import hashlib
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from pv01.rewards import (
    Aesthetic,
    CLIP_L_REPO,
    CLIP_L_REVISION,
    LINEAR_DPO_CLIP_REPO,
    LINEAR_DPO_CLIP_REVISION,
    LINEAR_DPO_CLIP_WEIGHTS,
    LINEAR_DPO_HPS_REPO,
    LINEAR_DPO_HPS_REVISION,
    LINEAR_DPO_HPS_WEIGHTS,
)


def prepare_metrics(linear_dpo=False, hpsv3=False, local_files_only=False):
    def files(repo, filenames, revision=None):
        for name in filenames:
            try:
                path = hf_hub_download(repo, name, revision=revision, local_files_only=local_files_only, token=False)
            except LocalEntryNotFoundError as exc:
                raise FileNotFoundError(f"Missing cached metric asset {repo}/{name} at {revision or 'main'}") from exc
            if Path(path).stat().st_size == 0:
                raise ValueError(f"Empty cached model file: {path}")

    clip_processor = ["config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json",
                      "special_tokens_map.json", "vocab.json", "merges.txt"]
    files("xswu/HPSv2", ["HPS_v2.1_compressed.pt"])
    files(LINEAR_DPO_CLIP_REPO, clip_processor)
    files("yuvalkirstain/PickScore_v1", ["config.json", "model.safetensors"])
    files(CLIP_L_REPO, [*clip_processor, "model.safetensors"])
    files("THUDM/ImageReward", ["ImageReward.pt", "med_config.json"])
    files("bert-base-uncased", ["config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt"])

    aesthetic = Path(torch.hub.get_dir()) / Aesthetic.WEIGHTS
    if not local_files_only:
        Aesthetic.checkpoint()
    if not aesthetic.is_file() or hashlib.sha256(aesthetic.read_bytes()).hexdigest() != Aesthetic.SHA256:
        raise ValueError(f"Missing or invalid Aesthetic checkpoint: {aesthetic}")
    print("All five evaluation metrics are cached")

    if linear_dpo:
        files(LINEAR_DPO_HPS_REPO, [LINEAR_DPO_HPS_WEIGHTS], revision=LINEAR_DPO_HPS_REVISION)
        files(LINEAR_DPO_CLIP_REPO, [LINEAR_DPO_CLIP_WEIGHTS], revision=LINEAR_DPO_CLIP_REVISION)
        files(CLIP_L_REPO, ["preprocessor_config.json", "config.json", "model.safetensors"], revision=CLIP_L_REVISION)
        print("HPSv2.0, LAION CLIP ViT-H/14, and pinned CLIP-L/14 image features are cached")
    if hpsv3:
        from pv01.hpsv3_worker import check_hpsv3_runtime, prepare_hpsv3_assets

        prepare_hpsv3_assets(local_files_only=local_files_only)
        print("HPSv3 and Qwen weights are cached")
        if local_files_only:
            check_hpsv3_runtime(os.environ.get("HPSV3_PYTHON"))
            print("HPSv3 inference runtime imports successfully")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear-dpo", action="store_true", help="also cache HPSv2.0 and LAION CLIP ViT-H/14")
    parser.add_argument("--hpsv3", action="store_true", help="also cache the HPSv3 7B and Qwen checkpoint (~33 GB)")
    parser.add_argument("--local-files-only", action="store_true", help="verify caches without downloading any files")
    args = parser.parse_args()
    prepare_metrics(linear_dpo=args.linear_dpo, hpsv3=args.hpsv3, local_files_only=args.local_files_only)


if __name__ == "__main__":
    main()
