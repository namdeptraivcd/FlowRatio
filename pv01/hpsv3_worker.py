"""Run the official HPSv3 7B inferencer with its own dependencies and the shared HF cache."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path


HPSV3_REPO = "MizzenAI/HPSv3"
HPSV3_REVISION = "4f81e3e09edd82fe3c5f636444c721b592a735ca"
HPSV3_WEIGHTS = "HPSv3.safetensors"
QWEN_REPO = "Qwen/Qwen2-VL-7B-Instruct"
QWEN_REVISION = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
QWEN_FILES = ["*.safetensors", "*.json", "merges.txt"]


def prepare_hpsv3_assets(local_files_only=False):
    from huggingface_hub import hf_hub_download, snapshot_download

    checkpoint = hf_hub_download(HPSV3_REPO, HPSV3_WEIGHTS, revision=HPSV3_REVISION,
                                 local_files_only=local_files_only, token=False)
    base = snapshot_download(QWEN_REPO, revision=QWEN_REVISION, allow_patterns=QWEN_FILES,
                             local_files_only=local_files_only, token=False)
    base = Path(base)
    index = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))
    needed = {"config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"}
    needed.update(index["weight_map"].values())
    missing = sorted(name for name in needed if not (base / name).is_file())
    if missing:
        raise FileNotFoundError(f"Incomplete HPSv3 Qwen cache at {base}. Missing {', '.join(missing)}")
    return checkpoint, base


def load_inferencer(device):
    HPSv3RewardInferencer = inferencer_type()
    import yaml

    checkpoint, base = prepare_hpsv3_assets(local_files_only=True)
    config = yaml.safe_load(files("hpsv3").joinpath("config/HPSv3_7B.yaml").read_text(encoding="utf-8"))
    config["model_name_or_path"] = str(base)
    config["disable_flash_attn2"] = True
    with tempfile.TemporaryDirectory(prefix="pnapo-hpsv3-config-") as directory:
        path = Path(directory) / "HPSv3_7B.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return HPSv3RewardInferencer(config_path=str(path), checkpoint_path=checkpoint, device=str(device))


def inferencer_type():
    if version("transformers") != "4.45.2":
        raise RuntimeError("HPSv3 requires Transformers 4.45.2. Set HPSV3_PYTHON to the isolated venv interpreter.")
    from hpsv3 import HPSv3RewardInferencer

    return HPSv3RewardInferencer


def check_hpsv3_runtime(python=None):
    subprocess.run(
        [python or sys.executable, "-B", "-c", "from pv01.hpsv3_worker import inferencer_type; inferencer_type()"],
        cwd=Path(__file__).resolve().parents[1], check=True,
    )


def paired_scores(inferencer, images, prompts):
    if len(images) != len(prompts):
        raise ValueError("HPSv3 requires one prompt per image")
    scores = inferencer.reward(list(prompts), image_paths=list(images))
    return scores[:, 0].detach().float().cpu().tolist()


def main(device):
    # Keep the JSON response stream free of upstream model logs.
    responses = sys.stdout
    with redirect_stdout(sys.stderr):
        inferencer = load_inferencer(device)
        print(json.dumps(dict(ready=True)), file=responses, flush=True)
        for line in sys.stdin:
            request = json.loads(line)
            scores = paired_scores(inferencer, request["paths"], request["prompts"])
            print(json.dumps(dict(scores=scores)), file=responses, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
