#!/usr/bin/env bash
# Run from a Linux checkout on the login node or GPU host.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3}" -m venv .venv
fi
python_bin="$PWD/.venv/bin/python"
"$python_bin" -m pip install --upgrade pip
"$python_bin" -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchvision==0.21.0
"$python_bin" -m pip install -r requirements-h100.txt
"$python_bin" -m pip check
"$python_bin" -B scripts/prepare_hpsv2_headless.py
"$python_bin" -c 'import torch, torchvision, diffusers, peft, transformers, sentencepiece; print("PyTorch", torch.__version__, "Diffusers", diffusers.__version__)'
