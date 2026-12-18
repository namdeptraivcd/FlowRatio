# FLUX.1-dev · PNAPO & FlowRatio v0.3.3

Clean, self-contained repository for running **PNAPO** and **FlowRatio v0.3.3** on **FLUX.1-dev** (single GPU: **H200 141 GB** or **H100 80 GB**).

## Workflow

1. **Frozen prompts** (`assets/flux1dev/`): 15,000 DiffusionDB training prompts + 2,000 OPDv1 test prompts (SHA-256 verified before every run).
2. **Pair generation** (`gen_pairs.py`): Generates 2 images per prompt from FLUX.1-dev (`30,000 images`, 512×512, 50 Euler steps, guidance `1.0`, BF16) and labels each pair with **HPSv2.1**.
3. **Training** (`train.py`): Trains two independent rank-32 LoRAs for 2 epochs (14,718 train pairs, 3,680 updates each):
   - **PNAPO** (peak LR `1e-6`, cosine floor `2e-7`)
   - **FlowRatio v0.3.3** (peak LR `2e-6`, cosine floor `4e-7`, balanced shared prior starts + batch winner protection)
4. **Inference & evaluation** (`eval.py`, `report_opdv1_ci.py`, optional via `--stage all`): Renders 2,000 OPDv1 prompts at 1024×1024 for base FLUX, PNAPO and FlowRatio v0.3.3, then scores with PickScore, HPSv2.1, ImageReward, Aesthetic and CLIP ViT-H/14 plus 95% bootstrap CIs.

## Quick start (H200 141 GB)

See [FLUX.md](FLUX.md) for the complete setup, monitoring, resume and evaluation instructions.

~~~bash
bash scripts/setup_flux.sh
source .venv/bin/activate

export WORK="$HOME/floww-work"
export HF_HOME="$WORK/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$WORK/torch"
export RUNS="$WORK/experiment-01"
mkdir -p "$WORK" "$RUNS"

hf auth login
python run_flux_v033.py --runs "$RUNS" --stage train --profile h200 --download
python run_flux_v033.py --runs "$RUNS" --stage train --profile h200 --prepare-only

# Direct GPU execution
CUDA_VISIBLE_DEVICES=0 python -u run_flux_v033.py --runs "$RUNS" --stage train --profile h200

# Or via Slurm (passes --profile h200 automatically)
sbatch scripts/h200_flux_v033.sbatch --runs "$RUNS" --stage train
~~~

Use `--stage all` instead of `--stage train` to also run the 2,000-prompt OPDv1 evaluation. On an H100 80 GB card, use `--profile h100` (default) and `scripts/h100_flux_v033.sbatch`.

## Repository layout

| Path | Role |
|---|---|
| [FLUX.md](FLUX.md) | Full H200 / H100 runbook (setup, profiles, hyperparameters, resume, eval) |
| [run_flux_v033.py](run_flux_v033.py) | End-to-end orchestrator (`pairs` → `train` → `all`) with `h100` and `h200` profiles |
| [gen_pairs.py](gen_pairs.py) | Noise-tracked FLUX.1-dev pair generation and HPSv2.1 labeling |
| [train.py](train.py) | LoRA trainer for PNAPO and FlowRatio v0.3.3 |
| [eval.py](eval.py), [report_opdv1_ci.py](report_opdv1_ci.py) | 1024×1024 OPDv1 rendering, 5-metric scoring and bootstrap CI reporting |
| `pv01/` | Core library: FLUX adapters, FlowRatio/PNAPO losses, `WinnerControl`, dataset, rewards and shard verification |
| `assets/flux1dev/` | Frozen 15,000 training prompts, 2,000 OPDv1 test prompts and selection manifest |
| `scripts/` | Environment setup (`setup_flux.sh`), metric cache prep, headless HPSv2 patch and H200/H100 Slurm scripts |
| `tests/test_flux.py` | CPU end-to-end test suite (plan checks, H200 profile guard, velocity parity, train/resume, eval) |

## Running tests

~~~bash
PYTHONPATH=".:tests" pytest -v tests/test_flux.py
~~~
