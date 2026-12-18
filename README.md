# PNAPO & FlowRatio v0.3.3 (FLUX.1-dev & SD3-Medium)

Clean, self-contained repository for running **PNAPO** and **FlowRatio v0.3.3** on two backbones (**FLUX.1-dev** and **SD3-Medium**), configured for **H200 141 GB** and **H100 80 GB** single-GPU runs.

## Workflow

Both backbones follow the same end-to-end pipeline:

1. **Frozen prompts** (`assets/flux1dev/`): 15,000 DiffusionDB training prompts + 2,000 OPDv1 test prompts (SHA-256 verified before every run).
2. **Pair generation** (`gen_pairs.py`): Generates 2 images per prompt (`30,000 images`, 512×512, 50 Euler steps, guidance `1.0`, BF16) and labels each pair with **HPSv2.1**.
3. **Training** (`train.py`): Trains two independent rank-32 LoRAs for 2 epochs (14,718 train pairs): **PNAPO** and **FlowRatio v0.3.3** (balanced shared prior starts + batch winner protection).
4. **Inference & evaluation** (`eval.py`, `report_opdv1_ci.py`, optional via `--stage all`): Renders 2,000 OPDv1 prompts at 1024×1024 for Base, PNAPO and FlowRatio v0.3.3, then scores with PickScore, HPSv2.1, ImageReward, Aesthetic and CLIP ViT-H/14 plus 95% bootstrap CIs.

## Backbones & Runbooks

| Backbone | Runner | Runbook | H200 Slurm | H100 Slurm |
|---|---|---|---|---|
| **FLUX.1-dev** | [run_flux_v033.py](run_flux_v033.py) | [FLUX.md](FLUX.md) | [h200_flux_v033.sbatch](scripts/h200_flux_v033.sbatch) | [h100_flux_v033.sbatch](scripts/h100_flux_v033.sbatch) |
| **SD3-Medium** | [run_sd3m_v033.py](run_sd3m_v033.py) | [SD3M.md](SD3M.md) | [h200_sd3m_v033.sbatch](scripts/h200_sd3m_v033.sbatch) | [h100_sd3m_v033.sbatch](scripts/h100_sd3m_v033.sbatch) |

## Quick start (H200 141 GB)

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

# FLUX.1-dev (download -> verify -> run)
python run_flux_v033.py --runs "$RUNS" --stage train --profile h200 --download
python run_flux_v033.py --runs "$RUNS" --stage train --profile h200 --prepare-only
sbatch scripts/h200_flux_v033.sbatch --runs "$RUNS" --stage train

# SD3-Medium (download -> verify -> run)
python run_sd3m_v033.py --runs "$RUNS" --stage train --profile h200 --download
python run_sd3m_v033.py --runs "$RUNS" --stage train --profile h200 --prepare-only
sbatch scripts/h200_sd3m_v033.sbatch --runs "$RUNS" --stage train
~~~

Use `--stage all` instead of `--stage train` to also run the 2,000-prompt OPDv1 evaluation. On a direct GPU machine, replace `sbatch ...` with `CUDA_VISIBLE_DEVICES=0 python -u run_<backbone>_v033.py --runs "$RUNS" --stage train --profile h200`.

## Repository layout

| Path | Role |
|---|---|
| [FLUX.md](FLUX.md), [SD3M.md](SD3M.md) | Full H200 / H100 runbooks for each backbone |
| [run_flux_v033.py](run_flux_v033.py), [run_sd3m_v033.py](run_sd3m_v033.py) | End-to-end orchestrators (`pairs` → `train` → `all`) with `h100` and `h200` profiles |
| [gen_pairs.py](gen_pairs.py) | Noise-tracked pair generation and HPSv2.1 labeling |
| [train.py](train.py) | LoRA trainer for PNAPO and FlowRatio v0.3.3 |
| [eval.py](eval.py), [report_opdv1_ci.py](report_opdv1_ci.py) | 1024×1024 OPDv1 rendering, 5-metric scoring and bootstrap CI reporting |
| `pv01/` | Core library: FLUX/SD3 adapters, FlowRatio/PNAPO losses, `WinnerControl`, dataset, rewards and shard verification |
| `assets/flux1dev/` | Frozen 15,000 training prompts, 2,000 OPDv1 test prompts and selection manifest |
| `scripts/` | Environment setup (`setup_flux.sh`), metric cache prep, headless HPSv2 patch and H200/H100 Slurm scripts |
| `tests/` | CPU end-to-end test suites for FLUX ([test_flux.py](tests/test_flux.py)) and SD3-M ([test_sd3m.py](tests/test_sd3m.py)) |

## Running tests

~~~bash
PYTHONPATH=".:tests" pytest -v tests/
~~~
