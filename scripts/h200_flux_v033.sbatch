#!/usr/bin/env bash
# FLUX.1-dev PNAPO + FlowRatio v0.3.3 on one H200 141 GB. Training hyperparameters match the H100 run;
# only generation, rendering and scoring batches are larger. Add cluster-specific --partition/--gres to sbatch.
#SBATCH --job-name=flux-v033-h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=slurm-%x-%j.log
#SBATCH --open-mode=append

set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$PWD/.venv/bin/python" -u run_flux_v033.py --profile h200 "$@"
