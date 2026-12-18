#!/usr/bin/env bash
# SD3-Medium PNAPO + FlowRatio v0.3.3 on one H100 80 GB. Add cluster-specific --partition/--gres to sbatch.
#SBATCH --job-name=sd3m-v033-15k
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=112G
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%x-%j.log
#SBATCH --open-mode=append

set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}" TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$PWD/.venv/bin/python" -u run_sd3m_v033.py "$@"
