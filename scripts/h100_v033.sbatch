#!/usr/bin/env bash
#SBATCH --job-name=v033-cfg1-2ep
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%x-%j.log
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
data_root="${PNAPO_DATA_ROOT:-/mnt/data/dongnv/pnapo_sd3m_h100}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$data_root/huggingface/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$data_root/huggingface/xet}"
export HF_HUB_OFFLINE=1 TORCH_HOME="${TORCH_HOME:-$data_root/torch}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}" PYTHONUNBUFFERED=1

trial="$data_root/runs/sd3m_flowratio_v033_15k_cfg1_opdv1_2k_2ep"
mkdir -p "$trial/jobs"
printf 'job=%s\ncode=%s\n' "$SLURM_JOB_ID" "$PWD" > "$trial/jobs/$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
exec "$PWD/.venv/bin/python" -u run_sd3m_v032.py --method v033 --runs "$data_root/runs" --cfg 1 --epochs 2
