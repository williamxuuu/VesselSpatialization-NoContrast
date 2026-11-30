#!/bin/bash
# SLURM array job for the 3D pipeline: each task processes every Nth recording on one GPU.
# Edit the account/partition/GPU lines for your cluster, then from the repository root:
#   sbatch scripts/slurm_3d.sbatch
#SBATCH --job-name=vsnc-3d
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1                 # e.g. gpu:A100:1 or gpu:H100:1, depending on the cluster
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-7                  # 8 tasks; each handles 216/8 = 27 recordings
#SBATCH --output=work/logs/3d_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p work/logs
source .venv/bin/activate
NTASKS=$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))
python -I scripts/process_3d.py configs/3d.toml --phase assets/beat_phase.npz --out work/3d \
  --task "${SLURM_ARRAY_TASK_ID:-0}" --ntasks "$NTASKS"
