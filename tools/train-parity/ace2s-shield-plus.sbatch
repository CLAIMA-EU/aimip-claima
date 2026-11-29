#!/bin/bash
#SBATCH --job-name=parity-shieldplus
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100_80:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
# Submit from tools/train-parity (Slurm spools the batch file elsewhere).
exec bash "${PARITY_TOOLS:-$SLURM_SUBMIT_DIR}/compare.sh" ace2s-shield-plus "$@"
