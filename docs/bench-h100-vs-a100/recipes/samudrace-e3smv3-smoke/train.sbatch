#!/bin/bash
# aimip-train-generated v1
#SBATCH --job-name=g08jsmoke
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=acc_ehpc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --array=1-2%1
#SBATCH --signal=B:TERM@120
#SBATCH --output=<RUN_ROOT>/g08j-smoke-samudrace-e3smv3/slurm-%A_%a.out
#SBATCH --error=<RUN_ROOT>/g08j-smoke-samudrace-e3smv3/slurm-%A_%a.err

set -euo pipefail
exec "<PREFIX>/bin/aimip" exec-train "<RUN_ROOT>/g08j-smoke-samudrace-e3smv3"
