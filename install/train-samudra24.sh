#!/bin/bash
# Build the isolated 2024 Samudra (`M2LInES/Samudra@85474ae6`) training venv:
#   bash install/train-samudra24.sh [--data-dir /path/to/aimip-data] [--venv /path/to/venv-samudra24] [--python python3.12]
#
# Run on an internet-connected Linux x86_64 node with CPython 3.12.
set -euo pipefail
umask 022

py="${AIMIP_PYTHON:-python3.12}"
data_dir="${AIMIP_DATA:-}"
venv_dir=""

usage() {
  echo "Usage: bash install/train-samudra24.sh [--data-dir DIR] [--venv DIR] [--python PY]" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)
      [[ $# -ge 2 ]] || usage
      data_dir=$2
      shift 2
      ;;
    --venv)
      [[ $# -ge 2 ]] || usage
      venv_dir=$2
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || usage
      py=$2
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      ;;
  esac
done

if [[ -z "$venv_dir" ]]; then
  if [[ -z "$data_dir" ]]; then
    echo "Set AIMIP_DATA or pass --data-dir DIR (or --venv DIR)." >&2
    exit 2
  fi
  venv_dir="$data_dir/train-references/venv-samudra24"
fi

if [[ -e "$venv_dir" ]]; then
  echo "Refusing to overwrite existing path: $venv_dir (remove it first or pass a new --venv)." >&2
  exit 1
fi

command -v "$py" >/dev/null || { echo "Python interpreter not found: $py" >&2; exit 2; }
"$py" -I -c 'import platform, sys; sys.exit(0 if sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info[:2] == (3, 12) else "train-samudra24.sh requires Linux x86_64 and CPython 3.12.")'

mkdir -p "$(dirname "$venv_dir")"
"$py" -m venv "$venv_dir"
vpy="$venv_dir/bin/python"

export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1

"$vpy" -I -m pip install --upgrade "pip==25.2" "setuptools<81" wheel
"$vpy" -I -m pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.12.*"
"$vpy" -I -m pip install \
  "numpy>=2,<3" \
  scipy \
  "xarray>=2025.6,<2026.4" \
  "zarr>=2.18,<3" \
  "dask[array]" \
  netCDF4 \
  s3fs \
  einops \
  "hydra-core>=1.3.2,<1.4" \
  "hydra-submitit-launcher>=1.2,<2" \
  submitit \
  "omegaconf>=2.3,<2.4" \
  torchinfo \
  tqdm \
  matplotlib \
  wandb \
  xrft \
  gcm-filters \
  pyyaml

"$vpy" -I -B - <<'PY'
import sys
import torch
import numpy
import scipy
import xarray
import zarr
import dask.array
import netCDF4
import s3fs
import einops
import hydra
import submitit
import omegaconf
import torchinfo
import tqdm
import matplotlib
import wandb
import xrft
import gcm_filters
import yaml

if not torch.version.cuda:
    sys.exit(f"Expected CUDA torch build in venv-samudra24, got torch {torch.__version__} (cuda={torch.version.cuda})")
print(f"venv-samudra24 import check OK: torch={torch.__version__}, cuda={torch.version.cuda}, xarray={xarray.__version__}, zarr={zarr.__version__}")
PY

freeze_file="${venv_dir}-freeze.txt"
"$vpy" -I -m pip freeze --all > "$freeze_file"
echo "Built $venv_dir (freeze: $freeze_file)"
