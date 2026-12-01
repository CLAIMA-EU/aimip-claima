#!/bin/bash
# On the partner login node: bash RUN-ME.sh ACCOUNT /absolute/shared/scratch [--lora 8] [--parity]
set -euo pipefail
umask 077
if [[ $# -lt 2 || $# -gt 5 ]]; then
  echo "Usage: bash RUN-ME.sh ACCOUNT /absolute/shared/scratch [--lora RANK[:ALPHA]] [--parity]" >&2
  exit 2
fi
account=$1
root=$2
shift 2
[[ -n "$account" && "$account" != CHANGE_ME && "$account" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "Invalid Slurm account" >&2; exit 2; }
[[ "$root" =~ ^/[A-Za-z0-9._/+\-]+$ && "$root" != *..* && -d "$root" ]] || { echo "Supply an existing shared scratch directory" >&2; exit 2; }
lora_args=()
run_parity=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lora)
      [[ $# -ge 2 ]] || { echo "Expected --lora RANK[:ALPHA]" >&2; exit 2; }
      lora_args=(--lora "$2")
      shift 2
      ;;
    --parity)
      run_parity=1
      shift
      ;;
    *)
      echo "Expected --lora RANK[:ALPHA] or --parity" >&2
      exit 2
      ;;
  esac
done
cd "$(dirname "$0")"
for tool in sbatch squeue; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. Run the kit on a Slurm login node with Slurm on PATH." >&2; exit 2; }
done
py=${AIMIP_PYTHON:-python3.12}
sha256sum --quiet -c SHA256SUMS
site=$("$py" -I -c 'import json; print(json.load(open("kit.json"))["site"])')
model=$("$py" -I -c 'import json; print(json.load(open("kit.json"))["model"])')
preset=${AIMIP_PARTNER_TRAIN_PRESET:-$site}
if [[ "$preset" != "$site" ]] && [[ "$site" != mn5 || "$preset" != levante ]]; then
  echo "A training preset override is supported only for a Levante rehearsal of the MN5 kit." >&2
  exit 2
fi
if [[ "$site" == lumi ]]; then
  echo "LUMI recommends lumi-container-wrapper for Python environments on Lustre. This native partner test installs a temporary venv on shared storage. Use a CSC-approved scratch location and remove the working directory afterwards." >&2
else
  echo "The CUDA 13.0 kit requires NVIDIA driver 580 or newer on the GPU node."
  if drivers=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null) && [[ -n "$drivers" ]]; then
    while read -r driver; do
      major=${driver%%.*}
      if [[ ! "$major" =~ ^[0-9]+$ || "$major" -lt 580 ]]; then
        echo "Login-node driver $driver is below the CUDA 13 floor. The job will refuse a GPU-node driver below 580." >&2
      fi
    done <<< "$drivers"
  else
    echo "No GPU driver visible on the login node; the MN5 job checks nvidia-smi inside its allocation."
  fi
fi
if [[ ${#lora_args[@]} -gt 0 ]]; then
  case "$model" in ace2s|hiro-ace|ace2s-shield-plus) ;; *) echo "Build a LoRA kit with --model ace2s, hiro-ace or ace2s-shield-plus" >&2; exit 2;; esac
fi
work=$(mktemp -d "$root/aimip-partner-XXXXXXXX")
prefix="$work/native"
run="$work/runs/smoke"
echo "Partner smoke working directory: $work"
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1
export XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/cache/matplotlib" HF_HOME="$work/cache/huggingface"
export TMPDIR="$work/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
unset AIMIP_REGISTRY AIMIP_TRAIN_SITE_CONFIG
partition_args=()
if [[ -n "${AIMIP_PARTNER_PARTITION:-}" ]]; then partition_args=(--partition "$AIMIP_PARTNER_PARTITION"); fi
bash install/install-native.sh --site "$site" --python "$py" --prefix "$prefix" --run-root "$work/runs" --allow-group-parents \
  "${partition_args[@]}" --account "$account" --wheelhouse "$PWD/wheels"
# Reuse disk blocks on the same filesystem. Cross-filesystem copies are allowed.
cp -al data/. "$prefix/data/" 2>/dev/null || cp -a data/. "$prefix/data/"
cp smoke-registry.json "$prefix/data/registry.json"
aimip="$prefix/bin/aimip"
site_args=()
if [[ -n "${AIMIP_PARTNER_QOS:-}" ]]; then site_args=(--qos "$AIMIP_PARTNER_QOS"); fi
"$aimip" train site init --preset "$preset" --account "$account" "${site_args[@]}" "${partition_args[@]}"
"$aimip" train site check
"$aimip" train smoke new "$model" --out "$run" --gpus 1 "${lora_args[@]}"
"$aimip" train submit "$run"
job=$(cat "$run/train-job.id")
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected submit receipt. Inspect $run before retrying." >&2; exit 1; }
echo "Submitted Slurm array $job; after disconnect run: $aimip train smoke verify $run"
empty_polls=0
while [[ ! -f "$run/train-state/STOP" && ! -f "$run/train-state/COMPLETE" ]]; do
  queued=$(squeue --noheader --user="$(id -un)" --format='%F') || {
    echo "Cannot query job $job. Inspect the queue and use the verify command above." >&2
    exit 1
  }
  if grep -Fxq "$job" <<< "$queued"; then
    empty_polls=0
  else
    empty_polls=$((empty_polls + 1))
    [[ "$empty_polls" -lt 2 ]] || break
  fi
  sleep 15
done
rc=0
"$aimip" train smoke verify "$run" || rc=$?
if [[ -f "$run/smoke-report.json" ]]; then echo "Send this report: $run/smoke-report.json"; fi
if [[ "$run_parity" == 1 ]]; then
  parity_out="$work/runs/parity"
  "$aimip" train parity "$model" --out "$parity_out" --machine "$site" --gpus 1 --plan-only "${lora_args[@]}" || rc=$?
  if [[ -f "$parity_out/parity-plan.json" ]]; then echo "Parity plan written: $parity_out/parity-plan.json"; fi
  if [[ -f "$parity_out/parity.json" ]]; then echo "Send this parity report: $parity_out/parity.json"; fi
fi
exit "$rc"
