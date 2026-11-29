#!/bin/bash
# One allocation, two sequential trainers. The caller supplies the pristine reference YAML.
set -euo pipefail
model=$1
shift
prefix=${1:?supply installed AIMIP prefix}
run_root=${2:?supply configured AIMIP run root}
author_yaml=${3:?supply original author training YAML}
case "$model" in
  ace2-era5) source_dir=${4:?supply the ace-70c966ed checkout}; version=2026.1.1 ;;
  ace2s-shield-plus) source_dir=${4:?supply the ace-4ca6589b checkout}; version=2026.4.0 ;;
  hiro-acev2) source_dir="$prefix/overlay-fme-2026.10.0"; version=2026.10.0 ;;
  *) exit 2 ;;
esac
tools=$(cd "$(dirname "$0")" && pwd -P)
source_dir=$(cd "$source_dir" && pwd -P)
author_yaml=$(realpath "$author_yaml")
py="$prefix/venv/bin/python"
aimip="$prefix/bin/aimip"
# The isolated AIMIP rank imports its observer from the installed package.
"$py" -I -c 'from aimip.train_exec import observe_smoke_batch_losses'
umask 077
work=$(mktemp -d "$run_root/parity-$model-XXXXXX")
echo "Parity evidence: $work"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=16 CUBLAS_WORKSPACE_CONFIG=:4096:8
export AIMIP_FME_2026_10_OVERLAY="$prefix/overlay-fme-2026.10.0"
export WANDB_MODE=disabled
cd "$work"
if ! command -v git >/dev/null; then
  # Historical fme catches a failed git probe, but not a missing binary.
  mkdir git-unavailable
  printf '%s\n' '#!/bin/sh' 'exit 1' > git-unavailable/git
  chmod 700 git-unavailable/git
  export PATH="$work/git-unavailable:$PATH"
fi
checkpoint_args=()
if [[ $model == ace2-era5 ]]; then
  "$aimip" train smoke new "$model" --out "$work/donor" --gpus 1
  "$py" -I "$tools/parity.py" seed-inputs "$work" "$author_yaml"
  PARITY_FME_SOURCE="$source_dir" PYTHONPATH="$source_dir" PYTHONNOUSERSITE=1 "$py" -P "$tools/parity.py" seed "$work"
  checkpoint_args=(--checkpoint "$work/fresh-phase1.tar")
elif [[ $model == ace2s-shield-plus ]]; then
  "$aimip" train smoke new "$model" --out "$work/donor" --gpus 1
  "$py" -I "$tools/parity.py" shield-initial "$work" "$author_yaml"
  checkpoint_args=(--checkpoint "$work/shield-paper-initial.tar")
fi
"$aimip" train smoke new "$model" --out "$work/ours" --gpus 1 "${checkpoint_args[@]}"
"$py" -I "$tools/parity.py" prepare "$work" "$author_yaml"
# One exec-train invocation runs segment 1 (exactly five updates). Do not submit the two-segment smoke array.
"$aimip" exec-train "$work/ours" >"$work/ours-console.log" 2>&1 || { tail -60 "$work/ours-console.log"; exit 1; }
"$py" -I "$tools/parity.py" check-losses "$work/ours/train/out.log"
"$py" -I "$tools/parity.py" record-data "$work"
export PARITY_WORK="$work" PARITY_FME_SOURCE="$source_dir" PARITY_FME_VERSION="$version"
export PYTHONPATH="$tools/observer:$source_dir" PYTHONNOUSERSITE=1
export PARITY_ARM=reference
"$py" -P -m fme.ace.train "$work/reference.yaml" >"$work/reference-console.log" 2>&1 || {
  tail -60 "$work/reference-console.log"; exit 1;
}
"$py" -I "$tools/parity.py" check-losses "$work/reference/out.log"
if [[ $model == hiro-acev2 ]]; then
  PARITY_ARM=buffered "$py" -P -m fme.ace.train "$work/buffered.yaml" >"$work/buffered-console.log" 2>&1 || {
    tail -60 "$work/buffered-console.log"; exit 1;
  }
fi
"$py" -I "$tools/parity.py" compare "$work"
