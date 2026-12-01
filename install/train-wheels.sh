#!/bin/bash
# Build on an internet-connected CPython 3.12 Linux x86_64 host for the partner.
set -euo pipefail
site=$1
python=$2
out=$3
source_tree=$4
here=$(cd "$(dirname "$0")" && pwd)
constraints="$here/../container/constraints.txt"
case "$site" in
  lumi) torch='2.9.1+rocm6.4'; index=rocm6.4 ;;
  mn5) torch='2.14.0+cu130'; index=cu130 ;;
  *) echo "Unknown training site: $site" >&2; exit 2 ;;
esac
"$python" -c 'import sys, platform; sys.exit(0 if sys.platform=="linux" and platform.machine()=="x86_64" and sys.version_info[:2]==(3,12) else "Use CPython 3.12 on Linux x86_64 for the partner wheel build.")'
# torch-harmonics is compiled below against the torch headers, which need C++17 (GCC 8 or newer; GCC 8 is tested).
cxx=${CXX:-g++}
command -v "$cxx" >/dev/null 2>&1 || { echo "No C++ compiler ($cxx) on PATH; load a GCC 8+ module (on LUMI for example: module load PrgEnv-gnu)." >&2; exit 2; }
printf '#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 8\n#error GCC older than 8\n#endif\nint main(){return 0;}\n' | "$cxx" -std=c++17 -x c++ - -o /dev/null 2>/dev/null \
  || { echo "$cxx cannot compile C++17 ($("$cxx" -dumpversion 2>/dev/null)); load a GCC 8+ module (on LUMI for example: module load PrgEnv-gnu) or set CXX." >&2; exit 2; }
out_trimmed=${out%/}
out_parent=$(dirname "${out_trimmed:-$out}")
mkdir -p "$out_parent" "$out"
# System CPython 3.12 builds (for example Spack) may omit pip while shipping
# venv/ensurepip. Place the temporary venv under $TMPDIR if set, else beside $out on scratch.
build_base=${TMPDIR:-$out_parent}
build=$(mktemp -d "${build_base%/}/aimip-harmonics-XXXXXXXX")
mkdir -p "$build/tmp"
[ -n "${TMPDIR:-}" ] || export TMPDIR="$build/tmp"
cleanup() { "$python" -I -c 'import shutil, sys; shutil.rmtree(sys.argv[1])' "$build"; }
trap cleanup EXIT
"$python" -m venv "$build/venv"
bpy="$build/venv/bin/python"
# Resolve torch and its vendor runtime from the vendor index first. The local
# version constraint keeps pip from substituting a PyPI CUDA wheel on LUMI.
"$bpy" -I -m pip wheel --wheel-dir "$out" --index-url "https://download.pytorch.org/whl/$index" "torch==$torch"
# Build torch-harmonics with the target libtorch installed. This is a host
# C++ build of disco_helpers; the ACE SHT runs tensor operations through torch.
"$bpy" -I -m pip install -c "$constraints" --find-links "$out" "torch==$torch" numpy setuptools setuptools-scm wheel ninja
"$bpy" -I -c 'import torch; from torch.utils.cpp_extension import CppExtension, BuildExtension; print(torch.__version__)'
harmonics='https://files.pythonhosted.org/packages/9f/b5/fb47e55b935c868cce08cc5bb4912e665e5b3e438c76ba54ed3ab205cf77/torch_harmonics-0.8.0.tar.gz#sha256=b44340184416283a3636640a9050c2187515d6bd9858fa0421b048b66465f773'
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" FORCE_CUDA_EXTENSION=0 \
  "$bpy" -I -m pip wheel --no-cache-dir --no-deps --no-build-isolation -c "$constraints" \
  --wheel-dir "$build" "$harmonics"
helper=("$build"/torch_harmonics-0.8.0-*.whl)
"$bpy" -I -m pip install --no-deps "${helper[0]}"
"$bpy" -I -c 'import torch, disco_helpers' || { echo "Missing torch-harmonics host extension for $torch" >&2; exit 1; }
cp "${helper[0]}" "$out/"
"$bpy" -I -m pip wheel -c "$constraints" --wheel-dir "$out" --find-links "$out" \
  "${helper[0]}" "torch==$torch" "fme==2026.5.1" "$source_tree"
