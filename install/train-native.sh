# Sourced by install-native.sh after it writes the native launcher settings.
install_train_runtime() {
  local torch backend variant wh vpy
  if [ "$SITE" = lumi ]; then
    torch=2.9.1+rocm6.4; backend=rocm
  else
    torch=2.14.0+cu130; backend=cuda
  fi
  "$PY_BIN" -c 'import platform, sys; sys.exit(0 if sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info[:2] == (3, 12) else "The partner wheels require Linux x86_64 and CPython 3.12.")' || [ "$DRY_RUN" = 1 ] || return 1
  if [ "$DRY_RUN" = 1 ]; then
    echo "Native $SITE training: fme==2026.5.1, torch==$torch; stage wheels on a connected builder, then pip install --no-index."
    return 0
  fi
  [ ! -e "$PREFIX/venv" ] || die "use a new prefix: $PREFIX/venv already exists"
  wh=$WHEELHOUSE
  if [ -z "$wh" ]; then
    wh="$PREFIX/build/train-wheels"
    bash "$HERE/train-wheels.sh" "$SITE" "$PY_BIN" "$wh" "$REPO" || return 1
  fi
  [ -d "$wh" ] || die "missing wheelhouse: $wh"
  "$PY_BIN" -m venv "$PREFIX/venv" || return 1
  vpy="$PREFIX/venv/bin/python"
  "$vpy" -I -m pip install -c "$REPO/container/constraints.txt" --no-index --find-links "$wh" --only-binary=:all: "aimip==$VERSION" "fme==2026.5.1" "torch==$torch" || return 1
  "$vpy" -I -m pip check || return 1
  variant=$("$vpy" -I -B - "$backend" <<'PY'
import platform, sys
from importlib.metadata import version
try:
    import torch
    import disco_helpers  # host extension must load against this libtorch
    from fme.ace.train.train import main
    from fme.sht_fix import RealSHT
    hip = torch.version.hip or ""
    observed = "rocm" if hip else "cuda" if torch.version.cuda else "cpu"
    if observed != sys.argv[1] or (hip and not hip.startswith("6.4")):
        raise RuntimeError(f"expected {sys.argv[1]}, got torch {torch.__version__}, HIP={hip}")
    if version("torch-harmonics") != "0.8.0":
        raise RuntimeError("fme requires torch-harmonics 0.8.0")
except (ImportError, RuntimeError, OSError) as exc:
    sys.exit(f"Native fme trainer import failed. Check the torch backend and torch-harmonics ABI: {exc}")
print(f"{observed}-{platform.machine()}")
PY
  ) || return 1
  # Some dependencies write informational messages to stdout on import.
  variant=${variant##*$'\n'}
  [ "$variant" = "$backend-x86_64" ] || die "unexpected training backend: $variant"
  printf '{"variant":"%s","torch":"%s","fme":"2026.5.1"}\n' "$variant" "$torch" > "$PREFIX/train-runtime.json" || return 1
  "$vpy" -I -m pip freeze --all > "$PREFIX/installed-inventory-train.txt"
}
