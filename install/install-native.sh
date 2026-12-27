#!/bin/bash
# aimip-claima native installer (no container). Creates virtual environments, writes the site profile and the `aimip` command.
#   ./install/install-native.sh --prefix DIR [--site levante|jupiter|generic-slurm|local|mn5|lumi] [--torch cuda|rocm]
#       [--partition P] [--account A|none] [--gres G|none] [--gpus-per-node N|none] [--gpus N|none] [--mem M|none] [--qos Q] [--constraint C] [--hint nomultithread|none] [--run-root R] [--ro-bind DIR] [--allow-group-parents]
#       [--with-emu] [--with-camulator] [--with-sdyff] [--python python3.12] [--reconfigure] [--dry-run] [--wheelhouse DIR]
# Afterwards:  export PATH="DIR/bin:$PATH" && aimip doctor
set -u
umask 022
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
VERSION=$(tr -d '[:space:]' < "$REPO/container/VERSION")
PREFIX=""; SITE=generic-slurm; USER_SET_SITE=0; PART=""; ACC=""; GRES=""; GPUS_PER_NODE=""; GPUS_TOT=""; MEM=""; QOS=""; CONS=""; HINT=""; RUNROOT=""; ALLOW_GP=0; RO_BINDS=()
WITH_EMU=0; WITH_CAMULATOR=0; WITH_SDYFF=0; PY_REQ=""; RECONFIGURE=0; DRY_RUN=0; TORCH_BACKEND=""; WHEELHOUSE=""
die() { echo "install-native: $*" >&2; exit 2; }
need_val() { [ "$1" -ge 2 ] && [ -n "${2:-}" ] || die "option $3 requires a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) need_val $# "${2:-}" "$1"; PREFIX=$2; shift 2;;
    --site) need_val $# "${2:-}" "$1"; SITE=$2; USER_SET_SITE=1; shift 2;;
    --torch) need_val $# "${2:-}" "$1"; TORCH_BACKEND=$2; shift 2;;
    --wheelhouse) need_val $# "${2:-}" "$1"; WHEELHOUSE=$2; shift 2;;
    --partition) need_val $# "${2:-}" "$1"; PART=$2; shift 2;;
    --account) need_val $# "${2:-}" "$1"; ACC=$2; shift 2;;
    --gres) need_val $# "${2:-}" "$1"; GRES=$2; shift 2;;
    --gpus-per-node) need_val $# "${2:-}" "$1"; GPUS_PER_NODE=$2; shift 2;;
    --gpus) need_val $# "${2:-}" "$1"; GPUS_TOT=$2; shift 2;;
    --mem) need_val $# "${2:-}" "$1"; MEM=$2; shift 2;;
    --qos) need_val $# "${2:-}" "$1"; QOS=$2; shift 2;;
    --constraint) need_val $# "${2:-}" "$1"; CONS=$2; shift 2;;
    --hint) need_val $# "${2:-}" "$1"; HINT=$2; shift 2;;
    --run-root) need_val $# "${2:-}" "$1"; RUNROOT=$2; shift 2;;
    --ro-bind) need_val $# "${2:-}" "$1"; RO_BINDS+=("$2"); shift 2;;
    --ro-bind=*) [ -n "${1#--ro-bind=}" ] || die "option --ro-bind requires a value"; RO_BINDS+=("${1#--ro-bind=}"); shift;;
    --allow-group-parents) ALLOW_GP=1; shift;;
    --with-emu) WITH_EMU=1; shift;;
    --with-camulator) WITH_CAMULATOR=1; shift;;
    --with-sdyff) WITH_SDYFF=1; shift;;
    --python) need_val $# "${2:-}" "$1"; PY_REQ=$2; shift 2;;
    --reconfigure) RECONFIGURE=1; shift;;
    --dry-run) DRY_RUN=1; shift;;
    -h|--help) sed -n 2,6p "$0"; exit 0;;
    *) die "unknown option $1";;
  esac
done
if [ "$(uname -s 2>/dev/null || true)" = Darwin ]; then
  die "macOS is not supported: aimip-claima requires Linux with an NVIDIA GPU (install on a Linux GPU server or HPC cluster and work over SSH — see 'Requirements: Linux with an NVIDIA GPU' in README.md)"
fi
case "$SITE" in
  lumi|mn5)
    expected=cuda; [ "$SITE" = lumi ] && expected=rocm
    [ "${TORCH_BACKEND:-$expected}" = "$expected" ] || die "$SITE requires --torch $expected"
    [ "$WITH_EMU$WITH_CAMULATOR$WITH_SDYFF" = 000 ] || die "$SITE installs the native fme training profile"
    ;;
  *) [ -z "$TORCH_BACKEND$WHEELHOUSE" ] || die "--torch and --wheelhouse are supported by the lumi and mn5 profiles";;
esac
[ -n "$PREFIX" ] || die "--prefix is required"
case "$PREFIX" in /*) ;; *) PREFIX=$(pwd)/$PREFIX;; esac
case "$PREFIX" in *[!A-Za-z0-9._/+-]*|*..*) die "prefix must be a plain absolute path: $PREFIX (allowed characters: A-Za-z0-9._/+- without '..' or spaces)";; esac
[ -f "$HERE/presets/$SITE.json" ] || die "no preset $SITE (have: $(ls "$HERE/presets" | sed 's/\.json$//' | tr '\n' ' '))"
if [ "$RECONFIGURE" = 1 ] && [ ! -x "$PREFIX/venv/bin/python" ]; then
  die "--reconfigure requires an existing native installation in $PREFIX ($PREFIX/venv/bin/python not found); run install-native.sh without --reconfigure first"
fi

# The partner install uses a fresh venv and a real, shared run root.
if [ "$SITE" = lumi ] || [ "$SITE" = mn5 ]; then
  if [ "$RECONFIGURE" = 0 ] && { [ -e "$PREFIX/venv" ] || [ -e "$PREFIX/site.json" ]; }; then
    die "use a fresh training prefix; an installation already exists under $PREFIX"
  fi
  if [ -n "$RUNROOT" ]; then
    case "$RUNROOT" in /*) ;; *) die "--run-root must be an absolute path";; esac
    case "$RUNROOT" in *[!A-Za-z0-9._/+-]*|*..*) die "--run-root must be a plain absolute path";; esac
  fi
fi

# ---- Python >= 3.12 check
if [ -n "$PY_REQ" ]; then
  if [ -x "$PY_REQ" ]; then PY_BIN=$PY_REQ; else PY_BIN=$(command -v "$PY_REQ" 2>/dev/null || true); fi
  [ -n "$PY_BIN" ] && [ -x "$PY_BIN" ] || die "Python interpreter not found or not executable: $PY_REQ"
elif [ "$RECONFIGURE" = 1 ] && [ -x "$PREFIX/venv/bin/python" ]; then
  PY_BIN="$PREFIX/venv/bin/python"
else
  PY_BIN=$(command -v python3.12 2>/dev/null || command -v python3 2>/dev/null || true)
  [ -n "$PY_BIN" ] && [ -x "$PY_BIN" ] || die "python3.12 not found on PATH; pass --python <path-to-python3.12>"
fi
"$PY_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null \
  || die "Python >= 3.12 is required (got $("$PY_BIN" -V 2>&1 || echo unknown)); pass --python <python3.12>"
if [ "$RECONFIGURE" = 0 ]; then
  "$PY_BIN" -c 'import importlib.util, sys; raise SystemExit(0 if importlib.util.find_spec("venv") and importlib.util.find_spec("ensurepip") else 1)' 2>/dev/null \
    || die "Python venv/ensurepip modules are missing in $PY_BIN (on Debian/Ubuntu install python3.12-venv, or pass --python <python3.12>)"
fi
EXISTING_SITE_NAME=""
if [ "$RECONFIGURE" = 1 ] && [ -f "$PREFIX/site.json" ]; then
  EXISTING_SITE_NAME=$("$PY_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("name", ""))' "$PREFIX/site.json" 2>/dev/null || true)
fi
if [ "$RECONFIGURE" = 1 ] && { [ "$SITE" = lumi ] || [ "$SITE" = mn5 ]; }; then
  if [ "$EXISTING_SITE_NAME" != "$SITE" ]; then
    die "use a fresh training prefix; $PREFIX was not installed with --site $SITE"
  fi
fi

if [ "$RECONFIGURE" = 0 ] && [ "$DRY_RUN" = 0 ]; then
  if [ "$WITH_EMU" = 0 ] && [ -x "$PREFIX/venv-emu/bin/python" ]; then
    WITH_EMU=1
    echo "install-native: note: existing $PREFIX/venv-emu detected — enabling --with-emu so all environments stay at version $VERSION (pass --reconfigure to update site.json/launcher only, or rm -rf $PREFIX/venv-emu to drop it)" >&2
  fi
  if [ "$WITH_CAMULATOR" = 0 ] && [ -x "$PREFIX/venv-camulator/bin/python" ]; then
    WITH_CAMULATOR=1
    echo "install-native: note: existing $PREFIX/venv-camulator detected — enabling --with-camulator so all environments stay at version $VERSION (pass --reconfigure to update site.json/launcher only, or rm -rf $PREFIX/venv-camulator to drop it)" >&2
  fi
  if [ "$WITH_SDYFF" = 0 ] && [ -x "$PREFIX/venv-sdyff/bin/python" ]; then
    WITH_SDYFF=1
    echo "install-native: note: existing $PREFIX/venv-sdyff detected — enabling --with-sdyff so all environments stay at version $VERSION (pass --reconfigure to update site.json/launcher only, or rm -rf $PREFIX/venv-sdyff to drop it)" >&2
  fi
fi

# ---- optional emulator / torch_harmonics build tools check
if [ "$RECONFIGURE" = 0 ] && { [ "$WITH_EMU" = 1 ] || [ "$WITH_CAMULATOR" = 1 ] || [ "$WITH_SDYFF" = 1 ]; }; then
  if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1; then
    NEED_CXX_FLAGS=""
    [ "$WITH_EMU" = 1 ] && NEED_CXX_FLAGS="$NEED_CXX_FLAGS --with-emu"
    [ "$WITH_CAMULATOR" = 1 ] && NEED_CXX_FLAGS="$NEED_CXX_FLAGS --with-camulator"
    [ "$WITH_SDYFF" = 1 ] && NEED_CXX_FLAGS="$NEED_CXX_FLAGS --with-sdyff"
    die "${NEED_CXX_FLAGS# } requires a C/C++ compiler (c++, g++, or clang++) on PATH (or rerun without${NEED_CXX_FLAGS})"
  fi
fi

# ---- C/C++ compiler for packages pip builds from source (e.g. cartopy on aarch64)
# setuptools compiles C/C++ extensions with $CC/$CXX if set, but always with the CFLAGS recorded when the Python
# interpreter itself was compiled (sysconfig; for a gcc-built Python e.g. -fno-strict-overflow). A compiler that
# rejects them -- e.g. nvc/nvc++ of the NVIDIA HPC SDK, set by its environment modules -- fails those builds, so
# fall back to gcc/g++ for this install.
PY_CFLAGS=$("$PY_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("CFLAGS") or "")') \
  || die "cannot read CFLAGS from $PY_BIN sysconfig"
cc_accepts_py_cflags() {  # cc_accepts_py_cflags <compiler> <c|c++>
  # shellcheck disable=SC2086  # PY_CFLAGS is a list of flags
  echo 'int main(void){return 0;}' | "$1" $PY_CFLAGS -x "$2" -c - -o /dev/null >/dev/null 2>&1
}
for pair in "CC:c:gcc" "CXX:c++:g++"; do
  var=${pair%%:*}; rest=${pair#*:}; lang=${rest%%:*}; fallback=${rest#*:}
  cur=${!var:-}
  [ -n "$cur" ] || continue
  cc_accepts_py_cflags "$cur" "$lang" && continue
  command -v "$fallback" >/dev/null 2>&1 \
    || die "$var=$cur rejects Python's CFLAGS ($PY_CFLAGS), and $fallback is not on PATH; set $var to a GCC- or Clang-compatible compiler"
  echo "install-native: $var=$cur rejects Python's CFLAGS ($PY_CFLAGS); using $var=$fallback for this install"
  export "$var=$fallback"
done

TORCH_INDEX=${AIMIP_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
CAMULATOR_TORCH_INDEX=${AIMIP_CAMULATOR_TORCH_INDEX:-https://download.pytorch.org/whl/cu121}
SDYFF_TORCH_INDEX=${AIMIP_SDYFF_TORCH_INDEX:-https://download.pytorch.org/whl/cu121}
ARCH=$(uname -m)
if [ "$RECONFIGURE" = 0 ] && { [ "$ARCH" = aarch64 ] || [ "$ARCH" = arm64 ]; }; then
  if [ "$WITH_CAMULATOR" = 1 ] && [ -z "${AIMIP_CAMULATOR_TORCH_INDEX:-}" ]; then
    die "--with-camulator is not supported on $ARCH with the default PyTorch 2.4.1 for CUDA 12.1 index (no official build for ARM or Blackwell GPUs; see 'Known limits' in README.md). Run camulator on an x86-64 A100 or H100 node, rerun without --with-camulator to install the other models (PyTorch for CUDA 13), or set AIMIP_CAMULATOR_TORCH_INDEX=<wheel-index> if you maintain custom $ARCH torch==2.4.1 wheels."
  fi
  if [ "$WITH_SDYFF" = 1 ] && [ -z "${AIMIP_SDYFF_TORCH_INDEX:-}" ]; then
    die "--with-sdyff is not supported on $ARCH with the default PyTorch 2.4.1 for CUDA 12.1 index (no official build for ARM or Blackwell GPUs; see 'Known limits' in README.md). Run spherical-dyffusion on an x86-64 A100 or H100 node, rerun without --with-sdyff to install the other models (PyTorch for CUDA 13), or set AIMIP_SDYFF_TORCH_INDEX=<wheel-index> if you maintain custom $ARCH torch==2.4.1 wheels."
  fi
fi
echo "install-native: version $VERSION, python $PY_BIN, site $SITE, with-emu $WITH_EMU, with-camulator $WITH_CAMULATOR, with-sdyff $WITH_SDYFF, prefix $PREFIX"

mkdir -p "$PREFIX"/{bin,data,build} || die "cannot create $PREFIX"

# ---- site profile (written and checked BEFORE environment creation so missing options fail immediately)
SITE_BASE="$HERE/presets/$SITE.json"
PRESERVE_AGP=0
if [ "$RECONFIGURE" = 1 ] && [ -f "$PREFIX/site.json" ] && { [ "$USER_SET_SITE" = 0 ] || [ "$EXISTING_SITE_NAME" = "$SITE" ]; }; then
  SITE_BASE="$PREFIX/site.json"
  PRESERVE_AGP=1
fi
"$PY_BIN" - "$SITE_BASE" "$PREFIX/site.json" "$PART" "$ACC" "$GRES" "$GPUS_PER_NODE" "$GPUS_TOT" "$MEM" "$QOS" "$CONS" "$HINT" "$RUNROOT" "$ALLOW_GP" "$PRESERVE_AGP" ${RO_BINDS[@]+"${RO_BINDS[@]}"} <<'PY' || die "site.json failed"
import json, re, sys
p = json.load(open(sys.argv[1])); part, acc, gres, gpn, gtot, mem, qos, cons, hint, rr, agp, preserve_agp = sys.argv[3:15]; ro_binds = sys.argv[15:]
tok_re = re.compile(r"^[A-Za-z0-9_.+:-]+$"); mem_re = re.compile(r"^(?:0|[1-9]\d{0,7}[KMGTP]?)$"); safe_re = re.compile(r"^/[A-Za-z0-9._/+-]+$")
sb = p.setdefault("sbatch", {})
if part: sb["partition"] = part
if acc.lower() == "none": sb["account"] = ""
elif acc: sb["account"] = acc
if gres.lower() == "none": sb["gres"] = ""
elif gres:
    sb["gres"] = gres
    if not gpn: sb.pop("gpus_per_node", None)
    if not gtot: sb.pop("gpus", None)
if gpn.lower() == "none": sb.pop("gpus_per_node", None)
elif gpn:
    if not tok_re.match(gpn): sys.exit(f"invalid --gpus-per-node {gpn!r}")
    sb["gpus_per_node"] = gpn
    if not gres: sb["gres"] = ""
    if not gtot: sb.pop("gpus", None)
if gtot.lower() == "none": sb.pop("gpus", None)
elif gtot:
    if not tok_re.match(gtot): sys.exit(f"invalid --gpus {gtot!r}")
    sb["gpus"] = gtot
    if not gres: sb["gres"] = ""
    if not gpn: sb.pop("gpus_per_node", None)
if mem.lower() == "none": sb["mem"] = ""
elif mem:
    if not mem_re.match(mem): sys.exit(f"invalid --mem {mem!r}: expected e.g. 64G, 65536M, 0, or none")
    sb["mem"] = mem
if qos.lower() == "none": sb.pop("qos", None)
elif qos:
    if not tok_re.match(qos): sys.exit(f"invalid --qos {qos!r}")
    sb["qos"] = qos
if cons.lower() == "none": sb.pop("constraint", None)
elif cons:
    if not tok_re.match(cons): sys.exit(f"invalid --constraint {cons!r}")
    sb["constraint"] = cons
if hint.lower() == "none": sb["hint"] = ""
elif hint == "nomultithread": sb.pop("hint", None)
elif hint: sys.exit(f"invalid --hint {hint!r}: expected nomultithread or none")
if rr: p["run_root"] = rr
p["runtime"] = "native"
if agp == "1": p["allow_group_parents"] = True
elif preserve_agp != "1": p.pop("allow_group_parents", None)
if ro_binds:
    cur_ro = list(p.get("extra_ro_binds") or [])
    for raw_rb in ro_binds:
        rb = raw_rb.rstrip("/")
        if not rb or rb == "/" or ".." in rb or not safe_re.match(rb):
            sys.exit(f"invalid --ro-bind {raw_rb!r}: expected plain absolute path (A-Za-z0-9._/+-)")
        if rb not in cur_ro:
            cur_ro.append(rb)
    p["extra_ro_binds"] = cur_ro
bad = [k for k, v in p.get("sbatch", {}).items() if v == "CHANGE_ME"]
if bad: sys.exit(f"site preset needs --{' --'.join(bad)}")
json.dump(p, open(sys.argv[2], "w"), indent=2)
PY
SCHED=$("$PY_BIN" -c "import json;print(json.load(open('$PREFIX/site.json'))['scheduler'])") || die "cannot read scheduler from $PREFIX/site.json"
RROOT=$("$PY_BIN" -c "import json;print(json.load(open('$PREFIX/site.json'))['run_root'])") || die "cannot read run_root from $PREFIX/site.json"
EXTRA=$("$PY_BIN" -c "import json;print(' '.join(json.load(open('$PREFIX/site.json')).get('extra_ro_binds',[])))") || die "cannot read extra_ro_binds from $PREFIX/site.json"
if [ "$SCHED" = slurm ] && [ -z "$RUNROOT" ] && case "$RROOT" in '${HOME}'*|"$HOME"*) true;; *) false;; esac; then
  echo "install-native: WARNING: --run-root not given; runs will write to $RROOT (pass --run-root <scratch-dir> on HPC clusters with small \$HOME quotas)" >&2
fi

ensure_world_readable() {
  find "$@" \
    \( -type d ! -perm -a+rx -exec chmod a+rx {} + \) -o \
    \( -type f -perm -u+x ! -perm -a+rx -exec chmod a+rx {} + \) -o \
    \( -type f ! -perm -a+r -exec chmod a+r {} + \) \
    || die "failed to set read/traverse permissions on $*"
}

write_launcher_and_version() {
  if [ "$RECONFIGURE" != 1 ] || [ ! -f "$PREFIX/VERSION" ] || ! cmp -s "$REPO/container/VERSION" "$PREFIX/VERSION"; then
    cp "$REPO/container/VERSION" "$PREFIX/VERSION" || die "cannot write $PREFIX/VERSION"
  fi
  cat > "$PREFIX/bin/aimip.new" <<'LAUNCHER' || die "cannot stage $PREFIX/bin/aimip.new"
#!/bin/bash
# AIMIP native launcher — generated by install/install-native.sh (do not edit by hand; re-run install-native.sh).
set -u
export LC_ALL=C
umask g-w,o-w
PREFIX=@PREFIX@
SCHEDULER=@SCHEDULER@
RUN_ROOT_TEMPLATE='@RUN_ROOT@'
EXTRA_RO="@EXTRA_RO@"
DATA=$PREFIX/data
U=$(id -un); U1=${U:0:1}
RUN_ROOT=${RUN_ROOT_TEMPLATE//'${USER}'/$U}; RUN_ROOT=${RUN_ROOT//'${U1}'/$U1}; RUN_ROOT=${RUN_ROOT//'${HOME}'/$HOME}

die() { echo "aimip: $*" >&2; exit 2; }
safe_path() {
  case "$1" in /*) ;; *) die "path must be absolute: $1";; esac
  case "$1" in
    *@*) die "refusing path: $1 (allowed characters: A-Za-z0-9._/+- without '..' or spaces; pass --run-root <scratch-path> if \$HOME contains '@')";;
    *..*|*[!A-Za-z0-9._/+-]*) die "refusing path: $1 (allowed characters: A-Za-z0-9._/+- without '..' or spaces)";;
  esac
}

mkdir -p "$RUN_ROOT" 2>/dev/null || true
DATA_MODE=ro
case "${1:-}" in
  setup|fetch) mkdir -p "$DATA" 2>/dev/null; [ -w "$DATA" ] || die "$DATA is not writable by you: ask the install owner to run this"; DATA_MODE=rw;;
  run|ic|chat|mcp|ui|approve) mkdir -p "$DATA" 2>/dev/null || true; [ -w "$DATA" ] && DATA_MODE=rw;;
esac

if [ "${1:-}" = "chat" ] || [ "${1:-}" = "ui" ]; then
  if [ -n "${AIMIP_GEMINI_KEY_FILE:-}" ]; then safe_path "$AIMIP_GEMINI_KEY_FILE"
    [ -f "$AIMIP_GEMINI_KEY_FILE" ] && [ ! -L "$AIMIP_GEMINI_KEY_FILE" ] && [ -O "$AIMIP_GEMINI_KEY_FILE" ] \
      || die "AIMIP_GEMINI_KEY_FILE must be an existing regular file owned by you: $AIMIP_GEMINI_KEY_FILE"
  fi
  for f in AIMIP_GEMINI_VERTEX_TOKEN_FILE GOOGLE_APPLICATION_CREDENTIALS; do
    [ -n "${!f:-}" ] || continue; safe_path "${!f}"
    [ -f "${!f}" ] && [ ! -L "${!f}" ] && [ -O "${!f}" ] || die "$f must be an existing regular file owned by you: ${!f}"
  done
else
  unset GEMINI_API_KEY GOOGLE_API_KEY AIMIP_GEMINI_KEY_FILE AIMIP_GEMINI_VERTEX_TOKEN_FILE AIMIP_GEMINI_VERTEX_PROJECT AIMIP_GEMINI_VERTEX_LOCATION GOOGLE_APPLICATION_CREDENTIALS GOOGLE_CLOUD_PROJECT GCLOUD_PROJECT CLOUDSDK_AUTH_ACCESS_TOKEN OPENAI_API_KEY ANTHROPIC_API_KEY
fi

export AIMIP_HOME="$PREFIX"
export AIMIP_PLAYGROUND="$PREFIX"
export AIMIP_DATA="$DATA"
export AIMIP_SITE_CONFIG="$PREFIX/site.json"
export AIMIP_DEFAULT_OUT_ROOT="$RUN_ROOT"
export AIMIP_STATE="${AIMIP_STATE:-$RUN_ROOT/.aimip-state}"
export AIMIP_USER="$U"
export AIMIP_SCHEDULER="$SCHEDULER"
export AIMIP_EXTRA_RO_BINDS="$EXTRA_RO"
export AIMIP_DATA_MODE="$DATA_MODE"
export AIMIP_CHAT_LOG_DIR="${AIMIP_CHAT_LOG_DIR:-$RUN_ROOT/chat-logs}"
export AIMIP_IMAGE_SHA="native"
if [ -z "${AIMIP_FME_2026_10_OVERLAY:-}" ] && [ -d "$PREFIX/overlay-fme-2026.10.0" ]; then
  export AIMIP_FME_2026_10_OVERLAY="$PREFIX/overlay-fme-2026.10.0"
fi
if [ -z "${AIMIP_FME_2026_12_OVERLAY:-}" ] && [ -d "$PREFIX/overlay-fme-2026.12.0" ]; then
  export AIMIP_FME_2026_12_OVERLAY="$PREFIX/overlay-fme-2026.12.0"
fi
if [ -z "${AIMIP_EMU_PYTHON:-}" ] && [ -x "$PREFIX/venv-emu/bin/python" ]; then
  export AIMIP_EMU_PYTHON="$PREFIX/venv-emu/bin/python"
fi
if [ -z "${AIMIP_CAMULATOR_PYTHON:-}" ] && [ -x "$PREFIX/venv-camulator/bin/python" ]; then
  export AIMIP_CAMULATOR_PYTHON="$PREFIX/venv-camulator/bin/python"
fi
if [ -z "${AIMIP_SDYFF_PYTHON:-}" ] && [ -x "$PREFIX/venv-sdyff/bin/python" ]; then
  export AIMIP_SDYFF_PYTHON="$PREFIX/venv-sdyff/bin/python"
fi
export HF_HOME="${HF_HOME:-$DATA/.hf}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export PYTHONNOUSERSITE=1
exec "$PREFIX/venv/bin/python" -I -B -m aimip "$@"   # -I: the current directory and PYTHONPATH cannot shadow the installed package
LAUNCHER
  sed -e "s#@PREFIX@#$PREFIX#" -e "s#@SCHEDULER@#$SCHED#" -e "s#@RUN_ROOT@#$RROOT#" -e "s#@EXTRA_RO@#$EXTRA#" \
      "$PREFIX/bin/aimip.new" > "$PREFIX/bin/aimip.tmp" \
    && rm -f "$PREFIX/bin/aimip.new" \
    && chmod 755 "$PREFIX/bin/aimip.tmp" \
    || die "cannot write $PREFIX/bin/aimip"
  if [ "$RECONFIGURE" = 1 ] && [ -x "$PREFIX/bin/aimip" ] && cmp -s "$PREFIX/bin/aimip.tmp" "$PREFIX/bin/aimip"; then
    rm -f "$PREFIX/bin/aimip.tmp"
  else
    mv "$PREFIX/bin/aimip.tmp" "$PREFIX/bin/aimip" || die "cannot write $PREFIX/bin/aimip"
  fi
  ensure_world_readable "$PREFIX/bin" "$PREFIX/site.json" "$PREFIX/VERSION"
}

if [ "$RECONFIGURE" = 1 ]; then
  write_launcher_and_version
  "$PREFIX/bin/aimip" --version || die "launcher check failed"
  echo "install-native (reconfigure): updated $PREFIX/site.json, $PREFIX/VERSION, and $PREFIX/bin/aimip"
  exit 0
fi

if [ "$SITE" = lumi ] || [ "$SITE" = mn5 ]; then
  . "$HERE/train-native.sh" || die "cannot load the native training recipe"
  install_train_runtime || die "training profile installation failed"
  kit="$PREFIX/share/train-kit"
  mkdir -p "$kit/install/presets" "$kit/container" \
    && cp "$HERE"/{install-native,train-native,train-wheels,train-partner}.sh "$kit/install/" \
    && cp "$HERE"/presets/{mn5,lumi}.json "$kit/install/presets/" \
    && cp "$REPO"/container/{VERSION,constraints.txt} "$kit/container/" \
    && cp "$REPO"/{pyproject.toml,LICENSE,THIRD_PARTY.md,THIRD_PARTY-PACKAGES.md} "$kit/" \
    || die "cannot install the training kit templates"
  write_launcher_and_version
  exit 0
fi

if [ "$DRY_RUN" = 1 ]; then
  write_launcher_and_version
  cat <<EOF
install-native (dry-run): wrote $PREFIX/site.json, $PREFIX/VERSION, and $PREFIX/bin/aimip
Commands that a full install runs:
  "$PY_BIN" -m venv "$PREFIX/venv"
  "$PREFIX/venv/bin/pip" install pip==25.2
  "$PREFIX/venv/bin/pip" install --index-url "$TORCH_INDEX" "torch==2.14.0"
  "$PREFIX/venv/bin/pip" install -c "$REPO/container/constraints.txt" "fme==2026.5.1" netCDF4 h5netcdf pyyaml pytest huggingface_hub scipy pandas
  "$PREFIX/venv/bin/pip" install -c "$REPO/container/constraints.txt" -r "$REPO/container/requirements-agent.txt"
  "$PREFIX/venv/bin/pip" install --no-deps "$REPO"
  "$PREFIX/venv/bin/pip" install --no-deps --target "$PREFIX/overlay-fme-2026.10.0" "fme==2026.10.0" "torch_harmonics==0.8.0" "zarrs==0.2.3"
  "$PREFIX/venv/bin/pip" install --no-deps --target "$PREFIX/overlay-fme-2026.12.0" "fme==2026.12.0" "torch_harmonics==0.8.0" "zarrs==0.2.3"
EOF
  if [ "$WITH_EMU" = 1 ]; then
    cat <<EOF
  "$PY_BIN" -m venv "$PREFIX/venv-emu"
  "$PREFIX/venv-emu/bin/pip" install --index-url "$TORCH_INDEX" "torch==2.14.0" "torchvision==0.29.0"
  "$PREFIX/venv-emu/bin/pip" install -c "$REPO/container/constraints-emu.txt" earth2studio@8fa7acb nvidia-physicsnemo@1dacf8d ...
  "$PREFIX/venv-emu/bin/pip" install --no-build-isolation earth2grid@11dcf1b (with CUDA HEALPix padding kernel via nvcc 13.0)
  "$PREFIX/venv-emu/bin/pip" install --no-deps "$REPO"
  "$PREFIX/venv-emu/bin/python" -I "$REPO/src/aimip/geoarches_src.py" install "$PREFIX/geoarches"   (geoarches@4d0c77a1, ArchesWeather)
EOF
  fi
  if [ "$WITH_CAMULATOR" = 1 ]; then
    cat <<EOF
  "$PY_BIN" -m venv "$PREFIX/venv-camulator"
  "$PREFIX/venv-camulator/bin/pip" install -c "$REPO/container/constraints-camulator.txt" numpy==1.26.4 ...
  "$PREFIX/venv-camulator/bin/pip" install --index-url "$CAMULATOR_TORCH_INDEX" -c "$REPO/container/constraints-camulator.txt" "torch==2.4.1" "torchvision==0.19.1"
  "$PREFIX/venv-camulator/bin/pip" install -c "$REPO/container/constraints-camulator.txt" --no-build-isolation --no-deps "torch_harmonics==0.7.2"
  "$PREFIX/venv-camulator/bin/pip" install --no-build-isolation --no-deps "$REPO"
  "$PREFIX/venv-camulator/bin/python" -I -B -c 'import sys; from aimip.camulator import install_camulator_source_tree; install_camulator_source_tree(sys.argv[1])' "$PREFIX/venv-camulator"
EOF
  fi
  if [ "$WITH_SDYFF" = 1 ]; then
    cat <<EOF
  "$PY_BIN" -m venv "$PREFIX/venv-sdyff"
  "$PREFIX/venv-sdyff/bin/pip" install -c "$REPO/container/constraints-sdyff.txt" numpy==1.26.4 "pytorch-lightning==2.4.0" "hydra-core==1.3.2" "omegaconf==2.3.0" ...
  "$PREFIX/venv-sdyff/bin/pip" install --index-url "$SDYFF_TORCH_INDEX" -c "$REPO/container/constraints-sdyff.txt" "torch==2.4.1" "torchvision==0.19.1"
  "$PREFIX/venv-sdyff/bin/pip" install -c "$REPO/container/constraints-sdyff.txt" --no-build-isolation --no-deps "torch_harmonics==0.7.2"
  "$PREFIX/venv-sdyff/bin/pip" install --no-build-isolation --no-deps "nvidia-modulus @ https://github.com/ai2cm/modulus/archive/94f62e1ce2083640829ec12d80b00619c40a47f8.tar.gz#sha256=8785a70f2609746beaa5a3ff166b1a99393a9a969afef44c77fe1270ac5af246" "$REPO"
  "$PREFIX/venv-sdyff/bin/python" -I -B -c 'import sys; from aimip.sdyff import install_sdyff_apex_shim; install_sdyff_apex_shim(sys.argv[1])' "$PREFIX/venv-sdyff"
EOF
  fi
  exit 0
fi

# Remove any pre-existing launcher/VERSION so a failed install never leaves an active launcher behind.
rm -f "$PREFIX/bin/aimip" "$PREFIX/bin/aimip.new" "$PREFIX/bin/aimip.tmp" "$PREFIX/VERSION"

# ---- build main venv and the fme 2026.10.0 and 2026.12.0 overlays
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1
LOG=$PREFIX/build/install-native-$VERSION.log
echo "install-native: creating $PREFIX/venv, $PREFIX/overlay-fme-2026.10.0 and $PREFIX/overlay-fme-2026.12.0 (log $LOG)"
{
  rm -rf "$PREFIX/venv" \
  && "$PY_BIN" -m venv "$PREFIX/venv" \
  && "$PREFIX/venv/bin/pip" install pip==25.2 \
  && "$PREFIX/venv/bin/pip" install --index-url "$TORCH_INDEX" "torch==2.14.0" \
  && "$PREFIX/venv/bin/pip" install -c "$REPO/container/constraints.txt" "fme==2026.5.1" netCDF4 h5netcdf pyyaml pytest huggingface_hub scipy pandas \
  && "$PREFIX/venv/bin/pip" install -c "$REPO/container/constraints.txt" -r "$REPO/container/requirements-agent.txt" \
  && "$PREFIX/venv/bin/pip" install --no-deps "$REPO" \
  && rm -rf "$PREFIX/overlay-fme-2026.10.0" "$PREFIX/overlay-fme-2026.12.0" \
  && "$PREFIX/venv/bin/pip" install --no-deps --target "$PREFIX/overlay-fme-2026.10.0" "fme==2026.10.0" "torch_harmonics==0.8.0" "zarrs==0.2.3" \
  && "$PREFIX/venv/bin/pip" install --no-deps --target "$PREFIX/overlay-fme-2026.12.0" "fme==2026.12.0" "torch_harmonics==0.8.0" "zarrs==0.2.3" \
  && "$PREFIX/venv/bin/pip" freeze --all > "$PREFIX/installed-inventory.txt"
} > "$LOG" 2>&1 || { tail -30 "$LOG" >&2; die "venv build failed (see $LOG)"; }

# ---- optional emulator venv (DLESyM + ArchesClimate-SSP + ArchesWeather Python deps; same recipe as container/Dockerfile)
# geoarches (ArchesWeather) is unpacked into $PREFIX/geoarches from its pinned archive (src/aimip/geoarches_src.py).
if [ "$WITH_EMU" = 1 ]; then
  EMU_LOG=$PREFIX/build/install-native-emu-$VERSION.log
  echo "install-native: creating $PREFIX/venv-emu with CUDA earth2grid kernel (log $EMU_LOG)"
  {
    rm -rf "$PREFIX/venv-emu" \
    && "$PY_BIN" -m venv "$PREFIX/venv-emu" \
    && "$PREFIX/venv-emu/bin/pip" install pip==25.2 \
    && "$PREFIX/venv-emu/bin/pip" install --index-url "$TORCH_INDEX" "torch==2.14.0" "torchvision==0.29.0" \
    && "$PREFIX/venv-emu/bin/pip" install -c "$REPO/container/constraints-emu.txt" \
      "earth2studio @ https://github.com/NVIDIA/earth2studio/archive/8fa7acb28b082e83a0718e8d2ed137fd375a11fe.tar.gz#sha256=db814396dff3fe021d9af70bf10a6f80577694416eeb8b70b8b504685df4ff20" \
      "nvidia-physicsnemo @ https://github.com/NVIDIA/physicsnemo/archive/1dacf8d691bb0ab987e8832debacab2dbe0043bb.tar.gz#sha256=ee6a06672258bbb7f20a4554725a5f22b9c504d67f57b4f49561d9cc577f09ae" \
      omegaconf hydra-core lightning tensordict timm diffusers lovely-tensors lovely-numpy matplotlib torchmetrics einops cftime netCDF4 pyyaml torch_harmonics \
      axial-attention fasteners cartopy \
    && rm -rf "$PREFIX/build/cuda-build" \
    && "$PREFIX/venv-emu/bin/pip" install --target "$PREFIX/build/cuda-build" \
      "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.88" "nvidia-cuda-cccl==13.0.85" "nvidia-cuda-runtime==13.0.96" "nvidia-nvvm==13.0.88" \
    && ln -sfn lib "$PREFIX/build/cuda-build/nvidia/cu13/lib64" \
    && ln -sfn libcudart.so.13 "$PREFIX/build/cuda-build/nvidia/cu13/lib/libcudart.so" \
    && EMU_SITE=$("$PREFIX/venv-emu/bin/python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))') \
    && [ -n "$EMU_SITE" ] \
    && CUDA_HOME="$PREFIX/build/cuda-build/nvidia/cu13" \
      PATH="$PREFIX/build/cuda-build/nvidia/cu13/bin:$PATH" \
      CPATH="$EMU_SITE/nvidia/cu13/include" \
      TORCH_CUDA_ARCH_LIST="${AIMIP_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0;10.0;12.0+PTX}" \
      MAX_JOBS=4 \
      "$PREFIX/venv-emu/bin/pip" install --no-build-isolation \
      "earth2grid @ https://github.com/NVlabs/earth2grid/archive/11dcf1b0787a7eb6a8497a3a5a5e1fdcc31232d3.tar.gz#sha256=6ae3c5b020e1c9623a77debca1ef10f6a5127cffd8a084db8c965381f8928581" \
    && rm -rf "$PREFIX/build/cuda-build" \
    && "$PREFIX/venv-emu/bin/pip" install --no-deps \
      "cbottle @ https://github.com/NVlabs/cBottle/archive/f0f519987589cc0b368ab892a1adfb2fb30a5587.tar.gz#sha256=904e2e2e563b0c035f961e235d4081c4800fc4b1ab2767a507016ae2f2144fc1" \
      "$REPO" \
    && { "$PREFIX/venv-emu/bin/python" -I "$REPO/src/aimip/geoarches_src.py" verify "$PREFIX/geoarches" \
         || { rm -rf "$PREFIX/geoarches" \
              && "$PREFIX/venv-emu/bin/python" -I "$REPO/src/aimip/geoarches_src.py" install "$PREFIX/geoarches"; }; } \
    && "$PREFIX/venv-emu/bin/python" -I -c 'import json, platform, sys; print(json.dumps({"variant": f"cuda-{platform.machine()}", "cuda_arch_list": sys.argv[2]}), file=open(sys.argv[1], "w", encoding="utf-8"))' \
      "$PREFIX/variant.json" "${AIMIP_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0;10.0;12.0+PTX}" \
    && "$PREFIX/venv-emu/bin/pip" freeze --all > "$PREFIX/installed-inventory-emu.txt"
  } > "$EMU_LOG" 2>&1 || { rm -rf "$PREFIX/build/cuda-build"; tail -30 "$EMU_LOG" >&2; die "venv-emu build failed (see $EMU_LOG); fix the error above or rerun without --with-emu to install the other models"; }
fi

ensure_world_readable "$PREFIX/venv" "$PREFIX/overlay-fme-2026.10.0" "$PREFIX/overlay-fme-2026.12.0"
[ "$WITH_EMU" = 1 ] && ensure_world_readable "$PREFIX/venv-emu" "$PREFIX/geoarches" "$PREFIX/variant.json"

# ---- optional isolated CAMulator venv (torch 2.4.1 + torch_harmonics 0.7.2 + numpy 1.26.4; exact == version pins in
#      constraints-camulator.txt without --require-hashes, configurable AIMIP_CAMULATOR_TORCH_INDEX, matching venv/venv-emu)
if [ "$WITH_CAMULATOR" = 1 ]; then
  CAM_LOG=$PREFIX/build/install-native-camulator-$VERSION.log
  echo "install-native: creating $PREFIX/venv-camulator (torch 2.4.1, torch_harmonics 0.7.2, numpy 1.26.4; log $CAM_LOG)"
  {
    rm -rf "$PREFIX/venv-camulator" \
    && "$PY_BIN" -m venv "$PREFIX/venv-camulator" \
    && "$PREFIX/venv-camulator/bin/pip" install pip==25.2 \
    && "$PREFIX/venv-camulator/bin/pip" install -c "$REPO/container/constraints-camulator.txt" \
      setuptools setuptools-scm wheel ninja packaging "numpy==1.26.4" \
      fsspec filelock typing_extensions sympy networkx Jinja2 MarkupSafe mpmath pillow \
    && "$PREFIX/venv-camulator/bin/pip" install --index-url "$CAMULATOR_TORCH_INDEX" -c "$REPO/container/constraints-camulator.txt" \
      "torch==2.4.1" "torchvision==0.19.1" \
    && "$PREFIX/venv-camulator/bin/pip" install -c "$REPO/container/constraints-camulator.txt" \
      xarray netCDF4 h5netcdf h5py cftime scipy pandas pyyaml einops timm tqdm zarr numcodecs \
      scikit-learn numba bridgescaler dask distributed matplotlib gcsfs huggingface_hub safetensors \
      segmentation-models-pytorch torch-geometric torchmetrics \
    && PATH="$PREFIX/venv-camulator/bin:$PATH" "$PREFIX/venv-camulator/bin/pip" install \
      -c "$REPO/container/constraints-camulator.txt" --no-build-isolation --no-deps "torch_harmonics==0.7.2" \
    && "$PREFIX/venv-camulator/bin/pip" install --no-build-isolation --no-deps "$REPO" \
    && "$PREFIX/venv-camulator/bin/python" -I -B -c \
      'import sys; from aimip.camulator import install_camulator_source_tree; install_camulator_source_tree(sys.argv[1])' \
      "$PREFIX/venv-camulator" \
    && "$PREFIX/venv-camulator/bin/pip" freeze --all > "$PREFIX/installed-inventory-camulator.txt"
  } > "$CAM_LOG" 2>&1 || { tail -30 "$CAM_LOG" >&2; die "venv-camulator build failed (see $CAM_LOG); fix the error above or rerun without --with-camulator to install the other models"; }
  ensure_world_readable "$PREFIX/venv-camulator"
fi

# ---- optional isolated Spherical DYffusion venv (torch 2.4.1 + torch_harmonics 0.7.2 + ai2cm/modulus@94f62e1c#sha256=...;
#      exact == version pins in constraints-sdyff.txt without --require-hashes, configurable AIMIP_SDYFF_TORCH_INDEX)
if [ "$WITH_SDYFF" = 1 ]; then
  SDYFF_LOG=$PREFIX/build/install-native-sdyff-$VERSION.log
  echo "install-native: creating $PREFIX/venv-sdyff (torch 2.4.1, torch_harmonics 0.7.2, ai2cm/modulus@94f62e1c; log $SDYFF_LOG)"
  {
    rm -rf "$PREFIX/venv-sdyff" \
    && "$PY_BIN" -m venv "$PREFIX/venv-sdyff" \
    && "$PREFIX/venv-sdyff/bin/pip" install pip==25.2 \
    && "$PREFIX/venv-sdyff/bin/pip" install -c "$REPO/container/constraints-sdyff.txt" \
      setuptools setuptools-scm wheel ninja packaging "numpy==1.26.4" \
      fsspec filelock typing_extensions sympy networkx Jinja2 MarkupSafe mpmath pillow \
    && "$PREFIX/venv-sdyff/bin/pip" install --index-url "$SDYFF_TORCH_INDEX" -c "$REPO/container/constraints-sdyff.txt" \
      "torch==2.4.1" "torchvision==0.19.1" \
    && "$PREFIX/venv-sdyff/bin/pip" install -c "$REPO/container/constraints-sdyff.txt" \
      "pytorch-lightning==2.4.0" "hydra-core==1.3.2" "omegaconf==2.3.0" \
      dacite tensordict tensorly tensorly-torch toolz torchmetrics einops \
      xarray netCDF4 h5netcdf h5py cftime scipy pandas pyyaml "ruamel.yaml" dask zarr numcodecs \
      tqdm matplotlib wandb huggingface_hub rich timm boto3 requests regex \
    && PATH="$PREFIX/venv-sdyff/bin:$PATH" "$PREFIX/venv-sdyff/bin/pip" install \
      -c "$REPO/container/constraints-sdyff.txt" --no-build-isolation --no-deps "torch_harmonics==0.7.2" \
    && "$PREFIX/venv-sdyff/bin/pip" install --no-build-isolation --no-deps \
      "nvidia-modulus @ https://github.com/ai2cm/modulus/archive/94f62e1ce2083640829ec12d80b00619c40a47f8.tar.gz#sha256=8785a70f2609746beaa5a3ff166b1a99393a9a969afef44c77fe1270ac5af246" \
      "$REPO" \
    && "$PREFIX/venv-sdyff/bin/python" -I -B -c \
      'import sys; from aimip.sdyff import install_sdyff_apex_shim; install_sdyff_apex_shim(sys.argv[1])' \
      "$PREFIX/venv-sdyff" \
    && "$PREFIX/venv-sdyff/bin/pip" freeze --all > "$PREFIX/installed-inventory-sdyff.txt"
  } > "$SDYFF_LOG" 2>&1 || { tail -30 "$SDYFF_LOG" >&2; die "venv-sdyff build failed (see $SDYFF_LOG); fix the error above or rerun without --with-sdyff to install the other models"; }
  ensure_world_readable "$PREFIX/venv-sdyff"
fi

# ---- version/import assertions and self-test in the new environment (launcher written ONLY after all pass)
echo "install-native: verifying installed versions and running test suite"
"$PREFIX/venv/bin/python" -I -c '
import os, sys, torch, fme, aimip
from fme.core import set_seed
import fme.ace.inference
want_v, venv_dir = sys.argv[1], os.path.realpath(sys.argv[2])
aimip_file = os.path.realpath(aimip.__file__)
assert aimip_file.startswith(venv_dir + os.sep), f"aimip imported from {aimip_file}, expected {venv_dir}"
assert aimip.__version__ == want_v, f"aimip {aimip.__version__} != {want_v}"
assert fme.__version__ == "2026.5.1", f"fme {fme.__version__} != 2026.5.1"
assert torch.__version__.split("+")[0] == "2.14.0", f"torch {torch.__version__} != 2.14.0"
print("AIMIP_NATIVE_OK", torch.__version__, fme.__version__, aimip.__version__)
' "$VERSION" "$PREFIX/venv" || die "import/version check failed"

for OVERLAY_VERSION in 2026.10.0 2026.12.0; do
  "$PREFIX/venv/bin/python" -I -c '
import os, sys
ov, want = os.path.realpath(sys.argv[1]), sys.argv[2]
sys.path.insert(0, ov)
import fme, fme.coupled.inference
assert os.path.realpath(fme.__file__).startswith(ov + os.sep), f"overlay fme imported from {fme.__file__}, expected {ov}"
assert fme.__version__ == want, f"overlay fme {fme.__version__} != {want}"
print("AIMIP_OVERLAY_OK", fme.__version__)
' "$PREFIX/overlay-fme-$OVERLAY_VERSION" "$OVERLAY_VERSION" || die "overlay check failed ($OVERLAY_VERSION)"
done

if [ "$WITH_EMU" = 1 ]; then
  "$PREFIX/venv-emu/bin/python" -I -c '
import os, sys, torch, earth2studio, physicsnemo, earth2grid, healpixpad_cuda, cbottle, aimip, aimip.emu_job
from earth2studio.models.px import DLESyMLatLon
from earth2studio.models.px.dlesym_v0_isccp_era5 import DLESyMv0_ISCCP_ERA5LatLon
from earth2studio.data import ARCO_ERA5, CBottle3D
want_v, venv_dir = sys.argv[1], os.path.realpath(sys.argv[2])
assert os.path.realpath(aimip.__file__).startswith(venv_dir + os.sep), f"venv-emu aimip imported from {aimip.__file__}"
assert aimip.__version__ == want_v, f"venv-emu aimip {aimip.__version__} != {want_v}"
assert torch.__version__.split("+")[0] == "2.14.0", f"venv-emu torch {torch.__version__} != 2.14.0"
print("AIMIP_EMU_OK", torch.__version__, earth2studio.__version__, physicsnemo.__version__)
import axial_attention, fasteners
from aimip.geoarches_src import code_dir, verify
verify(code_dir())
sys.path.insert(0, code_dir())
sys.dont_write_bytecode = True   # keep the geoarches tree identical to its pinned digest
import geoarches.lightning_modules.forecast, geoarches.lightning_modules.diffusion, geoarches.dataloaders.era5
verify(code_dir())
print("AIMIP_GEOARCHES_OK", code_dir())
' "$VERSION" "$PREFIX/venv-emu" || die "venv-emu import/version check failed (rerun without --with-emu to install the other models)"
fi

if [ "$WITH_CAMULATOR" = 1 ]; then
  "$PREFIX/venv-camulator/bin/python" -I -B -c '
import os, sys, numpy, torch, torch_harmonics, credit, aimip, aimip.emu_job
from credit.parser import credit_main_parser
from credit.models import load_model, load_model_name, model_types
from credit.models.crossformer import CrossFormer
from credit.models.camulator import Camulator
from credit.models.wxformer.crossformer import CrossFormer as WXFormer
from credit.models.checkpoint import load_model_state
from credit.postblock import (
    PostBlock,
    TracerFixer,
    GlobalMassFixer,
    GlobalWaterFixer,
    GlobalEnergyFixer,
    GlobalEnergyFixerUpDown,
)
from credit.transforms import load_transforms, Normalize_ERA5_and_Forcing
from credit.transforms.deprecated._transforms import ToTensor
from credit.preblock.scaler import Scaler
from credit.distributed import distributed_model_wrapper
from credit.output import load_metadata, make_xarray, save_netcdf_increment

want_v, venv_dir = sys.argv[1], os.path.realpath(sys.argv[2])
src_root = os.path.realpath(os.path.join(venv_dir, "src", "miles-credit"))
climate_dir = os.path.join(src_root, "climate")
assert os.path.realpath(aimip.__file__).startswith(venv_dir + os.sep), f"venv-camulator aimip imported from {aimip.__file__}"
assert os.path.realpath(credit.__file__).startswith(src_root + os.sep), f"venv-camulator credit imported from {credit.__file__}, expected {src_root}"
assert aimip.__version__ == want_v, f"venv-camulator aimip {aimip.__version__} != {want_v}"
assert model_types["camulator"][0] is Camulator, "model_types[\"camulator\"] did not resolve to Camulator"
assert os.path.isfile(os.path.join(climate_dir, "Quick_Climate.py")), f"missing {climate_dir}/Quick_Climate.py"
sys.path.insert(0, climate_dir)
from WindPP import post_process_wind_artifacts
import Model_State
from Model_State import initialize_camulator, CAMulatorStepper
assert Model_State.CREDIT_AVAILABLE and Model_State.POSTBLOCK_AVAILABLE and Model_State.WINDPP_AVAILABLE, (
    f"Model_State optional imports failed: CREDIT={Model_State.CREDIT_AVAILABLE}, "
    f"POSTBLOCK={Model_State.POSTBLOCK_AVAILABLE}, WINDPP={Model_State.WINDPP_AVAILABLE}"
)
assert int(numpy.__version__.split(".")[0]) < 2, f"venv-camulator numpy {numpy.__version__} must be < 2"
assert torch.__version__.split("+")[0] == "2.4.1", f"venv-camulator torch {torch.__version__} != 2.4.1"
assert torch_harmonics.__version__ == "0.7.2", f"venv-camulator torch_harmonics {torch_harmonics.__version__} != 0.7.2"
print("AIMIP_CAMULATOR_OK", torch.__version__, torch_harmonics.__version__, numpy.__version__, Camulator.__name__)
' "$VERSION" "$PREFIX/venv-camulator" || die "venv-camulator import/version check failed (rerun without --with-camulator to install the other models)"
fi

if [ "$WITH_SDYFF" = 1 ]; then
  "$PREFIX/venv-sdyff/bin/python" -I -B -c '
import os, sys, numpy, torch, torch_harmonics, pytorch_lightning, hydra, omegaconf, dacite, tensorly, tltorch, tensordict, toolz, boto3, apex, modulus, aimip, aimip.emu_job
from apex.normalization import FusedLayerNorm
from modulus.models.sfno.initialization import trunc_normal_
from modulus.models.sfno.sfnonet import SphericalFourierNeuralOperatorNet
want_v, venv_dir = sys.argv[1], os.path.realpath(sys.argv[2])
assert os.path.realpath(aimip.__file__).startswith(venv_dir + os.sep), f"venv-sdyff aimip imported from {aimip.__file__}"
assert os.path.realpath(apex.__file__).startswith(venv_dir + os.sep), f"venv-sdyff apex shim imported from {apex.__file__}"
assert FusedLayerNorm is torch.nn.LayerNorm, "venv-sdyff apex.normalization.FusedLayerNorm must alias torch.nn.LayerNorm"
assert aimip.__version__ == want_v, f"venv-sdyff aimip {aimip.__version__} != {want_v}"
assert int(numpy.__version__.split(".")[0]) < 2, f"venv-sdyff numpy {numpy.__version__} must be < 2"
assert torch.__version__.split("+")[0] == "2.4.1", f"venv-sdyff torch {torch.__version__} != 2.4.1"
assert torch_harmonics.__version__ == "0.7.2", f"venv-sdyff torch_harmonics {torch_harmonics.__version__} != 0.7.2"
print("AIMIP_SDYFF_OK", torch.__version__, torch_harmonics.__version__, pytorch_lightning.__version__, FusedLayerNorm.__name__)
' "$VERSION" "$PREFIX/venv-sdyff" || die "venv-sdyff import/version check failed (rerun without --with-sdyff to install the other models)"
fi

selftest_dir_ok() {  # selftest_dir_ok <existing dir> [strict|setgid]
  local d a m probe mode=${2:-strict}
  d=$(cd "$1" 2>/dev/null && pwd -P) || return 1
  case "$d" in *..*|*[!A-Za-z0-9._/+-]*) return 1;; esac
  a=$d
  while [ "$a" != / ]; do
    m=$(ls -ld "$a" | cut -c1-10)
    case "${m:8:1}" in w) case "${m:9:1}" in t|T) ;; *) return 1;; esac;; esac
    case "${m:5:1}" in
      w)
        case "${m:9:1}" in
          t|T) ;;
          *)
            if [ "$mode" = setgid ] && [ "$a" != "$d" ]; then
              case "${m:6:1}" in s|S) ;; *) return 1;; esac
            else
              return 1
            fi;;
        esac;;
    esac
    a=$(dirname "$a")
  done
  probe=$(mktemp "$d/.aimip-exec-probe.XXXXXX") || return 1
  printf '#!/bin/sh\nexit 0\n' > "$probe"; chmod 700 "$probe"
  "$probe" 2>/dev/null; m=$?; rm -f "$probe"; return $m
}
expand_run_root() {  # expand_run_root <template>; same substitutions as container/aimip-wrapper.in, without eval
  local r=$1 u u1
  u=$(id -un); u1=${u:0:1}
  r=${r//'${USER}'/$u}; r=${r//'${U1}'/$u1}; r=${r//'${HOME}'/$HOME}
  printf '%s\n' "$r"
}
SELFTEST_RUN_ROOT=$(expand_run_root "$RROOT")
PTDIR=""
PTEST_ALLOW_GP=0
for c in "$PREFIX/build" "$SELFTEST_RUN_ROOT" "${TMPDIR:-}" /tmp; do
  [ -n "$c" ] && [ -d "$c" ] && selftest_dir_ok "$c" strict && { PTDIR=$(cd "$c" && pwd -P); break; }
done
if [ -z "$PTDIR" ] && [ "$ALLOW_GP" = 1 ]; then
  for c in "$PREFIX/build" "$SELFTEST_RUN_ROOT" "${TMPDIR:-}"; do
    [ -n "$c" ] && [ -d "$c" ] && selftest_dir_ok "$c" setgid && { PTDIR=$(cd "$c" && pwd -P); PTEST_ALLOW_GP=1; break; }
  done
fi
[ -n "$PTDIR" ] || die "no safe directory for self-test pytest: $PREFIX/build, $SELFTEST_RUN_ROOT, \$TMPDIR and /tmp each have a group- or world-writable parent, characters the gate refuses, or forbid execution; rerun with TMPDIR=<a directory of your own> (or pass --allow-group-parents if using a trusted setgid project directory)"
PYTEST_TMP=$(mktemp -d "$PTDIR/aimip-pytest.XXXXXX") || die "cannot create temporary pytest directory"
chmod a-s,u=rwx,go= "$PYTEST_TMP" 2>/dev/null || true
trap 'rm -rf "$PYTEST_TMP"' EXIT
PTEST_ENV=(TMPDIR="$PYTEST_TMP" HF_HUB_OFFLINE=1)
[ "$PTEST_ALLOW_GP" = 1 ] && PTEST_ENV+=(AIMIP_PYTEST_SETGID_TMP_ROOT="$PYTEST_TMP")
( cd "$REPO" && umask 022 && env "${PTEST_ENV[@]}" "$PREFIX/venv/bin/python" -B -m pytest -q -p no:cacheprovider --basetemp="$PYTEST_TMP/run" tests ) || die "pytest failed"
rm -rf "$PYTEST_TMP"; trap - EXIT

write_launcher_and_version
"$PREFIX/bin/aimip" --version || die "launcher check failed"

cat <<EOF

Installed aimip-claima (native mode) $VERSION in $PREFIX
Next:
  export PATH="$PREFIX/bin:\$PATH"
  aimip doctor
  aimip run ace2-era5 --start 1979-01-01 --steps 8 --name first    # downloads ace2-era5; or 'aimip setup --models all' (~175 GB download, ~250 GB on disk)
  aimip submit first && aimip watch first && aimip summary first
EOF
