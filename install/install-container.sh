#!/bin/bash
# aimip-claima container installer. Fetches the published image (or builds it with --build), writes the site profile and
# the `aimip` command.
#   ./install/install-container.sh --prefix DIR [--site levante|jupiter|mn5|lumi|generic-slurm|local]
#       [--runtime auto|apptainer|singularity|docker|podman] [--image REF | --build]
#       [--partition P] [--account A|none] [--gres G|none] [--gpus-per-node N|none] [--gpus N|none] [--mem M|none] [--qos Q] [--constraint C] [--hint nomultithread|none] [--run-root R] [--ro-bind DIR] [--allow-group-parents] [--unsquash auto|yes|no]
# Afterwards:  export PATH="DIR/bin:$PATH" && aimip doctor
set -u
umask 022
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
VERSION=$(tr -d '[:space:]' < "$REPO/container/VERSION")
PREFIX=""; SITE=generic-slurm; RT=auto; PART=""; ACC=""; GRES=""; GPUS_PER_NODE=""; GPUS_TOT=""; MEM=""; QOS=""; CONS=""; HINT=""; RUNROOT=""; ALLOW_GP=0; RO_BINDS=()
IMAGE_REF="ghcr.io/claima-eu/aimip-claima:$VERSION"; BUILD=0; USER_BUILD=0; USER_SET_IMAGE=0; UNSQ_OPT=auto
die() { echo "install-container: $*" >&2; exit 2; }
need_val() { [ "$1" -ge 2 ] && [ -n "${2:-}" ] || die "option $3 requires a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) need_val $# "${2:-}" "$1"; PREFIX=$2; shift 2;;
    --site) need_val $# "${2:-}" "$1"; SITE=$2; shift 2;;
    --runtime) need_val $# "${2:-}" "$1"; RT=$2; shift 2;;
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
    --image) need_val $# "${2:-}" "$1"; IMAGE_REF=$2; USER_SET_IMAGE=1; shift 2;;
    --build) BUILD=1; USER_BUILD=1; shift;;
    --unsquash) need_val $# "${2:-}" "$1"; UNSQ_OPT=$2; shift 2;;
    -h|--help) sed -n 2,7p "$0"; exit 0;;
    *) die "unknown option $1";;
  esac
done
if [ "$(uname -s 2>/dev/null || true)" = Darwin ]; then
  die "macOS is not supported: aimip-claima requires Linux with an NVIDIA GPU (install on a Linux GPU server or HPC cluster and work over SSH — see 'Requirements: Linux with an NVIDIA GPU' in README.md)"
fi
[ -n "$PREFIX" ] || die "--prefix is required"
case "$UNSQ_OPT" in auto|yes|no) ;; *) die "--unsquash takes auto, yes or no";; esac
case "$PREFIX" in /*) ;; *) PREFIX=$(pwd)/$PREFIX;; esac
case "$PREFIX" in *[!A-Za-z0-9._/+-]*|*..*) die "prefix must be a plain absolute path: $PREFIX (allowed characters: A-Za-z0-9._/+- without '..' or spaces)";; esac
case "$IMAGE_REF" in
  ""|-*|[!A-Za-z0-9]*|*[!A-Za-z0-9._/:@+-]*)
    die "--image must be a plain registry reference starting with an alphanumeric character (e.g. ghcr.io/org/name:tag)";;
esac
[ -f "$HERE/presets/$SITE.json" ] || die "no preset $SITE (have: $(ls "$HERE/presets" | sed 's/\.json$//' | tr '\n' ' '))"

image_registry_host() {
  local ref=$1 first
  case "$ref" in
    */*)
      first=${ref%%/*}
      case "$first" in *.*|*:*|localhost) printf '%s\n' "$first"; return;; esac
      ;;
  esac
  printf 'docker.io\n'
}
REG_HOST=$(image_registry_host "$IMAGE_REF")

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi
}

# ---- runtime
find_bin() { for c in "$@"; do command -v "$c" >/dev/null 2>&1 && { command -v "$c"; return 0; }; done; return 1; }
LEVANTE_APPTAINER=/sw/spack-levante/apptainer-1.5.3-6acsty/bin/apptainer
if [ "$RT" = auto ]; then
  for r in apptainer singularity podman docker; do B=$(find_bin "$r") && { RT=$r; break; }; done
  [ "$RT" = auto ] && [ "$SITE" = levante ] && [ -x "$LEVANTE_APPTAINER" ] && RT=apptainer
fi
case "$RT" in
  apptainer)
    if ! RTB=$(find_bin apptainer); then
      if [ "$SITE" = levante ] && [ -x "$LEVANTE_APPTAINER" ]; then
        RTB=$LEVANTE_APPTAINER
      else
        die "apptainer not found on PATH (load its module first, e.g. 'module load apptainer')"
      fi
    fi;;
  singularity|docker|podman) RTB=$(find_bin "$RT") || die "$RT not found on PATH";;
  *) die "no container runtime found (need apptainer, singularity, docker or podman)";;
esac
[ -x "$RTB" ] || die "runtime binary $RTB not executable"
if [ "$UNSQ_OPT" = yes ]; then
  case "$RT" in apptainer|singularity) ;; *) die "--unsquash applies to apptainer and singularity only";; esac
fi

# ---- site profile (validated before VERSION/state guards or mkdir so bad options fail first without touching disk)
SITE_JSON=$(python3 - "$HERE/presets/$SITE.json" "$PART" "$ACC" "$GRES" "$GPUS_PER_NODE" "$GPUS_TOT" "$MEM" "$QOS" "$CONS" "$HINT" "$RUNROOT" "$RT" "$ALLOW_GP" ${RO_BINDS[@]+"${RO_BINDS[@]}"} <<'PY'
import json, re, sys
p = json.load(open(sys.argv[1])); part, acc, gres, gpn, gtot, mem, qos, cons, hint, rr, rt, agp = sys.argv[2:14]; ro_binds = sys.argv[14:]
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
p["runtime"] = rt
if agp == "1": p["allow_group_parents"] = True
else: p.pop("allow_group_parents", None)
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
print(json.dumps(p, indent=2))
PY
) || die "site.json failed"
SCHED=$(printf '%s\n' "$SITE_JSON" | python3 -c 'import json,sys;print(json.load(sys.stdin)["scheduler"])') || die "cannot read scheduler from site profile"
RROOT=$(printf '%s\n' "$SITE_JSON" | python3 -c 'import json,sys;print(json.load(sys.stdin)["run_root"])') || die "cannot read run_root from site profile"
EXTRA=$(printf '%s\n' "$SITE_JSON" | python3 -c 'import json,sys;print(" ".join(json.load(sys.stdin).get("extra_ro_binds",[])))') || die "cannot read extra_ro_binds from site profile"

LIVE_FILES=("$PREFIX/image.sha256" "$PREFIX/image.ref" "$PREFIX/bin/aimip" "$PREFIX/VERSION" "$PREFIX/site.json" "$PREFIX/image.src.sha256")
for rf in "$PREFIX/images/aimip-$VERSION.sif" "${LIVE_FILES[@]}"; do
  if [ -e "$rf.prev" ] || [ -L "$rf.prev" ]; then
    if [ ! -e "$rf" ] && [ ! -L "$rf" ]; then
      mv -f "$rf.prev" "$rf" || die "cannot restore $rf from $rf.prev"
      echo "install-container: restored $rf from an interrupted install"
    else
      rm -f "$rf.prev"
    fi
  fi
done
echo "install-container: version $VERSION, runtime $RT ($RTB), site $SITE, prefix $PREFIX"
HAVE_EXISTING_SIF=0
case "$RT" in
  apptainer|singularity) [ -e "$PREFIX/images/aimip-$VERSION.sif" ] && HAVE_EXISTING_SIF=1;;
esac
ARCH=$(uname -m); BASE_ARG=""
if [ "$ARCH" = aarch64 ] || [ "$ARCH" = arm64 ]; then
  BASE_ARG="python:3.12.11-bookworm"
  if [ "$BUILD" = 0 ] && [ "$USER_SET_IMAGE" = 0 ] && [ "$HAVE_EXISTING_SIF" = 0 ]; then
    BUILD=1
    echo "install-container: $ARCH host — the published image is x86_64 only; switching to --build automatically (base $BASE_ARG)"
  else
    echo "install-container: $ARCH host, base image by tag ($BASE_ARG; the pinned digest is amd64)"
  fi
fi

# On aarch64 hosts the wrapper runs GPU calls with `apptainer exec --unsquash`: GPU commands unpack the SIF into
# $APPTAINER_TMPDIR (default /tmp) and Apptainer removes the copy afterwards, while CPU metadata/status/fetch commands
# mount the SIF directly. On GH200 nodes with a non-setuid Apptainer, which serves the SIF through a FUSE squashfs mount,
# every cuFFT call failed (CUFFT_INTERNAL_ERROR) while the byte-identical libcufft from a normal file system worked.
UNSQ=0
case "$UNSQ_OPT" in
  yes) UNSQ=1;;
  auto) case "$RT" in apptainer|singularity) case "$ARCH" in aarch64|arm64) UNSQ=1;; esac;; esac;;
esac
[ "$UNSQ" = 1 ] && echo "install-container: the aimip command will unpack the image for GPU runs (--unsquash; about 9 s and 15 GB in \$APPTAINER_TMPDIR, default /tmp, on GH200): on GH200 nodes cuFFT fails when its library is read from the mounted SIF. --unsquash no turns this off"
case "$VERSION" in
  *.dev*)
    if [ "$BUILD" = 0 ] && [ "$USER_SET_IMAGE" = 0 ] && [ "$HAVE_EXISTING_SIF" = 0 ]; then
      die "this is a development version; no published image exists — re-run with --build"
    fi;;
esac

SRC_SHA=$(python3 - "$REPO" <<'PY'
import ast, fnmatch, hashlib, os, sys
root = sys.argv[1]
init_py = os.path.join(root, "src", "aimip", "__init__.py")
tree = ast.parse(open(init_py, encoding="utf-8").read(), filename=init_py)
pats = ()
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SOURCE_IGNORE_PATTERNS" for t in node.targets):
        pats = tuple(ast.literal_eval(node.value))
        break
if not pats:
    sys.exit("SOURCE_IGNORE_PATTERNS missing from src/aimip/__init__.py")
def ignored(name):
    return any(fnmatch.fnmatch(name, pat) for pat in pats)
h = hashlib.sha256()
for rel in ("pyproject.toml", "src", "container", "install"):
    p = os.path.join(root, rel)
    if os.path.isfile(p) and not ignored(os.path.basename(p)):
        h.update(rel.encode() + b"\0" + open(p, "rb").read() + b"\0")
    elif os.path.isdir(p) and not ignored(os.path.basename(p)):
        for dp, dns, fns in os.walk(p):
            dns[:] = sorted(d for d in dns if not ignored(d))
            for fn in sorted(fns):
                if ignored(fn):
                    continue
                fp = os.path.join(dp, fn)
                if os.path.islink(fp):
                    continue
                r = os.path.relpath(fp, root).replace(os.sep, "/")
                h.update(r.encode() + b"\0" + open(fp, "rb").read() + b"\0")
print(h.hexdigest())
PY
) || die "cannot compute source digest"

REUSE_SRC_SHA=""
WARN_NO_SRC_SHA=0
if [ "$HAVE_EXISTING_SIF" = 1 ] && [ "$BUILD" = 0 ]; then
  EXISTING_SIF="$PREFIX/images/aimip-$VERSION.sif"
  SIDECAR_SRC="$PREFIX/images/aimip-$VERSION.src.sha256"
  OLD_SRC_SHA=""
  [ -f "$PREFIX/image.src.sha256" ] && OLD_SRC_SHA=$(tr -d '[:space:]' < "$PREFIX/image.src.sha256" 2>/dev/null || true)
  if [ -n "$OLD_SRC_SHA" ]; then
    if [ "$OLD_SRC_SHA" != "$SRC_SHA" ]; then
      if [ -n "$BASE_ARG" ] && [ "$USER_SET_IMAGE" = 0 ]; then
        echo "install-container: source tree changed since last build — rebuilding $EXISTING_SIF"
        BUILD=1
      else
        die "existing image $EXISTING_SIF was built from an older source tree of $VERSION; re-run with --build to rebuild it"
      fi
    else
      REUSE_SRC_SHA="$OLD_SRC_SHA"
    fi
  elif [ -e "$SIDECAR_SRC" ] || [ -L "$SIDECAR_SRC" ]; then
    [ -L "$SIDECAR_SRC" ] && die "refusing symlinked $SIDECAR_SRC"
    SIDE_SRC_SHA=$(tr -d '[:space:]' < "$SIDECAR_SRC" 2>/dev/null || true)
    if [ -z "$SIDE_SRC_SHA" ] || [ "$SIDE_SRC_SHA" != "$SRC_SHA" ]; then
      die "the bundled image was built from a different checkout; re-run with --build or use the matching source"
    fi
    REUSE_SRC_SHA="$SIDE_SRC_SHA"
  else
    WARN_NO_SRC_SHA=1
  fi
fi

mkdir -p "$PREFIX"/{bin,images,data,build} || die "cannot create $PREFIX"
HAD_LIVE=(not_touched not_touched not_touched not_touched not_touched not_touched)
SIF=""
SIF_INCOMING=""
NEW_SIF_READY=0
HAD_SIF=not_touched
ROLLBACK_ARMED=0
CLEAN_APPTAINER_TMP=""
rm -f "$PREFIX/bin/aimip.new" "$PREFIX/VERSION.new" "$PREFIX/site.json.new" "$PREFIX/image.ref.new" "$PREFIX/image.sha256.new" "$PREFIX/image.src.sha256.new"
cleanup_install_tmp() {
  if [ "$ROLLBACK_ARMED" = 1 ]; then
    if [ "$NEW_SIF_READY" = 1 ] && [ -n "$SIF" ]; then
      if [ -e "$SIF.prev" ] || [ -L "$SIF.prev" ]; then
        mv -f "$SIF.prev" "$SIF"
      elif [ "$HAD_SIF" = 0 ]; then
        rm -f "$SIF"
      fi
    fi
    for idx in 0 1 2 3 4 5; do
      lf=${LIVE_FILES[$idx]}
      if [ -e "$lf.prev" ] || [ -L "$lf.prev" ]; then
        mv -f "$lf.prev" "$lf"
      elif [ "${HAD_LIVE[$idx]}" = 0 ]; then
        rm -f "$lf"
      fi
    done
  fi
  [ -n "$CLEAN_APPTAINER_TMP" ] && rm -rf "$CLEAN_APPTAINER_TMP"
  [ -n "$SIF_INCOMING" ] && rm -f "$SIF_INCOMING"
  rm -rf "$PREFIX/build/ctx" "$PREFIX/bin/aimip.new" "$PREFIX/VERSION.new" "$PREFIX/site.json.new" "$PREFIX/image.ref.new" "$PREFIX/image.sha256.new" "$PREFIX/image.src.sha256.new"
}
trap 'cleanup_install_tmp' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [ "$HAVE_EXISTING_SIF" = 1 ]; then
  if [ "$BUILD" = 1 ]; then
    echo "install-container: rebuilding $PREFIX/images/aimip-$VERSION.sif (--build); keeping existing image until verified"
  else
    echo "install-container: an image for $VERSION already exists in $PREFIX — verifying and reusing it (pass --build to rebuild)"
  fi
fi
printf '%s\n' "$SITE_JSON" > "$PREFIX/site.json.new" || die "cannot write $PREFIX/site.json.new"
if [ "$SCHED" = slurm ] && [ -z "$RUNROOT" ] && case "$RROOT" in '${HOME}'*|"$HOME"*) true;; *) false;; esac; then
  echo "install-container: WARNING: --run-root not given; runs will write to $RROOT (pass --run-root <scratch-dir> on HPC clusters with small \$HOME quotas)" >&2
fi

check_sif_version() {
  "$RTB" -s exec --containall --cleanenv --no-home "$1" python -I -B -c 'import aimip, sys; sys.exit(0 if aimip.__version__ == sys.argv[1] else 1)' "$VERSION"
}
check_sif_train() {
  "$RTB" -s exec --containall --cleanenv --no-home "$1" aimip train --help >/dev/null 2>&1
}

shared_fs_type() {
  local p=${1:-} fst="" phys_p
  [ -n "$p" ] || return 1
  while [ ! -d "$p" ] && [ -n "$p" ] && [ "$p" != / ]; do
    p=$(dirname "$p")
  done
  [ -d "$p" ] || return 1
  if command -v df >/dev/null 2>&1; then
    fst=$(df -P -T "$p" 2>/dev/null | awk 'NR==2 {print tolower($2)}' || true)
  fi
  if [ -z "$fst" ] && [ -r /proc/mounts ]; then
    phys_p=$(cd "$p" 2>/dev/null && pwd -P || printf '%s\n' "$p")
    fst=$(awk -v t="$phys_p" '
      {
        mp=$2; gsub(/\\040/, " ", mp)
        if (t == mp || (mp == "/" && substr(t,1,1) == "/") || (substr(t,1,length(mp)+1) == mp "/")) {
          if (length(mp) >= best) { best = length(mp); fs = tolower($3) }
        }
      }
      END { if (fs != "") print fs }
    ' /proc/mounts 2>/dev/null || true)
  fi
  if [ -z "$fst" ] && command -v stat >/dev/null 2>&1; then
    fst=$(stat -f -c '%T' "$p" 2>/dev/null | tr '[:upper:]' '[:lower:]' || true)
  fi
  case "$fst" in
    lustre*|gpfs*|spectrumscale*|nfs*|beegfs*|fhgfs*|ceph*|wekafs*|panfs*|pvfs2*|orangefs*|glusterfs*|cifs*|smb*|afs*|fuse.sshfs*|fuse.glusterfs*|fuse.wekafs*|fuse.ceph*|fuse.lustre*|*0xbd00bd0*|*0x47504653*)
      printf '%s\n' "$fst"
      return 0;;
  esac
  return 1
}

diagnose_apptainer_build_failure() {
  local log_f=$1 fallback_msg=$2 fatal_line=""
  tail -20 "$log_f" >&2 2>/dev/null || true
  if grep -viE "^[[:space:]]*(INFO|DEBUG|WARNING)[[:space:]:]" "$log_f" 2>/dev/null \
     | grep -qiE "failed to create user namespace|cannot create user namespace|not allowed to create user namespace|user namespaces? (are |is )?(disabled|not enabled|not supported|not permitted)|unprivileged user namespaces|could not use fakeroot|fakeroot.*(not found|failed|disabled|not supported|no mapping)|(FATAL|ERROR)[[:space:]:].*(user namespace|fakeroot)"; then
    die "image build failed: unprivileged user namespaces / fakeroot are disabled on this node (build the image on a machine with user namespaces or Docker and copy $SIF, or use 'aimip bundle' — see docs/installation.md)"
  fi
  if grep -viE "^[[:space:]]*(INFO|DEBUG|WARNING)[[:space:]:]" "$log_f" 2>/dev/null \
     | grep -qiE "mksquashfs.*not found|executable file not found.*mksquashfs|unsquashfs.*not found|executable file not found.*unsquashfs"; then
    die "image build failed: mksquashfs/unsquashfs not found (load squashfs-tools / apptainer module, or build the image elsewhere and copy $SIF)"
  fi
  fatal_line=$(grep -E "^[[:space:]]*FATAL:" "$log_f" 2>/dev/null | tail -n 1 | sed 's/^[[:space:]]*//' || true)
  if [ -n "$fatal_line" ]; then
    die "$fallback_msg: $fatal_line"
  fi
  die "$fallback_msg"
}

# ---- build
cd "$REPO" || exit 2
LOG=$PREFIX/build/build-$VERSION.log
case "$RT" in
  apptainer|singularity)
    SIF=$PREFIX/images/aimip-$VERSION.sif
    SIF_INCOMING=$SIF.incoming
    avail_kib() {
      local p=${1:-} kb=""
      [ -n "$p" ] && [ -d "$p" ] || { printf '0\n'; return 0; }
      if command -v df >/dev/null 2>&1; then
        kb=$(df -P -k "$p" 2>/dev/null | awk 'NR==2 { for (i=2; i<=NF; i++) if ($i ~ /^[0-9]+%$/ && $(i-1) ~ /^[0-9]+$/) { print $(i-1); exit } }' || true)
      fi
      printf '%s\n' "${kb:-0}"
    }
    BASE_APPTAINER_TMP=""
    if [ -n "${APPTAINER_TMPDIR:-}" ]; then
      BASE_APPTAINER_TMP=$APPTAINER_TMPDIR
    elif [ -n "${SINGULARITY_TMPDIR:-}" ]; then
      BASE_APPTAINER_TMP=$SINGULARITY_TMPDIR
    else
      best_local=""; best_kb=-1; min_kb=${AIMIP_MIN_TMP_KIB:-20971520}
      for cand in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" /tmp /dev/shm; do
        [ -n "$cand" ] && [ -d "$cand" ] && [ -w "$cand" ] || continue
        shared_fs_type "$cand" >/dev/null 2>&1 && continue
        kb=$(avail_kib "$cand")
        if [ "$kb" -ge "$min_kb" ]; then BASE_APPTAINER_TMP=$cand; break; fi
        if [ "$kb" -gt "$best_kb" ]; then best_kb=$kb; best_local=$cand; fi
      done
      if [ -z "$BASE_APPTAINER_TMP" ]; then
        if [ "$BUILD" = 1 ] || [ ! -e "$SIF" ]; then
          req_gib=$(awk -v k="$min_kb" 'BEGIN {printf "%.1f GiB", k / 1048576}')
          if [ -n "$best_local" ] && [ "$best_kb" -ge 0 ]; then
            avail_gib=$(awk -v k="$best_kb" 'BEGIN {printf "%.1f GiB", k / 1048576}')
            avail_desc="$avail_gib ($best_kb KiB) free on $best_local"
          else
            avail_desc="0.0 GiB (no writable node-local temp directory found)"
          fi
          die "insufficient node-local temporary space to unpack/build container image: need at least $req_gib ($min_kb KiB), available $avail_desc — export APPTAINER_TMPDIR=<dir> to select an explicit directory"
        fi
        BASE_APPTAINER_TMP=${best_local:-${TMPDIR:-/tmp}}
      fi
    fi
    mkdir -p "$BASE_APPTAINER_TMP" 2>/dev/null || die "cannot create APPTAINER_TMPDIR directory: $BASE_APPTAINER_TMP"
    if fst=$(shared_fs_type "$BASE_APPTAINER_TMP"); then
      echo "install-container: WARNING: APPTAINER_TMPDIR=$BASE_APPTAINER_TMP is on a shared filesystem ($fst); building or unpacking the image there can take 30+ minutes — export APPTAINER_TMPDIR=/tmp (or a node-local disk)" >&2
    fi
    CLEAN_APPTAINER_TMP=$(mktemp -d "${BASE_APPTAINER_TMP%/}/aimip-apptainer.XXXXXX") || die "cannot create temp dir under $BASE_APPTAINER_TMP"
    export APPTAINER_TMPDIR=$CLEAN_APPTAINER_TMP SINGULARITY_TMPDIR=$CLEAN_APPTAINER_TMP
    # Keep layer cache next to the build rather than under $HOME where HPC quotas are small.
    export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$PREFIX/build/cache} SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$PREFIX/build/cache}
    MKSQ_ARGS=()
    if [ "$BUILD" = 1 ] || [ ! -e "$SIF" ]; then
      if ( cd "$CLEAN_APPTAINER_TMP" && "$RTB" build --help 2>&1 ) | grep -q -- '--mksquashfs-args'; then
        MKSQ_ARGS=(--mksquashfs-args "-processors ${AIMIP_BUILD_THREADS:-4}")
      fi
    fi
    if [ "$BUILD" = 1 ]; then
      python3 "$REPO/container/gen_apptainer_def.py" "$REPO/container/Dockerfile" "$PREFIX/build/apptainer.def" "$BASE_ARG" || die "def generation failed"
      rm -rf "$PREFIX/build/ctx" && mkdir -p "$PREFIX/build/ctx" || die "cannot stage build context"
      cp -R "$REPO/pyproject.toml" "$REPO/LICENSE" "$REPO/THIRD_PARTY.md" "$REPO/THIRD_PARTY-PACKAGES.md" "$REPO/README.md" "$REPO/src" "$REPO/tests" "$REPO/docs" "$REPO/container" "$REPO/install" "$PREFIX/build/ctx/" || die "cannot copy build context"
      find "$PREFIX/build/ctx" \( -name "__pycache__" -o -name "*.pyc" -o -name ".pytest_cache" \) -exec rm -rf {} + 2>/dev/null || true
      cd "$PREFIX/build/ctx" || exit 2
      echo "install-container: building $SIF (20-40 minutes; log $LOG)"
      # Bound mksquashfs worker threads when supported so shared login nodes do not hit per-user thread limits.
      rm -f "$SIF.incoming"
      nice "$RTB" build ${MKSQ_ARGS[@]+"${MKSQ_ARGS[@]}"} "$SIF.incoming" "$PREFIX/build/apptainer.def" > "$LOG" 2>&1 \
        || { rm -f "$SIF.incoming"; diagnose_apptainer_build_failure "$LOG" "image build failed (see $LOG)"; }
      check_sif_version "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "built image does not hold aimip-claima $VERSION"; }
      check_sif_train "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "built image does not include 'aimip train' (check out a training-enabled revision and rebuild)"; }
      cd "$REPO" && rm -rf "$PREFIX/build/ctx"
      printf '%s\n' "local-build:$VERSION" > "$PREFIX/image.ref.new" || die "cannot write $PREFIX/image.ref.new"
      NEW_SIF_READY=1
      SIF_HASH_SRC="aimip-$VERSION.sif.incoming"
      printf '%s\n' "$SRC_SHA" > "$PREFIX/image.src.sha256.new" || die "cannot write $PREFIX/image.src.sha256.new"
    elif [ ! -e "$SIF" ]; then
      # The published image: converted to a SIF here, no root and no compiler needed.
      echo "install-container: fetching docker://$IMAGE_REF into $SIF (log $LOG)"
      rm -f "$SIF.incoming"
      nice "$RTB" build ${MKSQ_ARGS[@]+"${MKSQ_ARGS[@]}"} "$SIF.incoming" "docker://$IMAGE_REF" > "$LOG" 2>&1 \
        || { rm -f "$SIF.incoming"; diagnose_apptainer_build_failure "$LOG" "could not fetch $IMAGE_REF (a private image needs '$RTB registry login docker://$REG_HOST'; or build it here with --build)"; }
      check_sif_version "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "the image $IMAGE_REF does not hold aimip-claima $VERSION (check out the matching release of this repository)"; }
      check_sif_train "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "the image $IMAGE_REF does not include 'aimip train' (rebuild from this checkout with --build)"; }
      printf '%s\n' "docker://$IMAGE_REF" > "$PREFIX/image.ref.new" || die "cannot write $PREFIX/image.ref.new"
      NEW_SIF_READY=1
      SIF_HASH_SRC="aimip-$VERSION.sif.incoming"
    else
      check_sif_version "$SIF" \
        || die "existing image $SIF does not hold aimip-claima $VERSION (re-run with --build to rebuild or check out the matching release)"
      check_sif_train "$SIF" \
        || die "existing image $SIF does not include 'aimip train' (re-run with --build to rebuild from this checkout)"
      if [ "$WARN_NO_SRC_SHA" = 1 ]; then
        echo "install-container: note: no source digest found for $SIF; source identity could not be checked"
      fi
      if [ -f "$PREFIX/image.ref" ]; then
        cp "$PREFIX/image.ref" "$PREFIX/image.ref.new" || die "cannot stage $PREFIX/image.ref.new"
      else
        printf '%s\n' "existing-sif:$SIF" > "$PREFIX/image.ref.new" || die "cannot write $PREFIX/image.ref.new"
      fi
      if [ -n "$REUSE_SRC_SHA" ]; then
        printf '%s\n' "$REUSE_SRC_SHA" > "$PREFIX/image.src.sha256.new" || die "cannot stage $PREFIX/image.src.sha256.new"
      fi
      NEW_SIF_READY=0
      SIF_HASH_SRC="aimip-$VERSION.sif"
    fi
    grep -E "AIMIP_IMAGE_OK|passed" "$LOG" 2>/dev/null | tail -2 || true
    ( cd "$PREFIX/images" && sha256_file "$SIF_HASH_SRC" | awk '{print $1}' ) > "$PREFIX/image.sha256.new" || die "cannot hash $SIF"
    [ -s "$PREFIX/image.sha256.new" ] || die "cannot hash $SIF"
    IMAGE=$SIF;;
  docker|podman)
    if [ "$BUILD" = 0 ]; then
      IMAGE=$IMAGE_REF
      echo "install-container: pulling $IMAGE (log $LOG)"
      "$RTB" pull "$IMAGE" > "$LOG" 2>&1 \
        || { tail -20 "$LOG" >&2; die "could not pull $IMAGE (a private image needs '$RTB login $REG_HOST'; or build it here with --build)"; }
      "$RTB" run --rm --entrypoint python "$IMAGE" -I -B -c 'import aimip, sys; sys.exit(0 if aimip.__version__ == sys.argv[1] else 1)' "$VERSION" \
        || die "the image $IMAGE does not hold aimip-claima $VERSION (check out the matching release of this repository)"
      "$RTB" run --rm "$IMAGE" train --help >/dev/null 2>&1 \
        || die "the image $IMAGE does not include 'aimip train' (rebuild from this checkout with --build)"
      REPO_DIGEST=$("$RTB" image inspect --format '{{index .RepoDigests 0}}' "$IMAGE" 2>/dev/null || true)
      if [ -n "$REPO_DIGEST" ] && [ "$REPO_DIGEST" != "$IMAGE_REF" ]; then
        printf '%s\n%s\n' "$IMAGE_REF" "$REPO_DIGEST" > "$PREFIX/image.ref.new"
      else
        printf '%s\n' "$IMAGE_REF" > "$PREFIX/image.ref.new"
      fi
    else
      IMAGE=aimip:$VERSION
      BA=(); [ -n "$BASE_ARG" ] && BA=(--build-arg "BASE_IMAGE=$BASE_ARG")
      echo "install-container: building $IMAGE (log $LOG)"
      "$RTB" build ${BA[@]+"${BA[@]}"} -f "$REPO/container/Dockerfile" -t "$IMAGE" "$REPO" > "$LOG" 2>&1 || { tail -20 "$LOG" >&2; die "image build failed"; }
      "$RTB" run --rm --entrypoint python "$IMAGE" -I -B -c 'import aimip, sys; sys.exit(0 if aimip.__version__ == sys.argv[1] else 1)' "$VERSION" \
        || die "built image $IMAGE does not hold aimip-claima $VERSION"
      "$RTB" run --rm "$IMAGE" train --help >/dev/null 2>&1 \
        || die "built image $IMAGE does not include 'aimip train' (check out a training-enabled revision and rebuild)"
      printf '%s\n' "local-build:$IMAGE" > "$PREFIX/image.ref.new"
      printf '%s\n' "$SRC_SHA" > "$PREFIX/image.src.sha256.new" || die "cannot write $PREFIX/image.src.sha256.new"
    fi
    IMG_ID=$("$RTB" image inspect --format '{{.Id}}' "$IMAGE" | sed 's/^sha256://' | tr -d '[:space:]')
    [ -n "$IMG_ID" ] || die "cannot inspect $IMAGE"
    printf '%s\n' "$IMG_ID" > "$PREFIX/image.sha256.new" || die "cannot write $PREFIX/image.sha256.new"
    IMAGE="sha256:$IMG_ID";;
esac

# ---- activate (all-or-nothing: move previous live files to *.prev; restore via trap on any failure through self-test)
ROLLBACK_ARMED=1
if [ "$NEW_SIF_READY" = 1 ]; then
  if [ -e "$SIF" ] || [ -L "$SIF" ]; then
    mv -f "$SIF" "$SIF.prev" || die "cannot back up $SIF"
    HAD_SIF=1
  else
    HAD_SIF=0
  fi
  mv -f "$SIF.incoming" "$SIF" || die "cannot move $SIF.incoming to $SIF"
fi
for idx in 0 1 2 3 4 5; do
  lf=${LIVE_FILES[$idx]}
  if [ -e "$lf" ] || [ -L "$lf" ]; then
    mv -f "$lf" "$lf.prev" || die "cannot back up $lf"
    HAD_LIVE[$idx]=1
  else
    HAD_LIVE[$idx]=0
  fi
done
rm -f "$PREFIX/image.stat"
mv -f "$PREFIX/image.sha256.new" "$PREFIX/image.sha256" \
  && mv -f "$PREFIX/image.ref.new" "$PREFIX/image.ref" \
  && { [ ! -f "$PREFIX/image.src.sha256.new" ] || mv -f "$PREFIX/image.src.sha256.new" "$PREFIX/image.src.sha256"; } \
  || die "cannot write $PREFIX/image.sha256"

# ---- the command
sed -e "s#@PREFIX@#$PREFIX#" -e "s#@RUNTIME@#$RT#" -e "s#@RUNTIME_BIN@#$RTB#" -e "s#@IMAGE@#$IMAGE#" \
    -e "s#@SCHEDULER@#$SCHED#" -e "s#@RUN_ROOT@#$RROOT#" -e "s#@EXTRA_RO@#$EXTRA#" -e "s#@UNSQUASH@#$UNSQ#" -e "s#@ALLOW_GROUP_PARENTS@#$ALLOW_GP#" "$REPO/container/aimip-wrapper.in" > "$PREFIX/bin/aimip.new" \
  && chmod 755 "$PREFIX/bin/aimip.new" \
  && cp "$REPO/container/VERSION" "$PREFIX/VERSION.new" \
  && chmod 644 "$PREFIX/VERSION.new" \
  && mv -f "$PREFIX/site.json.new" "$PREFIX/site.json" \
  && mv -f "$PREFIX/VERSION.new" "$PREFIX/VERSION" \
  && mv -f "$PREFIX/bin/aimip.new" "$PREFIX/bin/aimip" \
  || die "cannot write $PREFIX/bin/aimip"
ensure_world_readable() {
  find "$@" \
    \( -type d ! -perm -a+rx -exec chmod a+rx {} + \) -o \
    \( -type f -perm -u+x ! -perm -a+rx -exec chmod a+rx {} + \) -o \
    \( -type f ! -perm -a+r -exec chmod a+r {} + \) \
    || die "failed to set read/traverse permissions on $*"
}
ensure_world_readable "$PREFIX/bin" "$PREFIX/images" "$PREFIX/site.json" "$PREFIX/VERSION" "$PREFIX/image.sha256" "$PREFIX/image.ref"
[ -f "$PREFIX/image.src.sha256" ] && ensure_world_readable "$PREFIX/image.src.sha256"
[ -d "$PREFIX/data" ] && [ -O "$PREFIX/data" ] && chmod -R go-w "$PREFIX/data" 2>/dev/null || true
echo "install-container: self-test"
# The self-test runs small fake executables and submits trial run directories through the wrapper. Its working directory
# must allow execution (TMPDIR may be mounted noexec) and must satisfy the wrapper's ancestry rule: no parent directory
# that is group- or world-writable without the sticky bit.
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
WTDIR=""
WTEST_ALLOW_GP=0
for c in "$PREFIX/build" "$SELFTEST_RUN_ROOT" "${TMPDIR:-}" /tmp; do
  [ -n "$c" ] && [ -d "$c" ] && selftest_dir_ok "$c" strict && { WTDIR=$(cd "$c" && pwd -P); break; }
done
if [ -z "$WTDIR" ] && [ "$ALLOW_GP" = 1 ]; then
  for c in "$PREFIX/build" "$SELFTEST_RUN_ROOT" "${TMPDIR:-}"; do
    [ -n "$c" ] && [ -d "$c" ] && selftest_dir_ok "$c" setgid && { WTDIR=$(cd "$c" && pwd -P); WTEST_ALLOW_GP=1; break; }
  done
fi
[ -n "$WTDIR" ] || die "no directory for the wrapper self-test: $PREFIX/build, $SELFTEST_RUN_ROOT, \$TMPDIR and /tmp each have a group- or world-writable parent, characters the wrapper refuses, or forbid execution; rerun with TMPDIR=<a directory of your own> (or pass --allow-group-parents if using a trusted setgid project directory)"
WT=$(TMPDIR=$WTDIR AIMIP_WTEST_ALLOW_GROUP_PARENTS=$WTEST_ALLOW_GP bash "$REPO/tests/wrapper/test_wrapper.sh" 2>&1) || { echo "$WT" | grep -E "FAIL|WRAPPER"; die "wrapper self-test failed (in $WTDIR)"; }
echo "$WT" | tail -1
"$PREFIX/bin/aimip" --version || die "self-test failed"
ROLLBACK_ARMED=0
[ -n "$SIF" ] && rm -f "$SIF.prev"
for lf in "${LIVE_FILES[@]}"; do rm -f "$lf.prev"; done
cat <<EOF

Installed aimip-claima (container mode) $VERSION in $PREFIX
Next:
  export PATH="$PREFIX/bin:\$PATH"
  aimip doctor
  aimip run ace2-era5 --start 1979-01-01 --steps 8 --name first    # downloads ace2-era5; or 'aimip setup --models all' (~175 GB download, ~250 GB on disk)
  aimip submit first && aimip watch first && aimip summary first
EOF
