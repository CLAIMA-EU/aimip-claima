#!/bin/bash
# aimip-claima container installer. Fetches the published image (or builds it with --build), writes the site profile and
# the `aimip` command.
#   ./install/install-container.sh --prefix DIR [--site levante|generic-slurm|local]
#       [--runtime auto|apptainer|singularity|docker|podman] [--image REF | --build]
#       [--partition P] [--account A|none] [--gres G|none] [--run-root R] [--unsquash auto|yes|no]
# Afterwards:  DIR/bin/aimip setup --models all     (downloads models + data, verifies aimip.lock)
set -u
umask 022
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
VERSION=$(tr -d '[:space:]' < "$REPO/container/VERSION")
PREFIX=""; SITE=generic-slurm; RT=auto; PART=""; ACC=""; GRES=""; RUNROOT=""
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
    --run-root) need_val $# "${2:-}" "$1"; RUNROOT=$2; shift 2;;
    --image) need_val $# "${2:-}" "$1"; IMAGE_REF=$2; USER_SET_IMAGE=1; shift 2;;
    --build) BUILD=1; USER_BUILD=1; shift;;
    --unsquash) need_val $# "${2:-}" "$1"; UNSQ_OPT=$2; shift 2;;
    -h|--help) sed -n 2,7p "$0"; exit 0;;
    *) die "unknown option $1";;
  esac
done
[ -n "$PREFIX" ] || die "--prefix is required"
case "$UNSQ_OPT" in auto|yes|no) ;; *) die "--unsquash takes auto, yes or no";; esac
case "$PREFIX" in /*) ;; *) PREFIX=$(pwd)/$PREFIX;; esac
case "$PREFIX" in *[!A-Za-z0-9._/+-]*|*..*) die "prefix must be a plain absolute path";; esac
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
if [ "$RT" = auto ]; then
  for r in apptainer singularity podman docker; do B=$(find_bin "$r") && { RT=$r; break; }; done
  [ "$RT" = auto ] && [ -x /sw/spack-levante/apptainer-1.5.3-6acsty/bin/apptainer ] && RT=apptainer
fi
case "$RT" in
  apptainer) RTB=$(find_bin apptainer || echo /sw/spack-levante/apptainer-1.5.3-6acsty/bin/apptainer);;
  singularity|docker|podman) RTB=$(find_bin "$RT") || die "$RT not found";;
  *) die "no container runtime found (need apptainer, singularity, docker or podman)";;
esac
[ -x "$RTB" ] || die "runtime binary $RTB not executable"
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

# On aarch64 hosts the wrapper runs the image with `apptainer exec --unsquash`: each call unpacks the SIF into
# $APPTAINER_TMPDIR (default /tmp) and Apptainer removes the copy afterwards. On GH200 nodes with a non-setuid Apptainer,
# which serves the SIF through a FUSE squashfs mount, every cuFFT call failed (CUFFT_INTERNAL_ERROR) while the
# byte-identical libcufft from a normal file system worked. The SIF stays the verified image (image.sha256).
UNSQ=0
case "$UNSQ_OPT" in
  yes) case "$RT" in apptainer|singularity) UNSQ=1;; *) die "--unsquash applies to apptainer and singularity only";; esac;;
  auto) case "$RT" in apptainer|singularity) case "$ARCH" in aarch64|arm64) UNSQ=1;; esac;; esac;;
esac
[ "$UNSQ" = 1 ] && echo "install-container: the aimip command will unpack the image for each call (--unsquash; about 9 s and 15 GB in \$APPTAINER_TMPDIR, default /tmp, on GH200): on GH200 nodes cuFFT fails when its library is read from the mounted SIF. --unsquash no turns this off"
case "$VERSION" in
  *.dev*)
    if [ "$BUILD" = 0 ] && [ "$USER_SET_IMAGE" = 0 ] && [ "$HAVE_EXISTING_SIF" = 0 ]; then
      die "this is a development version; no published image exists — re-run with --build"
    fi;;
esac
mkdir -p "$PREFIX"/{bin,images,data,build} || die "cannot create $PREFIX"
rm -f "$PREFIX/bin/aimip.new" "$PREFIX/VERSION.new" "$PREFIX/site.json.new" "$PREFIX/image.ref.new" "$PREFIX/image.sha256.new"
CLEAN_APPTAINER_TMP=""
SIF_INCOMING=""
cleanup_install_tmp() {
  [ -n "$CLEAN_APPTAINER_TMP" ] && rm -rf "$CLEAN_APPTAINER_TMP"
  [ -n "$SIF_INCOMING" ] && rm -f "$SIF_INCOMING"
  rm -rf "$PREFIX/build/ctx" "$PREFIX/bin/aimip.new" "$PREFIX/VERSION.new" "$PREFIX/site.json.new" "$PREFIX/image.ref.new" "$PREFIX/image.sha256.new"
}
trap 'cleanup_install_tmp' EXIT
if [ "$HAVE_EXISTING_SIF" = 1 ]; then
  if [ "$BUILD" = 1 ]; then
    echo "install-container: rebuilding $PREFIX/images/aimip-$VERSION.sif (--build); keeping existing image until verified"
  else
    echo "install-container: an image for $VERSION already exists in $PREFIX — verifying and reusing it (pass --build to rebuild)"
  fi
fi

# ---- site profile (staged and checked BEFORE the long image build so missing options fail immediately without touching an existing install)
python3 - "$HERE/presets/$SITE.json" "$PREFIX/site.json.new" "$PART" "$ACC" "$GRES" "$RUNROOT" "$RT" <<'PY' || die "site.json failed"
import json, sys
p = json.load(open(sys.argv[1])); part, acc, gres, rr, rt = sys.argv[3:8]
if part: p["sbatch"]["partition"] = part
if acc == "none": p["sbatch"]["account"] = ""
elif acc: p["sbatch"]["account"] = acc
if gres == "none": p["sbatch"]["gres"] = ""
elif gres: p["sbatch"]["gres"] = gres
if rr: p["run_root"] = rr
p["runtime"] = rt
bad = [k for k, v in p.get("sbatch", {}).items() if v == "CHANGE_ME"]
if bad: sys.exit(f"site preset needs --{' --'.join(bad)}")
json.dump(p, open(sys.argv[2], "w"), indent=2)
PY
SCHED=$(python3 -c "import json;print(json.load(open('$PREFIX/site.json.new'))['scheduler'])") || die "cannot read scheduler from $PREFIX/site.json.new"
RROOT=$(python3 -c "import json;print(json.load(open('$PREFIX/site.json.new'))['run_root'])") || die "cannot read run_root from $PREFIX/site.json.new"
EXTRA=$(python3 -c "import json;print(' '.join(json.load(open('$PREFIX/site.json.new')).get('extra_ro_binds',[])))") || die "cannot read extra_ro_binds from $PREFIX/site.json.new"

check_sif_version() {
  "$RTB" -s exec --containall --cleanenv --no-home "$1" python -I -B -c 'import aimip, sys; sys.exit(0 if aimip.__version__ == sys.argv[1] else 1)' "$VERSION"
}
check_sif_train() {
  "$RTB" -s exec --containall --cleanenv --no-home "$1" aimip train --help >/dev/null 2>&1
}

# ---- build
cd "$REPO" || exit 2
LOG=$PREFIX/build/build-$VERSION.log
case "$RT" in
  apptainer|singularity)
    SIF=$PREFIX/images/aimip-$VERSION.sif
    SIF_INCOMING=$SIF.incoming
    if [ "$BUILD" = 1 ]; then
      python3 "$REPO/container/gen_apptainer_def.py" "$REPO/container/Dockerfile" "$PREFIX/build/apptainer.def" "$BASE_ARG" || die "def generation failed"
      rm -rf "$PREFIX/build/ctx" && mkdir -p "$PREFIX/build/ctx" || die "cannot stage build context"
      cp -R "$REPO/pyproject.toml" "$REPO/LICENSE" "$REPO/THIRD_PARTY.md" "$REPO/THIRD_PARTY-PACKAGES.md" "$REPO/README.md" "$REPO/src" "$REPO/tests" "$REPO/docs" "$REPO/container" "$REPO/install" "$PREFIX/build/ctx/" || die "cannot copy build context"
      find "$PREFIX/build/ctx" \( -name "__pycache__" -o -name "*.pyc" -o -name ".pytest_cache" \) -exec rm -rf {} + 2>/dev/null || true
      cd "$PREFIX/build/ctx" || exit 2
      CLEAN_APPTAINER_TMP=$(mktemp -d "${TMPDIR:-/tmp}/aimip-build.XXXXXX")
      export APPTAINER_TMPDIR=$CLEAN_APPTAINER_TMP SINGULARITY_TMPDIR=$CLEAN_APPTAINER_TMP
      # Keep layer cache next to the build rather than under $HOME where HPC quotas are small.
      export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$PREFIX/build/cache} SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$PREFIX/build/cache}
      echo "install-container: building $SIF (20-40 min; log $LOG)"
      # Bound mksquashfs worker threads so shared login nodes do not hit per-user thread limits.
      rm -f "$SIF.incoming"
      nice "$RTB" build --mksquashfs-args "-processors ${AIMIP_BUILD_THREADS:-4}" "$SIF.incoming" "$PREFIX/build/apptainer.def" > "$LOG" 2>&1 \
        || { rm -f "$SIF.incoming"; tail -20 "$LOG" >&2; die "image build failed"; }
      check_sif_version "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "built image does not hold aimip-claima $VERSION"; }
      check_sif_train "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "built image does not include 'aimip train' (check out a training-enabled revision and rebuild)"; }
      mv -f "$SIF.incoming" "$SIF" || die "cannot move $SIF.incoming to $SIF"
      cd "$REPO" && rm -rf "$PREFIX/build/ctx"
      printf '%s\n' "local-build:$VERSION" > "$PREFIX/image.ref.new"
    elif [ ! -e "$SIF" ]; then
      # The published image: converted to a SIF here, no root and no compiler needed.
      CLEAN_APPTAINER_TMP=$(mktemp -d "${TMPDIR:-/tmp}/aimip-pull.XXXXXX")
      export APPTAINER_TMPDIR=$CLEAN_APPTAINER_TMP SINGULARITY_TMPDIR=$CLEAN_APPTAINER_TMP
      export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$PREFIX/build/cache} SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$PREFIX/build/cache}
      echo "install-container: fetching docker://$IMAGE_REF into $SIF (log $LOG)"
      rm -f "$SIF.incoming"
      nice "$RTB" build --mksquashfs-args "-processors ${AIMIP_BUILD_THREADS:-4}" "$SIF.incoming" "docker://$IMAGE_REF" > "$LOG" 2>&1 \
        || { rm -f "$SIF.incoming"; tail -20 "$LOG" >&2; die "could not fetch $IMAGE_REF (a private image needs '$RTB registry login docker://$REG_HOST'; or build it here with --build)"; }
      check_sif_version "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "the image $IMAGE_REF does not hold aimip-claima $VERSION (check out the matching release of this repository)"; }
      check_sif_train "$SIF.incoming" \
        || { rm -f "$SIF.incoming"; die "the image $IMAGE_REF does not include 'aimip train' (rebuild from this checkout with --build)"; }
      mv -f "$SIF.incoming" "$SIF" || die "cannot move $SIF.incoming to $SIF"
      printf '%s\n' "docker://$IMAGE_REF" > "$PREFIX/image.ref.new"
    else
      check_sif_version "$SIF" \
        || die "existing image $SIF does not hold aimip-claima $VERSION (re-run with --build to rebuild or check out the matching release)"
      check_sif_train "$SIF" \
        || die "existing image $SIF does not include 'aimip train' (re-run with --build to rebuild from this checkout)"
      if [ -f "$PREFIX/image.ref" ]; then
        cp "$PREFIX/image.ref" "$PREFIX/image.ref.new" || die "cannot stage $PREFIX/image.ref.new"
      else
        printf '%s\n' "existing-sif:$SIF" > "$PREFIX/image.ref.new"
      fi
    fi
    grep -E "AIMIP_IMAGE_OK|passed" "$LOG" 2>/dev/null | tail -2 || true
    ( cd "$PREFIX/images" && sha256_file "aimip-$VERSION.sif" | awk '{print $1}' ) > "$PREFIX/image.sha256.new" || die "cannot hash $SIF"
    mv -f "$PREFIX/image.sha256.new" "$PREFIX/image.sha256" && mv -f "$PREFIX/image.ref.new" "$PREFIX/image.ref" || die "cannot write $PREFIX/image.sha256"
    rm -f "$PREFIX/image.stat"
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
    fi
    IMG_ID=$("$RTB" image inspect --format '{{.Id}}' "$IMAGE" | sed 's/^sha256://' | tr -d '[:space:]')
    [ -n "$IMG_ID" ] || die "cannot inspect $IMAGE"
    printf '%s\n' "$IMG_ID" > "$PREFIX/image.sha256.new" || die "cannot write $PREFIX/image.sha256.new"
    mv -f "$PREFIX/image.sha256.new" "$PREFIX/image.sha256" && mv -f "$PREFIX/image.ref.new" "$PREFIX/image.ref" || die "cannot write $PREFIX/image.sha256"
    IMAGE="sha256:$IMG_ID";;
esac

# ---- the command
sed -e "s#@PREFIX@#$PREFIX#" -e "s#@RUNTIME@#$RT#" -e "s#@RUNTIME_BIN@#$RTB#" -e "s#@IMAGE@#$IMAGE#" \
    -e "s#@SCHEDULER@#$SCHED#" -e "s#@RUN_ROOT@#$RROOT#" -e "s#@EXTRA_RO@#$EXTRA#" -e "s#@UNSQUASH@#$UNSQ#" "$REPO/container/aimip-wrapper.in" > "$PREFIX/bin/aimip.new" \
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
echo "install-container: self-test"
# The self-test runs small fake executables and submits trial run directories through the wrapper. Its working directory
# must allow execution (TMPDIR may be mounted noexec) and must satisfy the wrapper's ancestry rule: no parent directory
# that is group- or world-writable without the sticky bit.
selftest_dir_ok() {  # selftest_dir_ok <existing dir>
  local d a m probe
  d=$(cd "$1" 2>/dev/null && pwd -P) || return 1
  case "$d" in *..*|*[!A-Za-z0-9._/+-]*) return 1;; esac
  a=$d
  while [ "$a" != / ]; do
    m=$(ls -ld "$a" | cut -c1-10)
    case "${m:5:1}${m:8:1}" in *w*) case "${m:9:1}" in t|T) ;; *) return 1;; esac;; esac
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
for c in "$PREFIX/build" "$SELFTEST_RUN_ROOT" "${TMPDIR:-}" /tmp; do
  [ -n "$c" ] && [ -d "$c" ] && selftest_dir_ok "$c" && { WTDIR=$(cd "$c" && pwd -P); break; }
done
[ -n "$WTDIR" ] || die "no directory for the wrapper self-test: $PREFIX/build, $SELFTEST_RUN_ROOT, \$TMPDIR and /tmp each have a group- or world-writable parent, characters the wrapper refuses, or forbid execution; rerun with TMPDIR=<a directory of your own>"
WT=$(TMPDIR=$WTDIR bash "$REPO/tests/wrapper/test_wrapper.sh" 2>&1) || { echo "$WT" | grep -E "FAIL|WRAPPER"; die "wrapper self-test failed (in $WTDIR)"; }
echo "$WT" | tail -1
"$PREFIX/bin/aimip" --version || die "self-test failed"
cat <<EOF

Installed aimip-claima (container mode) $VERSION in $PREFIX
Next:
  $PREFIX/bin/aimip setup --models all        # download checkpoints + data, verify aimip.lock (~215 GB)
                                               # or skip it: the first 'aimip run -m X' downloads only model X
  $PREFIX/bin/aimip models
  $PREFIX/bin/aimip run -m ace2-era5 --start 1979-01-01T00:00:00 --steps 1460 --submit   # then: aimip submit <dir>
  $PREFIX/bin/aimip chat                      # Gemini key or Vertex credentials: see docs/agent.md
EOF
