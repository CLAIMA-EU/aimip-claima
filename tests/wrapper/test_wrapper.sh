#!/bin/bash
# Offline tests of container/aimip-wrapper.in with fake sbatch and container runtime.
# Runs under stock /bin/bash 3.2 as well as newer bash.
set -u
H=$(cd "$(dirname "$0")/../.." && pwd)
umask 022   # before any mkdir so trial run directories are never created group-writable
W=$(mktemp -d "${TMPDIR:-/tmp}/aimip-wtest.XXXXXX") || exit 2
case "$W" in */aimip-wtest.*) ;; *) echo "bad tmp dir $W"; exit 2;; esac
trap 'case "$W" in */aimip-wtest.*) rm -rf "$W";; esac' EXIT
P=$W/pre.v1; mkdir -p "$P/bin" "$W/fakebin" "$W/runs" "$W/home"
cat > "$W/fakebin/sbatch" <<'S'
#!/bin/bash
echo "$@" >> "$FAKE_LOG"; cat "${@: -1}" > "$FAKE_LOG.script"; echo 4242
S
cat > "$W/fakebin/fakert" <<'S'
#!/bin/bash
printf '%s\n' "$@" > "$FAKE_LOG.argv"; env > "$FAKE_LOG.env"; echo FAKERT_OK
S
chmod +x "$W/fakebin/sbatch" "$W/fakebin/fakert"
printf 'INITIAL_SIF_IMAGE' > "$P/img.sif"
if command -v sha256sum >/dev/null 2>&1; then sha256sum "$P/img.sif" | awk '{print $1}' > "$P/image.sha256"; else shasum -a 256 "$P/img.sif" | awk '{print $1}' > "$P/image.sha256"; fi
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" "$H/container/aimip-wrapper.in" > "$P/bin/aimip"; chmod +x "$P/bin/aimip"
export PATH=$W/fakebin:$PATH FAKE_LOG=$W/log HOME=$W/home
pass=0; fail=0
ok()  { pass=$((pass+1)); echo "ok   $1"; }
bad() { fail=$((fail+1)); echo "FAIL $1"; }
mkjob() {  # mkjob <dir> <line1> <line2> <body...>
  local d=$1; shift; mkdir -p "$d"; rm -f "$d/slurm.jobid"; printf '%s\n' "$@" > "$d/job.sbatch"; }
ex() { echo "\"$P/bin/aimip\" exec-fme \"$W/runs/$1\""; }
umask 022
expect_submit() {  # expect_submit <name> <0|1> <dir>
  out=$("$P/bin/aimip" submit "$3" 2>&1); rc=$?
  if [ "$2" = 0 ] && [ $rc = 0 ]; then ok "$1"; elif [ "$2" = 1 ] && [ $rc != 0 ]; then ok "$1 (refused: ${out#aimip: })"; else bad "$1 rc=$rc out=$out"; fi; }
mkjob "$W/runs/r1" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --job-name=aimip-x' '#SBATCH --time=00:20:00' '#SBATCH --output='"$W/runs/r1"'/slurm-%j.out' '' 'set -euo pipefail' '' "$(ex r1)"
expect_submit "generated script is accepted" 0 "$W/runs/r1"
mkjob "$W/runs/r1h" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --cpus-per-task=32' '#SBATCH --hint=nomultithread' '#SBATCH --output='"$W/runs/r1h"'/slurm-%j.out' '' 'set -euo pipefail' '' "$(ex r1h)"
expect_submit "#SBATCH --hint=nomultithread accepted" 0 "$W/runs/r1h"
mkjob "$W/runs/r1m" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --hint=multithread' "$(ex r1m)"
expect_submit "any other #SBATCH --hint refused" 1 "$W/runs/r1m"
mkjob "$W/runs/r1eq" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --partition' "$(ex r1eq)"
expect_submit "#SBATCH key without = refused" 1 "$W/runs/r1eq"
mkjob "$W/runs/r2" '#!/usr/bin/env -S python3 -c print(314159)' '# aimip-generated v1' "$(ex r2)"
expect_submit "arbitrary shebang refused" 1 "$W/runs/r2"
mkjob "$W/runs/r3" '#!/bin/bash' '# aimip-generated v1' "\"$W/preXv1/bin/aimip\" exec-fme \"$W/runs/r3\""
expect_submit "regex-metachar prefix (pre.v1 vs preXv1) refused" 1 "$W/runs/r3"
mkjob "$W/runs/r4" '#!/bin/bash' '# aimip-generated v1' 'set -euo pipefail'
expect_submit "no exec line refused" 1 "$W/runs/r4"
mkjob "$W/runs/r5" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --wrap=id' "$(ex r5)"
expect_submit "#SBATCH --wrap refused" 1 "$W/runs/r5"
mkjob "$W/runs/r6" '#!/bin/bash' '# aimip-generated v1' "$(ex r6); id"
expect_submit "trailing command refused" 1 "$W/runs/r6"
mkjob "$W/runs/r7" '#!/bin/bash' '# aimip-generated v1' "\"$P/bin/aimip\" exec-fme \"$W/runs/../etc\""
expect_submit "dot-dot path refused" 1 "$W/runs/r7"
mkjob "$W/runs/r8" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --export=ALL' "$(ex r8)"
expect_submit "#SBATCH --export refused" 1 "$W/runs/r8"
# Run directory user check, permissions, and log/exec containment
mkjob "$W/runs/r10" '#!/bin/bash' '# aimip-generated v1' "$(ex r1)"
expect_submit "exec target outside the run dir refused" 1 "$W/runs/r10"
mkjob "$W/runs/r11" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --output=/tmp/x-%j.out' "$(ex r11)"
expect_submit "slurm log outside the run dir refused" 1 "$W/runs/r11"
mkdir -p "$W/outside_logs"
mkjob "$W/runs/r11a" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --output='"$W/runs/r11a"'/logs/slurm-%j.out' "$(ex r11a)"; ln -s "$W/outside_logs" "$W/runs/r11a/logs"
expect_submit "slurm log through escaping directory symlink refused" 1 "$W/runs/r11a"
mkjob "$W/runs/r11b" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --error='"$W/runs/r11b"'/slurm-%j.err' "$(ex r11b)"; ln -s "$W/outside_logs/victim.err" "$W/runs/r11b/slurm-%j.err"
expect_submit "symlinked slurm log file refused" 1 "$W/runs/r11b"
mkjob "$W/runs/r11c" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --output='"$W/runs/r11c"'/sub/slurm-%j.out' "$(ex r11c)"; mkdir -p "$W/runs/r11c/sub"
expect_submit "nested slurm log subdirectory refused" 1 "$W/runs/r11c"
mkjob "$W/runs/r11d" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --job-name=escape' '#SBATCH --output='"$W/runs/r11d"'/%x.out' "$(ex r11d)"; ln -s "$W/outside_logs/victim_x.out" "$W/runs/r11d/escape.out"
expect_submit "unsupported slurm %x log substitution refused" 1 "$W/runs/r11d"
mkjob "$W/runs/r11e" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --output='"$W/runs/r11e"'/slurm-%j.out' "$(ex r11e)"; ln -s "$W/outside_logs/victim_123.out" "$W/runs/r11e/slurm-123.out"
expect_submit "expanded slurm-%j.out symlink destination refused" 1 "$W/runs/r11e"
mkjob "$W/runs/r11f" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --output='"$W/runs/r11f"'/plain.out' "$(ex r11f)"
expect_submit "plain slurm log filename accepted" 0 "$W/runs/r11f"
mkjob "$W/runs/r12" '#!/bin/bash' '# aimip-generated v1' "$(ex r12)"; chmod g+w "$W/runs/r12"
expect_submit "group-writable run dir refused" 1 "$W/runs/r12"
mkjob "$W/runs/r13" '#!/bin/bash' '# aimip-generated v1' "$(ex r13)"; ln -s "$W/runs/r13" "$W/runs/r13link"
expect_submit "symlinked run dir refused" 1 "$W/runs/r13link"
mkjob "$W/runs/r14" '#!/bin/bash' '# aimip-generated v1' "$(ex r14)"; ln -s "$W/victim" "$W/runs/r14/slurm.jobid"
expect_submit "symlinked slurm.jobid refused (no write through it)" 1 "$W/runs/r14"
[ -e "$W/victim" ] && bad "wrote through the symlink" || ok "nothing written through the symlink"
mkjob "$W/runs/r15/spin" '#!/bin/bash' '# aimip-generated v1' "$(ex r15/spin/0)" "$(ex r15/spin/1)"
expect_submit "spin script with member exec lines accepted" 0 "$W/runs/r15/spin"
mkjob "$W/runs/r16" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --output='"$W/runs/r16"'/../../x-%j.out' "$(ex r16)"
expect_submit "#SBATCH value with .. refused" 1 "$W/runs/r16"
mkdir -p "$W/runs/r17"; chmod g+w "$W/runs/r17"
"$P/bin/aimip" exec-fme "$W/runs/r17" >/dev/null 2>&1 && bad "exec-fme ran in a group-writable dir" || ok "exec-fme refuses a group-writable run dir at job time"
AIMIP_GEMINI_KEY_FILE=$W/nokey "$P/bin/aimip" chat >/dev/null 2>&1 && bad "missing key file accepted" || ok "missing key file refused"
AIMIP_GEMINI_VERTEX_TOKEN_FILE=$W/notoken "$P/bin/aimip" chat >/dev/null 2>&1 && bad "missing Vertex token file accepted" || ok "missing Vertex token file refused"
( umask 002; "$P/bin/aimip" --version >/dev/null 2>&1 )
grep -q "^umask g-w,o-w" "$P/bin/aimip" && ok "wrapper sets umask g-w,o-w" || bad "no umask in wrapper"
mkjob "$W/runs/r18" '#!/bin/bash' '# aimip-generated v1' "$(ex r18)"; echo "x: 1" > "$W/runs/r18/config.yaml"; chmod 0666 "$W/runs/r18/config.yaml"
expect_submit "0755 run dir with a 0666 config.yaml refused" 1 "$W/runs/r18"
mkdir -p "$W/open/sub"; chmod 0777 "$W/open"; mkjob "$W/open/sub/r19" '#!/bin/bash' '# aimip-generated v1' "\"$P/bin/aimip\" exec-fme \"$W/open/sub/r19\""
expect_submit "world-writable parent without sticky bit refused" 1 "$W/open/sub/r19"
chmod 1777 "$W/open"
expect_submit "world-writable parent WITH sticky bit accepted" 0 "$W/open/sub/r19"
mkdir -p "$W/shared/sub"; chmod 0777 "$W/shared"; ln -s "$W/shared/sub" "$W/runs/alias"
mkjob "$W/runs/alias/r20" '#!/bin/bash' '# aimip-generated v1' "\"$P/bin/aimip\" exec-fme \"$W/runs/alias/r20\""
expect_submit "caller-owned alias into a 0777 parent refused (physical ancestry)" 1 "$W/runs/alias/r20"
# sbatch receives the validated private copy rather than a mutable path inside the run directory
mkjob "$W/runs/r9" '#!/bin/bash' '# aimip-generated v1' "$(ex r9)"; : > "$FAKE_LOG"
"$P/bin/aimip" submit "$W/runs/r9" >/dev/null 2>&1
case "$(tail -1 "$FAKE_LOG")" in *"$W/runs/"*) bad "sbatch got a run-dir path";; *aimip-submit.*/job.sbatch*) ok "sbatch got the private copy";; *) bad "unexpected sbatch arg: $(tail -1 "$FAKE_LOG")";; esac
cmp -s "$FAKE_LOG.script" "$W/runs/r9/job.sbatch" && ok "copy content equals the checked script" || bad "copy differs"
# Credentials are never passed in argv, and only `chat` forwards them
GEMINI_API_KEY=SYNTHETIC_SECRET_123 "$P/bin/aimip" models >/dev/null 2>&1
grep -q SYNTHETIC_SECRET_123 "$FAKE_LOG.argv" && bad "key in argv (models)" || ok "key not in argv (models)"
grep -qE "^(APPTAINERENV|SINGULARITYENV)_GEMINI_API_KEY=" "$FAKE_LOG.env" && bad "key forwarded to a non-chat command" || ok "key not forwarded to non-chat command (only APPTAINERENV_ crosses --cleanenv)"
GEMINI_API_KEY=SYNTHETIC_SECRET_123 "$P/bin/aimip" chat >/dev/null 2>&1
grep -q SYNTHETIC_SECRET_123 "$FAKE_LOG.argv" && bad "key in argv (chat)" || ok "key not in argv (chat)"
grep -q "^APPTAINERENV_GEMINI_API_KEY=SYNTHETIC_SECRET_123" "$FAKE_LOG.env" && ok "chat gets the key via APPTAINERENV_" || bad "chat did not get the key"
# Empty arrays under set -u (bash 3.2)
"$P/bin/aimip" --version >/dev/null 2>&1 && ok "--version with no arrays filled" || bad "--version failed under $BASH_VERSION"
# --unsquash only on GPU calls when the installer wrote UNSQUASH=1 (its default on aarch64 hosts), or when APPTAINER_UNSQUASH=1
"$P/bin/aimip" models >/dev/null 2>&1
grep -qx -- "--unsquash" "$FAKE_LOG.argv" && bad "--unsquash passed without UNSQUASH=1" || ok "no --unsquash unless UNSQUASH=1"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#1#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-unsq"
chmod +x "$P/bin/aimip-unsq"; rm -f "$FAKE_LOG.argv"
"$P/bin/aimip-unsq" models >/dev/null 2>&1
grep -qx -- "--unsquash" "$FAKE_LOG.argv" && bad "UNSQUASH=1 passed --unsquash on CPU models call" || ok "UNSQUASH=1 skips --unsquash on CPU metadata calls"
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip-unsq" exec-fme "$W/runs/r1" >/dev/null 2>&1
[ "$(sed -n 2p "$FAKE_LOG.argv" 2>/dev/null)" = exec ] && [ "$(sed -n 3p "$FAKE_LOG.argv" 2>/dev/null)" = --unsquash ] \
  && ok "UNSQUASH=1 runs exec-fme with exec --unsquash" || bad "UNSQUASH=1 did not pass --unsquash on exec-fme"
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip-unsq" run ace2-era5 --local >/dev/null 2>&1
[ "$(sed -n 2p "$FAKE_LOG.argv" 2>/dev/null)" = exec ] && [ "$(sed -n 3p "$FAKE_LOG.argv" 2>/dev/null)" = --unsquash ] \
  && ok "UNSQUASH=1 runs run --local with exec --unsquash" || bad "UNSQUASH=1 did not pass --unsquash on run --local"
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip-unsq" train parity ace2-era5 >/dev/null 2>&1
[ "$(sed -n 2p "$FAKE_LOG.argv" 2>/dev/null)" = exec ] && [ "$(sed -n 3p "$FAKE_LOG.argv" 2>/dev/null)" = --unsquash ] \
  && ok "UNSQUASH=1 runs GPU train parity with exec --unsquash" || bad "UNSQUASH=1 did not pass --unsquash on GPU train parity"
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip-unsq" train parity --gpus 1 --updates 5 ace2-era5 >/dev/null 2>&1
[ "$(sed -n 2p "$FAKE_LOG.argv" 2>/dev/null)" = exec ] && [ "$(sed -n 3p "$FAKE_LOG.argv" 2>/dev/null)" = --unsquash ] \
  && ok "UNSQUASH=1 runs GPU train parity (options before model) with exec --unsquash" || bad "UNSQUASH=1 missed --unsquash on train parity with leading options"
for par_fast in "--help" "--list" "ace2-era5 --plan-only" "ace2-era5 --fetch-reference" ""; do
  rm -f "$FAKE_LOG.argv"
  # shellcheck disable=SC2086
  "$P/bin/aimip-unsq" train parity $par_fast >/dev/null 2>&1
  if grep -qx -- "--unsquash" "$FAKE_LOG.argv"; then
    bad "UNSQUASH=1 passed --unsquash on fast-path 'train parity $par_fast'"
  else
    ok "UNSQUASH=1 skips --unsquash on fast-path 'train parity ${par_fast:-<no-args>}'"
  fi
done
rm -f "$FAKE_LOG.argv"
APPTAINER_UNSQUASH=1 "$P/bin/aimip" models >/dev/null 2>&1
[ "$(sed -n 2p "$FAKE_LOG.argv" 2>/dev/null)" = exec ] && [ "$(sed -n 3p "$FAKE_LOG.argv" 2>/dev/null)" = --unsquash ] \
  && ok "APPTAINER_UNSQUASH=1 forces --unsquash" || bad "APPTAINER_UNSQUASH=1 did not force --unsquash"
# Apptainer --env values must never contain commas (apptainer splits --env KEY=VAL on commas)
mkdir -p "$W/docbin"
for ucmd in id mkdir head tr cut dirname ls awk sed sha256sum shasum; do
  upath=$(command -v "$ucmd" 2>/dev/null || true)
  [ -n "$upath" ] && ln -s "$upath" "$W/docbin/$ucmd"
done
printf '#!/bin/bash\nexit 0\n' > "$W/docbin/sbatch"
printf '#!/bin/bash\necho "GPU 0: NVIDIA A100-SXM4-80GB, UUID: GPU-1234"\n' > "$W/docbin/nvidia-smi"
chmod +x "$W/docbin/sbatch" "$W/docbin/nvidia-smi"
PATH="$W/docbin" OMP_NUM_THREADS="8,16" "$P/bin/aimip" doctor >/dev/null 2>&1
grep -q "^AIMIP_HOST_SLURM_MISSING=squeue; sacct; scancel$" "$FAKE_LOG.argv" && ok "doctor missing slurm tools separated by '; '" || bad "unexpected AIMIP_HOST_SLURM_MISSING in argv"
awk 'prev=="--env" && index($0,",")>0 {found=1} {prev=$0} END {exit found}' "$FAKE_LOG.argv" && ok "no commas in any apptainer --env argument" || bad "comma leaked into apptainer --env argument"
# Installer: choice of the self-test directory (install-container.sh selftest_dir_ok / expand_run_root)
if [ -f "$H/install/install-container.sh" ]; then
  sed -n -e '/^selftest_dir_ok() {/,/^}/p' -e '/^expand_run_root() {/,/^}/p' "$H/install/install-container.sh" > "$W/selftest_fns.sh"
  . "$W/selftest_fns.sh"
  mkdir -p "$W/sel/plain" "$W/sel/with space" "$W/sel/gw/child"; chmod 777 "$W/sel/gw"
  selftest_dir_ok "$W/sel/plain" && ok "self-test dir: plain private dir accepted" || bad "self-test dir: plain dir refused"
  selftest_dir_ok "$W/sel/with space" && bad "self-test dir: path with a space accepted" || ok "self-test dir: path the wrapper refuses is skipped"
  selftest_dir_ok "$W/sel/gw/child" && bad "self-test dir: world-writable parent accepted" || ok "self-test dir: world-writable parent without sticky refused"
  chmod 755 "$W/sel/gw"
  u=$(id -un)
  [ "$(expand_run_root '/scratch/${U1}/${USER}/aimip-runs')" = "/scratch/${u:0:1}/$u/aimip-runs" ] && [ "$(expand_run_root '${HOME}/aimip-runs')" = "$HOME/aimip-runs" ] \
    && ok "self-test dir: run-root templates expanded like the wrapper" || bad "self-test dir: run-root template not expanded"
fi
# Wrapper `ui` and `ls` refresh `sacct.txt` in one batched `sacct` call for active runs and skip finished/terminal runs
mkdir -p "$W/uiruns/ui_1_to" "$W/uiruns/ui_2_can" "$W/uiruns/ui_3_done"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/uiruns#" -e "s#@EXTRA_RO@##" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-ui"
chmod +x "$P/bin/aimip-ui"
echo 9101 > "$W/uiruns/ui_1_to/slurm.jobid"; echo "9101|RUNNING|00:01:00|0:0" > "$W/uiruns/ui_1_to/sacct.txt"
echo 9102 > "$W/uiruns/ui_2_can/slurm.jobid"
echo 9103 > "$W/uiruns/ui_3_done/slurm.jobid"; printf '{"finished":"2026-11-16T00:00:00Z","rc":0}\n' > "$W/uiruns/ui_3_done/aimip-manifest.json"
cat > "$W/fakebin/sacct" <<'S'
#!/bin/bash
printf '%s\n' "$*" >> "$FAKE_LOG.sacct"
printf '9101|TIMEOUT|04:00:00|0:15\n9102|CANCELLED by 1000|00:02:10|0:15\n9103|COMPLETED|00:01:00|0:0\n'
S
chmod +x "$W/fakebin/sacct"
rm -f "$FAKE_LOG.sacct"
AIMIP_WRAPPER_SACCT_INTERVAL=0 "$P/bin/aimip-ui" ui >/dev/null 2>&1
[ -f "$FAKE_LOG.sacct" ] && [ "$(wc -l < "$FAKE_LOG.sacct" | tr -d ' ')" = "1" ] && ok "ui refreshes active runs in a single batched sacct call" || bad "ui sacct call count unexpected"
grep -q -- "-j 9101,9102 " "$FAKE_LOG.sacct" && ! grep -q "9103" "$FAKE_LOG.sacct" && ok "ui sacct batch queries active job IDs and skips finished manifest runs" || bad "unexpected job list in ui sacct batch"
grep -q "^9101|TIMEOUT|" "$W/uiruns/ui_1_to/sacct.txt" && ok "ui updates sacct.txt from RUNNING to TIMEOUT" || bad "ui did not update ui_1_to/sacct.txt"
grep -q "^9102|CANCELLED" "$W/uiruns/ui_2_can/sacct.txt" && ok "ui writes CANCELLED state to sacct.txt" || bad "ui did not write ui_2_can/sacct.txt"
"$P/bin/aimip-ui" ls >/dev/null 2>&1
[ "$(wc -l < "$FAKE_LOG.sacct" | tr -d ' ')" = "1" ] && ok "ls skips sacct once all runs are finished or terminal" || bad "ls queried sacct for terminal runs"
# Wrapper option-before-positional (`logs -f`), `approve` rw data mode, `--config` mount, and SIF/Docker image integrity
echo 9104 > "$W/uiruns/ui_4_follow/slurm.jobid" 2>/dev/null || { mkdir -p "$W/uiruns/ui_4_follow"; echo 9104 > "$W/uiruns/ui_4_follow/slurm.jobid"; }
cat > "$W/fakebin/sacct" <<'S'
#!/bin/bash
printf '9104|RUNNING|00:00:30|0:0\n'
S
chmod +x "$W/fakebin/sacct"
AIMIP_WRAPPER_SACCT_INTERVAL=0 "$P/bin/aimip-ui" logs -f ui_4_follow >/dev/null 2>&1
[ -f "$W/uiruns/ui_4_follow/sacct.txt" ] && ok "logs -f <name> refreshes sacct.txt when option precedes target" || bad "logs -f <name> missed sacct.txt"
mkdir -p "$P/data"
"$P/bin/aimip" approve deadbeef >/dev/null 2>&1
grep -q "^AIMIP_DATA_MODE=rw$" "$FAKE_LOG.argv" && ok "approve mounts writable data directory as rw" || bad "approve did not set AIMIP_DATA_MODE=rw"
mkdir -p "$W/cfgdir"; echo "model: ace2-era5" > "$W/cfgdir/exp.yaml"
( cd "$W/cfgdir" && "$P/bin/aimip" plan --config exp.yaml >/dev/null 2>&1 )
grep -q "^$W/cfgdir/exp.yaml:$W/cfgdir/exp.yaml:ro$" "$FAKE_LOG.argv" && ok "relative --config resolved and mounted :ro" || bad "relative --config not mounted :ro"
printf 'SIF_BYTES_ONE' > "$P/img.sif"
if command -v sha256sum >/dev/null 2>&1; then sha256sum "$P/img.sif" | awk '{print $1}' > "$P/image.sha256"; else shasum -a 256 "$P/img.sif" | awk '{print $1}' > "$P/image.sha256"; fi
ls -ln "$P/img.sif" 2>/dev/null | awk '{print $5"|"$6"|"$7"|"$8}' > "$P/image.stat"
cp -p "$P/img.sif" "$W/sif.ref"
mkdir -p "$W/runs/r_sif_ok"
"$P/bin/aimip" exec-fme "$W/runs/r_sif_ok" >/dev/null 2>&1 && ok "matching SIF sha256 accepted on exec-fme" || bad "matching SIF sha256 refused"
"$P/bin/aimip" run ace2-era5 --start 1979-01-01 --steps 1 --local >/dev/null 2>&1 && ok "matching SIF sha256 accepted on run --local" || bad "matching SIF sha256 refused on run --local"
printf 'SIF_BYTES_TWO' > "$P/img.sif"
touch -r "$W/sif.ref" "$P/img.sif" 2>/dev/null || true
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip" exec-fme "$W/runs/r_sif_ok" >/dev/null 2>&1 && bad "replaced SIF accepted on exec-fme" || ok "replaced SIF refused on exec-fme"
"$P/bin/aimip" run ace2-era5 --start 1979-01-01 --steps 1 --local >/dev/null 2>&1 && bad "same-size/mtime replaced SIF accepted on run --local" || ok "same-size/mtime replaced SIF refused on run --local despite image.stat"
[ ! -e "$FAKE_LOG.argv" ] && ok "runtime never called on replaced SIF" || bad "runtime was called on replaced SIF"
printf 'SIF_BYTES_ONE' > "$P/img.sif"
rm -f "$P/image.sha256" "$FAKE_LOG.argv"
"$P/bin/aimip" run ace2-era5 --start 1979-01-01 --steps 1 --local >/dev/null 2>&1 && bad "missing image.sha256 accepted on run --local" || ok "missing image.sha256 refused on run --local"
[ ! -e "$FAKE_LOG.argv" ] && ok "runtime never called when image.sha256 is missing" || bad "runtime called when image.sha256 missing"
# Local detached submit fails closed when neither setsid nor python3 is available
if command -v sha256sum >/dev/null 2>&1; then sha256sum "$P/img.sif" | awk '{print $1}' > "$P/image.sha256"; else shasum -a 256 "$P/img.sif" | awk '{print $1}' > "$P/image.sha256"; fi
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#none#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-local"
chmod +x "$P/bin/aimip-local"
mkdir -p "$W/nosesbin"
for ucmd in bash id mkdir head tr cut dirname ls awk sed sha256sum shasum mktemp cat chmod mv rm rmdir basename sleep; do
  upath=$(command -v "$ucmd" 2>/dev/null || true)
  [ -n "$upath" ] && ln -s "$upath" "$W/nosesbin/$ucmd"
done
mkdir -p "$W/runs/r_noses"
printf '#!/bin/bash\n# aimip-generated v1\n\nset -euo pipefail\n"%s/bin/aimip" exec-fme "%s/runs/r_noses"\n' "$P" "$W" > "$W/runs/r_noses/job.sbatch"
noses_err=$(PATH="$W/nosesbin" "$P/bin/aimip-local" submit "$W/runs/r_noses" 2>&1); noses_rc=$?
if [ $noses_rc != 0 ] && case "$noses_err" in *"setsid or python3"*) true;; *) false;; esac; then
  ok "local submit fails closed without setsid/python3"
else
  bad "local submit without setsid/python3 rc=$noses_rc err=$noses_err"
fi
[ ! -e "$W/runs/r_noses/local.pid" ] && ok "no local.pid written when session launcher is missing" || bad "local.pid written despite missing session launcher"
# Direct access to the image: container-cmd prints the command and runs nothing; container-shell opens a shell
rm -f "$FAKE_LOG.argv"
cc_out=$("$P/bin/aimip" container-cmd models --json 2>&1); cc_rc=$?
case "$cc_out" in *"fakert -s exec"*" --nv "*"img.sif python -B -m aimip models --json"*) cc_ok=1;; *) cc_ok=0;; esac
[ $cc_rc = 0 ] && [ $cc_ok = 1 ] && ok "container-cmd prints the container command" || bad "container-cmd rc=$cc_rc out=$cc_out"
case "$cc_out" in *"AIMIP_DATA="*) ok "container-cmd shows the environment";; *) bad "container-cmd without AIMIP_DATA";; esac
[ ! -e "$FAKE_LOG.argv" ] && ok "container-cmd runs nothing" || bad "container-cmd ran the runtime"
for hc in submit cancel watch status logs ls chat ui; do
  "$P/bin/aimip" container-cmd $hc x >/dev/null 2>&1 && bad "container-cmd $hc accepted" || ok "container-cmd refuses $hc"
done
mkdir -p "$W/runs/r_train_cc"
printf '#!/bin/bash\n# aimip-train-generated v1\nexec "%s/bin/aimip" exec-train "%s/runs/r_train_cc"\n' "$P" "$W" > "$W/runs/r_train_cc/train.sbatch"
: > "$FAKE_LOG"
rm -f "$FAKE_LOG.argv"
cc_ts_out=$("$P/bin/aimip" container-cmd train submit "$W/runs/r_train_cc" 2>&1); cc_ts_rc=$?
[ $cc_ts_rc != 0 ] && ok "container-cmd refuses train submit" || bad "container-cmd train submit accepted (rc=$cc_ts_rc out=$cc_ts_out)"
[ ! -s "$FAKE_LOG" ] && ok "container-cmd train submit never called sbatch" || bad "container-cmd train submit called sbatch"
[ ! -e "$FAKE_LOG.argv" ] && ok "container-cmd train submit never called runtime" || bad "container-cmd train submit called runtime"
GEMINI_API_KEY=SYNTHETIC_SECRET_123 "$P/bin/aimip" container-cmd models 2>&1 | grep -q SYNTHETIC_SECRET_123 && bad "container-cmd printed a key" || ok "container-cmd prints no key"
rm -f "$FAKE_LOG.argv"; "$P/bin/aimip" container-shell </dev/null >/dev/null 2>&1
[ "$(sed -n 2p "$FAKE_LOG.argv" 2>/dev/null)" = shell ] && grep -qx -- "$P/img.sif" "$FAKE_LOG.argv" && grep -qx -- "$P/data:$P/data:rw" "$FAKE_LOG.argv" && ok "container-shell opens a shell in the image with writable data mount" || bad "container-shell argv: $(tr '\n' ' ' < "$FAKE_LOG.argv" 2>/dev/null)"
"$P/bin/aimip" container-shell extra >/dev/null 2>&1 && bad "container-shell accepted arguments" || ok "container-shell takes no arguments"
# exec-train binds per-run <rundir>/tmp (0700) to /tmp and passes TMPDIR=/tmp, AIMIP_HOME=<prefix>, AIMIP_IMAGE_SHA=<64 hex>; non-train commands do not bind /tmp
EXP_IMG_SHA=$(tr -d '[:space:]' < "$P/image.sha256")
if [ "${#EXP_IMG_SHA}" = 64 ] && case "$EXP_IMG_SHA" in *[!0-9a-f]*) false;; *) true;; esac; then
  ok "image.sha256 holds 64 lowercase hex digest"
else
  bad "image.sha256 invalid digest '$EXP_IMG_SHA'"
fi
mkdir -p "$W/runs/r_train_tmp"
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip" exec-train "$W/runs/r_train_tmp/" >/dev/null 2>&1
[ -d "$W/runs/r_train_tmp/tmp" ] && [ ! -L "$W/runs/r_train_tmp/tmp" ] && [ "$(ls -ld "$W/runs/r_train_tmp/tmp" | cut -c1-10)" = "drwx------" ] \
  && ok "exec-train creates 0700 <rundir>/tmp" || bad "exec-train <rundir>/tmp missing or wrong mode"
awk -v want="$W/runs/r_train_tmp/tmp:/tmp:rw" 'BEGIN {rc=1} prev=="-B" && $0==want {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train (apptainer) binds <rundir>/tmp:/tmp:rw" || bad "exec-train (apptainer) missing -B <rundir>/tmp:/tmp:rw"
awk 'BEGIN {rc=1} prev=="--env" && $0=="TMPDIR=/tmp" {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train (apptainer) sets TMPDIR=/tmp" || bad "exec-train (apptainer) missing --env TMPDIR=/tmp"
awk -v want="AIMIP_HOME=$P" 'BEGIN {rc=1} prev=="--env" && $0==want {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train (apptainer) sets AIMIP_HOME=<prefix>" || bad "exec-train (apptainer) missing --env AIMIP_HOME=$P"
GOT_IMG_SHA=$(awk 'prev=="--env" && index($0,"AIMIP_IMAGE_SHA=")==1 {print substr($0,17); exit} {prev=$0}' "$FAKE_LOG.argv")
if [ "${#GOT_IMG_SHA}" = 64 ] && case "$GOT_IMG_SHA" in *[!0-9a-f]*) false;; *) true;; esac && [ "$GOT_IMG_SHA" = "$EXP_IMG_SHA" ]; then
  ok "exec-train (apptainer) sets AIMIP_IMAGE_SHA=<64 hex> matching image.sha256"
else
  bad "exec-train (apptainer) AIMIP_IMAGE_SHA='$GOT_IMG_SHA' expected '$EXP_IMG_SHA'"
fi
mkdir -p "$W/runs/r_train_tmplink" "$W/victim_tmp"
ln -s "$W/victim_tmp" "$W/runs/r_train_tmplink/tmp"
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip" exec-train "$W/runs/r_train_tmplink" >/dev/null 2>&1 && bad "exec-train accepted symlinked <rundir>/tmp" || ok "exec-train refuses symlinked <rundir>/tmp"
[ ! -e "$FAKE_LOG.argv" ] && ok "runtime never called on symlinked <rundir>/tmp" || bad "runtime called on symlinked <rundir>/tmp"
cat > "$W/fakebin/fakedocker" <<'S'
#!/bin/bash
if [ "${1:-}" = "image" ] && [ "${2:-}" = "inspect" ]; then
  cat "$FAKE_DOCKER_SHA"
  exit 0
fi
printf '%s\n' "$@" > "$FAKE_LOG.argv"; env > "$FAKE_LOG.env"; echo FAKEDOCKER_OK
S
chmod +x "$W/fakebin/fakedocker"
DK_SHA=$(awk 'NF{print $1; exit}' "$P/image.sha256")
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#docker#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakedocker#" -e "s#@IMAGE@#sha256:$DK_SHA#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-docker"
chmod +x "$P/bin/aimip-docker"
rm -f "$FAKE_LOG.argv"
FAKE_DOCKER_SHA="$P/image.sha256" "$P/bin/aimip-docker" exec-train "$W/runs/r_train_tmp" >/dev/null 2>&1
awk -v want="$W/runs/r_train_tmp/tmp:/tmp:rw" 'BEGIN {rc=1} prev=="-v" && $0==want {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train (docker) binds -v <rundir>/tmp:/tmp:rw" || bad "exec-train (docker) missing -v <rundir>/tmp:/tmp:rw"
awk 'BEGIN {rc=1} prev=="-e" && $0=="TMPDIR=/tmp" {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train (docker) sets -e TMPDIR=/tmp" || bad "exec-train (docker) missing -e TMPDIR=/tmp"
awk -v want="AIMIP_HOME=$P" 'BEGIN {rc=1} prev=="-e" && $0==want {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train (docker) sets -e AIMIP_HOME=<prefix>" || bad "exec-train (docker) missing -e AIMIP_HOME=$P"
awk -v want="AIMIP_IMAGE_SHA=$EXP_IMG_SHA" 'BEGIN {rc=1} prev=="-e" && $0==want {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train (docker) sets -e AIMIP_IMAGE_SHA=<64 hex> matching image.sha256" || bad "exec-train (docker) missing -e AIMIP_IMAGE_SHA=$EXP_IMG_SHA"
for nt_label in exec-fme models train-status; do
  rm -f "$FAKE_LOG.argv"
  case "$nt_label" in
    exec-fme) "$P/bin/aimip" exec-fme "$W/runs/r_sif_ok" >/dev/null 2>&1 ;;
    models) "$P/bin/aimip" models >/dev/null 2>&1 ;;
    train-status) "$P/bin/aimip" train status "$W/runs/r_train_tmp" >/dev/null 2>&1 ;;
  esac
  if grep -q ':/tmp:' "$FAKE_LOG.argv" || grep -qx 'TMPDIR=/tmp' "$FAKE_LOG.argv"; then
    bad "$nt_label bound /tmp or set TMPDIR=/tmp"
  else
    ok "$nt_label does not bind /tmp or set TMPDIR=/tmp"
  fi
done
# train parity <model> --fetch-reference mounts $DATA rw (and only that form); all other train forms mount $DATA ro
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip" train parity cbottle-3d --fetch-reference >/dev/null 2>&1
if grep -qx "$P/data:$P/data:rw" "$FAKE_LOG.argv" && ! grep -qx "$P/data:$P/data:ro" "$FAKE_LOG.argv" && grep -qx "AIMIP_DATA_MODE=rw" "$FAKE_LOG.argv"; then
  ok "train parity <model> --fetch-reference (apptainer) mounts data :rw"
else
  bad "train parity <model> --fetch-reference (apptainer) did not mount data :rw exclusively"
fi
rm -f "$FAKE_LOG.argv"
FAKE_DOCKER_SHA="$P/image.sha256" "$P/bin/aimip-docker" train parity cbottle-3d --fetch-reference >/dev/null 2>&1
if grep -qx "$P/data:$P/data:rw" "$FAKE_LOG.argv" && ! grep -qx "$P/data:$P/data:ro" "$FAKE_LOG.argv" && grep -qx "AIMIP_DATA_MODE=rw" "$FAKE_LOG.argv"; then
  ok "train parity <model> --fetch-reference (docker) mounts data :rw"
else
  bad "train parity <model> --fetch-reference (docker) did not mount data :rw exclusively"
fi
for ro_train in "parity cbottle-3d" "parity --list" "parity cbottle-3d --plan-only" "parity --fetch-reference" "smoke new cbottle-3d --out $W/runs/r_ro_smk" "status $W/runs/r_train_tmp"; do
  rm -f "$FAKE_LOG.argv"
  # shellcheck disable=SC2086
  "$P/bin/aimip" train $ro_train >/dev/null 2>&1
  if grep -qx "$P/data:$P/data:ro" "$FAKE_LOG.argv" && ! grep -qx "$P/data:$P/data:rw" "$FAKE_LOG.argv" && grep -qx "AIMIP_DATA_MODE=ro" "$FAKE_LOG.argv"; then
    ok "train $ro_train keeps data :ro"
  else
    bad "train $ro_train mounted data :rw"
  fi
done
# setgid 2775 HPC project parent above $RUN_ROOT is refused by default, accepted only with ALLOW_GROUP_PARENTS=1, while 2775 inside $RUN_ROOT and plain 0775 parent stay refused
mkdir -p "$W/gpfs_proj/alice/runs" "$W/plain_0775/alice/runs"
chgrp "$(id -gn)" "$W/gpfs_proj" 2>/dev/null || true
chmod 2775 "$W/gpfs_proj"; chmod 0755 "$W/gpfs_proj/alice" "$W/gpfs_proj/alice/runs"
chmod 0775 "$W/plain_0775"; chmod 0755 "$W/plain_0775/alice" "$W/plain_0775/alice/runs"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/gpfs_proj/alice/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#0#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-mn5-def"
chmod +x "$P/bin/aimip-mn5-def"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/gpfs_proj/alice/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#1#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-mn5"
chmod +x "$P/bin/aimip-mn5"
mkjob "$W/gpfs_proj/alice/runs/r_mn5" '#!/bin/bash' '# aimip-generated v1' "\"$P/bin/aimip\" exec-fme \"$W/gpfs_proj/alice/runs/r_mn5\""
chmod go-w "$W/gpfs_proj/alice/runs/r_mn5" "$W/gpfs_proj/alice/runs/r_mn5/job.sbatch"
mn5_def_err=$("$P/bin/aimip-mn5-def" submit "$W/gpfs_proj/alice/runs/r_mn5" 2>&1); mn5_def_rc=$?
if [ $mn5_def_rc != 0 ] && case "$mn5_def_err" in *"--allow-group-parents"*) true;; *) false;; esac; then
  ok "setgid 2775 parent refused by default with --allow-group-parents hint"
else
  bad "setgid 2775 parent accepted without opt-in or missing hint: rc=$mn5_def_rc err=$mn5_def_err"
fi
mn5_out=$("$P/bin/aimip-mn5" submit "$W/gpfs_proj/alice/runs/r_mn5" 2>&1) && ok "setgid 2775 HPC project parent above RUN_ROOT accepted with ALLOW_GROUP_PARENTS=1" || bad "setgid 2775 parent above RUN_ROOT refused with ALLOW_GROUP_PARENTS=1: $mn5_out"
rm -f "$FAKE_LOG.argv"
"$P/bin/aimip-mn5-def" doctor >/dev/null 2>&1
grep -q "^AIMIP_HOST_ANCESTRY_ERR=.*--allow-group-parents" "$FAKE_LOG.argv" && ok "doctor forwards AIMIP_HOST_ANCESTRY_ERR when ALLOW_GROUP_PARENTS=0" || bad "doctor missing AIMIP_HOST_ANCESTRY_ERR when ALLOW_GROUP_PARENTS=0"
rm -f "$FAKE_LOG.argv"
mn5_grp=$(ls -ld "$W/gpfs_proj" | awk '{print $4}')
"$P/bin/aimip-mn5" doctor >/dev/null 2>&1
grep -q "^AIMIP_HOST_GROUP_PARENT_DIR=.*gpfs_proj$" "$FAKE_LOG.argv" && grep -qx "AIMIP_HOST_GROUP_PARENT_GROUP=${mn5_grp//,/;}" "$FAKE_LOG.argv" && ok "doctor forwards AIMIP_HOST_GROUP_PARENT_DIR and group when ALLOW_GROUP_PARENTS=1" || bad "doctor missing AIMIP_HOST_GROUP_PARENT_* when ALLOW_GROUP_PARENTS=1"
mkdir -p "$W/gpfs_proj/alice/runs/inside_2775"
chgrp "$(id -gn)" "$W/gpfs_proj/alice/runs/inside_2775" 2>/dev/null || true
chmod 2775 "$W/gpfs_proj/alice/runs/inside_2775"
mkjob "$W/gpfs_proj/alice/runs/inside_2775/r_in" '#!/bin/bash' '# aimip-generated v1' "\"$P/bin/aimip\" exec-fme \"$W/gpfs_proj/alice/runs/inside_2775/r_in\""
chmod go-w "$W/gpfs_proj/alice/runs/inside_2775/r_in" "$W/gpfs_proj/alice/runs/inside_2775/r_in/job.sbatch"
"$P/bin/aimip-mn5" submit "$W/gpfs_proj/alice/runs/inside_2775/r_in" >/dev/null 2>&1 && bad "2775 subdir inside RUN_ROOT accepted" || ok "2775 subdir inside RUN_ROOT refused"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/plain_0775/alice/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#1#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-775"
chmod +x "$P/bin/aimip-775"
mkjob "$W/plain_0775/alice/runs/r_775" '#!/bin/bash' '# aimip-generated v1' "\"$P/bin/aimip\" exec-fme \"$W/plain_0775/alice/runs/r_775\""
chmod go-w "$W/plain_0775/alice/runs/r_775" "$W/plain_0775/alice/runs/r_775/job.sbatch"
"$P/bin/aimip-775" submit "$W/plain_0775/alice/runs/r_775" >/dev/null 2>&1 && bad "non-setgid 0775 parent accepted" || ok "non-setgid 0775 parent refused"
# proxy and custom TLS CA bundle vars reach network commands via APPTAINERENV_ (no commas/secrets in argv), never offline exec-fme
mkdir -p "$W/certs"; chmod 0700 "$W/certs"; printf 'FAKE_CA\n' > "$W/certs/ca.pem"; chmod 0600 "$W/certs/ca.pem"
ln -s "$W/certs/ca.pem" "$W/certs/ca-link.pem"
ca_phys="$(cd "$W/certs" && pwd -P)/ca.pem"
https_proxy="http://u:secretpw@proxy.hpc:8080" no_proxy="localhost,127.0.0.1,.hpc" SSL_CERT_FILE="$W/certs/ca-link.pem" REQUESTS_CA_BUNDLE="$W/certs/ca.pem" "$P/bin/aimip" fetch -m ace2-era5 >/dev/null 2>&1
grep -q "^APPTAINERENV_https_proxy=http://u:secretpw@proxy.hpc:8080$" "$FAKE_LOG.env" && grep -q "^APPTAINERENV_no_proxy=localhost,127.0.0.1,.hpc$" "$FAKE_LOG.env" && ok "fetch forwards https_proxy and comma-separated no_proxy via APPTAINERENV_" || bad "fetch did not forward proxy vars cleanly"
grep -q "secretpw" "$FAKE_LOG.argv" && bad "proxy credentials leaked in argv" || ok "proxy credentials never placed in argv"
awk 'prev=="--env" && index($0,",")>0 {found=1} {prev=$0} END {exit found}' "$FAKE_LOG.argv" && ok "no commas in apptainer --env with no_proxy set" || bad "comma leaked into apptainer --env with no_proxy"
[ "$(grep -cx "$ca_phys:$ca_phys:ro" "$FAKE_LOG.argv" 2>/dev/null || echo 0)" = "1" ] && grep -q "^APPTAINERENV_SSL_CERT_FILE=$ca_phys$" "$FAKE_LOG.env" && ok "symlinked SSL_CERT_FILE resolved and mounted :ro once" || bad "SSL_CERT_FILE not resolved/mounted deduplicated"
https_proxy="http://u:secretpw@proxy.hpc:8080" SSL_CERT_FILE="$W/certs/ca.pem" "$P/bin/aimip" exec-fme "$W/runs/r_sif_ok" >/dev/null 2>&1
! grep -q "^APPTAINERENV_https_proxy=" "$FAKE_LOG.env" && ! grep -q "$ca_phys" "$FAKE_LOG.argv" && ok "offline exec-fme strips proxy vars and CA mounts" || bad "offline exec-fme received proxy or CA mount"
miss_ca_err=$(SSL_CERT_FILE="$W/certs/no_such_ca.pem" "$P/bin/aimip" fetch -m ace2-era5 2>&1 >/dev/null); miss_ca_rc=$?
[ $miss_ca_rc = 0 ] && case "$miss_ca_err" in *warning*SSL_CERT_FILE*) true;; *) false;; esac && ! grep -q "^APPTAINERENV_SSL_CERT_FILE=" "$FAKE_LOG.env" && ok "missing SSL_CERT_FILE warns and is not forwarded" || bad "missing SSL_CERT_FILE rc=$miss_ca_rc err=$miss_ca_err"
# #SBATCH --qos and --constraint accepted without --mem or --hint
mkjob "$W/runs/r_f05_qos" '#!/bin/bash' '# aimip-generated v1' '#SBATCH --partition=acc_bscls' '#SBATCH --qos=gp_acc' '#SBATCH --constraint=hopper' '#SBATCH --output='"$W/runs/r_f05_qos"'/slurm-%j.out' '' 'set -euo pipefail' "$(ex r_f05_qos)"
expect_submit "#SBATCH --qos and --constraint without --mem/--hint accepted" 0 "$W/runs/r_f05_qos"
# bundle resolves relative --out/--source and --source=, and mounts --out directly without mounting parent :rw
mkdir -p "$W/bwork/src_tree"; bwork_phys=$(cd "$W/bwork" && pwd -P)
rm -f "$FAKE_LOG.argv"
( cd "$W/bwork" && "$P/bin/aimip" bundle -m ace2-era5 --out ./rel-bundle --source=./src_tree >/dev/null 2>&1 )
grep -qx "$bwork_phys/rel-bundle:$bwork_phys/rel-bundle:rw" "$FAKE_LOG.argv" && ! grep -qx "$bwork_phys:$bwork_phys:rw" "$FAKE_LOG.argv" && grep -qx "$bwork_phys/src_tree:$bwork_phys/src_tree:ro" "$FAKE_LOG.argv" \
  && ok "bundle resolves relative --out and --source= and mounts --out directly" || bad "bundle relative --out/--source= mount failed"
# APPTAINER_TMPDIR skips shared filesystems when unset and warns when explicitly set to Lustre/GPFS
mkdir -p "$W/lustrebin" "$W/lustre_tmp"; lustre_phys=$(cd "$W/lustre_tmp" && pwd -P)
cat > "$W/lustrebin/df" <<EOF
#!/bin/bash
tgt=""; for a in "\$@"; do tgt=\$a; done
printf 'Filesystem Type 1024-blocks Used Available Capacity Mounted on\n'
case "\$tgt" in "$W/lustre_tmp"*|"$lustre_phys"*) printf 'dev lustre 1000 10 990 1%% /work\n';; *) printf 'tmpfs tmpfs 1000 10 990 1%% /tmp\n';; esac
EOF
chmod +x "$W/lustrebin/df"
( unset APPTAINER_TMPDIR SINGULARITY_TMPDIR SLURM_TMPDIR; PATH="$W/lustrebin:$PATH" TMPDIR="$W/lustre_tmp" "$P/bin/aimip" models >/dev/null 2>&1 )
grep -qx "APPTAINER_TMPDIR=/tmp" "$FAKE_LOG.env" && ok "wrapper skips Lustre TMPDIR and defaults APPTAINER_TMPDIR to /tmp" || bad "wrapper did not skip Lustre TMPDIR"
lustre_warn=$(PATH="$W/lustrebin:$PATH" APPTAINER_TMPDIR="$W/lustre_tmp" "$P/bin/aimip" models 2>&1 >/dev/null)
case "$lustre_warn" in *warning*APPTAINER_TMPDIR*shared\ filesystem*lustre*) ok "wrapper warns when APPTAINER_TMPDIR is on Lustre";; *) bad "wrapper missing Lustre warning: $lustre_warn";; esac
# federated $HOME containing '@' names allowed characters and suggests --run-root
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/fakebin/fakert#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#\${HOME}/aimip-runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#0#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-fed"
chmod +x "$P/bin/aimip-fed"
fed_err=$(HOME="/home/alice@uni.edu" "$P/bin/aimip-fed" ls 2>&1); fed_rc=$?
[ $fed_rc = 2 ] && case "$fed_err" in *A-Za-z0-9._/+-*--run-root*) ok "federated HOME with @ names allowed chars and --run-root hint";; *) false;; esac || bad "federated HOME error missing hint: rc=$fed_rc err=$fed_err"
# PREEMPTED Slurm jobs are refreshed on ls/run, step records do not count as allocations, out-of-root targets are never modified on host, and local-exited.txt requires matching launch host
mkdir -p "$W/runs/r_preempt"; chmod 0700 "$W/runs/r_preempt"
printf '7777\n' > "$W/runs/r_preempt/slurm.jobid"
printf '7777|PREEMPTED|00:01:00|0:0\n' > "$W/runs/r_preempt/sacct.txt"
chmod 0600 "$W/runs/r_preempt/slurm.jobid" "$W/runs/r_preempt/sacct.txt"
cat > "$W/fakebin/sacct" <<'S'
#!/bin/bash
[ "${FAKE_SACCT_EMPTY:-0}" = "1" ] && exit 0
if [ "${FAKE_SACCT_STEP_ONLY:-0}" = "1" ]; then
  printf '7777.0|COMPLETED|00:01:00|0:0\n'
  exit 0
fi
printf '7777|RUNNING|00:02:00|0:0\n'
S
chmod +x "$W/fakebin/sacct"
"$P/bin/aimip" ls >/dev/null 2>&1
grep -q '7777|RUNNING|' "$W/runs/r_preempt/sacct.txt" && ok "PREEMPTED sacct.txt refreshed when job requeues to RUNNING" || bad "PREEMPTED sacct.txt was not refreshed"
FAKE_SACCT_STEP_ONLY=1 "$P/bin/aimip" run -m ace2-era5 --start 1979-01-01 --steps 4 --name r_preempt --replace >/dev/null 2>&1
[ ! -e "$W/runs/r_preempt/sacct.txt" ] && ok "step-only sacct output (7777.0) does not satisfy allocation 7777 on --replace" || bad "step-only sacct output kept sacct.txt"
printf '7777|TIMEOUT|00:02:00|0:15\n' > "$W/runs/r_preempt/sacct.txt"; chmod 0600 "$W/runs/r_preempt/sacct.txt"
FAKE_SACCT_EMPTY=1 "$P/bin/aimip" run -m ace2-era5 --start 1979-01-01 --steps 4 --name r_preempt --replace >/dev/null 2>&1
[ ! -e "$W/runs/r_preempt/sacct.txt" ] && ok "unresolved sacct clears stale sacct.txt before --replace" || bad "stale sacct.txt kept on unresolved --replace"
mkdir -p "$W/outside_runs/old_run"; chmod 0700 "$W/outside_runs" "$W/outside_runs/old_run"
printf '7777\n' > "$W/outside_runs/old_run/slurm.jobid"
printf 'KEEP_OUTSIDE_SACCT\n' > "$W/outside_runs/old_run/sacct.txt"
( exit 0 ) &
out_dead_pid=$!
wait "$out_dead_pid" 2>/dev/null || true
printf '%s\n' "$out_dead_pid" > "$W/outside_runs/old_run/local.pid"
this_host=$(uname -n 2>/dev/null | tr -d '\r\n,; ' || echo unknown)
printf '{"state":"submitted_local","local_host":"%s","local_pid":%s}\n' "$this_host" "$out_dead_pid" > "$W/outside_runs/old_run/submit-intent.json"
chmod 0600 "$W/outside_runs/old_run/slurm.jobid" "$W/outside_runs/old_run/sacct.txt" "$W/outside_runs/old_run/local.pid" "$W/outside_runs/old_run/submit-intent.json"
"$P/bin/aimip" run -m ace2-era5 --start 1979-01-01 --steps 4 --out "$W/outside_runs/old_run" --replace >/dev/null 2>&1
[ "$(cat "$W/outside_runs/old_run/sacct.txt" 2>/dev/null)" = "KEEP_OUTSIDE_SACCT" ] && [ ! -e "$W/outside_runs/old_run/local-exited.txt" ] \
  && ok "out-of-root --out target is not modified on host before containment check" || bad "wrapper modified out-of-root --out directory"
"$P/bin/aimip" run -m ace2-era5 --start 1979-01-01 --steps 4 --out "$W/no_such_parent/sub/old_run" --replace >/dev/null 2>&1 \
  && bad "--replace with a missing parent accepted" || true
[ ! -e "$W/no_such_parent" ] && ok "--replace creates no directories outside the run root" || bad "--replace created $W/no_such_parent"
rm -f "$W/fakebin/sacct"
rr_rep_err=$("$P/bin/aimip" run -m ace2-era5 --start 1979-01-01 --steps 4 --out "$W/runs" --replace 2>&1); rr_rep_rc=$?
[ $rr_rep_rc = 2 ] && case "$rr_rep_err" in *"run root itself"*) ok "exact RUN_ROOT refused on --replace";; *) false;; esac || bad "exact RUN_ROOT --replace not refused: rc=$rr_rep_rc err=$rr_rep_err"
mkdir -p "$W/runs/r_deadloc"; chmod 0700 "$W/runs/r_deadloc"
( exit 0 ) &
dead_pid=$!
wait "$dead_pid" 2>/dev/null || true
printf '%s\n' "$dead_pid" > "$W/runs/r_deadloc/local.pid"
printf '{"state":"submitted_local","local_host":"%s","local_pid":%s}\n' "$this_host" "$dead_pid" > "$W/runs/r_deadloc/submit-intent.json"
chmod 0600 "$W/runs/r_deadloc/local.pid" "$W/runs/r_deadloc/submit-intent.json"
"$P/bin/aimip" status r_deadloc >/dev/null 2>&1
[ -f "$W/runs/r_deadloc/local-exited.txt" ] && grep -q "pid=$dead_pid host=$this_host" "$W/runs/r_deadloc/local-exited.txt" && ok "dead host local.pid on launch host writes local-exited.txt" || bad "dead host local.pid did not write local-exited.txt"
mkdir -p "$W/runs/r_otherhost"; chmod 0700 "$W/runs/r_otherhost"
printf '%s\n' "$dead_pid" > "$W/runs/r_otherhost/local.pid"
printf '{"state":"submitted_local","local_host":"remote-login-node-99","local_pid":%s}\n' "$dead_pid" > "$W/runs/r_otherhost/submit-intent.json"
chmod 0600 "$W/runs/r_otherhost/local.pid" "$W/runs/r_otherhost/submit-intent.json"
"$P/bin/aimip" status r_otherhost >/dev/null 2>&1
[ ! -e "$W/runs/r_otherhost/local-exited.txt" ] && ok "local.pid from another launch host does not write local-exited.txt" || bad "cross-host local.pid wrote local-exited.txt"
echo "WRAPPER_TESTS pass=$pass fail=$fail bash=$BASH_VERSION"
case "$W" in */aimip-wtest.*) rm -rf "$W";; esac
[ $fail = 0 ]
