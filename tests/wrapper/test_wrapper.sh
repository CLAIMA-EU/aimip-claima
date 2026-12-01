#!/bin/bash
# Offline tests of container/aimip-wrapper.in with fake sbatch and container runtime.
# Runs under stock /bin/bash 3.2 as well as newer bash.
set -u
H=$(cd "$(dirname "$0")/../.." && pwd)
umask 022   # before any mkdir so trial run directories are never created group-writable
WTEST_AGP=${AIMIP_WTEST_ALLOW_GROUP_PARENTS:-0}
W=$(mktemp -d "${TMPDIR:-/tmp}/aimip-wtest.XXXXXX") || exit 2
case "$W" in */aimip-wtest.*) ;; *) echo "bad tmp dir $W"; exit 2;; esac
chmod u=rwx,go=rx "$W" 2>/dev/null || true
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
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip"; chmod +x "$P/bin/aimip"
export PATH=$W/fakebin:$PATH FAKE_LOG=$W/log HOME=$W/home AIMIP_MIN_TMP_KIB=${AIMIP_MIN_TMP_KIB:-1024}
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
mkdir -p "$W/runs/open/sub"; chmod 0777 "$W/runs/open"; mkjob "$W/runs/open/sub/r19" '#!/bin/bash' '# aimip-generated v1' "\"$P/bin/aimip\" exec-fme \"$W/runs/open/sub/r19\""
expect_submit "world-writable parent without sticky bit refused" 1 "$W/runs/open/sub/r19"
chmod 1777 "$W/runs/open"
expect_submit "world-writable parent WITH sticky bit accepted" 0 "$W/runs/open/sub/r19"
rm -rf "$W/runs/open"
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
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#1#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-unsq"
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
  if [ "$WTEST_AGP" = 1 ]; then
    ! selftest_dir_ok "$W/sel/plain" strict && selftest_dir_ok "$W/sel/plain" setgid \
      && ok "self-test dir: setgid parent refused in strict mode and accepted in setgid mode" \
      || bad "self-test dir: plain dir refused"
  else
    selftest_dir_ok "$W/sel/plain" && ok "self-test dir: plain private dir accepted" || bad "self-test dir: plain dir refused"
  fi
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
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/uiruns#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-ui"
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
    -e "s#@SCHEDULER@#none#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-local"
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
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-docker"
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
rm -f "$FAKE_LOG.argv"
( unset CUDA_VISIBLE_DEVICES APPTAINERENV_CUDA_VISIBLE_DEVICES SINGULARITYENV_CUDA_VISIBLE_DEVICES; "$P/bin/aimip" exec-train "$W/runs/r_train_tmp" >/dev/null 2>&1 )
if grep -q '^AIMIP_HOST_CUDA_VISIBLE_DEVICES=' "$FAKE_LOG.argv"; then
  bad "exec-train set AIMIP_HOST_CUDA_VISIBLE_DEVICES when CUDA_VISIBLE_DEVICES was unset"
else
  ok "exec-train omits AIMIP_HOST_CUDA_VISIBLE_DEVICES when CUDA_VISIBLE_DEVICES is unset"
fi
rm -f "$FAKE_LOG.argv"
CUDA_VISIBLE_DEVICES="" "$P/bin/aimip" exec-train "$W/runs/r_train_tmp" >/dev/null 2>&1
grep -qx 'AIMIP_HOST_CUDA_VISIBLE_DEVICES=' "$FAKE_LOG.argv" \
  && ok "exec-train preserves empty CUDA_VISIBLE_DEVICES across apptainer wrapper" \
  || bad "exec-train dropped empty CUDA_VISIBLE_DEVICES in apptainer wrapper"
rm -f "$FAKE_LOG.argv"
CUDA_VISIBLE_DEVICES="" FAKE_DOCKER_SHA="$P/image.sha256" "$P/bin/aimip-docker" exec-train "$W/runs/r_train_tmp" >/dev/null 2>&1
awk 'BEGIN {rc=1} prev=="-e" && $0=="AIMIP_HOST_CUDA_VISIBLE_DEVICES=" {rc=0} {prev=$0} END {exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train preserves empty CUDA_VISIBLE_DEVICES across docker wrapper" \
  || bad "exec-train dropped empty CUDA_VISIBLE_DEVICES in docker wrapper"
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
rm -f "$FAKE_LOG.argv"
par_conflict_err=$("$P/bin/aimip" train parity cbottle-3d --fetch-reference --plan-only 2>&1); par_conflict_rc=$?
if [ "$par_conflict_rc" = 2 ] && [ ! -e "$FAKE_LOG.argv" ] && case "$par_conflict_err" in *"--fetch-reference and --plan-only cannot be combined"*"aimip train parity cbottle-3d --fetch-reference"*) true;; *) false;; esac; then
  ok "train parity <model> --fetch-reference --plan-only rejected with clear message before container mount"
else
  bad "train parity --fetch-reference --plan-only not cleanly rejected: rc=$par_conflict_rc err=$par_conflict_err"
fi
par_conflict_json=$("$P/bin/aimip" train parity cbottle-3d --plan-only --fetch-reference --json 2>/dev/null); par_conflict_jrc=$?
if [ "$par_conflict_jrc" = 2 ] && case "$par_conflict_json" in *'"ok":false'*'--fetch-reference and --plan-only cannot be combined'*'"field":"plan_only"'*) true;; *) false;; esac; then
  ok "train parity <model> --plan-only --fetch-reference --json emits structured error"
else
  bad "train parity --plan-only --fetch-reference --json unexpected output: rc=$par_conflict_jrc out=$par_conflict_json"
fi
"$P/bin/aimip" train parity cbottle-3d --fetch-reference --plan-only --help >/dev/null 2>&1 \
  && ok "train parity --fetch-reference --plan-only --help still passes through" \
  || bad "train parity --fetch-reference --plan-only --help blocked"
# setgid 2775 HPC project parent above $RUN_ROOT is refused by default, accepted only with ALLOW_GROUP_PARENTS=1, while 2775 inside $RUN_ROOT and plain 0775 parent stay refused
mkdir -p "$W/gpfs_proj/alice/runs" "$W/plain_0775/alice/runs"
chgrp "$(id -gn)" "$W/gpfs_proj" 2>/dev/null || true
chmod 2775 "$W/gpfs_proj"; chmod 0755 "$W/gpfs_proj/alice" "$W/gpfs_proj/alice/runs"
chmod a-s,u=rwx,g=rwx,o=rx "$W/plain_0775"; chmod a-s,u=rwx,go=rx "$W/plain_0775/alice" "$W/plain_0775/alice/runs"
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
mkdir -p "$W/spacebin" "$W/small_tmp" "$W/big_local"
small_phys=$(cd "$W/small_tmp" && pwd -P); big_phys=$(cd "$W/big_local" && pwd -P)
cat > "$W/spacebin/df" <<EOF
#!/bin/bash
has_T=0; tgt=""
for a in "\$@"; do [ "\$a" = "-T" ] && has_T=1; tgt=\$a; done
if [ "\$has_T" = 1 ]; then
  printf 'Filesystem Type 1024-blocks Used Available Capacity Mounted on\n'
  printf 'tmpfs tmpfs 1000 10 990 1%% /tmp\n'
else
  printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\n'
  case "\$tgt" in
    "$W/small_tmp"*|"$small_phys"*) printf 'tmpfs 2097152 1048576 1048576 50%% /small\n';;
    "$W/big_local"*|"$big_phys"*)   printf 'tmpfs 67108864 1048576 66060288 2%% /big\n';;
    *)                              printf 'tmpfs 2097152 1048576 1048576 50%% /tmp\n';;
  esac
fi
EOF
chmod +x "$W/spacebin/df"
( unset AIMIP_MIN_TMP_KIB APPTAINER_TMPDIR SINGULARITY_TMPDIR; PATH="$W/spacebin:$PATH" SLURM_TMPDIR="$W/small_tmp" TMPDIR="$W/big_local" "$P/bin/aimip" models >/dev/null 2>&1 )
grep -qx "APPTAINER_TMPDIR=$W/big_local" "$FAKE_LOG.env" \
  && ok "wrapper skips small 1 GiB SLURM_TMPDIR in favor of 63 GiB local TMPDIR" \
  || bad "wrapper picked small SLURM_TMPDIR over spacious local TMPDIR"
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
# Clean-container inference forwards CUDA_VISIBLE_DEVICES (including comma lists without --env splitting) and SLURM_JOB_ID
mkdir -p "$W/runs/r_sif_ok"; chmod 0700 "$W/runs/r_sif_ok"
rm -f "$FAKE_LOG.argv" "$FAKE_LOG.env"
CUDA_VISIBLE_DEVICES="0,2" SLURM_JOB_ID="987654" "$P/bin/aimip" exec-fme "$W/runs/r_sif_ok" >/dev/null 2>&1
grep -qx "APPTAINERENV_CUDA_VISIBLE_DEVICES=0,2" "$FAKE_LOG.env" \
  && grep -qx "SINGULARITYENV_CUDA_VISIBLE_DEVICES=0,2" "$FAKE_LOG.env" \
  && awk 'BEGIN{rc=1} prev=="--env" && $0=="SLURM_JOB_ID=987654" {rc=0} {prev=$0} END{exit rc}' "$FAKE_LOG.argv" \
  && awk 'prev=="--env" && index($0,",")>0 {found=1} {prev=$0} END{exit found}' "$FAKE_LOG.argv" \
  && ok "exec-fme (apptainer) forwards CUDA_VISIBLE_DEVICES=0,2 via APPTAINERENV_ without --env comma and passes SLURM_JOB_ID" \
  || bad "exec-fme (apptainer) failed to forward CUDA_VISIBLE_DEVICES=0,2 or SLURM_JOB_ID"
rm -f "$FAKE_LOG.argv"
FAKE_DOCKER_SHA="$P/image.sha256" CUDA_VISIBLE_DEVICES="0,2" SLURM_JOB_ID="987654" "$P/bin/aimip-docker" exec-fme "$W/runs/r_sif_ok" >/dev/null 2>&1
awk 'BEGIN{rc=1} prev=="-e" && $0=="CUDA_VISIBLE_DEVICES=0,2" {c=1} prev=="-e" && $0=="SLURM_JOB_ID=987654" {s=1} {prev=$0} END{if(c&&s) rc=0; exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-fme (docker) forwards -e CUDA_VISIBLE_DEVICES=0,2 and -e SLURM_JOB_ID=987654" \
  || bad "exec-fme (docker) missing -e CUDA_VISIBLE_DEVICES=0,2 or SLURM_JOB_ID"
cc_cvd=$(CUDA_VISIBLE_DEVICES="0,2" SLURM_JOB_ID="987654" "$P/bin/aimip" container-cmd run ace2-era5 --local 2>&1)
case "$cc_cvd" in
  *"APPTAINERENV_CUDA_VISIBLE_DEVICES=0,2"*"SLURM_JOB_ID=987654"*) ok "container-cmd displays comma CUDA_VISIBLE_DEVICES and SLURM_JOB_ID";;
  *) bad "container-cmd missing CUDA_VISIBLE_DEVICES=0,2 or SLURM_JOB_ID: $cc_cvd";;
esac
# train-plan.json container settings: extra_binds mounted :ro, --rocm gpu_flag honored, unpack_once_per_node builds sandbox once and reuses it without --unsquash
mkdir -p "$W/ext_train_ro" "$W/unpk_tmp" "$W/runs/r_train_jup" "$W/rocmbin"
chmod 0700 "$W/runs/r_train_jup"
cat > "$W/rocmbin/rocminfo" <<'S'
#!/bin/bash
printf 'Agent 1\n  Name: gfx90a\n  Device Type: GPU\n'
S
cat > "$W/rocmbin/fakert_sbox" <<'S'
#!/bin/bash
echo "$@" >> "$FAKE_LOG.sbox_calls"
if [ "${1:-}" = "build" ] && [ "${2:-}" = "--sandbox" ]; then
  mkdir -p "$3"; exit 0
fi
printf '%s\n' "$@" > "$FAKE_LOG.argv"; env > "$FAKE_LOG.env"; echo FAKERT_OK
S
chmod +x "$W/rocmbin/rocminfo" "$W/rocmbin/fakert_sbox"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/rocmbin/fakert_sbox#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#1#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-sbox"
chmod +x "$P/bin/aimip-sbox"
cat > "$W/runs/r_train_jup/train-plan.json" <<EOF
{"resources":{"container":{"gpu_flag":"--rocm","unpack_once_per_node":true,"extra_binds":["$W/ext_train_ro"]}}}
EOF
chmod 0600 "$W/runs/r_train_jup/train-plan.json"
rm -f "$FAKE_LOG.sbox_calls" "$FAKE_LOG.argv"
PATH="$W/rocmbin:$PATH" APPTAINER_TMPDIR="$W/unpk_tmp" "$P/bin/aimip-sbox" exec-train "$W/runs/r_train_jup" >/dev/null 2>&1
PATH="$W/rocmbin:$PATH" APPTAINER_TMPDIR="$W/unpk_tmp" "$P/bin/aimip-sbox" exec-train "$W/runs/r_train_jup" >/dev/null 2>&1
[ "$(grep -c '^build --sandbox ' "$FAKE_LOG.sbox_calls" 2>/dev/null || echo 0)" = "1" ] \
  && ! grep -qx -- "--unsquash" "$FAKE_LOG.argv" \
  && grep -qx -- "--rocm" "$FAKE_LOG.argv" \
  && grep -qx "$W/ext_train_ro:$W/ext_train_ro:ro" "$FAKE_LOG.argv" \
  && ok "exec-train unpacks sandbox once per node, skips --unsquash, passes --rocm, and mounts container.extra_binds :ro" \
  || bad "exec-train container settings failed"
# exec-train forwards SLURM_JOB_END_TIME; train commands forward/mount AIMIP_TRAIN_SITE_CONFIG :ro and rebase relative --out
mkdir -p "$W/runs/r_end_time"; chmod 0700 "$W/runs/r_end_time"
rm -f "$FAKE_LOG.argv"
SLURM_JOB_END_TIME="1798761600" "$P/bin/aimip" exec-train "$W/runs/r_end_time" >/dev/null 2>&1
awk 'BEGIN{rc=1} prev=="--env" && $0=="AIMIP_HOST_SLURM_JOB_END_TIME=1798761600" {rc=0} {prev=$0} END{exit rc}' "$FAKE_LOG.argv" \
  && ok "exec-train forwards AIMIP_HOST_SLURM_JOB_END_TIME" \
  || bad "exec-train missing AIMIP_HOST_SLURM_JOB_END_TIME"
mkdir -p "$W/ts_cwd"; ts_cwd_phys=$(cd "$W/ts_cwd" && pwd -P)
printf '{"schema":"aimip-train-site v1"}\n' > "$W/ts_cwd/custom-ts.json"
rm -f "$FAKE_LOG.argv"
( cd "$W/ts_cwd" && AIMIP_TRAIN_SITE_CONFIG="$ts_cwd_phys/custom-ts.json" "$P/bin/aimip" train parity cbottle-3d --plan-only --out ./par-out >/dev/null 2>&1 )
grep -qx "$ts_cwd_phys/custom-ts.json:$ts_cwd_phys/custom-ts.json:ro" "$FAKE_LOG.argv" \
  && awk -v w="AIMIP_TRAIN_SITE_CONFIG=$ts_cwd_phys/custom-ts.json" 'BEGIN{rc=1} prev=="--env" && $0==w {rc=0} {prev=$0} END{exit rc}' "$FAKE_LOG.argv" \
  && grep -qx "$ts_cwd_phys/par-out" "$FAKE_LOG.argv" \
  && ok "train parity mounts AIMIP_TRAIN_SITE_CONFIG :ro and rebases relative --out to caller PWD" \
  || bad "train parity failed AIMIP_TRAIN_SITE_CONFIG mount or relative --out rebase"
# cancel supports train-job.id on training run directories and refuses terminal training runs
cat > "$W/fakebin/scancel" <<'S'
#!/bin/bash
printf '%s\n' "$@" > "$FAKE_LOG.scancel"
exit 0
S
chmod +x "$W/fakebin/scancel"
mkdir -p "$W/runs/r_train_cancel/train-state"; chmod 0700 "$W/runs/r_train_cancel" "$W/runs/r_train_cancel/train-state"
printf '{"schema":"aimip-train-plan v1"}\n' > "$W/runs/r_train_cancel/train-plan.json"
printf '76543\n' > "$W/runs/r_train_cancel/train-job.id"
chmod 0600 "$W/runs/r_train_cancel/train-plan.json" "$W/runs/r_train_cancel/train-job.id"
rm -f "$FAKE_LOG.scancel"
"$P/bin/aimip" cancel "$W/runs/r_train_cancel" >/dev/null 2>&1 \
  && grep -qx "76543" "$FAKE_LOG.scancel" \
  && [ -f "$W/runs/r_train_cancel/cancel-requested.txt" ] \
  && ok "aimip cancel cancels active training run via train-job.id" \
  || bad "aimip cancel failed on train-job.id"
printf '{"epoch":1}\n' > "$W/runs/r_train_cancel/train-state/COMPLETE"
"$P/bin/aimip" cancel "$W/runs/r_train_cancel" >/dev/null 2>&1 \
  && bad "aimip cancel accepted completed training run" \
  || ok "aimip cancel refuses completed training run"
# Child-environment simulator for BOTH apptainer (--cleanenv + APPTAINERENV_* + no-comma --env) and docker (-e),
# testing CUDA_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES (empty "", comma "0,2"/"4,5", --rocm exec-train, explicit APPTAINERENV_*)
mkdir -p "$W/simbin" "$W/runs/r_sim_fme" "$W/runs/r_sim_rocm"; chmod 0700 "$W/runs/r_sim_fme" "$W/runs/r_sim_rocm"
cat > "$W/runs/r_sim_rocm/train-plan.json" <<EOF
{"resources":{"container":{"gpu_flag":"--rocm","unpack_once_per_node":false,"extra_binds":[]}}}
EOF
chmod 0600 "$W/runs/r_sim_rocm/train-plan.json"
cat > "$W/simbin/sim_apptainer" <<'S'
#!/bin/bash
set -u
declare -a cenv=()
for gvar in CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; do
  sv="SINGULARITYENV_$gvar"; av="APPTAINERENV_$gvar"
  [ "${!sv+x}" = x ] && cenv+=("$gvar=${!sv}")
  [ "${!av+x}" = x ] && cenv+=("$gvar=${!av}")
done
while [ $# -gt 0 ]; do
  case "$1" in
    -s|exec|--containall|--cleanenv|--no-home|--nv|--rocm|--unsquash) shift;;
    -B|--pwd) shift 2;;
    --env)
      case "$2" in *,*) echo "COMMA_IN_APPTAINER_ENV:$2" > "$SIM_CHILD_ENV"; exit 99;; esac
      cenv+=("$2"); shift 2;;
    *) break;;
  esac
done
shift  # image
env -i ${cenv[@]+"${cenv[@]}"} /bin/bash -c '
  for v in CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES AIMIP_HOST_CUDA_VISIBLE_DEVICES AIMIP_HOST_ROCR_VISIBLE_DEVICES AIMIP_HOST_HIP_VISIBLE_DEVICES; do
    if [ "${!v+x}" = x ]; then printf "%s=<%s>\n" "$v" "${!v}"; else printf "%s=<UNSET>\n" "$v"; fi
  done
' > "$SIM_CHILD_ENV"
S
cat > "$W/simbin/sim_docker" <<'S'
#!/bin/bash
set -u
if [ "${1:-}" = "image" ] && [ "${2:-}" = "inspect" ]; then cat "$FAKE_DOCKER_SHA"; exit 0; fi
declare -a cenv=()
while [ $# -gt 0 ]; do
  case "$1" in
    run|--rm|-i|-it) shift;;
    --user|--network|-w|--gpus|--entrypoint|-v) shift 2;;
    --userns=*|--device=*) shift;;
    -e)
      case "$2" in *=*) cenv+=("$2");; *) [ "${!2+x}" = x ] && cenv+=("$2=${!2}");; esac
      shift 2;;
    *) break;;
  esac
done
env -i ${cenv[@]+"${cenv[@]}"} /bin/bash -c '
  for v in CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES AIMIP_HOST_CUDA_VISIBLE_DEVICES AIMIP_HOST_ROCR_VISIBLE_DEVICES AIMIP_HOST_HIP_VISIBLE_DEVICES; do
    if [ "${!v+x}" = x ]; then printf "%s=<%s>\n" "$v" "${!v}"; else printf "%s=<UNSET>\n" "$v"; fi
  done
' > "$SIM_CHILD_ENV"
S
chmod +x "$W/simbin/sim_apptainer" "$W/simbin/sim_docker"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/simbin/sim_apptainer#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-sim-app"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#docker#" -e "s#@RUNTIME_BIN@#$W/simbin/sim_docker#" -e "s#@IMAGE@#sha256:$DK_SHA#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-sim-dk"
chmod +x "$P/bin/aimip-sim-app" "$P/bin/aimip-sim-dk"
export SIM_CHILD_ENV="$W/sim_child.env" FAKE_DOCKER_SHA="$P/image.sha256"
( unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; APPTAINERENV_CUDA_VISIBLE_DEVICES="0,2" "$P/bin/aimip-sim-app" exec-fme "$W/runs/r_sim_fme" >/dev/null 2>&1 )
grep -qx "CUDA_VISIBLE_DEVICES=<0,2>" "$SIM_CHILD_ENV" \
  && ok "apptainer child preserves explicit APPTAINERENV_CUDA_VISIBLE_DEVICES=0,2 when host CUDA_VISIBLE_DEVICES is unset" \
  || bad "apptainer child lost APPTAINERENV_CUDA_VISIBLE_DEVICES: $(tr '\n' ' ' < "$SIM_CHILD_ENV" 2>/dev/null)"
( unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; APPTAINERENV_CUDA_VISIBLE_DEVICES="0,2" "$P/bin/aimip-sim-dk" exec-fme "$W/runs/r_sim_fme" >/dev/null 2>&1 )
grep -qx "CUDA_VISIBLE_DEVICES=<0,2>" "$SIM_CHILD_ENV" \
  && ok "docker child preserves explicit APPTAINERENV_CUDA_VISIBLE_DEVICES=0,2 when host CUDA_VISIBLE_DEVICES is unset" \
  || bad "docker child lost APPTAINERENV_CUDA_VISIBLE_DEVICES"
for sim_w in "$P/bin/aimip-sim-app" "$P/bin/aimip-sim-dk"; do
  CUDA_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="4,5" HIP_VISIBLE_DEVICES="0,1" "$sim_w" exec-fme "$W/runs/r_sim_fme" >/dev/null 2>&1
  if grep -qx "CUDA_VISIBLE_DEVICES=<>" "$SIM_CHILD_ENV" && grep -qx "ROCR_VISIBLE_DEVICES=<4,5>" "$SIM_CHILD_ENV" && grep -qx "HIP_VISIBLE_DEVICES=<0,1>" "$SIM_CHILD_ENV"; then
    ok "$(basename "$sim_w") exec-fme preserves empty CUDA and comma ROCR/HIP masks in child env"
  else
    bad "$(basename "$sim_w") exec-fme child env wrong: $(tr '\n' ' ' < "$SIM_CHILD_ENV" 2>/dev/null)"
  fi
  PATH="$W/rocmbin:$PATH" ROCR_VISIBLE_DEVICES="5" HIP_VISIBLE_DEVICES="" "$sim_w" exec-train "$W/runs/r_sim_rocm" >/dev/null 2>&1
  if grep -qx "ROCR_VISIBLE_DEVICES=<5>" "$SIM_CHILD_ENV" && grep -qx "HIP_VISIBLE_DEVICES=<>" "$SIM_CHILD_ENV" && grep -qx "AIMIP_HOST_ROCR_VISIBLE_DEVICES=<5>" "$SIM_CHILD_ENV" && grep -qx "AIMIP_HOST_HIP_VISIBLE_DEVICES=<>" "$SIM_CHILD_ENV"; then
    ok "$(basename "$sim_w") --rocm exec-train preserves ROCR=5 and empty HIP masks in child env"
  else
    bad "$(basename "$sim_w") --rocm exec-train child env wrong: $(tr '\n' ' ' < "$SIM_CHILD_ENV" 2>/dev/null)"
  fi
done
cc_rocm=$(ROCR_VISIBLE_DEVICES="4,5" HIP_VISIBLE_DEVICES="" "$P/bin/aimip" container-cmd exec-fme "$W/runs/r_sim_fme" 2>&1)
case "$cc_rocm" in
  *"APPTAINERENV_ROCR_VISIBLE_DEVICES=4,5"*"APPTAINERENV_HIP_VISIBLE_DEVICES=''"*)
    ok "container-cmd prints comma ROCR and empty HIP env prefixes";;
  *) bad "container-cmd missing ROCR/HIP prefixes: $cc_rocm";;
esac
# Host train submit keeps train-job.id=pending on empty stderr, signal death, or Connection reset by peer; clears only on definite rejection
mkdir -p "$W/tsub_bin" "$W/runs/r_tsub"; chmod 0700 "$W/runs/r_tsub"
printf '#!/bin/bash\n# aimip-train-generated v1\nexec "%s/bin/aimip" exec-train "%s/runs/r_tsub"\n' "$P" "$W" > "$W/runs/r_tsub/train.sbatch"
printf '{"schema":"aimip-train-plan v1"}\n' > "$W/runs/r_tsub/train-plan.json"
chmod 0600 "$W/runs/r_tsub/train.sbatch" "$W/runs/r_tsub/train-plan.json"
cat > "$W/tsub_bin/fakert_ver" <<'S'
#!/bin/bash
echo "TRAIN_VERIFIED aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
S
chmod +x "$W/tsub_bin/fakert_ver"
sed -e "s#@PREFIX@#$P#" -e "s#@RUNTIME@#apptainer#" -e "s#@RUNTIME_BIN@#$W/tsub_bin/fakert_ver#" -e "s#@IMAGE@#$P/img.sif#" \
    -e "s#@SCHEDULER@#slurm#" -e "s#@RUN_ROOT@#$W/runs#" -e "s#@EXTRA_RO@##" -e "s#@UNSQUASH@#0#" -e "s#@ALLOW_GROUP_PARENTS@#$WTEST_AGP#" "$H/container/aimip-wrapper.in" > "$P/bin/aimip-tsub"
chmod +x "$P/bin/aimip-tsub"
printf '#!/bin/sh\necho "sbatch: error: Batch job submission failed: Invalid account or account/partition combination specified" >&2\nexit 1\n' > "$W/tsub_bin/sbatch"
chmod +x "$W/tsub_bin/sbatch"
PATH="$W/tsub_bin:$PATH" "$P/bin/aimip-tsub" train submit "$W/runs/r_tsub" >/dev/null 2>&1
[ ! -e "$W/runs/r_tsub/train-job.id" ] && ok "train submit clears train-job.id on definite Invalid account rejection" || bad "train submit kept train-job.id on definite rejection"
for amb_case in "empty" "reset" "sigkill"; do
  rm -f "$W/runs/r_tsub/train-job.id"
  case "$amb_case" in
    empty) printf '#!/bin/sh\nexit 1\n' > "$W/tsub_bin/sbatch";;
    reset) printf '#!/bin/sh\necho "sbatch: error: Batch job submission failed: Connection reset by peer" >&2\nexit 1\n' > "$W/tsub_bin/sbatch";;
    sigkill) printf '#!/bin/sh\nkill -9 $$\n' > "$W/tsub_bin/sbatch";;
  esac
  chmod +x "$W/tsub_bin/sbatch"
  amb_out=$(PATH="$W/tsub_bin:$PATH" "$P/bin/aimip-tsub" train submit "$W/runs/r_tsub" 2>&1); amb_rc=$?
  if [ "$amb_rc" = 1 ] && [ "$(cat "$W/runs/r_tsub/train-job.id" 2>/dev/null)" = "pending" ] && case "$amb_out" in *squeue*) true;; *) false;; esac; then
    ok "train submit keeps train-job.id=pending and advises squeue on ambiguous $amb_case exit"
  else
    bad "train submit failed $amb_case safety: rc=$amb_rc jobid=$(cat "$W/runs/r_tsub/train-job.id" 2>/dev/null) out=$amb_out"
  fi
done
# Wrapper rebases relative --data, --valid-data, and --checkpoint against HOST_PWD without adding ad-hoc RO_FILES mounts
mkdir -p "$W/rel_train_cwd/era5" "$W/rel_train_cwd/era5_val"
rel_tc_phys=$(cd "$W/rel_train_cwd" && pwd -P)
printf 'CKPT\n' > "$W/rel_train_cwd/start.ckpt"
rm -f "$FAKE_LOG.argv"
( cd "$W/rel_train_cwd" && "$P/bin/aimip" train new ace2-era5 --out "$W/runs/r_rel_tnew" --data ./era5 --valid-data=./era5_val --checkpoint ./start.ckpt --epochs 1 --lr 1e-4 >/dev/null 2>&1 )
grep -qx "$rel_tc_phys/era5" "$FAKE_LOG.argv" \
  && grep -qx -- "--valid-data=$rel_tc_phys/era5_val" "$FAKE_LOG.argv" \
  && grep -qx "$rel_tc_phys/start.ckpt" "$FAKE_LOG.argv" \
  && ! grep -q "$rel_tc_phys/era5:" "$FAKE_LOG.argv" \
  && ok "train new rebases --data, --valid-data=, and --checkpoint against HOST_PWD without bypassing visibility mounts" \
  || bad "train new failed to rebase --data/--valid-data/--checkpoint: $(tr '\n' ' ' < "$FAKE_LOG.argv" 2>/dev/null)"
# train status refreshes host sacct.txt for array job; cancel cancels remaining array tasks when only task 1 is CANCELLED
mkdir -p "$W/runs/r_arr_reconcile/train-state/segments"; chmod 0700 "$W/runs/r_arr_reconcile" "$W/runs/r_arr_reconcile/train-state" "$W/runs/r_arr_reconcile/train-state/segments"
printf '{"schema":"aimip-train-plan v1","resources":{"segments":3}}\n' > "$W/runs/r_arr_reconcile/train-plan.json"
printf '88440\n' > "$W/runs/r_arr_reconcile/train-job.id"
printf '{"job_id":"88440","task_id":"1","seq":1,"status":"running"}\n' > "$W/runs/r_arr_reconcile/train-state/segments/88440_1.json"
chmod 0600 "$W/runs/r_arr_reconcile/train-plan.json" "$W/runs/r_arr_reconcile/train-job.id" "$W/runs/r_arr_reconcile/train-state/segments/88440_1.json"
cat > "$W/fakebin/sacct" <<'S'
#!/bin/bash
printf '88440_1|CANCELLED by 1000|00:05:00|0:15\n88440_[2-3]|PENDING|00:00:00|0:0\n'
S
chmod +x "$W/fakebin/sacct"
"$P/bin/aimip" train status r_arr_reconcile >/dev/null 2>&1
grep -q '^88440_1|CANCELLED' "$W/runs/r_arr_reconcile/sacct.txt" && grep -q '^88440_\[2-3\]|PENDING' "$W/runs/r_arr_reconcile/sacct.txt" \
  && ok "train status writes whole-array host sacct.txt" || bad "train status did not write array sacct.txt"
rm -f "$FAKE_LOG.scancel"
"$P/bin/aimip" cancel r_arr_reconcile >/dev/null 2>&1 && grep -qx "88440" "$FAKE_LOG.scancel" \
  && ok "aimip cancel cancels remaining queued array tasks when task 1 is CANCELLED and [2-3] are PENDING" \
  || bad "aimip cancel refused active array with pending remainder"
cat > "$W/fakebin/sacct" <<'S'
#!/bin/bash
printf '88440_1|CANCELLED by 1000|00:05:00|0:15\n88440_[2-3]|CANCELLED by 1000|00:00:00|0:0\n'
S
chmod +x "$W/fakebin/sacct"
"$P/bin/aimip" cancel r_arr_reconcile >/dev/null 2>&1 \
  && bad "aimip cancel accepted wholly cancelled training array" \
  || ok "aimip cancel refuses once all array tasks [1-3] are terminal"
cat > "$W/fakebin/sacct" <<'S'
#!/bin/bash
printf '88440_1|OUT_OF_MEMORY|00:05:00|0:125\n'
S
cat > "$W/fakebin/squeue" <<'S'
#!/bin/bash
exit 0
S
chmod +x "$W/fakebin/sacct" "$W/fakebin/squeue"
"$P/bin/aimip" train status r_arr_reconcile >/dev/null 2>&1
grep -qx '# confirmed:88440' "$W/runs/r_arr_reconcile/squeue.txt" \
  && ok "train status writes # confirmed:<job> squeue.txt when squeue confirms empty queue" \
  || bad "train status did not write # confirmed:88440 squeue.txt"
cat > "$W/fakebin/squeue" <<'S'
#!/bin/bash
echo "slurm_load_jobs error: Socket timed out" >&2
exit 1
S
chmod +x "$W/fakebin/squeue"
"$P/bin/aimip" train status r_arr_reconcile >/dev/null 2>&1
[ ! -e "$W/runs/r_arr_reconcile/squeue.txt" ] \
  && ok "train status invalidates stale squeue.txt when squeue refresh fails" \
  || bad "train status left stale squeue.txt on failed squeue refresh"
cat > "$W/fakebin/squeue" <<'S'
#!/bin/bash
echo "slurm_load_jobs error: Invalid job id specified" >&2
exit 1
S
chmod +x "$W/fakebin/squeue"
"$P/bin/aimip" train status r_arr_reconcile >/dev/null 2>&1
grep -qx '# confirmed:88440' "$W/runs/r_arr_reconcile/squeue.txt" \
  && ok "train status writes # confirmed:<job> on Slurm Invalid job id" \
  || bad "train status did not write # confirmed:88440 on Invalid job id"
mkdir -p "$W/nosqbin"
for ucmd in id mkdir rm mv cp cat head tail tr cut dirname basename readlink ls awk sed grep pwd uname df stat mktemp chmod sha256sum shasum; do
  upath=$(command -v "$ucmd" 2>/dev/null || true)
  [ -n "$upath" ] && ln -s "$upath" "$W/nosqbin/$ucmd"
done
ln -s "$W/fakebin/sacct" "$W/nosqbin/sacct"
ln -s "$W/fakebin/fakert" "$W/nosqbin/fakert"
PATH="$W/nosqbin" "$P/bin/aimip" train status r_arr_reconcile >/dev/null 2>&1
[ ! -e "$W/runs/r_arr_reconcile/squeue.txt" ] \
  && ok "train status invalidates stale squeue.txt when squeue is unavailable" \
  || bad "train status left stale squeue.txt when squeue was unavailable"
rm -f "$W/fakebin/sacct" "$W/fakebin/squeue"
# Default 20 GiB threshold fails BEFORE unpacking with required & available space when all local candidates are undersized; explicit APPTAINER_TMPDIR retained
mkdir -p "$W/undersizebin" "$W/under_tmp"
under_phys=$(cd "$W/under_tmp" && pwd -P)
cat > "$W/undersizebin/df" <<EOF
#!/bin/bash
has_T=0; tgt=""
for a in "\$@"; do [ "\$a" = "-T" ] && has_T=1; tgt=\$a; done
if [ "\$has_T" = 1 ]; then
  printf 'Filesystem Type 1024-blocks Used Available Capacity Mounted on\n'
  printf 'tmpfs tmpfs 10485760 5242880 5242880 50%% /tmp\n'
else
  printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\n'
  case "\$tgt" in
    "$W/under_tmp"*|"$under_phys"*) printf 'tmpfs 10485760 5242880 5242880 50%% /under\n';;
    *)                              printf 'tmpfs 2097152 1048576 1048576 50%% /tmp\n';;
  esac
fi
EOF
chmod +x "$W/undersizebin/df"
rm -f "$FAKE_LOG.argv"
under_err=$(unset AIMIP_MIN_TMP_KIB APPTAINER_TMPDIR SINGULARITY_TMPDIR SLURM_TMPDIR; PATH="$W/undersizebin:$PATH" TMPDIR="$W/under_tmp" "$P/bin/aimip-unsq" exec-fme "$W/runs/r1" 2>&1); under_rc=$?
if [ "$under_rc" = 2 ] && [ ! -e "$FAKE_LOG.argv" ] && case "$under_err" in *"20.0 GiB"*"5.0 GiB"*) true;; *) false;; esac; then
  ok "undersized local tmp candidates (<20 GiB) fail before --unsquash naming required 20.0 GiB and available 5.0 GiB"
else
  bad "undersized local tmp did not fail before unpack: rc=$under_rc err=$under_err"
fi
( unset AIMIP_MIN_TMP_KIB SINGULARITY_TMPDIR; PATH="$W/undersizebin:$PATH" APPTAINER_TMPDIR="$W/under_tmp" "$P/bin/aimip-unsq" exec-fme "$W/runs/r1" >/dev/null 2>&1 ) \
  && ok "explicit APPTAINER_TMPDIR is retained even below 20 GiB" \
  || bad "explicit APPTAINER_TMPDIR rejected below 20 GiB"
rm -f "$FAKE_LOG.argv"
sh_under_err=$(unset AIMIP_MIN_TMP_KIB APPTAINER_TMPDIR SINGULARITY_TMPDIR SLURM_TMPDIR; PATH="$W/undersizebin:$PATH" TMPDIR="$W/under_tmp" "$P/bin/aimip-unsq" container-shell </dev/null 2>&1); sh_under_rc=$?
if [ "$sh_under_rc" = 2 ] && [ ! -e "$FAKE_LOG.argv" ] && case "$sh_under_err" in *"20.0 GiB"*"5.0 GiB"*) true;; *) false;; esac; then
  ok "container-shell with --unsquash fails before unpacking on undersized local tmp (<20 GiB)"
else
  bad "container-shell with --unsquash did not fail before unpack: rc=$sh_under_rc err=$sh_under_err"
fi
( unset AIMIP_MIN_TMP_KIB APPTAINER_TMPDIR SINGULARITY_TMPDIR SLURM_TMPDIR; PATH="$W/undersizebin:$PATH" TMPDIR="$W/under_tmp" "$P/bin/aimip-unsq" container-cmd models >/dev/null 2>&1 ) \
  && ok "container-cmd prints without triggering unpack space failure" \
  || bad "container-cmd failed on undersized local tmp"
if [ "${WTEST_SUB_GUARD:-0}" = 0 ]; then
  mkdir -p "$W/sgid_wtest_tmp"
  chgrp "$(id -gn)" "$W/sgid_wtest_tmp" 2>/dev/null || true
  chmod 2775 "$W/sgid_wtest_tmp" 2>/dev/null || true
  case "$(ls -ld "$W/sgid_wtest_tmp" | cut -c1-10)" in
    drwxrws*)
      sub_wt=$(WTEST_SUB_GUARD=1 TMPDIR="$W/sgid_wtest_tmp" AIMIP_WTEST_ALLOW_GROUP_PARENTS=1 bash "$H/tests/wrapper/test_wrapper.sh" 2>&1)
      if [ $? = 0 ]; then
        ok "test_wrapper.sh passes inside 2775 setgid TMPDIR with AIMIP_WTEST_ALLOW_GROUP_PARENTS=1"
      else
        bad "test_wrapper.sh failed inside 2775 setgid TMPDIR: $(printf '%s\n' "$sub_wt" | grep -E 'FAIL|WRAPPER' | tr '\n' ' ')"
      fi;;
  esac
fi
echo "WRAPPER_TESTS pass=$pass fail=$fail bash=$BASH_VERSION"
case "$W" in */aimip-wtest.*) rm -rf "$W";; esac
[ $fail = 0 ]
