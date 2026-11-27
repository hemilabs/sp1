#!/usr/bin/env bash
# G-DET stress gate (PLAN section 7; item T1; ported from risc0's tools/metal_audit/run_stress.sh):
# every stress family of sys/tests/metal_stress.rs at every codegen setting, with the positive
# controls. Run it after a Metal toolchain or macOS update, and for every R17-shaped kernel item
# (I3b and any lambda-in-loop or large-private-array kernel: 1,000 reps).
#
#   source ~/zkminer/env.sh; export SP1_GPU_BACKEND=metal CARGO_TARGET_DIR=<worktree>/target
#   ~/zkminer/bin/gpu-run --tag stress -- sp1-gpu/tools/metal/run_stress.sh LOG_DIR [REPS]
#
# REPS (default 30; 1000 for the R17 gate) goes to SP1_STRESS_REPS. Env:
#   STRESS_LEVELS   settings (default "O2 O0 Oz auto-O2 auto-O0 auto-Oz"). O2 runs the embedded
#                   sp1_gpu.metallib and the libraries the test builds with the production flags;
#                   every other level runs libraries from build_variant.sh (SP1_STRESS_LIB_DIR).
#   STRESS_ONLY     families (default "control smoke fields zerocheck zerocheck_seq x1 g16h"; test fn stress_<family>). Kernel items
#                   add their family to metal_stress.rs and to this default.
#   SP1_STRESS_N    elements per dispatch (default 2^20).
# Every stress line is `SP1AUDIT <family> <case>: k/n reps differ from rep 0, m/n differ from CPU`.
# Gate: k = m = 0 for every case except the controls; `control race` must have k > 0 (the
# positive control: the driver sees a scheduling-dependent kernel); `control r17-index-init` must
# be 0/0. `control r17-repro` and `control r17-defect` report whether the Apple R17 defect is present (informational, as
# in risc0: the stress results mean something only while it is). Each level's variant libraries are
# also checked by tests/metal_audit.rs (SP1_AUDIT_METALLIBS). Exit 1 if any check failed.
set -uo pipefail
. "$(dirname "$0")/common.sh"
LOG=${1:?usage: run_stress.sh LOG_DIR [REPS]}; REPS=${2:-30}
mkdir -p "$LOG"; LOG=$(cd "$LOG" && pwd)
LEVELS=${STRESS_LEVELS:-$T1_SETTINGS}
FAMILIES=${STRESS_ONLY:-control smoke fields zerocheck zerocheck_seq x1 g16h}
fail=0
{
  echo "run_stress.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) reps=$REPS levels=[$LEVELS] families=[$FAMILIES]"
  echo "git: $(git -C "$SP1_GPU" rev-parse --short HEAD 2>/dev/null); metal: $(t1_metal --version 2>&1 | head -1)"
  echo "macOS: $(sw_vers -productVersion 2>/dev/null) $(sw_vers -buildVersion 2>/dev/null)"
  env | grep -E '^(SP1_|STRESS_|ZKMINER_MACOS_MIN|CARGO_TARGET_DIR|METAL_TC)=' | sort
} | tee "$LOG/env.log" >&2
cd "$SP1_GPU/.." || exit 2
T="cargo test -p sp1-gpu-sys --test metal_stress --test metal_audit"
if ! $T --no-run > "$LOG/build.log" 2>&1; then
  echo "run_stress.sh: ERROR: the test build failed (see $LOG/build.log)" >&2; exit 2
fi
check() { # log level -> 0/1
  awk -v lvl="$2" '
    /^SP1AUDIT / {
      seen++
      line = $0; sub(/^SP1AUDIT /, "", line)
      fam = $2; cs = $3; sub(/:$/, "", cs)
      if (fam == "control" && (cs == "r17-defect" || cs == "r17-repro")) { print "   [" lvl "] " line "   (informational)"; next }
      split($4, k, "/"); m0 = $0; sub(/.*from rep 0, /, "", m0); split(m0, m, "/")
      bad = 0
      if (fam == "control" && cs == "race") { if (k[1] + 0 == 0) bad = 1 }
      else if (k[1] + 0 != 0 || m[1] + 0 != 0) bad = 1
      printf "   [%s] %s%s\n", lvl, line, bad ? "   <-- FAIL" : ""
      if (bad) nbad++
    }
    END { if (seen == 0) { print "   [" lvl "] no SP1AUDIT lines"; exit 1 } exit nbad > 0 }' "$1"
}
for L in $LEVELS; do
  envs=()
  if [ "$L" != O2 ]; then
    if ! "$T1_TOOLS/build_variant.sh" "$LOG/libs/$L" --setting "$L" --units "kernels tests controls" > "$LOG/build_$L.log" 2>&1; then
      echo "== $L: FAILED variant build (see $LOG/build_$L.log)" >&2; fail=1; continue
    fi
    envs=(SP1_STRESS_LIB_DIR="$LOG/libs/$L" SP1_AUDIT_METALLIBS="$LOG/libs/$L/kernels.metallib:$LOG/libs/$L/tests.metallib")
  fi
  echo "== $L" >&2
  lg="$LOG/audit_$L.log"
  if env ${envs[@]+"${envs[@]}"} $T -- pipelines_respect_threadgroup_limits --nocapture > "$lg" 2>&1; then
    echo "   [$L] pipeline audit: ok" >&2
  else
    echo "   [$L] pipeline audit: FAILED (see $lg)" >&2; fail=1
  fi
  for fam in $FAMILIES; do
    lg="$LOG/${fam}_$L.log"
    env ${envs[@]+"${envs[@]}"} SP1_STRESS_REPS="$REPS" cargo test -p sp1-gpu-sys --test metal_stress -- \
      "stress_$fam" --exact --ignored --nocapture --test-threads 1 > "$lg" 2>&1
    rc=$?
    check "$lg" "$L" >&2 || fail=1
    [ $rc = 0 ] || { echo "   [$L] $fam: test FAILED (exit $rc, see $lg)" >&2; fail=1; }
  done
done
echo "== stress status: $([ $fail = 0 ] && echo all passed || echo FAILURES) ($LOG)" >&2
exit $fail
