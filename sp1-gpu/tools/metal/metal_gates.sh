#!/usr/bin/env bash
# The static Metal gates of PLAN section 7 (G-IR, plus the kernel-table golden check), in one run
# (item T1; `make -C sp1-gpu/tools/metal metal-gates`). No GPU is used.
#
#   source ~/zkminer/env.sh
#   sp1-gpu/tools/metal/metal_gates.sh LOG_DIR
#
# Steps (each failure is reported and the run continues; exit 1 if any failed):
#   selftest   test_tools.py: the tools find every positive control in controls/ (and nothing else)
#   table      gen_kernel_table.py --check and its self-tests (H2)
#   for each setting of T1_SETTINGS (O2 O0 Oz auto-O2 auto-O0 auto-Oz; GATES_SETTINGS overrides):
#     ir       emit_ir.sh (units kernels tests) + ir_scan.py --fail-tiers ASPI (GATES_FAIL_TIERS)
#     audit    metal_audit.py on the IR (threadgroup bytes, shuffle lanes, simd32, i128)
#     lib      build_variant.sh, then ir_scan.py --scan-metallib and metal_audit.py on each library
#   loops      ir_scan.py --scan-loops over the preprocessed sources of every setting
#   prod       the cargo-built sp1_gpu.metallib (SP1_METALLIB, else the newest under
#              $CARGO_TARGET_DIR or <worktree>/target): --scan-metallib against the O2 IR,
#              metal_audit.py, and byte comparison with the O2 kernels library built here
# Logs: LOG_DIR/<step>[-<setting>].log; the summary is printed at the end.
#
# Split runs (T1b, PLAN E-W2-5): one full run takes longer than the 10-minute limit of a foreground
# command (the -O0 IR is ~425 MB; its ir_scan alone took 311-360 s with 8 jobs), so the run can be
# split into invocations on one LOG_DIR, each well under 10 minutes:
#   GATES_STEPS="selftest table"                   metal_gates.sh LOG    (or make metal-gates-common)
#   GATES_STEPS="ir audit lib" GATES_SETTINGS=<S>  metal_gates.sh LOG    (make metal-gates-setting S=<S>),
#                                                                         once per setting; at O0
#                                                                         also per step (ir, then
#                                                                         "audit lib") on a loaded machine
#   GATES_STEPS="loops prod"                       metal_gates.sh LOG    (make metal-gates-final)
# GATES_STEPS (default: all seven) selects steps by name. Each step's result is kept in
# LOG_DIR/status/<step>, and every invocation rebuilds LOG_DIR/summary.txt from all of them: one
# line per step with its time, MISSING for a step of the six settings not run yet, and a final
# `verdict:` line (PASS only when every step passed; a skipped prod is not a pass). The exit
# status covers the steps of this invocation only.
# IR_SCAN_JOBS (ir_scan.py's parallel files) defaults here to min(8, CPUs); a -O0 file peaks at about
# 1.2 GB of Python memory, so 8 jobs stay under 10 GB.
set -uo pipefail
. "$(dirname "$0")/common.sh"
LOG=${1:?usage: metal_gates.sh LOG_DIR}
mkdir -p "$LOG"; LOG=$(cd "$LOG" && pwd)
PY="${SP1_PYTHON:-python3}"
SETTINGS=${GATES_SETTINGS:-$T1_SETTINGS}
FT=${GATES_FAIL_TIERS:-ASPI}
STEPS=" ${GATES_STEPS:-selftest table ir audit lib loops prod} "
for x in $STEPS; do
  case $x in selftest|table|ir|audit|lib|loops|prod) ;; *) t1_die "unknown step '$x' in GATES_STEPS" ;; esac
done
for S in $SETTINGS; do t1_setting_flags "$S" > /dev/null; done
want() { [[ "$STEPS" == *" $1 "* ]]; }
if [ -z "${IR_SCAN_JOBS:-}" ]; then
  n=$(sysctl -n hw.ncpu 2>/dev/null || echo 1); IR_SCAN_JOBS=$((n < 8 ? n : 8))
fi
export IR_SCAN_JOBS
mkdir -p "$LOG/status"
fail=0
step() { # name, command...
  local name=$1 t0 dt res; shift
  t0=$(date +%s)
  if "$@" > "$LOG/$name.log" 2>&1; then res=PASS; else res=FAIL; fail=1; fi
  dt=$(($(date +%s) - t0))
  if [ $res = PASS ]; then echo "PASS $name (${dt} s)"; else echo "FAIL $name (${dt} s; see $LOG/$name.log)"; fi > "$LOG/status/$name"
  tail -n 3 "$LOG/$name.log" | sed "s/^/   [$name] /" >&2
  echo "   [$name] $res in ${dt} s" >&2
}
{
  echo "metal_gates.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) in $SP1_GPU ($(git -C "$SP1_GPU" rev-parse --short HEAD 2>/dev/null))"
  echo "metal: $(t1_metal --version 2>&1 | head -1)"
  echo "macOS: $(sw_vers -productVersion 2>/dev/null) $(sw_vers -buildVersion 2>/dev/null)"
  echo "base flags: $(t1_base_flags | tr '\n' ' ')"
  echo "auto flags: $(t1_auto_inline_flags | tr '\n' ' ')"
  echo "steps: $STEPS; settings: $SETTINGS; IR_SCAN_JOBS=$IR_SCAN_JOBS"
  env | grep -E '^(ZKMINER_MACOS_MIN|METAL_TC|SP1_|GATES_|MACOSX_DEPLOYMENT_TARGET)=' | sort
} | tee -a "$LOG/env.log" >&2

want selftest && [ "${GATES_SKIP_SELFTEST:-0}" != 1 ] && step selftest "$PY" -I "$T1_TOOLS/test_tools.py"
if want table && [ "${GATES_SKIP_TABLE:-0}" != 1 ]; then
  step table-check "$PY" "$T1_TOOLS/gen_kernel_table.py" --check
  [ -e "$T1_TOOLS/test_gen_kernel_table.py" ] && step table-selftest "$PY" -I "$T1_TOOLS/test_gen_kernel_table.py"
fi
for S in $SETTINGS; do
  want ir && step "ir-$S" bash -c '"$1/emit_ir.sh" "$2/ir/$3" --setting "$3" && "$4" -I "$1/ir_scan.py" --json "$2/ir/$3.scan.json" --tiers ASPI --fail-tiers "$5" "$2/ir/$3"' _ "$T1_TOOLS" "$LOG" "$S" "$PY" "$FT"
  want audit && step "audit-$S" "$PY" -I "$T1_TOOLS/metal_audit.py" --json "$LOG/ir/$S.audit.json" "$LOG/ir/$S"
  want lib && step "lib-$S" bash -c '"$1/build_variant.sh" "$2/lib/$3" --setting "$3" || exit 1; rc=0
    for u in kernels tests; do "$4" -I "$1/ir_scan.py" --scan-metallib "$2/lib/$3/$u.metallib" "$2/ir/$3/$u" || rc=1; done
    "$4" -I "$1/metal_audit.py" "$2/lib/$3/kernels.metallib" "$2/lib/$3/tests.metallib" || rc=1; exit $rc' _ "$T1_TOOLS" "$LOG" "$S" "$PY"
done
if want loops; then
  # every setting's preprocessed sources (a split run's earlier invocations wrote them)
  missing=""; for S in $T1_SETTINGS; do [ -d "$LOG/ir/$S/kernels" ] || missing="$missing $S"; done
  step loops bash -c '[ -z "$4" ] || echo "note: no IR yet for setting(s):$4 (the loop scan covers the others)"
    "$1" -I "$2/ir_scan.py" --scan-loops "$3/ir"' _ "$PY" "$T1_TOOLS" "$LOG" "$missing"
fi

# The production library that cargo built (H0's build_metal.rs) and the tests embed.
PROD=${SP1_METALLIB:-}
if [ -z "$PROD" ]; then
  for t in "${CARGO_TARGET_DIR:-}" "$SP1_GPU/../target" "$SP1_GPU/target"; do
    [ -n "$t" ] && [ -d "$t" ] || continue
    PROD=$(find "$t" -path '*/build/sp1-gpu-sys*/out/sp1_gpu.metallib' -type f -print0 2>/dev/null | xargs -0 ls -t 2>/dev/null | head -1)
    [ -n "$PROD" ] && break
  done
fi
if ! want prod; then
  :
elif [ -n "$PROD" ] && [ -e "$PROD" ] && [ -d "$LOG/ir/O2/kernels" ]; then
  step prod bash -c 'echo "production library: $5"; rc=0
    "$4" -I "$1/ir_scan.py" --scan-metallib "$5" "$2/ir/O2/kernels" || rc=1
    "$4" -I "$1/metal_audit.py" "$5" || rc=1
    if cmp -s "$5" "$2/lib/O2/kernels.metallib"; then echo "identical to the O2 kernels library built here"
    else echo "note: differs in bytes from the O2 kernels library built here (scan-metallib above decides)"; fi
    exit $rc' _ "$T1_TOOLS" "$LOG" O2 "$PY" "$PROD"
else
  echo "SKIP prod (no cargo-built sp1_gpu.metallib found, or no O2 IR in $LOG; set SP1_METALLIB)" > "$LOG/status/prod"
fi

# The summary of every step run on LOG (this and earlier invocations), in the order of a full run.
expected="selftest table-check table-selftest"
for S in $T1_SETTINGS; do expected="$expected ir-$S audit-$S lib-$S"; done
expected="$expected loops prod"
{
  ok=1
  for name in $expected; do
    if [ -s "$LOG/status/$name" ]; then cat "$LOG/status/$name"; grep -q '^PASS ' "$LOG/status/$name" || ok=0
    elif [ "$name" = table-selftest ] && [ ! -e "$T1_TOOLS/test_gen_kernel_table.py" ]; then :
    else echo "MISSING $name"; ok=0; fi
  done
  for f in "$LOG"/status/*; do  # steps of settings outside the six (e.g. GATES_SETTINGS=O1)
    [ -e "$f" ] || continue
    case " $expected " in *" $(basename "$f") "*) ;; *) cat "$f"; grep -q '^PASS ' "$f" || ok=0 ;; esac
  done
  if [ $ok = 1 ]; then echo "verdict: PASS (every step of the six settings passed)"
  else echo "verdict: NOT PASSED (a step failed, was skipped or has not run yet)"; fi
} > "$LOG/summary.txt"
echo "== metal_gates summary ($LOG)" >&2
sed 's/^/   /' "$LOG/summary.txt" >&2
exit $fail
