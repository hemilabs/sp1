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
set -uo pipefail
. "$(dirname "$0")/common.sh"
LOG=${1:?usage: metal_gates.sh LOG_DIR}
mkdir -p "$LOG"; LOG=$(cd "$LOG" && pwd)
PY="${SP1_PYTHON:-python3}"
SETTINGS=${GATES_SETTINGS:-$T1_SETTINGS}
FT=${GATES_FAIL_TIERS:-ASPI}
fail=0; summary=()
step() { # name, command...
  local name=$1; shift
  if "$@" > "$LOG/$name.log" 2>&1; then summary+=("PASS $name"); else summary+=("FAIL $name (see $LOG/$name.log)"); fail=1; fi
  tail -n 3 "$LOG/$name.log" | sed "s/^/   [$name] /" >&2
}
{
  echo "metal_gates.sh $(date -u +%Y-%m-%dT%H:%M:%SZ) in $SP1_GPU ($(git -C "$SP1_GPU" rev-parse --short HEAD 2>/dev/null))"
  echo "metal: $(t1_metal --version 2>&1 | head -1)"
  echo "macOS: $(sw_vers -productVersion 2>/dev/null) $(sw_vers -buildVersion 2>/dev/null)"
  echo "base flags: $(t1_base_flags | tr '\n' ' ')"
  echo "auto flags: $(t1_auto_inline_flags | tr '\n' ' ')"
  env | grep -E '^(ZKMINER_MACOS_MIN|METAL_TC|SP1_|GATES_|MACOSX_DEPLOYMENT_TARGET)=' | sort
} | tee "$LOG/env.log" >&2

[ "${GATES_SKIP_SELFTEST:-0}" = 1 ] || step selftest "$PY" -I "$T1_TOOLS/test_tools.py"
if [ "${GATES_SKIP_TABLE:-0}" != 1 ]; then
  step table-check "$PY" "$T1_TOOLS/gen_kernel_table.py" --check
  [ -e "$T1_TOOLS/test_gen_kernel_table.py" ] && step table-selftest "$PY" -I "$T1_TOOLS/test_gen_kernel_table.py"
fi
for S in $SETTINGS; do
  step "ir-$S" bash -c '"$1/emit_ir.sh" "$2/ir/$3" --setting "$3" && "$4" -I "$1/ir_scan.py" --json "$2/ir/$3.scan.json" --tiers ASPI --fail-tiers "$5" "$2/ir/$3"' _ "$T1_TOOLS" "$LOG" "$S" "$PY" "$FT"
  step "audit-$S" "$PY" -I "$T1_TOOLS/metal_audit.py" --json "$LOG/ir/$S.audit.json" "$LOG/ir/$S"
  step "lib-$S" bash -c '"$1/build_variant.sh" "$2/lib/$3" --setting "$3" || exit 1; rc=0
    for u in kernels tests; do "$4" -I "$1/ir_scan.py" --scan-metallib "$2/lib/$3/$u.metallib" "$2/ir/$3/$u" || rc=1; done
    "$4" -I "$1/metal_audit.py" "$2/lib/$3/kernels.metallib" "$2/lib/$3/tests.metallib" || rc=1; exit $rc' _ "$T1_TOOLS" "$LOG" "$S" "$PY"
done
step loops "$PY" -I "$T1_TOOLS/ir_scan.py" --scan-loops "$LOG/ir"

# The production library that cargo built (H0's build_metal.rs) and the tests embed.
PROD=${SP1_METALLIB:-}
if [ -z "$PROD" ]; then
  for t in "${CARGO_TARGET_DIR:-}" "$SP1_GPU/../target" "$SP1_GPU/target"; do
    [ -n "$t" ] && [ -d "$t" ] || continue
    PROD=$(find "$t" -path '*/build/sp1-gpu-sys*/out/sp1_gpu.metallib' -type f -print0 2>/dev/null | xargs -0 ls -t 2>/dev/null | head -1)
    [ -n "$PROD" ] && break
  done
fi
if [ -n "$PROD" ] && [ -e "$PROD" ] && [ -d "$LOG/ir/O2/kernels" ]; then
  step prod bash -c 'echo "production library: $5"; rc=0
    "$4" -I "$1/ir_scan.py" --scan-metallib "$5" "$2/ir/O2/kernels" || rc=1
    "$4" -I "$1/metal_audit.py" "$5" || rc=1
    if cmp -s "$5" "$2/lib/O2/kernels.metallib"; then echo "identical to the O2 kernels library built here"
    else echo "note: differs in bytes from the O2 kernels library built here (scan-metallib above decides)"; fi
    exit $rc' _ "$T1_TOOLS" "$LOG" O2 "$PY" "$PROD"
else
  summary+=("SKIP prod (no cargo-built sp1_gpu.metallib found; set SP1_METALLIB)")
fi
echo "== metal_gates summary ($LOG)" >&2
printf '   %s\n' "${summary[@]}" >&2
printf '%s\n' "${summary[@]}" > "$LOG/summary.txt"
exit $fail
