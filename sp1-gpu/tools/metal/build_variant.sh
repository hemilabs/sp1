#!/usr/bin/env bash
# Build each unit's Metal library at one G-IR setting (item T1): OUT_DIR/<unit>.metallib from
# OUT_DIR/air/<unit>/*.air, with the production flags (common.sh) plus the setting's flags. The O2
# kernels library has the flags of the embedded sp1_gpu.metallib (sys/build_metal.rs); the other
# settings are the -O0/-Oz and compiler-inlining variants that the stress gate (run_stress.sh) loads
# and that ir_scan.py --scan-metallib / metal_audit.py check.
#
# usage: build_variant.sh OUT_DIR [--units "kernels tests"] [--setting NAME] [-- extra flags...]
# BUILD_DEBUG=1 adds -gline-tables-only (as emit_ir.sh does by default). Exit 3 on a compile error.
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || t1_die "usage: build_variant.sh OUT_DIR [--units LIST] [--setting NAME] [-- flags...]"
OUT=$1; shift
UNITS="kernels tests"; SETTING=O2; EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --units) UNITS=$2; shift 2 ;;
    --setting) SETTING=$2; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) t1_die "unknown argument '$1'" ;;
  esac
done
FLAGS=()
while IFS= read -r f; do [ -n "$f" ] && FLAGS+=("$f"); done < <(t1_base_flags; t1_setting_flags "$SETTING")
[ "${BUILD_DEBUG:-0}" = 1 ] && FLAGS+=(-gline-tables-only)
FLAGS+=(${EXTRA[@]+"${EXTRA[@]}"})
mkdir -p "$OUT"
for u in $UNITS; do
  A="$OUT/air/$u"; rm -rf "$A"; mkdir -p "$A"; rm -f "$OUT/$u.metallib"
  n=0
  while IFS= read -r src; do
    [ -n "$src" ] || continue
    t1_metal "${FLAGS[@]}" -I "$METAL_INCLUDE" -c "$src" -o "$A/$(t1_stem "$u" "$src").air" ||
      { echo "build_variant.sh: ERROR: $src failed to compile" >&2; exit 3; }
    n=$((n + 1))
  done < <(t1_unit_sources "$u")
  [ "$n" -gt 0 ] || t1_die "no sources in unit $u"
  t1_metallib "$A"/*.air -o "$OUT/$u.metallib" || { echo "build_variant.sh: ERROR: metallib $u" >&2; exit 3; }
  printf '%s\n' "${FLAGS[@]}" > "$OUT/$u.flags"
  echo "build_variant.sh: $OUT/$u.metallib ($n TU, setting $SETTING)" >&2
done
