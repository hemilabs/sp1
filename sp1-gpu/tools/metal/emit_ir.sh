#!/usr/bin/env bash
# G-IR (PLAN 4.4 and 7, item T1): compile every Metal translation unit to LLVM IR text (.ll) and to
# preprocessed source (.i) with the production build's flags (common.sh: -std=metal3.2 -O2
# -mmacosx-version-min=26.0 -I sys/metal/include) plus a setting's flags, for ir_scan.py and
# metal_audit.py. Ported from risc0's tools/metal_audit/emit_ir.sh; SP1 has no generated kernel
# sources, so no OUT_DIR is needed.
#
# usage: emit_ir.sh OUT_DIR [--units "kernels tests"] [--setting O2|O0|Oz|auto-O2|auto-O0|auto-Oz]
#                   [-- extra metal flags...]
# Writes OUT_DIR/<unit>/<stem>.ll, .i, .src (the source path) and .err (compiler messages), and
# OUT_DIR/flags.txt. EMIT_IR_DEBUG=0 drops -gline-tables-only (default on: ir_scan.py reports source
# lines; it does not change code generation). EMIT_IR_JOBS (default 8) compiles in parallel.
# Exit status 2 on a usage error or when no source exists, 3 when a unit fails to compile.
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ $# -ge 1 ] || t1_die "usage: emit_ir.sh OUT_DIR [--units LIST] [--setting NAME] [-- flags...]"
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
[ "${EMIT_IR_DEBUG:-1}" = 0 ] || FLAGS+=(-gline-tables-only)
FLAGS+=(${EXTRA[@]+"${EXTRA[@]}"})
mkdir -p "$OUT"; rm -f "$OUT"/.failed.*
printf '%s\n' "${FLAGS[@]}" > "$OUT/flags.txt"
JOBS=${EMIT_IR_JOBS:-8}
emit() { # unit src
  local unit=$1 src=$2 stem o
  stem=$(t1_stem "$unit" "$src"); o="$OUT/$unit/$stem"
  echo "$src" > "$o.src"
  if ! t1_metal "${FLAGS[@]}" -I "$METAL_INCLUDE" -S -emit-llvm -c "$src" -o "$o.ll" 2> "$o.err" ||
     ! t1_metal "${FLAGS[@]}" -I "$METAL_INCLUDE" -E "$src" -o "$o.i" 2>> "$o.err"; then
    echo "FAIL $src (see $o.err)" >&2; : > "$OUT/.failed.$unit.$stem"
  fi
}
n=0
for u in $UNITS; do
  mkdir -p "$OUT/$u"; rm -f "$OUT/$u"/*.ll "$OUT/$u"/*.i "$OUT/$u"/*.src "$OUT/$u"/*.err
  while IFS= read -r src; do
    [ -n "$src" ] || continue
    emit "$u" "$src" & n=$((n + 1))
    [ $((n % JOBS)) = 0 ] && wait
  done < <(t1_unit_sources "$u")
done
wait
[ "$n" -gt 0 ] || t1_die "no Metal sources in units: $UNITS"
nf=$(find "$OUT" -name '.failed.*' | wc -l | tr -d ' ')
echo "emit_ir.sh: setting $SETTING, units $UNITS: $n translation unit(s), $nf failed -> $OUT" >&2
[ "$nf" = 0 ] || { echo "emit_ir.sh: ERROR: $nf translation unit(s) failed to compile" >&2; exit 3; }
