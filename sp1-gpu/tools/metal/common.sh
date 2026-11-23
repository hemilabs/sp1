# shellcheck shell=bash
# Shared settings of the SP1 Metal gate tools (item T1). Sourced by emit_ir.sh, build_variant.sh,
# metal_gates.sh and run_stress.sh; bash only.
#
# The flags are the production build's (sys/build_metal.rs, item H0): -std=metal3.2 -O2
# -mmacosx-version-min=<ZKMINER_MACOS_MIN, default 26.0; `sdk` drops the flag>, include dir
# sys/metal/include. Callers append their extra flags after these, so a later -O wins.

T1_TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SP1_GPU=$(cd "$T1_TOOLS/../.." && pwd)
SYS="$SP1_GPU/crates/sys"
METAL_SRC="$SYS/metal"
METAL_INCLUDE="$METAL_SRC/include"

t1_die() { echo "$(basename "$0"): ERROR: $*" >&2; exit 2; }

# The metal compiler: $METAL_TC/usr/bin/metal, else `xcrun -sdk macosx metal`, else PATH (H0's order).
t1_metal() {
  if [ -n "${METAL_TC:-}" ] && [ -x "$METAL_TC/usr/bin/metal" ]; then "$METAL_TC/usr/bin/metal" "$@"
  else xcrun -sdk macosx metal "$@"; fi
}
t1_metallib() {
  if [ -n "${METAL_TC:-}" ] && [ -x "$METAL_TC/usr/bin/metallib" ]; then "$METAL_TC/usr/bin/metallib" "$@"
  else xcrun -sdk macosx metallib "$@"; fi
}
t1_objdump() {
  if [ -n "${METAL_TC:-}" ] && [ -x "$METAL_TC/usr/bin/metal-objdump" ]; then "$METAL_TC/usr/bin/metal-objdump" "$@"
  else xcrun -sdk macosx metal-objdump "$@"; fi
}

# The minimum macOS flag, validated like build_metal.rs MacosMin::parse.
t1_macos_min_flags() {
  local v=${ZKMINER_MACOS_MIN:-26.0}
  v=$(echo "$v" | tr -d '[:space:]'); [ -n "$v" ] || v=26.0
  if [ "$v" = sdk ]; then return 0; fi
  [[ "$v" =~ ^[0-9]+\.[0-9]+$ ]] || t1_die "ZKMINER_MACOS_MIN must be <major>.<minor> or sdk (got '$v')"
  echo "-mmacosx-version-min=$v"
}

# The production flags, one per line.
t1_base_flags() {
  echo "-std=metal3.2"; echo "-O2"
  t1_macos_min_flags
}

# The compiler-inlining variant ("auto"): every header macro of the form
#   #ifndef X_FN
#   #define X_FN inline __attribute__((always_inline, internal_linkage))
# is redefined without always_inline, so the compiler decides the inlining (F1's convention,
# kb31.h). One -D flag per line.
t1_auto_inline_flags() {
  find "$METAL_INCLUDE" -type f \( -name '*.h' -o -name '*.hpp' -o -name '*.metal' \) -print0 2>/dev/null |
    xargs -0 grep -h -E '^#define [A-Z0-9_]+_FN inline __attribute__\(\(always_inline, internal_linkage\)\)' 2>/dev/null |
    awk '{print $2}' | sort -u | while read -r m; do
      echo "-D$m=inline __attribute__((internal_linkage))"
    done
}

# The six G-IR settings (PLAN 7): name -> extra flags (after the base flags).
T1_SETTINGS="O2 O0 Oz auto-O2 auto-O0 auto-Oz"
# t1_setting_flags NAME: the extra flags of setting NAME, one per line.
t1_setting_flags() {
  case $1 in
    O2) ;;
    O0|Oz|Os|O1|O3) echo "-$1" ;;
    auto-*) echo "-${1#auto-}"; t1_auto_inline_flags ;;
    *) t1_die "unknown setting '$1' (known: $T1_SETTINGS)" ;;
  esac
}

# The sources of a unit, one per line, sorted: kernels = the production library
# (sys/metal/kernels/**), tests = the test kernels (sys/metal/tests/**), controls = T1's positive
# controls (tools/metal/controls/*.metal; never gated, they must be flagged).
t1_unit_sources() {
  case $1 in
    kernels) find "$METAL_SRC/kernels" -type f -name '*.metal' ! -name '.*' | LC_ALL=C sort ;;
    tests) [ -d "$METAL_SRC/tests" ] && find "$METAL_SRC/tests" -type f -name '*.metal' ! -name '.*' | LC_ALL=C sort ;;
    controls) find "$T1_TOOLS/controls" -type f -name '*.metal' | LC_ALL=C sort ;;
    *) t1_die "unknown unit '$1' (known: kernels tests controls)" ;;
  esac
}
t1_unit_root() {
  case $1 in kernels) echo "$METAL_SRC/kernels" ;; tests) echo "$METAL_SRC/tests" ;; controls) echo "$T1_TOOLS/controls" ;; esac
}
# A source's output stem: its path under the unit root, with / as __.
t1_stem() { local rel=${2#"$(t1_unit_root "$1")/"}; rel=${rel%.metal}; echo "${rel//\//__}"; }
