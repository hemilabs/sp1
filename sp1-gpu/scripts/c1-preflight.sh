#!/usr/bin/env bash
# C1 preflight (docs/metal-port/C1.md): the fork-side checks of "every fork change is gated to
# macOS+metal" that run on the Mac, in minutes, before the Linux and Windows builds that settle it
# (zk-miner's scripts/ci/sp1-fork-check.sh, hours, on another host). It does not replace them: it
# compiles no CUDA/HIP/SYCL kernels, links nothing and runs on another OS.
#
#   sp1-gpu/scripts/c1-preflight.sh [--base REV] [--out DIR] [--skip-check] [--only LIST] [--allow-dirty]
#
# A dirty working tree (uncommitted or untracked files) is refused, so that the audit and the
# check see the same state; --allow-dirty audits and checks the working tree as it is.
#
# 1. lockfile  `cargo metadata --locked`: Cargo.lock is complete for every platform, as the
#              `cargo install --locked` of the Linux and Windows builds needs.
# 2. audit     sp1-gpu/scripts/c1_audit.py (its docstring is the reference), against the merge base of
#              --base (default $SP1_FORK_BASE, else d20bbb645, the hemilabs/sp1 pin the Metal branch
#              started from; move it at each rebase) and HEAD:
#              - changed files: vendor (CUDA/HIP/SYCL sources: FAIL), shared (listed for review: a
#                Rust change there must be under cfg(metal_backend) or an explicit Metal arm, see
#                tests/metal_policy_arms.rs) and metal (non-Rust Metal data, or Rust whose
#                macOS-only #[cfg] gate the audit verified);
#              - declared dependencies added or changed outside a target table whose cfg predicate
#                implies macOS (parsed: not(...) never does, any(...) only if every arm does): FAIL;
#              - the resolved graph for x86_64 Linux and Windows against the --base tree: any
#                package, version, source or feature difference FAILs ([patch], workspace
#                dependencies, lockfile drift); new macOS packages are listed.
# 3. check     `cargo check --locked` of sp1-gpu-server, and of the tests of every workspace package
#              (sp1-gpu/crates and crates/) the diff touches, once per non-Metal backend's Rust: cuda
#              (SP1_GPU_BACKEND=none: the cfgs a CUDA build has, no kernels), hip and sycl (the same
#              plus RUSTFLAGS=--cfg hip_backend or --cfg sycl_backend, which sp1-gpu-sys's build.rs
#              sets on those builds). Each in its own target directory under $CARGO_TARGET_DIR
#              (default target/), so they do not rebuild each other. --only picks backends
#              (cuda,hip,sycl); --skip-check skips this step. A touched package's `cuda` feature
#              (groth16, plonk: compile_error! on macOS) is not compiled, and the summary says so.
#
# Needs Go 1.24+ on PATH (gnark-ffi's build script; `source ~/zkminer/env.sh` here). Logs and
# summary.txt go to --out (default target/c1-preflight). Exit 1 when a step fails, 2 on a usage error.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
base=${SP1_FORK_BASE:-d20bbb645}
out=
skip_check=false
allow_dirty=false
only=cuda,hip,sycl
while [ $# -gt 0 ]; do
  case "$1" in
    --base) base=${2:?}; shift 2 ;;
    --out) out=${2:?}; shift 2 ;;
    --skip-check) skip_check=true; shift ;;
    --allow-dirty) allow_dirty=true; shift ;;
    --only) only=${2:?}; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
    *) echo "c1-preflight: unknown argument: $1" >&2; exit 2 ;;
  esac
done
target=${CARGO_TARGET_DIR:-$root/target}
out=${out:-$target/c1-preflight}
cd "$root"
git rev-parse --verify --quiet "$base^{commit}" > /dev/null || { echo "c1-preflight: --base $base is not a commit" >&2; exit 2; }
if ! $allow_dirty && [ -n "$(git status --porcelain --untracked-files=normal)" ]; then
  echo "c1-preflight: the working tree has uncommitted or untracked files; commit them, or pass" >&2
  echo "  --allow-dirty to audit and check the working tree as it is (untracked files included)" >&2
  exit 2
fi
if [ -n "${RUSTFLAGS:-}" ]; then
  echo "c1-preflight: RUSTFLAGS is set; unset it (this script sets it per backend)" >&2
  exit 2
fi

mkdir -p "$out"
summary=$out/summary.txt
{
  echo "c1-preflight $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "HEAD $(git rev-parse HEAD) ($(git rev-parse --abbrev-ref HEAD)); base $(git rev-parse "$base")"
  echo "$(cargo --version); $(go version 2>/dev/null || echo 'no go on PATH')"
} > "$summary"
rc=0
step() { # <name> <status> <detail>
  echo "$1: $2${3:+ ($3)}" | tee -a "$summary"
  [ "$2" = pass ] || rc=1
}

# 1. lockfile
if cargo metadata --locked --format-version 1 > /dev/null 2> "$out/lockfile.log"; then
  step lockfile pass
else
  step lockfile fail "$out/lockfile.log"
fi

# 2. audit (c1_audit.py; its docstring is the reference). The --base tree is extracted once per
# commit under $target/c1-base/ for the base side of the cargo metadata comparisons.
base_sha=$(git rev-parse "$base^{commit}")
base_tree=$target/c1-base/$base_sha
if [ ! -f "$base_tree/.c1-complete" ]; then
  rm -rf "$base_tree" && mkdir -p "$base_tree"
  git archive "$base_sha" | tar -x -C "$base_tree"
  touch "$base_tree/.c1-complete"
fi
packages=$out/packages.txt
dirty_flag=()
! $allow_dirty || dirty_flag=(--allow-dirty)
if python3 -I "$root/sp1-gpu/scripts/c1_audit.py" --root "$root" --base "$base" --base-tree "$base_tree" \
    --packages "$packages" ${dirty_flag[@]+"${dirty_flag[@]}"} > "$out/audit.txt" 2>&1; then
  step audit pass "$out/audit.txt: $(sed -n 's/^files: \([0-9]*\).*/\1/p' "$out/audit.txt") files"
else
  step audit fail "$out/audit.txt"
  grep -E 'FAIL' "$out/audit.txt" | head -n 20 >&2 || true
fi

# 3. check
if $skip_check; then
  echo "check: skipped" | tee -a "$summary"
else
  # The workspace packages the changed files belong to (sp1-gpu/crates and crates/, from
  # c1_audit.py): their tests, or their library alone for those whose tests need test-artifacts,
  # which embeds guest ELFs that only the Succinct toolchain builds (`include_elf!` fails the check
  # without them).
  tests=()
  libs=()
  [ -f "$packages" ] || : > "$packages"
  while read -r how name feature; do
    case "$how" in
      tests) tests+=(-p "$name") ;;
      lib) libs+=(-p "$name") ;;
      nofeature) echo "check: not compiled here: $name feature '$feature' (compile_error! on macOS); only the Windows CUDA build (groth16_gpu_helper) or a Linux CUDA host compiles it" | tee -a "$summary" ;;
    esac
  done < "$packages"
  echo "check: tests of ${tests[*]+${tests[*]}}; libraries of ${libs[*]+${libs[*]}}" | tee -a "$summary"
  IFS=, read -r -a backends <<< "$only"
  for b in "${backends[@]}"; do
    case "$b" in
      cuda) flags= ;;
      hip) flags="--cfg hip_backend" ;;
      sycl) flags="--cfg sycl_backend" ;;
      *) echo "c1-preflight: --only: unknown backend '$b'" >&2; exit 2 ;;
    esac
    start=$(date +%s)
    if (export SP1_GPU_BACKEND=none CARGO_TARGET_DIR="$target/c1-$b"
        [ -z "$flags" ] || export RUSTFLAGS="$flags"
        set -x
        cargo check --locked -p sp1-gpu-server \
          && { [ ${#tests[@]} = 0 ] || cargo check --locked --tests "${tests[@]}"; } \
          && { [ ${#libs[@]} = 0 ] || cargo check --locked --lib "${libs[@]}"; }) > "$out/check-$b.log" 2>&1; then
      step "check $b" pass "$(( $(date +%s) - start ))s, $(grep -c '^warning' "$out/check-$b.log" || true) warnings"
    else
      step "check $b" fail "$out/check-$b.log"
      tail -n 30 "$out/check-$b.log" >&2
    fi
  done
fi
echo "c1-preflight: $( [ $rc = 0 ] && echo pass || echo FAIL ); summary in $summary"
exit $rc
