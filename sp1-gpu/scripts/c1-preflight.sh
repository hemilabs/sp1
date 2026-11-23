#!/usr/bin/env bash
# C1 preflight (docs/metal-port/C1.md): the fork-side checks of "every fork change is gated to
# macOS+metal" that run on the Mac, in minutes, before the Linux and Windows builds that settle it
# (zk-miner's scripts/ci/sp1-fork-check.sh, hours, on another host). It does not replace them: it
# compiles no CUDA/HIP/SYCL kernels, links nothing and runs on another OS.
#
#   sp1-gpu/scripts/c1-preflight.sh [--base REV] [--out DIR] [--skip-check] [--only LIST]
#
# 1. lockfile  `cargo metadata --locked`: Cargo.lock is complete for every platform, as the
#              `cargo install --locked` of the Linux and Windows builds needs.
# 2. audit     The files changed since --base (default $SP1_FORK_BASE, else d20bbb645, the hemilabs/sp1
#              pin the Metal branch started from; move it at each rebase), sorted into:
#              - metal: Metal-only paths (sys/metal/, sys/src/metal/, build_metal.rs, tests/metal_*,
#                tools/metal/, docs/metal-port/, scripts/metal-env.sh, this script); never built
#                for another backend;
#              - vendor: CUDA/HIP/SYCL sources (sys/lib/, sys/include/, sys/sppark/, CMakeLists.txt,
#                *.cu, *.cuh, *.hip, *.cpp under sys/): FAIL, they reach every non-Mac build ungated;
#              - shared: everything else, listed with its size for review (a Rust change there must be
#                under cfg(metal_backend) or an explicit Metal arm: see tests/metal_policy_arms.rs).
#              Every Cargo.toml dependency added since --base outside a `cfg(target_os = "macos")`
#              target table: FAIL ([dev-dependencies] are listed, not failed).
# 3. check     `cargo check --locked` of sp1-gpu-server, and of the tests of every sp1-gpu crate the
#              diff touches, once per non-Metal backend's Rust: cuda (SP1_GPU_BACKEND=none: the cfgs a
#              CUDA build has, no kernels), hip and sycl (the same plus RUSTFLAGS=--cfg hip_backend or
#              --cfg sycl_backend, which sp1-gpu-sys's build.rs sets on those builds). Each in its own
#              target directory under $CARGO_TARGET_DIR (default target/), so they do not rebuild each
#              other. --only picks backends (cuda,hip,sycl); --skip-check skips this step.
#
# Needs Go 1.24+ on PATH (gnark-ffi's build script; `source ~/zkminer/env.sh` here). Logs and
# summary.txt go to --out (default target/c1-preflight). Exit 1 when a step fails, 2 on a usage error.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
base=${SP1_FORK_BASE:-d20bbb645}
out=
skip_check=false
only=cuda,hip,sycl
while [ $# -gt 0 ]; do
  case "$1" in
    --base) base=${2:?}; shift 2 ;;
    --out) out=${2:?}; shift 2 ;;
    --skip-check) skip_check=true; shift ;;
    --only) only=${2:?}; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
    *) echo "c1-preflight: unknown argument: $1" >&2; exit 2 ;;
  esac
done
target=${CARGO_TARGET_DIR:-$root/target}
out=${out:-$target/c1-preflight}
mkdir -p "$out"
cd "$root"
git rev-parse --verify --quiet "$base^{commit}" > /dev/null || { echo "c1-preflight: --base $base is not a commit" >&2; exit 2; }
if [ -n "${RUSTFLAGS:-}" ]; then
  echo "c1-preflight: RUSTFLAGS is set; unset it (this script sets it per backend)" >&2
  exit 2
fi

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

# 2. audit
if python3 -I - "$base" > "$out/audit.txt" 2>&1 <<'PY'
import re
import subprocess
import sys

base = sys.argv[1]


def git(*a):
    return subprocess.run(['git', *a], check=True, capture_output=True, text=True).stdout


METAL = [r'^sp1-gpu/crates/sys/metal/', r'^sp1-gpu/crates/sys/src/metal/', r'^sp1-gpu/crates/sys/build_metal\.rs$',
         r'^sp1-gpu/crates/sys/tests/metal_', r'^sp1-gpu/crates/sys/tests/metal/', r'^sp1-gpu/tools/metal/',
         r'^sp1-gpu/docs/metal-port/', r'^sp1-gpu/scripts/metal-env\.sh$', r'^sp1-gpu/scripts/c1-preflight\.sh$']
VENDOR = [r'^sp1-gpu/crates/sys/lib/', r'^sp1-gpu/crates/sys/include/', r'^sp1-gpu/crates/sys/sppark/',
          r'(^|/)CMakeLists\.txt$', r'\.cuh?$', r'\.hip$', r'^sp1-gpu/crates/sys/.*\.(cpp|hpp)$']
rows = []
for line in git('diff', '--numstat', '--no-renames', f'{base}...HEAD').splitlines():
    add, rem, path = line.split('\t')
    kind = ('metal' if any(re.search(p, path) for p in METAL)
            else 'vendor' if any(re.search(p, path) for p in VENDOR) else 'shared')
    rows.append((kind, path, add, rem))
fail = False
for kind in ('vendor', 'shared', 'metal'):
    sel = [r for r in rows if r[0] == kind]
    print(f'{kind}: {len(sel)} files')
    for _, path, add, rem in sel:
        print(f'  {path} (+{add} -{rem})')
    if kind == 'vendor' and sel:
        fail = True
        print('  FAIL: CUDA/HIP/SYCL sources changed; every non-Mac build compiles them')


def deps(text):
    """{(table, name)} of a Cargo.toml's dependencies, table being dependencies, build-dependencies
    or dev-dependencies, prefixed with the target cfg for target tables."""
    out = set()
    table = None
    for ln in text.splitlines():
        s = ln.split('#', 1)[0].strip()
        if not s:
            continue
        m = re.fullmatch(r'\[(.+)\]', s)
        if m:
            h = m.group(1).strip()
            mm = re.fullmatch(r"(?:target\.(.+?)\.)?((?:build-|dev-)?dependencies)(?:\.([A-Za-z0-9_-]+))?", h)
            table = None
            if mm:
                t = (f'target.{mm.group(1)}.' if mm.group(1) else '') + mm.group(2)
                if mm.group(3):
                    out.add((t, mm.group(3)))
                else:
                    table = t
            continue
        if table:
            m = re.match(r'([A-Za-z0-9_-]+)\s*(=|\.)', s)
            if m:
                out.add((table, m.group(1)))
    return out


for path in git('diff', '--name-only', '--no-renames', f'{base}...HEAD', '--', '*Cargo.toml').split():
    new = deps(open(path).read())
    try:
        old = deps(git('show', f'{base}:{path}'))
    except subprocess.CalledProcessError:
        old = set()
    for table, name in sorted(new - old):
        macos = table.startswith('target.') and 'target_os = "macos"' in table.replace("'", '"')
        if macos:
            verdict = 'ok (macOS only)'
        elif table.endswith('dev-dependencies'):
            verdict = 'review (dev-dependency: tests only, every platform)'
        else:
            verdict = 'FAIL (reaches every platform)'
            fail = True
        print(f'new dependency: {path} [{table}] {name}: {verdict}')
    for table, name in sorted(old - new):
        print(f'removed dependency: {path} [{table}] {name}: review')
sys.exit(1 if fail else 0)
PY
then
  step audit pass "$out/audit.txt: $(grep -c '^  sp1-gpu\|^  [^ ]' "$out/audit.txt" || true) files"
else
  step audit fail "$out/audit.txt"
fi

# 3. check
if $skip_check; then
  echo "check: skipped" | tee -a "$summary"
else
  # The sp1-gpu crates the diff touches, by package name: their tests, or their library alone for
  # those whose tests need test-artifacts, which embeds guest ELFs that only the Succinct toolchain
  # builds (`include_elf!` fails the check without them).
  tests=()
  libs=()
  while IFS= read -r dir; do
    [ -f "$dir/Cargo.toml" ] || continue
    name=$(sed -n 's/^name *= *"\(.*\)"/\1/p' "$dir/Cargo.toml" | head -1)
    [ -n "$name" ] || continue
    if grep -q '^test-artifacts' "$dir/Cargo.toml"; then libs+=(-p "$name"); else tests+=(-p "$name"); fi
  done < <(git diff --name-only "$base...HEAD" -- sp1-gpu/crates | cut -d/ -f1-3 | sort -u)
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
