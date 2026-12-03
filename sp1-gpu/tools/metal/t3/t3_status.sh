#!/usr/bin/env bash
# T3 (docs/metal-port/PLAN.md section 6): build the sp1-gpu crate tests for Metal and run every test in
# a process of its own under one `gpu-run --light` (tests over that budget once more under exclusive
# `gpu-run`), then write docs/metal-port/T3-status.md.
#
#   sp1-gpu/tools/metal/t3/t3_status.sh [--only REGEX] [--timeout S] [--no-report] [--out DIR]
#   sp1-gpu/tools/metal/t3/t3_status.sh --report-from "DIR1 DIR2 ..."   # one report over several runs
#
# The package set is the GitHub "Run GPU cargo test" job's (.github/workflows/pr.yml), in --release,
# as CI runs it. Needs: `source ~/zkminer/env.sh` (Metal toolchain, Go), memguard running, and
# CARGO_TARGET_DIR set to the worktree's own target dir (PLAN section 5). Logs and the TSV go to
# --out (default ~/zkminer/scratch/sp1/T3/<UTC timestamp>), never /private/tmp.
#
# --only REGEX limits the run to tests whose "<package> <target> <test>" matches (a kernel item runs
# its crates this way); the report is then written next to the TSV, not into docs, unless --report-docs.
# A full run takes longer than one foreground command may (PLAN section 5: foreground, with timeouts),
# so it can be split into --only groups with --no-report and joined with --report-from, which writes
# docs/metal-port/T3-status.md from the groups' TSVs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"   # sp1-gpu
root="$(cd "$repo/.." && pwd)"         # the fork
only="" timeout=600 report=1 report_docs=0 report_from=""
out="$HOME/zkminer/scratch/sp1/T3/$(date -u +%Y%m%dT%H%M%SZ)"
while [ $# -gt 0 ]; do
  case "$1" in
    --only) only="$2"; shift 2 ;;
    --timeout) timeout="$2"; shift 2 ;;
    --no-report) report=0; shift ;;
    --report-docs) report_docs=1; shift ;;
    --out) out="$2"; shift 2 ;;
    --report-from) report_from="$2"; shift 2 ;;
    *) echo "t3_status.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$only" ] || report_docs=1
export SP1_GPU_TEST_FIB_STDIN_N="${SP1_GPU_TEST_FIB_STDIN_N:-10}"
if [ -n "$report_from" ]; then
  results_args=()
  for d in $report_from; do
    if [ -f "$d/results-merged.tsv" ]; then results_args+=(--results "$d/results-merged.tsv")
    else results_args+=(--results "$d/results.tsv"); fi
  done
  first="${report_from%% *}"
  head -1 "$first/env.txt"
  md="$repo/docs/metal-port/T3-status.md"
  commit="$(head -1 "$first/env.txt" | cut -d' ' -f3)"
  logs="$report_from"
  run_args=" (--only groups joined with --report-from)"
else
: "${CARGO_TARGET_DIR:?set CARGO_TARGET_DIR to the own target dir of this worktree}"
command -v gpu-run >/dev/null || { echo "t3_status.sh: gpu-run not on PATH (source ~/zkminer/env.sh)" >&2; exit 2; }
pgrep -f "bin/memguard" >/dev/null || { echo "t3_status.sh: memguard is not running (memguard-start)" >&2; exit 2; }
mkdir -p "$out"

# shellcheck source=/dev/null
source "$repo/scripts/metal-env.sh"
export SP1_SKIP_PROGRAM_BUILD=true
# The stand-in fibonacci ELF reads n (prepare_elfs.sh); 10 is the n of the real test artifact (set above).
"$here/prepare_elfs.sh" "$CARGO_TARGET_DIR" | tee "$out/elfs.txt"

packages=(sp1-gpu-air sp1-gpu-basefold sp1-gpu-challenger sp1-gpu-commit sp1-gpu-cudart
  sp1-gpu-jagged-assist sp1-gpu-jagged-sumcheck sp1-gpu-jagged-tracegen sp1-gpu-logup-gkr
  sp1-gpu-merkle-tree sp1-gpu-prover sp1-gpu-server sp1-gpu-shard-prover sp1-gpu-sys sp1-gpu-tracegen
  sp1-gpu-tracing sp1-gpu-utils sp1-gpu-zerocheck)
pargs=()
for p in "${packages[@]}"; do pargs+=(-p "$p"); done
(cd "$root" && cargo test --release --no-run --message-format=json "${pargs[@]}") \
  > "$out/bins.json" 2> "$out/build.log"

{
  commit="$(git -C "$root" rev-parse --short HEAD)"
  git -C "$root" diff --quiet HEAD || commit="$commit+dirty"
  echo "# $(date -u +%FT%TZ) $commit $(sysctl -n machdep.cpu.brand_string)"
  env | grep -E 'THRESHOLD|SLOTS|WORKER|SP1_|RISC0_METAL|MTL_' | sort || true
} > "$out/env.txt"

gpu-run --light --wait 3600 --tag T3-status -- \
  python3 "$here/t3_status.py" run --bins "$out/bins.json" --out "$out/results.tsv" \
    --logs "$out/logs" --timeout "$timeout" ${only:+--only "$only"} 2>&1 | tee "$out/run.log"

# Tests that did not fit the light class rerun once, one at a time, under the exclusive heavy class
# (PLAN section 5: an SP1 shard test is "heavy exclusive"; never two heavy SP1 processes at once).
results="$out/results.tsv"
if grep -q "	over-budget	" "$results"; then
  gpu-run --wait 3600 --tag T3-status-heavy -- \
    python3 "$here/t3_status.py" run --bins "$out/bins.json" --out "$out/results-heavy.tsv" \
      --logs "$out/logs" --timeout "$timeout" --class heavy --retry "$results" 2>&1 | tee "$out/run-heavy.log"
  python3 "$here/t3_status.py" merge --base "$results" --update "$out/results-heavy.tsv" \
    --out "$out/results-merged.tsv"
  results="$out/results-merged.tsv"
fi

[ "$report" = 1 ] || exit 0
md="$out/T3-status.md"
[ "$report_docs" = 1 ] && md="$repo/docs/metal-port/T3-status.md"
results_args=(--results "$results")
commit="$(head -1 "$out/env.txt" | cut -d' ' -f3)"
logs="$out"
run_args="${only:+ --only $only}"
fi

case "$commit" in *+dirty) commit_note=" (+dirty: built with uncommitted changes)" ;; esac
mem_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
machine="$(sysctl -n machdep.cpu.brand_string), $mem_gb GB, macOS $(sw_vers -productVersion)"
python3 "$here/t3_status.py" report "${results_args[@]}" \
  --table "$repo/crates/sys/src/metal/kernels/table.rs" --md "$md" \
  --meta "date=$(date -u +%F)" \
  --meta "commit=$commit${commit_note:-}" \
  --meta "machine=$machine" \
  --meta "command=sp1-gpu/tools/metal/t3/t3_status.sh$run_args (cargo test --release, one process per test, timeout $timeout s; logs in $logs)" \
  --meta "budget=gpu-run --light (SP1 reads RISC0_METAL_MAX_WORKING_SET_BYTES: 2 GiB); over-budget tests rerun under exclusive gpu-run (16 GiB)" \
  --meta "elf=test-artifacts ELFs are placeholders (prepare_elfs.sh); fibonacci-program-tests is a stand-in, sp1-gpu/crates/prover_components/programs/fibonacci with n = $SP1_GPU_TEST_FIB_STDIN_N"
echo "t3_status.sh: wrote $md"
