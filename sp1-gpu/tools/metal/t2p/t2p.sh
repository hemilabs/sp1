#!/usr/bin/env bash
# T2′ (docs/metal-port/PLAN.md section 6): the recording-challenger transcript harness,
# sp1-gpu/crates/shard_prover/tests/metal_transcript.rs, run under gpu-run.
#
# usage: t2p.sh <capture|cpu|metal|commit|refuse|lift-cpu|lift-metal|compress-cpu|compress-metal|compress-refuse|shrink-cpu|shrink-metal|wrap-cpu|wrap-metal|shrinkwrap-cpu|shrinkwrap-metal|compare|unit> [fixture]   fixture: fib (default) or zkop
#
#   capture  execute the fixture guest, pick the shard, write $T2P_FIXTURE_ROOT/<fixture>/manifest.json
#   cpu      CPU prover, T2P_REPEAT runs (default 2), replay guards, positive controls, golden
#   metal    Metal prover, T2P_REPEAT runs (default 1), compared with the CPU golden
#   commit   Metal setup and main commitment only (I1), T2P_REPEAT runs, against the CPU golden's
#            vk, main commitment and vk/header transcript stages
#   refuse   G-BUD (I6): the Metal prover under T2P_BUDGET bytes (default 11489037516, 10.7 GiB, a
#            16 GB Mac) must refuse with the budget error, no panic, nothing allocated
#   lift-cpu        V4: the recursion (compress) machine's lift shard of the fixture (its normalize program
#                   fed cpu-det/proof.bin) with the CPU prover, T2P_REPEAT runs (default 2), replay guards,
#                   positive controls, golden <fixture>/lift-cpu-<mode>/
#   lift-metal      V4: the same lift shard with the Metal recursion prover, against that golden
#   compress-cpu    V4: the fixture's whole guest in compressed mode through a local node with the CPU
#                   components, T2P_REPEAT runs (default 1), golden <fixture>/compress-cpu-<mode>/
#   compress-metal  V4: the same with the Metal worker (the server's builder), against that golden
#   compress-refuse V4 G-BUD: the Metal worker builder under T2P_BUDGET (default 10.7 GiB) must refuse
#   shrink-cpu      V5: the shrink program's shard, fed <fixture>/compress-cpu-det/proof.bin, with the CPU
#                   shrink prover, T2P_REPEAT runs (default 2), replay guards, positive controls, golden
#                   <fixture>/shrink-cpu-<mode>/
#   shrink-metal    V5: the same shrink shard with the Metal shrink prover, against that golden
#   wrap-cpu        V5: the wrap program's shard (BN254, MultiField32 challenger), fed
#                   <fixture>/shrink-cpu-det/proof.bin, with the CPU wrap prover, T2P_REPEAT runs
#                   (default 1), golden <fixture>/wrap-cpu-<mode>/ (needs ~25 GiB of host memory);
#                   needs <fixture>/shrinkwrap-cpu-det/proof.bin (the node's wrap vk, compared), so run
#                   shrinkwrap-cpu first
#   wrap-metal      V5: the same wrap shard with the Metal wrap prover, against that golden (and the
#                   node's wrap vk, as wrap-cpu)
#   shrinkwrap-cpu  V5: SP1LocalNode::shrink_wrap of the compressed golden with the CPU components,
#                   T2P_REPEAT runs (default 1), golden <fixture>/shrinkwrap-cpu-<mode>/
#   shrinkwrap-metal V5: the same with the Metal worker (the server's builder), against that golden
#   compare  T2P_A vs T2P_B (two transcript.txt files)
#   unit     the harness's own unit tests
#
# Env: T2P_DET=1 runs in the deterministic-grind mode (SP1_METAL_DETERMINISTIC_GRIND=1, both
# provers); T2P_FIXTURE_ROOT (default ~/zkminer/fixtures/sp1/t2p); T2P_LOG_DIR (default
# ~/zkminer/scratch/sp1/W1/T2p/logs); CARGO_TARGET_DIR (default <repo>/target). Every heavy run goes
# T2P_BUDGET=<bytes> exports SP1_METAL_MAX_WORKING_SET_BYTES (it wins over gpu-run's default
# heavy budget of 16 GiB, the 24 GB tier; G-BUD). Every heavy run goes
# through gpu-run: capture, metal, commit and refuse as heavy (exclusive), cpu as --huge (CPU-path proving needs
# host memory), unit and compare as --light. Never run two of these at once.
set -euo pipefail
cmd="${1:?usage: t2p.sh <capture|cpu|metal|commit|refuse|lift-cpu|lift-metal|compress-cpu|compress-metal|compress-refuse|shrink-cpu|shrink-metal|wrap-cpu|wrap-metal|shrinkwrap-cpu|shrinkwrap-metal|compare|unit> [fixture]}"
fixture="${2:-fib}"
repo="$(cd "$(dirname "$0")/../../../.." && pwd)"
# shellcheck disable=SC1091
source "$HOME/zkminer/env.sh"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$repo/target}"
export SP1_SKIP_PROGRAM_BUILD=true
export T2P_FIXTURE="$fixture"
logdir="${T2P_LOG_DIR:-$HOME/zkminer/scratch/sp1/W1/T2p/logs}"
mkdir -p "$logdir"
# E-W1-5: one element threshold on both paths, the fixture's (2^27 for fib and zkop;
# T2P_ELEMENT_THRESHOLD overrides it for both the fixture and these). ELEMENT_THRESHOLD is the CPU
# path's (SP1CoreOpts::default), SP1_GPU_ELEMENT_THRESHOLD caps the Metal prover's tier (its trace
# buffers); the harness asserts both equal the fixture's threshold.
threshold="${T2P_ELEMENT_THRESHOLD:-134217728}"
export ELEMENT_THRESHOLD="$threshold" SP1_GPU_ELEMENT_THRESHOLD="$threshold"
case "$cmd" in refuse|compress-refuse) T2P_BUDGET="${T2P_BUDGET:-11489037516}" ;; esac
[ -z "${T2P_BUDGET:-}" ] || export SP1_METAL_MAX_WORKING_SET_BYTES="$T2P_BUDGET"
if [ "${T2P_DET:-0}" = 1 ]; then export SP1_METAL_DETERMINISTIC_GRIND=1; mode=det; else unset SP1_METAL_DETERMINISTIC_GRIND; mode=race; fi

"$repo/sp1-gpu/tools/metal/t3/prepare_elfs.sh" "$CARGO_TARGET_DIR" >/dev/null
# The deterministic-grind mode (X2) is compiled in through the command line only, so that no
# manifest enables the feature (C1: the Linux/Windows feature graph stays unchanged).
exe="$(cd "$repo" && cargo test --release -p sp1-gpu-shard-prover --test metal_transcript --no-run \
  --features sp1-gpu-challenger/deterministic-grind \
  --message-format json 2>/dev/null | python3 -c '
import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m["target"]["name"] == "metal_transcript":
        print(m["executable"])')"
[ -x "$exe" ] || { echo "t2p: build failed (cargo test -p sp1-gpu-shard-prover --test metal_transcript --no-run)" >&2; exit 1; }

case "$cmd" in
  capture) class=(); test=t2p_capture ;;
  cpu)     class=(--huge); test=t2p_cpu ;;
  metal)   class=(); test=t2p_metal ;;
  commit)  class=(); test=t2p_metal_commit ;;
  refuse)  class=(); test=t2p_metal_refuses ;;
  lift-cpu)        class=(--huge); test=t2p_lift_cpu ;;
  lift-metal)      class=(); test=t2p_lift_metal ;;
  compress-cpu)    class=(--huge); test=t2p_compress_cpu ;;
  compress-metal)  class=(); test=t2p_compress_metal ;;
  compress-refuse) class=(); test=t2p_compress_metal_refuses ;;
  shrink-cpu)      class=(--huge); test=t2p_shrink_cpu ;;
  shrink-metal)    class=(); test=t2p_shrink_metal ;;
  wrap-cpu)        class=(--huge); test=t2p_wrap_cpu ;;
  wrap-metal)      class=(); test=t2p_wrap_metal ;;
  shrinkwrap-cpu)  class=(--huge); test=t2p_shrinkwrap_cpu ;;
  shrinkwrap-metal) class=(); test=t2p_shrinkwrap_metal ;;
  compare) class=(--light); test=t2p_compare ;;
  unit)    class=(--light); test="" ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
log="$logdir/$cmd-$fixture-$mode-$(date +%Y%m%dT%H%M%S).log"
# The tree that was built: HEAD, plus "-dirty" and the changed and untracked files when the working tree
# differs from it (a run on uncommitted code must say so).
commit="$(git -C "$repo" rev-parse --short HEAD)"
dirty="$(git -C "$repo" status --porcelain)"
[ -z "$dirty" ] || commit="$commit-dirty"
{
  echo "# t2p.sh $cmd $fixture mode=$mode $(date -u +%FT%TZ) commit $commit"
  [ -z "$dirty" ] || printf '# uncommitted: %s\n' $(printf '%s\n' "$dirty" | awk '{print $2}')
  env | grep -E 'THRESHOLD|SLOTS|WORKER|SP1_|T2P_|RISC0_METAL|MTL_|GPU_RUN' | sort || true
} >"$log"
cd "$repo/sp1-gpu/crates/shard_prover"
if [ -n "$test" ]; then
  args=(--exact "$test" --ignored --nocapture --test-threads=1)
else
  args=(--skip t2p_ --test-threads=1)
fi
set +e
/usr/bin/time -l "$HOME/zkminer/bin/gpu-run" ${class[@]+"${class[@]}"} --wait 1800 --tag "T2p-$cmd-$fixture" -- \
  "$exe" "${args[@]}" </dev/null >>"$log" 2>&1
status=$?
set -e
tail -n 60 "$log"
echo "t2p: $cmd $fixture ($mode) exit $status, log $log"
exit $status
