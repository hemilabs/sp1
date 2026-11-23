#!/bin/bash
# T4 tests of gpu-run's SP1 budget rules and memguard's sp1-gpu-server candidate rule.
# No GPU use: a private lock dir (GPU_RUN_DIR), no memguard auto-start, no admission check;
# the children only print their env. usage: test_t4_tools.sh [gpu-run] [memguard]
T=/Users/user/zkminer/scratch/sp1/W1/T4
G=${1:-$T/tools/gpu-run}; MG=${2:-$T/tools/memguard}
export GPU_RUN_DIR=$T/tests/lock GPU_RUN_NO_MEMGUARD=1 GPU_RUN_ADMIT=0; mkdir -p $GPU_RUN_DIR
unset RISC0_METAL_MAX_WORKING_SET_BYTES SP1_METAL_MAX_WORKING_SET_BYTES GPU_RUN_SP1_CEILING GPU_RUN_MEMSIZE GPU_RUN_MODE GPU_RUN_LOCK_FD
fail=0
show='echo "R=${RISC0_METAL_MAX_WORKING_SET_BYTES:-unset} S=${SP1_METAL_MAX_WORKING_SET_BYTES:-unset}"'
check() {  # name expected-stdout command...
  local name=$1 want=$2; shift 2
  local out err; err=$(mktemp $T/tests/err.XXXX); out=$("$@" 2>$err)
  if [ "$out" = "$want" ]; then echo "PASS $name: $out | $(tr '\n' ' ' <$err)"; else echo "FAIL $name: got [$out] want [$want] | $(tr '\n' ' ' <$err)"; fail=1; fi
  rm -f $err
}
G16=17179869184; G2=2147483648; G22=$((22 << 30))
check heavy-default   "R=$G16 S=unset" $G -- sh -c "$show"
check light-default   "R=$G2 S=unset" $G --light -- sh -c "$show"
check huge-default    "R=$G16 S=unset" $G --huge -- sh -c "$show"
check budget-8G       "R=8589934592 S=unset" $G --budget 8G -- sh -c "$show"
check budget-drops-sp1 "R=8589934592 S=unset" env SP1_METAL_MAX_WORKING_SET_BYTES=1G $G --budget 8G -- sh -c "$show"
check sp1-inherited   "R=$G16 S=3G" env SP1_METAL_MAX_WORKING_SET_BYTES=3G $G -- sh -c "$show"
check risc0-inherited "R=1234 S=unset" env RISC0_METAL_MAX_WORKING_SET_BYTES=1234 $G -- sh -c "$show"
check no-budget-36    "R=unset S=$G22" env GPU_RUN_MEMSIZE=36G $G --no-budget -- sh -c "$show"
check no-budget-host  "R=unset S=$G22" $G --no-budget -- sh -c "$show"
check no-budget-drops "R=unset S=$G22" env RISC0_METAL_MAX_WORKING_SET_BYTES=1 SP1_METAL_MAX_WORKING_SET_BYTES=1T $G --no-budget -- sh -c "$show"
check no-budget-off   "R=unset S=unset" env GPU_RUN_SP1_CEILING=0 $G --no-budget -- sh -c "$show"
check no-budget-set   "R=unset S=$((20 << 30))" env GPU_RUN_SP1_CEILING=20G $G --no-budget -- sh -c "$show"
# Ceiling scaling with RAM, as memguard's STOP line: 24 x (RAM - 1.7) / 34.3 - 2 GiB.
for ram in 16 18 24 36 64; do
  want=$(python3 -c "G=1<<30; r=$ram*G; u=max(r-1.7*G, r/2); print(max(int(24*G*u/(34.3*G))-2*G, G))")
  check no-budget-${ram}G "R=unset S=$want" env GPU_RUN_MEMSIZE=${ram}G $G --no-budget -- sh -c "$show"
done
# Nesting: an outer --no-budget's SP1 ceiling is kept by a nested call without flags.
check nested-keeps    "R=unset S=$G22" $G --no-budget -- $G -- sh -c "$show"
check nested-budget   "R=4294967296 S=unset" $G --no-budget -- $G --budget 4G -- sh -c "$show"
# Warnings (stderr) when the SP1 budget would exceed the ceiling.
w=$($G --budget 24G -- true 2>&1); echo "$w" | grep -q 'WARNING an SP1 Metal process would get a 24.00 GiB budget' && echo "PASS warn-budget-24G" || { echo "FAIL warn-budget-24G: $w"; fail=1; }
w=$(env SP1_METAL_MAX_WORKING_SET_BYTES=1T $G -- true 2>&1); echo "$w" | grep -q 'WARNING an SP1 Metal process would get a 1024.00 GiB' && echo "PASS warn-sp1-1T" || { echo "FAIL warn-sp1-1T: $w"; fail=1; }
w=$(env GPU_RUN_MEMSIZE=16G $G -- true 2>&1); echo "$w" | grep -q 'WARNING an SP1 Metal process would get a 16.00 GiB budget, above the SP1 ceiling 8.0' && echo "PASS warn-heavy-on-16G-mac" || { echo "FAIL warn-heavy-on-16G-mac: $w"; fail=1; }
w=$($G -- true 2>&1; $G --light -- true 2>&1; $G --no-budget -- true 2>&1); echo "$w" | grep -q WARNING && { echo "FAIL no-warning-defaults: $w"; fail=1; } || echo "PASS no-warning-defaults"
w=$(env SP1_METAL_MAX_WORKING_SET_BYTES=lots $G -- true 2>&1); echo "$w" | grep -q "SP1 'lots'" && echo "PASS malformed-sp1-noted" || { echo "FAIL malformed-sp1-noted: $w"; fail=1; }
w=$(env GPU_RUN_SP1_CEILING=x $G -- true 2>&1); r=$?; [ $r = 2 ] && echo "PASS bad-ceiling-usage-error" || { echo "FAIL bad-ceiling rc $r: $w"; fail=1; }
# Holders record carries the SP1 budget.
$G --no-budget --tag T4-holders -- true 2>/dev/null
tail -2 $GPU_RUN_DIR/holders | grep '"tag": "T4-holders"' | grep -q "\"sp1_budget\": \"$G22\"" && echo "PASS holders-sp1_budget" || { echo "FAIL holders-sp1_budget"; fail=1; }
# memguard auto-start drops SP1_ variables (stub memguard beside a copy of gpu-run).
SB=$T/tests/stubbin; rm -rf $SB; mkdir -p $SB/mgdir
cp $G $SB/gpu-run; printf '#!/bin/sh\nenv > %s/env.txt\n' $SB > $SB/memguard; chmod +x $SB/memguard $SB/gpu-run
env -u GPU_RUN_NO_MEMGUARD SP1_METAL_FOO=1 GPU_RUN_MEMGUARD_DIR=$SB/mgdir KEEP_ME=1 $SB/gpu-run --tag T4-envsan -- true >/dev/null 2>&1; sleep 1
grep -q '^KEEP_ME=1' $SB/env.txt && ! grep -q '^SP1_' $SB/env.txt && echo "PASS memguard-env-drops-SP1" || { echo "FAIL memguard-env-drops-SP1"; fail=1; }
# memguard: a process named sp1-gpu-server-metal outside target/ is a candidate; sp1-other is not.
MB=$T/tests/mgbin; rm -rf $MB; mkdir -p $MB; cp $T/tests/mgsrc/hold $MB/sp1-gpu-server-metal; cp $T/tests/mgsrc/hold $MB/sp1-other
$MB/sp1-gpu-server-metal 30 & P1=$!; $MB/sp1-other 30 & P2=$!; sleep 0.5
out=$(python3 -I $T/tests/mg_candidates.py $MG $P1 $P2); echo "$out"
echo "$out" | grep -q "pid $P1: CANDIDATE" && echo "$out" | grep -q "pid $P2: not a candidate" && echo "PASS memguard-sp1-candidate" || { echo "FAIL memguard-sp1-candidate"; fail=1; }
kill $P1 $P2 2>/dev/null; wait 2>/dev/null
[ $fail = 0 ] && echo "ALL PASS" || echo "SOME FAILED"; exit $fail
