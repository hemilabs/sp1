#!/bin/bash
# T4: an SP1 Metal process (sp1-gpu-sys metal_budget_env::gpu_run_class_budget_applies) under the
# installed gpu-run: which budget it reads in each configuration. --light only (tiny test).
BIN=$1; G=${G:-$HOME/zkminer/bin/gpu-run}
run() {  # env-assignments... -- gpu-run args...
  local e=(); while [ "$1" != "--" ]; do e+=("$1"); shift; done; shift
  echo "== gpu-run $* (env: ${e[*]:-none})"
  env -u SP1_METAL_MAX_WORKING_SET_BYTES -u RISC0_METAL_MAX_WORKING_SET_BYTES "${e[@]}" timeout 120 $G "$@" --tag T4-class -- $BIN gpu_run_class_budget_applies --exact --nocapture < /dev/null 2>&1
  echo "exit $?"
}
run -- --light
run -- --light --no-budget
run SP1_METAL_MAX_WORKING_SET_BYTES=1G -- --light --budget 8G
run SP1_METAL_MAX_WORKING_SET_BYTES=3G -- --light
run RISC0_METAL_MAX_WORKING_SET_BYTES=536870912 -- --light
run -- --light --budget 24G
run GPU_RUN_SP1_CEILING=0 -- --light --no-budget
