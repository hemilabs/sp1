# V1′: Metal sizing and pinned allocator before any E2E

Date 2026-11-23 (review rounds 1 and 2 the same day). Branch `sp1metal/V1p` (worktree `/Users/user/zkminer/deps/sp1-wt-V1p`), from
`zkminer/metal` @ `1e9c68dde` (C1 merged, so H0, H1a, H1d, H2, H3, F1, F3 and T1 are in). Machine: M5
Max (32 GPU cores), 36 GB, macOS 27.2. Paths are relative to `sp1-gpu/crates/` unless they are
absolute. Logs and the build wrapper (`cb.sh`) are in `/Users/user/zkminer/scratch/sp1/W1/V1p/`.

## What V1′ delivers

This covers the PLAN §6 W1 row V1′, §2.1, §2.2 items 1-2, X4, X5, E8 and errata E-W0-1, E-W0-7 and
E-W0-10.

| Requirement | Where | Status |
|---|---|---|
| S12: `local_gpu_opts` sizing from the Metal working set, with an explicit Metal tier table that never takes the >30 GB branch | `prover_components/src/metal_tier.rs` (table); `builder.rs` (`metal_sizing`, `try_local_gpu_opts`) | **Done.** The key is the `total` of `cuda_mem_get_info`, which is H1a's budget: `SP1_METAL_MAX_WORKING_SET_BYTES` if set (capped at the device's value), otherwise `recommendedMaxWorkingSetSize`. On Metal, `gpu_memory_gb()` (`ceil(total) + 4`) is never read for a sizing decision. The tiers are below. |
| Clean refusal instead of the `builder.rs:115` panic below the 24 GB tier | `MetalSizingError`; `check_gpu_sizing`, `try_local_gpu_opts`, `try_cuda_worker_builder_with_machine`; `server/src/server.rs` Setup | **Done.** A budget below 14 GiB returns an error that gives the budget, the minimum and the env variable. The server's `Setup` returns it as `Response::InternalError("Failed to create prover: …")` before anything is allocated. The panicking wrappers (`local_gpu_opts`, `cuda_worker_builder_with_machine`) are kept for the perf binaries, and they panic with the same message. CUDA/HIP/SYCL behaviour is unchanged: there `check_gpu_sizing` is always `Ok`, and the "Unsupported GPU memory" panic stays as it was. |
| S8: `host_alloc` pinned allocator → shared `MTLBuffer` allocator | `cuda/src/pinned.rs` (unchanged) → H1a `cuda_malloc_host(_huge)` | **Verified, no code needed.** The pinned trace buffers are `PinnedAllocator` → `cuda_malloc_host`/`_huge`. On Metal H1a implements those as shared `MTLBuffer`s, registered in the address map and counted in the budget. `child_startup_buffers` measures them through `cuda_mem_get_info`. `crates/host_alloc` is the process's *global* allocator (mimalloc or system), not the pinned allocator. For it, V1′ does the E-W0-10 part (next row). |
| E-W0-10: macOS host-memory knobs set explicitly, not taken from `None`/0 | `host_alloc/src/lib.rs`; `builder.rs`; `crates/recursion/gnark-ffi/src/host_memory.rs` | **Done, all four.** (1) `host_alloc`: on macOS the system allocator is chosen explicitly, not because the RAM is unknown. `host_ram_bytes()` now reads `hw.memsize` (it returned 0 before). `keep_warm` stays off (it is Linux-only). A forced `SP1_HOST_ALLOCATOR=mimalloc` keeps a large-block cache limit of 0 on macOS, as before (round 1; the cache is Linux-only anyway, `large` is a stub elsewhere). (2) `more_core_workers` is false on Metal. (3) The tier sets the core worker count and the normalize cache size; the CUDA normalize rule is skipped on Metal (round 1). (4) **The wrap and Groth16 decisions (round 1).** gnark-ffi gets a macOS-only hook, `host_memory::set_unified_memory_query`, inert unless registered. `try_cuda_worker_builder_with_machine` calls `register_metal_host_memory()` on Metal before anything reads `available()`. From then on `available()` (and `available_on_any_host()`) returns `metal_host_memory_available()`: the smaller of the budget's free bytes (`cuda_mem_get_info`: budget − GPU allocator bytes in use − host reserve) and the budget − this process's `phys_footprint` (`proc_pid_rusage`). The sites that now decide on it: `recursion.rs` `release_recycled_event_buffers_if_short` (< 64 GiB: fires on every Mac budget below 64 GiB, so on this Mac); `groth16_bn254.rs` `cpu_helper_heap_limit` (< 18 GiB: a Go heap limit for the CPU helper, which is Metal's Groth16 path); `recursion.rs:1180/1434` `Groth16Inputs`/`PlonkInputs.mem_available` and `groth16_backend.rs` `should_prestart` (reached on Metal only when `SP1_GROTH16_GPU`/`SP1_PLONK_GPU` forces a GPU wrap, since `groth16_gpu = false`). Measured below (`child_host_memory`, `child_host_memory_footprint`). `set_release_after_groth16` is on (see PARITY). (5) **The core record gate (round 2).** sp1-prover's `record_gate()` (`crates/prover/src/worker/prover/core.rs`, `SP1_WORKER_RECORD_TURNS`, default `default_record_turns(cores, available_on_any_host())`: one turn per 8 GiB available, at most 3 below 32 cores, at least 2) also reads the figure, and it is a core-path knob, not a wrap one. Before round 1 the figure was `None` on macOS, so this 18-core Mac got 3 turns (the K=3 P1-EXEC measured). With the figure registered, the gate (a `OnceLock` built at the first core shard) would see the budget less the start-up buffers by then, about 22.9 GiB or less on this Mac, and take 2, a value that depends on what is allocated at that moment. The round-2 fix: the tier sets the gate explicitly. `MetalTier::max_record_turns` (2 on the 24 GB tier, 3 on the others) replaces the memory term through a new macOS-only sp1-prover hook, `set_unified_memory_record_turns_cap`, which `try_cuda_worker_builder_with_machine` calls through `register_metal_record_turns` right after `register_metal_host_memory`. The default is then the core-count rule capped at the tier's value: 3 on this Mac, as before round 1, whatever the figure; `SP1_WORKER_RECORD_TURNS` still overrides. Tested by `child_record_turns` below. |
| X4 starting defaults | `metal_tier.rs` `METAL_TIERS`, `builder.rs` | **Done.** 1-2 trace buffers per prover. Shrink/wrap trace buffers allocated on first use. `drop_ldes` and `recompute_gkr` on. `groth16_gpu = false`. Single stream. 1 core worker. 1-2 recursion provers. `TRACE_CHUNK_SLOTS=2`. Engine buffers of 1-2. Every `SP1_*` override still wins. |
| Lazy shrink/wrap provers | `components.rs` `trace_buffers`, `new_cuda_prover_with_buffers`; `shard_prover/src/prover.rs` `get_buffer` | **Partly: done for the trace buffers only**, which are the provers' large start-up allocation. The prover *objects* are still built at start-up, because `SP1WorkerBuilder` takes them as `Arc`s. Their other start-up work (twiddles, zerocheck bytecode, interactions) is small and was not measurable here (no Metal kernels yet, see "Not verified"). The pools start with empty `PinnedBuffer`s. `get_buffer` allocates one at `max_trace_size` the first time it is taken, on Metal only, and the pool keeps it. In compressed mode the wrap pool is never allocated. The shrink program's setup at engine start (`ShrinkProver::new` in sp1-prover) still runs eagerly, in compressed mode too: it takes one 128 MiB shrink buffer, and on the 32-48 GB and 64 GB+ tiers the shrink pk is kept. Building the prover objects and the shrink setup lazily needs `SP1WorkerBuilder` and `ShrinkProver` changes in sp1-prover; handed to V3 (PARITY rows below). |
| `core_setup_checks = 1` (X5) | `components.rs` | **Done.** It returns 1 on Metal and 2 elsewhere. `SP1_CORE_SETUP_CHECKS` still overrides (sp1-prover). |
| E-W0-7 arms at the `builder.rs` sites | `builder.rs` | **Done.** `sp1_hip_arena_scatters` is not reached on Metal, because the tier is taken first. `set_arena_bytes` registers `|| 0` on Metal without calling `sp1_hip_arena_bytes`. All 9 H3-pending `builder.rs` backend sites carry the `Metal arm (docs/metal-port/PLAN.md H3` citation, and the `PENDING` entry in `sys/tests/metal_policy_arms.rs` is removed. |
| Tier table states which variable it sets on each path, and a test shows it takes effect (E-W0-1) | `metal_tier.rs` module doc; `tests/metal_sizing.rs` `child_threshold` | **Done.** GPU path: the tier writes `SP1CoreOpts::sharding_threshold.element_threshold`, and `SP1_GPU_ELEMENT_THRESHOLD` caps it. The CPU-path `ELEMENT_THRESHOLD` has **no effect** on the GPU path: it is overwritten, as on CUDA. Tested at 1e8 (takes effect), at 402653184 (capped to the tier's 2^28), and with `ELEMENT_THRESHOLD=5e7` (ignored). `TRACE_CHUNK_SLOTS` is written to `opts.trace_chunk_slots` unless it is set. The worker settings each apply only when their `SP1_WORKER_*` variable is unset. |

### The Metal tier table (`METAL_TIERS`)

| Tier | Budget | Element threshold | Trace buffers | Core / recursion workers | Engine buffers | Shrink/wrap pk kept | Normalize cache | Record turns (max) |
|---|---|---|---|---|---|---|---|---|
| refused (16 GB Macs) | < 14 GiB | — | — | — | — | — | — | — |
| 24 GB (minimum target) | 14 – 24 GiB | 2^27 = 134,217,728 | 1 | 1 / 1 | 1 / 1 | no / no | 5 | 2 |
| 32–48 GB (first tuned tier; **this Mac, 28.08 GiB**) | 24 – 40 GiB | 2^28 = 268,435,456 | 2 | 1 / 2 | 2 / 2 | yes / yes | 5 | 3 |
| 64 GB+ (high end) | ≥ 40 GiB | 285,212,672 (CUDA's 24 GB tier) | 2 | 1 / 2 | 2 / 2 | yes / yes | 5 | 3 |

These apply to every tier: lazy shrink/wrap buffers, `drop_ldes` on, `recompute_gkr` on, single
stream, `groth16_gpu = false`, `TRACE_CHUNK_SLOTS = 2`.

Where the values come from:
- **Floor at 14 GiB. Assumed.** A 16 GB Mac has about 10.7 GiB (CRITIQUE E8). A 24 GB Mac's
  `recommendedMaxWorkingSetSize` is **not measured**. Apple's ratio (two thirds to three quarters of
  RAM) gives 16-18 GiB. ZS12 checks this on owner hardware.
- **Thresholds.** These are CUDA's own tier values, reused, not measured on Metal:
  - 2^27 is CUDA's 16 GB tier without a scattering arena;
  - 2^28 is CUDA's 16 GB CUDA-card tier;
  - 285M is CUDA's 24 GB-card tier.
- **Why 2^28 on this Mac. An estimate, not a measurement.** E8 puts a 402M shard at about 17.7 GiB
  plus CUDA's ~10 GiB of start-up buffers. That reaches memguard's kill line. V3 measures and
  refines the table.
- **Persistent keys.** The rule is CUDA's: kept at a total of 24 GiB or more, now applied to the
  budget.
- **Record turns (round 2).** The cap of the core-count rule (3 from 12 cores, 2 below; at least
  2). 3 on the 32-48 GB tier is what this Mac had before the host-memory figure existed and what
  P1-EXEC measured (K=3: 70.5 M cycles/s CPU tracegen against 41.4 at K=1, 18 threads). **K=2 was
  never measured**, so the tier keeps the measured value rather than the figure's. 2 on the 24 GB
  tier is what CUDA's memory term gives a 16-18 GiB budget (8 GiB a turn) and the gate's floor.
  3 on 64 GB+ is the core-count rule's most below 32 cores. V3 measures K on each tier.

## Tests and gates (all run, results measured)

GPU runs were under `~/zkminer/bin/gpu-run` with memguard running (pid 16641). The setup:
- `CARGO_TARGET_DIR=/Users/user/zkminer/deps/sp1-wt-V1p/target`, plus `target/none` and `target/linux`
  for the other checks;
- `env.sh` and `scripts/metal-env.sh` through `cb.sh`;
- `SP1_SKIP_PROGRAM_BUILD=true`.

T4 has not merged, so SP1 does not read gpu-run's `RISC0_METAL_MAX_WORKING_SET_BYTES`. The budget
these processes see is the device's 28.08 GiB unless a test sets `SP1_METAL_MAX_WORKING_SET_BYTES`.

| Gate | Command / check | Result |
|---|---|---|
| Unit tests (pure table) | `sp1_gpu_prover` lib tests: `metal_tier::tests` | **4/4 pass** (round 2: `r2/unit.log`; round 2 adds the record turns `[2, 3, 3]` to the invariants test). Covers: refusal at 10.7 GB, 0, floor − 1 and 11 GiB, and that floor − 1 prints as 13.99 GiB, not 14.00 (round 1: the budget is rounded down); tier boundaries (14/16/18/24/28.08/40 GiB, `u64::MAX`); X4 invariants on every tier (≤ 2 buffers, lazy, flags, single stream, no GPU Groth16, 1 core worker, threshold below `ELEMENT_THRESHOLD` and increasing); the start-up trace-buffer bytes of every tier ≤ 4 GiB, with CUDA's figure for this Mac. |
| sp1-prover record gate (round 2) | `cargo test -p sp1-prover --lib record_turns` | **2/2 pass** (`r2/prover-unit.log`): `record_turns_default` (upstream's, unchanged) and the new `record_turns_capped_by_a_tier` (18 cores: cap 3 → 3, equal to the uncapped rule with unknown memory; cap 2 → 2; 10 cores → 2; never below 2; a cap never raises the rule). sp1-prover's test target needs the 47 `test-artifacts` guest ELFs, which this Mac cannot build; empty placeholder files were put in `target/elf-compilation/…/release/` (this worktree's own target dir, deleted at merge) so that it compiles. No test that loads an ELF was run. |
| Metal integration (`tests/metal_sizing.rs`, child processes) | `gpu-run --light …/metal_sizing-* --test-threads=1` | **11/11 pass, 1 ignored by design** (round 2: `r2/sizing.log`; round 1 had 8). |
| — Refusal | `child_refuses` | Budgets of 11,489,037,516 B (prints 10.69 GiB, a 16 GB Mac) and 15,032,385,535 B (14 GiB − 1, prints 13.99 GiB) are refused by `check_gpu_sizing`, `metal_sizing` and `try_local_gpu_opts`, each with the same error and no panic. |
| — Tiers | `child_tier` | No budget set: 30,150,672,384 B (28.08 GiB) → "32-48 GB", threshold 268,435,456, 2 buffers. 16 GiB and 14 GiB → "24 GB", 134,217,728, 1 buffer. 24 GiB → "32-48 GB". In each case `drop_ldes`, `recompute_gkr`, `trace_chunk_slots == 2` and lazy were checked. |
| — E-W0-1 variables | `child_threshold`, `child_overrides` | As in the table above. Also: at 16 GiB, 134,217,728. `TRACE_CHUNK_SLOTS=3`, `SP1_GPU_DROP_LDES=0` and `SP1_GPU_RECOMPUTE_FIRST_LAYER=false` take effect. |
| — Host memory (E-W0-10, round 1) | `metal_host_memory_query` → `child_host_memory` | **Pass.** `available()` is `None` before the registration, then: this Mac's budget (30,150,672,384 B) → **28,003,123,200 B (26.08 GiB)**; with a 512 MiB shared buffer held, 27,466,252,288 B (−512 MiB); with 512 MiB of heap touched besides, the same (the budget side stays the smaller, so this step does not test the footprint term; round 2 adds `child_host_memory_footprint` for that). At a 16 GiB budget: 15,032,320,000 B (14.00 GiB), so the CPU helper would get a heap limit there and not on this Mac's full budget. Both are below 64 GiB, so the recycled event buffers are given back before the wrap. Positive control: with the registration made a no-op the test **fails** at `expect("registered")` (`r1/mut3.log`), then reverted. |
| — Footprint term (round 2) | `metal_host_memory_query` → `child_host_memory_footprint` (`SP1_METAL_BUDGET_SCOPE=allocator`, `SP1_METAL_HOST_RESERVE_BYTES=0`) | **Pass.** With no reserve and only the allocator's bytes, the budget's free bytes are the whole budget (asserted: free == total == 30,150,672,384 B), so the footprint term is the smaller one: 30,146,461,168 B. Touching 512 MiB of heap lowers the figure to 29,609,311,344 B, a drop of 537,149,824 B (512 MiB + 0.3 MiB; asserted within 512 MiB − 16 MiB … + 64 MiB) while the free bytes stay at the budget. Removing the footprint term fails the `a1 < total` assert. |
| — Record turns (round 2) | `metal_record_turns` → `child_record_turns` | **Pass.** Before any registration the default is the core-count rule (3 on 18 cores). After `register_metal_host_memory` + `register_metal_record_turns`, with 512 MiB held: this Mac's tier → **3** (figure 27,466,252,288 B, 25.58 GiB); with `SP1_METAL_HOST_RESERVE_BYTES=6G` standing in for the start-up buffers (figure 23,171,284,992 B, 21.58 GiB, where the memory term would give 2) → still **3** (asserted `!=` the memory term's 2); 16 GiB budget (24 GB tier) → **2**. Positive control: with `register_metal_record_turns` made a no-op the 6 GiB-reserve case **fails** (`left: 2`, `r2/mut.log`), then reverted. |
| **W1 gate: start-up trace buffers ≤ 4 GiB** | `gpu-run --tag V1p-r1-startup …/metal_sizing-* metal_startup_trace_buffers --ignored --exact` (exclusive) | **Pass** (`r1/startup.log`). **A model of the builder's pools, not the worker builder itself:** `child_startup_buffers` allocates the four pools by hand with the builder's own helpers (`trace_buffer_sizes`, `trace_buffer_count`, `lazy_shrink_wrap_buffers`, `trace_buffers`), because `try_cuda_worker_builder_with_machine` needs H1b's `TaskScope`. Measured through `cuda_mem_get_info` (allocator scope):<br>- this Mac, the four pools: **3,238,002,688 B (3.02 GiB)**, equal to the prediction. This figure leaves out the shrink setup's buffer;<br>- with one 128 MiB shrink buffer added for the shrink setup at engine start (round 1): **3,372,220,416 B (3.14 GiB)**, also asserted ≤ 4 GiB. T3/V2 re-measure on the real Setup;<br>- the CUDA sizing on this Mac would allocate 10,526,381,376 B (9.80 GiB). E8's "≈ 10.3 GiB" was an approximation; this figure is computed from the constants, not allocated;<br>- 24 GB tier (16 GiB budget): 1,082,130,432 B (1.01 GiB), 1,216,348,160 B (1.13 GiB) with the shrink setup's buffer;<br>- shrink and wrap pools hold 0 bytes.<br>These are **allocator-held bytes** of shared buffers. The test does not touch the pages, so this is the budget figure, not `phys_footprint`. |
| W1 gate: 16 GB budget refuses cleanly | `child_refuses`, above | **Pass.** |
| Positive controls | Mutations: (1) `metal_sizing` clamps the budget up to the floor; (2) `lazy_shrink_wrap_buffers()` returns false | (1) `child_refuses` **fails** (`mut1.log`). (2) `metal_sizing_cases` **fails** at the lazy assert (`mut2.log`). Both reverted. Mutation 1's rebuilt binary was run by `cargo test` itself, outside gpu-run. That binary allocates no buffer: only the budget query and the Metal device. |
| H3 grep gate | `cargo test -p sp1-gpu-sys --test metal_policy_arms` | **2/2 pass**, with `PENDING` now empty. Every site in the scan is armed. |
| host_alloc | `cargo test -p sp1-gpu-host-alloc` | **4/4 pass** (`r1/host_alloc.log`). New: `macos_reads_the_host_memory_and_keeps_the_system_allocator` (`host_ram_bytes()` equals `sysctl -n hw.memsize`; the choice is "system" with no keep-warm) and, round 1, `macos_forced_mimalloc_keeps_no_large_block_cache` (a child with `SP1_HOST_ALLOCATOR=mimalloc` and `SP1_HOST_LARGE_BLOCK_CACHE_GIB=4`: cache limit 0, no keep-warm). |
| gnark-ffi `host_memory` | `cargo test -p sp1-recursion-gnark-ffi --lib host_memory` | **3/3 pass** (`r1/gnark-host-memory.log`); the hook leaves the Linux path as it was. |
| G-DET | the `metal_sizing` binary 20 times under `gpu-run --light` | **20/20 pass** (round 1: `r1/det-*.log`). There is no transcript here; this checks that the sizing is stable. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, the `metal_sizing` binary | **Pass** (round 1: `r1/gval.log`). All 13 child processes printed "Metal API/GPU Validation Enabled" (26 lines), with no validation errors. |
| G-BUD | the refusal at 10.7 GiB; the 16 GiB (24 GB-tier) budget sizes and allocates its start-up buffers | **Pass, at the sizing level only.** No stage or E2E run is possible before H1b/H1c and the kernels. V2/V3 run G-BUD end to end. |
| G-MEM | the start-up trace-buffer bytes above | Recorded. Per-phase peaks need a prover run (V3). |
| G-IR | — | n/a: no kernels. |
| G-PERF | — | n/a: V1′ timed nothing. The cost it adds is the lazy first-use allocation; the round-1 perf reviewer measured it (`/Users/user/zkminer/scratch/sp1/W1/V1p/review-perf-r1/probe1.log`): 0.06-0.11 ms to allocate the 128 MiB shrink and 325.7 MiB wrap buffers, and 7-15 ms / 20-49 ms to first-touch them, which the eager path pays at start-up anyway. |
| G-REG clippy (Metal) | round 2: `cargo clippy -p sp1-gpu-prover -p sp1-gpu-host-alloc --no-deps --all-targets --all-features` (`r2/clippy-a.log`) and `-p sp1-prover --no-deps --lib --tests` (`r2/clippy-prover.log`, with the placeholder ELFs), clean. Round 1: `cargo clippy -p sp1-gpu-prover -p sp1-gpu-host-alloc --no-deps --all-targets --all-features`; `-p sp1-gpu-shard-prover -p sp1-gpu-server --no-deps --lib --bins`; `-p sp1-gpu-sys --no-deps --tests`; round 1 adds `-p sp1-recursion-gnark-ffi --no-deps --lib`; all with `-D warnings -A incomplete-features` | clean (round 1: `r1/clippy-a/b.log`, `r1/clippy-gnark.log`; sys unchanged since `clippy-c.log`). No `allow` attributes were added. gnark-ffi with `--features native` has 4 errors on macOS, none in V1′'s lines (`SP1_CIRCUIT_VERSION`, `gpu_device.rs` `Runtime`/`RUNTIMES` unused, `groth16_bn254.rs:907` `manual_repeat_n`; `r1/clippy-gnark-native.log`): they are there on the base too and belong to V2 (S10/S11). |
| G-REG clippy (`SP1_GPU_BACKEND=none`, the CUDA cfgs without kernels) | the same crates; round 1: `-p sp1-gpu-prover -p sp1-gpu-host-alloc -p sp1-recursion-gnark-ffi --lib --tests` | **Round 2: clean** (`r2/clippy-none.log`): `-p sp1-gpu-prover -p sp1-gpu-host-alloc -p sp1-recursion-gnark-ffi -p sp1-prover --no-deps --lib --tests`, run through `r2/cb-none.sh`, which sources `env.sh` only. The earlier runs (`clippy-none*.log`, `r1/clippy-none.log`) went through `cb.sh`, which also sources `scripts/metal-env.sh`, and that exports `SP1_GPU_BACKEND=metal` unconditionally (line 47): they were Metal builds, not `none` ones. Round 2's run replaces them. |
| G-REG tests (CPU) | shard_prover, server | Not runnable on this Mac. Their test targets need the 47 `test-artifacts` guest ELFs (Succinct toolchain), as H3 found. `--lib --bins` compiles. |
| G-REG Linux/Windows | `cargo +1.97.1 check/clippy --target x86_64-unknown-linux-gnu` / `x86_64-pc-windows-msvc` | **Could not run.** `ring` and `libmimalloc-sys` need a C cross-compiler that this Mac lacks (`linux.log`, `cross-*.log`). Every change is behind `BACKEND == "metal"` (a `const`, true only under `cfg(metal_backend)`, which is macOS-only) or `cfg(target_os = "macos")` (host_alloc). C1's Docker runbook settles it at the wave gate. **`sp1-gpu/scripts/c1-preflight.sh`** on commit `f51ab037e` passes (`c1-preflight.log`, `c1/summary.txt`), and again on round 1's `1848b3d5e` (`r1/c1-preflight.log`, `r1/c1/summary.txt`; the audit lists 11 files, gnark-ffi's `host_memory.rs` among them): lockfile pass; audit pass (the V1′ files are listed as shared, for review); `cargo check --locked` of the touched crates' tests and libraries with the cuda, hip and sycl cfgs all pass. Round 2, on `5a12f99e0` (`r2/c1-preflight.log`, `r2/c1/`): lockfile pass; audit pass (115 files against the default base `d20bbb645`, i.e. the whole Metal branch, `core.rs` among the shared ones); `cargo check --locked` with the cuda, hip and sycl cfgs pass, sp1-prover as a library (its tests need the guest ELFs). |
| fmt | round 2: `cargo +1.97.1 fmt -p sp1-prover -p sp1-gpu-prover`, clean. Round 1: `cargo +1.97.1 fmt -p sp1-gpu-prover -p sp1-gpu-shard-prover -p sp1-gpu-host-alloc -p sp1-gpu-server -p sp1-gpu-sys -p sp1-recursion-gnark-ffi -- --check` | clean (`r1/fmt.log`) |
| G-REV | — | pending (reviewers) |

## Verified vs assumed

**Verified** (by the tests above):
- the tier choice from the real runtime budget;
- the refusal without a panic;
- which threshold variable takes effect on the GPU path;
- the overrides;
- the start-up trace-buffer bytes (3.02 GiB against CUDA's 9.80);
- empty shrink/wrap pools;
- `host_ram_bytes` on macOS, and no large-block cache with a forced mimalloc;
- the Metal host-memory figure that the wrap and Groth16 decisions read, and that it is unknown
  until the Metal builder registers it; each of its two terms (budget free bytes; budget −
  `phys_footprint`) separately;
- that the record gate's default on Metal is the tier's (3 here, 2 on the 24 GB tier), whatever the
  figure says;
- the H3 gate.

**Assumed, not measured:**
- the 14 GiB floor, and with it a 24 GB Mac's working set;
- every threshold, which is reused from CUDA's tiers;
- that 2^28 fits under memguard's 24 GiB stop on this Mac (V3);
- 1-2 recursion provers and engine buffers of 1-2 (V3 measures backpressure);
- that `set_release_after_groth16 = true` helps on unified memory;
- that the prover objects' other start-up allocations are small;
- that the normalize cache of 5 is the right Metal default (W6 O-item from E-W0-3);
- that the host-memory figure (budget-based, min of the allocator's free bytes and budget −
  `phys_footprint`) is the right input for the wrap thresholds, which were tuned on Linux
  `MemAvailable`. It ignores other processes' memory and the CPU helper's own (a separate process);
  V5 checks it with a real Groth16 wrap. It is also **an approximation that can overcount**:
  untouched allocator buffers count only in the first term and touched heap only in the second, so
  a process holding both (large GPU buffers not yet written and a large heap) gets the larger of
  the two deductions, not their sum. Nothing checks the combined case. It matters only for the
  threshold decisions: the event-buffer give-back below 64 GiB (which fires on this Mac anyway)
  and the Go heap limit below 18 GiB (floored at 12 GiB). The record gate no longer reads it;
- the cost of giving back the recycled event buffers before every final wrap. Since the figure is
  below 64 GiB on every Mac the tier table covers, `release_recycled_event_buffers_if_short` always
  frees them (up to about 8 x 1.5 GB), and the next proof's first core shards fault their pages in
  again. That matches CUDA's rule for small hosts, but its effect on back-to-back proofs is **not
  measured**: V3/V5;
- that 3 record turns is right on this Mac's tier with 1 core worker and 2^28 shards (P1-EXEC's K=3
  was measured on the executor's CPU tracegen, not inside the Metal worker; K=2 never measured): V3;
- that the second core trace buffer of the 32-48 GB and 64 GB+ tiers is worth it. Those tiers run
  1 core worker, so CUDA's reason for two (tracegen of shard N+1 against proving of shard N) mostly
  does not apply; only a setup task alongside would take it. Its pages stay uncommitted until used,
  but it is ~1.008 GiB of the start-up budget accounting. V3 measures 1 against 2 core buffers on
  those tiers (or ties the core count to `num_core_workers`).

**Not verified:**
- `get_buffer`'s first-use allocation inside a real prover: it needs a `TaskScope` (H1b) and kernels.
  T3/V2 exercise it. The code is four lines, and a full-size pool never takes the branch;
- the server's `Setup` refusal end to end, and any call of `try_cuda_worker_builder_with_machine`:
  the server does not link on Metal yet (H1d: 178 undefined symbols), and the builder needs H1b's
  `TaskScope`. The refusal it calls first (`check_gpu_sizing`) is the one tested; the rest, including
  that it registers the host-memory query and the record-turns cap (round 2; both before the first core shard builds the gate), is covered by inspection only;
- that the final wrap's sites actually take the new branches (event buffers given back, heap limit):
  that needs an E2E Groth16 proof (V2/V5). The predicate inputs are tested above.

## Hand-offs

- **H1a / T4 (budget).**
  - H1a's open question stays open: the default budget is `recommendedMaxWorkingSetSize` (28.08 GiB),
    above memguard's 28 GiB kill line, with no host reserve subtracted at allocation.
  - V1′ does not change `budget.rs` (H1a's file). `DEFAULT_HOST_RESERVE` cannot be calibrated before
    an E2E run, so V3 calibrates it with the GPU-resident peaks.
  - Until then the tier table is keyed by the budget, not the budget minus the reserve.
  - T4 must still make every gpu-run class export `SP1_METAL_MAX_WORKING_SET_BYTES`.
- **V0 (server).**
  - The server's Setup now calls `try_cuda_worker_builder_with_machine` and turns a refusal into
    `InternalError`.
  - zk-miner (ZS3/ZS12) should also refuse before it starts the server. The message names the
    budget and the 24 GB minimum.
- **V3.** Refine `METAL_TIERS`. Every field is a single constant in `metal_tier.rs`, and the unit
  tests pin the X4 invariants, not the values.
- **T3/V2.** The first-use allocation in `CudaShardProverInner::get_buffer` runs with the first
  shrink setup. Re-measure the W1 start-up gate on the real Setup (the figure here is a model).
- **V2 (S10, gnark-ffi macOS memory calls).** V1′ added only `host_memory::set_unified_memory_query`
  (macOS-only, inert until registered). If S10 gives macOS a general `available()` (mach VM
  statistics), the registered Metal query should still take precedence, or the two be combined.
- **V3 / V5 (lazily grown buffers).** Once grown, the shrink (2 x 128 MiB) and wrap (2 x 325.7 MiB)
  buffers stay in their pools for the life of the process: no trim path frees them, and
  `set_release_after_groth16` does not touch them. As on CUDA's eager pools, so no regression, but
  on unified memory the wrap pool's 651 MiB stays charged after one Groth16 proof. V3/V5 decide
  whether to release them after the wrap.
- **V3 (eager prover objects).** Build the shrink and wrap prover objects and the shrink setup
  lazily, not in compressed mode (PLAN 2.2 item 2), which needs sp1-prover changes.

## Shared files touched (minimal, additive)

- `sys/tests/metal_policy_arms.rs` (H3's): `PENDING` emptied, as H3's note asks.
- `shard_prover/src/prover.rs` `get_buffer` (no W1 owner of that function): a Metal-only branch
  that grows an empty pool buffer to `max_trace_size`.
- `server/src/server.rs` (V0's in W3): Setup uses the fallible builder.
- `prover_components/src/lib.rs`: `pub mod metal_tier`.
- `crates/recursion/gnark-ffi/src/host_memory.rs` (V2's S10 area, round 1): the macOS-only
  `set_unified_memory_query` hook and its check at the top of `available()`. Additive; Linux and
  Windows compile the same code as before.
- `crates/prover/src/worker/prover/core.rs` (sp1-prover's record gate, round 2): the closure of
  `record_gate()` moves into `host_record_turns()`; `default_record_turns` is split into its memory
  term and `record_turns_capped` (same results, `record_turns_default` unchanged and passing); and
  the macOS-only `set_unified_memory_record_turns_cap` / `default_worker_record_turns` with their
  `OnceLock`. On Linux and Windows nothing sets the cap and the default is computed as before.

There is no `Cargo.toml`, `Cargo.lock`, `build.rs`, kernel-table or `sys/src/metal/` change, and no
new crate.

## PARITY.md rows to add

| Feature | CUDA | Metal (V1′) | Parity item |
|---|---|---|---|
| Sizing key | `ceil(total) + 4` "GB" tiers | working-set budget tiers (`METAL_TIERS`) | V3 (refine), ZS12 (24 GB) |
| Core element threshold | up to 402,653,184 (>30 GB) | 2^27 / 2^28 / 285,212,672 by tier | PAR8 (full threshold on 64 GB+), V3 |
| Minimum memory | panic below 16 "GB" | clean refusal below a 14 GiB budget (16 GB Macs) | ZS12 |
| Trace buffers per prover | 2 (≤30 GB) or 4 | 1 (24 GB tier) or 2 | PAR8 |
| Shrink/wrap trace buffers | allocated at start-up | on first use | PAR8 |
| `drop_ldes`, `recompute_gkr` defaults | on only for small cards | on, every tier (env overrides) | PAR8 |
| Compress prover stream (`SP1_GPU_RECURSION_STREAM`) | own stream above 30 GB | single stream (env overrides) | PAR7 |
| GPU Groth16 (`groth16_gpu`) | above 16 GB | false | W5 |
| Core workers | 4, or 8 with own stream and 48 GiB host RAM | 1 (env overrides) | PAR8 |
| Recursion prover workers / buffers | 8 / 8 | 1-2 / 1-2 (env overrides) | V3, PAR8 |
| Core engine buffer | 4 | 1-2 (env overrides) | V3 |
| `TRACE_CHUNK_SLOTS` | 5 | 2 (env overrides) | V3 |
| Normalize program cache | 32 with ≥ 64 GiB available host RAM, else 5 | 5, set by the tier; the CUDA rule is skipped on Metal (`!is_metal()` in `builder.rs`), though `available()` is now known there | W6 (E-W0-3 O-item), PAR8 |
| `core_setup_checks` | 2 | 1 (X5; `SP1_CORE_SETUP_CHECKS=2` selects CUDA's) | PAR12 |
| Release device caches after Groth16 | SYCL, 16 GB HIP | on (assumed) | V5 |
| Shrink / wrap persistent pk | kept at total ≥ 24 GiB | same rule on the budget | none |
| Host global allocator (`sp1-gpu-host-alloc`) | mimalloc at ≥ 64 GiB RAM (Linux), keep-warm at ≥ 128 GiB | system allocator on macOS, explicitly; `SP1_HOST_ALLOCATOR` overrides; a forced mimalloc gets no large-block cache (limit 0) | PAR8 |
| Host memory the wrap decisions read (`host_memory::available()`) | `MemAvailable`, capped by cgroup v2 | min(budget free bytes, budget − `phys_footprint`), registered by the Metal builder | V5 |
| Give back recycled event buffers before the final wrap | below 64 GiB available | below 64 GiB of the Metal figure: on every Mac budget below 64 GiB | V5 |
| CPU Groth16 helper Go heap limit (`GOMEMLIMIT`) | below 18 GiB available | below 18 GiB of the Metal figure (16 GiB budget: yes; this Mac's 28 GiB: no) | V5, W5 |
| GPU Groth16 / PLONK wrap host-memory check, helper prestart | `mem_available` from `MemAvailable` | the Metal figure; reached only when `SP1_GROTH16_GPU`/`SP1_PLONK_GPU` forces a GPU wrap (`groth16_gpu = false`) | W5 |
| Shrink / wrap prover objects | built at start-up | built at start-up (trace buffers lazy) | V3, PAR8 |
| Shrink setup at engine start (`ShrinkProver::new`) | at start-up | at start-up, in compressed mode too: one 128 MiB shrink buffer; shrink pk kept on budgets ≥ 24 GiB | V3, PAR8 |
| Grown shrink/wrap trace buffers | held for the process (eager) | held for the process once grown (2 x 128 MiB, 2 x 325.7 MiB) | V3, V5 |
| Core trace buffers with 1 core worker | n/a (4-8 workers) | 2 on the 32-48 GB and 64 GB+ tiers, second probably idle | V3 |
| Arena bytes for wrap helpers | HIP arena size | 0 (no arena) | none |
| Core record gate default (`SP1_WORKER_RECORD_TURNS`, sp1-prover `record_gate`) | core-count rule (3 at 12-31 cores, one per 8 cores from 32), capped by 8 GiB of available memory a turn, at least 2 | core-count rule capped by the tier (`max_record_turns`: 2 on the 24 GB tier, 3 above), not by the host-memory figure; this Mac: 3, as before round 1 (env overrides) | V3, PAR8 |
