# V1′: Metal sizing and pinned allocator before any E2E

Date 2026-11-23. Branch `sp1metal/V1p` (worktree `/Users/user/zkminer/deps/sp1-wt-V1p`), from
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
| E-W0-10: macOS host-memory knobs set explicitly, not taken from `None`/0 | `host_alloc/src/lib.rs`; `builder.rs` | **Done.** `host_alloc`: on macOS the system allocator is chosen explicitly, not because the RAM is unknown. `host_ram_bytes()` now reads `hw.memsize` (it returned 0 before). `keep_warm` stays off (it is Linux-only). `builder.rs`: `more_core_workers` is false on Metal. The tier sets the core worker count and the normalize cache size explicitly. `set_release_after_groth16` is on (see PARITY). |
| X4 starting defaults | `metal_tier.rs` `METAL_TIERS`, `builder.rs` | **Done.** 1-2 trace buffers per prover. Shrink/wrap trace buffers allocated on first use. `drop_ldes` and `recompute_gkr` on. `groth16_gpu = false`. Single stream. 1 core worker. 1-2 recursion provers. `TRACE_CHUNK_SLOTS=2`. Engine buffers of 1-2. Every `SP1_*` override still wins. |
| Lazy shrink/wrap provers | `components.rs` `trace_buffers`, `new_cuda_prover_with_buffers`; `shard_prover/src/prover.rs` `get_buffer` | **Done for the trace buffers**, which are the provers' large start-up allocation. The prover *objects* are still built at start-up, because `SP1WorkerBuilder` takes them as `Arc`s. Their other start-up work (twiddles, zerocheck bytecode, interactions) is small and was not measurable here (no Metal kernels yet, see "Not verified"). The pools start with empty `PinnedBuffer`s. `get_buffer` allocates one at `max_trace_size` the first time it is taken, on Metal only, and the pool keeps it. In compressed mode the wrap pool is never allocated. The shrink program's setup at engine start (`ShrinkProver::new` in sp1-prover) takes one 128 MiB shrink buffer. |
| `core_setup_checks = 1` (X5) | `components.rs` | **Done.** It returns 1 on Metal and 2 elsewhere. `SP1_CORE_SETUP_CHECKS` still overrides (sp1-prover). |
| E-W0-7 arms at the `builder.rs` sites | `builder.rs` | **Done.** `sp1_hip_arena_scatters` is not reached on Metal, because the tier is taken first. `set_arena_bytes` registers `|| 0` on Metal without calling `sp1_hip_arena_bytes`. All 9 H3-pending `builder.rs` backend sites carry the `Metal arm (docs/metal-port/PLAN.md H3` citation, and the `PENDING` entry in `sys/tests/metal_policy_arms.rs` is removed. |
| Tier table states which variable it sets on each path, and a test shows it takes effect (E-W0-1) | `metal_tier.rs` module doc; `tests/metal_sizing.rs` `child_threshold` | **Done.** GPU path: the tier writes `SP1CoreOpts::sharding_threshold.element_threshold`, and `SP1_GPU_ELEMENT_THRESHOLD` caps it. The CPU-path `ELEMENT_THRESHOLD` has **no effect** on the GPU path: it is overwritten, as on CUDA. Tested at 1e8 (takes effect), at 402653184 (capped to the tier's 2^28), and with `ELEMENT_THRESHOLD=5e7` (ignored). `TRACE_CHUNK_SLOTS` is written to `opts.trace_chunk_slots` unless it is set. The worker settings each apply only when their `SP1_WORKER_*` variable is unset. |

### The Metal tier table (`METAL_TIERS`)

| Tier | Budget | Element threshold | Trace buffers | Core / recursion workers | Engine buffers | Shrink/wrap pk kept | Normalize cache |
|---|---|---|---|---|---|---|---|
| refused (16 GB Macs) | < 14 GiB | — | — | — | — | — | — |
| 24 GB (minimum target) | 14 – 24 GiB | 2^27 = 134,217,728 | 1 | 1 / 1 | 1 / 1 | no / no | 5 |
| 32–48 GB (first tuned tier; **this Mac, 28.08 GiB**) | 24 – 40 GiB | 2^28 = 268,435,456 | 2 | 1 / 2 | 2 / 2 | yes / yes | 5 |
| 64 GB+ (high end) | ≥ 40 GiB | 285,212,672 (CUDA's 24 GB tier) | 2 | 1 / 2 | 2 / 2 | yes / yes | 5 |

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
| Unit tests (pure table) | `sp1_gpu_prover` lib tests: `metal_tier::tests` | **4/4 pass** (`unit.log`). Covers: refusal at 10.7 GB, 0, floor − 1 and 11 GiB; tier boundaries (14/16/18/24/28.08/40 GiB, `u64::MAX`); X4 invariants on every tier (≤ 2 buffers, lazy, flags, single stream, no GPU Groth16, 1 core worker, threshold below `ELEMENT_THRESHOLD` and increasing); the start-up trace-buffer bytes of every tier ≤ 4 GiB, with CUDA's figure for this Mac. |
| Metal integration (`tests/metal_sizing.rs`, child processes) | `gpu-run --light …/metal_sizing-* --test-threads=1` | **6/6 pass, 1 ignored by design** (`sizing.log`). |
| — Refusal | `child_refuses` | Budgets of 11,489,037,516 B (10.70 GiB, a 16 GB Mac) and 15,032,385,535 B (14 GiB − 1) are refused by `check_gpu_sizing`, `metal_sizing` and `try_local_gpu_opts`, each with the same error and no panic. |
| — Tiers | `child_tier` | No budget set: 30,150,672,384 B (28.08 GiB) → "32-48 GB", threshold 268,435,456, 2 buffers. 16 GiB and 14 GiB → "24 GB", 134,217,728, 1 buffer. 24 GiB → "32-48 GB". In each case `drop_ldes`, `recompute_gkr`, `trace_chunk_slots == 2` and lazy were checked. |
| — E-W0-1 variables | `child_threshold`, `child_overrides` | As in the table above. Also: at 16 GiB, 134,217,728. `TRACE_CHUNK_SLOTS=3`, `SP1_GPU_DROP_LDES=0` and `SP1_GPU_RECOMPUTE_FIRST_LAYER=false` take effect. |
| **W1 gate: start-up trace buffers ≤ 4 GiB** | `gpu-run --tag V1p-startup …/metal_sizing-* metal_startup_trace_buffers --ignored --exact` (exclusive) | **Pass** (`startup.log`). Measured through `cuda_mem_get_info` (allocator scope), with the builder's own sizes (`trace_buffer_sizes`, `trace_buffer_count`, `lazy_shrink_wrap_buffers`, `trace_buffers`):<br>- this Mac: **3,238,002,688 B (3.02 GiB)**, equal to the prediction;<br>- the CUDA sizing on this Mac would allocate 10,526,381,376 B (9.80 GiB). E8's "≈ 10.3 GiB" was an approximation; this figure is computed from the constants, not allocated;<br>- 24 GB tier (16 GiB budget): 1,082,130,432 B (1.01 GiB);<br>- shrink and wrap pools hold 0 bytes.<br>These are **allocator-held bytes** of shared buffers. The test does not touch the pages, so this is the budget figure, not `phys_footprint`. |
| W1 gate: 16 GB budget refuses cleanly | `child_refuses`, above | **Pass.** |
| Positive controls | Mutations: (1) `metal_sizing` clamps the budget up to the floor; (2) `lazy_shrink_wrap_buffers()` returns false | (1) `child_refuses` **fails** (`mut1.log`). (2) `metal_sizing_cases` **fails** at the lazy assert (`mut2.log`). Both reverted. Mutation 1's rebuilt binary was run by `cargo test` itself, outside gpu-run. That binary allocates no buffer: only the budget query and the Metal device. |
| H3 grep gate | `cargo test -p sp1-gpu-sys --test metal_policy_arms` | **2/2 pass**, with `PENDING` now empty. Every site in the scan is armed. |
| host_alloc | `cargo test -p sp1-gpu-host-alloc` | **3/3 pass** (`host_alloc.log`). New: `macos_reads_the_host_memory_and_keeps_the_system_allocator`. `host_ram_bytes()` equals `sysctl -n hw.memsize`, and the choice is "system" with no keep-warm. |
| G-DET | the `metal_sizing` binary 20 times under `gpu-run --light` | **20/20 pass** (`det-*.log`). There is no transcript here; this checks that the sizing is stable. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, the `metal_sizing` binary | **Pass** (`gval.log`). All 11 child processes printed "Metal API/GPU Validation Enabled", with no validation errors. |
| G-BUD | the refusal at 10.7 GiB; the 16 GiB (24 GB-tier) budget sizes and allocates its start-up buffers | **Pass, at the sizing level only.** No stage or E2E run is possible before H1b/H1c and the kernels. V2/V3 run G-BUD end to end. |
| G-MEM | the start-up trace-buffer bytes above | Recorded. Per-phase peaks need a prover run (V3). |
| G-IR | — | n/a: no kernels. |
| G-PERF | — | n/a: nothing timed. The sizing calls take microseconds. |
| G-REG clippy (Metal) | `cargo clippy -p sp1-gpu-prover -p sp1-gpu-host-alloc --no-deps --all-targets --all-features`; `-p sp1-gpu-shard-prover -p sp1-gpu-server --no-deps --lib --bins`; `-p sp1-gpu-sys --no-deps --tests`; all with `-D warnings -A incomplete-features` | clean (`clippy-a/b/c.log`). No `allow` attributes were added. |
| G-REG clippy (`SP1_GPU_BACKEND=none`, the CUDA cfgs without kernels) | the same crates | clean (`clippy-none*.log`). |
| G-REG tests (CPU) | shard_prover, server | Not runnable on this Mac. Their test targets need the 47 `test-artifacts` guest ELFs (Succinct toolchain), as H3 found. `--lib --bins` compiles. |
| G-REG Linux/Windows | `cargo +1.97.1 check/clippy --target x86_64-unknown-linux-gnu` / `x86_64-pc-windows-msvc` | **Could not run.** `ring` and `libmimalloc-sys` need a C cross-compiler that this Mac lacks (`linux.log`, `cross-*.log`). Every change is behind `BACKEND == "metal"` (a `const`, true only under `cfg(metal_backend)`, which is macOS-only) or `cfg(target_os = "macos")` (host_alloc). C1's Docker runbook settles it at the wave gate. **`sp1-gpu/scripts/c1-preflight.sh`** on commit `f51ab037e` passes (`c1-preflight.log`, `c1/summary.txt`): lockfile pass; audit pass (the V1′ files are listed as shared, for review); `cargo check --locked` of the touched crates' tests and libraries with the cuda, hip and sycl cfgs all pass. |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-prover -p sp1-gpu-shard-prover -p sp1-gpu-host-alloc -p sp1-gpu-server -p sp1-gpu-sys -- --check` | clean |
| G-REV | — | pending (reviewers) |

## Verified vs assumed

**Verified** (by the tests above):
- the tier choice from the real runtime budget;
- the refusal without a panic;
- which threshold variable takes effect on the GPU path;
- the overrides;
- the start-up trace-buffer bytes (3.02 GiB against CUDA's 9.80);
- empty shrink/wrap pools;
- `host_ram_bytes` on macOS;
- the H3 gate.

**Assumed, not measured:**
- the 14 GiB floor, and with it a 24 GB Mac's working set;
- every threshold, which is reused from CUDA's tiers;
- that 2^28 fits under memguard's 24 GiB stop on this Mac (V3);
- 1-2 recursion provers and engine buffers of 1-2 (V3 measures backpressure);
- that `set_release_after_groth16 = true` helps on unified memory;
- that the prover objects' other start-up allocations are small;
- that the normalize cache of 5 is the right Metal default (W6 O-item from E-W0-3).

**Not verified:**
- `get_buffer`'s first-use allocation inside a real prover: it needs a `TaskScope` (H1b) and kernels.
  T3/V2 exercise it. The code is four lines, and a full-size pool never takes the branch;
- the server's `Setup` refusal end to end: the server does not link on Metal yet (H1d: 178 undefined
  symbols). The refusal it calls is the one tested.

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
  shrink setup.

## Shared files touched (minimal, additive)

- `sys/tests/metal_policy_arms.rs` (H3's): `PENDING` emptied, as H3's note asks.
- `shard_prover/src/prover.rs` `get_buffer` (no W1 owner of that function): a Metal-only branch
  that grows an empty pool buffer to `max_trace_size`.
- `server/src/server.rs` (V0's in W3): Setup uses the fallible builder.
- `prover_components/src/lib.rs`: `pub mod metal_tier`.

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
| Normalize program cache | 32 with ≥ 64 GiB available host RAM, else 5 | 5, explicitly (host memory unknown to gnark-ffi on macOS) | W6 (E-W0-3 O-item), PAR8 |
| `core_setup_checks` | 2 | 1 (X5; `SP1_CORE_SETUP_CHECKS=2` selects CUDA's) | PAR12 |
| Release device caches after Groth16 | SYCL, 16 GB HIP | on (assumed) | V5 |
| Shrink / wrap persistent pk | kept at total ≥ 24 GiB | same rule on the budget | none |
| Host global allocator (`sp1-gpu-host-alloc`) | mimalloc at ≥ 64 GiB RAM (Linux), keep-warm at ≥ 128 GiB | system allocator on macOS, explicitly; `SP1_HOST_ALLOCATOR` overrides | PAR8 |
| Arena bytes for wrap helpers | HIP arena size | 0 (no arena) | none |
