# Metal port of sp1-gpu (SP1 GPU prover) to Apple Metal: master plan

**Status: binding plan, revision 2 (2026-11-22).** This revision applies every erratum (E1–E17), missing item, re-ordering (R1–R5) and estimate change from `CRITIQUE.md`, plus the owner decisions of 2026-11-22 (section 12). Section 13 lists what changed from the draft and why. `CRITIQUE.md` stays unchanged as the evidence record; where this plan cites "E*n*", "R*n*" or "X*n*", the evidence is there.

Repo: `/Users/user/zkminer/deps/sp1-metal`, branch `zkminer/metal` at `d20bbb645`. This equals hemilabs/sp1 `zkminer/pin-2026-11-17`, which zk-miner main pins; hemilabs/sp1 main `820d55ef6` contains it.
Crate root for every relative path below: `sp1-gpu/crates/`. Kernels live in `sys/{include,lib}`. The runtime ABI is in `sys/src/runtime.rs`; the other live C entry points are in `sys/src/{dft,kernels}.rs` (E5).
Consumer: zk-miner beta branch `metal-3.1-v2` (worktree `/Users/user/zkminer/zk-miner-wt-rebase-full`, `4d61d56`), crate `zkminer-prove-sp1`, which drives `sp1-gpu-server` through `sp1-sdk`/`sp1-cuda`.
Pattern source: the finished risc0 Metal port, `/Users/user/zkminer/deps/risc0-3.1-rebased` (`docs/metal-port/{PLAN,CRITIQUE,BASELINES}.md`, `r17/`, `zkp/src/hal/metal`, `tools/metal_audit`).
Target machine: Mac Studio M5 Max (32 GPU cores), 36 GB unified memory, macOS 27.2, Apple `metal` 32023.922 (offline toolchain via `source /Users/user/zkminer/env.sh`). No sudo, CLT only.

Inputs: `scratch/sp1/P0/{arch,integration,lessons}/REPORT.md`, `arch/kernel-table.md` (279 `__global__`), `CRITIQUE.md` and its probes in `scratch/sp1/P0/critic/` (`probes/run.sh` reruns them). Statements marked **verified** were read in code or measured by the P0 agents or the critic. Section 11 lists claims that are still **unverified**.

---

## 1. Goals, scope, non-goals, status today

### Goals
1. **Run the full SP1 proving pipeline on the Apple GPU.** The order is:
   - shard proving for core (tracegen, then commit, logup-GKR, zerocheck, jagged sumcheck, jagged eval, basefold/FRI);
   - then compress and shrink with the same shard prover on the recursion machine;
   - then the wrap STARK (Poseidon2-BN254 merkle plus MultiField32 challenger);
   - then Groth16 on the GPU (goal 4).

   Proofs must verify with the unchanged SP1 CPU verifier. **Determinism is defined up to the grinding witness** (E1): PoW grinding is a first-wins race on CUDA (`challenger.cuh:176-210`) and on the CPU (`find_any`), and the witness is observed, so later query indices depend on it. Required:
   - every transcript is equal to the CPU (slop/p3) backend up to and including each grind, for every deterministic stage: commitments, sumcheck messages, openings;
   - every proof verifies;
   - in **deterministic-grind test mode** (smallest witness; section 3.0) the full proof bytes equal the CPU prover's for a fixed shard and 20 repeated runs are byte-identical.
2. **Ship `sp1-gpu-server-metal`.** It is a macOS arm64 server binary that speaks the unchanged `sp1-cuda` bincode protocol (Setup / ProveWithMode / Destroy over the unix socket). zk-miner's `zkminer-prove-sp1` must discover it, size it, schedule it and benchmark it on Macs, as the risc0 Metal worker is today.
3. **Performance first, ship decision later** (owner, 2026-11-22). The target is risc0-parity scoring: about 2.7 M SP1 c/s on `zkop-mix` (50,007,139 cycles in about 18.5 s of `stark_secs`) on the M5 Max, with a correct and deterministic path first. No speed bar gates the beta yet; the owner decides from measurements whether it is fast enough. The blended-score analysis (section 8, E10/X1) is information for that decision, not a gate.
4. **Groth16 on the GPU (in scope, mainline).** A Metal Groth16 prover for the gnark proof format (R1CS solve, MSM G1/G2, computeH NTT), reusing the risc0 Metal MSM/NTT/computeH. It is scheduled after the server works end to end (W5). Rationale: section 6 W5.
5. **Full parity with CUDA (end goal).** Everything that runs on the CUDA server path must eventually run on Metal. Metal-only starting defaults (section 2.2, X4) are allowed only as recorded deviations. Each has a parity item in W7 (or elsewhere, listed in the W7 ledger) with an acceptance test against CUDA behaviour and the CPU.

### Scope
- `sys`:
  - a new Metal backend: `SP1_GPU_BACKEND=metal`, a `build.rs` branch, a Rust Metal runtime implementing the 49-function runtime ABI **plus the 7 live non-getter C entry points** (E5), and a getter→pipeline table for **272 declared / 175 live getters** (E5);
  - MSL rewrites of the server-path kernels: 126 templates plus the NTT (about 18k CUDA lines; 73 simple, 42 medium, 11 hard);
  - shared MSL headers: KoalaBear, KoalaBear ext4 (x^4 = 3), septic, BN254 Fr/Fq/Fq2 and curve points, Poseidon2 KB16 and BN254-3;
  - the Groth16 kernels (W5) and, for parity, the PLONK, tracegen and off-default kernels (W7).
- Rust GPU crates on the server path:
  - `cuda` (runtime wrapper), `host_alloc`, `commit`, `merkle_tree`, `challenger`, `logup_gkr`, `zerocheck`, `jagged_*`, `basefold`, `tracegen`, `shard_prover`, `prover_components`, `server`, `utils`; later `groth16` (W5) and `plonk` (W7);
  - backend branches: **61 `BACKEND`/cfg references across 21 files** (E15), each given an explicit Metal arm by H3; the rest of the crates is untouched.
- SP1-side blockers S1–S12 from the integration report: `crates/cuda`, `crates/sdk`, `gnark-ffi`.
- The zk-miner integration items Z2–Z22, plus ZS11/ZS12/KS1.
- Conformance harnesses (T2′, T3), end-to-end tests, benchmarks, packaging, CI build, and fork build checks for Linux/Windows (C1).

### Non-goals
- **Grid-sync kernels, CUDA graphs and dynamic parallelism.** The STARK server path uses none of them (**verified**). The one grid sync in the Groth16 path (`r1cs_solver.cu:424`) becomes multi-pass in B1.
- **Metal 4 tensors.** `MTLResidencySet` is **not** a Metal 4 API (macOS 15+) and is required (E2, section 3.3).
- **HIP-only and SYCL-only variants** (RDNA NTT variants, wave64 paths). Parity (goal 5) is with CUDA. Vendor libraries used only by CUDA (sppark, cuPQC `nvidia-ntt`) are matched functionally by the Metal NTT, not ported.
- Multi-GPU, cloud/EC2 (out of scope for now), sandbox/cgroup confinement on macOS. Confinement is documented parity with risc0 (Z4/Z11).
- The native JIT executor (x86_64-Linux only; a CPU feature, not a GPU one). The Mac uses the portable executor.
- Signing and notarization. The beta ships unsigned, as risc0 did.

Everything else that CUDA runs (cooperative zerocheck, logup device rounds, all GPU tracegen chips, all challenger paths, separate recursion stream, `lde_fused`, GPU Groth16, PLONK wrap, CUDA's memory defaults) is in scope: initially deferred, then delivered by the parity ledger (W7).

### Status today (verified)
| Area | State |
|---|---|
| CUDA sources | 51,648 lines in `sys` (include 19.3k, lib 25.2k, sppark 9.2k); 279 `__global__`; Rust declares **272 getters, 175 called from non-test code** (`critic/live_getters.py`; the P0 count of 267/174 was low). |
| Non-getter C ABI | 7 live entry points beyond `runtime.rs`: `sppark_init` (via `dft_init_default_stream`), `dft_init_twiddles`, `batch_coset_dft` (`sys/src/dft.rs:20-34`, used by `basefold/src/encoder.rs:127-155`); `zerocheck_coop_smem_cap`, `jagged_fold_metadata_block_dim`, `jagged_fold_metadata_section_size`, `logup_gkr_device_rounds` (`sys/src/kernels.rs:68,142,143,213`). On CUDA `batch_coset_dft` is sppark, not `kb_ntt` (`lib/ntt/CMakeLists.txt:29-31`); HIP uses `kb_ntt.cu`, SYCL `lib/sycl/ntt.cpp`. |
| Portability layers | HIP: `hipcc` compiles the same `.cu` with a `gpu_compat.cuh` cg shim plus `kb_ntt.cu`. SYCL: `icpx` compiles 52 sources with a forced `gpu_backend.cuh`; getters return launch thunks that unpack `void**` by C++ parameter types; runtime is `lib/sycl/runtime.cpp` (1,085 lines), `ntt.cpp` (434). The CUDA runtime is `lib/runtime/stream.cu` (1,607 lines). Every PTX has a portable C++ path. **The same-.cu trick does not work for MSL** (address spaces, no `void**` launch). |
| Runtime ABI | `sys/src/runtime.rs`: 49 extern fns. Categories: malloc/free/mem_get_info/release_cached; host/huge/register; memset/memcpy H2D/D2H/D2D sync and async; device sync; events create/timing/destroy/record/sync/elapsed/query; streams create/destroy/sync/wait_event/query; malloc_async/free_async; `cuda_launch_host_function`; `cuda_launch_kernel(ptr, grid, block, void** args, shmem, stream)`; mem pools; nvtx; `sp1_hip_*`, `sp1_video_memory_budget`, `sm_count`, `device_name`. |
| Backend policy branches | 61 `BACKEND`/cfg references in 21 files. With `BACKEND="metal"`, every `!= "cuda"` test silently picks the AMD/Intel arm: `zerocheck/src/prover.rs:1275,1320` (`tuned_defaults()`), `prover_components/src/builder.rs:49-55,500` plus the tier code, `logup_gkr/src/sumcheck.rs:82`, `merkle_tree/src/single_layer.rs:315`, `server/src/main.rs` (removes `CUDA_VISIBLE_DEVICES`; fine). |
| Forced GPU tracegen | `GlobalChip::supports_device_main_tracegen` returns `true` unconditionally (`tracegen/src/riscv/global.rs:59-61`), as do 8 recursion chips for main and preprocessed traces (`tracegen/src/recursion/*.rs:101`, dispatch `recursion/mod.rs:21-33,129-141`, partition `tracegen/src/lib.rs:82,170`). Only the RISC-V ALU chips have a switch (`SP1_GPU_TRACEGEN`, `riscv/mod.rs:31-49`). |
| Server-path features | No thrust/CUB, no grid sync, no 64-bit atomics, no dynamic parallelism, no graphs; cg only 32-wide reductions. Rewrite counts: `cg::` 107, `__syncthreads` 127, `__shfl` 77, `__constant__` 75, `printf` 69, `__shared__` 36 (+12 extern). |
| Inter-threadgroup waits | `scan.cuh:99` and `fold_metadata.cu:104` are **ticketed** look-backs (dynamic ticket from `atomicAdd(BlockCounter)`, `scan.cuh:69-75`, `fold_metadata.cu:50-55`). `logup_gkr/round.cu:357-359` is a threadfence last-block reduction with no spin; SYCL disables it with `logup_gkr_device_rounds() = 0` (host rounds). `scan.cuh` is used only by the Global-chip septic scan (`cuda/src/scan.rs`), not by the IOP. |
| Zerocheck bytecode | 37 live interpreter entry points from about 5 templates (`lib/zerocheck/sequential.cu:126,439,542,644,785,942`): sequential kb/ext × {32…1024} (12), wave-uniform (5), bivariate (6), bivariate_vec 2/4/12 (3), vec4_uniform (3), cooperative (4). Core RiscvAir: 122 chips, 6,235 chunks, 1.67 M instructions, **max_reg ≤ 94**, tier use {32: 4,359; 64: 1,783; 128: 93}; compress max_reg 76; wrap 17 (`critic/zcstats.log`). |
| Memory sizing | `gpu_memory_gb()` = `ceil(total) + 4` (`builder.rs:88-91`): 33 on this Mac, which selects the largest tier (402,653,184 elements, `:157`), `trace_buffer_count = 4` (`:98-104`), `separate_recursion_stream` (`:49-55`), `groth16_gpu = true` (`:500`), `drop_ldes`/`recompute_gkr` off. Four provers pre-allocate about 10.3 GiB of pinned trace buffers at Setup (`builder.rs:462-485`). A 16 GB Mac gets 15 and panics at `builder.rs:115`. |
| CUDA 5090 profile | Kernels about 33% of wall, GPU idle about 61%, CPU executor 38% (`docs/5090_optimization_plan.md`). Per-shard peak: logup-GKR about 13 GiB, jagged about 9, zerocheck about 4.5, overall about 17.7 GiB. At 2^25: zerocheck 1.21 s, commit 0.41, jagged 0.19. |
| CPU baseline on this Mac | Core proof of 14,966 cycles: 7.72 s / 10.8 GB RSS. Groth16 of 14,966 cycles: 108.2 s (core+compress 36.6, shrink 2.0, wrap STARK 46.9, gnark 22.7), 28 GB RSS. 4.5M cycles: 20.5 s (220K c/s). 31.5M cycles: runaway at defaults (80 GB + 43 GB swap, killed); 148.5 s (212K c/s), 24.9 GB with `SP1_GPU_ELEMENT_THRESHOLD=134217728 TRACE_CHUNK_SLOTS=2`. CPU floor about 0.21 M c/s. |
| Benchmark metric | `stark_secs` (**verified**, E9): the benchmark times `prove(...).compressed().run()` = execution + core + compress tree, key setup outside the timer (`zkminer-prove-sp1/src/main.rs:3355-3371`); wrap timed as Groth16 minus compressed (`:3387-3406`); median of up to 3 runs within 60 s after a 200-iteration warm-up (`types.rs:200-226`). |
| zk-miner | `sp1_server_name` metal→`None` (`discovery.rs:2079-2086`); `sp1-cuda` `start_server` panics on arm64 (`crates/cuda/src/server.rs:3,250-257`); worker device check is CUDA-only (`main.rs:1466-1488`); reaper reads `/proc` (`main.rs:969-1240`). |
| Compiler facts (probed) | `-std=metal3.2` accepts lambdas (3.1 rejects them); lambdas in a loop with runtime-indexed registers are correct at -O2/-O0 for 4- and 16-byte registers up to 16 KB private per thread (E17). Template kernel plus `[[host_name]]` plus simdgroup reduce works. `unsigned __int128` in a kernel crashes the AGX compiler service at PSO creation. `[[max_total_threads_per_threadgroup]]` must precede `kernel void`. `device T* device*` struct members are rejected in metal 3.1/3.2/4.0; unqualified pointer members are rejected in 4.0 (E3). Default compile records `macosx27.2.0`/AIR v29; `-mmacosx-version-min=26.0` gives AIR v28 (E14). |
| Metal runtime facts (probed, M5) | Missing residency on a pointer reached through a struct gives 1,048,575/1,048,576 wrong with status Completed (E2). Queue-level `MTLResidencySet`: 0 wrong, 4.4 µs per added buffer, 93–141 µs per commit. Serial encoder orders `gpuAddress`-only write→read with or without barriers; barriers cost nothing measurable; tiny dispatch 0.17 µs encode + 0.7 µs GPU (E12). 64 B readback round trip 106–154 µs mean for every wait mechanism (E11). Ticketed look-back correct at 1K/16K/64K threadgroups, 0.4 µs per hop; last-threadgroup counter with device-scope fences 2,000/2,000 (E7). `maxBufferLength` 21.06 GiB; working set 28.08 GiB; 1 GiB first touch 58 ms (E17). |
| Disk | About 213 GB free after the owner's cleanup (2026-11-22). |

---

## 2. Target hardware and memory strategy

### 2.1 Hardware matrix (SP1; owner decision D2)
| Tier | Hardware | SP1 status |
|---|---|---|
| Not supported | Intel Macs, 8 GB, A-series | Worker refuses with a clear message. |
| **Refused cleanly** | 16 GB base chips (working set about 10.7 GiB) | Clean refusal in the server (V1′) and in zk-miner sizing (ZS3/ZS12). **Never a panic** (today `builder.rs:115` panics). |
| **Minimum target** | 24 GB M4/M5 base and Pro | Smallest Metal tier, one core worker, sequenced recursion/wrap/Groth16, lazy provers. Validated on owner hardware (ZS12). |
| First tuned tier | 32–48 GB Pro/Max | Default tier. Tune on M4/M5 Pro (16–20 cores) and validate on the 32-core M5 Max. |
| High end | 64 GB+ Max/Ultra | Larger tiers, concurrent core workers, CUDA-default memory configuration where it fits (PAR8). |

Rules carried from risc0 section 9:
- Never assume a fraction of RAM. Use `recommendedMaxWorkingSetSize` (28.08 GiB measured here) minus a host reserve.
- Tune for 8–20 GPU cores. Never hard-code 32.
- Cold start must be warmed at install or start, never inside a job deadline.

### 2.2 Memory strategy (unified memory: one budget)
On CUDA, VRAM (8.9–11.5 GB at the 134M/268M tiers) and host RSS (24–45 GB on the 5090 host) are separate. On a Mac they share one pool, and the unchanged CUDA sizing code picks the worst configuration for this Mac (E8). The strategy:
1. **Metal sizing before any server run (V1′, W1).** `gpu_memory_gb()`'s `ceil(total) + 4` rule must never reach the >30 GB branch on Metal. An explicit Metal tier table keyed by the working-set budget sets `ELEMENT_THRESHOLD`, trace buffers and the flags below. S12 (`local_gpu_opts` sizing) and S8 (pinned allocator) land in W1, before any in-process E2E or server run (R1).
2. **Metal starting defaults (X4, approved as starting defaults; parity in PAR7/PAR8/W5):**
   - 1–2 trace buffers per prover, instead of 4;
   - shrink and wrap provers built lazily (not in compressed mode), instead of at Setup;
   - `drop_ldes` and `recompute_gkr` on;
   - `groth16_gpu = false` (CPU gnark helper) until W5 passes, then the Metal GPU Groth16 becomes the default;
   - a single stream (no `separate_recursion_stream`) until PAR7 measures it;
   - one Metal core worker, one or two recursion provers, `TRACE_CHUNK_SLOTS=2` (`config.rs:219-239` defaults to 4 core workers, 8 recursion provers and buffers 4/8 with no backpressure).
   Each deviation is listed in `docs/metal-port/PARITY.md` with its parity item.
3. **Host↔device copies.** `cuda_malloc_host`, `host_alloc` and the pinned allocator (S8) return `contents()` of shared `MTLBuffer`s registered in the address map, so H2D/D2H between a registered host buffer and a device buffer is an in-stream blit or a host `memcpy` after the stream drains. Pageable host memory goes through a pooled shared staging buffer. **This is not yet zero-copy:** tracegen output is copied H2D into separate device tensors (`jagged_tracegen/src/lib.rs:941,1580`), so both copies live in the one pool. O13 lets the device tensor view the pinned buffer directly (Metal only); until then the tier table counts both copies.
4. **Single budget, from the working set.** `cuda_mem_get_info` returns `(budget − allocated_by_us − host_reserve, budget)`, where `budget = SP1_METAL_MAX_WORKING_SET_BYTES` or `recommendedMaxWorkingSetSize`. The Metal tier table and `SP1_GPU_ELEMENT_THRESHOLD` derive from it.
5. **Sequencing.** Core-phase pools are released before compress, compress before wrap, wrap before Groth16. CPU wrap needs about 18 GiB heap plus 7 GiB shared memory (4090 data, `main.rs:1900-1930`), which does not fit a 24 GB Mac: V5 (Metal wrap) is required for the 24 GB tier. gnark solve and prove (about 14 GiB peak for the stripped circuit) or the W5 Metal Groth16 (pk 5.86 GB + R1CS 2.44 GB) run only after the STARK pools are released.
6. **Caching allocator (performance requirement too).** A fresh 1 GiB buffer costs 58 ms on first touch (E17), so reuse is mandatory. It is stream-ordered and size-pooled, with deferred returns (the SYCL runtime pattern plus risc0 F0). When an allocation fails it drains the pool and retries once, then errors (no silent OOM). It releases everything at `Destroy` and on job end. `sp1-gpu-cudart` already keeps a per-stream block cache (`cuda/src/stream.rs:471-545`): H1a must not double-cache. Single buffers are capped at `maxBufferLength` (21.06 GiB here).
7. **Measurement (binding metric).** **GPU-resident bytes** (`currentAllocatedSize` plus the per-phase peak of allocator-held bytes) are the binding metric, next to `phys_footprint` of the whole server process group (`macos_group_footprint`), never RSS. memguard stops at 24 GiB and kills at 28 GiB of GPU-resident memory on this Mac. CPU-path memory (P1-MEM-CPU in the draft) does not predict this and is no longer a gate.

---

## 3. Architecture of the Metal backend

### 3.0 Cross-cutting decisions
| Topic | Decision |
|---|---|
| Backend selection | `SP1_GPU_BACKEND=metal` (auto-selected on `target_os="macos"`, `aarch64`). The cfg is `metal_backend`, alongside `hip_backend` and `sycl_backend`. `compile_error!` if `metal_backend` is enabled on a non-macOS target. **Every fork change is gated to macOS+metal** (the risc0 "Gate to Metal" rule); C1 proves Linux/Windows still build. |
| Backend policy | Every `BACKEND`/cfg comparison (61 sites) gets an explicit Metal arm, owned by H3 (E15). No Metal behaviour may come from falling into a `!= "cuda"` arm by accident. |
| Host language | **Rust over metal-rs 0.29**, the same as risc0, plus **hand-written `objc` `msg_send!` bindings for `MTLResidencySet`** (owner-approved X3; `objc` is already a metal-rs dependency, so no new crate). No ObjC++ and no C++ runtime. The Metal runtime lives in `sys/src/metal/` and exports the same symbols as `#[no_mangle] extern "C"`, so callers and every crate above `sys` are unchanged. |
| Kernel source | Hand-written MSL in `sys/metal/{include,kernels}`, ported from SP1's **portable HIP/SYCL C++ paths**, not the PTX paths. No generated code, except the getter table and possibly zerocheck specialisation (I3d). |
| Device pointer | A **device pointer is the buffer's `gpuAddress()`** (u64, valid inside device structs and pointer tables). Pointer arithmetic is preserved. An interval map (`BTreeMap<gpu_addr, (MTLBuffer, len, cpu_ptr)>`) resolves any `[addr, addr+len)` to `(buffer, offset)` for copies and host access. |
| Residency (mandatory) | Every buffer the allocator hands out joins a **queue-level `MTLResidencySet`** (macOS 15+, fine for the macOS 26 minimum), committed only at flush time and only if it changed (E2). Fallback: untracked `MTLHeap` + `useHeap`. There is **no explicit-bind fallback**: SP1 keeps pointers in device memory (`JaggedMle`, `ChunkStatic`, `ChipLayout` tables), which binds cannot cover. Missing residency fails silently, so `SP1_METAL_DEBUG` checks that every pointer stored in a struct resolves to a resident buffer. |
| Determinism and grinding | Determinism is "up to the grinding witness" (E1). A **deterministic-grind test mode** (owner-approved X2), `SP1_METAL_DETERMINISTIC_GRIND=1`, compiled only into test builds: on Metal the grind returns the smallest witness through a fixed-tree minimum; on the CPU it uses `find_first` (or replays the Metal witness). It touches shared challenger code in the fork, test builds only. Used by T2′, G-DET and I6/V4/V5/B4. |
| Groth16 / R1CS | Until W5 the Groth16/R1CS hooks return `None` on Metal and the server uses the CPU gnark helper (S11). W5 implements them in MSL, reusing the risc0 Metal MSM/NTT/computeH, and flips the Metal default to GPU Groth16 once B4/B5 pass. S9: never enable `groth16-cuda` or ICICLE. |
| HAL reuse from risc0 | **Copy and adapt, not share** (owner decision D3). The risc0 HAL is tied to risc0-zkp's `Hal` traits, while SP1 needs a C-ABI shim. Extracting a shared `zkminer-metal-rt` crate (pool, batching, archive loader, budget) is a later item (W8). |
| Field headers | One MSL header set owned by F1/F2/B0. Never copy risc0 `fpext.h` math: KoalaBear has x^4 = 3 where BabyBear has x^4 = −11. Bit-exactness is checked against p3. BN254 headers for Groth16 may be copied from risc0 (gnark layout) and are conformance-tested again. |
| Deployment target | All MSL is compiled with the kit's minimum macOS (`-mmacosx-version-min=26.0`, from `ZKMINER_MACOS_MIN`, never `MACOSX_DEPLOYMENT_TARGET`, which the kit refuses: `Makefile.mac:134`). The minimum is part of the metallib cache key; IR gates and archives use the same flags (E14). |
| Setup checks | `core_setup_checks()` is 2 for CUDA GPU components (`prover_components/src/components.rs`). **Metal uses 1** (X5), documented in PARITY.md; a reviewer may object, and PAR12 makes CUDA's 2 selectable and tested. |
| Parity ledger | `docs/metal-port/PARITY.md` lists every CUDA server-path feature, option, env var and getter with its Metal status (ported / deviation + parity item / approved exception). It is updated by every item that adds a deviation and closed by PAR13. |

### 3.1 Runtime ABI (49 functions plus 7 entry points)
| Group | CUDA fns | Metal implementation |
|---|---|---|
| Device memory | `cuda_malloc`, `cuda_free`, `cuda_malloc_async`, `cuda_free_async`, `cuda_mem_get_info`, `cuda_release_cached_memory`, `cuda_free_live_blocks`, mem-pool trio | Stream-ordered caching allocator over `newBufferWithLength(StorageModeShared)`; buckets by size class; every buffer joins the residency set (H1e) and leaves it on real release; async free returns the buffer to the pool when the stream's shared-event value passes. Mem-pool fns are config no-ops plus a release threshold. |
| Host memory | `cuda_malloc_host`, `_huge`, `cuda_free_host(_huge)`, `cuda_host_register`/`unregister` | Shared `MTLBuffer` and its `contents()`, registered in the host map and the residency set. `host_register` wraps page-aligned memory with `newBufferWithBytesNoCopy` (falls back to an unregistered no-op when misaligned). |
| Copies / memset | `cuda_mem_set(_async)`, `cuda_mem_copy_{h2d,d2h,d2d,h2h}(_async)` | Blit encoder in the stream's current command buffer (`fillBuffer`, `copyFromBuffer`). Sync variants flush and wait. Pageable host memory goes through the staging pool. D2H to pageable memory flushes, waits, then does a CPU `memcpy`. |
| Streams | `cuda_stream_create`/`destroy`/`synchronize`/`query`/`wait_event` | Each task owns a main stream and an auxiliary H2D stream joined by events (`task.rs:272-287`), so **cross-queue event waits are required from day one** (E17). Start with one `MTLCommandQueue` per stream, each with a current command buffer plus a serial compute encoder; H1b measures one shared queue against one per stream (not covered by the probes). `synchronize` = flush + wait; `query` = completed value ≥ last submitted. |
| Events | `cuda_event_create(_timing)`, `destroy`, `record`, `synchronize`, `query`, `elapsed_time` | `MTLSharedEvent` plus a monotonically increasing value. `record` = end the encoder and `encodeSignalEvent`. `stream_wait_event` = `encodeWaitForEvent` on the waiter's queue. Timing events use CB `GPUStartTime`/`GPUEndTime` (profiling only). |
| Host callbacks | `cuda_launch_host_function` | Flush, signal, then an `MTLSharedEventListener` `notifyListener` block runs the fn (measured 147 µs mean round trip). This is the stream-callback future machinery `sp1-gpu-cudart` relies on. |
| Launch | `cuda_launch_kernel(ptr, grid, block, args, shmem, stream)` | `ptr` is a `KernelPtr` from a getter, which maps to a pipeline id. Args are packed per the layout descriptor (3.3). **On every launch** the host checks: threadgroup memory (static plus dynamic) ≤ 32,768 bytes; `block ≤ pso.maxTotalThreadsPerThreadgroup`; and `block` is a multiple of `threadExecutionWidth` where the kernel assumes 32-wide simdgroups (E13; Rust hard-codes block sizes such as 256/512 in `challenger/src/grinding_challenger.rs`). Failures name the kernel. Then `setThreadgroupMemoryLength(shmem)` and `dispatchThreadgroups(grid, block)`. |
| Device info | `cuda_device_synchronize`, `cuda_get_device_name`, `cuda_sm_count`, `sp1_video_memory_budget`, `sp1_hip_wave64`, `sp1_hip_arena_*` | Drain all queues. Name from `MTLDevice.name`. GPU core count from IOKit `gpu-core-count`. Budget per 2.2. `wave64` returns false and the arena fns return 0. |
| Profiling | `nvtx_range_start`/`end`, `sp1_profile_flush` | `os_signpost` ranges or no-op. With `SP1_GPU_KERNEL_PROFILE=1`, per-dispatch GPU timestamps by pipeline name. With `SP1_METAL_PROFILE=1`, counters of host waits, small readbacks and host callbacks per stage (E11; replaces the draft's W0 count). |
| **Non-getter entry points (E5)** | `sppark_init`/`dft_init_default_stream`, `dft_init_twiddles`, `batch_coset_dft` (`sys/src/dft.rs:20-34`) | Implemented by X3 over the Metal NTT; H1d provides the symbols. |
| | `zerocheck_coop_smem_cap`, `jagged_fold_metadata_block_dim`, `jagged_fold_metadata_section_size`, `logup_gkr_device_rounds` (`sys/src/kernels.rs:68,142,143,213`) | Policy values owned by H3: coop cap 32 KB (cooperative kernel auto-disabled until PAR4), fold-metadata geometry matching the Metal I4b kernels, device rounds 0 (host rounds) until I2c passes. |

### 3.2 Getter / pipeline table
- Rust declares **272 getters** (`extern "C" fn X() -> KernelPtr`), of which **175 are live** (`critic/getters_live.txt`). Metal implements them in Rust: each getter returns a stable small integer id (cast to `KernelPtr`) indexing a static `KERNELS: [KernelDesc; N]`.
- `KernelDesc { name: &'static str /* [[host_name]] in metallib */, args: &'static [ArgKind], max_tg: u32, static_tg_bytes: u32, simd32: bool, fallback: Option<CpuFn> }`.
- The table is **generated by `tools/metal/gen_kernel_table.py`** from two inputs: the Rust getter declarations, and the MSL `[[host_name]]` instantiations plus a parameter annotation comment. It is **checked in**, with a `--check` golden test that fails on any mismatch. Live getters without an MSL kernel are listed with an explicit `Unported` marker and panic with the kernel name, never silently.
- Getter count gate: 175 live entries resolved, 97 test-only/off-path entries marked `Unported` or `CpuOnly` and listed in PARITY.md (PAR13 closes them).
- **Coverage test (H2):** every `extern "C"` declared in `sys/src/*.rs` that a non-test crate references, not just `runtime.rs`, resolves to a Metal symbol.

### 3.3 Argument packing and residency
- CUDA passes `void** args`, a pointer to each parameter value.
- Scheme (probed on M5, E2/E3):
  - All parameters are packed in declaration order into one POD `Params` struct (natural alignment, ≤ 4 KB) bound via `setBytes` at `[[buffer(0)]]`. Device pointers are stored as their `gpuAddress` in `device T*` fields.
  - Pointer tables in device memory use `struct PtrBox { device T* p; }` arrays (`device const PtrBox*`) or `device const ulong*` address tables with `reinterpret_cast<device T*>(addr)`. `device T* device*` members do not compile in any MSL version.
  - Residency is the allocator's queue-level `MTLResidencySet` (3.0). No per-encoder `useResource` is needed; adding a buffer costs about 4.4 µs and is done at allocation, and a set commit (93–141 µs) happens only at flush when membership changed. Pooled reuse keeps membership stable.
  - Fallback if residency sets misbehave on M1–M4 or macOS 26 (P1-M14): allocate from a few large untracked `MTLHeap`s and `useHeap` once per encoder.
- `ArgKind ∈ {DevPtr, U32, U64, I32, F32, Pod(size, align)}`. The packer asserts that `args.len()` matches and that every `DevPtr` resolves in the interval map. With `SP1_METAL_DEBUG=1` it fails fast on unresolved, out-of-range or non-resident pointers, including pointers found in `Pod` structs marked as holding pointers.

### 3.4 Buffer address mapping
- Interval map keyed by `gpuAddress`, plus a reverse map for CPU pointers of shared buffers (`contents()` → gpu addr).
- Lookup cost is one `range(..=addr).next_back()`, under a `parking_lot::RwLock`. The map is only touched on alloc/free/copy, never per element.
- `slop` `Buffer`/`Tensor` never dereferences a device pointer on the host (to be verified by an audit in H1a). Any site that does is converted to an explicit D2H.

### 3.5 Command batching and sync
- Per stream: one open command buffer plus a **serial** compute encoder. The serial encoder orders `gpuAddress`-only write→read correctly (E12). `memoryBarrier(scope: .buffers)` between dependent dispatches is kept as free insurance (cost not measurable). **Never use a concurrent encoder without explicit barriers** (the probe control gave 17.2 M bad reads).
- Flush (commit) on: 2,048 dispatches; any sync, D2H, event record or synchronize, stream query, host callback, or `free` of a buffer the CB references (deferred); and the end of `ProveWithMode`. The residency set is committed at flush if changed.
- Cost model (measured here): about 0.17 µs encode + 0.7 µs GPU per tiny dispatch, versus **106–154 µs per host round trip whatever the wait mechanism** (E11). **Host waits are the unit of cost**; reducing their number (GPU device rounds, GPU challenger use, batched readbacks: I2c, O2) pays, choosing another wait mechanism does not.
- Device asserts become a per-launch fault word in a shared buffer, checked at each flush in debug mode and at stage boundaries in release mode. A non-zero fault makes the request fail with the kernel name.

### 3.6 PSO caching and offline archives
- Per-process `HashMap<pipeline_id, MTLComputePipelineState>`, created lazily and with `SP1_METAL_PREWARM=1` at server start in a background thread.
- An offline `MTLBinaryArchive` per GPU family and **per OS**, built by the risc0 `metal_aot` tool adapted for SP1 (O8). Archives for macOS 26 need a macOS 26 machine (owner). The archive lives beside the binary and is loaded with fail-on-miss.
- The archive's SHA-256 is checksummed **before** it is handed to Metal: a corrupt archive is an uncatchable abort. On a mismatch, ignore the archive and compile from source.
- risc0 reference: 92–102 s cold down to 2.3 s with archives.

### 3.7 Budget and env knobs
- `SP1_METAL_MAX_WORKING_SET_BYTES` (simulate 10.7/16–18/28 GiB budgets for 16/24/36 GB Macs). `gpu-run` currently exports only `RISC0_METAL_MAX_WORKING_SET_BYTES` (`gpu-run:100`); T4 makes SP1 honour it as an alias or extends gpu-run.
- `SP1_METAL_DEBUG` (fault flag sync per flush, pointer and residency checks)
- `SP1_METAL_PROFILE` (host-wait, readback and callback counters)
- `SP1_METAL_PREWARM`
- `SP1_METAL_ARCHIVE_DIR`
- `SP1_METAL_DISPATCHES_PER_CB`
- `SP1_METAL_GPU_TRACEGEN` (comma list of chips allowed to use GPU tracegen on Metal; empty by default until PAR1/PAR2; G0)
- `SP1_METAL_LOOKBACK=multipass` (kill switch: forces the multi-pass fallback for ticketed look-back scans)
- `SP1_METAL_DETERMINISTIC_GRIND` (test builds only)
- `SP1_METAL_CPU_STAGES` (kill switch per stage, for development only; in-shard CPU fallback is not a product path)
- `SP1_GPU_KERNEL_PROFILE`, and the existing `SP1_GPU_TRACEGEN`, `SP1_GPU_ELEMENT_THRESHOLD`, `TRACE_CHUNK_SLOTS` with their CUDA meaning

---

## 4. Translation conventions (binding for every kernel item)

1. **Language: MSL 3.2 only** (`-std=metal3.2`; `-O2` default; `-mmacosx-version-min=26.0`). The metal4.0 question is closed: it does not allow unqualified or pointer-to-pointer struct members either (E3).
2. **Address spaces.** Every pointer and reference carries `device`/`constant`/`threadgroup`/`thread`. `__constant__` tables become program-scope `constant` arrays. Constants set at runtime (`cudaMemcpyToSymbol`) become a `constant Params` field or a device buffer. **Pointer-to-pointer arguments become `PtrBox` arrays or u64 address tables** in device memory (3.3), never `device T* device*`.
3. **Fields.**
   - KoalaBear is 32-bit Montgomery with `mulhi(uint,uint)`. 64-bit multiply only where measured faster for that kernel: risc0 saw about 4.7× slower in a microbenchmark but a faster int64 Poseidon2 in one case.
   - Ext4 uses x^4 = 3. Septic extension for the Global chip.
   - BN254 Fr/Fq use 8×32-bit limbs (port `bn254_t.cuh`'s portable path; W5 may reuse risc0's gnark-layout headers).
   - **All field ops `inline __attribute__((always_inline))`**, constructors initialise in place, and headers use internal linkage per TU.
4. **R17/R18 defences from day 1:**
   - No out-of-line by-value aggregate ops.
   - No non-unrolled loop calling a noinline fn that stores the last element of a private array.
   - No two 32-byte loads into a private matrix in an outlined helper.
   - One shared helper per `.air`, or internal linkage (R17b: the linker binds a shared helper to the first `.air`).
   - Every metallib passes `emit_ir.sh` plus `ir_scan.py --fail-tiers ASP` at -O2/-O0/-Oz and with compiler-inlining variants, plus `--scan-loops` and `--scan-metallib`, with the same deployment-target flags as the build.
5. **Threadgroup memory ≤ 32 KB.**
   - Host-checked every launch, because oversize silently corrupts.
   - Kernels sized for 48–96 KB (the cooperative zerocheck, some sumcheck tiles) are re-tiled to ≤ 32 KB or split into passes; the cooperative zerocheck is deferred to PAR4 (auto-disabled by the 32 KB cap). Dynamic shared memory becomes a `threadgroup uchar* smem [[threadgroup(0)]]` reinterpreted per kernel.
6. **No `__int128` on the GPU**, because it crashes the AGX compiler service at PSO creation. SP1 uses it only in host `int128.hpp`. An IR gate greps for `i128` in every `.air`.
7. **Lambdas.**
   - Allowed under 3.2. The interpreter shape (runtime-indexed registers, switch, lambda in loop) was probed correct at -O2/-O0 (E17), but lambda-in-loop shapes are still R17 suspects: they need the IR gates and the amplified stress gate.
   - The zerocheck interpreter's 7 lambdas may stay lambdas or become always_inline functors, whichever passes the gates.
8. **cg / warp.**
   - 32-wide `cg::reduce` becomes `simd_sum`/`simd_shuffle_down`.
   - `__shfl_sync` becomes `simd_shuffle*` with out-of-range lane audit.
   - `__syncthreads` becomes `threadgroup_barrier(mem_flags::mem_threadgroup)` (plus `mem_device` where the CUDA code relies on global visibility).
   - Warp-size assumptions are `static_assert`ed as 32 and flagged `simd32` in the kernel table for the launch check.
9. **Inter-threadgroup waits (E7).** Apple guarantees no forward progress across threadgroups in general, so:
   - **Ticketed look-back is allowed**: a threadgroup takes a dynamic ticket from an atomic counter and only waits on lower tickets, which have already started (`scan.cuh:99`, `fold_metadata.cu:104`). Every such kernel has a multi-pass fallback (tile reduce → scan of tile sums, recursive above 1,024 tiles → downsweep) behind `SP1_METAL_LOOKBACK=multipass`, and `check_this_mac.sh` must pass on M1–M4 (P1-M14) before ticketed look-back is the default there.
   - **Spinning on a static `threadgroup_position_in_grid` is forbidden** (probe control: deadlock or wrong results 20/20).
   - **Last-threadgroup counters** with `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` are allowed (2,000/2,000 correct). `logup_gkr/round.cu:357-359` starts on host rounds (`device_rounds = 0`, the SYCL path) and is ported with device-scope fences in I2c.
10. **Launch bounds and templates.** `__launch_bounds__(N)` becomes `[[max_total_threads_per_threadgroup(N)]]` **before** `kernel void`. Templates use explicit instantiation with `[[host_name("<getter base name>")]]` matching the table generator. The host launch check (3.1) enforces the PSO's actual limit, which can be below `N` for register-heavy kernels and on older GPUs.
11. **printf / assert.** `printf` is removed (69 sites). `assert` becomes the fault word: OR once per thread at kernel end, and untrusted indices are clamped.
12. **No 64-bit atomics.** Any 64-bit counter becomes a 32-bit pair or a multi-pass. None are on the server path today (**verified**).
13. **Determinism.** No `atomic_fetch_add` on field values or ordering-dependent float-like accumulations: reductions use fixed trees. Atomics are allowed only for counters whose values do not reach the transcript, or with order-independent results. The PoW grind is the one sanctioned race (first witness wins, as on CUDA); in deterministic-grind mode it is a fixed-tree minimum.

---

## 5. Process rules (learned from risc0; binding)

- **Item flow and branches.**
  - One agent per item and one worktree per item: `deps/sp1-wt-<ID>` on branch `sp1metal/<ID>` (`zkminer/metal` blocks `zkminer/metal/*`); zk-miner items at `zk-miner-wt-<ID>` on `item/<ID>`.
  - File ownership is disjoint per wave. Shared files (`sys/build.rs`, `sys/src/metal/mod.rs`, the kernel table, `Cargo.toml`s, `PARITY.md`) are edited only by their foundation owner or the single item that lists them; other items append PARITY.md rows through their notes, merged at the wave gate.
  - Each item runs implement → parallel reviewers (spec/correctness, independent test runner, perf for runtime items) → fix, with at most 3 rounds.
  - Item notes go in `sp1-gpu/docs/metal-port/notes/<ID>.md`.
- **Git.** Merge with `--no-ff` and run the gate commands at merge. Commit as Max Sanchez <max@hemi.xyz>. **Never push before owner review.**
- **Gate to Metal and fork CI.** Every fork change is cfg-gated to macOS+metal. At every wave gate, and before zk-miner bumps the pin, **the fork's Linux (CUDA/HIP/SYCL) and Windows builds must compile in zk-miner's existing Docker build** (C1; owner decision X7). A failure blocks the gate.
- **GPU and memory admission.**
  - Every GPU or heavy test runs under `~/zkminer/bin/gpu-run` with the SP1 classes defined by T4 (kernel unit tests `--light`, up to 3 at once; an SP1 shard test is "heavy exclusive"; full E2E and Groth16 runs are "huge exclusive"). `memguard` must be running (`memguard-start`); its 24 GiB stop / 28 GiB kill lines apply to GPU-resident memory.
  - At most 4 concurrent agent chains. **SP1-specific:** at most one heavy SP1 process at a time on 36 GB, because one CPU-path proof uses 25–32 GB and one unsized server run can reach 28 GiB GPU-resident (E8). risc0 had two reboots from parallel tests wiring 34.5 GiB.
- **Scratch.** Persistent scratch is `~/zkminer/scratch/sp1/<wave>/`, never `/private/tmp`, which a reboot wipes. Fixtures (shard traces, ELFs, proofs) go in `~/zkminer/fixtures/sp1/` with a restore script.
- **Disk (213 GB free on 2026-11-22).** One `CARGO_TARGET_DIR` per worktree, kept inside that worktree's own target directory (no shared targets across chains). Delete `target/` of merged, idle worktrees at each wave gate. Check `df -h /System/Volumes/Data` at every wave gate; stop agents below 15 GB free and aim for at least 40 GB free. With the current headroom, 4 server-building chains (5–49 GiB each) fit; the draft's 2-chain cap (X6) is lifted. Do not download the Groth16 circuit (7.8 GB) more than once: share `~/.sp1/circuits`.
- **Foreground runs only.** Agents never background long tests and end their turn (`timeout 600000`, split suites). Tests touching process-wide state take a test lock.
- **Nondeterminism is P0.** Any run-to-run difference other than the grinding witness blocks the item, and in deterministic-grind mode no difference at all is allowed. It is never left opt-in. GPU paths ship as default only once determinism gates pass.
- **Parity discipline.** Any Metal-only default or unported feature is a PARITY.md row with a parity item and an acceptance test, never an undocumented gap.
- **Rebase early.** Rebase `zkminer/metal` onto the hemilabs/sp1 pin at every wave gate. risc0 drifted 88 commits and hit 15 conflicts. The zk-miner side tracks `metal-3.1-v2`.
- **Safety rules are imperatives, not questions.** risc0's baseline agent skipped benchmarks because a rule read like a question.
- **Workflow resumes** use a label cache embedded in the script. `resumeFromRunId` does not survive parallel chains.
- **Measurements.** Quiet machine, interleaved A/B (A-vs-A within ±1% first), GPU-resident bytes and `phys_footprint`, never fake or simulated results. VM paravirtual GPUs are useless for GPU checks.
- **Docs.** `BASELINES-SP1.md` per wave, `TRANSLATION.md` (F3), `PARITY.md` (3.0), user/kit docs (ZS6). After each wave gate append a dated **errata section** to this PLAN, as risc0 did; the plan body is edited only for owner decisions.
- **Re-check list after any macOS or toolchain update:** IR gates, R17/R18 reproducers, stress gates, residency and look-back probes (`critic/probes/run.sh`), archive rebuild.

---

## 6. Item list, waves and dependencies

ID prefixes:
- P = W0 probes and measurements
- H = HAL/runtime
- F = fields/headers
- T = tooling/harness
- C = fork CI
- K = small kernels
- X = crypto primitives
- I = IOP stages
- G = tracegen gate (G0)
- V = server end to end; SEC = security review
- Z = zk-miner (ZS*), KS = product kill switch
- B = Metal Groth16 (mainline, W5)
- O = optimisation
- PAR = CUDA parity

S1–S12 and Z2–Z22 are the integration report's IDs, kept verbatim inside items.

### Wave 0: measurements (no port code; 7 items, about 0.5 day)
The critic's probes (CRITIQUE section 5) already answered the draft's P1-PTR, P1-ORD, P1-LB and the cost half of P1-RB on M5; their verdicts are written into sections 3.3, 3.5 and 4.9 (R3). The readback/callback **count** per shard moves to H1c's `SP1_METAL_PROFILE` counter (or a CUDA box, D6).

| ID | Item | Output / acceptance | Dep |
|---|---|---|---|
| **P1-ZKOP** | One bounded `zkop-mix` compressed CPU run (replaces the draft's P1-MEM-CPU sweep, which does not predict GPU-resident Metal memory, E8): `SP1_GPU_ELEMENT_THRESHOLD=134217728 TRACE_CHUNK_SLOTS=2`, one worker, `phys_footprint` of the process group at 10 Hz under memguard, killed at 30 GiB. | CPU reference time and peak for `zkop-mix` compressed in `BASELINES-SP1.md` §0; the compress share of `stark_secs`. | — |
| **P1-PROF** | CPU phase profile (tracing spans) of a 134M-tier core shard and a compress on the Mac. | Per-phase seconds, used to rank W2 risk and W6. | — |
| **P1-EXEC** | Portable executor plus CPU tracegen throughput on `zkop-mix` with 1–18 threads, including concurrency with a busy GPU stand-in (CPU load). Since every RISC-V chip except Global starts on CPU tracegen, this bounds the c/s ceiling until PAR3. | Cycles/s for executor, tracegen per shard; a verdict on whether CPU tracegen can feed 2.7 M c/s. | — |
| **P1-BUILD** | Compile spike: `cargo check` of `sp1-gpu-server` and dependencies on aarch64-apple-darwin with a stub `metal_backend` (no kernels; `sys/build.rs` skips nvcc). List every blocker (memfd, host_alloc, x86 checks, `/proc`, Linux allocator). (`stark_secs` is already verified, E9.) | Blocker list mapped to S1–S12 / H items. | — |
| **P1-ELF** | Guest ELFs **prebuilt or from CI** (owner decision D4): fetch the zk-miner SP1 guests (`zkop-mix` and the benchmark set) as a CI artifact or vendored prebuilt files, usable via `ZKMINER_SP1_GUESTS_DIR`; resolve the SDK 6.8.1 vs CI `sp1up` 6.0.1 mismatch. No Succinct toolchain on the Mac. | ELFs in `~/zkminer/fixtures/sp1/elf` with sha256 and provenance; input to ZS5. | — |
| **P1-M14** | Owner-run probe pack: `critic/probes/run.sh` (residency set, struct pointers, ticketed look-back, last-threadgroup counter, interpreter shape, ordering) on the owner's M1–M4 machines and on macOS 26. Non-blocking for W1; blocking for ticketed look-back defaults on those chips and for the residency-set default (else heap fallback). | Per-chip ACCEPT/REJECT table in `BASELINES-SP1.md`. | — |
| **P1-R0MIN** | Side check (X8): verify the shipped RISC Zero metallibs in the zk-miner kit are built for the macOS 26 minimum (`ZKMINER_MACOS_MIN` path), since a default build records macOS 27.2 (AIR v29). Read the AIR/target triple from the kit's metallibs. | Verdict plus, if wrong, a zk-miner issue for the risc0 build. | — |

Gate W0→W1: P1-BUILD's blocker list is filed; ELFs are in fixtures; P1-ZKOP has run within its bound.

### Wave 1: foundation (HAL, residency, policy, sizing, fields, Poseidon2, NTT, Merkle, harnesses, fork CI; 23 items, 3–4 days)
| ID | Item | Files (owner) | Dep |
|---|---|---|---|
| **H0** | Build plumbing: `SP1_GPU_BACKEND=metal` and cfg `metal_backend` in `sys/build.rs`; `find_metal_toolchain()` (env.sh offline toolchain); compile `sys/metal/kernels/*.metal` → `.air` → `sp1_gpu.metallib` with `-std=metal3.2 -mmacosx-version-min=26.0` (rayon, cache keyed by sources plus recursive include hashing plus flags **plus the minimum macOS**), embed via `include_bytes!`; skip nvcc/CMake; `compile_error!` guards; groth16/R1CS hooks return `None`. | `sys/build.rs`, `sys/Cargo.toml`, `sys/src/lib.rs` (cfg lines) | P1-BUILD |
| **H1a** | Allocator plus address map: caching shared-buffer allocator (no double cache with `sp1-gpu-cudart`'s per-stream block cache), interval map, host map, `host_register`, budget (2.2), drain-and-retry, `cuda_mem_get_info`, release-cached, `maxBufferLength` cap, first-touch-aware pooling; GPU-resident byte counters per phase; audit `slop` for host derefs of device pointers. | `sys/src/metal/{alloc,addr,budget}.rs` | H0 |
| **H1b** | Streams, events, host callbacks: queues, shared events, listener callbacks, **cross-queue `stream_wait_event` from day one** (main + aux H2D stream per task), query, elapsed time; measure one shared queue vs one per stream and record the choice; `sp1-gpu-cudart` futures pass unchanged. | `sys/src/metal/{stream,event}.rs` | H0 |
| **H1c** | Launch plus batching: `cuda_launch_kernel`, Params packer (3.3), serial encoder, barrier policy (always, free), flush rules, per-launch checks (32 KB, `maxTotalThreadsPerThreadgroup`, simd-width multiple), fault word, blits for memset/copies, device sync, `SP1_METAL_PROFILE` host-wait/readback/callback counters. | `sys/src/metal/{launch,copy}.rs` | H1a H1b H1e |
| **H1d** | PSO cache, prewarm thread, binary-archive loader (fail-on-miss, pre-checksum), device info and nvtx shims; the remaining runtime fns (49/49) and the symbols of the 7 non-getter entry points (values from H3, NTT bodies from X3). | `sys/src/metal/{pso,info}.rs` | H0 |
| **H1e** | Residency layer (E2, X3): hand-written `objc` `msg_send!` bindings for `MTLResidencySet` (create, add/remove allocation, commit, attach to queue); allocator integration (join on allocate, leave on real release, commit at flush only when changed); heap + `useHeap` fallback behind a switch; debug check that every pointer stored in a struct resolves to a resident buffer. Test: the critic's struct-pointer probe passes with no `useResource`, and the debug check catches a deliberately non-resident buffer. | `sys/src/metal/residency.rs` | H1a |
| **H2** | Getter table generator plus checked-in table plus `--check` test; `Unported` markers; coverage test over **every `extern "C"` in `sys/src/*.rs` referenced by a non-test crate** (272/175 getters plus 49 runtime fns plus 7 entry points). | `tools/metal/gen_kernel_table.py`, `sys/src/metal/kernels.rs` | H0 |
| **H3** | **Metal policy audit (E15/E6/E7):** every `BACKEND`/cfg comparison (61 sites in 21 files) gets an explicit Metal arm with a comment citing this plan. Includes: a Metal zerocheck policy (uniform kernels off, cooperative off via the 32 KB `zerocheck_coop_smem_cap`, CUDA's thresholds unless measured otherwise; host assert max_reg ≤ 128); `logup_gkr_device_rounds() = 0`; `merkle_tree/src/single_layer.rs:315` and `logup_gkr/src/sumcheck.rs:82` arms; fold-metadata geometry. Each deviation from CUDA gets a PARITY.md row. | backend branches in the 21 files (not `builder.rs`, owned by V1′) | H0 |
| **V1′** | **Metal sizing and pinned allocator before any E2E (E8, R1):** S12 `local_gpu_opts` sizing from the Metal working set with an explicit Metal tier table that never takes the >30 GB branch; S8 `host_alloc` pinned allocator → shared `MTLBuffer` allocator; the X4 starting defaults (1–2 trace buffers, lazy shrink/wrap provers, `drop_ldes`/`recompute_gkr` on, `groth16_gpu = false`, single stream, `core_setup_checks = 1`); a clean refusal instead of the `builder.rs:115` panic for budgets below the 24 GB tier. Test: Setup on this Mac pre-allocates ≤ 4 GiB of trace buffers (vs 10.3 GiB); a 10.7 GiB simulated budget refuses with a clear error. | `prover_components/src/builder.rs`, `components.rs`, `host_alloc` | H1a |
| **F1** | MSL KoalaBear plus ext4 headers (always_inline, in-place ctors, address-space ctors and by-value operators, `constant` copy rule); conformance kernels vs `p3-koala-bear` (add/sub/mul/inv/exp, ext mul/inv/frobenius) on 10⁶ random plus edge values. | `sys/metal/include/fields/{kb31,kb31_ext}.h` | H0 |
| **F2** | Septic extension plus septic-curve point ops (Global chip) and BN254 Fr (8×32 limbs, Montgomery) headers, with conformance vs the Rust references. | `sys/metal/include/fields/{septic,bn254_fr}.h` | H0 |
| **F3** | `cuda2metal_sp1.h` compat: thread/block index helpers, barrier and simd-reduce wrappers, launch-bounds macro, fault-word assert, `static_assert(warp==32)`, `PtrBox`; translation checklist doc for agents. | `sys/metal/include/compat.h`, `docs/metal-port/TRANSLATION.md` | H0 |
| **T1** | Tooling port: `metal_audit` (32 KB / shuffle-range checks), `emit_ir.sh`, `ir_scan.py` tiers ASP plus i128 grep (same deployment-target flags as H0), `run_stress.sh` (0-diff plus positive control), `metal_aot` skeleton; `make metal-gates`. | `tools/metal/*` | H0 |
| **T2′** | **Recording-challenger harness** (replaces the draft's per-stage DualBackend, whose stage-typed inputs differ between slop types and device `JaggedMle`): log every observe/sample of the CPU and Metal provers on the same shard and report the first divergence with stage and round; fixture capture of a 2^20-ish shard (fibonacci) and a `zkop-mix` shard; repeat mode N for determinism; **deterministic-grind mode** (X2) on both provers. | `shard_prover/tests/metal_transcript.rs`, challenger test hooks, `fixtures/` | H1c X5 |
| **T3** | **Reuse the existing GPU-crate tests** (about 120 across air, basefold, challenger, commit, cuda, jagged_*, logup_gkr, merkle_tree, shard_prover, tracegen, zerocheck; several already compare CPU against GPU, e.g. `test_zerocheck_uniform_kernel_bit_identical`): make them build and run on Metal under `gpu-run --light`, with a per-test status list; each kernel item turns its tests green. This is the primary conformance suite; T2′ covers the gaps. | test cfgs in those crates, `docs/metal-port/T3-status.md` | H1c H2 |
| **T4** | SP1 tooling for `gpu-run`/memguard: honour `RISC0_METAL_MAX_WORKING_SET_BYTES` as an alias of `SP1_METAL_MAX_WORKING_SET_BYTES` (or extend `gpu-run:100`); define SP1 light/heavy/huge classes and their GPU-resident limits against memguard's 24/28 GiB. | `~/zkminer/bin/gpu-run` (copy-on-change), `sys/src/metal/budget.rs` env alias | H1a |
| **C1** | Fork build checks for non-Mac targets in zk-miner's existing Docker build (X7): Linux CUDA (`Dockerfile.build:367-456`), HIP (`:596-638`), SYCL (`:728-756`) and Windows (`build-windows.yml:778-909`) build the fork branch; a script runs them at each wave gate. | zk-miner build scripts (item branch), `docs/metal-port/C1.md` | H0 |
| **K1** | Basic kernels: runtime memset/arg upload (3), add/add-assign (2), transpose (2), dot/reduce/sum (4 live), MLE fold / partial Lagrange (eq) / fix-last-variable (7). Fixed-tree reductions. | `sys/metal/kernels/{basic,reduce,mle}.metal` | F1 F3 H1c |
| **X1** | Poseidon2 KB16 (width 16, x^3, 8 full + 20 partial): permutation plus merkle leaves/compress/paths/openings (16 live kernels); vs `p3-poseidon2` bit-exact; perms/s recorded. | `sys/metal/kernels/poseidon2_kb.metal` | F1 F3 |
| **X2** | Poseidon2 BN254-3 merkle (wrap) plus PoW grinding (Duplex KB, MultiField32 BN254; 2 kernels): first-wins grind as on CUDA, plus the deterministic-grind fixed-tree minimum (test builds). | `sys/metal/kernels/{poseidon2_bn254,pow}.metal` | F2 X1 |
| **X3** | NTT and the DFT entry points: `sppark_init`/`dft_init_twiddles`/`batch_coset_dft` over a Metal NTT ported from **`kb_ntt.cu` (HIP's source; 6 kernels, 16 KB tile)**, with SYCL `ntt.cpp` as the cross-check, matching the CUDA (sppark) output order including `is_bit_rev` bit for bit; twiddles built on the CPU and cross-checked; vs p3 `Radix2DitParallel` and coset LDE bit-exact at log n 8..25 and column counts 1..512; GB/s recorded. | `sys/metal/kernels/ntt.metal`, `sys/src/metal/{ntt_tables,dft}.rs` | F1 F3 H1c |
| **X4** | Merkle tree host orchestration (`merkle_tree` crate Metal path) plus query openings; commitments equal the CPU `MerkleTreeMmcs` root for the X1/X2 hashers. | `merkle_tree` backend branch | X1 X2 |
| **X5** | Challenger: GPU-side observe-and-sample for DuplexChallenger KB plus MultiField32 BN254 **as used on the live path**; transcript equality vs the CPU challenger for 10⁴ observe/sample sequences. (Off-path variants: PAR6.) | `challenger` backend branch, `sys/metal/kernels/challenger.metal` | X1 X2 |

Parallelism within the 4-chain cap: H0 → {H1a, H1b, H3, F1} → {H1e, V1′, H1d, H2, F3, F2, T1, T4, C1} → {H1c, K1, X1, X3} → {X2, X4, X5, T3} → {T2′}.

Gate W1→W2:
- All runtime fns and the 7 entry points implemented; H2 coverage test green.
- HAL tests green: 50 dispatches then read without explicit flush; pool reuse across streams; two-stream cross-queue event ordering; callback futures; budget override errors early; residency-set struct-pointer test with no `useResource`; debug check catches a non-resident buffer; launch check rejects an oversize block.
- V1′: Setup on this Mac stays under the trace-buffer cap; 16 GB budget refuses cleanly.
- H3: no `BACKEND` comparison without an explicit Metal arm (grep test).
- Every W1 kernel passes the gates in section 7; T3 status list published.
- T2′ captures fixtures and passes a CPU-vs-CPU self-check in deterministic-grind mode.
- C1 green.

### Wave 2: IOP stages and tracegen gate (12 items, 5–7 days)
| ID | Item | Kernels | Dep |
|---|---|---|---|
| **G0** | **Tracegen gate (E4):** on Metal, `supports_device_main_tracegen` / `supports_device_preprocessed_tracegen` return `false` for the Global chip and the 8 recursion chips unless `SP1_METAL_GPU_TRACEGEN` lists the chip; verify the host tracegen path for those chips produces CPU-identical traces. Prerequisite of I6 and V4. PARITY.md rows for PAR1/PAR2. | — | H3 |
| **I1** | Commit stage: jagged trace stacking/counts (5) → coset DFT (X3) → Poseidon2 merkle (X1); trace upload from CPU tracegen through the pinned shared allocator. T2′/T3: commitments bit-exact for both fixtures. | stacking 5 | X3 X4 T2′ |
| **I2a** | LogUp-GKR circuit generation (first layers, interaction evaluation); 32 KB re-tiling. | ~9 of 18 | K1 X5 T2′ |
| **I2b** | LogUp-GKR sumcheck rounds on **host rounds** (`logup_gkr_device_rounds() = 0`, the SYCL path, `round.cu:636-642`, `sumcheck.rs:1152`); readback count per round recorded via `SP1_METAL_PROFILE`. T2′: GKR transcript equal. Peak GPU-resident memory recorded (CUDA ~13 GiB). | ~9 of 18 | I2a |
| **I2c** | LogUp-GKR **device rounds** (parity with CUDA, and the first host-wait reduction, E11): port the `round.cu:357-359` last-block finalize with device-scope fences (no spin); flip `logup_gkr_device_rounds()` for Metal only after G-BX/G-DET pass on both fixtures and P1-M14 shows the fence pattern on M1–M4. Not on I6's critical path. | finalize | I2b |
| **I3a** | Zerocheck aux: pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE (14 live). | 14 | K1 T2′ |
| **I3b** | **Zerocheck DAG-bytecode interpreter** (`air/src/ir/bytecode.rs`, `sequential.cu:152,277`): port the **generic sequential and bivariate templates for register tiers 32/64/128 only** (measured max_reg ≤ 94 core, 76 compress, 17 wrap), plus `vec4` only if measured faster; the H3 Metal policy selects among them; host assert max_reg ≤ 128. Register file: private `K regs[MAX_REGS]` (probed correct with lambda in loop) or threadgroup memory if spills dominate. Includes the draft's I3c: `zerocheck_coop_smem_cap` returns 32 KB and the cooperative kernel is auto-disabled (PAR4). **R17 shape: mandatory amplified stress (10³ runs, 0 diff) at -O2/-O0/-Oz plus IR gates.** T2′/T3: zerocheck transcript equal on every chip of both fixtures; stack size per tier recorded (stack size predicts speed). | sequential + bivariate, 3 tiers × kb/ext | I3a T1 |
| **I3d** | *Experiment (decision by measurement):* AOT-specialise zerocheck per chip. Bytecode is fixed per machine and chip, so emit an MSL function per chip at build time (the risc0 eval_check precedent). With 1.67 M bytecode instructions across 122 core chips, specialise **only the chips `zkop-mix` actually hits** (by measured time share). GO if ≥ 1.5× zerocheck time and PSO cold time ≤ 30 s total with archives. | generator | I3b |
| **I4a** | Jagged sumcheck / hadamard sumcheck (6). T2′ equal. Peak memory recorded (CUDA ~9 GiB). | 6 | K1 X5 |
| **I4b** | Jagged eval: branching program plus layout/fold metadata (6) plus assist sumcheck with cached BP (4: `bpCachedPrecompute/Round/Round2/InterpolateAndObserve`); `fold_metadata.cu:104` ticketed look-back with the multi-pass fallback behind `SP1_METAL_LOOKBACK`; `jagged_fold_metadata_*` entry points; GPU challenger observe. | 10 | I4a |
| **I5** | Basefold/FRI batching and folding (4), per-round merkle, PoW grinding (X2), query openings; T2′ PCS transcript equal up to each grind, byte-equal in deterministic-grind mode. | 4 | X4 X5 I4b |
| **I6** | Metal shard prover end to end: `CudaShardProver` on Metal for core. Acceptance per E1: transcripts equal to the CPU prover up to and including each grind; the proof verifies; **in deterministic-grind mode the shard proof bytes equal the CPU prover's** for both fixtures and 20 runs are byte-identical; budget runs at the 24 GB-tier budget succeed and at 10.7 GiB refuse cleanly; validation layer run; per-phase timing, GPU-resident peak and host-wait counts in `BASELINES-SP1.md`. | — | G0 I1 I2b I3b I4b I5 |

The draft's I3c is folded into I3b (R4); the draft's I4c (generic scans) moves to PAR2, since `scan.cuh` serves only the Global-chip septic scan (E7).

Critical path: X3/X4 → I1, then I3a → I3b → I6. Zerocheck is still the highest risk, but smaller than drafted (three tiers, lambdas probed): plan 2–4 items' worth including review rounds, and run I3b first in W2.

Gate W2→W3: I6 passes. No open P0 (nondeterminism beyond the grind, gate failures, unresolved R17-shape findings, residency debug failures).

### Wave 3: `sp1-gpu-server-metal` end to end (9 items, 3–4 days)
| ID | Item | Dep |
|---|---|---|
| **V0** | macOS server build and protocol, SP1 side: S1 arm64 `start_server` (no panic; local binary only, never download Linux), S2 version equals `SP1_CRATE_VERSION`, S3 accept or ignore `CUDA_VISIBLE_DEVICES` (Metal ignores it), S5 don't advertise `fd-shared-memory` (no memfd), S6 portable executor on Mac, `--capabilities`, binary name `sp1-gpu-server-metal` (`SP1_GPU_SERVER_NAME`). Socket path and bincode unchanged. Runs with V1′ sizing (no unsized run ever). | I6 V1′ |
| **V2** | Hybrid components **for bring-up only** (R2): Metal core plus `CpuSP1ProverComponents` compress/shrink/wrap (`crates/prover/src/components.rs:148-212`); S10 gnark-ffi macOS memory calls (`/dev/shm`, `/run/lock`, `/proc/meminfo`, cgroups, `/proc/self/exe` → `sysctl`/`mach`/`proc_pidpath`); S11 CPU gnark; S9 guard. Gate: `zkop-mix` Groth16 proof verifies; on-chain-format seal accepted by the CPU verifier. **The hybrid cannot score:** CPU compress of 14,966 cycles alone is about 12.8 s vs 7.7 s for core, and `stark_secs` includes compress (E9). | V0 |
| **V3** | **P1-MEM-GPU**: peak GPU-resident bytes and `phys_footprint` of the server group on Metal per tier (core, compress, wrap, Groth16/gnark), plus backpressure defaults (workers/buffers) that keep the peak under budget − 3 GiB; refines V1′'s Metal tier table (input to ZS3/ZS12, Z12/Z13/Z15), including the 24 GB tier. | V2 |
| **V4** | **Compress on Metal (scoring critical path):** the same shard prover on the recursion machine; recursion tracegen on the host path (G0); compress proof verifies; transcripts equal up to the grind, byte-equal in deterministic-grind mode; determinism; budget run. Gates ZS4's benchmark work and any ship decision (R2). | V2 G0 |
| **V5** | Shrink plus wrap STARK on Metal (Poseidon2-BN254 merkle X2, MultiField32 challenger X5); wrap seal T2′-equal up to the grind and byte-equal in deterministic-grind mode; replaces the CPU wrap STARK (46.9 s); required for the 24 GB tier (2.2.5). | V4 |
| **V6** | Warmup and artifacts on Mac: Groth16 circuit 6.2 GB download → 7.8 GB, stripped circuit for the CPU helper (~26 s, ~14 GiB peak); CPU helper vs in-process gnark peak at 24/36 GB; release Metal pools before gnark. | V2 |
| **V7** | E2E correctness review round: correctness reviewers over the V0–V6 diffs and non-Metal behaviour (Linux/Windows unchanged: every fork change gated to macOS+metal; C1 rerun). | V5 V6 |
| **SEC1** | Security review with explicit scope: unsafe C ABI with interval-map pointer resolution (out-of-range and stale pointers); GPU out-of-bounds writes landing in shared buffers the host also reads; `/tmp/<name>-<id>.sock` permissions; unsigned binary and quarantine; fault-word handling (no fault silently ignored); residency-set lifetime (use after release). | V5 V6 |
| **V8** | Bench and baseline: worker-style `zkop-mix` `stark_secs` (median of up to three after the 200-iteration warm-up, per `types.rs`), cold and warm start, per-phase table, GPU-resident peak and `phys_footprint`, host-wait counts, at 36 GB and simulated 24 GB budgets; `BASELINES-SP1.md` "E2E" section. | V5 |

### Wave 4: zk-miner and kit integration (13 items; can start partly during W3 with a stub server)
| ID | Item (integration-report IDs) | Dep |
|---|---|---|
| **ZS1** | Discovery and name: Z9 `sp1_server_name` metal → `sp1-gpu-server-metal` (fix the test at `discovery.rs:2861`); Z12/Z13 discovery metal mapping; Z2 worker Metal device check (`main.rs:1466-1488`). | V0 |
| **ZS2** | Z5 **macOS orphan-server reaper** (no `/proc`: `proc_listpids`/`proc_pidpath`/process groups); Z8 peak footprint sampling on macOS covering the whole server group (`macos_group_footprint`), self-cap and exit 137 like risc0. Critical. | V0 |
| **ZS3** | Z10 unified-memory single budget; Z15 Metal-measured SP1 tiers; a SP1 sizing table like `metal_sizing.rs` keyed by GPU working set (from V3); admission footprint plus 3 GiB reserve; minimum 24 GB tier, **clean refusal on 16 GB** (D2). | V3 |
| **ZS4** | Z14 dispatcher and benchmark Metal paths for SP1 (`dispatcher.rs:642,1265,1732,8152,8527,8860,9625,10079`; `benchmark.rs:1718-1770,2180`); no simulated fallback on failure (the risc0 W10-BENCH lesson); QoS raise, Low Power / thermal logging. Benchmarks only with Metal compress (R2). | ZS1 ZS3 V4 |
| **ZS5** | Z16 guests from prebuilt files or CI artifacts (D4, P1-ELF) via `ZKMINER_SP1_GUESTS_DIR`, Z18 `Makefile.mac` SP1 targets plus Go (native gnark cgo static lib, CoreFoundation and Security), Z22 second SP1 pin in `zkminer-cli/Cargo.toml:41`. | P1-ELF |
| **ZS6** | Z17 packaging `packaging/macos/README.md:5` (SP1 not proven on Mac → updated; `check-macos-kit.py`), Z19 `assemble-macos.sh`, `check-macos-*`, `install.sh` (`--with-sp1-groth16`), `macos-smoke.sh`, AOT archive set, BUILDINFO SP1 revision; user/kit docs. | ZS5 O8 (archives optional for the first kit) |
| **ZS7** | Z20 `build-macos.yml`, Z21 `release.yml` (runner `vars.ZKMINER_MACOS_RUNNER \|\| 'zk-runner-mac-new'`, 14 GB disk: never download circuits in CI; GPU only as a non-blocking probe). | ZS5 ZS6 |
| **ZS8** | Z4/Z11 documentation: no confinement or sandbox on Mac (parity with risc0); unsigned-beta quarantine notes for the new binary. | — |
| **ZS9** | Worker lifecycle: start the server per job vs persistent (D12); prewarm in the background at worker start; CudaPk key cache on unified memory; `Destroy` releases pools; vkey == programId check unchanged. | ZS2 |
| **ZS11** | **Dispatcher coexistence:** extend the existing Metal idle-reclaim / `make_host_room` logic (`dispatcher.rs:494-501,654-682`, "~23 GB of them for an idle SP1 worker") to the SP1 worker plus server group, so RISC Zero and SP1 never both hold unified memory. | ZS2 ZS3 |
| **ZS12** | **Small-Mac path:** the 24 GB tier end to end and a clean refusal on 16 GB (never the `builder.rs:115` panic), validated on owner hardware (M1/M2 at 16–24 GB, an M4 Pro), with the measured `recommendedMaxWorkingSetSize` per machine fed back into the tier table. | ZS3 V5 |
| **KS1** | **Product kill switch:** a zk-miner config/env that disables SP1-on-Metal per host; **default off until the owner's ship decision** (D5). The worker already verifies before submitting (`main.rs:3168-3183`), but a bad build would still burn claims. | ZS1 |
| **ZS10** | RC check: kit build, install on a clean user, `zkminer benchmark` (real), full SP1 claim simulation, macOS 26 check (owner hardware; VM GPU is inconclusive), finals (integration, security, user-facing). | all ZS, KS1, V8 |

### Wave 5: Metal Groth16 (mainline; 7 items, 4–5 days; after the server works end to end)
**Rationale (owner decision D1, with E16's evidence).** GPU Groth16 gains 25–50% where SP1 already has it: CUDA's separate `groth16_gpu_helper` took 13.8 s vs 18.5 s for CPU gnark on an RTX 5060 Ti (`builder.rs` comment above `:500`); HIP in-process took 19.5 s vs 36.9 s. The draft's "59.7 s vs 53 s on a 4090" is one small-proof data point and does not show GPU Groth16 losing in general. On this Mac CPU gnark costs 22.7 s per proof (pk read 3.2 + R1CS read 9.3 + solve 2.0 + prove 11.3; the reads are cached in a persistent server), against 1.6 s for the risc0 Metal wrap on the same machine. sp1's `groth16.cu` follows the same RISC Zero Intel prover the risc0 Metal Groth16 was ported from, and the BN254 headers use gnark layout, so MSM G1/G2, NTT and computeH port almost directly. **Goal: solve + prove 13.3 s → under 3 s; total Groth16 under 5 s with a warm persistent server.** It does not enter `stark_secs`, but it bounds job latency and holds about 14 GiB on the CPU path.

| ID | Item | Dep |
|---|---|---|
| **B0** | BN254 Fq/Fq2 and G1/G2 point headers (gnark layout; copy from risc0 and re-test against the Rust/gnark references); Fr from F2. | F2 V8 |
| **B1** | R1CS/witness solve on Metal (`r1cs_solver.cu`; the grid sync at `:424` → multi-pass); witness equal to gnark's solve. | B0 |
| **B2** | MSM G1/G2 (reuse risc0's tuned Metal MSM: G2 −21%, wrap −12% tuning carried over); results equal to the CPU MSM. | B0 |
| **B3** | computeH: coset NTT/iNTT over Fr (reuse risc0 NTT); equal to gnark's H. | B0 |
| **B4** | gnark proof assembly and serialisation; with fixed proof randomness (test mode) the proof bytes equal CPU gnark's; with real randomness the proof verifies with gnark and the on-chain-format seal is accepted. | B1 B2 B3 |
| **B5** | Integration: implement the Groth16 hooks HIP/SYCL implement (`sys/src/lib.rs:34-75`) on Metal; helper process (CUDA's model) vs in-process chosen by measured peak memory; pk (5.86 GB) and R1CS (2.44 GB) residency on unified memory; STARK pools released first; flip the Metal default to `groth16_gpu = true` after acceptance (closes the X4 Groth16 deviation, PAR10). | B4 V6 |
| **B6** | Bench and memory: Groth16 time cold/warm, peak GPU-resident and `phys_footprint` at 36 GB and the 24 GB budget, 20× determinism in fixed-randomness mode, G-BUD; `BASELINES-SP1.md` "Groth16" section. | B5 |

### Wave 6+: optimisation (13 items; measure first, one family per item; performance is the owner's first priority after correctness)
| ID | Lead | Gate to proceed |
|---|---|---|
| **O1** | Per-kernel Metal profile (`SP1_GPU_KERNEL_PROFILE`), host-wait/readback/callback counts (`SP1_METAL_PROFILE`), CPU/GPU overlap timeline; ranked leads file `~/zkminer/scratch/sp1/leads/LEADS.md`. | — |
| **O2** | Fewer host waits (early, E11): keep sumcheck challenges on the GPU challenger, batch round readbacks, async observe; builds on I2c. Not a different wait mechanism. | count × ~120 µs ≥ 5% of shard time |
| **O3** | Zerocheck: I3d specialisation if GO, register-tier retuning, ulong4 32-byte row loads (per kernel; +40% slower in risc0 recursion), fusion with aux. | — |
| **O4** | Commit: NTT plus Poseidon2 leaf fusion, merkle top-level batching, column batching. | — |
| **O5** | LogUp-GKR memory and passes: fewer layers in memory (13 GiB peak on CUDA), fused rounds. | — |
| **O6** | Jagged plus basefold: fused fold plus hash, query parallelism. | — |
| **O7** | Pipeline overlap: executor/tracegen on CPU concurrent with the GPU IOP of the previous shard; CPU co-processing (the risc0 ruling allowed it; confirm D9). | — |
| **O8** | Cold start: offline binary archives per GPU family and OS (macOS 26 archives on owner hardware), background prewarm, checksum. | Required for the beta if cold PSO exceeds 30 s |
| **O9** | Small-Mac budgets: 24 GB tier tuning, pool caps, sequencing. | — |
| **O10** | Second queue for independent stages; look-back tuning (ticketed vs multi-pass per chip from P1-M14). | — |
| **O11** | Recursion on Metal beyond V4: fewer shards, recursion tracegen (PAR1) overlap. | — |
| **O12** | **Sustained/thermal run:** 10 back-to-back `zkop-mix` proofs; `stark_secs` drift, footprint drift, thermal state, idle footprint after `Destroy`. Repeated before RC. | — |
| **O13** | Zero-copy trace view (Metal only): the device tensor aliases the pinned trace buffer instead of an H2D copy (`jagged_tracegen/src/lib.rs:941,1580`), halving trace memory; tier table updated. | G-BX/G-DET re-pass |

### Wave 7: CUDA parity (11 new items plus ledger rows covered elsewhere; 8–12 days; owner decision X4/goal 5)
Every CUDA server-path feature initially deferred gets a parity item with an acceptance test (G-PAR, section 7): Metal behaviour matches CUDA's selection logic and outputs, compared against the CPU (bit-exact or transcript-equal up to the grind) and, once the owner lends a CUDA box (D6), against CUDA itself. Items are independent and can interleave with W6 within the chain cap.

| ID | Feature (CUDA reference) | Acceptance | Dep |
|---|---|---|---|
| **PAR1** | Recursion chip GPU tracegen, 8 chips main + preprocessed, 15 kernels (`tracegen/src/recursion/*`); removes G0's recursion gate. | Traces bit-exact vs CPU tracegen for every recursion chip on compress/shrink/wrap fixtures; V4/V5 proofs verify; G-DET. | V4 |
| **PAR2** | Global chip GPU tracegen plus septic-curve prefix scans (3 + 2 + 2) and the generic scans (the draft's I4c: ticketed look-back with multi-pass fallback; property tests vs CPU prefix sums at n = 1, 31, 32, 33, 1023..1025, 2^20+7, 2^26); removes G0's Global gate. | Global traces bit-exact vs CPU; scan property tests both modes; I6 re-passes with the gate off. | I6 F2 |
| **PAR3** | RISC-V ALU/Mul/ShiftRight/Branch GPU tracegen (5 kernels, `tracegen/src/riscv/mod.rs:31-49`), behind the same `SP1_GPU_TRACEGEN` switch and default as CUDA (off), enabled by default on Metal only if P1-EXEC/O1 show CPU tracegen is the bottleneck. | Traces bit-exact vs CPU with the switch on; switch semantics identical to CUDA. | I6 |
| **PAR4** | Zerocheck variant parity: the cooperative kernel (CUDA 96 KB shared → ≤ 32 KB re-tiled or multi-pass; real `zerocheck_coop_smem_cap`), remaining sequential tiers 256–1024, wave-uniform (5), bivariate_vec (3), vec4_uniform (3); CUDA's selection policy selectable on Metal. All 37 live entry points ported. | Forced-selection test per variant bit-identical to the CPU (the `test_zerocheck_uniform_kernel_bit_identical` pattern); CUDA policy reproduces CUDA's kernel choice per chip. | I3b |
| PAR5 | LogUp-GKR device rounds | Covered by **I2c** (W2). | — |
| **PAR6** | GPU challenger paths beyond the live path: every device observe-and-sample variant and the look-ahead round kernels CUDA has. | Transcript equality vs the CPU challenger for 10⁴ sequences per variant; enabled paths transcript-equal in I6/V4. | X5 |
| **PAR7** | Separate recursion stream (`builder.rs:49-55`): a second command queue for recursion with cross-queue events. | Proofs transcript-equal with and without; G-DET; no regression in `stark_secs`. | V4 H1b |
| **PAR8** | CUDA-default memory configuration where the budget allows (64 GB+ Macs or a simulated budget): trace buffers 4, eager shrink/wrap provers, `drop_ldes`/`recompute_gkr` off, CUDA worker/prover concurrency (4/8); the tier table reproduces CUDA's >30 GB branch only when it fits. | Runs to completion at the matching budget; outputs unchanged; tier selection unit-tested against CUDA's table. | V3 |
| **PAR9** | CUDA-only fast paths: `lde_fused`; the `nvidia-ntt` (cuPQC) option mapped to the Metal NTT; any other off-default CUDA path PAR13 finds. | Bit-exact vs the unfused/default path; option names and defaults as on CUDA. | X3 I1 |
| PAR10 | GPU Groth16 as the default helper choice | Covered by **W5** (B5 flips `groth16_gpu`). | — |
| **PAR11** | PLONK wrap on Metal (`plonk` crate, 16.6k lines; BN254 kernels; KZG MSM/NTT reuse B2/B3; gnark PLONK format). | PLONK proof verifies with the CPU gnark verifier; byte-equal to CPU gnark PLONK with fixed randomness. | W5 |
| **PAR12** | `core_setup_checks = 2` (CUDA's value) selectable on Metal; X5's 1 stays the default unless a reviewer objects. | Both values tested; documented. | V4 |
| **PAR13** | Parity audit and matrix: enumerate every CUDA server-path option, env var, cfg arm and all 272 getters; every row is ported, a PARITY.md deviation with a closed item, or an owner-approved exception (multi-GPU, JIT executor, HIP/SYCL-only variants); a parity matrix test runs every feature toggle on Metal vs CPU (and vs CUDA once D6 provides a box). | PARITY.md has no open rows; matrix test green. | PAR1–PAR12 |

### Wave 8 (later): shared crate and rebase
Extract a shared `zkminer-metal-rt` crate with risc0 (D3: copy now, share later); rebase onto a new hemilabs/sp1 pin.

---

## 7. Acceptance gates (per item; "all" means every applicable row)

| Gate | Definition |
|---|---|
| **G-BX** (bit-exact) | Kernel outputs equal the CPU/p3/slop reference on random plus edge shapes (n = 1, 31/32/33, powers of two ±1, the largest tier); first-diff reported. IOP stages through T3 and T2′. **Proof-level (I6, V4, V5, B4):** transcripts equal up to and including each grind; the proof verifies; byte equality of the full proof only in deterministic-grind mode (Groth16: fixed-randomness mode). |
| **G-DET** | 20 repeated runs give identical outputs and transcripts **up to the grinding witness**; in deterministic-grind mode the bytes are identical. Kernels in R17-shaped code (I3b, any lambda-in-loop, large private arrays) also run 1,000× via `run_stress.sh` with 0 diffs and a positive control that must fail. |
| **G-IR** | `ir_scan.py --fail-tiers ASP` clean at -O2/-O0/-Oz plus compiler-inlining variants, with the build's `-mmacosx-version-min=26.0`; `--scan-loops`, `--scan-metallib`; no `i128`; `metal_audit`: no threadgroup memory over 32 KB, shuffle lanes in range. |
| **G-VAL** | One run under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` with no errors, a zero fault word, and no unresolved or non-resident pointer reports. |
| **G-BUD** | Stage and E2E runs under `SP1_METAL_MAX_WORKING_SET_BYTES` at the 24 GB-tier budget succeed; at the 16 GB budget (about 10.7 GiB) they **refuse cleanly with a budget error, never panic**; kernel suites also at 8 GiB. No swap storms (memguard log clean). |
| **G-MEM** | Peak **GPU-resident bytes** (binding) and `phys_footprint` per phase recorded in the item note. |
| **G-PERF** | Timings recorded (not asserted) against the previous baseline. Optimisation items require interleaved A/B with a quiet machine, A-vs-A within ±1%, and must re-pass G-BX and G-DET. |
| **G-PAR** | Parity items: the feature's CUDA selection logic and defaults are reproduced (unit test on the policy), outputs match the CPU (bit-exact or transcript-equal up to the grind), PARITY.md row closed; re-run against CUDA when a CUDA box is available (D6). |
| **G-REG** | The pre-existing SP1 test suites for touched crates stay green on the CPU backend. Linux CUDA/HIP/SYCL and Windows builds of the fork compile in zk-miner's Docker build (C1). |
| **G-REV** | Reviewers (spec+correctness, independent test runner, perf for runtime items) sign off; the note says what was ported from which CUDA/HIP lines, what was verified vs assumed, and which PARITY.md rows changed. |

Kernel items (K, X, I, B, kernel PAR items) need G-BX, G-DET, G-IR, G-VAL, G-MEM, G-REV. E2E items (I6, V*, B5/B6) add G-BUD and G-PERF. PAR items add G-PAR. Every item that touches the fork adds G-REG. ZS items need their crate tests plus the risc0 worker-lifecycle tests extended to SP1.

---

## 8. Performance targets and measurement

| Metric | Value | Source |
|---|---|---|
| CPU floor (this Mac) | ~0.21–0.22 M c/s | 31.5M cycles in 148.5 s at the 134M tier; 4.5M at 220K c/s |
| M-1: correct and deterministic | > CPU floor; any positive speedup | W3 gate (requires V4: the hybrid cannot score) |
| M-2: intermediate milestone | ≥ 1.0 M c/s on `zkop-mix` (~50 s), ≈ 5× CPU | after W6 round 1; a milestone, not a ship bar |
| **M-3: risc0-parity target** | **~2.7 M c/s on `zkop-mix` (~18.5 s `stark_secs`)**, ≈ 13× CPU | Matches risc0 Metal's 2.72 M zkOP/s blended on this Mac |
| Reference: RTX 5090 | 11.5 M zkOP/s (12.94 blended); 4090 fibonacci 15.6 M c/s | `types.rs`, integration report |
| Reference: implied ratio | Parity implies SP1 Mac ≈ 4.3× slower than the 5090, while risc0 Mac is ≈ 2.5× slower than the 5090. Parity is a moderately soft target **if** the Metal IOP reaches risc0-like efficiency and the CPU executor/tracegen is not the cap. | — |

**No ship gate yet (owner, 2026-11-22).** Performance work comes first; the owner decides later, from V8/W6 measurements, whether SP1 on Metal is fast enough for the beta. KS1 keeps it off by default until then.

**Scoring analysis (information for that decision, E10/X1; not a gate).** `blended_zkops` is the geometric mean of the SP1 figure and 3.71 × the RISC Zero figure (`types.rs:177-195`). The Mac's current 2.72 M zkOP/s is RISC Zero only (0.733 M raw × 3.71). Adding SP1 at 1.0 M gives sqrt(1.0 × 2.72) = 1.65 M zkOP/s, a 39% drop; SP1 stops lowering the Mac's score only at about 2.7 M c/s (M-3). Options for the owner when deciding: ship at M-3, ship earlier behind the kit flag, or change the Metal scoring rule on purpose.

How it is measured:
- **Primary.** The zk-miner worker benchmark path (**verified**, E9): `stark_secs` times `prove(...).compressed().run()` = execution + core + compress tree, key setup excluded (`zkminer-prove-sp1/src/main.rs:3355-3371`); median of up to 3 `zkop-mix` runs within 60 s after a 200-iteration warm-up (`types.rs:200-226`); `zkops_from_stark_secs` = 50,007,139 / `stark_secs` (`zkminer-prover-protocol/src/types.rs:165-174`). Compress is in the score, so V4 is on the scoring critical path.
- **Secondary, always reported:** wrap time (timed as Groth16 minus compressed, `:3387-3406`: shrink plus wrap STARK plus Groth16), cold start (PSO), first-proof-in-process, peak GPU-resident bytes and `phys_footprint`, per-phase split, host-wait count.
- **Fixed per-proof cost.** On CPU about 70 s (wrap STARK 46.9 plus gnark 22.7). After V5 about 23 s of gnark (12.5 s of it pk/R1CS load, cached in a persistent process). After W5 the target is under 5 s. This does not enter `stark_secs` but bounds real job latency.
- Conditions: quiet machine (load under 1), AC power, no other GPU work, memguard on, results in `sp1-gpu/docs/metal-port/BASELINES-SP1.md` per wave. Also record the core-count dependence (simulate or estimate 10/16/20-core GPUs; note anything tuned for 32 cores).

---

## 9. Effort and calendar estimate

| Wave | Items | Calendar at risc0 pace (≤4 chains, one heavy SP1 process at a time) |
|---|---|---|
| W0 measurements | 7 | 0.5 day |
| W1 foundation | 23 | 3–4 days (`stream.cu` is 1,607 lines, plus residency, policy audit, V1′, T3/T4/C1) |
| W2 IOP stages + G0 | 12 | 5–7 days (~18k kernel lines hand-ported; zerocheck host policy `prover.rs` is 3,550 lines; every IOP E2E runs serially under the heavy lock) |
| W3 server E2E | 9 | 3–4 days (V4/V5 on the critical path) |
| **Subtotal: correct E2E with Metal recursion** | **51** | **12–16 days** |
| W4 zk-miner/kit | 13 (overlaps W3) | 3–4 days (+1 for RC/finals) |
| **Beta-ready SP1 on Mac (correct, packaged, kill switch off by default)** | **64** | **16–21 days from W0 start** |
| W5 Metal Groth16 | 7 | 4–5 days (after V8; overlaps W4/W6) |
| W6+ optimisation | 13 (more as O1 leads appear) | 1–2 days per round, 1–3 weeks to approach M-3 (not guaranteed) |
| W7 CUDA parity | 11 (+ PAR5/PAR10 covered elsewhere) | 8–12 days (PLONK 3–4 of them); interleaves with W6 |
| **Full parity, optimised** | **~95** | **roughly 6–9 weeks from W0 start** |

Critical path to correct E2E: H0 → H1a/H1b → H1e → H1c → K1 → I3a → I3b → I6 → V0 → V2 → V4 → V5 → V8: about 12 serial items with review rounds. Adding chains does not shorten it.

Assumptions:
1. The risc0 pace: 67 items in waves 0–4 in about 3 calendar days with up to 13 parallel agents; about 9 days from plan to beta RC.
2. Here the cap is 4 chains and SP1 tests are 2–3× heavier in memory; W1/W2 are larger than drafted (E5, E8, E15, T3/T2′) while zerocheck is smaller (E6).
3. About 38k lines hand-ported for the STARK path (1.3× risc0's hand-written code), plus the Groth16 port (near-direct reuse) and PLONK; no generated kernels except the table and the optional I3d.
4. No new Apple compiler defect beyond R17/R18. Each new miscompile class historically cost about 1 day (R17 phases 1–2).
5. Weekly usage limits mid-wave are absorbed by label-cache resumes. Add 1–2 days of slack per two weeks.
6. Disk: 213 GB free now; stays above 40 GB by pruning merged worktrees.
7. No CUDA/HIP box (D6): parity is checked against the CPU and CUDA's code; a lent box later shortens O1 ranking and adds CUDA-vs-Metal checks to PAR13.

---

## 10. Risks (ordered)

| # | Risk | Mitigation |
|---|---|---|
| 1 | **Memory on unified memory.** Unchanged CUDA sizing picks the largest tier and pre-allocates ~10.3 GiB GPU-resident at Setup, then ~17.7 GiB per shard, reaching memguard's 28 GiB kill (E8); tracegen output is double-copied; CPU wrap (~25 GiB) does not fit 24 GB. | V1′ in W1 before any E2E; X4 starting defaults; GPU-resident bytes as the binding metric; V3 tier table; sequencing; V5 Metal wrap; O13 zero-copy; worker self-cap; 16 GB refusal. |
| 2 | **Silent wrong results from missing residency** (status Completed, no error; E2). | Residency set in the allocator (H1e); debug resident-pointer check in G-VAL; heap fallback; P1-M14 on M1–M4/macOS 26. |
| 3 | **Zerocheck interpreter.** Runtime-indexed private registers, lambda in loop (R17 shape), stack-size sensitive, likely dominant GPU time; AMD-tuned defaults leak in via `!= "cuda"`. | H3 Metal policy; I3b first in W2 with tiers 32/64/128 (max_reg ≤ 94 measured); amplified stress plus IR gates; I3d experiment. |
| 4 | **Nondeterminism.** The Fiat–Shamir transcript amplifies any difference; the grind is a sanctioned race (E1); risc0 GPU witgen was nondeterministic until R17. | Determinism up to the grind; deterministic-grind mode; G-DET on every item; fixed-tree reductions; no value atomics. |
| 5 | **Silent policy arms.** `BACKEND="metal"` falls into AMD/Intel branches (E15). | H3 owns all 61 sites; grep test at W1 gate. |
| 6 | **Forced GPU tracegen** for Global and recursion chips calls missing kernels (E4). | G0 gate before I6/V4; PAR1/PAR2 later. |
| 7 | **Host waits.** ~106–154 µs per round trip whatever the mechanism vs ~1 µs per dispatch (E11). | `SP1_METAL_PROFILE` counts; I2c device rounds; O2. |
| 8 | **CPU bottleneck.** Executor plus tracegen plus host orchestration: the 5090 GPU sits 61% idle and the CPU executor takes 38%. | P1-EXEC; PAR3; O7 overlap. |
| 9 | **Groth16 on unified memory.** pk 5.86 GB + R1CS 2.44 GB plus MSM scratch on top of a released STARK pool; 24 GB tier tight. | Sequencing; B5 measures helper vs in-process; B6 G-BUD at 24 GB. |
| 10 | **Parity scope** (PLONK, cooperative zerocheck in 32 KB, all tracegen) grows the plan and could stall. | Ledger (PARITY.md) with independent items; W7 after correctness; G-PAR per item. |
| 11 | **Fork breakage on other vendors.** Every fork change ships to CUDA/HIP/SYCL/Windows users. | Gate to Metal; C1 Docker builds at every wave gate and before pin bumps. |
| 12 | **Inter-threadgroup waits** on untested chips. | Ticketed look-back only (static spins forbidden); multi-pass fallback and kill switch; P1-M14 on M1–M4. |
| 13 | **32 KB threadgroup memory and threadgroup size limits.** Oversize silently corrupts; PSO limits can be below the hard-coded block. | Host checks every launch (3.1); `metal_audit`. |
| 14 | **Cold PSO.** Big kernels took 40–95 s each in risc0. | Prewarm; O8 archives per OS; ZS9. |
| 15 | **macOS 26 Tahoe support** (beta requirement) cannot be GPU-tested in a VM; default builds target macOS 27.2 (E14). | `-mmacosx-version-min=26.0` in H0/T1; P1-R0MIN for risc0; owner hardware test (P1-M14, ZS10). |
| 16 | **Upstream drift.** hemilabs/sp1 main moves; the SP1 version must equal `SP1_CRATE_VERSION` (S2). | Rebase every wave gate; pin at RC. |
| 17 | **Toolchain or macOS updates** change codegen. | Re-check list (§5); archives keyed by OS build. |
| 18 | **RAM exhaustion by our own process** (two reboots in risc0). Disk is no longer tight (213 GB). | gpu-run classes (T4), memguard, ≤4 chains, one heavy SP1 at a time, persistent scratch, per-worktree targets. |

---

## 11. Unverified claims (must be measured or probed before being relied on)
- SP1 CPU and CUDA shard proofs are byte-identical for the same shard in deterministic-grind mode (needs a CUDA box, D6; otherwise Metal is compared with the CPU only).
- The host tracegen path for the Global chip and the 8 recursion chips produces correct traces when `supports_device_*` returns false (G0 verifies).
- `slop` never dereferences device pointers on the host (H1a audit).
- One shared queue vs one queue per stream: which is cheaper and whether both are correct with cross-queue events (H1b).
- Residency sets, struct-of-gpuAddress, ticketed look-back and device-scope fences behave on M1–M4 and macOS 26 as on M5/macOS 27 (P1-M14).
- `recommendedMaxWorkingSetSize` on 24 GB Macs leaves room for a useful tier (ZS12).
- The CPU tracegen fallback can feed more than 1 M c/s on 18 cores (P1-EXEC).
- The Metal per-shard GPU-resident peak is close to the CUDA device peak plus two copies of the trace (V3; one copy after O13).
- The risc0 Metal MSM/NTT/computeH port to SP1's Groth16 nearly directly (W5).

---

## 12. Decisions

### 12.1 Resolved decisions
| ID | Decision | Ruling | Date / by |
|---|---|---|---|
| **D1** | Groth16 on Metal | **In scope, mainline** (W5), scheduled after the server works end to end; reuse risc0 Metal MSM/NTT/computeH; gnark proof format; R1CS solve. Rationale uses E16's numbers (W5). | 2026-11-22, owner |
| **D2** | Minimum Mac memory | **Try for a 24 GB minimum.** 16 GB: clean refusal, never a panic. | 2026-11-22, owner |
| **D3** | Share the Metal HAL with risc0 or copy | **Copy now**; shared crate later (W8). | 2026-11-22, owner |
| **D4** | Guest ELF source | **Prebuilt or from CI** (P1-ELF, ZS5). | 2026-11-22, owner |
| **D5** | Ship gate for the beta | **No gate decided yet.** Performance first; decide later whether it is fast enough. KS1 keeps SP1-on-Metal off by default until then. | 2026-11-22, owner (deferred) |
| **D6** | CUDA/HIP box | **None for now**; the owner may lend one later. CUDA-dependent work (per-kernel CUDA profile, CPU-vs-CUDA proof equality, CUDA side of the G-PAR matrix) stays optional; it becomes valuable at O1 ranking and at PAR13. | 2026-11-22, owner |
| **D10** | GPU tracegen for RISC-V chips | Resolved by goal 5: ported for parity (PAR3) with CUDA's switch and default; Metal default on only if measured useful. | 2026-11-22, owner (via parity decision) |
| **X1** | Scoring and the ship bar | The blended-score analysis (section 8) is **information, not a gate**. | 2026-11-22, owner |
| **X2** | Deterministic-grind test mode in shared challenger code (test builds only) | **Approved.** | 2026-11-22, owner |
| **X3** | Hand-written `objc` residency-set bindings | **Approved.** | 2026-11-22, owner |
| **X4** | Metal-only defaults (`groth16_gpu = false`, fewer trace buffers, lazy shrink/wrap provers, single stream, `drop_ldes`/`recompute_gkr` on) | **Approved as starting defaults.** End goal is full parity: every CUDA server-path feature runs on Metal (W7 ledger, W5). | 2026-11-22, owner |
| **X5** | `core_setup_checks` on Metal | **1**, unless a reviewer objects; documented in PARITY.md; CUDA's 2 selectable via PAR12. | 2026-11-22, owner (default) |
| **X6** | Disk | Owner cleaned the disk: **~213 GB free.** Per-worktree target discipline stays; the 2-chain cap is lifted. | 2026-11-22, owner |
| **X7** | Fork CI for Linux/Windows | **Runs in zk-miner's existing Docker build** (C1); a failure blocks the wave gate. | 2026-11-22, owner (blocking rule: this plan) |
| **X8** | risc0 metallibs and the macOS 26 minimum | **Add a check** (P1-R0MIN). | 2026-11-22, owner |

### 12.2 Still open
| ID | Decision | Options / recommendation |
|---|---|---|
| **D5** (follow-up) | The ship decision itself | Taken by the owner from V8/W6 numbers and the section 8 scoring analysis. |
| **D7** | Hybrid ordering | Recommended and planned: hybrid (Metal core + CPU recursion) as a bring-up state on the branch only (R2); zk-miner benchmark work waits for V4. |
| **D8** | Rebase policy | Stay on pin `2026-11-17` until RC, or follow hemilabs/sp1 main each wave (S2 requires an exact version match with the SDK in zk-miner). Recommended: rebase at wave gates onto the zk-miner pin, follow main only when zk-miner bumps. |
| **D9** | CPU co-processing in SP1 | The risc0 ruling allowed it (NEON slices); confirm for O7. |
| **D11** | Kit size and Groth16 artifacts | The 7.8 GB circuit stays a warmup download (recommended) vs `install.sh --with-sp1-groth16`. Also: is the CI runner (14 GB disk) acceptable for building the SP1 Metal server, or should SP1 build in a separate job? |
| **D12** | Persistent server per worker vs per job | Persistent keeps Groth16 keys and PSOs warm but holds memory between jobs. Needs a ruling on idle footprint on owner machines (macOS desktop users); ZS11 limits the damage either way. |

---

## 13. Changes from the draft

| Change | Where | Why |
|---|---|---|
| Determinism redefined "up to the grinding witness"; deterministic-grind test mode; proof byte equality only in that mode; "PoW witness" dropped from goal 1 | §1, §3.0, §4.13, §5, §7 G-BX/G-DET, I5/I6/V4/V5, X2, T2′ | E1 (grind is a race on CUDA and CPU); X2 approved |
| Residency mandatory via a queue-level `MTLResidencySet` in the allocator; explicit-bind fallback deleted; heap fallback kept; debug resident check; new item H1e; `MTLResidencySet` removed from the Metal 4 non-goal | §1, §3.0, §3.1, §3.3, H1e, G-VAL | E2 (1,048,575 wrong with no error); X3 approved |
| `PtrBox`/u64 address tables; metal4.0 question closed | §1 status, §3.3, §4.1–4.2 | E3 |
| Tracegen gate G0 in W2; GPU tracegen moved to parity (PAR1–PAR3) | W2, W7, §3.7 | E4, R1 |
| 7 non-getter entry points; counts 272/175; coverage test over all `extern "C"`; X3 states its source and `is_bit_rev` order | §1, §3.1, §3.2, H1d, H2, X3 | E5 |
| Zerocheck: 37 entry points; I3b ports tiers 32/64/128; Metal policy; I3c folded into I3b; cooperative to PAR4; I3d limited to chips zkop-mix hits | W2, H3, PAR4 | E6, R4 |
| Ticketed look-back and last-threadgroup counters allowed with fallback and kill switch; I2b on host rounds, new I2c device rounds; I4c dropped from I4b's deps and moved to PAR2 | §4.9, W2, PAR2 | E7, R4 |
| Metal sizing (S12/S8) moved from W3 V1 to W1 V1′; X4 starting defaults; "no double copies" withdrawn (new O13); GPU-resident bytes binding metric; 16 GB refusal | §2, V1′, O13, G-MEM, G-BUD | E8, R1; owner D2 |
| `stark_secs` recorded as verified; hybrid V2 cannot score; V4 on the scoring path and gating ZS4 | §1 status, §8, V2, V4, ZS4 | E9, R2 |
| M-2 is a milestone, not a ship bar; scoring analysis kept as information; KS1 default off | §1 goal 3, §8, KS1, §12 | E10/X1; owner D5 |
| P1-RB count moved to H1c's `SP1_METAL_PROFILE`; host waits, not wait mechanisms, are the lever | §3.1, §3.5, H1c, O2 | E11, R3 |
| Barriers kept as free insurance; no concurrent encoder without barriers; P1-ORD dropped | §3.5, W0 | E12, R3 |
| Per-launch threads-per-threadgroup and simd-width checks | §3.1, §4.10, H1c | E13 |
| `-mmacosx-version-min=26.0` in build, cache key and IR gates; archives per OS; P1-R0MIN | §3.0, §3.6, §4.1, H0, T1, G-IR, W0 | E14; owner X8 |
| H3 policy audit of all 61 `BACKEND`/cfg sites | §1, §3.0, H3, W1 gate | E15, R5 |
| Groth16 rationale restated (25–50% gains elsewhere); Groth16 moved from non-goal/optional W8 to mainline W5 with B0–B6 | §1, §3.0, W5, §8, §12 | E16; owner D1 |
| Lambda probe merged into conventions; first-touch cost makes pooling a performance requirement; no double cache with cudart; cross-queue events from day one; `core_setup_checks = 1` | §1 status, §2.2.6, §3.1, §4.7, H1a, H1b, §3.0 | E17; owner X5 |
| New items: H1e, H3, G0, V1′, T2′ (replaces T2), T3, T4, C1, SEC1, KS1, ZS11, ZS12, O12, O13, P1-M14, P1-R0MIN, I2c, B0, B6, PAR1–PAR13 | §6 | CRITIQUE §3; owner decisions 1, 6, 10, X8 |
| W0 shrunk from 9 to 7 items: P1-PTR/ORD/LB answered by the critic's probes (M1–M4 rerun as P1-M14); P1-MEM-CPU demoted to one bounded run (P1-ZKOP); P1-ELF no longer installs a toolchain | W0 | R3; owner D4 |
| Full CUDA parity as an end goal: W7 parity wave and PARITY.md ledger; non-goals reduced to HIP/SYCL-only variants, multi-GPU, JIT executor, Metal tensors, grid sync, signing | §1, §3.0, §5, W7, G-PAR | Owner decision 6 (X4) |
| Hardware matrix: 24 GB minimum target, 16 GB clean refusal | §2.1, ZS3, ZS12, G-BUD | Owner D2 |
| Disk rules updated to 213 GB free; 2-chain cap lifted; per-worktree targets kept | §1 status, §5, §9 | Owner X6 |
| Fork Linux/Windows builds in zk-miner's Docker build, blocking wave gates; G-REG uses it | §5, C1, G-REG | C1; owner X7 |
| CUDA-dependent work optional until a box is lent; noted where it becomes valuable | §9, §11, §12 D6, G-PAR | Owner D6 |
| Wave renumbering: W5 Groth16 (was optional W8), W6 optimisation, W7 parity (absorbs old W5 tracegen), W8 shared crate (was W7) | §6 | Owner D1/D3/X4 |
| Estimates: W0 0.5 day; W1 3–4 days (23 items); W2 5–7 days (12); W3 3–4 days (9); correct E2E 12–16 days (51 items, was 8–12/47); beta-ready 16–21 days (64, was 12–16/~60); W5 4–5 days; W7 8–12 days; full parity optimised ~6–9 weeks (~95 items) | §9 | CRITIQUE §4 plus the new mainline scope |
| Section 12 split into resolved (dated) and open decisions | §12 | Owner decisions 2026-11-22 |

---

## Errata after Wave 0 (2026-11-22)

The W0 gate was checked on 2026-11-22. **Verdict: PASS.**
- The P1-BUILD blocker list is filed in `notes/P1-BUILD.md`.
- The 7 ELFs are in `~/zkminer/fixtures/sp1/elf`, and `shasum -c SHA256SUMS` passes.
- P1-ZKOP completed within its 30 GiB bound, peaking at 22.98 GiB. That run needed the settings correction E-W0-1.

Measured numbers are in `BASELINES-SP1.md` §0. The item notes are `notes/P1-*.md`. The plan body above is
unchanged; these errata are what the W0 measurements change for W1 and later waves.

**Settings and sizing**
- **E-W0-1. `SP1_GPU_ELEMENT_THRESHOLD` has no effect on the CPU prover.**
  - The CPU prover reads `ELEMENT_THRESHOLD` (`crates/core/executor/src/opts.rs:146`, default 402,653,184).
    Only `prover_components/src/builder.rs:171` reads the GPU variable.
  - Consequence for §1 "CPU baseline" and §8 "CPU floor": the 31.5M-cycle "134M tier" row (148.5 s, 24.9 GB)
    actually ran at 402M.
  - With the P1-ZKOP settings as written in the item, the CPU prover went past 30 GiB within 31 s.
  - Every later CPU-path run must set `ELEMENT_THRESHOLD`. That covers T2′ fixture capture, V2's CPU compress
    and any CPU reference run.
  - V1′'s tier table must state which variable it sets on each path and test that the value takes effect.
- **E-W0-2. New CPU reference for §8.**
  - Measured: `zkop-mix` compressed took 441.398 s `stark_secs`, which is 0.113 M c/s. That run used
    `ELEMENT_THRESHOLD=134217728`, `TRACE_CHUNK_SLOTS=2`, 1 core worker and 8 recursion workers. Peak group
    footprint was 22.98 GiB.
  - Derived from that figure:
    - the plan's "≈ 5× CPU" for M-2 (1.0 M c/s) becomes about 8.8×;
    - "≈ 13× CPU" for M-3 (2.7 M c/s) becomes about 23.9×;
    - against the CPU floor, M-1 means beating 441 s on `zkop-mix`.
  - The 0.21 M c/s figure is from shorter or core-mode runs and is not the `stark_secs` reference.
- **E-W0-3. Compress is on the scoring path, as R2 assumed.**
  - Compress is 38.8 % of `stark_secs` on the CPU (30.2 % not overlapped with core).
  - Normalize (lift) is 75 % of compress time.
  - Each normalize step recommits the normalize program's preprocessed trace: 0.67 s of a 5.3 s step, which
    reduce does not pay.
  - **New O-item candidate (W6):** a fixed or cached normalize pk (`SP1_WORKER_USE_FIXED_PK` or equivalent). It
    is a config probe plus a parity check, not a kernel.
- **E-W0-4. V2 memory.**
  - The CPU compress path with 8 recursion workers held about 23 GiB of `phys_footprint` on the CPU prover.
  - In V2 (hybrid: Metal core plus CPU compress), both share the one unified pool, so V2 runs with 1 recursion
    worker. Its budget run counts CPU compress memory together with GPU-resident bytes.

**Build and ABI (from P1-BUILD; these change H0, H1d, H2, H3, V1′ and ZS5)**
- **E-W0-5. A Go toolchain is required to `cargo check` or build `sp1-gpu-server` at all.**
  - Cause: `server/Cargo.toml:17` always enables `native-gnark`, and gnark-ffi's `build.rs:69-84` runs `go build`.
  - Every server-building item (H0, H2, H3, T3, V0 onward) needs Go 1.24 or newer on `PATH`.
  - A Go 1.26.11 toolchain is kept at `scratch/sp1/W0/P1-BUILD/go-toolchain` (259 MB, plus a 89 MB `gopath`).
    **H0 owns** moving it to a shared tools location (or documenting it in `env.sh`) and adding a Go check to
    `find_metal_toolchain()`-style preflight.
  - Z18/ZS5 already list Go for the kit. This confirms that it is required for builds, not only for packaging.
- **E-W0-6. The runtime ABI has 4 extern statics in addition to 49 functions and 7 entry points.**
  - The statics are `CUDA_SUCCESS_CSL`, `CUDA_OUT_OF_MEMORY` and `CUDA_ERROR_NOT_READY_SLOP` (`runtime.rs:10,12,14`)
    and `DEFAULT_STREAM` (`runtime.rs:111`).
  - **H1d** exports them as `#[no_mangle] pub static`.
  - **H2's coverage test** includes `extern static`s, which makes 49 + 7 + 4.
- **E-W0-7. `sp1_hip_arena_bytes`, `sp1_hip_arena_scatters` and `sp1_hip_wave64` are called on every backend.**
  - Call sites: `builder.rs:135,341`, `zerocheck/src/prover.rs:1361`, `logup_gkr/src/sumcheck.rs:83`.
  - **H1d** implements them to return 0 on Metal.
  - **H3** adds explicit Metal arms at the zerocheck and logup_gkr sites.
  - **V1′** adds them at the `builder.rs` sites, because H3 does not own `builder.rs`.
- **E-W0-8. H0 link and flag details.**
  - The Metal branch of `sys/build.rs` must not emit the CUDA/HIP `stdc++`/`dl`/`gomp` links (`sys/build.rs:569-572`)
    and must link `Metal` and `Foundation`.
  - `BACKEND` must read `"metal"` under `cfg(metal_backend)` (`sys/src/lib.rs:16-22`). Today it reads `"cuda"`, so
    every `== "cuda"` site would take the CUDA arm.
  - The groth16/R1CS hooks already return `None` for non-HIP/SYCL cfgs, so that part of H0 needs no change.
- **E-W0-9. Deployment-target mismatch (E14 extended to C and Go objects).**
  - There are 36 `ld` warnings: objects built for macOS 27.2 and linked for 11.0 (ring 21, gnark-ffi 13,
    mimalloc 1, blake3 1).
  - **H0** (in-repo builds) and **ZS5** (kit) set the 26.0 minimum for `cc` and cgo objects and for the Rust
    link, derived from `ZKMINER_MACOS_MIN` (never `MACOSX_DEPLOYMENT_TARGET`).
  - The gate is zero deployment-target warnings in the server link.
- **E-W0-10. macOS host-memory queries return nothing today, which changes policy silently.**
  - gnark-ffi `host_memory::available()` returns `None` on macOS. That turns off `more_core_workers` and the
    normalize cache (`builder.rs:62,530`) and changes the wrap and Groth16 decisions.
  - `host_alloc::host_ram_bytes()` returns 0, which forces the system allocator and turns off `keep_warm`.
  - The integration plan puts S10 in V2. **V1′** must instead set these knobs explicitly on Metal from the
    working-set budget, not take them from `None` or 0. Each knob gets a PARITY.md row.
- **E-W0-11. Coverage.** The debug server binary references 150 of the 175 live getters. H2 still covers all 175.
  There were no compile errors anywhere in the dependency graph on aarch64-apple-darwin, so S6 (portable
  executor) needs verification only.

**Tracegen and profile**
- **E-W0-12. §11 claim resolved: CPU tracegen feeds 2.7 M c/s.**
  - "The CPU tracegen fallback can feed more than 1 M c/s on 18 cores" is now measured, in a replay of the CPU
    stages.
  - The worst measured case ran at 10.3 M c/s: Global on the host, T=1, K=1, 8 busy cores.
  - The executor runs at 201–280 M c/s and splicing at 146–174 M c/s.
  - PAR3's condition for a Metal-default GPU ALU tracegen is **not met**. PAR3 stays a parity-only item.
  - O1 must confirm this inside the real server: the replay leaves out bincode and artifact hops, H2D staging and
    unified-memory bandwidth contention.
- **E-W0-13. W2 risk and W6 ranking from CPU shares** (CPU shares are not GPU estimates).
  - LogUp-GKR is 50.7 % of a core shard and 34.8 % of a compress STARK.
  - Merkle (Poseidon2 KB16) is 72 % of commit, which makes the X1 kernel about 3× as important as the X3 NTT on
    the CPU profile.
  - The FRI commit phase costs about 0.57 s per shard at any shard size. That favours full shards and a fused
    fold+hash kernel (W6).
  - PoW is at most 4 ms per core shard and at most 10 ms per recursion shard. It is not a W6 target.

**Probes, ELFs and process**
- **E-W0-14. P1-M14 is partial.**
  - The pack is built and has passed on the M5 Max (17/17).
  - The owner's M1–M4 and macOS 26 runs are pending, so the §11 claim about residency and look-back stays
    unverified on those chips.
  - Until the per-chip table in `BASELINES-SP1.md` §1 has entries, H1e and I4b treat any chip other than M5 as
    unknown. The heap fallback and `SP1_METAL_LOOKBACK=multipass` must work and be tested, not just exist.
  - This does not block W1, as the plan says.
- **E-W0-15. P1-R0MIN passed.** The kit's risc0 metallibs (531 AIR triples) are all `air64_v28-apple-macosx26.0.0`,
  with minos 26.0. No zk-miner issue is needed. H0 copies the kit's `BUILDINFO` convention.
- **E-W0-16. ELF artifact expiry.**
  - CI artifact 14751200811 expires on 2026-11-29 (`retention-days: 7`). The fixtures on disk are the copy of
    record until then.
  - ZS5/ZS7 need a durable source: `inputs.retention_days`, or a release asset.
  - The toolchain mismatch (sp1up 6.0.1 builds with Succinct rustc 1.93; guest library 6.8.1) is not a Metal
    blocker. Do not rebuild the ELFs for the Mac alone.
  - The beta worktree's local branch is `rebase/metal-3.1-full` at `4d61d56`. It has no `metal-3.1-v2` ref.
- **E-W0-17. Measurement logs echo their env.** Every benchmark or measurement log prints the relevant env
  (`env | grep -E 'THRESHOLD|SLOTS|WORKER|SP1_'`) at the top. Two P1-ZKOP runs had to be reconstructed from
  the implementer's report.
- **E-W0-18. Disk and worktrees at the gate.**
  - 211 GiB free on `/System/Volumes/Data`.
  - No W0 target dirs are left.
  - `deps/sp1-wt-P1-BUILD` keeps the uncommitted stub, and `deps/sp1-wt-P1-PROF` keeps the uncommitted
    profiling patch. Neither is merged. H0 may start from `scratch/sp1/W0/P1-BUILD/stub-metal-backend.patch`.
  - C1 does not apply at W0, because there is no fork code change.

## Errata after Wave 1 (2026-11-22..2026-11-23)

The W1→W2 gate was checked on 2026-11-23 on `zkminer/metal` at `a38e4d295`. **Verdict: FAIL. Wave 1 is not
closed.**
- 14 of the 23 W1 items are merged: H0, H1a, H1d, H1e, H2, H3, V1′, F1, F2, F3, T1, T4, C1 (tooling only)
  and the V1′ merge fix.
- H1b failed its review, so its 9 dependants were not started: H1c, K1, X1, X2, X3, X4, X5, T2′ and T3.

Gate logs are in `scratch/sp1/W1/GATE/`, and the per-item merge logs are `scratch/sp1/W1/merge-<ID>.log`.
Numbers are in `BASELINES-SP1.md` "Wave 1". PARITY rows are in `PARITY.md`, which was created at this gate.
The plan body above is unchanged.

**Gate bullets, as checked at this gate**

| Bullet | Verdict | Evidence |
|---|---|---|
| All runtime fns and 7 entry points; H2 coverage green | **FAIL** | `SP1_METAL_ABI_STRICT=1 … --test metal_kernel_table abi_coverage`: 327 required, 303 defined, 24 missing. 13 belong to H1b (`cuda_stream_*`, `cuda_event_*`, `cuda_launch_host_function`) and 11 to H1c (`cuda_launch_kernel`, `cuda_mem_copy_*`, `cuda_mem_set*`, `cuda_device_synchronize`). The 7 entry-point symbols exist, but the DFT bodies are X3's and error today. The non-strict table check is green (267 getters, 175 live). |
| HAL tests green | **PARTIAL** | Green on the merged tree (`sys-tests.log`: 138 passed, 0 failed, 6 ignored by design, over 16 binaries): budget override errors early (`the_budget_refuses_early_without_allocating`, `metal_budget_env` 11/11), residency-set struct-pointer test with no `useResource`, the debug check catching a non-resident buffer, and heap mode 8/8. **Missing:** 50 dispatches then read without a flush, the launch check rejecting an oversize block (both H1c), pool reuse across streams, two-stream cross-queue event ordering and callback futures (all H1b). |
| V1′ Setup under the trace-buffer cap; 16 GB refuses cleanly | **PASS** | Measured 3,238,002,688 B (3.02 GiB), or 3.14 GiB with the shrink buffer, against the 4 GiB cap. The 24 GB tier measured 1.01 GiB. A 10.69 GiB budget refuses with a clear error. `metal_sizing` passes 11/11 plus 1 exclusive ignored test (`v1p-*.log`). |
| H3 grep test | **PASS** | `metal_policy_arms` 2/2: 58 sites, all 58 armed, `PENDING` empty. V1′ armed `builder.rs`. |
| Every W1 kernel passes §7; T3 status list published | **FAIL** | No W1 kernel item is merged (K1, X1–X5), and `T3-status.md` does not exist. The header items pass their gates, and `make metal-gates` passes 23/23 (but see E-W1-9). |
| T2′ fixtures plus CPU-vs-CPU self-check in deterministic-grind mode | **FAIL** | T2′ is not started (it depends on H1c and X5). The harness does not exist, so the check could not be run. |
| C1 green | **FAIL (open)** | The Linux Docker (CUDA, HIP, SYCL) and Windows builds have never run: there is no Docker on this Mac, and Windows needs a push by the owner. The Mac preflight at `a38e4d295` passes: lockfile; audit of 134 files with 0 vendor; `cargo check` for cuda, hip and sycl at 21 s, 21 s and 22 s (`c1-preflight/`). |

**Items not merged, and what this changes for W2**
- **E-W1-1. H1b failed its review after 3 rounds.** The finding is major:
  - With `SP1_METAL_STREAM_QUEUES=shared`, open command buffers that are not yet committed take up the queue's
    64 slots. The 65th stream then hangs forever in `new_command_buffer`.
  - The reviewer's probe `q4` hung at stream index 64.
  - The default mode (one queue per stream) is not affected: 200 streams completed in 60.4 ms.
  - The smallest fix is to remove the shared mode or refuse it. The other option is to count open plus
    in-flight buffers per queue and commit before reaching 64. Either fix needs a test with more than 64 open
    streams.
  - The branch `sp1metal/H1b` at `16da5010e` (worktree `deps/sp1-wt-H1b`) is otherwise complete. Its notes
    record the queue choice (one per stream), the MTLEvent/fence ordering (shared-timeline waits cost about
    130 µs per command-buffer boundary) and the callback-thread design.
- **E-W1-2. Blocked chain.** H1b is followed by H1c, which blocks K1, X1, X3 and T3. Those block X2, X4 and
  X5, which block T2′. **Every W2 item except G0 depends on one of these.** G0 depends only on H3.
- **E-W1-3. Next step: a "W1b" continuation before W2.**
  1. H1b fix round 4, then merge.
  2. H1c.
  3. K1, X1 and X3 in parallel.
  4. X2, X4, X5 and T3.
  5. T2′.
  6. Run this gate again.

  G0 may start alongside, because it needs only H3. The W1b items keep their W1 rows and hand-offs. H1c in
  particular must apply the hand-offs collected in E-W1-6 to E-W1-8.

**Plan numbers corrected by W1**
- **E-W1-4. Counts.**
  - 272 getters → **267** declared; 5 are commented out in `logup_gkr.rs`. 175 are live and 92 are off-path.
  - The ABI is 49 fns + 4 statics + 7 entry points.
  - 45 GPU SNARK entry points (groth16 and plonk) are reachable through gnark-ffi but are off the server path
    while `sp1-recursion-gnark-ffi/cuda` is off. Any W5 feature that enables it puts them on the path.
  - H3's "61 sites in 21 files" is **58 sites** by the scan's pattern on the merged tree. Three gnark-ffi
    `SP1_GPU_BACKEND` reads in `crates/recursion` are outside the scan (harmless, `PARITY.md` §2).
- **E-W1-5. Sizing, as measured for this Mac.**
  - The default budget is `recommendedMaxWorkingSetSize` = 28.08 GiB. That selects the 32-48 GB tier: core
    threshold **2^28** (268,435,456), not the 134M used in W0; 2 trace buffers; 3 record turns.
  - Start-up trace buffers are 3.02 GiB. The plan expected 10.3 GiB; CUDA's rule computes 9.80 GiB here.
  - The refusal floor is a 14 GiB budget.
  - T2′ fixtures and every CPU-vs-Metal comparison must pin the same threshold on both paths:
    `SP1_GPU_ELEMENT_THRESHOLD` for Metal and `ELEMENT_THRESHOLD` for the CPU (E-W0-1).
  - Until ZS3 sets `SP1_METAL_MAX_WORKING_SET_BYTES`, the product default budget sits at memguard's kill line,
    with no host reserve at allocation.
  - T4's `RISC0_METAL_MAX_WORKING_SET_BYTES` alias is compiled into the product allocator, not only the tooling.
  - Under `gpu-run` every class is at or below 22 GiB, and `--light` gives 2 GiB.
  - Tests that expect the device budget must clear the alias too (the V1′ merge fix `a38e4d295`).
- **E-W1-6. Dispatch cost decides H1c's design** (raw metal-rs, not the production path).
  - Encoding a dispatch costs 0.11–0.21 µs. One commit-and-wait round trip costs about 166 µs, the cost of
    encoding about 780 dispatches.
  - So H1c keeps the serial encoder with batching and flush rules (§3.5). Per-launch flushing is not
    acceptable, and the `SP1_METAL_PROFILE` host-wait counters are the W2 metric for it.
  - `use_resident` in heap mode is called once per encoder, not per dispatch (+0.18 µs each).
- **E-W1-7. Residency commits cost milliseconds.**
  - 2,000 added allocations followed by a set commit on a live queue took 3.5–6.2 ms; one add took 20–53 µs.
  - H1c commits only at flush, and only when the set changed (H1e's `before_commit`).
  - Stage code should allocate before a flush rather than between launches.
  - For buffers reached only through pointers, set mode also needs H1c/H1b to order encoders (fences), because
    Metal tracks hazards only for bound buffers.
  - H1e's pointer check passes length 0 for packed pointers, so "out of range" is reported only through the
    single-pointer API until H1c passes lengths.
- **E-W1-8. Launch-check hand-offs to H1c.**
  - The PSO cache is keyed by **kernel name**, not pipeline id (H2's table gives the name).
  - Bind the fault word at buffer 30 on every dispatch (F3).
  - Under `MTL_SHADER_VALIDATION=1`, Metal reports 64 B more static threadgroup memory per kernel. A kernel near
    32 KB can pass normally and fail under G-VAL.
  - Static threadgroup memory over 32 KB is already refused when the PSO is created (T1). Only static plus
    dynamic memory needs the launch check.
  - Keep `Arc<Pipeline>` per call site: the cache's global mutex costs about 0.77 µs per call per thread when 8
    threads contend.

**Kernel-item rules added by W1**
- **E-W1-9. G-IR coverage gap for F2.**
  - `make metal-gates` scans 18 TUs under `sys/metal/{kernels,tests}`. F2's conformance TUs live in
    `sys/tests/metal_f2/` and are not scanned.
  - Run directly, `--scan-loops` finds 5 unreviewed loop sites in `septic.h`/`bn254_fr.h`.
  - F2's `SP1_FIELD_INLINE` is not `#ifndef X_FN`-guarded, so T1's compiler-inlining variants never relax it.
  - The septic TU's -O0 IR was never scanned (the scan times out after 560 s).
  - The first kernel item to include these headers (X2, PAR2) must register its TUs with T1, mark the 5 loops
    and make the macro guardable. That is a W1b task for X2.
- **E-W1-10. Shuffle semantics.**
  - The segmented `shfl_xor` with `mask >= width` follows SYCL's rule, not CUDA's.
  - Full-warp shuffles do not mask delta to 5 bits.
  - `printf` arguments are not evaluated.
  - No current SP1 call site depends on any of these. Kernel items must not rely on a cross-segment xor until
    F3 aligns it (`PARITY.md` §2).
- **E-W1-11. Fault word timing (PLAN 4.11).** F3 raises the fault at the check, not with "OR once per thread at
  kernel end". This is accepted: it costs nothing on success and an early return cannot lose a fault. This
  erratum supersedes §4.11's wording, and `TRANSLATION.md` should cite it.
- **E-W1-12. Zerocheck policy hand-offs to I3b.**
  - `zerocheck_pad_adj_coop_kernel` is launched by default on every backend, Metal included. Its threadgroup
    memory is `max(coop_n_phys)*4` bytes and is not checked against 32 KiB. I3b ports it, or forces the
    legacy path on Metal.
  - `SP1_GPU_ZEROCHECK_BIV_G=2/4/12` is still honoured on Metal and selects vec kernels that are not ported. I3b
    filters it.
  - Measured max_reg over the 122 core chips is 94, under the host assert of 128.
- **E-W1-13. F1 runtime-int constructor.** `kb31_t(int)` with a value known only at run time does a 64-bit `%`
  (CUDA does too). Ported kernels use `from_canonical_u32` for run-time values.

**Process and environment**
- **E-W1-14. Toolchain.**
  - The `stable` toolchain on this Mac has no rustfmt, so every fmt gate uses `cargo +1.97.1 fmt`.
  - `--all-targets` builds of the sp1-gpu crates that use `test-artifacts` need the Succinct guest toolchain.
    H3 and V1′ used empty placeholder ELFs with `SP1_SKIP_PROGRAM_BUILD=true` and then removed them.
  - A plain `cargo test -p sp1-gpu-sys` on Metal fails to link `tests/free_live_blocks.rs` until H1b merges.
- **E-W1-15. The shared merge target.**
  - `target-merge/` (50 GB, untracked, not in `.gitignore`) makes `c1-preflight.sh` refuse the tree. With
    `--allow-dirty`, it reports the preflight's own base snapshot as vendor changes.
  - Merge and gate runs exclude it through a per-process `core.excludesFile`. An entry in `.gitignore` would be
    the lasting fix, owned by C1.
- **E-W1-16. P1-M14 is still pending.** There are no owner results for M1–M4 or macOS 26. `SP1_METAL_RESIDENCY`
  set to `auto` picks the heap fallback on chips without results. The heap-mode suites pass on M5
  (`metal_residency_heap` 8/8, and the allocator suites under `SP1_METAL_RESIDENCY=heap`).
- **E-W1-17. Disk and worktrees at the gate.**
  - 148 GiB free on `/System/Volumes/Data` at the start of the gate.
  - The item target dirs of the merged items are deleted.
  - `deps/sp1-wt-H1b/target` (12 GB) is kept for H1b's fix round.
  - `deps/sp1-metal/target-merge` (50 GB) is kept for W1b merges.

## Errata after Wave 1b (2026-11-23)

The W1→W2 gate was run again on 2026-11-23 on `zkminer/metal` at `726d0fe9e` (the T2′ merge; the gate's own
commits after it change docs only), after the W1b continuation of E-W1-3. **Verdict: PASS for W2 kernel
work. C1 is OWNER-BLOCKED** (the Linux Docker and Windows builds cannot run on this Mac); it does not block
W2 kernel items, but it must be green before anything is pushed or shipped. The plan body above is unchanged.

All 23 W1 items are merged: the 14 of the first gate, then H1b (`b336d57a8`), H1c (`d8278cf65`), X3
(`c35b7ac72`), X1 (`9e6c75c34`), K1 (`fd581ca59`), T3 (`27e8a5437`, fix `91499a93c`), X2 (`86bb56d44`, fix
`9a4663586`), X4 (`0385ab409`), X5 (`b5c426782`) and T2′ (`726d0fe9e`). The W2 item G0 is also merged
(`197210d3b`). **No W1 item is unmerged.** Gate logs: `scratch/sp1/W1/GATE-W1b/`. Per-item merge logs:
`scratch/sp1/W1/merge-<ID>.log`. Numbers: `BASELINES-SP1.md` W1.8–W1.14. PARITY rows: `PARITY.md` §1 (W1b
item tables) and §2 ("Added at the W1b gate").

**Gate bullets, as checked at this gate** (release builds, `CARGO_TARGET_DIR=target-merge`, memguard running)

| Bullet | Verdict | Evidence |
|---|---|---|
| All runtime fns and 7 entry points; H2 coverage green | **PASS** | `SP1_METAL_ABI_STRICT=1 … --test metal_kernel_table`: 11/11; abi_coverage: 333 required, 333 defined, 0 missing (45 off-path SNARK entry points deferred to W5/W7, 18 not required). `gen_kernel_table.py --check`: current, 273 getters; `--coverage` OK (177 live); generator self-tests 17/17 (`h2-strict.log`, `h2-gen.log`). |
| HAL tests green | **PASS** | Full `cargo test --release -p sp1-gpu-sys` under `gpu-run --light`: 242 passed, 0 failed, 25 ignored by design, 25 binaries (`sys-tests.log`). Named tests: `fifty_dispatches_then_read_without_flush`, `pool_reuse_across_streams_is_ordered`, `cross_stream_event_ordering`, `cudart_callback_future_protocol` (plus sp1-gpu-cudart 18/18 in T3), `the_budget_refuses_early_without_allocating`, `the_struct_pointer_probe_passes_with_no_use_resource`, `the_debug_check_catches_a_non_resident_buffer`, `oversize_launches_are_rejected_and_nothing_runs`. CUDA's `free_live_blocks` passes under exclusive `gpu-run` (`free-live-blocks.log`). |
| V1′ Setup under the trace-buffer cap; 16 GB refuses cleanly | **PASS** | `metal_sizing` 11/11 (light) plus `metal_startup_trace_buffers` (exclusive): 3,238,002,688 B (3.02 GiB) measured = predicted, 3.14 GiB with the shrink buffer, 24 GB tier 1.01 GiB; `child_refuses` passes at 10.7 GiB and at one byte under the 14 GiB floor (`v1p-*.log`). Still the builder-pool model, not the worker builder (V2 measures the real Setup). |
| H3 grep test | **PASS** | `metal_policy_arms` 2/2: **64 sites, 64 armed** (58 at the first gate; the W1b items added 6, all armed) (`h3-grep.log`). |
| Every W1 kernel passes §7; T3 status list published | **PASS, with recorded gaps** | K1, X1–X5 merged with G-REV. At this gate: `make metal-gates` 22/22 PASS plus the `prod` step run by hand on the cargo-built `sp1_gpu.metallib` (80 kernels, 0 findings, byte-identical to the O2 library) (`metal-gates.log`, `metal-gates-prod.log`); one G-VAL run (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`) of metal_k1, metal_ntt, metal_poseidon2_kb, metal_launch, sp1-gpu-merkle-tree and sp1-gpu-challenger: all pass, no validation or pointer reports (`gval-*.log`). **`T3-status.md` rewritten** from a full run at `726d0fe9e`: 442 rows, **339 pass, 0 fail**, 62 unported, 41 ignored. Gaps: E-W1b-8. |
| T2′ fixtures plus CPU-vs-CPU self-check in deterministic-grind mode | **PASS** | Fixtures `~/zkminer/fixtures/sp1/t2p/{fib,zkop}`. `T2P_DET=1 t2p.sh cpu fib` and `… zkop`: 2 runs each, transcripts and proof bytes equal, equal to the stored golden, 15/15 positive controls name their stage; `t2p.sh unit` 9/9 (`t2p/`). |
| C1 green | **OWNER-BLOCKED** | Mac preflight at `fd342fbf3`: lockfile pass; audit pass (205 files, 0 vendor, 65 shared listed); `cargo check` cuda/hip/sycl pass in 34/35/34 s (`c1-preflight/summary.txt`). The Linux and Windows builds have never run: E-W1b-1. |

**What the owner must run for C1**
- **E-W1b-1.** On an x86_64 Linux host with Docker and buildx, with the zk-miner branch `item/C1` (worktree
  `~/zkminer/zk-miner-wt-C1`, at `2e24904`) and this fork checked out side by side:
  ```sh
  scripts/ci/sp1-fork-check.sh --fork ../sp1-metal --rev zkminer/metal linux
  ```
  Hours on a cold cache. It writes a log per target and `summary.txt`. Windows has no local route: after
  the owner pushes the `zkminer/metal` tip to `hemilabs/sp1` and `item/C1` to `hemilabs/zk-miner`,
  ```sh
  scripts/ci/sp1-fork-check.sh --fork ../sp1-metal --rev zkminer/metal --ref item/C1 ci --dispatch
  ```
  dispatches, for the pushed commit `<sha>`:
  `gh workflow run build-docker.yml --repo hemilabs/zk-miner --ref item/C1 -f targets="dist-sp1-server dist-sp1-server-hip dist-sp1-server-sycl" -f sp1_server_rev=<sha>`
  and
  `gh workflow run build-windows.yml --repo hemilabs/zk-miner --ref item/C1 -f sp1_server_only=true -f sp1_server_rev=<sha> -f build_nvidia=true -f build_amd=true -f build_intel=true`.
  Without `--dispatch` the script prints these two commands. Dispatching Windows cancels a Windows run
  already in progress on that branch. Ungated fork changes that the builds must still compile:
  X4's `println!`→`eprintln!` in two merkle benches, X2's unconditional `grind_pow` call sites in
  `slop-basefold-prover` and `sp1-hypercube`, X1's merkle test, G0's `debug_assert` (PARITY §2).

**What changes for W2**
- **E-W1b-2. The first kernels W2 must port (T3).** The 62 unported tests stop at:
  `generate_col_index` (12 tests: commit, basefold, jagged-tracegen, logup-gkr, the merkle tracegen test,
  and the T2′ Metal run); `jagged_fold_metadata_kernel` (11); `jagged_eval_kernel_chunked_felt` (3);
  `riscv_global_search_offsets_kernel` (2); then single tests on zerocheck, jagged, scan and the riscv and
  recursion tracegen kernels. `generate_col_index` is one of I1's five stacking kernels in
  `sys/src/kernels.rs` (`generate_col_index`, `generate_start_indices`, `fill_buffer`,
  `count_and_add_kernel`, `sum_to_trace_kernel`), so **I1 unblocks the most tests and the first Metal
  proof**, and should start first with I3b. `jagged_fold_metadata_kernel` is I4b's. The recursion and
  Global device tracegen tests stay unported until PAR1/PAR2 (G0 routes production to the host).
- **E-W1b-3. Counts.** 273 getters declared, **177 live**, 65 ported, **128 live unported**; the strict ABI
  is 333 symbols. The live count moved from 175 because X2 added 2 Metal-only `_min` getters (Live) and X5
  4 test-only replay getters. Every item that adds getters starts from 177 and updates `EXPECTED` in both
  `gen_kernel_table.py` and `tests/metal_kernel_table.rs`. The generator's `cfg(test)` cut was fixed by T3;
  every table regenerated after `91499a93c` classifies `riscv_add_lookup_counts_kernel_ptr` as Live.
  `kernels/table.rs` is generated: on a merge conflict regenerate it, never merge it by hand. H3's scan
  covers 64 sites.
- **E-W1b-4. Measured numbers that change sizing** (BASELINES W1.8–W1.13):
  - Through `cuda_launch_kernel`, one launch costs 0.263 µs of host time and one readback about 145 µs, so a
    readback costs about 550 launches. I2b (host GKR rounds) must record its readback count per round with
    `SP1_METAL_PROFILE`; at about 145 µs each, a few hundred host rounds per shard cost tens of ms.
  - Commit building blocks: coset DFT 64 × 2^21 → 2^22 in 22.6 ms (47.5 GB/s of output, bit-reversed);
    KoalaBear Merkle commit 64 × 2^22 in 55.1 ms (0.685 G perms/s). A 64-column 2^21 commit stage (I1) is
    therefore about 80 ms of GPU time before stacking and transfers. Natural-order DFT output is about 4×
    slower and is off the prover's path.
  - Every Merkle commit pays a floor of about 0.23 ms in the serial top layers; proofs with many small
    commits (recursion) pay it each time (O-item candidate).
  - BN254 Merkle (wrap): 301 ms for 64 × 2^20, compression latency-bound on small trees.
  - Bandwidth kernels (K1) run at 364–377 GB/s, the blit ceiling; `blockSum` with many blocks is 100× slower
    and must stay off large heights.
  - Cold PSO costs land at start-up, not per proof: first BN254 `CudaTcsProver::new()` 17.0 s on a cold OS
    shader cache (X4 builds all Merkle PSOs there); X3 init about 616 ms; X5's live MultiField32 round
    2.9 s, and **34 s if a kernel inlines CUDA's four-call shape** (use X5's single-site helper); X5's
    test-only replay kernels add 10.4 s to `SP1_METAL_PREWARM`. O8 (offline archive) and a test-metallib
    split (H1d) are needed before ZS9 measures start-up.
- **E-W1b-5. Cross-stream pool reuse has a false dependency** (H1b review). A block freed on stream A and
  taken on stream B makes B wait for all of A's work up to the take, not just up to the free (28.4 ms
  against 3.5 ms with 20 queued 1 ms dispatches), and each such take commits A's open command buffer
  (about 17 µs host). With 64 tasks this can serialize tasks. W2 stage code should free and reallocate on
  the same stream where it can; W6 owns the fix (record the free point). Synchronous `cuda_free` drains
  every stream: use `cuda_free_async` on the prover path (H1c hand-off).
- **E-W1b-6. H1c hand-offs that W2 stages inherit.**
  - Stage code must call `profile::set_stage` for per-stage counters.
  - `SP1_METAL_PROFILE` does not count the wait inside `cuda_stream_destroy`, the 48-command-buffer
    back-pressure wait or the settle waits. An I-item that uses the counter as its host-wait metric must
    state this or fix it first.
  - Release builds do not resolve `DevPtr` arguments (only `SP1_METAL_DEBUG=1` does). This deviates from
    PLAN 3.3 and **needs the owner's sign-off**; until then G-VAL (debug mode) is the only pointer check.
  - Pageable-upload staging is bounded per command buffer (64 MiB), not per stream: up to 3 GiB per stream
    outside the allocator budget. G-BUD runs at the 24 GB-tier budget must use pinned (shared) uploads or
    watch for it until the W6 staging ring lands.
  - With `SP1_METAL_PROFILE=1`, multi-threaded launches cost about 3× more; do not compare timings taken
    with and without the profile.
- **E-W1b-7. Kernel-item rules added by W1b.**
  - Use `SP1_GRID_INDEX_ARGS` (K1) for kernels that do not use the SIMD group; `SP1_KERNEL_INDEX_ARGS`
    fails `metal_audit`'s simd32 rule at -O0.
  - `cg::reduce` instantiated with `kb31_extension_t` fails G-IR (tier S at auto-O0, lane-unproven at -O2).
    Its `loops_reviewed.txt` entry does not make it safe. An I-item that reduces ext values in a tile must
    not use it until F3 fixes it.
  - `make metal-gates` reports 3 stale `loops_reviewed.txt` entries for `compat.h` (K1's, now covered by
    X1's inline markers); the next item that touches the registry prunes them.
  - The challenger: I4b must instantiate and test `observe_exts_sample_ext(c0,c1,c2)` on MultiField32, and
    I2c the 4-argument overload, which no TU compiles yet (X5 review).
  - The `prod` step of `make metal-gates` SKIPs unless `SP1_METALLIB` (or `CARGO_TARGET_DIR`) points at the
    cargo-built library; kernel items must set it so the shipped metallib is scanned.
- **E-W1b-8. Gaps in the W1 kernel gates, to close in the first W2 item that touches each.**
  - G-MEM: X1, X2 and X4 recorded allocator bytes only, no `phys_footprint` and (X4) no per-phase peak.
    K1's `zz_memory_report` shows how. W2 items record both.
  - G-DET: X1 ran 20×20 commits but no `run_stress.sh` family, although its kernels keep a 16-word private
    state in non-unrolled loops (R17 shape). I1 adds the X1 family to `metal_stress.rs`.
  - G-BX coverage: X1's shipped tests stop at stored tree height 12 for full trees (a reviewer test at
    h 13–17 passes); X3 has no multi-iteration grid-stride case in-tree (a reviewer test passes).
  - Test flake: `metal_residency_heap::the_device_budget_evicts_whole_heaps_only` failed 5/10 at the base
    in the X1 review; it passed at this gate. H1e (or the allocator owner) fixes it before G-BUD work in
    heap mode.
- **E-W1b-9. T2′ as W2's transcript oracle.**
  - In race mode the Metal acceptance compares only up to the first grind (event 569 of about 43,000),
    then only the verdict. Stage-level comparison (I1–I5) must use `T2P_DET=1`.
  - The fixtures pin threshold 2^27 on both paths (E-W1-5). CPU references at this gate: fib prove 9.0 s,
    peak RSS 6.63 GiB; zkop shard 0 prove 13.5 s, peak 16.53 GiB (`t2p.sh cpu` runs as `--huge`; never
    alongside another heavy SP1 process).
  - A verdict with a newline (a caught `assert_eq!` panic) breaks the stored `transcript-*.txt` format, so
    `t2p_compare` panics on it. Fix before W2 stores Metal transcripts that can panic.
  - No end-to-end run has exercised the Metal acceptance check yet; the first W2 item that produces a Metal
    proof confirms it.
- **E-W1b-10. G0 hand-offs to I6/V4.** The host tracegen path through `HostMainTracegenJob::run` /
  `host_preprocessed_tracegen` and `update_global_dependencies` on a host-made Global trace are read in
  code, not run end to end. On Metal the recursion and Global chips write full-width traces into the reused
  pinned buffer, and `InputStager::new` does not assert `total_size <= buffer_len` (the slice is built
  with `from_raw_parts_mut`). I6 and V4 must assert or measure this. "Panics with the kernel name on first
  launch" for an unported chip listed in `SP1_METAL_GPU_TRACEGEN` is true now that H1c launches through
  `launchable_kernel`.
- **E-W1b-11. Owner decisions recorded by W1b, still to be signed off.** H1c's release-mode `DevPtr`
  deviation (PLAN 3.3); X2's deterministic-grind deviations from the PLAN 3.0 wording (atomic minimum
  across threadgroups, `_min` getters in the production metallib, ungated `grind_pow` call sites); T2′'s
  macOS-only `serde` dev-dependency (an existing crate, no new lockfile package); shared-file edits by
  X1 (`compat.h`, `sys/Cargo.toml`), X3 (`metal/mod.rs`, `table.rs`, `sys/Cargo.toml`) and X4
  (`sys/src/lib.rs`, ungated benches). The only external crate added in W1 is still `metal` 0.29.

**Process and environment**
- **E-W1b-12. Gate and merge commands on this Mac.**
  - With `SP1_GPU_BACKEND` unset, `build.rs` selects Metal on aarch64 macOS, so a "non-Metal" check needs
    `SP1_GPU_BACKEND=none` or a cross-target `cargo +1.97.1 check --target x86_64-unknown-linux-gnu`.
  - `--all-targets` and crate tests that use `test-artifacts` need `SP1_SKIP_PROGRAM_BUILD=true` plus
    `sp1-gpu/tools/metal/t3/prepare_elfs.sh <target dir>` (placeholders are in `target-merge`).
  - `c1-preflight.sh` refuses the tree while `target-merge/` is untracked. This gate passed it with a
    per-process exclude (`GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.excludesFile
    GIT_CONFIG_VALUE_0=scratch/sp1/W1/GATE/excludes`). A `.gitignore` entry is still owed (C1).
  - Commands longer than 10 minutes are moved to the background by the harness (`make metal-gates` took
    about 11 minutes); split them or budget for it.
- **E-W1b-13. P1-M14 is still pending** (E-W1-16 unchanged): no owner results for M1–M4 or macOS 26.
  I2c's fence pattern and I4b's ticketed look-back default wait on it.
- **E-W1b-14. Disk and worktrees at the gate.** 119 GiB free on `/System/Volumes/Data` after the gate runs
  (148 GiB at the first gate). Every item target dir is deleted. `deps/sp1-metal/target-merge` holds
  71 GB. The 26 item worktrees `deps/sp1-wt-*` (about 100 MB each) are all merged and can be removed with
  `git worktree remove` (branches kept). P1-BUILD and P1-PROF have uncommitted W0 instrumentation, saved as
  `scratch/sp1/W0/P1-BUILD/stub-metal-backend.patch` and `scratch/sp1/W0/P1-PROF/instrumentation.patch`, so
  they need `--force`.

## Errata after Wave 2 (2026-11-24)

The W2→W3 gate ran on 2026-11-24 (02:04–03:07 UTC; the evening of 2026-11-23 local time) on `zkminer/metal`
at `92e6b0c70`, the I6 merge. The gate's own commit after it changes docs only. **Verdict: PASS. W3 can
start.** C1 is still **OWNER-BLOCKED** (E-W1b-1): it does not block W3 work, but it must be green before
anything is pushed or shipped. The plan body above is unchanged. Gate logs: `scratch/sp1/W2/GATE/`
(`env.sh` holds the setup). Per-item merge logs: `scratch/sp1/W2/merge-<ID>.log`. Numbers: `BASELINES-SP1.md`
"Wave 2". PARITY rows: `PARITY.md` §1b and §2 "Added at the W2 gate".

**All 12 W2 items are merged; none is unmerged.** G0 `197210d3b` (W1b), I2a `d02d638a2`, I4a `7b5bc230a`,
I3a `267aa802f`, I1 `22a4cd95b`, I2b `96c7cf4d9`, I3b `1dd7bdc93`, I2c `6050d9b17`, I4b `102618041`, I3d
`eed4d928c` (note only; NO-GO), I5 `91e970342`, I6 `92e6b0c70`. Each merge passed its four merge gates.
Table conflicts were regenerated with `gen_kernel_table.py`, never hand-merged.

**Gate bullets, as checked at this gate** (release, `CARGO_TARGET_DIR=target-merge`, memguard running,
Metal runs under exclusive `gpu-run` (16 GiB = 24 GB tier) unless stated)

| Bullet | Verdict | Evidence |
|---|---|---|
| I6 passes: deterministic-grind byte equality, both fixtures, 20 runs | **PASS** | `T2P_DET=1 T2P_REPEAT=20 t2p.sh metal fib` and `… zkop`: 20/20 accepted each, every run's proof bytes asserted equal to `cpu-det/proof.bin`, transcripts equal (43,037 / 42,791 events), repeats identical (`t2p/fib-det20.out`, `zkop-det20.out`) |
| The proof verifies | **PASS** | every det run above verifies. Race mode (first-wins grind) 10/10 per fixture also verifies, and diverges from a CPU golden rerun at the gate only at the first grind: event 569 (fib) and 529 (zkop), `GrindWitness`, `logup_gkr` (`t2p/metal-*-race10.out`) |
| Budget success at the 24 GB tier | **PASS** | `T2P_BUDGET=17179869184` det, 3/3 per fixture, byte-equal (`t2p/*-bud16.out`). The 20-run sets also ran at gpu-run's 16 GiB default. Peaks: 3.41 / 6.86 GiB GPU-resident |
| Clean refusal at 10.7 GiB | **PASS** | `t2p.sh refuse`: budget error ("10.69 GiB … below … 14.00 GiB"), no panic; allocator free 9,341,095,116 B before and after (`t2p/refuse.out`) |
| No P0: nondeterminism beyond the grind | **PASS** | the 20+20 det runs above. `run_stress.sh` 30 reps at all 6 settings (O2 O0 Oz auto-O2 auto-O0 auto-Oz): every family 0/30 differs from rep 0 and from the CPU, `control race` 29/30 at every setting, `r17-index-init` 0/30 (`stress/{a,b}.log`). Device-round GKR (opt-in): 10/10 byte-equal per fixture (`gkr-device/`) |
| No P0: gate failures | **PASS, with recorded non-P0 failures** | Full `cargo test --release -p sp1-gpu-sys` under `gpu-run --light`: 336 passed, 1 failed, 47 ignored, 33 binaries (`logs/sys-tests.log`). The failure is `free_live_blocks` (a 1 GiB allocation over the 2 GiB light budget); it passes under exclusive `gpu-run` (`logs/free-live-blocks.log`). Strict ABI: `metal_kernel_table` 11/11, 333/333 symbols; `metal_policy_arms` 2/2, 67 sites, 67 armed. `make metal-gates` with `SP1_METALLIB` = the cargo-built library, split per setting (`gates/`): selftest, table, ir/audit/lib at O2, Oz, auto-O2, auto-Oz, loops and prod all PASS. prod: 171 modules, 0 findings, byte-identical to the O2 library. O0 and auto-O0: ir_scan A=S=P=I=0 and metal_audit 218 kernels with 0 findings. The `lib` step fails on **one tool false positive**: E-W2-5. **`T3-status.md` rewritten** from a full run at `92e6b0c70`: 580 rows, **485 pass, 1 fail, 22 unported, 72 ignored**. The fail is `test_zerocheck_real_traces`, a pay-per-use timing assertion, not a correctness check (E-W2-6). The 22 unported are PAR1/PAR2/PAR3 tracegen tests |
| No P0: unresolved R17-shape findings | **PASS** | none open. The R17 reproducer is present at O2/auto-O2 (informational), and every R17-shaped family (zerocheck, zerocheck_seq, x1) is 0/30 at every setting |
| No P0: residency / debug failures | **PASS** | one G-VAL run (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1 T2P_DET=1 t2p.sh metal fib` and `… zkop`): both accepted byte-equal; "Metal API/GPU Validation Enabled" printed; no validation message, fault word, or unresolved or non-resident pointer report (`gval/`). The pointer check still does not see pointers inside I2a's `JaggedMle` / `Interactions` structs (PARITY I2a row) |
| (extra) non-Metal behaviour | **PASS (Mac preflight only)** | `c1-preflight.sh --allow-dirty` (only `T3-status.md` modified; `target-merge/` excluded per process): lockfile pass, audit pass (254 files), `cargo check` cuda/hip/sycl pass (`c1-preflight/summary.txt`). The Linux and Windows builds are still OWNER-BLOCKED |

**What changes for W3 and W6**
- **E-W2-1. Deferred W2 acceptance parts, now closed or open.**
  - Closed by the whole-shard det byte equality at this gate: the stage T2′ rows of I1 (commit), I2b
    (GKR transcript), I3b (zerocheck on every chip of both fixtures), I4a and I4b. I2c's
    "G-BX/G-DET on both fixtures" for device rounds is also closed (W2.3).
  - Recorded, not comparable to CUDA's: I2b "Peak GPU-resident (CUDA ~13 GiB)" and I4a "(CUDA ~9 GiB)".
    On Metal at 2^27 the whole zkop shard peaks at 6.86 GiB. In run 0, logup_gkr added 2.11 GiB and
    jagged_sumcheck 0.27 GiB of GPU-resident memory (the pool is reused across phases). CUDA's figures
    are at its own tier.
  - Still open: G-PERF figures exist only per item, on a loaded machine. The 2^28 tier (the Metal tier
    default, E-W1-5) has no shard run yet. **V0/V3 must measure one 2^28 shard** (time, GPU-resident,
    both trace buffers) before sizing the 24 GB tier on it.
- **E-W2-2. Numbers that change W3/W6 sizing** (BASELINES W2.1–W2.3).
  - Core shard STARK on Metal: fib 0.330 s vs 8.94 s CPU (27×); zkop shard 0 0.575 s vs 13.40 s (23×),
    medians, race grind.
  - Derived, not measured: the 22 core shards of `zkop-mix` at this tier would take about 12.7 s of
    serialized core STARK on Metal. M-3 (18.5 s `stark_secs`) then leaves about 6 s for execution,
    tracegen not overlapped, and compress. CPU compress is about 171 s summed (§0.1), so **V4 is the
    critical path**. As V2's row already says, the hybrid cannot score.
  - Host waits: 588 per shard, 444 of them LogUp-GKR host rounds. I2c's device rounds (opt-in) cut this to
    206 and the shard time by 10 % (fib) and 4 % (zkop), byte-equal. The largest phases on zkop are
    LogUp-GKR (164.5 ms) and commit (160.5 ms), then basefold (105.8 ms) and zerocheck (58.6 ms): O4 and
    O5 rank ahead of O3 for zkop.
  - Memory: shard GPU-resident 6.86 GiB (zkop at 2^27), inside the 24 GB tier's 16 GiB budget. The test
    process's `phys_footprint` reaches 12.8 GiB, host memory that grows over the first ~9 runs (E-W2-9).
  - I3d is NO-GO (0.77× zkop, 0.91× fib; cold PSO 114–118 s without archive). O3 should not re-open
    per-chip AOT on time share alone. The corrected hot-chip ceiling is about 1.53×, not 1.3× (I3d
    reviews), but the measured per-chip extension kernels are slower than the interpreter even for the
    hot chips.
- **E-W2-3. New blockers.** No P0. Carried over: C1 OWNER-BLOCKED (E-W1b-1) and P1-M14 pending (E-W2-12).
  These block the I2c default flip and I4b's look-back default on other Macs, not W3 on this M5.
- **E-W2-4. Profile stage attribution.** `profile::set_stage` is process-wide. I6 sets a stage at each of the
  8 phases, so stages no longer leak across phases. Inside a phase, the items' stages (`logup_gkr_circuit`,
  `logup_gkr_sumcheck`, `jagged_eval`, `basefold_*`) still absorb what follows them, and concurrent shard
  provers (V-wave server, O7) overwrite each other's stage and phase records. Per-stage counters are
  valid only for one shard at a time. O1 owns a scoped or per-task stage. The `SP1_METAL_PROFILE` gaps of
  E-W1b-6 (stream destroy, back-pressure, settle waits uncounted) are unchanged; every W2 host-wait figure
  carries that caveat.
- **E-W2-5. G-IR tool false positive at O0 and auto-O0.** `ir_scan --scan-metallib` reports
  `jagged_fold_metadata_kernel` as R17b ("differs from jagged_fold_metadata.ll's copy"). Verified at the
  gate: same instruction count (419 / 311). The only 4 differing instructions are loads and stores of two
  one-element threadgroup arrays (`bid_s`, `previous_sum`) that the metallib linker scalarised
  (`@X.0` for `getelementptr ([1 x i32], @X, 0, 0)`). After folding that form, 0 differences remain
  (`gates/lib-{O0,auto-O0}-r17b-diff.log`, script `GATE/tools/diff_r17b.py`). It is not cross-TU code. I4b
  scanned only its own TUs at O0, so this first showed at the gate. **Owner: the next item that touches
  `tools/metal` (T1 tooling) normalises this form in `norm_inst`, with a control.** Also:
  - The 3 stale `compat.h` entries in `loops_reviewed.txt` (E-W1b-7) are still there.
  - The serial O0 `ir_scan` over all TUs did not finish within 590 s. With `IR_SCAN_JOBS=8` it takes 311 s, so
    run `metal_gates.sh` per setting (`GATES_SETTINGS=<one>`), with `IR_SCAN_JOBS=8` and the O0 steps
    by hand (see `GATE/gates/`).
- **E-W2-6. `test_zerocheck_real_traces` (T3 fail) gets an owner: new item H1f** (W3-parallel, allocator /
  residency owner; not on the W3 critical path). The test asserts pay-per-use: per-shard zerocheck time
  for 5,000 chips at most 1.5× that for 122 chips. It measures 2.37× at this gate, 2.39–3.40× in the I3b
  review. The I3b reviewer measured the cause:
  - the GPU's first read of freshly CPU-written shared buffers, scaling with total buffer bytes
    (1.29 GB), paid once per upload;
  - **not residency commits** (explicit commits change nothing; heap mode is the same);
  - a device-to-device touch after upload removes most of it.

  H1f acceptance: `test_zerocheck_real_traces` 3/3 in a warm process, and a check of whether large trace
  uploads pay the same first-touch cost. Production uploads the bytecode once per process, so this is a
  P1 timing defect, not a P0. **Owner: confirm this classification.**
- **E-W2-7. Test budget classes.** These pass only under exclusive `gpu-run`, not `--light` (2 GiB):
  - sys `free_live_blocks`;
  - basefold `fri::tests::test_basefold` and the PCS stage oracle (about 9.8 GB);
  - shard-prover `test_prove_trusted_evaluations`, jagged-tracegen `test_jagged_tracegen`;
  - zerocheck `test_jagged_mle_eval_*` and `test_zerocheck_real_traces`.

  T3's heavy rerun handles them. Merge gates that run crate lib tests under `--light` must rerun these
  exclusive.
- **E-W2-8. Trace buffer margin on Metal (V3).** zkop shard 0's host traces take 97.2 % of the pinned buffer.
  The Global chip is traced on the host into this buffer on Metal (G0). The **device dense buffer** (same
  length, traces padded to 2^21 columns) is **100 % full** (I6 review). A buffer that is slightly smaller
  passes E-W1b-10's host check and then panics in `generate_jagged_traces` with a slice bound. Neither
  corrupts memory. **V3 must size both buffers** (`element_threshold + 2^21` plus the Global chip's maximum,
  or a smaller executor threshold) before the server takes real shards, and must check the device-buffer
  bound with its own message.
- **E-W2-9. G-MEM gaps that W3 inherits.**
  - `phys_footprint` is recorded per run, not per phase (PLAN §7). The per-phase GPU-resident figure is
    cumulative (it includes the cached pool), so it identifies phases only in run 0.
    `PhaseStats::peak_live_device_bytes` exists, and `metal_phases` should report it.
  - The host `phys_footprint` growth (+1.7 GiB fib, +4.4 GiB zkop over ~9 runs, then flat) is not
    explained. V3/O12 measure it in the server process.
  - Each `metal_phases` mark clones the allocator's phase history under its lock (42–86 µs once 4,096
    entries are held, after about 455 shards). W6 should read only the current phase.
- **E-W2-10. Owner decisions needed.**
  - (a) **I2c device-rounds default.** Metal stays at host rounds. The flip needs P1-M14 on M1–M4 and
    macOS 26. Measured on M5: −10 % (fib) and −4 % (zkop) per shard, byte-equal.
  - (b) **I4b look-back default.** Ticketed (CUDA's) on M5. It is slower than the multi-pass fallback
    above about 16 tiles (945.6 vs 53.7 µs at 2048 tiles), so the owner chooses a threshold or the
    default. The fixture shards stay below the crossover (1160 columns).
  - (c) E-W1b-11 is still unsigned (H1c release-mode `DevPtr`, X2 grind deviations, T2′ `serde`
    dev-dependency, shared-file edits).
  - (d) Ungated fork changes added in W2, which the C1 builds must compile: I5's
    `println!`→`eprintln!` in `basefold/src/encoder.rs`, and I6's `try_core_prover_and_verifier` in
    `prover_components/src/builder.rs` (behaviour-identical).
  - (e) The H1f classification in E-W2-6.

  The only external crate is still `metal` 0.29. I2c added `slop-challenger` as a dev-dependency of
  `sp1-gpu-sys`, a workspace crate (one `Cargo.lock` line).
- **E-W2-11. Hand-offs to W3 items.**
  - V0/V3 use `try_core_prover_and_verifier` for refusals (I6) and read
    `pinned_trace_buffer_high_water()`. V4 reads it on recursion fixtures, where G0 routes the recursion
    chips to the host.
  - V4/V5 reuse T2′ unchanged. The recursion machine needs its own CPU goldens. A det-mode byte-equal
    proof plus a race-mode verify is the acceptance pattern that worked here.
  - Small parity follow-ups (PARITY §2 W2 rows), none blocking:
    - `pad_adj_coop` slot bounds check;
    - the coop 32 KiB threshold taken from the device;
    - the `@sp1-kernel` annotation for I2c's `_device_round` kernels;
    - the `BACKEND == "metal"` guard for `basefold/tests/metal_basefold_pcs.rs`;
    - the I1 note's wording for byte values 256..319;
    - the I2b-found upstream bug (`fix_last_variable_materialized_round` launches a 4-parameter kernel
      with 2 arguments; one-interaction circuits only).
  - E-W1b-5 (free and reallocate on the same stream; `cuda_free_async` on the prover path) was not audited
    across the W2 stage code. The only `cuda_free` found by a review is test-only (`layout_probes.rs`). The
    W6 allocator item audits the shard path.

**Process and environment**
- **E-W2-12. P1-M14 is still pending** (E-W1b-13 unchanged): no owner results for M1–M4 or macOS 26.
- **E-W2-13. Gate commands on this Mac.**
  - E-W1b-12 still applies (`SP1_SKIP_PROGRAM_BUILD=true` plus `prepare_elfs.sh`; `SP1_GPU_BACKEND=none`
    for non-Metal checks).
  - `t2p.sh cpu` **rewrites the golden** under `T2P_FIXTURE_ROOT`. The gate reran CPU references on a copy
    (`T2P_FIXTURE_ROOT=scratch/sp1/W2/GATE/fixtures`). Do the same whenever the stored goldens must stay.
  - A full T3 run needs the 3 `--only` groups (5.1, 2.3 and 2.2 minutes here, including the light and heavy passes) plus `--report-from`.
- **E-W2-14. Disk and worktrees at the gate.**
  - 95 GiB free on `/System/Volumes/Data` after the gate runs. Every W2 item target dir was deleted at its
    merge.
  - `deps/sp1-metal/target-merge` holds 82 GB: `debug/` 40 GB, `release/` 15 GB, `sp1-native-bins/`
    7.5 GB, and the c1-preflight `c1-{cuda,hip,sycl}/` 6.2 GB each.
  - All 37 item worktrees `deps/sp1-wt-*` (the 26 of E-W1b-14, G0 included, plus the 11 W2 I-items) are merged into `zkminer/metal`, and none
    has a target dir. They can be removed with `git worktree remove` (branches kept). P1-BUILD and P1-PROF
    hold uncommitted W0 instrumentation, saved as patches (E-W1b-14), so they need `--force`.

## Errata after Wave 3 (2026-11-24)

The W3→W4 gate ran on 2026-11-24 (13:04–13:45 UTC; 06:04–06:45 local) on `zkminer/metal` at `90504778c`,
the V4 merge. The gate's own commit after it changes docs only. PLAN §6 states no W3→W4 gate, so the gate
used these bullets: the Metal server builds and runs on macOS; a `zkop-mix` compressed proof with core,
compress, shrink and wrap on Metal verifies and is byte-equal in deterministic-grind mode; a Groth16 proof
verifies; V3's sizing table is published; V7 and SEC1 have no open blocker or major finding; no open P0.
**Verdict: NOT PASSED.** Two bullets fail because V5 is not merged, and V7 and SEC1 did not run. Every check
that could run on the merged tree passed. The partial W4 start in E-W3-6 is possible. The plan body above is
unchanged. Gate logs: `scratch/sp1/W3/GATE/` (`env.sh` holds the setup, `GATE.log` the index). Per-item
merge logs: `scratch/sp1/W3/merge-<ID>.log`. Numbers: `BASELINES-SP1.md` "Wave 3" and "E2E". PARITY rows:
`PARITY.md` §1b (H1f, V4, T1b) and §2 "Added at the W3 gate".

**Merged (7 of 11):** H1f `566710c9a`, T1b `750fcd154`, V0 `e59da461f`, V2 `6ab801f97`, V6 `7e41192e5`,
V3 `6de41a101`, V4 `90504778c`. Each merge passed its four merge gates. No kernel, `kernels/table.rs` or
`EXPECTED` change was needed (273 getters). The one conflict, in `BASELINES-SP1.md` at V4, was resolved by
keeping both sections.

**Not merged (4):**
- **V5** (shrink + wrap STARK on Metal; branch `sp1metal/V5` at `9da4c4f79`, 3 review rounds). One major
  finding remains, a G-REG failure. The branch adds two `sys::BACKEND` comparisons without the H3
  citation `Metal arm (docs/metal-port/PLAN.md H3`:
  - `server/src/main.rs:81` (`restart_without_malloc_large_cache`, fix round 2);
  - `shard_prover/src/prover.rs:156` (the `idle_trace_buffers::register` guard, fix round 1).

  As a result `sp1-gpu-sys` `tests/metal_policy_arms.rs` fails on the branch ("77 sites, 75 armed"). On
  `zkminer/metal` it passes (74/74 at this gate). The fix is two comment lines. By V5's own (unmerged)
  record, the functional acceptance otherwise holds: shrink, wrap and chained shrink-wrap byte-equal to
  the CPU in det mode (20/20 per fixture), and a server Groth16 with the Metal wrap that verifies in
  26.4–27.7 s client for zkop-mix(200).
- **V7, SEC1, V8:** not started, because they depend on V5 (PLAN §6).

**Gate bullets, as checked at this gate** (release, `CARGO_TARGET_DIR=target-merge`, memguard running)

| Bullet | Verdict | Evidence |
|---|---|---|
| `sp1-gpu-server-metal` builds and runs on macOS | **PASS** | release server current at `90504778c` (`logs/build-server.log`). 4 server processes at this gate, 3 at the 24 GB tier and 1 at the 32-48 GB tier; all started, ran Setup and proved (`e2e/`) |
| `zkop-mix` compressed proof (core, compress, shrink, wrap on Metal) verifies, byte-equal in det mode | **FAIL (partial)** | **Core + compress on Metal: PASS.** Through the server, zkop-mix(3202) gave 4+2 compressed proofs and zkop-mix(200) the T2′ runs; all verify. T2′ det: whole compressed proof byte-equal to `compress-cpu-det` for zkop and fib (3/3 each); lift 3/3; core shard 5/5 per fixture; race 2/2 verify; 16 GiB budget 2/2 byte-equal (`t2p/`). **Shrink + wrap on Metal: not on the merged tree** (V5) |
| A Groth16 proof verifies | **PASS (hybrid only)** | V2's hybrid E2E (Metal core, CPU compress/shrink/wrap, gnark CPU): 108.756 s client, node verifier accepts, 356-byte seal accepted, altered seal and public values rejected (`e2e/groth16-hybrid.log`). A Groth16 with the Metal wrap exists only on the V5 branch |
| V3 sizing table published | **PASS, with a correction** | `BASELINES` "W3 V3", `metal_tier.rs`, PARITY V3 rows. The 32-48 GB tier row is core-only. A compressed proof at that tier was SIGKILLed at this gate (E-W3-2) |
| V7 and SEC1 have no open blocker or major finding | **FAIL (not run)** | both depend on V5 |
| No open P0 | **PASS** | No nondeterminism beyond the grind: all det runs above byte-equal, repeats identical. **No gate failures:** <br>– `sp1-gpu-sys` under `--light`: 337 pass, 1 fail, 50 ignored. The fail is `free_live_blocks`, which is over the light budget and passes exclusive.<br>– Strict ABI 333/333 symbols; H3 scan 74/74 sites armed.<br>– `make metal-gates` split per setting with `SP1_METALLIB`: verdict PASS, every step of the six settings plus loops and prod, all at `90504778c` in one sequence. E-W2-5's `lib-O0` false positive is gone after T1b.<br>– `T3-status.md` rewritten from a full run: 600 rows, 498 pass, 0 fail, 22 unported, 80 ignored.<br>**G-VAL:** core fib, core zkop and compressed fib under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` were all accepted byte-equal, with no validation message, fault word or pointer report (`gval/`). **G-BUD:** clean refusal at 10.7 GiB from both the core prover and the worker builder |
| (extra) non-Metal behaviour | **PASS (Mac preflight only)** | `c1-preflight.sh --allow-dirty` (only the gate's doc edits; `target-merge/` excluded): lockfile pass, audit pass (279 files), `cargo check` cuda/hip/sycl pass (`c1-preflight/summary.txt`). Each merge also ran `SP1_GPU_BACKEND=none` and x86_64-linux checks, except sp1-cuda, sp1-gpu-server and sp1-gpu-prover, which need ring's C cross compiler. Linux and Windows builds are still OWNER-BLOCKED |

**What changes for W4, W5 and W6**
- **E-W3-1. Headline E2E figures** (BASELINES "E2E"; the server's client time, not the worker's
  `stark_secs`):
  - zkop-mix(3202) compressed through the server at the 24 GB tier: **23.340 s** median of runs 1–3
    (23.27–23.37 s; run 0 23.45 s). That is **2.14 M c/s**, derived as 50,007,139 / median.
  - Against the CPU's 441.4 s this is **18.9×**. M-1 is met and M-2 exceeded. **M-3 is at 79 %**, 4.84 s
    short of 18.5 s.
  - GPU-resident peak 12.82 GiB; server `phys_footprint` 16.38 → 16.90 GiB over 4 proofs.
  - Server start + Setup 4.40–4.68 s.
  - Load average 3–8, so not a quiet machine.
- **E-W3-2. New blocker for ZS3/ZS12: the 32-48 GB tier fails the scoring input under memguard.**
  - What happened: at the `--budget 24G` stand-in for this Mac's own tier (2^28 threshold), run 0 of the
    compressed zkop-mix(3202) proof took 26.885 s, including a 5.1 s SIGSTOP. Run 1 was SIGSTOPped again
    and then SIGKILLed.
  - Memory: GPU-resident 20.50 GiB; `phys_footprint` 24.51 GiB after run 0 and 25.14 GiB at the kill.
    V3 sized the tier on core-only proofs (18.81 / 24.40 GiB). Compress adds about 1.7 GiB GPU-resident.
  - The 2^28 setting is not shown to be faster. The 2^27 setting completes the same input in 23.3 s and
    stays at 16.9 GiB. **Owner decision (a) below.**
- **E-W3-3. Where the time goes** (BASELINES "E2E" per-phase table). The proof is a serialized chain of
  22 `ProveShard` tasks, each a core shard plus its lift. They take 1.04–1.05 s on average, 23.05 s in
  all. The idle gaps between them are 0.01 s. Execution and the 7 compose tasks run alongside the chain;
  only a 0.34 s tail is left after it. So W6 ranks:
  - (i) O7 / overlap of the core and lift work (one core worker today);
  - (ii) the lift itself: 0.38 s, about 37 % of each task; O11, normalize setup per shard;
  - (iii) the core shard stages: LogUp-GKR, commit, basefold (E-W2-2).

  Compose is not on the critical path at this input.
- **E-W3-4. Errata closed in W3.**
  - E-W2-1: the 2^28 shard was measured (V3).
  - E-W2-5: closed by T1b's fold. `lib-O0` and `lib-auto-O0` PASS at this gate.
  - E-W2-6: closed by H1f, with a test-side fix (T3 0 fail). The owner still has to confirm the
    classification, decision (e).
  - E-W2-8: both buffers are sized and the device-dense bound has its own message (V3).
  - E-W2-9: partly. `SP1_METAL_MEM_SAMPLE_MS` gives time-resolved `phys_footprint`. `metal_phases` still
    does not report the per-phase `peak_live_device_bytes`. Host growth is attributed to libmalloc's
    large-block cache (V3); V5's unmerged `MallocLargeCache=0` re-exec flattens it in V5's runs.
- **E-W3-5. Numbers that change W5.**
  - Hybrid Groth16 at this gate: 108.8 s client for zkop-mix(200). The CPU wrap STARK is most of it.
  - With V5's Metal wrap (unmerged): 26.4–27.7 s, of which gnark proving is about 14.3 s. gnark is
    therefore the larger part of the wrap time once V5 lands, which is the B-wave's case.
  - V6: releasing the pools before gnark lowers the group peak, but it does not change `GOMEMLIMIT`,
    because the footprint drops asynchronously (PARITY §2 W3 row). B5 must not count on it.
- **E-W3-6. W4 can start in part.**
  - Can start, because they need only V0, V4 or P1-ELF: ZS1, ZS2, ZS5, ZS8, KS1 and ZS9. ZS4 needs V4
    (merged) and ZS3.
  - Waiting: ZS3 waits for decision (a). ZS12 and ZS10 wait for V5 and V8. ZS6/ZS7 follow ZS5.
- **E-W3-7. Review findings carried, not blocking.** PARITY §2 "Added at the W3 gate" has the
  parity-relevant ones. The rest:
  - **T1b:** `metal_gates.sh` status files carry no revision, so a reused LOG dir can combine PASS lines
    from different commits, or keep a PASS from a killed rerun. At this gate every step ran once, in one
    sequence, at one clean commit (`gates/env.log`).
  - **T1b:** ir-O0 takes 307–431 s against the 590 s per-command limit and cannot be split further. The
    fix is to memoise `reach_blocks` or skip tier Z (T1 tooling).
  - **T1b:** the one-element fold does not cover `struct[1]` threadgroup arrays.
  - **V0 / V3:** the server and prover crates are not cross-checked for Linux here (ring); C1 covers them.
  - **V4:** the server test ran on a binary built at the merge base. The gate reran it on `90504778c`
    (E-W3-1).
  - **V6:** the cold `--prepare` time depends on the page cache: 8.7–9.6 s warm cache, 21.5 s in a
    review run.
  - **H1f:** the wake-up figures in its note are about 20 % low (10.6 vs 8 ms per resident GiB).
  - **H1f:** effect (B), after 70 ms idle, is intermittent and not characterised. W6 should not rank
    overlap work on it.

**New blockers**
- **E-W3-8.** The blockers:
  - V5's G-REG fix (two comments), then the re-merge, then V7, SEC1 and V8 (the W3 remainder).
  - E-W3-2, the 32-48 GB tier sizing (ZS3/ZS12).
  - C1 is still OWNER-BLOCKED (E-W1b-1). It must be green before anything is pushed or shipped.
  - P1-M14 is still pending (E-W2-12).

  No P0.

**Owner decisions needed**
- **E-W3-9.**
  - **(a) Tier on 36 GB Macs.** Options:
    - keep the 32-48 GB tier at 2^28 and accept memguard's line as a dev-only limit (the product has no
      memguard, but ZS2's self-cap must allow ≥ 25.2 GiB);
    - move 32-48 GB budgets to the 2^27 settings, which are measured at 23.3 s and 16.9 GiB;
    - lower the recursion pool at 2^28.

    The gate's evidence favours 2^27 until 2^28 has a measured, unpaused compressed figure.
  - **(b) Running V5's fix round 3 and re-merging it** before W4 work that needs the full path, with V7,
    SEC1 and V8 after it.
  - **(c) Partial W4 start** per E-W3-6, in parallel with (b).
  - **(d) The canonical T2′ fixture root (`~/zkminer/fixtures/sp1/t2p`) already holds V5's shrink and wrap
    goldens and its `README.md` / `restore.sh` edits, from an unmerged item.** V5 reports that the earlier
    goldens compared equal and were not touched. Accept, or restore them from V5's scratch copy.
  - **(e) Carried:**
    - the H1f/E-W2-6 classification and test-side fix (E-W2-10 e);
    - the I2c device-rounds and I4b look-back defaults (E-W2-10 a, b);
    - the unsigned E-W1b-11 items;
    - the ungated W2 fork changes (E-W2-10 d);
    - V2's macOS host-memory behaviour change for CPU-only processes (PARITY V2 row).
  - **(f) Whether M-3 is still the bar.** Today 2.14 M c/s gives a blended Mac score of
    sqrt(2.14 × 2.72) ≈ 2.41 M zkOP/s against 2.72 for RISC Zero alone (PLAN §8 analysis, derived). This
    is the input to the ship decision after W6.

**Process and environment**
- **E-W3-10. Gate commands on this Mac.**
  - The zsh tool shell does not word-split `$VAR` (`make $M` and `t2p.sh $c` failed at first). Run the
    gate scripts under bash (`GATE/tools/gates.sh`) or use `${=c}`.
  - c1-preflight treats the untracked `target-merge/` as part of the tree. The gate added `/target-merge/`
    to `.git/info/exclude` for the run and then restored the file.
  - The E2E runner is `GATE/tools/e2e.sh`. The test binaries live under `target-merge/release/build/*/out/`.
- **E-W3-11. Disk and worktrees.**
  - 51 GiB free on `/System/Volumes/Data` before the commit.
  - `target-merge` holds 90 GB.
  - 45 item worktrees `deps/sp1-wt-*`. 44 are merged into `zkminer/metal` and have no target dir: the 37
    of E-W2-14 plus H1f, T1b, V0, V2, V3, V4 and V6. They can be removed with `git worktree remove`,
    branches kept; P1-BUILD and P1-PROF need `--force` (E-W1b-14).
  - `deps/sp1-wt-V5` is unmerged. It holds a 34 GB `target/`, which can be deleted to free disk if needed
    (rebuildable) but is useful for V5's fix round 3. Keep that worktree until V5 merges.

## Errata after Wave 3b (2026-11-24)

The W3→W4 gate was re-run on 2026-11-24 (16:56–17:38 UTC; 09:56–10:38 local) on `zkminer/metal` at
`c268e0b45`, the V8 merge, after the W3b continuation. The gate's commit after it changes docs only. The
first gate run ("Errata after Wave 3", at `90504778c`) is unchanged; this section supersedes its verdict.
PLAN §6 still states no W3→W4 gate, so the same bullets were used. **Verdict: PASSED.** Every bullet passes
on the merged tree. The owner decisions below are carried, and none of them blocks the start of W4. The
plan body above is unchanged. Gate logs: `scratch/sp1/W3/GATE-3b/` (`env.sh` holds the setup, `GATE.log`
the index). Per-item merge logs: `scratch/sp1/W3/merge-<ID>.log`. Numbers: `BASELINES-SP1.md` "W3b gate".
PARITY rows: `PARITY.md` §1b (V5, V7, SEC1, V8) and §2 "Added at the W3b gate".

**Merged (11 of 11).** The 7 of the first run, plus:
- V5 `05dee0086` (fix rounds 4–6 after the first gate);
- SEC1 `651af424b`;
- V7 `47d2051a4`;
- V8 `c268e0b45`.

Each merge passed its four merge gates. No kernel, `kernels/table.rs` or `EXPECTED` change (273 getters
declared, 177 live). No merge conflict. **Unmerged: none.**

**Gate bullets** (release, `CARGO_TARGET_DIR=target-merge`, memguard running)

| Bullet | Verdict | Evidence |
|---|---|---|
| `sp1-gpu-server-metal` builds and runs on macOS | **PASS** | release server rebuilt at `c268e0b45` (`logs/build-server.log`). 3 server processes at this gate, all started, ran Setup and proved (`e2e/`) |
| `zkop-mix` compressed proof (core, compress, shrink, wrap on Metal) verifies, byte-equal in det mode | **PASS** | Through the server, worker protocol: 9 + 3 scored zkop-mix(3202) compressed proofs and 4 warm-ups, all verified. T2′ det: core shard 2/2 per fixture byte-equal to `cpu-det`; whole compressed proof 2/2 byte-equal to `compress-cpu-det` (zkop, fib); **chained shrink-wrap 2/2 byte-equal to `shrinkwrap-cpu-det` (zkop, fib)**; wrap shard 2/2 (zkop); repeats identical; race shrink-wrap verifies (`t2p/`). The det shrink-wrap fixture is zkop-mix(200), not 3202 |
| A Groth16 proof verifies | **PASS** | V5's `metal_wrap.rs` (Metal core, compress, shrink and wrap; gnark CPU helper), zkop-mix(200), 16 GiB: 2/2 Groth16 proofs verify with the node verifier, 356-byte seal accepted, altered seal and public values rejected, Metal wrap asserted each run; 27.27 / 26.57 s client (`e2e/g16-srv16-2.log`) |
| V3 sizing table published | **PASS, correction still open** | `BASELINES` "W3 V3", `metal_tier.rs`. E-W3-2 stands and V8 confirmed it at the real 28.08 GiB budget (2^28 default SIGKILLed 3/3). Owner decision (a) |
| V7 and SEC1 have no open blocker or major finding | **PASS** | V7: "No blocker and no major finding". SEC1: two majors (S1 lock-file hard links, S2 socket peer), **both fixed** with tests on the merged tree. Only minors remain open (E-W3b-5) |
| No open P0 | **PASS** | No nondeterminism beyond the grind: every det run above byte-equal, repeats identical. **Tests:**<br>– `sp1-gpu-sys` under `--light`: 341 pass, 1 fail, 50 ignored. The fail is `free_live_blocks` again, over the light budget; it passes exclusive.<br>– Strict ABI 333/333; H3 scan **78/78** sites armed (V5's G-REG finding is fixed).<br>– `make metal-gates` split per setting with `SP1_METALLIB`: verdict PASS at `c268e0b45` (E-W3b-8 on the step order).<br>– `T3-status.md` rewritten from a full run: 614 rows, 506 pass, 0 fail, 22 unported, 86 ignored.<br>**G-VAL:** chained shrink-wrap fib (det) under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`: accepted byte-equal, with no validation message, fault word or pointer report (`gval/`). **G-BUD:** the worker builder refuses cleanly at 10.7 GiB |
| (extra) non-Metal behaviour | **PASS (Mac preflight only)** | `c1-preflight.sh --allow-dirty` (only the gate's doc edits; `target-merge/` excluded): lockfile pass, audit pass (291 files), `cargo check` cuda/hip/sycl pass, sp1-sdk now in the set (`c1-preflight/summary.txt`). Linux cross check of sp1-gpu-sys and gnark-ffi pass. Linux and Windows builds are still OWNER-BLOCKED |

**What changes for W4, W5 and W6**
- **E-W3b-1. Headline E2E figures** (BASELINES "W3b gate"; the worker's `stark_secs` protocol through
  V8's test, not the zk-miner worker itself; load 3–14, not a quiet machine):
  - **24 GB tier (16 GiB, 2^27):** `stark_secs` median **23.547 s** (the 3 measurements' medians 23.522,
    23.547, 23.590; 9 scored runs 23.488–23.646 s). That is **2.124 M c/s**, **18.7×** the CPU's
    441.4 s, **78.6 % of M-3** (5.05 s short). V8's headline was 23.62 s.
  - **36 GB budget (28.08 GiB) with the 2^27 full 24 GB-tier settings:** **22.425 s** (22.40–22.58),
    **2.230 M c/s**, 19.7×, 82.5 % of M-3. V8: 22.51–22.55 s.
  - Memory: GPU-resident peak **12.86 GiB** / **13.74 GiB**; server `phys_footprint` lifetime max
    **15.23 GiB** / **16.03 GiB** (flat at 14.49 GiB between proofs at the 24 GB tier; the first gate's
    16.90 GiB creep is gone with V5's `MallocLargeCache=0`). memguard took no action.
  - Start: client build 1.0 s, first setup 3.9 s, warm-up zkop-mix(200) 2.93–2.96 s, warm shader cache.
    V8's cold-PSO figures (first setup 28.5–31.5 s) were not rerun.
  - Blended Mac score by the PLAN §8 rule (derived): 2.40 M zkOP/s at the 24 GB tier, 2.46 M at 36 GB with
    2^27, against 2.72 M for RISC Zero alone.
- **E-W3b-2. Numbers that change W5.** Groth16 with the Metal wrap, zkop-mix(200), 16 GiB budget:
  - 26.57–27.27 s client, of which compressed 2.94–2.96 s; wrap time (Groth16 − compressed) 23.6–24.3 s,
    derived.
  - The gnark helper phase is 16.8–17.0 s by V5's `gnark_all.py`. gnark is the larger part of the wrap
    time, which is W5's case.
  - The release before gnark takes GPU-resident 10.5 → 4.3 GiB in under 1 ms. Server footprint after each
    Groth16 is 5.1–5.2 GiB; the group peak (server + helper) is 18.1–18.2 GiB (V5 at 24 GiB: 20.68 GiB).
  - B5 must still not count on the release for `GOMEMLIMIT` (PARITY §2 W3 row, V6).
- **E-W3b-3. Numbers that change W6.** The ranking of E-W3-3 stands (V8's per-phase table: core part
  15.2 s, lift part 8.0 s of the 22-task chain). Host waits per scored proof are unchanged at 26,508,
  73 % of them LogUp-GKR host rounds: I2c's device rounds are the measured lever for the count. Read V8's
  `commit` figure (5.26 s over 50 waits) as the host waiting for commit's GPU work, not as round-trip
  overhead (V8 review). The 2^27 settings ran about 1.1 s faster at the 28.08 GiB budget than at 16 GiB,
  at this gate (22.43 vs 23.55 s) as in V8 (22.53 vs 23.62 s). That is still not an interleaved A/B, so
  the cause (less pool eviction) is not established.
- **E-W3b-4. W4 can start in full**, except ZS3 and what waits on it:
  - Can start: ZS1, ZS2, ZS5, ZS8, KS1, ZS9 (as in E-W3-6), and now ZS12's and ZS10's V5/V8
    dependencies are met. ZS6/ZS7 follow ZS5.
  - Waiting: ZS3 waits for decision (a). ZS4, ZS11 and ZS12 need ZS3. ZS10 needs every ZS item.
  - ZS3 sizing inputs: 24 GB tier 12.86 GiB GPU-resident, 15.23 GiB footprint, Groth16 group peak 18.2 GiB
    at 16 GiB; 36 GB with 2^27 13.74 / 16.03 GiB; V5's 24 GiB Groth16 group peak 20.68 GiB.
- **E-W3b-5. Review findings carried, not blocking.** PARITY §2 "Added at the W3b gate" has the
  parity-relevant ones. The rest, by hand-off:
  - **SEC1 → H1a/H1c, ZS9/ZS2, ZS8.**
    - `cudaHostUnregister` after a device failure returns success while blits may still write the
      caller's pages.
    - Quarantined bytes are counted as released, so `resident_bytes` reads low.
    - A server that keeps running after a sticky error holds every block it frees (S6 → ZS9/ZS2:
      restart or exit).
    - One planted slot file disables the whole final-wrap queue (ZS8).
    - The S1 write-up understates the pre-fix impact: the old `fchmod(0o666)` also made the victim file
      world-writable. The fix covers it.
  - **V5 → V8/ZS12, PAR8, C1.**
    - Cache-off's cost at the 40 GiB+ tiers is extrapolated from the 16 GiB A/B, not measured.
    - `start-probes.log` shows the previous round's commit stamp (the server was built before the commit).
    - Plain clippy on sp1-gpu-server fails on upstream's `clippy::uninit_vec` in
      `plonk/src/prover.rs:3102` (upstream `9a0de7462`, not V5's change). Item gates ran clippy with
      `-A clippy::uninit_vec`, and notes must say so.
    - The server binary does not link with `SP1_GPU_BACKEND=none` on macOS, as upstream.
  - **V7 → owner (e), test hygiene.**
    - M1: four upstream-crate changes are gated macOS only, not macOS + Metal. The `/private/tmp` queue
      dir is new to E-W3-9 (e).
    - The idle-trace-buffer unit test fails if another test in the binary calls the process-global
      `release()`.
    - V7's file table leaves out several in-range files (all gated, read by the reviewer).
    - The zerocheck cross check is not recorded.
    - The 4.66 GiB G-MEM figure is not the 5.88 GiB plateau.
  - **V8 → ZS4/ZS10, W6.**
    - The 23.62 s headline is a selected low-load subset; this gate's 23.55 s from one process supports it.
    - The warm-up's idle gap includes the GPU Setup, so it does not show that H1f's wake-up is paid there.
    - The 2^28 GPU-resident peak rose about 3 GiB over the first gate (persistent shrink/wrap keys). No
      2^28 run was made with `SP1_SHRINK_PERSISTENT_PK=0 SP1_WRAP_PERSISTENT_PK=0`; that run bears on (a).
    - Cold start and per-phase were measured at the 24 GB tier only.
    - The test scores zkop-mix alone, not after the worker's canary, warm-up spec and Groth16 suite.
    - It aborts (double panic in `SessionKey::drop`) instead of failing when a proof fails.
    - The client's footprint is not measured.
  - **Gate:** `free_live_blocks` keeps failing in the light suite run. It belongs to the exclusive class
    (E-W2-7) but is not marked as such, so every gate has to rerun it by hand.

**New blockers**
- **E-W3b-6.** None from W3. Still open:
  - E-W3-2, the 32-48 GB tier at 2^28 (ZS3/ZS12, decision (a));
  - C1 is OWNER-BLOCKED (E-W1b-1). It must be green before anything is pushed or shipped;
  - P1-M14 is pending (E-W2-12).

  No P0.

**Owner decisions needed**
- **E-W3b-7.**
  - **(a) Tier on 36 GB Macs (E-W3-9 a), now with V8's evidence.** At this Mac's 28.08 GiB budget the 2^28
    default never completed the scoring input under memguard (3/3 killed). The 2^27 full 24 GB-tier
    settings completed in 6 of 6 processes (V8 5, this gate 1) at 22.4–22.6 s in the low-load processes and a 15.8–16.1 GiB footprint.
    2^28 is faster (17.6–17.7 s, above M-3) only when it survives, at a 25.5–26.2 GiB footprint, and no
    2^28 run without the persistent shrink/wrap keys exists. The evidence favours option 2 (2^27 on 32-48 GB
    budgets) for ZS3, with a 2^28 retry without the persistent keys as a W6 item.
  - **(b) The T2′ fixture root (E-W3-9 d).** V5 is merged now, and its shrink and wrap goldens in
    `~/zkminer/fixtures/sp1/t2p` were matched byte for byte at this gate (on a copy). Accepting them is the
    remaining step.
  - **(c) Whether M-3 is still the bar (E-W3-9 f):** 2.12–2.23 M c/s today; blended 2.40–2.46 M zkOP/s
    against 2.72 for RISC Zero alone.
  - **(d) PAR8:** cache-off (`MallocLargeCache=0`) is the default on every Metal tier at +50 ms per
    compressed proof at 16 GiB; its cost at 40 GiB+ is not measured.
  - **(e) Carried from E-W3-9 (e),** plus V7's M1 queue directory: the H1f/E-W2-6 classification, the I2c
    and I4b defaults, the unsigned E-W1b-11 items, the ungated W2 fork changes, V2's macOS host-memory
    change for CPU-only processes, and the four macOS-only (not macOS + Metal) upstream-crate changes.
  - **(f) Upstream report of SEC1's S2** (the socket-peer issue also exists on Linux): the owner's call.
  - **(g) C1's Linux and Windows builds** (OWNER-BLOCKED) before any push.

**Process and environment**
- **E-W3b-8. Gate commands on this Mac.**
  - `make metal-gates-setting S=O0` split: run `STEPS=ir` **before** `STEPS="audit lib"`, because audit and
    lib read `ir/<setting>`. In the other order audit fails with "no such file: …/ir/O0". A rerun's PASS
    then replaces the FAIL in `status/`, so the final summary does not show the first failure (the T1b
    status-file gap of E-W3-7).
  - zsh does not word-split `set -- $c` either (E-W3-10). Gate wrappers are bash:
    `GATE-3b/tools/{bench,g16,t2p,gates,e2e}.sh`.
  - c1-preflight still needs `/target-merge/` in `info/exclude` for the run. The gate added it and
    restored the file.
- **E-W3b-9. Disk and worktrees.**
  - 54 GiB free on `/System/Volumes/Data` before the commit.
  - `target-merge` holds 100 GB: `debug/` 41 GB, `release/` 26 GB, `sp1-native-bins/` 8.4 GB,
    `c1-{cuda,hip,sycl}/` 7.4 GB each, `x86_64-unknown-linux-gnu/` 1.9 GB.
  - 48 item worktrees `deps/sp1-wt-*`. All are merged into `zkminer/metal`, and none has a `target/`. They
    can be removed with `git worktree remove` (branches kept). P1-BUILD and P1-PROF need `--force`
    (E-W1b-14). V5's worktree is no longer needed for a fix round.
  - Stale reviewer target dirs in scratch: `scratch/sp1/W1/F3/review-spec-r1/target` (2.5 GB), plus two
    of 0.5 MB under `W1/X5` and `W1/K1`.

## Errata after Wave 4 (2026-11-24)

The W4→W5 gate ran on 2026-11-24, 20:00–20:20 local (03:00–03:20 UTC on 2026-11-25). It checked two trees:
- zk-miner `sp1-metal-int` at `70e25b4`;
- this fork at `bf7fa259a` (the Z0 merge).

PLAN §6 states no W4→W5 gate, so the workflow's bullets were used. **Verdict: NOT PASSED.** The plan body
above is unchanged.

The full report is zk-miner `docs/metal-port-notes/SP1-W4-GATE.md`, with logs in `scratch/sp1/W4/GATE/`.
Per-item merge logs are in `scratch/sp1/W4/merge-<ID>.log`.

- **E-W4-1. Merged (9 of 14).**
  - In zk-miner: ZS1 `5b399a1`, ZS8 `c4443ad`, ZS5 `94303d6`, KS1 `18f90eb`, ZS2 `b9f6276`, ZS6 `a1684a1`,
    ZS9 `a6c34aa`, ZS7 `70e25b4`.
  - In this fork: Z0 `bf7fa259a`, the 2^28 row with a 4 GiB allocator cache cap and no persistent
    shrink/wrap keys, plus the `SP1_METAL_TIER_SETTINGS` override.
- **E-W4-2. Unmerged (5 of 14).**
  - **ZS3** (`sp1int/ZS3` @ `edd155a`) failed review after 3 rounds, with one major finding still open.
    - The 2^27 server+helper admission figure is 19.50 GiB.
    - At 2^27 and a 28.08 GiB budget, the reviewer measured 19.65, 19.84 and 20.01 GiB.
    - The reserve shrinks to about 2.5 GiB at the boundary.
    - Fix: at least 20.25 GiB, sized from the Groth16 phase.
  - **ZS3d, ZS4 and ZS12** were skipped (they need ZS3). So were **ZS11** (needs ZS3 and ZS3d) and **ZS10**
    (needs all ZS items). The owner's tier-selection decision of 2026-11-24 (zk-miner chooses 2^27 or 2^28
    from available memory and adapts between proofs) is therefore not implemented yet.
- **E-W4-3. Gate bullets.**
  - **PASS:**
    - discovery and server start;
    - a real `zkminer benchmark` matching V8;
    - the orphan reaper (unit test 55/0; the real-binary kill -9 case is from ZS9's review);
    - the kit's SP1 test (44/44, with the real worker and a server built at this gate);
    - Linux and Windows type-checks, with the CI skip lines kept;
    - the kill switch defaults OFF;
    - no open P0.
  - **FAIL:**
    - start-time tier choice from available memory (ZS3);
    - runtime adaptation with the memory-hog test (ZS3d);
    - coexistence with the RISC Zero Metal worker (ZS11).
  - **PARTIAL:** the refusal below 24 GB. The server refuses cleanly at Setup ("below the SP1 Metal
    prover's minimum of 14.00 GiB ... 24 GB or more is required", no panic). zk-miner does not decline at
    the handshake (ZS3/ZS12).
- **E-W4-4. Numbers** (measured at this gate; one process, load 3.9, memguard took no action).
  - Real `zkminer benchmark`, SP1 on Metal. The server chose 2^27 "24 GB" from a 22.00 GiB budget (the
    gpu-run SP1 ceiling, not zk-miner's choice).
  - **zkop-mix(3202) `stark_secs` 23.65 / 23.67 / 23.68 s, median 23.67 s = 2.113 M c/s, 2.11 MzkOP/s.**
    That is within 0.5 % of V8's 23.62 s headline (24 GB tier) and of W3b's 23.547 s.
  - Groth16 wrap 24.76 s, measured on chacha-mix by difference.
  - sha256-chain 91.70 s (2.32 M c/s), chacha-mix 16.08 s (2.13 M c/s).
  - Device table memory 17.6 GB. Summed `ps` RSS peak 18.18 GiB (RSS, not `phys_footprint`).
  - Release server built at `bf7fa259a` with Rust 1.97.1 (ZS7's pin). This is the first gate benchmark
    with a 1.97.1 server, and it matches the 1.100.0 W3 figures.
- **E-W4-5. Owner hardware outstanding.**
  - 16 GB Macs, for the handshake refusal (ZS12).
  - M1–M4 at 24 GB and an M4 Pro (measured `recommendedMaxWorkingSetSize`).
  - A 32 GB Mac (Z0's owner steps).
  - macOS 26.
  - A clean second user for the kit install.
  - The real Groth16 download through `install.sh --with-sp1-groth16`, and `macos-smoke.sh --sp1` with a
    proof.
  - Linux and Windows builds (C1 OWNER-BLOCKED).
- **E-W4-6. Owner decisions needed.**
  - **(a) KS1 ship decision (D5).** Keep it OFF at least until ZS3, ZS3d and ZS11 land.
  - **(b) ZS3's 2^27 admission figure.** Take the reviewer's 20.25 GiB, or accept a reserve that shrinks
    at the boundary.
  - **(c) Z0's deviation from the wording "smaller recursion pool".** Z0 capped the allocator cache
    instead; 1 worker measured the same memory as 2.
  - **(d) A forced `2^28` below a 24 GiB budget.** The server accepts it today. Decide whether the server
    should refuse it, or zk-miner's admission alone is the guard.
- **E-W4-7. Next.** ZS3 fix round 4, then ZS3d, ZS4, ZS11, ZS12 and ZS10, then re-run this gate. W5 (Metal
  Groth16) does not depend on ZS3 and could start in parallel, at the owner's call.
- **E-W4-8. Disk.**
  - 36 GiB free on `/System/Volumes/Data` after the gate.
  - Deletable in zk-miner:
    - the merged item worktrees `zk-miner-wt-sp1-{ZS1,ZS2,ZS5,ZS6,ZS7,ZS8,ZS9,KS1}`;
    - `scratch/sp1/W4/ZS9/r1` (9.4 GB).
  - Deletable in this fork:
    - `target-merge/debug` (25 GB);
    - the 49 merged `deps/sp1-wt-*` worktrees.
  - Keep `zk-miner-wt-sp1-ZS3` (13 GB target) for its fix round.

### W4b: gate re-run after the W4b continuation (2026-11-25)

The W4→W5 gate was re-run on 2026-11-25, 06:29–07:15 local (13:29–14:15 UTC). It checked two trees:
- zk-miner `sp1-metal-int` at `225f46a` (the ZS10 merge);
- this fork at `1d1baac0b` (code as of the Z0 merge `bf7fa259a`).

The workflow's bullets were used again. **Verdict: PASSED, with two open majors (F1, G1) that keep KS1
OFF.** The plan body and E-W4-1..8 above are unchanged.

The full report is the "W4b" section of zk-miner `docs/metal-port-notes/SP1-W4-GATE.md`. Logs are in
`scratch/sp1/W4/GATE/W4b/`.

- **E-W4b-1. Merged (14 of 14). Nothing is unmerged.**
  - In zk-miner, merged since the first gate:
    - ZS3 `e38fa6d` (the 2^27 figure raised to 20.25 GiB);
    - ZS12 `1c8be2b`;
    - ZS4 `acffce8`;
    - ZS3d `84f285d`;
    - ZS11 `b2a8316`;
    - ZS10 `225f46a`.
  - Merged before the first gate:
    - in zk-miner: ZS1 `5b399a1`, ZS2 `b9f6276`, ZS5 `94303d6`, ZS6 `a1684a1`, ZS7 `70e25b4`, ZS8 `c4443ad`,
      ZS9 `a6c34aa`, KS1 `18f90eb`;
    - in this fork: Z0 `bf7fa259a`.
  - The owner's tier-selection decision (2026-11-24) is implemented:
    - start-time choice from available memory (ZS3);
    - runtime adaptation between proofs, with hysteresis (ZS3d).
- **E-W4b-2. Gate bullets, each verified on the merged trees at this gate.**
  - **PASS:**
    - discovery and server start;
    - tier choice from available memory (real: 2^28 from 31.59 GiB available; simulated 16/18/24/32 GB
      verdicts; forced 2^27 honoured; forced 2^28 below 24 GiB refused at the handshake);
    - runtime adaptation (ZS3d's hog test with the gate's release worker:
      `2^28 -> 2^27 -> 2^28 -> paused -> 2^27`, one transition per change, 4/4 proofs verified, the
      paused Prove refused in 0.06 s);
    - clean refusal below 24 GB (simulated 16 and 18 GB: the D2 text, exit 3, no server; real-worker
      `sp1_metal_small_mac` 4/4);
    - orphan reaping (real binaries: SIGKILLed worker, server orphaned with ppid 1, reaped by the next
      worker);
    - kit (full rebuild, `check-macos-kit.py` ok, `test-macos-kit-sp1.sh` 45/45, install from a
      quarantined copy);
    - Linux type-check (rc 0, same warnings as the ZS11 merge) and Windows type-check (rc 0), with the
      CI skip lines kept;
    - kill switch OFF by default (real benchmark and `sp1_metal_kill_switch` 1/1);
    - no open P0.
  - **PARTIAL:**
    - the real `zkminer benchmark`: passes on an SP1-only install, fails on the full kit (G1);
    - coexistence: `sp1_metal_coexistence_live` passes (B, C, A; D not exercised), but the benchmark
      path does not coexist (G1).
  - Unit suites: prover lib 384/0/1; SP1 worker 203/0/3.
- **E-W4b-3. New finding G1 (major; blocks KS1, not W5).** With SP1 on, the full kit's
  `zkminer benchmark` exits 1, 2 runs out of 2. What happens:
  1. The prewarmed 2^28 SP1 server (9.2 GiB) stays up beside the RISC Zero benchmark (12.6–12.9 GiB) for
     28–38 s. memguard SIGSTOPped the server once.
  2. ZS3d pauses SP1: 2^28 plus RISC Zero plus the reserve is 37.57 GiB, more than 36.
  3. The SP1 benchmark starts 2 s after RISC Zero's worker is recycled, while SP1 is still paused, and
     fails ("paused for memory").

  The benchmark path has no pause or coexistence handling; ZS11 covers `prove_on_slot` only. The RISC
  Zero half scores 2.72 / 2.73 MzkOP/s, as in RC2. Suggested fix: a ZS4/ZS11 follow-up. Acceptance:
  that command, rc 0, both rows, no overlap in the samples.
- **E-W4b-4. Numbers** (measured at this gate; real `zkminer benchmark` from the installed kit, SP1 only,
  one process, load 2.4–4).
  - **Chosen by zk-miner: 2^28.** zkop-mix `stark_secs` 18.52 / 18.46 / 18.53 s, median **18.52 s =
    2.700 M c/s, 2.70 MzkOP/s**. Groth16 wrap 22.15 s. sha256-chain 72.81 s (2.92 M c/s).
  - **Forced 2^27:** median **22.57 s** (2.22 MzkOP/s), Groth16 wrap 21.44 s. That is +0.6 % against
    W3b's 22.425 s (2^27 at 28.08 GiB) and under V8's 23.62 s at a 16 GiB budget, so it **matches V8**.
  - Server + helper `phys_footprint` peak: 19.77 GiB at 2^28 (figure 21.75) and 19.15 GiB at 2^27
    (figure 20.25). Group peaks 19.84 / 19.22 GiB. No swap growth.
  - Adaptation restarts take 4.3–5.5 s (end 0.01 s, memory back 0.11–1.29 s, server up 0.3 s, prover and
    key 3.9 s).
  - Binaries: worker `eb3a0e7e…`, server `1b994e8e…` (`commit=1d1baac0b`, minos 26.0), kit `7af9df6d…`
    (170,887,253 B).
- **E-W4b-5. Still open from the items.**
  - **F1** (ZS10, major): the SP1 measurement charge starves SP1 claims on a 36 GB Mac. Not re-run here.
  - **D2's 24 GB tier:** auto declines a 24 GB Mac whose macOS wires more than 1.75 GiB; forced 2^27
    starts. PENDING OWNER.
  - The per-item minors listed in the merge results, for example the `--sp1-metal-memory` exit code
    with the switch off (re-confirmed here).
- **E-W4b-6. Owner hardware outstanding.**
  - 16 and 18 GB Macs (handshake refusal, `install.sh` skips SP1).
  - 24 GB M1–M4 and an M4 Pro (`--sp1-metal-memory` figures fed back into `sp1_metal_macs.rs`; forced
    2^27 benchmark and smoke).
  - A 32 GB Mac (`notes/Z0.md`).
  - macOS 26.
  - A clean second user, with the real `install.sh --with-sp1-groth16` download.
  - ZS3d's critical-pressure case on a 24 GB Mac.
  - A testnet miner with claims, after F1 and G1.
  - Linux and Windows builds and runs (C1 OWNER-BLOCKED).
  - Manual testing of `metal-3.1-v2`.
- **E-W4b-7. Owner decisions needed.**
  - **(a)** KS1 (D5): keep OFF until F1 and G1 are fixed and re-gated.
  - **(b)** D2's 24 GB tier: accept forced 2^27 on such Macs, or take a figure from real 24 GB hardware.
  - **(c)** F1's fix direction.
  - **(d)** G1's fix direction.
  - **(e)** Carried over: Z0's allocator-cache deviation from "smaller recursion pool". The forced
    2^28 below 24 GiB is now guarded by zk-miner's handshake, so a server-side refusal is optional.
  - **(f)** W5 (Metal Groth16) can start; it does not depend on F1 or G1.
- **E-W4b-8. Disk.**
  - 56 GiB free on `/System/Volumes/Data` after the gate.
  - Deletable in zk-miner:
    - all 14 merged item worktrees `zk-miner-wt-sp1-*` (no targets);
    - `scratch/sp1/W4/ZS10` (4.4 GB) and `scratch/sp1/W4/ZS11` (2.0 GB).
  - Deletable in this fork:
    - the untracked `target-merge` (37 GB);
    - the 49 merged `deps/sp1-wt-*` worktrees.
  - Keep zk-miner's shared merge target (45 GB) for the fix rounds.

## Errata after Wave 5 (2026-11-28)

The W5→W6 gate ran on 2026-11-28, 00:37–01:35 local (07:37–08:35 UTC), on this fork at `59a470175` (the B6
merge). PLAN §6 states no W5→W6 gate, so the workflow's bullets were used. **Verdict: PASSED.** The W5
goal "total Groth16 under 5 s" is **not met** (E-W5-3); the gate does not take it as a blocker, because the
bullets ask for B4's acceptance, the default flip and published numbers, and the Metal prover beats CPU
gnark on every tier it is on. The plan body and the earlier errata are unchanged. Logs are in
`scratch/sp1/W5/GATE/` (`GATE.log` is the index); per-item merge logs are in `scratch/sp1/W5/merge-<ID>.log`.

- **E-W5-1. Merged (8 of 8). Nothing is unmerged.**
  - SB1 `b9f67b43e` (no SIMD-group barriers; not a §6 row, E-W5-6);
  - B0 `623c11f76`, B3 `766bc4372`, B1 `b607a9038`, B2 `b2e7fadc1`, B4 `8e6a4d1ac`, B5 `6c3278c1f`
    (3 review rounds), B6 `59a470175`.
  - Reuse: B0's headers, B2's MSM and B3's NTT are copies of risc0's Metal Groth16 prover (`5ac79f1c9`), with
    attribution in the notes, re-tested against gnark and SP1's Rust references.
- **E-W5-2. Gate bullets, each verified on the merged tree at this gate.**
  - **PASS: B4's acceptance.** Fixed-randomness proofs byte-equal to CPU gnark: 8/8 on the helper's entry
    (the product path) and 8/8 on B4's entry (2 witnesses × 4 blindings each). Real randomness: 2/2 verify
    with gnark and sp1-verifier; the 356-byte on-chain seal is accepted by `Groth16Verifier::verify`, and
    the altered seal and public values are rejected (`det/`).
  - **PASS: B5's default flip with its revert knob.** On the 32-48 GB tier the server logs "Groth16 on
    Metal: gnark's GPU prover in the Groth16 helper (the Metal tier's default (groth16_gpu = true))", and
    the proofs are made by gnark's GPU prover. `SP1_METAL_GROTH16=cpu` gives "gnark CPU
    (SP1_METAL_GROTH16=cpu)", a CPU proof, verified.
  - **PASS: B6's numbers are published** (`BASELINES-SP1.md` § "Groth16", plus the gate's re-run and
    SB1's cost appended there).
  - **PASS: a full zkop-mix compressed + Groth16 proof through `sp1-gpu-server-metal` verifies.** B6's
    worker-path test (`metal_worker_zkop_mix_compressed_and_groth16`) at 2^28, 2 of 2: verified, public
    values equal the execution's, seal accepted.
  - **PASS: the 24 GB tier still fits.** At the 16 GiB budget the shipped default is gnark's CPU prover;
    2 of 2 proofs verified, with a group bound of 18.32 and 19.16 GiB against zk-miner's 20.25 GiB 2^27
    figure.
  - **PASS: SB1's audit has no open site and its M2 pack exists.** `metal_audit` gives `sbar=0` in all
    six settings over 263 kernels, Groth16 kernels included; the pack's sha256 matches its note (E-W5-9).
  - **PASS: no open P0.** No nondeterminism beyond the grind (16/16 byte-equal here, 160/160 in B6). No
    gate failure: `make metal-gates` split per setting with `SP1_METALLIB` set gives **PASS** (every
    step of O2, O0, Oz and the three auto-* settings, plus loops and prod; prod is "identical to the O2
    kernels library built here"). T3 from a full run: **676 tests, 556 pass, 0 fail, 22 unported (the
    PAR1/PAR2 tracegen kernels, as before), 98 ignored**. `sp1-gpu-sys` alone: 383 pass, 0 fail, 61
    ignored (`free_live_blocks` passes in the heavy rerun). No unresolved R17-shape finding.
  - Not re-run at this gate, covered at the merges: the cross-target and `SP1_GPU_BACKEND=none` checks,
    `cargo fmt`, the per-item G-VAL, and clippy (not part of the B5 or B6 merge gates either).
- **E-W5-3. W5's goal is not met** (from B5 and B6: E-W5-B5-1 and E-W5-B6-1 as proposed).
  - Goal: "solve + prove 13.3 s → under 3 s; total Groth16 under 5 s with a warm persistent server".
  - Measured warm: gnark phase **7.19-7.82 s** (gate 7.43 / 7.19 s at 2^28), of which "Generating proof"
    (solve + prove) is 5.5-6.1 s.
    - Split: process start plus pk/R1CS reads ~1.7 s; gnark's solve 3.4 s, GC-throttled under the helper's
      12 GiB heap; computeH 0.4 s; G1 then G2 MSMs 1.7-2.0 s, one after the other; assembly and vk check ~0.3 s.
  - CPU gnark in the same server: 13.76-13.80 s at 2^28 and 15.72-15.85 s at the 16 GiB budget, so Metal is
    **1.84× and 2.07× faster**. Against PLAN §1's 22.7 s standalone figure it is 3.0× faster (different
    bases, BASELINES).
  - The in-process prover (4.2 s warm, B4) is the only placement under 5 s, and it holds 32 GiB after the
    proof (B5), so it is not shipped.
  - Carried to W6: overlap the G1/G2 MSMs, solve without the GC throttle where memory allows, a warm or
    prestarted helper, and B1's latency-chain lead for the GPU solve (2.1-2.3 s against gnark's 1.65 s
    unthrottled).
- **E-W5-4. The 24 GB tier stays on CPU gnark** (E-W5-B5-2 and E-W5-B6-2 as proposed).
  - The Metal Groth16 default is on from the 32 GB tier.
  - On the 24 GB tier the opt-in Metal helper measures a 20.41-20.83 GiB group bound at the 16 GiB budget
    (worst case 21.19 GiB), above zk-miner's 20.25 GiB 2^27 figure.
  - The tier keeps `groth16_gpu = false` until ZS3 raises the 2^27 figure to **at least 21.5 GiB**,
    measured on a real 24 GB Mac (the PARITY B5 row's "≥ 21.75" is annotated to this).
  - X4/PAR10 are closed for the 32-48 GB and 64 GB+ tiers only. The 64 GB+ tier is not measured.
- **E-W5-5. Memory method for Groth16** (E-W5-B5-3). Admission figures use the helper's
  `ri_lifetime_max_phys_footprint`, which it logs at exit, plus the server's footprint at that time. They
  do not use 1-second samples, which missed about 1.2 GiB of the helper's MSM peak.
- **E-W5-6. Binding rule from SB1 for every later kernel item (W6 O*, W7 PAR*):** no SIMD-group barrier
  orders threadgroup memory on Metal.
  - compat.h's `__syncwarp`, `__syncwarp_device` and `tile.sync()` do not compile.
  - `metal_audit.py`'s `sbar` check fails any `simdgroup_barrier`.
  - Lanes exchange values through `simd_shuffle*`, or through a threadgroup barrier in uniform control flow.
  - A device word that one lane overwrites is read only by that lane.
  - SB1 was not a §6 row; it came from the M2 (applegpu_g14) fault in risc0 `f402661b0`.
- **E-W5-7. Numbers that change W6 and W7** (gate runs, M5 Max, load 3.9-7.2).
  - zkop-mix(3202) `stark_secs` at 2^28 with all of W5 merged: **18.69 / 18.95 s** (W4b 18.52 s median,
    B6 18.34-18.94 s). SB1 cost nothing measurable end to end (+0.06 % at 2^27, B6 A/B; +0.7 % on the
    warp-mode replay kernel).
  - **E2E job latency** (worker path: execute, compressed, Groth16 wrap, both verified) at 2^28:
    **34.21 / 34.60 s** with Metal Groth16, 39.99 s with the revert knob; at the 16 GiB budget (CPU
    default) 47.41-47.44 s.
  - Wrap by difference: 15.5-15.7 s with Metal, against 21.5 s with CPU. Real `zkminer benchmark` (B6):
    Groth16 wrap 15.61 s against W4b's 22.15 s.
  - Cold: the first helper after a new metallib or a cleared shader cache compiles the MSM PSOs. Its
    gnark phase takes 17.07-17.24 s (G1 MSMs 10.6 s) and Setup 20.8 s. The worker's warm-up runs no
    Groth16, so the first job pays this. O8's archive must include the B2/B3 kernels.
  - Peaks:
    - Helper GPU-resident: 4.29 GiB in every Metal proof.
    - Helper lifetime peak: 15.25-15.85 GiB.
    - Group bound at 2^28: 20.33 / 20.65 GiB here, 21.19 GiB worst case, against the 21.75 GiB figure.
    - Group bound at 16 GiB with the CPU default: 18.32 / 19.16 GiB, against 20.25 GiB.
  - For B1's solver: a multi-request server must count the helper's 4.29 GiB GPU-resident beside any core
    shards it starts while the helper proves, because the helper's budget is taken once, at its start.
  - New W6 leads: the five above (E-W5-3), plus a sort cache shared by B1 and B2 (about 30 ms), G2 GLV,
    and registering gnark's slices for computeH (85 ms of copies).
  - New W7 leads: PAR11 (PLONK) can reuse B2/B3. The `dft_bn254` and persistent-context MSM entry points
    of `sp1-gpu-groth16`'s CUDA path stay unported and need an owner: PAR13 or PAR11.
- **E-W5-8. New blockers.** No P0, and no blocker for W6. Follow-ups found at the merges (PARITY §2 "Added
  at the W5 gate"):
  - **(a) C1 / Linux CI.** gnark-ffi's `groth16-fixed-blinding` asserts macOS in `build.rs`, so upstream's
    `--workspace --all-features` check and clippy on Linux fail there. Fix it before the fork's Linux CI
    runs `--all-features`. zk-miner's Docker build is not affected.
  - **(b)** The gnark-ffi dev-dependency on `sp1-gpu-sys` covers every macOS target, not only aarch64.
  - **(c)** B2's host-registration leak on `Ok(false)`, and its error path, which can unregister before the
    stream drains. These are failure paths only.
  - **(d)** The minor env and log inconsistencies of B5 (`SP1_METAL_GROTH16_FREE_OS_MEMORY=false`, the
    fallback exit line, the plan read twice near the 6 GiB threshold).
  - **(e)** B6's worker-path test lacks the job path's `proof_commits_sha256` check.
  - **(f)** zk-miner still bundles a pre-W5 server. A kit rebuild with this tree is needed before the Metal
    Groth16 reaches users, and that gives ZS10 a new RC check.
- **E-W5-9. Owner hardware outstanding.**
  - **The SB1 M2 pack:**
    - Path: `~/zkminer/scratch/sp1/W5/SB1/m2pack/sp1-sb1-m2pack.tar.gz`, sha256
      `2c8c53a01b8bbe164e5ad4da40c17919d7afb2bdaea90124c00b8a8059c08f3c` (12.8 MB, re-hashed at the gate).
    - How to run: `bash run.sh`, about 15-30 min (`--quick` runs steps 1-3). Run it on an M2 and, if one
      is available, on an M1. Send back `results-sb1-*.tar.gz`.
    - What it decides: an "old" FAIL confirms the fault for SP1, and any "new" FAIL reopens SB1. Until
      then the fix is verified on the M5 only, where the old form never failed.
  - A real 24 GB Mac, to measure the 2^27 group bound with the Metal helper (E-W5-4, ZS3/ZS12).
  - A 64 GB+ Mac (the Metal Groth16 default there is not measured).
  - Carried from E-W4b-6: 16/18 GB Macs, M1-M4 at 24 GB and an M4 Pro, a 32 GB Mac, macOS 26, a clean second
    user with the real `install.sh --with-sp1-groth16` download, a testnet miner, Linux and Windows builds
    (C1 OWNER-BLOCKED), and manual testing of `metal-3.1-v2`.
- **E-W5-10. Owner decisions needed.**
  - **(a)** Accept W5 with the "under 5 s" goal unmet (7.2-7.8 s warm; 1.8-2.1× CPU gnark) and carry it
    to W6, or set a different Groth16 target.
  - **(b)** Keep the 24 GB tier on CPU gnark until a real 24 GB Mac measures it (E-W5-4), or accept a
    higher 2^27 admission figure (at least 21.5 GiB) without that hardware.
  - **(c)** Run the SB1 M2 pack (E-W5-9) before any ship decision. It is the only check of SB1 on the
    hardware class that motivated it.
  - **(d)** Who owns the unported `sp1-gpu-groth16` CUDA entry points (`dft_bn254`, persistent MSMs):
    PAR11 or PAR13.
  - **(e)** Carried from E-W4b-7: KS1 stays OFF until F1 and G1 are fixed; F1's and G1's fix directions;
    D2's 24 GB tier.
- **E-W5-11. Disk.**
  - 43 GiB free on `/System/Volumes/Data` after the gate runs, before cleanup.
  - Deletable in this fork:
    - `target-merge/debug` (19 GB), the gate's only debug use being the merge checks;
    - `target-merge/x86_64-unknown-linux-gnu` (2.2 GB), rebuilt by the next cross-check;
    - the 8 merged W5 worktrees `deps/sp1-wt-{SB1,B0,B1,B2,B3,B4,B5,B6}` (106 MB each; no targets left);
    - the 49 older merged `deps/sp1-wt-*` worktrees.
  - Keep `target-merge/release` (28 GB) for W6's merges.
  - Deletable scratch:
    - `scratch/sp1/W5/{B1/gates,B3/gates,SB1/gates,SB1/gates-final,B2/review-tests-r1/gates,GATE/gates/ir}`
      (gate IR and libraries, 5.3 GB in all);
    - `scratch/sp1/W5/B6/{home-kit,home,home-wb}`.
  - Keep `scratch/sp1/W5/B1/prep` (2.6 GB, the R1CS prep data), `B4/` (fixtures and references) and
    `SB1/m2pack`.

## Errata after Wave 6 (2026-11-29)

The W6 gate ran on 2026-11-29, 09:00–10:30 local (16:00–17:30 UTC), on this fork at `d67ec92bc` (the O7
merge), against the W6 start `4e7fcea19`. The workflow's bullets were used (PLAN §6 states no W6 gate).
**Verdict: PASSED.** The plan body and the earlier errata are unchanged. Logs are in
`scratch/sp1/W6/GATE/` (`GATE.log` is the index); per-item merge logs are in `scratch/sp1/W6/merge-<ID>.log`.
Every timed gate run was on a quiet machine (no other agent or build; 1-minute load 1.7-3.6, the floor
being two system daemons using about 1.1 cores), under exclusive `gpu-run --huge`, memguard running with
no action. The numbers are in `BASELINES-SP1.md` § "Wave 6 gate".

- **E-W6-1. Merged: 7 items (G16 and six §6 rows). None of the items run in this wave is unmerged.**
  - G16 `b4039facb` (Groth16 helper latency; not a §6 row, carried from E-W5-3), O1 `8fe528111` (profiling,
    timeline, `LEADS.md`), O4 `baac0f4d0` (NTT tile and twiddles, lazy Poseidon2 internal layer), O11
    `8cf587e60` (commit-only preprocessed cache, opt-in), O2 `7d2ea5976` (LogUp-GKR device rounds on M5,
    FRI deferred readbacks), O6 `b78ad89c2` (FRI fold-window openings, node fold), O7 `d67ec92bc`
    (core/lift overlap, on at 2^28 only). Each passed its merge gate (metal / none / Linux cross checks,
    strict ABI tests, fmt, interleaved A/B within P3, det byte equality); no conflict, no follow-up commit.
  - **Not run in W6** (no branch): O3 (zerocheck), O5 (LogUp-GKR memory and passes), O8 (cold-start
    archives), O9 (small-Mac budgets), O10 (second queue), O13 (zero-copy trace view). O12 was run by this
    gate as a measurement (E-W6-4). They carry to W6b/W7 (E-W6-7).
- **E-W6-2. Gate bullets, each verified on the merged tree at this gate.**
  - **PASS: net gain as an interleaved A/B** (old `4e7fcea19` built in a scratch target, same client, 3+3
    processes, n = 9 per arm per setting, warm-up discarded): zkop-mix(3202) compressed `stark_secs`
    **18.525 → 14.696 s (-20.67 %) at 2^28** (2.70 → **3.40 M c/s**) and **23.617 → 19.706 s (-16.56 %) at
    the 16 GiB budget** (2.12 → **2.54 M c/s**). Every new proof beat every old proof. The products of
    the per-item deltas (-21.4 % / -16.5 %) agree.
  - **PASS: determinism (P1).** In det mode the compressed zkop proof is accepted, i.e. byte-equal to the
    one CPU golden, on both `4e7fcea19` and `d67ec92bc`, so the two trees' compressed proofs are byte-equal;
    Metal transcripts identical (13,921 events); core shard accepted on both. Groth16 fixed randomness:
    B4's oracle **8/8 byte-equal** to CPU gnark on the merged tree (closes the "inferred" Groth16 rows of
    O4, O6 and O7).
  - **PASS: no regression (P3).** Every measured stage at both settings is faster or within noise:
    shrink + wrap STARK 7.80 → 7.68 s; Groth16 gnark phase 7.545 → 5.245 s; O12 shows no drift. (Item-level
    per-stage checks are in the notes; with O7's overlap on at 2^28 per-stage comparison needs
    `SP1_METAL_CORE_OVERLAP=0`, E-W6-6.)
  - **PASS: memory (P4).** Peaks at 2^28: GPU-resident 16.25-16.85 → **14.98-15.77 GiB**, `phys_footprint`
    lifetime max 19.27-20.26 → 19.41-20.16 GiB; at 16 GiB: 12.85-12.86 → 12.71-12.76 GiB and 14.73-14.97 →
    14.58-15.13 GiB, inside the 24 GB tier's 14.96-15.25 GiB. Groth16 group bound at 2^28 20.34 → **19.45
    GiB**. No tier, shard size, pool cap, budget or 2^27/2^28 selection changed in W6.
  - **PASS: `make metal-gates`** split per setting with `SP1_METALLIB` set: every step of O2, O0, Oz and
    the three auto-* settings, loops and prod; `metal_audit` 267 kernels, **`sbar=0`** (E-W5-6 holds), tg 0,
    lane 0, i128 0.
  - **PASS: T3 from a full run**: **695 tests, 569 pass, 0 fail, 22 unported** (the PAR1/PAR2 tracegen
    kernels, as before), **104 ignored**; `sp1-gpu-sys` alone 390 pass, 0 fail, 66 ignored (`T3-status.md`).
  - Not re-run at this gate, covered at the merges: the cross-target and `SP1_GPU_BACKEND=none` checks,
    `cargo fmt`, per-item G-VAL, clippy, gnark-ffi Go tests.
- **E-W6-3. Headline numbers (gate, M5 Max).**
  - `stark_secs` and M c/s: as E-W6-2. Host waits per proof: **13,470 → 3,469** (2^28), **26,508 → 6,759**
    (16 GiB); blocked time 16.6 → 13.7 s and 20.3 → 16.6 s.
  - **E2E Groth16 job at 2^28** (worker path: execute, compressed, Groth16 wrap; all verified, seal
    accepted): **34.03 → 27.65 s (-18.8 %)**; gnark phase warm **7.545 → 5.245 s (-30.5 %)**: solve 3.36 →
    1.71 s, reads 1.69 → 1.48 s, MSMs 2.01 → 1.84 s. The W5 goal "total Groth16 under 5 s" is **still not
    met by 0.25 s** (E-W5-3); G16's estimated lever is an opt-in R1CS prestart (E-W6-5).
  - Where the time goes now (2^28, O1 timeline, merged tree): wall 14.6 s, GPU busy 10.7 s, **GPU idle 3.9 s
    (26.7 %)**, of which residency-set commits 2.5 s, readback waits 0.95 s, allocator drains 0.33 s.
- **E-W6-4. O12 sustained run** (one server, 16 compressed proofs back to back at 2^28, 12 scored zkop-mix(3202)):
  `stark_secs` 14.457-14.789 s, first-3 median 14.637 vs last-3 14.668 s (**no drift**); `phys_footprint`
  at proof end 12.44-13.59 GiB with no trend, lifetime max 20.44 GiB from proof 2 on (no accumulation);
  GPU-resident peak 16.02 GiB; **thermal state nominal throughout** (`NSProcessInfo.thermalState`, `pmset`
  no warning). Idle footprint after `Destroy` is **not settled**: V8's test ends the server 0.5 s after
  dropping its keys (11.65 GiB at the last sample). O12 stays open for that figure and for the "repeated
  before RC" run.
- **E-W6-5. Opt-in knobs left OFF (P4 owner decisions), re-measured at this gate on the merged tree,
  16 GiB budget, n = 6 per arm, interleaved:**
  - `SP1_METAL_CORE_OVERLAP=1` (O7) on the 24 GB settings: **19.694 → 18.343 s (-6.86 %)**; GPU-resident
    12.74 → 12.91 GiB (cached blocks), footprint max 15.10 → 15.08 GiB.
  - `SP1_METAL_PREP_CACHE_COMMIT_ONLY=1` (O11): **-3.45 %** (19.015 s); peaks unchanged (12.74 / 15.11 GiB).
  - Both: **-9.94 %** (17.736 s, 2.82 M c/s); GPU-resident 12.92 GiB, footprint max **15.32 GiB** (above the
    24 GB tier's 12.85-12.89 / 14.96-15.25 GiB figures).
  - From the items, not re-measured here: overlap with 2^27 on 36 GB Macs -5.93 % for +0.3 GiB GPU-resident
    (O7); the full preprocessed cache at 16 GiB (`SP1_GPU_PREP_CACHE_MIB=2048`) a further -1.0 % for +0.90 GiB
    GPU-resident (O11); commit-only at 2^28 as a memory lever, about -1.25 GiB GPU-resident (O11 probe, not
    timed); the Metal Groth16 helper on the 24 GB tier 7.56 → 5.22 s gnark phase with a 19.19-19.68 GiB group
    bound (G16 and its reviewer); `SP1_METAL_POOL_CACHE_BYTES=8 GiB` at 2^28: no gain, +4.2 GiB (O1, not
    viable); the Groth16 R1CS prestart (G16): estimated 4.2 s gnark phase for +4.4 GiB, not implemented.
- **E-W6-6. GPU-family-gated defaults (P5) and their owner packs.**
  - **LogUp-GKR device rounds (O2)**: on by default only for GPU names starting "Apple M5" without the word
    "Ultra"; every other GPU keeps host rounds; `SP1_METAL_GKR_DEVICE_ROUNDS=0/1/auto`. Validated on this
    M5 Max only; plain M5 and M5 Pro are enabled by inference (same architecture). **O2 pack**:
    `~/zkminer/scratch/sp1/W6/O2/m2pack/sp1-o2-m2pack.tar.gz`, sha256
    `8078f077e43bfbf53f9b4d46b942b938096c52517c6259d49bfddf9f0865375a` (11,267,940 B, re-hashed at the gate);
    `bash run.sh` (~1.5 min on the M5 Max, `--quick` available), send back `results-o2-*.tar.gz`; run on an
    M1 and an M2 (M3/M4 if available, an M5 Ultra to enable it there). Step 01 (last-threadgroup probe,
    0 wrong sums in 2,000) and step 04 (negative control must fail) decide it.
  - **SB1 pack** (unchanged from E-W5-9): `~/zkminer/scratch/sp1/W5/SB1/m2pack/sp1-sb1-m2pack.tar.gz`, sha256
    `2c8c53a01b8bbe164e5ad4da40c17919d7afb2bdaea90124c00b8a8059c08f3c` (re-hashed at the gate); still not run
    on an M2/M1.
  - O4's and O6's kernels use no cross-threadgroup ordering, SIMD lockstep or (O6) threadgroup memory: on
    for every family, speed measured on the M5 only. O7's overlap is host-side and keyed on the tier, not the
    GPU family.
  - With O7's overlap on at 2^28, `SP1_METAL_PROFILE` stage and `metal_phases` records of two shards
    interleave (E-W2-4): per-stage A/Bs at 2^28 must set `SP1_METAL_CORE_OVERLAP=0` or read O1's per-task
    timeline split.
- **E-W6-7. Remaining leads, ranked for W6b/W7** (measured ceilings at 2^28 on the merged tree unless stated;
  from `scratch/sp1/leads/LEADS.md` plus the gate's merged-tree timeline, appended there as § 5; ceilings
  overlap, do not add them).
  1. **Residency-set churn at 2^28** (no W6 row; nearest O9): 2.5 s of GPU idle in `MTLResidencySet commit`
     plus 0.33 s of allocator drains per proof (19 % of 14.6 s). Levers that keep memory: commit the set off
     the critical path when the buffer is created, or reuse big blocks across shards by size. A bigger pool
     cap is not viable (O1).
  2. **Remaining host waits** (O2 follow-up / O10): 3,469 waits, 0.95 s of readback-drained idle at 2^28;
     6,759 at 16 GiB.
  3. **Leaf hash** (O4 hand-off): 2.44 s, 23 % of GPU time, compute-bound at 0.79 G perms/s; sparse
     partial rounds (bit-exact in field elements) are the remaining lever.
  4. **LogUp-GKR kernels** (O5, not run): ~2.3 s of GPU time in many tiny dispatches.
  5. **Zerocheck kernels** (O3, not run): `bivariate_kb_128` 0.87 s + `ext_128` 0.57 s.
  6. **24 GB tier**: the opt-in knobs of E-W6-5 (-9.9 % together) and the per-shard normalize `setup`
     (O11 commit-only covers it); O9.
  7. **Basefold/jagged** (O6 hand-offs): `fri_window_partial` ALU-bound; jagged two-round fix-and-sum and
     hadamard folds (~0.28 s each).
  8. **Groth16** (G16 hand-offs): R1CS prestart (opt-in, +4.4 GiB) for the 5 s goal; G2 GLV; a sort cache
     shared by B1/B2.
  9. **Cold start** (O8): cold Groth16 helper 12.1 s; Merkle/BN254 PSO builds; archives must include the
     B2/B3 kernels.
  10. O13 zero-copy trace view (halves trace memory; changes the tier table, an owner decision); O10's
      second queue.
- **E-W6-8. Owner decisions needed.**
  - **(a)** The 24 GB tier's opt-in knobs (E-W6-5): overlap and/or commit-only cache on by default there
    (-6.9 % / -3.5 % / -9.9 % together), against +0.17 GiB GPU-resident and up to 15.32 GiB footprint.
  - **(b)** Run the O2 pack (and the SB1 pack, still owed from E-W5-10c) on an M1/M2 (M3/M4, M5 Ultra if
    available) before extending device rounds, and confirm that plain M5 and M5 Pro may stay enabled by
    inference.
  - **(c)** The Groth16 "under 5 s" goal (5.245 s warm): accept it, or approve the opt-in R1CS prestart
    (+4.4 GiB during the shrink+wrap STARK).
  - **(d)** E-W5-4 revisited: with G16 the opt-in Metal helper's group bound on the 24 GB tier is
    19.19-19.68 GiB, under zk-miner's 20.25 GiB 2^27 figure; the tier still waits on a real 24 GB Mac.
  - **(e)** An owner for the residency-churn lead (E-W6-7 #1), and the W6b scope among O3, O5, O8, O9, O10,
    O13.
  - **(f)** O2's ungated, behaviour-identical `CudaTcsProver` deferred-call refactor (`merkle_tree/src/single_layer.rs`)
    may stay ungated.
  - **(g)** O7's overlap on 64 GB+ Macs stays off until measured there.
  - Carried: E-W5-10 (d), (e); C1 Docker/Windows build owner-blocked; kit rebuild with this tree (E-W5-8 f).
- **E-W6-9. Process notes for later waves.**
  - `gpu-run` caps SP1 at 22 GiB by default, which picks the 24 GB tier; the 2^28 setting needs
    `GPU_RUN_SP1_CEILING=0` with `--no-budget` (28.08 GiB budget).
  - The item A/Bs ran on a loaded machine (load 2-41, other W6 agents); this gate's quiet-machine net A/B
    confirms their sum. Lock waits under contention timed out (rc 75) several times; use `--wait 420`.
  - PARITY: the O1, O4, O6 and O11 rows were added from their notes at this gate, G16 closes two W5-gate
    §2 rows, and a §2 "Added at the W6 gate" list carries the merge reviews' minor findings.
- **E-W6-10. Disk.** 48 GiB free on `/System/Volumes/Data` after the gate (before this list is acted on).
  Deletable:
  - the 7 merged W6 worktrees `deps/sp1-wt-{G16,O1,O2,O4,O6,O7,O11}` (107 MB each; targets already deleted),
    plus the 57 older merged `deps/sp1-wt-*` worktrees (E-W5-11);
  - `target-merge/debug` (2.1 GB), `target-merge/x86_64-unknown-linux-gnu` (0.95 GB), `target-merge/tmp`
    (0.95 GB);
  - scratch: `scratch/sp1/W6/{G16,O1,O2,O4,O6,O7,O11}/bin` and `scratch/sp1/W6/merge-*/bin` (A/B server
    binaries, 2.6 GB together), `scratch/sp1/W6/{O6/r1,O6/gates,GATE/gates}` (IR and libraries, 4.7 GB),
    `scratch/sp1/W6/GATE/bin` (179 MB), the `fixtures` copies in `scratch/sp1/W6/merge-*` (42 MB each).
  - Keep `target-merge/release` (32 GB), `scratch/sp1/W6/O2/m2pack`, `scratch/sp1/W5/SB1/m2pack`,
    `scratch/sp1/leads/LEADS.md` and the `GATE.log` index.

## Errata after Wave 6b (2026-11-29)

The W6b gate ran on 2026-11-29, 17:43-18:40 local (2026-11-30 00:43-01:40 UTC). It ran on this fork at
`dee7bd8b4` (the R1 merge), against the W6b start `6d8d34606` (the W6 gate commit). **Verdict: PASSED.** The
plan body and the earlier errata are unchanged. Logs are in `scratch/sp1/W6b/GATE/` (`GATE.log` is the index),
and R1's merge log is `scratch/sp1/W6b/merge-R1.log`. Every timed run was under exclusive `gpu-run --huge`, with
memguard running and taking no action. The 1-minute load at the scored A/B starts was 2.5-5.4, with no other
agent; the floor is the system daemons of E-W6-9. The numbers are in `BASELINES-SP1.md` § "Wave 6b gate".

- **E-W6b-1. Merged: 1 item.**
  - R1 `dee7bd8b4`: an allocator arena for device blocks of 64 MiB and up, carved from 512 MiB shared chunks
    to remove the residency-set churn of E-W6-7 #1. It is **opt-in: `SP1_METAL_POOL_ARENA=auto`, default off**
    (P4: it raises the Groth16 group bound at 2^28). It passed its merge gate: metal, none and Linux-cross sys
    checks; strict ABI tests; fmt; an A/B at +0.06 %; and det byte equality both off and `auto`. The merge was
    clean, with no follow-up commit.
  - No other W6b item ran. O3, O5, O8, O9, O10 and O13 (and O12's "repeated before RC" run) carry to W7.
  - At this gate, `crates/sdk/tests/metal_worker_bench.rs` gains the opt-in `SP1_V8_IDLE_SECS`. It is a
    test-only knob that awaits after the keys are dropped, so their `Destroy` reaches the server (E-W6b-4).
    The default path is unchanged, and the test builds without warnings.
- **E-W6b-2. Gate bullets, each verified on the merged tree at this gate.**
  - **PASS: no regression (P3) as an interleaved A/B.** Old `6d8d34606` was built in a scratch target, both
    arms used the same client, 3+3 processes with n = 9 per arm per setting, and the warm-up was discarded.
    zkop-mix(3202) compressed `stark_secs`:
    - 2^28: **14.726 → 14.713 s (-0.09 %)**, 3.396 → **3.399 M c/s**.
    - 16 GiB budget: **19.743 → 19.728 s (-0.08 %)**, 2.533 → **2.535 M c/s**.
    - Host waits per proof are unchanged: 3,467-3,480 at 2^28 and 6,759 at 16 GiB.
  - **PASS: determinism (P1).** In det mode the compressed zkop proof is accepted (byte-equal to the CPU
    golden) on both trees, so the two trees' proofs are byte-equal. Transcripts are identical (sha256
    `69e9fb47...`, unchanged since the W6 gate), and the core shard is accepted on both.
  - **PASS: memory (P4).** At 2^28, GPU-resident is 15.03-15.91 GiB old against 15.06-15.94 GiB new, and the
    `phys_footprint` max is 19.45-20.35 against 19.49-20.36 GiB. At 16 GiB the figures are 12.71-12.74 against
    12.74 GiB and 14.59-15.11 against 14.61-15.12 GiB.
    - Both 2^28 arms reach slightly above the W6 gate's figures, and the old arm runs the W6 code. This is
      variance in the W6 path, inside O7's 20.36-20.44 GiB.
    - W6b changed no tier, shard size, pool cap, budget or 2^27/2^28 selection.
  - **PASS: `sp1-gpu-sys` suite**: 403 pass, 0 fail, 68 ignored.
  - **PASS: `make metal-gates`**, split per setting with `SP1_METALLIB` set: every step of the six settings,
    loops and prod pass. `metal_audit` reports 267 kernels and **`sbar=0`** (E-W5-6 holds).
  - Not re-run at this gate, covered at R1's merge: the cross-target and `SP1_GPU_BACKEND=none` checks,
    Groth16 fixed-randomness bytes (R1 changes no Groth16 code), and full T3 (R1 round 1: 400/0/68).
    `cargo clippy` of the edited test is blocked by a pre-existing upstream `uninit_vec` deny in
    `sp1-gpu-plonk` (PARITY § 2, W6b list).
- **E-W6b-3. Headline numbers (gate, M5 Max, shipped defaults).**
  - `stark_secs` is **14.71 s at 2^28 (3.40 M c/s)** and **19.73 s at 16 GiB (2.54 M c/s)**, the same as the
    W6 gate.
  - **Residency-set commits per proof** at 2^28, server counter: **210-256 commits, 2.55-2.62 s**. The timeline
    gives old 215-244 and new 190-232 (2.45-2.60 s). GPU idle is 3.9-4.1 s (27 %).
  - At 16 GiB there are 0 commits per proof after the first (the 8 GiB pool cap keeps every block).
  - With `SP1_METAL_POOL_ARENA=auto` (R1's measurements, not re-timed here), 2^28 is **12.006 s (-18.1 %,
    4.17 M c/s)**. Every peak is lower: GPU-resident 13.56 GiB, `phys_footprint` 16.05 GiB, and at 16 GiB
    9.38 / 11.74 GiB. The Groth16 job takes 25.4-25.6 s (-7.8 % to -9.1 %), but the **Groth16 group bound
    rises from 19.455 to 19.605 GiB**.
- **E-W6b-4. Sustained run** (one server, 16 compressed proofs back to back at 2^28, 12 scored, quiet run
  `o12b`).
  - `stark_secs` is 14.536-14.774 s, first-3 median 14.727 against last-3 median 14.698 s: **no drift**.
  - `phys_footprint` at proof end is 12.68-13.53 GiB with no trend. The lifetime max is 20.28 GiB from proof 2
    and 20.42 GiB by proof 14 (+0.14 GiB, inside O7's range).
  - The thermal state was nominal throughout.
  - **Idle after `Destroy` is now measured: 11.29 GiB**, settled 1.4 s after the 16 keys were destroyed
    (11.23 GiB in the first run). Closes the O12 / W6-gate hand-off (E-W6-4).
- **E-W6b-5. Remaining leads, ranked for W7.** Ceilings are measured at 2^28 on the merged tree unless stated.
  They overlap, so do not add them.
  1. **Residency-set churn: decide the arena default** (E-W6b-6 a). It is 2.55-2.62 s of commits per proof by
     default, and R1's `auto` removes it (-18.1 %). The blocker is +0.15 GiB on the Groth16 group bound,
     because chunks that hold long-lived blocks (setup keys, shrink/wrap outputs) are never released. R1's
     hand-off is a caller lifetime hint that keeps those blocks out of transient chunks. It should allow
     default-on without raising the bound (not measured).
  2. **Remaining host waits and the between-shard hand-off** (O2 follow-up / O10). R1 measured that with the
     arena on and the overlap off, the GPU idle left at 2^28 is 2.31 s per proof, mostly readback waits
     (1.86 s) and the between-shard hand-off (1.07 s); the two overlap.
     By default there are 3,469 waits.
  3. **Leaf hash** (O4 hand-off): 2.44 s, 23 % of GPU time.
  4. **LogUp-GKR kernels** (O5): about 2.3 s in many tiny dispatches.
  5. **Zerocheck kernels** (O3): 1.44 s.
  6. **24 GB tier.**
     - E-W6-5's opt-in knobs give -9.9 % together, at up to 15.32 GiB footprint.
     - At 16 GiB, `auto` frees 3.3 GiB of GPU-resident and footprint (R1). That might pay for those knobs
       inside the tier's figures. Unmeasured; O9 / O13.
  7. **Idle footprint** (new): an idle 2^28 server holds 11.3 GiB after every `Destroy`. Trimming the pool
     cache or trace buffers on idle would help a worker that shares the Mac. It changes what an idle worker
     holds and costs a warm-up, so it is an owner decision (E-W6b-6 c).
  8. Basefold/jagged (O6 hand-offs). 9. Groth16 (R1CS prestart, G2 GLV). 10. Cold start (O8). 11. O13
     zero-copy trace view and O10's second queue.
- **E-W6b-6. Owner decisions needed.**
  - **(a)** Make `SP1_METAL_POOL_ARENA=auto` the default on the 36 GB tier? For: -18.1 % compressed at 2^28,
    -7.8 % to -9.1 % Groth16 job, and lower GPU-resident and footprint peaks at both settings. Against: the
    Groth16 group bound at 2^28 rises 19.455 → 19.605 GiB (BASELINES: 19.45). Also note:
    - Fragmentation can still refuse under tight budgets (tested, documented).
    - Shrink+wrap STARK per-stage deltas are within noise (about 8 % spread within one arm).
    - Heap mode (M1-M4 by default) keeps the arena off. An owner-pack run with `SP1_METAL_POOL_ARENA=1` is
      needed before enabling it there (R1 hand-off, P1-M14).
  - **(b)** Carried from E-W6-8: (a) the 24 GB opt-in knobs, (b) the O2 and SB1 packs on M1/M2, (c) the
    Groth16 5 s goal, (d) the 24 GB Metal helper, (f) O2's ungated refactor, (g) overlap on 64 GB+.
  - **(c)** Idle trim after `Destroy` (lead 7).
  - **(d)** W7 scope among O3, O5, O8, O9, O10, O13 and R1's lifetime hint.
- **E-W6b-7. Process notes.**
  - V8's `metal_worker_bench` never sent `Destroy` before this gate: its spawned drop tasks were not awaited.
    Use `SP1_V8_IDLE_SECS` for idle figures.
  - R1's server prints a `metal-pool` line after every proof, even with the arena off (PARITY, W6b list).
    It carries the residency-commit counter used above.
  - The sys suite fits in two `t3_status.sh --only` groups: `^sp1-gpu-sys (lib|test:free|test:metal_[a-l])`
    and `^sp1-gpu-sys test:metal_[m-z]`.
  - PARITY: R1's five rows came in with its merge. This gate adds a § 2 "Added at the W6b gate" list (7 rows)
    and annotates the W6 gate's idle-footprint row.
- **E-W6b-8. Disk.** See the gate report for the free space after the commit. The following can be deleted:
  - the merged R1 worktree `deps/sp1-wt-R1` (107 MB, target already deleted), plus the 64 older merged
    `deps/sp1-wt-*` worktrees (E-W6-10);
  - `target-merge/tmp` (0.95 GB) and `target-merge/x86_64-unknown-linux-gnu` (41 MB);
  - scratch: `scratch/sp1/W6b/R1` (1.5 GB: bins and review dirs), `scratch/sp1/W6b/merge-R1/{bin,fixtures}`
    (211 MB), `scratch/sp1/W6b/GATE/{bin,gates,fixtures}` (1.7 GB), and `scratch/sp1/W6` item dirs (3.8 GB in
    all, except the keepers).
  - Keep: `target-merge/release` (32 GB), `scratch/sp1/W6/O2/m2pack`, `scratch/sp1/W5/SB1/m2pack`,
    `scratch/sp1/leads/LEADS.md` and the `GATE.log` indexes.
- **E-W6b-9. Owner decision (2026-11-30): the arena is the default on 32 GB+ Macs.** With
  `SP1_METAL_POOL_ARENA` unset, the allocator now follows `auto` when `hw.memsize` is at least 32 GiB
  (`alloc::ARENA_DEFAULT_MIN_RAM_BYTES`). That means the shard prover's process uses the arena in residency-set mode,
  the Groth16 helper does not, and heap mode (M1-M4 by default) stays off. Below 32 GiB, or when the
  memory is unknown, the arena stays off. `0` and `1` still force it either way. The Groth16 group bound at 2^28 is
  accepted at ~19.6 GiB (was 19.455). Check on this M5 Max (36 GiB) with the variable unset: the server log says
  "arena on"; zkop-mix(3202) compressed at 2^28 scored 12.106 / 12.020 / 11.970 s (median 12.020 s, 4.16 M c/s),
  matching R1's `auto` figure (12.006 s). One run only; the gate's alternating runs were R1's.
- **E-W6b-10. Owner decision (2026-11-30): Macs under 32 GB stay conservative.** On the 24 GB tier the
  arena, `SP1_METAL_CORE_OVERLAP` and `SP1_METAL_PREP_CACHE_COMMIT_ONLY` all stay off by default (closes E-W6-8 (a)).
  They remain opt-in. Revisit only with measurements on a real 24 GB Mac.
- **E-W6b-11. Owner decision (2026-11-30): LogUp-GKR device rounds by default on the M5 Max only.**
  `DEVICE_ROUNDS_VERIFIED_CHIPS` is now `["Apple M5 Max"]` (was `["Apple M5"]`). The plain M5 and the
  M5 Pro, which were enabled by inference without testing, keep host rounds until the O2 pack is accepted on
  one. They lose O2's device-round gain (about -5 % at 2^28, -8 % at 16 GiB). `SP1_METAL_GKR_DEVICE_ROUNDS=1`
  still forces device rounds. Not changed: the look-back (`lookback::VERIFIED_CHIPS`) and residency-set
  (`residency::VERIFIED_CHIPS`) defaults, which also match the whole "Apple M5" family by inference.
- **E-W6b-12. Owner decision (2026-11-30): ticketed look-back by default on the M5 Max only; residency set stays
  on the whole M5 family.**
  - `lookback::VERIFIED_CHIPS` is now `["Apple M5 Max"]`. The plain M5 and the M5 Pro use the multipass scan
    until the P1-M14 pack passes on one. Cost on the M5 Max at 2^28, 2+2 runs alternating: ticketed 11.982 / 11.992 s,
    multipass 12.041 / 12.026 s (+0.4 %).
  - `residency::VERIFIED_CHIPS` stays `["Apple M5"]` (by inference). Residency sets are an OS API, not a
    GPU-hardware behaviour. Heap mode is untimed at full proof scale, and it would turn off the arena (E-W6b-9)
    on those Macs.
- **E-W6b-13. Owner decision (2026-11-30): Groth16 at 5.25 s is accepted; the "under 5 s" goal is closed.**
  This closes E-W6-8 (c) and G16 owner decisions 1 and 3. The opt-in R1CS prestart (about -1.0 s, +4.4 GiB
  during shrink+wrap) will not be built.
- **E-W6b-14. Owner decision (2026-11-30): the 24 GB tier keeps CPU gnark for Groth16** (`groth16_gpu: false`,
  unchanged). This closes E-W5-4 and E-W6-8 (d) for now. `SP1_METAL_GROTH16=1` stays opt-in. Revisit with
  measurements on a real 24 GB Mac.
- **E-W6b-15. Owner decision (2026-11-30): O2's deferred-call refactor in `merkle_tree/src/single_layer.rs` stays
  unfenced** (closes E-W6-8 (f), O2 owner decision 2). Condition: the CUDA build must compile with it before any
  of this goes upstream or runs on NVIDIA (through CI or C1).
- **E-W6b-16. Owner decision (2026-11-30): an idle server trims its memory (W7 item).** When the last key is
  destroyed, or after a period with no requests, the server releases the allocator's cached blocks and empty arena
  chunks. The prover is not dropped. Expected: about 11.3 → 7-8 GiB idle, for under 0.1 s on the next proof.
  Acceptance:
  - idle `phys_footprint` and GPU-resident memory before and after the trim;
  - first-proof `stark_secs` after a trim, against a warm proof;
  - byte-equal proofs in det mode;
  - check how zk-miner switches backends. If it keeps the SP1 server alive while RISC Zero mines, cost a full
    release (dropping the prover) as an opt-in.

## Errata after Wave 7 (2026-12-01)

The W7 gate ran on 2026-12-01, 04:13-05:30 local (11:13-12:30 UTC), on this fork at `f76993bf8` (the O3 merge),
against the W7 start `acde45312`. **Verdict: PASSED.** The plan body and the earlier errata are unchanged. Logs are in
`scratch/sp1/W7/GATE/` (`GATE.log` is the index); each item's merge log is `scratch/sp1/W7/merge-<ID>.log`. Every
timed run was under exclusive `gpu-run --huge` with memguard running and taking no action, on a quiet machine (no
other agent or build; the floor is the system daemons of E-W6-9; 1-minute load 2.3-5.9 at the scored lock starts).
The numbers are in `BASELINES-SP1.md` § "Wave 7 gate".

- **E-W7-1. Merged: 4 items; 1 not merged.**
  - LH1 `96d2f582a`: leaf hash with a lazy KB16 permutation and 32-bit offsets (bit-identical).
  - O5 `cab5c6a41`: fused multi-round LogUp-GKR interactions-layer device sumcheck with an on-device finalize
    transcript (dispatches per 2^28 proof 48,937 → 41,416).
  - WH1 `5bdaa9541`: eager commit of a launch on an idle stream, default on "Apple M5 Max" only (P5).
  - O3 `f76993bf8`: node-vectorised (vec4) bivariate zerocheck kernel, default G = 4 on Metal (kernel -41 %).
  - **IT1 (idle trim, E-W6b-16) not merged**: its merge gate (`merge-IT1.log`) failed strict
    `metal_policy_arms` because the new backend comparison at `server/src/server.rs:78` carries a comment the
    H3 scan does not accept. The fix is the comment only (`// Metal arm (docs/metal-port/PLAN.md H3, IT1 /
    E-W6b-16): ...`), then a re-merge with its A/B and det runs. Every other IT1 gate passed.
  - Each merged item passed its merge gate (metal, none and Linux-cross sys checks, strict ABI tests, fmt, an
    interleaved A/B against the tip before it, det byte equality). PARITY rows of LH1, O5 and O3 were merged at
    this gate (WH1's came with its merge).
- **E-W7-2. Gate bullets, each verified on the merged tree at this gate.**
  - **PASS: no regression (P3) as an interleaved A/B**, old `acde45312` built in a scratch target, same client,
    3+3 processes, n = 9 per arm per setting, warm-up discarded. zkop-mix(3202) compressed `stark_secs`:
    - 2^28: **11.998 → 11.300 s (-5.82 %)**, 4.168 → **4.425 M c/s**.
    - 16 GiB budget, arena off: **19.730 → 18.551 s (-5.98 %)**, 2.535 → **2.696 M c/s** (PLAN §8 M-3).
    - Host waits per proof unchanged (3,435-3,437 / 6,759); time blocked 11.2 → 10.5 s and 16.6 → 15.3 s.
    - Groth16 job at 2^28: 25.35 → **24.66 s (-2.7 %)**; gnark phase 5.34 → 5.37 s median (+0.5 %, see E-W7-4).
  - **PASS: determinism (P1).** In det mode the compressed zkop proof is accepted (byte-equal to the CPU golden) on
    both trees, so the trees' compressed proofs are byte-equal; Metal transcripts identical (sha256 `69e9fb47...`).
  - **PASS: memory (P4).** GPU-resident peaks are inside both tiers (13.56-13.58 / 12.73-12.74 GiB). The 2^28
    `phys_footprint` lifetime max is 16.04-16.10 old and 16.05-16.08 new against the 16.01-16.07 band: the same base
    drift every W7 merge reported, not a W7 change. 16 GiB: 14.85-15.10 old, 14.87-15.11 new (one profiled process
    15.12). Groth16 group bound 19.645 → **19.605 GiB** median (single rounds of both arms up to 19.82-19.83). W7
    changed no tier, shard size, pool cap, budget or 2^27/2^28 selection.
  - **PASS: `sp1-gpu-sys` suite**: 410 pass, 0 fail, 73 ignored.
  - **PASS: `make metal-gates`**, split per setting with `SP1_METALLIB` = the merged build's library: six settings,
    loops and prod (prod identical to the O2 library built from the sources). `metal_audit`: 270 kernels,
    **`sbar=0`** (E-W5-6 and the SB1 rule hold).
  - Not re-run at this gate, covered at the item merges: cross-target and `SP1_GPU_BACKEND=none` checks, Groth16
    fixed-randomness bytes (no W7 item touches Groth16 code), race-mode T2′, full T3.
- **E-W7-3. Headline numbers (gate, M5 Max, shipped defaults).**
  - `stark_secs` **11.30 s at 2^28 (4.43 M c/s)** and **18.55 s at 16 GiB (2.70 M c/s)**.
  - GPU per proof at 2^28: busy 9.97-10.02 s, **idle 1.34-1.39 s (12 %)**: readback waits 1.07 s, host 0.18-0.21 s,
    residency commits 0.07-0.09 s. At 16 GiB: busy 14.73 s, idle 3.80-3.87 s (20.5 %): waits 3.08-3.12 s, host
    0.71-0.74 s.
  - Kernel time per 2^28 proof 9.88 s; the leaf hash is still 2.39 s (24 %).
- **E-W7-4. Sustained run and idle** (one server, 16 compressed proofs at 2^28, 12 scored, load 2.1).
  - `stark_secs` 11.288-11.409 s; first-3 median 11.291 vs last-3 11.313 s: **no drift**. `phys_footprint` at proof
    end 15.78-15.79 GiB; lifetime max 16.03 → 16.07 GiB by proof 14; GPU-resident 13.56 GiB flat; `pmset` no
    thermal warning in 34 samples.
  - **Idle after `Destroy`: 10.35 GiB** `phys_footprint` (GPU-resident 9.56), settled 1.9 s after the 16 `Destroy`s
    (W6b gate, arena off: 11.29 GiB). IT1 is not merged, so the shipped server does not trim. On IT1's branch server
    (informational) the trim takes it to **6.60 GiB** (GPU-resident 5.82) 1.2 s after the last `Destroy`, in 13 ms.
  - Groth16 gnark phase: the new tree is bimodal (6 of 10 rounds 5.23-5.39 s, 4 at 5.56-5.83 s; old 5.31-5.42 s in
    6 of 6). `SP1_METAL_EAGER_COMMIT=0` also gave one slow round of 4, so the cause is not established (lead 8).
- **E-W7-5. Remaining leads, ranked for W8.** Ceilings at 2^28 on the merged tree (kernel profile proofs 2-4,
  timeline proofs 1-3). They overlap; do not add them.
  1. **Leaf hash**: 2.39 s, 24 % of GPU time (558 launches). LH1's hand-off: fuse the first compression level into
     the leaf kernel (~0.35 s); beyond it, the NTT → leaf-hash fusion of O4's row.
  2. **Readback waits**: 1.07 s of idle per proof (3,435 waits) at 2^28, 3.1 s (6,759) at 16 GiB. Largest: core
     `basefold_query` 0.18 s, the between-shard hand-off 0.14 s (one gap), GKR per-round readbacks ~0.26 s. The
     hand-off levers WH1 listed need owner decisions (E-W7-6 e).
  3. **LogUp-GKR host-round kernels** (O5 hand-off): `populate_last` 0.34 s, `two_round_*` 0.84 s, transitions
     0.19 s: about 1.4 s per proof, unchanged by O5.
  4. **FRI window partial**: 0.83 s (36 launches of 23 ms); bandwidth not modelled yet.
  5. **Zerocheck**: `ext_128` 0.57 s (a third in small late rounds at a ~376 us dispatch floor; cross-round
     batching) and `bivariate_vec4` 0.52 s.
  6. **24 GB tier**: O7 overlap (-6.9 %) and O11 commit-only cache (-3.5 %) stay off by E-W6b-10; re-measure on a
     real 24 GB Mac, where the tier now sits at M-3.
  7. **IT1 re-merge** (comment fix), then its owner decisions (E-W7-6 a).
  8. Groth16 gnark-phase spread (E-W7-4); helper peak variance (group bound up to 19.83 GiB).
  9. NTT (~0.75 s in `kb_ntt_dif_*`), jagged (`jagged_two_round_fix_and_sum` 0.27 s), O8 cold start, O13 zero-copy
     trace view, O10's second queue.
- **E-W7-6. Owner decisions needed.**
  - **(a) IT1**, once re-merged: the 16 GiB first proof after a trim costs +0.158 s (trim's own share ~0.07 s)
    against E-W6b-16's "under 0.1 s": accept (recommended), a longer default on that tier, or the trim off by
    default there; and the default `SP1_METAL_IDLE_TRIM_SECS=30` (5 s floor, 1 s keyless grace).
  - **(b) BASELINES tier bands.** The 2^28 `phys_footprint` lifetime max is 16.04-16.10 GiB on the W7 start and the
    merged tree alike (band 16.01-16.07); the 16 GiB tier reaches 15.11-15.12 (band to 15.11); the Groth16 group
    bound reaches 19.82-19.83 GiB in single rounds of both arms (accepted ~19.6). Widen the documented bands to the
    measured base, or investigate. The figures were not edited (P4).
  - **(c) O3's vec4 default on every GPU family** (verified on the M5 Max only; vec12's silent non-writes were never
    explained): keep, or gate to "Apple M5 Max" as E-W6b-11/12 did. Owner pack: `metal_o3` and
    `o3_bivariate_timings`; `SP1_GPU_ZEROCHECK_BIV_G=1` reverts.
  - **(d) WH1 eager commit on other chips**: an owner A/B (`SP1_METAL_EAGER_COMMIT=1` vs `0`, 3+3 processes) before
    the default leaves "Apple M5 Max". Also rebuild O2's owner pack on the merged tip so other Macs validate O5's
    finalize and fused kernel in device-round mode.
  - **(e) Hand-off levers** (WH1 §8.2): O7 overlap at 24 GB (~0.7-0.9 s), O11 at 24 GB (~0.35 s), running the
    lift's CPU verification after the task reports (0.2-0.6 s; changes when a failed verification fails the task),
    keeping the trimmed 4 GiB arena chunk (~0.07 s, costs memory).
  - **(f)** Regenerate PARITY §3 (generated getter table; O3 ported the vec2/vec4 getters) at the next gate that
    touches it.
  - Carried: E-W6b-6 (b) items still open (O2/SB1 packs on M1/M2, overlap on 64 GB+), W8 scope.
- **E-W7-7. Process notes.**
  - The `--light` 2 GiB cap refuses some crate tests (`sp1-gpu-merkle-tree` `test_poseidon2_koala_bear_16`,
    `sp1-gpu-logup-gkr` and `sp1-gpu-zerocheck` lib tests); they pass under exclusive `gpu-run`. `t3_status.sh`
    already re-runs over-budget tests that way.
  - Linux-target checks of crates whose dev-dependencies build `ring` cannot run on this Mac (no
    `x86_64-linux-gnu-gcc`); the sys and zerocheck lib checks pass (C1 owns the rest).
  - The merged tree's metallib now lives at `target-merge/release/build/sp1-gpu-sys/<hash>/out/` (no longer
    `sp1-gpu-sys-<hash>/`); pick the newest by mtime for `SP1_METALLIB`.
  - Several items' A/Bs ran while other agents used the CPU (GPU exclusive); this gate's quiet-machine A/B
    reproduces their summed gain (-5.6 % product vs -5.82 % net at 2^28).
- **E-W7-8. Disk.** See the gate report for the free space after the commit. Deletable: the merged item worktrees
  `deps/sp1-wt-{LH1,O5,WH1,O3}` (targets already deleted) plus the older merged `deps/sp1-wt-*` (E-W6b-8);
  `target-merge/tmp`; scratch `scratch/sp1/W7/{LH1,O5,WH1,O3}` review dirs and binaries, the merge dirs' server
  binaries, and `scratch/sp1/W7/GATE/{bin,home-wb}`. Keep `deps/sp1-wt-IT1` and `scratch/sp1/W7/IT1` (re-merge),
  `target-merge/release`, the O2/SB1 owner packs, `scratch/sp1/leads/LEADS.md` and the `GATE.log` indexes.
- **E-W7-9. Owner decisions (2026-12-01) on E-W7-6 (a)-(d).**
  - (a) IT1: accepted once re-merged. The +0.158 s first proof after a trim on the 16 GiB tier is accepted; the
    default stays `SP1_METAL_IDLE_TRIM_SECS=30` (5 s floor, 1 s keyless grace) on every tier.
  - (b) BASELINES bands widened to the measured base, which the W7 start and the merged tree share: 2^28
    `phys_footprint` lifetime max 16.01-16.10 GiB; 16 GiB tier to 15.12 GiB; Groth16 group bound ~19.6 GiB median,
    single rounds to 19.83 GiB. This is documentation; no tier, cap or charge changes.
  - (c) O3's vec4 bivariate kernel becomes the default on "Apple M5 Max" only (as E-W6b-11/12); other GPUs keep
    G = 1 (the scalar kernel) until the owner pack (`metal_o3`, `o3_bivariate_timings`) passes on one.
    `SP1_GPU_ZEROCHECK_BIV_G` still overrides both ways. Code change after the KS1 re-gate, with IT1's re-merge.
  - (d) WH1's eager commit stays on "Apple M5 Max" only until an owner A/B on another chip; O2's owner pack is
    rebuilt on the merged tip so other Macs validate O5's fused kernel and finalize.
  - (e) Hand-off levers (owner decision 2026-12-01, until more hardware is tested): O7's overlap and O11's
    commit-only cache stay off on the 24 GB tier until a real 24 GB Mac runs them (E-W6b-10 unchanged); the lift's
    CPU verification stays before the task reports (no change to when a failed verification fails the task) until
    more Mac models pass the owner packs; the trimmed 4 GiB arena chunk is neither kept nor pre-created (it would
    undo IT1's idle trim).
- **E-W7-10. IT1 merged** (`c579b88e8`, branch `sp1metal/IT1` at `133f182aa`: the merge of `e1ef39d09` plus the
  H3 citation on `server.rs`'s idle-trim comparison). Merge gate (`scratch/sp1/W7/merge-IT1b.log`): metal and
  `SP1_GPU_BACKEND=none` checks, strict `metal_policy_arms` 2/2 and `metal_kernel_table` 11/11, IT1's unit tests,
  fmt, clippy. Interleaved A/B against `e1ef39d09` (2+2 processes, n = 6 per arm, quiet, load 2.3-4.4 after one
  7.1 start): zkop-mix compressed **11.340 → 11.325 s (-0.13 %)** at 2^28, **18.560 → 18.561 s (+0.01 %)** at
  16 GiB with the arena off; no trim fired in the back-to-back loop. Det mode: the compressed proof is accepted
  (byte-equal to the CPU golden), also after a trim and refill (`T2P_TRIM_BETWEEN=1`). **Idle after the last
  `Destroy`**: `phys_footprint` **10.35 → 6.62 GiB** at 2^28 (GPU-resident 9.56 → 5.82) and **13.52 → 5.12 GiB**
  at 16 GiB (12.73 → 4.34), the trim 1.2 s after the `Destroy`. First proof after a 10 s idle with a trim against
  a warm proof: **+0.081 s** at 2^28 and **+0.167 s** at 16 GiB (n = 3 each; the same idle without a trim
  +0.049 / +0.107 s), accepted by E-W7-9 (a). Peaks with trims stay inside the E-W7-9 (b) bands (13.56 / 16.07
  and 12.73 / 14.99 GiB). Default `SP1_METAL_IDLE_TRIM_SECS=30`, unchanged.
- **E-W7-11. Final pre-merge check on `b42eb2533`: PASS** (code `a0350e139`; log
  `scratch/sp1/W8pre/FORK/FINAL.log`).
  - `sp1-gpu-sys` T3 (c1 + c2): **411 pass, 0 fail, 73 ignored**. The 410 of the W7 gate plus IT1's
    `metal_alloc` idle-trim test.
  - `make metal-gates`, split per setting, on the tip metallib (sha256 `f5b7e9fceb9a3981`, the W7 gate's):
    PASS. `metal_audit` 270 kernels, sbar=0.
  - Det mode: the compressed zkop proof is byte-equal to the CPU golden (transcript `69e9fb477625…`), and
    the core shard is accepted. Groth16 fixed randomness (B4 oracle, helper entry): **8/8 byte-equal**.
  - `SP1_GPU_BACKEND=none` checks pass, and the `x86_64-unknown-linux-gnu` check of `sp1-gpu-sys` passes.
    `sp1-gpu-zerocheck` cannot be cross-checked on this Mac: `ring` needs a Linux C toolchain (E-W3-7).
  - The zerocheck (26/26) and logup-gkr (6/6) lib tests pass under exclusive gpu-run, and so do IT1's
    tests (6/6).
  - zkop-mix compressed `stark_secs`, n = 9 per setting: **11.304 s at 2^28** (+0.04 % vs 11.30) and
    **18.577 s at 16 GiB with the arena off** (+0.15 % vs 18.55). Peaks are inside the W7.6 bands:
    16.07-16.08 GiB and 14.87-15.07 GiB.
- **E-W7-12. SB1 M2 pack run on a 16 GB M2 (applegpu_g14): PASS, 0 unexpected.** Owner run of
  `scratch/sp1/W5/SB1/m2pack/sp1-sb1-m2pack.tar.gz` (sha256 `2c8c53a0…`, unchanged since E-W5-9) on
  2026-12-02, about 22 min in all; owner-side results tarball `results-sb1-20261202-202302.tar.gz` (not copied
  here). Closes E-W5-10 (c) and the SB1 half of E-W6-8 (b).
  - **new.metallib: 15/15 PASS.** Challenger 5/5, warp stress 10/10 runs, gkr device rounds 3/3 runs (6/6
    each), jagged cached 3/3 (364 s).
  - **old.metallib: 15/15 PASS.** The same steps; jagged cached 355 s.
  - **Negative steps (neg.metallib) fail as expected:** challenger (3 of 5 fail, `metal_transcript.rs:430`
    and `:771`), gkr device rounds (5 of 6 fail, `metal_logup_gkr_round.rs:1372`), jagged cached
    (`metal_jagged_assist.rs:235/266`). The round-by-round control passes on neg (185 s), as expected.
  - **What it decides:** SB1's form is correct on applegpu_g14. The old form did not show the fault on this
    M2 either, so the pack neither confirms nor rules out the risc0 `f402661b0` fault class for SP1's kernels;
    E-W5-6's rule (no SIMD-group barriers) stays binding. The O2 pack on M1/M2 is still owed (rebuild it on
    the tip first; the E-W6-8 pack predates O5).

## Rebase onto hemilabs/sp1 `02d758e20` (2026-12-02)

- **E-W8-1. The port is rebased onto hemilabs/sp1 `02d758e20` on the new branch `zkminer/metal-rebase`;
  re-qualified with E-W7-11's gate: PASS** (note `notes/REBASE-02d758e20.md`, log
  `scratch/sp1/W8pre/FORK-REBASE/`). **Every sha cited above this entry, and in the notes written before
  it, is on `zkminer/metal`** (unchanged at `a9564320b`); the note maps each of its 314 commits to its
  rewrite (`63bd23b41` is `a9564320b`'s). All 314 commits and 84 merges kept, same parents, authors and
  messages; each tree rebuilt as "the commit's tree with upstream's 53-file delta merged in" (the plain
  `--rebase-merges` result lost evil-merge content in 5 files and was not kept). 5 commits needed hand
  resolutions (`builder.rs` 11 GB tier vs the Metal tier table, `prep_cache.rs`, `plonk/prover.rs`,
  `groth16_queue.rs` x2, `transport.rs`).
  - **Metal follow-up** (`1ac2547e5`, `5ea857dd9`, `eca4c4b86`): upstream #22 changed two device structs the
    Metal kernels read (`JaggedFirstRoundPolyRaw` 48→56 bytes, `ChunkStatic` 104→112): MSL structs,
    probes and test mirrors follow; the factored jagged two-round kernels are ported (272 kernels);
    `SP1_GPU_ZC_INF` stays off on Metal (not ported, PARITY); kernel table 282 getters / 186 live; H3 arms at
    upstream's new backend sites.
  - **Upstream features:** #25's `SP1_PROGRESS_FILE` works on the Metal server unchanged (same
    `SP1LocalNode`; seen during a gate run); #24's out-of-GPU-memory reporting applies unchanged (Metal's
    budget refusal surfaces as the `AllocError` text it matches; not exercised); #29 and the other
    Windows/HIP/SYCL changes have no macOS path.
  - **Gate vs E-W7-11:** T3 sp1-gpu-sys 413 pass / 0 fail / 73 ignored (+2 new tests); make metal-gates
    PASS, kernels 272, sbar=0; det compressed and core zkop accepted, transcripts `69e9fb477625784a` and
    `7844abe2b3f18a43` = the CPU goldens (none regenerated); Groth16 fixed randomness 8/8 byte-equal;
    zerocheck 28/28 (+2 upstream), logup-gkr 6/6, IT1 5/5 + 1/1; none-backend and Linux checks as
    E-W7-11. **zkop-mix stark_secs 11.124 s at 2^28 and 18.291 s at 16 GiB arena off (n=9 each), -1.6 %
    both** (E-W7-11: 11.304 / 18.577), footprint inside the bands.
  - Not pushed; the zk-miner kit built from this branch is KIT-FORK2 (zk-miner `docs/metal-port-notes/SP1-FORK2.md`).
