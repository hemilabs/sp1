## Critique of `sp1-gpu/docs/metal-port/PLAN.md` (independent review, 2026-11-22)

I checked the plan's claims against the SP1 code at `deps/sp1-metal` (d20bbb645) and zk-miner `metal-3.1-v2` (4d61d56), and tested the Metal-behaviour questions with probes (Apple metal 32023.922, macOS 27.2.1, M5 Max). Relative paths are under `sp1-gpu/crates/` unless noted. I did not change PLAN.md and made no commits. Probes are in `/Users/user/zkminer/scratch/sp1/P0/critic/`.

### 1. Verdict

**Sound overall, but not ready to bind as written.** The wave structure, process rules and non-goals are right, and the risc0 lessons are carried over well. Five problems must be fixed before W1 starts:

- **Proof determinism is impossible as specified.** PoW grinding is a race on both the GPU and the CPU, so Goal 1, G-DET and the I6/V4/V5 gates cannot pass.
- **Residency is not optional.** If a kernel reaches a buffer only through a pointer stored in a struct and that buffer is not made resident, the run returns wrong results with no error. The plan's "explicit binds" fallback cannot cover pointers held in device memory.
- **Several "zero work" assumptions are false:**
  - GPU tracegen is forced on for the Global chip and 8 recursion chips; there is no switch.
  - The host ABI has 7 live non-getter entry points beyond the 49 runtime functions.
  - Zerocheck has 37 live entry points, not 6.
  - With `BACKEND="metal"`, every `!= "cuda"` branch silently picks the AMD/Intel-tuned paths.
- **Memory sizing will blow up on the first server run.** The sizing code maps this Mac to the largest tier. That pre-allocates about 10 GiB of host trace buffers, all GPU-resident, before any proof starts, and adds about 17.7 GiB per shard. That reaches memguard's 28 GiB kill line. Measuring the CPU path first (P1-MEM-CPU) does not predict this.
- **The score target and the D5 recommendation conflict.** A Mac's score is the geometric mean of its SP1 and RISC Zero figures. Shipping SP1 at the proposed M-2 bar (1.0 M c/s) cuts the Mac's score from 2.72 to about 1.65 M zkOP/s (−39%).

Several probes came back better than the plan assumed. Ticketed look-back scans, the last-threadgroup counter, lambdas in the interpreter loop, and ordering inside one serial encoder all work on M5. Barriers cost nothing measurable. The interpreter uses at most 94 registers. So W2 has less hard work than planned, but W1 and V1 have more.

---

### 2. Binding errata

**E1 (P0). PoW grinding is nondeterministic, on GPU and CPU.**
- **Claim:** §1 Goal 1 says everything is bit-identical to the CPU, "PoW witness and the full proof bytes". G-DET requires "20 repeated runs give identical outputs and transcripts". I6/V4/V5 require byte-equal proofs.
- **Evidence:**
  - GPU: `sys/include/challenger/challenger.cuh:176-210` (`grind_fast`). Every thread that finds a witness writes `result[0]` and sets the flag with `atomicExch`; the first one wins.
  - CPU: `p3-challenger-0.4.3-succinct/src/grinding_challenger.rs:32-35` uses `into_par_iter().find_any`.
  - The witness is then observed, so every later query index depends on which witness won.
- **Required change:**
  - Define determinism "up to the grinding witness".
  - Add a deterministic-grind test mode, used only by T2/G-DET/I6. On Metal: smallest witness via a fixed-tree minimum. On CPU: `find_first`, or replay the witness the GPU found.
  - Rewrite G-BX for I6/V4/V5 as: transcripts equal up to and including each grind; proof verifies; byte equality only in deterministic-grind mode.
  - Drop "PoW witness" from Goal 1.

**E2 (P0). Residency is mandatory; missing residency fails silently.**
- **Claim:** §3.3 makes `useHeap`/`useResources` the default, with explicit `[[buffer(n)]]` binds as a fallback.
- **Evidence:** `critic/probes/ptr.log`.
  - A struct of `gpuAddress` pointers passed by `setBytes` with `useResource`: 0/1,048,576 wrong.
  - The same without `useResource`: 1,048,575/1,048,576 wrong, status Completed, no error.
  - A pointer table in device memory with `useResource` on every buffer: 0 wrong.
  - An untracked heap with `useHeap`: 0 wrong.
  - SP1 keeps pointers in device memory (`JaggedMle`, `ChunkStatic`, `ChipLayout` tables), so explicit binds cannot cover it.
  - A queue-level `MTLResidencySet` makes buffers resident without any per-encoder `useResource` (`rs.log`: 0 wrong). Adding a buffer costs about 4.4 µs; a commit costs 93-141 µs.
- **Required change:**
  - Delete the explicit-bind fallback.
  - Make residency part of the allocator: every buffer it hands out joins a queue-level residency set (macOS 15+, so fine for the macOS 26 minimum). Commit the set only at flush time, and only if it changed.
  - Keep heap + `useHeap` as the fallback.
  - Add `objc` `msg_send!` bindings, since metal-rs 0.29 has none for residency sets.
  - Move `MTLResidencySet` out of the "Metal 4 non-goal" bullet (§1): it is a macOS 15 API.
  - With `SP1_METAL_DEBUG`, check that every pointer stored in a struct resolves to a resident buffer.

**E3 (P0). Pointer-to-pointer struct members do not compile; metal4.0 does not help.**
- **Claim:** §4.2 says pointer-to-pointer arguments become `device T* device*` tables. P1-PTR is to test whether metal4.0 allows unqualified pointer members.
- **Evidence:**
  - `device uint* device const*` inside a struct bound as `constant Params&` is rejected in metal 3.1, 3.2 and 4.0: "cannot be used in buffer pointee type".
  - Accepted alternatives: `struct PtrBox { device T* p; }; device const PtrBox* tbl` (0 wrong at runtime), or a `device const ulong*` table plus `reinterpret_cast<device T*>(addr)` (0/1024 wrong; `i2p.metal`).
  - Unqualified pointer members are rejected under `-std=metal4.0` too (`m40.metal`).
- **Required change:**
  - In §4.2, use `PtrBox` or u64-address tables.
  - Close the metal4.0 question: no. MSL 3.2 only.

**E4 (P0). GPU tracegen cannot be skipped by doing nothing.**
- **Claim:** "every tracegen chip has host fallback ⇒ first version needs zero tracegen kernels"; W5 is optional.
- **Evidence:**
  - `GlobalChip::supports_device_main_tracegen` returns `true` unconditionally (`tracegen/src/riscv/global.rs:59-61`).
  - So do 8 recursion chips, for both main and preprocessed traces (`tracegen/src/recursion/{alu_base,alu_ext,convert,…}.rs:101`; dispatch at `recursion/mod.rs:21-33,129-141`; partitioned at `tracegen/src/lib.rs:82,170`).
  - Only the RISC-V ALU chips have an env switch (`SP1_GPU_TRACEGEN`, `riscv/mod.rs:31-49`).
- **Required change:** add a Metal gate, `supports_device_* → false` unless `SP1_METAL_GPU_TRACEGEN` lists the chip, as a W2 item before I6. Otherwise every core shard (the Global chip) and V4 call kernels that do not exist yet.

**E5 (P1). The host ABI is not just "49 functions + getters".**
- **Claim:** §3.1/§3.2/H2: 49 runtime functions plus 267 getters, 174 live.
- **Evidence:**
  - 272 `-> KernelPtr` getters are declared and 175 are live (`critic/live_getters.py`, `getters_live.txt`).
  - 7 live non-getter C entry points exist:
    - `sppark_init` (via `dft_init_default_stream`), `dft_init_twiddles`, `batch_coset_dft` (`sys/src/dft.rs:20-34`, used by `basefold/src/encoder.rs:127-155`);
    - `zerocheck_coop_smem_cap`, `jagged_fold_metadata_block_dim`, `jagged_fold_metadata_section_size`, `logup_gkr_device_rounds` (`sys/src/kernels.rs:68,142,143,213`).
  - On CUDA, `batch_coset_dft` is sppark, not `kb_ntt` (`lib/ntt/CMakeLists.txt:29-31`). HIP uses `kb_ntt.cu`; SYCL uses `lib/sycl/ntt.cpp` (434 lines).
- **Required change:**
  - Add these 7 to §3.1 and H1d/X3.
  - The H2 coverage test must list every `extern "C"` in `sys/src/*.rs` that a non-test crate references, not just `runtime.rs`.
  - X3 states its source (`kb_ntt.cu` or SYCL `ntt.cpp`) and must match the `is_bit_rev` ordering bit for bit.
  - Fix the counts to 272/175.

**E6 (P1). Zerocheck: 37 live interpreter entry points, AMD-tuned defaults, and only three register tiers actually used.**
- **Claim:** I3b has "6 kernels" tiered by `MAX_REGS`; I3c re-tiles the 96 KB cooperative kernel.
- **Evidence:**
  - Live entry points (`getters_live.txt`):
    - generic sequential kb/ext × {32…1024} (12);
    - wave-uniform (5);
    - bivariate (6);
    - bivariate_vec 2/4/12 (3);
    - vec4_uniform (3);
    - cooperative (4).
  - These come from about 5 source templates (`lib/zerocheck/sequential.cu:126,439,542,644,785,942`).
  - `tuned_defaults()` is `BACKEND != "cuda"` (`zerocheck/src/prover.rs:1320`). So Metal would inherit the AMD paths by default: uniform kernels (VGPR/`readfirstlane`), coop-wide mode 2, and min-cost 100.
  - The cooperative path sizes itself from `zerocheck_coop_smem_cap()` (`prover.rs:1258-1263`). If that returns 32 KB, the 4096-instruction code table alone takes 32 KB, `coop_max_phys = 0`, and the cooperative kernel is never chosen.
  - Measured with sp1-gpu-air's own compile path (`critic/zcstats.log`):
    - core RiscvAir: 122 chips, 6,235 sequential chunks, 1.67 M instructions; max_reg is at most 94. Tier use is {32: 4,359; 64: 1,783; 128: 93}.
    - compress: max_reg 76. wrap: 17.
- **Required change:**
  - I3b ports the generic sequential and bivariate templates for tiers 32/64/128 only, plus vec4 if measured faster.
  - The Metal host side asserts max_reg ≤ 128.
  - Metal gets its own zerocheck policy (uniform off; cooperative off via a 32 KB cap).
  - I3c becomes "return 32 KB; cooperative auto-disabled; optional later O-item".
  - I3d's PSO budget must allow for 1.67 M bytecode instructions across 122 chips: specialise only the chips zkop-mix actually hits.

**E7 (P1). Look-back and last-block patterns are less dangerous than §4.9 assumes.**
- **Claim:** all inter-threadgroup waits become multi-pass; `round.cu:357` becomes a second dispatch; I4c is a prerequisite of I4b.
- **Evidence:**
  - Both spin sites take a dynamic ticket with `atomicAdd(BlockCounter)` (`scan.cuh:69-75`, `fold_metadata.cu:50-55`), so a threadgroup only ever waits on one that has already started.
  - Probe (`lb.log`): ticketed look-back was correct with no hangs at 1K and 16K threadgroups × 1,000 runs and 64K × 200 runs. Cost is about 0.4 µs per threadgroup hop (64K threadgroups take 26 ms).
  - The static-blockIdx control fails as expected: 2,750 spin timeouts, 20/20 runs wrong.
  - The last-threadgroup counter with `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` was correct in 2,000/2,000 runs.
  - `round.cu:357` is a threadfence reduction with no spin. SYCL already turns it off by having `logup_gkr_device_rounds()` return 0, which falls back to host rounds (`round.cu:636-642`, `logup_gkr/src/sumcheck.rs:1152`).
  - `scan.cuh` is used only by the septic-curve scan for Global-chip tracegen (`cuda/src/scan.rs`), so it is not on the IOP path.
- **Required change:**
  - Allow ticketed look-back on Metal, with a multi-pass fallback behind a switch and a `check_this_mac.sh` run on M1-M4.
  - I2b starts with `device_rounds = 0` (the SYCL path), then ports the finalize with device-scope fences.
  - Drop I4c as a dependency of I4b; move it to G2.

**E8 (P0). Memory sizing on unified memory picks the worst tier and pre-allocates about 10 GiB of GPU-resident buffers.**
- **Claim:** §2.2 promises zero-copy "no double copies". S12 sizing comes "from the working set". V1 runs after V0.
- **Evidence:**
  - `gpu_memory_gb()` is `ceil(total) + 4` (`prover_components/src/builder.rs:88-91`). With 28.08 GiB here that gives 33, which selects:
    - the full `ELEMENT_THRESHOLD` of 402,653,184 elements (`builder.rs:157`);
    - `trace_buffer_count = 4` (`:98-104`);
    - `separate_recursion_stream` (`:49-55`);
    - `groth16_gpu = true` (`:500`);
    - `drop_ldes` and `recompute_gkr` both off.
  - All four provers (core, recursion, shrink, wrap) pre-allocate their pinned trace buffers at Setup (`components.rs:new_cuda_prover`, `builder.rs:462-485`): about 6.5 + 2 + 0.5 + 1.4 ≈ 10.3 GiB. Through S8 these become GPU-resident shared buffers.
  - Tracegen output is copied H2D into separate device tensors (`jagged_tracegen/src/lib.rs:941,1580`), so both copies live in the one memory pool.
  - memguard stops at 24 GiB and kills at 28 GiB of GPU-resident memory on this Mac (`~/zkminer/bin/memguard`).
  - A 16 GB Mac (working set about 10.7 GiB) gets 15 and panics at `builder.rs:115` ("must be at least 16GB").
  - The default 402M threshold on CPU already ran away to 80 GB (P0).
- **Required change:**
  - Move S12 and S8 into W1 (H1a), before any server or in-process E2E run, with an explicit Metal tier table that never takes the >30 GB branch.
  - Defaults: 1-2 trace buffers per prover; build shrink/wrap provers lazily (not in compressed mode); `drop_ldes` and `recompute_gkr` on; `groth16_gpu = false`; no separate recursion stream until measured.
  - Delete "no double copies" or add an item that lets the device tensor view the pinned buffer directly (Metal only).
  - Make GPU-resident bytes (`currentAllocatedSize` plus the per-phase peak) the binding metric next to `phys_footprint`.

**E9 (P1). The `stark_secs` definition is already known, and it puts recursion in the score.**
- **Claim:** P1-BUILD is to confirm whether `stark_secs` is core+compress.
- **Evidence:** the benchmark times `prove(...).compressed().run()`, which includes execution, core and the compress tree, with key setup outside the timer (`zkminer-prove-sp1/src/main.rs:3355-3371`). The wrap is timed as Groth16 minus compressed (`:3387-3406`). Median of up to 3 runs within 60 s after a 200-iteration warm-up (`types.rs:200-226`).
- **Required change:**
  - Record this as verified and drop it from P1-BUILD.
  - State that the V2 hybrid (CPU compress) cannot score: CPU compress of a 14,966-cycle program alone is about 12.8 s, versus 7.7 s for core. V4 is on the scoring critical path.

**E10 (P1). The parity target and D5 interact through the blended score.**
- **Evidence:** `blended_zkops` is the geometric mean of the SP1 figure and 3.71 × the RISC Zero figure (`types.rs:177-195`). The Mac's current 2.72 is RISC Zero only (0.733 M raw × 3.71). Adding SP1 at 1.0 M gives sqrt(1.0 × 2.72) = 1.65 M zkOP/s.
- **Required change:** in §8 and D5, either gate SP1 at M-3 (about 2.7 M c/s), or score SP1 separately on Metal. See decision X1.

**E11 (P1). Readback cost is submission latency, not the wait mechanism; P1-RB's counting method cannot work in W0.**
- **Evidence (`rb.log`, 64 B readback after a tiny command buffer):**

  | Wait mechanism | Mean | Min |
  |---|---|---|
  | `waitUntilCompleted` | 154 µs | 85 µs |
  | Shared-event spin | 137 µs | 38 µs |
  | Spin on a shared-memory flag | 106 µs | 60 µs |
  | `MTLSharedEventListener` callback (the `cuda_launch_host_function` model) | 147 µs | 88 µs |

  The CPU backend never runs the sp1-gpu host code, so a "CPU-backend dry run" counts nothing.
- **Required change:**
  - P1-RB measures cost only.
  - Readback and callback counts per shard come from an `SP1_METAL_PROFILE` counter in H1c, or from a CUDA box (D6).
  - Make porting the GPU device rounds (logup finalize, GPU challenger) an early perf item; picking a different wait mechanism is not.

**E12 (P2). Ordering and barrier cost: measured.**
- **Evidence (`ord.log`):**
  - In a serial encoder, 4,000 write-then-read pairs touching memory only through `gpuAddress` gave 0 bad reads, with and without `memoryBarrier`.
  - The concurrent-encoder positive control gave 17.2 M bad reads.
  - A tiny dispatch costs 0.17 µs to encode and about 0.7 µs on the GPU; a barrier adds nothing measurable.
- **Required change:** in §3.5, keep barriers as free insurance and drop "P1-ORD measures the cost". Never use the concurrent encoder without explicit barriers.

**E13 (P1). Launch also needs a threads-per-threadgroup check.**
- **Claim:** §3.1 checks only the 32 KB threadgroup-memory limit.
- **Evidence:** the Rust side hard-codes block sizes (for example 256/512 in `challenger/src/grinding_challenger.rs`). A pipeline's `maxTotalThreadsPerThreadgroup` can fall below 1024 for register-heavy kernels, and on older GPUs.
- **Required change:** on every launch, assert `block ≤ pso.maxTotalThreadsPerThreadgroup` and that the block is a multiple of `threadExecutionWidth` where the kernel assumes 32-wide; fail with the kernel name.

**E14 (P1). Deployment target and macOS 26.**
- **Evidence:**
  - The default compile records `air64_v29-apple-macosx27.2.0`; with `-mmacosx-version-min=26.0` it records `air64_v28…26.0.0` (probe).
  - The zk-miner kit sets the minimum through `ZKMINER_MACOS_MIN` and refuses `MACOSX_DEPLOYMENT_TARGET` (`Makefile.mac:134`, `packaging/macos/README.md:15`).
- **Required change:**
  - H0's `sys/build.rs` uses the kit's minimum macOS (26.0) and includes it in the metallib cache key.
  - The IR gates use the same flags.
  - O8 archives are built per OS, so a macOS 26 machine is needed.

**E15 (P1). BACKEND-string branches.**
- **Claim:** "26 backend branches only".
- **Evidence:** there are 61 `BACKEND`/cfg references across 21 files (excluding `build.rs`). The ones where `"metal"` silently picks a non-CUDA arm:
  - `zerocheck/src/prover.rs:1275,1320`;
  - `builder.rs:49-55,500`, plus the tier code that tests `"cuda"`;
  - `server/src/main.rs` (removes `CUDA_VISIBLE_DEVICES`; fine);
  - `logup_gkr/src/sumcheck.rs:82`;
  - `merkle_tree/src/single_layer.rs:315`.
- **Required change:** a dedicated item, H3 "Metal policy audit", owns every `BACKEND` comparison and gives each an explicit Metal arm.

**E16 (P2). The CUDA Groth16 rationale in §1 and D1 is selectively quoted.**
- **Evidence:** CUDA uses a separate `groth16_gpu_helper` process. On an RTX 5060 Ti it took 13.8 s versus 18.5 s for CPU gnark (`builder.rs` comment above `:500`); HIP in-process took 19.5 s versus 36.9 s. The "59.7 s vs 53 s" figure is one small-proof data point.
- **Required change:** restate D1's evidence as "GPU Groth16 gains 25-50% elsewhere; out of the beta for scope reasons", not "it does not pay".

**E17 (P2). Smaller corrections.**
- Merge P1-PTR's lambda question: lambdas in the loop with runtime-indexed registers are correct under MSL 3.2 at -O2 and -O0, for both 4-byte and 16-byte registers, including 16 KB of private registers per thread (`interp.log`, `interp_ext.log`). The R17 stress gate still applies.
- `maxBufferLength` is 21.06 GiB here; a fresh 1 GiB buffer costs 58 ms on first touch (`lim.log`). The caching allocator is a performance requirement, not just a memory one.
- `sp1-gpu-cudart` already keeps a per-stream block cache (`cuda/src/stream.rs:471-545`), and every task owns a main stream and an auxiliary H2D stream joined by events (`task.rs:272-287`). H1a must not double-cache, and H1b must support cross-queue event waits from day one.
- `core_setup_checks() = 2` for GPU components (`prover_components/src/components.rs`): two device setups per proof. Decide this for Metal (X5).

---

### 3. Missing items

| New ID | Item |
|---|---|
| H3 | Metal policy audit (E15): every `BACKEND`/cfg branch, zerocheck policy (E6), logup device rounds (E7), coop cap. |
| H1e | Residency-set layer (E2) plus pointer-resolves-to-resident check in debug mode. |
| G0 | Tracegen gate for Global + 8 recursion chips (E4); prerequisite of I6 and V4. |
| V1′ | S12/S8 Metal tier table, lazy shrink/wrap provers, trace-buffer counts (E8). In W1, not W3. |
| T3 | Reuse the existing GPU-crate tests: about 120 tests across air, basefold, challenger, commit, cuda, jagged_*, logup_gkr, merkle_tree, shard_prover, tracegen, zerocheck. Several already compare CPU against GPU (e.g. `test_zerocheck_uniform_kernel_bit_identical`). Running them on Metal is the cheapest conformance suite; T2 then only covers gaps. |
| T2′ | Replace the per-stage DualBackend with a recording challenger: log every observe/sample on the CPU and Metal provers for the same shard, and report the first divergence. Stage-typed CPU/GPU inputs differ (slop types vs device `JaggedMle`), which makes the plan's T2 several items. Add deterministic-grind mode (E1). |
| T4 | Tooling for SP1: `gpu-run` exports only `RISC0_METAL_MAX_WORKING_SET_BYTES` (`gpu-run:100`). Either honour that name in SP1 or extend gpu-run. Define SP1 light/heavy/huge classes, and GPU-resident-memory limits against memguard's 24/28 GiB. |
| C1 | Fork CI for non-Mac targets: Linux CUDA/HIP/SYCL and Windows builds of the fork must still compile before zk-miner bumps the pin. Every fork change ships to all vendors, and "cfg audit" (G-REG) is not a build. |
| SEC1 | Security review scope (V7 names it but scopes nothing): unsafe C ABI with interval-map pointer resolution; GPU out-of-bounds writes land in shared buffers the host also uses; `/tmp/<name>-<id>.sock` permissions; unsigned binary; fault-word handling. |
| KS1 | Product kill switch: a zk-miner config/env to disable SP1-on-Metal per host, and default-off until D5's bar. The worker already verifies before submitting (`main.rs:3168-3183`), but a bad build would still burn claims. |
| ZS11 | Dispatcher coexistence: extend the existing Metal idle-reclaim / `make_host_room` logic ("~23 GB of them for an idle SP1 worker", `dispatcher.rs:494-501,654-682`) to the SP1 worker plus server group. RISC Zero and SP1 must not both hold unified memory. |
| ZS12 | Small-Mac path: the 24 GB tier and a clean refusal on 16 GB (today it panics at `builder.rs:115`). Owner hardware runs: M1/M2 (16-24 GB) and an M4 Pro. |
| O12 | Sustained/thermal run (risc0 had one): 10 back-to-back zkop-mix proofs, footprint drift, idle footprint after `Destroy`. |
| D-docs | `BASELINES-SP1.md`, `TRANSLATION.md` (F3 has it), user README/kit docs (ZS6 has Z17). Fine; add an errata section to PLAN.md after W0, as risc0 did. |

---

### 4. Re-ordering and estimate changes

- **R1.** Move S12/S8 (V1′) and G0 into W1/W2. V0 cannot run safely before them.
- **R2.** Treat V2 (hybrid) as bring-up only. V4 (Metal compress) gates ZS4 benchmark work and any D5 decision, because `stark_secs` includes compress (E9).
- **R3.** Move P1-RB's count after H1c (or to D6). P1-PTR, P1-ORD and P1-LB are largely answered by these probes; shrink them to running `run.sh` on M1-M4 via the owner. Demote P1-MEM-CPU: CPU-path memory does not predict GPU-resident Metal memory (E8). Keep one bounded zkop-mix compressed CPU run for O5.
- **R4.** I3c collapses into I3b (E6). I4c moves to G2 (E7). I2b starts on host rounds.
- **R5.** Add H3 and H1e to W1. That makes W1 19-20 items.

**Estimates:**
- **W0:** about 0.5 day after this critique.
- **W1:** 3-4 days. The runtime is larger than the SYCL one: `lib/runtime/stream.cu` is 1,607 lines, plus residency, the policy audit and V1′.
- **W2:** 5-7 days, not 3-5. The work is about 18k lines of kernel source hand-ported, with no generator. Zerocheck host policy (`prover.rs` is 3,550 lines) has to be read to choose the kernel subset. Every IOP E2E runs serially under the single heavy SP1 lock.
- **W3:** 3-4 days, with V4/V5 on the critical path.
- **Correct E2E:** about 12-16 days (plan: 8-12). Beta-ready: about 16-21 days.
- **Disk:** 53 GB free now, and `deps/risc0-3.1` alone holds 48 GB. Four chains each with a server-size target directory will not fit; cap at 2 server-building worktrees, or prune first (decision X6).
- The critical path is H0 → H1a/b/c → K1 → I3a → I3b → I6 → V0 → V4 → V5 → V8: about 10 serial items with review rounds. Adding chains does not shorten it.

---

### 5. Probe results

All probes are in `/Users/user/zkminer/scratch/sp1/P0/critic/probes/`; `run.sh` rebuilds and reruns them. GPU runs used `gpu-run --light` and stayed under 2 GiB.

| Probe | Result | Log |
|---|---|---|
| Struct of `gpuAddress` pointers via `setBytes` + `useResource` | 0 wrong | ptr.log |
| Same without residency | **1,048,575 wrong, no error** | ptr.log |
| `PtrBox` pointer table in device memory | 0 wrong; `device T* device*` member rejected at compile time (3.1/3.2/4.0) | ptr.log |
| Untracked heap + `useHeap` | 0 wrong | ptr.log |
| `reinterpret_cast<device T*>(ulong)` | works | ptr.log |
| `MTLResidencySet` on the queue, no `useResource` | 0 wrong; add 4.4 µs per buffer, commit 93-141 µs | rs.log |
| metal4.0 unqualified pointer members | rejected | m40.metal |
| Serial-encoder write→read via `gpuAddress`, 4,000 pairs | 0 bad with and without barrier; concurrent control 17.2 M bad | ord.log |
| Dispatch / barrier cost | 0.17 µs encode, about 0.7 µs GPU per tiny dispatch; barrier ≈ 0 | ord.log |
| 64 B readback round trip | 106-154 µs mean for every mechanism | rb.log |
| Ticketed look-back, 1K/16K/64K threadgroups | correct, no hang; 0.4 µs per hop | lb.log |
| Static-blockIdx look-back (control) | deadlocks / wrong, 20/20 | lb.log |
| Last-threadgroup counter, device-scope fences | 2,000/2,000 correct | lb.log |
| Interpreter shape (runtime-indexed registers + switch + lambda in loop), 64/1024 × u32 and 128/1024 × 16 B registers, -O2/-O0 | 0 mismatching rows | interp.log, interp_ext.log |
| Device limits | `maxBufferLength` 21.06 GiB; working set 28.08 GiB; Metal4 family yes; 1 GiB first touch 58 ms | lim.log |
| Deployment target | default `macosx27.2.0` / AIR v29; `-mmacosx-version-min=26.0` gives AIR v28 | — |
| Zerocheck bytecode stats (CPU-only, from sp1-gpu-air) | core max_reg 94, tiers {32: 4,359, 64: 1,783, 128: 93}, 1.67 M instructions; compress max 76; wrap 17 | `critic/zcstats.log`; crate in `critic/zcstats/` (target deleted) |
| Live getters | 272 declared / 175 live | `critic/live_getters.py`, `getters_{all,live}.txt` |

**Not covered:** M1-M4 behaviour (send `run.sh` to owners), macOS 26, one command queue versus one per stream, and any R17-class reproduction in real SP1 kernels.

---

### 6. Extra decisions for the owner

- **X1 (blocks D5).** Scoring: accept that SP1 joins the Mac score only at M-3 (about 2.7 M c/s), since below that it lowers the blended score? Or change the scoring rule for Metal? Recommendation: hold SP1 behind a kit flag until M-3, or until scoring is changed on purpose.
- **X2.** The deterministic-grind test mode (E1) touches shared challenger code in the fork, but only in test builds. Approve?
- **X3.** The residency-set layer needs hand-written `objc` bindings (metal-rs lacks them). Accept them, given the "no new external crate without asking" rule? `objc` is already a dependency of metal-rs.
- **X4.** Metal defaults that differ from CUDA: `groth16_gpu = false`; lazy shrink/wrap provers; 1-2 trace buffers; `drop_ldes` and `recompute_gkr` on; single stream. Approve as Metal-only defaults?
- **X5.** `core_setup_checks`: 2 (CUDA's guard against bad device setups, about 2× setup per proof) or 1 on Metal?
- **X6.** Disk: delete `deps/risc0-3.1` targets (48 GB) or other stale risc0 worktrees before W1? Otherwise cap at 2 concurrent server-building chains.
- **X7.** Fork CI for Linux/Windows targets (C1): where does it run (hemilabs CI or zk-miner's Docker build), and does it block merges to the fork branch?
- **X8.** Side finding: check that the shipped RISC Zero metallibs are actually built with the macOS 26 minimum (the kit's `ZKMINER_MACOS_MIN` path), since a default build records macOS 27.2.
