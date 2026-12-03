# SP1 Metal port: parity ledger

This ledger lists every place where the Metal backend does something different from CUDA (the reference
backend), together with the item that closes or accepts each difference. PLAN §7 G-PAR closes a row. G-REV
requires each item note to say which rows it changed.

The file was created at the Wave 1 gate on 2026-11-23 from the "PARITY.md rows to add" sections of the
merged W1 item notes (`notes/<ID>.md` on `zkminer/metal` at `a38e4d295`). The rows are copied verbatim, with
one table per item. The last column says how the row ends:
- an item ID: that item closes or measures the difference;
- **none**: the difference is accepted (platform, mechanism or equivalent outcome);
- **approved exception**: the owner accepted the difference in the PLAN.

Later items add rows to their own item's table, or start a new table, and say so in their note. The W1b
continuation items (H1b, H1c, K1, X1–X5, T3, T2′) were added at the W1b gate on 2026-11-23 from their notes on
`zkminer/metal` at `726d0fe9e`, verbatim except that every header reads "Parity item" in the last column. G0
added its own table at its merge. C1 adds none (`notes/C1.md`). The W2 items (I1, I2a–c, I3a, I3b, I3d, I4a, I4b, I5, I6) were
added at the W2 gate on 2026-11-24 (§1b, and §2 "Added at the W2 gate"); rows of earlier tables that a W2 item
changed keep their text and say what changed in the last column.
The W3 items V0, V2, V3 and V6 added their own tables at their merges (end of §1b). The W3 gate on 2026-11-24
added H1f, V4 and T1b from their notes on `zkminer/metal` at `90504778c` (verbatim, after V6; T1b has no rows),
and §2 "Added at the W3 gate" from the W3 merge reviews and the gate's own runs. V5 is not merged (PLAN
"Errata after Wave 3"), so its rows are not here.
The W5 gate on 2026-11-28 (`zkminer/metal` at `59a470175`) added B0-B4's tables from their notes, verbatim,
after B5's (SB1 and B5 added theirs at their merges; B6 has none), marked the rows that B5 closes in their
last column, and added §2 "Added at the W5 gate" from the W5 merge reviews and the gate's runs.

## 1. Rows from the W1 item notes

### H0 (`notes/H0.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Backend selection | `SP1_GPU_BACKEND=cuda`, or nvcc auto-detection | `SP1_GPU_BACKEND=metal`, auto on aarch64 macOS, `BACKEND = "metal"` | none (platform). The policy arms are H3's. |
| Groth16/R1CS GPU entry points | `None` on CUDA (gnark uses ICICLE/sppark only under `groth16-cuda`) | `None` | W5 (B items) ; **W5 gate: closed by B5: on Metal `groth16_entry_points()` and `r1cs_solver_entry_points()` return the Metal hooks (B1-B3), armed in the Groth16 helper (B5 row, §1b)** |
| Kernel build cache | CMake/nvcc object cache in `OUT_DIR` | content-keyed metallib cache in `OUT_DIR` plus `~/Library/Caches/sp1-gpu/metal` | none (build-only) |

### H1a (`notes/H1a.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Device allocator | `cudaMallocAsync` stream-ordered pool, release threshold 8 GiB (>24 GiB cards) or 0 | Caching allocator over shared `MTLBuffer`s (SYCL policy), cache cap half the budget (`SP1_METAL_POOL_CACHE_BYTES`) | none (allocator is backend-internal); cap tuning in W6 |
| Mem-pool release threshold (`SP1_GPU_MEM_RELEASE_THRESHOLD`, `trim_default_mem_pool`) | Honoured by the driver pool | No-op (as SYCL); trimming is `cuda_release_cached_memory` | PAR8 (CUDA memory defaults) |
| `cuda_mem_get_info` | Driver free/total VRAM | Working-set budget less in-use bytes less a 2 GiB host reserve (assumed) | V1′ (calibration) |
| Pinned host memory (`cuda_malloc_host_huge`, `SP1_GPU_PINNED_HUGE_PAGES`) | THP-backed registered memory | Shared `MTLBuffer` contents; no huge-page variant | none (platform) |
| `cuda_host_register` | Page-locks the range | No-copy buffer over the rounded-out pages; succeeds unbacked if Metal refuses | none |
| `cuda_free_live_blocks` | Frees live async blocks before a device reset, trims the pool to 0; later `cuda_free_async` of them is a no-op | Same: frees them, releases the cache; later `cuda_free_async` is a no-op, `cuda_free` still refuses unknown pointers | none |
| Pressure reuse | (driver pool) | SYCL's: smallest larger cached block for requests ≥ 16 MiB, plus a Metal-only bound of 4× the request | W6 (tuning) |
| Default budget vs memguard | — | `recommendedMaxWorkingSetSize` (28.08 GiB), no host reserve at allocation: above memguard's 28 GiB kill line on this Mac | T4, V1′ |
| Budget simulation | — | `SP1_METAL_MAX_WORKING_SET_BYTES`, `SP1_METAL_BUDGET_SCOPE`, `SP1_METAL_HOST_RESERVE_BYTES` | T4 (gpu-run alias) |

### H1d (`notes/H1d.md`)

The `batch_coset_dft` / `sppark_init` / `dft_init_twiddles` placeholder row was replaced by X3's rows at the W1b gate.

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| NVTX ranges (`nvtx_range_start/end`) | NVTX ranges when built with NVTX | no-op (as SYCL) | profiling item in W6 (`os_signpost`), optional |
| `sp1_profile_flush` / `SP1_GPU_KERNEL_PROFILE` | writes the GPU kernel profile | writes the `SP1_METAL_PROFILE` report, then the O1 kernel profile (`<file>.<n>`) and `SP1_METAL_TIMELINE` events | O1 (closed; see the `SP1_GPU_KERNEL_PROFILE` row) |
| `cuda_sm_count` | multiprocessor count | GPU core count (32 on M5 Max); grids are `2 × sm_count` | none (semantic equivalent); W6 may tune multipliers |
| `sp1_video_memory_budget` | 0 on CUDA (DXGI only on HIP Windows) | 0 | none |
| `zerocheck_coop_smem_cap` | 96 KB | 32 KB (cooperative zerocheck auto-disabled) | PAR4 (H3 policy) |
| `logup_gkr_device_rounds` | 1 | 0 (host rounds, the SYCL path) | I2c |
| `jagged_fold_metadata_*` geometry | 512 / 256 | 512 / 256 (CUDA values) until the Metal kernel exists | I4b |
| PSO creation / cold start | CUDA module load (no PSO) | lazy PSO cache, `SP1_METAL_PREWARM`, offline archive with pre-checksum and fail-on-miss | O8 (archives), ZS9 (prewarm at worker start) |

### H1e (`notes/H1e.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Residency of device memory | Implicit (unified virtual address space) | Queue-level `MTLResidencySet` holding every allocator buffer (`SP1_METAL_RESIDENCY=set`), default on M5 | none (platform) |
| Residency on chips without probe results (M1–M4, macOS 26) | — | `auto` picks the untracked-heap fallback until P1-M14 records the chip | P1-M14 |
| Heap mode under `MTL_SHADER_VALIDATION=1` | — | Every heap buffer also gets `useResource` (validation-layer workaround; debug only) | none |
| `SP1_METAL_DEBUG` pointer check | Device-side faults / compute-sanitizer | Host check of every packed pointer: resolves, in range, resident, and in heap mode covered by the encoder's `use_resident` declaration | none |
| Device budget in heap mode | — | New heaps charged in full and cut to the remaining budget; eviction by whole heaps; a fragmented request is refused with the cache kept (set mode would grant it) | none |

### H2 (`notes/H2.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Getter → kernel resolution | getter returns the `__global__` address | getter returns a tagged id into `KERNELS`; unknown pointer → panic | none (mechanism) |
| Live getters without an MSL kernel (175 today) | all implemented | `Unported`; launching one panics with its name | K1, X1–X5, I1–I6, G0/PAR1–PAR4 per kernel ; **W2 gate: 177 live, 149 ported, 51 unported (PAR1–PAR4, §1b)** |
| Off-path getters (2 test-only, 90 unreferenced) | implemented | `Unported` | PAR13 |
| GPU SNARK entry points (45) | CUDA (groth16/plonk crates, behind their `cuda` feature) | not exported; off the server path while `sp1-recursion-gnark-ffi/cuda` is off; deferred in the audit | W5 (22, Groth16), W7 (23, PLONK) ; **W5 gate: W5 ported the gnark hook path (HIP/SYCL `sp1_groth16_*`, `sp1_r1cs_solver_*`; B1-B3 rows below). The 22 Groth16 symbols of `sp1-gpu-groth16`'s CUDA path (persistent-context MSMs, `dft_bn254`) stay unported and off-path: PAR13 / PAR11 (B2, B3 rows)** |

### H3 (`notes/H3.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Zerocheck wave-uniform kernels (`SP1_GPU_ZEROCHECK_UNIFORM`) | off by default, env-selectable | off; env ignored with a warning | PAR4 |
| Zerocheck cooperative kernels (coop, coop-wide) | chosen per chunk (96 KiB cap) | never chosen (32 KiB cap, `coop_max_phys = 0`) | PAR4 |
| Zerocheck interpreter tiers 256/512/1024 | available | host assert max_reg ≤ 128 (measured 94) | PAR4 |
| Zerocheck bivariate G default (`SP1_GPU_ZEROCHECK_BIV_G`) | 4 (vec4) | **4 (vec4, O3) on "Apple M5 Max" (not Ultra parts); 1 (scalar) on every other GPU (O3G, E-W7-9 (c))**; G = 1, 2 and 4 honoured both ways; G = 12 falls back to the per-GPU default with a warning (vec12 not ported, PAR4) | I3b (measure vec4), PAR4 ; **W2 gate: I3b set Metal to 1 (generic tiered), other values ignored with a warning; vec kernels PAR4, vec4 measurement W6/O3** ; **W7 gate: O3 (`f76993bf8`) ports vec2/vec4 and makes vec4 the Metal default on every GPU family (bivariate kernel -41 % per proof); `SP1_GPU_ZEROCHECK_BIV_G=1` restores the scalar kernel** ; **O3G (owner decision E-W7-9 (c)): the vec4 default is gated to "Apple M5 Max" (as `DEVICE_ROUNDS_VERIFIED_CHIPS`, Ultra excluded) until O3's owner pack passes on another GPU** |
| Zerocheck tuned/untuned defaults (coop-wide 0, min cost 300) | untuned | untuned (= CUDA) | none |
| LogUp-GKR `fill_grid_one_wave` cap (`SP1_GPU_REDUCE_BLOCKS_PER_SM`) | 1 block per SM | uncapped (assumed better: 32 cores) | W6 measurement (A/B switch) |
| LogUp-GKR device rounds | 1 | 0 (host rounds) | I2c ; **W2 gate: I2c ported them, default still 0 on Metal (opt-in `SP1_METAL_GKR_DEVICE_ROUNDS=1`), flip waits on P1-M14 (I2c row, §1b)** |
| Trace prefetch (`SP1_GPU_TRACE_PREFETCH_MIB`) default | 4096 MiB above 24 GiB | 0 | PAR8 (O13 zero-copy first) |
| Preprocessed-data cache (`SP1_GPU_PREP_CACHE_MIB`) default | 2048 MiB above 24 GiB | same rule on the working-set budget | none (V1′/V2 check G-BUD) |
| Host codewords, `SP1_GPU_TRACEGEN`, merkle compress block, `CUDA_VISIBLE_DEVICES` | — | = CUDA | none |
| GPU Groth16 / PLONK crates' `cuda` feature | GPU paths | `compile_error!` on macOS | W5 / PAR11 ; **W5 gate: unchanged (`compile_error!`); Metal Groth16 runs through gnark-ffi's hooks instead (B4, B5); PLONK stays PAR11** |

### V1′ (`notes/V1p.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Sizing key | `ceil(total) + 4` "GB" tiers | working-set budget tiers (`METAL_TIERS`) | V3 (refine), ZS12 (24 GB) |
| Core element threshold | up to 402,653,184 (>30 GB) | 2^27 / 2^28 / 285,212,672 by tier | PAR8 (full threshold on 64 GB+), V3 |
| Minimum memory | panic below 16 "GB" | clean refusal below a 14 GiB budget (16 GB Macs) | ZS12 |
| Trace buffers per prover | 2 (≤30 GB) or 4 | 1 (24 GB tier) or 2 | PAR8 |
| Shrink/wrap trace buffers | allocated at start-up | on first use | PAR8 |
| `drop_ldes`, `recompute_gkr` defaults | on only for small cards | on, every tier (env overrides) | PAR8 |
| Compress prover stream (`SP1_GPU_RECURSION_STREAM`) | own stream above 30 GB | single stream (env overrides) | PAR7 |
| GPU Groth16 (`groth16_gpu`) | above 16 GB | false | W5 ; **W5 gate: closed by B5 for the 32-48 GB and 64 GB+ tiers (tier `groth16_gpu = true`: the Metal GPU prover in the Groth16 helper; `SP1_METAL_GROTH16=cpu` reverts). The 24 GB tier stays false (PLAN E-W5-4; B5 row "24 GB-tier Groth16 prover")** |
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
| CPU Groth16 helper Go heap limit (`GOMEMLIMIT`) | below 18 GiB available | below 18 GiB of the Metal figure (16 GiB budget: yes; this Mac's 28 GiB: no) | V5, W5 ; **W5 gate: rule kept for the CPU helper; the Metal GPU helper uses a fixed 12 GiB (B5 row "Groth16 helper Go heap")** |
| GPU Groth16 / PLONK wrap host-memory check, helper prestart | `mem_available` from `MemAvailable` | the Metal figure; reached only when `SP1_GROTH16_GPU`/`SP1_PLONK_GPU` forces a GPU wrap (`groth16_gpu = false`) | W5 |
| Shrink / wrap prover objects | built at start-up | built at start-up (trace buffers lazy) | V3, PAR8 |
| Shrink setup at engine start (`ShrinkProver::new`) | at start-up | at start-up, in compressed mode too: one 128 MiB shrink buffer; shrink pk kept on budgets ≥ 24 GiB | V3, PAR8 |
| Grown shrink/wrap trace buffers | held for the process (eager) | held for the process once grown (2 x 128 MiB, 2 x 325.7 MiB) | V3, V5 |
| Core trace buffers with 1 core worker | n/a (4-8 workers) | 2 on the 32-48 GB and 64 GB+ tiers, second probably idle | V3 |
| Arena bytes for wrap helpers | HIP arena size | 0 (no arena) | none |
| Core record gate default (`SP1_WORKER_RECORD_TURNS`, sp1-prover `record_gate`) | core-count rule (3 at 12-31 cores, one per 8 cores from 32), capped by 8 GiB of available memory a turn, at least 2 | core-count rule capped by the tier (`max_record_turns`: 2 on the 24 GB tier, 3 above), not by the host-memory figure; this Mac: 3, as before round 1 (env overrides) | V3, PAR8 |

### T1 (`notes/T1.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Kernel IR gates (R17/R18 shapes, i128, cross-TU binding, threadgroup/lane audit) | none (nvcc) | `make metal-gates` | none (Metal-only defence) |
| Determinism stress | none | `run_stress.sh`, 0 diffs + positive control | none (Metal-only defence) |
| Offline pipeline archives | cubin/fatbin built ahead of time | skeleton `metal_aot/build_archive.py` (M5 Max, one OS key verified) | O8 |

### T4 (`notes/T4.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Working-set budget variable | — (VRAM; no budget variable) | `SP1_METAL_MAX_WORKING_SET_BYTES`, else the alias `RISC0_METAL_MAX_WORKING_SET_BYTES` (gpu-run's name), else `recommendedMaxWorkingSetSize`. Dev/test tooling only: the product server sets the SP1 name (V1′/ZS3) | T4 (closed as tooling; no parity item needed) |
| Default budget vs memguard | — | Outside gpu-run the default is still `recommendedMaxWorkingSetSize` (28.08 GiB), with no host reserve at allocation. Under gpu-run every class is at most the SP1 ceiling (22 GiB here). The product default belongs to V1′'s tier table | V1′ |

### F1 (`notes/F1.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `kb31_t::accel_t` lazy reduction | present, used by no kernel | not ported; `operator*` returns the reduced product (as on SYCL) | none, unless a kernel item needs it (then an O-item with G-PERF) |
| `kb31_t(int n)` for n < 0 | undefined-ish (`(uint64_t)n << 32`) | n mod p | none (no kernel passes a negative int) |
| `x ^= (int)p` for p < 2 | `trap` | x^0 = 1, x^1 = x | none |
| `n / a` for an int n ≠ 1 | `trap` | n · a^-1 | none |
| ext `load`/`store` | `int4` vector load/store (16-byte alignment) | plain 16-byte struct copy (4-byte alignment) | none functionally; G-PERF check in the first bandwidth-bound kernel item (K1) |
| ext inverse algorithm | three Frobenius maps (`frobeniusInverse`) | tower norm (same unique result) | none |
| Montgomery multiply | PTX `mad.lo.cc`/`madc.hi` (CUDA), signed `redc` (HIP), 32-bit `mul_hi` (SYCL) | signed 32-bit `mulhi` reduction (measured 1.18–1.36× the 64-bit form) | none |

### F2 (`notes/F2.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Septic extension, curve and digest headers | `kb31_septic_extension_t.cuh` | `fields/septic.h`, bit-exact vs Rust (G-BX above) | none (ported). Global tracegen and the scans themselves are PAR2. |
| BN254 Fr header | sppark `fr_mont` (CUDA); `bn254_t` portable path (HIP/SYCL) | `fields/bn254_fr.h`, bit-exact vs `Bn254Fr` | none (ported) |
| Fr squaring | dedicated schoolbook `sqr()` (HIP) / sppark | `mul(x, x)` | performance only. X2 measures it and ports the dedicated squaring if it pays (O-item). |

### F3 (`notes/F3.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Device `assert` / `__trap` | aborts the kernel; the context reports an error | fault word (buffer 30): the thread continues with a clamped or safe value, the host fails the request with the kernel name after the command buffer | none (equivalent outcome: the request fails); H1c closes the host side |
| Device `printf` | prints | removed | approved exception (PLAN 4.11) |
| `cg::reduce` lane order | CUDA's internal tree | xor butterfly; every lane gets the total | none: identical for the exact operations used (field and integer); a floating-point reduction would need a review |
| Sub-warp shuffles via the free `__shfl*(…, width)` | width argument | not provided; tiles only | none (compile-time error, no silent difference) |

### G0 (`notes/G0.md`, W2 item started with W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Recursion chip GPU tracegen (BaseAlu, ExtAlu, Poseidon2WideDeg3, Poseidon2LinearLayer, Poseidon2SBox, ExtFeltConvert, Select main + preprocessed; PrefixSumChecks main) | always on the device (`supports_device_*` = true) | host tracegen (the CPU prover's `generate_trace_into` / `generate_preprocessed_trace_into`), unless `SP1_METAL_GPU_TRACEGEN` lists the chip; host traces checked bit-exact vs the CPU, poisoned buffers, 6 sizes | PAR1 (removes the gate for these chips) |
| Global chip GPU tracegen (search, decompress, finalize + septic-curve scans) | always on the device | host tracegen, unless `SP1_METAL_GPU_TRACEGEN` lists `Global`; trace, cumulative sum and public values checked bit-exact vs the CPU (10 sizes up to 2^15+1) | PAR2 (removes the gate for Global) |
| `SP1_METAL_GPU_TRACEGEN` | — (Metal only; ignored elsewhere) | comma list of chip names, `all`, or `none`/`0`/empty (default `none`); unknown names are ignored with a warning | PAR1/PAR2 (variable retired once both close) |

### H1b (`notes/H1b.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Streams | `cudaStreamNonBlocking` streams, null = `cudaStreamDefault` | one `MTLCommandQueue` per stream, timeline shared event plus order `MTLEvent`; null = lazily created default stream | none (equivalent) |
| Cross-stream events | `cudaEventRecord`/`cudaStreamWaitEvent` | record commits; `encodeWaitForEvent(order event)` on the waiter | none (equivalent) |
| Host functions | `cudaLaunchHostFunc` (driver thread; blocks the stream) | per-stream callback thread on `waitUntilSignaledValue`; host gate event blocks the stream | none for semantics (mechanism differs from PLAN §3.1's listener, see the note). **Limit: a callback must return within ~5 s** (GPU watchdog on the gate wait); SP1's callbacks are wakers. |
| Event timing | `cudaEventElapsedTime` (~0.5 µs resolution) | `GPUEndTime` difference of the record command buffers | none (profiling only) |
| Error stickiness | context-wide sticky error after a device fault | process-wide sticky error (`device_error`) after any command-buffer failure; waiters stay blocked on the GPU, host waits return the error. A `query` alone (stream or event) reports a dependency's failure on its `NOT_READY` path within one 20 ms poll slice (fix round 2); before that it would have reported `NOT_READY` forever. | none (equivalent; detection latency up to ~20 ms) |
| Enqueue far ahead | launches block when the launch queue is full; `cudaStreamQuery` never waits for another thread's enqueue | each stream has its own queue and holds at most 48 of its 64 command-buffer slots (in flight, open, or being created by racing threads); at that budget it waits for the oldest **without its lock**, and `commandBuffer` is called without the lock and never blocks. `query`, `poll` and event queries never wait for a blocked enqueuer. Callers must not enqueue (or call `pending_value`) while holding a lock one of the stream's host callbacks takes | none (equivalent) |
| Many streams | no practical limit on streams with pending work | one queue per stream, so any number of streams can hold open work at once (160 tested; a shared queue hung at 64, so it was removed). Cost, measured by the round-4 perf reviewer (`/Users/user/zkminer/scratch/sp1/W1/H1b/review-perf-r1/r4review/logs/probes-1.log`, P2; not re-measured): resident host memory +10,384 KiB for 128 live streams with open work (81 KiB each), +85,712 KiB for 512 and +165,008 KiB for 1,024 (about 160 KiB each); creating 1,024 streams took 34.8 ms and create + launch + sync 248.5 ms. At cudart's pool (at most 128 streams) this is about 10 MiB | none (equivalent) |
| Stream destroy | `cudaStreamDestroy` returns at once; the work finishes later | `cuda_stream_destroy` commits, **waits for the stream's GPU work** (not for host callbacks no later work waits for), then calls `alloc::forget_stream`, because the allocator's cached blocks name the stream by its handle and a later stream may reuse the address. cudart destroys streams when a pooled `CudaStream` drops, after its tasks have synchronized, so the wait is normally empty | none (blocking where CUDA is not; not measurable on the task path) |
| Stream-ordered pool reuse | `cudaMallocAsync` pool reuse across streams is ordered by the driver | H1a's cache calls `AllocOrder::order_after(taker, freer)`: record on the freer, `encodeWaitForEvent` on the taker; nothing is encoded when the freer is idle. Sync `cuda_malloc` of such a block and every real release wait for the GPU (`drain_gpu`/`drain_all_gpu`) | none (equivalent) |
| Out-of-bounds device writes | usually `cudaErrorIllegalAddress` (sticky) | silent, and the write lands in other live allocations, also under shader validation | **parity item for H1c (fault word / bounds checks)** |

### H1c (`notes/H1c.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Device assert / trap / out-of-range index | aborts the kernel; sticky `cudaErrorAssert`/illegal address at the next sync | fault word per launch (buffer 30); a non-zero word becomes the sticky device error, naming the kernel, at the next host wait (stream/event/device sync, stream/event query, pageable copy, new command buffer); per launch with `SP1_METAL_DEBUG=1` | none (equivalent outcome: the request fails) |
| Kernel pointer arguments | not checked | not resolved in release mode (deviation from PLAN 3.3); resolved, resident and declared under `SP1_METAL_DEBUG=1` | none (debug mode is the check) |
| Host-wait accounting | n/a | `SP1_METAL_PROFILE`: one count per blocking host wait (outermost only), by kind | none |
| Launch with an empty grid | `cudaErrorInvalidConfiguration` | success, nothing encoded (SYCL's rule) | none |
| Launch-configuration errors | `cudaErrorInvalidConfiguration` / `cudaErrorInvalidValue`, not sticky | error naming the kernel and the limit (block > PSO max, non-multiple for `simd32`, threadgroup memory > 32 KiB, grid > 2^32 per dimension), not sticky | none |
| Unported kernel | n/a | `cuda_launch_kernel` panics with the kernel name; inside `extern "C"` this aborts the process | closed per kernel by K/X/I items (PAR13) |
| `SP1_GPU_KERNEL_PROFILE` | per-kernel GPU timing written by `sp1_profile_flush` | O1: per-kernel GPU timestamps via one compute encoder per dispatch (stage-boundary sampling); blits/fills not timed; extra `threads` column; `<file>.<n>` per flush plus `<file>` at exit; at most 2048 timed dispatches per command buffer (Metal's 32 KiB sample buffer), the rest and any command buffer Metal gives no sample buffer counted in the report's "without valid samples" line; no `SP1_GPU_PROFILE_WINDOW_MS` / idle-gap lines (the `SP1_METAL_TIMELINE` timeline replaces them) | O1 (deviation recorded; PAR13) |
| `SP1_METAL_TIMELINE` / `SP1_METAL_PROFILE` per-shard stage | none (nsys) | O1: Metal-only CPU/GPU timeline file (command buffers, host waits incl. the uncounted back-pressure/destroy/settle waits, stages, shard/proof marks, buffer events, dispatches); each shard proof's threads carry its own stage and task id (E-W2-4), also in the `SP1_METAL_PROFILE` per-stage table | none (Metal-only tooling) |
| Pageable H2D > 4 MiB on a busy stream | `cudaMemcpyAsync` returns after the source is read (driver staging, no full stream wait) | synchronizes the stream, then CPU copy (counted host wait) | O-item (staging ring) |
| Pageable D2H | returns once the data landed | synchronize the stream, then CPU copy (counted readback) | none (same contract) |
| Staging buffers | driver-internal | `newBufferWithBytes` per upload ≤ 4 MiB, outside the allocator budget and the GPU-resident counters, released when its command buffer completes; the command buffer is committed once 64 MiB are staged into it | none (transient, bounded per command buffer) |
| Copy range past the allocation | undefined / illegal address | error naming the pointer; the allocator's size-class rounding counts as addressable | none |
| `bytes:…:ptrs` debug check | n/a | every 8-byte word of such an argument is checked as a pointer: annotate `ptrs` only on structs whose aligned 8-byte words are all pointers or null | H2 (finer annotation if a kernel needs it) ; **W2 gate: I4a added `bytes:<size>:<align>:ptrs<k>` (BytesPtrPrefix)** |
| `SP1_METAL_DEBUG=1` timing | n/a | every launch commits and waits (debug only) | none |

### K1 (`notes/K1.md`, merged at W1b)

Gate correction: the last row's "143 (from 174)" was computed with the generator's old `cfg(test)` cut (fixed by T3, regenerated in `91499a93c`). On the merged tree at `726d0fe9e` the table has 273 getters, 177 live, 65 ported and **128 live getters unported** (see §3).

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| HIP runtime memset / arg-upload kernels (`memsetWordsKernel`, `memsetBytesKernel`, `argUploadKernel`) | HIP only (CUDA uses `cudaMemsetAsync` / pageable copies) | not needed: blit fill and staged uploads (H1c) | none |
| Tiled transpose threadgroup tile | `T[32][33]` padded tile | `T[32*32]` XOR-swizzled tile (same result; keeps the ext kernel at 16 KiB, so it passes under shader validation) | none |
| `partial_lagrange_tiled` with a block other than 256 or n < 8 | out-of-bounds shared-memory access | `FAULT_SHAPE`, nothing written, the request fails naming the kernel | none |
| blockSum cross-block accumulation | `cuda::atomic_ref` `reduce_update_async` (CUDA) / CAS loop (HIP) | CAS loop of field additions (HIP's path), order-independent | none |
| `mle_fix_last_variable_koala_bear_base_base_constant_padding` | declared in Rust, **no CUDA kernel** | Unported (launching aborts with its name) | none (no CUDA feature to match) |
| Remaining unported live getters | — | 143 (from 174) | K/X/I items, PAR13 |

### X1 (`notes/X1.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `SP1_GPU_MERKLE_GENERIC` | selects the generic Merkle kernels (same digests) | ignored: the generated getters cannot read the environment, so the KoalaBear prover always takes the fast/quad path | none (bit-identical digests; tested on Metal with all three layer paths) |
| `SP1_GPU_POSEIDON2_RDNA` | HIP only (RDNA permutation) | n/a | none (HIP-only, non-goal) |
| Poseidon2 KB16 arithmetic | lazy reduction (PTX REDC) | fully reduced values, 32-bit Montgomery multiply | O-item (lazy reduction) if profiling shows it; outputs identical |
| BN254 `compute_paths` / `compute_openings` getters | `computePaths<Bn254>` / `computeOpenings<Bn254>` | the KoalaBear X1 kernels under the BN254 names (same 32-byte digests, same KoalaBear openings) | none |
| KoalaBear Merkle getters (8) and BN254 paths/openings (2) | ported | ported (X1) | closes these 10 `Unported` rows (PAR13 ledger) |

### X2 (`notes/X2.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| BN254 Merkle getters (4) | CUDA generic templates; HIP/SYCL register-resident (`SP1_GPU_MERKLE_GENERIC` selects generic there) | the HIP/SYCL register-resident kernels; `SP1_GPU_MERKLE_GENERIC` ignored (generated getters) | none (same digests; tested against the CPU prover) |
| Grind getters (2) | first wins | first wins | none (ported) |
| `grind_koala_bear_min`, `grind_multi_field32_min` | none | Metal-only getters of the deterministic-grind test mode | approved exception (owner decision X2; test builds only) |
| MultiField32 grind | a full challenger simulation per candidate | the same duplexing computed directly (packed fixed inputs, one permutation per candidate) | none (same witnesses accepted; tested for every pending count) |
| Deterministic-grind test mode | none (`find_any` / first wins) | feature `deterministic-grind` + `SP1_METAL_DETERMINISTIC_GRIND=1`, macOS only: smallest witness on CPU and Metal | approved exception (X2) |
| BN254 permutation arithmetic | HIP montMul leaves x^2, x^4 below 2r | fully reduced F2 `bn254_t` | O-item if profiling shows it; outputs identical |

### X3 (`notes/X3.md`, merged at W1b)

X3 replaces H1d's `batch_coset_dft` / `sppark_init` / `dft_init_twiddles` placeholder row (removed from the H1d table above).

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `batch_coset_dft` / `sppark_init` / `dft_init_twiddles` | sppark NTT (`LDE_launch` + `run_ntt_batch`; small-LDE batched path) | `kb_ntt.cu` port (HIP/SYCL default), bit-identical vs p3 for every size; init builds the tables and PSOs | ported (X3) |
| Fused LDE (`lde_fused.cuh`, `SP1_GPU_LDE_FUSED`) for the encoder's 2^20/2^21 blowup-4 shapes | on by default | not ported; the general path computes the same bits | PAR9 |
| `nvidia-ntt` feature (cuPQC NTT for lg N ≥ 14) | off by default | no effect: the Metal NTT is the only path | PAR9 |
| `SP1_LEGACY_NTT` (HIP/SYCL: sppark / legacy DIF) | n/a on CUDA | not read (one path) | none (HIP/SYCL-only option) |
| `batch_coset_dft_in_place`, `batch_lde_shift_in_place`, `batch_NTT`, `batch_iNTT` | sppark | not exported (no non-test caller) | PAR13 |
| Domain above the two-adicity (lg N > 24) | sppark: undefined / assert | clean error | none (stricter) |

### X4 (`notes/X4.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Merkle launch block sizes (leaf 256, layer 512/128, batched 128, quad 128, batched-small 512 threads / 8 layers, paths/openings/bottom 256) | fixed (HIP: layer 128) | CUDA's sizes fitted below each pipeline's `maxTotalThreadsPerThreadgroup`; batched depths reduced to fit. Equal to CUDA's on the M5. | none (digests independent of the shape; tested with simulated limits 32–256) |
| `compute_paths` launch for a height-0 tree | launched (writes nothing) | skipped | none (no output; avoids the debug pointer check on an empty tensor) |
| Generic batched compress `end_layer` argument | `u32` read as `size_t` (low 32 bits used) | `usize` | none (same value) |
| Merkle host orchestration (`merkle_tree` crate) and query openings | CUDA | ported (X4): commitments, paths, windows and openings bit-exact with the CPU prover and p3 `FieldMerkleTreeMmcs` | closed |

### X5 (`notes/X5.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Device challenger header (duplex, MultiField32, WarpDuplex, warpSumExt) | `challenger.cuh`, `warp_duplex.cuh` | `metal/include/challenger/challenger.h`, same transcripts (tested against Plonky3 for 10^4 programs per mode) | none (ported) |
| Challenger call sites | every observe/sample call inlined | one duplexing site per challenger (`step()`); the API is one shared template over it (`sp1chal::api::observe_then_sample`), and a live round is one `observe_exts_sample_ext` call | none (same transcript; compile size: 2.9 s against 34 s cold PSO for a MultiField32 round kernel) |
| MultiField32 thread-local copy (`load()`) | used by the CUDA grind only | not ported (X2's grind computes the duplexing directly) | PAR6 |
| `sumcheck_observe_and_sample_{quadratic,cubic,quartic}_{duplex,multi_field_32}` (6 getters) | present, unreferenced | `Unported` | PAR6 |
| `challenger_replay_*` (4 getters) | none | Metal-only, test-only transcript-replay getters | approved exception (test-only, like X2's `_min` getters) |

### T3 (`notes/T3.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `zerocheck_layout_*` FFI layout probes (`layout_check.cu`, test-only) | C++ `sizeof`/`offsetof` of the `.cuh` structs | exported, panic "not ported" | I3a/I3b (write the MSL structs, report their layout) ; **W2 gate: closed by I3a (`zerocheck_layout_probe`)** |
| `test-artifacts` guest ELFs in crate tests | built by `cargo prove` in CI | placeholders; `fibonacci-program-tests` is the sp1-gpu fibonacci ELF with `n = 10` (test harness only, not the product) | ZS5/P1-ELF (a durable guest-ELF source) or a Mac guest toolchain |

### T2′ (`notes/T2p.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Transcript conformance harness (`shard_prover/tests/metal_transcript.rs`) | none (CUDA CI compares proofs by verification only) | CPU-vs-Metal transcript diff via verifier replay, macOS only | T2′ (test tooling; a Linux arm comparing CPU and CUDA is possible later, D6) |
| T2′ fixture shard threshold | tier threshold | fixtures pin 2^27 (the Metal tier default is 2^28, E-W1-5) to keep the CPU reference under one heavy slot | none (test harness only) |

## 1b. Rows from the W2 item notes

Added at the W2 gate on 2026-11-24 from the "PARITY.md rows to add" sections of the merged W2 item notes
(`zkminer/metal` at `92e6b0c70`), verbatim except that every header reads "Parity item" in the last column
and superseded rows are left out where a later item's note says so (noted under the table). G0's table is
in §1. **Every "Remaining unported live getters" row gives the count on that item's branch; on the merged
tree at the W2 gate it is 51** (273 declared, 177 live, 149 ported; §3): 24 zerocheck variants (PAR4),
4 septic-curve scans (PAR2) and 23 tracegen kernels (PAR1 recursion, PAR2 Global, PAR3 RISC-V).

### I1 (`notes/I1.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `count_and_add_kernel` histogram layout | per-thread `[16][320]` shared histograms (20 KiB) + tree sum + thread-0 `atomicAdd`; caller also passes 16 KiB of unused dynamic shared memory | one 320-bin threadgroup histogram (1,280 B) with threadgroup atomics, bins added with device `atomicAdd` over all threads; same counts (order-independent integer sums) | none |
| Stacking kernels on undefined inputs (`rows < 2`, `max_log_row_count` outside 1..31, out-of-range histogram values) | division by zero / bad shift / out-of-bounds shared write | `FAULT_SHAPE` / `FAULT_INDEX`, request fails naming the kernel (histogram: value skipped) | none |
| T2′ commit-stage acceptance (`t2p.sh commit`) | none | vk, main commitment and vk/header transcript stages against the CPU golden, macOS only | none (test tooling) |
| Remaining unported live getters | — | 123 (from 128) | K/X/I items, PAR13 |

### I2a (`notes/I2a.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| LogUp-GKR circuit generation (populate, first-layer and circuit transitions, extract) and first-layer / interactions-layer sumcheck kernels | `logup_gkr/{execution,first_layer,tracegen}.cu`, `round.cu` interactions kernels | ported (`logup_gkr.metal`), bit-exact vs CPU models | none |
| populate staged-path pair load | one 64-bit `uint2` load (needs an 8-byte-aligned trace column) | two 32-bit loads (same words, no alignment requirement) | none |
| `partialBlockReduce` back-to-back calls | no barrier between calls (rank 0's value only) | extra barrier at the end of each call (same result) | none |
| Debug pointer check of struct-embedded pointers (JaggedMle, Interactions) | n/a | not checked (structs annotated without `:ptrs`); needs a pointer-word mask | H1c/H2 follow-up |
| `logup_gkr_fix_last_variable_first_layer`, `logup_gkr_sum_as_poly_interactions_layer` | defined, no Rust caller | ported, test-only | none |
| Remaining unported live getters | — | 121 (from 128) | I-items, PAR13 |

### I2b (`notes/I2b.md`, merged at W2)

Gate: the row "LogUp-GKR device rounds (`logup_gkr_device_rounds`…" is left out, replaced by I2c's first row (I2c note).

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| LogUp-GKR sumcheck round kernels (sum-as-poly, fused fix-and-sum for circuit / last circuit / interactions layers, two-round lookahead) | `logup_gkr/round.cu`, `lookahead.cu` | ported (`logup_gkr_round.metal`), sumcheck transcript equal to the CPU dense oracle | none |
| Two-round fold, odd pair height | `__trap()` | fault word `FAULT_TRAP`, quad skipped, request fails | none |
| `logup_gkr_fix_last_variable_circuit_layer` | defined, no caller | Unported (Unreferenced) | PAR13 |
| `fix_last_variable_materialized_round` 2-argument launch of a 4-parameter kernel (one-interaction circuits only) | bug on every backend | same (not reached by any real shard) | upstream fix |
| Remaining unported live getters | — | 111 (from 121) | I-items, PAR13 |

### I2c (`notes/I2c.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| LogUp-GKR device rounds (`GkrRoundFinalize`, last-block finalize, warp duplex challenger) | `round.cu:247-364`, `logup_gkr_device_rounds() = 1`, used with `SP1_GPU_GKR_DEVICE_ROUNDS=1` | ported (`logup_gkr_round.metal`); `logup_gkr_device_rounds()` = **0 by default**, 1 with `SP1_METAL_GKR_DEVICE_ROUNDS=1`; with both variables set the prover runs device rounds, transcript-equal to host rounds and the CPU on M5 | deviation until the flip (conditions above: P1-M14, T2′ via I6); replaces I2b's "device rounds: 0, request faults 0x100" row |
| Device round without a device challenge | not checked (null dereference) | `FAULT_TRAP` (0x2), request fails | none |
| Counter reset | plain store at the end | `atomicExch`, right after the last threadgroup's acquire fence (before the trap / SIMD checks) | none (same effect) |
| Host and device rounds of a fix-and-sum kernel | one kernel, run-time branch on `finalize.counter` | two library functions per getter (`<name>`, `<name>_device_round`); `cuda_launch_kernel` picks by the counter | none (same getters and arguments; avoids a 5–10 % host-round cost of the compiled-in finalize on Metal) |

### I3a (`notes/I3a.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `zerocheck_pad_adj_coop` dynamic threadgroup memory over 32 KiB | launched (fails at launch above the device's shared-memory limit) | the tier falls back to the tiered `zerocheck_pad_adj_*` kernel (bit-identical result) | PAR4 (with the cooperative interpreter) |
| `zerocheck_pad_adj_*` register operand above the tier | out-of-bounds private-array access | `FAULT_INDEX`, nothing written, the request fails naming the kernel | none |
| `zerocheck_gkr_{,corner_}sweep` with a block other than 256; `pad_adj_coop` with a block other than 32 | wrong rows or wrong reduction (assumed shape) | `FAULT_SHAPE`, nothing written | none |
| `pad_adj_coop` unknown opcode | `__trap()` aborts the kernel | `FAULT_TRAP`, the walk finishes with a zero value, the request fails | none |
| `pad_adj_coop` on SYCL (two 16-wide sub-groups) | SYCL block reduce in the slots' memory | CUDA/HIP form: one 32-lane SIMD-group sum | none |
| `zerocheck_layout_*` FFI layout probes (test-only) | static C arrays of `sizeof`/`offsetof` | measured once on the GPU by `zerocheck_layout_probe` (replaces the T3 row "exported, panic not ported") | closed |
| Remaining unported live getters | — | 108 (from 128) | I-items, PAR13 |

### I3b (`notes/I3b.md`, merged at W2)

I3b's two rows that change §1 / §2 rows are applied there (H3 table row "Zerocheck bivariate G default"; §2 row "`SP1_GPU_ZEROCHECK_BIV_G=2/4/12`"), and also kept here as I3b wrote them.

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Zerocheck interpreter `zerocheck_fused_sequential_{kb,ext}_{32,64,128}`, `_bivariate_kb_{32,64,128}` | ported | ported (closes their "Unported" rows) | closed |
| §1 row "Zerocheck bivariate G default (`SP1_GPU_ZEROCHECK_BIV_G`)": change Metal to "1 (generic tiered); other values ignored with a warning", item "PAR4 (vec kernels); vec4 measurement I3d/W6" | 4 (vec4) | 1 | PAR4 |
| §2 row "`SP1_GPU_ZEROCHECK_BIV_G=2/4/12` still honoured on Metal" (H3 review) | — | **closed by I3b**: filtered to 1 on Metal | closed |
| Interpreter register operand above the tier | out-of-bounds private-array access | masked to the tier, `FAULT_INDEX`, the request fails naming the kernel | none |
| Interpreter unknown opcode | `__trap()` aborts the kernel | `FAULT_TRAP`, value zero, the walk finishes (barriers), the request fails | none |
| Interpreter with a 2-D/3-D block | assumed 1-D | `FAULT_SHAPE`, nothing written | none |
| Bivariate interpreter accumulation order | 12 private accumulators, reduced after the row loop | node loop outside, one accumulator reduced per node (same partials); about 5% slower than CUDA's order in a review measurement, kept for R17 | I3d/W6 |
| First zerocheck after a machine-bytecode upload | (not measured on CUDA) | one-time ~14 ms (122 chips) / ~65 ms (5,000 chips) extra, steady state pay-per-use; `test_zerocheck_real_traces` fails its 1.5x assertion | H1e / I3d (hand-off) |
| Remaining unported live getters | — | 66 on this branch after the I1/I2b merge (81 before it) | I-items, PAR13 |

### I3d (`notes/I3d.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Zerocheck per-chip AOT specialisation (I3d) | not present (CUDA interprets bytecode) | **not adopted: NO-GO by measurement** (0.77× zkop, 0.91× fib; cold PSO 114–118 s without archive). The interpreter (I3b) stays the only path | none (O3 may revisit) |

### I4a (`notes/I4a.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Block reductions of the jagged / hadamard sumcheck kernels | `partialBlockReduce` (`cg::reduce` + shared tree), no sync between back-to-back calls in `jaggedTwoRoundSumAsPoly` | SIMD xor butterfly + the same tree, a barrier after each reduction; same field values | none |
| Struct arguments with scalars after pointers (`JaggedMle<JaggedSumcheckData>`) under `SP1_METAL_DEBUG` | n/a | `bytes:<size>:<align>:ptrs<k>` / `ArgKind::BytesPtrPrefix`: only the first k words are checked as pointers | none (closes the "finer annotation" note of the §2 row "`bytes:…:ptrs` debug check") |
| Jagged-sumcheck stage transcript check | CUDA CI checks the proof verifies | stage-level CPU-vs-Metal transcript test (`jagged_sumcheck/tests/metal_jagged_sumcheck.rs`); whole-shard T2′ once the earlier stages are ported | I6 (whole-shard T2′) |
| Remaining unported live getters | — | 117 on this branch (128 at the W1b gate, less the 11 here); other W2 items change it in parallel | K/X/I items, PAR13 |

### I4b (`notes/I4b.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Fold-metadata scan (`jagged_fold_metadata_kernel`) | ticketed decoupled look-back, one launch | the same ticketed kernel by default on chips with P1-M14 results (M5); elsewhere a three-pass fallback (`jagged_fold_metadata_mp_*`); `SP1_METAL_LOOKBACK=auto\|ticketed\|multipass`; same output words | P1-M14 (owner runs on M1–M4 decide the default there) |
| `scan_values` / `block_counter` / `flags` after the fold-metadata launch | counter = tiles, flags set, scan = inclusive tile prefix | ticketed: the same; multi-pass: scan the same, counter and flags untouched (no caller reads them) | none |
| Round-finalize challengers of the jagged eval (`interpolateAndObserve_*`, `bp_cached_interpolate_*`) | three `observe_ext` and one `sample_ext` call sites | one `observe_exts_sample_ext(c0, c1, c2)` call (X5's one-site rule; E-W1b-7's MultiField32 instantiation); same transcript | none |
| `bp_cached_interpolate` duplex on SYCL-style one-thread staging | not used on CUDA/HIP (warp path) | warp path, as CUDA | none |
| Jagged-eval stage transcript check | CUDA CI checks the proof verifies | stage-level CPU-vs-Metal transcript test for both challengers and all three device paths (`jagged_assist/tests/metal_jagged_assist.rs`); whole-shard T2′ once earlier stages are ported | I6 |
| Empty rho points in `branching_program_kernel` (round-by-round path) | the empty buffer's dangling address (never read) | null (fix round 1; the `SP1_METAL_DEBUG` pointer check accepts null, refuses the dangling address) | none |
| Fold-metadata multi-pass scan of the tile sums | n/a (CUDA has the ticketed kernel only); PLAN 4.9 says "recursive above 1,024 tiles" | one threadgroup scans the tile sums 512 at a time with a carry (no recursion; tested to 8192 tiles); about 54 us per fold at 2048 tiles, serial cost beyond that unmeasured | P1-M14 / owner |
| Fold-metadata default mode cost | ticketed | ticketed on M5 is faster below ~16 tiles, slower above (0.46 us per tile; crossover recorded in the note) | owner (threshold or default) |
| Remaining unported live getters | — | 55 on this branch after the fix-round-1 merge (99 at its branch point); other W2 items change it in parallel | K/X/I items, PAR13 |

### I5 (`notes/I5.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Basefold getters (4): batch, batch_flattened, transpose_even_odd, flatten_to_base | `basefold.cu` templates | ported (`basefold.metal`), same outputs | none (ported) |
| PCS stage oracle (`basefold/tests/metal_basefold_pcs.rs`) | none (CUDA CI checks that proofs verify) | Metal vs CPU basefold opening, field-by-field equal in deterministic-grind mode, macOS only | none (test tooling) |
| `DevicePoint::partial_lagrange`, dimension 0 | passes the empty buffer's address (never read) | null pointer (never read), so `SP1_METAL_DEBUG` accepts it | none (same results) |
| Basefold `SP1_METAL_PROFILE` stages | none | `basefold_batch`, `basefold_commit_phase`, `basefold_query` | none (Metal profiling only) |
| Remaining unported live getters | — | 51 (from 55) | K/X/I items, PAR13 |

### I6 (`notes/I6.md`, merged at W2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Pinned trace buffer bounds (host traces written with `from_raw_parts_mut`) | unchecked | asserted before writing, macOS only; high-water mark recorded (E-W1b-10) | none (a stricter check; same traces) |
| Shard phase record (`metal_phases`) and profile stages `tracegen`, `commit`, `logup_gkr`, `zerocheck`, `evaluation_claims`, `jagged_sumcheck`, `jagged_eval`, `basefold`, `after_shard` | `sp1_gpu_vram` tracing phase peaks only | also wall time, allocator GPU-resident peak per phase, profile stage names (macOS only) | none (Metal profiling) |
| `try_core_prover_and_verifier` | — (the panicking `core_prover_and_verifier` only) | budget refusal as an error, used by T2′; same function on every backend | none |
| Core shard proof on Metal | CUDA shard prover | byte-equal to the CPU prover in deterministic-grind mode (fib, zkop shard 0), verifies in first-wins mode | W2→W3 gate (this item) |

### V0 (`notes/V0.md`, W3)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `sp1-cuda` `start_server` on macOS arm64 (S1) | panics ("Unsupported architecture"); x86_64 downloads the Linux release when missing or of another version | starts the installed `~/.sp1/bin/<name>`; missing or other `--version` is an error naming the install steps; never downloads, never stops other servers | none (no macOS release exists) |
| Default server name in `~/.sp1/bin` | `sp1-gpu-server` (`SP1_GPU_SERVER_NAME` overrides) | `sp1-gpu-server-metal` on macOS arm64 (`SP1_GPU_SERVER_NAME` overrides); socket naming unchanged (`sp1-cuda-<id>` unless the env names the build) | none |
| `CUDA_VISIBLE_DEVICES` in the server (S3) | required; panics if unset or not one id | optional (0 when unset or empty); a malformed value exits 2 with a message; only names the socket | none |
| `--capabilities` (S5/S6) | `fd-shared-memory` (memfd sharing with the native executor's runner) | `backend=metal`, `executor=portable`; no `fd-shared-memory` (portable in-process executor, no memfd) | ZS1 (zk-miner reads these lines on macOS) |
| Per-proof memory line | none | `metal-mem:` line on stderr after each ProveWithMode (GPU-resident now/peak, `phys_footprint` now/lifetime max, trace buffer high water: host traces, staged, device dense); macOS Metal build only | none (Metal profiling) |
| `sys::metal_alloc_resident_bytes()` | — | allocator resident and peak resident bytes; `None` on macOS non-Metal builds, absent elsewhere | none |
| `PinnedTraceBufferUse::device_dense` (jagged_tracegen) | — | largest end of the device dense buffer after the final padding, recorded in `generate_jagged_traces`; macOS only | V3 (E-W2-8 sizing and its own bound message) |

### V2 (`notes/V2.md`, W3)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Hybrid components (`SP1MetalHybridProverComponents`, server `SP1_METAL_HYBRID=1`) | — (all four provers on the GPU) | **bring-up only, opt-in**: Metal core prover, CPU compress/shrink/wrap provers (`CpuSP1ProverComponents`'s types), one CPU STARK at a time, 1 recursion worker; the 24 GB tier's `shrink_persistent_pk = false` / `SP1_WRAP_PERSISTENT_PK=0` apply to the CPU shrink/wrap provers too (same unified pool; review measured ~5.7 s per proof for −2.7 GiB idle footprint, one run each); `experimental` `without_vk_verification` as on the Metal builder; without the variable the server is unchanged (all-Metal provers) | V4 (Metal compress), V5 (Metal wrap); the hybrid cannot score (E9) |
| Groth16 prover on Metal (S11) | GPU helper above 16 GB, else gnark (HIP in-process with hooks) | gnark CPU prover in the self-hosted CPU helper (`groth16_gpu = false`, no GPU hooks) | W5 (B5 flips it) ; **W5 gate: closed by B5 on the 32 GB+ tiers (gnark's GPU prover on the Metal hooks in the helper); the 24 GB tier keeps this row's behaviour** |
| `groth16-cuda` / ICICLE (S9) | opt-in feature | `compile_error!` on macOS (`gnark-ffi/src/lib.rs`) | none (approved exception) |
| `host_memory::available()` without a registered query (S10) | `/proc/meminfo` `MemAvailable` capped by cgroup v2 headroom | macOS: Mach VM statistics (`free_count`, which includes the speculative pages, + inactive; purgeable not added, as those pages sit in the active/inactive queues; = `vm_stat` free + speculative + inactive); no cgroups on macOS. The Metal server still answers from its V1′ query. **Behaviour change for macOS processes without the Metal query** (CPU-only provers, T2′ CPU fixture capture, CPU reference runs, the gnark CPU helper's caller): the figure was `None` before V2, so now sp1-prover's `release_recycled_event_buffers_if_short` (`worker/prover/recursion.rs`) fires whenever the Mach figure is below 64 GiB (always on a Mac with less than 64 GB of RAM), `default_record_turns` (`worker/prover/core.rs`, via `available_on_any_host`) takes its memory term from it, and `groth16_bn254`'s CPU helper heap limit / keep-circuit choices read it. No proof bytes change; CPU baselines on a Mac may shift (E-W0-10) | none (baseline owners: re-capture CPU timings after V2 if compared against pre-V2 runs) |
| Final-wrap queue directory and slot count (S10) | `/run/lock` (else `/dev/shm`, temp dir); slots from `MemTotal` | macOS: `/private/tmp` (host-wide; slot files 0666), slots from `hw.memsize` | none |
| Per-proof directory host tag (S10) | boot id (`/proc/sys/kernel/random/boot_id`) | macOS: `kern.bootsessionuuid` | none |
| CPU helper executable (S10) | `/proc/self/exe` (survives a replaced binary) | macOS: `proc_pidpath` (mapped file, symlinks resolved; a replaced binary names the new file, as `current_exe` did); `current_exe` if the call fails | none (no macOS equivalent of `/proc/self/exe`) |
| `/dev/shm`, `oom_score_adj`, cgroup OOM counts (S10) | used | none on macOS: default root is the temp dir, `oom_score_adj` is a no-op, OOM counts are `None` (unchanged, now tested) | none |

### V3 (`notes/V3.md`, W3)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Core trace buffer length (pinned host buffer and device dense buffer) | `element_threshold + 2^21` | `round_up(element_threshold + 2^21, 2^21) + 2^21` (`metal_tier::metal_core_trace_buffer_len`): the preprocessed and the main traces are each padded to the 2^21 stacking unit, so traces of at most the threshold need `round_up(threshold, 2^21) + 2^21` (CUDA's length only at thresholds that are a multiple of 2^21, and then 100 % full in the worst case); the extra 2^21 is a defensive margin on the executor's estimate, which already covers row padding (upstream `test_maximum_padding`, per cluster). +8 MiB pinned, +8 MiB dense, +4 MiB column index per buffer at the tier thresholds. No proof byte changes (the dense length is set to the traces' end) | none (CUDA has the same exposure; an upstream fix would close it) |
| Device dense buffer bound | none: a shard that does not fit panics in a slice bound inside `generate_jagged_traces` | macOS: checked before anything is written, with its own message ("… need N felts but the device dense trace buffer holds M felts (E-W2-8) …") | none |
| Trace buffers per prover, 32-48 GB tier | 2 (≤ 30 GB) / 4 | **1**, for all four provers' pools (one count, as on CUDA). Core measured: no speedup from a second buffer with one core worker, 1.4-1.6 GiB more (second core pinned buffer 1.02 GiB + second recursion pinned buffer 0.5 GiB). Recursion not measured: its 2 workers share 1 buffer once compress runs on Metal (V4). 24 GB tier 1, 64 GB+ tier 2 (unmeasured) | PAR8 (CUDA's counts with CUDA's worker counts), O7 (overlap) |
| `SP1_METAL_TRACE_BUFFERS` | — | Metal only: trace buffers per prover, 1 to 4, instead of the tier's (measurement knob) | PAR13 (env audit) |
| `SP1_METAL_MEM_SAMPLE_MS` | — | Metal server only, opt-in: a `metal-mem-sample` line (GPU-resident now and peak, `phys_footprint`, Unix time) every period on stderr, for per-phase G-MEM | PAR13 (env audit) |

### V6 (`notes/V6.md`, W3)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Release of the GPU prover's cached memory **before** gnark (`device_caches::set_release_before_groth16`, `SP1_METAL_RELEASE_BEFORE_GROTH16=0` turns it off) | before a GPU helper only (`gpu_trim_memory_pool` / `device_caches::release` in `gpu_device`); nothing before the CPU prover, whose memory is the host's, not the card's | macOS + Metal only: `device_caches::release()` under the final-wrap slot in `prove_isolated_json`, before the CPU helper or the in-process gnark prover, also after (unchanged). Measured: GPU-resident 7.35 → 0.59 GiB (24 GB tier) / 10.52 → 2.09 GiB (32-48 GB tier); server `phys_footprint` during gnark 14.19 → 11.1–11.3 / 20.0 → 14.4 GiB; group peak in the gnark phase 28.68 → 24.3–25.2 / 33.49 → 28.84 GiB; the next proof re-uploads its device caches | none (no CUDA equivalent: unified memory); B5 re-measures with the Metal Groth16 |
| Groth16 CPU prover placement on Metal | CPU helper process (`prove_isolated`), in-process only with GPU hooks / `SP1_GROTH16_IN_PROCESS` | unchanged: the self-hosted CPU helper, on every tier. In-process measured +18–20 GiB held by the server for its life (29.6–34.0 GiB), helper peak 13.0–14.5 GiB returned at exit | none; B5 chooses again for the Metal Groth16 ; **W5 gate: closed by B5: the Metal prover also runs in the helper process, chosen by measured peak memory (B5 row "GPU Groth16 prover and placement")** |
| CPU helper Go heap limit on Metal (`GOMEMLIMIT` from `host_memory::available()`) | from `MemAvailable` / cgroup headroom | from V1′'s budget − `phys_footprint` query, which is 0–5.4 GiB at the final wrap, so the helper is always limited to 12 GiB and warns "likely OOM-killed" (spurious). Measured cost: solve 3.5 vs 1.8 s, gnark phase 18.3 vs 16.7 s; unlimited helper peaks 16.0 GiB instead of 13.0 | V3 / ZS3 (whether the CPU heap counts against the GPU budget) |
| Helper process name | `sp1-groth16-cpu` (`prctl PR_SET_NAME`) | the binary's name (`sp1-gpu-server-metal`; macOS cannot rename a process); the command line carries `--sp1-groth16-cpu-helper` | ZS2 (the macOS reaper must tell the helper by its arguments) |

### H1f (`notes/H1f.md`, W3, merged at `566710c9a`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `zerocheck tests::test_zerocheck_real_traces` timing (test only) | times the first zerocheck per machine | times the best of three zerochecks after one untimed warm-up per machine. Reason: GPU idle wake-up (A) and first-stage slowdown (B) after the CPU-only compile and upload on Metal | none (test-only); close if a CUDA run shows the same first-call cost |
| First use of CPU-written and fresh buffers (information, no deviation) | not measured | no first-touch cost for CPU-written pooled buffers; fresh blocks cost about 8 ms/GiB (CPU-first) or 20 ms/GiB (GPU-first) on first use; GPU wake after about 2.5 s idle costs about 8 ms per resident GiB (the merge review measured about 10.6 ms per GiB, and found the cost scales with the residency-set members, cached pool blocks included, not with the process's resident bytes; §2 W3 rows) | none (information; V8 and the W6 allocator item use it) |

### V4 (`notes/V4.md`, W3, merged at `90504778c`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Compress (normalize + compose) shard proving | CUDA shard prover, recursion components | the same `CudaShardProver` on Metal, recursion chips traced on the host (G0); byte-equal to the CPU prover in det mode (lift shard and whole compressed proof, fib and zkop-mix(200)), verifies in first-wins mode | V4 (this item); GPU recursion tracegen PAR1 |
| T2′ on the recursion machine (`lift-*`, `compress-*` in `t2p.sh`) | none | CPU-vs-Metal transcript diff of the lift shard and of the final compress shard, macOS only | none (test tooling) |

### T1b (`notes/T1b.md`, W3, merged at `750fcd154`)

No rows (tooling only, no CUDA feature involved).

### V5 (`notes/V5.md`, W3b, merged at `05dee0086`)

Rows from the note's two "PARITY.md rows to add" tables (round 1 and fix round 2), as last updated in fix
round 6.

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Shrink shard proving | CUDA shard prover, recursion components, shrink verifier | the same `CudaShardProver` on Metal, recursion chips traced on the host (G0); byte-equal to the CPU prover in det mode, verifies in first-wins mode | V5 (this item); GPU recursion tracegen PAR1 |
| Wrap STARK (BN254: Poseidon2-BN254 Merkle, MultiField32 challenger) | CUDA shard prover, wrap components | the same `CudaShardProver<SP1OuterGlobalContext, CudaProverWrapComponents>` on Metal (X2/X4 trees, X5/I4b MultiField32 rounds, X2 MultiField32 grind); byte-equal to the CPU prover in det mode, shrink-wrap chained and per shard; server Groth16 verifies; replaces the hybrid's CPU wrap STARK | V5 (this item); Groth16 on Metal W5 |
| T2′ on the shrink and wrap machines (`shrink-*`, `wrap-*`, `shrinkwrap-*` in `t2p.sh`; MultiField32 recording challenger) | none | CPU-vs-Metal transcript diff of the shrink and wrap shards and of the chained shrink-wrap proof, macOS only | none (test tooling) |
| Host allocator's large-block cache in the server | mimalloc plus the Linux large-block cache, `release_free_memory` after every proof | system allocator with `MallocLargeCache=0` on every Metal tier (the server re-execs itself with it unless set; fix round 6); flat server footprint between Groth16 proofs (5.1 GiB at 16 GiB, 6.84–6.85 GiB at 24 GiB over 6 proofs) instead of growth every proof, **at +50 ms (+1.8–1.9 %) per compressed proof** (review A/B, 16 GiB budget; the cost at the 40 GiB+ tiers is extrapolated, not measured). With the cache kept at 24 GiB the server grew 9.52 → 10.31 GiB over 4 proofs and memguard killed it in proof 5 | PAR8 (cost recorded; `MallocLargeCache=1` brings the cache back) |
| Release before shrink-wrap (§2.2.5) | none (separate VRAM) | idle trace buffers and the allocator's cached blocks freed at the start of each shrink-wrap task (`device_caches::release_before_shrink_wrap`), on every tier, 4–7 ms; with several proofs in flight on one server it also frees the other proofs' idle buffers and cached blocks, which they re-allocate (cost not measured) | V5 (this item); PAR8 |

### V7 (`notes/V7.md`, W3b, merged at `47d2051a4`)

No rows (review item; its only code is a `#[cfg(test)]` module in V5's macOS-only
`idle_trace_buffers.rs`). Its finding M1 (four upstream-crate changes gated macOS-only, not macOS + Metal)
is in §2 "Added at the W3b gate".

### SEC1 (`notes/SEC1.md`, W3b, merged at `651af424b`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Socket peer (SEC1) | any peer the socket mode allows; client connects to whatever listens at `/tmp/<name>-<id>.sock` | macOS arm64: both ends require the peer's uid to be this user (`getpeereid`), socket 0600, bind refuses another user's file at the path | none (stricter; Linux unchanged upstream) |
| Final-wrap slot lock files (SEC1) | any regular file at the slot path (Linux `protected_hardlinks` covers hard links) | macOS: a slot file must be a regular file with one name, else the queue is unusable and the wrap runs unqueued | none (stricter) |
| Release after a device failure (SEC1) | `cudaFree` after a sticky error returns the error; the context is unusable | buffers due for release are kept allocated and resident for the rest of the process (`alloc::quarantined_bytes`) | none |
| Quarantined server binary (SEC1) | n/a (Linux) | the client names the quarantine and the `xattr -d` command; nothing strips it | none |

### V8 (`notes/V8.md`, W3b, merged at `c268e0b45`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Host waits per scored zkop-mix(3202) proof | not counted | 26.5 K at 2^27 (73 % of them LogUp-GKR host rounds, 19,341), 13.5 K at 2^28; about 20 s blocked per 23.6 s proof (summed over threads) | I2c default flip (E-W2-10 a) / W6 O-items |
| 32-48 GB tier at 2^28 on a 36 GB Mac | n/a (CUDA has separate VRAM) | scoring input SIGKILLed by memguard at 28.08 GiB, 3 of 3 processes; at 24 GiB, 2 of 3; the completed run is 17.7 s | owner decision E-W3-9(a); ZS3/ZS12 |
| Cold PSOs without archive | n/a | first `setup` 28.5-31.5 s with `MTL_SHADER_CACHE_SIZE=0`, against 4.0 s warm; the worker's warm-up proof absorbs the rest | O8 (archives) |

### SB1 (`notes/SB1.md`, W5; M2 correctness hardening, not in PLAN §6)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Warp duplex challenger (`warp_duplex.cuh`; Metal `challenger.h` `WarpDuplex`: `bp_cached_interpolate_kernel_duplex`, the GKR device-round finalize, the replay kernels) | state staged in shared memory, lanes ordered by `__syncwarp()`; every lane reads words other lanes overwrite later | state in registers (lane l holds word l % 16, every lane the sizes), exchanged with `simd_shuffle` only; device words read by the lane that writes them back; no threadgroup memory. Same values (G-BX vs the CPU, T2′ det byte-equal); +0.7 % on the warp-mode replay kernel, no E2E change | none (a deviation in form only, required for M1/M2-class GPUs) |
| `__syncwarp()`, `__syncwarp_device()`, `tile.sync()` (compat.h) | warp barrier | do not compile (SB1): `simdgroup_barrier` does not order threadgroup memory between lanes on an M2 (risc0 `f402661b0`); `metal_audit.py` `sbar` fails any `simdgroup_barrier` | none (TRANSLATION.md row) |
| Static threadgroup memory | `bp_cached_interpolate_kernel_duplex` 208 B and the GKR finalize 212 B of shared staging | 0 B, and 16 B (the last-threadgroup flag) for the 3 device-round variants; `challenger_replay_duplex` 0 B, `_batch` 208 B (one array) | none |
| M2 / M1-class validation | n/a | the old form passes on the M5 (it never showed the M2 fault); the M2 verdict is pending the owner's run of `scratch/sp1/W5/SB1/m2pack` | owner hardware (E-W4b-6) |

### B5 (`notes/B5.md`, W5; Metal GPU Groth16 integration)

Closes: §1 "GPU Groth16 (`groth16_gpu`)" (W1 row) for the 32-48 GB and 64 GB+ tiers, "Groth16 prover on Metal (S11)" (V2), "Groth16 CPU prover placement on Metal" (V6, re-decided for the Metal prover), §2 "Hybrid device-cache releaser" (V2 review), and PAR10 for those tiers. The 24 GB tier keeps gnark's CPU prover (last row). Memory figures are lifetime maxima (`ri_lifetime_max_phys_footprint`, which the helper logs at exit) plus the server's footprint at that time; the first B5 run's one-second samples missed the helper's MSM peak by ~1.2 GiB. Fix round 2: the helper returns its freed Go heap to the OS before the MSMs (`SP1_METAL_GROTH16_FREE_OS_MEMORY=0` turns it off), which removed a high mode of the helper's peak (up to 16.56 GiB); worst-case bounds below are the highest helper peak of 53 proofs (15.85 GiB) plus the highest server footprint seen while a helper proved (5.34 GiB).

| Feature | CUDA / HIP | Metal (B5) | Parity item |
|---|---|---|---|
| GPU Groth16 prover and placement | CUDA: `sp1-gpu-groth16` (sppark) in `groth16_gpu_helper` above 16 GB; HIP 16 GB: gnark-ffi's GPU prover in process with GPU hooks | gnark-ffi's GPU prover (B4's assembly) on the Metal hooks **in the server's Groth16 helper process**, from the 32 GB tier (tier `groth16_gpu = true`; 24 GB tier false). In-process measured: 36.54 GiB group peak (sampled), 32 GiB held after (memguard STOP); helper: group 20.29-20.54 GiB measured at 2^28 (helper lifetime max 15.25-15.51 GiB), worst case 21.19 GiB; server 5.0 GiB after. The helper is started with what the server leaves of its working-set budget (`SP1_METAL_MAX_WORKING_SET_BYTES`; gnark's CPU prover below 6 GiB free), so both processes' GPU-resident memory stays within one budget **as of the helper's start**: the budget is read once per proof, and what the server allocates while its helper proves (another request's shards in a multi-request server) is not taken from it. The helper logs its peak GPU-resident bytes (4.29 GiB in every fix-round-2 proof). `SP1_METAL_GROTH16=helper` / `in-process` / `cpu` (revert to the CPU helper) | none (placement deviation by measurement) |
| Worker config `groth16_gpu` (sppark helper eligibility) | above 16 GB, 16 GB CUDA cards | false on Metal: `groth16_gpu_helper` has no Metal build; the tier's `groth16_gpu` places the Metal prover instead | none |
| GPU R1CS solver in the Groth16 proof | HIP in process: on by default where `r1cs_solve_plan` data exists | armed in the helper (`r1cs_solver_entry_points()` returns B1's solver) but used only with `SP1_GPU_R1CS_SOLVER=gpu` and already-built data (never built by the helper); gnark's solve was faster and 4 GB smaller in the helper (7.14 s / 17.75 GB vs 6.75 s / 21.68 GB) | W6 lead (B5 note) |
| Groth16 helper Go heap (`GOMEMLIMIT`) | CPU helper rule: available − 2 GiB below 18 GiB available | Metal GPU helper: 12 GiB (Metal buffers come on top; helper lifetime max 17.35-17.41 GiB uncapped → 15.25-15.85 GiB at 12 GiB with the freed heap returned before the MSMs, +1.6 s), none from 24 GiB available (64 GB+ Macs, not measured); user `GOMEMLIMIT` wins | none |
| Allocator cache in the Groth16 helper | n/a | 1 GiB (`SP1_METAL_POOL_CACHE_BYTES` overrides): peak GPU-resident 5.74 → 4.61 GB per proof, no time change | none |
| Helper cold start | prestarted GPU helper (CUDA) | first helper proof after a new metallib (or a cleared shader cache) compiles the MSM PSOs: G1 MSMs 8.67 s instead of 0.92 s, once; a rebuilt binary with the same kernels starts warm (OS shader cache) | O8 (archives) |
| 24 GB-tier Groth16 prover | n/a | **gnark's CPU prover (tier `groth16_gpu = false`)**: at the 16 GiB budget the Metal helper's group bound is 20.43-20.58 GiB measured (worst case 21.19 GiB; 20.80-21.60 before fix round 2) against 18.14-20.11 GiB for the CPU helper (its heap follows the reported available memory, which varies run to run) and zk-miner's 20.25 GiB 2^27 admission figure; `SP1_METAL_GROTH16=helper` opts in (18.1 s vs 26.4 s per proof). Only the GPU budget was simulated (36 GB host) | ZS3 (raise the 2^27 figure to ≥ 21.75 GiB, then flip), B6 ; **W5 gate: notes/B5.md and B6.md say ≥ 21.5 GiB (21.19 GiB worst case plus margin); PLAN E-W5-4 takes 21.5 GiB as the floor, measured on a real 24 GB Mac** |

### B0 (`notes/B0.md`, W5, merged at `623c11f76`; BN254 headers)

| Feature | CUDA | Metal (B0) | Parity item |
|---|---|---|---|
| BN254 Fq/Fq2 and G1/G2 headers | `sys/include/fields/bn254_fq_t.cuh`, `bn254_fq2_t.cuh` / `bn254_fp2_t.cuh`, sppark `fp_t`/`fp2_t` and point types (MSM) | `metal/include/bn254/{bn254,bn254_fast,bn254_g12}.h` (risc0 copy), bit-exact vs gnark-crypto and SP1's Rust | none (ported); used by B1–B4 |
| BN254 Fr for Groth16 | sppark `fr_t` | F2's `bn254_t` plus the layout-identical `bn254::Fr`/`FrF` (bits checked equal) | none |
| Jacobian infinity bytes | sppark / Rust (1, 1, 0) | `Jacobian::inf()` = (0, 0, 0) | none: compare by Z = 0 (documented) |

### B1 (`notes/B1.md`, W5, merged at `b607a9038`; R1CS / witness solve)

| Feature | CUDA | Metal (B1) | Parity item |
|---|---|---|---|
| GPU R1CS solver (`sp1_r1cs_solver_*`) | cooperative kernel with grid sync per layer phase (`r1cs_solver.cu`), HIP per-layer mode | multi-pass: per-layer dispatches + single-threadgroup runs of small layers; checks in the A/B/C pass | none (ported); armed by B5 |
| Solver error semantics | zero divisor stores −A; coeff 0 → 0; InvE low 64 bits; Split ≥ p silently; unknown hint skipped; first CAS index | gnark's (table in notes/B1.md); smallest failing index | deviation from CUDA toward gnark (approved by "witness equal to gnark's"); no item |
| Prep-file validation | trusted | every id/offset checked at create | none |
| `SP1_METAL_R1CS_RUN`, `_RUN_DESCS`, `_RUN_CALLS` | — (CUDA: `SP1_R1CS_BLOCK`, `SP1_R1CS_BLOCKS_PER_SM`) | Metal-only schedule knobs (default 32 R1Cs / 128 hint calls per run layer) | none (Metal-only tuning) |
| Solve speed | 1.2 s on a 5090 (header comment) | 2.1–2.3 s on M5 Max vs gnark CPU 1.65 s | W6 lead above; B5/B6 choose the default by measurement |

### B2 (`notes/B2.md`, W5, merged at `b2e7fadc1`; G1/G2 MSM)

| Feature | CUDA / HIP | Metal (B2) | Parity item |
|---|---|---|---|
| Groth16 G1/G2 MSM (gnark hooks `sp1_groth16_msm_g1/_g2`) | HIP/SYCL `lib/groth16/groth16.cu`; CUDA proves Groth16 with gnark/icicle | `src/metal/msm.rs` `groth16_msm_g1/_g2` (risc0 tuned MSM), bit-equal results to gnark; registered by B5 | B5 (wiring), PAR10 |
| Persistent-context MSMs `sp1_bn254_msm_*`, `sp1_bn254_g2_msm_*` (sp1-gpu-groth16 `cuda` feature) | CUDA sppark / HIP GLV | not ported (off the gnark hook path; 45 off-path entry points unchanged) | W5 B5 decides / PAR13 |
| G2 GLV MSM | HIP `bn254_g2_msm_hip.cu` | not used (risc0's Booth + length order instead) | W6 lead |
| MSM knobs | `SP1_GROTH16_MSM_WINDOWS_PER_PASS` (HIP) | `SP1_METAL_MSM_{DENSE,NOCOPY,PIECE_BYTES,VERBOSE,LIB}` (window groups from the piece budget) | none (documented) |

### B3 (`notes/B3.md`, W5, merged at `766bc4372`; computeH)

| Feature | CUDA | Metal (B3) | Parity item |
|---|---|---|---|
| Groth16 computeH (gnark hook `sp1_groth16_compute_h`) | HIP/SYCL `lib/groth16/groth16.cu`; CUDA proves with sp1-gpu-groth16 (sppark `dft_bn254`) / icicle | `metal/kernels/groth16_h.metal` + `src/metal/groth16_h.rs`, bit-equal to gnark (incl. the SP1 wrap circuit); not wired into gnark-ffi until B5 | B5 (wiring), PAR10 |
| computeH constants | not checked | checked on the host; inconsistent → 3 (stricter; gnark's domains pass) | none (documented deviation) |
| computeH twiddles | two tables (w^j, w^-j) | one table (w^-j = -w^(n/2-j)), 2^12 coset window | none (same values) |
| `dft_bn254` entry points (CUDA Rust Groth16 / PLONK) | sppark | not ported (off-path) | B5 decision / PAR11 |

### B4 (`notes/B4.md`, W5, merged at `8e6a4d1ac`; proof assembly)

| Feature | CUDA / HIP / SYCL | Metal (B4) | Parity item |
|---|---|---|---|
| Groth16 proof assembly + serialisation | HIP/SYCL: gnark-ffi `proveGroth16Gpu` (Go) on their hooks; CUDA: `sp1-gpu-groth16` Rust (`proof.rs`) in `groth16_gpu_helper` | gnark-ffi `proveGroth16Gpu` (Go) on the Metal hooks; byte-equal to CPU gnark in fixed-randomness mode; armed by B5 | B5, PAR10 |
| Fixed-randomness test mode | none (CUDA's Rust prover has `GROTH16_ZERO_BLIND=1`, r = s = 0, in all builds) | `SP1_GROTH16_FIXED_BLINDING`, only with gnark-ffi's feature `groth16-fixed-blinding` (Go tag, macOS); product builds unchanged | none (test-only) |
| `metal_groth16_entry_points()` | — | Metal-only accessor (sys `lib.rs`), not registered by default | B5 |

### B6 (`notes/B6.md`, W5, merged at `59a470175`)

No rows: B6 adds no deviation and closes none (its note). Its numbers are in `BASELINES-SP1.md` § "Groth16".

### G16 (`notes/G16.md`, W6; Groth16 latency)

| Feature | CUDA / HIP | Metal (G16) | Parity item |
|---|---|---|---|
| Groth16 helper: proving-key read order | CUDA's `groth16_gpu_helper` loads its GPU-format key while the wrap runs (prestart); HIP/SYCL in-process gnark reads it before the solve | Metal GPU helper reads the R1CS, solves, drops the R1CS, then reads the key beside computeH (domain read ahead from the key's header) with a parallel reader; `SP1_METAL_GROTH16_KEY_AFTER_SOLVE=0`, `SP1_METAL_GROTH16_PARALLEL_KEY_READ=0` revert. Proof bytes unchanged (fixed randomness 168/168) | none (Metal only; darwin helper path) |
| Groth16 helper: GPU setup | n/a (CUDA helper is a separate binary) | arming the Metal hooks and building the MSM/computeH pipelines run on a thread beside the R1CS read; gnark waits on `SetGroth16GpuSetupWait` before it decides; `SP1_METAL_GROTH16_SETUP_BESIDE_READ=0` reverts | none |
| Groth16 helper prestart | CUDA prestarts `groth16_gpu_helper` (`prestart.rs`) | not ported for the Metal helper (would hold the R1CS, +4.4 GiB, during the shrink+wrap STARK; owner decision, opt-in only by P4) | W6 lead (owner decision in `notes/G16.md`) |
| Closes §2 "Added at the W5 gate": MSM host-input registration when Metal refuses the pages; MSM error path | n/a | unbacked registration removed before the copy (test `refused_registrations_fall_back_to_copies_and_are_not_kept`); a failed MSM drains its stream before unregistering its inputs | closed by G16 |

### O2 (`notes/O2.md`, W6; fewer host waits)

| Feature | CUDA / HIP / SYCL | Metal (O2) | Parity item |
|---|---|---|---|
| `logup_gkr_device_rounds()` default | CUDA/HIP 1, SYCL 0; the prover then needs `SP1_GPU_GKR_DEVICE_ROUNDS=1` | 1 on `DEVICE_ROUNDS_VERIFIED_CHIPS` (`Apple M5 Max` since E-W6b-11; names with the word `Ultra` excluded, `DEVICE_ROUNDS_UNVERIFIED_MARKERS`: two dies, not validated; rule P5), else 0; `SP1_METAL_GKR_DEVICE_ROUNDS=0/1/auto` overrides (bad value: host rounds, message). Supersedes the Metal column of the §1 rows "`logup_gkr_device_rounds`" (0) and "LogUp-GKR device rounds" (opt-in) | P1-M14 / O2 owner pack on M1-M4 (`scratch/sp1/W6/O2/m2pack`) |
| `SP1_GPU_GKR_DEVICE_ROUNDS` | opt-in (`1` enables) | unset: the backend's `logup_gkr_device_rounds()` decides; `1`: keep; other values: host rounds | none (Metal arm, H3) |
| FRI commit-phase readback order | read `g(..,0)`, then transpose + commit + read root (2 waits per round) | transpose + commit launched before the read (1 wait per round); same transcript and bytes | none (Metal arm) |
| FRI query openings | read back per round (2 waits per round) | every round launched, then all read (1 wait); same bytes | none (Metal arm) |
| `CudaTcsProver` deferred calls (`commit_tensors_deferred`/`finish_commit`, `prove_openings_at_*_deferred`/`finish_openings`, `compute_openings_at_indices_deferred`) | n/a (new trait methods) | used by the Metal arms above; the immediate calls are deferred + finish on every backend (same launches and copies, same order) | none; ungated behaviour-identical refactor (owner decision, `notes/O2.md`) |

### O7 (`notes/O7.md`, W6; core/lift overlap)

| Feature | CUDA / HIP / SYCL | Metal (O7) | Parity item |
|---|---|---|---|
| Core workers vs core shards in flight | 4 (8 with own stream and RAM) workers, each runs its whole task (record, core proof, lift) | `SP1_METAL_CORE_OVERLAP` on: the tier's workers + 1, behind sp1-prover's macOS-only core-stage gate (`set_unified_memory_core_stage_gate`, the tier's count: at most 1 shard from task start to the core proof's permit release); default on with the 32-48 GB (2^28) settings only, off with the 24 GB (2^27) and 64 GB+ settings (owner decision, P4); an explicit `SP1_WORKER_NUM_CORE_WORKERS` keeps its count without the gate. Supersedes the Metal column of the §1 row "Core workers" (1) for the 2^28 settings | PAR8 (CUDA's counts) |

### O1 (`notes/O1.md`, W6, merged at `8fe528111`; profiling, added at the W6 gate from the note)

| Feature | CUDA / HIP / SYCL | Metal (O1) | Parity item |
|---|---|---|---|
| `SP1_GPU_KERNEL_PROFILE` | per-kernel CUDA events around each launch and async copy; same file format | per-kernel GPU timestamps via an encoder per dispatch (stage-boundary sampling); blits/fills not timed; an extra `threads` column; `<file>.<n>` per flush plus `<file>` at exit; `SP1_GPU_PROFILE_WINDOW_MS` and the idle-gap lines are not written (the timeline replaces them) | O1 (deviation recorded; PAR13) |
| `SP1_METAL_TIMELINE` | none (nsys) | Metal-only timeline file (`sys/src/metal/timeline.rs`, `tools/metal/o1/timeline.py`) | none (Metal-only tooling) |
| `SP1_METAL_PROFILE` stage per shard task | n/a | the profile stage is kept per shard task (`ShardMark`); waits on helper threads with task 0 take the process-wide stage; `metal_phases` phase records stay process-wide (§2 W2-gate row, annotated) | O1 follow-up |

### O4 (`notes/O4.md`, W6, merged at `baac0f4d0`; NTT and Poseidon2, added at the W6 gate from the note)

| Feature | CUDA / HIP | Metal (O4) | Parity item |
|---|---|---|---|
| NTT tile launch (full tiles, 2^12 elements) | `kb_ntt.cu` (HIP): 512 threads, radix-4 loop | 256 threads, register rounds of 4 stages (`tile_rounds<4>`); any other thread count takes the radix-4 loop; output identical (`metal_ntt` vs p3) | none (Metal-only shape) |
| NTT global-pass twiddles | one table read per butterfly | base × small roots; output identical | none |
| Poseidon2 KB16 one-thread permutation, internal layer | fast path REDC(S + 2^k s_i) | lazy linear layer REDC(S) + REDC(2^k s_i); intermediate field elements identical | none |

### O6 (`notes/O6.md`, W6, merged at `b78ad89c2`; FRI openings, added at the W6 gate from the note)

| Feature | CUDA | Metal (O6) | Parity item |
|---|---|---|---|
| Opening of a dropped (`drop_ldes`) codeword | encode the whole round again (`encode_batch`), then read the queried leaves and windows | evaluate only the queries' windows from the coefficients (`fri_window_{powers,partial,eval}_koala_bear_kernel`), node-folded; same field elements, byte-equal; `SP1_METAL_FRI_WINDOW_OPEN=0` restores CUDA's path | none (Metal-only optimisation, transcript-neutral) |
| FRI commit-phase next codeword | re-encode the folded MLE (flatten + coset DFT); host `fold_even_odd` below 4 variables | device `fold_even_odd` of the committed leaves; byte-equal; `SP1_METAL_FRI_CODEWORD_FOLD=0` restores CUDA's path | none |
| `SP1_METAL_FRI_WINDOW_OPEN`, `SP1_METAL_FRI_CODEWORD_FOLD` | — | `0` = CUDA's path on Metal (kill switches, read once) | none |

### O11 (`notes/O11.md`, W6, merged at `8cf587e60`; preprocessed cache, added at the W6 gate from the note)

| Feature | CUDA | Metal (O11) | Parity item |
|---|---|---|---|
| `SP1_METAL_PREP_CACHE_COMMIT_ONLY` | none (entries always keep the traces) | Metal-only: entries keep the commitment (vk + tree) only; budget 64 MiB where the full cache is off; **default off** (owner decision, P4; W6 gate: -3.45 % at 16 GiB, peaks unchanged); `SP1_GPU_PREP_CACHE_CODEWORD=1` is ignored in this mode; runtime `BACKEND == "metal"` arm (H3 pattern), `PrepEntry::traces` is an `Option` on every backend (always `Some` off Metal) | none (Metal-only memory option) |

### R1 (`notes/R1.md`, W6b; allocator arena for the residency-set churn)

| Feature | CUDA / HIP / SYCL | Metal (R1) | Parity item |
|---|---|---|---|
| `SP1_METAL_POOL_ARENA` (device blocks of 64 MiB and up) | one stream-ordered pool allocation each (CUDA mem pool; HIP/SYCL caching allocator, a block per size class) | **default off** (owner decision, P4: it raises the Groth16 group bound at 2^28, 19.46 → 19.6 GiB median); `auto`: carved best fit out of 512 MiB shared "chunks" (or a chunk of the block's own size) in the prover's process (`register_metal_pool_cache`; not in the Groth16 helper, not in heap mode), freed ranges merged, taken in the order of every stream that freed them; `1` on everywhere; `SP1_METAL_ARENA_CHUNK_BYTES`. Measured with `auto`: zkop-mix compressed -18.1 % at 2^28, -0.2 % at 16 GiB, GPU-resident and `phys_footprint` peaks lower at both | none (Metal-only memory option) |
| Freed large-block memory within a proof (arena on) | bounded by the pool's release threshold / cache cap | free arena ranges stay in their chunks: not bounded by the tier's `pool_cache_bytes` during a proof (only by the budget); after each proof `trim_pool` releases empty chunks down to the cap, so between proofs it is bounded as before | none (owner decision with the knob) |
| `cuda_mem_get_info` free bytes (arena on) | free = pool's releasable + unused | empty chunks count as free (as cached blocks); free ranges of chunks that still hold a block count as **used** (they cannot be released), so the Groth16 helper's budget (B5) stays within the one budget | none |
| Fragmentation (arena on) | the caching allocator evicts cached blocks for any request | a request that fits by live bytes is refused (`OverBudget`) when the free space is in chunks that still hold blocks (test `fragmented_chunks_refuse_cleanly_under_a_tight_budget`); production budgets (≥ 14 GiB) never came near it | none |
| Metal shader validation of ≥ 64 MiB blocks (arena on) | n/a (compute-sanitizer per allocation) | `MTL_SHADER_VALIDATION` bounds-checks the whole chunk, so an out-of-bounds access into a neighbouring block of the same chunk is caught only by `SP1_METAL_DEBUG`'s region check (pointer arguments); G-VAL with the arena on is weaker for these blocks | none (G-VAL coverage note) |

### WH1 (`notes/WH1.md`, W7; readback waits and shard hand-off)

| Feature | CUDA / HIP / SYCL | Metal (WH1) | Parity item |
|---|---|---|---|
| When a launch is submitted | CUDA/HIP: at launch (the driver's queue); SYCL: at submit | batched: with its command buffer at the next sync/readback or the 2,048-dispatch cap; `SP1_METAL_EAGER_COMMIT` (`auto` = on for "Apple M5 Max" only, `1`/`0` override): a launch on a stream with no committed work running commits at once (closer to CUDA); same dispatches and order. Measured -0.44 % at 2^28 and -0.85 % at 16 GiB (fix round 1, quiet machine) | owner A/B on other chips to extend the default |
| Kernel fault message "launch N" | n/a | N counts the stream's launches since its last batched commit, the same N as without eager commit (the stream carries the launches of its eagerly committed command buffers); when the faulting launch is in an eagerly started command buffer the message reads "launch N since the stream's last batched commit; i of its eagerly started command buffer" | none (diagnostic text) |
| `SP1_METAL_PROFILE` report | n/a | gains `eager_flushes=` at the end of each line | none |

### LH1 (`notes/LH1.md`, W7, merged at `96d2f582a`; leaf hash; added at the W7 gate from the note)

| Feature | CUDA / HIP / SYCL | Metal (LH1) | Parity item |
|---|---|---|---|
| KB16 one-thread permutation | `poseidon2_kb31_16` reduced Montgomery | adds lazy partial-round S-box outputs and a lazy external layer before the partial rounds; the internal layer's REDC quotient uses `MU << k` constants; same words | none (bit-identical) |
| Leaf hash offsets | 64-bit | 32-bit when (widths + 8) · 2^h < 2^32 and stride < 2^31, else 64-bit (the old loop, unchanged; no test shape takes it any more); same words | none (bit-identical) |

### O5 (`notes/O5.md`, W7, merged at `cab5c6a41`; LogUp-GKR device sumcheck; added at the W7 gate from the note)

| Feature | CUDA / HIP / SYCL | Metal (O5) | Parity item |
|---|---|---|---|
| GKR device-round finalize transcript | n/a (CUDA has host rounds) | `WarpDuplex::round_observe_sample_ext`: 2–3 closed-form duplexings on a rolled quad permutation; same state and sample as `observe_exts_sample_ext` | none (bit-identical) |
| GKR interactions-layer device rounds | n/a | `logup_gkr_interactions_rounds`: all remaining rounds and the last fix in one threadgroup when the layer has at most 2^14 values (`SP1_METAL_GKR_FUSED_ROUNDS=0` restores the per-round launches); same words. Device rounds stay on by default on "Apple M5 Max" only (E-W6b-11) | none (bit-identical) |

### O3 (`notes/O3.md`, W7, merged at `f76993bf8`; node-vectorised bivariate zerocheck; added at the W7 gate from the note)

The note's first row (§1 "Zerocheck bivariate G default") is applied in §1; the §2 row on `SP1_GPU_ZEROCHECK_BIV_G=2/4/12` is annotated there.

| Feature | CUDA / HIP / SYCL | Metal (O3) | Parity item |
|---|---|---|---|
| Node-vectorised bivariate kernels `_bivariate_vec{2,4,12}` (PAR4 list) | vec2, vec4, vec12 | **vec2 and vec4 ported (O3)**; vec12 not ported (under shader validation some blocks left their partials unwritten, cause not established; same speed as vec4). The generated §3 table still lists the vec2/vec4 getters as unported until it is regenerated | PAR4 (vec12, uniform variants) |
| Bivariate interpreter accumulation order (§2 I3b row) | G accumulators per pass, reduced after the row loop | unchanged for the scalar G = 1 kernel; the vec kernels use CUDA's order (G per-pass accumulators in unrolled private arrays) | none |
| vec kernels' previous-value register | `NodeVec<G> prev` | raw Montgomery words `uint prev[G]` (no -O0 constructor loop; same values) | none |
| vec4 default on GPU families other than the M5 Max | n/a | on everywhere by design (2 KiB private array, as the shipping ext_128 kernel); correctness and speed measured on the M5 Max only | owner pack: `metal_o3` and `o3_bivariate_timings` on M1-M4 / M5 / M5 Pro |
| T3 `tests::test_zerocheck_real_traces` | – | passes (26/26 lib tests; needs an exclusive `gpu-run`, the 2 GiB `--light` cap refuses a 0.74 GiB allocation) | none |

## 2. Rows from the W1 reviews

These deviations were found by the W1 reviewers and recorded in the merge results, not in the item notes.
They are listed here so that the owning item sees them. The "Metal" column describes the merged tree as it is
now.

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| Segmented `shfl_xor` (`sp1::shuffle_xor_seg`, `tile.shfl_xor`) with `lane_mask >= width` | `shfl.bfly`: a source lane in an earlier segment is read; only a later segment returns the caller's own value | SYCL rule: any source outside the caller's segment returns the caller's own value. The test's CPU model encodes the same rule, so G-BX cannot catch it. No SP1 call site uses such a mask today. | F3 follow-up: implement `src <= (lane \| (width-1))`, or keep the rule and correct the comments in `compat.h` and `TRANSLATION.md` | F3 review |
| Full-warp `__shfl_{down,up,xor}_sync` with delta or mask ≥ 32 | only bits [4:0] are used | passed to MSL unmasked; the result is unspecified. The segmented forms clamp with `min(delta, 31)`. No call site passes 32 or more. | F3 follow-up (mask with `& 31`) | F3 review |
| Device `printf` arguments | evaluated | not evaluated (`#define printf(...) ((void)0)`), so side effects in the arguments are lost | approved exception (PLAN 4.11); `TRANSLATION.md` should say this | F3 review |
| Fault-word timing | `assert` aborts | the fault is raised at the check (F3), whereas PLAN 4.11 says "OR once per thread at kernel end". The outcome is the same and the change is safer. | none; recorded as erratum E-W1-11 | F3 review |
| `SP1_GPU_ZEROCHECK_BIV_G=2/4/12` | selects the vec2/vec4/vec12 bivariate kernels | still honoured on Metal and selects kernels that are not ported. The launch or PSO check fails loudly. (`SP1_GPU_ZEROCHECK_UNIFORM`, by contrast, is ignored on Metal.) | I3b / PAR4: filter to ported values on Metal | H3 review ; **W2 gate: closed by I3b (filtered to 1 on Metal)** ; **W7 gate: superseded by O3: G = 1, 2 and 4 are honoured (vec2/vec4 ported), G = 12 falls back to 4 with a warning** |
| Cooperative pad-adjustment kernel (`zerocheck_pad_adj_coop_kernel`) | launched by default | also launched by default on Metal, unless `SP1_GPU_ZEROCHECK_PAD_ADJ_LEGACY` is set. Its threadgroup memory is `max(coop_n_phys)*4` bytes and is not checked against 32 KiB on the host. The H3 note says the coop getters are never called on Metal, which is wrong for this kernel. | I3b (port it, or force legacy on Metal and add a PARITY row) | H3 review ; **W2 gate: I3a ported it, with a Metal-only fallback to the tiered kernel above 32 KiB (hard-coded, untested branch; §2 W2 rows)** |
| gnark-ffi `gpu_r1cs_solver_by_default` (`groth16_bn254.rs:207,644,996`) | true only with CUDA | the non-CUDA arm returns true; harmless, because `r1cs_solver_entry_points()` is `None` on Metal. Outside the H3 scan, which covers `sp1-gpu/crates` only. | W5 (B items) | H3 review |
| Allocator eviction for requests under 16 MiB | driver pool | the largest cached blocks are evicted first (as HIP; SYCL does not evict below 16 MiB), which can drop far more than the shortfall. Heap mode under the device scope does the same with whole heaps (200 MiB evicted where 16 MiB would do). | W6 (allocator tuning) | H1a, H1e reviews |
| `cuda_mem_get_info` in heap mode, device scope | driver free bytes | counts cached small blocks as free even while their shared heap holds a live block, so free memory can be over-read | V3 / H1a follow-up | H1e review |
| `RISC0_METAL_MAX_WORKING_SET_BYTES` alias | — | compiled unconditionally into the product allocator. The T4 row's "dev/test tooling only" is therefore not accurate: a shell that sets the alias for risc0 work also sets the SP1 server's budget. | ZS3 (server env scrub or set the SP1 name) | T4 review |
| Core record gate on Macs with 32 or more cores (64 GB+ tier) | core-count rule: 4 turns at 32 cores | capped at 3 by the tier, lower than the macOS default before V1′. Not measured on such hardware. | V3, PAR8 | V1′ review |
| `kb31_t(int n)` with a value known only at run time | 64-bit `%` | 64-bit `%` (a software divide on AGX); `from_canonical_u32` is the fast form for run-time values | none (parity); kernel items should use `from_canonical_u32` | F1 review |

### Added at the W1b gate (2026-11-23), from the W1b merge reviews

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| Pool reuse across streams (`cudaMallocAsync` semantics) | the taker depends only on the freeing stream's work up to the free | the taker waits for **all** of the freeing stream's work up to the take (`AllocOrder::order_after` records at take time, as SYCL's `take_cached_block`), and commits the freer's open command buffer once per take. Measured (reviewer, release, `gpu-run --light`): taker latency 28.44 ms vs 3.48 ms fresh block with 20 queued 1 ms dispatches; about 17 µs host cost per cross-stream `malloc_async` vs 0.1 µs same-stream | W6 allocator item (record a `(stream, pending_value)` pair at free time, wait only for it) | H1b review |
| Allocator order for a stream dropped without `cuda_stream_destroy` | n/a | `find_stream` returns `None`, so `order_after`/`synchronize` skip the wait while the dropped stream's orphaned command buffers may still run. The C ABI (cudart) always destroys, which waits, so the cudart path is safe | H1b follow-up (fall back to `wait_for_orphans`), or a rule for Rust callers | H1b review |
| `SP1_METAL_PROFILE` host-wait coverage | n/a | not counted: the wait inside `cuda_stream_destroy`, the `MAX_IN_FLIGHT` (48) back-pressure wait in `lock_open`, and the short waits in `quiesce`/`settle` (reviewer: a 4.56 ms destroy wait counted 0) | H1c follow-up before W2 stages rely on the counter | H1c review |
| `SP1_METAL_PROFILE=1` launch cost with several threads | n/a | every launch takes the global `STAGES` mutex; 8 threads: about 430 ns per launch vs 150 ns with the profile off (single thread unaffected) | W6 profiling item (thread-local or atomic per-stage counters) ; W6: not changed by O1 (O1 measured no wall-time cost with the profile on at 2^28, single runs) | H1c review |
| Pageable-upload staging footprint | driver-internal | bounded per command buffer (64 MiB), not per stream: up to 48 × 64 MiB = 3 GiB per stream outside the allocator budget when the stream is held (reviewer measured a 3,072 MiB peak) | W6 staging ring, or a per-stream cap in H1c; PLAN 2.2 (one budget) | H1c review |
| Merkle launch shapes on Metal | PSOs built lazily at first launch | `LaunchShape::for_backend` builds all 6 (BN254) or 8 (KoalaBear) Merkle PSOs in `CudaTcsProver::new()`; one cold-shader-cache run measured 17,013.6 ms for the first BN254 `new()` (0.9 ms warm) | O8 (offline archive) / H1d prewarm | X4 review |
| `println!` in `bench_commit_koala_bear_16` / `bench_commit_bn254` | `println!` | `eprintln!` on **every** backend (test-only, ungated fork change; fixes the `print_stdout` clippy failure) | none (test-only); listed for C1 | X4 review |
| Deterministic-grind mode (test builds) | n/a | cross-threadgroup minimum by `atomic_fetch_min` (order-independent, PLAN 4.13) rather than a fixed tree; the `_min` getters are in the production metallib and counted Live; the three CPU call sites (`logup_gkr/prover.rs:86`, `basefold-prover/src/prover.rs:124,194`) call `grind_pow` on every platform, which is `challenger.grind(bits)` unless the macOS feature and env var are set | approved exception (owner decision X2); recorded deviation from PLAN 3.0 wording | X2 review |
| MultiField32 `_min` kernel with a rejected challenger shape | n/a | returns no witness and the host keeps launching ranges over the whole field before panicking "no proof-of-work witness" | X2 follow-up (check the fault word per launch) | X2 review |
| Test-only replay and `_min` getters in `sp1_gpu.metallib` | n/a | shipped in the production metallib: about 428 kB and 10.4 s of cold PSO time under `SP1_METAL_PREWARM` for X5's four replay kernels | H1d / O8 (split a test metallib) | X5 review |
| Query indices and `leaf_rows` in Merkle paths/openings | used unclamped | used unclamped, as CUDA (PLAN 4.11 asks untrusted indices to be clamped; the prover builds them, so they are trusted) | none (accepted by X1/X4 notes) | X1 review |
| Quad Merkle kernels' SIMD width | warp 32 | assume a 32-wide SIMD-group (`simd_shuffle(v, lane & 28)`, whole-group gate) without `sp1::require_simd32`; every Apple GPU is 32 wide | F3/X1 follow-up (add the require call) | X1 review |
| `kb_ntt_powers` grid when the PSO limit is below 256 | n/a | grid computed from `BLOCK=256` while `block_for` may lower the block; the kernel is not grid-stride, so entries would be skipped silently. Not reachable on M5 (limit ≥ 256, asserted) | X3 follow-up | X3 review |
| `SP1_METAL_GPU_TRACEGEN` debug assert | n/a | `debug_assert!(METAL_GATED_CHIPS.contains(&name))` in `device_tracegen_allowed` runs before the `BACKEND != "metal"` return, so it is compiled into CUDA/HIP/SYCL debug builds; it cannot fire today | G0 follow-up (move it below the backend check) | G0 review |
| jagged-tracegen `test_utils` stand-in stdin hook | n/a | gated on `target_os = "macos"` only (the `metal_backend` cfg is not visible there); test-utils only, inactive unless `SP1_GPU_TEST_FIB_STDIN_N` is set | none (test-only) | T3 review |

### Added at the W2 gate (2026-11-24), from the W2 merge reviews

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| `SP1_METAL_PROFILE` stage attribution | n/a | `profile::set_stage` is process-wide and never scoped. I6's `metal_phases` sets a stage at each of the 8 shard phases, so leakage is now bounded to a phase, but inside a phase the item stages (`logup_gkr_circuit`, `logup_gkr_sumcheck`, `jagged_eval`, `basefold_*`) still absorb the work after them (e.g. the post-GKR chip evaluations count under `logup_gkr_sumcheck`); concurrent shard provers overwrite each other's stage and phase records | W6 profiling item (O1: scoped or per-task stages) ; **W6 gate: partly closed by O1** (profile stage per shard task); `metal_phases` phase records still process-wide, and with O7's overlap on (2^28 default) two shards' records interleave: per-stage A/Bs use `SP1_METAL_CORE_OVERLAP=0` or O1's per-task timeline | I2a, I2b, I4a, I4b, I5, I6 reviews |
| `count_and_add_kernel` byte values 256..319 | counted into bins 256..319 and added to `dst` (in bounds of the `[16][320]` histogram) | `FAULT_INDEX`, value not counted; ≥ 320 is CUDA's only out-of-bounds case. `fill_buffer` with `max_log_row_count = 32`: CUDA writes `dst[i] = val` (`1<<31` is `INT_MIN`), Metal `FAULT_SHAPE`. Honest tracegen produces neither. I1's table row "out-of-bounds shared write" overstates CUDA's case | none (stricter); I1 note wording | I1 review |
| `zerocheck_pad_adj_coop` slot indices | unchecked | unchecked (as CUDA), while the tiered `pad_adj` checks every operand and raises `FAULT_INDEX`; an out-of-range threadgroup access corrupts silently on Metal (PLAN 4.5) | I3a follow-up / PAR4 (add the check) | I3a review |
| Jagged fold output start index (`jagged_mle.metal` fixLastVariable / fixLastTwo) | `startIndices[c] << 1` in 32 bits, then widened (wraps at ≥ 2^31) | widened to 64 bits, then shifted | none (differs only for start indices ≥ 2^31, which no shard reaches) | I3a review |
| Cooperative pad-adjustment fallback threshold | n/a | `max_phys * 4 <= 32 * 1024` hard-coded in `zerocheck/src/prover.rs`, not the device's `maxThreadgroupMemoryLength` nor `zerocheck_coop_smem_cap`; the tiered fallback branch is not exercised by any test (8,192 slots at exactly 32 KiB stays on coop) | PAR4 / H3 (take the limit from the device) | I3a review |
| First zerocheck after a machine-bytecode upload | not measured | about 10–14 ms (122 chips) and 65 ms (5,000 chips) once per upload; the reviewer measured that the cost is the GPU's first read of freshly CPU-written shared buffers and tracks total buffer bytes (1.29 GB), not residency commits; `test_zerocheck_real_traces` fails its 1.5× pay-per-use assertion (2.37× at this gate) | **H1f (new, Errata after Wave 2 E-W2-6)** | I3b review, W2 gate |
| Device-round GKR kernels (`*_device_round`) in `metal_audit` | n/a | no `@sp1-kernel` annotation, so the static audit's tg / simd32 annotation checks skip them; the runtime takes static tg from the PSO and a unit test asserts 212..=224 B | I2c follow-up (annotate) | I2c review |
| `println!` → `eprintln!` in X3's encoder bench test (`basefold/src/encoder.rs:290`) | `println!` | `eprintln!` on **every** backend (test-only, ungated) | none (test-only); listed for C1 | I5 review |
| `basefold/tests/metal_basefold_pcs.rs` gate | n/a | `#![cfg(target_os = "macos")]` only, no `BACKEND == "metal"` guard: compiles under `SP1_GPU_BACKEND=none` and its two default tests would try to prove without a device | I5 follow-up (add the guard) | I5 review |
| Pinned and device dense trace buffers on Metal (E-W1b-10) | Global chip traced on the device | Global traced on the host into the pinned buffer: zkop shard 0 host traces 97.2 % (132,543,968 of 136,314,880 felts). The device dense buffer (same length, traces padded to 2^21 columns) is **100 % full** on zkop shard 0: a smaller buffer passes the host check and then panics in `generate_jagged_traces` with a slice bound, not the E-W1b-10 message | V3 (size the buffers on Metal) | I6 review |
| `try_core_prover_and_verifier` (`prover_components/src/builder.rs`) | n/a | not cfg-gated; behaviour-identical on CUDA/HIP/SYCL (the try path never errors there) | none; listed for C1 | I6 note |
| `metal_phases` phase marks | n/a | each of 9 marks per shard clones the allocator's whole phase history (up to 4,096 entries) under its global lock: 42–86 µs per mark once the history is full (after about 455 shards) | W6 (read only the current phase) | I6 review |
| `generate_col_index`, `zerocheck_column_tile` | 64-bit `/` and `%` per element | the same (software divide on AGX): `generate_col_index` 1.6–3.1× slower than `fill_buffer` at 2^26; a 32-bit fast path measured −11 % (kb) / −6 % (ext) on `column_tile` | O4 / O3 (32-bit fast path) | I1, I3a reviews |
| `count_and_add_kernel` block size | 16 threads (needed by the per-thread histograms) | 16 threads kept; 1.7–2.0× slower than 32 or 256 from 2^20 rows (36 µs at zkop's Global height) | O4 | I1 review |

### Added at the W3 gate (2026-11-24), from the W3 merge reviews and the gate runs

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| Core trace buffers and memory at the 32-48 GB tier (2^28 threshold) in a **compressed** proof | n/a | V3 sized the tier on core-only proofs (24.40 GiB `phys_footprint` plateau, 18.81 GiB GPU-resident). A compressed zkop-mix(3202) proof through the server at the 24 GiB budget peaks at **20.50 GiB GPU-resident and 24.51 GiB `phys_footprint` in its first proof, 25.14 GiB (25,748 MiB, memguard's figure) in the second**; memguard SIGSTOPped it twice (fast wired growth, wired 20.6 / 22.4 GiB) and SIGKILLed it in the second proof. ZS3's admission (footprint + 3 GiB) is then at least 28.1 GiB, above memguard's 28 GiB line on a 36 GB Mac | V3 follow-up / ZS3 / ZS12 (owner decision: tier threshold on 36 GB Macs, PLAN "Errata after Wave 3") | W3 gate |
| Compressed proof GPU-resident at the 24 GB tier | n/a | 12.78-12.90 GiB (budget − 3 GiB is 13 GiB). The figure includes the caching allocator's pool: at a 14 GiB budget the same proofs peak at 12.66-12.69 GiB. Server `phys_footprint` creeps about +0.1 GiB per proof (16.38 → 16.90 GiB over 4 zkop-mix(3202) proofs at the gate) | V3 / ZS3 (size on the cache-inclusive figure as an upper bound), O12 (host growth) | V4 review, W3 gate |
| First compressed proof at the 14 GiB floor budget | n/a | zkop-mix(3202): first proof 33.0-43.3 s against 23.3-25.4 s later and 23.4-24.1 s at 16 GiB (allocator evicting and refilling near the budget); later proofs normal | V8 / W6 allocator item | V4 review |
| Recursion pinned buffer bound | n/a | measured on the lift shard only (66.6 %); compose shards are not asserted or recorded (E-W1b-10); the InputStager has no bound assert | V4 follow-up / PAR1 | V4 review |
| `metal-mem` trace-buffer figures | n/a | the process's lifetime high water, not this proof's: a long-lived server keeps reporting its largest earlier shard; the reported fraction does not say which phase (preprocessed or main) set it | V8 / O1 (per-proof figure) | V0 review |
| Non-executable installed server | n/a | reported as `CudaClientError::DownloadIO(PermissionDenied)` although nothing is downloaded (mirrors upstream's `new_download_io`) | ZS1 (message) | V0 review |
| macOS host memory figure (`macos_host::available()`, V2) | `/proc/meminfo` | `host_statistics64` is rate-limited per process: after about 3 calls the kernel returns a cached figure for about 1 s, so the figure can be up to about 1 s stale; callers read it about once per proof | V3 / ZS3 (document; do not poll it) | V2 review |
| V2 row "`/dev/shm`, `oom_score_adj`, cgroup OOM counts (unchanged, now tested)" | used | only the default root (`/dev/shm` → temp dir) and the host tag have a macOS test; the `oom_score_adj` no-op and `cgroup_limit_hits() == None` are not tested on macOS | V2 follow-up (wording or tests) | V2 review |
| Hybrid device-cache releaser | the builder's releaser also calls `release_groth16_gpu_r1cs_solver()` | the hybrid's releaser omits it (a no-op on Metal today: no GPU R1CS solver is registered) | W5 / B5 (add it back in both places) ; **W5 gate: closed by B5 (`prover_components/src/hybrid.rs` releases the GPU R1CS solver)** | V2 review |
| Release before gnark and the helper's `GOMEMLIMIT` (V6) | n/a | Metal returns the freed shared-buffer pages asynchronously (about 0.5 s), so `host_memory::available()` read right after the release still sees the pre-release `phys_footprint`: the heap limit and the "likely OOM-killed" warning use a figure 6.6-6.8 GiB too high. No outcome changes today (12 GiB floor). The code comment says the opposite | V6 follow-up / B5 (wait for the footprint to settle, or subtract the released bytes; fix the comment) | V6 reviews |
| `SP1_METAL_RELEASE_BEFORE_GROTH16` | — | only the exact strings `0` and `false` disable it (`FALSE`, `off`, `no`, empty do not) | PAR13 (env audit) | V6 review |
| `SP1_METAL_TRACE_BUFFERS` out of range or not a number | — | ignored without a log line; the tier's count is used | PAR13 (warn) | V3 review |
| `check_device_dense_fits` and its call (V3) | none | gated `cfg(target_os = "macos")` only, not macOS + Metal (follows `check_host_traces_fit`); a no-op on valid inputs | none; listed for C1 | V3 review |
| Server `capabilities()`, `device_id()` and the `serve()` Metal branch (V0) | unchanged | runtime check `sys::BACKEND == "metal"`, not a cfg gate (the H3 Metal-arm pattern; CUDA's behaviour and text unchanged); compiled on Linux/Windows, not cross-checked here (ring needs a C cross compiler) | none; C1 compiles it | V0 review |
| GPU wake-up cost after idle (H1f) | n/a | scales with the bytes the first submission after idle makes resident: in residency-set mode (the M5 default) every set member, cached pool blocks included (6 GiB held: 43.8-46.3 ms in set mode, 3.8-5.1 ms in heap mode). Trimming cached blocks before a long idle is a lever | W6 allocator item / V8 (record the idle gap before cold/warm-start numbers) | H1f review |

### Added at the W3b gate (2026-11-24), from the V5, SEC1, V7 and V8 merge reviews and the gate runs

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| `cudaHostUnregister` after a device failure (SEC1 S3) | returns the sticky error | returns success and quarantines the no-copy `MTLBuffer`, but the pages belong to the caller, who frees them; blits other streams already encoded can still write into them (review test: 65,536 words written after unregister returned). Not on the Metal production path (callers: `groth16`, a `compile_error!` on macOS, and `plonk`'s `pcie_bench` example) | H1a/H1c follow-up (return the sticky error when work may still run) | SEC1 reviews |
| Allocator accounting of quarantined bytes (SEC1 S3) | n/a | `release_moved` counts quarantined bytes as released: `MemStats.resident_bytes` (the G-MEM "GPU-resident" figure) reads 0 while they are held, and in the simulation-only `SP1_METAL_BUDGET_SCOPE=allocator` the quarantine grows past the budget (1,536 MiB at a 512 MiB limit). The default device scope stops at the budget. A server that keeps running after a sticky error holds every block it frees from then on | ZS9/ZS2 (restart or exit after a sticky error, S6); H1a follow-up (a quarantine term in `resident()`) | SEC1 reviews |
| Final-wrap queue with one planted slot file (SEC1 S1) | n/a | one hard link at any slot path makes the whole queue unusable: every wrap runs without a slot limit (availability and memory lever for another local user, same class as the recorded queue-dir DoS) | ZS8 (`SP1_GROTH16_QUEUE_DIR` private) | SEC1 review |
| Upstream-crate changes gated macOS only, not macOS + Metal (V7 M1) | unchanged on Linux/Windows | `host_memory::available`, the `/private/tmp` default Groth16 queue dir, `cpu_helper::self_exe`, sp1-cuda's arm64 `start_server`: active in CPU-only macOS builds too | owner decision (E-W3-9 e; the queue dir is new to that list) | V7 review |
| `idle_trace_buffers::release()` in tests | n/a | process-global: a test calling it frees every registered pool's idle buffers in that test binary, and the unit test fails if another test calls it concurrently | none (test hygiene; one caller today) | V7 review |
| Worker-protocol coverage of V8's benchmark | n/a | V8 scores zkop-mix alone; the real worker scores it after the canary, the fibonacci warm-up spec and the benchmark suite (one Groth16 wrap), holding their keys. Footprint with those keys, scoring after a Groth16 and the client's own footprint are not measured | ZS4 / ZS10 (measure in the worker) | V8 review |
| 36 GB Mac with the 2^27 full 24 GB-tier settings (W3b gate) | n/a | zkop-mix(3202) `stark_secs` median 22.425 s (22.40-22.58 s), GPU-resident 13.74 GiB, `phys_footprint` lifetime max 16.03 GiB, no memguard action (load 6.7 → 5.8) | owner decision E-W3-9(a) | W3b gate |

### Added at the W5 gate (2026-11-28), from the W5 merge reviews and the gate runs

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| PAR10 / X4 Groth16 default (`groth16_gpu`) | GPU Groth16 above 16 GB (sppark helper) | Metal GPU Groth16 (gnark on the Metal hooks, in the helper) is the default on the 32-48 GB and 64 GB+ tiers; the 24 GB tier keeps gnark's CPU prover. Revert knob `SP1_METAL_GROTH16=cpu` (gate: 2^28 job made by the CPU prover, verified, 39.99 s vs 34.21-34.60 s) | PAR10 closed for the 32 GB+ tiers; the 24 GB tier waits on ZS3/ZS12 (E-W5-4) | W5 gate |
| `groth16-fixed-blinding` feature on non-macOS targets | n/a | gnark-ffi `build.rs` asserts macOS when the feature is on, so `cargo check/clippy --workspace --all-features` on Linux (upstream `pr.yml`) fails in that build script; zk-miner's Docker build (C1) does not use `--all-features` | C1 / B4 follow-up (on non-macOS leave the Go tag out with a `cargo:warning`) | B4 review |
| gnark-ffi dev-dependency on `sp1-gpu-sys` | n/a | `cfg(target_os = "macos")`, not macOS + aarch64: on x86_64 macOS (or a forced CUDA/HIP backend) the gnark-ffi tests need nvcc | B4 follow-up (gate on aarch64, as the sp1-cuda capture test does) | B4 review |
| MSM host-input registration when Metal refuses the pages (`HostInput::new`, `register_host` → `Ok(false)`) | n/a | the unbacked registration is never removed: one entry leaks per refused call, and a later overlapping `register_host` (B5's planned one-time pk registration) would get `AlreadyRegistered`. Hook calls still work through the copy | B2 follow-up ; **W6 gate: closed by G16** (`refused_registrations_fall_back_to_copies_and_are_not_kept`) | B2 review |
| MSM error path (`msm_windows` / `msm_host`) | n/a | an early `?` after enqueued launches returns without `stream.synchronize()`; the host inputs are then unregistered while the GPU may still read them. Failure paths only | B2 follow-up (synchronize before drop on error) ; **W6 gate: closed by G16** (a failed MSM drains its stream before unregistering) | B2 reviews |
| MSM bounds guards (`bn254_msm_bucket_piece`, `bn254_msm_len_scatter`) | n/a | out-of-range indices are skipped silently (as risc0), no fault word (PLAN 4.11) | B2 follow-up (convention) | B2 review |
| MSM G-DET coverage at O0 / auto-O0 | n/a | the `g2-65536-groups` stress case (15 window groups, not the default configuration) did not finish within 10 minutes on the final code | B2 follow-up / O8 | B2 review |
| `SP1_METAL_GROTH16_FREE_OS_MEMORY` | — | only the exact value `0` turns the helper's heap return off (`false` does not), unlike `SP1_GROTH16_GPU` | PAR13 (env audit) | B5 review |
| Helper exit line after a GPU → CPU fallback | n/a | still prints "peak GPU-resident X GiB" after a refused allocation fell back to gnark's CPU prover (the proof verifies). The server cannot reach it (6 GiB minimum) | B5 follow-up (wording) | B5 review |
| Server "Groth16 prover:" log vs the per-proof plan | n/a | the log and `prove_isolated_json` each read the Metal budget; near the 6 GiB threshold the logged plan can differ from the one used (tests assert the prover per proof) | B5 follow-up | B5 review |
| First Groth16 after a new metallib or a cleared shader cache | prestarted GPU helper | MSM PSO compile on the first helper proof: cold-PSO gnark phase 17.07-17.24 s vs 7.19-7.82 s warm (B6); the worker's warm-up runs no Groth16, so the first job pays it | O8 (archives with the B2/B3 kernels) / zk-miner warm-up ; W6: G16 cut the cold standalone helper to 12.09-12.13 s (was 17.29 s); still open for O8 | B5, B6 |
| Worker-path test (`metal_worker_bench`) Groth16 checks | n/a | no `proof_commits_sha256` check (the worker's job path has one; `Groth16Verifier::verify` falls back to Blake3 public-input hashing); CPU mode asserts zero GPU markers but not a positive CPU line | B6 follow-up (test) | B6 review |
| Warm Metal Groth16 tail on a loaded machine | n/a | 1 of 7 warm 2^28 proofs in the B6 perf review took 10.69 s in the gnark phase (computeH 1.40 s, solve 4.64 s) at load 7.8, against 7.4-7.6 s | W6 (record the load beside timings) | B6 review |

### Added at the W6 gate (2026-11-29), from the W6 merge reviews and the gate runs

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| LogUp-GKR device-rounds default: GPU-name match (P5) | n/a | `starts_with("Apple M5")` also matches names such as "Apple M50" or "Apple M5Ultra" (no space); no such chip exists. Plain M5 and M5 Pro get device rounds by inference (same architecture); only the M5 Max ran the O2 pack | O2 follow-up (word-boundary match); owner decision (E-W6-8) | O2 reviews |
| Core/lift overlap default keyed on the tier row's name | CUDA's worker counts | forcing `SP1_METAL_TIER_SETTINGS=2^28` on a 16 GiB budget turns the overlap on; memory unmeasured there (the det fixture at that setting passed, footprint 16.39 GiB) | O7 follow-up (key on the budget too) | O7 reviews |
| Core-stage gate (`set_unified_memory_core_stage_gate`) | n/a | process-wide `OnceLock`, first call wins: a second Metal builder in the same process (tests only today; a ZS3d settings change restarts the server) keeps the first gate even with an explicit `SP1_WORKER_NUM_CORE_WORKERS`; no unit test that N+1 workers behind a gate of N never exceed N in the core stage | O7 follow-up | O7 reviews |
| `SP1_METAL_PROFILE` / `metal_phases` with the overlap on | n/a | no warning when both are on; stage and phase records of two shards interleave at the 2^28 default | O7 / O1 follow-up (log or disable the overlap under profiling) | O7 review |
| Timeline off cost in `Stream::destroy` | n/a | reads the timeline's `signaled_value` (one Objective-C property read) per destroy even with the timeline off; a task's first wait before any `set_stage` is attributed to stage "" | O1 follow-up (minor) | O1 reviews |
| Groth16 helper env access | n/a | Go's `os.Setenv` (CONSTRAINTS_JSON, GROTH16) can run while the Rust `groth16-gpu-setup` thread reads env vars (G16 moved arming beside the R1CS read); Rust's `ENV_LOCK` does not cover Go. Low risk on macOS (libc locks environ) | G16 follow-up | G16 review |
| Groth16 helper Go/Rust hooks handshake | n/a | `gpuHooks` written from the Rust setup thread, read on the main goroutine, ordered only by a Rust `Condvar` the Go memory model cannot see; sound on arm64, the Go race detector would flag it | G16 follow-up (comment or atomic) | G16 review |
| Groth16 helper domain tables | n/a | the domain read ahead of the key and `pk.Domain` are both live until `proveGroth16Gpu` returns (a second copy during the MSMs); inside the measured peaks (helper 14.40 GiB, was 15.43) | G16 follow-up | G16 review |
| GPU R1CS solver with `dropR1csAfterSolve` | n/a | not exercised by a test (opt-in `SP1_GPU_R1CS_SOLVER=gpu` + a prep cache Macs do not ship) | G16 follow-up | G16 review |
| `kb_ntt_dif_tile` comment and tests | n/a | the kernel-body comment still describes the rejected 512-thread TILE_K = 3 design; the committed tests do not cover the thread-count fallback or several tiles per threadgroup (> 65,536 tiles; the reviewer's scratch tests pass) | O4 follow-up (next kernel-touching item: comment; add a many-tiles case to `metal_ntt`) | O4 reviews |
| `fri_window_split_reduce` bound comment | n/a | says "at most 2^31 products"; `monty_reduce` needs n ≤ MOD; actual n is tiny | O6 follow-up (comment) | O6 review |
| `logup_gkr_round.metal:28` comment | n/a | still says device rounds are 0 unless the env var is 1 (kept for metallib byte-identity during O2) | O2 hand-off (next kernel-touching item) | O2 review |
| `prep_cache_budget()` doc comment | n/a | lists only the CUDA/HIP defaults, not the Metal commit-only 64 MiB arm | O11 follow-up (comment) | O11 review |
| Idle footprint after `Destroy` (O12) | n/a | not measured settled: V8's test ends the server 0.5 s after dropping its keys (12.46 → 11.65 GiB in the last 0.45 s) | O12 follow-up (a pause after `Destroy`) | W6 gate ; **W6b gate: measured, see the W6b list below** |

### Added at the W6b gate (2026-11-29), from the R1 merge review and the gate runs

| Feature | CUDA | Metal (merged tree) | Parity item | Found in |
|---|---|---|---|---|
| Idle footprint after `Destroy` (2^28 tier) | n/a | **11.23-11.29 GiB** settled 1.4 s after the 16 keys' `Destroy` (GPU-resident 10.43 GiB at the last proof's end): the server keeps its pool cache, pinned trace buffers and caches while idle; `metal_trim_pool` trims only arena chunks | lead E-W6b-5 (idle trim; owner decision: it changes what an idle worker holds) | W6b gate |
| V8 benchmark's key drops | n/a | without `SP1_V8_IDLE_SECS` the `SessionKey` drops' spawned `Destroy` tasks never run (the test's current-thread runtime is not awaited) and the server exits holding its keys; the new opt-in knob awaits after the drop | none (test harness; default unchanged) | W6b gate |
| `metal-pool` line after every proof | n/a | the server prints `metal-pool: proof ...; arena off; ...` and calls `metal_trim_pool` (a no-op with the arena off) after every proof even with `SP1_METAL_POOL_ARENA` unset: one extra stderr line against W6 | R1 follow-up (minor; a strict stderr parser sees it) | R1 review |
| `SP1_METAL_POOL_ARENA` unrecognised values | n/a | any value other than `auto`, `1`, `on` or `true` (e.g. `AUTO`, `yes`, empty) is off with no warning: a typo when opting in leaves the arena off silently | R1 follow-up (warn on unknown values) | R1 review |
| Arena between proofs (`auto`) | n/a | chunks that still hold long-lived blocks (setup keys, shrink/wrap outputs) are never released: after a proof 12 chunks, 7.3-7.7 GiB, stay mapped (trimmed 0-4 GiB); also the source of the Groth16 group bound rise (19.46 → 19.6 GiB) | R1 hand-off (a lifetime hint keeping long-lived blocks out of transient chunks) | R1 review |
| R1 note §3 / §7.1 | n/a | still describe round 1 (free arena space counted free in `cuda_mem_get_info`; arena on by default); §10 supersedes them | R1 follow-up (doc) | R1 review |
| clippy of `sp1-sdk --test metal_worker_bench` | n/a | blocked by a pre-existing deny-by-default `uninit_vec` in `sp1-gpu-plonk/src/prover.rs:3102` (upstream code, not in the Metal port); the test builds without warnings | none here (upstream; PAR11 owns the PLONK crate) | W6b gate |

### Added at the W7 gate (2026-12-01), from the W7 merge reviews and the gate runs

| Feature | CUDA | Metal (merged tree `f76993bf8`) | Parity item | Found in |
|---|---|---|---|---|
| Idle footprint after `Destroy` (2^28 tier, arena on by `hw.memsize`) | n/a | **10.35 GiB** `phys_footprint` (GPU-resident 9.56 GiB) settled 1.9 s after the 16 keys' `Destroy` and flat for 13 s (W6b gate, arena off: 11.29). IT1's idle trim was **not merged** (strict `metal_policy_arms` failure on its comment, fix pending); on IT1's branch binary the trim takes it to 6.60 GiB (5.82 GPU-resident) | IT1 (re-merge after its comment fix) | W7 gate |
| Sticky device fault with eager commit (M5 Max default) | the error surfaces at the next sync | a faulting command buffer that was committed eagerly finishes sooner, so the fault (right message and index) often surfaces at a later launch or flush, not first at the stream sync; CUDA semantics allow either | none (callers that assume launches return Ok until sync see Err earlier) | WH1 review |
| Groth16 gnark phase spread (2^28, helper) | n/a | the merged tree's gnark phase median equals the W7 start's (5.37 vs 5.34 s) but is bimodal: 4 of 10 scored rounds at 5.56-5.83 s against 5.31-5.42 s for all 6 old rounds; one of 4 rounds with `SP1_METAL_EAGER_COMMIT=0` was also slow (5.72 s), so eager commit is not shown to be the cause | W8 lead (attribute the slow rounds) | W7 gate |
| `SP1_GPU_ZEROCHECK_BIV_G=12` | selects vec12 | falls back to the per-GPU default (vec4 on the M5 Max, scalar elsewhere; O3G) with a warning (vec12 not ported) | PAR4 | O3, O3G |
| Linux-target `cargo check` of crates whose dev-dependencies build `ring` (`sp1-gpu-zerocheck --tests`, `sp1-gpu-logup-gkr`, `sp1-gpu-server`) | n/a | cannot run on this Mac (no `x86_64-linux-gnu-gcc` for ring's C build); the `sp1-gpu-sys` and `sp1-gpu-zerocheck` lib checks pass | C1 (owner hardware / Docker) | O3, O5, IT1 merges |

### Added at the rebase onto hemilabs/sp1 `02d758e20` (2026-12-02, `notes/REBASE-02d758e20.md`)

| Feature | CUDA | Metal (branch `zkminer/metal-rebase`) | Parity item | Found in |
|---|---|---|---|---|
| Jagged sumcheck with eq(z_row, ·) factored (#22, `EqZRow::Factored`, `jagged_two_round_*_factored`) | on when every column height is a multiple of 8 | **ported** (2 MSL kernels; `JaggedSumcheckMle` is 56 bytes with `eq_z_row_quad`); same rule; values equal the full-table kernels' (`metal_jagged_sumcheck` tests, det gate) | none | rebase |
| Zerocheck point-at-infinity mode (#22, `SP1_GPU_ZC_INF`, `SP1_GPU_ZC_INF_CHECK`; `ChunkStatic::inf`, bivariate `inf_mode`) | default on SYCL, off on CUDA/HIP, env-selectable | **off; the variables are ignored with a warning** (`zc_inf_supported`): the Metal kernels have no top-degree variant. `ChunkStatic` carries the `inf` word (112 bytes, null) for the layout only | PAR4 (port if a Metal measurement wants it) | rebase |
| Zerocheck wave-uniform `v8` register files (#22, `*_uniform_*_v8_kernel`) | selectable | 2 more unported live getters (unreachable: the wave-uniform kernels are off on Metal, H3 row) | PAR4 | rebase |
| Proof progress file (#25, `SP1_PROGRESS_FILE`) | written by sp1-prover's local worker client | **the same** (the Metal server builds the same `SP1LocalNode`; nothing Metal-specific) | none | rebase |
| "out of GPU memory" proof failure (#24) | a task whose error/panic text is a device allocation failing marks its proof | **the same**: a Metal allocation over the budget returns `CUDA_OUT_OF_MEMORY`, which reaches the proof as slop's `AllocError { .. }` panic text that #24 matches (not exercised on a Mac at this rebase) | none | rebase |
| Windows/HIP/SYCL fixes (#18-#20, #26, #27, #29: video-memory budget, pipe owner check, `LockFileEx` queue, SYCL caches and reductions, 11 GB tier) | Windows, HIP, SYCL | not applicable (no code path on macOS); the macOS arms (`groth16_queue` `hw.memsize`, `transport` same-user check, `prep_cache` and tier table) are kept beside them | none | rebase |

## 3. Getter status (generated)

`python3 -I sp1-gpu/tools/metal/gen_kernel_table.py --parity` prints one row per getter that is **not
ported**. At the W2 gate (2026-11-24, `92e6b0c70`) the table has 273 declared getters, 177 live, 149 ported.
The 124 rows below are: 51 live unported getters, 1 test-only and 72 unreferenced getters (PAR13). The
generator's "kernel item (W1/W2)" label on the live rows is out of date: after W2 they belong to PAR4
(the 24 `zerocheck_fused_sequential_*` variants), PAR2 (the 4 `sys/src/scan.rs` septic-curve scans and the
Global tracegen kernels) and PAR1 / PAR3 (recursion and RISC-V tracegen in `sys/src/tracegen.rs`). Ported
getters are not listed; their rows are closed by the item tables in §1 and §1b. The table below is the
generator's output, unchanged. Run the generator again to bring it up to date. Do not edit it by hand.

| Getter | Declared in | Usage | Metal status | Parity item |
|---|---|---|---|---|
| `curve_scan_local_kernel` | `sys/src/scan.rs` | live | Unported | kernel item (W1/W2) |
| `curve_scan_offsets_kernel` | `sys/src/scan.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_univariate_poly_eval_koala_bear_base_ext_kernel` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `hadamard_univariate_poly_eval_koala_bear_base_kernel` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `hadamard_univariate_poly_eval_koala_bear_ext_kernel` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_1024_koala_bear_extension_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_1024_koala_bear_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_128_koala_bear_extension_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_128_koala_bear_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_256_koala_bear_extension_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_256_koala_bear_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_32_koala_bear_extension_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_32_koala_bear_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_512_koala_bear_extension_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_512_koala_bear_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_64_koala_bear_extension_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_constraint_poly_eval_64_koala_bear_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_koala_bear_base_ext_sum_as_poly` | `sys/src/jagged.rs` | unreferenced | Unported | PAR13 |
| `jagged_koala_bear_extension_populate` | `sys/src/jagged.rs` | unreferenced | Unported | PAR13 |
| `jagged_koala_bear_extension_virtual_fix_last_variable` | `sys/src/jagged.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_circuit_transition_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_extract_output_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_first_layer_transition_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_row_last_circuit_layer_kernel_circuit_layer_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_circuit_layer` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_circuit_layer_kernel_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_first_layer_kernel_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_interactions_layer_kernel_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_populate_last_circuit_layer_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_sum_as_poly_first_layer_kernel_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_sum_as_poly_layer_kernel_circuit_layer_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_sum_as_poly_layer_kernel_interactions_layer_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `mle_fix_last_variable_koala_bear_base_base_constant_padding` | `sys/src/kernels.rs` | test only | Unported | PAR13 |
| `recursion_base_alu_generate_preprocessed_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_base_alu_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_convert_generate_preprocessed_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_convert_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_ext_alu_generate_preprocessed_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_ext_alu_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_linear_layer_generate_preprocessed_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_linear_layer_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_poseidon2_wide_generate_preprocessed_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_poseidon2_wide_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_prefix_sum_checks_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_sbox_generate_preprocessed_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_sbox_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_select_generate_preprocessed_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `recursion_select_generate_trace_koala_bear_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_add_lookup_counts_kernel_ptr` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_branch_generate_trace_kernel_ptr` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_global_generate_trace_decompress_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_global_generate_trace_finalize_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_global_search_offsets_kernel` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_mul_generate_trace_kernel_ptr` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_shift_right_generate_trace_kernel_ptr` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `riscv_simple_alu_generate_trace_kernel_ptr` | `sys/src/tracegen.rs` | live | Unported | kernel item (W1/W2) |
| `round_kernel_1_128_4_8_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_1_32_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_1_32_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_1_64_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_1_64_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_1_64_4_8_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_32_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_32_2_2_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_32_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_32_2_3_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_64_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_64_2_2_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_64_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_2_64_2_3_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_32_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_32_2_2_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_32_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_32_2_3_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_64_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_64_2_2_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_64_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_64_2_3_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_64_4_8_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_4_64_4_8_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_32_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_32_2_2_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_32_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_32_2_3_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_64_2_2_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_64_2_2_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_64_2_3_false` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `round_kernel_8_64_2_3_true` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `scan_kernel_large_bb31_septic_curve` | `sys/src/scan.rs` | live | Unported | kernel item (W1/W2) |
| `single_block_scan_kernel_large_bb31_septic_curve` | `sys/src/scan.rs` | live | Unported | kernel item (W1/W2) |
| `sumcheck_observe_and_sample_cubic_duplex` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_cubic_multi_field_32` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quadratic_duplex` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quadratic_multi_field_32` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quartic_duplex` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quartic_multi_field_32` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `zerocheck_fix_last_variable_and_sum_as_poly_base_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `zerocheck_fix_last_variable_and_sum_as_poly_ext_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `zerocheck_fused_sequential_bivariate_kb_1024_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_kb_256_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_kb_512_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_vec12_kb_128_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_vec2_kb_128_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_vec4_kb_128_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_vec4_uniform_kb_128_v0_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_vec4_uniform_kb_128_v16_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_vec4_uniform_kb_128_v32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_coop_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_coop_kb_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_coop_wide_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_coop_wide_kb_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_ext_1024_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_ext_256_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_ext_512_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_1024_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_256_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_512_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_ext_128_v0_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_ext_128_v16_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_ext_128_v32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_kb_128_v0_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_kb_128_v32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_sum_as_poly_base_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `zerocheck_sum_as_poly_ext_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
