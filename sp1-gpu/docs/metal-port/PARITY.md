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
added its own table at its merge. C1 adds none (`notes/C1.md`).

## 1. Rows from the W1 item notes

### H0 (`notes/H0.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Backend selection | `SP1_GPU_BACKEND=cuda`, or nvcc auto-detection | `SP1_GPU_BACKEND=metal`, auto on aarch64 macOS, `BACKEND = "metal"` | none (platform). The policy arms are H3's. |
| Groth16/R1CS GPU entry points | `None` on CUDA (gnark uses ICICLE/sppark only under `groth16-cuda`) | `None` | W5 (B items) |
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
| `sp1_profile_flush` / `SP1_GPU_KERNEL_PROFILE` | writes the GPU kernel profile | hook, empty until H1c records dispatch timestamps | H1c |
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
| Live getters without an MSL kernel (175 today) | all implemented | `Unported`; launching one panics with its name | K1, X1–X5, I1–I6, G0/PAR1–PAR4 per kernel |
| Off-path getters (2 test-only, 90 unreferenced) | implemented | `Unported` | PAR13 |
| GPU SNARK entry points (45) | CUDA (groth16/plonk crates, behind their `cuda` feature) | not exported; off the server path while `sp1-recursion-gnark-ffi/cuda` is off; deferred in the audit | W5 (22, Groth16), W7 (23, PLONK) |

### H3 (`notes/H3.md`)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Zerocheck wave-uniform kernels (`SP1_GPU_ZEROCHECK_UNIFORM`) | off by default, env-selectable | off; env ignored with a warning | PAR4 |
| Zerocheck cooperative kernels (coop, coop-wide) | chosen per chunk (96 KiB cap) | never chosen (32 KiB cap, `coop_max_phys = 0`) | PAR4 |
| Zerocheck interpreter tiers 256/512/1024 | available | host assert max_reg ≤ 128 (measured 94) | PAR4 |
| Zerocheck bivariate G default (`SP1_GPU_ZEROCHECK_BIV_G`) | 4 (vec4) | 1 (generic tiered), env honoured | I3b (measure vec4), PAR4 |
| Zerocheck tuned/untuned defaults (coop-wide 0, min cost 300) | untuned | untuned (= CUDA) | none |
| LogUp-GKR `fill_grid_one_wave` cap (`SP1_GPU_REDUCE_BLOCKS_PER_SM`) | 1 block per SM | uncapped (assumed better: 32 cores) | W6 measurement (A/B switch) |
| LogUp-GKR device rounds | 1 | 0 (host rounds) | I2c |
| Trace prefetch (`SP1_GPU_TRACE_PREFETCH_MIB`) default | 4096 MiB above 24 GiB | 0 | PAR8 (O13 zero-copy first) |
| Preprocessed-data cache (`SP1_GPU_PREP_CACHE_MIB`) default | 2048 MiB above 24 GiB | same rule on the working-set budget | none (V1′/V2 check G-BUD) |
| Host codewords, `SP1_GPU_TRACEGEN`, merkle compress block, `CUDA_VISIBLE_DEVICES` | — | = CUDA | none |
| GPU Groth16 / PLONK crates' `cuda` feature | GPU paths | `compile_error!` on macOS | W5 / PAR11 |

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
| `SP1_GPU_KERNEL_PROFILE` | per-kernel GPU timing written by `sp1_profile_flush` | not implemented; `sp1_profile_flush` writes the `SP1_METAL_PROFILE` counters | O-item (profiling) |
| Pageable H2D > 4 MiB on a busy stream | `cudaMemcpyAsync` returns after the source is read (driver staging, no full stream wait) | synchronizes the stream, then CPU copy (counted host wait) | O-item (staging ring) |
| Pageable D2H | returns once the data landed | synchronize the stream, then CPU copy (counted readback) | none (same contract) |
| Staging buffers | driver-internal | `newBufferWithBytes` per upload ≤ 4 MiB, outside the allocator budget and the GPU-resident counters, released when its command buffer completes; the command buffer is committed once 64 MiB are staged into it | none (transient, bounded per command buffer) |
| Copy range past the allocation | undefined / illegal address | error naming the pointer; the allocator's size-class rounding counts as addressable | none |
| `bytes:…:ptrs` debug check | n/a | every 8-byte word of such an argument is checked as a pointer: annotate `ptrs` only on structs whose aligned 8-byte words are all pointers or null | H2 (finer annotation if a kernel needs it) |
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
| `zerocheck_layout_*` FFI layout probes (`layout_check.cu`, test-only) | C++ `sizeof`/`offsetof` of the `.cuh` structs | exported, panic "not ported" | I3a/I3b (write the MSL structs, report their layout) |
| `test-artifacts` guest ELFs in crate tests | built by `cargo prove` in CI | placeholders; `fibonacci-program-tests` is the sp1-gpu fibonacci ELF with `n = 10` (test harness only, not the product) | ZS5/P1-ELF (a durable guest-ELF source) or a Mac guest toolchain |

### T2′ (`notes/T2p.md`, merged at W1b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Transcript conformance harness (`shard_prover/tests/metal_transcript.rs`) | none (CUDA CI compares proofs by verification only) | CPU-vs-Metal transcript diff via verifier replay, macOS only | T2′ (test tooling; a Linux arm comparing CPU and CUDA is possible later, D6) |
| T2′ fixture shard threshold | tier threshold | fixtures pin 2^27 (the Metal tier default is 2^28, E-W1-5) to keep the CPU reference under one heavy slot | none (test harness only) |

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
| `SP1_GPU_ZEROCHECK_BIV_G=2/4/12` | selects the vec2/vec4/vec12 bivariate kernels | still honoured on Metal and selects kernels that are not ported. The launch or PSO check fails loudly. (`SP1_GPU_ZEROCHECK_UNIFORM`, by contrast, is ignored on Metal.) | I3b / PAR4: filter to ported values on Metal | H3 review |
| Cooperative pad-adjustment kernel (`zerocheck_pad_adj_coop_kernel`) | launched by default | also launched by default on Metal, unless `SP1_GPU_ZEROCHECK_PAD_ADJ_LEGACY` is set. Its threadgroup memory is `max(coop_n_phys)*4` bytes and is not checked against 32 KiB on the host. The H3 note says the coop getters are never called on Metal, which is wrong for this kernel. | I3b (port it, or force legacy on Metal and add a PARITY row) | H3 review |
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
| `SP1_METAL_PROFILE=1` launch cost with several threads | n/a | every launch takes the global `STAGES` mutex; 8 threads: about 430 ns per launch vs 150 ns with the profile off (single thread unaffected) | W6 profiling item (thread-local or atomic per-stage counters) | H1c review |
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

## 3. Getter status (generated)

`python3 -I sp1-gpu/tools/metal/gen_kernel_table.py --parity` prints one row per getter that is **not
ported**. At the W1b gate (2026-11-23, `726d0fe9e`) the table has 273 declared getters, 177 live, 65 ported
(K1, X1, X2, X3, X5 and the Metal-only test getters). The 208 rows below are: 128 live unported getters
(parity item: the kernel item that ports each one), 3 test-only and 77 unreferenced getters (PAR13). Ported
getters are no longer listed; their rows are closed by the item tables in §1. The table below is the
generator's output, unchanged. Run the generator again to bring it up to date. Do not edit it by hand.

| Getter | Declared in | Usage | Metal status | Parity item |
|---|---|---|---|---|
| `batch_koala_bear_base_ext_kernel` | `sys/src/basefold.rs` | live | Unported | kernel item (W1/W2) |
| `batch_koala_bear_base_ext_kernel_flattened` | `sys/src/basefold.rs` | live | Unported | kernel item (W1/W2) |
| `bp_cached_interpolate_kernel_duplex` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `bp_cached_interpolate_kernel_multi_field_32` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `bp_cached_precompute_kernel` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `bp_cached_round2_kernel` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `bp_cached_round_kernel` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `branching_program_kernel` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `count_and_add_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `curve_scan_local_kernel` | `sys/src/scan.rs` | live | Unported | kernel item (W1/W2) |
| `curve_scan_offsets_kernel` | `sys/src/scan.rs` | live | Unported | kernel item (W1/W2) |
| `fill_buffer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `fixLastVariable_kernel` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `fix_last_two_variables_jagged_felt` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `fix_last_variable_jagged_ext` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `fix_last_variable_jagged_felt` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `fix_last_variable_jagged_info` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `flatten_to_base_koala_bear_base_ext_kernel` | `sys/src/basefold.rs` | live | Unported | kernel item (W1/W2) |
| `generate_col_index` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `generate_start_indices` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_fix_last_variable_and_sum_as_poly_base_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_fix_last_variable_and_sum_as_poly_ext_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_fold1_grid1` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_fold1_grid2` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_fold2_grid1` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_fold2_grid2` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_sum_as_poly_base_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_sum_as_poly_ext_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `hadamard_univariate_poly_eval_koala_bear_base_ext_kernel` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `hadamard_univariate_poly_eval_koala_bear_base_kernel` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `hadamard_univariate_poly_eval_koala_bear_ext_kernel` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `initialize_jagged_info` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `interpolateAndObserve_kernel_duplex` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `interpolateAndObserve_kernel_multi_field_32` | `sys/src/jagged.rs` | live | Unported | kernel item (W1/W2) |
| `jagged_chip_layouts_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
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
| `jagged_eval_kernel_chunked_ext` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `jagged_eval_kernel_chunked_felt` | `sys/src/kernels.rs` | test only | Unported | PAR13 |
| `jagged_fold_metadata_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `jagged_koala_bear_base_ext_sum_as_poly` | `sys/src/jagged.rs` | unreferenced | Unported | PAR13 |
| `jagged_koala_bear_extension_populate` | `sys/src/jagged.rs` | unreferenced | Unported | PAR13 |
| `jagged_koala_bear_extension_virtual_fix_last_variable` | `sys/src/jagged.rs` | unreferenced | Unported | PAR13 |
| `jagged_two_round_fix_and_sum` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `jagged_two_round_sum_as_poly` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_circuit_transition` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_circuit_transition_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_extract_output` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_extract_output_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_first_layer_transition` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_first_layer_transition_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_first_sum_as_poly_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_fix_and_sum_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_fix_and_sum_first_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_fix_and_sum_interactions_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_fix_and_sum_last_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_fix_last_row_last_circuit_layer_kernel_circuit_layer_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_circuit_layer` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_circuit_layer_kernel_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_first_layer` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_first_layer_kernel_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_interactions_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_fix_last_variable_interactions_layer_kernel_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_fix_last_variable_last_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_populate_last_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_populate_last_circuit_layer_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_sum_as_poly_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_sum_as_poly_first_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_sum_as_poly_first_layer_kernel_koala_bear` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_sum_as_poly_interactions_layer` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_sum_as_poly_layer_kernel_circuit_layer_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_sum_as_poly_layer_kernel_interactions_layer_koala_bear_extension` | `sys/src/logup_gkr.rs` | unreferenced | Unported | PAR13 |
| `logup_gkr_two_round_fix_and_sum_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_two_round_fix_and_sum_first_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_two_round_sum_circuit_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `logup_gkr_two_round_sum_first_layer` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `mle_fix_last_variable_koala_bear_base_base_constant_padding` | `sys/src/kernels.rs` | test only | Unported | PAR13 |
| `padded_hadamard_fix_and_sum` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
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
| `sum_to_trace_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `sumcheck_observe_and_sample_cubic_duplex` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_cubic_multi_field_32` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quadratic_duplex` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quadratic_multi_field_32` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quartic_duplex` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `sumcheck_observe_and_sample_quartic_multi_field_32` | `sys/src/sumcheck.rs` | unreferenced | Unported | PAR13 |
| `transition_kernel` | `sys/src/jagged.rs` | test only | Unported | PAR13 |
| `transpose_even_odd_koala_bear_base_ext_kernel` | `sys/src/basefold.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_aggregate_partials_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_aggregate_partials_strided_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_column_tile_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_column_tile_kb_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fix_geq_state_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fix_last_variable_and_sum_as_poly_base_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `zerocheck_fix_last_variable_and_sum_as_poly_ext_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `zerocheck_fused_sequential_bivariate_kb_1024_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_kb_128_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_kb_256_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_kb_32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_kb_512_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_bivariate_kb_64_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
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
| `zerocheck_fused_sequential_ext_128_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_ext_256_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_ext_32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_ext_512_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_ext_64_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_1024_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_128_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_256_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_512_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_kb_64_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_ext_128_v0_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_ext_128_v16_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_ext_128_v32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_kb_128_v0_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_fused_sequential_uniform_kb_128_v32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_geq_corrections_bivariate_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_geq_corrections_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_gkr_corner_sweep_kb_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_gkr_sweep_ext_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_gkr_sweep_kb_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_pad_adj_1024_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_pad_adj_128_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_pad_adj_256_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_pad_adj_32_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_pad_adj_512_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_pad_adj_64_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_pad_adj_coop_kernel` | `sys/src/kernels.rs` | live | Unported | kernel item (W1/W2) |
| `zerocheck_sum_as_poly_base_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
| `zerocheck_sum_as_poly_ext_ext_kernel` | `sys/src/kernels.rs` | unreferenced | Unported | PAR13 |
