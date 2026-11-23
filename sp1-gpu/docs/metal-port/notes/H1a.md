# H1a: allocator, address map and working-set budget

Date 2026-11-22. Branch `sp1metal/H1a` (worktree `/Users/user/zkminer/deps/sp1-wt-H1a`), from `zkminer/metal` @ `a01ef7b0e` (H0 merged). Machine M5 Max, 36 GB, macOS 27.2. Paths are relative to `sp1-gpu/crates/` unless they are absolute. Logs and helper scripts are in `/Users/user/zkminer/scratch/sp1/W1/H1a/`.

## What H1a delivers

PLAN section 6 W1 row H1a, with sections 2.2, 3.1 (device and host memory rows) and 3.4.

| Requirement | Where | Status |
|---|---|---|
| Caching shared-buffer allocator | `sys/src/metal/alloc.rs` `alloc_device`/`free_device` | done. Every block is a `StorageModeShared` `MTLBuffer` of its own. Freed blocks are cached by size class. |
| No double cache with cudart's per-stream block cache | `alloc.rs` module doc | done. There is no per-stream cache here. cudart's small blocks (up to 1 MiB) stay live from this allocator's view. When cudart's OOM path gives them back and retries, they land in this cache, and the retried allocation evicts them. |
| Stream ordering of reuse | `StreamOrder` trait, `set_stream_order`, `forget_stream` | done against a hook. A block is reused on the stream that freed it with nothing to wait for. On another stream, `order_after(taker, freer)` is called, as SYCL's `take_cached_block` does with an event. A synchronous `cuda_malloc` calls `synchronize(freer)`. A real release calls `synchronize_all()` first, without the allocator lock held. **H1b must install its implementation**: until then the default does nothing, which is correct only because no GPU work exists yet. |
| Interval map | `sys/src/metal/addr.rs` | done. A `BTreeMap` keyed by `gpuAddress` and one keyed by CPU address, both under a `std::sync::RwLock`. `parking_lot` is not a dependency of sys, and the rules allow no new crate. Each lookup is one `range(..=addr).next_back()`. `Resolved` gives the buffer, buffer offset, GPU and CPU address, and the bytes remaining of the request and of the capacity. Blocks in the cache are unmapped, so a pointer into freed memory does not resolve. |
| Host map, `cuda_malloc_host(_huge)`, `cuda_free_host(_huge)` | `alloc_host`/`free_host` | done. Returns the shared buffer's `contents()`, mapped both ways. There is no huge-page variant on Metal; `_huge` is the same call. |
| `host_register` / `unregister` | `register_host`/`unregister_host` | done. The range is rounded out to whole pages and wrapped with `newBufferWithBytesNoCopy`, without a deallocator. The region covers exactly the caller's range, at its offset in the buffer. Two registrations that share a page both work (tested). When Metal returns nil, the call succeeds without a buffer, like SYCL's no-op. This is counted in `unbacked_registrations`, and unregistering it succeeds. Overlapping registrations are refused (`AlreadyRegistered`). **Deviation from the PLAN wording:** the PLAN says misaligned memory falls back to an unregistered no-op. Rounding out to pages wraps misaligned memory too. That case was measured working on heap `Vec` memory. |
| Budget (2.2) | `sys/src/metal/budget.rs` | done; details below. |
| Drain and retry | `alloc_device`, `alloc_host` | done. If Metal returns nil, the whole cache is released and the allocation is tried once more. A second nil returns `OutOfMemory`. Over-budget requests evict and never call Metal. |
| `cuda_mem_get_info` | `mem_info` | `total` is the budget. `free` is the budget minus bytes in use (live device, pinned and registered memory) minus the host reserve. Cached blocks count as free, because an allocation evicts them. |
| `cuda_release_cached_memory` | `release_cached` | done. It waits for every stream, then releases the whole cache. |
| `maxBufferLength` cap | `alloc_device`, `alloc_host` | done. A larger request returns the static error `Metal: allocation exceeds maxBufferLength`, not out-of-memory, without calling Metal. Measured `maxBufferLength` is 22,613,000,192 bytes (21.06 GiB). |
| First-touch-aware pooling | `State::take_close`, `take_at_least`, `evict_for` | done (numbers below). |
| GPU-resident byte counters per phase | `stats()`, `begin_phase()`, `phase_report()` | done. Counted: live, cached, pinned, registered and releasing bytes, their peak, and the device's `currentAllocatedSize` and its peak. Per phase: start, peak resident, peak live, peak `currentAllocatedSize`, fresh bytes and reused bytes. Process counters cover fresh, reused, pressure reuses, evicted, released, drain retries, failures and unbacked registrations. Nothing calls `begin_phase` yet; the stage items (W2) and V1′ do. |
| Audit `slop` for host derefs of device pointers | below | done. None found. |
| Further runtime fns in this group | `alloc.rs` C ABI | `cuda_malloc`, `cuda_free`, `cuda_malloc_async`, `cuda_free_async`, `cuda_free_live_blocks`, and the mem-pool trio `cuda_device_get_default_mem_pool`, `cuda_device_get_mem_pool`, `cuda_mem_pool_set_release_threshold`: 16 runtime functions in all. `sp1_hip_arena_*` and the error statics are H1d's (E-W0-6, E-W0-7). |

### Allocation policy (ported from `lib/sycl/runtime.cpp` `round_alloc_size`, `cached_malloc`, `cached_free`, `evict_until_fits`)

1. **Size class.** Up to 1 MiB, the request is rounded up to a multiple of 4 KiB. Above 1 MiB it is rounded to a multiple of a sixteenth of its power of two (SYCL's rounding, same lines).
2. **Reuse.** A request first takes a cached block of its class, else one up to twice its class (SYCL: "the sumcheck rounds halve their buffers").
3. **Under pressure.** If a fresh block would not fit in the budget, the smallest cached block of at least the class is reused (SYCL `it3`). Only if there is none are cached blocks evicted, largest first and only until the request fits (`evict_until_fits`). Every real release waits for every stream first, for SYCL's reason (a block can also have been used on another queue). On Metal there is a second reason: kernels reach buffers by GPU address, so a command buffer does not retain them.
4. **Cache cap.** A freed block is kept while the cache holds at most `SP1_METAL_POOL_CACHE_BYTES` (default: half the budget, as risc0's pool cap). Otherwise it is released after the streams are idle. SYCL's default is three quarters of the card. Half was chosen because the cache's idle bytes are host memory on a Mac.
5. **Synchronous calls.** `cuda_malloc` serves any stream. `cuda_free` waits for every stream (as `cudaFree` synchronizes the device), then caches the block with no stream attached.
6. **Not from CUDA.** `cuda_malloc`/`cuda_free` go through the same cache. SYCL's raw `malloc_device` is not used: a fresh buffer costs its first touch. Only plonk and groth16 (W5/W7) call these functions.

### Budget (`budget.rs`)

- `limit` is `SP1_METAL_MAX_WORKING_SET_BYTES` if set, capped at `recommendedMaxWorkingSetSize`; otherwise it is `recommendedMaxWorkingSetSize` itself.
  - Values use binary suffixes, parsed as in risc0 (`parse_bytes`).
  - A malformed or zero value is reported on stderr and ignored, as in risc0.
  - `set_limit_override` replaces it at run time, for tests and tools.
- `SP1_METAL_BUDGET_SCOPE`:
  - `device` (the default, as in risc0) checks the larger of the device's `currentAllocatedSize` and the allocator's own bytes. This catches buffers allocated outside this allocator (tested).
  - `allocator` checks only the allocator's own bytes. The tests use this mode.
- `SP1_METAL_HOST_RESERVE_BYTES` (default 2 GiB, SYCL's `SP1_GPU_ALLOC_MARGIN_MB`) only shapes the `cuda_mem_get_info` report. **Assumed, not measured**: V1′ calibrates it with the tier table.
- `SP1_METAL_POOL_CACHE_BYTES`: see the allocation policy above.
- Every value is read once per process. `tests/metal_budget_env.rs` re-runs its own binary with each setting.
- Measured on this Mac (`child_defaults`): `recommendedMaxWorkingSetSize` is 30,150,672,384 B (28.08 GiB).

**Not here: T4's alias.** gpu-run exports `RISC0_METAL_MAX_WORKING_SET_BYTES` (2 GiB for `--light`), and SP1 does not read it yet. T4 owns that alias in `budget.rs`. Until T4 lands, the 2 GiB light budget is not enforced on SP1 processes, so the H1a tests keep themselves under about 300 MiB.

### Error values

`alloc.rs` returns `SUCCESS` (null message) and `OUT_OF_MEMORY` (message pointer 1). These are the SYCL encoding, which H1b's and H1d's `status.rs` also use (checked in their worktrees on 2026-11-22). Budget and Metal refusals return out-of-memory, so cudart releases its caches and retries as on CUDA. The details go to stderr and to `alloc::last_error()`. Other errors carry static C strings, so nothing is leaked per call.

## Audit: `slop` host dereferences of device pointers (PLAN 3.4)

Read: `slop/crates/alloc` (`buffer.rs`, `slice.rs`, `init.rs`, `raw_buffer.rs`, `mem.rs`), `slop/crates/tensor/src/inner.rs`, and a grep over every slop crate generic over `A: Backend`/`Allocator` for `from_raw_parts`, `ptr::read`, `.read()` and `*ptr`.

- **The data is only dereferenced on `CpuBackend`.** That covers `Deref`/`DerefMut` of `Slice` and `Init`, `as_slice`, `pop`, `clear`, `spare_capacity_mut`, `PartialEq`, `Serialize`, and `TensorView(Mut)::as_slice`.
- **The generic code does arithmetic only.** `Index` on `Buffer`, `Slice` and `Tensor` builds `&[T]`/`&Init` over the device pointer, but `Init` has no generic `Deref`; reading goes through `copy_into_host`, the backend's `copy_nonoverlapping`.
- **Clone and the copy methods go through the backend.** That is `Buffer::clone`, `extend_from_*`, `copy_*_host*` and `write_bytes`.
- The remaining hits are the CPU-only `multilinear/src/mle.rs:266` and `RawBuffer`'s allocator `ptr::read`. Neither touches device memory.

Verdict: slop never dereferences a device pointer on the host. This needs no change.

One remaining risk: references to device memory (`&[T]` over a `gpuAddress`) are formally invalid Rust references, exactly as they are on CUDA. No read happens through them. On this Mac the `gpuAddress` (for example `0x10000018000`) differs from `contents()` (`0x105190000`), so a stray host dereference would read the wrong memory or fault rather than work by accident.

Not audited: the `sp1-gpu` crates' own raw-pointer code. The H1c copies and the H1c/H1e debug pointer checks cover that.

## Tests and gates (all run; results measured)

GPU runs used `~/zkminer/bin/gpu-run --light` with memguard running (pid 16641). `CARGO_TARGET_DIR=/Users/user/zkminer/deps/sp1-wt-H1a/target`. The wrapper is `scratch/sp1/W1/H1a/cb.sh`, which sources `env.sh` and filters cargo's manifest warnings.

| Gate | Command / check | Result |
|---|---|---|
| Unit/GPU tests | `cargo test -p sp1-gpu-sys --test metal_alloc --test metal_alloc_live_blocks --test metal_budget_env --test metal_build --test metal_backend` | **34/34 pass** (`tests-final.log`): 16 + 1 + 6 H1a, 3 + 8 H0. |
| G-DET | the three H1a test binaries run 20 times (`det.sh`) | **20/20** pass (`det.log`). There is no transcript here; this gate checks that the allocator tests are stable, including the 8-thread stress test. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, all three binaries, `--test-threads=1` (`gval.sh`) | 23/23 pass. The run printed "Metal API Validation Enabled" and "Metal GPU Validation Enabled", with no validation errors (`gval.log`). `SP1_METAL_DEBUG` has no effect yet (H1c/H1e). |
| G-IR | — | **Not applicable:** H1a adds no kernels. |
| G-MEM | `stats()`/`phase_report()` exist and are tested | The counters are delivered. No stage exists yet whose peak could be recorded. |
| G-PERF | `first_touch_cost_of_fresh_and_reused_blocks`, 5 standalone runs (`perf.log`) | Numbers below. |
| G-REG (Mac) | `cargo clippy -p sp1-gpu-sys --no-deps --all-targets --all-features -- -D warnings -A incomplete-features`, with the Metal backend and with `SP1_GPU_BACKEND=none`; `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean, clean, clean. No `allow` attributes were added. |
| G-REG (Linux, no GPU toolchain) | `cargo +1.97.1 check -p sp1-gpu-sys --target x86_64-unknown-linux-gnu` | pass. Every H1a file is under `#[cfg(metal_backend)] pub mod metal`, so non-macOS builds are unchanged. CUDA/HIP/SYCL with their toolchains are C1's. |
| G-REV | — | pending (reviewers). |

What the tests cover (`sys/tests/metal_alloc.rs` unless named):
- size classes;
- device pointers are `gpuAddress`, resolve with offset, capacity and remaining length, map both ways; cached blocks do not resolve; interior-pointer, double-free and zero-size cases;
- a GPU kernel writes an interior device pointer through the resolved buffer and offset, and the host reads the result through the resolved CPU pointer;
- stream-ordered reuse: same stream, cross stream (`order_after`), synchronous `cuda_malloc` (`synchronize`), `cuda_free` (`synchronize_all`), up to twice the size, `forget_stream`, with fresh and reuse counts;
- the budget refuses early without creating a buffer, and `cuda_mem_get_info` reports against it;
- pressure reuse of a larger cached block, with nothing evicted and nothing fresh;
- eviction of the largest block only until the request fits, and release past the cache cap, each after `synchronize_all`;
- drain and retry after an injected nil, then out-of-memory after two nils, for device and host memory;
- the `maxBufferLength` cap;
- pinned host memory;
- registered heap memory that a kernel writes, including neighbours on a shared page, overlap refusal and unregister;
- refused registrations, which succeed without a buffer;
- phase peaks;
- the device scope counting an outside buffer;
- 8 threads × 400 random allocations and frees on 3 streams, with every block written and checked;
- `metal_alloc_live_blocks.rs`: `cuda_free_live_blocks` frees only live async blocks, and later frees do nothing;
- `metal_budget_env.rs`: env limit, reserve, zero cache cap and scope; defaults; malformed values ignored; a limit above the device's capped; `parse_bytes`.

### Numbers (measured, M5 Max; one CPU write per 16 KiB page; 5 standalone runs)

| | Value |
|---|---|
| Fresh 256 MiB: first CPU touch | 11.5–15.0 ms (about 45–59 ms/GiB, consistent with E17's 58 ms/GiB) |
| Reused 256 MiB block: same touch | 318–383 µs (about 36× cheaper) |
| Reused block: allocation call | 11.8–15.1 µs |
| Fresh 256 MiB: allocation call, first allocation of the process | 15.0–21.6 ms. This includes creating the Metal device and the budget query, which these runs cannot separate. In the full test run, where the device already existed, it was 52 µs. |
| Fresh 4 KiB buffer: allocation call | 78–91 µs. Small fresh buffers are not cheap, which is one more reason to cache them. |
| `maxBufferLength` | 22,613,000,192 B (21.06 GiB) |

## Hand-offs and merge notes

- **H1b (streams).**
  - Call `alloc::set_stream_order(&IMPL)` once when the stream layer starts. `order_after` records an event on the signaler and makes the waiter wait for it. `synchronize`/`synchronize_all` must flush open command buffers.
  - Call `alloc::forget_stream(key)` from `cuda_stream_destroy`, after synchronizing.
  - A `StreamKey` is the handle's pointer value; null is the default stream.
  - `synchronize_all` is never called with the allocator lock held, but it must not itself allocate or free through this allocator.
- **H1e (residency).** Call `alloc::set_buffer_observer(Some(&IMPL))`. `created` is called for every new device, pinned and registered buffer before it is handed out. `released` is called just before a buffer is dropped, after `synchronize_all`. Cached blocks stay members. For the debug checks, `addr::resolve_device`/`resolve_device_range` give the region of any pointer.
- **H1c (launch, copies).** Use `addr::resolve_device`/`resolve_host` for copies and argument checks. Device buffers are shared, so `Resolved::cpu()` allows a host `memcpy` once the stream has drained. Registered memory that Metal refused (`unbacked_registrations`) does not resolve and must go through the pageable path.
- **H1d (status, device).** This needs a small merge fix:
  - `alloc.rs` has its own `SUCCESS`/`OUT_OF_MEMORY` consts with the same values as H1d's `status.rs`.
  - `alloc.rs` has its own `device()`. H1d's `info::device()` also starts the prewarm thread.
  - At the merge, switch both to H1d's (`super::status::{SUCCESS, OUT_OF_MEMORY}`, `super::info::device`). These are one-line `use` changes in `alloc.rs` and `budget.rs`.
  - No runtime symbol is defined twice: the 16 above were checked against the H1b and H1d worktrees.
- **T4.** Add the `RISC0_METAL_MAX_WORKING_SET_BYTES` alias in `budget.rs` `env_settings()`.
- **V1′.** Calibrate `DEFAULT_HOST_RESERVE`. Take the tier table from `budget::budget()`. Point `host_alloc`'s pinned allocator at `alloc::alloc_host`/`cuda_malloc_host`.
- **Shared file touched.** `sys/src/metal/mod.rs`: three `pub mod` lines (`addr`, `alloc`, `budget`), additive. No `Cargo.toml` or `build.rs` change.

## Not covered / known limits

- `sys/tests/free_live_blocks.rs` (CUDA's version) needs H1b's `cuda_stream_create`. `metal_alloc_live_blocks.rs` is its Metal equivalent through the same C functions. T3 can mark the original green once H1b merges.
- The lib unit tests of sys (`cargo test -p sp1-gpu-sys --lib`) still do not link on Metal (H0 note), so every H1a test is an integration test.
- One `MTLBuffer` per block. There is no sub-allocation of small blocks, so a 256-byte block takes at least a 4 KiB size class. With cudart's small-block cache in front, this was judged acceptable. Measure it in O-items if small fresh allocations show up in a profile (78–91 µs each).
- `cuda_mem_pool_set_release_threshold` is a no-op, as on SYCL. `trim_default_mem_pool` therefore does nothing on Metal. The builder already calls `cuda_release_cached_memory` for non-CUDA backends.
- `cuda_free_live_blocks` frees the live blocks as CUDA's does. SYCL and HIP return 0 instead. On Metal nothing resets the device, so the function only matters for a wrap helper that wants the memory back.
- In `device` scope, the budget check reads `currentAllocatedSize` on each allocation. The cost of that call was not measured separately; it sits inside the 12–15 µs reuse call above.

## PARITY.md rows to add (PARITY.md does not exist yet)

| Feature | CUDA | Metal (H1a) | Parity item |
|---|---|---|---|
| Device allocator | `cudaMallocAsync` stream-ordered pool, release threshold 8 GiB (>24 GiB cards) or 0 | Caching allocator over shared `MTLBuffer`s (SYCL policy), cache cap half the budget (`SP1_METAL_POOL_CACHE_BYTES`) | none (allocator is backend-internal); cap tuning in W6 |
| Mem-pool release threshold (`SP1_GPU_MEM_RELEASE_THRESHOLD`, `trim_default_mem_pool`) | Honoured by the driver pool | No-op (as SYCL); trimming is `cuda_release_cached_memory` | PAR8 (CUDA memory defaults) |
| `cuda_mem_get_info` | Driver free/total VRAM | Working-set budget less in-use bytes less a 2 GiB host reserve (assumed) | V1′ (calibration) |
| Pinned host memory (`cuda_malloc_host_huge`, `SP1_GPU_PINNED_HUGE_PAGES`) | THP-backed registered memory | Shared `MTLBuffer` contents; no huge-page variant | none (platform) |
| `cuda_host_register` | Page-locks the range | No-copy buffer over the rounded-out pages; succeeds unbacked if Metal refuses | none |
| `cuda_free_live_blocks` | Frees live async blocks before a device reset | Same | none |
| Budget simulation | — | `SP1_METAL_MAX_WORKING_SET_BYTES`, `SP1_METAL_BUDGET_SCOPE`, `SP1_METAL_HOST_RESERVE_BYTES` | T4 (gpu-run alias) |

## Files

- `sys/src/metal/alloc.rs`, `addr.rs`, `budget.rs` (new).
- `sys/src/metal/mod.rs`: three `pub mod` lines.
- `sys/tests/metal_alloc.rs`, `metal_alloc_live_blocks.rs`, `metal_budget_env.rs` (new).
- `sp1-gpu/docs/metal-port/notes/H1a.md` (this note).
- Scratch (outside git): `/Users/user/zkminer/scratch/sp1/W1/H1a/{cb.sh,gval.sh,det.sh,perf.sh,*.log}`.
- Target dir: `/Users/user/zkminer/deps/sp1-wt-H1a/target`. Delete it at merge.
