# H1e: residency layer (queue-level residency set, heap fallback, debug pointer check)

Date 2026-11-22. Branch `sp1metal/H1e` (worktree `/Users/user/zkminer/deps/sp1-wt-H1e`), from `zkminer/metal` @ `54aa93796` (H0, H1a, H1d, H2, H3, F1, F3 merged; H1b not merged yet). Machine M5 Max (32 GPU cores), 36 GB, macOS 27.2.1 (26B131), rustc 1.97.1, rustfmt 1.97.1. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs and scripts are in `/Users/user/zkminer/scratch/sp1/W1/H1e/`.

PLAN row: residency layer (E2, X3): hand-written `objc` bindings for `MTLResidencySet` (create, add/remove allocation, commit, attach to queue); allocator integration (join on allocate, leave on real release, commit at flush only when changed); heap + `useHeap` fallback behind a switch; debug check that every pointer stored in a struct resolves to a resident buffer. Test: the critic's struct-pointer probe passes with no `useResource`, and the debug check catches a deliberately non-resident buffer. Errata E-W0-14: chips other than M5 are unknown, so the heap fallback must work and be tested.

## What was built

`sys/src/metal/residency.rs` (new). There is no CUDA, HIP or SYCL source to port: CUDA has one virtual address space with no residency step. The design follows PLAN 3.0/3.3, the critic's probes (`scratch/sp1/P0/critic/probes/{p.metal,h.m,rs.m}`) and E2/X3.

- **Modes** (`SP1_METAL_RESIDENCY=auto|set|heap`, read once; an unknown value panics and names the accepted ones):
  - `set`: one process-wide `MTLResidencySet` (initial capacity 4,096), created lazily on the first buffer or queue.
  - `heap`: the allocator's shared buffers (device and pinned) come from untracked `MTLHeap`s (`StorageModeShared`, `HazardTrackingModeUntracked`, `MTLHeapTypeAutomatic`).
  - `auto` (the default): `set` only when the device name starts with an entry of `VERIFIED_CHIPS` (today only `"Apple M5"`) and the device answers `newResidencySetWithDescriptor:error:`. Every other chip gets `heap` until P1-M14 fills in `BASELINES-SP1.md` §1 (E-W0-14). `set` on a device without residency sets is an error.
- **Bindings (X3).** These are `objc::Message::send_message` calls, as in H1a/H1d, so `msg_send!` and its `unexpected_cfgs` are not needed. Covered: `MTLResidencySetDescriptor new` / `setInitialCapacity:`, `newResidencySetWithDescriptor:error:` (checked for nil, with the `NSError` text on failure), `addAllocation:`, `removeAllocation:`, `commit`, `containsAllocation:`, `allocationCount`, and the queue's `addResidencySet:` / `removeResidencySet:`. `newHeapWithDescriptor:` and `-[MTLBuffer heap]` are also sent by hand, because metal-rs wraps nil in a non-null type.
- **Allocator integration** (`alloc.rs`, owned by H1a; additive changes):
  1. `OBSERVER` now defaults to `Some(&residency::RESIDENCY)`, so every buffer joins without any install step. `set_buffer_observer(None)` still removes it.
  2. `BufferObserver` gains `fn release_done(&self) {}`, a default method. `release_buffers` calls it once after a batch of real releases. H1e commits the set there, and in heap mode it also drops heaps that became empty. Real releases (eviction, drain, `release_cached`) are rare, so this costs one commit per batch.
  3. In heap mode, `new_shared_buffer` routes to `residency::new_heap_buffer`. The failure injection still comes first, so drain-and-retry is unchanged.
- **Membership.** `created` → `join`; `released` → `leave`. Cached blocks stay members (H1a), so membership changes only on fresh allocations and real releases. `CHANGED` is an atomic flag. `commit_if_changed()` / `before_commit(&CommandBufferRef)` commits only when the flag is set: about 5 ns when unchanged (release).
- **Heap mode details.**
  - Blocks of at least 16 MiB (the allocator's pressure-reuse floor), or larger than half a shared heap, get a **dedicated heap** of their own size. Smaller blocks share heaps of `SP1_METAL_HEAP_BYTES` (default 256 MiB).
  - Dedicated heaps exist because the first version (shared 1 GiB heaps only) failed H1a's `the_device_scope_evicts_and_refuses_against_current_allocated_size` in heap mode. Evicting a block from a shared heap does not lower `currentAllocatedSize`, so the device budget scope over-evicted and would falsely refuse. With dedicated heaps, evicting a large block releases its heap, and the whole H1a suite passes in heap mode.
  - `use_resident(&ComputeCommandEncoderRef)` calls `useHeaps` on every heap and `useResource` (read|write) on every loose buffer. Loose buffers are the caller's pages that `cuda_host_register` wraps with no copy; these cannot come from a heap. `heap_generation()` changes whenever that set changes. `use_resident` does nothing in set mode.
- **Shader-validation workaround (finding, see below).** With `MTL_SHADER_VALIDATION=1`, heap mode also declares every heap buffer with `useResource`. Without that, G-VAL in heap mode reads zeros.
- **Debug check.**
  - `check_pointer(addr, len)` returns `Err(PointerFault)`, one of `Unresolved`, `OutOfRange { len, remaining }` or `NotResident { region_gpu }`. A null pointer passes.
  - `check_pointers(kernel, (arg, addr)…)` returns a `PointerError` with the kernel, argument index, address and fault. Its `Display` names all four.
  - `check_pointer_table(kernel, &[u64])` checks a host-side table of pointers.
  - `is_resident(buffer)`: in set mode the buffer must be a member and `containsAllocation:` on the set itself must return true. A buffer removed behind the layer's back is therefore caught. In heap mode the buffer must come from one of the layer's heaps or be a tracked loose buffer.
  - `debug_enabled()` reads `SP1_METAL_DEBUG=1`. Counters: `pointer_checks`, `pointer_failures`.
- **Queue hooks.** `attach_queue(&CommandQueueRef)` and `before_commit(&CommandBufferRef)` have exactly the `QueueHook`/`CommitHook` signatures of H1b's `stream::add_queue_hook` / `add_commit_hook` (on `sp1metal/H1b`, not merged yet). `detach_queue` exists for tests.
- **Stats.** `ResidencyStats` has: members and bytes, added, removed, commits and skipped commits, add/commit ns, queues, heaps and heap bytes, heaps created and released, loose buffers, and pointer checks and failures. `set_allocation_count()` returns the set's own `allocationCount`.
- **Test hooks.** `remove_behind_the_layers_back` / `restore_behind_the_layers_back` (`#[doc(hidden)]`) take a buffer out of the set and commit, without the layer knowing.

## Tests (all under `gpu-run --light`, memguard running)

- `tests/metal_h1e/h1e_residency.metal`: `h1e_struct` and `h1e_table`, the critic's `k_struct`/`k_table`. These are test kernels compiled by `MetalBuild` with the production flags and minimum macOS (as in F1). The production metallib gets no test kernels.
- `tests/metal_h1e/common.rs`: the test library, plus the struct probe and pointer-table probe over allocator memory. Buffers are reached only through `gpuAddress`es in a `setBytes` struct or a device-memory table. The encoder gets no `useResource`; only the layer's own mechanism makes them resident.
- `tests/metal_residency.rs` (set mode, 10 tests):
  - mode selection table;
  - the struct and pointer-table probes give **0/1,048,576 wrong** with no `useResource`, interior pointers included;
  - negative control: fresh allocator buffers taken out of the set give **1,048,575/1,048,576 wrong** with status Completed, and are right again once restored;
  - the debug check catches a deliberately non-resident buffer (argument 1 of `h1e_struct`, its interior pointers, and the same pointer in a table). The kernel is then 1,048,575/1,048,576 wrong with no error;
  - unresolved, out-of-range, host and freed pointers are reported; null passes;
  - commits happen only on membership change: a cached reuse adds nothing, and a real release removes the members and commits once in `release_done`;
  - `currentAllocatedSize` returns to its value before the allocation right after `release_cached`;
  - pinned and registered host memory are resident and a kernel reaches them through a struct;
  - membership stays exact (members equal `allocationCount`) over 8 threads × 200 allocations and frees;
  - costs.
- `tests/metal_residency_heap.rs` (heap mode, `SP1_METAL_HEAP_BYTES=8MiB`, 5 tests):
  - negative control first, on fresh dedicated heaps with no `use_resident`: **1,048,575/1,048,576 wrong**. Then both probes give **0 wrong** with `use_resident`;
  - shared-heap packing, dedicated heaps, and release of empty heaps;
  - registered memory as a loose resident buffer reached by a kernel; after `leave` the debug check reports `NotResident`;
  - a stray `device.new_buffer` is not resident and its pointer is `Unresolved`;
  - `use_resident` cost with 100 heaps.

## Gates

| Gate | Command / run | Result |
|---|---|---|
| Item test | `suite.sh final` (all 12 Metal sys test binaries, debug) | All pass: alloc 20, live_blocks 1, backend 3, budget_env 6, build 8, compat 5, fields 22, h1d 20 (2 ignored, as before), kernel_table 11, policy_arms 2, residency 10, residency_heap 5 (`run-final-*.log`). |
| Allocator in heap mode | `SP1_METAL_RESIDENCY=heap suite.sh heap metal_alloc metal_alloc_live_blocks metal_budget_env metal_h1d` | All pass, after the dedicated-heap fix (`run-heap-*.log`). |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`: alloc, live_blocks, residency, residency_heap; also alloc and live_blocks with `SP1_METAL_RESIDENCY=heap` | All pass. "Metal API Validation Enabled" and "Metal GPU Validation Enabled" were printed, with no validation messages (`run-gval-*.log`, `run-gvalheap-*.log`). |
| G-DET (repeatability) | Release binaries of both H1e suites, 20 standalone runs each (`det.log`) | 20/20 and 20/20. |
| G-PERF | `perf.sh` (release, 5 standalone runs) | Table below (`perf.log`). |
| G-MEM | — | The largest test holds about 500 MiB (100 × 5 MiB heaps); the probes hold under 120 MiB. All stayed within gpu-run's light 2 GiB budget, with no memguard event. |
| G-IR | — | Not applicable: no production MSL. The test kernels have no loops, no private arrays and no helpers. |
| G-BX | — | Not applicable: no field kernel. The probe outputs are exact (0 wrong). |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| clippy (G-REG, Mac) | `SP1_GPU_BACKEND={metal,none} cargo clippy -p sp1-gpu-sys --no-deps --all-targets --all-features -- -D warnings -A incomplete-features` | Pass, pass (`clippy-*.log`). No `allow` attributes were added. Without `--no-deps`, clippy stops in `slop-whir` (`needless_range_loop`, unrelated and present before this item). |
| G-REG (Linux/Windows) | C1 Docker | Not run here. Every change is inside `sys/src/metal/` (`#[cfg(metal_backend)] pub mod metal`) or in test files gated by `#![cfg(all(target_os = "macos", metal_backend))]`. No `Cargo.toml` or `build.rs` change. |

### Numbers (measured, M5 Max, release, 5 standalone runs; not asserted)

| | value |
|---|---|
| Fresh 64 KiB block, allocator call, including `addAllocation:` (2,000 blocks) | 3.32–3.45 µs per allocation |
| `addAllocation:` share of that | 0.08–0.10 µs per add |
| Set commit after 2,000 adds | 122–148 µs (matches E2's 93–141 µs) |
| `commit_if_changed` with nothing changed | 5 ns |
| `release_cached` of 2,000 blocks: 2,000 removals + one commit + drops | 4.4–5.5 ms |
| `use_resident` with 100 heaps (one `useHeaps`) | 0.41–0.44 µs per call |

The debug test binary measured the 2,000-add commit at 4.5 ms (two runs). Use the release numbers above.

## Findings (verified on M5 Max, macOS 27.2.1)

1. **Shader validation breaks heap + `useHeap`.** With `MTL_SHADER_VALIDATION=1`, a kernel that reaches untracked-heap buffers only through `gpuAddress` reads zeros, even though the encoder used the heap. This was reproduced with the critic's own binary (`scratch/sp1/P0/critic/probes/h ptr`): "heap(untracked)+useHeap" gave 1,048,575/1,048,576 wrong with `MTL_SHADER_VALIDATION=1` (with or without `MTL_DEBUG_LAYER`), and 0 wrong without validation. Residency sets are not affected. Workaround: under validation, heap mode also `useResource`s every heap buffer, and G-VAL then passes. This is a property of the validation layer, not of the GPU path. It matters for G-VAL of any heap-mode run, for example on M1–M4 under `auto`.
2. **Once committed, members stayed resident for other queues.** A queue that never had the set, and a queue after `detach_queue`, both gave 0 wrong for buffers already committed in the set. A probe against buffers that are not in the set always failed (1,048,575 wrong). So membership is the only reliable negative control, and the tests use it. Detaching is recorded, not asserted. Apple's contract is still to attach the set to every queue that runs kernels (H1b's queue hook): this behaviour is observed, not documented.
3. **Memory return.** `currentAllocatedSize` dropped back by the full 64 MiB right after `release_cached`, which ends with a commit in `release_done`. I did not test whether the memory would also come back without that commit, so the early commit is kept as a precaution, not as a measured necessity.

## Verified vs assumed

- **Verified (this machine):** everything in Tests and Findings. Set mode and heap mode both pass the probes, and both fail their negative controls. The H1a suite passes in both modes and under validation.
- **Assumed:**
  - that residency sets behave the same on M1–M4 and on macOS 26. That is P1-M14's job; until it reports, `auto` keeps those chips on the heap fallback;
  - thread safety of concurrent `addAllocation:` calls: the layer never sends them concurrently, since everything runs under one mutex;
  - that `useHeaps` covers buffers created in a heap after the encoder's last `use_resident` call. It does not, so callers must call `use_resident` before each dispatch, or whenever `heap_generation()` changed (see H1c).
- **Not covered:**
  - pointer tables written by the GPU are not checked, because the host cannot read device memory at launch time without a sync. `check_pointer_table` covers tables the host builds before an H2D copy;
  - the shared-heap slack in heap mode (blocks under 16 MiB) is counted by `currentAllocatedSize` but not by the allocator's own bytes. It is bounded by the number of shared heaps × 256 MiB.

## Hand-offs and merge notes

- **H1b / H1c (wiring; H1c owns the launch path).** Once `stream.rs` is merged, register both hooks once when the stream layer starts: `stream::add_queue_hook(residency::attach_queue)` and `stream::add_commit_hook(residency::before_commit)`. In heap mode, call `residency::use_resident(enc)` on the compute encoder before each dispatch, or skip the call while `residency::heap_generation()` is unchanged for that encoder. Blit encoders bind their buffers explicitly and need nothing. When `residency::debug_enabled()`, call `residency::check_pointers(kernel_name, ptrs)` with every `Ptr` argument and every pointer word of `Bytes { ptrs: true }` arguments (`kernels.rs` `ArgKind`), and fail the launch with the error's text.
- **H1a (shared file `alloc.rs`).** Three additive changes: the default observer, the `release_done` default method and its call, and heap routing in `new_shared_buffer`. The H1a tests still pass unchanged in both modes.
- **P1-M14 / BASELINES-SP1.md.** When a chip passes the probe pack, add its name prefix to `residency::VERIFIED_CHIPS`.
- **T3/T4.** The heap mode is selectable on M5 (`SP1_METAL_RESIDENCY=heap`), so a CI or test run can exercise the fallback on this Mac.
- **Shared file touched.** `sys/src/metal/mod.rs`: one `pub mod residency;` line with a comment, additive. No `Cargo.toml`, `build.rs`, kernel table or PARITY.md change.

## PARITY.md rows to add

| Feature | CUDA | Metal (H1e) | Parity item |
|---|---|---|---|
| Residency of device memory | Implicit (unified virtual address space) | Queue-level `MTLResidencySet` holding every allocator buffer (`SP1_METAL_RESIDENCY=set`), default on M5 | none (platform) |
| Residency on chips without probe results (M1–M4, macOS 26) | — | `auto` picks the untracked-heap fallback until P1-M14 records the chip | P1-M14 |
| Heap mode under `MTL_SHADER_VALIDATION=1` | — | Every heap buffer also gets `useResource` (validation-layer workaround; debug only) | none |
| `SP1_METAL_DEBUG` pointer check | Device-side faults / compute-sanitizer | Host check of every packed pointer: resolves, in range, resident | none |

## Files

- `sys/src/metal/residency.rs` (new)
- `sys/src/metal/alloc.rs` (3 additive changes, see above), `sys/src/metal/mod.rs` (1 line)
- `sys/tests/metal_residency.rs`, `sys/tests/metal_residency_heap.rs`, `sys/tests/metal_h1e/{common.rs,h1e_residency.metal}` (new)
- `sp1-gpu/docs/metal-port/notes/H1e.md` (this note)
- Scratch (outside git): `/Users/user/zkminer/scratch/sp1/W1/H1e/{cb.sh,suite.sh,perf.sh,*.log}`
- Target dir: `/Users/user/zkminer/deps/sp1-wt-H1e/target`. Delete it at merge.
