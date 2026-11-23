# H1e: residency layer (queue-level residency set, heap fallback, debug pointer check)

Date 2026-11-22; fix round 1 on 2026-11-23 (see "Fix round 1" at the end). Branch `sp1metal/H1e` (worktree `/Users/user/zkminer/deps/sp1-wt-H1e`), from `zkminer/metal` @ `54aa93796` (H0, H1a, H1d, H2, H3, F1, F3 merged; H1b not merged yet). Machine M5 Max (32 GPU cores), 36 GB, macOS 27.2.1 (26B131), rustc 1.97.1, rustfmt 1.97.1. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs and scripts are in `/Users/user/zkminer/scratch/sp1/W1/H1e/`.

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
  2. `BufferObserver` gains two default methods. `release_buffers` calls `released` for every buffer of a batch, then `release_done` **while it still holds the buffers**, then drops them, then calls `release_dropped`. H1e commits the set in `release_done`, so the committed set never lists an allocation whose last reference is gone (SEC1's residency-set lifetime case). In heap mode it drops heaps that became empty in `release_dropped`. Real releases (eviction, drain, `release_cached`) are rare, so this costs one commit per batch.
  3. In heap mode, `new_shared_buffer` routes to `residency::new_heap_buffer(device, len, max_new_heap)`. The failure injection still comes first, so drain-and-retry is unchanged.
  4. Heap mode under the device budget scope (the default scope) charges heaps, not blocks (fix round 1). A fresh buffer gets a `Charge { own, device, max_new_heap }`. `own` is the block's size class on the allocator's own bytes. `device` is what `currentAllocatedSize` will grow by: the whole new heap when one is needed (`residency::heap_growth`), and 0 when an existing shared heap has room. A new shared heap is cut to the budget that remains (`max_new_heap`). Set mode and the allocator scope keep `own = device = len`, which is exactly the old check.
  5. Heap mode under the device scope evicts whole heaps (`evict_whole_heaps_for`, fix round 1). Evicting a cached block lowers `currentAllocatedSize` only when its heap then holds nothing else. So the device's excess is covered by heaps whose blocks are all cached (`residency::heap_footprint`: `usedSize` ≤ the allocated sizes of their cached blocks), largest first. When those heaps cannot cover the excess, nothing is evicted and the allocation is refused with the cache kept. The old behaviour threw the whole cache away and then refused anyway. Any excess left on the allocator's own bytes is then evicted largest first, as in set mode.
- **Membership.** `created` → `join`; `released` → `leave`. Cached blocks stay members (H1a), so membership changes only on fresh allocations and real releases. `CHANGED` is an atomic flag. `commit_if_changed()` / `before_commit(&CommandBufferRef)` commits only when the flag is set. When it is not set, the call takes no lock: one atomic load and one relaxed increment of `SKIPPED_COMMITS` (an `AtomicU64` since fix round 1; it used to take the global mutex).
- **Heap mode details.**
  - Blocks of at least 16 MiB (the allocator's pressure-reuse floor), or larger than half a shared heap, get a **dedicated heap** of their own size. Smaller blocks share heaps of `SP1_METAL_HEAP_BYTES` (default 256 MiB).
  - Dedicated heaps exist because the first version (shared 1 GiB heaps only) failed H1a's `the_device_scope_evicts_and_refuses_against_current_allocated_size` in heap mode. Evicting a block from a shared heap does not lower `currentAllocatedSize`, so the device budget scope over-evicted and would falsely refuse. With dedicated heaps, evicting a large block releases its heap. The small blocks' shared heaps are handled by allocator changes 4 and 5 above.
  - Heap buffers are `StorageModeShared | HazardTrackingModeUntracked`, and the heaps are untracked. Set-mode buffers are tracked shared buffers. So in heap mode Metal does **not** order a blit encoder's write before a later compute encoder's read of the same buffer, even when both bind it. This is a synchronisation difference as well as a residency difference (hand-off to H1c below). It was not measured or reproduced.
  - `use_resident(&ComputeCommandEncoderRef) -> Declared` calls `useHeaps` on every heap and `useResource` (read|write) on every loose buffer. It returns the heap generation it declared. Loose buffers are the caller's pages that `cuda_host_register` wraps with no copy; these cannot come from a heap. The generation is bumped on **every** join (sub-allocations in an existing shared heap included), on every leave of a loose or validated buffer, and on every heap creation or drop. `Declared::is_current()` is false as soon as anything joined after the call. In set mode `use_resident` does nothing and its `Declared` is always current.
- **Shader-validation workaround (finding, see below).** With `MTL_SHADER_VALIDATION=1`, heap mode also declares every heap buffer with `useResource`. Without that, G-VAL in heap mode reads zeros. **So heap-mode G-VAL tests a different encoder declaration (`useHeap` + `useResource`) from release runs (`useHeap` alone).** Validation cannot check the production heap-mode declaration. That path is covered only by the non-validated probes (0 wrong with `use_resident`, 1,048,575 wrong without).
- **Debug check.**
  - `check_pointer(addr, len, declared: Option<Declared>)` returns `Err(PointerFault)`, one of `Unresolved`, `OutOfRange { len, remaining }`, `NotResident { region_gpu }` or (heap mode) `Undeclared { region_gpu }`. A null pointer passes. `declared` is what `use_resident` returned for the encoder the kernel runs on, or `None` if it was never called. Set mode ignores it.
  - `check_pointers(kernel, declared, (arg, addr)…)` returns a `PointerError` with the kernel, argument index, address and fault. Its `Display` names all four.
  - `check_pointer_table(kernel, declared, &[u64])` checks a host-side table of pointers.
  - `is_resident(buffer)`: in set mode the buffer must be a member and `containsAllocation:` on the set itself must return true. A buffer removed behind the layer's back is therefore caught. In heap mode the buffer must come from one of the layer's heaps or be a tracked loose buffer. That only says an encoder *can* make it resident.
  - `is_declared(buffer, declared)` (fix round 1): in heap mode the buffer must also have joined at or before the declaration's generation. This is what lets the check catch a **missing or stale `use_resident`** in heap mode, the case that `is_resident` alone could not see (the heap negative control passed `is_resident` while 1,048,575 results were wrong).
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
  - costs: the commit is measured both without and with a live attached queue that has run a kernel (fix round 1), plus a 1-add commit and the unchanged check while another thread allocates.
- `tests/metal_residency_heap.rs` (heap mode, `SP1_METAL_HEAP_BYTES=8MiB`, 8 tests):
  - negative control first, on fresh dedicated heaps with no `use_resident`: **1,048,575/1,048,576 wrong**. Then both probes give **0 wrong** with `use_resident`;
  - shared-heap packing, dedicated heaps, and release of empty heaps;
  - registered memory as a loose resident buffer reached by a kernel; after `leave` the debug check reports `NotResident`;
  - a stray `device.new_buffer` is not resident and its pointer is `Unresolved`;
  - `use_resident` cost with 100 heaps;
  - (fix round 1) in the negative control, the debug check reports every buffer as `Undeclared` with no declaration, and `check_pointers` names argument 0;
  - (fix round 1) a block sub-allocated in an already declared shared heap after `use_resident` makes the declaration stale (`is_current` false, `Undeclared`) until the encoder declares again. What the GPU does with the stale declaration is recorded, not asserted: 0/1,048,576 wrong (debug and release), because the heap itself was declared;
  - (fix round 1) device budget, review R1 at 8 MiB heaps: 1 MiB blocks against base + 60 MiB until refused. **60 granted, peak `currentAllocatedSize` exactly base + 60 MiB**, refusal `OverBudget`. The last heap is cut to 4 MiB, and its room is granted;
  - (fix round 1) device budget, review R2: 40 × 1 MiB in 5 heaps, every other block freed, then 25 MiB requested. It is refused with **0 bytes evicted and the 20 MiB cache kept**. After the live blocks of two heaps are freed, the same request is granted by evicting **exactly one 8 MiB heap**. The other cached blocks stay.

## Gates

Round 0 results are in `run-final-*`, `run-heap-*`, `run-gval*-*`, `det.log` and `perf.log`. The fix round 1 re-runs below are in `run-r1*-*.log` and `r1/`, under `/Users/user/zkminer/scratch/sp1/W1/H1e/`.

| Gate | Command / run | Result (fix round 1) |
|---|---|---|
| Item test | `suite.sh r1final` (all 12 Metal sys test binaries, debug) | All pass: alloc 20, live_blocks 1, backend 3, budget_env 6, build 8, compat 5, fields 22, h1d 20 (2 ignored, as before), kernel_table 11, policy_arms 2, residency 10, residency_heap 8. The `sys` line in the logs is the script trying to run the crate directory (a regex artefact), not a test binary. |
| Allocator in heap mode | `SP1_METAL_RESIDENCY=heap suite.sh r1heap metal_alloc metal_alloc_live_blocks metal_budget_env metal_h1d metal_policy_arms metal_backend` | All pass, after one assertion in H1a's `the_device_scope_evicts_and_refuses_against_current_allocated_size` was made mode-aware (see Hand-offs). `metal_alloc` also passes in set mode after that change (`run-r1set-alloc-*`). |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`: alloc, live_blocks, residency, residency_heap; also alloc and live_blocks with `SP1_METAL_RESIDENCY=heap` | All pass. "Metal API Validation Enabled" and "Metal GPU Validation Enabled" were printed in all 6 binaries, with no validation messages (`run-r1gval*-*.log`). Heap-mode G-VAL tests `useHeap` + `useResource`, not the release declaration (see the shader-validation bullet). |
| G-DET (repeatability) | Release binaries of both H1e suites, 20 standalone runs each (`r1/det.log`) | 20/20 and 20/20. |
| G-PERF | `r1/perf.sh` (release: 5 standalone `costs` runs, then 3 full-suite runs); the reviewer's `review_perf.rs` re-run unchanged in both modes (`r1/review-perf/`) | Tables below. |
| G-MEM | — | The largest test holds about 500 MiB (100 × 5 MiB heaps); the reviewer's experiment peaks at 896 MiB. All stayed within gpu-run's light 2 GiB budget, with no memguard event. |
| G-IR | — | Not applicable: no production MSL. The test kernels have no loops, no private arrays and no helpers. |
| G-BX | — | Not applicable: no field kernel. The probe outputs are exact (0 wrong). |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| clippy (G-REG, Mac) | `SP1_GPU_BACKEND={metal,none} cargo clippy -p sp1-gpu-sys --no-deps --all-targets --all-features -- -D warnings -A incomplete-features` | Pass, pass (`r1/clippy-*.log`). No `allow` attributes were added. |
| G-REG (Linux/Windows) | C1 Docker | Not run here. Every change is inside `sys/src/metal/` (`#[cfg(metal_backend)] pub mod metal`) or in test files gated by `#![cfg(all(target_os = "macos", metal_backend))]`. No `Cargo.toml` or `build.rs` change. |

### Numbers (measured, M5 Max, release; not asserted)

Set mode, `metal_residency` `join_and_commit_costs`, 5 standalone processes with only that test (`r1/perf.log`):

| | value |
|---|---|
| Fresh 64 KiB block, allocator call, including `addAllocation:` (2,000 blocks) | 2.33–4.63 µs per allocation |
| `addAllocation:` share of that | 0.06–0.11 µs per add |
| **Set commit of 2,000 adds, live attached queue that has run a kernel (the production case)** | **3,488–4,651 µs** (15 commits) |
| Set commit of 2,000 adds, no queue carrying the set has run work in the process | 66–106 µs (10 commits) |
| Set commit of 1 add, live attached queue | 39–41 µs |
| `release_cached` of 2,000 blocks: 2,000 removals + one commit + drops | 2.4–4.3 ms |
| `commit_if_changed` with nothing changed, timed per call (includes two `Instant::now()`) | 32 ns mean (worst 125–167 ns) idle; 45–46 ns mean (worst 2.3–11.7 µs) while another thread allocates, frees, checks pointers and reads stats |

In the 3 full-suite runs (other tests attached queues earlier and dropped them), the 2,000-add commit was 3,634–4,650 µs **even before this test attached its own queue**, and 3,114–3,696 µs with it. The 1-add commit was 20–41 µs. So the low 66–106 µs figure holds only in a process where no queue that carried the set has run work. **The round-0 note's "122–148 µs, matches E2's 93–141 µs" was measured under that condition. It is not the production cost.** E2's figure was most likely taken under the same condition; I did not re-check E2's probe. Flush and batching design (H1b/H1c) should budget about 3.5–4.7 ms per commit of 2,000 adds, and about 20–40 µs per commit of one add, on the submit path.

The reviewer's `review_perf.rs`, re-run unchanged (only the new `check_pointer` argument was added), once per mode (`r1/review-perf/run-{set,heap}.log`):

| Review case | set | heap, before the fix (review) | heap, after the fix |
|---|---|---|---|
| R1: 1 MiB blocks against base + 600 MiB, device scope | 600 granted, overshoot 0 | 513 granted, peak 768 MiB, overshoot 168 MiB | **600 granted, peak 600.0 MiB, overshoot 0** (3 heaps: 256 + 256 + 88 MiB) |
| R2: 400 × 1 MiB, every other freed, then 250 MiB | OK, 56 MiB evicted | 200 MiB evicted, then `OverBudget` | **`OverBudget` in 0.01 ms, 0 evicted, 200 MiB cache kept** |
| R3: encode per tiny dispatch, 41 heaps | 0.115–0.137 µs in every variant | — | 0.107–0.120 µs with no call or one call per encoder; 0.289–0.321 µs with a call per dispatch (encode + run 1.07–1.09 against 1.25–1.29 µs) |
| R5: unchanged commit check, idle / contended (mean, worst) | 1.9 ns / 55 ns, worst 11.2 µs | 5.5 ns / 180 ns, worst 22.5 µs (set: 171 ns, worst 48.5 µs) | 1.7 ns / 55 ns, worst 292 ns |

R2 in heap mode is still a refusal, where set mode grants. That is correct for the device scope: the two shared heaps really hold 512 MiB, and no eviction can return any of it while each heap keeps live blocks. The fix stops the cache from being thrown away for nothing. R4 (allocator scope, no limit) still peaks at 896 MiB in heap mode against 765 MiB in set mode. That is shared-heap slack, which only the device scope charges. Under R4 churn, 621 heaps were created and 620 released (the one left is a block the test still holds), with no growth, as the review found.

`use_resident` with 100 heaps (one `useHeaps`): 0.40–0.46 µs per call (5 runs).

## Findings (verified on M5 Max, macOS 27.2.1)

1. **Shader validation breaks heap + `useHeap`.** With `MTL_SHADER_VALIDATION=1`, a kernel that reaches untracked-heap buffers only through `gpuAddress` reads zeros, even though the encoder used the heap. This was reproduced with the critic's own binary (`scratch/sp1/P0/critic/probes/h ptr`): "heap(untracked)+useHeap" gave 1,048,575/1,048,576 wrong with `MTL_SHADER_VALIDATION=1` (with or without `MTL_DEBUG_LAYER`), and 0 wrong without validation. Residency sets are not affected. Workaround: under validation, heap mode also `useResource`s every heap buffer, and G-VAL then passes. This is a property of the validation layer, not of the GPU path. It matters for G-VAL of any heap-mode run, for example on M1–M4 under `auto`.
2. **Once committed, members stayed resident for other queues.** A queue that never had the set, and a queue after `detach_queue`, both gave 0 wrong for buffers already committed in the set. A probe against buffers that are not in the set always failed (1,048,575 wrong). So membership is the only reliable negative control, and the tests use it. Detaching is recorded, not asserted. Apple's contract is still to attach the set to every queue that runs kernels (H1b's queue hook): this behaviour is observed, not documented.
3. **Memory return.** `currentAllocatedSize` dropped back by the full 64 MiB right after `release_cached`, which ends with a commit in `release_done`. I did not test whether the memory would also come back without that commit, so the early commit is kept as a precaution, not as a measured necessity.
4. **Commit cost depends on a live attached queue (fix round 1).** See Numbers. A commit costs about 40 times more once a queue that carries the set has run work, and it stays high even after that queue is dropped. Whether the buffers are device, pinned or registered memory makes no difference (review experiment `rv_commit2.rs`).
5. **A sub-allocation in an already declared shared heap** read correctly in one probe, with no re-declaration (0/1,048,576 wrong). This is recorded, not relied on: the heap had been declared, and Apple does not document whether `useHeap` covers resources created in the heap after the call. The layer treats it as uncovered (generation bump on every join).

## Verified vs assumed

- **Verified (this machine):** everything in Tests and Findings. Set mode and heap mode both pass the probes, and both fail their negative controls. The H1a suite passes in both modes and under validation.
- **Assumed:**
  - that residency sets behave the same on M1–M4 and on macOS 26. That is P1-M14's job; until it reports, `auto` keeps those chips on the heap fallback;
  - thread safety of concurrent `addAllocation:` calls: the layer never sends them concurrently, since everything runs under one mutex;
  - nothing about `useHeaps` covering buffers created in a heap after the encoder's last `use_resident` call. The round-0 note contradicted itself here, and the generation did not change on sub-allocations. Since fix round 1, every join bumps the generation, so `Declared::is_current()` is false after any new buffer and the debug check reports such a buffer as `Undeclared`. The skip rule is therefore conservative whichever way Metal behaves.
- **Not covered:**
  - pointer tables written by the GPU are not checked, because the host cannot read device memory at launch time without a sync. `check_pointer_table` covers tables the host builds before an H2D copy;
  - the shared-heap slack in heap mode (blocks under 16 MiB) is now charged by the device scope when a heap is created. The allocator scope still sees only the blocks (R4: 896 against 765 MiB). `mem_info`'s free figure in the device scope still counts cached small blocks as free, although in heap mode evicting them may return nothing;
  - concurrency in the heap charge: if another thread fills the room between the budget check and the heap allocation, the new heap is cut to the block's own size, so the overshoot is at most one block, not one heap. This is reasoned, not tested;
  - the heap-mode hazard-tracking difference (untracked heap buffers between encoders) is reasoned from the resource options, not reproduced.

## Hand-offs and merge notes

- **H1b / H1c (wiring; H1c owns the launch path). MUST be tracked at the H1b merge and in H1c.** Nothing on this branch attaches a production queue or checks a launch. If the wiring is missed, kernels that reach buffers through struct pointers silently read zeros (E2). The H1b merge and H1c's review must each tick these items:
  1. Register both hooks once, when the stream layer starts: `stream::add_queue_hook(residency::attach_queue)` and `stream::add_commit_hook(residency::before_commit)`.
  2. Heap mode: call `let d = residency::use_resident(enc)` **once per compute encoder**, and again before a dispatch **only when `!d.is_current()`** (PLAN 3.3: `useHeap` once per encoder). Calling it before every dispatch costs about 0.18 µs each (R3: 0.29–0.32 against 0.11–0.12 µs encode per dispatch, about +17% encode + run). Blit encoders bind their buffers explicitly and need no declaration.
  3. Heap mode: heap buffers are hazard-untracked, so the stream layer must order encoders itself, for example a blit fill or copy followed by a compute read in the same command buffer. Use an `MTLFence` (`updateFence` / `waitForFence`) between encoders, or one encoder type per command buffer. Set mode keeps Metal's tracking for bound buffers. This was not measured; H1c should add a blit→compute test in heap mode.
  4. When `residency::debug_enabled()`, call `residency::check_pointers(kernel_name, Some(d), ptrs)` with every `Ptr` argument and every pointer word of `Bytes { ptrs: true }` arguments (`kernels.rs` `ArgKind`), and fail the launch with the error's text. Pass the encoder's current `Declared` (set mode ignores it).
  5. Flush and batching: the commit in `before_commit` costs 3.5–4.7 ms per 2,000 adds and 20–40 µs for one add once queues are live (Numbers). It runs only when membership changed, so that cost falls on the first flush after fresh allocations.
- **H1a (shared file `alloc.rs`, and its test `metal_alloc.rs`).** Changes: the default observer; the `release_done` / `release_dropped` default methods, with `release_buffers` now committing before it drops; heap routing in `new_shared_buffer` (with `max_new_heap`); `Charge` / `fresh_charge` / `fits_charge` in place of `fits` (identical outside heap mode with the device scope); and `evict_for` taking a `Charge`, with the heap-mode branch `evict_whole_heaps_for`. In `metal_alloc.rs`, one assertion of `the_device_scope_evicts_and_refuses_against_current_allocated_size` is now mode-aware: the cache is 0 after the refusal in set mode (unchanged) and 48 MiB in heap mode (kept, because evicting cannot help). Everything else in the H1a tests is unchanged and passes in both modes.
- **P1-M14 / BASELINES-SP1.md.** When a chip passes the probe pack, add its name prefix to `residency::VERIFIED_CHIPS`.
- **T3/T4.** The heap mode is selectable on M5 (`SP1_METAL_RESIDENCY=heap`), so a CI or test run can exercise the fallback on this Mac.
- **Shared file touched.** `sys/src/metal/mod.rs`: one `pub mod residency;` line with a comment, additive. No `Cargo.toml`, `build.rs`, kernel table or PARITY.md change.

## PARITY.md rows to add

| Feature | CUDA | Metal (H1e) | Parity item |
|---|---|---|---|
| Residency of device memory | Implicit (unified virtual address space) | Queue-level `MTLResidencySet` holding every allocator buffer (`SP1_METAL_RESIDENCY=set`), default on M5 | none (platform) |
| Residency on chips without probe results (M1–M4, macOS 26) | — | `auto` picks the untracked-heap fallback until P1-M14 records the chip | P1-M14 |
| Heap mode under `MTL_SHADER_VALIDATION=1` | — | Every heap buffer also gets `useResource` (validation-layer workaround; debug only) | none |
| `SP1_METAL_DEBUG` pointer check | Device-side faults / compute-sanitizer | Host check of every packed pointer: resolves, in range, resident, and in heap mode covered by the encoder's `use_resident` declaration | none |
| Device budget in heap mode | — | New heaps charged in full and cut to the remaining budget; eviction by whole heaps; a fragmented request is refused with the cache kept (set mode would grant it) | none |

## Files

- `sys/src/metal/residency.rs` (new)
- `sys/src/metal/alloc.rs` (3 additive changes, see above), `sys/src/metal/mod.rs` (1 line)
- `sys/tests/metal_residency.rs`, `sys/tests/metal_residency_heap.rs`, `sys/tests/metal_h1e/{common.rs,h1e_residency.metal}` (new)
- `sp1-gpu/docs/metal-port/notes/H1e.md` (this note)
- Scratch (outside git): `/Users/user/zkminer/scratch/sp1/W1/H1e/{cb.sh,suite.sh,perf.sh,*.log}`
- Target dir: `/Users/user/zkminer/deps/sp1-wt-H1e/target`. Delete it at merge.

## Fix round 1 (review responses)

| Review item | Severity | Resolution |
|---|---|---|
| G-PERF commit cost measured with no live attached queue; "matches E2" | major | Re-measured both ways, with conditions (Numbers). Production figure 3.5–4.7 ms per 2,000 adds; the claim is corrected here and in the `residency.rs` module doc. |
| Heap mode breaks the device budget (R1 overshoot 168 MiB; R2 evicts everything, then refuses) | major | A new heap is charged in full, and new shared heaps are cut to the remaining budget (`Charge`, `heap_growth`). Eviction is by whole heaps, and refuses without evicting when that cannot help (`evict_whole_heaps_for`, `heap_footprint`). Tested (R1/R2 at 8 MiB heaps) and re-checked with the reviewer's own experiment (R1 overshoot 0; R2 cache kept). |
| `commit_if_changed` takes the global lock on the unchanged path (three reports) | minor | `SKIPPED_COMMITS` is an `AtomicU64`; the fast path takes no lock (R5: contended 180 → 55 ns mean, worst 22.5 µs → 292 ns in heap mode). Doc corrected. |
| `heap_generation` contract against the note on sub-allocations | minor | Every join bumps the generation; `Declared::is_current()`; contradiction removed; test added (stale declaration after a sub-allocation in a declared shared heap). |
| Set-mode release ordering (commit after drop) | minor | `release_done` now runs before the drops and `release_dropped` after them. |
| Production wiring deferred | minor | Kept deferred (H1b not merged; H1c owns launch). The hand-off is now a numbered MUST checklist for the H1b merge and H1c. |
| Heap-mode debug check cannot see a missing `use_resident` | minor | `use_resident` returns `Declared`; `check_pointer(s)` take it; new `PointerFault::Undeclared`; `is_declared`. The negative control now asserts `Undeclared`. |
| Heap-mode G-VAL covers a different declaration | minor | Stated plainly in the shader-validation bullet and the G-VAL row. |
| `use_resident` per dispatch costs 0.18 µs | minor | The hand-off requires once per encoder plus re-declaration only when `!is_current()`. R3 re-measured. |
| Heap mode is hazard-untracked | minor | Documented in the module doc, here, and as hand-off item 3 (fences between encoders). Not reproduced. |
| Heap churn | minor (info) | No change needed. R4 re-run: 621 created, 620 released, no growth. |
