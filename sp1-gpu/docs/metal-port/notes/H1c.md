# H1c: launch plus batching, copies, fills and the device synchronize

Date 2026-11-23. Branch `sp1metal/H1c` (worktree `/Users/user/zkminer/deps/sp1-wt-H1c`), from `zkminer/metal` @ `b336d57a8` (H1b merged, so every H1c dependency is in: H1a, H1b, H1d, H1e, H2, F3). Machine M5 Max, 36 GB, macOS 27.2. Paths are relative to `sp1-gpu/crates/` unless they are absolute. Logs are in `/Users/user/zkminer/scratch/sp1/W1/H1c/`.

## What H1c delivers

PLAN §6 W1 row H1c, §3.1 "Launch", "Copies / memset", "Device info" (device synchronize) and "Profiling", §3.3, §3.5, and the hand-offs E-W1-6, E-W1-7 and E-W1-8.

| Requirement | Where | Status |
|---|---|---|
| `cuda_launch_kernel` | `sys/src/metal/launch.rs` | done. `launchable_kernel` (H2) gives the `KernelDesc` and panics with the kernel name for an unported getter (inside an `extern "C"` fn, so the process aborts with that message; tested in a child process). The pipeline comes from H1d's cache **by name** (E-W1-8) once per kernel id and is then kept in a per-id `OnceLock` slot, so a launch takes no cache mutex. |
| Params packer (PLAN 3.3) | `launch::{layout, pack}` | done. C layout in declaration order (natural alignment, size rounded to the largest alignment), at most 4,096 bytes, `setBytes` at `[[buffer(0)]]`; a device pointer is packed as its 8-byte `gpuAddress`. Checked against an MSL struct with every `ArgKind` (u8, u16, u32, u64, ptr, ext, bool, `bytes:12:4`, trailing u8) read back on the GPU. |
| Serial encoder | `Stream::encode_compute` (H1b) | every launch goes through the stream's serial compute encoder and every copy or fill through `encode_blit`, as H1b requires; no encoder or command buffer of H1c's own. |
| Barrier policy "always, free" | `launch::barrier` | `memoryBarrierWithScope:MTLBarrierScopeBuffers` before every dispatch after the first in an encoder (hand-written `objc` message: metal-rs 0.29 has no binding). Not separately measured; encode cost per launch including it is below. |
| Flush rules | `launch_pipeline` | commit after `SP1_METAL_DISPATCHES_PER_CB` dispatches (default 2,048, range 1..=65,536, invalid values panic). Never per launch (E-W1-6). The other flushes are H1b's (record, query, sync, host callback) and the copies that wait. |
| Per-launch checks | `launch::check_launch` | block ≤ PSO `maxTotalThreadsPerThreadgroup`; `simd32` → block a multiple of the PSO `threadExecutionWidth`; PSO static + dynamic (rounded up to 16) ≤ min(32 KiB, device limit); grid × block per dimension ≤ 2^32 (`thread_position_in_grid` is `uint`); zero block dimension is an error. Each error names the kernel; nothing is encoded. An empty grid encodes nothing and succeeds (SYCL's rule). |
| Fault word | `launch::{FaultPage, check_faults}` | every dispatch binds a word of its own at `[[buffer(30)]]` (F3): one page of `cap` zeroed words per command buffer, word n for its n-th launch. Pages are read after their command buffer completes: at every stream synchronize and successful query (two lines added to H1b's `stream.rs`), event synchronize and successful event query (fix round 1, H1b's `event.rs`), device synchronize, every copy into or out of pageable memory (one that finds its stream idle settles the stream's last command buffers first, fix round 1), and whenever a command buffer takes a new page. A non-zero word becomes the sticky device error: `kernel <name> (launch <n> of its command buffer on stream <id>) raised fault word 0x4 (index clamped)`. With `SP1_METAL_DEBUG=1` each launch commits and waits and the failing launch returns the error. |
| Debug pointer check (H1e) | `launch_pipeline` → `residency::check_pointers` | with `SP1_METAL_DEBUG=1` every packed pointer (and every 8-byte word of a `bytes:…:ptrs` argument) is checked against the address map, residency, and in heap mode the encoder's declaration. Length is 0 (E-W1-7: lengths are not in the arguments). **Release mode resolves no pointer** (deviation from PLAN 3.3's "every DevPtr resolves in the interval map"; recorded in fix round 1): the pointers are not even collected, and an unmapped non-null pointer is dispatched as CUDA would. The lookup is a lock and a search per pointer on every launch; the debug mode is the check. |
| Heap mode `use_resident` | `launch_pipeline` | once per compute encoder (the stream resets the launch state on every new compute encoder) and again only when `Declared::is_current()` is false (E-W1-6). |
| PSO / threadgroup length binding | `EncoderState` | set only when they change within an encoder (the validation layer flags redundant sets; risc0 Z2). |
| Blits for memset and copies | `sys/src/metal/copy.rs` | see "Copies" below. |
| `cuda_device_synchronize` | `copy::device_synchronize` | H1b's `synchronize_all`, then `check_faults`. |
| `SP1_METAL_PROFILE` counters | `launch::profile` | host waits (count, total ns, by kind: stream sync, device sync, copy, debug, event sync, allocator drain; **one count per blocking wait, at the outermost wait only, and none for a wait that did not block**: fix round 1), readbacks into pageable memory (count, bytes, small ≤ 64 KiB), host callbacks (one line added to H1b's `cuda_launch_host_function`), launches, full-buffer flushes, staged uploads, CPU copies, blits, fills, faults. Always counted (relaxed atomics); with `SP1_METAL_PROFILE=1` every counter is also added per stage (`profile::set_stage`; fix round 1: before, uploads, blits, fills and launches were totals only), and the table goes to stderr from `sp1_profile_flush` (H1d's hook) and at exit (`atexit`), both registered by the first counted event or `set_stage` call. |
| ABI | 11 functions | `cuda_launch_kernel`, `cuda_mem_set`, `cuda_mem_set_async`, `cuda_mem_copy_{host_to_device,device_to_host,device_to_device}`, `cuda_mem_copy_{device_to_device,host_to_device,device_to_host,host_to_host}_async`, `cuda_device_synchronize`. H2's coverage now reports **327 required, 327 defined, 0 missing** (was 24 missing at the W1 gate). |

### Copies

A device pointer is a GPU address, never dereferenced on the host. Each end is resolved in H1a's address map:
- device end: a device region, else a mapped host region (pinned or registered memory used as a device pointer, as CUDA's unified addressing allows); anything else is an error naming the address;
- host end: a mapped region (pinned, registered, or a device buffer's `contents()`), else pageable memory.

| Copy | Metal |
|---|---|
| both ends mapped (D2D, H2D/D2H with pinned host, H2H pinned↔pinned) | blit in stream order, asynchronous |
| H2D from pageable, stream idle | CPU `memcpy` into the shared destination at once |
| H2D from pageable, stream busy, ≤ 4 MiB | `newBufferWithBytes` staging buffer (copied at the call, so the source may be reused at once, as CUDA allows) and a blit; no wait; the command buffer retains the staging buffer, and is committed once 64 MiB are staged into it (`STAGING_FLUSH_BYTES`, fix round 1) |
| H2D from pageable, stream busy, > 4 MiB | synchronize the stream (counted host wait), then CPU `memcpy` |
| D2H into pageable | synchronize the stream unless idle (counted), else settle its last command buffers (not counted), then check the fault words, then CPU `memcpy` (CUDA returns once the data has landed) |
| H2H with a pageable end | stream idle, then CPU `memcpy` (SYCL waits too) |
| `cuda_mem_set(_async)` | blit `fillBuffer` at any offset and length (unaligned fills pass under the validation layer) |
| synchronous variants | the async one on the default stream, then a synchronize of it (SYCL's default-queue model) |

A range that runs past its region's addressable capacity is an error naming the pointer. Capacity is the allocator's size class (H1a), so a copy may use the rounding, as the allocation itself may.

### Ported from

- CUDA/HIP `sys/lib/runtime/stream.cu`:
  - `:1592-1607` `cuda_launch_kernel` (the profiling wrapper is replaced by the counters);
  - `:1210-1213` `cuda_device_synchronize`;
  - `:1377-1402` memset sync/async (the HIP word/byte memset kernels are not needed: `fillBuffer` takes any range);
  - `:1404-1413` D2D;
  - `:1429-1452` and `:1539-1569`: the pageable-memory contract (H2D returns once the source is read, D2H once the data landed), which HIP and SYCL implement by waiting. Metal stages small H2D uploads instead, which needs no wait;
  - `:1571-1574` H2H.
- SYCL `sys/lib/sycl/runtime.cpp`: `:816-858` sync copies on the default queue; `:968-1048` async copies and the pageable waits; `:1050-1060` the empty-grid rule of `cuda_launch_kernel`.
- risc0 Metal HAL `zkp/src/hal/metal/runtime.rs:1914-2085` (`dispatch`, `blit_fill`): the PSO/threadgroup-length binding cache, the 32-bit grid-dimension check, the 2,048-dispatch default, `setBytes` ≤ 4,096.
- H2's `KernelDesc`/`ArgKind`, H1d's `Pipeline`, H1e's `use_resident`/`check_pointers`, F3's fault codes and buffer index 30.

## Shared-file changes (for the merge)

H1c owns `sys/src/metal/{launch,copy}.rs`. Minimal additive changes outside them:
- `sys/src/metal/mod.rs`: `pub mod copy; pub mod launch;`.
- `sys/src/metal/stream.rs` (H1b's):
  - `Open` gains `launch: launch::CommandBufferState`, and `ComputePass` gains `pub launch: &mut launch::CommandBufferState`: the launcher's per-command-buffer state (fault page, bindings of the open compute encoder). `encode_compute` calls `new_compute_encoder()` on it when it opens a compute encoder.
  - `set_device_error` becomes `pub(crate)` (a fault word is a device error).
  - `Stream::synchronize` counts a host wait and calls `launch::check_faults()` before returning; `Stream::query` calls `check_faults()` before reporting success.
  - `cuda_launch_host_function` counts the callback for `SP1_METAL_PROFILE`.
  - Fix round 1: `Stream::wait_value` and the host-callback wait in `Stream::synchronize` and `wait_for_orphans` call `profile::mark_waited()` when they are about to block (so the open host wait counts); `AllocOrder::{synchronize, synchronize_all}` open an `Alloc` host wait; `encode_blit` delegates to a new `pub(crate) encode_blit_with`, which also hands the closure the command buffer's `launch::CommandBufferState` (staged bytes).
- `sys/src/metal/event.rs` (H1b's), fix round 1: `Event::synchronize` opens an `EventSync` host wait and calls `launch::check_faults()` after the wait; `Event::query` calls `check_faults()` before reporting success.
- No change to `build.rs`, the kernel table, `Cargo.toml` or `PARITY.md`. No new crate.

Every change is under `sys/src/metal/` (compiled only with `cfg(metal_backend)`) or in a test file gated `#![cfg(all(target_os = "macos", metal_backend))]`, so CUDA/HIP/SYCL/Windows builds are unchanged.

## Tests (`sys/tests/metal_launch.rs`, helpers in `metal_launch_common/`)

26 tests (23 in round 0, 3 parents added in fix round 1) plus 7 child tests and 1 measurement. Probe kernels are compiled from source at run time (no getter is ported yet) and launched through `launch::launch_pipeline`, the same path `cuda_launch_kernel` takes after the table lookup. Memory comes from `cuda_malloc`/`cuda_malloc_host`, so kernels reach it through `gpuAddress` and the residency layer as in production.

- W1 gate bullets: `fifty_dispatches_then_read_without_flush` (C ABI stream, 50 launches, `cuda_mem_copy_device_to_host_async` into pageable memory, no flush call) and `oversize_launches_are_rejected_and_nothing_runs` (block above the PSO limit, threadgroup memory over 32 KiB, non-multiple block of a `simd32` kernel; each names `h1c_add`, nothing encoded, the buffer is untouched, then a legal launch runs).
- Packing: `layout_is_c_layout`, `packed_params_match_the_msl_struct`, `pack_rejects_bad_arguments` (over 4 KiB, null entry, null array, pointer-word collection).
- Checks: `launch_check_rules`, `dispatch_cap_setting`, `static_plus_dynamic_threadgroup_memory_limit`, `dynamic_threadgroup_memory` (64/256/1,024-thread groups reversing through `[[threadgroup(0)]]`, with a smaller launch in between).
- Batching and order: `dispatch_cap_commits_and_keeps_order` (2 × cap + 7 launches), `concurrent_launches_on_one_stream` (8 threads × 700 launches, exact count), `device_synchronize_waits_for_every_stream`, `blits_and_kernels_are_ordered` (fill → kernel → D2D → kernel in one command buffer, 10 rounds of 4 MiB, 0 wrong), `pointers_held_in_device_memory` (two buffers reached only through addresses in a device table, no `useResource`), `kernels_without_parameters_and_empty_grids`.
- Copies: `copies_in_every_direction` (idle and busy H2D from pageable memory, the source overwritten right after the call, odd offsets and lengths, D2D, D2H to pinned and pageable, H2H both ways, a 6 MiB upload on a busy stream), `fills_and_synchronous_copies` (fills at offsets 0/3/1,001/8 with lengths 4,096/13/1/4,000, neighbours untouched), `copy_errors_name_the_pointer`.
- Profile: `profile_counts_host_callbacks_and_waits`, plus the counter checks in the copy test.
- Child processes (the parent reruns this binary with `H1C_CHILD=1`; each child clears `SP1_METAL_DEBUG` unless it sets it):
  - `fault_word_fails_the_request`: 30 clean launches then a sync (no error); a fault in launch 6 of 12 fails the stream sync with `h1c_fault`, `launch 6`, `index clamped`; then at a device synchronize from another stream, then at a pageable readback; afterwards no fault page is left pending.
  - `debug_mode_checks_pointers_and_faults` (`SP1_METAL_DEBUG=1`): unresolved pointer and a pointer into freed memory refused, naming kernel and argument; a valid launch's result is visible with no sync; a fault is returned by the launch itself.
  - `dispatch_cap_from_the_environment` (`SP1_METAL_DISPATCHES_PER_CB=4`): full command buffers complete with no flush or sync; 10 launches give 3 command buffers and exactly 2 cap flushes.
  - `unported_getter_aborts_with_its_name`: `cuda_launch_kernel(add_koala_bear_kernel())` aborts; the output names the kernel and "not ported".

Mutations (positive controls; source restored and compared with `cmp`, `mut/`):

| Mutation | Result |
|---|---|
| M1: no commit at the cap (the full page still forces a flush at the next launch) | killed by `dispatch_cap_from_the_environment` (after strengthening it: before, M1 survived, because the page-full path flushes one launch later) |
| M2: every launch binds word 0 (no per-launch word) | killed by `fault_word_fails_the_request` |
| M3: no `check_faults` in `Stream::synchronize` | killed by `fault_word_fails_the_request` |
| M4: no `use_resident` (heap mode) | 9 tests fail under `SP1_METAL_RESIDENCY=heap` (kernels read zeros through unresolved heap residency) |

## Fix round 1 (review r1)

| Review finding | Fix | Test (mutation that it kills, `fix1/mutations.log`) |
|---|---|---|
| major: host waits counted 2–4 times per real wait, idle syncs counted, nested time summed | `HostWait` keeps a thread-local depth; only the outermost one records, and only when something inside called `mark_waited()` (the timeline or host-callback gate not yet signaled when the wait starts, or dropped-stream work pending). The time is that one interval. `on_default_and_wait` is one wait for the whole synchronous call. | `host_wait_counts_are_exact` (child, `SP1_METAL_PROFILE=1`): busy pageable readback = 1 (copy), idle readback = 0, sync readback with busy default stream = 1, sync memset = 1, 100 idle stream syncs = 0 (0 ns), busy stream sync = 1, device sync with 4 busy of 10 streams = 1 (device), all idle = 0, event sync busy = 1, done = 0; `host_wait_nanos ≤` wall time of each call; per-stage rows. Kills R2 (count nested waits) and R3 (count non-blocking waits). |
| minor: event sync and allocator drains not counted; no fault check at event sync | new kinds `EventSync`, `Alloc` (`event_sync_waits`, `alloc_waits`); `check_faults` in event synchronize and query | event rows of the test above; `child_fault_word` now fails at an event synchronize (kills R6, no `check_faults` there) |
| minor: idle-path pageable readback could return a faulted kernel's data | `quiesce` settles the stream's last value (waits for `status` of the command buffers already signaled) before `check_faults` | `child_fault_word`: 100 trials of fault → flush → spin until the timeline is signaled → pageable readback; all 100 fail with `h1c_fault`. Kills R1 (no settle). |
| minor (×2): one retry on a full page, launches failed under contention with a small cap | the launcher loops until the launch is encoded (a stream error ends it through `flush`/`encode_compute`) | `launches_under_contention_with_a_tiny_cap` (child, cap 1, 8 threads × 400 launches, exact count 3,200). Kills R4 (no retry). |
| minor: release mode resolves no pointer | kept (cost), recorded as a deviation in the code doc, the table above and the PARITY rows | — |
| minor: lazy report registration, staged uploads/blits/fills not per stage | every counter is per stage; `record` always reads `SP1_METAL_PROFILE` first (registers the hook and `atexit`); `set_stage` too | `host_wait_counts_are_exact` checks per-stage launches, fills, waits and that the child's exit report has the `"readback"` stage |
| minor: staging buffers unbounded in one uncommitted command buffer | commit when the command buffer's staged bytes reach 64 MiB | `staged_uploads_commit_at_the_byte_cap` (child): 16 × 4 MiB on a busy stream, not committed before the 16th, completes without flush or sync after it, last upload wins. Kills R5 (no flush). The 4 MiB threshold is kept: the reviewer's 58 µs CPU `memcpy` was on an idle stream; on a busy stream the alternative is a host wait (≥ 106 µs plus the queued GPU work). Not re-measured as a pair. |
| minor: per-launch host overhead | `Params` is `MaybeUninit` and only its packed bytes are zeroed; pointers are collected only with `SP1_METAL_DEBUG`. The page's `names` mutex is kept (uncontended: taken inside the stream lock). | encode cost below |
| minor: `cuda_launch_kernel` lookup path only tested by the abort | not changed: no kernel is ported. Hand-off to K1: its first kernel test goes through `cuda_launch_kernel` (getter → `launchable_kernel` → `pipeline_for` → per-id slot). | — |

Mutations R1–R6 were applied one at a time to the committed source and restored with `git checkout HEAD`; each failed its test (`fix1/mutations.log`).

Fix-round gates (logs in `/Users/user/zkminer/scratch/sp1/W1/H1c/fix1/`):

| Gate | Result |
|---|---|
| `metal_launch` under `gpu-run --light` | 26/26 (8 ignored: 7 children, 1 measurement) |
| G-DET: the binary 20× in a row, then `SP1_METAL_RESIDENCY=heap` and `=set` (`det.log`) | 20/20, heap 26/26, set 26/26 |
| G-VAL with and without `SP1_METAL_DEBUG=1`, `--test-threads=1` (`gval.log`, `gval-nodebug.log`) | 26/26 both, validation enabled, no validation messages |
| All sys binaries (`sys-tests.log`) | as before (`metal_stream` 38/38, `metal_stream_fault` 1/1, …), plus the pre-existing `metal_kernel_table` 8/11 and `free_live_blocks` (light budget). `metal_residency_heap::the_device_budget_evicts_whole_heaps_only` failed once; it is flaky when the binary runs its tests in parallel, **also on the pre-fix code**: pre-fix 7/16 parallel runs pass; fixed code 10/12 parallel, 12/12 with `--test-threads=1`. It reads the device-wide `currentAllocatedSize` while other tests of the binary allocate. Hand-off to H1e (run it serially or isolate it). |
| Clippy `-D warnings`, backends `metal` and `none` | pass, pass; no allow attributes |
| fmt (`cargo +1.97.1 fmt -p sp1-gpu-sys -- --check`) | clean |
| G-REG Linux check | pass |
| Not re-run | server link, cudart per-test runs (no change to linked symbols or copy semantics they exercise beyond the above) |

Encode cost after the fix (`measure.log`, release, plain `gpu-run`, load average about 2.7, 5 runs): median 0.402 (first run), then 0.257, 0.267, 0.241, 0.233 µs per launch; with GPU and sync 0.86–0.89 µs. Before the fix: 0.303–0.317 µs at load average about 4, so the comparison is not controlled. Readback after one launch 128–161 µs and idle stream synchronize 0.08 µs, unchanged.

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| Unit/GPU tests | `gpu-run --light cargo test -p sp1-gpu-sys --test metal_launch` | 23/23 (5 ignored by design) |
| G-DET | the binary 50× in a row and 20× more during development (`gpu-run --light`), then on the final code 20× plus once in heap mode and once under G-VAL (`final-det.log`) | 50/50, 20/20, 22/22 pass |
| Heap mode (H1e hand-off: blit → compute ordering) | `SP1_METAL_RESIDENCY=heap` and `=set` for `metal_launch`, `metal_stream`, `metal_stream_fault` | 23/23, 38/38, 1/1 in both modes (`heap-det.log`) |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1 … --test-threads=1`, and the same without `SP1_METAL_DEBUG` | 23/23 both, banners printed, no validation messages (`gval-2.log`, `gval-nodebug-2.log`). Children inherit the validation variables. Round 1 failed 4 tests: they assumed release-mode waits and a 16 KiB static threadgroup size (see the finding below); the tests were fixed, not the runtime. |
| All sys binaries | `gpu-run --light cargo test -p sp1-gpu-sys --lib --tests --no-fail-fast` (`sys-tests-1.log`) | all pass except `metal_kernel_table` 8/11 (pre-existing, not H1c: G0 made one tracegen getter test-only, the table says 175 live, the tree has 174; H2/G0 own the regeneration, as H1b's note reported) and `free_live_blocks` under `--light` (it allocates 2 GiB, the light budget); under plain `gpu-run` it passes 1/1 (`free-live-blocks.log`). It links now, which it did not before H1c. |
| ABI coverage | from `metal_kernel_table abi_coverage` | 327 required, 327 defined, 0 missing |
| cudart on Metal | each of the 18 `sp1-gpu-cudart` lib tests in its own process (`cudart-per-test.txt`) | 6 pass (buffer copy into backend, pinned buffer, both task pools, upload cache, staged upload), 12 abort on unported kernels (transpose, dot, reduce), each naming the kernel: K1's |
| Server link (E-W0-9) | `cargo build -p sp1-gpu-server` (debug, `env.sh` + `metal-env.sh`) | **links**, 0 `built for newer macOS` warnings (`server-link.log`). Not run (no kernel is ported). |
| Clippy (final code: `clippy-metal-final.log`) | `--no-deps --all-targets --all-features -D warnings -A incomplete-features` with `SP1_GPU_BACKEND=metal` and `none` | pass, pass; no allow attributes |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| G-REG Linux | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu`, backend unset | pass (`greg-linux.log`) |
| G-IR | n/a: H1c adds no MSL to the metallib (the probe kernels are test-only, compiled at run time) | — |
| G-MEM | tests use at most about 30 MiB of device memory; no prover run is possible yet | not a stage item |
| C1 (Docker Linux/Windows builds) | not run: no Docker on this Mac (the W1 gate's open C1 bullet) | open |

## Numbers (measured)

`cargo test --release … measure_launch_and_copy_costs -- --ignored --nocapture --test-threads=1` under plain `gpu-run`, two runs, load average about 4 (the machine was not quiet; `measure.log`):

| What | Run 1 | Run 2 |
|---|---|---|
| Host cost to encode one launch (10,000 launches of `h1c_add` n=64, median of 7) | 0.317 µs | 0.303 µs |
| Same, including GPU execution and the final sync, per launch | 0.875 µs | 0.871 µs |
| Staged H2D from pageable memory, host cost: 64 B / 4 KiB / 64 KiB / 1 MiB | 6.00 / 5.29 / 13.42 / 60.25 µs | 5.50 / 5.29 / 13.75 / 59.71 µs |
| Readback (D2H into pageable memory) right after one launch: 64 B / 4 KiB / 64 KiB / 1 MiB | 147.3 / 151.8 / 129.4 / 143.6 µs | 146.4 / 153.1 / 128.8 / 143.6 µs |
| `cuda_stream_synchronize` of an idle stream | 0.08 µs | 0.08 µs |

The readback is the commit-and-wait round trip E11 and E-W1-6 measured (106–166 µs); one readback costs about 450 launches of encoding. Small staged uploads cost about 5–6 µs of host time, nearly all in `newBufferWithBytes`; a pooled staging ring would cut it (W6 candidate, not done here).

## Findings and hand-offs

- **Shader validation doubles a kernel's static threadgroup memory here.** `h1c_static_tg` declares 16 KiB (`threadgroup uint s[4096]`); its PSO reports 16,384 B normally and **32,768 B under `MTL_SHADER_VALIDATION=1`** (M5 Max, macOS 27.2). E-W1-8 recorded +64 B for other kernels. The launch check uses the PSO's value, so a kernel with more than 16 KiB of static memory plus any dynamic memory passes normally and is refused under G-VAL. Hand-off to T1 and every kernel item: check G-VAL threadgroup sizes, and to the PLAN errata.
- **Synchronous `cuda_malloc`/`cuda_free` commit every stream's open work** (H1a/H1b `drain_all_gpu`), so a sync allocation in one thread cuts another stream's batch short. Seen as a flaky cap-flush count in a parallel test (fixed in the test). Not a correctness issue; a perf hand-off to the O items (prefer `cuda_malloc_async` on the server path).
- **H1b's lock rule.** The launch and copy paths hold no lock of their own across an enqueue; the fault-page lock is taken inside `encode_compute` (stream lock → page lock) and never around stream calls, and no host callback takes it.
- **Not done here:** `SP1_GPU_KERNEL_PROFILE` per-dispatch GPU timestamps (Apple GPUs sample counters only at encoder boundaries; needs a design), so `sp1_profile_flush` writes the `SP1_METAL_PROFILE` table instead (PARITY row below). Staging-buffer pooling (W6). The per-stage counters need stage code to call `profile::set_stage` (W2 items).
- **Assumed, not verified:** M1–M4 behaviour (P1-M14 is still pending); that `fillBuffer`/`copyFromBuffer` at unaligned offsets is legal on every Apple GPU (validated only on M5).

## PARITY.md rows to add (H1c table)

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
