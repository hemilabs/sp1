# H1b: streams, events and host callbacks

Date 2026-11-22. Branch `sp1metal/H1b` (worktree `/Users/user/zkminer/deps/sp1-wt-H1b`), from `zkminer/metal` @ `a01ef7b0e` (H0 merged). Machine M5 Max, 36 GB, macOS 27.2. Paths are relative to `sp1-gpu/crates/` unless they are absolute. Round-0 logs are in `/Users/user/zkminer/scratch/sp1/W1/H1b/`, fix-round-1 logs in `/Users/user/zkminer/scratch/sp1/W1/H1b/r1/`.

**Fix round 5 (2026-11-23, the integration round) merged `zkminer/metal` (`197210d3b`: H1a, H1d, H1e, H2, H3, V1′, G0 and the rest of W1) into this branch, settled on H1d's status API, and wired the stream layer into the allocator (`StreamOrder`, `forget_stream`) and the residency layer (queue and commit hooks).** See "Fix round 5" at the end; it supersedes the hand-off and shared-file lines of the earlier rounds.

**Fix round 4 (2026-11-23, answering review round 3) removed the shared-queue mode** (`SP1_METAL_STREAM_QUEUES`): every stream has its own queue, and a stream now counts the command buffers threads are creating toward its budget of 48 of the queue's 64 slots. See "Fix round 4" at the end; the shared-queue numbers below are kept as the record of the measurement the PLAN row asked for.

Fix round 1 changed the error model (now device-wide), the GPU wait mechanism (now `MTLEvent`, about 10x cheaper per command-buffer boundary), and the callback thread (it no longer takes the stream lock, which fixed a deadlock). The section "Fix round 1" at the end maps each review finding to its resolution.

## What H1b delivers

PLAN §6 W1 row H1b, §3.1 "Streams", "Events" and "Host callbacks", and §3.5.

| Requirement | Where | Status |
|---|---|---|
| Streams: `cuda_stream_create`/`destroy`/`synchronize`/`query` | `sys/src/metal/stream.rs` | done. Each stream has its own command queue (see the queue decision below), one open command buffer, at most one open encoder, a **timeline** `MTLSharedEvent` and an **order** `MTLEvent`. The k-th committed command buffer signals timeline k and then order k, as its last two commands. The CPU reads the timeline: `query` commits and compares it (and the host gate) with the last submitted values, and `synchronize` commits and waits for it. The GPU waits on the order event. The null handle is a lazily created default stream that is never destroyed (CUDA's `cudaStreamDefault`). |
| Events: `cuda_event_create(_timing)`/`destroy`/`record`/`synchronize`/`query`/`elapsed_time` | `sys/src/metal/event.rs` | done. An event is the (stream, timeline value) of its last record. Recording commits the stream's open command buffer. An event that was never recorded is complete. A wait uses the record that is current when the wait is issued. |
| **Cross-queue `cuda_stream_wait_event` from day one** | `Event::make_wait`, `Stream::wait_for_event` | done. It ends the waiter's encoder and encodes `encodeWaitForEvent(recorder's order event, value)` into the waiter's open command buffer. Recording always commits, so every value a command buffer waits for belongs to a command buffer that is already committed. No GPU wait can deadlock. A wait on a value the timeline already shows as done encodes nothing. The waiter remembers the recording stream and value (see Errors). |
| Host callbacks: `cuda_launch_host_function` | `Stream::launch_host_function` | done; see the deviation below. The call commits the open work and queues the callback to the stream's callback thread. The thread waits for the timeline, runs the callback, then signals the stream's **host gate** event. The next command buffer of the stream waits for the gate, so later GPU work starts only once the callback has returned, as on CUDA. Callbacks run in launch order, one at a time per stream. `query` and `synchronize` also cover callbacks that are still pending. |
| Elapsed time | `Event::elapsed_ms` | done. Timing events always record into their own command buffer, and elapsed time = `GPUEndTime(end) − GPUEndTime(start)`. A non-timing event is an error. A record that has not completed yet returns `NOT_READY`, as CUDA does. |
| Measure one shared queue vs one per stream; record the choice | rounds 0-3: `SP1_METAL_STREAM_QUEUES` and test `measure_queue_modes` (at `16da5010e`); fix round 4: removed, `measure_stream_patterns` keeps the per-stream half | done. **Choice: one queue per stream**; the numbers are below. The shared mode was removed in fix round 4 (it hung with more than 63 streams holding open work). |
| `sp1-gpu-cudart` futures pass unchanged | ABI replay test, plus a scratch run of cudart's own code (round 0) | verified as far as the link allows; see "cudart" below. |
| Errors | `retire`, `device_error`, `Stream::poll_dependencies`/`settle` | **Device-wide sticky error, as a CUDA context.** A command buffer that ends with `MTLCommandBufferStatusError` makes its stream's error sticky, carrying the command buffer's `localizedDescription`, and sets the process-wide device error. Every later call on every stream returns that error. Nothing on the CPU waits forever: a host wait that runs past a 20 ms slice polls every stream, live or dropped, for failures. The timeline is **not** set from the CPU, so command buffers that wait for a failed one stay blocked on the GPU and never run on inputs that were not produced. `completed_value()` only reports work the GPU finished. |

The other parts of the item:
- **Explicit order inside a stream** (`StreamConfig::order_command_buffers`, `fence_encoders`; both on by default):
  - Each new command buffer starts with `encodeWaitForEvent(order, previous value)`. The wait is skipped when the timeline already shows that value.
  - Each encoder after the first in a command buffer waits on a per-stream `MTLFence` that the previous encoder updated.
  - The timeline signal comes before the order signal in each command buffer. A command buffer that waits for order k therefore starts only after timeline k was signaled, so the timeline only grows.
  - **This is required, not insurance.** See "Probe: Metal does not order untracked work on its own" below.
  - Round 0 waited on the shared timeline. That costs about 130 µs per command-buffer boundary on the GPU (the reviewer's measurement, confirmed below). `MTLEvent` waits cost the same as no wait.
- **API for H1c, H1a and H1e**, documented in `stream.rs`:
  - `Stream::encode_compute` (serial dispatch type) and `encode_blit`;
  - `flush`, `synchronize` and `synchronize_all` (for `cuda_device_synchronize`; it also waits for the work of streams that were dropped);
  - `pending_value`/`completed_value`, for H1a's stream-ordered `cuda_free_async`. `pending_value` now also covers a host callback that is still pending: it opens the command buffer that waits for the callback's gate.
  - `device_error()`. **H1a must not reuse memory freed on a stream once `device_error()` is set**, because the GPU may never reach the free's value. Leaking it is the right response, as the process is poisoned anyway.
  - `device()`;
  - `add_queue_hook`, by which H1e attaches its residency set to every queue, live ones included. It now reaches every queue exactly once, even when streams are created concurrently: `Stream::new` holds the hook list's read lock from queue creation until the stream is registered, and `add_queue_hook` holds the write lock while it pushes and walks the live streams (and, until fix round 4, the shared queue). A hook must not create streams or add hooks.
  - `add_commit_hook`, by which H1e commits the set before each commit;
  - `stream_from_handle`/`into_handle`.

  H1b does not count dispatches or apply flush thresholds. The `dispatches` counter is passed to H1c's launcher, which owns the 2,048-per-buffer rule.
- **Lifecycle.**
  - A `Stream` dropped without `destroy` (the Rust API, as H1a/H1c/H1e may use it) commits its open work.
  - Its in-flight command buffers go to an orphan list that host waits poll, so a failure among them is not lost.
  - Its pending callbacks still run: each queued job holds the stream, and the callback thread holds only a `Weak`. After the last callback the stream and its thread are released. Round 0 leaked them through an `Arc` cycle.
  - `destroy` and `Drop` after an error end the open encoder before dropping the uncommitted command buffer. With validation on, Metal aborts the process otherwise: mutation M6 below.
- **Callback threads.**
  - One thread per stream, spawned on the first callback.
  - It exits after 1 s without callbacks and is spawned again by the next one. So the default pool of 64 tasks × 2 streams no longer keeps 128 idle threads (reviewer probe `g`: 56 → 37 → 19 → 12 threads over its rounds).
  - Each job runs inside an `autoreleasepool`, and `command_buffer_error` has its own.
  - **The thread never blocks on a stream's lock** (`Stream::wait_for_callback` uses `try_lock` for its failure polls). See the deadlock in "Fix round 1".
- `sys/src/metal/status.rs` is H1d's since fix round 5 (SYCL encoding: success = null, out of memory = 1, not ready = 2, every other error an interned, leaked C string; H1d exports the `#[no_mangle]` statics and `DEFAULT_STREAM`). H1b added only `to_result`/`from_result` to it.
- Test-only hooks (`#[doc(hidden)]`), which do nothing unless called:
  - `Stream::fail_next_command_buffer` commits the next command buffer without its timeline and order signals, and reports it as failed. That is what a real failure does (measured, see below).
  - `fail_next_command_buffer_after_signals` is the variant that still signals.
  - `clear_device_error` lets one test binary check several failures in a row.

### Ported from

- **CUDA/HIP** `sys/lib/runtime/stream.cu`:
  - `:1215-1272`: event create (`cudaEventDisableTiming`), timing create, destroy, record, synchronize, elapsed; `DEFAULT_STREAM = cudaStreamDefault`; stream create (`cudaStreamNonBlocking`), destroy, synchronize, wait_event.
  - `:1576-1590`: stream query, event query, launch_host_function.

  HIP uses the same file through the `hip*` macros (`:13-41`). The semantics kept from them:
  - non-blocking streams, so the null stream is not implicitly synchronised with the others;
  - query returns not ready while work or host functions are pending;
  - a host function blocks later work in its stream;
  - destroy does not wait;
  - the sticky, context-wide error after a device fault (CUDA runtime semantics; the CUDA source just forwards `cudaGetLastError`).
- **SYCL** `sys/lib/sycl/runtime.cpp:875-950,1038-1046`:
  - the cross-check for "unrecorded event = complete" and "wait only on a recorded event";
  - the error encoding.

  It differs from Metal in two ways:
  - SYCL's `elapsed_time` returns 0, which Metal does not copy (it measures);
  - SYCL's comment that SP1 never calls `cuda_launch_host_function` is outdated: cudart's `TaskScope::into_future` (`cuda/src/task.rs:125`) goes through `StreamCallbackFuture` (`cuda/src/stream.rs:208-232`), so Metal implements it fully.
- **Callers checked:**
  - `cuda/src/stream.rs:35-120`: `CudaStream` and the default stream;
  - `cuda/src/stream.rs:130-320`: the callback future, which polls `cuda_stream_query` every 2 s and expects the callback exactly once;
  - `cuda/src/event.rs`;
  - `cuda/src/task.rs:537-614` and `cuda/src/upload.rs:115-160,342`: main/aux records and waits. The last H2D of a shard is on aux and main waits `copy_done`; the test `aux_copy_failure_fails_main` covers that case.
- **risc0 pattern** (`zkp/src/hal/metal/runtime.rs`):
  - the open-batch/in-flight/retire structure;
  - `autoreleasepool` around object creation;
  - `command_buffer_error`;
  - the failure-injection idea (`fail_next_batch`, `:1485`).

  risc0 has one queue and no events, so the cross-queue design is new.

### Deviation from the row: no `MTLSharedEventListener`

PLAN §3.1 names an `MTLSharedEventListener` with a `notifyListener` block. H1b runs callbacks on a callback thread per stream, which blocks in `-[MTLSharedEvent waitUntilSignaledValue:timeoutMS:]` (macOS 12+) instead. The reasons:
- **Blocks need the `block` crate.** metal-rs 0.29's `SharedEventRef::notify` takes a `block::RcBlock`, and metal does not re-export `block`. Using it would make `block` a direct dependency, and the rules allow only `metal` as a new crate. The `objc` messages go through `metal::objc` (re-exported) and `Message::send_message`, so no new crate is needed.
- **Order and gating.** The thread runs callbacks in launch order and releases the host gate after each one, which gives CUDA's "the host function blocks the stream" semantics directly.
- **The cost is the same as measured for the listener.** A tiny dispatch plus callback round trip has a median of 136.6–137.0 µs (below). The critic measured 147 µs for the listener (`rb.log`).

## Probes

### Metal does not order untracked work on its own

The kernels reach memory only through `gpuAddress` in a `constant` struct, the SP1 shape (PLAN §3.3). The buffers are `HazardTrackingModeUntracked`, made resident with `useResource`. Each round is a ~1.3 ms writer of N = 65,536 u32 followed by a reader, over 30 rounds (`probe_order_without_explicit_sync`, round-0 `test-r0.log`):

| Order switch off | Per-stream queue | Shared queue |
|---|---|---|
| writer and reader in two command buffers of one queue | **209,792–212,128** stale reads | 220,736–226,256 |
| compute → blit → compute in one command buffer | **451,520–474,496** stale reads | same range |
| with the explicit order on (the default) | **0** (tests `stream_order_across_command_buffers`, `stream_order_across_encoders`) | 0 |

- Consecutive command buffers on one queue overlap on the GPU, and so do consecutive encoders in one command buffer, when Metal cannot see the dependency.
- **H1c must keep every launch and copy on the stream's encoders through `encode_compute`/`encode_blit`**, so the fence and the order waits apply. It must not open command buffers or encoders of its own.
- Positive control for the cross-stream test: without the event wait, 201,360–257,264 stale reads (`probe_cross_stream_without_wait`). With the wait: 0 (`cross_stream_event_ordering`). Mutation M3 below (wait not encoded) fails four tests.

### GPU faults: out-of-bounds writes are silent and land in other allocations

`probe_real_gpu_faults` (now `#[ignore]`d, in `tests/metal_stream_fault.rs`) runs two kernels: one writes through an unmapped address, the other writes up to 4 GiB past a bound 4 KiB buffer. Both complete with status `Completed`, and `MTL_SHADER_VALIDATION=1` prints no message for them either (`r1/gval-probe-real.log`).

**The out-of-bounds writes are not dropped: they land in whatever other allocations are live.** The reviewer's standalone experiment (`/Users/user/zkminer/scratch/sp1/W1/H1b/review-tests-r1/wildwrite/src/main.rs`) ran the same kernel with 48 sentinel-filled 256 KiB buffers live. Every one of 20 trials reported `Completed` with exactly one victim element overwritten. In round 0 this probe ran in the default parallel suite and corrupted concurrently running tests: 3 failures in 80 runs, each exactly one wrong element (`review-tests-r1/det*.log`). Round 0's claim that the suite passes in parallel was wrong for that reason.
- **For H1c's fault word and the G-VAL reasoning:** an out-of-bounds write corrupts other buffers without any report, with or without shader validation. Only explicit bounds checks in kernels (or the fault word) can catch it.

### A real failure: the GPU watchdog kills a command buffer that waits for the CPU

`probe_long_gpu_waits` (ignored, `r1/probe-long-waits.log`) checks three kinds of long wait:

| Wait | Result |
|---|---|
| Stream B waits for 9.9 s of work on stream A | `Ok` |
| One command buffer with about 10 s of work, then one that waits for it | `Ok` |
| The command buffer after a 7 s host callback (it waits on the GPU for the host gate) | **`Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)` after 5.0 s** |

- Long GPU work and GPU waits for other GPU work are fine. A GPU wait for an event that only the CPU signals is killed after about 5 s.
- **Consequence: a host callback must return within about 5 s, or the stream's next command buffer fails.** SP1's only callback is cudart's `StreamCallbackFuture` waker, which takes microseconds. Round 0 had the same limit (the same gate wait).
- What a really failed command buffer does: **it does not signal its events.** The timeline stayed at the previous value 0.5 s after the failure, and a waiter on another stream stayed blocked (`probe long host callback: the failed command buffer's value 2, timeline after 0.5 s 1; the waiter on another stream reached 0 of 1`). This is the model `fail_next_command_buffer` injects.
- This gives the error path a real, non-injected test: `real_gpu_timeout_is_reported` (5 s, in the fault binary). It checks Metal's own message, the device-wide error and the unsignaled timeline.

## Measurements

Release build, exclusive `gpu-run`. **The machine was not quiet:** load average 12–14 from other agents' builds. Logs: `r1/measure-r2.log`, `r1/measure-r3.log` (the final code), `r1/review-perf-rerun.log` (the reviewer's probe file `review_perf.rs`, copied into the test directory for the run and then deleted).

### Command-buffer boundary cost

| | Round 0 (shared-event waits) | Fix round 1 (`MTLEvent` waits) |
|---|---|---|
| Tiny command buffer, one dispatch each, order on (`measure_command_buffer_boundaries`, 2000 × 5 reps) | 142.6 / 143.8 µs (reviewer) | **15.32 / 15.46 µs** |
| Same, order off | 14.2 / 14.0 µs (reviewer) | 15.52 / 15.35 µs |
| Reviewer's `c_per_cb_cost_order_wait`, order on / off | 142.63 / 14.17 µs | **14.03 / 14.07 µs** |
| H2D aux pattern, 2 command buffers per iteration (`measure_command_buffer_boundaries`) | — | **38.9 / 39.1 µs** per iteration |
| Reviewer's `e_h2d_pattern_cost`, wall | 282.0 / 276.1 µs per iteration | **46.7 / 35.3 µs** |
| `TaskScope` shape (`measure_queue_modes`, per-stream) | 312.4 ms (round-0 r3) | **49.7 / 49.4 ms** |

- Ordering now costs nothing measurable over no ordering.
- An experiment put the cross-stream wait back on the shared timeline and kept the intra-stream `MTLEvent`. The H2D pattern then cost 265–289 µs per iteration (`e_h2d_pattern_cost`). Cross-stream waits on the shared event were the bulk of that pattern's cost. The experiment was reverted.

### Queue decision: one queue per stream (measured again)

`measure_queue_modes`, 5 interleaved A/B reps after a warm-up, medians from r2 / r3:

| Scenario | Per-stream | Shared |
|---|---|---|
| TaskScope shape (8 tiny dispatches, main→aux event, blit, aux→main event, consumer; a callback future every 10th iteration), 1,000 iterations | 49.7 / 49.4 ms | 35.6 / 35.8 ms |
| Two streams × 40 independent slow dispatches (1,024 threads each) | **41.9 / 41.9 ms** | **82.4 / 82.4 ms** |
| The same 80 on one stream | 83.5 / 83.7 ms | — |
| Tiny dispatch + host callback round trip | 137.0 / 136.6 µs | 135.1 / 137.9 µs |
| Synchronize of one tiny command buffer | 136.9 / 137.6 µs | 137.9 / 138.2 µs |
| **Another stream's 10 tiny dispatches while stream A's next command buffer waits for a 20 ms callback** | **0.26 / 0.24 ms** | **27.86 / 30.87 ms** |

- With `MTLEvent` order waits, a shared queue **no longer overlaps independent streams**: 82.4 ms, the same as one stream. In round 0, with shared-event waits, both modes overlapped at 56.7 ms. Measured, not explained. The likely reason is that an `MTLEvent` wait holds the queue on the GPU, while a shared-event wait is handled off the GPU.
- Shared is faster on the tiny-dispatch TaskScope shape (35.7 vs 49.5 ms per 1,000 iterations, i.e. 14 µs per iteration), which the reviewer's H2D numbers do not show. A real prover shard is dominated by kernels, not by the per-iteration overhead.
- The decisive differences are both in favour of per-stream: two streams overlap only with per-stream queues, and with a shared queue a command buffer that waits (for a host callback's gate, or a cross-stream event) holds back every later command buffer of every stream (head-of-line blocking).
- Per-stream stays the default. Until fix round 4, `SP1_METAL_STREAM_QUEUES=shared` stayed as a measurement switch; fix round 4 removed it (see there). To rerun the A/B measurement, check out `16da5010e`.

### Other reviewer probes on the final code (`r1/review-perf-rerun.log`)

- `f`: 64 streams that ran a callback: +64 threads, back to the baseline after destroy. Drop without destroy: `stream still alive = false` (was `true`).
- `g` (20,000 × record, cross-stream wait, callback, 4 rounds): passes. RSS flat at 48.7–48.9 MB, GPU allocation 0.6 MiB. Idle callback threads exit: 56 → 37 → 19 → 12 threads. It failed with the deadlock described below before the callback-thread fix.
- `b`: 128 and 256 live streams: creation 10.6 / 12.3 ms, one dispatch plus sync on each 13.5 / 10.6 ms. The "Context leak detected, CoreAnalytics returned false" lines on stderr still appear with many streams. They are system log noise, outside H1b's control.

## Tests and gates

GPU runs were under `~/zkminer/bin/gpu-run --light`, except the measurements and the long-wait probe, which used the exclusive lock. memguard was running (pid 16641). `CARGO_TARGET_DIR=/Users/user/zkminer/deps/sp1-wt-H1b/target`, with `sp1-gpu/scripts/metal-env.sh` sourced.

**`sys/tests/metal_stream.rs`** has 26 tests plus 2 ignored measurements, and no test in it injects or provokes a failure. The round-0 tests are kept: ABI, the slow-kernel guard, order across command buffers and encoders, cross-stream events, the TaskScope round trip, latest record, `NOT_READY`, callbacks in order and gating, 2,000 callbacks, the cudart future protocol, destroy with pending work, 500 create/destroy cycles, one stream from 4 threads, timing events, handles, and the informational order probes. New in this round:
- `drop_without_destroy_runs_pending_work_and_releases_the_stream`;
- `callback_thread_exits_when_idle_and_restarts`;
- `pending_value_covers_a_pending_callback`: the value is reached only after a 20 ms callback has returned;
- `queue_hook_reaches_every_queue_once`: streams created before, after and concurrently, from 4 threads (plus the shared queue until fix round 4). It keys on queue labels, because queue addresses are reused after a queue is freed;
- `enqueue_far_ahead_of_callbacks_does_not_deadlock`: 3,000 × record, wait and callback. Before the fix it failed with the GPU timeout.

**`sys/tests/metal_stream_fault.rs`** (new) has one test, `failures_are_sticky_for_the_device`, which runs these scenarios in order and clears the device error between them:
1. per-stream device-wide failure: the waiter, an unrelated stream and every event report the error. The waiter's dependent copy never ran. The failed value is not reported done. The callback on the failed stream still runs;
2. cudart's aux H2D failure, with the failed command buffer not signalling and then signalling: main's `synchronize` fails;
3. destroy after the error with an open encoder;
4. a failure on a stream dropped while its command buffer runs, found by `synchronize_all`;
5. the real GPU timeout;
6. (until fix round 4) the device-wide failure in shared-queue mode.

It also holds the ignored probes `probe_real_gpu_faults` and `probe_long_gpu_waits`. Shared helpers are in `sys/tests/metal_stream_common/mod.rs`. The probe kernels are compiled from MSL source at run time, so the production metallib gets no test kernels.

| Gate | Command / check | Result |
|---|---|---|
| Unit/GPU tests | `cargo test -p sp1-gpu-sys --test metal_stream --test metal_stream_fault` | 26/26 pass (2 ignored), 1/1 pass (2 ignored). |
| G-DET | `metal_stream` binary 40× with default (parallel) test threads; 20× with `--test-threads=1`; `metal_stream_fault` 10× (`r1/det-*.log`) | 40/40, 20/20, 10/10. The parallel claim now holds: the wild-write probe is out of the default suite. |
| Mutation checks (`r1/mutations.log`) | M1 `synchronize` skips the dependency poll | fault test **fails** (aux failure that still signals) |
| | M2 errors per stream only (no device error) | fault test **fails** |
| | M3 cross-stream wait not encoded | 4 tests **fail** |
| | M4 no order wait between command buffers | `stream_order_across_command_buffers` **fails** |
| | M5 callback thread waits with the stream lock (round 0's `wait_value`) | `enqueue_far_ahead_of_callbacks_does_not_deadlock` **fails** with the GPU timeout |
| | M6 discard the open command buffer without `endEncoding` (under G-VAL) | Metal **aborts**: `Command encoder released without endEncoding` |
| | All restored | `diff` against the saved file: identical |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` on both binaries (`r1/gval.log`) | 26/26 and 1/1 pass, no validation messages, with the `Metal API Validation Enabled` / `Metal GPU Validation Enabled` banners. M6 is the positive control that the layer is active and catches the lifecycle bug fixed here. `SP1_METAL_DEBUG` has no effect yet (H1c). |
| G-IR | — | not applicable: H1b adds no kernels to the metallib. |
| G-MEM | `device.currentAllocatedSize` | 0.4 MiB after the concurrent test; 0.6 MiB through the reviewer's 80,000-iteration growth probe, RSS flat. No test holds more than 3 × 256 KiB of buffers. |
| G-PERF | `measure_command_buffer_boundaries`, `measure_queue_modes` | the tables above. These are recorded numbers, not assertions, and the machine was loaded. |
| G-REG (Mac) | `cargo clippy -p sp1-gpu-sys --no-deps --all-targets --all-features -- -D warnings -A incomplete-features` with `SP1_GPU_BACKEND=metal` and with `none`; `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | pass, pass, clean (`r1/clippy-metal.log`, `r1/clippy-none.log`, `r1/fmt.log`). No allow attributes were added. |
| G-REG (Linux, no GPU toolchain) | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu`, with `SP1_GPU_BACKEND` unset | pass (`r1/greg-linux.log`), with the usual "No GPU backend detected" warning. Every H1b file is under `sys/src/metal/` (compiled only with `cfg(metal_backend)`, `lib.rs:90`), or is a test file gated `#![cfg(all(target_os = "macos", metal_backend))]`, or is the helper module those include. CUDA/HIP/SYCL/Windows builds are not touched; C1 must confirm this at the W1 gate. |
| H0 tests still green | `cargo test -p sp1-gpu-sys --test metal_backend --test metal_build` | 3/3 and 8/8 pass (`r1/h0-tests.log`). |

### cudart

- **`cargo test -p sp1-gpu-cudart` does not link yet.** None of the missing symbols is H1b's (`cudart-undefined.txt`):
  - the `CUDA_*` and `DEFAULT_STREAM` statics (H1d);
  - malloc/free/mem-pool (H1a);
  - `cuda_launch_kernel` and the copies (H1c);
  - kernel getters (H2 and the K items).
- **Round-0 scratch-only evidence** (`cudart-futures-scratch.patch`, not committed). The patch adds panicking stubs for those symbols, a `metal` dev-dependency and one tokio test inside `cuda/src/stream.rs`. The test drives cudart's **unchanged** code (`CudaStream`, `CudaEvent`, `record_unchecked`/`wait_unchecked` around 128 MiB blits, `StreamCallbackFuture` for 50 rounds, 64 concurrent futures). It passed 5/5. It was not rerun in this round. The ABI it uses is unchanged, and the in-tree replay test `cudart_callback_future_protocol` passes. The cudart lib tests themselves need H1a's allocator and are for the W1 gate.

## Shared files touched

- `sys/src/metal/mod.rs`: adds `pub mod event; pub mod stream;` under one comment line after H2's `kernels` (fix round 5; `status` is H1d's line). Additive.
- `sys/src/metal/status.rs` (H1d's): two additive functions, `to_result` and `from_result` (fix round 5).
- No `build.rs`, `Cargo.toml`, `Cargo.lock`, kernel table or PARITY.md change.
- `stream::device()` is now a thin wrapper over H1d's `info::device()` (one singleton; it panics only because a stream cannot exist without a device).

## Not covered, and known limits

- `cuda_device_synchronize` itself is H1c's; `stream::synchronize_all()` is ready for it.
- **A host callback must return within about 5 s** (the watchdog probe above). CUDA has no such limit. SP1's callbacks are wakers.
- After a failure, command buffers that wait for the failed one stay blocked on the GPU for the life of the process. Since the error is device-wide, every call fails anyway, as on a poisoned CUDA context. The server must restart, as with CUDA.
- The dependency check (`poll_dependencies`) covers the streams a stream waited for directly, not transitively. That matters only for a failed command buffer that still signals its events, which the watchdog failure does not do. Transitive waiters in the measured model stay blocked on the GPU, and their host wait finds the failure.
- Timing resolution is that of `GPUEndTime` (CFTimeInterval). An event recorded on an idle stream gets an empty command buffer, whose end time is when the GPU reached it.
- A host callback runs on the stream's callback thread, not on a Metal dispatch queue.
- **Many queues dropped while busy, under GPU contention.** Dropping about 2,000 busy streams in one process while other processes load the GPU made other streams' command buffers that wait on a host gate hit the 5 s Metal watchdog (`kIOGPUCommandBufferCallbackErrorTimeout`; review round 3, `conc2/` and `conc7/`, round-1 code too). The cause is the host-gate-as-GPU-wait design with thousands of queues in one process, not the command-buffer budget. SP1 creates few streams (cudart's pool: at most 128), so production risk is low. The orphan test now drops 300.
- **GPU throughput with short command buffers is about half of raw Metal** (review round 3, `q6_attribution`, measured by the reviewer under exclusive `gpu-run`, load ~18): 2,000 command buffers of a ~15 µs kernel took 58.0 ms through the stream layer and 31.5 ms raw; a raw loop throttled to 48 in flight ran as fast as an unthrottled one (31.5 ms), but raw plus the timeline signal alone took 56.0 ms and raw plus the `MTLEvent` wait/signal chain alone 58.2 ms. Either GPU-side signal stops consecutive command buffers from overlapping, at about 13 µs of GPU time each. So round 2's deferred idea (signal the timeline only when needed and keep commit order with the `MTLEvent`) would not recover it. Fix-round-1's "`MTLEvent` waits cost the same as no wait" holds for host-side cost, not GPU throughput. Hand-off to H1c and the later optimisation item: batch launches into few command buffers (PLAN §3.5, E-W1-6) so the per-boundary cost is rare; dropping the chain needs another ordering mechanism.

## PARITY.md rows to add

| Feature | CUDA | Metal (H1b) | Parity item |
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

## Fix round 1

| Finding (severity) | Resolution |
|---|---|
| A failed stream released its waiters, which reported success on garbage inputs; `make_wait` treated a released value as done (major), and the PARITY row was unconfirmed (minor) | The error is now device-wide (`device_error`). The CPU timeline release is gone, so waiters never run on the missing input. `make_wait` polls the recording stream first. A waiter records its dependencies (`deps`), and `synchronize`/`query` settle them (`settle` waits for the signaled command buffers up to the value, so that a failure is not missed in the moment between a command buffer's last signal and its `Error` status). The test was flipped: the waiter and an unrelated stream now report the error. The cudart aux case is covered in both failure models. Mutations M1 and M2. |
| `completed_value()` reported command buffers as done while the GPU might still run them; `pending_value()` missed a pending callback (minor) | There is no CPU release any more, so the value reflects GPU completion only. `pending_value` opens the command buffer that waits for the callback's gate. `device_error()` is documented for H1a: do not reuse memory after it is set. Test `pending_value_covers_a_pending_callback`. |
| `add_queue_hook` raced with `Stream::new` (minor, raised twice) | One lock across both (read lock during creation, write lock in `add_queue_hook`), plus the shared queue. Test `queue_hook_reaches_every_queue_once`. |
| `probe_real_gpu_faults` wrote through wild addresses in the parallel suite, making the suite flaky (major) and the note's claim false (minor) | The probe moved to `metal_stream_fault.rs` and is `#[ignore]`d. The note records that out-of-bounds writes silently corrupt other allocations. The parallel runs now pass: 40/40. |
| Lifecycle: destroy after an error dropped an open encoder; drop without destroy leaked the stream and its thread; no `autoreleasepool` on the callback thread (minor, raised twice) | `discard_open_locked` ends the encoder (M6 under G-VAL). Callback jobs hold the stream and the thread holds a `Weak`. `Drop` commits open work and orphans in-flight command buffers. There are pools around each job and around `command_buffer_error`. Tests `drop_without_destroy_…` and `callback_thread_exits_when_idle_and_restarts`; reviewer probe `f` now reports `false`. |
| 144 µs per command-buffer boundary from shared-event waits (major) | Intra-stream and cross-stream GPU waits use a per-stream `MTLEvent` (order). The timeline stays for the CPU and the host gate stays a shared event. Measured 15.3 µs per boundary (the same as no order) and 39 µs per H2D iteration (was ~280). The reviewer's alternative, fences across command buffers, was not used. By reasoning, not measurement: a command buffer without encoders (a record, a timing event) would not be ordered by a fence, and its timeline signal could then overtake the previous command buffer's. |
| One callback thread per stream: up to 128 mostly idle threads (minor) | Threads exit after 1 s idle and are spawned again on demand. |
| **Found in this round:** deadlock when a stream enqueues more than 64 command buffers ahead of its callbacks | A Metal queue allows 64 uncompleted command buffers. The enqueuing thread blocks in `commandBuffer` while it holds the stream lock, and round 0's callback thread needed that lock in `wait_value`, so the gate was never signaled. The GPU watchdog failed the gated command buffer after 5 s. Round 0 had the bug too: its slow command-buffer boundaries kept the enqueuer from getting that far ahead. The reviewer's probe `g` hit it after the speed-up. Fix: the callback thread waits with `wait_for_callback` (atomics and `try_lock` only). Test `enqueue_far_ahead_of_callbacks_does_not_deadlock`; mutation M5. |

## Fix round 2

Logs are in `/Users/user/zkminer/scratch/sp1/W1/H1b/r2/`.

| Finding (severity) | Resolution |
|---|---|
| 64-command-buffer deadlock, other half (major). An enqueuer blocked by Metal in `commandBuffer` held the stream lock. `query` then waited for it, and so did cudart's `StreamCallbackFuture::poll`, which holds the mutex its callback needs. So the callback never ran, and after 5 s the watchdog failed the gated command buffer. | **Metal's limit, measured first** (`probe_command_buffer_limit`, ignored, `probe-cb-limit.log`): `commandBuffer` blocks while 64 command buffers of the queue are created and not complete, committed or not. Completed command buffers that are still referenced do not count, and releasing an uncommitted one frees its slot. **Fix:** every path that opens a command buffer goes through `Stream::lock_open`. It never calls `commandBuffer` with the lock held. It creates the command buffer with the lock released and installs it under the lock; a spare that lost a race is released uncommitted. It also keeps at most `MAX_IN_FLIGHT` = 48 command buffers of the stream in flight. Past that, it waits for the oldest one without the lock (`wait_without_lock`, the round-1 callback-thread wait, now also given the command buffer). With per-stream queues `commandBuffer` therefore never blocks. With a shared queue it can still block on other streams' work, but never under a stream lock. **Regression test** `query_under_the_callbacks_lock_while_enqueuing_far_ahead`, the reviewer's shape in both queue modes: the query takes 0.001 / 0.004 ms. On the round-1 code the same test fails: the enqueuer gets the GPU timeout error (`tests-old-code.log`). The reviewer's own probe on the new code: query after 310 ms (the 300 ms sleep is included), 200 records enqueued, synchronize ok, no device error (`review-probe-rerun.log`). That matches the reviewer's control run. |
| `poll_all` took every stream's lock, so a host wait on stream X stalled behind stream S's lock (minor) | `poll_all` uses `try_poll` on every stream and `try_lock` on the orphan list. A busy stream is polled by its lock holder. |
| A query alone never reported a dependency's failure (minor) | On the `NOT_READY` path, `Stream::query` and `Event::query` call `poll_all_now_and_then`, which runs `poll_all` (non-blocking) at most once per 20 ms slice process-wide, then return the sticky error if there is one. This is transitive, unlike `poll_dependencies`. Test scenario `query_alone_reports_a_dependency_failure` in the fault binary: both the stream query and the event query return the injected failure. PARITY error-stickiness row updated. |
| Orphan list pruned only by host waits; RSS grows ~19 KB per busy dropped stream (minor, raised twice) | `Drop` prunes completed orphans before it pushes its own, so the list holds only orphans with work still running. Test `orphans_are_pruned_when_streams_drop`: 2,000 busy streams dropped, then 200 ms idle and one more drop, leaves at most a few orphans (asserted < 50, since other tests in the binary drop busy streams too). On the round-1 code it left 2,001 (`tests-old-code.log`). `orphan_count()` is `#[doc(hidden)]` for this test. |
| The per-command-buffer timeline signal costs ~5.5 µs over raw Metal (minor) | Not changed: this is an optimisation for a later item. One way is to signal the timeline only for records, callbacks and syncs, and keep commit order with the `MTLEvent`. The round-1 claim "ordering costs nothing over no ordering" stands, but both of its columns include the timeline signal. |
| Multi-thread per-command-buffer cost 1.1–1.75× raw (minor) | Not changed. The reviewer found no H1b global lock, and raw Metal does not scale either. The timeline signal above is the part H1b could remove. |

**Cost of the fix**, measured (`measure-ab.log`). `measure_command_buffer_boundaries`, release, exclusive `gpu-run`, round-1 and round-2 code interleaved 3×, load average 14–16. These are noisy numbers from a loaded machine. Order on, per command buffer: round 1 16.43 / 16.54 / 16.22 µs, round 2 16.62 / 15.95 / 15.78 µs. H2D pattern: round 1 41.4 / 45.3 / 40.6 µs per iteration, round 2 40.9 / 40.4 / 40.1 µs. No measurable change.

**Gates in this round**

| Gate | Result |
|---|---|
| `metal_stream` + `metal_stream_fault` under `gpu-run --light` | 28/28 (3 ignored) and 1/1 (2 ignored), 4 runs (`tests-1..4.log`) |
| G-DET | `metal_stream` 10× parallel: 10/10 (`det-*.log`) |
| G-VAL (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`) | both binaries pass, banners present, no validation messages (`gval.log`) |
| Clippy, `SP1_GPU_BACKEND=metal` and `none` (`--no-deps --all-targets --all-features -D warnings`) | pass, pass (`clippy-metal.log`, `clippy-none.log`); no allow attributes |
| `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| H0 tests | 3/3 and 8/8 (`h0-tests.log`) |
| G-REG Linux | not rerun: the change is in `sys/src/metal/` and the macOS-gated tests only |

## For reviewers

- Target dir: `/Users/user/zkminer/deps/sp1-wt-H1b/target`. Delete it at merge.
- Rerun the measurements with `cargo test --release -p sp1-gpu-sys --test metal_stream -- --ignored --nocapture --test-threads=1 measure` under plain `gpu-run`, on a quiet machine. The long-wait probe: `cargo test --release -p sp1-gpu-sys --test metal_stream_fault -- --ignored --nocapture probe_long` (about 25 s, exclusive lock).

## Fix round 4

Answers review round 3 (`/Users/user/zkminer/scratch/sp1/W1/H1b-r3-issues.json`) and PLAN E-W1-1. Logs are in `/Users/user/zkminer/scratch/sp1/W1/H1b/r4/`.

| Finding (severity) | Resolution |
|---|---|
| With `SP1_METAL_STREAM_QUEUES=shared`, open command buffers held the shared queue's 64 slots, so the 65th stream with open work hung in `commandBuffer` for good (major; reviewer probe `q4` hung at stream index 64; also raised as a minor by the tests reviewer) | **The shared mode is removed** (the safest of E-W1-1's options): `QueueMode`, `QUEUE_MODE_ENV`, `SHARED_QUEUE` and `StreamConfig::queue` are gone, and every stream creates its own queue. Its only use was the A/B measurement, whose result (per-stream) is recorded above; a budget across streams would have needed a stream to commit or refuse because of other streams' open work. `SP1_METAL_STREAM_QUEUES` is no longer read. **Regression test** `more_than_64_streams_with_open_command_buffers`: 160 streams (more than cudart's 128) each hold an open command buffer at once, from one thread and then from 8 threads behind a barrier, inside a 60 s watchdog so a hang fails instead of stalling. It passes in 363.5 ms / 14.4 ms (debug build, `tests-1.log`). **Mutation M8**: all streams on one queue (the removed mode) makes it fail with `one thread: no return within 60s (hung)` (`mutations.log`). Since only one mode exists, "every supported mode" is this one. |
| `MAX_IN_FLIGHT`'s margin could be exceeded by threads racing on one stream: each created a spare after the check, so 48 in flight plus 16 or more racers passed 64 and blocked in `commandBuffer` (minor, raised twice: a stall, and the note's "never blocks" overstated it) | `State::creating` counts the command buffers threads are creating. `lock_open` creates one only while `in_flight + creating < MAX_IN_FLIGHT`, and a spare that lost the race is released before its count is decremented. The open command buffer comes from a counted spare, so in flight + open + creating ≤ 48 at all times, and `commandBuffer` on a stream's own queue never blocks, for any number of threads. **Regression test** `racing_threads_stay_within_the_command_buffer_budget`: 64 threads × 4 timing records pile up behind a host callback held by a lock; the test then takes the remaining 16 slots with raw `commandBuffer` calls, which must return within 1 s. **Mutation M7** (the round-3 check without `creating`): fails 3/3 (`the stream held more than 48 of its queue's 64 slots`). |
| `pending_value`, `record`, `wait_for_event` and `encode_*` can wait at the budget; the rule for callers holding a lock a host callback takes was not stated (minor) | Stated in the module doc ("Rule for callers that hold locks"): do not enqueue on a stream or call `pending_value` while holding a lock one of its host callbacks takes (H1a's `cuda_free_async`, H1c's launches); `query`, `poll`, `completed_value` and event queries never wait. Also in the PARITY row. |
| `poll_all`'s doc said a stream whose lock is held "is polled by the holder" (minor) | Reworded: such a stream is skipped, and its failure is found at that stream's next flush, poll, query or wait (later, never lost). |
| `orphans_are_pruned_when_streams_drop` slept a fixed 200 ms and failed under GPU contention (minor) | It now waits (up to 30 s) for the orphans to drop below 50, dropping one more busy stream per round to trigger pruning, and drops 300 streams instead of 2,000. |
| Dropping ~2,000 busy streams under contention pushed other tests' gated command buffers past the 5 s watchdog (minor, pre-existing) | Added to "Not covered, and known limits"; the test drops 300. Contention run below: 0 timeouts. |
| Short command buffers reach about half of raw Metal's GPU throughput; the cause is the per-command-buffer GPU signal/wait chain, not the throttle (minor, from rounds 0-1) | Recorded in "Not covered, and known limits" with the reviewer's numbers, as a hand-off to H1c and the later optimisation item. Not changed here. |
| Found in this round: `callback_thread_exits_when_idle_and_restarts` failed 3/30 in the contention run (an idle callback thread holds the stream for a moment while it checks for a last job) | The test now waits up to 10 s for the strong count to reach 0 instead of asserting it at once. Test-only timing; the thread still exits. |

**Cost of the change**, measured (`measure.log`): release, exclusive `gpu-run`, load average 10-13 (not quiet). `measure_command_buffer_boundaries`: order on 15.43 µs per command buffer [15.18, 16.19], order off 15.21 µs; H2D pattern 38.4 µs per iteration [38.0, 38.6]. These match round 1-2 (15.3 µs, 39-40 µs). `measure_stream_patterns` (per-stream half of the old `measure_queue_modes`): TaskScope shape 51.7 ms per 1,000 iterations, two independent streams 43.6 ms, callback round trip 136.6 µs, tiny sync 136.7 µs, another stream behind a 20 ms callback 2.09 ms; one stream 80 slow dispatches 85.3 ms.

**Gates in this round**

| Gate | Result |
|---|---|
| `metal_stream` + `metal_stream_fault` under `gpu-run --light` | 30/30 (3 ignored) and 1/1 (2 ignored) (`tests-1.log`, and again after the last edit `tests-final.log`) |
| G-DET | both binaries 15× in sequence: 15/15 and 15/15 (`det-*.log`). Contention: 10 `metal_stream` processes at once under one `gpu-run --light`, 3 rounds: 30/30 after the idle-thread test fix (before it 27/30, the 3 failures being that test), 0 GPU timeouts (`conc/`) |
| Mutations | M7 fails 3/3, M8 fails (hang caught by the watchdog); source restored and compared with `cmp` (`mutations.log`) |
| G-VAL (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`) | both binaries pass, banners present, no validation messages (`gval.log`) |
| Clippy, `SP1_GPU_BACKEND=metal` and `none` (`--no-deps --all-targets --all-features -D warnings -A incomplete-features`) | pass, pass (`clippy-metal.log`, `clippy-none.log`); no allow attributes |
| `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| G-REG Linux (`cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu`, backend unset) | pass (`greg-linux.log`) |
| H0 tests | 3/3 and 8/8 (`h0-tests.log`) |

Files changed: `sys/src/metal/stream.rs`, `sys/src/metal/event.rs` (doc line), `sys/tests/metal_stream.rs`, `sys/tests/metal_stream_fault.rs`, this note. No shared file (build.rs, `metal/mod.rs`, kernel table, Cargo files, PARITY.md) was touched; the PARITY rows above replace the `SP1_METAL_STREAM_QUEUES` row and add "Many streams".

## Fix round 5 (integration with the merged Wave 1 tree)

Answers the integration review (PLAN E-W1-1/E-W1-3; the W1 gate's HAL bullet). Logs are in `/Users/user/zkminer/scratch/sp1/W1/H1b/fr5/`. Commits: the merge `9a32625a7` (conflict resolution and API adaptation only) and the wiring commit after it.

| Finding (severity) | Resolution |
|---|---|
| The branch was 40 commits behind `zkminer/metal` with an add/add conflict in `status.rs`, H1a's `StreamOrder` was never installed and `forget_stream` never called (a cross-stream use-after-free race on the main/aux H2D path), the "pool reuse across streams" test was missing, the hand-offs were stale and the gates were measured on the old base (major) | **Merged** `zkminer/metal` at `197210d3b` (it gained G0 since `ecb87baa2`). **One status API:** H1d's `status.rs` (statics, `error(impl AsRef<str>)` with interned messages, `unsafe fn message`) plus H1b's `to_result`/`from_result`; H1b's call sites use `status::error("…")`/`status::error(format!(…))`, and the tests read messages through `message_of`. **StreamOrder:** `stream::AllocOrder` (`ALLOC_ORDER`). `order_after(waiter, signaler)` records on the signaler (committing its open work) and makes the waiter `encodeWaitForEvent` the signaler's order value; nothing is encoded when the signaler is idle, and a waiter key of 0 creates the default stream if it does not exist yet (found while writing the tests: the lookup alone skipped the wait then). `synchronize(key)` is `Stream::drain_gpu` (commit, wait for the timeline); `synchronize_all` is `drain_all_gpu` (every live stream, then the orphans). These wait for GPU work only, not for host callbacks that no later work waits for, so the allocator cannot hang on a callback that holds a lock its caller holds unless GPU work is gated on it. `find_stream(key)` resolves a handle value among the live streams. **Installed** once by `stream::start()`, called at the top of `Stream::new` before the first stream exists, which also registers H1e's hooks (`add_queue_hook(residency::attach_queue)`, `add_commit_hook(residency::before_commit)`, H1e note hand-off 1). **Destroy:** `cuda_stream_destroy` (`Stream::destroy`) now commits, waits for the stream's GPU work, then calls `alloc::forget_stream(handle)`; PARITY row "Stream destroy". **Tests** at the end of `metal_stream.rs` (they need the common helpers, so they are not a separate binary; an allocator lock serialises them): `pool_reuse_across_streams_is_ordered` (A queues 30 slow writes to a block and frees it on A, B takes the same block and writes it; 5 rounds: **0 wrong** of 327,680 with the stream order, and **327,680 wrong** with a no-op order installed as the control, 5/5 reused), `sync_malloc_waits_for_the_freeing_stream`, `release_waits_for_every_stream`, `destroy_waits_and_forgets_the_stream`, `reuse_on_the_default_stream_is_ordered`, `default_stream_is_key_zero`, `streams_attach_and_commit_the_residency_set` (set mode: a new stream's queue raises `residency::stats().queues`, and a flush after a fresh allocation leaves no uncommitted set change). Their kernels reach allocator blocks by address only, with no `useResource` (`residency::use_resident` per encoder, which heap mode needs). The two-stream cross-queue event ordering and callback-future tests the gate bullet also lists already existed (`cross_stream_event_ordering`, `task_shape_main_aux_round_trip`, `cudart_callback_future_protocol`). **Mutation M9** (destroy without the GPU wait): `destroy_waits_and_forgets_the_stream` fails; source restored and compared with `cmp` (`mut-m9.log`). The `forget_stream` call has no behavioural test: after destroy the key resolves to no stream, so `order_after` does nothing for it either way; the call matters when a later stream reuses the handle address. |
| Two device singletons after a merge (minor) | `stream::device()` returns H1d's `info::device()` (and so starts the prewarm on first use); its own `OnceLock` is gone. |
| `lock_open` spun on `yield_now` when the budget was held only by creators, undocumented and untested (minor) | Documented in place. It yields 64 times and then sleeps 50 µs per check. Test `budget_held_by_creators_waits`, through the `#[doc(hidden)]` `hold_creation_slots`/`release_creation_slots`: a thread asking for a command buffer with 48 slots held by "creators" does not get one within 200 ms, gets one once a slot is released, and the stream then holds exactly 48. The CPU cost of the back-off was not measured. |
| `racing_threads_stay_within_the_command_buffer_budget` could pass without reaching the budget (minor) | It now waits (up to 20 s) until `Stream::slots_held()` (`#[doc(hidden)]`: in flight + open + creating) is exactly 48, fails if not, checks it is still 48 after 50 ms, and only then probes the queue's free slots. |
| The rule for callers that hold locks is a documented contract only (minor) | Kept as documentation; **hand-off to H1c**: its launch and copy paths, and H1a's `cuda_free_async` callers, must not enqueue on a stream while holding a lock a host callback of that stream takes. Note that the allocator's `StreamOrder` now enqueues too (`order_after` records and waits) and waits (`drain_gpu`), all from `cuda_malloc_async`/`cuda_free_async`/`cuda_malloc`/`cuda_free`, so the same rule applies to those calls. |
| Process CPU per command buffer grows with racing threads (28 µs at 1 thread, about 70 µs at 64), the same in round 2 (minor) | Not changed; **hand-off to H1c**, which serialises launches per stream. |
| ~160 KiB host memory per live stream with open work at 512-1,024 streams (minor) | Recorded in the "Many streams" PARITY row with the reviewer's numbers (not re-measured here). |

**Found and not H1b's** (on the merged tree, reproduced on `zkminer/metal` `197210d3b` itself in `deps/sp1-metal` with `python3 -I gen_kernel_table.py --check`): `metal_kernel_table` fails 3/11 (`table_is_current`, `generator_self_tests`, `abi_coverage`): G0's merge turned one `tracegen` getter from live to test-only (174 live, the table says 175), so H2's generated table and the generator's expected counts are stale. H2/G0 own the fix (regenerate `kernels/table.rs`, update `EXPECTED` in `gen_kernel_table.py`). The coverage part of that output shows H1b's 13 symbols are now defined: 11 missing, all H1c's. Also: `metal_residency_heap::the_device_budget_evicts_whole_heaps_only` failed once of 6 runs with `SP1_METAL_RESIDENCY=heap` exported (the allocation it expects to be refused succeeded) and passed the other 5, with and without the variable. That binary creates no streams, so H1b code does not run in it; it is an H1e flake to track.

**Cost**, measured (`measure.log`): release, exclusive `gpu-run`, load average about 4. With the residency set now attached to every stream queue and the commit hook on every commit: `measure_command_buffer_boundaries` order on 15.26 µs per command buffer [15.03, 16.54], order off 15.16 µs [15.08, 15.42]; `measure_stream_patterns`: TaskScope shape 51.4 ms per 1,000 iterations, two independent streams 43.5 ms, callback round trip 136.0 µs, tiny sync 136.9 µs, another stream behind a 20 ms callback 1.96 ms; one stream with 80 slow dispatches 85.2 ms. These match round 4 (15.43 µs, 51.7 ms, 136.6 µs).

**Gates in this round** (all on the merged tree)

| Gate | Result |
|---|---|
| `metal_stream` + `metal_stream_fault` under `gpu-run --light` | 38/38 (3 ignored) and 1/1 (2 ignored) (`tests-final.log`) |
| G-DET | both binaries 8× in sequence, 8/8 (`det-1..8.log`, before the last two tests were added), then 3× with `metal_alloc` and `metal_alloc_live_blocks` too, 3/3 (`final-1..3.log`) |
| Heap mode (`SP1_METAL_RESIDENCY=heap`) | final code: `metal_stream` 38/38 (3 ignored) and `metal_stream_fault` 1/1 (`heap-final.log`; earlier `heap-stream.log`, `det-heap.log`); `metal_alloc` 20/20 (`heap-tests.log`) |
| All Metal sys binaries (`--lib` + every `tests/metal_*.rs`, debug, `gpu-run --light`) | all pass except `metal_kernel_table` 8/11 (above, not H1b's): alloc 20, alloc_live_blocks 1, audit 2, backend 3, budget_env 11, build 9, compat 5, fields 22, fields_f2 11, h1d 20, policy_arms 2, residency 10, residency_heap 8, stream 36, stream_fault 1, stress 2 (`sys-tests-2.log`, before the last two stream tests were added) |
| `free_live_blocks.rs` (CUDA's test, E-W1-14) | now links (`free-live-link.log`); not run |
| G-VAL (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`) | both binaries pass, no validation messages (`gval.log`) |
| Clippy, `SP1_GPU_BACKEND=metal` and `none` (`--no-deps --all-targets --all-features -D warnings -A incomplete-features`) | pass, pass (`clippy-metal.log`, `clippy-none.log`); no allow attributes |
| `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| G-REG Linux (`cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu`, backend unset) | pass (`greg-linux.log`) |

Every change is in `sys/src/metal/` (compiled only with `cfg(metal_backend)`) or in macOS+Metal-gated tests, so CUDA/HIP/SYCL/Windows builds are unchanged.

Files changed: `sys/src/metal/stream.rs`, `sys/src/metal/event.rs`, `sys/src/metal/status.rs` (H1d's, additive), `sys/src/metal/mod.rs` (additive), `sys/tests/metal_stream.rs`, `sys/tests/metal_stream_fault.rs`, `sys/tests/metal_stream_common/mod.rs`, this note.
