# H1b: streams, events and host callbacks

Date 2026-11-22. Branch `sp1metal/H1b` (worktree `/Users/user/zkminer/deps/sp1-wt-H1b`), from `zkminer/metal` @ `a01ef7b0e` (H0 merged). Machine M5 Max, 36 GB, macOS 27.2. Paths are relative to `sp1-gpu/crates/` unless they are absolute. Logs are in `/Users/user/zkminer/scratch/sp1/W1/H1b/`.

## What H1b delivers

PLAN §6 W1 row H1b, §3.1 "Streams", "Events" and "Host callbacks", and §3.5.

| Requirement | Where | Status |
|---|---|---|
| Streams: `cuda_stream_create`/`destroy`/`synchronize`/`query` | `sys/src/metal/stream.rs` | done. Each stream has a command queue (see the queue decision below), one open command buffer, at most one open encoder, and a **timeline** `MTLSharedEvent`. The k-th committed command buffer signals k as its last command. `query` commits and compares the timeline (and the host gate) with the last submitted values; `synchronize` commits and waits. The null handle is a lazily created default stream that is never destroyed (CUDA's `cudaStreamDefault`). |
| Events: `cuda_event_create(_timing)`/`destroy`/`record`/`synchronize`/`query`/`elapsed_time` | `sys/src/metal/event.rs` | done. An event is the (stream, timeline value) of its last record. Recording commits the stream's open command buffer. An event that was never recorded is complete. A wait uses the record that is current when the wait is issued. |
| **Cross-queue `cuda_stream_wait_event` from day one** | `Event::make_wait`, `Stream::wait_for_event` | done. It ends the waiter's encoder and encodes `encodeWaitForEvent(recorder's timeline, value)` into the waiter's open command buffer. Recording always commits, so every value a command buffer waits for belongs to a command buffer that is already committed. No GPU wait can deadlock, with per-stream or shared queues. A wait on a value that is already signaled encodes nothing. |
| Host callbacks: `cuda_launch_host_function` | `Stream::launch_host_function` | done; see the deviation below. The call commits the open work and queues the callback to the stream's own callback thread. The thread waits for the timeline, runs the callback, then signals the stream's **host gate** event. The next command buffer of the stream waits for the gate, so later GPU work starts only once the callback has returned, as on CUDA. Callbacks run in launch order, one at a time per stream. `query` and `synchronize` also cover callbacks that are still pending. |
| Elapsed time | `Event::elapsed_ms` | done. Timing events always record into their own command buffer, and elapsed time = `GPUEndTime(end) − GPUEndTime(start)`. A non-timing event is an error. A record that has not completed yet returns `NOT_READY`, as CUDA does. |
| Measure one shared queue vs one per stream; record the choice | `SP1_METAL_STREAM_QUEUES` (`per-stream` default, `shared`), test `measure_queue_modes` | done. **Choice: one queue per stream**; the numbers are below. |
| `sp1-gpu-cudart` futures pass unchanged | ABI replay test, plus a scratch run of cudart's own code | verified as far as the link allows; see "cudart" below. |
| Errors | `Stream::retire_locked`/`fail_locked` | A command buffer that ends with `MTLCommandBufferStatusError` makes the stream's error sticky, carrying the command buffer's `localizedDescription`. The stream's timeline is then set from the CPU to the last committed value, so other streams' GPU waits, host callbacks and host waiters are not left hanging. A host wait that runs past a 20 ms slice polls every live stream for failures, which unblocks a waiter whose dependency is on another stream. |

The other parts of the item:
- **Explicit order inside a stream** (`StreamConfig::order_command_buffers`, `fence_encoders`; both on by default):
  - Each new command buffer waits for the timeline value of the previous one. The wait is skipped when that value is already signaled.
  - Each encoder after the first in a command buffer waits on a per-stream `MTLFence` that the previous encoder updated.
  - **This is required, not insurance.** See "Probe: Metal does not order untracked work on its own" below.
- **API for H1c, H1a and H1e**, documented in `stream.rs`:
  - `Stream::encode_compute` (serial dispatch type) and `encode_blit`;
  - `flush`, `synchronize`, `pending_value`/`completed_value` (for H1a's stream-ordered `cuda_free_async`) and `synchronize_all` (for `cuda_device_synchronize`);
  - `device()`;
  - `add_queue_hook` (H1e attaches its residency set to every queue, live ones included) and `add_commit_hook` (H1e commits the set before each commit);
  - `stream_from_handle`/`into_handle`.

  H1b does not count dispatches or apply flush thresholds. The `dispatches` counter is passed to H1c's launcher, which owns the 2,048-per-buffer rule.
- `sys/src/metal/status.rs`: the `CudaRustError` values. They use the SYCL encoding (`lib/sycl/sycl_errors.c:10-12`): success = null, out of memory = 1, not ready = 2, and every other error is a leaked C string, so cudart's `Display` can read it. **H1d must export `CUDA_SUCCESS_CSL`, `CUDA_OUT_OF_MEMORY` and `CUDA_ERROR_NOT_READY_SLOP` with exactly these values** (`status::SUCCESS`/`OUT_OF_MEMORY`/`NOT_READY`). It also exports `DEFAULT_STREAM` as a null handle.
- `Stream::fail_next_command_buffer` (`#[doc(hidden)]`): commits the next command buffer without its timeline signal, the way a command buffer the GPU aborts would end, and reports it as failed. It exists because a real GPU fault could not be provoked (see the probe), and the error path needs a test. It does nothing unless called.

### Ported from

- **CUDA/HIP** `sys/lib/runtime/stream.cu`:
  - `:1215-1272`: event create (`cudaEventDisableTiming`), timing create, destroy, record, synchronize, elapsed; `DEFAULT_STREAM = cudaStreamDefault`; stream create (`cudaStreamNonBlocking`), destroy, synchronize, wait_event.
  - `:1576-1590`: stream query, event query, launch_host_function.

  HIP uses the same file through the `hip*` macros (`:13-41`). The semantics kept from them:
  - non-blocking streams, so the null stream is not implicitly synchronised with the others;
  - query returns not ready while work or host functions are pending;
  - a host function blocks later work in its stream;
  - destroy does not wait.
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
  - `cuda/src/task.rs:544-614` and `cuda/src/upload.rs:115-160,342`: main/aux records and waits.
- **risc0 pattern** (`zkp/src/hal/metal/runtime.rs`):
  - the open-batch/in-flight/retire structure;
  - `autoreleasepool` around object creation;
  - `command_buffer_error`;
  - the failure-injection idea (`fail_next_batch`, `:1485`).

  risc0 has one queue and no events, so the cross-queue design is new.

### Deviation from the row: no `MTLSharedEventListener`

PLAN §3.1 names an `MTLSharedEventListener` with a `notifyListener` block. H1b runs callbacks on a callback thread per stream, which blocks in `-[MTLSharedEvent waitUntilSignaledValue:timeoutMS:]` (macOS 12+) instead. The reasons:
- **Blocks need the `block` crate.** metal-rs 0.29's `SharedEventRef::notify` takes a `block::RcBlock`, and metal does not re-export `block`. Using it would make `block` a direct dependency, and the rules allow only `metal` as a new crate; H0 kept `foreign-types-macros` out of the manifest for the same reason. The `objc` messages go through `metal::objc` (re-exported) and `Message::send_message`, so no new crate is needed.
- **Order and gating.** The thread runs callbacks in launch order and releases the host gate after each one, which gives CUDA's "the host function blocks the stream" semantics directly.
- **The cost is the same as measured for the listener.** A tiny dispatch plus callback round trip has a median of 139.9 µs (below). The critic measured 147 µs for the listener (`rb.log`) and 106–154 µs for every wait mechanism (E11).

The thread is spawned on a stream's first callback. It exits after the stream is destroyed and its last queued callback has run (test `destroy_with_pending_work_and_callbacks`).

## Probe: Metal does not order untracked work on its own (new evidence)

The kernels reach memory only through `gpuAddress` in a `constant` struct, the SP1 shape (PLAN §3.3). The buffers are `HazardTrackingModeUntracked`, made resident with `useResource`. Each round is a ~1.3 ms writer of N = 65,536 u32 followed by a reader, over 30 rounds (`probe_order_without_explicit_sync`, `test-r0.log`, rerun in the G-DET runs):

| Order switch off | Per-stream queue | Shared queue |
|---|---|---|
| writer and reader in two command buffers of one queue | **209,792–212,128** stale reads | 220,736–226,256 |
| compute → blit → compute in one command buffer | **451,520–474,496** stale reads | same range |
| with the explicit order on (the default) | **0** (tests `stream_order_across_command_buffers`, `stream_order_across_encoders`) | 0 |

- Consecutive command buffers on one queue overlap on the GPU, and so do consecutive encoders in one command buffer, when Metal cannot see the dependency. The critic's E12 probe covered only dispatches inside one serial encoder.
- **H1c must keep every launch and copy on the stream's encoders through `encode_compute`/`encode_blit`**, so the fence and the timeline waits apply. It must not open command buffers or encoders of its own.
- Positive control for the cross-stream test: without the event wait, 201,360–257,264 stale reads (`probe_cross_stream_without_wait`). With the wait: 0 (`cross_stream_event_ordering`).

**Real GPU faults could not be provoked** (`probe_real_gpu_faults`). A write through an unmapped address and a write 4 GiB past a bound 4 KiB buffer both complete with status `Completed`. The same holds under `MTL_SHADER_VALIDATION=1`, and for a kernel using a buffer purged to `Empty`. So the error path is tested by injection. A G-VAL-style positive control for faults is left to H1c's fault word.

## Queue decision: one queue per stream (measured)

Test `measure_queue_modes` (release build, `gpu-run` exclusive lock) runs 5 interleaved A/B reps after a warm-up. **The machine was not quiet:** load average 11–25 from other agents' builds. The logs are `measure-r1.log`, `measure-r2.log` and `measure-r3.log`; the medians below are from r3, with [min, max].

| Scenario | Per-stream | Shared |
|---|---|---|
| TaskScope shape (8 tiny dispatches, main→aux event, blit, aux→main event, consumer; a callback future every 10th iteration), 1,000 iterations | 312.4 ms [287.8, 342.5] | 308.2 ms [306.4, 309.3] |
| Two streams × 40 independent slow dispatches (1,024 threads each) | 56.7 ms [47.9, 56.9] | 56.7 ms [55.2, 57.1] |
| The same 80 on one stream | 95.0 ms | — |
| Tiny dispatch + host callback round trip | 139.9 µs [139.4, 144.1] | 139.3 µs [139.0, 141.0] |
| Synchronize of one tiny command buffer | 137.0 µs [135.7, 143.7] | 136.4 µs [135.8, 140.1] |
| **Another stream's 10 tiny dispatches while stream A's next command buffer waits for a 20 ms callback** | **1.47 ms** [1.31, 1.56] | **27.62 ms** [23.03, 32.11] |

- With independent work, both modes overlap two streams on the GPU: 56.7 ms against 95.0 ms serial. So a shared queue does not serialise command buffers, which matches the probe above.
- Throughput and latency are the same within the noise, and the r1/r2 runs agree.
- The difference is head-of-line blocking. A command buffer that waits on a shared queue (for a host callback's gate, or a cross-stream event) holds back every later command buffer of every stream in that queue. Per-stream queues do not.
- Per-stream is the default; `SP1_METAL_STREAM_QUEUES=shared` stays as a measurement switch. An unknown value panics, naming the accepted values.

## Tests and gates

GPU runs were under `~/zkminer/bin/gpu-run --light`, except the measurement, which used the exclusive lock. memguard was running (pid 16641). `CARGO_TARGET_DIR=/Users/user/zkminer/deps/sp1-wt-H1b/target`, with `sp1-gpu/scripts/metal-env.sh` sourced.

`sys/tests/metal_stream.rs` has 23 tests plus 1 ignored measurement. The helpers are in `sys/tests/metal_stream_common/mod.rs`. The probe kernels are compiled from MSL source at run time, so the production metallib gets no test kernels. The tests:
- ABI: handles, codes, null arguments and the default stream.
- The slow-kernel guard: one slow dispatch takes 1.32 ms; the guard requires more than 0.2 ms.
- Order across command buffers and across encoders, in both modes.
- Cross-stream event order, in both modes.
- The TaskScope main/aux round trip, in both modes.
- Wait-uses-latest-record.
- `NOT_READY` from stream and event queries.
- Host callbacks: in order, each sees its work finished, and each gates later GPU work (the GPU reads a value the callback wrote). In both modes.
- 2,000 callbacks without GPU work, where query waits for all of them.
- cudart's callback-future protocol, replayed on the ABI: exactly one call per callback, no leaked `Arc`.
- Destroy with pending work and callbacks: everything runs, then the stream is freed.
- 500 create/destroy cycles.
- One stream used from 4 threads at once.
- Timing events: 10 slow dispatches give an event time of 13.05 ms against 13.13 ms host wall.
- Injected failure: sticky, unblocks a waiter on another stream and the callback, and leaves other streams unaffected. Both modes.
- Handles round trip.
- The informational probes above.

| Gate | Command / check | Result |
|---|---|---|
| Unit/GPU tests | `cargo test -p sp1-gpu-sys --test metal_stream` | 23/23 pass, 1 ignored. They also pass in parallel (default test threads, 5/5 runs). |
| Mutation check | remove the CPU timeline release in `fail_locked` | `failed_command_buffer_is_sticky_and_unblocks_waiters` **fails**. Restored. |
| G-DET | the test binary 20× with `--test-threads=1` (`gdet.log`) | 20/20 `ok. 23 passed`. The stream API has no nondeterministic outputs of its own; the ordering tests check every element of every round. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` (`gval.log`) | 23/23 pass, with no validation messages. The banner `Metal API Validation Enabled` / `Metal GPU Validation Enabled` was printed. `SP1_METAL_DEBUG` has no effect yet (H1c). |
| G-IR | — | not applicable: H1b adds no kernels to the metallib. |
| G-MEM | `device.currentAllocatedSize` after the concurrent test | 0.4 MiB. By construction, no test holds more than 3 × 256 KiB of buffers. The cudart scratch run used 2 × 128 MiB. |
| G-PERF | `measure_queue_modes` | the table above. These are recorded numbers, not assertions, and the machine was loaded. |
| G-REG (Mac) | `cargo clippy -p sp1-gpu-sys --no-deps --all-targets --all-features -- -D warnings -A incomplete-features` with `SP1_GPU_BACKEND=metal` and with `none`; `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | pass, pass, clean (`clippy-metal.log`, `clippy-none.log`). No allow attributes were added. |
| G-REG (Linux, no GPU toolchain) | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu` | pass (`greg-linux.log`), with the usual "No GPU backend detected" warning. Every H1b file is under `sys/src/metal/` (compiled only with `cfg(metal_backend)`, `lib.rs:90`), or in a test file gated `#![cfg(all(target_os = "macos", metal_backend))]` and the helper module it includes. CUDA/HIP/SYCL/Windows builds are not touched; C1 must confirm this at the W1 gate. |
| H0 tests still green | `cargo test -p sp1-gpu-sys --test metal_backend --test metal_build` | 3/3 and 8/8 pass (`h0-tests.log`). |

### cudart

- **`cargo test -p sp1-gpu-cudart` does not link yet.** None of the missing symbols is H1b's (`cudart-undefined.txt`):
  - the `CUDA_*` and `DEFAULT_STREAM` statics (H1d);
  - malloc/free/mem-pool (H1a);
  - `cuda_launch_kernel` and the copies (H1c);
  - kernel getters (H2 and the K items).
- **Scratch-only evidence** (`cudart-futures-scratch.patch`, not committed). The patch adds panicking stubs for those symbols (statics with the values above), a `metal` dev-dependency and one tokio test inside `cuda/src/stream.rs`. The test drives cudart's **unchanged** code:
  - `CudaStream::create`;
  - `CudaEvent::create`, `query` and `synchronize`;
  - `record_unchecked`/`wait_unchecked` between a main and an aux stream around 128 MiB blits, checked byte by byte at a stride;
  - `StreamCallbackFuture::new(..).await` for 50 rounds;
  - 64 concurrent futures on one stream.

  It passed 5/5 (`cudart-scratch.log`). The cudart lib tests themselves (`task.rs` `test_global_task_pool`, `test_local_pool`) need H1a's allocator and are for the W1 gate.

## Shared files touched

- `sys/src/metal/mod.rs`: adds `pub mod event; pub mod status; pub mod stream;` under one comment line, before the `METALLIB` items. This is an additive merge with the H1a/H1d/H1e `mod` lines.
- No `build.rs`, `Cargo.toml`, `Cargo.lock`, kernel table or PARITY.md change.
- `device()` lives in `stream.rs` because no W1 row owns a device module. If H1a/H1d add their own, both return `MTLCreateSystemDefaultDevice()`, the same object, so a merge can keep one and re-export it.

## Not covered, and known limits

- `cuda_device_synchronize` itself is H1c's; `stream::synchronize_all()` is ready for it.
- The `CUDA_*` statics and `DEFAULT_STREAM` are H1d's (E-W0-6). Until they exist, nothing outside `sys` links against the H1b symbols.
- Errors are sticky per stream, not per process as on CUDA, where a device fault poisons the context. A failed stream does not fail the other streams. Their waits on it are released, and the work they run after that is not guaranteed meaningful. The request fails anyway, because the failing stream reports the error.
- Timing resolution is that of `GPUEndTime` (CFTimeInterval). An event recorded on an idle stream gets an empty command buffer, whose end time is when the GPU reached it.
- A host callback runs on the stream's callback thread, not on a Metal dispatch queue. Callbacks must not block forever, because the stream's later work waits for them (the same rule as CUDA's).
- `SP1_METAL_STREAM_QUEUES` is new. It belongs in PLAN §3.7's env list at the wave gate.

## PARITY.md rows to add

| Feature | CUDA | Metal (H1b) | Parity item |
|---|---|---|---|
| Streams | `cudaStreamNonBlocking` streams, null = `cudaStreamDefault` | one `MTLCommandQueue` per stream, timeline shared event; null = lazily created default stream | none (equivalent) |
| Cross-stream events | `cudaEventRecord`/`cudaStreamWaitEvent` | record commits; `encodeWaitForEvent` on the waiter | none (equivalent) |
| Host functions | `cudaLaunchHostFunc` (driver thread; blocks the stream) | per-stream callback thread on `waitUntilSignaledValue`; host gate event blocks the stream | none (equivalent semantics; mechanism differs from PLAN §3.1's listener, see the note) |
| Event timing | `cudaEventElapsedTime` (~0.5 µs resolution) | `GPUEndTime` difference of the record command buffers | none (profiling only) |
| Error stickiness | context-wide sticky error | per-stream sticky error, waiters released | none (approved exception candidate; reviewer to confirm) |
| `SP1_METAL_STREAM_QUEUES` | — | Metal-only measurement knob, default `per-stream` | none |

## For reviewers

- Target dir: `/Users/user/zkminer/deps/sp1-wt-H1b/target`. Delete it at merge.
- Rerun the measurement with `cargo test --release -p sp1-gpu-sys --test metal_stream -- --ignored --nocapture --test-threads=1 measure` under plain `gpu-run`, on a quiet machine.
