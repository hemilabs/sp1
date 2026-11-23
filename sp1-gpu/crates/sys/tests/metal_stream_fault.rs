//! H1b: command buffer failures on Metal. A failure is sticky for the whole process (as a device
//! fault is for a CUDA context), so these scenarios run one after another inside a single test,
//! clearing the device error in between, in a binary of their own. Run under `gpu-run --light`.
//!
//! `probe_real_gpu_faults` is ignored: it writes through wild GPU addresses, which Metal neither
//! faults on nor drops, so the writes can land in other live allocations. Run it alone with
//! `--ignored probe_real_gpu_faults`.
#![cfg(all(target_os = "macos", metal_backend))]

mod metal_stream_common;

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use metal::MTLSize;
use metal_stream_common::*;
use sp1_gpu_sys::metal::event::Event;
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::metal::stream::{
    clear_device_error, device_error, synchronize_all, QueueMode, Stream, StreamConfig,
};
use sp1_gpu_sys::runtime::CudaRustError;

const N: u32 = 1 << 16;
const ITERS: u32 = 20_000;

fn config(queue: QueueMode) -> StreamConfig {
    StreamConfig { queue, order_command_buffers: true, fence_encoders: true }
}

#[track_caller]
fn expect_err(result: Result<(), CudaRustError>, what: &str) -> String {
    match result {
        Err(e) => status::message(e).unwrap_or_default(),
        Ok(()) => panic!("{what}: expected the injected failure, got success"),
    }
}

fn reset() {
    clear_device_error();
    assert!(device_error().is_none());
}

static FAIL_CALLBACK_RAN: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn fail_callback(_: *mut c_void) {
    FAIL_CALLBACK_RAN.fetch_add(1, Ordering::SeqCst);
}

/// A failed command buffer on `sa` (injected: committed without its last commands, as one the
/// GPU aborted) fails the stream, the stream waiting for it and an unrelated stream; nothing
/// hangs, and the waiter's dependent work never runs on the missing input.
fn failure_is_device_wide(mode: QueueMode) {
    FAIL_CALLBACK_RAN.store(0, Ordering::SeqCst);
    let (sa, sb, sc) =
        (Stream::new(config(mode)), Stream::new(config(mode)), Stream::new(config(mode)));
    let (a, b) = (buffer(N as usize, 0), buffer(N as usize, 0));
    launch(&sa, &kernels().slow_write, slow(&a, N, ITERS, 5), &[&a]);
    sa.fail_next_command_buffer();
    let e = Event::new(false);
    e.record(&sa).must();
    e.make_wait(&sb).must();
    launch(&sb, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
    sb.flush().must();
    sa.launch_host_function(fail_callback, std::ptr::null_mut()).must();
    let t = Instant::now();
    // The waiter reports the failure (it is found from its own host wait).
    let msg = expect_err(sb.synchronize(), "waiter");
    assert!(msg.contains("failed") && msg.contains("injected"), "{mode:?}: {msg}");
    let err = match sa.synchronize() {
        Err(err) => err,
        Ok(()) => panic!("{mode:?}: the injected failure was not reported"),
    };
    assert!(t.elapsed() < Duration::from_secs(5), "{mode:?}: {:?}", t.elapsed());
    assert_eq!(status::message(err).unwrap(), msg);
    // Sticky on every stream and event; later calls fail fast.
    assert!(sa.query() == err && sb.query() == err && sc.query() == err);
    assert!(e.query() == err);
    assert!(e.synchronize().is_err());
    assert!(e.make_wait(&sc).is_err());
    assert!(sa.flush().is_err() && sc.flush().is_err());
    assert!(sa.encode_compute(|_| ()).is_err() && sc.encode_blit(|_| ()).is_err());
    assert!(sc.synchronize().is_err());
    assert!(device_error() == Some(err));
    assert!(
        wait_until(Duration::from_secs(5), || FAIL_CALLBACK_RAN.load(Ordering::SeqCst) == 1),
        "{mode:?}: callback on the failed stream did not run"
    );
    // The timeline is not released from the CPU: the failed value is not reported done, and the
    // waiter's copy never ran on the missing input.
    assert!(sa.completed_value() < 1, "{mode:?}: {}", sa.completed_value());
    assert_eq!(mismatches(&b, N as usize, 0), 0, "{mode:?}: the waiter's copy ran");
}

/// cudart's H2D aux pattern (`cuda/src/task.rs:537-566`): the last copy of a shard runs on the
/// aux stream, main waits for `copy_done` and computes. If that copy fails, main must fail too,
/// whether the failed command buffer stops before its event signals or still signals them.
fn aux_copy_failure_fails_main(after_signals: bool) {
    let (main, aux) =
        (Stream::new(config(QueueMode::PerStream)), Stream::new(config(QueueMode::PerStream)));
    let (src, staged, out) = (buffer(N as usize, 3), buffer(N as usize, 0), buffer(N as usize, 0));
    let copy_done = Event::new(false);
    aux.encode_blit(|enc| enc.copy_from_buffer(&src, 0, &staged, 0, src.length())).must();
    if after_signals {
        aux.fail_next_command_buffer_after_signals();
    } else {
        aux.fail_next_command_buffer();
    }
    copy_done.record(&aux).must();
    copy_done.make_wait(&main).must();
    launch(&main, &kernels().copy, copy(&staged, &out, N), &[&staged, &out]);
    // Nothing touches aux again; main's own synchronize must report the failure.
    let msg = expect_err(main.synchronize(), "main after a failed aux copy");
    assert!(msg.contains("injected"), "{msg}");
    drop(aux);
}

/// Destroying a stream whose open command buffer has an open encoder, after the device error is
/// set: the encoder is ended (Metal's API validation asserts otherwise), and destroy reports the
/// error.
fn destroy_after_error_ends_the_open_encoder() {
    let open = Stream::new(config(QueueMode::PerStream));
    let a = buffer(N as usize, 0);
    launch(&open, &kernels().slow_write, slow(&a, N, 10, 1), &[&a]);
    let failing = Stream::new(config(QueueMode::PerStream));
    launch(&failing, &kernels().slow_write, slow(&a, N, 10, 2), &[&a]);
    failing.fail_next_command_buffer();
    expect_err(failing.synchronize(), "failing stream");
    let open2 = Arc::clone(&open);
    assert!(open.destroy().is_err());
    // Dropping the last reference with nothing open is fine too.
    drop(open2);
}

/// A stream dropped while its failing command buffer is still running: the failure is still
/// found, by `synchronize_all` (`cuda_device_synchronize`).
fn failure_on_a_dropped_stream_is_found() {
    let s = Stream::new(config(QueueMode::PerStream));
    let a = buffer(N as usize, 0);
    launch(&s, &kernels().slow_write, slow(&a, N, ITERS * 4, 1), &[&a]);
    s.fail_next_command_buffer_after_signals();
    s.flush().must();
    drop(s);
    let msg = expect_err(synchronize_all(), "synchronize_all after a dropped failing stream");
    assert!(msg.contains("injected"), "{msg}");
}

/// A query alone (no host wait, no callback) reports the failure of a stream that the queried
/// stream waits for, on the stream and on an event recorded there (cudart's
/// `OwnedTask::is_finished` and `Task::drop` only query).
fn query_alone_reports_a_dependency_failure() {
    let (sa, sb) =
        (Stream::new(config(QueueMode::PerStream)), Stream::new(config(QueueMode::PerStream)));
    let (a, b) = (buffer(N as usize, 0), buffer(N as usize, 0));
    let (ea, eb) = (Event::new(false), Event::new(false));
    launch(&sa, &kernels().slow_write, slow(&a, N, 10, 1), &[&a]);
    sa.fail_next_command_buffer();
    ea.record(&sa).must();
    ea.make_wait(&sb).must();
    launch(&sb, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
    eb.record(&sb).must();
    let deadline = Instant::now() + Duration::from_secs(3);
    let (mut stream_err, mut event_err) = (None, None);
    while (stream_err.is_none() || event_err.is_none()) && Instant::now() < deadline {
        let q = sb.query();
        if q != status::SUCCESS && q != status::NOT_READY {
            stream_err = status::message(q);
        }
        let q = eb.query();
        if q != status::SUCCESS && q != status::NOT_READY {
            event_err = status::message(q);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let (Some(s_msg), Some(e_msg)) = (stream_err, event_err) else {
        panic!("query alone did not report the dependency's failure within 3 s");
    };
    assert!(s_msg.contains("injected") && e_msg.contains("injected"), "{s_msg} / {e_msg}");
    assert!(device_error().is_some());
}

unsafe extern "C" fn sleep_6s(_: *mut c_void) {
    std::thread::sleep(Duration::from_secs(6));
}

/// A real failure, not an injected one: the command buffer after a host callback waits on the
/// GPU for the callback's gate, and Metal's watchdog fails a command buffer that waits that way
/// for about 5 s (`probe_long_gpu_waits`). The failure is reported with Metal's own message, on
/// the stream and on every other one.
fn real_gpu_timeout_is_reported() {
    let s = Stream::new(config(QueueMode::PerStream));
    let other = Stream::new(config(QueueMode::PerStream));
    let a = buffer(N as usize, 0);
    launch(&s, &kernels().slow_write, slow(&a, N, 1, 1), &[&a]);
    s.launch_host_function(sleep_6s, std::ptr::null_mut()).must();
    launch(&s, &kernels().slow_write, slow(&a, N, 1, 2), &[&a]);
    let msg = expect_err(s.synchronize(), "command buffer behind a 6 s callback");
    assert!(msg.contains("Timeout") && !msg.contains("injected"), "{msg}");
    assert!(other.flush().is_err());
    // A failed command buffer does not signal its events.
    assert_eq!(s.completed_value(), 1);
}

#[test]
fn failures_are_sticky_for_the_device() {
    // Per-stream queues first: a failure leaves the command buffers that wait for it blocked on
    // the GPU, which in shared-queue mode blocks that queue for the rest of the process.
    failure_is_device_wide(QueueMode::PerStream);
    reset();
    aux_copy_failure_fails_main(false);
    reset();
    aux_copy_failure_fails_main(true);
    reset();
    destroy_after_error_ends_the_open_encoder();
    reset();
    failure_on_a_dropped_stream_is_found();
    reset();
    query_alone_reports_a_dependency_failure();
    reset();
    real_gpu_timeout_is_reported();
    reset();
    failure_is_device_wide(QueueMode::Shared);
    reset();
}

const FAULT_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct P { device uint* a; device uint* b; uint n; uint iters; uint tag; uint never; };
// Writes through `a`, which the test points at unmapped GPU memory.
kernel void h1b_fault(constant P& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    p.a[(ulong)i * 1048576ul] = p.tag;
}
// Writes far past the end of the buffer bound at index 1.
kernel void h1b_fault_bound(constant P& p [[buffer(0)]], device uint* out [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    out[(ulong)i * 1048576ul + 4096ul] = p.tag;
}
"#;

/// Real faults (informational): a write through an unmapped address, and a write far past a
/// bound buffer. On the M5 Max neither fails the command buffer, with or without
/// `MTL_SHADER_VALIDATION=1`, and the out-of-bounds writes land in other live allocations (the
/// H1b note), which is why the failure tests inject their failures and this probe is ignored.
#[test]
#[ignore = "writes through wild GPU addresses into other allocations; run alone"]
fn probe_real_gpu_faults() {
    let p = pipelines(FAULT_SOURCE, &["h1b_fault", "h1b_fault_bound"]);
    let s = Stream::new(StreamConfig::default());
    let bad = Params { a: 0x7f00_0000_0000, b: 0, n: 4096, iters: 0, tag: 1, never: 0 };
    launch(&s, &p[0], bad, &[]);
    let r1 = s.synchronize();
    let small = buffer(1024, 0);
    s.encode_compute(|pass| {
        let params = Params { n: 4096, tag: 1, ..Params::default() };
        pass.encoder.set_compute_pipeline_state(&p[1]);
        pass.encoder.set_bytes(
            0,
            std::mem::size_of::<Params>() as u64,
            &params as *const Params as *const c_void,
        );
        pass.encoder.set_buffer(1, Some(&small), 0);
        pass.encoder.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(256, 1, 1));
    })
    .must();
    let r2 = s.synchronize();
    eprintln!(
        "probe real faults: unmapped address -> {:?}; past a bound buffer -> {:?}",
        r1.map_err(status::message),
        r2.map_err(status::message)
    );
}

unsafe extern "C" fn sleep_7s(_: *mut c_void) {
    std::thread::sleep(Duration::from_secs(7));
}

/// The GPU watchdog and long waits (informational; the H1b note): a command buffer that waits on
/// the GPU for 7 s, for another stream's long work or for a host callback.
#[test]
#[ignore = "takes about 20 s and may set the device error; run alone"]
fn probe_long_gpu_waits() {
    // 1. Stream B waits for 7 s of work on stream A.
    let (sa, sb) =
        (Stream::new(config(QueueMode::PerStream)), Stream::new(config(QueueMode::PerStream)));
    let (a, b) = (buffer(N as usize, 0), buffer(N as usize, 0));
    let t = Instant::now();
    for i in 0..1600 {
        launch(&sa, &kernels().slow_write, slow(&a, N, ITERS * 5, i), &[&a]);
        if i % 50 == 49 {
            sa.flush().must();
        }
    }
    let e = Event::new(false);
    e.record(&sa).must();
    e.make_wait(&sb).must();
    launch(&sb, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
    let rb = sb.synchronize();
    eprintln!(
        "probe long wait for another stream: {:?} after {:.1} s",
        rb.map_err(status::message),
        t.elapsed().as_secs_f64()
    );
    let _ = sa.synchronize();
    reset();
    // 2. One command buffer with about 8 s of work, then one that waits for it on the same stream.
    let s1 = Stream::new(config(QueueMode::PerStream));
    let t = Instant::now();
    for i in 0..1600 {
        launch(&s1, &kernels().slow_write, slow(&a, N, ITERS * 5, i), &[&a]);
    }
    s1.flush().must();
    launch(&s1, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
    let r1 = s1.synchronize();
    eprintln!(
        "probe long single command buffer: {:?} after {:.1} s",
        r1.map_err(status::message),
        t.elapsed().as_secs_f64()
    );
    reset();
    // 3. The next command buffer of a stream waits for a 7 s host callback.
    let s = Stream::new(config(QueueMode::PerStream));
    let t = Instant::now();
    launch(&s, &kernels().slow_write, slow(&a, N, 1, 1), &[&a]);
    s.launch_host_function(sleep_7s, std::ptr::null_mut()).must();
    launch(&s, &kernels().slow_write, slow(&a, N, 1, 2), &[&a]);
    let value = s.pending_value();
    // Another stream waits for the command buffer that times out.
    let e = Event::new(false);
    e.record(&s).must();
    let other = Stream::new(config(QueueMode::PerStream));
    e.make_wait(&other).must();
    launch(&other, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
    let other_value = other.flush().must();
    let r = s.synchronize();
    eprintln!(
        "probe long host callback: {:?} after {:.1} s",
        r.map_err(status::message),
        t.elapsed().as_secs_f64()
    );
    std::thread::sleep(Duration::from_millis(500));
    eprintln!(
        "probe long host callback: the failed command buffer's value {value}, timeline after 0.5 s \
         {}; the waiter on another stream reached {} of {other_value}",
        s.completed_value(),
        other.completed_value()
    );
    reset();
}
