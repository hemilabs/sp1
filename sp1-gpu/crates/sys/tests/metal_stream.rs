//! H1b: streams, events and host callbacks on Metal (PLAN section 6 W1, section 3.1).
//!
//! Run under `gpu-run --light` (each test allocates at most a few MiB of shared buffers). The
//! `#[ignore]` tests `measure_stream_patterns` and `measure_command_buffer_boundaries` take the
//! H1b note's measurements; run them with `--ignored --nocapture --test-threads=1` on a quiet
//! machine. Failures are sticky for the whole process, so the tests that inject them live in
//! `metal_stream_fault.rs`.
#![cfg(all(target_os = "macos", metal_backend))]

mod metal_stream_common;

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use metal::Buffer;
use metal_stream_common::*;
use sp1_gpu_sys::metal::event::Event;
use sp1_gpu_sys::metal::status::{self, NOT_READY, SUCCESS};
use sp1_gpu_sys::metal::stream::{
    into_handle, stream_from_handle, Stream, StreamConfig, MAX_IN_FLIGHT,
};
use sp1_gpu_sys::runtime::{
    cuda_event_create, cuda_event_create_timing, cuda_event_destroy, cuda_event_elapsed_time,
    cuda_event_query, cuda_event_record, cuda_event_synchronize, cuda_launch_host_function,
    cuda_stream_create, cuda_stream_destroy, cuda_stream_query, cuda_stream_synchronize,
    cuda_stream_wait_event, CudaEventHandle, CudaRustError, CudaStreamHandle,
};

const N: u32 = 1 << 16;
/// About 1 ms per slow dispatch of N threads on the M5 Max (measured in `slow_kernel_is_slow`).
const ITERS: u32 = 20_000;

fn ok(e: CudaRustError) {
    assert!(e == SUCCESS, "expected success, got {:?}", status::message(e));
}

fn config() -> StreamConfig {
    StreamConfig { order_command_buffers: true, fence_encoders: true }
}

fn new_stream() -> CudaStreamHandle {
    let mut s = CudaStreamHandle(std::ptr::null_mut());
    ok(unsafe { cuda_stream_create(&mut s) });
    assert!(!s.0.is_null());
    s
}

fn new_event(timing: bool) -> CudaEventHandle {
    let mut e = CudaEventHandle(std::ptr::null_mut());
    ok(unsafe {
        if timing {
            cuda_event_create_timing(&mut e)
        } else {
            cuda_event_create(&mut e)
        }
    });
    assert!(!e.0.is_null());
    e
}

#[test]
fn default_config_is_ordered() {
    assert_eq!(StreamConfig::default(), config());
}

#[test]
fn status_codes_are_distinct() {
    assert!(
        SUCCESS != NOT_READY
            && SUCCESS != status::OUT_OF_MEMORY
            && NOT_READY != status::OUT_OF_MEMORY
    );
    assert_eq!(status::message(SUCCESS), None);
    let e = status::error_owned("boom".into());
    assert_eq!(status::message(e).as_deref(), Some("boom"));
}

#[test]
fn abi_create_query_synchronize_destroy() {
    unsafe {
        let s = new_stream();
        ok(cuda_stream_query(s));
        ok(cuda_stream_synchronize(s));
        let e = new_event(false);
        // Never recorded: complete, and a wait on it is a no-op.
        ok(cuda_event_query(e));
        ok(cuda_event_synchronize(e));
        ok(cuda_stream_wait_event(s, e));
        ok(cuda_event_record(e, s));
        ok(cuda_event_synchronize(e));
        ok(cuda_event_query(e));
        ok(cuda_event_destroy(e));
        ok(cuda_stream_destroy(s));
        // The default stream (null handle) works and is never destroyed.
        let d = CudaStreamHandle(std::ptr::null_mut());
        ok(cuda_stream_query(d));
        ok(cuda_stream_synchronize(d));
        ok(cuda_stream_destroy(d));
        ok(cuda_stream_query(d));
        // Null arguments are errors with a message, not crashes.
        for err in [
            cuda_stream_create(std::ptr::null_mut()),
            cuda_event_create(std::ptr::null_mut()),
            cuda_event_query(CudaEventHandle(std::ptr::null_mut())),
            cuda_launch_host_function(d, None, std::ptr::null()),
        ] {
            assert!(err != SUCCESS && status::message(err).is_some());
        }
    }
}

#[test]
fn slow_kernel_is_slow() {
    // Guards the ordering tests: they only mean something if one slow dispatch takes long enough
    // for a misordered reader to overtake it.
    let s = Stream::new(StreamConfig::default());
    let a = buffer(N as usize, 0);
    launch(&s, &kernels().slow_write, slow(&a, N, ITERS, 7), &[&a]);
    s.synchronize().must();
    let t = Instant::now();
    for i in 0..5 {
        launch(&s, &kernels().slow_write, slow(&a, N, ITERS, 8 + i), &[&a]);
    }
    s.synchronize().must();
    let per = t.elapsed().as_secs_f64() * 1e3 / 5.0;
    eprintln!("slow dispatch: {per:.3} ms");
    assert!(per > 0.2, "slow dispatch only {per:.3} ms");
    assert_eq!(mismatches(&a, N as usize, 12), 0);
}

/// Writer then reader in two command buffers of one stream, `rounds` times; returns the stale
/// reads.
fn stale_reads_across_command_buffers(cfg: StreamConfig, rounds: u32) -> usize {
    let s = Stream::new(cfg);
    let (a, b) = (buffer(N as usize, 0), buffer(N as usize, 0));
    let mut bad = 0;
    for r in 1..=rounds {
        launch(&s, &kernels().slow_write, slow(&a, N, ITERS, r), &[&a]);
        s.flush().must();
        launch(&s, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
        s.synchronize().must();
        bad += mismatches(&b, N as usize, r);
    }
    bad
}

#[test]
fn stream_order_across_command_buffers() {
    assert_eq!(stale_reads_across_command_buffers(config(), 30), 0);
}

/// Writer (compute), blit copy, reader (compute) in one command buffer; returns the stale reads.
fn stale_reads_across_encoders(cfg: StreamConfig, rounds: u32) -> usize {
    let s = Stream::new(cfg);
    let (a, c, b) = (buffer(N as usize, 0), buffer(N as usize, 0), buffer(N as usize, 0));
    let mut bad = 0;
    for r in 1..=rounds {
        launch(&s, &kernels().slow_write, slow(&a, N, ITERS, r), &[&a]);
        s.encode_blit(|enc| enc.copy_from_buffer(&a, 0, &c, 0, a.length())).must();
        launch(&s, &kernels().copy, copy(&c, &b, N), &[&c, &b]);
        s.synchronize().must();
        bad += mismatches(&b, N as usize, r);
    }
    bad
}

#[test]
fn stream_order_across_encoders() {
    assert_eq!(stale_reads_across_encoders(config(), 30), 0);
}

/// The two probes with the explicit ordering switched off: how Metal behaves on its own with
/// untracked buffers (informational; the H1b note records the counts).
#[test]
fn probe_order_without_explicit_sync() {
    let off = StreamConfig { order_command_buffers: false, fence_encoders: false };
    let cbs = stale_reads_across_command_buffers(off, 30);
    let encs = stale_reads_across_encoders(off, 30);
    eprintln!("probe without explicit order: {cbs} stale reads across command buffers, {encs} across encoders (30 rounds x {N})");
}

/// Writer on `a_stream`, event, reader on `b_stream`; returns the stale reads.
fn stale_reads_across_streams(rounds: u32, wait: bool) -> usize {
    let (sa, sb) = (Stream::new(config()), Stream::new(config()));
    let (a, b) = (buffer(N as usize, 0), buffer(N as usize, 0));
    let e = Event::new(false);
    let mut bad = 0;
    for r in 1..=rounds {
        launch(&sa, &kernels().slow_write, slow(&a, N, ITERS, r), &[&a]);
        e.record(&sa).must();
        if wait {
            e.make_wait(&sb).must();
        }
        launch(&sb, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
        sb.synchronize().must();
        bad += mismatches(&b, N as usize, r);
        sa.synchronize().must();
    }
    bad
}

#[test]
fn cross_stream_event_ordering() {
    assert_eq!(stale_reads_across_streams(30, true), 0);
}

#[test]
fn probe_cross_stream_without_wait() {
    // Positive control: without the event wait, the reader on the other stream can overtake the
    // writer. Informational (it shows that the ordering test can fail), not asserted.
    let bad = stale_reads_across_streams(30, false);
    eprintln!("control: {bad} stale reads without the event wait (30 rounds x {N})");
}

/// The shape of `TaskScope`'s H2D path (`cuda/src/task.rs:544-614`): main records, aux waits,
/// aux copies, aux records, main waits and consumes; repeated with fresh values.
#[test]
fn task_shape_main_aux_round_trip() {
    let (main, aux) = (Stream::new(config()), Stream::new(config()));
    let (src, staged, out) = (buffer(N as usize, 0), buffer(N as usize, 0), buffer(N as usize, 0));
    let (alloc_done, copy_done) = (Event::new(false), Event::new(false));
    for r in 1..=20u32 {
        // "alloc" on main: a slow kernel fills `src`.
        launch(&main, &kernels().slow_write, slow(&src, N, ITERS, r), &[&src]);
        alloc_done.record(&main).must();
        alloc_done.make_wait(&aux).must();
        aux.encode_blit(|enc| enc.copy_from_buffer(&src, 0, &staged, 0, src.length())).must();
        copy_done.record(&aux).must();
        copy_done.make_wait(&main).must();
        launch(&main, &kernels().copy, copy(&staged, &out, N), &[&staged, &out]);
        main.synchronize().must();
        assert_eq!(mismatches(&out, N as usize, r), 0, "round {r}");
    }
}

/// An event re-recorded later: a wait uses the record current at the time of the wait call.
#[test]
fn wait_uses_latest_record() {
    let (sa, sb) = (Stream::new(StreamConfig::default()), Stream::new(StreamConfig::default()));
    let (a, b) = (buffer(N as usize, 0), buffer(N as usize, 0));
    let e = Event::new(false);
    launch(&sa, &kernels().slow_write, slow(&a, N, 10, 1), &[&a]);
    e.record(&sa).must();
    launch(&sa, &kernels().slow_write, slow(&a, N, ITERS, 2), &[&a]);
    e.record(&sa).must();
    e.make_wait(&sb).must();
    launch(&sb, &kernels().copy, copy(&a, &b, N), &[&a, &b]);
    sb.synchronize().must();
    assert_eq!(mismatches(&b, N as usize, 2), 0);
}

#[test]
fn query_and_event_query_report_not_ready() {
    let s = Stream::new(StreamConfig::default());
    let a = buffer(N as usize, 0);
    for i in 0..20 {
        launch(&s, &kernels().slow_write, slow(&a, N, ITERS, i), &[&a]);
    }
    let e = Event::new(false);
    e.record(&s).must();
    // 20 slow dispatches take well over the time of these calls.
    assert!(s.query() == NOT_READY);
    assert!(e.query() == NOT_READY);
    e.synchronize().must();
    assert!(e.query() == SUCCESS);
    assert!(s.query() == SUCCESS);
    assert_eq!(mismatches(&a, N as usize, 19), 0);
}

// ---- host callbacks -------------------------------------------------------------------------

struct CallbackLog {
    /// Callback index, the value of a[0] it saw, in run order.
    seen: Mutex<Vec<(u32, u32)>>,
    host_value: Buffer,
}

struct CallbackArg {
    log: Arc<CallbackLog>,
    index: u32,
    a: Buffer,
}

unsafe extern "C" fn record_callback(data: *mut c_void) {
    let arg = unsafe { Box::from_raw(data as *mut CallbackArg) };
    let seen_a = read(&arg.a, N as usize);
    // Every entry must already hold this round's value.
    let all = if seen_a.iter().all(|&v| v == seen_a[0]) { seen_a[0] } else { u32::MAX };
    arg.log.seen.lock().unwrap().push((arg.index, all));
    // The next kernel on the stream must see this CPU write (the host gate).
    fill(&arg.log.host_value, 1000 + arg.index);
}

#[test]
fn host_callbacks_run_in_order_after_the_work_and_gate_later_work() {
    let s = Stream::new(config());
    let (a, out) = (buffer(N as usize, 0), buffer(N as usize, 0));
    let log =
        Arc::new(CallbackLog { seen: Mutex::new(Vec::new()), host_value: buffer(N as usize, 0) });
    const ROUNDS: u32 = 40;
    for r in 1..=ROUNDS {
        launch(&s, &kernels().slow_write, slow(&a, N, ITERS / 4, r), &[&a]);
        let arg = Box::new(CallbackArg { log: Arc::clone(&log), index: r, a: a.clone() });
        s.launch_host_function(record_callback, Box::into_raw(arg) as *mut c_void).must();
        // Reads what the callback wrote; it must not start before the callback returned.
        launch(&s, &kernels().copy, copy(&log.host_value, &out, N), &[&log.host_value, &out]);
        s.synchronize().must();
        assert_eq!(mismatches(&out, N as usize, 1000 + r), 0, "round {r}");
    }
    let seen = log.seen.lock().unwrap().clone();
    let want: Vec<(u32, u32)> = (1..=ROUNDS).map(|r| (r, r)).collect();
    assert_eq!(seen, want);
}

static COUNTER: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn count_callback(data: *mut c_void) {
    let want = data as usize as u32;
    // In launch order: callback k runs when exactly k-1 have run.
    let before = COUNTER.fetch_add(1, Ordering::SeqCst);
    assert_eq!(before + 1, want, "callbacks out of order");
}

#[test]
fn many_callbacks_without_gpu_work_and_query_waits_for_them() {
    let s = new_stream();
    COUNTER.store(0, Ordering::SeqCst);
    for k in 1..=2000usize {
        ok(unsafe { cuda_launch_host_function(s, Some(count_callback), k as *const c_void) });
    }
    // The stream is not done until every callback has run.
    while unsafe { cuda_stream_query(s) } == NOT_READY {
        std::thread::yield_now();
    }
    assert_eq!(COUNTER.load(Ordering::SeqCst), 2000);
    ok(unsafe { cuda_stream_destroy(s) });
}

/// cudart's `StreamCallbackFuture` protocol (`cuda/src/stream.rs:200-300`), replayed on the ABI:
/// leak an `Arc` into the callback, poll `cuda_stream_query` until the callback has run or the
/// stream reports done, and require the callback to run exactly once.
#[test]
fn cudart_callback_future_protocol() {
    struct Shared {
        done: Mutex<bool>,
        calls: AtomicUsize,
    }
    unsafe extern "C" fn waker(data: *mut c_void) {
        let shared = unsafe { Arc::from_raw(data as *const Shared) };
        shared.calls.fetch_add(1, Ordering::SeqCst);
        *shared.done.lock().unwrap() = true;
    }
    let s = new_stream();
    let stream = unsafe { stream_from_handle(s) };
    let a = buffer(N as usize, 0);
    let mut shareds = Vec::new();
    for r in 0..200u32 {
        launch(&stream, &kernels().slow_write, slow(&a, N, 200, r), &[&a]);
        let shared = Arc::new(Shared { done: Mutex::new(false), calls: AtomicUsize::new(0) });
        let ptr = Arc::into_raw(Arc::clone(&shared)) as *const c_void;
        ok(unsafe { cuda_launch_host_function(s, Some(waker), ptr) });
        // poll(): done, or query says the stream is idle.
        loop {
            if *shared.done.lock().unwrap() {
                break;
            }
            match unsafe { cuda_stream_query(s) } {
                e if e == SUCCESS => break,
                e if e == NOT_READY => std::thread::sleep(Duration::from_micros(20)),
                e => panic!("query error {:?}", status::message(e)),
            }
        }
        assert_eq!(read(&a, 1)[0], r, "future resolved before the GPU work was done");
        shareds.push(shared);
    }
    ok(unsafe { cuda_stream_synchronize(s) });
    for (i, sh) in shareds.iter().enumerate() {
        assert_eq!(sh.calls.load(Ordering::SeqCst), 1, "callback {i}");
        assert_eq!(Arc::strong_count(sh), 1, "callback {i} leaked its Arc");
    }
    drop(stream);
    ok(unsafe { cuda_stream_destroy(s) });
}

/// A stream that enqueues far ahead of its host callbacks: each aux command buffer waits for the
/// callback before it, so aux soon has more than the 64 command buffers a Metal queue allows in
/// flight, and the enqueuing thread blocks in Metal while it holds the stream's lock. The
/// callback thread must still make progress (it once waited for that lock: a deadlock that the
/// GPU watchdog ended with a timeout error after 5 s).
#[test]
fn enqueue_far_ahead_of_callbacks_does_not_deadlock() {
    let (main, aux) = (Stream::new(StreamConfig::default()), Stream::new(StreamConfig::default()));
    let e = Event::new(false);
    let a = buffer(256, 0);
    let t = Instant::now();
    for i in 0..3000 {
        launch(&main, &kernels().slow_write, slow(&a, 256, 1, i), &[&a]);
        e.record(&main).must();
        e.make_wait(&aux).must();
        aux.launch_host_function(noop_callback, std::ptr::null_mut()).must();
    }
    main.synchronize().must();
    aux.synchronize().must();
    eprintln!("3000 records, waits and callbacks: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
}

static CALLBACK_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" fn locking_callback(_: *mut c_void) {
    drop(CALLBACK_LOCK.lock().unwrap());
}

/// cudart's `StreamCallbackFuture::poll` calls `query` while it holds the mutex its callback
/// takes. Meanwhile another thread enqueues far more than 64 command buffers behind the
/// callback (timing records, one command buffer each). The enqueuer must not hold the stream's
/// lock while Metal blocks it in `commandBuffer`, or `query` waits for it, the callback never
/// runs, and the GPU watchdog fails the gated command buffer after 5 s (fix round 2; the
/// reviewer's probe `review_spec_deadlock.rs`).
#[test]
fn query_under_the_callbacks_lock_while_enqueuing_far_ahead() {
    let s = Stream::new(config());
    let guard = CALLBACK_LOCK.lock().unwrap();
    s.launch_host_function(locking_callback, std::ptr::null_mut()).must();
    let enqueuer = {
        let s = Arc::clone(&s);
        std::thread::spawn(move || {
            let e = Event::new(true);
            for _ in 0..200 {
                e.record(&s).must();
            }
        })
    };
    std::thread::sleep(Duration::from_millis(300));
    let t = Instant::now();
    let q = s.query();
    let query_ms = t.elapsed().as_secs_f64() * 1e3;
    drop(guard);
    enqueuer.join().unwrap();
    s.synchronize().must();
    assert!(q == NOT_READY, "query returned {:?}", status::message(q));
    assert!(query_ms < 100.0, "query took {query_ms:.1} ms");
    eprintln!("query behind a blocked enqueuer took {query_ms:.3} ms");
}

/// Dropped streams with work in flight are tracked until it completes; each drop prunes the
/// completed ones, so the list does not grow between host waits. It waits for the dropped work
/// rather than for a fixed time, so a contended GPU only makes it slower (review round 3), and
/// it drops 300 busy streams, not thousands, which under contention pushed other tests' gated
/// command buffers past the GPU watchdog (the H1b note, known limits).
#[test]
fn orphans_are_pruned_when_streams_drop() {
    let a = buffer(256, 0);
    for i in 0..300 {
        let s = Stream::new(StreamConfig::default());
        launch(&s, &kernels().slow_write, slow(&a, 256, 1, i), &[&a]);
        drop(s);
    }
    // Each round drops one more busy stream, which prunes the completed orphans.
    let pruned = wait_until(Duration::from_secs(30), || {
        let s = Stream::new(StreamConfig::default());
        launch(&s, &kernels().slow_write, slow(&a, 256, 1, 0), &[&a]);
        drop(s);
        std::thread::sleep(Duration::from_millis(5));
        sp1_gpu_sys::metal::stream::orphan_count() < 50
    });
    let n = sp1_gpu_sys::metal::stream::orphan_count();
    // Other tests in this binary drop busy streams too; without pruning this would be ~300.
    assert!(pruned, "{n} orphans left 30 s after 300 dropped streams");
}

/// Runs `f` on a thread and fails the test if it has not returned within `limit`, so that a
/// hang inside Metal's `commandBuffer` is reported instead of stalling the test binary.
fn within<R: Send + 'static>(
    limit: Duration,
    what: &str,
    f: impl FnOnce() -> R + Send + 'static,
) -> R {
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let r = f();
        let _ = tx.send(());
        r
    });
    assert!(rx.recv_timeout(limit).is_ok(), "{what}: no return within {limit:?} (hung)");
    worker.join().unwrap()
}

/// More streams than a Metal queue has command-buffer slots (64), and more than cudart's default
/// pool creates (64 tasks with a main and an H2D stream each), each holding an open command
/// buffer at once. With a queue shared by all streams the 65th stream hung in `commandBuffer`
/// for good (review round 3, probe `q4`); the shared mode was removed in fix round 4, and this
/// guards the only remaining mode. Run from one thread, then from 8 threads at once.
#[test]
fn more_than_64_streams_with_open_command_buffers() {
    const STREAMS: u32 = 160;
    let ms = within(Duration::from_secs(60), "one thread", || {
        let t = Instant::now();
        let bufs: Vec<_> = (0..STREAMS).map(|_| buffer(256, 0)).collect();
        let streams: Vec<_> = (0..STREAMS).map(|_| Stream::new(config())).collect();
        for (i, (s, b)) in streams.iter().zip(&bufs).enumerate() {
            launch(s, &kernels().slow_write, slow(b, 256, 1, i as u32 + 1), &[b]);
        }
        for s in &streams {
            s.synchronize().must();
        }
        for (i, b) in bufs.iter().enumerate() {
            assert_eq!(mismatches(b, 256, i as u32 + 1), 0, "stream {i}");
        }
        t.elapsed().as_secs_f64() * 1e3
    });
    eprintln!("{STREAMS} streams with an open command buffer each, one thread: {ms:.1} ms");
    let ms = within(Duration::from_secs(60), "8 threads", || {
        let t = Instant::now();
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let workers: Vec<_> = (0..8u32)
            .map(|w| {
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let bufs: Vec<_> = (0..STREAMS / 8).map(|_| buffer(256, 0)).collect();
                    let streams: Vec<_> = (0..STREAMS / 8).map(|_| Stream::new(config())).collect();
                    for (i, (s, b)) in streams.iter().zip(&bufs).enumerate() {
                        launch(s, &kernels().slow_write, slow(b, 256, 1, w * 100 + i as u32), &[b]);
                    }
                    // Every thread holds its streams' open command buffers before any commits.
                    barrier.wait();
                    for s in &streams {
                        s.synchronize().must();
                    }
                    for (i, b) in bufs.iter().enumerate() {
                        assert_eq!(
                            mismatches(b, 256, w * 100 + i as u32),
                            0,
                            "thread {w} stream {i}"
                        );
                    }
                })
            })
            .collect();
        workers.into_iter().for_each(|w| w.join().unwrap());
        t.elapsed().as_secs_f64() * 1e3
    });
    eprintln!("{STREAMS} streams with an open command buffer each, 8 threads: {ms:.1} ms");
}

static BUDGET_LOCK: Mutex<()> = Mutex::new(());

unsafe extern "C" fn budget_callback(_: *mut c_void) {
    drop(BUDGET_LOCK.lock().unwrap());
}

/// Many threads racing on one stream whose command buffers pile up behind a host callback:
/// the stream never holds more than `MAX_IN_FLIGHT` of its queue's 64 slots, counting the
/// command buffers racing threads are creating (review round 3: 48 in flight plus a spare per
/// racing thread could pass 64). So the queue keeps `64 - MAX_IN_FLIGHT` slots free, which the
/// test takes with raw `commandBuffer` calls that must not block.
#[test]
fn racing_threads_stay_within_the_command_buffer_budget() {
    const THREADS: usize = 64;
    let s = Stream::new(config());
    let guard = BUDGET_LOCK.lock().unwrap();
    s.launch_host_function(budget_callback, std::ptr::null_mut()).must();
    let racers: Vec<_> = (0..THREADS)
        .map(|_| {
            let s = Arc::clone(&s);
            std::thread::spawn(move || {
                // Timing records: one command buffer each, all gated on the callback.
                let e = Event::new(true);
                for _ in 0..4 {
                    e.record(&s).must();
                }
            })
        })
        .collect();
    // Let the racers reach the budget (at most 256 records, so it is reached).
    std::thread::sleep(Duration::from_millis(300));
    let queue = s.queue().to_owned();
    let free = 64 - MAX_IN_FLIGHT;
    let probe = std::thread::spawn(move || {
        metal::objc::rc::autoreleasepool(|| {
            (0..free).map(|_| queue.new_command_buffer().to_owned()).collect::<Vec<_>>()
        })
    });
    let t = Instant::now();
    while !probe.is_finished() && t.elapsed() < Duration::from_millis(1000) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let blocked = !probe.is_finished();
    // Unblock either way: the callback returns, the gated command buffers run, slots free up.
    drop(guard);
    let raw = probe.join().unwrap();
    racers.into_iter().for_each(|r| r.join().unwrap());
    drop(raw);
    s.synchronize().must();
    assert!(!blocked, "the stream held more than {MAX_IN_FLIGHT} of its queue's 64 slots");
}

static DESTROY_RAN: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn destroy_callback(_: *mut c_void) {
    DESTROY_RAN.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn destroy_with_pending_work_and_callbacks() {
    DESTROY_RAN.store(0, Ordering::SeqCst);
    let s = new_stream();
    let weak = Arc::downgrade(&unsafe { stream_from_handle(s) });
    let a = buffer(N as usize, 0);
    let stream = unsafe { stream_from_handle(s) };
    for i in 0..10 {
        launch(&stream, &kernels().slow_write, slow(&a, N, ITERS, i), &[&a]);
        ok(unsafe { cuda_launch_host_function(s, Some(destroy_callback), std::ptr::null()) });
    }
    drop(stream);
    ok(unsafe { cuda_stream_destroy(s) });
    // As on CUDA, the work and the callbacks still run, and then the stream (with its callback
    // thread) goes away.
    assert!(wait_until(Duration::from_secs(10), || DESTROY_RAN.load(Ordering::SeqCst) == 10));
    assert!(wait_until(Duration::from_secs(10), || weak.upgrade().is_none()), "stream leaked");
    assert_eq!(mismatches(&a, N as usize, 9), 0);
}

unsafe extern "C" fn noop_callback(_: *mut c_void) {}

#[test]
fn create_and_destroy_many_streams_and_events() {
    unsafe {
        for _ in 0..500 {
            let s = new_stream();
            let e = new_event(false);
            ok(cuda_event_record(e, s));
            ok(cuda_launch_host_function(s, Some(noop_callback), std::ptr::null()));
            ok(cuda_stream_wait_event(s, e));
            ok(cuda_event_destroy(e));
            ok(cuda_stream_destroy(s));
        }
    }
}

static CONCURRENT_CALLBACKS: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn concurrent_callback(_: *mut c_void) {
    CONCURRENT_CALLBACKS.fetch_add(1, Ordering::SeqCst);
}

/// cudart shares a stream between tokio worker threads: launches, records, waits, callbacks and
/// queries from several threads at once on one stream (plus a second stream per thread).
#[test]
fn one_stream_used_from_many_threads() {
    CONCURRENT_CALLBACKS.store(0, Ordering::SeqCst);
    let shared = Stream::new(StreamConfig::default());
    const THREADS: u32 = 4;
    const ROUNDS: u32 = 100;
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let shared = Arc::clone(&shared);
            scope.spawn(move || {
                let own = Stream::new(StreamConfig::default());
                let (a, b) = (buffer(4096, 0), buffer(4096, 0));
                let e = Event::new(false);
                for r in 1..=ROUNDS {
                    let tag = t * 1000 + r;
                    launch(&shared, &kernels().slow_write, slow(&a, 4096, 50, tag), &[&a]);
                    e.record(&shared).must();
                    e.make_wait(&own).must();
                    launch(&own, &kernels().copy, copy(&a, &b, 4096), &[&a, &b]);
                    shared.launch_host_function(concurrent_callback, std::ptr::null_mut()).must();
                    let _ = shared.query();
                    own.synchronize().must();
                    assert_eq!(mismatches(&b, 4096, tag), 0, "thread {t} round {r}");
                }
            });
        }
    });
    shared.synchronize().must();
    assert_eq!(CONCURRENT_CALLBACKS.load(Ordering::SeqCst), THREADS * ROUNDS);
    eprintln!(
        "device currentAllocatedSize after the concurrent test: {:.1} MiB",
        sp1_gpu_sys::metal::stream::device().current_allocated_size() as f64 / (1 << 20) as f64
    );
}

// ---- timing ---------------------------------------------------------------------------------

#[test]
fn timing_events_measure_gpu_time() {
    unsafe {
        let s = new_stream();
        let stream = stream_from_handle(s);
        let (start, end, plain) = (new_event(true), new_event(true), new_event(false));
        let a = buffer(N as usize, 0);
        ok(cuda_event_record(start, s));
        let t = Instant::now();
        for i in 0..10 {
            launch(&stream, &kernels().slow_write, slow(&a, N, ITERS, i), &[&a]);
        }
        ok(cuda_event_record(end, s));
        let mut ms = 0f32;
        // Probably not done yet.
        let early = cuda_event_elapsed_time(&mut ms, start, end);
        assert!(early == SUCCESS || early == NOT_READY);
        ok(cuda_event_synchronize(end));
        let wall = t.elapsed().as_secs_f64() * 1e3;
        ok(cuda_event_elapsed_time(&mut ms, start, end));
        eprintln!("10 slow dispatches: event elapsed {ms:.3} ms, host wall {wall:.3} ms");
        assert!(ms > 0.0 && (ms as f64) <= wall + 0.5, "elapsed {ms} ms, wall {wall} ms");
        // A non-timing event is an error, as with cudaEventDisableTiming.
        ok(cuda_event_record(plain, s));
        ok(cuda_event_synchronize(plain));
        let e = cuda_event_elapsed_time(&mut ms, start, plain);
        assert!(e != SUCCESS && e != NOT_READY);
        drop(stream);
        for ev in [start, end, plain] {
            ok(cuda_event_destroy(ev));
        }
        ok(cuda_stream_destroy(s));
    }
}

// ---- lifecycle ------------------------------------------------------------------------------

static DROP_CALLBACKS: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn drop_callback(_: *mut c_void) {
    std::thread::sleep(Duration::from_millis(5));
    DROP_CALLBACKS.fetch_add(1, Ordering::SeqCst);
}

/// A stream used through the Rust API and dropped without `destroy` (as H1a, H1c and H1e may do):
/// its open work is committed, its pending callbacks still run, and then the stream and its
/// callback thread are released.
#[test]
fn drop_without_destroy_runs_pending_work_and_releases_the_stream() {
    DROP_CALLBACKS.store(0, Ordering::SeqCst);
    let s = Stream::new(StreamConfig::default());
    let weak = Arc::downgrade(&s);
    let a = buffer(N as usize, 0);
    for i in 1..=5 {
        launch(&s, &kernels().slow_write, slow(&a, N, ITERS, i), &[&a]);
        s.launch_host_function(drop_callback, std::ptr::null_mut()).must();
    }
    // Left open: the drop commits it.
    launch(&s, &kernels().slow_write, slow(&a, N, ITERS, 6), &[&a]);
    drop(s);
    assert!(wait_until(Duration::from_secs(10), || DROP_CALLBACKS.load(Ordering::SeqCst) == 5));
    assert!(wait_until(Duration::from_secs(10), || weak.upgrade().is_none()), "stream leaked");
    assert!(wait_until(Duration::from_secs(10), || mismatches(&a, N as usize, 6) == 0));
}

/// The callback thread exits when idle and comes back for the next callback.
#[test]
fn callback_thread_exits_when_idle_and_restarts() {
    let s = Stream::new(StreamConfig::default());
    let flag = AtomicU32::new(0);
    for round in 0..2 {
        flag.store(0, Ordering::SeqCst);
        s.launch_host_function(flag_callback, &flag as *const AtomicU32 as *mut c_void).must();
        s.synchronize().must();
        assert_eq!(flag.load(Ordering::SeqCst), 1, "round {round}");
        // Longer than the thread's idle timeout (1 s).
        std::thread::sleep(Duration::from_millis(1300));
    }
    let weak = Arc::downgrade(&s);
    drop(s);
    // An idle callback thread holds the stream for a moment while it checks for a last job, so
    // a loaded machine can see it alive briefly after the drop (review round 4 contention runs).
    assert!(wait_until(Duration::from_secs(10), || weak.strong_count() == 0), "stream leaked");
}

static SLOW_CALLBACK_DONE: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn slow_callback(_: *mut c_void) {
    std::thread::sleep(Duration::from_millis(20));
    SLOW_CALLBACK_DONE.store(1, Ordering::SeqCst);
}

/// `pending_value` covers a host callback that is still pending, as CUDA's stream-ordered free is
/// ordered after it.
#[test]
fn pending_value_covers_a_pending_callback() {
    SLOW_CALLBACK_DONE.store(0, Ordering::SeqCst);
    let s = Stream::new(StreamConfig::default());
    let a = buffer(N as usize, 0);
    launch(&s, &kernels().slow_write, slow(&a, N, ITERS, 1), &[&a]);
    s.launch_host_function(slow_callback, std::ptr::null_mut()).must();
    let value = s.pending_value();
    s.flush().must();
    assert!(wait_until(Duration::from_secs(10), || s.completed_value() >= value));
    assert_eq!(SLOW_CALLBACK_DONE.load(Ordering::SeqCst), 1, "value reached before the callback");
    s.synchronize().must();
}

static HOOKED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Records the queue's label, which names its stream (queue addresses are reused once a queue
/// is freed, so they cannot tell queues apart).
fn record_queue(queue: &metal::CommandQueueRef) {
    HOOKED.lock().unwrap().push(queue.label().to_string());
}

/// `add_queue_hook` reaches every queue exactly once: streams created before, after, and while
/// it runs.
#[test]
fn queue_hook_reaches_every_queue_once() {
    let before = Stream::new(config());
    let streams = std::thread::scope(|scope| {
        let creators: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| (0..50).map(|_| Stream::new(config())).collect::<Vec<_>>()))
            .collect();
        std::thread::sleep(Duration::from_millis(2));
        sp1_gpu_sys::metal::stream::add_queue_hook(record_queue);
        creators.into_iter().flat_map(|c| c.join().unwrap()).collect::<Vec<_>>()
    });
    let after = Stream::new(config());
    let hooked = HOOKED.lock().unwrap().clone();
    for s in streams.iter().chain([&before, &after]) {
        let label = s.queue().label().to_string();
        let n = hooked.iter().filter(|h| **h == label).count();
        assert_eq!(n, 1, "queue {label:?} of stream {} hooked {n} times", s.id());
    }
}

// ---- handles and the default stream -------------------------------------------------------

#[test]
fn handles_round_trip() {
    let s = Stream::new(StreamConfig::default());
    let id = s.id();
    let h = into_handle(s);
    let back = unsafe { stream_from_handle(h) };
    assert_eq!(back.id(), id);
    drop(back);
    ok(unsafe { cuda_stream_destroy(h) });
    let d1 = unsafe { stream_from_handle(CudaStreamHandle(std::ptr::null_mut())) };
    assert_eq!(d1.id(), Stream::default_stream().id());
}

// ---- measurement (ignored by default) -----------------------------------------------------

unsafe extern "C" fn flag_callback(data: *mut c_void) {
    unsafe { &*(data as *const AtomicU32) }.store(1, Ordering::SeqCst);
}

/// One `TaskScope`-shaped iteration count, timed: `small` small dispatches on main, the
/// main/aux event round trip with a blit, and a callback future every 10th iteration.
fn task_pattern_ms(iters: u32, small: u32) -> f64 {
    let (main, aux) = (Stream::new(config()), Stream::new(config()));
    let (a, b, c) = (buffer(4096, 0), buffer(4096, 0), buffer(4096, 0));
    let (e1, e2) = (Event::new(false), Event::new(false));
    let flag = AtomicU32::new(0);
    let t = Instant::now();
    for i in 0..iters {
        for _ in 0..small {
            launch(&main, &kernels().slow_write, slow(&a, 4096, 4, i), &[&a]);
        }
        e1.record(&main).must();
        e1.make_wait(&aux).must();
        aux.encode_blit(|enc| enc.copy_from_buffer(&a, 0, &b, 0, a.length())).must();
        e2.record(&aux).must();
        e2.make_wait(&main).must();
        launch(&main, &kernels().copy, copy(&b, &c, 4096), &[&b, &c]);
        if i % 10 == 9 {
            flag.store(0, Ordering::SeqCst);
            main.launch_host_function(flag_callback, &flag as *const AtomicU32 as *mut c_void)
                .must();
            while flag.load(Ordering::SeqCst) == 0 {
                std::thread::yield_now();
            }
        }
    }
    main.synchronize().must();
    aux.synchronize().must();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    assert_eq!(mismatches(&c, 4096, iters - 1), 0);
    ms
}

/// Two streams with independent long work: wall time, to see whether they overlap.
fn independent_ms(per_stream: u32) -> f64 {
    let (sa, sb) = (Stream::new(config()), Stream::new(config()));
    // Few threads per dispatch, so that one dispatch leaves most of the GPU idle.
    let (a, b) = (buffer(1024, 0), buffer(1024, 0));
    let t = Instant::now();
    for i in 0..per_stream {
        launch(&sa, &kernels().slow_write, slow(&a, 1024, ITERS * 4, i), &[&a]);
        sa.flush().must();
        launch(&sb, &kernels().slow_write, slow(&b, 1024, ITERS * 4, i), &[&b]);
        sb.flush().must();
    }
    sa.synchronize().must();
    sb.synchronize().must();
    t.elapsed().as_secs_f64() * 1e3
}

/// Host callback round trip after one tiny dispatch (commit, GPU, callback thread), and
/// synchronize of one tiny command buffer, in microseconds.
fn latencies_us(n: u32) -> (f64, f64) {
    let s = Stream::new(config());
    let a = buffer(64, 0);
    let flag = AtomicU32::new(0);
    let mut cb_total = 0.0;
    for i in 0..n {
        flag.store(0, Ordering::SeqCst);
        let t = Instant::now();
        launch(&s, &kernels().slow_write, slow(&a, 64, 1, i), &[&a]);
        s.launch_host_function(flag_callback, &flag as *const AtomicU32 as *mut c_void).must();
        while flag.load(Ordering::SeqCst) == 0 {
            std::hint::spin_loop();
        }
        cb_total += t.elapsed().as_secs_f64();
        s.synchronize().must();
    }
    let mut sync_total = 0.0;
    for i in 0..n {
        launch(&s, &kernels().slow_write, slow(&a, 64, 1, i), &[&a]);
        let t = Instant::now();
        s.synchronize().must();
        sync_total += t.elapsed().as_secs_f64();
    }
    (cb_total / n as f64 * 1e6, sync_total / n as f64 * 1e6)
}

unsafe extern "C" fn sleep_callback(_: *mut c_void) {
    std::thread::sleep(Duration::from_millis(20));
}

/// Head-of-line blocking: stream A has a 20 ms host callback in flight, and its next command
/// buffer waits for it (the host gate). Returns how long 10 tiny dispatches on stream B take.
fn blocked_by_other_streams_callback_ms() -> f64 {
    let (sa, sb) = (Stream::new(config()), Stream::new(config()));
    let (a, b) = (buffer(64, 0), buffer(64, 0));
    launch(&sa, &kernels().slow_write, slow(&a, 64, 1, 1), &[&a]);
    sa.launch_host_function(sleep_callback, std::ptr::null_mut()).must();
    launch(&sa, &kernels().slow_write, slow(&a, 64, 1, 2), &[&a]);
    sa.flush().must();
    let t = Instant::now();
    for i in 0..10 {
        launch(&sb, &kernels().slow_write, slow(&b, 64, 1, i), &[&b]);
        sb.flush().must();
    }
    sb.synchronize().must();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    sa.synchronize().must();
    ms
}

#[test]
fn probe_head_of_line_blocking() {
    let ms = blocked_by_other_streams_callback_ms();
    eprintln!("probe: stream B 10 tiny dispatches took {ms:.2} ms while stream A's next command buffer waited for a 20 ms callback");
}

#[test]
#[ignore = "measurement; run explicitly on a quiet machine"]
fn measure_stream_patterns() {
    // Warm-up (pipelines, queues).
    task_pattern_ms(20, 4);
    independent_ms(4);
    latencies_us(20);
    let reps = 5;
    let (mut task, mut indep, mut cb, mut sync, mut hol) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..reps {
        task.push(task_pattern_ms(1000, 8));
        indep.push(independent_ms(40));
        let (c, s) = latencies_us(500);
        cb.push(c);
        sync.push(s);
        hol.push(blocked_by_other_streams_callback_ms());
    }
    let stats = |v: &Vec<f64>| {
        let mut s = v.clone();
        s.sort_by(f64::total_cmp);
        (s[s.len() / 2], s[0], s[s.len() - 1])
    };
    let (tm, tl, th) = stats(&task);
    let (im, il, ih) = stats(&indep);
    let (cm, cl, ch) = stats(&cb);
    let (sm, sl, sh) = stats(&sync);
    let (hm, hl, hh) = stats(&hol);
    eprintln!("MEASURE per-stream queues: task pattern 1000 iters median {tm:.1} ms [{tl:.1}, {th:.1}]; two independent streams 40+40 slow dispatches median {im:.1} ms [{il:.1}, {ih:.1}]; tiny dispatch + callback round trip median {cm:.1} us [{cl:.1}, {ch:.1}]; tiny sync median {sm:.1} us [{sl:.1}, {sh:.1}]; other stream behind a 20 ms callback median {hm:.2} ms [{hl:.2}, {hh:.2}] ({reps} reps)");
    // Reference: the same 80 slow dispatches on one stream.
    let s = Stream::new(config());
    let a = buffer(1024, 0);
    let t = Instant::now();
    for i in 0..80 {
        launch(&s, &kernels().slow_write, slow(&a, 1024, ITERS * 4, i), &[&a]);
        s.flush().must();
    }
    s.synchronize().must();
    eprintln!("MEASURE one stream 80 slow dispatches: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
}

/// Tiny command buffers, one dispatch each, committed one after another on one stream: the cost
/// of a command-buffer boundary, with the order wait on and off, in microseconds per command
/// buffer.
fn per_command_buffer_us(order: bool, n: u32) -> f64 {
    let s = Stream::new(StreamConfig { order_command_buffers: order, fence_encoders: true });
    let a = buffer(64, 0);
    let t = Instant::now();
    for i in 0..n {
        launch(&s, &kernels().slow_write, slow(&a, 64, 1, i), &[&a]);
        s.flush().must();
    }
    s.synchronize().must();
    t.elapsed().as_secs_f64() * 1e6 / n as f64
}

/// The H2D shape of `TaskScope` (`cuda/src/task.rs:544-600`): main records, aux waits and
/// copies, aux records, main waits; microseconds per iteration.
fn h2d_pattern_us(iters: u32) -> f64 {
    let (main, aux) = (Stream::new(StreamConfig::default()), Stream::new(StreamConfig::default()));
    let (a, b) = (buffer(1024, 0), buffer(1024, 0));
    let (e1, e2) = (Event::new(false), Event::new(false));
    let t = Instant::now();
    for i in 0..iters {
        launch(&main, &kernels().slow_write, slow(&a, 1024, 1, i), &[&a]);
        e1.record(&main).must();
        e1.make_wait(&aux).must();
        aux.encode_blit(|enc| enc.copy_from_buffer(&a, 0, &b, 0, a.length())).must();
        e2.record(&aux).must();
        e2.make_wait(&main).must();
    }
    main.synchronize().must();
    aux.synchronize().must();
    assert_eq!(mismatches(&b, 1024, iters - 1), 0);
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

#[test]
#[ignore = "measurement; run explicitly on a quiet machine"]
fn measure_command_buffer_boundaries() {
    per_command_buffer_us(true, 200);
    per_command_buffer_us(false, 200);
    h2d_pattern_us(100);
    let mut on = Vec::new();
    let mut off = Vec::new();
    let mut h2d = Vec::new();
    for _ in 0..5 {
        on.push(per_command_buffer_us(true, 2000));
        off.push(per_command_buffer_us(false, 2000));
        h2d.push(h2d_pattern_us(1000));
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[0], v[v.len() - 1])
    };
    let (om, ol, oh) = median(&mut on);
    let (fm, fl, fh) = median(&mut off);
    let (hm, hl, hh) = median(&mut h2d);
    eprintln!("MEASURE per command buffer: order on median {om:.2} us [{ol:.2}, {oh:.2}], order off median {fm:.2} us [{fl:.2}, {fh:.2}] (2000 tiny command buffers, 5 reps)");
    eprintln!(
        "MEASURE H2D pattern: median {hm:.1} us/iter [{hl:.1}, {hh:.1}] (1000 iters, 5 reps)"
    );
}

// ---- Metal's command buffer limit (probe, ignored by default) ------------------------------

/// Whether `newCommandBuffer` on `queue` returns within 300 ms; while it does not, `unblock`
/// runs, and the result is reported after it returns.
fn creation_blocks(queue: &metal::CommandQueue, unblock: impl FnOnce()) -> bool {
    let q = queue.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || {
        let cb = objc_pool(|| q.new_command_buffer().to_owned());
        tx.send(()).unwrap();
        drop(cb);
    });
    let blocked = rx.recv_timeout(Duration::from_millis(300)).is_err();
    unblock();
    t.join().unwrap();
    blocked
}

fn objc_pool<R>(f: impl FnOnce() -> R) -> R {
    metal::objc::rc::autoreleasepool(f)
}

/// Which command buffers count toward a queue's limit of 64 (`maxCommandBufferCount`): the
/// stream layer keeps its own count below it, and must know what Metal counts.
#[test]
#[ignore]
fn probe_command_buffer_limit() {
    let dev = sp1_gpu_sys::metal::stream::device();
    // Committed and not complete: counted.
    let q = dev.new_command_queue();
    let gate = dev.new_shared_event();
    let pending: Vec<_> = (0..64)
        .map(|_| {
            let cb = objc_pool(|| q.new_command_buffer().to_owned());
            cb.encode_wait_for_event(&gate, 1);
            cb.commit();
            cb
        })
        .collect();
    let blocked = creation_blocks(&q, || gate.set_signaled_value(1));
    pending.iter().for_each(|cb| cb.wait_until_completed());
    eprintln!("64 committed, waiting for an event: 65th blocks = {blocked}");
    // Completed and still referenced.
    let blocked = creation_blocks(&q, || ());
    eprintln!("64 completed, still referenced: 65th blocks = {blocked}");
    drop(pending);
    // Created, not committed, still referenced; then released.
    let q = dev.new_command_queue();
    let open: Vec<_> = (0..64).map(|_| objc_pool(|| q.new_command_buffer().to_owned())).collect();
    let mut open = Some(open);
    let blocked = creation_blocks(&q, || drop(open.take()));
    eprintln!("64 created, not committed: 65th blocks = {blocked} (unblocked by releasing them)");
    let blocked = creation_blocks(&q, || ());
    eprintln!("after releasing 64 uncommitted ones: 65th blocks = {blocked}");
}
