//! H1f (docs/metal-port/PLAN.md, Errata after Wave 2, E-W2-6): what the GPU's first use of a
//! shared buffer costs after the CPU wrote it, what the first submission after the GPU has been
//! idle costs, and what a trace upload (pinned host buffer to device buffer) costs on its first
//! and later uses. The H1f note records the numbers and what they mean for
//! `test_zerocheck_real_traces`.
//!
//! `cpu_written_buffers_read_back_on_the_gpu` checks data, not time, and runs under
//! `gpu-run --light` (about 130 MiB). The `measure_*` tests are `#[ignore]`d measurements
//! (G-PERF: recorded, not asserted). Run them one at a time under exclusive `gpu-run` with
//! `--ignored --nocapture --test-threads=1` on a quiet machine: `measure_first_submit_after_idle`
//! holds `H1F_RESIDENT_GIB` GiB (default 6) resident and the others hold up to 2 GiB.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use sp1_gpu_sys::metal::{alloc, status::SUCCESS};
use sp1_gpu_sys::runtime::{
    cuda_free_async, cuda_free_host_huge, cuda_malloc_async, cuda_malloc_host_huge,
    cuda_mem_copy_device_to_device_async, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device_async, cuda_mem_set_async, cuda_stream_create,
    cuda_stream_destroy, cuda_stream_synchronize, CudaRustError, CudaStreamHandle,
};

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;

fn ok(e: CudaRustError) {
    assert!(e == SUCCESS, "Metal runtime call failed");
}

/// The allocator and the device are process-wide: one test at a time.
fn lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct Stream(CudaStreamHandle);

impl Stream {
    fn new() -> Self {
        let mut s = CudaStreamHandle(std::ptr::null_mut());
        ok(unsafe { cuda_stream_create(&mut s) });
        Stream(s)
    }
    fn sync(&self) {
        ok(unsafe { cuda_stream_synchronize(self.0) });
    }
    fn malloc(&self, bytes: usize) -> *mut c_void {
        let mut p = std::ptr::null_mut();
        ok(unsafe { cuda_malloc_async(&mut p, bytes, self.0) });
        p
    }
    fn free(&self, p: *mut c_void) {
        ok(unsafe { cuda_free_async(p, self.0) });
    }
    fn fill(&self, p: *mut c_void, value: u8, bytes: usize) {
        ok(unsafe { cuda_mem_set_async(p, value, bytes, self.0) });
    }
    /// An upload from pageable memory. Above 4 MiB (`copy::STAGING_MAX_BYTES`) the Metal runtime
    /// waits for the stream and copies on the CPU, straight into the shared buffer.
    fn upload(&self, dst: *mut c_void, src: &[u8]) {
        ok(unsafe {
            cuda_mem_copy_host_to_device_async(
                dst,
                src.as_ptr() as *const c_void,
                src.len(),
                self.0,
            )
        });
    }
    /// A device-to-device copy (a blit), not waited for.
    fn copy(&self, dst: *mut c_void, src: *const c_void, bytes: usize) {
        ok(unsafe { cuda_mem_copy_device_to_device_async(dst, src, bytes, self.0) });
    }
    /// Wall time of `f` plus a synchronize.
    fn timed(&self, f: impl FnOnce()) -> Duration {
        let t = Instant::now();
        f();
        self.sync();
        t.elapsed()
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.sync();
        ok(unsafe { cuda_stream_destroy(self.0) });
    }
}

fn pattern(bytes: usize, seed: u8) -> Vec<u8> {
    (0..bytes).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed ^ (i >> 20) as u8)).collect()
}

/// Spins the CPU for `d` (the GPU gets no work meanwhile).
fn spin(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

/// A buffer the CPU wrote through the pageable-upload path is read correctly by the GPU at once,
/// whether its block is fresh or comes back from the pool, and after a CPU rewrite.
#[test]
fn cpu_written_buffers_read_back_on_the_gpu() {
    let _g = lock();
    let s = Stream::new();
    let bytes = 64 * MIB;
    let check = |src: *mut c_void, want: &[u8], what: &str| {
        let dst = s.malloc(bytes);
        s.copy(dst, src, bytes);
        s.sync();
        let mut got = vec![0u8; bytes];
        ok(unsafe { cuda_mem_copy_device_to_host(got.as_mut_ptr() as *mut c_void, dst, bytes) });
        if let Some(i) = (0..bytes).find(|&i| got[i] != want[i]) {
            panic!("{what}: first difference at byte {i}: {} != {}", got[i], want[i]);
        }
        s.free(dst);
    };
    let a = pattern(bytes, 1);
    let b = pattern(bytes, 2);
    let p = s.malloc(bytes);
    s.upload(p, &a);
    check(p, &a, "fresh block, CPU-written");
    s.upload(p, &b);
    check(p, &b, "same block, CPU-rewritten");
    s.free(p);
    s.sync();
    let q = s.malloc(bytes);
    s.upload(q, &a);
    check(q, &a, "pooled block, CPU-written");
    s.free(q);
    s.sync();
    alloc::release_cached();
}

/// The first submission after the CPU wrote a buffer (a 4-byte blit elsewhere), the first and
/// second full GPU read of it, for a fresh block, the same block rewritten, a pooled block, and a
/// fresh block that the GPU filled before the CPU wrote it.
#[test]
#[ignore]
fn measure_first_use_after_cpu_write() {
    let _g = lock();
    let s = Stream::new();
    let a = s.malloc(4096);
    let b = s.malloc(4096);
    s.fill(a, 0, 4096);
    s.fill(b, 0, 4096);
    s.sync();
    let ping = || s.timed(|| s.copy(a, b, 4));
    for _ in 0..5 {
        ping();
    }
    for mib in [64usize, 256, 1024] {
        let bytes = mib * MIB;
        let host = pattern(bytes, 3);
        let sink = s.malloc(bytes);
        s.fill(sink, 0, bytes);
        s.sync();
        let read = |p: *mut c_void| s.timed(|| s.copy(sink, p, bytes));
        // Fresh block, CPU-written.
        let p = s.malloc(bytes);
        let up = s.timed(|| s.upload(p, &host));
        let (ping1, ping2) = (ping(), ping());
        let (r1, r2) = (read(p), read(p));
        println!(
            "{mib} MiB fresh, CPU-written: upload {up:?}; first submission {ping1:?}, next \
             {ping2:?}; full read {r1:?}, again {r2:?}"
        );
        // The same block, CPU-rewritten.
        s.upload(p, &host);
        let (ping1, r1) = (ping(), read(p));
        println!(
            "{mib} MiB same block, CPU-rewritten: first submission {ping1:?}; full read {r1:?}"
        );
        s.free(p);
        s.sync();
        // The block back from the pool, CPU-written.
        let q = s.malloc(bytes);
        s.upload(q, &host);
        let (ping1, r1) = (ping(), read(q));
        println!(
            "{mib} MiB pooled (same block: {}), CPU-written: first submission {ping1:?}; full \
             read {r1:?}",
            p == q
        );
        s.free(q);
        s.sync();
        alloc::release_cached();
        // Fresh block, filled by the GPU first, then CPU-written.
        let r = s.malloc(bytes);
        let fill = s.timed(|| s.fill(r, 0, bytes));
        let fill2 = s.timed(|| s.fill(r, 0, bytes));
        s.upload(r, &host);
        let (ping1, r1) = (ping(), read(r));
        println!(
            "{mib} MiB fresh, GPU fill {fill:?} (again {fill2:?}), then CPU-written: first \
             submission {ping1:?}; full read {r1:?}"
        );
        s.free(r);
        s.free(sink);
        s.sync();
        alloc::release_cached();
    }
    s.free(a);
    s.free(b);
}

/// The first submission (a 4-byte blit) after the GPU has had no work for a while, with
/// `H1F_RESIDENT_GIB` GiB of other buffers resident.
#[test]
#[ignore]
fn measure_first_submit_after_idle() {
    let _g = lock();
    let s = Stream::new();
    let gib: usize =
        std::env::var("H1F_RESIDENT_GIB").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    let a = s.malloc(4096);
    let b = s.malloc(4096);
    s.fill(a, 0, 4096);
    s.fill(b, 0, 4096);
    let held: Vec<_> = (0..gib)
        .map(|_| {
            let p = s.malloc(GIB);
            s.fill(p, 1, GIB);
            p
        })
        .collect();
    s.sync();
    let ping = || s.timed(|| s.copy(a, b, 4));
    for _ in 0..5 {
        ping();
    }
    for idle_ms in [0u64, 70, 300, 1000, 2000, 2500, 3000, 4000, 0, 3000] {
        spin(Duration::from_millis(idle_ms));
        let (p1, p2) = (ping(), ping());
        println!("{gib} GiB resident, GPU idle {idle_ms} ms: first submission {p1:?}, next {p2:?}");
    }
    for p in held {
        s.free(p);
    }
    s.free(a);
    s.free(b);
    s.sync();
    alloc::release_cached();
}

/// The trace-upload shape of the shard prover (`jagged_tracegen`): tracegen writes a pinned host
/// buffer on the CPU, then a blit copies it into a device buffer. First use (fresh pinned buffer,
/// fresh device block), steady state (CPU rewrite of the pinned buffer, pooled device block, and
/// the same blit without a rewrite), and steady state after the GPU has been idle for 3 s.
#[test]
#[ignore]
fn measure_trace_upload() {
    let _g = lock();
    let s = Stream::new();
    let bytes = GIB;
    let mut pinned = std::ptr::null_mut();
    ok(unsafe { cuda_malloc_host_huge(&mut pinned, bytes) });
    let write = |seed: u8| {
        let t = Instant::now();
        // SAFETY: `pinned` is a `bytes`-byte host allocation that no GPU work uses now.
        let host = unsafe { std::slice::from_raw_parts_mut(pinned as *mut u8, bytes) };
        for (i, x) in host.iter_mut().enumerate() {
            *x = (i as u8) ^ seed;
        }
        t.elapsed()
    };
    let cpu_first = write(1);
    let dst = s.malloc(bytes);
    let first = s.timed(|| s.copy(dst, pinned, bytes));
    let again = s.timed(|| s.copy(dst, pinned, bytes));
    println!(
        "1 GiB trace upload, first use: CPU write of the fresh pinned buffer {cpu_first:?}, blit \
         into a fresh device block {first:?}, same blit again {again:?}"
    );
    s.free(dst);
    s.sync();
    for rep in 0..3u8 {
        let cpu = write(2 + rep);
        let dst = s.malloc(bytes);
        let up = s.timed(|| s.copy(dst, pinned, bytes));
        let up2 = s.timed(|| s.copy(dst, pinned, bytes));
        println!(
            "1 GiB trace upload, steady {rep}: CPU rewrite {cpu:?}, blit into a pooled block \
             {up:?}, without a rewrite {up2:?}"
        );
        s.free(dst);
        s.sync();
    }
    write(9);
    spin(Duration::from_secs(3));
    let dst = s.malloc(bytes);
    let up = s.timed(|| s.copy(dst, pinned, bytes));
    let up2 = s.timed(|| s.copy(dst, pinned, bytes));
    println!(
        "1 GiB trace upload after 3 s of GPU idle: blit into a pooled block {up:?}, again {up2:?}"
    );
    s.free(dst);
    s.sync();
    ok(unsafe { cuda_free_host_huge(pinned, bytes) });
    alloc::release_cached();
}
