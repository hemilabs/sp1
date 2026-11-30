//! R1 (Wave 6b, residency-set churn): what a residency-set commit of a fresh large buffer costs,
//! and why. O1's timeline shows ~66-69 ms per commit at three points of every 2^28 core shard,
//! after multi-GiB buffers joined the set; this measures, per buffer size:
//!
//! - `fresh`: a fresh allocator block joins the set; the commit, then the first and second GPU
//!   fills of the whole buffer;
//! - `cpu-touched`: a fresh block whose pages the CPU wrote first (one byte per page), then the
//!   commit: if the commit cost is page population (zero-fill and mapping), it moves to the touch;
//! - `re-add`: an already populated buffer leaves the set (commit) and joins again (commit): the
//!   cost of wiring pages that already exist, without population;
//! - `busy`: the commit of a fresh block from the host while the GPU runs fills on another,
//!   already resident buffer: whether the commit overlaps GPU work or stalls it.
//!
//! `#[ignore]`d measurements (G-PERF: recorded, not asserted). Run one at a time under exclusive
//! `gpu-run` (they hold up to ~8 GiB) with `--ignored --nocapture --test-threads=1`.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::time::{Duration, Instant};

use sp1_gpu_sys::metal::{alloc, residency, status::SUCCESS};
use sp1_gpu_sys::runtime::{
    cuda_mem_set_async, cuda_stream_create, cuda_stream_destroy, cuda_stream_synchronize,
    CudaRustError, CudaStreamHandle,
};

const MIB: u64 = 1 << 20;

fn ok(e: CudaRustError) {
    assert!(e == SUCCESS, "Metal runtime call failed");
}

struct Stream(CudaStreamHandle);

impl Stream {
    fn new() -> Self {
        let mut s = CudaStreamHandle(std::ptr::null_mut());
        ok(unsafe { cuda_stream_create(&mut s) });
        Stream(s)
    }
    fn key(&self) -> usize {
        self.0 .0 as usize
    }
    fn sync(&self) {
        ok(unsafe { cuda_stream_synchronize(self.0) });
    }
    fn fill(&self, gpu: u64, value: u8, bytes: u64) {
        ok(unsafe { cuda_mem_set_async(gpu as *mut c_void, value, bytes as usize, self.0) });
    }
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

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn sizes() -> Vec<u64> {
    std::env::var("R1_SIZES_MIB")
        .ok()
        .map(|v| {
            v.split(',').filter_map(|s| s.trim().parse::<u64>().ok()).map(|m| m * MIB).collect()
        })
        .unwrap_or_else(|| vec![64 * MIB, 256 * MIB, 1024 * MIB, 3456 * MIB])
}

/// Commits whatever is pending and returns the commit's wall time.
fn commit() -> Duration {
    let t = Instant::now();
    residency::commit_if_changed();
    t.elapsed()
}

#[test]
#[ignore]
fn measure_commit_cost_by_size() {
    let s = Stream::new();
    // A queue that has run work carries the set (the production case, H1e note).
    let warm = alloc::alloc_device(MIB, Some(s.key())).unwrap();
    commit();
    s.timed(|| s.fill(warm.gpu, 1, MIB));
    let reps: usize = std::env::var("R1_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    for size in sizes() {
        for rep in 0..reps {
            // fresh
            let r = alloc::alloc_device(size, Some(s.key())).unwrap();
            let c = commit();
            let f1 = s.timed(|| s.fill(r.gpu, 2, size));
            let f2 = s.timed(|| s.fill(r.gpu, 3, size));
            // re-add of the now populated buffer (both transitions commit)
            let t = Instant::now();
            residency::remove_behind_the_layers_back(&r.buffer);
            let rm = t.elapsed();
            let t = Instant::now();
            residency::restore_behind_the_layers_back(&r.buffer);
            let re = t.elapsed();
            let f3 = s.timed(|| s.fill(r.gpu, 4, size));
            alloc::free_device(r.gpu, Some(s.key())).unwrap();
            let t = Instant::now();
            alloc::release_cached();
            let rel = t.elapsed();
            // cpu-touched before the commit
            let r = alloc::alloc_device(size, Some(s.key())).unwrap();
            let page = 16384usize;
            let t = Instant::now();
            let p = r.cpu as *mut u8;
            for off in (0..size as usize).step_by(page) {
                // SAFETY: inside the shared buffer's contents.
                unsafe { p.add(off).write_volatile(5) };
            }
            let touch = t.elapsed();
            let c2 = commit();
            let f4 = s.timed(|| s.fill(r.gpu, 6, size));
            alloc::free_device(r.gpu, Some(s.key())).unwrap();
            alloc::release_cached();
            eprintln!(
                "R1 size {:>5} MiB rep {rep}: fresh commit {:8.2} ms, fill1 {:8.2} ms, fill2 {:7.2} \
                 ms | re-add: remove+commit {:7.2} ms, add+commit {:7.2} ms, fill {:7.2} ms | \
                 release {:7.2} ms | cpu-touch {:8.2} ms then commit {:7.2} ms, fill {:7.2} ms",
                size / MIB,
                ms(c),
                ms(f1),
                ms(f2),
                ms(rm),
                ms(re),
                ms(f3),
                ms(rel),
                ms(touch),
                ms(c2),
                ms(f4)
            );
        }
    }
    alloc::free_device(warm.gpu, Some(s.key())).unwrap();
    alloc::release_cached();
}

/// The commit of a fresh block from the host while the GPU is busy with fills of another
/// resident buffer: is the GPU work slowed, and does the commit overlap it?
#[test]
#[ignore]
fn measure_commit_while_gpu_busy() {
    let s = Stream::new();
    let busy_bytes = 2048 * MIB;
    let busy = alloc::alloc_device(busy_bytes, Some(s.key())).unwrap();
    commit();
    s.timed(|| s.fill(busy.gpu, 1, busy_bytes));
    let n = 8;
    let alone = s.timed(|| {
        for i in 0..n {
            s.fill(busy.gpu, i as u8, busy_bytes);
        }
    });
    for size in sizes() {
        for rep in 0..3 {
            let t = Instant::now();
            for i in 0..n {
                s.fill(busy.gpu, i as u8, busy_bytes);
            }
            // Commit the fills' command buffer without waiting for it.
            unsafe { sp1_gpu_sys::metal::stream::stream_from_handle(s.0) }
                .flush()
                .ok()
                .expect("flush");
            let enq = t.elapsed();
            let r = alloc::alloc_device(size, Some(s.key())).unwrap();
            let c = commit();
            s.sync();
            let total = t.elapsed();
            alloc::free_device(r.gpu, Some(s.key())).unwrap();
            alloc::release_cached();
            eprintln!(
                "R1 busy: {n} fills of 2 GiB alone {:7.2} ms | with a fresh {:>5} MiB commit rep \
                 {rep}: enqueue {:6.2} ms, commit {:7.2} ms, total {:7.2} ms (+{:6.2} ms)",
                ms(alone),
                size / MIB,
                ms(enq),
                ms(c),
                ms(total),
                ms(total) - ms(alone)
            );
        }
    }
    alloc::free_device(busy.gpu, Some(s.key())).unwrap();
    alloc::release_cached();
}
