//! R1 (Wave 6b): the arena's policy, with a recording stream order (no GPU work): best fit,
//! merging of freed ranges, the streams a range is taken in the order of, the chunk size and its
//! fallback under the budget, and when chunks are released (`trim_pool`, `release_cached`,
//! `cuda_free_live_blocks`, budget pressure). Buffers are created but never touched; at most
//! ~1 GiB of them: `gpu-run --light`. The arena is forced on (`SP1_METAL_POOL_ARENA=1`) with
//! 256 MiB chunks.
#![cfg(all(target_os = "macos", metal_backend))]

use std::{
    ffi::c_void,
    ptr,
    sync::{Mutex, MutexGuard},
};

use sp1_gpu_sys::{
    metal::{
        addr,
        alloc::{self, AllocError, StreamKey, StreamOrder},
        budget::{self, BudgetScope},
        residency,
    },
    runtime::{cuda_free_async, cuda_free_live_blocks, cuda_malloc, cuda_malloc_async},
};

const MIB: u64 = 1 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    OrderAfter { waiter: StreamKey, signaler: StreamKey },
    Synchronize(StreamKey),
    SynchronizeAll,
}

struct Recorder(Mutex<Vec<Call>>);

impl StreamOrder for Recorder {
    fn order_after(&self, waiter: StreamKey, signaler: StreamKey) {
        self.0.lock().unwrap().push(Call::OrderAfter { waiter, signaler });
    }
    fn synchronize(&self, stream: StreamKey) {
        self.0.lock().unwrap().push(Call::Synchronize(stream));
    }
    fn synchronize_all(&self) {
        self.0.lock().unwrap().push(Call::SynchronizeAll);
    }
}

static RECORDER: Recorder = Recorder(Mutex::new(Vec::new()));

fn take_calls() -> Vec<Call> {
    std::mem::take(&mut *RECORDER.0.lock().unwrap())
}

/// The test lock and a fresh allocator: the arena forced on with 256 MiB chunks, no budget
/// override (the device's), nothing cached or in the arena.
fn setup() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var(alloc::ARENA_ENV, "1");
    std::env::set_var(alloc::ARENA_CHUNK_ENV, "256MiB");
    assert!(alloc::arena_enabled());
    assert_eq!(alloc::arena_chunk_bytes(), 256 * MIB);
    alloc::set_stream_order(&RECORDER);
    budget::set_limit_override(None);
    budget::set_scope_override(Some(BudgetScope::Allocator));
    alloc::release_cached();
    assert_eq!(alloc::stats().arena_chunks, 0, "a previous test left a live arena block");
    take_calls();
    guard
}

fn malloc(bytes: u64, s: usize) -> u64 {
    let mut p: *mut c_void = ptr::null_mut();
    let stream = sp1_gpu_sys::runtime::CudaStreamHandle(ptr::without_provenance_mut(s));
    // SAFETY: `p` is valid for a write.
    let e = unsafe { cuda_malloc_async(&mut p, bytes as usize, stream) };
    assert!(e == alloc::SUCCESS, "{:?}", alloc::last_error());
    p as u64
}

fn free(p: u64, s: usize) {
    let stream = sp1_gpu_sys::runtime::CudaStreamHandle(ptr::without_provenance_mut(s));
    // SAFETY: a live block, used by no other stream after this.
    assert!(unsafe { cuda_free_async(p as *mut c_void, stream) } == alloc::SUCCESS);
}

fn chunk_of(p: u64) -> (u64, u64) {
    let r = addr::resolve_device(p).unwrap();
    (r.buffer().gpu_address(), r.buffer_offset())
}

#[test]
fn blocks_are_carved_best_fit_and_freed_ranges_merge() {
    let _g = setup();
    let a = malloc(64 * MIB, 1);
    let b = malloc(64 * MIB, 1);
    let c = malloc(64 * MIB, 1);
    let (base, _) = chunk_of(a);
    assert_eq!(chunk_of(b), (base, 64 * MIB));
    assert_eq!(chunk_of(c), (base, 128 * MIB));
    let s = alloc::stats();
    assert_eq!((s.arena_chunks, s.arena_bytes, s.arena_live_bytes), (1, 256 * MIB, 192 * MIB));
    // Resident: the whole chunk (live blocks plus its free 64 MiB).
    assert_eq!(s.live_device_bytes, 192 * MIB);
    // Free ranges: b's 64 MiB (offset 64) and the tail's 64 MiB (offset 192). Best fit of 64 MiB
    // takes the lowest of the two equal ranges.
    free(b, 1);
    let d = malloc(64 * MIB, 1);
    assert_eq!(chunk_of(d), (base, 64 * MIB));
    // a, d and c freed: one range of the whole chunk again, so 256 MiB fits in it.
    for p in [a, d, c] {
        free(p, 1);
    }
    assert_eq!(alloc::stats().arena_live_bytes, 0);
    let e = malloc(256 * MIB, 1);
    assert_eq!(chunk_of(e), (base, 0));
    assert_eq!(alloc::stats().arena_chunks, 1);
    assert!(take_calls().is_empty(), "same stream: no ordering, no drain");
    free(e, 1);
    // A block larger than the chunk size gets a chunk of its own size.
    let big = malloc(320 * MIB, 1);
    let s = alloc::stats();
    assert_eq!((s.arena_chunks, s.arena_bytes), (2, 576 * MIB));
    free(big, 1);
    // The trim releases empty chunks, largest first, until the cache and the arena's free
    // ranges fit the cache cap (here 256 MiB: the 320 MiB chunk goes, the 256 MiB one stays),
    // after a drain.
    budget::set_pool_cap_default(Some(256 * MIB));
    take_calls();
    assert_eq!(alloc::trim_pool(), 320 * MIB);
    assert_eq!(take_calls(), vec![Call::SynchronizeAll]);
    assert_eq!(alloc::stats().arena_bytes, 256 * MIB);
    assert_eq!(alloc::trim_pool(), 0, "within the cap");
    budget::set_pool_cap_default(Some(0));
    assert_eq!(alloc::trim_pool(), 256 * MIB);
    assert_eq!(alloc::stats().arena_chunks, 0);
    budget::set_pool_cap_default(None);
}

#[test]
fn a_range_is_taken_in_the_order_of_every_stream_that_freed_it() {
    let _g = setup();
    let a = malloc(128 * MIB, 1);
    let b = malloc(128 * MIB, 2);
    free(a, 1);
    free(b, 2);
    take_calls();
    // The merged range was freed by streams 1 and 2: a block of it on stream 3 waits for both.
    let c = malloc(192 * MIB, 3);
    let mut calls = take_calls();
    calls.sort_by_key(|c| format!("{c:?}"));
    assert_eq!(
        calls,
        vec![
            Call::OrderAfter { waiter: 3, signaler: 1 },
            Call::OrderAfter { waiter: 3, signaler: 2 },
        ]
    );
    // The rest of the range (64 MiB) keeps both streams; on stream 1 it waits only for 2.
    let d = malloc(64 * MIB, 1);
    assert_eq!(take_calls(), vec![Call::OrderAfter { waiter: 1, signaler: 2 }]);
    free(c, 3);
    free(d, 1);
    take_calls();
    // A synchronous allocation (cudaMalloc) waits on the host for each freeing stream.
    let mut p: *mut c_void = ptr::null_mut();
    // SAFETY: `p` is valid for a write.
    assert!(unsafe { cuda_malloc(&mut p, (64 * MIB) as usize) } == alloc::SUCCESS);
    let mut calls = take_calls();
    calls.sort_by_key(|c| format!("{c:?}"));
    assert_eq!(calls, vec![Call::Synchronize(1), Call::Synchronize(3)]);
    alloc::free_device(p as u64, None).unwrap();
    // A stream destroyed with its work done is forgotten by the ranges it freed.
    let e = malloc(64 * MIB, 4);
    free(e, 4);
    alloc::forget_stream(4);
    take_calls();
    let f = malloc(64 * MIB, 5);
    assert!(take_calls().iter().all(|c| !matches!(c, Call::OrderAfter { signaler: 4, .. })));
    free(f, 5);
    alloc::release_cached();
}

#[test]
fn a_range_no_other_stream_freed_is_preferred_to_a_tighter_one() {
    let _g = setup();
    let a = malloc(64 * MIB, 1);
    let b = malloc(64 * MIB, 1);
    let c = malloc(64 * MIB, 1);
    let (base, _) = chunk_of(a);
    // [0, 64) freed by stream 2, [128, 256) by stream 1 (merged with the never-used tail).
    free(a, 2);
    free(c, 1);
    take_calls();
    // On stream 1 the 128 MiB range needs no wait: it wins over the exact 64 MiB one.
    let d = malloc(64 * MIB, 1);
    assert_eq!(chunk_of(d), (base, 128 * MIB));
    assert!(take_calls().is_empty(), "no cross-stream wait");
    // On stream 3 every range needs a wait: plain best fit, the 64 MiB range of stream 2.
    let e = malloc(64 * MIB, 3);
    assert_eq!(chunk_of(e), (base, 0));
    assert_eq!(take_calls(), vec![Call::OrderAfter { waiter: 3, signaler: 2 }]);
    for (p, st) in [(b, 1), (d, 1), (e, 3)] {
        free(p, st);
    }
    alloc::release_cached();
}

#[test]
fn under_the_budget_the_chunk_shrinks_to_the_block_and_empty_chunks_make_room() {
    let _g = setup();
    budget::set_limit_override(Some(480 * MIB));
    // 256 MiB chunk fits; then 128 MiB: the chunk has 128 MiB left after the first block.
    let a = malloc(128 * MIB, 1);
    assert_eq!(alloc::stats().arena_bytes, 256 * MIB);
    // 192 MiB: a new 256 MiB chunk would pass 480 MiB; a 192 MiB one does not.
    let b = malloc(192 * MIB, 1);
    let s = alloc::stats();
    assert_eq!((s.arena_chunks, s.arena_bytes), (2, 448 * MIB));
    free(b, 1);
    take_calls();
    // 300 MiB does not fit beside a's chunk: the empty 192 MiB chunk is released (a drain), and
    // still 256 + 300 > 480: refused with the budget error, nothing else lost.
    let mut p: *mut c_void = ptr::null_mut();
    let stream = sp1_gpu_sys::runtime::CudaStreamHandle(ptr::without_provenance_mut(1));
    // SAFETY: `p` is valid for a write.
    let e = unsafe { cuda_malloc_async(&mut p, (300 * MIB) as usize, stream) };
    assert!(e == alloc::OUT_OF_MEMORY);
    assert!(matches!(alloc::last_error(), Some(AllocError::OverBudget { .. })));
    assert!(take_calls().contains(&Call::SynchronizeAll));
    let s = alloc::stats();
    assert_eq!((s.arena_chunks, s.arena_bytes, s.arena_live_bytes), (1, 256 * MIB, 128 * MIB));
    // 64 MiB still comes from a's chunk.
    let c = malloc(64 * MIB, 1);
    assert_eq!(chunk_of(c).0, chunk_of(a).0);
    free(a, 1);
    free(c, 1);
    budget::set_limit_override(None);
    alloc::release_cached();
    assert_eq!(alloc::stats().arena_chunks, 0);
}

#[test]
fn free_live_blocks_frees_arena_blocks_and_releases_their_chunks() {
    let _g = setup();
    let a = malloc(64 * MIB, 1);
    let _b = malloc(100 * MIB, 2);
    let members = residency::stats().members;
    // SAFETY: takes nothing.
    let freed = unsafe { cuda_free_live_blocks() };
    assert_eq!(freed as u64, 164 * MIB);
    let s = alloc::stats();
    assert_eq!((s.arena_chunks, s.arena_live_bytes, s.live_device_blocks), (0, 0, 0));
    assert_eq!(residency::stats().members, members - 1, "the chunk left the set");
    assert!(addr::resolve_device(a).is_none());
    // A later stream-ordered free of a freed block does nothing, as on CUDA.
    free(a, 1);
}

#[test]
fn small_blocks_do_not_use_the_arena() {
    let _g = setup();
    let a = malloc(60 * MIB, 1);
    assert_eq!(alloc::stats().arena_chunks, 0);
    let r = addr::resolve_device(a).unwrap();
    assert_eq!(r.buffer_offset(), 0);
    free(a, 1);
    alloc::release_cached();
}

/// `cuda_mem_get_info` counts an arena chunk as free only when it holds no block: the free
/// ranges of a chunk that still holds one cannot be released, so they count as used (the
/// Groth16 helper's budget is the server's free memory, B5).
#[test]
fn mem_info_counts_only_empty_chunks_as_free() {
    let _g = setup();
    // A limit above the 2 GiB host reserve (a `gpu-run --light` budget is 2 GiB): nothing near
    // it is allocated.
    budget::set_limit_override(Some(6 << 30));
    let free0 = alloc::mem_info().unwrap().0;
    assert!(free0 > 1 << 30);
    let a = malloc(64 * MIB, 1);
    let s = alloc::stats();
    assert_eq!(
        (s.arena_bytes, s.arena_live_bytes, s.arena_releasable_bytes),
        (256 * MIB, 64 * MIB, 0)
    );
    assert_eq!(free0 - alloc::mem_info().unwrap().0, 256 * MIB, "a's chunk is in use, all of it");
    let b = malloc(100 * MIB, 1);
    assert_eq!(chunk_of(b).0, chunk_of(a).0);
    assert_eq!(free0 - alloc::mem_info().unwrap().0, 256 * MIB);
    free(b, 1);
    assert_eq!(free0 - alloc::mem_info().unwrap().0, 256 * MIB, "b's range is pinned by a");
    free(a, 1);
    assert_eq!(alloc::stats().arena_releasable_bytes, 256 * MIB);
    assert_eq!(alloc::mem_info().unwrap().0, free0, "an empty chunk is free, as a cached block");
    alloc::release_cached();
    assert_eq!(alloc::mem_info().unwrap().0, free0);
    assert_eq!(alloc::stats().arena_chunks, 0);
    budget::set_limit_override(None);
}

/// Fragmentation (R1 note, PARITY): free space inside chunks that still hold blocks cannot be
/// released, so a request that fits the budget by live bytes is refused cleanly (`OverBudget`)
/// where the per-block cache would have evicted its cached blocks (the arena is opt-in).
#[test]
fn fragmented_chunks_refuse_cleanly_under_a_tight_budget() {
    let _g = setup();
    budget::set_limit_override(Some(768 * MIB));
    let blocks: Vec<u64> = (0..8).map(|_| malloc(64 * MIB, 1)).collect();
    assert_eq!(alloc::stats().arena_chunks, 2);
    for &p in blocks.iter().step_by(2) {
        free(p, 1);
    }
    let s = alloc::stats();
    assert_eq!(
        (s.arena_live_bytes, s.arena_bytes, s.arena_releasable_bytes),
        (256 * MIB, 512 * MIB, 0)
    );
    // 256 MiB live + 384 MiB = 640 MiB < 768 MiB, but the 256 MiB free is in 64 MiB pieces of
    // chunks that hold blocks: refused, nothing lost, the arena as it was.
    let mut p: *mut c_void = ptr::null_mut();
    let stream = sp1_gpu_sys::runtime::CudaStreamHandle(ptr::without_provenance_mut(1));
    // SAFETY: `p` is valid for a write.
    let e = unsafe { cuda_malloc_async(&mut p, (384 * MIB) as usize, stream) };
    assert!(e == alloc::OUT_OF_MEMORY);
    assert!(matches!(alloc::last_error(), Some(AllocError::OverBudget { .. })));
    let s = alloc::stats();
    assert_eq!((s.arena_live_bytes, s.arena_bytes), (256 * MIB, 512 * MIB));
    // A 64 MiB block still fits a free range.
    let c = malloc(64 * MIB, 1);
    assert_eq!(alloc::stats().arena_bytes, 512 * MIB);
    free(c, 1);
    for &p in blocks.iter().skip(1).step_by(2) {
        free(p, 1);
    }
    budget::set_limit_override(None);
    alloc::release_cached();
    assert_eq!(alloc::stats().arena_chunks, 0);
}

/// Owner decision after W6b: with `SP1_METAL_POOL_ARENA` unset the arena follows `auto` on Macs
/// with 32 GiB of memory or more, and stays off below that and when the memory is unknown.
#[test]
fn the_unset_default_is_auto_from_32_gib() {
    let gib = 1u64 << 30;
    assert!(!alloc::arena_default_auto(None));
    assert!(!alloc::arena_default_auto(Some(16 * gib)));
    assert!(!alloc::arena_default_auto(Some(24 * gib)));
    assert!(!alloc::arena_default_auto(Some(32 * gib - 1)));
    assert!(alloc::arena_default_auto(Some(32 * gib)));
    assert!(alloc::arena_default_auto(Some(36 * gib)));
    assert!(alloc::arena_default_auto(Some(128 * gib)));
}
