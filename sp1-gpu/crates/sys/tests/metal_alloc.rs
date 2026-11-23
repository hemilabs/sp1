//! H1a: the Metal allocator, address map and working-set budget (`docs/metal-port/PLAN.md`
//! sections 2.2, 3.1 and 3.4).
//!
//! The allocator is process-wide, so the tests take a lock and each starts from an empty cache.
//! Run under `gpu-run --light`: no test holds more than about 300 MiB.
#![cfg(all(target_os = "macos", metal_backend))]

use std::{
    ffi::c_void,
    ptr,
    sync::{Mutex, MutexGuard},
    time::Instant,
};

use metal::{MTLResourceOptions, MTLSize};
use sp1_gpu_sys::{
    metal::{
        addr::{self, RegionKind},
        alloc::{self, AllocError, StreamKey, StreamOrder, OUT_OF_MEMORY, SUCCESS},
        budget::{self, BudgetScope},
        METALLIB,
    },
    runtime::{
        cuda_free, cuda_free_async, cuda_free_host, cuda_host_register, cuda_host_unregister,
        cuda_malloc, cuda_malloc_async, cuda_malloc_host, cuda_mem_get_info, CudaStreamHandle,
    },
};

const MIB: u64 = 1 << 20;

/// Records what the allocator asks of the stream layer.
#[derive(Default)]
struct Recorder {
    calls: Mutex<Vec<Call>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Call {
    OrderAfter { waiter: StreamKey, signaler: StreamKey },
    Synchronize(StreamKey),
    SynchronizeAll,
}

impl StreamOrder for Recorder {
    fn order_after(&self, waiter: StreamKey, signaler: StreamKey) {
        self.calls.lock().unwrap().push(Call::OrderAfter { waiter, signaler });
    }
    fn synchronize(&self, stream: StreamKey) {
        self.calls.lock().unwrap().push(Call::Synchronize(stream));
    }
    fn synchronize_all(&self) {
        self.calls.lock().unwrap().push(Call::SynchronizeAll);
    }
}

static RECORDER: Recorder = Recorder { calls: Mutex::new(Vec::new()) };

fn take_calls() -> Vec<Call> {
    std::mem::take(&mut *RECORDER.calls.lock().unwrap())
}

/// The test lock, with a fresh allocator state: no budget override, nothing cached, the
/// recorder installed and emptied.
fn setup() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::set_stream_order(&RECORDER);
    budget::set_limit_override(None);
    budget::set_scope_override(Some(BudgetScope::Allocator));
    alloc::inject_buffer_failures(0);
    alloc::release_cached();
    take_calls();
    guard
}

fn stream(n: usize) -> CudaStreamHandle {
    CudaStreamHandle(ptr::without_provenance_mut(n))
}

unsafe fn malloc_async(bytes: usize, s: usize) -> u64 {
    let mut p: *mut c_void = ptr::null_mut();
    assert!(cuda_malloc_async(&mut p, bytes, stream(s)) == SUCCESS, "{:?}", alloc::last_error());
    p as u64
}

unsafe fn free_async(p: u64, s: usize) {
    assert!(cuda_free_async(p as *mut c_void, stream(s)) == SUCCESS);
}

#[test]
fn size_classes_follow_the_sycl_rounding() {
    assert_eq!(alloc::size_class(1), 4096);
    assert_eq!(alloc::size_class(4096), 4096);
    assert_eq!(alloc::size_class(4097), 8192);
    assert_eq!(alloc::size_class(MIB), MIB);
    // Above 1 MiB, a sixteenth of the power of two.
    assert_eq!(alloc::size_class(MIB + 1), MIB + MIB / 16);
    assert_eq!(alloc::size_class(3 * MIB), 3 * MIB);
    assert_eq!(alloc::size_class(3 * MIB - 1000), 3 * MIB);
    assert_eq!(alloc::size_class((1 << 30) + 1), (1 << 30) + (1 << 26));
    for bytes in [1, 4095, 4097, MIB - 1, MIB + 1, 7 * MIB + 3, (5 << 30) + 12345] {
        let c = alloc::size_class(bytes);
        assert!(c >= bytes && c <= bytes + bytes / 16 + 4096, "{bytes} -> {c}");
    }
}

#[test]
fn device_pointers_are_gpu_addresses_that_resolve() {
    let _g = setup();
    unsafe {
        let p = malloc_async(1000, 7);
        let r = addr::resolve_device(p + 10).expect("resolves");
        assert_eq!(r.region.kind, RegionKind::Device);
        assert_eq!(r.offset, 10);
        assert_eq!(r.gpu(), p + 10);
        assert_eq!(r.buffer().gpu_address(), p);
        assert_eq!(r.buffer_offset(), 10);
        assert_eq!(r.remaining_len(), 990);
        assert_eq!(r.region.capacity, 4096);
        // Within the size class, past the request: addressable, nothing left of the request.
        let tail = addr::resolve_device(p + 2000).unwrap();
        assert_eq!(tail.remaining_len(), 0);
        assert!(addr::resolve_device(p + 4096).is_none_or(|o| o.region.gpu != p));
        assert!(addr::resolve_device_range(p, 4096).is_some());
        assert!(addr::resolve_device_range(p, 4097).is_none());
        // The host view of the same memory, both ways.
        let cpu = r.cpu();
        assert_eq!(cpu as usize, r.buffer().contents() as usize + 10);
        let h = addr::resolve_host(cpu as usize).unwrap();
        assert_eq!(h.gpu(), p + 10);
        println!(
            "gpuAddress {p:#x}, contents {:#x} (equal: {})",
            cpu as usize - 10,
            p == cpu as u64 - 10
        );

        free_async(p, 7);
        assert!(addr::resolve_device(p).is_none(), "a cached block does not resolve");
        // A pointer that is not an allocation, an interior pointer, a double free.
        let q = malloc_async(5000, 7);
        assert!(cuda_free_async((q + 8) as *mut c_void, stream(7)) != SUCCESS);
        assert_eq!(alloc::last_error(), Some(AllocError::InvalidPointer));
        free_async(q, 7);
        assert!(cuda_free_async(q as *mut c_void, stream(7)) != SUCCESS);
        // Zero bytes is a null pointer, and freeing null does nothing.
        let mut z: *mut c_void = ptr::dangling_mut();
        assert!(cuda_malloc_async(&mut z, 0, stream(7)) == SUCCESS);
        assert!(z.is_null());
        assert!(cuda_free_async(z, stream(7)) == SUCCESS);
    }
}

/// The GPU writes a device block through the buffer and offset that its pointer resolves to,
/// and the host reads the result through the resolved CPU pointer.
#[test]
fn resolved_pointers_reach_the_memory_on_the_gpu() {
    let _g = setup();
    let device = alloc::device().unwrap();
    let library = device.new_library_with_data(METALLIB).unwrap();
    let f = library.get_function("sp1_h0_smoke", None).unwrap();
    let pso = device.new_compute_pipeline_state_with_function(&f).unwrap();
    let queue = device.new_command_queue();
    unsafe {
        let p = malloc_async(64 * 1024, 1);
        let base = p + 4096; // an interior pointer: kernels get pointer arithmetic
        let r = addr::resolve_device(base).unwrap();
        let host = std::slice::from_raw_parts_mut(r.cpu() as *mut u32, 1024);
        host.fill(u32::MAX);
        let (n, seed) = (1000u32, 77u32);
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(r.buffer()), r.buffer_offset());
        enc.set_bytes(1, 4, (&n as *const u32).cast());
        enc.set_bytes(2, 4, (&seed as *const u32).cast());
        enc.dispatch_thread_groups(MTLSize::new(16, 1, 1), MTLSize::new(64, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        for (i, &v) in host.iter().enumerate() {
            let want = if i < 1000 {
                (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed)
            } else {
                u32::MAX
            };
            assert_eq!(v, want, "slot {i}");
        }
        free_async(p, 1);
    }
}

#[test]
fn freed_blocks_are_reused_in_stream_order() {
    let _g = setup();
    unsafe {
        let before = alloc::stats().counters;
        let a = malloc_async(3 * MIB as usize, 1);
        free_async(a, 1);
        // Same stream: the block again, with no ordering needed.
        let b = malloc_async(3 * MIB as usize - 1000, 1);
        assert_eq!(a, b);
        assert!(take_calls().is_empty());
        free_async(b, 1);
        // Another stream: it waits for the freeing stream's work.
        let c = malloc_async(3 * MIB as usize, 2);
        assert_eq!(c, a);
        assert_eq!(take_calls(), vec![Call::OrderAfter { waiter: 2, signaler: 1 }]);
        free_async(c, 2);
        // A synchronous allocation waits for the freeing stream on the host.
        let mut d: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc(&mut d, 3 * MIB as usize) == SUCCESS);
        assert_eq!(d as u64, a);
        assert_eq!(take_calls(), vec![Call::Synchronize(2)]);
        // cudaFree waits for every stream; then the block needs no ordering.
        assert!(cuda_free(d) == SUCCESS);
        assert_eq!(take_calls(), vec![Call::SynchronizeAll]);
        let e = malloc_async(3 * MIB as usize, 5);
        assert_eq!(e, a);
        assert!(take_calls().is_empty());
        // Up to twice the size reuses the block (sumcheck rounds halve their buffers) ...
        free_async(e, 5);
        let f = malloc_async(2 * MIB as usize, 5);
        assert_eq!(f, a, "a 3 MiB block serves a 2 MiB request");
        free_async(f, 5);
        // ... a smaller request with room in the budget gets a fresh block.
        let g = malloc_async(MIB as usize, 5);
        assert_ne!(g, a);
        free_async(g, 5);
        // A destroyed stream's blocks no longer wait for it.
        let h = malloc_async(3 * MIB as usize, 9);
        assert_eq!(h, a);
        assert_eq!(take_calls(), vec![Call::OrderAfter { waiter: 9, signaler: 5 }]);
        free_async(h, 9);
        alloc::forget_stream(9);
        let i = malloc_async(3 * MIB as usize, 10);
        assert_eq!(i, a);
        assert!(take_calls().is_empty());
        free_async(i, 10);
        let after = alloc::stats().counters;
        assert_eq!(after.reused_allocs - before.reused_allocs, 7);
        assert_eq!(after.fresh_allocs - before.fresh_allocs, 2);
    }
}

#[test]
fn the_budget_refuses_early_without_allocating() {
    let _g = setup();
    budget::set_limit_override(Some(64 * MIB));
    let b = budget::budget().unwrap();
    assert_eq!((b.limit, b.source), (64 * MIB, budget::LimitSource::Override));
    unsafe {
        let a = malloc_async(40 * MIB as usize, 1);
        let fresh = alloc::stats().counters.fresh_allocs;
        let allocated = alloc::stats().device_allocated_bytes;
        let mut p: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut p, 40 * MIB as usize, stream(1)) == OUT_OF_MEMORY);
        assert!(matches!(
            alloc::last_error(),
            Some(AllocError::OverBudget { bytes, limit, .. }) if bytes == 40 * MIB && limit == 64 * MIB
        ));
        assert_eq!(alloc::stats().counters.fresh_allocs, fresh, "no buffer was created");
        assert!(alloc::stats().device_allocated_bytes <= allocated);
        // The report: total is the budget, free excludes what is live and the host reserve.
        let (mut free, mut total) = (0usize, 0usize);
        assert!(cuda_mem_get_info(&mut free, &mut total) == SUCCESS);
        assert_eq!(total as u64, 64 * MIB);
        assert_eq!(free as u64, (24 * MIB).saturating_sub(b.host_reserve));
        // Cached blocks count as free.
        free_async(a, 1);
        let (f, t) = alloc::mem_info().unwrap();
        assert_eq!((f, t), ((64 * MIB).saturating_sub(b.host_reserve), 64 * MIB));
    }
    alloc::release_cached();
    budget::set_limit_override(None);
    let b = budget::budget().unwrap();
    assert!(b.limit > 64 * MIB && b.limit == b.device_working_set.min(b.limit));
}

#[test]
fn a_new_block_reuses_a_larger_cached_one_before_evicting() {
    let _g = setup();
    // The cache keeps up to half the budget (64 MiB here).
    budget::set_limit_override(Some(128 * MIB));
    unsafe {
        let held = malloc_async(60 * MIB as usize, 1);
        let a = malloc_async(50 * MIB as usize, 1);
        free_async(a, 1);
        assert_eq!(alloc::stats().cached_bytes, 50 * MIB);
        let before = alloc::stats().counters;
        // 20 MiB fresh would not fit beside 60 MiB live and 50 MiB cached, and no cached block is
        // up to twice its size: the 50 MiB block is reused rather than evicted for a fresh one.
        let b = malloc_async(20 * MIB as usize, 1);
        assert_eq!(b, a);
        let after = alloc::stats().counters;
        assert_eq!(after.pressure_reuses - before.pressure_reuses, 1);
        assert_eq!(after.evicted_bytes, before.evicted_bytes);
        assert_eq!(after.fresh_allocs, before.fresh_allocs);
        assert_eq!(addr::resolve_device(b).unwrap().region.len, 20 * MIB);
        free_async(b, 1);
        free_async(held, 1);
    }
    alloc::release_cached();
}

#[test]
fn eviction_makes_room_largest_first_only_until_it_fits() {
    let _g = setup();
    budget::set_limit_override(Some(128 * MIB));
    unsafe {
        let small = malloc_async(8 * MIB as usize, 1);
        let large = malloc_async(30 * MIB as usize, 1);
        free_async(small, 1);
        free_async(large, 1);
        take_calls();
        let before = alloc::stats();
        assert_eq!(before.cached_bytes, 38 * MIB);
        // 100 MiB does not fit beside 38 MiB cached, and nothing cached is large enough: the
        // 30 MiB block is evicted (after waiting for the streams), the 8 MiB block stays.
        let c = malloc_async(100 * MIB as usize, 1);
        let after = alloc::stats();
        assert_eq!(after.counters.evicted_bytes - before.counters.evicted_bytes, 30 * MIB);
        assert_eq!(after.cached_bytes, 8 * MIB);
        assert_eq!(take_calls(), vec![Call::SynchronizeAll]);
        free_async(c, 1);
        // Past the cache's cap a freed block is released, after waiting for the streams.
        assert_eq!(alloc::stats().cached_bytes, 8 * MIB);
        assert_eq!(take_calls(), vec![Call::SynchronizeAll]);
    }
    alloc::release_cached();
}

#[test]
fn metal_refusals_drain_the_cache_and_retry_once() {
    let _g = setup();
    unsafe {
        let a = malloc_async(16 * MIB as usize, 1);
        free_async(a, 1);
        let before = alloc::stats();
        assert_eq!(before.cached_bytes, 16 * MIB);
        alloc::inject_buffer_failures(1);
        let b = malloc_async(4 * MIB as usize, 1);
        let after = alloc::stats();
        assert_eq!(after.counters.drain_retries - before.counters.drain_retries, 1);
        assert_eq!(after.cached_bytes, 0, "the cache was released");
        free_async(b, 1);
        alloc::inject_buffer_failures(2);
        let mut p: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut p, 5 * MIB as usize, stream(1)) == OUT_OF_MEMORY);
        assert_eq!(alloc::last_error(), Some(AllocError::OutOfMemory { bytes: 5 * MIB }));
        // Host memory too.
        alloc::inject_buffer_failures(2);
        assert!(cuda_malloc_host(&mut p, 4096) == OUT_OF_MEMORY);
    }
    alloc::inject_buffer_failures(0);
}

#[test]
fn single_buffers_are_capped_at_max_buffer_length() {
    let _g = setup();
    let max = budget::budget().unwrap().max_buffer_length;
    println!("maxBufferLength {max} ({:.2} GiB)", max as f64 / (1u64 << 30) as f64);
    let fresh = alloc::stats().counters.fresh_allocs;
    unsafe {
        let mut p: *mut c_void = ptr::null_mut();
        let r = cuda_malloc_async(&mut p, max as usize + 1, stream(1));
        assert!(r != SUCCESS && r != OUT_OF_MEMORY, "a clear error, not out of memory");
        assert!(matches!(alloc::last_error(), Some(AllocError::TooLarge { .. })));
        assert!(cuda_malloc_host(&mut p, max as usize + 1) != SUCCESS);
    }
    assert_eq!(alloc::stats().counters.fresh_allocs, fresh);
}

#[test]
fn pinned_host_memory_is_mapped_both_ways() {
    let _g = setup();
    unsafe {
        let before = alloc::stats().host_bytes;
        let mut h: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_host(&mut h, 100_000) == SUCCESS);
        assert!(!h.is_null());
        std::slice::from_raw_parts_mut(h as *mut u8, 100_000).fill(0xab);
        let r = addr::resolve_host(h as usize + 99_999).unwrap();
        assert_eq!(r.region.kind, RegionKind::Host);
        assert_eq!(r.offset, 99_999);
        assert_eq!(addr::resolve_device(r.gpu()).unwrap().cpu(), r.cpu());
        assert_eq!(alloc::stats().host_bytes - before, 100_000);
        // Not device memory: device frees refuse it.
        assert!(cuda_free(h) != SUCCESS);
        assert!(cuda_free_host(h) == SUCCESS);
        assert!(addr::resolve_host(h as usize).is_none());
        assert_eq!(alloc::stats().host_bytes, before);
        assert!(cuda_free_host(h) != SUCCESS, "double free");
    }
}

#[test]
fn registered_host_memory_reaches_the_gpu() {
    let _g = setup();
    let device = alloc::device().unwrap();
    let library = device.new_library_with_data(METALLIB).unwrap();
    let f = library.get_function("sp1_h0_smoke", None).unwrap();
    let pso = device.new_compute_pipeline_state_with_function(&f).unwrap();
    let queue = device.new_command_queue();
    // Ordinary heap memory, not page-aligned at the registered pointer.
    let mut v = vec![u32::MAX; 64 * 1024];
    let base = unsafe { v.as_mut_ptr().add(25) };
    let len = 4000 * 4;
    unsafe {
        let before = alloc::stats();
        assert!(
            cuda_host_register(base as *const c_void, len) == SUCCESS,
            "{:?}",
            alloc::last_error()
        );
        let after = alloc::stats();
        let registered = after.registered_bytes - before.registered_bytes;
        assert_eq!(
            after.counters.unbacked_registrations, before.counters.unbacked_registrations,
            "Metal wrapped the pages"
        );
        assert!(registered >= len as u64 && registered.is_multiple_of(4096), "{registered}");
        let r = addr::resolve_host(base as usize + 8).unwrap();
        assert_eq!(r.region.kind, RegionKind::Registered);
        assert_eq!(r.cpu() as usize, base as usize + 8);
        assert_eq!(r.buffer().contents() as usize + r.buffer_offset() as usize, base as usize + 8);
        assert_eq!(addr::resolve_device(r.gpu()).unwrap().cpu() as usize, base as usize + 8);
        assert!(addr::resolve_host(base as usize + len).is_none(), "the region ends at its length");
        // Overlapping again is refused; the neighbouring memory on a shared page is not.
        assert!(cuda_host_register(base.add(10) as *const c_void, 64) != SUCCESS);
        assert_eq!(alloc::last_error(), Some(AllocError::AlreadyRegistered));
        let next = base.add(4000);
        assert!(cuda_host_register(next as *const c_void, 4096) == SUCCESS);

        // The GPU writes the caller's memory through the resolved buffer and offset.
        let r = addr::resolve_host(base as usize).unwrap();
        let (n, seed) = (4000u32, 5u32);
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(r.buffer()), r.buffer_offset());
        enc.set_bytes(1, 4, (&n as *const u32).cast());
        enc.set_bytes(2, 4, (&seed as *const u32).cast());
        enc.dispatch_thread_groups(MTLSize::new(63, 1, 1), MTLSize::new(64, 1, 1));
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        for i in 0..4000 {
            assert_eq!(v[25 + i], (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed), "{i}");
        }
        assert_eq!(v[24], u32::MAX);
        assert_eq!(v[25 + 4000 + 1024], u32::MAX);

        assert!(cuda_host_unregister(next as *const c_void) == SUCCESS);
        assert!(cuda_host_unregister(base as *const c_void) == SUCCESS);
        assert!(cuda_host_unregister(base as *const c_void) != SUCCESS);
        assert_eq!(alloc::last_error(), Some(AllocError::NotRegistered));
        assert_eq!(alloc::stats().registered_bytes, before.registered_bytes);
        // Null and empty registrations do nothing.
        assert!(cuda_host_register(ptr::null(), 10) == SUCCESS);
        assert!(cuda_host_register(base as *const c_void, 0) == SUCCESS);
    }
    drop(v);
}

#[test]
fn refused_registrations_succeed_without_a_buffer() {
    let _g = setup();
    let v = vec![0u8; 100_000];
    unsafe {
        let before = alloc::stats().counters.unbacked_registrations;
        alloc::inject_buffer_failures(1);
        assert!(cuda_host_register(v.as_ptr() as *const c_void, v.len()) == SUCCESS);
        assert_eq!(alloc::stats().counters.unbacked_registrations - before, 1);
        assert!(addr::resolve_host(v.as_ptr() as usize).is_none());
        assert!(cuda_host_register(v.as_ptr() as *const c_void, v.len()) != SUCCESS);
        assert!(cuda_host_unregister(v.as_ptr() as *const c_void) == SUCCESS);
        assert!(cuda_host_unregister(v.as_ptr() as *const c_void) != SUCCESS);
    }
}

#[test]
fn phases_keep_their_peaks() {
    let _g = setup();
    unsafe {
        alloc::begin_phase("h1a-a");
        let a = malloc_async(8 * MIB as usize, 1);
        let b = malloc_async(8 * MIB as usize, 1);
        free_async(a, 1);
        free_async(b, 1);
        alloc::begin_phase("h1a-b");
        let c = malloc_async(8 * MIB as usize, 1);
        free_async(c, 1);
        let report = alloc::phase_report();
        let pa = report.iter().rev().find(|p| p.name == "h1a-a").unwrap();
        let pb = report.last().unwrap();
        assert_eq!(pb.name, "h1a-b");
        assert!(pa.peak_live_device_bytes >= pa.start_resident_bytes.min(16 * MIB));
        assert!(pa.peak_resident_bytes >= pa.start_resident_bytes + 16 * MIB);
        assert!(pa.peak_device_allocated_bytes >= 16 * MIB);
        assert_eq!(
            pb.start_resident_bytes,
            pa.start_resident_bytes + 16 * MIB,
            "a and b are cached"
        );
        assert_eq!(pb.reused_bytes, 8 * MIB);
        assert_eq!(pb.fresh_bytes, 0);
        let s = alloc::stats();
        assert!(s.peak_resident_bytes >= s.resident_bytes);
        assert!(s.peak_device_allocated_bytes >= s.device_allocated_bytes);
    }
}

#[test]
fn the_device_scope_counts_every_metal_allocation() {
    let _g = setup();
    let device = alloc::device().unwrap();
    // A buffer this allocator does not know about.
    let outside = device.new_buffer(32 * MIB, MTLResourceOptions::StorageModeShared);
    let allocated = device.current_allocated_size();
    budget::set_limit_override(Some(allocated + 16 * MIB));
    budget::set_scope_override(Some(BudgetScope::Device));
    unsafe {
        let mut p: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut p, 24 * MIB as usize, stream(1)) == OUT_OF_MEMORY);
        budget::set_scope_override(Some(BudgetScope::Allocator));
        // The allocator's own bytes alone leave room.
        let q = malloc_async(24 * MIB as usize, 1);
        free_async(q, 1);
    }
    drop(outside);
    alloc::release_cached();
}

/// Many threads allocating and freeing on several streams: no two live blocks overlap, every
/// live pointer resolves to itself, and the counters return to where they started.
#[test]
fn concurrent_allocations_stay_consistent() {
    let _g = setup();
    let before = alloc::stats();
    std::thread::scope(|scope| {
        for t in 0..8usize {
            scope.spawn(move || {
                let mut live: Vec<(u64, u64)> = Vec::new();
                let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ t as u64;
                for _ in 0..400 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    if live.len() < 6 && (x & 3 != 0 || live.is_empty()) {
                        let bytes = 1 + (x >> 8) % (3 * MIB);
                        let p = unsafe { malloc_async(bytes as usize, 1 + (x as usize >> 4) % 3) };
                        let r = addr::resolve_device(p).unwrap();
                        assert_eq!((r.region.gpu, r.region.len), (p, bytes));
                        unsafe { std::ptr::write_bytes(r.cpu(), t as u8, bytes as usize) };
                        live.push((p, bytes));
                    } else {
                        let (p, bytes) = live.swap_remove((x as usize >> 3) % live.len());
                        let r = addr::resolve_device(p + bytes - 1).unwrap();
                        assert_eq!(r.region.gpu, p);
                        assert_eq!(unsafe { *r.cpu() }, t as u8, "another thread wrote my block");
                        unsafe { free_async(p, 1 + t % 3) };
                    }
                }
                for (p, _) in live {
                    unsafe { free_async(p, 1) };
                }
            });
        }
    });
    let after = alloc::stats();
    assert_eq!(after.live_device_bytes, before.live_device_bytes);
    assert_eq!(after.live_device_blocks, before.live_device_blocks);
    assert_eq!(after.releasing_bytes, 0);
    alloc::release_cached();
    assert_eq!(alloc::stats().cached_bytes, 0);
}

/// Measured, not asserted (G-PERF): what a fresh block costs against a reused one, with the
/// first touch from the CPU.
#[test]
fn first_touch_cost_of_fresh_and_reused_blocks() {
    let _g = setup();
    const BYTES: usize = 256 << 20;
    let touch = |p: u64| {
        let r = addr::resolve_device(p).unwrap();
        let t = Instant::now();
        // One write per 16 KiB page.
        for off in (0..BYTES).step_by(16384) {
            unsafe { r.cpu().add(off).write_volatile(1) };
        }
        t.elapsed()
    };
    unsafe {
        let t = Instant::now();
        let a = malloc_async(BYTES, 1);
        let alloc_fresh = t.elapsed();
        let touch_fresh = touch(a);
        free_async(a, 1);
        let t = Instant::now();
        let b = malloc_async(BYTES, 1);
        let alloc_reused = t.elapsed();
        let touch_reused = touch(b);
        assert_eq!(a, b);
        free_async(b, 1);
        let t = Instant::now();
        let small = malloc_async(4096, 1);
        let alloc_small = t.elapsed();
        free_async(small, 1);
        println!(
            "256 MiB fresh: alloc {alloc_fresh:?} + first touch {touch_fresh:?}; reused: alloc \
             {alloc_reused:?} + touch {touch_reused:?}; fresh 4 KiB alloc {alloc_small:?}"
        );
    }
    alloc::release_cached();
}
