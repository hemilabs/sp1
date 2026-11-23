//! H1e: the residency layer's heap fallback (`docs/metal-port/PLAN.md` section 3.3;
//! `SP1_METAL_RESIDENCY=heap`, the `auto` choice on chips without probe results, E-W0-14).
//!
//! The allocator's buffers come from untracked heaps that each encoder declares with
//! `use_resident`. The critic's struct-pointer probe must pass that way with no per-buffer
//! `useResource`, and fail without the declaration. Registered host memory, which cannot come
//! from a heap, is declared as a loose buffer. Run under `gpu-run --light` (about 300 MiB).
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;
#[path = "metal_h1e/common.rs"]
mod common;

use std::sync::MutexGuard;

use common::{block, struct_probe, table_probe, Declare, N};
use sp1_gpu_sys::metal::{
    addr, alloc,
    budget::{self, BudgetScope},
    residency::{self, Mode, PointerFault},
};

const MIB: u64 = 1 << 20;

fn setup() -> MutexGuard<'static, ()> {
    std::env::set_var(residency::MODE_ENV, "heap");
    std::env::set_var(residency::HEAP_BYTES_ENV, "8MiB");
    let guard = common::setup();
    assert_eq!(residency::mode(), Mode::Heap);
    assert_eq!(residency::heap_bytes(), 8 * MIB);
    guard
}

/// The buffer's heap as an address, 0 for none (metal-rs's `heap()` would wrap nil).
fn heap_ptr(buffer: &metal::BufferRef) -> usize {
    use metal::foreign_types::ForeignTypeRef;
    use metal::objc::{
        runtime::{Object, Sel},
        Message,
    };
    let obj = buffer.as_ptr() as *mut Object;
    // SAFETY: `heap` returns the buffer's heap or nil.
    let heap: *mut Object = unsafe { (*obj).send_message(Sel::register("heap"), ()) }.unwrap();
    heap as usize
}

/// A declaration made now, on a throwaway encoder (what the launcher would get from
/// `use_resident` on its own encoder).
fn declare_now() -> residency::Declared {
    let queue = alloc::device().unwrap().new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let declared = residency::use_resident(enc);
    enc.end_encoding();
    declared
}

#[test]
fn the_struct_pointer_probe_passes_with_use_heap() {
    let _g = setup();
    let queue = alloc::device().unwrap().new_command_queue();
    // The negative control first, on buffers in heaps no encoder has used yet (each block is
    // at least 16 MiB, so it gets a fresh heap of its own): memory an earlier command buffer
    // made resident can stay resident, which would hide the missing `useHeap`.
    let fresh = || alloc::alloc_device(40 * MIB, None).unwrap();
    let (a, b, out) = (fresh(), fresh(), fresh());
    let bad = struct_probe(&queue, &a, &b, &out, Declare::Nothing);
    eprintln!("heap mode without use_resident, fresh heaps: {bad}/{N} wrong");
    assert!(bad > N / 2, "{bad}/{N} wrong without useHeap");
    for r in [&a, &b, &out] {
        assert!(heap_ptr(&r.buffer) != 0, "not from a heap");
        // The layer can make it resident, but this encoder did not declare it: the debug check
        // reports the missing `use_resident` that the probe just showed to be silent.
        assert!(residency::is_resident(&r.buffer));
        assert!(!residency::is_declared(&r.buffer, None));
        assert_eq!(
            residency::check_pointer(r.gpu, 0, None),
            Err(PointerFault::Undeclared { region_gpu: r.gpu })
        );
    }
    let err = residency::check_pointers("h1e_struct", None, [(0, a.gpu), (1, b.gpu)]).unwrap_err();
    assert_eq!((err.arg, err.fault.clone()), (0, PointerFault::Undeclared { region_gpu: a.gpu }));
    assert!(err.to_string().contains("did not declare"), "{err}");
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    let tables = [block(N), block(N), block(N), block(N)];
    let tbl = block(8);
    assert_eq!(table_probe(&queue, &tables, &tbl, &out, Declare::Layer), 0);
    for r in [a, b, out, tbl].into_iter().chain(tables) {
        alloc::free_device(r.gpu, None).unwrap();
    }
}

#[test]
fn heaps_grow_and_empty_heaps_are_released() {
    let _g = setup();
    alloc::release_cached();
    residency::release_empty_heaps();
    let s0 = residency::stats();
    // 3 x 3 MiB: two fit an 8 MiB shared heap, the third needs another.
    let small: Vec<_> = (0..3).map(|_| alloc::alloc_device(3 * MIB, None).unwrap()).collect();
    // At least 16 MiB: a heap of its own size.
    let big = alloc::alloc_device(20 * MIB, None).unwrap();
    let s1 = residency::stats();
    assert_eq!(s1.heaps_created, s0.heaps_created + 3, "{s1:?}");
    assert!(s1.heap_bytes >= s0.heap_bytes + 16 * MIB + 20 * MIB, "{s1:?}");
    assert!(s1.heap_bytes < s0.heap_bytes + 16 * MIB + 21 * MIB, "{s1:?}");
    assert_eq!(heap_ptr(&small[0].buffer), heap_ptr(&small[1].buffer));
    assert_ne!(heap_ptr(&small[0].buffer), heap_ptr(&small[2].buffer));
    let big_heap = heap_ptr(&big.buffer);
    assert!(![&small[0], &small[2]].iter().any(|r| heap_ptr(&r.buffer) == big_heap));
    let generation = residency::heap_generation();
    for r in small.into_iter().chain([big]) {
        alloc::free_device(r.gpu, None).unwrap();
    }
    // Cached blocks keep their heaps; a real release frees the empty ones.
    assert_eq!(residency::stats().heaps, s1.heaps);
    alloc::release_cached();
    let s2 = residency::stats();
    assert_eq!(s2.heaps, s0.heaps, "{s2:?}");
    assert_eq!(s2.heaps_released, s1.heaps_released + 3);
    assert!(residency::heap_generation() > generation);
}

#[test]
fn registered_memory_is_a_loose_resident_buffer() {
    let _g = setup();
    let queue = alloc::device().unwrap().new_command_queue();
    let layout = std::alloc::Layout::from_size_align(N as usize * 4, 16384).unwrap();
    // SAFETY: a non-zero layout.
    let mem = unsafe { std::alloc::alloc_zeroed(layout) };
    let s0 = residency::stats();
    // SAFETY: the memory stays alive until it is unregistered.
    assert!(unsafe { alloc::register_host(mem as usize, N as u64 * 4) }.unwrap());
    let reg = addr::resolve_host(mem as usize).unwrap();
    assert_eq!(heap_ptr(reg.buffer()), 0);
    assert!(residency::is_resident(reg.buffer()));
    assert_eq!(residency::stats().loose, s0.loose + 1);
    let (a, out) = (block(N), block(N));
    assert_eq!(struct_probe(&queue, &a, &reg.region, &out, Declare::Layer), 0);
    // Once it leaves, the debug check reports it.
    residency::leave(reg.buffer());
    let declared = Some(declare_now());
    assert_eq!(
        residency::check_pointer(reg.gpu(), 0, declared),
        Err(PointerFault::NotResident { region_gpu: reg.region.gpu })
    );
    residency::join(reg.buffer());
    // Joined after that declaration: stale until the encoder declares again.
    assert_eq!(
        residency::check_pointer(reg.gpu(), 0, declared),
        Err(PointerFault::Undeclared { region_gpu: reg.region.gpu })
    );
    assert_eq!(residency::check_pointer(reg.gpu(), 0, Some(declare_now())), Ok(()));
    drop(reg);
    alloc::unregister_host(mem as usize).unwrap();
    assert_eq!(residency::stats().loose, s0.loose);
    // SAFETY: allocated above with this layout.
    unsafe { std::alloc::dealloc(mem, layout) };
    for r in [a, out] {
        alloc::free_device(r.gpu, None).unwrap();
    }
}

#[test]
fn a_buffer_outside_the_heaps_is_not_resident() {
    let _g = setup();
    let device = alloc::device().unwrap();
    let stray = device.new_buffer(4096, metal::MTLResourceOptions::StorageModeShared);
    assert!(!residency::is_resident(&stray));
    let a = block(1024);
    let declared = Some(declare_now());
    assert_eq!(residency::check_pointers("k", declared, [(0, a.gpu), (1, 0)]), Ok(()));
    assert_eq!(
        residency::check_pointers("k", declared, [(0, a.gpu), (1, stray.gpu_address())])
            .unwrap_err()
            .fault,
        PointerFault::Unresolved
    );
    alloc::free_device(a.gpu, None).unwrap();
}

/// Cost of `use_resident` with 100 heaps on one encoder (recorded in the H1e note, not asserted).
#[test]
fn use_resident_cost_with_many_heaps() {
    let _g = setup();
    let s0 = residency::stats();
    // Over half of the 8 MiB shared heap: one heap each.
    let blocks: Vec<_> = (0..100).map(|_| alloc::alloc_device(5 * MIB, None).unwrap()).collect();
    let heaps = residency::stats().heaps - s0.heaps;
    assert!(heaps >= 100, "{heaps}");
    let queue = alloc::device().unwrap().new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let t = std::time::Instant::now();
    for _ in 0..1000 {
        residency::use_resident(enc);
    }
    let per_call = t.elapsed().as_nanos() as f64 / 1000.0;
    enc.end_encoding();
    eprintln!("H1e costs: use_resident with {heaps} heaps {:.2} us per call", per_call / 1e3);
    for r in blocks {
        alloc::free_device(r.gpu, None).unwrap();
    }
    alloc::release_cached();
}

/// A block sub-allocated in a shared heap after the encoder's `use_resident` bumps the heap
/// generation, so the declaration is stale and the debug check reports the block until the
/// encoder declares again. Whether `useHeap` would in fact cover such a block is recorded, not
/// asserted: the heap was already declared, so it may be resident from that call either way.
#[test]
fn a_sub_allocation_after_use_resident_makes_the_declaration_stale() {
    let _g = setup();
    alloc::release_cached();
    residency::release_empty_heaps();
    let queue = alloc::device().unwrap().new_command_queue();
    // 4 MiB words blocks: two share one 8 MiB heap.
    let (a, out) = (block(N), alloc::alloc_device(40 * MIB, None).unwrap());
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    let declared = residency::use_resident(enc);
    assert!(declared.is_current());
    let b = block(N);
    assert_eq!(heap_ptr(&b.buffer), heap_ptr(&a.buffer), "b is not in a's shared heap");
    assert!(!declared.is_current());
    assert!(residency::is_declared(&a.buffer, Some(declared)));
    assert!(!residency::is_declared(&b.buffer, Some(declared)));
    assert_eq!(
        residency::check_pointer(b.gpu, 0, Some(declared)),
        Err(PointerFault::Undeclared { region_gpu: b.gpu })
    );
    // Record what the GPU does with the stale declaration.
    for (i, (x, y)) in common::words(&a).iter_mut().zip(common::words(&b).iter_mut()).enumerate() {
        *x = i as u32;
        *y = (i as u32).wrapping_mul(5);
    }
    common::words(&out).fill(0);
    #[repr(C)]
    struct Params {
        a: u64,
        b: u64,
        out: u64,
        n: u32,
    }
    let p = Params { a: a.gpu, b: b.gpu, out: out.gpu, n: N };
    enc.set_compute_pipeline_state(&common::pipeline("h1e_struct"));
    enc.set_bytes(0, std::mem::size_of::<Params>() as u64, (&p as *const Params).cast());
    enc.dispatch_thread_groups(
        metal::MTLSize::new((N / 256) as u64, 1, 1),
        metal::MTLSize::new(256, 1, 1),
    );
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    let bad = common::words(&out)
        .iter()
        .take(N as usize)
        .enumerate()
        .filter(|&(i, &v)| v != (i as u32).wrapping_add((i as u32).wrapping_mul(15)))
        .count();
    eprintln!("sub-allocation after use_resident, no re-declaration: {bad}/{N} wrong (recorded)");
    // Declaring again covers it.
    assert_eq!(residency::check_pointer(b.gpu, 0, Some(declare_now())), Ok(()));
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    for r in [a, b, out] {
        alloc::free_device(r.gpu, None).unwrap();
    }
}

/// Sets the device budget scope with a limit `extra` bytes above what the device holds now.
fn device_budget(extra: u64) -> u64 {
    alloc::release_cached();
    residency::release_empty_heaps();
    let limit = alloc::device().unwrap().current_allocated_size() + extra;
    budget::set_scope_override(Some(BudgetScope::Device));
    budget::set_limit_override(Some(limit));
    limit
}

fn restore_budget() {
    budget::set_limit_override(None);
    budget::set_scope_override(Some(BudgetScope::Allocator));
    alloc::release_cached();
    residency::release_empty_heaps();
}

/// Review R1: a small block that needs a new shared heap is charged the whole heap, and the heap
/// is cut to the remaining budget, so `currentAllocatedSize` never passes the limit.
#[test]
fn the_device_budget_counts_new_shared_heaps() {
    let _g = setup();
    let device = alloc::device().unwrap();
    // 60 MiB is not a multiple of the 8 MiB heap: the last heap must be cut to fit.
    let limit = device_budget(60 * MIB);
    let mut held = Vec::new();
    let mut peak = 0;
    let err = loop {
        match alloc::alloc_device(MIB, None) {
            Ok(r) => held.push(r),
            Err(e) => break e,
        }
        peak = peak.max(device.current_allocated_size());
        assert!(held.len() < 1000, "never refused");
    };
    eprintln!(
        "heap mode, device budget +60 MiB: granted {} x 1 MiB, peak {} bytes over the base, \
         limit {limit}; refusal: {err}",
        held.len(),
        peak + 60 * MIB - limit
    );
    assert!(peak <= limit, "currentAllocatedSize {peak} passed the limit {limit}");
    // The room left in the last heap is granted too (60 measured; 1 MiB of slack allowed).
    assert!(held.len() >= 59, "only {} MiB granted of 60", held.len());
    assert!(matches!(err, alloc::AllocError::OverBudget { .. }), "{err}");
    for r in held {
        alloc::free_device(r.gpu, None).unwrap();
    }
    restore_budget();
}

/// Review R2: when evicting cached blocks cannot lower `currentAllocatedSize` (their shared
/// heaps still hold live blocks), the allocation is refused with the cache kept; when whole
/// heaps are cached, only those are evicted.
#[test]
fn the_device_budget_evicts_whole_heaps_only() {
    let _g = setup();
    let device = alloc::device().unwrap();
    let limit = device_budget(60 * MIB);
    let blocks: Vec<_> = (0..40).map(|_| alloc::alloc_device(MIB, None).unwrap()).collect();
    let mut by_heap: std::collections::BTreeMap<usize, Vec<_>> = Default::default();
    for r in blocks {
        by_heap.entry(heap_ptr(&r.buffer)).or_default().push(r);
    }
    assert!(by_heap.len() >= 5, "{} heaps", by_heap.len());
    // Free every other block of every heap: each heap keeps live blocks.
    let mut live = Vec::new();
    for blocks in by_heap.values_mut() {
        let mut keep = Vec::new();
        for (i, r) in blocks.drain(..).enumerate() {
            if i % 2 == 0 {
                alloc::free_device(r.gpu, None).unwrap();
            } else {
                keep.push(r);
            }
        }
        live.push(keep);
    }
    let before = alloc::stats();
    // 25 MiB gets a dedicated heap: 40 + 25 > 60, and no cached block can lower the 40.
    let err = alloc::alloc_device(25 * MIB, None).unwrap_err();
    let after = alloc::stats();
    eprintln!(
        "fragmented heaps: {err}; evicted {} bytes, cached {} -> {}",
        after.counters.evicted_bytes - before.counters.evicted_bytes,
        before.cached_bytes,
        after.cached_bytes
    );
    assert!(matches!(err, alloc::AllocError::OverBudget { .. }), "{err}");
    assert_eq!(after.counters.evicted_bytes, before.counters.evicted_bytes, "cache thrown away");
    assert_eq!(after.cached_bytes, before.cached_bytes);
    // Free the live blocks of the first two heaps: those two heaps are wholly cached.
    for r in live.drain(..2).flatten() {
        alloc::free_device(r.gpu, None).unwrap();
    }
    let before = alloc::stats();
    let heaps_before = residency::stats().heaps;
    let big = alloc::alloc_device(25 * MIB, None).unwrap();
    let after = alloc::stats();
    let evicted = after.counters.evicted_bytes - before.counters.evicted_bytes;
    eprintln!(
        "two whole heaps cached: granted, evicted {evicted} bytes, heaps {heaps_before} -> {}, \
         currentAllocatedSize {} (limit {limit})",
        residency::stats().heaps,
        device.current_allocated_size()
    );
    // One 8 MiB heap covers the 5 MiB excess; the other cached blocks stay.
    assert_eq!(evicted, 8 * MIB);
    assert!(device.current_allocated_size() <= limit);
    alloc::free_device(big.gpu, None).unwrap();
    for r in live.into_iter().flatten() {
        alloc::free_device(r.gpu, None).unwrap();
    }
    restore_budget();
}
