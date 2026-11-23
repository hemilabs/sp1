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
        assert!(residency::is_resident(&r.buffer));
    }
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
    assert_eq!(
        residency::check_pointer(reg.gpu(), 0),
        Err(PointerFault::NotResident { region_gpu: reg.region.gpu })
    );
    residency::join(reg.buffer());
    assert_eq!(residency::check_pointer(reg.gpu(), 0), Ok(()));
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
    assert_eq!(residency::check_pointers("k", [(0, a.gpu), (1, 0)]), Ok(()));
    assert_eq!(
        residency::check_pointers("k", [(0, a.gpu), (1, stray.gpu_address())]).unwrap_err().fault,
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
