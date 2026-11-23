//! H1e: the residency layer in its residency-set mode (`docs/metal-port/PLAN.md` sections 3.0
//! and 3.3; `SP1_METAL_RESIDENCY=set`). The heap fallback is `metal_residency_heap.rs` (the mode
//! is chosen once per process).
//!
//! The critic's struct-pointer probe (E2) runs through allocator memory with no `useResource`:
//! it is right when the queue carries the layer's set, and wrong (status still Completed) on a
//! queue without it. The debug check catches a buffer that was taken out of the set.
//! Run under `gpu-run --light`: no test holds more than about 100 MiB.
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;
#[path = "metal_h1e/common.rs"]
mod common;

use std::{sync::MutexGuard, time::Instant};

use common::{block, struct_probe, table_probe, words, Declare, N};
use sp1_gpu_sys::metal::{
    addr, alloc,
    residency::{self, Mode, PointerFault},
};

fn setup() -> MutexGuard<'static, ()> {
    std::env::set_var(residency::MODE_ENV, "set");
    let guard = common::setup();
    assert_eq!(residency::mode(), Mode::Set);
    guard
}

fn attached_queue() -> metal::CommandQueue {
    let queue = alloc::device().unwrap().new_command_queue();
    residency::attach_queue(&queue);
    queue
}

#[test]
fn auto_picks_the_set_only_on_verified_chips() {
    use residency::Mode::{Heap, Set};
    assert_eq!(Mode::select(None, "Apple M5 Max", true), Ok(Set));
    assert_eq!(Mode::select(Some("auto"), "Apple M5", true), Ok(Set));
    assert_eq!(Mode::select(Some(" "), "Apple M5 Pro", true), Ok(Set));
    // Chips without probe results (E-W0-14) start on the heap fallback.
    for chip in ["Apple M1", "Apple M2 Max", "Apple M3 Pro", "Apple M4", "AMD Radeon Pro"] {
        assert_eq!(Mode::select(None, chip, true), Ok(Heap), "{chip}");
    }
    assert_eq!(Mode::select(None, "Apple M5 Max", false), Ok(Heap));
    assert_eq!(Mode::select(Some("set"), "Apple M2", true), Ok(Set));
    assert_eq!(Mode::select(Some("heap"), "Apple M5 Max", true), Ok(Heap));
    assert!(Mode::select(Some("set"), "Apple M5 Max", false)
        .unwrap_err()
        .contains("no MTLResidencySet"));
    assert!(Mode::select(Some("bind"), "Apple M5 Max", true).unwrap_err().contains("expected"));
}

#[test]
fn the_struct_pointer_probe_passes_with_no_use_resource() {
    let _g = setup();
    let queue = attached_queue();
    let (a, b, out) = (block(N), block(N), block(N));
    for r in [&a, &b, &out] {
        assert!(residency::is_resident(&r.buffer));
    }
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    // The pointer table in device memory: the table and its four targets are only pointers.
    let tables = [block(N), block(N), block(N), block(N)];
    let tbl = block(8);
    assert_eq!(table_probe(&queue, &tables, &tbl, &out, Declare::Layer), 0);
    // Interior pointers (pointer arithmetic) resolve into resident regions.
    let p = a.gpu + 4096;
    assert_eq!(residency::check_pointer(p, 4096, None), Ok(()));
    for r in [a, b, out, tbl].into_iter().chain(tables) {
        alloc::free_device(r.gpu, None).unwrap();
    }
}

/// The negative control (E2): buffers the allocator handed out but that are not in the set give
/// wrong results with status Completed. If this ever passes, the probe no longer shows that
/// residency is needed and the positive test above proves nothing.
///
/// The control takes fresh buffers out of the set before their first use. Detaching the set from
/// the queue, or using a queue that never had it, is recorded but not asserted: once a set is
/// committed its members stayed resident for other queues of the device as well in these runs
/// (see the H1e note), so only membership is a reliable control.
#[test]
fn without_membership_the_probe_is_silently_wrong() {
    let _g = setup();
    let (a, b, out) = (block(N), block(N), block(N));
    let bare = alloc::device().unwrap().new_command_queue();
    for r in [&a, &b, &out] {
        residency::remove_behind_the_layers_back(&r.buffer);
    }
    let bad = struct_probe(&bare, &a, &b, &out, Declare::Nothing);
    eprintln!("buffers not in the set: {bad}/{N} wrong");
    assert!(bad > N / 2, "{bad}/{N} wrong without residency");
    for r in [&a, &b, &out] {
        residency::restore_behind_the_layers_back(&r.buffer);
    }
    let queue = attached_queue();
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    // Recorded only: a queue without the set, after the set was committed.
    let bad = struct_probe(&bare, &a, &b, &out, Declare::Nothing);
    eprintln!("committed members on a queue without the set: {bad}/{N} wrong");
    residency::detach_queue(&queue);
    let bad = struct_probe(&queue, &a, &b, &out, Declare::Nothing);
    eprintln!("committed members after detaching the set: {bad}/{N} wrong");
    for r in [a, b, out] {
        alloc::free_device(r.gpu, None).unwrap();
    }
}

#[test]
fn the_debug_check_catches_a_non_resident_buffer() {
    let _g = setup();
    let queue = attached_queue();
    let (a, b, out) = (block(N), block(N), block(N));
    let args = [(0, a.gpu), (1, b.gpu), (2, out.gpu)];
    assert_eq!(residency::check_pointers("h1e_struct", None, args), Ok(()));
    // Deliberately non-resident: `b` leaves the set without the layer knowing.
    residency::remove_behind_the_layers_back(&b.buffer);
    assert!(!residency::is_resident(&b.buffer));
    let before = residency::stats();
    let err = residency::check_pointers("h1e_struct", None, args).unwrap_err();
    assert_eq!(err.kernel, "h1e_struct");
    assert_eq!(err.arg, 1);
    assert_eq!(err.addr, b.gpu);
    assert_eq!(err.fault, PointerFault::NotResident { region_gpu: b.gpu });
    let text = err.to_string();
    assert!(
        text.contains("h1e_struct") && text.contains("argument 1") && text.contains("not resident"),
        "{text}"
    );
    let after = residency::stats();
    assert_eq!(after.pointer_failures, before.pointer_failures + 1);
    // An interior pointer of that buffer is caught as well, and so is the same pointer inside
    // a pointer table.
    assert!(residency::check_pointer(b.gpu + 100, 4, None).is_err());
    let err =
        residency::check_pointer_table("h1e_table", None, &[a.gpu, 0, b.gpu + 64]).unwrap_err();
    assert_eq!(err.arg, 2);
    // What the check prevents: the kernel is wrong, with no error.
    let bad = struct_probe(&queue, &a, &b, &out, Declare::Layer);
    eprintln!("one buffer missing from the set: {bad}/{N} wrong");
    assert!(bad > 0);
    residency::restore_behind_the_layers_back(&b.buffer);
    assert_eq!(residency::check_pointers("h1e_struct", None, args), Ok(()));
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    for r in [a, b, out] {
        alloc::free_device(r.gpu, None).unwrap();
    }
}

#[test]
fn the_debug_check_reports_unresolved_and_out_of_range_pointers() {
    let _g = setup();
    let a = block(1024);
    assert_eq!(residency::check_pointer(0, 0, None), Ok(()), "null is allowed");
    assert_eq!(residency::check_pointer(a.gpu, 4096, None), Ok(()));
    assert_eq!(
        residency::check_pointer(a.gpu + 4000, 200, None),
        Err(PointerFault::OutOfRange { len: 200, remaining: 96 })
    );
    assert_eq!(residency::check_pointer(0x10, 0, None), Err(PointerFault::Unresolved));
    // A host pointer is not a device pointer.
    let host = [0u8; 64];
    assert_eq!(
        residency::check_pointer(host.as_ptr() as u64, 0, None),
        Err(PointerFault::Unresolved)
    );
    // Freed memory (in the cache) does not resolve, though it stays a member.
    let gpu = a.gpu;
    let buffer = a.buffer.clone();
    drop(a);
    alloc::free_device(gpu, None).unwrap();
    assert_eq!(residency::check_pointer(gpu, 0, None), Err(PointerFault::Unresolved));
    assert!(residency::is_resident(&buffer));
    drop(buffer);
    alloc::release_cached();
}

#[test]
fn the_set_is_committed_only_when_membership_changed() {
    let _g = setup();
    let queue = attached_queue();
    // Settle: whatever setup changed is committed.
    residency::commit_if_changed();
    let s0 = residency::stats();
    assert!(!residency::has_uncommitted_changes());
    // A fresh block joins (uncommitted until the next flush).
    let a = block(16 * 1024);
    let s1 = residency::stats();
    assert_eq!(s1.added, s0.added + 1);
    assert_eq!(s1.members, s0.members + 1);
    assert!(residency::has_uncommitted_changes());
    assert_eq!(s1.commits, s0.commits);
    // The first flush commits once, the next ones skip.
    let (x, y, out) = (block(N), block(N), block(N));
    assert_eq!(struct_probe(&queue, &x, &y, &out, Declare::Layer), 0);
    let s2 = residency::stats();
    assert_eq!(s2.commits, s1.commits + 1);
    assert_eq!(struct_probe(&queue, &x, &y, &out, Declare::Layer), 0);
    let s3 = residency::stats();
    assert_eq!(s3.commits, s2.commits);
    assert!(s3.skipped_commits > s2.skipped_commits);
    // Free and allocate the same class again: the cached block is reused, no membership change.
    let gpu = a.gpu;
    drop(a);
    alloc::free_device(gpu, None).unwrap();
    let a = block(16 * 1024);
    let s4 = residency::stats();
    assert_eq!((s4.added, s4.removed, s4.members), (s3.added, s3.removed, s3.members));
    assert!(!residency::has_uncommitted_changes());
    // A real release removes the members and commits at once (release_done).
    for r in [a, x, y, out] {
        alloc::free_device(r.gpu, None).unwrap();
    }
    alloc::release_cached();
    let s5 = residency::stats();
    assert_eq!(s5.removed, s4.removed + 4);
    assert_eq!(s5.members, s4.members - 4);
    assert_eq!(s5.commits, s4.commits + 1);
    assert!(!residency::has_uncommitted_changes());
    assert_eq!(residency::set_allocation_count(), s5.members);
}

/// A released buffer's memory is returned when the allocator releases it, not at some later
/// flush: the set's removal is committed in `release_done`.
#[test]
fn released_memory_is_returned_at_once() {
    let _g = setup();
    let device = alloc::device().unwrap();
    let before = device.current_allocated_size();
    let a = block(16 << 20); // 64 MiB
    words(&a).fill(7);
    residency::commit_if_changed();
    let held = device.current_allocated_size();
    assert!(held >= before + (64 << 20), "{before} -> {held}");
    let gpu = a.gpu;
    drop(a);
    alloc::free_device(gpu, None).unwrap();
    alloc::release_cached();
    let after = device.current_allocated_size();
    eprintln!("currentAllocatedSize {before} -> {held} -> {after}");
    assert!(after + (60 << 20) <= held, "{held} -> {after}: the set still holds the buffer");
}

/// Pinned and registered host memory join the set as well: a kernel reaches both through a
/// struct pointer.
#[test]
fn host_memory_is_resident_too() {
    let _g = setup();
    let queue = attached_queue();
    let pinned = alloc::alloc_host(N as u64 * 4).unwrap();
    assert!(residency::is_resident(&pinned.buffer));
    // Registered memory: page-aligned heap memory of the caller.
    let layout = std::alloc::Layout::from_size_align(N as usize * 4, 16384).unwrap();
    // SAFETY: a non-zero layout.
    let mem = unsafe { std::alloc::alloc_zeroed(layout) };
    // SAFETY: the memory stays alive until it is unregistered.
    let backed = unsafe { alloc::register_host(mem as usize, N as u64 * 4) }.unwrap();
    assert!(backed, "Metal refused to wrap page-aligned memory");
    let reg = addr::resolve_host(mem as usize).unwrap();
    assert!(residency::is_resident(reg.buffer()));
    let out = block(N);
    // a = pinned, b = registered, out = device.
    assert_eq!(struct_probe(&queue, &pinned, &reg.region, &out, Declare::Layer), 0);
    drop(reg);
    alloc::unregister_host(mem as usize).unwrap();
    // SAFETY: allocated above with this layout.
    unsafe { std::alloc::dealloc(mem, layout) };
    let cpu = pinned.cpu;
    drop(pinned);
    alloc::free_host(cpu).unwrap();
    alloc::free_device(out.gpu, None).unwrap();
}

/// Allocation and frees on several threads keep membership exact.
#[test]
fn membership_is_exact_under_concurrency() {
    let _g = setup();
    alloc::release_cached();
    let base = residency::stats().members;
    std::thread::scope(|s| {
        for t in 0..8u64 {
            s.spawn(move || {
                let mut held = Vec::new();
                for i in 0..200u64 {
                    let bytes = 4096 * (1 + (i * 7 + t) % 64);
                    let r = alloc::alloc_device(bytes, None).unwrap();
                    assert!(residency::is_resident(&r.buffer));
                    assert_eq!(residency::check_pointer(r.gpu, bytes, None), Ok(()));
                    held.push(r);
                    if i % 3 == 0 {
                        let r = held.remove(0);
                        alloc::free_device(r.gpu, None).unwrap();
                    }
                }
                for r in held {
                    alloc::free_device(r.gpu, None).unwrap();
                }
            });
        }
    });
    alloc::release_cached();
    let s = residency::stats();
    assert_eq!(s.members, base, "{s:?}");
    assert_eq!(residency::set_allocation_count(), s.members);
}

/// Allocates 2,000 fresh 64 KiB blocks, commits their adds, and releases them: returns
/// (µs per allocation, µs per `addAllocation:`, µs for the commit, ms for the release).
fn commit_round() -> (f64, f64, f64, f64) {
    residency::commit_if_changed();
    let s0 = residency::stats();
    let t = Instant::now();
    let blocks: Vec<_> = (0..2000).map(|_| block(16 * 1024)).collect();
    let alloc_ns = t.elapsed().as_nanos() as f64;
    let s1 = residency::stats();
    let t = Instant::now();
    assert!(residency::commit_if_changed());
    let commit_ns = t.elapsed().as_nanos() as f64;
    for r in blocks {
        alloc::free_device(r.gpu, None).unwrap();
    }
    let t = Instant::now();
    alloc::release_cached();
    let release_ms = t.elapsed().as_secs_f64() * 1e3;
    (alloc_ns / 2000e3, (s1.add_ns - s0.add_ns) as f64 / 2000e3, commit_ns / 1e3, release_ms)
}

/// Cost of joining and committing (recorded in the H1e note, not asserted). The commit is
/// measured twice: before this test attaches a queue (with the `costs` filter alone, no queue
/// in the process has carried the set), and with a live attached queue that has run a kernel,
/// which is the production case and costs much more (H1e review).
#[test]
fn join_and_commit_costs() {
    let _g = setup();
    for _ in 0..2 {
        let (alloc_us, add_us, commit_us, release_ms) = commit_round();
        eprintln!(
            "H1e costs: no live attached queue: 2000 fresh 64 KiB blocks {alloc_us:.2} us/alloc \
             (addAllocation {add_us:.2} us/add), commit of 2000 adds {commit_us:.1} us, release \
             of 2000 blocks with one commit {release_ms:.1} ms"
        );
    }
    let queue = attached_queue();
    let (a, b, out) = (block(N), block(N), block(N));
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    for _ in 0..3 {
        let (alloc_us, add_us, commit_us, release_ms) = commit_round();
        eprintln!(
            "H1e costs: live attached queue after a kernel: 2000 fresh 64 KiB blocks \
             {alloc_us:.2} us/alloc (addAllocation {add_us:.2} us/add), commit of 2000 adds \
             {commit_us:.1} us, release of 2000 blocks with one commit {release_ms:.1} ms"
        );
    }
    // A single add, as at a flush after one fresh allocation.
    residency::commit_if_changed();
    let one = block(16 * 1024);
    let t = Instant::now();
    assert!(residency::commit_if_changed());
    eprintln!(
        "H1e costs: live attached queue: commit of 1 add {:.1} us",
        t.elapsed().as_nanos() as f64 / 1e3
    );
    alloc::free_device(one.gpu, None).unwrap();
    // The unchanged check, idle and while another thread allocates, frees and checks pointers
    // (it takes no lock, so the other thread cannot delay it).
    let skip = || {
        let t = Instant::now();
        let mut worst = 0u128;
        for _ in 0..100_000 {
            let t1 = Instant::now();
            residency::commit_if_changed();
            worst = worst.max(t1.elapsed().as_nanos());
        }
        (t.elapsed().as_nanos() as f64 / 100_000.0, worst)
    };
    residency::commit_if_changed();
    let (idle, idle_worst) = skip();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let (busy, busy_worst) = std::thread::scope(|sc| {
        sc.spawn(|| {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let r = alloc::alloc_device(4096, None).unwrap();
                let _ = residency::check_pointer(r.gpu, 0, None);
                let _ = residency::stats();
                alloc::free_device(r.gpu, None).unwrap();
            }
        });
        let m = skip();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        m
    });
    eprintln!(
        "H1e costs: unchanged commit check {idle:.1} ns (worst {idle_worst} ns), with another \
         thread allocating {busy:.1} ns (worst {busy_worst} ns)"
    );
    for r in [a, b, out] {
        alloc::free_device(r.gpu, None).unwrap();
    }
    alloc::release_cached();
}
