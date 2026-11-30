//! R1 (Wave 6b): the allocator's arena on the GPU. Blocks of at least `ARENA_MIN_BYTES` are
//! regions of a shared chunk at an offset: kernels reach them through GPU addresses in structs
//! and pointer tables (the E2 probes, with no `useResource`), copies and fills land at their
//! offset, the chunk joined the residency set once, and a freed range is reused at the same
//! address without a residency change. Chunks of 256 MiB (`SP1_METAL_ARENA_CHUNK_BYTES`), so the
//! tests hold at most ~300 MiB: run under `gpu-run --light`.
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;
#[path = "metal_h1e/common.rs"]
mod common;

use std::{ffi::c_void, sync::MutexGuard};

use common::{block, struct_probe, table_probe, words, Declare, N};
use sp1_gpu_sys::{
    metal::{
        addr, alloc,
        residency::{self, Mode, PointerFault},
    },
    runtime::{cuda_mem_copy_device_to_host, cuda_mem_set_async, CudaStreamHandle},
};

const MIB: u64 = 1 << 20;
/// 64 MiB of u32: the arena's smallest block.
const WORDS_64M: u32 = 16 << 20;

fn setup() -> MutexGuard<'static, ()> {
    std::env::set_var(residency::MODE_ENV, "set");
    std::env::set_var(alloc::ARENA_CHUNK_ENV, "256MiB");
    // The owner's opt-in shape: `auto`, where the prover's builder turns the arena on
    // (`register_metal_pool_cache`); off before that.
    std::env::set_var(alloc::ARENA_ENV, "auto");
    let guard = common::setup();
    assert_eq!(residency::mode(), Mode::Set);
    alloc::set_arena_auto(true);
    assert!(alloc::arena_enabled(), "auto, marked as the prover's, uses the arena in set mode");
    assert_eq!(alloc::arena_chunk_bytes(), 256 * MIB);
    alloc::release_cached();
    guard
}

fn attached_queue() -> metal::CommandQueue {
    let queue = alloc::device().unwrap().new_command_queue();
    residency::attach_queue(&queue);
    queue
}

#[test]
fn arena_blocks_are_reached_by_kernels_through_struct_and_table_pointers() {
    let _g = setup();
    let queue = attached_queue();
    let added = residency::stats().added;
    let before = alloc::stats();
    let (a, b, out) = (block(WORDS_64M), block(WORDS_64M), block(WORDS_64M));
    let after = alloc::stats();
    // One chunk of 256 MiB holds all three, at different offsets of one buffer.
    assert_eq!(after.arena_chunks, 1);
    assert_eq!(after.counters.arena_chunks_created - before.counters.arena_chunks_created, 1);
    assert_eq!(residency::stats().added - added, 1, "only the chunk joined the set");
    assert_eq!(a.buffer.gpu_address(), b.buffer.gpu_address());
    assert_eq!(a.buffer.gpu_address(), out.buffer.gpu_address());
    let mut offsets = [a.buffer_offset, b.buffer_offset, out.buffer_offset];
    offsets.sort_unstable();
    assert_eq!(offsets, [0, 64 * MIB, 128 * MIB]);
    for r in [&a, &b, &out] {
        assert_eq!(r.gpu, r.buffer.gpu_address() + r.buffer_offset);
        assert!(residency::is_resident(&r.buffer));
    }
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    // A freed range comes back at the same address, with no residency change.
    let b_gpu = b.gpu;
    alloc::free_device(b.gpu, None).unwrap();
    drop(b);
    let added = residency::stats().added;
    let commits = residency::stats().commits;
    let d = block(WORDS_64M);
    assert_eq!(d.gpu, b_gpu);
    assert_eq!(residency::stats().added, added);
    assert!(!residency::commit_if_changed(), "nothing to commit");
    assert_eq!(residency::stats().commits, commits);
    assert_eq!(struct_probe(&queue, &a, &d, &out, Declare::Layer), 0);
    // A pointer table in an arena block (in the range `out` left), pointing at arena blocks and
    // at blocks of their own (16 MiB, below the arena's minimum), and a block in a second chunk.
    alloc::free_device(out.gpu, None).unwrap();
    let (t0, t1) = (block(WORDS_64M / 4), block(WORDS_64M / 4));
    assert!(t0.buffer.gpu_address() != a.buffer.gpu_address(), "small blocks stay apart");
    let tbl = block(WORDS_64M);
    assert_eq!(tbl.buffer.gpu_address(), a.buffer.gpu_address());
    let out = block(WORDS_64M * 2);
    assert_eq!(alloc::stats().arena_chunks, 2, "128 MiB did not fit the 64 MiB left");
    let tables = [a.clone(), d.clone(), t0.clone(), t1.clone()];
    assert_eq!(table_probe(&queue, &tables, &tbl, &out, Declare::Layer), 0);
    for r in [&a, &d, &t0, &t1, &out, &tbl] {
        alloc::free_device(r.gpu, None).unwrap();
    }
    assert_eq!(alloc::stats().arena_live_bytes, 0);
    // With a cache cap of 0 the trim releases every empty chunk.
    sp1_gpu_sys::metal::budget::set_pool_cap_default(Some(0));
    assert_eq!(alloc::trim_pool(), 512 * MIB, "both chunks were empty");
    sp1_gpu_sys::metal::budget::set_pool_cap_default(None);
    assert_eq!(alloc::stats().arena_chunks, 0);
    alloc::release_cached();
}

/// The negative control: the chunk's membership is what makes its blocks resident. With the
/// chunk taken out of the set, the probe through arena blocks is silently wrong; back in, right.
#[test]
fn without_the_chunk_in_the_set_the_probe_is_silently_wrong() {
    let _g = setup();
    let (a, b, out) = (block(WORDS_64M), block(WORDS_64M), block(WORDS_64M));
    let bare = alloc::device().unwrap().new_command_queue();
    residency::remove_behind_the_layers_back(&a.buffer);
    let bad = struct_probe(&bare, &a, &b, &out, Declare::Nothing);
    eprintln!("arena chunk not in the set: {bad}/{N} wrong");
    assert!(bad > N / 2, "{bad}/{N} wrong without residency");
    residency::restore_behind_the_layers_back(&a.buffer);
    let queue = attached_queue();
    assert_eq!(struct_probe(&queue, &a, &b, &out, Declare::Layer), 0);
    for r in [a, b, out] {
        alloc::free_device(r.gpu, None).unwrap();
    }
    alloc::release_cached();
}

/// `SP1_METAL_POOL_ARENA=auto`: the process's mark decides (the prover's builder sets it; the
/// Groth16 helper never does), and switching it leaves handed-out blocks as they are.
#[test]
fn the_process_default_decides_and_switching_is_safe() {
    let _g = setup();
    let a = block(WORDS_64M);
    assert!(a.buffer_offset == 0 && alloc::stats().arena_live_bytes == 64 * MIB);
    alloc::set_arena_auto(false);
    assert!(!alloc::arena_enabled());
    let b = block(WORDS_64M);
    assert_eq!(alloc::stats().arena_live_bytes, 64 * MIB, "b is a block of its own");
    assert_ne!(b.buffer.gpu_address(), a.buffer.gpu_address());
    // a goes back to its chunk, b to the cache, whatever the switch says now.
    alloc::free_device(a.gpu, None).unwrap();
    assert_eq!(alloc::stats().arena_live_bytes, 0);
    alloc::free_device(b.gpu, None).unwrap();
    alloc::set_arena_auto(true);
    assert!(alloc::arena_enabled());
    alloc::release_cached();
    assert_eq!(alloc::stats().arena_chunks, 0);
}

#[test]
fn copies_and_fills_land_at_the_block_offset() {
    let _g = setup();
    let (a, b, c) = (block(WORDS_64M), block(WORDS_64M), block(WORDS_64M));
    assert_eq!(a.buffer.gpu_address(), c.buffer.gpu_address());
    for r in [&a, &b, &c] {
        words(r).fill(0x1111_1111);
    }
    let stream = CudaStreamHandle(std::ptr::null_mut());
    // SAFETY: b is a live device block of 64 MiB.
    let e = unsafe { cuda_mem_set_async(b.gpu as *mut c_void, 0xab, (64 * MIB) as usize, stream) };
    assert!(e == alloc::SUCCESS);
    let mut host = vec![0u32; WORDS_64M as usize];
    // SAFETY: host holds 64 MiB; the copy waits for the default stream.
    let e = unsafe {
        cuda_mem_copy_device_to_host(
            host.as_mut_ptr() as *mut c_void,
            b.gpu as *const c_void,
            (64 * MIB) as usize,
        )
    };
    assert!(e == alloc::SUCCESS);
    assert!(host.iter().all(|&w| w == 0xabab_abab), "the fill reached b");
    assert!(words(&a).iter().all(|&w| w == 0x1111_1111), "a untouched");
    assert!(words(&c).iter().all(|&w| w == 0x1111_1111), "c untouched");
    // A copy from an offset inside the block.
    words(&c)[1000] = 42;
    let mut one = 0u32;
    // SAFETY: 4 bytes inside c.
    let e = unsafe {
        cuda_mem_copy_device_to_host(
            (&mut one as *mut u32).cast(),
            (c.gpu + 4000) as *const c_void,
            4,
        )
    };
    assert!(e == alloc::SUCCESS);
    assert_eq!(one, 42);
    for r in [&a, &b, &c] {
        alloc::free_device(r.gpu, None).unwrap();
    }
    alloc::release_cached();
    assert_eq!(alloc::stats().arena_chunks, 0, "release_cached releases empty chunks");
}

#[test]
fn the_debug_check_resolves_arena_blocks_and_rejects_freed_ones() {
    let _g = setup();
    let (a, b) = (block(WORDS_64M), block(WORDS_64M));
    assert_eq!(residency::check_pointer(a.gpu + 100, 4, None), Ok(()));
    assert_eq!(residency::check_pointer(b.gpu, 64 * MIB, None), Ok(()));
    assert!(matches!(
        residency::check_pointer(b.gpu, 64 * MIB + 4, None),
        Err(PointerFault::OutOfRange { .. })
    ));
    let freed = b.gpu;
    alloc::free_device(b.gpu, None).unwrap();
    assert_eq!(residency::check_pointer(freed, 0, None), Err(PointerFault::Unresolved));
    assert!(addr::resolve_device(freed).is_none());
    alloc::free_device(a.gpu, None).unwrap();
    alloc::release_cached();
}
