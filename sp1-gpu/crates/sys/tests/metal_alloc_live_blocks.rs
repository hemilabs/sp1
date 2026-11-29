//! H1a: `cuda_free_live_blocks` on Metal frees the blocks `cuda_malloc_async` handed out that are
//! still live, releases the cache (CUDA trims its pool to 0), and later `cuda_free_async` calls of
//! those blocks do nothing (the Metal form of `free_live_blocks.rs`, which needs H1b's streams). A
//! test binary of its own: afterwards every stream-ordered free of an unknown pointer is a no-op.
#![cfg(all(target_os = "macos", metal_backend))]

use std::{ffi::c_void, ptr};

use sp1_gpu_sys::{
    metal::{
        addr,
        alloc::{self, SUCCESS},
    },
    runtime::{
        cuda_free, cuda_free_async, cuda_free_live_blocks, cuda_malloc, cuda_malloc_async,
        CudaStreamHandle,
    },
};

#[test]
fn live_blocks_are_freed_and_their_later_frees_do_nothing() {
    const SIZE: usize = 64 << 20;
    // R1: this tests the per-block cache; blocks of 64 MiB would otherwise come from the arena,
    // whose `cuda_free_live_blocks` is tested in `metal_r1_arena_policy.rs`.
    std::env::set_var(alloc::ARENA_ENV, "0");
    let stream = CudaStreamHandle(ptr::without_provenance_mut(3));
    unsafe {
        let mut live: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut live, SIZE, stream) == SUCCESS);
        let mut freed: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut freed, SIZE, stream) == SUCCESS);
        assert!(cuda_free_async(freed, stream) == SUCCESS);
        // A synchronous allocation is not a stream-ordered block: it stays.
        let mut sync: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc(&mut sync, 4096) == SUCCESS);
        let before = alloc::stats();

        assert_eq!(cuda_free_live_blocks(), SIZE, "only the live async block is freed");
        let after = alloc::stats();
        assert_eq!(before.live_device_bytes - after.live_device_bytes, SIZE as u64);
        assert_eq!(before.cached_bytes, SIZE as u64);
        assert_eq!(after.cached_bytes, 0, "the cache is released, as CUDA trims its pool");
        assert!(addr::resolve_device(live as u64).is_none());
        assert!(addr::resolve_device(sync as u64).is_some());
        // The owner's stream-ordered free comes later and does nothing: not a second free.
        assert!(cuda_free_async(live, stream) == SUCCESS);
        // A synchronous free of an unknown pointer is still an error, as `cudaFree`'s.
        assert!(cuda_free(live) != SUCCESS);
        assert_eq!(alloc::last_error(), Some(alloc::AllocError::InvalidPointer));
        assert!(cuda_free(sync) == SUCCESS);
        assert!(addr::resolve_device(sync as u64).is_none());
        assert!(cuda_free(sync) != SUCCESS, "a double cudaFree is refused");
    }
}
