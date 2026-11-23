//! H1a: `cuda_free_live_blocks` on Metal frees the blocks `cuda_malloc_async` handed out that are
//! still live, and later frees of them do nothing (the Metal form of `free_live_blocks.rs`, which
//! needs H1b's streams). A test binary of its own: afterwards every free in the process is a no-op.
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
        assert_eq!(after.cached_bytes, before.cached_bytes, "the cache is untouched");
        assert!(addr::resolve_device(live as u64).is_none());
        assert!(addr::resolve_device(sync as u64).is_some());
        // The owner's free comes later and does nothing: not a second free.
        assert!(cuda_free_async(live, stream) == SUCCESS);
        assert!(cuda_free(sync) == SUCCESS);
        assert!(addr::resolve_device(sync as u64).is_none());
    }
}
