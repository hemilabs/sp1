//! SEC1 (residency-set lifetime, use after release): once the device has failed, the allocator's
//! wait for the streams gives up at once, while command buffers of other streams may still run.
//! Their kernels reach buffers by GPU address only, so a buffer released then could be written by
//! them after Metal hands its addresses to a new allocation. The allocator must keep such buffers
//! (allocated and resident) instead of releasing them.
//!
//! The device failure is sticky for the process, so this is a binary of its own with one test.
//! Run under `gpu-run --light` (a few MiB).
#![cfg(all(target_os = "macos", metal_backend))]

mod metal_stream_common;

use std::ffi::c_void;
use std::time::Duration;

use metal_stream_common::*;
use sp1_gpu_sys::metal::addr;
use sp1_gpu_sys::metal::alloc;
use sp1_gpu_sys::metal::residency;
use sp1_gpu_sys::metal::stream::{device_error, Stream, StreamConfig};
use sp1_gpu_sys::runtime::{cuda_free, cuda_malloc};

const N: u32 = 1 << 16;

fn config() -> StreamConfig {
    StreamConfig { order_command_buffers: true, fence_encoders: true }
}

#[test]
fn buffers_are_not_released_while_a_failed_device_may_still_run_work() {
    let running = Stream::new(config());
    let failing = Stream::new(config());

    // An allocator block, written by a slow kernel through its GPU address only.
    let mut ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `ptr` is a valid out-pointer.
    assert!(unsafe { cuda_malloc(&mut ptr, (N * 4) as usize) }.message.is_null());
    let region = addr::resolve_device(ptr as u64).expect("the block resolves").region;
    let block = region.buffer.clone();
    drop(region);
    assert_eq!(block.gpu_address(), ptr as u64);
    assert!(residency::is_resident(&block));
    fill(&block, 0);
    launch(&running, &kernels().slow_write, slow(&block, N, 100_000_000, 7), &[]);
    running.flush().must();

    // Another stream fails: the device error is set while `running`'s kernel is still busy.
    let scratch = buffer(1, 0);
    launch(&failing, &kernels().copy, copy(&scratch, &scratch, 1), &[&scratch]);
    failing.fail_next_command_buffer();
    assert!(failing.synchronize().is_err());
    assert!(device_error().is_some());
    assert!(
        running.completed_value() < running.pending_value(),
        "the slow kernel finished before the failure; the scenario needs more iterations"
    );

    // Free the block (cudaFree: waits for every stream, which gives up at once now), then release
    // the cache: the buffer is kept, resident, instead of released.
    let before = alloc::quarantined_bytes();
    // SAFETY: `ptr` came from `cuda_malloc` and is freed once.
    let _ = unsafe { cuda_free(ptr) };
    alloc::release_cached();
    assert!(
        alloc::quarantined_bytes() >= before + block.length(),
        "released {} bytes while GPU work may still run (quarantined {})",
        block.length(),
        alloc::quarantined_bytes()
    );
    assert!(residency::is_resident(&block), "the block left the residency set");
    assert!(addr::resolve_device(ptr as u64).is_none(), "the freed block still resolves");

    // The kernel still completes into the kept buffer.
    assert!(
        wait_until(Duration::from_secs(30), || running.completed_value()
            >= running.pending_value()),
        "the slow kernel did not finish"
    );
    assert_eq!(mismatches(&block, N as usize, 7), 0);
}
