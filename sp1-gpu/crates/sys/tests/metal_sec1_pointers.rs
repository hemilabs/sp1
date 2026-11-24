//! SEC1: the unsafe C ABI's pointer resolution through the address map, with stale, foreign,
//! interior and out-of-range pointers. Every case must be an error that touches no memory, never
//! a copy into whatever happens to be mapped. Run under `gpu-run --light` (a few MiB).
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::sync::Mutex;

use sp1_gpu_sys::metal::{addr, status};
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_free_async, cuda_free_host, cuda_host_register, cuda_host_unregister,
    cuda_malloc, cuda_malloc_host, cuda_mem_copy_device_to_device, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device, cuda_mem_set, CudaRustError, CudaStreamHandle,
};

/// The allocator and address map are process-wide; the tests take turns.
static LOCK: Mutex<()> = Mutex::new(());

fn ok(e: CudaRustError) -> bool {
    e.message.is_null()
}

fn message(e: CudaRustError) -> String {
    // SAFETY: every error the Metal runtime returns is one of `status`'s values.
    unsafe { status::message(e) }.map(str::to_owned).unwrap_or_else(|| "<no message>".into())
}

fn malloc(n: usize) -> *mut c_void {
    let mut p = std::ptr::null_mut();
    // SAFETY: `p` is a valid out-pointer.
    assert!(ok(unsafe { cuda_malloc(&mut p, n) }));
    p
}

fn malloc_host(n: usize) -> *mut c_void {
    let mut p = std::ptr::null_mut();
    // SAFETY: `p` is a valid out-pointer.
    assert!(ok(unsafe { cuda_malloc_host(&mut p, n) }));
    p
}

/// GPU addresses and CPU addresses are different namespaces, and a device end of a copy may be
/// either (pinned memory is a valid device pointer on CUDA). A stale device pointer that happened
/// to equal a mapped CPU address would be resolved as that host memory. Check that the two ranges
/// do not meet on this machine, for a spread of block sizes.
#[test]
fn gpu_and_cpu_addresses_do_not_overlap() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sizes = [4096usize, 1 << 16, 1 << 20, 16 << 20];
    let dev: Vec<*mut c_void> = sizes.iter().map(|&n| malloc(n)).collect();
    let host: Vec<*mut c_void> = sizes.iter().map(|&n| malloc_host(n)).collect();
    for &d in &dev {
        assert!(addr::resolve_host(d as usize).is_none(), "device pointer {d:p} is a CPU address");
    }
    for &h in &host {
        assert!(addr::resolve_device(h as u64).is_none(), "host pointer {h:p} is a GPU address");
    }
    let lo_gpu = dev.iter().map(|&p| p as u64).min().unwrap();
    let lo_cpu = host.iter().map(|&p| p as u64).min().unwrap();
    eprintln!("SEC1 address ranges: GPU from {lo_gpu:#x}, CPU (pinned) from {lo_cpu:#x}");
    for d in dev {
        // SAFETY: from `cuda_malloc`, freed once.
        assert!(ok(unsafe { cuda_free(d) }));
    }
    for h in host {
        // SAFETY: from `cuda_malloc_host`, freed once.
        assert!(ok(unsafe { cuda_free_host(h) }));
    }
}

#[test]
fn stale_double_interior_and_foreign_frees_are_errors() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let d = malloc(1 << 16);
    let h = malloc_host(1 << 16);
    // SAFETY (all calls below): each must fail before touching memory, or frees a live block once.
    unsafe {
        // Interior pointers are not allocations.
        assert!(!ok(cuda_free((d as *mut u8).add(64) as _)));
        assert!(!ok(cuda_free_host((h as *mut u8).add(64) as _)));
        // Device and pinned memory are not each other's.
        assert!(!ok(cuda_free(h)));
        assert!(!ok(cuda_free_host(d)));
        assert!(!ok(cuda_host_unregister(h)));
        // Free once, then the stale pointer is refused by free and by every copy.
        assert!(ok(cuda_free(d)));
        assert!(!ok(cuda_free(d)));
        assert!(!ok(cuda_free_async(d, CudaStreamHandle(std::ptr::null_mut()))));
        let mut buf = vec![0u8; 64];
        let e = cuda_mem_copy_device_to_host(buf.as_mut_ptr() as _, d, 64);
        assert!(message(e).contains("not device memory"), "{}", message(e));
        let e = cuda_mem_copy_host_to_device(d, buf.as_ptr() as _, 64);
        assert!(message(e).contains("not device memory"), "{}", message(e));
        assert!(!ok(cuda_mem_set(d, 0, 64)));
        assert!(ok(cuda_free_host(h)));
        assert!(!ok(cuda_free_host(h)));
    }
}

#[test]
fn out_of_range_and_wrapping_counts_are_errors() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let a = malloc(4096);
    let b = malloc(4096);
    let cap = addr::resolve_device(a as u64).unwrap().remaining_capacity() as usize;
    let mut host = vec![0u8; 16];
    // SAFETY (all calls below): each must fail before touching memory.
    unsafe {
        for count in [cap + 1, usize::MAX, usize::MAX - 8, 1 << 62] {
            let e = cuda_mem_copy_device_to_device(b, a, count);
            assert!(message(e).contains("run past the end"), "{count}: {}", message(e));
            let e = cuda_mem_copy_device_to_host(host.as_mut_ptr() as _, a, count);
            assert!(message(e).contains("run past the end"), "{count}: {}", message(e));
            assert!(!ok(cuda_mem_set(a, 0, count)));
        }
        // A pointer one past the capacity is not the next block.
        let end = (a as *mut u8).add(cap) as *const c_void;
        let r = addr::resolve_device(end as u64);
        assert!(r.as_ref().is_none_or(|r| r.offset == 0), "{r:?}");
        // Near the top of the address space.
        let top = (u64::MAX - 3) as *const c_void;
        assert!(!ok(cuda_mem_copy_device_to_host(host.as_mut_ptr() as _, top, 4)));
        // Registration of a range past the end of the address space.
        assert!(!ok(cuda_host_register(host.as_ptr() as _, usize::MAX)));
        assert!(!ok(cuda_host_register(top, 64)));
        assert!(ok(cuda_free(a)) && ok(cuda_free(b)));
    }
    drop(host);
}
