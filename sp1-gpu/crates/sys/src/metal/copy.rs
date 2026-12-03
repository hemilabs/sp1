//! Copies, fills and the device-wide synchronize on Metal (H1c; PLAN sections 2.2.3, 3.1
//! "Copies / memset" and "Device info", 3.5).
//!
//! Every buffer of the allocator is a shared `MTLBuffer` (H1a), but a **device pointer is a GPU
//! address**, not a CPU address: the host never dereferences it. Each end of a copy is resolved
//! through the address map:
//! - a *device* end must be an allocator region: device memory, or pinned/registered host memory
//!   used as a device pointer (CUDA's unified addressing lets kernels and copies take it);
//! - a *host* end is either a mapped host region (pinned memory from `cuda_malloc_host`, memory
//!   registered with `cuda_host_register`, or the `contents()` of a device buffer), or else
//!   **pageable** memory, which Metal cannot reach.
//!
//! Then:
//! - **Between two mapped regions** the copy (or fill) is a blit in the stream's command buffer,
//!   through [`Stream::encode_blit`], so it is stream-ordered and asynchronous as on CUDA.
//! - **From pageable memory** (H2D): CUDA returns once the source has been read, and callers
//!   reuse it at once (`stream.cu:1436-1442`). When the stream has no work pending, the bytes are
//!   copied by the CPU straight into the destination (shared memory; nothing on the stream can
//!   still touch it). Otherwise, up to [`STAGING_MAX_BYTES`], they are copied into a new shared
//!   staging buffer (`newBufferWithBytes`) and blitted from it in stream order, with no wait: the
//!   command buffer retains the staging buffer until it completes, and is committed once
//!   [`STAGING_FLUSH_BYTES`] are staged into it. Larger uploads wait for the stream and then
//!   copy on the CPU.
//! - **Into pageable memory** (D2H): CUDA returns once the data has landed. The stream is
//!   synchronized (a host wait, counted once by `SP1_METAL_PROFILE`), then the CPU copies out
//!   of the shared source. A stream that is idle already has its last command buffers settled
//!   instead, so that a fault of the kernel that wrote the source fails the copy.
//! - **Host to host**: a blit when both ends are mapped, otherwise the CPU copies after the stream
//!   is idle (SYCL waits as well, `sycl/runtime.cpp:1029-1036`).
//! - The **synchronous** variants (`cuda_mem_set`, `cuda_mem_copy_{h2d,d2h,d2d}`) run the
//!   asynchronous one on the default stream and synchronize it (as SYCL's default queue does,
//!   `sycl/runtime.cpp:816-858`).
//!
//! A range that does not fit its region, or a device end that is not mapped, is an error that
//! names the pointer; nothing is encoded. A count of 0 does nothing. `cuda_device_synchronize`
//! waits for every stream (H1b's `synchronize_all`) and then reads the kernels' fault words
//! ([`launch::check_faults`]).

use std::ffi::c_void;
use std::sync::Arc;

use metal::{MTLResourceOptions, NSRange};

use super::addr::{self, Resolved};
use super::launch::{self, profile};
use super::status;
use super::stream::{self, Stream};
use crate::runtime::{CudaRustError, CudaStreamHandle};

/// The largest upload from pageable memory that goes through a staging buffer without waiting
/// for the stream; larger ones wait and copy on the CPU.
pub const STAGING_MAX_BYTES: u64 = 4 << 20;

/// Staged bytes after which the command buffer holding them is committed: staging buffers are
/// outside the allocator's budget and live until their command buffer completes, so a run of
/// staged uploads into one uncommitted command buffer (blits do not count toward the dispatch
/// cap) must not grow without bound.
pub const STAGING_FLUSH_BYTES: u64 = 64 << 20;

fn err(message: String) -> CudaRustError {
    status::error(format!("sp1-gpu (Metal): {message}"))
}

/// A resolved end of a copy whose `count` bytes fit its region.
fn fits(r: Resolved, ptr: u64, count: u64, what: &str) -> Result<Resolved, CudaRustError> {
    if count > r.remaining_capacity() {
        return Err(err(format!(
            "{what}: {count} bytes at {ptr:#x} run past the end of their region \
             ({} bytes from the pointer)",
            r.remaining_capacity()
        )));
    }
    Ok(r)
}

/// The device end `ptr` of a `count`-byte operation: a device region, else a mapped host region.
fn device_end(ptr: *const c_void, count: u64, what: &str) -> Result<Resolved, CudaRustError> {
    let addr = ptr as u64;
    if let Some(r) = addr::resolve_device(addr) {
        return fits(r, addr, count, what);
    }
    if let Some(r) = addr::resolve_host(ptr as usize) {
        return fits(r, addr, count, what);
    }
    Err(err(format!("{what}: {addr:#x} is not device memory of this process")))
}

/// The host end `ptr`: a mapped region, or `None` for pageable memory.
fn host_end(ptr: *const c_void, count: u64, what: &str) -> Result<Option<Resolved>, CudaRustError> {
    match addr::resolve_host(ptr as usize) {
        Some(r) => fits(r, ptr as u64, count, what).map(Some),
        None => Ok(None),
    }
}

/// Encodes a blit copy of `count` bytes from `src` to `dst` on `stream`.
fn blit_copy(
    stream: &Stream,
    src: &Resolved,
    dst: &Resolved,
    count: u64,
) -> Result<(), CudaRustError> {
    stream.encode_blit(|enc| {
        enc.copy_from_buffer(
            src.buffer(),
            src.buffer_offset(),
            dst.buffer(),
            dst.buffer_offset(),
            count,
        )
    })?;
    profile::count_blit(count);
    Ok(())
}

/// Whether nothing submitted to `stream` is still pending (GPU work or host callbacks): the
/// timeline value that covers it all, when the GPU has signaled it.
fn idle_value(stream: &Stream) -> Option<u64> {
    let pending = stream.pending_value();
    (stream.completed_value() >= pending).then_some(pending)
}

fn is_idle(stream: &Stream) -> bool {
    idle_value(stream).is_some()
}

/// Makes the stream idle: a synchronize (a host wait for `SP1_METAL_PROFILE`, counted once)
/// when it is not. When it is, its last command buffers are settled: a command buffer reports
/// its status a moment after its last signal, and [`launch::check_faults`] reads only pages of
/// completed command buffers, so a fault of a kernel that just finished is not missed. Then the
/// fault words are checked and the device error, if any, is returned.
fn quiesce(stream: &Stream) -> Result<(), CudaRustError> {
    let _wait = profile::HostWait::start(profile::WaitKind::Copy);
    match idle_value(stream) {
        Some(value) => stream.settle(value),
        None => stream.synchronize()?,
    }
    launch::check_faults();
    stream::device_error().map_or(Ok(()), Err)
}

/// `cudaMemcpyAsync(dst, src, count, HostToDevice, stream)`.
///
/// # Safety
/// `src` is valid for a read of `count` bytes; `dst` is device memory of at least `count` bytes.
pub unsafe fn copy_h2d(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    stream: &Stream,
) -> Result<(), CudaRustError> {
    let n = count as u64;
    if n == 0 {
        return stream::device_error().map_or(Ok(()), Err);
    }
    let dst = device_end(dst, n, "host-to-device copy destination")?;
    if let Some(src) = host_end(src, n, "host-to-device copy source")? {
        return blit_copy(stream, &src, &dst, n);
    }
    if n <= STAGING_MAX_BYTES && !is_idle(stream) {
        let staging = stream::device().new_buffer_with_data(
            src,
            n,
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
        );
        let full = stream.encode_blit_with(|enc, cb| {
            enc.copy_from_buffer(&staging, 0, dst.buffer(), dst.buffer_offset(), n);
            cb.staged_bytes += n;
            cb.staged_bytes >= STAGING_FLUSH_BYTES
        })?;
        profile::count_staged_upload(n);
        if full {
            stream.flush()?;
        }
        return Ok(());
    }
    quiesce(stream)?;
    // SAFETY: the destination region holds `n` bytes from `dst` (checked) and nothing on the
    // stream uses it now; the caller vouches for `src`.
    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst.cpu(), count) };
    profile::count_cpu_copy(n);
    Ok(())
}

/// `cudaMemcpyAsync(dst, src, count, DeviceToHost, stream)`.
///
/// # Safety
/// `dst` is valid for a write of `count` bytes; `src` is device memory of at least `count` bytes.
pub unsafe fn copy_d2h(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    stream: &Stream,
) -> Result<(), CudaRustError> {
    let n = count as u64;
    if n == 0 {
        return stream::device_error().map_or(Ok(()), Err);
    }
    let src = device_end(src, n, "device-to-host copy source")?;
    if let Some(dst) = host_end(dst, n, "device-to-host copy destination")? {
        return blit_copy(stream, &src, &dst, n);
    }
    quiesce(stream)?;
    // SAFETY: the source region holds `n` bytes (checked) and its writers on the stream are done;
    // the caller vouches for `dst`.
    unsafe { std::ptr::copy_nonoverlapping(src.cpu() as *const u8, dst as *mut u8, count) };
    profile::count_readback(n);
    Ok(())
}

/// `cudaMemcpyAsync(dst, src, count, DeviceToDevice, stream)`.
///
/// # Safety
/// Both are device memory of at least `count` bytes.
pub unsafe fn copy_d2d(
    dst: *const c_void,
    src: *const c_void,
    count: usize,
    stream: &Stream,
) -> Result<(), CudaRustError> {
    let n = count as u64;
    if n == 0 {
        return stream::device_error().map_or(Ok(()), Err);
    }
    let src = device_end(src, n, "device-to-device copy source")?;
    let dst = device_end(dst, n, "device-to-device copy destination")?;
    blit_copy(stream, &src, &dst, n)
}

/// `cudaMemcpyAsync(dst, src, count, HostToHost, stream)`.
///
/// # Safety
/// `src` is valid for a read and `dst` for a write of `count` bytes.
pub unsafe fn copy_h2h(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    stream: &Stream,
) -> Result<(), CudaRustError> {
    let n = count as u64;
    if n == 0 {
        return stream::device_error().map_or(Ok(()), Err);
    }
    let s = host_end(src, n, "host-to-host copy source")?;
    let d = host_end(dst, n, "host-to-host copy destination")?;
    if let (Some(s), Some(d)) = (&s, &d) {
        return blit_copy(stream, s, d, n);
    }
    quiesce(stream)?;
    // SAFETY: host pointers are CPU addresses (mapped ones too); the caller vouches for both.
    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, count) };
    profile::count_cpu_copy(n);
    Ok(())
}

/// `cudaMemsetAsync(dst, value, count, stream)`.
///
/// # Safety
/// `dst` is device memory of at least `count` bytes.
pub unsafe fn fill(
    dst: *mut c_void,
    value: u8,
    count: usize,
    stream: &Stream,
) -> Result<(), CudaRustError> {
    let n = count as u64;
    if n == 0 {
        return stream::device_error().map_or(Ok(()), Err);
    }
    let dst = device_end(dst, n, "memset destination")?;
    stream.encode_blit(|enc| {
        enc.fill_buffer(dst.buffer(), NSRange::new(dst.buffer_offset(), n), value)
    })?;
    profile::count_fill();
    Ok(())
}

/// Runs `f` on the default stream and synchronizes it (the synchronous variants).
fn on_default_and_wait(f: impl FnOnce(&Stream) -> Result<(), CudaRustError>) -> CudaRustError {
    let stream: &Arc<Stream> = Stream::default_stream();
    let result = {
        // One host wait for the whole call (a copy inside `f` may wait too).
        let _wait = profile::HostWait::start(profile::WaitKind::Copy);
        f(stream).and_then(|()| stream.synchronize())
    };
    status::from_result(result)
}

/// `cudaDeviceSynchronize`: waits for the work and host callbacks of every stream, then reads the
/// kernels' fault words.
pub fn device_synchronize() -> Result<(), CudaRustError> {
    let result = {
        let _wait = profile::HostWait::start(profile::WaitKind::DeviceSync);
        stream::synchronize_all()
    };
    launch::check_faults();
    result.and(stream::device_error().map_or(Ok(()), Err))
}

// ---- C ABI (sys/src/runtime.rs) -------------------------------------------------------------

/// `cudaMemset` (`stream.cu:1399`).
///
/// # Safety
/// `dst` is device memory of at least `count` bytes.
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_set(dst: *mut c_void, value: u8, count: usize) -> CudaRustError {
    // SAFETY: the caller's contract.
    on_default_and_wait(|s| unsafe { fill(dst, value, count, s) })
}

/// `cudaMemsetAsync` (`stream.cu:1377`).
///
/// # Safety
/// `dst` is device memory of at least `count` bytes; `stream` is null or a live stream handle.
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_set_async(
    dst: *mut c_void,
    value: u8,
    count: usize,
    stream: CudaStreamHandle,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    let stream = unsafe { stream::stream_from_handle(stream) };
    // SAFETY: the caller's contract.
    status::from_result(unsafe { fill(dst, value, count, &stream) })
}

/// `cudaMemcpy(.., HostToDevice)`.
///
/// # Safety
/// See [`copy_h2d`].
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_copy_host_to_device(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    on_default_and_wait(|s| unsafe { copy_h2d(dst, src, count, s) })
}

/// `cudaMemcpy(.., DeviceToHost)`.
///
/// # Safety
/// See [`copy_d2h`].
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_copy_device_to_host(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    on_default_and_wait(|s| unsafe { copy_d2h(dst, src, count, s) })
}

/// `cudaMemcpy(.., DeviceToDevice)`.
///
/// # Safety
/// See [`copy_d2d`].
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_copy_device_to_device(
    dst: *const c_void,
    src: *const c_void,
    count: usize,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    on_default_and_wait(|s| unsafe { copy_d2d(dst, src, count, s) })
}

/// `cudaMemcpyAsync(.., DeviceToDevice, stream)` (`stream.cu:1404`).
///
/// # Safety
/// See [`copy_d2d`]; `stream` is null or a live stream handle.
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_copy_device_to_device_async(
    dst: *const c_void,
    src: *const c_void,
    count: usize,
    stream: CudaStreamHandle,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    let stream = unsafe { stream::stream_from_handle(stream) };
    // SAFETY: the caller's contract.
    status::from_result(unsafe { copy_d2d(dst, src, count, &stream) })
}

/// `cudaMemcpyAsync(.., HostToDevice, stream)` (`stream.cu:1454`).
///
/// # Safety
/// See [`copy_h2d`]; `stream` is null or a live stream handle.
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_copy_host_to_device_async(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    stream: CudaStreamHandle,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    let stream = unsafe { stream::stream_from_handle(stream) };
    // SAFETY: the caller's contract.
    status::from_result(unsafe { copy_h2d(dst, src, count, &stream) })
}

/// `cudaMemcpyAsync(.., DeviceToHost, stream)` (`stream.cu:1539`).
///
/// # Safety
/// See [`copy_d2h`]; `stream` is null or a live stream handle.
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_copy_device_to_host_async(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    stream: CudaStreamHandle,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    let stream = unsafe { stream::stream_from_handle(stream) };
    // SAFETY: the caller's contract.
    status::from_result(unsafe { copy_d2h(dst, src, count, &stream) })
}

/// `cudaMemcpyAsync(.., HostToHost, stream)` (`stream.cu:1571`).
///
/// # Safety
/// See [`copy_h2h`]; `stream` is null or a live stream handle.
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_copy_host_to_host_async(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    stream: CudaStreamHandle,
) -> CudaRustError {
    // SAFETY: the caller's contract.
    let stream = unsafe { stream::stream_from_handle(stream) };
    // SAFETY: the caller's contract.
    status::from_result(unsafe { copy_h2h(dst, src, count, &stream) })
}

/// `cudaDeviceSynchronize` (`stream.cu:1210`).
#[no_mangle]
pub extern "C" fn cuda_device_synchronize() -> CudaRustError {
    status::from_result(device_synchronize())
}
