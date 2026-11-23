//! The runtime's status values on Metal (H1d; PLAN errata E-W0-6): the three error sentinels and
//! the default stream that `runtime.rs` declares as `extern` statics, and [`error`], which turns a
//! message into the `CudaRustError` every other Metal runtime function returns on failure.
//!
//! The encoding is the SYCL build's (`lib/sycl/sycl_errors.c`): success, out of memory and not
//! ready are told apart by `message` (null, 1, 2); any other error carries a NUL-terminated
//! message string, which `sp1-gpu-cudart`'s `OtherError` prints. CUDA uses
//! `cudaGetErrorString` pointers instead (`lib/runtime/exception.cu`); callers only ever compare
//! with the statics, so the values themselves are not visible above `sys`.

use std::{
    collections::HashMap,
    ffi::{c_char, CString},
    sync::{Mutex, OnceLock},
};

use crate::runtime::{CudaRustError, CudaStreamHandle};

/// A `CudaRustError` that can be a `static` (it holds a raw pointer, so it is not `Sync`): the
/// statics below are never written and point at nothing or at static memory.
#[repr(transparent)]
pub struct StaticError(pub CudaRustError);

// SAFETY: the value is immutable and its pointer is null, a small sentinel, or static memory.
unsafe impl Sync for StaticError {}

/// A `CudaStreamHandle` that can be a `static` (see [`StaticError`]).
#[repr(transparent)]
pub struct StaticStream(pub CudaStreamHandle);

// SAFETY: the value is immutable and is the null handle.
unsafe impl Sync for StaticStream {}

/// Success: a null message (SYCL's encoding).
#[no_mangle]
pub static CUDA_SUCCESS_CSL: StaticError = StaticError(CudaRustError { message: std::ptr::null() });

/// Out of device memory: message `1`.
#[no_mangle]
pub static CUDA_OUT_OF_MEMORY: StaticError =
    StaticError(CudaRustError { message: std::ptr::without_provenance::<c_char>(1) });

/// Not ready (a stream or event query of unfinished work): message `2`.
#[no_mangle]
pub static CUDA_ERROR_NOT_READY_SLOP: StaticError =
    StaticError(CudaRustError { message: std::ptr::without_provenance::<c_char>(2) });

/// The default stream: the null handle, as on CUDA (`cudaStreamDefault`) and SYCL. The stream
/// functions (H1b) take null as the device's default queue.
#[no_mangle]
pub static DEFAULT_STREAM: StaticStream = StaticStream(CudaStreamHandle(std::ptr::null_mut()));

/// Success, for the Metal runtime's own functions.
pub const SUCCESS: CudaRustError = CudaRustError { message: std::ptr::null() };

/// Out of memory, for the Metal runtime's own functions.
pub const OUT_OF_MEMORY: CudaRustError =
    CudaRustError { message: std::ptr::without_provenance::<c_char>(1) };

/// Not ready, for the Metal runtime's own functions.
pub const NOT_READY: CudaRustError =
    CudaRustError { message: std::ptr::without_provenance::<c_char>(2) };

/// The error for `message`: a pointer to a NUL-terminated copy of it that lives as long as the
/// process. Each distinct message is stored once, so a message repeated in a loop does not leak
/// more memory. An interior NUL is replaced by `?`; an empty message becomes `"Metal error"`.
pub fn error(message: impl AsRef<str>) -> CudaRustError {
    static MESSAGES: OnceLock<Mutex<HashMap<String, &'static std::ffi::CStr>>> = OnceLock::new();
    let message = message.as_ref();
    let message = if message.is_empty() { "Metal error" } else { message };
    let mut messages =
        MESSAGES.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = messages.get(message) {
        return CudaRustError { message: c.as_ptr() };
    }
    let c: &'static std::ffi::CStr = Box::leak(
        CString::new(message.replace('\0', "?")).expect("NULs were replaced").into_boxed_c_str(),
    );
    messages.insert(message.to_owned(), c);
    CudaRustError { message: c.as_ptr() }
}

/// The message of an error made by [`error`] (None for success and the two sentinels).
///
/// # Safety
///
/// `e` must be one of the statics or constants above, or come from [`error`].
pub unsafe fn message(e: CudaRustError) -> Option<&'static str> {
    if (e.message as usize) <= 2 {
        return None;
    }
    // SAFETY: by the contract, a pointer above 2 came from `error`, which leaks a CStr.
    unsafe { std::ffi::CStr::from_ptr(e.message) }.to_str().ok()
}

/// `Ok(())` for [`SUCCESS`], else the error (H1b).
pub fn to_result(e: CudaRustError) -> Result<(), CudaRustError> {
    if e == SUCCESS {
        Ok(())
    } else {
        Err(e)
    }
}

/// [`SUCCESS`] for `Ok`, else the error (H1b).
pub fn from_result(result: Result<(), CudaRustError>) -> CudaRustError {
    match result {
        Ok(()) => SUCCESS,
        Err(e) => e,
    }
}
