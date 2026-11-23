//! The `CudaRustError` values the Metal runtime returns (H1b).
//!
//! `sp1-gpu-cudart` tells results apart by comparing the whole value with the `CUDA_SUCCESS_CSL`,
//! `CUDA_OUT_OF_MEMORY` and `CUDA_ERROR_NOT_READY_SLOP` statics (`cuda/src/error.rs:33-42`), so the
//! three must be distinct and every other error must carry a real C string. The encoding is the
//! SYCL backend's (`lib/sycl/sycl_errors.c:10-12`): success is a null message, out of memory is 1
//! and not ready is 2. H1d exports the `#[no_mangle]` statics (PLAN errata E-W0-6) with exactly
//! these values.

use std::ffi::{CStr, CString};

use crate::runtime::CudaRustError;

/// `CUDA_SUCCESS_CSL` on Metal.
pub const SUCCESS: CudaRustError = CudaRustError { message: std::ptr::null() };

/// `CUDA_OUT_OF_MEMORY` on Metal.
pub const OUT_OF_MEMORY: CudaRustError = CudaRustError { message: std::ptr::without_provenance(1) };

/// `CUDA_ERROR_NOT_READY_SLOP` on Metal.
pub const NOT_READY: CudaRustError = CudaRustError { message: std::ptr::without_provenance(2) };

/// An error with a fixed message.
pub const fn error(message: &'static CStr) -> CudaRustError {
    CudaRustError { message: message.as_ptr() }
}

/// An error with a message built at run time. The string is leaked: errors are rare and sticky,
/// and the caller may keep the value for as long as it likes.
pub fn error_owned(message: String) -> CudaRustError {
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    CudaRustError { message: Box::leak(message.into_boxed_c_str()).as_ptr() }
}

/// The message of an error (`None` for the three special values).
pub fn message(error: CudaRustError) -> Option<String> {
    if error == SUCCESS || error == OUT_OF_MEMORY || error == NOT_READY {
        return None;
    }
    // SAFETY: every other value this backend returns points at a NUL-terminated string that is
    // never freed (`error`, `error_owned`).
    Some(unsafe { CStr::from_ptr(error.message) }.to_string_lossy().into_owned())
}

/// `Ok(())` for [`SUCCESS`], else the error.
pub fn to_result(error: CudaRustError) -> Result<(), CudaRustError> {
    if error == SUCCESS {
        Ok(())
    } else {
        Err(error)
    }
}

/// [`SUCCESS`] for `Ok`, else the error.
pub fn from_result(result: Result<(), CudaRustError>) -> CudaRustError {
    match result {
        Ok(()) => SUCCESS,
        Err(e) => e,
    }
}
