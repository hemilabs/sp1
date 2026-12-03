//! The zerocheck struct-layout probes on Metal (T3, then I3a; `docs/metal-port/PLAN.md` section 6).
//!
//! On CUDA, HIP and SYCL, `sys/lib/zerocheck/layout_check.cu` exports one
//! `extern "C" const uint32_t* zerocheck_layout_*()` per `#[repr(C)]` struct that the zerocheck
//! kernels read, returning `[sizeof(T), offsetof(T, f0), ...]` of the C side. Only the test
//! `zerocheck/tests/ffi_layout.rs` calls them; no crate on the server path does. On Metal they are
//! also declared in `sys/src/kernels.rs`, so H2's ABI coverage audit knows every symbol this
//! backend exports (they count as "not required": no non-test user).
//!
//! On Metal the C side of those structs is the MSL header `metal/include/zerocheck/zerocheck.h`
//! (I3a). Its layouts are what the Metal compiler gives them, so they are measured on the GPU: the
//! library kernel `zerocheck_layout_probe` (`metal/kernels/zerocheck_aux.metal`, no getter) writes
//! `sizeof`/`offsetof` of each MSL struct into a buffer, in `layout_check.cu`'s order. The first
//! probe call runs it once (allocator memory, the default stream, one readback) and keeps the
//! result for the life of the process; each probe returns a pointer into it. A failure to run the
//! kernel panics with the probe's name (inside an `extern "C"` function, so the process aborts with
//! that message, as an unported getter does at launch).

use std::ffi::c_void;
use std::sync::OnceLock;

use super::alloc::{cuda_free, cuda_malloc};
use super::copy::cuda_mem_copy_device_to_host;
use super::kernels::{ArgKind, KernelDesc, KernelStatus, KernelUsage};
use super::launch::launch_pipeline;
use super::pso;
use super::status;
use super::stream::Stream;
use crate::runtime::Dim3;

/// Words per struct row of the probe kernel's output (`ZC_ROW_STRIDE` in zerocheck_aux.metal).
const ROW: usize = 32;
/// Struct rows, in `layout_check.cu`'s order.
const ROWS: usize = 7;

static PROBE: KernelDesc = KernelDesc {
    name: "zerocheck_layout_probe",
    module: "layout_probes",
    usage: KernelUsage::TestOnly,
    status: KernelStatus::Ported,
    args: &[ArgKind::Ptr],
    max_tg: 1,
    static_tg_bytes: 0,
    simd32: false,
};

/// The message of a runtime error.
fn describe(e: crate::runtime::CudaRustError) -> String {
    // SAFETY: every error the Metal runtime returns is one of `status`'s values.
    unsafe { status::message(e) }.unwrap_or("unknown error").to_owned()
}

/// Runs the probe kernel and returns its output, `ROWS * ROW` words.
fn measure() -> Result<Vec<u32>, String> {
    let pipeline = pso::global()?.get(PROBE.name)?;
    let bytes = ROWS * ROW * std::mem::size_of::<u32>();
    let mut out: *mut c_void = std::ptr::null_mut();
    // SAFETY: a writable slot.
    status::to_result(unsafe { cuda_malloc(&mut out, bytes) })
        .map_err(|e| format!("cuda_malloc: {}", describe(e)))?;
    let result = (|| {
        let args = [&out as *const *mut c_void as *mut c_void];
        // SAFETY: one pointer argument, the device buffer above (`bytes` bytes; the kernel writes
        // at most ROWS * ROW words).
        unsafe {
            launch_pipeline(
                &PROBE,
                &pipeline,
                Dim3::x(1),
                Dim3::x(1),
                args.as_ptr(),
                0,
                Stream::default_stream(),
            )
        }
        .map_err(|e| format!("launch: {}", describe(e)))?;
        let mut words = vec![0u32; ROWS * ROW];
        // SAFETY: both sides hold `bytes` bytes; the copy waits for the default stream.
        status::to_result(unsafe {
            cuda_mem_copy_device_to_host(words.as_mut_ptr().cast(), out, bytes)
        })
        .map_err(|e| format!("readback: {}", describe(e)))?;
        Ok(words)
    })();
    // SAFETY: from cuda_malloc above; the readback waited for the kernel.
    let _ = unsafe { cuda_free(out) };
    result
}

/// Row `row` of the measured layouts.
fn row(probe: &str, row: usize) -> *const u32 {
    static LAYOUTS: OnceLock<Result<Vec<u32>, String>> = OnceLock::new();
    match LAYOUTS.get_or_init(measure) {
        Ok(words) => words[row * ROW..].as_ptr(),
        Err(e) => {
            panic!("Metal layout probe `{probe}`: running zerocheck_layout_probe failed: {e}")
        }
    }
}

/// `DagInstr` layout (CUDA: `layout_check.cu`), measured from the MSL struct.
#[no_mangle]
pub extern "C" fn zerocheck_layout_dag_instr() -> *const u32 {
    row("zerocheck_layout_dag_instr", 0)
}

/// `LeafRef` layout (CUDA: `layout_check.cu`), measured from the MSL struct.
#[no_mangle]
pub extern "C" fn zerocheck_layout_leaf_ref() -> *const u32 {
    row("zerocheck_layout_leaf_ref", 1)
}

/// `ChunkStatic` layout (CUDA: `layout_check.cu`), measured from the MSL struct.
#[no_mangle]
pub extern "C" fn zerocheck_layout_chunk_static() -> *const u32 {
    row("zerocheck_layout_chunk_static", 2)
}

/// `ChipLayout` layout (CUDA: `layout_check.cu`), measured from the MSL struct.
#[no_mangle]
pub extern "C" fn zerocheck_layout_chip_layout() -> *const u32 {
    row("zerocheck_layout_chip_layout", 3)
}

/// `BlockDispatch` layout (CUDA: `layout_check.cu`), measured from the MSL struct.
#[no_mangle]
pub extern "C" fn zerocheck_layout_block_dispatch() -> *const u32 {
    row("zerocheck_layout_block_dispatch", 4)
}

/// `ColumnTermEntry` layout (CUDA: `layout_check.cu`), measured from the MSL struct.
#[no_mangle]
pub extern "C" fn zerocheck_layout_column_term_entry() -> *const u32 {
    row("zerocheck_layout_column_term_entry", 5)
}

/// `VirtualGeqState` layout (CUDA: `layout_check.cu`), measured from the MSL struct.
#[no_mangle]
pub extern "C" fn zerocheck_layout_virtual_geq_state() -> *const u32 {
    row("zerocheck_layout_virtual_geq_state", 6)
}
