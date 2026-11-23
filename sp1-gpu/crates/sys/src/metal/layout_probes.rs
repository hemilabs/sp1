//! The zerocheck struct-layout probes on Metal (T3, `docs/metal-port/PLAN.md` section 6).
//!
//! On CUDA, HIP and SYCL, `sys/lib/zerocheck/layout_check.cu` exports one
//! `extern "C" const uint32_t* zerocheck_layout_*()` per `#[repr(C)]` struct that the zerocheck
//! kernels read, returning `[sizeof(T), offsetof(T, f0), ...]` of the C side. Only the test
//! `zerocheck/tests/ffi_layout.rs` calls them; no crate on the server path does. On Metal they are
//! also declared in `sys/src/kernels.rs`, so H2's ABI coverage audit knows every symbol this
//! backend exports (they count as "not required": no non-test user).
//!
//! On Metal the C side of those structs is the MSL zerocheck headers, which I3a/I3b write. Until
//! then each probe panics with "not ported" and the probe's name, exactly like an unported getter
//! at launch (`kernels::launchable_kernel`): the panic happens inside an `extern "C"` function, so
//! the test process aborts with that message and the T3 status runner records the test as
//! `unported`. The test still links and runs on Metal, which is what T3 asks for.
//!
//! I3a/I3b replace each body with the MSL layout (a kernel writing `sizeof`/`offsetof` of the MSL
//! struct into a buffer, read back once); `ffi_layout.rs` then turns green unchanged.

fn unported(probe: &str) -> ! {
    panic!(
        "Metal layout probe `{probe}` is not ported to MSL yet (the MSL zerocheck structs belong \
         to I3a/I3b); see sp1-gpu/docs/metal-port/T3-status.md"
    )
}

/// `DagInstr` layout (CUDA: `layout_check.cu`). Not ported yet: panics.
#[no_mangle]
pub extern "C" fn zerocheck_layout_dag_instr() -> *const u32 {
    unported("zerocheck_layout_dag_instr")
}

/// `LeafRef` layout (CUDA: `layout_check.cu`). Not ported yet: panics.
#[no_mangle]
pub extern "C" fn zerocheck_layout_leaf_ref() -> *const u32 {
    unported("zerocheck_layout_leaf_ref")
}

/// `ChunkStatic` layout (CUDA: `layout_check.cu`). Not ported yet: panics.
#[no_mangle]
pub extern "C" fn zerocheck_layout_chunk_static() -> *const u32 {
    unported("zerocheck_layout_chunk_static")
}

/// `ChipLayout` layout (CUDA: `layout_check.cu`). Not ported yet: panics.
#[no_mangle]
pub extern "C" fn zerocheck_layout_chip_layout() -> *const u32 {
    unported("zerocheck_layout_chip_layout")
}

/// `BlockDispatch` layout (CUDA: `layout_check.cu`). Not ported yet: panics.
#[no_mangle]
pub extern "C" fn zerocheck_layout_block_dispatch() -> *const u32 {
    unported("zerocheck_layout_block_dispatch")
}

/// `ColumnTermEntry` layout (CUDA: `layout_check.cu`). Not ported yet: panics.
#[no_mangle]
pub extern "C" fn zerocheck_layout_column_term_entry() -> *const u32 {
    unported("zerocheck_layout_column_term_entry")
}

/// `VirtualGeqState` layout (CUDA: `layout_check.cu`). Not ported yet: panics.
#[no_mangle]
pub extern "C" fn zerocheck_layout_virtual_geq_state() -> *const u32 {
    unported("zerocheck_layout_virtual_geq_state")
}
