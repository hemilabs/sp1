use crate::runtime::KernelPtr;

extern "C" {
    pub fn batch_koala_bear_base_ext_kernel() -> KernelPtr;
    pub fn batch_koala_bear_base_ext_kernel_flattened() -> KernelPtr;
    pub fn transpose_even_odd_koala_bear_base_ext_kernel() -> KernelPtr;
    pub fn flatten_to_base_koala_bear_base_ext_kernel() -> KernelPtr;
}

// The FRI codeword fold of the Metal backend (docs/metal-port/PLAN.md section 6, W6 row O6;
// `metal/kernels/basefold.metal`): p3's `fold_even_odd` of a commit-phase round's leaves, which the
// CPU prover computes on the host, in place of CUDA's re-encoding of the folded multilinear.
// Arguments: leaves `[2D, h]`, output `[D, h]`, beta / 2 (ext), 1/2 (felt), the inverse of the
// order-2h generator (felt), log2(h) (u32), h (u64). CUDA, HIP and SYCL have no such kernel.
#[cfg(metal_backend)]
extern "C" {
    pub fn fold_even_odd_koala_bear_base_ext_kernel() -> KernelPtr;
}

/// The FRI codeword-fold kernel, on the Metal backend only (`None` elsewhere): crates above
/// sp1-gpu-sys cannot see `cfg(metal_backend)`.
#[cfg(target_os = "macos")]
pub fn fri_fold_even_odd_kernel() -> Option<KernelPtr> {
    #[cfg(metal_backend)]
    {
        // SAFETY: a getter of the generated kernel table; it only returns a tagged id.
        Some(unsafe { fold_even_odd_koala_bear_base_ext_kernel() })
    }
    #[cfg(not(metal_backend))]
    {
        None
    }
}

// The query windows of a dropped codeword, evaluated from its coefficients on the Metal backend
// (docs/metal-port/PLAN.md section 6, W6 row O6, fix round 1; `metal/kernels/basefold.metal`),
// in place of encoding the whole codeword again at the opening. Arguments:
// - powers: bases `[qpad]`, powers `[J, qpad]`, qpad (u32), J (u64);
// - partial: coefficients `[cols, N]`, powers, cosets `[qpad]`, partial sums
//   `[chunks, qpad, cols, W]`, N (u64), chunk length (u64), log2(W) (u32), cols (u32), qpad (u32);
//   grid (x, qpad / 8, chunks);
// - eval: partial sums, the W powers of the order-W generator, leaves `[cols, windows * W]`,
//   log2(W), cols, qpad, windows, chunks (u32).
// CUDA, HIP and SYCL have no such kernels.
#[cfg(metal_backend)]
extern "C" {
    pub fn fri_window_powers_koala_bear_kernel() -> KernelPtr;
    pub fn fri_window_partial_koala_bear_kernel() -> KernelPtr;
    pub fn fri_window_eval_koala_bear_kernel() -> KernelPtr;
}

/// The query-window kernels (powers, partial sums, evaluation), on the Metal backend only
/// (`None` elsewhere): crates above sp1-gpu-sys cannot see `cfg(metal_backend)`. A tuple, not an
/// array: gen_kernel_table.py reads a `;` before the body as a declaration without one.
#[cfg(target_os = "macos")]
pub fn fri_window_kernels() -> Option<(KernelPtr, KernelPtr, KernelPtr)> {
    #[cfg(metal_backend)]
    {
        // SAFETY: getters of the generated kernel table; they only return tagged ids.
        Some(unsafe {
            (
                fri_window_powers_koala_bear_kernel(),
                fri_window_partial_koala_bear_kernel(),
                fri_window_eval_koala_bear_kernel(),
            )
        })
    }
    #[cfg(not(metal_backend))]
    {
        None
    }
}
