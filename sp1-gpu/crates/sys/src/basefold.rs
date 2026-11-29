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
