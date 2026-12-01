use crate::runtime::KernelPtr;

// #[link_name = "logup_gkr"]
// #[allow(unused_attributes)]
// extern "C" {
//     pub fn gkr_circuit_transition_koala_bear_kernel() -> KernelPtr;
//     pub fn gkr_circuit_transition_koala_bear_extension_kernel() -> KernelPtr;
// }

// #[link_name = "logup_gkr_sum"]
// #[allow(unused_attributes)]
// extern "C" {
//     pub fn logup_gkr_poly_koala_bear_kernel() -> KernelPtr;
//     pub fn logup_gkr_poly_koala_bear_extension_kernel() -> KernelPtr;
// }

// #[link_name = "logup_tracegen"]
// #[allow(unused_attributes)]
// extern "C" {
//     pub fn gkr_tracegen_kernel() -> KernelPtr;
// }

extern "C" {
    pub fn logup_gkr_sum_as_poly_layer_kernel_circuit_layer_koala_bear_extension() -> KernelPtr;
    pub fn logup_gkr_fix_last_variable_circuit_layer_kernel_koala_bear_extension() -> KernelPtr;
    pub fn logup_gkr_fix_last_row_last_circuit_layer_kernel_circuit_layer_koala_bear_extension(
    ) -> KernelPtr;
    pub fn logup_gkr_sum_as_poly_layer_kernel_interactions_layer_koala_bear_extension() -> KernelPtr;
    pub fn logup_gkr_fix_last_variable_interactions_layer_kernel_koala_bear_extension() -> KernelPtr;
    pub fn logup_gkr_circuit_transition_koala_bear_extension() -> KernelPtr;

    pub fn logup_gkr_sum_as_poly_first_layer_kernel_koala_bear() -> KernelPtr;
    pub fn logup_gkr_fix_last_variable_first_layer_kernel_koala_bear() -> KernelPtr;
    pub fn logup_gkr_first_layer_transition_koala_bear() -> KernelPtr;

    pub fn logup_gkr_populate_last_circuit_layer_koala_bear() -> KernelPtr;
    pub fn logup_gkr_extract_output_koala_bear() -> KernelPtr;
}

// The interactions-layer rounds of a device-round LogUp-GKR sumcheck in one threadgroup, then the
// last fix (docs/metal-port/notes/O5.md; `metal/kernels/logup_gkr_round.metal`). Arguments: the
// interactions layer `[4, height]`, two scratch layers `[2, 4 * ceil(height / 2)]`, the final
// layer, the eq table of the interactions `[eqHeight]`, two scratch eq tables
// `[2, ceil(eqHeight / 2)]`, the 3 sums, the challenges (`[rounds + 1]`, the first one given),
// height, eqHeight, rounds (u64), lambda, round 0's `GkrRoundFinalize`. One threadgroup, with one
// extension element of dynamic threadgroup memory per SIMD-group.
// CUDA, HIP and SYCL have no such kernel.
#[cfg(metal_backend)]
extern "C" {
    pub fn logup_gkr_interactions_rounds() -> KernelPtr;
}

/// The one-threadgroup interactions-rounds kernel, on the Metal backend only (`None` elsewhere):
/// crates above sp1-gpu-sys cannot see `cfg(metal_backend)`.
#[cfg(target_os = "macos")]
pub fn logup_gkr_interactions_rounds_kernel() -> Option<KernelPtr> {
    #[cfg(metal_backend)]
    {
        // SAFETY: a getter of the generated kernel table; it only returns a tagged id.
        Some(unsafe { logup_gkr_interactions_rounds() })
    }
    #[cfg(not(metal_backend))]
    {
        None
    }
}
