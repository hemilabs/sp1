use crate::runtime::KernelPtr;

extern "C" {
    pub fn grind_koala_bear() -> KernelPtr;
    pub fn grind_multi_field32() -> KernelPtr;
}

// The deterministic-grind kernels of the Metal backend (docs/metal-port/PLAN.md section 3.0, item
// X2): the smallest witness of a launch's candidate range, written to a word as a canonical value
// with an atomic minimum (`metal/kernels/pow.metal`). Same arguments as the first-wins kernels
// above; the last pointer is that minimum word, initialised to `u32::MAX` by the host. Only the
// deterministic-grind test mode of `sp1-gpu-challenger` launches them.
#[cfg(metal_backend)]
extern "C" {
    pub fn grind_koala_bear_min() -> KernelPtr;
    pub fn grind_multi_field32_min() -> KernelPtr;
}

// The transcript-replay kernels of the Metal backend (docs/metal-port/PLAN.md section 6, item X5;
// `metal/kernels/challenger.metal`): a program of observe/sample operations on a device challenger
// (`metal/include/challenger/challenger.h`), for the transcript-equality tests of
// sp1-gpu-challenger against the CPU challengers. Test-only; no prover path launches them.
#[cfg(metal_backend)]
extern "C" {
    pub fn challenger_replay_duplex() -> KernelPtr;
    pub fn challenger_replay_duplex_batch() -> KernelPtr;
    pub fn challenger_replay_multi_field32() -> KernelPtr;
    pub fn challenger_replay_multi_field32_batch() -> KernelPtr;
}

/// The deterministic-grind kernels (KoalaBear duplex, MultiField32), on the Metal backend only.
#[cfg(target_os = "macos")]
pub fn deterministic_grind_kernels() -> Option<(KernelPtr, KernelPtr)> {
    #[cfg(metal_backend)]
    {
        // SAFETY: getters of the generated kernel table; they only return a tagged id.
        Some(unsafe { (grind_koala_bear_min(), grind_multi_field32_min()) })
    }
    #[cfg(not(metal_backend))]
    {
        None
    }
}
