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

/// The transcript-replay kernels of the Metal backend (item X5) and the Metal diagnostics their
/// tests print, for test crates that cannot see `cfg(metal_backend)`. The kernels are the
/// generated getters (call them to get the `KernelPtr`); the fields carry the getters' names, so
/// the kernel-table generator sees the tests that use them and keeps them `TestOnly`.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub struct TranscriptReplay {
    pub challenger_replay_duplex: unsafe extern "C" fn() -> KernelPtr,
    pub challenger_replay_duplex_batch: unsafe extern "C" fn() -> KernelPtr,
    pub challenger_replay_multi_field32: unsafe extern "C" fn() -> KernelPtr,
    pub challenger_replay_multi_field32_batch: unsafe extern "C" fn() -> KernelPtr,
    /// The message of the device error a kernel fault word raised, if any.
    pub device_error: fn() -> Option<String>,
    /// The allocator's peak GPU-resident bytes and the device's peak `currentAllocatedSize`.
    pub memory_peaks: fn() -> (u64, u64),
}

/// The transcript-replay kernels, on the Metal backend only (`None` on any other backend).
#[cfg(target_os = "macos")]
pub fn transcript_replay() -> Option<TranscriptReplay> {
    #[cfg(metal_backend)]
    {
        fn device_error() -> Option<String> {
            crate::metal::stream::device_error().map(|d| {
                // SAFETY: the runtime's error messages are NUL-terminated strings it keeps alive.
                unsafe { std::ffi::CStr::from_ptr(d.message) }.to_string_lossy().into_owned()
            })
        }
        fn memory_peaks() -> (u64, u64) {
            let m = crate::metal::alloc::stats();
            (m.peak_resident_bytes, m.peak_device_allocated_bytes)
        }
        Some(TranscriptReplay {
            challenger_replay_duplex,
            challenger_replay_duplex_batch,
            challenger_replay_multi_field32,
            challenger_replay_multi_field32_batch,
            device_error,
            memory_peaks,
        })
    }
    #[cfg(not(metal_backend))]
    {
        None
    }
}
