// S9 (sp1-gpu docs/metal-port/PLAN.md V2): `groth16-cuda` links ICICLE's CUDA libraries into gnark,
// which do not exist for Apple GPUs. A Mac build proves Groth16 with gnark's CPU prover (S11) until
// the Metal Groth16 prover (W5) is in.
#[cfg(all(target_os = "macos", feature = "groth16-cuda"))]
compile_error!(
    "the `groth16-cuda` feature (ICICLE) is not supported on macOS: the Metal build proves \
     Groth16 with gnark's CPU prover; build without `groth16-cuda` (sp1-gpu-server's feature too)"
);

mod koalabear;

#[cfg(feature = "native")]
mod cpu_helper;
pub mod device_caches;
pub mod ffi;
// The Metal GPU Groth16 helper's switches (sp1-gpu docs/metal-port/PLAN.md W5 B5): macOS only.
#[cfg(feature = "native")]
mod gpu_cache;
#[cfg(feature = "native")]
mod gpu_device;
pub mod groth16_bn254;
#[cfg(feature = "native")]
mod groth16_queue;
#[cfg(feature = "native")]
mod host_lock;
pub mod host_memory;
#[cfg(target_os = "macos")]
pub mod metal_helper;
// macOS host queries for the final wrap (docs/metal-port/PLAN.md V2, S10).
#[cfg(target_os = "macos")]
mod macos_host;
pub mod plonk_bn254;
#[cfg(feature = "native")]
pub mod plonk_helper_server;
#[cfg(feature = "native")]
pub mod plonk_witness_worker;
#[cfg(feature = "native")]
pub mod prestart;
pub mod proof;
pub mod retry;
#[cfg(feature = "native")]
mod subprocess;
pub mod witness;

pub use groth16_bn254::*;
pub use plonk_bn254::*;
pub use proof::*;
pub use retry::{
    prove_with_retry, retry_budget, take_fail_inject, DEFAULT_RETRIES, FAIL_INJECT_ENV, RETRY_ENV,
};
pub use witness::*;

#[cfg(feature = "native")]
pub use cpu_helper::{cpu_helper_main, run_groth16_cpu_helper_if_requested, CPU_HELPER_ARG};
#[cfg(feature = "native")]
pub use gpu_device::{
    free_memory as gpu_free_memory, proof_started as gpu_proof_started,
    reserve_reset as gpu_reserve_reset, reset_available as gpu_reset_available,
    reset_possible as gpu_reset_possible, reset_requested as gpu_reset_requested,
    total_memory as gpu_total_memory, trim_memory_pool as gpu_trim_memory_pool,
    was_reset as gpu_was_reset, ProofInFlight as GpuProofInFlight,
    ResetReservation as GpuResetReservation,
};
#[cfg(feature = "native")]
pub use groth16_queue::{final_wrap_slot, FinalWrapSlot};

/// The exit codes of the GPU wrap helpers (`groth16_gpu_helper`, `plonk_gpu_helper`), which their
/// parent reads to tell a failure a GPU reset may help from one it cannot
/// (`subprocess::Finished::may_be_out_of_gpu_memory`).
pub mod helper_exit {
    /// The prove failed, on the GPU (out of memory, say).
    pub const PROVE_FAILED: i32 = 1;
    /// A file could not be read, parsed or written.
    pub const FILE_ERROR: i32 = 2;
    /// Bad arguments or a bad message from the parent.
    pub const BAD_ARGUMENTS: i32 = 3;
}

/// Lets this binary act as its own Groth16 CPU helper; see `cpu_helper`. Without the `native`
/// feature there is no CPU helper, and this does nothing.
#[cfg(not(feature = "native"))]
pub fn run_groth16_cpu_helper_if_requested() {}

/// The global version for all components of SP1.
///
/// This string should be updated whenever any step in verifying an SP1 proof changes, including
/// core, recursion, and plonk-bn254. This string is used to download SP1 artifacts and the gnark
/// docker image.
// The repo-root file, not `assets/SP1_CIRCUIT_VERSION`, a symlink to it: see sp1-prover's
// SP1_CIRCUIT_VERSION.
const SP1_CIRCUIT_VERSION: &str = include_str!("../../../../SP1_CIRCUIT_VERSION");

/// Serializes tests that change process-wide environment variables, so that none of them sees
/// another's settings half applied.
#[cfg(test)]
pub(crate) mod test_env {
    use std::sync::{Mutex, MutexGuard};

    static LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn lock() -> MutexGuard<'static, ()> {
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// An environment variable set until this is dropped (also when a test fails), which then
    /// has its earlier value again. Taken under [`lock`].
    pub(crate) struct Var(&'static str, Option<std::ffi::OsString>);

    pub(crate) fn set_var(name: &'static str, value: &str) -> Var {
        let earlier = std::env::var_os(name);
        std::env::set_var(name, value);
        Var(name, earlier)
    }

    impl Drop for Var {
        fn drop(&mut self) {
            match self.1.take() {
                Some(earlier) => std::env::set_var(self.0, earlier),
                None => std::env::remove_var(self.0),
            }
        }
    }
}
