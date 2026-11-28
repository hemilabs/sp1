//! The Metal GPU Groth16 helper's switches (sp1-gpu docs/metal-port/PLAN.md W5 B5), macOS only.
//!
//! The Metal server proves Groth16 in its CPU helper process (`cpu_helper`, the server started as
//! its own helper), where gnark's prover can use the Metal prover's entry points as its GPU hooks:
//! the server registers how to arm them ([`set_gpu_setup`], before
//! `run_groth16_cpu_helper_if_requested`) and whether its helpers should
//! ([`set_helper_uses_gpu`]); `prove_isolated` then starts each helper with [`HELPER_GPU_ENV`]
//! set, and the helper arms the GPU prover before it proves. A macOS process that sets neither
//! starts its helpers as before.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// The variable a prover sets on the helper's command to have the helper arm the GPU prover
/// registered with [`set_gpu_setup`] before it proves (`1`; anything else, or unset, proves with
/// gnark's CPU prover as before).
pub const HELPER_GPU_ENV: &str = "SP1_GROTH16_HELPER_GPU";

/// What the helper calls to arm the GPU prover, given the circuit's build dir: registers gnark's
/// GPU hooks (`ffi::set_groth16_gpu_hooks`, ...) and returns a description for the log, or why it
/// could not.
pub type GpuSetup = fn(&Path) -> Result<String, String>;

static GPU_SETUP: OnceLock<GpuSetup> = OnceLock::new();

/// Whether this process (a prover) starts its helpers with [`HELPER_GPU_ENV`] set.
static HELPER_USES_GPU: AtomicBool = AtomicBool::new(false);

/// Registers the GPU setup a helper started from this binary runs when its prover asks for it
/// ([`HELPER_GPU_ENV`]). Call it before `run_groth16_cpu_helper_if_requested`. Only the first
/// registration counts.
pub fn set_gpu_setup(setup: GpuSetup) {
    let _ = GPU_SETUP.set(setup);
}

/// The registered GPU setup, if any.
pub fn gpu_setup() -> Option<GpuSetup> {
    GPU_SETUP.get().copied()
}

/// Has this prover's helpers prove with the GPU prover (`true`) or gnark's CPU prover (`false`,
/// the default).
pub fn set_helper_uses_gpu(gpu: bool) {
    HELPER_USES_GPU.store(gpu, Ordering::Release);
}

/// Whether this prover's helpers prove with the GPU prover ([`set_helper_uses_gpu`]).
pub fn helper_uses_gpu() -> bool {
    HELPER_USES_GPU.load(Ordering::Acquire)
}
