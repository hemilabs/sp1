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

/// Why this prover's Groth16 proofs are placed where they are (the Metal server's
/// `SP1_METAL_GROTH16` or its tier's `groth16_gpu`), for its "Groth16 prover:" log line, which
/// otherwise gives the HIP/SYCL card reason. Only the first registration counts.
static PLACEMENT: OnceLock<String> = OnceLock::new();

/// Records why this prover places its Groth16 proofs as it does ([`placement`]).
pub fn set_placement(why: String) {
    let _ = PLACEMENT.set(why);
}

/// Why this prover places its Groth16 proofs as it does, where it said ([`set_placement`]).
pub fn placement() -> Option<&'static str> {
    PLACEMENT.get().map(String::as_str)
}

/// The GPU-resident bytes at their peak in this process (the Metal allocator's), which a GPU
/// helper logs at exit beside its lifetime peak `phys_footprint`.
pub type GpuPeakResident = fn() -> u64;

static GPU_PEAK_RESIDENT: OnceLock<GpuPeakResident> = OnceLock::new();

/// Registers [`GpuPeakResident`]. Only the first registration counts.
pub fn set_gpu_peak_resident(peak: GpuPeakResident) {
    let _ = GPU_PEAK_RESIDENT.set(peak);
}

/// This process's peak GPU-resident bytes, where [`set_gpu_peak_resident`] registered how to
/// read them.
pub fn gpu_peak_resident() -> Option<u64> {
    GPU_PEAK_RESIDENT.get().map(|peak| peak())
}

/// What gives a GPU helper its working-set budget (`SP1_METAL_MAX_WORKING_SET_BYTES` on its
/// command), from what the prover itself still holds on the GPU when the helper starts, or why no
/// GPU helper fits beside it now. Without one, a GPU helper takes its prover's own budget from the
/// environment. It is read once per proof: what the prover allocates on the GPU while its helper
/// proves (another request's shards, in a server that takes several) is not taken from the
/// helper's budget.
pub type HelperGpuBudget = fn() -> Result<u64, String>;

static HELPER_GPU_BUDGET: OnceLock<HelperGpuBudget> = OnceLock::new();

/// Registers [`HelperGpuBudget`]. Only the first registration counts.
pub fn set_helper_gpu_budget(budget: HelperGpuBudget) {
    let _ = HELPER_GPU_BUDGET.set(budget);
}

/// The prover the next helper proves with ([`helper_prover`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HelperProver {
    /// gnark's CPU prover: this prover's helpers do not use the GPU ([`set_helper_uses_gpu`]).
    Cpu,
    /// gnark's CPU prover, although the helpers use the GPU, for the reason given:
    /// `SP1_GROTH16_GPU=0` or `false` (gnark's own switch) or no room on the GPU
    /// ([`HelperGpuBudget`]).
    CpuBecause(String),
    /// gnark's GPU prover, with this working-set budget (`None`: its prover's own).
    Gpu(Option<u64>),
}

/// The prover the next helper of this process proves with: [`helper_uses_gpu`], unless
/// `SP1_GROTH16_GPU=0` (or `false`) keeps gnark on the CPU or the registered [`HelperGpuBudget`]
/// finds no room.
pub fn helper_prover() -> HelperProver {
    helper_prover_with(
        helper_uses_gpu(),
        std::env::var("SP1_GROTH16_GPU").ok().as_deref(),
        HELPER_GPU_BUDGET.get().copied(),
    )
}

fn helper_prover_with(
    uses_gpu: bool,
    groth16_gpu: Option<&str>,
    budget: Option<HelperGpuBudget>,
) -> HelperProver {
    if !uses_gpu {
        return HelperProver::Cpu;
    }
    // `useGpuProver` in `go/sp1/groth16_gpu.go` reads `0`; the prover's own choice
    // (`groth16_backend.rs` `use_gpu`) `false` too.
    if let Some(off @ ("0" | "false")) = groth16_gpu {
        return HelperProver::CpuBecause(format!("SP1_GROTH16_GPU={off}"));
    }
    match budget.map(|budget| budget()) {
        None => HelperProver::Gpu(None),
        Some(Ok(bytes)) => HelperProver::Gpu(Some(bytes)),
        Some(Err(why)) => HelperProver::CpuBecause(why),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_helper_proves_on_the_gpu_only_where_asked_and_room_is_left() {
        let room: HelperGpuBudget = || Ok(9 << 30);
        let none: HelperGpuBudget = || Err("no room".to_string());
        assert_eq!(helper_prover_with(false, None, Some(room)), HelperProver::Cpu);
        assert_eq!(helper_prover_with(true, None, None), HelperProver::Gpu(None));
        assert_eq!(helper_prover_with(true, None, Some(room)), HelperProver::Gpu(Some(9 << 30)));
        assert_eq!(
            helper_prover_with(true, Some("1"), Some(room)),
            HelperProver::Gpu(Some(9 << 30))
        );
        assert_eq!(
            helper_prover_with(true, Some("0"), Some(room)),
            HelperProver::CpuBecause("SP1_GROTH16_GPU=0".to_string())
        );
        assert_eq!(
            helper_prover_with(true, Some("false"), None),
            HelperProver::CpuBecause("SP1_GROTH16_GPU=false".to_string())
        );
        assert_eq!(
            helper_prover_with(true, None, Some(none)),
            HelperProver::CpuBecause("no room".to_string())
        );
    }
}
