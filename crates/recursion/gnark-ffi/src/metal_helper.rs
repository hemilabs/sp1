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
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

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

/// What a GPU helper runs once its GPU setup is done, on the setup's thread while gnark goes on
/// (W6 G16): builds the GPU prover's pipelines ahead of their first use. Returns why it could not
/// (the first use then builds them, as without it).
pub type GpuPrewarm = fn() -> Result<(), String>;

static GPU_PREWARM: OnceLock<GpuPrewarm> = OnceLock::new();

/// Registers [`GpuPrewarm`]. Only the first registration counts.
pub fn set_gpu_prewarm(prewarm: GpuPrewarm) {
    let _ = GPU_PREWARM.set(prewarm);
}

/// The variable that, set to `0`, has a GPU helper run its GPU setup before it reads the circuit,
/// as before W6 G16, instead of on another thread while gnark reads it ([`Arming::start`]).
pub const SETUP_BESIDE_READ_ENV: &str = "SP1_METAL_GROTH16_SETUP_BESIDE_READ";

/// Whether a GPU helper runs its GPU setup while gnark reads the circuit: unless
/// [`SETUP_BESIDE_READ_ENV`] is `0`.
pub fn setup_beside_read() -> bool {
    std::env::var(SETUP_BESIDE_READ_ENV).as_deref() != Ok("0")
}

/// The outcome of the helper's GPU setup on its thread: `None` until it is done, then whether the
/// GPU prover is armed.
static SETUP_DONE: Mutex<Option<bool>> = Mutex::new(None);
static SETUP_CV: Condvar = Condvar::new();

fn setup_outcome() -> bool {
    let mut done = SETUP_DONE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(armed) = *done {
            return armed;
        }
        done = SETUP_CV.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

/// gnark's wait for the setup (`SetGroth16GpuSetupWait`, `go/sp1/prove_groth16_isolated_gpu.go`):
/// returns once the hooks are registered, or will not be.
extern "C" fn wait_for_setup() {
    setup_outcome();
}

/// A GPU helper's GPU setup: done before gnark starts, or running on another thread.
#[derive(Debug)]
pub enum Arming {
    /// Done (or not asked for): whether the GPU prover is armed.
    Done(bool),
    /// Running on another thread ([`Arming::start`]).
    Started,
}

impl Arming {
    /// Starts `setup` (which arms gnark's GPU prover and says whether it did) on another thread,
    /// so that the Metal device and the hooks are set up while gnark reads the circuit, and has
    /// gnark wait for it before it decides how to prove. Once armed, the thread goes on to the
    /// registered [`GpuPrewarm`] (the MSM and computeH pipelines) while gnark reads and solves.
    /// One per process.
    pub fn start(setup: impl FnOnce() -> bool + Send + 'static) -> Self {
        crate::ffi::set_groth16_gpu_setup_wait(wait_for_setup as extern "C" fn() as usize);
        let spawned =
            std::thread::Builder::new().name("groth16-gpu-setup".into()).spawn(move || {
                let start = Instant::now();
                // A panic in the setup must not leave gnark waiting: it proves on the CPU then.
                let armed =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(setup)).unwrap_or(false);
                let setup_ms = start.elapsed().as_millis();
                *SETUP_DONE.lock().unwrap_or_else(|e| e.into_inner()) = Some(armed);
                SETUP_CV.notify_all();
                if !armed {
                    return;
                }
                if let Some(prewarm) = GPU_PREWARM.get() {
                    let start = Instant::now();
                    match prewarm() {
                        Ok(()) => tracing::info!(
                        "Groth16 helper: GPU setup {setup_ms} ms beside the circuit read, then the \
                         GPU prover's pipelines in {} ms",
                        start.elapsed().as_millis()
                    ),
                        Err(e) => tracing::warn!(
                        "Groth16 helper: the GPU prover's pipelines were not built ahead ({e}); \
                         its first calls build them"
                    ),
                    }
                }
            });
        match spawned {
            Ok(_) => Arming::Started,
            Err(e) => {
                tracing::warn!(
                    "Groth16 helper: no thread for the GPU setup ({e}); proving on the CPU"
                );
                *SETUP_DONE.lock().unwrap_or_else(|e| e.into_inner()) = Some(false);
                SETUP_CV.notify_all();
                crate::ffi::set_groth16_gpu_setup_wait(0);
                Arming::Done(false)
            }
        }
    }

    /// Whether the GPU prover is armed, waiting for a setup still running.
    pub fn armed(&self) -> bool {
        match self {
            Arming::Done(armed) => *armed,
            Arming::Started => setup_outcome(),
        }
    }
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

    // The only test that starts an `Arming` (one per process): a setup that panics leaves the
    // GPU prover unarmed, and gnark's wait for it returns.
    #[test]
    fn a_panicking_setup_is_an_unarmed_one_and_gnark_does_not_wait_for_ever() {
        let arming = Arming::start(|| panic!("a GPU setup that fails"));
        assert!(!arming.armed());
        wait_for_setup();
        assert!(!Arming::Done(false).armed());
        assert!(Arming::Done(true).armed());
        crate::ffi::set_groth16_gpu_setup_wait(0);
    }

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
