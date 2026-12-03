//! The Metal bring-up hybrid (docs/metal-port/PLAN.md V2, R2): the Metal core shard prover with
//! the CPU's compress, shrink and wrap provers (`CpuSP1ProverComponents`,
//! `crates/prover/src/components.rs`) and gnark's CPU Groth16 prover (S11), so that compressed,
//! Groth16 and PLONK proofs can be made on a Mac before the recursion machine runs on Metal (V4,
//! V5).
//!
//! **Bring-up only. It cannot score:** `stark_secs` includes the compress tree (E9), and CPU
//! compress is slower than the whole Metal core proof. The server builds it only with
//! `SP1_METAL_HYBRID=1` ([`metal_hybrid_requested`]); without it, every prover is the Metal one,
//! as before. macOS and the Metal backend only.
//!
//! Memory (E-W0-4): the CPU compress provers share the one unified memory pool with the Metal
//! core prover, so the hybrid runs one recursion prover worker (unless
//! `SP1_WORKER_NUM_RECURSION_PROVER_WORKERS` is set) and one CPU STARK proof at a time.

use std::sync::Arc;

use sp1_core_machine::riscv::RiscvAir;
use sp1_gpu_cudart::TaskScope;
use sp1_gpu_shard_prover::CudaShardProver;
use sp1_hypercube::{
    prover::{CpuShardProver, ProverSemaphore},
    Machine,
};
use sp1_primitives::{SP1Field, SP1GlobalContext};
use sp1_prover::{
    worker::SP1WorkerBuilder, CpuSP1ProverComponents, CpuWrapProverBuilder, SP1ProverComponents,
    WrapProverBuilder,
};

use crate::{
    apply_metal_worker_config, check_gpu_sizing, local_gpu_opts, metal_sizing,
    metal_tier::MetalSizingError, register_metal_host_memory, register_metal_pool_cache,
    register_metal_record_turns, try_core_prover_and_verifier, CudaProverCoreComponents,
    SP1CudaProverComponents,
};

/// The variable that selects the hybrid in `sp1-gpu-server` on Metal.
pub const METAL_HYBRID_ENV: &str = "SP1_METAL_HYBRID";

/// Recursion prover workers of the hybrid: CPU compress proofs in the one unified memory pool
/// (E-W0-4: about 23 GiB of `phys_footprint` with upstream's 8).
pub const METAL_HYBRID_RECURSION_WORKERS: usize = 1;

/// Whether `SP1_METAL_HYBRID` asks for the hybrid (`1` or `true`), on a Metal build. Always false
/// on other backends.
pub fn metal_hybrid_requested() -> bool {
    hybrid_requested_by(std::env::var(METAL_HYBRID_ENV).ok().as_deref(), is_metal())
}

/// The hybrid's first check: anything but the Metal build is refused before anything is built.
fn refuse_unless_metal(metal: bool) -> Result<(), HybridError> {
    if metal {
        Ok(())
    } else {
        Err(HybridError::NotMetal)
    }
}

fn hybrid_requested_by(value: Option<&str>, metal: bool) -> bool {
    metal && matches!(value.map(str::trim), Some("1" | "true"))
}

/// Metal arm (docs/metal-port/PLAN.md H3, V2): the hybrid exists on Metal only; on CUDA, HIP and
/// SYCL it is never requested and never built.
fn is_metal() -> bool {
    sp1_gpu_cudart::sys::BACKEND == "metal"
}

/// The Metal core prover with the CPU recursion and wrap provers.
pub struct SP1MetalHybridProverComponents;

type CpuComponents = CpuSP1ProverComponents;

impl SP1ProverComponents for SP1MetalHybridProverComponents {
    type CoreProver = CudaShardProver<SP1GlobalContext, CudaProverCoreComponents>;
    type RecursionProver = <CpuComponents as SP1ProverComponents>::RecursionProver;
    type WrapProver = <CpuComponents as SP1ProverComponents>::WrapProver;
    type WrapProverBuilder = HybridWrapProverBuilder;

    /// As for the Metal prover: the core prover's host tracegen counts the byte lookups.
    fn dependencies_in_trace() -> bool {
        SP1CudaProverComponents::dependencies_in_trace()
    }

    /// As for the Metal prover (one on Metal, X5).
    fn core_setup_checks() -> usize {
        SP1CudaProverComponents::core_setup_checks()
    }
}

/// Builds the CPU wrap prover, as `CpuWrapProverBuilder` does for the CPU components.
pub struct HybridWrapProverBuilder;

impl WrapProverBuilder<SP1MetalHybridProverComponents> for HybridWrapProverBuilder {
    fn build(&self) -> Arc<<SP1MetalHybridProverComponents as SP1ProverComponents>::WrapProver> {
        CpuWrapProverBuilder.build()
    }
}

/// The hybrid's worker builder: the Metal tier's sizing and refusal (V1′), the Metal core prover
/// (`try_core_prover_and_verifier`), CPU compress, shrink and wrap provers, gnark's CPU Groth16
/// prover, and the process hooks the final wrap reads (as `try_cuda_worker_builder_with_machine`
/// registers them on Metal). Refuses budgets below the 24 GB tier before allocating anything, and
/// any build that is not Metal.
pub async fn try_metal_hybrid_worker_builder_with_machine(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> Result<SP1WorkerBuilder<SP1MetalHybridProverComponents>, HybridError> {
    refuse_unless_metal(is_metal())?;
    check_gpu_sizing()?;
    let tier = metal_sizing()?;
    register_metal_host_memory();
    register_metal_record_turns(&tier);
    register_metal_pool_cache(&tier);
    register_final_wrap_hooks();

    // As on the Metal prover: the tier decides whether the wrap prover keeps its key (on the CPU
    // here, in the same unified pool). A user's setting stands.
    if std::env::var_os("SP1_WRAP_PERSISTENT_PK").is_none() && !tier.wrap_persistent_pk {
        std::env::set_var("SP1_WRAP_PERSISTENT_PK", "0");
    }

    let opts = local_gpu_opts();
    let core_prover = Arc::new(try_core_prover_and_verifier(scope, machine.clone()).await?.0);
    // The GPU permit, as on the Metal prover (one shard at a time).
    let core_permits = ProverSemaphore::new(1);
    // One CPU STARK proof at a time, beside the core shards: compress, shrink and wrap share it.
    let cpu_permits = ProverSemaphore::new(1);

    let compress_verifier = CpuComponents::compress_verifier();
    let compress_prover = Arc::new(CpuShardProver::new(compress_verifier.shard_verifier().clone()));
    let shrink_verifier = CpuComponents::shrink_verifier();
    let shrink_prover = Arc::new(CpuShardProver::new(shrink_verifier.shard_verifier().clone()));

    let builder = SP1WorkerBuilder::new_with_machine(machine)
        .with_core_opts(opts)
        .with_config(|config| {
            // gnark's CPU prover (S11): no Metal Groth16 before W5.
            config.prover_config.recursion_prover_config.groth16_gpu = false;
            config.controller_config.groth16_gpu = false;
            config.prover_config.recursion_prover_config.shrink_persistent_pk =
                tier.shrink_persistent_pk;
            let is_set = |name: &str| std::env::var_os(name).is_some();
            apply_metal_worker_config(config, &tier, is_set);
            if !is_set("SP1_WORKER_NUM_RECURSION_PROVER_WORKERS") {
                config.prover_config.recursion_prover_config.num_recursion_prover_workers =
                    METAL_HYBRID_RECURSION_WORKERS;
            }
        })
        .with_core_air_prover(core_prover, core_permits)
        .with_compress_air_prover(compress_prover, cpu_permits.clone())
        .with_shrink_air_prover(shrink_prover, cpu_permits.clone())
        .with_wrap_air_prover(HybridWrapProverBuilder, cpu_permits);
    tracing::info!(
        "Metal hybrid prover (bring-up, {METAL_HYBRID_ENV}=1): Metal core shards, CPU compress, \
         shrink and wrap, gnark CPU Groth16; tier {}",
        tier.name
    );
    // As `try_cuda_worker_builder_with_machine` does: the experimental build may skip vk
    // verification (always with `mprotect`, else on `WITHOUT_VK_VERIFICATION`).
    #[cfg(feature = "experimental")]
    {
        if cfg!(feature = "mprotect") {
            return Ok(builder.without_vk_verification());
        }
        if let Ok(setting) = std::env::var("WITHOUT_VK_VERIFICATION") {
            if setting == "1" || setting == "true" {
                return Ok(builder.without_vk_verification());
            }
        }
    }
    Ok(builder)
}

/// The hooks the final wrap reads, registered as `try_cuda_worker_builder_with_machine` registers
/// them on Metal: what empties the Metal prover's device caches and the allocator's cached blocks
/// (called after each Groth16 proof, so that gnark's ~14 GiB peak finds the unified pool
/// returned; and before each, V6), no arena, the live-block freer, and the runtime's memory
/// figures.
fn register_final_wrap_hooks() {
    sp1_recursion_gnark_ffi::device_caches::set_releaser(|| {
        sp1_gpu_cudart::release_device_caches(true);
        // As the builder's releaser (W5 B5; a no-op unless a GPU R1CS solver is registered).
        sp1_recursion_gnark_ffi::ffi::release_groth16_gpu_r1cs_solver();
        sp1_gpu_cudart::sys::release_groth16_tables();
        // SAFETY: takes nothing; waits for the device and frees blocks no one holds.
        unsafe { sp1_gpu_cudart::sys::runtime::cuda_release_cached_memory() };
    });
    sp1_recursion_gnark_ffi::device_caches::set_release_after_groth16(true);
    // And before each (V6), so that gnark's peak finds the unified pool returned.
    sp1_recursion_gnark_ffi::device_caches::set_release_before_groth16(true);
    sp1_recursion_gnark_ffi::device_caches::set_gpu_resident_bytes(|| {
        sp1_gpu_cudart::sys::metal_alloc_resident_bytes().map(|(resident, _)| resident)
    });
    sp1_recursion_gnark_ffi::device_caches::set_arena_bytes(|| 0);
    // SAFETY: takes nothing; called only by a process about to reset its device.
    sp1_recursion_gnark_ffi::device_caches::set_live_blocks_freer(|| unsafe {
        sp1_gpu_cudart::sys::runtime::cuda_free_live_blocks() as u64
    });
    sp1_recursion_gnark_ffi::device_caches::set_runtime(
        sp1_recursion_gnark_ffi::device_caches::Runtime {
            mem_get_info: || {
                let (free, total) = sp1_gpu_cudart::cuda_memory_info().ok()?;
                Some((free as u64, total as u64))
            },
            trim_memory_pool: || {
                // SAFETY: takes nothing; waits for the device and frees blocks no one holds.
                unsafe { sp1_gpu_cudart::sys::runtime::cuda_release_cached_memory() };
                sp1_gpu_cudart::trim_default_mem_pool().is_ok()
            },
        },
    );
}

/// Why the hybrid was not built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridError {
    /// `SP1_METAL_HYBRID` on a build that is not Metal.
    NotMetal,
    /// The Metal sizing refusal (budgets below the 24 GB tier).
    Sizing(MetalSizingError),
}

impl From<MetalSizingError> for HybridError {
    fn from(e: MetalSizingError) -> Self {
        Self::Sizing(e)
    }
}

impl std::fmt::Display for HybridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotMetal => write!(f, "{METAL_HYBRID_ENV} needs the Metal build of the prover"),
            Self::Sizing(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for HybridError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hybrid_is_opt_in_and_metal_only() {
        assert!(hybrid_requested_by(Some("1"), true));
        assert!(hybrid_requested_by(Some("true"), true));
        assert!(hybrid_requested_by(Some(" 1 "), true));
        for value in [None, Some(""), Some("0"), Some("false"), Some("yes")] {
            assert!(!hybrid_requested_by(value, true), "{value:?}");
        }
        assert!(!hybrid_requested_by(Some("1"), false));
    }

    /// The hybrid's recursion and wrap verifiers are the CPU's, with the Metal prover's shapes, so
    /// its proofs verify against the same vks (the vk map, the shrink and wrap vks).
    #[test]
    fn the_hybrid_verifiers_are_the_cpu_and_metal_ones() {
        type H = SP1MetalHybridProverComponents;
        type M = SP1CudaProverComponents;
        macro_rules! shape {
            ($v:expr) => {{
                let v = $v;
                (v.log_stacking_height(), v.max_log_row_count(), v.machine().chips().len())
            }};
        }
        assert_eq!(shape!(H::compress_verifier()), shape!(CpuComponents::compress_verifier()));
        assert_eq!(shape!(H::compress_verifier()), shape!(M::compress_verifier()));
        assert_eq!(shape!(H::shrink_verifier()), shape!(M::shrink_verifier()));
        assert_eq!(shape!(H::wrap_verifier()), shape!(M::wrap_verifier()));
        assert_eq!(H::core_setup_checks(), M::core_setup_checks());
        assert_eq!(H::dependencies_in_trace(), M::dependencies_in_trace());
    }

    /// The builder's first check refuses any build that is not Metal, with an error that names
    /// the variable, and lets the Metal build through to the sizing check.
    #[test]
    fn a_hybrid_on_another_backend_is_refused() {
        assert_eq!(refuse_unless_metal(false), Err(HybridError::NotMetal));
        assert_eq!(refuse_unless_metal(true), Ok(()));
        let msg = refuse_unless_metal(false).unwrap_err().to_string();
        assert!(msg.contains(METAL_HYBRID_ENV), "{msg}");
    }
}
