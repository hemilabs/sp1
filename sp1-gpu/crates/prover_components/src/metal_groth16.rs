//! Metal GPU Groth16 (docs/metal-port/PLAN.md W5 B5): where gnark's GPU Groth16 prover
//! (gnark-ffi `go/sp1/groth16_gpu.go`, the HIP/SYCL path: gnark's proof assembly and SP1's
//! serialisation, B4) runs on the Metal entry points of `sp1-gpu-sys` (B1's R1CS solver, B2's
//! MSMs, B3's computeH; [`sp1_gpu_cudart::sys::metal_groth16_entry_points`]).
//!
//! Three placements, chosen by `SP1_METAL_GROTH16` ([`metal_groth16_mode`]):
//! - **helper** (the default where the Metal tier has `groth16_gpu`): the Groth16 helper process
//!   (the server started as its own helper, `--sp1-groth16-cpu-helper`, as for gnark's CPU prover
//!   since V2) registers the Metal entry points as gnark's hooks before it proves
//!   ([`register_helper_setup`]) and proves with the stripped circuit, gnark's solver (the GPU
//!   R1CS solver with `SP1_GPU_R1CS_SOLVER=gpu` where its data is built) and the GPU for computeH
//!   and the MSMs. Its memory (proving key, circuit, Metal buffers) goes back to the host when it
//!   exits, which in-process proving cannot do (V6: +18-20 GiB held for the server's life).
//! - **in-process**: the server registers the hooks itself (HIP's model on 16 GB cards) and gnark
//!   proves in the server (`prove_isolated` proves in process where hooks are registered).
//! - **cpu** (the revert knob, also `0`/`false`): gnark's CPU prover in the CPU helper, the path
//!   before W5 (no GPU hooks anywhere).
//!
//! In every placement gnark-ffi checks the GPU proof against the verifying key and falls back to
//! its CPU prover if it does not verify, and `SP1_GROTH16_GPU=0` keeps gnark on the CPU (its own
//! switch, read in Go).

use std::path::Path;

/// The variable that places the Metal Groth16 prover: `helper` (default), `in-process` or `cpu`.
pub const METAL_GROTH16_ENV: &str = "SP1_METAL_GROTH16";

/// Where the Groth16 proof of a Metal server is made; see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalGroth16Mode {
    /// gnark's GPU prover on the Metal entry points, in the Groth16 helper process.
    Helper,
    /// gnark's GPU prover on the Metal entry points, in the server process.
    InProcess,
    /// gnark's CPU prover in the CPU helper (no GPU hooks): the pre-W5 path.
    Cpu,
}

/// The placement `SP1_METAL_GROTH16` (`value`) asks for, and why, for the log: `helper` (or `gpu`,
/// `1`, `true`), `in-process`, `cpu` (or `0`, `false`). Unset or empty, the tier decides
/// (`tier_gpu`, the Metal tier's `groth16_gpu`): the helper if true, the CPU prover otherwise. Any
/// other value is ignored, with the tier's default.
pub fn metal_groth16_mode(value: Option<&str>, tier_gpu: bool) -> (MetalGroth16Mode, String) {
    let default = if tier_gpu { MetalGroth16Mode::Helper } else { MetalGroth16Mode::Cpu };
    match value.map(str::trim) {
        None | Some("") => {
            (default, format!("the Metal tier's default (groth16_gpu = {tier_gpu})"))
        }
        Some("helper" | "gpu" | "1" | "true") => {
            (MetalGroth16Mode::Helper, format!("{METAL_GROTH16_ENV}={}", value.unwrap_or_default()))
        }
        Some("in-process") => {
            (MetalGroth16Mode::InProcess, format!("{METAL_GROTH16_ENV}=in-process"))
        }
        Some("cpu" | "0" | "false") => {
            (MetalGroth16Mode::Cpu, format!("{METAL_GROTH16_ENV}={}", value.unwrap_or_default()))
        }
        Some(other) => (
            default,
            format!(
                "{METAL_GROTH16_ENV}={other:?} is not helper, in-process or cpu: the Metal tier's \
                 default (groth16_gpu = {tier_gpu})"
            ),
        ),
    }
}

/// Registers the Metal entry points as gnark's GPU Groth16 hooks in this process: computeH, the
/// G1 and G2 MSMs (the G2 MSM on the GPU: B4 measured 0.7 s there against 3.4 s on the CPU
/// beside the G1 MSMs, gnark-ffi's default on this Mac) and the GPU R1CS solver (used only where
/// its circuit data is named for the circuit). Returns what it registered, for the log, or why it
/// could not (not the Metal backend).
pub fn arm_gnark_gpu_prover() -> Result<String, String> {
    let entry = sp1_gpu_cudart::sys::metal_groth16_entry_points()
        .ok_or_else(|| "this sp1-gpu-sys build is not the Metal backend".to_string())?;
    // The budget, which gnark-ffi reads as the GPU's memory: below 64 GiB it destroys the GPU
    // R1CS solver after each solve unless `SP1_GPU_R1CS_KEEP` says otherwise.
    let total = sp1_gpu_cudart::cuda_memory_info().map_or(0, |(_, total)| total as u64);
    sp1_recursion_gnark_ffi::ffi::set_groth16_gpu_hooks(
        entry.compute_h,
        entry.msm_g1,
        entry.msm_g2,
        total,
    );
    sp1_recursion_gnark_ffi::ffi::set_groth16_g2_msm_on_gpu(true);
    sp1_recursion_gnark_ffi::ffi::set_groth16_gpu_r1cs_solver(
        entry.r1cs_create,
        entry.r1cs_solve,
        entry.r1cs_destroy,
    );
    Ok(format!(
        "Metal computeH, G1/G2 MSMs and R1CS solver, budget {:.2} GiB",
        total as f64 / (1u64 << 30) as f64
    ))
}

/// The Metal allocator's cache cap in the Groth16 helper, unless `SP1_METAL_POOL_CACHE_BYTES` is
/// set. With the default (half the budget) computeH's freed buffers stay cached while the MSMs
/// allocate theirs: one proof's peak GPU-resident was 5.74 GB with it and 4.61 GB with 1 GiB
/// (17.75 against 17.01 GB `phys_footprint`, 7.14 against 7.18 s; notes/B5.md).
pub const HELPER_POOL_CACHE_BYTES: u64 = 1 << 30;

/// The helper's GPU setup ([`register_helper_setup`]): a small allocator cache (the helper proves
/// once and exits), then gnark's hooks.
fn helper_gpu_setup(_build_dir: &Path) -> Result<String, String> {
    sp1_gpu_cudart::sys::metal_set_pool_cache_default(Some(HELPER_POOL_CACHE_BYTES));
    arm_gnark_gpu_prover()
}

/// Lets a Groth16 helper started from this binary arm the Metal GPU prover when its server asks
/// for it (the helper placement). Call it first thing in `main`, before
/// `sp1_recursion_gnark_ffi::run_groth16_cpu_helper_if_requested`; it only records a function.
/// Nothing on other backends.
pub fn register_helper_setup() {
    if sp1_gpu_cudart::sys::BACKEND == "metal" {
        sp1_recursion_gnark_ffi::metal_helper::set_gpu_setup(helper_gpu_setup);
    }
}

/// Places the Metal server's Groth16 prover ([`metal_groth16_mode`] of `SP1_METAL_GROTH16` and the
/// tier's `groth16_gpu`): has its helpers arm the GPU prover, registers it in this process, or
/// neither. Returns the placement.
pub(crate) fn arm_for_server(tier_gpu: bool) -> MetalGroth16Mode {
    let value = std::env::var(METAL_GROTH16_ENV).ok();
    let (mode, why) = metal_groth16_mode(value.as_deref(), tier_gpu);
    let mode = match mode {
        MetalGroth16Mode::InProcess => match arm_gnark_gpu_prover() {
            Ok(what) => {
                tracing::info!(
                    "Groth16 on Metal: gnark's GPU prover in this process ({why}): {what}"
                );
                MetalGroth16Mode::InProcess
            }
            Err(e) => {
                tracing::warn!("Groth16 on Metal: not in process ({e}); gnark's CPU helper");
                MetalGroth16Mode::Cpu
            }
        },
        MetalGroth16Mode::Helper => {
            tracing::info!("Groth16 on Metal: gnark's GPU prover in the Groth16 helper ({why})");
            MetalGroth16Mode::Helper
        }
        MetalGroth16Mode::Cpu => {
            tracing::info!("Groth16 on Metal: gnark's CPU prover in the CPU helper ({why})");
            MetalGroth16Mode::Cpu
        }
    };
    sp1_recursion_gnark_ffi::metal_helper::set_helper_uses_gpu(mode == MetalGroth16Mode::Helper);
    mode
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tier_decides_unless_the_variable_says_otherwise() {
        let mode = |v: Option<&str>, tier| metal_groth16_mode(v, tier).0;
        assert_eq!(mode(None, true), MetalGroth16Mode::Helper);
        assert_eq!(mode(None, false), MetalGroth16Mode::Cpu);
        assert_eq!(mode(Some(""), true), MetalGroth16Mode::Helper);
        assert_eq!(mode(Some(" "), false), MetalGroth16Mode::Cpu);
        for v in ["helper", "gpu", "1", "true", " helper "] {
            assert_eq!(mode(Some(v), false), MetalGroth16Mode::Helper, "{v}");
        }
        for v in ["cpu", "0", "false"] {
            assert_eq!(mode(Some(v), true), MetalGroth16Mode::Cpu, "{v}");
        }
        assert_eq!(mode(Some("in-process"), false), MetalGroth16Mode::InProcess);
        // Anything else is ignored, not guessed at.
        for v in ["yes", "GPU", "inprocess", "off"] {
            assert_eq!(mode(Some(v), true), MetalGroth16Mode::Helper, "{v}");
            assert_eq!(mode(Some(v), false), MetalGroth16Mode::Cpu, "{v}");
            assert!(metal_groth16_mode(Some(v), true).1.contains("is not helper"), "{v}");
        }
    }
}
