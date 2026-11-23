//! GPU-accelerated BN254 Groth16 prover for SP1.
//!
//! Reuses sp1-gpu's existing BN254 field arithmetic, G1 MSM, and NTT infrastructure.
//! The Groth16 proving algorithm computes:
//!   - H polynomial via 7 GPU NTTs
//!   - 4 G1 MSMs on GPU (Ar, Bs1, Krs, Krs2)
//!   - 1 G2 MSM on CPU (Bs2, using Pippenger with rayon)
//!   - Scalar multiplications and EC additions for proof assembly

// Metal arm (docs/metal-port/PLAN.md H3, S9): the `cuda` feature (sppark/HIP GPU Groth16) does not
// exist on macOS; Metal Groth16 on the GPU is W5. Every backend branch of this crate is behind
// that feature, so on macOS none of them is compiled.
#[cfg(all(feature = "cuda", target_os = "macos"))]
compile_error!(
    "sp1-gpu-groth16's `cuda` feature is not supported on macOS: the Metal backend has no GPU Groth16 \
     yet (docs/metal-port/PLAN.md W5)"
);

pub mod fq2;
pub mod g2;
#[cfg(feature = "cuda")]
pub mod hot;
pub mod profile;
pub mod proof;
pub mod prover;
#[cfg(feature = "cuda")]
pub mod r1cs_solver;
pub mod stream;
pub mod types;

// Re-export core types from plonk crate
pub use sp1_gpu_plonk::fields::{Fq, Fr};
pub use sp1_gpu_plonk::g1::{G1Affine, G1Jacobian};
pub use sp1_gpu_plonk::{BN254Fq, BN254Fr, BN254G1Affine};
