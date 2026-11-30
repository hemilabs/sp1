mod builder;
mod components;
// The Metal GPU Groth16 prover's placement (docs/metal-port/PLAN.md W5 B5): macOS only.
#[cfg(target_os = "macos")]
pub mod metal_groth16;
// The idle trim of a Metal server (docs/metal-port/PLAN.md E-W6b-16, IT1): macOS only.
#[cfg(target_os = "macos")]
pub mod metal_idle;
pub mod metal_tier;
// The Metal bring-up hybrid (docs/metal-port/PLAN.md V2): macOS only.
#[cfg(target_os = "macos")]
mod hybrid;

pub use builder::*;
pub use components::*;
#[cfg(target_os = "macos")]
pub use hybrid::*;

// Re-export key types from the shard prover.
pub use sp1_gpu_shard_prover::{CudaShardProver, CudaShardProverComponents};
