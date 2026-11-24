mod builder;
mod components;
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
