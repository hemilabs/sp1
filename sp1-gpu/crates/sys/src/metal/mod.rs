//! The Apple Metal backend (`docs/metal-port/PLAN.md` section 3), compiled only with
//! `cfg(metal_backend)` on macOS.
//!
//! H0 (build plumbing) provides the kernel library that `build.rs` compiles from `metal/kernels`
//! (see `build_metal.rs`) and its build record. The runtime modules (allocator, streams, launch,
//! pipelines) are added here by the H1 items.

/// The kernel library (`sp1_gpu.metallib`): every `metal/kernels/**/*.metal` compiled with
/// `-std=metal3.2 -O2 -mmacosx-version-min=<METAL_MACOS_MIN>` and linked.
pub static METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sp1_gpu.metallib"));

/// The build record of [`METALLIB`] as `key=value` lines: `min_macos`, `metal_target`,
/// `metal_triples`, `metal_compiler`, `metal_sdk`, `metal_flags`, `kernel_sources` and
/// `cache_key`. The `metal_*` names follow the zk-miner kit's `BUILDINFO`.
pub const METALLIB_BUILDINFO: &str =
    include_str!(concat!(env!("OUT_DIR"), "/sp1_gpu.metallib.buildinfo"));

/// The minimum macOS that [`METALLIB`] was built for (`ZKMINER_MACOS_MIN`, default `26.0`; `sdk`
/// when the SDK's own version was used).
pub const METAL_MACOS_MIN: &str = env!("SP1_METAL_MACOS_MIN");

/// The value of `key` in [`METALLIB_BUILDINFO`].
pub fn buildinfo_value(key: &str) -> Option<&'static str> {
    METALLIB_BUILDINFO.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
}

// H1a: allocator, address map and working-set budget.
pub mod addr;
pub mod alloc;
pub mod budget;

// H1e: residency (queue-level residency set, heap fallback, debug pointer check).
pub mod residency;

// H1d: status values and the default stream, device info and the remaining runtime functions, the
// PSO cache with its prewarm and offline archive loader, and the 7 non-getter entry points.
pub mod entry;
pub mod info;
pub mod pso;
pub mod status;

// H2: the getter -> pipeline table.
pub mod kernels;

// H1b: streams, events and host callbacks (status values are H1d's `status`).
pub mod event;
pub mod stream;

// H1c: kernel launches (parameter packing, launch checks, flush rule, fault words, the
// `SP1_METAL_PROFILE` counters), copies, fills and the device synchronize.
pub mod copy;
pub mod launch;
// O1: the per-kernel GPU time profile and the CPU/GPU timeline (SP1_GPU_KERNEL_PROFILE,
// SP1_METAL_TIMELINE).
pub mod timeline;

// I2c: the device-round variants of the LogUp-GKR fix-and-sum kernels (chosen by the launch path).
pub mod gkr_device_rounds;

// I4b: the look-back mode (SP1_METAL_LOOKBACK) and the multi-pass fold-metadata fallback.
pub mod lookback;

// X3: the NTT (twiddle tables and the DFT entry points `sppark_init`, `dft_init_twiddles`,
// `batch_coset_dft`).
pub mod dft;
pub mod ntt_tables;

// B3: gnark's Groth16 computeH (`sp1_groth16_compute_h`, the GPU hook gnark-ffi calls) over
// risc0's Metal NTT; B5 hands it to gnark (`groth16_entry_points`).
pub mod groth16_h;

// B1: the GPU R1CS solver (`sp1_r1cs_solver_create`, `_solve`, `_destroy`; sys/src/r1cs.rs) over
// `metal/kernels/r1cs_solver.metal`.
pub mod r1cs;

// T3: the zerocheck struct-layout probes of `layout_check.cu` (only the `ffi_layout` test calls
// them); they panic as not ported until the MSL zerocheck structs exist (I3a/I3b).
pub mod layout_probes;

// B2: the BN254 G1/G2 MSM of the Metal Groth16 prover (W5) and its host-side point arithmetic.
pub mod bn254_host;
pub mod msm;
