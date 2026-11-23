//! The 7 non-getter entry points on Metal (PLAN 3.1 "Non-getter entry points", E5): H1d exports
//! the symbols; the values are H3's and the DFT bodies X3's.
//!
//! - `sppark_init`, `dft_init_twiddles`, `batch_coset_dft` (`sys/src/dft.rs:20-34`): defined by
//!   X3 over the Metal NTT in `sys/src/metal/dft.rs`.
//! - `zerocheck_coop_smem_cap`, `jagged_fold_metadata_block_dim`,
//!   `jagged_fold_metadata_section_size`, `logup_gkr_device_rounds` (`sys/src/kernels.rs:68,142,
//!   143,213`): the PLAN 3.1 values. The cooperative zerocheck kernel cap is Metal's 32 KB of
//!   threadgroup memory (CUDA 96 KB, HIP and SYCL 64 KB, `lib/zerocheck/sequential.cu:1073-1089`),
//!   which disables that kernel until PAR4. The fold-metadata geometry is CUDA's
//!   (`lib/jagged_assist/fold_metadata.cu:29-30,139-145`) until I4b's Metal kernel sets its own.
//!   LogUp-GKR runs its rounds on the host by default (0, the SYCL value,
//!   `lib/logup_gkr/round.cu:636-642`): I2c ported the device rounds, but they stay opt-in
//!   (`SP1_METAL_GKR_DEVICE_ROUNDS=1`, see [`logup_gkr_device_rounds`]) until the owner's
//!   P1-M14 results show the last-threadgroup fence pattern on M1-M4 and macOS 26 (E-W1b-13).

/// The cooperative zerocheck kernel's threadgroup-memory cap on Metal: 32 KiB.
pub const ZEROCHECK_COOP_SMEM_CAP: u32 = 32 * 1024;
/// `jagged_fold_metadata` section size (CUDA's `SECTION_SIZE`).
pub const JAGGED_FOLD_METADATA_SECTION_SIZE: u32 = 512;
/// `jagged_fold_metadata` block size (CUDA's `BLOCK_DIM = SECTION_SIZE / 2`).
pub const JAGGED_FOLD_METADATA_BLOCK_DIM: u32 = JAGGED_FOLD_METADATA_SECTION_SIZE / 2;
/// LogUp-GKR device rounds, the Metal default: 0 (host rounds; see [`logup_gkr_device_rounds`]).
pub const LOGUP_GKR_DEVICE_ROUNDS: u32 = 0;

/// The environment variable that makes [`logup_gkr_device_rounds`] return 1 on Metal (`1` only).
pub const LOGUP_GKR_DEVICE_ROUNDS_ENV: &str = "SP1_METAL_GKR_DEVICE_ROUNDS";

/// The cooperative zerocheck kernel's dynamic threadgroup-memory cap: 32 KiB on Metal.
#[no_mangle]
pub extern "C" fn zerocheck_coop_smem_cap() -> u32 {
    ZEROCHECK_COOP_SMEM_CAP
}

/// `jagged_fold_metadata`'s block size.
#[no_mangle]
pub extern "C" fn jagged_fold_metadata_block_dim() -> u32 {
    JAGGED_FOLD_METADATA_BLOCK_DIM
}

/// `jagged_fold_metadata`'s section size.
#[no_mangle]
pub extern "C" fn jagged_fold_metadata_section_size() -> u32 {
    JAGGED_FOLD_METADATA_SECTION_SIZE
}

/// Whether the LogUp-GKR fix-and-sum kernels may finalize their rounds on the device
/// (`GkrRoundFinalize`, `metal/kernels/logup_gkr_round.metal`, I2c): [`LOGUP_GKR_DEVICE_ROUNDS`]
/// (0, host rounds) unless `SP1_METAL_GKR_DEVICE_ROUNDS=1`, read once per process. CUDA returns 1
/// (`round.cu:636-642`); the prover then still takes the device path only with CUDA's own opt-in,
/// `SP1_GPU_GKR_DEVICE_ROUNDS=1` (`logup_gkr/src/sumcheck.rs`), so on Metal both must be set.
#[no_mangle]
pub extern "C" fn logup_gkr_device_rounds() -> u32 {
    static VALUE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let opted_in = std::env::var(LOGUP_GKR_DEVICE_ROUNDS_ENV).is_ok_and(|v| v.trim() == "1");
        if opted_in {
            1
        } else {
            LOGUP_GKR_DEVICE_ROUNDS
        }
    })
}
