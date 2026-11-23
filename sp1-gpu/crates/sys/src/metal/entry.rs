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
//!   LogUp-GKR runs its rounds on the host (0, the SYCL value, `lib/logup_gkr/round.cu:636-642`)
//!   until I2c.

/// The cooperative zerocheck kernel's threadgroup-memory cap on Metal: 32 KiB.
pub const ZEROCHECK_COOP_SMEM_CAP: u32 = 32 * 1024;
/// `jagged_fold_metadata` section size (CUDA's `SECTION_SIZE`).
pub const JAGGED_FOLD_METADATA_SECTION_SIZE: u32 = 512;
/// `jagged_fold_metadata` block size (CUDA's `BLOCK_DIM = SECTION_SIZE / 2`).
pub const JAGGED_FOLD_METADATA_BLOCK_DIM: u32 = JAGGED_FOLD_METADATA_SECTION_SIZE / 2;
/// LogUp-GKR device rounds: 0 (host rounds) until I2c.
pub const LOGUP_GKR_DEVICE_ROUNDS: u32 = 0;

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

/// 0: LogUp-GKR finalizes its rounds on the host on Metal until I2c.
#[no_mangle]
pub extern "C" fn logup_gkr_device_rounds() -> u32 {
    LOGUP_GKR_DEVICE_ROUNDS
}
