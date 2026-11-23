//! The 7 non-getter entry points on Metal (PLAN 3.1 "Non-getter entry points", E5): H1d exports
//! the symbols; the values are H3's and the DFT bodies X3's.
//!
//! - `sppark_init`, `dft_init_twiddles`, `batch_coset_dft` (`sys/src/dft.rs:20-34`): **placeholders
//!   until X3** replaces them with the Metal NTT (`sys/src/metal/dft.rs`). The two init calls
//!   succeed and do nothing, as SYCL's `dft_init_twiddles` builds nothing for a given size
//!   (`lib/sycl/ntt.cpp:284`); `batch_coset_dft` fails with a message naming X3 for any non-empty
//!   domain, so no caller can mistake it for a transform.
//! - `zerocheck_coop_smem_cap`, `jagged_fold_metadata_block_dim`,
//!   `jagged_fold_metadata_section_size`, `logup_gkr_device_rounds` (`sys/src/kernels.rs:68,142,
//!   143,213`): the PLAN 3.1 values. The cooperative zerocheck kernel cap is Metal's 32 KB of
//!   threadgroup memory (CUDA 96 KB, HIP and SYCL 64 KB, `lib/zerocheck/sequential.cu:1073-1089`),
//!   which disables that kernel until PAR4. The fold-metadata geometry is CUDA's
//!   (`lib/jagged_assist/fold_metadata.cu:29-30,139-145`) until I4b's Metal kernel sets its own.
//!   LogUp-GKR runs its rounds on the host (0, the SYCL value, `lib/logup_gkr/round.cu:636-642`)
//!   until I2c.

use sp1_primitives::SP1Field;

use super::status::{error, SUCCESS};
use crate::runtime::{CudaRustError, CudaStreamHandle};

/// The cooperative zerocheck kernel's threadgroup-memory cap on Metal: 32 KiB.
pub const ZEROCHECK_COOP_SMEM_CAP: u32 = 32 * 1024;
/// `jagged_fold_metadata` section size (CUDA's `SECTION_SIZE`).
pub const JAGGED_FOLD_METADATA_SECTION_SIZE: u32 = 512;
/// `jagged_fold_metadata` block size (CUDA's `BLOCK_DIM = SECTION_SIZE / 2`).
pub const JAGGED_FOLD_METADATA_BLOCK_DIM: u32 = JAGGED_FOLD_METADATA_SECTION_SIZE / 2;
/// LogUp-GKR device rounds: 0 (host rounds) until I2c.
pub const LOGUP_GKR_DEVICE_ROUNDS: u32 = 0;

/// The DFT's setup on the default stream: nothing to do until X3 (module docs).
#[no_mangle]
pub extern "C" fn sppark_init(_stream: CudaStreamHandle) -> CudaRustError {
    SUCCESS
}

/// The DFT's twiddle tables up to `2^max_log_size`: nothing to do until X3 (module docs).
#[no_mangle]
pub extern "C" fn dft_init_twiddles(
    _max_log_size: u32,
    _stream: CudaStreamHandle,
) -> CudaRustError {
    SUCCESS
}

/// The batched coset DFT: not ported yet (X3). An empty domain (`lg_domain_size == 0`) is
/// success with nothing written, as on SYCL (`ntt.cpp:311`).
#[no_mangle]
pub extern "C" fn batch_coset_dft(
    _d_out: *mut SP1Field,
    _d_in: *mut SP1Field,
    lg_domain_size: u32,
    _lg_blowup: u32,
    _shift: SP1Field,
    _poly_count: u32,
    _is_bit_rev: bool,
    _stream: CudaStreamHandle,
) -> CudaRustError {
    if lg_domain_size == 0 {
        return SUCCESS;
    }
    error("batch_coset_dft is not ported to Metal yet (X3, docs/metal-port/PLAN.md section 6)")
}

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
