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
//!   LogUp-GKR runs its rounds on the device (I2c's last-threadgroup finalize, CUDA's value 1)
//!   by default only on the GPUs where that fence pattern is validated on real hardware
//!   ([`DEVICE_ROUNDS_VERIFIED_CHIPS`]: the M5 Max, item O2), and on the host elsewhere (0,
//!   the SYCL value, `lib/logup_gkr/round.cu:636-642`) until the owner's P1-M14 / O2 pack
//!   results show the pattern on M1-M4 and macOS 26 (E-W1b-13, PLAN rule P5).
//!   `SP1_METAL_GKR_DEVICE_ROUNDS` overrides it both ways (see [`logup_gkr_device_rounds`]).

/// The cooperative zerocheck kernel's threadgroup-memory cap on Metal: 32 KiB.
pub const ZEROCHECK_COOP_SMEM_CAP: u32 = 32 * 1024;
/// `jagged_fold_metadata` section size (CUDA's `SECTION_SIZE`).
pub const JAGGED_FOLD_METADATA_SECTION_SIZE: u32 = 512;
/// `jagged_fold_metadata` block size (CUDA's `BLOCK_DIM = SECTION_SIZE / 2`).
pub const JAGGED_FOLD_METADATA_BLOCK_DIM: u32 = JAGGED_FOLD_METADATA_SECTION_SIZE / 2;
/// LogUp-GKR device rounds on a GPU outside [`DEVICE_ROUNDS_VERIFIED_CHIPS`]: 0 (host rounds; see
/// [`logup_gkr_device_rounds`]).
pub const LOGUP_GKR_DEVICE_ROUNDS: u32 = 0;

/// The environment variable that overrides [`logup_gkr_device_rounds`] on Metal: `1` device
/// rounds, `0` host rounds, unset, empty or `auto` the per-GPU default.
pub const LOGUP_GKR_DEVICE_ROUNDS_ENV: &str = "SP1_METAL_GKR_DEVICE_ROUNDS";

/// Device-name prefixes of the GPUs on which LogUp-GKR device rounds are the default (item O2,
/// PLAN rule P5): their last-threadgroup finalize relies on device-scope fences across
/// threadgroups, validated on real hardware only on the M5 Max (I2c's tests and mutations, the
/// E7 `LB-LAST` probe, 2,000/2,000; P1-M14). Owner decision (2026-11-30, PLAN E-W6b-11): the plain
/// M5 and the M5 Pro, the same family but untested, keep host rounds until the O2 pack
/// (`scratch/sp1/W6/O2/m2pack`) is accepted on one; the pack also adds the M1-M4 rows. Names
/// containing one of [`DEVICE_ROUNDS_UNVERIFIED_MARKERS`] are left out.
pub const DEVICE_ROUNDS_VERIFIED_CHIPS: &[&str] = &["Apple M5 Max"];

/// Device-name words that keep a GPU on host rounds although its name starts with one of
/// [`DEVICE_ROUNDS_VERIFIED_CHIPS`]: `Ultra` parts join two dies (UltraFusion), and device-scope
/// fences and the last-threadgroup finalize across dies are not validated on real hardware (only
/// one M5 Max was). Enabling them there is an owner decision after the O2 pack runs on one.
pub const DEVICE_ROUNDS_UNVERIFIED_MARKERS: &[&str] = &["Ultra"];

/// The value of [`logup_gkr_device_rounds`] for a `SP1_METAL_GKR_DEVICE_ROUNDS` value (`None`:
/// unset) on a GPU called `device_name` (empty without a device): `Ok(1)` device rounds, `Ok(0)`
/// host rounds. An unknown value is an error naming the accepted ones.
pub fn select_logup_gkr_device_rounds(
    value: Option<&str>,
    device_name: &str,
) -> Result<u32, String> {
    match value.map(str::trim) {
        None | Some("") | Some("auto") => {
            let verified =
                DEVICE_ROUNDS_VERIFIED_CHIPS.iter().any(|chip| device_name.starts_with(chip));
            let excluded = DEVICE_ROUNDS_UNVERIFIED_MARKERS
                .iter()
                .any(|marker| device_name.split_whitespace().any(|word| word == *marker));
            if verified && !excluded {
                Ok(1)
            } else {
                Ok(LOGUP_GKR_DEVICE_ROUNDS)
            }
        }
        Some("1") => Ok(1),
        Some("0") => Ok(0),
        Some(other) => Err(format!(
            "{LOGUP_GKR_DEVICE_ROUNDS_ENV}={other:?}: expected `auto`, `1` (device rounds) or `0` \
             (host rounds)"
        )),
    }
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

/// Whether the LogUp-GKR fix-and-sum kernels may finalize their rounds on the device
/// (`GkrRoundFinalize`, `metal/kernels/logup_gkr_round.metal`, I2c), read once per process:
/// [`select_logup_gkr_device_rounds`] for `SP1_METAL_GKR_DEVICE_ROUNDS` and the device's name: 1 on
/// [`DEVICE_ROUNDS_VERIFIED_CHIPS`] and with `SP1_METAL_GKR_DEVICE_ROUNDS=1`, 0 (host rounds) on
/// other GPUs, without a device and with `SP1_METAL_GKR_DEVICE_ROUNDS=0`. An unknown value is
/// reported on stderr and gives host rounds (the path that needs no cross-threadgroup ordering;
/// this C entry point must not panic). CUDA returns 1 (`round.cu:636-642`) and the prover takes
/// the device path there only with `SP1_GPU_GKR_DEVICE_ROUNDS=1`; on Metal the prover follows this
/// value unless `SP1_GPU_GKR_DEVICE_ROUNDS` is set to something other than `1`
/// (`logup_gkr/src/sumcheck.rs`, O2).
#[no_mangle]
pub extern "C" fn logup_gkr_device_rounds() -> u32 {
    static VALUE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let value = std::env::var(LOGUP_GKR_DEVICE_ROUNDS_ENV).ok();
        let name = super::info::device_name().unwrap_or("");
        let rounds = select_logup_gkr_device_rounds(value.as_deref(), name).unwrap_or_else(|e| {
            eprintln!("sp1-gpu (Metal): {e}; using host rounds");
            0
        });
        if super::residency::debug_enabled() {
            eprintln!("sp1-gpu (Metal): LogUp-GKR device rounds {rounds} on {name:?}");
        }
        rounds
    })
}
