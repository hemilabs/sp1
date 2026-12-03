//! Inter-threadgroup look-back on Metal (PLAN 4.9, E7, `SP1_METAL_LOOKBACK`; item I4b).
//!
//! `jagged_fold_metadata_kernel` (`metal/kernels/jagged_fold_metadata.metal`, CUDA
//! `fold_metadata.cu:104`) is a ticketed decoupled look-back scan: a threadgroup takes a dynamic
//! ticket and waits only on lower tickets, which have started. Apple documents no forward-progress
//! guarantee across threadgroups, so the PLAN allows the pattern only with a multi-pass fallback
//! and a kill switch, and makes it the default only on chips where the P1-M14 probe pack passed
//! (`check_this_mac.sh` / `run_pack.sh`; E-W0-14: any chip other than M5 is unknown until the
//! owner's M1–M4 runs).
//!
//! `SP1_METAL_LOOKBACK` ([`MODE_ENV`]):
//! - unset, empty or `auto`: [`Mode::Ticketed`] on [`VERIFIED_CHIPS`] (the M5 Max), else
//!   [`Mode::Multipass`];
//! - `ticketed`: the look-back kernel everywhere;
//! - `multipass`: the fallback everywhere (the kill switch of PLAN 3.7).
//!
//! In multi-pass mode a launch of the getter's kernel through `cuda_launch_kernel` is replaced by
//! three dispatches on the same stream, with the caller's argument array (the three library
//! kernels take the getter's parameter struct): per-tile sums, one-threadgroup scan of the tile
//! sums, per-tile rescan plus prefix. The outputs (`new_column_heights`, `new_start_indices`) are
//! the same words; `block_counter` and `flags` are not written, and `scan_values` holds the
//! inclusive prefix of the tile sums as in ticketed mode. The callers allocate that scratch per
//! launch (`utils/src/jagged.rs`, `zerocheck/src/primitives.rs`), so nothing reads the counters.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use super::kernels::{kernel_by_name, ArgKind, KernelDesc, KernelStatus, KernelUsage};
use super::launch::launch_pipeline;
use super::pso::{self, Pipeline};
use super::status;
use super::stream::Stream;
use crate::runtime::{CudaRustError, Dim3};

/// Chooses the look-back mode: `auto` (the default), `ticketed` or `multipass`.
pub const MODE_ENV: &str = "SP1_METAL_LOOKBACK";

/// Device-name prefixes of the chips on which the P1-M14 look-back probes (LB-TICKET at 1K, 16K
/// and 64K threadgroups) passed (`BASELINES-SP1.md` section 1). `auto` uses the ticketed kernel
/// only on these. P1-M14 adds the M1–M4 rows when the owner has run the pack there. Owner decision
/// (2026-11-30, PLAN E-W6b-12): the plain M5 and the M5 Pro, the same family but untested, use the
/// multipass scan until the pack passes on one (it costs ~0.4 % at 2^28 on the M5 Max).
pub const VERIFIED_CHIPS: &[&str] = &["Apple M5 Max"];

/// The getter whose launches this module routes.
pub const FOLD_METADATA_KERNEL: &str = "jagged_fold_metadata_kernel";

/// Values per tile and threads per threadgroup of the fold-metadata kernels (CUDA's
/// `SECTION_SIZE` and `BLOCK_DIM`; `entry.rs` exports the same values).
pub const SECTION_SIZE: u32 = super::entry::JAGGED_FOLD_METADATA_SECTION_SIZE;
pub const BLOCK_DIM: u32 = super::entry::JAGGED_FOLD_METADATA_BLOCK_DIM;

/// How inter-threadgroup scans run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The ticketed decoupled look-back kernel (CUDA's algorithm, one dispatch).
    Ticketed,
    /// Tile sums, a one-threadgroup scan of them, then per-tile prefixes (three dispatches; no
    /// threadgroup waits for another).
    Multipass,
}

impl Mode {
    /// The mode for a `SP1_METAL_LOOKBACK` value (`None`: unset) on a device called
    /// `device_name`. An unknown value is an error naming the accepted ones.
    pub fn select(value: Option<&str>, device_name: &str) -> Result<Mode, String> {
        match value.map(str::trim) {
            None | Some("") | Some("auto") => {
                if VERIFIED_CHIPS.iter().any(|chip| device_name.starts_with(chip)) {
                    Ok(Mode::Ticketed)
                } else {
                    Ok(Mode::Multipass)
                }
            }
            Some("ticketed") => Ok(Mode::Ticketed),
            Some("multipass") => Ok(Mode::Multipass),
            Some(other) => {
                Err(format!("{MODE_ENV}={other:?}: expected `auto`, `ticketed` or `multipass`"))
            }
        }
    }
}

/// The process's look-back mode, chosen once from `SP1_METAL_LOOKBACK` and the device
/// ([`Mode::Multipass`] without a device). An invalid value panics with the accepted ones rather
/// than being ignored.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let name = super::alloc::device().map(|d| d.name().to_owned()).unwrap_or_default();
        let value = std::env::var(MODE_ENV).ok();
        let mode = Mode::select(value.as_deref(), &name)
            .unwrap_or_else(|e| panic!("sp1-gpu (Metal): {e}"));
        if super::residency::debug_enabled() {
            eprintln!("sp1-gpu (Metal): look-back mode {mode:?} on {name}");
        }
        mode
    })
}

/// The getter id of [`FOLD_METADATA_KERNEL`].
fn fold_metadata_id() -> usize {
    static ID: OnceLock<usize> = OnceLock::new();
    *ID.get_or_init(|| {
        kernel_by_name(FOLD_METADATA_KERNEL).map(|(id, _)| id).expect("the getter is declared")
    })
}

const FOLD_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
];

const fn desc(name: &'static str) -> KernelDesc {
    KernelDesc {
        name,
        module: "lookback",
        usage: KernelUsage::Live,
        status: KernelStatus::Ported,
        args: FOLD_ARGS,
        max_tg: BLOCK_DIM,
        static_tg_bytes: 4 * SECTION_SIZE,
        simd32: false,
    }
}

/// The three passes of the multi-pass fold metadata, by library name.
pub static MULTIPASS_KERNELS: [KernelDesc; 3] = [
    desc("jagged_fold_metadata_mp_tiles"),
    desc("jagged_fold_metadata_mp_scan"),
    desc("jagged_fold_metadata_mp_apply"),
];

fn multipass_pipelines() -> Result<&'static [Arc<Pipeline>; 3], CudaRustError> {
    static PIPELINES: OnceLock<Result<[Arc<Pipeline>; 3], String>> = OnceLock::new();
    PIPELINES
        .get_or_init(|| {
            let cache = pso::global()?;
            Ok([
                cache.get(MULTIPASS_KERNELS[0].name)?,
                cache.get(MULTIPASS_KERNELS[1].name)?,
                cache.get(MULTIPASS_KERNELS[2].name)?,
            ])
        })
        .as_ref()
        .map_err(|e| status::error(format!("sp1-gpu (Metal) {FOLD_METADATA_KERNEL}: {e}")))
}

/// Called by `cuda_launch_kernel` for every launch: `None` to launch kernel `id` as usual, or the
/// result of running it another way (the multi-pass fold metadata in [`Mode::Multipass`]).
///
/// # Safety
///
/// As `cuda_launch_kernel`: `args` holds one valid pointer per parameter of kernel `id`.
pub unsafe fn route(
    id: usize,
    grid: Dim3,
    block: Dim3,
    args: *const *mut c_void,
    stream: &Arc<Stream>,
) -> Option<Result<(), CudaRustError>> {
    if id != fold_metadata_id() || mode() == Mode::Ticketed {
        return None;
    }
    // SAFETY: the caller's contract.
    Some(unsafe { fold_metadata_multipass(grid, block, args, stream) })
}

/// The multi-pass fold metadata: the getter's grid of tiles (CUDA's `ceil(n_columns / 512)`,
/// at least 1) for passes 1 and 3, one threadgroup for pass 2, the getter's block (256).
///
/// # Safety
///
/// `args` holds the getter's 7 parameter pointers.
pub unsafe fn fold_metadata_multipass(
    grid: Dim3,
    block: Dim3,
    args: *const *mut c_void,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    let [tiles, scan, apply] = multipass_pipelines()?;
    // SAFETY: the three kernels take the getter's parameter struct, from the caller's arguments.
    unsafe {
        launch_pipeline(&MULTIPASS_KERNELS[0], tiles, grid, block, args, 0, stream)?;
        launch_pipeline(&MULTIPASS_KERNELS[1], scan, Dim3::x(1), block, args, 0, stream)?;
        launch_pipeline(&MULTIPASS_KERNELS[2], apply, grid, block, args, 0, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_is_ticketed_only_on_verified_chips() {
        assert_eq!(Mode::select(None, "Apple M5 Max").unwrap(), Mode::Ticketed);
        assert_eq!(Mode::select(Some("auto"), "Apple M5 Max").unwrap(), Mode::Ticketed);
        for chip in
            ["Apple M5", "Apple M5 Pro", "Apple M1", "Apple M2 Max", "Apple M3 Pro", "Apple M4", ""]
        {
            assert_eq!(Mode::select(None, chip).unwrap(), Mode::Multipass, "{chip}");
        }
    }

    #[test]
    fn explicit_values_win_and_unknown_values_are_errors() {
        assert_eq!(Mode::select(Some("multipass"), "Apple M5 Max").unwrap(), Mode::Multipass);
        assert_eq!(Mode::select(Some(" ticketed "), "Apple M1").unwrap(), Mode::Ticketed);
        let e = Mode::select(Some("fast"), "Apple M5").unwrap_err();
        assert!(e.contains("SP1_METAL_LOOKBACK") && e.contains("multipass"), "{e}");
    }
}
