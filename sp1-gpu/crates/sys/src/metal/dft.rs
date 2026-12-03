//! The DFT entry points on Metal (item X3; PLAN 3.1 "Non-getter entry points", E5):
//! `sppark_init`, `dft_init_twiddles` and `batch_coset_dft` (`sys/src/dft.rs`), over the Metal
//! NTT in `metal/kernels/ntt.metal`.
//!
//! Port of the host side of `lib/ntt/kb_ntt.cu` (`kb_ntt_coset_dft`), which HIP and SYCL run for
//! `batch_coset_dft` (`include/ntt/sppark.cuh:203-232`, `lib/sycl/ntt.cpp:302-320`). It computes
//! what CUDA's sppark `batch_coset_dft` computes, bit for bit: column c's n = 2^lg_domain_size
//! coefficients (natural order, column stride n) are multiplied by (3 * shift)^i, zero-padded to
//! N = n << lg_blowup, and the column's N evaluations are written at column stride N, in
//! bit-reversed order when `is_bit_rev`, else in natural order. (The encoder passes
//! `shift / generator`, so the coset is the caller's `shift * H_N`, as with p3's `coset_dft`.)
//!
//! The pass plan is `kb_ntt.cu`'s, unchanged: the coset power tables (`kb_ntt_powers`); the
//! global DIF stages above the 2^12-element tile in passes of at most [`KMAX`] stages, split as
//! evenly as possible, the first one reading the coefficients directly when its stages cover the
//! zero padding (`kb_ntt_dif_first_K`, else `kb_ntt_spread` first); the last 12 stages in one
//! threadgroup tile (`kb_ntt_dif_tile`); and the bit reversal for natural-order output.
//!
//! Differences from `kb_ntt.cu` (none changes a result):
//! - `lg_domain_size + lg_blowup` above the two-adicity (24) is an error here; HIP would read
//!   past its twiddle tables. A null pointer for a non-empty transform, and an output range
//!   that overlaps the input range, are errors too (sppark's per-column LDE would overwrite later
//!   columns' input; the encoder never aliases them).
//! - The twiddle tables are synchronous allocations, built on the CPU in place (`ntt_tables.rs`).
//! - The tile kernel runs with 256 threads ([`TILE_THREADS`], O4: 512 in `kb_ntt.cu`), or the
//!   pipeline's limit when that is lower.
//! - `SP1_LEGACY_NTT` and the fused LDE (`SP1_GPU_LDE_FUSED`, `ntt/lde_fused.cuh`) are not on
//!   Metal: the fused LDE is bit-identical to this path and is parity item PAR9; there is no
//!   legacy sppark path to select.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use sp1_primitives::SP1Field;

use super::alloc::{cuda_free_async, cuda_malloc_async};
use super::kernels::{ArgKind, KernelDesc, KernelStatus, KernelUsage};
use super::launch::launch_pipeline;
use super::ntt_tables::{self, mul_mod, pow_mod, to_monty, GROUP_GEN, R_INV, TWO_ADICITY};
use super::pso::{self, Pipeline};
use super::status::{self, SUCCESS};
use super::stream::{self, Stream};
use crate::runtime::{CudaRustError, CudaStreamHandle, Dim3};

/// Stages per global pass, at most.
pub const KMAX: u32 = 5;
/// log2 of the threadgroup tile (16 KiB of KoalaBear elements).
pub const LG_TILE: u32 = 12;
/// The tile kernel's `[[max_total_threads_per_threadgroup]]`.
pub const TILE_MAX_THREADS: u32 = 512;
/// Threads of a tile launch: 2^(LG_TILE - 4), so a full tile takes the kernel's register rounds
/// of four stages (O4, Wave 6; `tile_rounds<4>` in ntt.metal). Upstream's `kb_ntt.cu` uses 512.
pub const TILE_THREADS: u32 = 1 << (LG_TILE - 4);
/// Threads per threadgroup of the other kernels.
pub const BLOCK: u32 = 256;
/// Threadgroups of a grid-stride launch, at most.
pub const MAX_GRID: u64 = 65536;
/// log2 of the low coset power table's length.
pub const LG_POW_LO: u32 = 11;

const POWERS_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::Felt,
    ArgKind::Felt,
    ArgKind::Felt,
    ArgKind::Felt,
];
const SPREAD_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U64,
    ArgKind::Ptr,
    ArgKind::Ptr,
];
const PASS_ARGS: &[ArgKind] =
    &[ArgKind::Ptr, ArgKind::U32, ArgKind::U32, ArgKind::U64, ArgKind::Ptr, ArgKind::Ptr];
const FIRST_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U64,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
];
const TILE_ARGS: &[ArgKind] =
    &[ArgKind::Ptr, ArgKind::U32, ArgKind::U64, ArgKind::Ptr, ArgKind::Ptr];
const BITREV_ARGS: &[ArgKind] = &[ArgKind::Ptr, ArgKind::U32, ArgKind::U64];

const fn desc(
    name: &'static str,
    args: &'static [ArgKind],
    max_tg: u32,
    static_tg_bytes: u32,
) -> KernelDesc {
    KernelDesc {
        name,
        module: "dft",
        usage: KernelUsage::Live,
        status: KernelStatus::Ported,
        args,
        max_tg,
        static_tg_bytes,
        simd32: false,
    }
}

static POWERS: KernelDesc = desc("kb_ntt_powers", POWERS_ARGS, 1024, 0);
static SPREAD: KernelDesc = desc("kb_ntt_spread", SPREAD_ARGS, 1024, 0);
static PASS: [KernelDesc; 5] = [
    desc("kb_ntt_dif_pass_1", PASS_ARGS, 1024, 0),
    desc("kb_ntt_dif_pass_2", PASS_ARGS, 1024, 0),
    desc("kb_ntt_dif_pass_3", PASS_ARGS, 1024, 0),
    desc("kb_ntt_dif_pass_4", PASS_ARGS, 1024, 0),
    desc("kb_ntt_dif_pass_5", PASS_ARGS, 1024, 0),
];
static FIRST: [KernelDesc; 5] = [
    desc("kb_ntt_dif_first_1", FIRST_ARGS, 1024, 0),
    desc("kb_ntt_dif_first_2", FIRST_ARGS, 1024, 0),
    desc("kb_ntt_dif_first_3", FIRST_ARGS, 1024, 0),
    desc("kb_ntt_dif_first_4", FIRST_ARGS, 1024, 0),
    desc("kb_ntt_dif_first_5", FIRST_ARGS, 1024, 0),
];
static TILE: KernelDesc = desc("kb_ntt_dif_tile", TILE_ARGS, TILE_MAX_THREADS, 4 << LG_TILE);
static BITREV: KernelDesc = desc("kb_ntt_bit_reverse", BITREV_ARGS, 1024, 0);

/// Every kernel of the Metal NTT, by library name.
pub fn kernel_names() -> impl Iterator<Item = &'static str> {
    [&POWERS, &SPREAD, &TILE, &BITREV]
        .into_iter()
        .chain(PASS.iter())
        .chain(FIRST.iter())
        .map(|d| d.name)
}

/// One kernel: its description and pipeline.
struct Kernel {
    desc: &'static KernelDesc,
    pipeline: Arc<Pipeline>,
}

/// The pipelines of the NTT, created once (an error is kept).
struct Kernels {
    powers: Kernel,
    spread: Kernel,
    pass: Vec<Kernel>,
    first: Vec<Kernel>,
    tile: Kernel,
    bitrev: Kernel,
}

fn kernels() -> Result<&'static Kernels, String> {
    static KERNELS: OnceLock<Result<Kernels, String>> = OnceLock::new();
    KERNELS
        .get_or_init(|| {
            let cache = pso::global()?;
            let k = |desc: &'static KernelDesc| -> Result<Kernel, String> {
                Ok(Kernel { desc, pipeline: cache.get(desc.name)? })
            };
            Ok(Kernels {
                powers: k(&POWERS)?,
                spread: k(&SPREAD)?,
                pass: PASS.iter().map(k).collect::<Result<_, _>>()?,
                first: FIRST.iter().map(k).collect::<Result<_, _>>()?,
                tile: k(&TILE)?,
                bitrev: k(&BITREV)?,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn fail(message: impl AsRef<str>) -> CudaRustError {
    status::error(format!("sp1-gpu (Metal) batch_coset_dft: {}", message.as_ref()))
}

/// Builds the twiddle tables and the pipelines (the first transform's setup).
fn init() -> CudaRustError {
    match ntt_tables::tables().and_then(|_| kernels().map(|_| ())) {
        Ok(()) => SUCCESS,
        Err(e) => status::error(format!("sp1-gpu (Metal) NTT init: {e}")),
    }
}

/// Threadgroups of a grid-stride launch over `threads` elements of work.
fn grid_for(threads: u64) -> u32 {
    threads.div_ceil(u64::from(BLOCK)).clamp(1, MAX_GRID) as u32
}

/// `block` threads, or the pipeline's limit rounded down to a multiple of 32 when lower.
fn block_for(k: &Kernel, block: u32) -> u32 {
    let max = k.pipeline.max_total_threads_per_threadgroup;
    if block <= max {
        block
    } else {
        (max / 32 * 32).max(1)
    }
}

/// One launch of `k` with `args` (one pointer per parameter).
fn launch(
    k: &Kernel,
    grid: u32,
    block: u32,
    args: &[*const c_void],
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    debug_assert_eq!(args.len(), k.desc.args.len());
    // SAFETY: each pointer points at a value of its parameter's kind (the callers below), and
    // the device pointers are the caller's validated buffers or this module's tables.
    unsafe {
        launch_pipeline(
            k.desc,
            &k.pipeline,
            Dim3::x(grid),
            Dim3::x(block_for(k, block)),
            args.as_ptr() as *const *mut c_void,
            0,
            stream,
        )
    }
}

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$(&$v as *const _ as *const c_void),*] };
}

/// The pass plan of a transform of 2^lg_ext evaluations from 2^lg_n coefficients
/// (`kb_ntt_coset_dft`): the stages per global pass, and whether the first pass reads the
/// coefficients itself (no spread).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Stages of the threadgroup tile pass: min(lg_ext, LG_TILE).
    pub lg_top: u32,
    /// Stages of each global pass, first to last.
    pub passes: Vec<u32>,
    /// The first global pass folds the spread in.
    pub fused: bool,
}

/// The pass plan for `lg_n` coefficients and `lg_blowup` (requires lg_n >= 1).
pub fn plan(lg_n: u32, lg_blowup: u32) -> Plan {
    let lg_ext = lg_n + lg_blowup;
    let lg_top = lg_ext.min(LG_TILE);
    let global_stages = lg_ext - lg_top;
    let count = global_stages.div_ceil(KMAX);
    let mut passes = Vec::with_capacity(count as usize);
    let mut done = 0;
    for p in 0..count {
        let k = (global_stages - done).div_ceil(count - p);
        passes.push(k);
        done += k;
    }
    let fused = count > 0 && lg_blowup <= passes[0];
    Plan { lg_top, passes, fused }
}

/// One validated transform (`kb_ntt_coset_dft`'s arguments).
struct Transform {
    d_out: u64,
    d_in: u64,
    lg_n: u32,
    lg_blowup: u32,
    shift_monty: u32,
    cols: u32,
    bit_rev_output: bool,
}

/// The batched coset DFT (`kb_ntt_coset_dft`) on `handle`'s stream; see the module documentation.
///
/// # Safety
///
/// `d_in` holds `cols << lg_n` and `d_out` `cols << (lg_n + lg_blowup)` device elements;
/// `handle` is null or a live stream handle.
unsafe fn coset_dft(t: Transform, handle: CudaStreamHandle) -> Result<(), CudaRustError> {
    let Transform { d_out, d_in, lg_n, lg_blowup, shift_monty, cols, bit_rev_output } = t;
    let lg_ext = lg_n + lg_blowup;
    let tables = ntt_tables::tables().map_err(fail)?;
    let k = kernels().map_err(fail)?;
    // SAFETY: the caller passes a live stream handle.
    let stream = unsafe { stream::stream_from_handle(handle) };
    let (tw_top, tw_levels) = (tables.top(), tables.levels());

    // The coset powers: base = 3 * shift (shift and base in Montgomery form).
    let base_c = mul_mod(GROUP_GEN, mul_mod(shift_monty, R_INV));
    let hi_count: u32 = if lg_n > LG_POW_LO { 1 << (lg_n - LG_POW_LO) } else { 1 };
    let base = to_monty(base_c);
    let step = to_monty(pow_mod(base_c, 1 << LG_POW_LO));
    let one = to_monty(1);
    let factor = one;
    let pow_len = (1usize << LG_POW_LO) + hi_count as usize;
    let mut d_pow: *mut c_void = std::ptr::null_mut();
    // SAFETY: a writable slot.
    status::to_result(unsafe { cuda_malloc_async(&mut d_pow, pow_len * 4, handle) })?;
    let pow_lo = d_pow as u64;
    let pow_hi = pow_lo + (4u64 << LG_POW_LO);
    let result = (|| {
        let count = hi_count.max(1 << LG_POW_LO);
        launch(
            &k.powers,
            count.div_ceil(BLOCK),
            BLOCK,
            &args![pow_lo, pow_hi, hi_count, base, step, factor, one],
            &stream,
        )?;
        let plan = plan(lg_n, lg_blowup);
        if !plan.fused {
            let total = u64::from(cols) << lg_ext;
            launch(
                &k.spread,
                grid_for(total),
                BLOCK,
                &args![d_out, d_in, lg_n, lg_ext, total, pow_lo, pow_hi],
                &stream,
            )?;
        }
        let mut s = lg_ext - 1;
        for (p, &kk) in plan.passes.iter().enumerate() {
            let total = u64::from(cols) << (lg_ext - kk);
            let i = kk as usize - 1;
            if p == 0 && plan.fused {
                launch(
                    &k.first[i],
                    grid_for(total),
                    BLOCK,
                    &args![d_out, d_in, lg_n, lg_ext, total, tw_top, tw_levels, pow_lo, pow_hi],
                    &stream,
                )?;
            } else {
                launch(
                    &k.pass[i],
                    grid_for(total),
                    BLOCK,
                    &args![d_out, lg_ext, s, total, tw_top, tw_levels],
                    &stream,
                )?;
            }
            s -= kk;
        }
        Ok(plan.lg_top)
    })();
    // The power tables are no longer read once the first pass is encoded: freed in stream order
    // (also after an error, as nothing later uses them).
    // SAFETY: `d_pow` came from `cuda_malloc_async` on this stream.
    let freed = status::to_result(unsafe { cuda_free_async(d_pow, handle) });
    let lg_top = result?;
    freed?;
    let tiles = u64::from(cols) << (lg_ext - lg_top);
    launch(
        &k.tile,
        tiles.min(MAX_GRID) as u32,
        TILE_THREADS,
        &args![d_out, lg_top, tiles, tw_top, tw_levels],
        &stream,
    )?;
    if !bit_rev_output {
        let total = u64::from(cols) << lg_ext;
        launch(&k.bitrev, grid_for(total), BLOCK, &args![d_out, lg_ext, total], &stream)?;
    }
    Ok(())
}

/// The DFT's setup (CUDA warms sppark here): builds the twiddle tables and the NTT pipelines.
#[no_mangle]
pub extern "C" fn sppark_init(_stream: CudaStreamHandle) -> CudaRustError {
    init()
}

/// The twiddle tables cover every size up to the two-adicity, so any `max_log_size` gets the
/// same setup as [`sppark_init`] (SYCL's rule, `lib/sycl/ntt.cpp:284`).
#[no_mangle]
pub extern "C" fn dft_init_twiddles(
    _max_log_size: u32,
    _stream: CudaStreamHandle,
) -> CudaRustError {
    init()
}

/// sppark's `batch_coset_dft` (see the module documentation). An empty domain
/// (`lg_domain_size == 0`) or no column is success with nothing written, as on CUDA
/// (`sppark.cuh:213`) and HIP.
///
/// # Safety
///
/// `d_in` holds `poly_count << lg_domain_size` device elements and `d_out`
/// `poly_count << (lg_domain_size + lg_blowup)`; `stream` is null or a live stream handle.
#[no_mangle]
pub unsafe extern "C" fn batch_coset_dft(
    d_out: *mut SP1Field,
    d_in: *mut SP1Field,
    lg_domain_size: u32,
    lg_blowup: u32,
    shift: SP1Field,
    poly_count: u32,
    is_bit_rev: bool,
    stream: CudaStreamHandle,
) -> CudaRustError {
    if lg_domain_size == 0 || poly_count == 0 {
        return SUCCESS;
    }
    let lg_ext = u64::from(lg_domain_size) + u64::from(lg_blowup);
    if lg_ext > u64::from(TWO_ADICITY) {
        return fail(format!(
            "lg_domain_size {lg_domain_size} + lg_blowup {lg_blowup} exceeds KoalaBear's \
             two-adicity {TWO_ADICITY}"
        ));
    }
    if d_out.is_null() || d_in.is_null() {
        return fail("null device pointer");
    }
    let (out, input) = (d_out as u64, d_in as u64);
    let in_bytes = (u64::from(poly_count) << lg_domain_size) * 4;
    let out_bytes = (u64::from(poly_count) << lg_ext) * 4;
    if out < input + in_bytes && input < out + out_bytes {
        return fail(format!(
            "the output {out:#x}+{out_bytes} overlaps the input {input:#x}+{in_bytes}"
        ));
    }
    const _: () = assert!(std::mem::size_of::<SP1Field>() == 4);
    // SAFETY: SP1Field is KoalaBear, a `repr(transparent)` Montgomery u32 (the FFI's layout).
    let shift_monty: u32 = unsafe { std::mem::transmute::<SP1Field, u32>(shift) };
    // SAFETY: the caller's contract.
    status::from_result(unsafe {
        coset_dft(
            Transform {
                d_out: out,
                d_in: input,
                lg_n: lg_domain_size,
                lg_blowup,
                shift_monty,
                cols: poly_count,
                bit_rev_output: is_bit_rev,
            },
            stream,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_match_kb_ntt() {
        // lg_ext <= 12: the tile pass only.
        assert_eq!(plan(8, 2), Plan { lg_top: 10, passes: vec![], fused: false });
        // 2^21 -> 2^22: 10 global stages in two passes of 5; the blowup fits the first.
        assert_eq!(plan(21, 1), Plan { lg_top: 12, passes: vec![5, 5], fused: true });
        // 2^13 -> 2^16: 4 global stages, blowup 3 <= 4.
        assert_eq!(plan(13, 3), Plan { lg_top: 12, passes: vec![4], fused: true });
        // 2^10 -> 2^14 (blowup 4 > 2 global stages): spread first.
        assert_eq!(plan(10, 4), Plan { lg_top: 12, passes: vec![2], fused: false });
        // 2^24: 12 global stages in passes 4, 4, 4.
        assert_eq!(plan(24, 0), Plan { lg_top: 12, passes: vec![4, 4, 4], fused: true });
        for lg_n in 1..=24 {
            for b in 0..=(24 - lg_n) {
                let p = plan(lg_n, b);
                assert_eq!(p.lg_top + p.passes.iter().sum::<u32>(), lg_n + b);
                assert!(p.passes.iter().all(|&k| (1..=KMAX).contains(&k)));
            }
        }
    }
}
