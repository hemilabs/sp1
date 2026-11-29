//! BN254 G1/G2 multi-scalar multiplication on Metal (item B2, `docs/metal-port/notes/B2.md`),
//! for the Metal Groth16 prover (W5): `metal/kernels/groth16_msm*.metal` (the sort in
//! `groth16_msm.metal`, the point kernels from `metal/include/bn254/msm_points.h` instantiated
//! in `groth16_msm_g1.metal` and `groth16_msm_g2_*.metal`).
//!
//! Port of the host side of risc0's tuned Metal MSM (risc0 5ac79f1c9,
//! `groth16-sys/src/metal/msm.rs`, items G6/G9/G12/G15), on this backend's runtime (allocator,
//! stream, `launch_pipeline`) instead of risc0's own queue and encoder. Pippenger with
//! signed (Booth) windows of c + 1 bits, c = 16 from 2^16 terms on (15 windows of 17 bits for
//! scalars below 2^254, 2^16 + 1 buckets):
//!
//! | step | kernels | risc0 |
//! |---|---|---|
//! | count digits per (window, bucket); Montgomery -> canonical copy | `bn254_msm_clear`, `bn254_msm_hist_count` | `msm_clear`, `msm_hist_count` (+ SP1's `mont`) |
//! | per-window prefix sums, pieces of at most `piece` entries | `bn254_msm_window_scan` | `msm_window_scan` |
//! | counting-sort scatter of the scalar indices | `bn254_msm_scatter` | `msm_scatter` (G15 per-window dispatches when dense) |
//! | pieces in length order | `bn254_msm_len_*` | `msm_len_*` (G12) |
//! | piece sums (affine adds into Xyzz) | `bn254_msm_buckets(_perm)_{g1,g2}` | `msm_buckets(_perm)_{g1w,g2w}` |
//! | running-sum reduction per segment of pieces | `bn254_msm_segment_reduce_{g1,g2}` | `msm_segment_reduce_{g1w,g2w}` |
//! | per-window tree sum | `bn254_msm_window_reduce_{g1,g2}` | `msm_window_reduce_{g1w,g2w}` |
//! | `sum_w 2^(c w) S_w`, to affine | host, [`bn254_host::combine_windows`] | host, `combine_windows` (ark) |
//!
//! The windows are processed in groups whose pieces fit [`MsmOptions::piece_bytes`] (default
//! 512 MiB: every window of SP1's largest MSMs in one group, risc0 G12's `lent_groups` effect
//! without a lent buffer).
//!
//! Formats (the HIP/SYCL hooks' and gnark's, `lib/groth16/groth16.cu`): points are gnark
//! `G1Affine` {X, Y} (64 bytes) or `G2Affine` {X.A0, X.A1, Y.A0, Y.A1} (128 bytes), Montgomery
//! form, (0, 0) = infinity; scalars are gnark `fr.Element` (Montgomery form, 32 bytes) for the
//! hooks, or canonical 256-bit integers with `mont = false`. The result is the affine sum.
//!
//! [`groth16_msm_g1`] / [`groth16_msm_g2`] have the signature of the gnark prover's MSM hooks
//! (`sp1_groth16_msm_g1` / `_g2` of `sys/src/groth16.rs`, HIP/SYCL); B5 registers them through
//! `groth16_entry_points`. They are not exported as C symbols here (the hooks are function
//! pointers; the C names' declarations are cfg'd to HIP/SYCL), so nothing calls them on the
//! server path until B5.

use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use super::addr;
use super::alloc::{self, StreamKey};
use super::bn254_host::{self, combine_windows, Fp, Fp2};
use super::kernels::{ArgKind, KernelDesc, KernelStatus, KernelUsage};
use super::launch::{launch_pipeline, profile};
use super::pso::{self, Pipeline};
use super::stream::{self, Stream};
use crate::runtime::{CudaRustError, CudaStreamHandle, Dim3};

/// `MsmParams` of `metal/include/bn254/msm_common.h` (same field order, 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MsmParams {
    pub n: u32,
    pub wbits: u32,
    pub nwins: u32,
    pub nbuckets: u32,
    pub piece: u32,
    pub max_pieces: u32,
    pub seg: u32,
    pub max_segs: u32,
    pub first: u32,
    pub npoints: u32,
    pub w0: u32,
    pub wcount: u32,
    pub booth: u32,
    pub lenperm: u32,
    pub tr: u32,
    pub mont: u32,
}
const _: () = assert!(std::mem::size_of::<MsmParams>() == 64);

/// `MSM_LEN_BINS` of msm_common.h.
const LEN_BINS: u64 = 1024;
/// Threadgroup memory limit (PLAN 4.5).
const MAX_TG_BYTES: u64 = 32768;
/// Threads per threadgroup of the grid kernels (their `[[max_total_threads_per_threadgroup]]`).
const BLOCK: u32 = 256;
/// The window reduction's threadgroup width, at most.
const WINDOW_REDUCE_TG: u32 = 64;
/// Bytes of the smallest scratch allocation (every bound buffer holds at least one element).
const MIN_BYTES: u64 = 256;

/// `MsmArgs` of msm_common.h: the parameters, then 14 buffers.
const ARGS: &[ArgKind] = &[
    ArgKind::Bytes { size: 64, align: 4, ptrs: false },
    ArgKind::Ptr, // scalars
    ArgKind::Ptr, // canon
    ArgKind::Ptr, // hist
    ArgKind::Ptr, // offset
    ArgKind::Ptr, // piece_off
    ArgKind::Ptr, // totals
    ArgKind::Ptr, // sorted
    ArgKind::Ptr, // lhist
    ArgKind::Ptr, // perm
    ArgKind::Ptr, // points
    ArgKind::Ptr, // pieces
    ArgKind::Ptr, // piece_bucket
    ArgKind::Ptr, // partial
    ArgKind::Ptr, // wsum
];

const fn desc(name: &'static str, max_tg: u32) -> KernelDesc {
    KernelDesc {
        name,
        module: "msm",
        usage: KernelUsage::Live,
        status: KernelStatus::Ported,
        args: ARGS,
        max_tg,
        static_tg_bytes: 0,
        simd32: false,
    }
}

static CLEAR: KernelDesc = desc("bn254_msm_clear", 256);
static HIST_COUNT: KernelDesc = desc("bn254_msm_hist_count", 256);
static WINDOW_SCAN: KernelDesc = desc("bn254_msm_window_scan", 1024);
static SCATTER: KernelDesc = desc("bn254_msm_scatter", 256);
static LEN_CLEAR: KernelDesc = desc("bn254_msm_len_clear", 256);
static LEN_COUNT: KernelDesc = desc("bn254_msm_len_count", 256);
static LEN_SCAN: KernelDesc = desc("bn254_msm_len_scan", 256);
static LEN_SCATTER: KernelDesc = desc("bn254_msm_len_scatter", 256);
static G1: [KernelDesc; 4] = [
    desc("bn254_msm_buckets_g1", 256),
    desc("bn254_msm_buckets_perm_g1", 256),
    desc("bn254_msm_segment_reduce_g1", 256),
    desc("bn254_msm_window_reduce_g1", WINDOW_REDUCE_TG),
];
static G2: [KernelDesc; 4] = [
    desc("bn254_msm_buckets_g2", 256),
    desc("bn254_msm_buckets_perm_g2", 256),
    desc("bn254_msm_segment_reduce_g2", 256),
    desc("bn254_msm_window_reduce_g2", WINDOW_REDUCE_TG),
];

/// Every MSM kernel, by library name.
pub fn kernel_names() -> impl Iterator<Item = &'static str> {
    [&CLEAR, &HIST_COUNT, &WINDOW_SCAN, &SCATTER, &LEN_CLEAR, &LEN_COUNT, &LEN_SCAN, &LEN_SCATTER]
        .into_iter()
        .chain(G1.iter())
        .chain(G2.iter())
        .map(|d| d.name)
}

/// A BN254 group of the MSM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    /// G1 over Fp.
    G1,
    /// G2 over Fp2.
    G2,
}

impl Curve {
    /// u32 words of one coordinate.
    pub const fn coord_words(self) -> usize {
        match self {
            Curve::G1 => 8,
            Curve::G2 => 16,
        }
    }
    /// Bytes of one affine point.
    pub const fn affine_bytes(self) -> u64 {
        8 * self.coord_words() as u64
    }
    /// Bytes of one Xyzz point.
    pub const fn xyzz_bytes(self) -> u64 {
        16 * self.coord_words() as u64
    }
    fn kernels(self) -> &'static [KernelDesc; 4] {
        match self {
            Curve::G1 => &G1,
            Curve::G2 => &G2,
        }
    }
}

/// Switches and sizes of one MSM. The default is the tuned configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsmOptions {
    /// The scalars are Montgomery-form Fr (gnark's `fr.Element`); false: canonical integers.
    pub mont: bool,
    /// Window width c (1..=16); `None`: 16 from 2^16 terms on, else max(4, floor(log2 n))
    /// (risc0 `MsmConfig::for_size`).
    pub wbits: Option<u32>,
    /// Signed (Booth) digits (risc0 G9).
    pub booth: bool,
    /// Length order of the pieces (risc0 G12).
    pub lenperm: bool,
    /// Dense scalars (risc0 G15): transposed canonical copy, one scatter dispatch per window.
    pub dense: bool,
    /// Pieces per segment-reduce thread; `None`: 64 (16 below 2^16 terms).
    pub seg: Option<u32>,
    /// Cap on the pieces buffer: the windows run in groups that fit it.
    pub piece_bytes: u64,
    /// The scalars are below 2^scalar_bits (Booth window count); `None`: 254 for Montgomery Fr
    /// (canonical values below r), else 256.
    pub scalar_bits: Option<u32>,
}

impl Default for MsmOptions {
    fn default() -> Self {
        Self {
            mont: true,
            wbits: None,
            booth: true,
            lenperm: true,
            dense: false,
            seg: None,
            piece_bytes: 512 << 20,
            scalar_bits: None,
        }
    }
}

impl MsmOptions {
    /// The defaults with `SP1_METAL_MSM_PIECE_BYTES` (bytes) applied when set.
    pub fn from_env() -> Self {
        let mut o = Self::default();
        if let Some(v) =
            std::env::var("SP1_METAL_MSM_PIECE_BYTES").ok().and_then(|v| v.parse::<u64>().ok())
        {
            o.piece_bytes = v.max(1);
        }
        o
    }
}

/// The sort layout and the scratch sizes of an MSM of `n` terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The kernels' parameters (w0 / wcount set per dispatch).
    pub params: MsmParams,
    /// Windows per window group.
    pub per_group: u32,
}

/// Points per piece: about twice the mean bucket occupancy, at least 16 (risc0 `piece_nb`).
fn piece_nb(n: u32, nb: u32) -> u32 {
    ((2 * n as u64).div_ceil(nb as u64) as u32).max(16)
}

/// Bound on the pieces of one window (risc0 `max_pieces_nb`): full pieces plus one partial piece
/// per non-empty bucket.
fn max_pieces_nb(n: u32, nb: u32) -> u32 {
    let full = (n as u64).min(8 * nb as u64).div_ceil(16) as u32;
    full + n.min(nb - 1)
}

impl Plan {
    /// The plan of an MSM of `n` terms (n < 2^31) over `curve`.
    pub fn new(n: u32, curve: Curve, o: &MsmOptions) -> Result<Self, String> {
        if n >= 1 << 31 {
            return Err(format!("{n} terms: at most 2^31 - 1"));
        }
        let lg = 31 - n.max(1).leading_zeros();
        let wbits = o.wbits.unwrap_or(if lg >= 16 { 16 } else { lg.max(4) });
        if !(1..=16).contains(&wbits) {
            return Err(format!("window width {wbits} out of 1..=16"));
        }
        let seg = o.seg.unwrap_or(if lg >= 16 { 64 } else { 16 }).max(1);
        let scalar_bits = o.scalar_bits.unwrap_or(if o.mont { 254 } else { 256 });
        if !(1..=256).contains(&scalar_bits) {
            return Err(format!("scalar bits {scalar_bits} out of 1..=256"));
        }
        // risc0 MsmConfig::layout: Booth c = wbits + 1, ceil((bits + 1) / c) windows, 2^wbits + 1
        // buckets; unsigned c = wbits, ceil(256 / c) windows, 2^c buckets.
        let (c, nwins, nbuckets) = if o.booth {
            (wbits + 1, (scalar_bits + 1).div_ceil(wbits + 1), (1 << wbits) + 1)
        } else {
            (wbits, 256u32.div_ceil(wbits), 1 << wbits)
        };
        let max_pieces = max_pieces_nb(n, nbuckets);
        let max_segs = max_pieces.div_ceil(seg);
        let group = max_pieces as u64 * curve.xyzz_bytes();
        let per_group = (o.piece_bytes / group.max(1)).clamp(1, nwins as u64) as u32;
        let tr = o.dense;
        Ok(Self {
            params: MsmParams {
                n,
                wbits: c,
                nwins,
                nbuckets,
                piece: piece_nb(n, nbuckets),
                max_pieces,
                seg,
                max_segs,
                first: 0,
                npoints: n,
                w0: 0,
                wcount: 0,
                booth: o.booth as u32,
                lenperm: o.lenperm as u32,
                tr: tr as u32,
                mont: o.mont as u32,
            },
            per_group,
        })
    }

    /// Bytes of each scratch buffer, in [`Scratch`] order: canon, hist, offset, piece_off,
    /// totals, sorted, lhist, perm, pieces, piece_bucket, partial, wsum.
    pub fn sizes(&self, curve: Curve) -> [u64; 12] {
        let p = &self.params;
        let table = p.nwins as u64 * p.nbuckets as u64 * 4;
        let canon = if p.mont != 0 || p.tr != 0 { p.n as u64 * 32 } else { 0 };
        let xyzz = curve.xyzz_bytes();
        [
            canon,
            table,
            table,
            table,
            p.nwins as u64 * 8,
            p.nwins as u64 * p.n as u64 * 4,
            p.nwins as u64 * LEN_BINS * 4,
            p.nwins as u64 * p.max_pieces as u64 * 4,
            self.per_group as u64 * p.max_pieces as u64 * xyzz,
            self.per_group as u64 * p.max_pieces as u64 * 4,
            p.nwins as u64 * p.max_segs as u64 * xyzz,
            p.nwins as u64 * xyzz,
        ]
        .map(|b| b.max(MIN_BYTES))
    }

    /// Total scratch bytes.
    pub fn scratch_bytes(&self, curve: Curve) -> u64 {
        self.sizes(curve).iter().sum()
    }
}

fn fail(m: impl AsRef<str>) -> CudaRustError {
    super::status::error(format!("sp1-gpu (Metal) BN254 MSM: {}", m.as_ref()))
}

/// The MSM's stream: one per process, created on first use (the MSMs run one at a time).
fn msm_stream() -> Result<(Arc<Stream>, StreamKey), CudaRustError> {
    static HANDLE: OnceLock<usize> = OnceLock::new();
    let h = *HANDLE.get_or_init(|| {
        let mut handle = CudaStreamHandle(std::ptr::null_mut());
        // SAFETY: a writable handle slot; on failure the slot stays null (the default stream).
        unsafe { stream::cuda_stream_create(&mut handle) };
        handle.0 as usize
    });
    // SAFETY: the handle came from cuda_stream_create (or is null) and is never destroyed.
    let s = unsafe { stream::stream_from_handle(CudaStreamHandle(h as *mut c_void)) };
    Ok((s, h))
}

/// One device allocation of the MSM, freed in the stream's order when dropped.
struct DevBuf {
    region: Arc<addr::Region>,
    key: StreamKey,
}

impl DevBuf {
    fn new(bytes: u64, key: StreamKey, what: &str) -> Result<Self, CudaRustError> {
        let region = alloc::alloc_device(bytes.max(MIN_BYTES), Some(key))
            .map_err(|e| fail(format!("allocating the {what} ({bytes} bytes): {e}")))?;
        Ok(Self { region, key })
    }
    fn gpu(&self) -> u64 {
        self.region.gpu
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        let _ = alloc::free_device(self.region.gpu, Some(self.key));
    }
}

/// The scratch buffers of one MSM.
struct Scratch {
    canon: DevBuf,
    hist: DevBuf,
    offset: DevBuf,
    piece_off: DevBuf,
    totals: DevBuf,
    sorted: DevBuf,
    lhist: DevBuf,
    perm: DevBuf,
    pieces: DevBuf,
    piece_bucket: DevBuf,
    partial: DevBuf,
    wsum: DevBuf,
}

impl Scratch {
    fn new(plan: &Plan, curve: Curve, key: StreamKey) -> Result<Self, CudaRustError> {
        let [canon, hist, offset, piece_off, totals, sorted, lhist, perm, pieces, piece_bucket, partial, wsum] =
            plan.sizes(curve);
        Ok(Self {
            canon: DevBuf::new(canon, key, "canonical scalars")?,
            hist: DevBuf::new(hist, key, "histogram")?,
            offset: DevBuf::new(offset, key, "bucket offsets")?,
            piece_off: DevBuf::new(piece_off, key, "piece offsets")?,
            totals: DevBuf::new(totals, key, "window totals")?,
            sorted: DevBuf::new(sorted, key, "sorted indices")?,
            lhist: DevBuf::new(lhist, key, "length histogram")?,
            perm: DevBuf::new(perm, key, "piece order")?,
            pieces: DevBuf::new(pieces, key, "piece sums")?,
            piece_bucket: DevBuf::new(piece_bucket, key, "piece buckets")?,
            partial: DevBuf::new(partial, key, "segment partials")?,
            wsum: DevBuf::new(wsum, key, "window sums")?,
        })
    }
}

/// The pipelines of the MSM, created once (an error is kept).
struct Kernels {
    common: Vec<Arc<Pipeline>>,
    g1: Vec<Arc<Pipeline>>,
    g2: Vec<Arc<Pipeline>>,
}

fn kernels() -> Result<&'static Kernels, CudaRustError> {
    static K: OnceLock<Result<Kernels, String>> = OnceLock::new();
    K.get_or_init(|| {
        // `SP1_METAL_MSM_LIB=<metallib>`: the MSM pipelines from another build of the kernels
        // (the G-DET stress runs the -O0/-Oz/compiler-inlining variants of
        // tools/metal/build_variant.sh through it; notes/B2.md). Read once per process.
        let cache: &'static pso::PsoCache = match std::env::var_os("SP1_METAL_MSM_LIB") {
            Some(path) => {
                let bytes = std::fs::read(&path)
                    .map_err(|e| format!("SP1_METAL_MSM_LIB {}: {e}", path.to_string_lossy()))?;
                let device = super::info::device().ok_or_else(|| "no Metal device".to_owned())?;
                let bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
                Box::leak(Box::new(pso::PsoCache::new(device, bytes, None)?))
            }
            None => pso::global()?,
        };
        // With SP1_METAL_MSM_VERBOSE, the time of each pipeline (cold: compiled from the
        // library; warm: the OS shader cache or this process's PSO cache).
        let get = |name: &str| {
            let t = Instant::now();
            let p = cache.get(name);
            if verbose() {
                eprintln!("[metal-msm] pipeline {name}: {:.1} ms", ms(t));
            }
            p
        };
        let common = [
            &CLEAR,
            &HIST_COUNT,
            &WINDOW_SCAN,
            &SCATTER,
            &LEN_CLEAR,
            &LEN_COUNT,
            &LEN_SCAN,
            &LEN_SCATTER,
        ]
        .iter()
        .map(|d| get(d.name))
        .collect::<Result<_, _>>()?;
        let g1 = G1.iter().map(|d| get(d.name)).collect::<Result<_, _>>()?;
        let g2 = G2.iter().map(|d| get(d.name)).collect::<Result<_, _>>()?;
        Ok(Kernels { common, g1, g2 })
    })
    .as_ref()
    .map_err(|e| fail(format!("pipelines: {e}")))
}

/// Builds the MSM's pipelines and stream ahead of the first MSM (W6 G16): the Groth16 helper does
/// this on another thread while gnark reads the circuit and solves, so that the first MSM does not
/// wait for them (from the OS shader cache when warm, compiled otherwise). An MSM that starts
/// meanwhile waits for the same pipelines (`OnceLock`).
pub fn prepare_pipelines() -> Result<(), String> {
    kernels().and_then(|_| msm_stream()).map(|_| ()).map_err(|e| {
        // SAFETY: the MSM's errors come from `status::error` (`fail`) or are its sentinels.
        unsafe { super::status::message(e) }.unwrap_or("a Metal error").to_owned()
    })
}

/// `block` threads, or the pipeline's limit rounded down to a multiple of 32 when lower.
fn block_for(p: &Pipeline, block: u32) -> u32 {
    let max = p.max_total_threads_per_threadgroup;
    if block <= max {
        block
    } else {
        (max / 32 * 32).max(1)
    }
}

/// The buffers of one MSM, as bound to `MsmArgs`.
#[derive(Clone, Copy)]
struct Bufs {
    scalars: u64,
    canon: u64,
    hist: u64,
    offset: u64,
    piece_off: u64,
    totals: u64,
    sorted: u64,
    lhist: u64,
    perm: u64,
    points: u64,
    pieces: u64,
    piece_bucket: u64,
    partial: u64,
    wsum: u64,
}

struct Launcher<'a> {
    stream: &'a Arc<Stream>,
    bufs: Bufs,
}

impl Launcher<'_> {
    /// One launch of `pipeline` (kernel `desc`): `grid` threadgroups of `block` threads.
    fn launch(
        &self,
        desc: &KernelDesc,
        pipeline: &Pipeline,
        p: &MsmParams,
        grid: Dim3,
        block: u32,
        shmem: usize,
    ) -> Result<(), CudaRustError> {
        if grid.x == 0 || grid.y == 0 {
            return Ok(());
        }
        let b = &self.bufs;
        let args: [*const c_void; 15] = [
            p as *const MsmParams as *const c_void,
            &b.scalars as *const u64 as *const c_void,
            &b.canon as *const u64 as *const c_void,
            &b.hist as *const u64 as *const c_void,
            &b.offset as *const u64 as *const c_void,
            &b.piece_off as *const u64 as *const c_void,
            &b.totals as *const u64 as *const c_void,
            &b.sorted as *const u64 as *const c_void,
            &b.lhist as *const u64 as *const c_void,
            &b.perm as *const u64 as *const c_void,
            &b.points as *const u64 as *const c_void,
            &b.pieces as *const u64 as *const c_void,
            &b.piece_bucket as *const u64 as *const c_void,
            &b.partial as *const u64 as *const c_void,
            &b.wsum as *const u64 as *const c_void,
        ];
        // SAFETY: each pointer points at a value of its parameter's kind (MsmParams, then u64
        // device addresses of live allocations of this MSM or the caller's resolved inputs).
        unsafe {
            launch_pipeline(
                desc,
                pipeline,
                grid,
                Dim3 { x: block, y: 1, z: 1 },
                args.as_ptr() as *const *mut c_void,
                shmem,
                self.stream,
            )
        }
    }

    /// A 1-D grid of `threads` threads.
    fn launch_1d(
        &self,
        desc: &KernelDesc,
        pl: &Pipeline,
        p: &MsmParams,
        threads: u64,
    ) -> Result<(), CudaRustError> {
        let block = block_for(pl, BLOCK);
        let grid = threads.div_ceil(block as u64);
        let grid = u32::try_from(grid).map_err(|_| fail(format!("{threads} threads")))?;
        self.launch(desc, pl, p, Dim3 { x: grid, y: 1, z: 1 }, block, 0)
    }

    /// A 2-D grid of (x, y) threads (threadgroups of `block` x 1).
    fn launch_2d(
        &self,
        desc: &KernelDesc,
        pl: &Pipeline,
        p: &MsmParams,
        x: u64,
        y: u32,
    ) -> Result<(), CudaRustError> {
        let block = block_for(pl, BLOCK);
        let gx =
            u32::try_from(x.div_ceil(block as u64)).map_err(|_| fail(format!("{x} threads")))?;
        self.launch(desc, pl, p, Dim3 { x: gx, y, z: 1 }, block, 0)
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// GPU-side timings of one MSM (host wall clock at the stream synchronizations), with
/// `SP1_METAL_MSM_VERBOSE=1` only.
fn verbose() -> bool {
    verbosity() >= 1
}

/// `SP1_METAL_MSM_VERBOSE`: 1 prints a line per MSM; 2 also synchronizes after the bucket and
/// segment stages to time them (profiling only: each costs a host round trip).
fn verbosity() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("SP1_METAL_MSM_VERBOSE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// `sum_i scalars[i] * points[i]` over `curve` on the GPU, for device (or registered host)
/// addresses: `points` holds `n` affine points, `scalars` `n` scalars of 8 u32 words. Returns
/// the window sums (one Xyzz per window, `4 * coord_words` u32 words each) and the window width:
/// [`bn254_host::combine_windows`] turns them into the sum. Waits for the GPU.
pub fn msm_windows(
    curve: Curve,
    points: u64,
    scalars: u64,
    n: u32,
    o: &MsmOptions,
) -> Result<(Vec<u32>, u32), CudaRustError> {
    let plan = Plan::new(n, curve, o).map_err(fail)?;
    let p0 = plan.params;
    let xw = 4 * curve.coord_words();
    if n == 0 {
        return Ok((vec![0; p0.nwins as usize * xw], p0.wbits));
    }
    let k = kernels()?;
    let ck = curve.kernels();
    let cp = match curve {
        Curve::G1 => &k.g1,
        Curve::G2 => &k.g2,
    };
    let (stream, key) = msm_stream()?;
    profile::set_stage("groth16_msm");
    let t0 = Instant::now();
    let sc = Scratch::new(&plan, curve, key)?;
    let l = Launcher {
        stream: &stream,
        bufs: Bufs {
            scalars,
            canon: sc.canon.gpu(),
            hist: sc.hist.gpu(),
            offset: sc.offset.gpu(),
            piece_off: sc.piece_off.gpu(),
            totals: sc.totals.gpu(),
            sorted: sc.sorted.gpu(),
            lhist: sc.lhist.gpu(),
            perm: sc.perm.gpu(),
            points,
            pieces: sc.pieces.gpu(),
            piece_bucket: sc.piece_bucket.gpu(),
            partial: sc.partial.gpu(),
            wsum: sc.wsum.gpu(),
        },
    };
    let c = &k.common;
    let table = p0.nwins as u64 * p0.nbuckets as u64;

    // The sort.
    l.launch_1d(&CLEAR, &c[0], &p0, table)?;
    l.launch_1d(&HIST_COUNT, &c[1], &p0, n as u64)?;
    let ts = block_for(&c[2], BLOCK);
    let shmem = 2 * ts as usize * 4;
    l.launch(&WINDOW_SCAN, &c[2], &p0, Dim3 { x: p0.nwins, y: 1, z: 1 }, ts, shmem)?;
    if o.dense {
        // risc0 G15: one window per dispatch.
        for w0 in 0..p0.nwins {
            let q = MsmParams { w0, wcount: 1, ..p0 };
            l.launch_1d(&SCATTER, &c[3], &q, n as u64)?;
        }
    } else {
        l.launch_1d(&SCATTER, &c[3], &p0, n as u64)?;
    }
    if o.lenperm {
        l.launch_1d(&LEN_CLEAR, &c[4], &p0, p0.nwins as u64 * LEN_BINS)?;
        l.launch_2d(&LEN_COUNT, &c[5], &p0, p0.nbuckets as u64, p0.nwins)?;
        l.launch_1d(&LEN_SCAN, &c[6], &p0, p0.nwins as u64)?;
        l.launch_2d(&LEN_SCATTER, &c[7], &p0, p0.nbuckets as u64, p0.nwins)?;
    }
    let t_sort = if verbose() {
        stream.synchronize()?;
        Some(t0.elapsed())
    } else {
        None
    };

    // The bucket pieces and segment partials, by window group.
    let (bk, bk_pl) = if o.lenperm { (&ck[1], &cp[1]) } else { (&ck[0], &cp[0]) };
    let mut w0 = 0;
    while w0 < p0.nwins {
        let q = MsmParams { w0, wcount: plan.per_group.min(p0.nwins - w0), ..p0 };
        let t = Instant::now();
        l.launch_2d(bk, bk_pl, &q, q.max_pieces as u64, q.wcount)?;
        if verbosity() >= 2 {
            stream.synchronize()?;
            eprintln!("[metal-msm]   windows {w0}+{}: buckets {:.1} ms", q.wcount, ms(t));
        }
        let t = Instant::now();
        l.launch_2d(&ck[2], &cp[2], &q, q.max_segs as u64, q.wcount)?;
        if verbosity() >= 2 {
            stream.synchronize()?;
            eprintln!("[metal-msm]   windows {w0}+{}: segment reduce {:.1} ms", q.wcount, ms(t));
        }
        w0 += q.wcount;
    }
    // The window sums: a power-of-two threadgroup width within the PSO limit and 32 KiB.
    let wr = &cp[3];
    let cap = (WINDOW_REDUCE_TG as u64)
        .min(wr.max_total_threads_per_threadgroup as u64)
        .min(MAX_TG_BYTES / curve.xyzz_bytes());
    let tw = 1u32 << (63 - cap.max(1).leading_zeros());
    let q = MsmParams { w0: 0, wcount: p0.nwins, ..p0 };
    l.launch(
        &ck[3],
        wr,
        &q,
        Dim3 { x: p0.nwins, y: 1, z: 1 },
        tw,
        (tw as u64 * curve.xyzz_bytes()) as usize,
    )?;
    stream.synchronize()?;
    let words = p0.nwins as usize * xw;
    // SAFETY: the stream is idle; the window-sum buffer is shared memory of at least `words` u32.
    let wsum =
        unsafe { std::slice::from_raw_parts(sc.wsum.region.cpu as *const u32, words) }.to_vec();
    if verbose() {
        eprintln!(
            "[metal-msm] {curve:?} n={n} c={} windows={} groups of {} dense={} sort {:.1} ms, \
             total {:.1} ms, scratch {:.0} MiB",
            p0.wbits,
            p0.nwins,
            plan.per_group,
            o.dense,
            t_sort.map_or(0.0, |t| t.as_secs_f64() * 1e3),
            t0.elapsed().as_secs_f64() * 1e3,
            plan.scratch_bytes(curve) as f64 / (1 << 20) as f64,
        );
    }
    drop(sc);
    Ok((wsum, p0.wbits))
}

/// The affine sum (gnark's G1Affine / G2Affine as u32 words; (0, 0) = infinity) of
/// [`msm_windows`].
pub fn msm_device(
    curve: Curve,
    points: u64,
    scalars: u64,
    n: u32,
    o: &MsmOptions,
) -> Result<Vec<u32>, CudaRustError> {
    let (w, c) = msm_windows(curve, points, scalars, n, o)?;
    Ok(match curve {
        Curve::G1 => combine_windows::<Fp>(&w, c).affine_words(),
        Curve::G2 => combine_windows::<Fp2>(&w, c).affine_words(),
    })
}

/// A host input of the hooks as a device address: the caller's memory when this backend
/// already maps it (allocator memory, a registration), else registered for the call (no copy,
/// `SP1_METAL_MSM_NOCOPY=0` turns it off), else copied into a device buffer.
struct HostInput {
    gpu: u64,
    registered: Option<usize>,
    _copy: Option<DevBuf>,
}

impl HostInput {
    /// # Safety
    /// `ptr` is valid for reads of `bytes` until the input is dropped, after the GPU work.
    unsafe fn new(
        ptr: *const u8,
        bytes: u64,
        key: StreamKey,
        nocopy: bool,
        what: &str,
    ) -> Result<Self, CudaRustError> {
        let addr = ptr as usize;
        if let Some(r) = addr::resolve_host(addr).filter(|r| bytes <= r.region.len - r.offset) {
            return Ok(Self { gpu: r.region.gpu + r.offset, registered: None, _copy: None });
        }
        // SAFETY: the caller's contract (the memory outlives the registration).
        match nocopy.then(|| unsafe { alloc::register_host(addr, bytes) }) {
            Some(Ok(true)) => {
                if let Some(r) = addr::resolve_host(addr) {
                    return Ok(Self {
                        gpu: r.region.gpu + r.offset,
                        registered: Some(addr),
                        _copy: None,
                    });
                }
                let _ = alloc::unregister_host(addr);
            }
            // Metal refused the pages: the registration succeeded without a buffer, and is
            // dropped here, before the copy below (W6 G16; it was kept, so that later calls with
            // these pages could not register them).
            Some(Ok(false)) => {
                let _ = alloc::unregister_host(addr);
            }
            Some(Err(_)) | None => {}
        }
        let buf = DevBuf::new(bytes, key, what)?;
        // SAFETY: the buffer is shared memory of at least `bytes` bytes that no GPU work uses
        // yet; the source is valid for `bytes` (the caller's contract).
        unsafe { std::ptr::copy_nonoverlapping(ptr, buf.region.cpu as *mut u8, bytes as usize) };
        Ok(Self { gpu: buf.gpu(), registered: None, _copy: Some(buf) })
    }
}

impl Drop for HostInput {
    fn drop(&mut self) {
        if let Some(a) = self.registered {
            let _ = alloc::unregister_host(a);
        }
    }
}

/// Whether Montgomery-form scalars look dense (risc0 G15's case, MSM H: uniformly random
/// values): at least a quarter of 256 sampled canonical values are 2^128 or more. SP1's real
/// witness (MSMs A, B1, B2, K: about 25 % zeros, 20 % ones, the rest mostly full field elements)
/// is dense by this rule, and the transposed per-window scatter measured 7 % faster on its G1
/// MSMs and 1-2 % on G2 (notes/B2.md); scalars of mostly bits and small integers are not.
/// `SP1_METAL_MSM_DENSE=0|1` overrides.
///
/// # Safety
/// `scalars` holds `n` scalars.
unsafe fn looks_dense(scalars: *const u32, n: usize) -> bool {
    match std::env::var("SP1_METAL_MSM_DENSE").as_deref() {
        Ok("1") => return true,
        Ok("0") => return false,
        _ => {}
    }
    if n == 0 {
        return false;
    }
    let samples = n.min(256);
    let mut big = 0;
    for k in 0..samples {
        let i = k * n / samples;
        // SAFETY: i < n (the caller's contract).
        let w = unsafe { std::slice::from_raw_parts(scalars.add(i * 8), 8) };
        let v = bn254_host::fr_from_mont_words(w);
        big += (v[2] | v[3] != 0) as usize;
    }
    4 * big >= samples
}

/// The MSMs of the hooks run one at a time.
fn hook_lock() -> &'static Mutex<()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
}

/// How [`msm_host`] reaches host inputs that this backend does not map already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostInputs {
    /// Register the caller's pages for the call (no copy); a copy where Metal refuses them.
    NoCopy,
    /// Copy into device buffers.
    Copy,
}

impl HostInputs {
    /// [`HostInputs::NoCopy`] unless `SP1_METAL_MSM_NOCOPY=0`.
    pub fn from_env() -> Self {
        if std::env::var("SP1_METAL_MSM_NOCOPY").as_deref() == Ok("0") {
            Self::Copy
        } else {
            Self::NoCopy
        }
    }
}

/// `sum_i scalars[i] * points[i]` for host memory in gnark's layouts: `points` holds `n` affine
/// points of `curve`, `scalars` `n` scalars of 8 u32 words (Montgomery Fr with `o.mont`). Returns
/// the affine result as u32 words ((0, 0) = infinity). The MSMs run one at a time.
///
/// # Safety
/// `points` and `scalars` are valid for reads of those sizes for the call.
pub unsafe fn msm_host(
    curve: Curve,
    points: *const u8,
    scalars: *const u8,
    n: usize,
    o: &MsmOptions,
    inputs: HostInputs,
) -> Result<Vec<u32>, CudaRustError> {
    let _guard = hook_lock().lock().unwrap_or_else(|e| e.into_inner());
    let n32 = u32::try_from(n).map_err(|_| fail(format!("{n} terms")))?;
    if n == 0 {
        return Ok(vec![0u32; 2 * curve.coord_words()]);
    }
    if points.is_null() || scalars.is_null() {
        return Err(fail("null pointer"));
    }
    let (_, key) = msm_stream()?;
    let nocopy = inputs == HostInputs::NoCopy;
    // SAFETY: the caller's contract; both inputs are dropped after msm_device synchronized.
    let pts =
        unsafe { HostInput::new(points, n as u64 * curve.affine_bytes(), key, nocopy, "points")? };
    let scs = unsafe { HostInput::new(scalars, n as u64 * 32, key, nocopy, "scalars")? };
    let r = msm_device(curve, pts.gpu, scs.gpu, n32, o);
    if r.is_err() {
        // A failed MSM can leave work on the stream that reads the inputs: it drains before the
        // inputs are unregistered (W6 G16; on success msm_windows has synchronized).
        if let Ok((stream, _)) = msm_stream() {
            let _ = stream.synchronize();
        }
    }
    drop(scs);
    drop(pts);
    r
}

/// Safe [`msm_host`] over slices (`points`: `n * 2 * coord_words` words, `scalars`: `n * 8`).
pub fn msm_slices(
    curve: Curve,
    points: &[u32],
    scalars: &[u32],
    o: &MsmOptions,
    inputs: HostInputs,
) -> Result<Vec<u32>, CudaRustError> {
    let n = scalars.len() / 8;
    if scalars.len() != 8 * n || points.len() != n * 2 * curve.coord_words() {
        return Err(fail(format!(
            "{} point words and {} scalar words do not make whole terms",
            points.len(),
            scalars.len()
        )));
    }
    // SAFETY: the slices hold the sizes checked above.
    unsafe { msm_host(curve, points.as_ptr().cast(), scalars.as_ptr().cast(), n, o, inputs) }
}

/// The hooks' common body.
///
/// # Safety
/// `points` holds `n` affine points of `curve`, `scalars` `n` Montgomery Fr, `out` one affine
/// point.
unsafe fn hook(curve: Curve, out: *mut u8, points: *const u8, scalars: *const u8, n: usize) -> i32 {
    let run = || -> Result<(), CudaRustError> {
        if out.is_null() {
            return Err(fail("null output pointer"));
        }
        let o = MsmOptions {
            // SAFETY: the caller's contract (`scalars` holds n scalars when n > 0).
            dense: n > 0 && !scalars.is_null() && unsafe { looks_dense(scalars.cast(), n) },
            ..MsmOptions::from_env()
        };
        // SAFETY: the caller's contract.
        let r = unsafe { msm_host(curve, points, scalars, n, &o, HostInputs::from_env())? };
        // SAFETY: `out` holds one affine point (the caller's contract).
        unsafe { std::ptr::copy_nonoverlapping(r.as_ptr() as *const u8, out, r.len() * 4) };
        Ok(())
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            // SAFETY: every error of this module comes from `status::error` or the runtime's.
            let m = unsafe { super::status::message(e) }.unwrap_or("Metal error");
            eprintln!("[groth16-metal] MSM {curve:?} ({n}) failed: {m}");
            1
        }
    }
}

/// gnark's G1 MSM hook (`sp1_groth16_msm_g1`'s signature, `sys/src/groth16.rs`): `out` (a
/// G1Affine) = sum_i scalars[i] * points[i]; points are n gnark G1Affine, scalars n fr.Element
/// (Montgomery). 0 on success.
///
/// # Safety
/// The pointers hold what the signature says, for `n` terms.
pub unsafe extern "C" fn groth16_msm_g1(
    out: *mut u8,
    points: *const u8,
    scalars: *const u8,
    n: usize,
) -> i32 {
    // SAFETY: forwarded (the caller's contract).
    unsafe { hook(Curve::G1, out, points, scalars, n) }
}

/// gnark's G2 MSM hook (`sp1_groth16_msm_g2`'s signature): the same over G2 (gnark G2Affine:
/// X.A0, X.A1, Y.A0, Y.A1).
///
/// # Safety
/// As [`groth16_msm_g1`].
pub unsafe extern "C" fn groth16_msm_g2(
    out: *mut u8,
    points: *const u8,
    scalars: *const u8,
    n: usize,
) -> i32 {
    // SAFETY: forwarded (the caller's contract).
    unsafe { hook(Curve::G2, out, points, scalars, n) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_match_risc0_bounds() {
        // SP1's largest MSMs (2^24 G1.Z, 15,270,549 G2.B): c = 16, Booth 17-bit windows.
        for (n, curve) in [(1u32 << 24, Curve::G1), (15_270_549, Curve::G2)] {
            let p = Plan::new(n, curve, &MsmOptions::default()).unwrap();
            assert_eq!((p.params.wbits, p.params.nwins, p.params.nbuckets), (17, 15, 65537));
            assert_eq!(p.per_group, 15, "every window in one group at the default piece budget");
            // pieces per window <= ceil(n / piece) + min(n, nb - 1)
            let q = &p.params;
            assert!(n.div_ceil(q.piece) + n.min(q.nbuckets - 1) <= q.max_pieces);
        }
        let p = Plan::new(1000, Curve::G1, &MsmOptions::default()).unwrap();
        assert_eq!(p.params.wbits, 10); // c = max(4, 9) + 1
        let u = Plan::new(
            1 << 20,
            Curve::G1,
            &MsmOptions { booth: false, mont: false, ..Default::default() },
        )
        .unwrap();
        assert_eq!((u.params.wbits, u.params.nwins, u.params.nbuckets), (16, 16, 65536));
    }

    #[test]
    fn max_pieces_is_monotone() {
        for nb in [17u32, 257, 65537] {
            let mut prev = 0;
            for n in (1..300_000u32).step_by(997) {
                let m = max_pieces_nb(n, nb);
                assert!(m >= prev);
                assert!(n.div_ceil(piece_nb(n, nb)) + n.min(nb - 1) <= m);
                prev = m;
            }
        }
    }
}
