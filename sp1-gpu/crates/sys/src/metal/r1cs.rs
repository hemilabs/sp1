//! The GPU R1CS solver on Metal (item B1; PLAN section 6 W5, notes/B1.md): the C ABI of
//! `sys/src/r1cs.rs` (`sp1_r1cs_solver_create`, `_solve`, `_destroy`), which gnark-ffi's Groth16
//! prover calls in place of gnark's `R1CS.Solve` (`go/sp1/groth16_gpu.go`), over the MSL kernels in
//! `metal/kernels/r1cs_solver.metal`.
//!
//! Port of the host side of `lib/r1cs/r1cs_solver.cu` (CUDA) and of the per-layer mode of
//! `lib/r1cs/r1cs_solver.hip.cu`:
//! - `create` reads the circuit data `r1cs_solve_plan prep-circuit-prod` writes (`coeffs.bin`,
//!   `layers.idx`, `layers_descs.bin`, `layers_terms.bin`, `hints.idx`, `layers_hints.bin`,
//!   `hint_in_les.bin`, `desc_decl_idx.bin`, `circuit_meta.txt`), uploads it once and keeps the
//!   per-solve buffers;
//! - `solve` uploads the initial wires, solves layer by layer, emits A, B, C and copies the wires
//!   and A, B, C back.
//!
//! The grid sync of CUDA's cooperative kernel (one per phase of each of the SP1 circuit's 135,583
//! layers) becomes a multi-pass dispatch (PLAN section 1 non-goals, B1): the serial compute
//! encoder orders the dispatches (PLAN 3.5), and the schedule built at `create` is
//! - for a layer with many R1Cs or hint calls, one `r1cs_hint_layer` dispatch (if it has hint
//!   calls) and one `r1cs_r1c_layer` dispatch, as HIP's per-layer mode;
//! - for a run of consecutive small layers (at most [`RUN_MAX_DESCS`] R1Cs and [`RUN_MAX_CALLS`]
//!   hint calls each), one `r1cs_solve_run` dispatch of a single threadgroup that walks the run
//!   with threadgroup barriers between the phases. `SP1_METAL_R1CS_RUN=0` turns runs off (every
//!   layer per-layer); `SP1_METAL_R1CS_RUN_DESCS` / `SP1_METAL_R1CS_RUN_CALLS` set the limits.
//!
//! Differences from CUDA (none changes a result for a witness gnark solves; notes/B1.md):
//! - The circuit data is validated at `create` (every offset, count, wire id, coefficient id and
//!   output range in bounds), so a corrupt or foreign prep directory is an error, not an
//!   out-of-bounds GPU access. CUDA trusts the files.
//! - A solve error (an unsatisfied R1C, a zero divisor with C != 0, division by coefficient 0, an
//!   invalid hint input or shape) returns -2 and names the smallest failing R1C (by gnark's
//!   declaration index) or hint call; the kernels follow gnark's rules where CUDA differs (the
//!   kernel file's header). It is not a device fault, so the process stays usable.
//! - The circuit's coefficients are inverted once at `create` (`r1cs_coeff_inv`) instead of by
//!   Fermat per solved wire, and the coefficient table must start with gnark's constants 0, 1, 2,
//!   -1 (the kernels use 1 and -1 without a multiply).
//! - Within each layer the R1Cs that solve a wire come first; the layer passes solve only those and
//!   the A/B/C pass checks the others (gnark checks each where it solves it; the outcome is the
//!   same). The A/B/C pass runs on every solve, also when the caller wants no A/B/C.
//! - No pinned host buffers of its own: the copies go through the Metal runtime's copy functions.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::addr::Region;
use super::alloc;
use super::copy::{copy_d2h, copy_h2d};
use super::kernels::{ArgKind, KernelDesc, KernelStatus, KernelUsage};
use super::launch::{launch_pipeline, profile};
use super::pso::{self, Pipeline};
use super::status;
use super::stream::{Stream, StreamConfig};
use crate::r1cs::sp1_r1cs_solver_t;
use crate::runtime::{CudaRustError, Dim3};

/// Bytes of one BN254 Fr element.
pub const FR_BYTES: usize = 32;
/// Bytes of one R1C descriptor in `layers_descs.bin` (`R1CDesc`).
pub const DESC_BYTES: usize = 36;
/// Bytes of one hint call in `layers_hints.bin` (`HintCall`).
pub const HINT_BYTES: usize = 20;
/// Bytes of one term (cid, vid).
pub const TERM_BYTES: usize = 8;

/// Default largest number of solving R1Cs of a layer that a run (`r1cs_solve_run`) takes: one per
/// simdgroup of the run's 1,024 threads (measured best of 8..1024 on SP1's circuit, notes/B1.md).
pub const RUN_MAX_DESCS: u32 = 32;
/// Default largest number of hint calls of a layer that a run takes.
pub const RUN_MAX_CALLS: u32 = 128;
/// Fewest consecutive small layers that make a run (shorter ones go per-layer).
pub const RUN_MIN_LAYERS: u32 = 2;

/// Threads per threadgroup of the per-layer and emit kernels (8 simdgroups).
const BLOCK: u32 = 256;
/// Threads of the run kernel's one threadgroup, or the pipeline's limit when lower.
const RUN_BLOCK: u32 = 1024;
/// Most threadgroups of a grid-stride launch.
const MAX_GROUPS: u64 = 16384;
/// Bytes per chunk when streaming a file to the GPU.
const CHUNK: usize = 64 << 20;

/// The error words' slots (`r1cs_solver.metal`).
const ERR_R1C_MIN: usize = 0;
const ERR_BITS: usize = 1;
const ERR_HINT_MIN: usize = 2;

const COEFF_INV_ARGS: &[ArgKind] = &[ArgKind::Ptr, ArgKind::Ptr, ArgKind::U32];
const HINT_LAYER_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
];
const R1C_LAYER_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
];
const RUN_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
];
const EMIT_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
];

const fn desc(
    name: &'static str,
    args: &'static [ArgKind],
    max_tg: u32,
    simd32: bool,
) -> KernelDesc {
    KernelDesc {
        name,
        module: "r1cs",
        usage: KernelUsage::Live,
        status: KernelStatus::Ported,
        args,
        max_tg,
        static_tg_bytes: 0,
        simd32,
    }
}

static COEFF_INV: KernelDesc = desc("r1cs_coeff_inv", COEFF_INV_ARGS, 256, false);
static HINT_LAYER: KernelDesc = desc("r1cs_hint_layer", HINT_LAYER_ARGS, 256, false);
static R1C_LAYER: KernelDesc = desc("r1cs_r1c_layer", R1C_LAYER_ARGS, 256, true);
static SOLVE_RUN: KernelDesc = desc("r1cs_solve_run", RUN_ARGS, 1024, true);
static EMIT_ABC: KernelDesc = desc("r1cs_emit_abc", EMIT_ARGS, 256, false);

/// Every kernel of the R1CS solver, by library name.
pub fn kernel_names() -> impl Iterator<Item = &'static str> {
    [&COEFF_INV, &HINT_LAYER, &R1C_LAYER, &SOLVE_RUN, &EMIT_ABC].into_iter().map(|d| d.name)
}

struct Kernel {
    desc: &'static KernelDesc,
    pipeline: Arc<Pipeline>,
}

struct Kernels {
    coeff_inv: Kernel,
    hint_layer: Kernel,
    r1c_layer: Kernel,
    solve_run: Kernel,
    emit_abc: Kernel,
}

fn kernels() -> Result<&'static Kernels, String> {
    static KERNELS: OnceLock<Result<Kernels, String>> = OnceLock::new();
    KERNELS
        .get_or_init(|| {
            let cache = pso::global()?;
            let k = |desc: &'static KernelDesc| -> Result<Kernel, String> {
                let pipeline = cache.get(desc.name)?;
                if desc.simd32 && pipeline.thread_execution_width != 32 {
                    return Err(format!(
                        "{}: threadExecutionWidth {} (the kernel needs 32-wide simdgroups)",
                        desc.name, pipeline.thread_execution_width
                    ));
                }
                Ok(Kernel { desc, pipeline })
            };
            Ok(Kernels {
                coeff_inv: k(&COEFF_INV)?,
                hint_layer: k(&HINT_LAYER)?,
                r1c_layer: k(&R1C_LAYER)?,
                solve_run: k(&SOLVE_RUN)?,
                emit_abc: k(&EMIT_ABC)?,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// `block` threads, or the pipeline's limit rounded down to a multiple of 32 when lower.
fn block_for(k: &Kernel, block: u32) -> u32 {
    let max = k.pipeline.max_total_threads_per_threadgroup;
    if block <= max {
        block
    } else {
        (max / 32 * 32).max(32)
    }
}

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$(&$v as *const _ as *const c_void),*] };
}

fn cuda_err(context: &str, e: CudaRustError) -> String {
    // SAFETY: every CudaRustError of the Metal runtime is a status constant or from status::error.
    let m = unsafe { status::message(e) };
    format!("{context}: {}", m.unwrap_or("Metal error"))
}

/// The schedule's steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Layer `layer` alone: its hint calls (if any) then its R1Cs, one dispatch each.
    Layer(u32),
    /// Layers `[first, end)` in one `r1cs_solve_run` dispatch.
    Run { first: u32, end: u32 },
}

/// The limits of the run schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunLimits {
    /// Most R1Cs of a layer in a run (0: no runs).
    pub max_descs: u32,
    /// Most hint calls of a layer in a run.
    pub max_calls: u32,
}

impl RunLimits {
    /// The limits from `SP1_METAL_R1CS_RUN` (`0` turns runs off), `SP1_METAL_R1CS_RUN_DESCS` and
    /// `SP1_METAL_R1CS_RUN_CALLS`.
    pub fn from_env() -> Result<Self, String> {
        let num = |name: &str, default: u32| -> Result<u32, String> {
            match std::env::var(name) {
                Ok(v) => v.trim().parse().map_err(|_| format!("{name}={v:?} is not a count")),
                Err(_) => Ok(default),
            }
        };
        let on = match std::env::var("SP1_METAL_R1CS_RUN").as_deref() {
            Ok("0") | Ok("off") | Ok("false") => false,
            Ok("1") | Ok("on") | Ok("true") | Ok("") | Err(_) => true,
            Ok(v) => return Err(format!("SP1_METAL_R1CS_RUN={v:?}: expected 0 or 1")),
        };
        let max_descs = num("SP1_METAL_R1CS_RUN_DESCS", RUN_MAX_DESCS)?;
        let max_calls = num("SP1_METAL_R1CS_RUN_CALLS", RUN_MAX_CALLS)?;
        Ok(Self { max_descs: if on { max_descs } else { 0 }, max_calls })
    }
}

/// The schedule of `layers` (per layer: (first hint call, hint calls, first R1C, R1Cs)): maximal
/// runs of at least [`RUN_MIN_LAYERS`] small layers, every other layer alone.
pub fn schedule(layers: &[[u32; 4]], limits: RunLimits) -> Vec<Step> {
    let small =
        |l: &[u32; 4]| limits.max_descs > 0 && l[3] <= limits.max_descs && l[1] <= limits.max_calls;
    let mut steps = Vec::new();
    let mut i = 0usize;
    while i < layers.len() {
        if small(&layers[i]) {
            let mut j = i;
            while j < layers.len() && small(&layers[j]) {
                j += 1;
            }
            if (j - i) as u32 >= RUN_MIN_LAYERS {
                steps.push(Step::Run { first: i as u32, end: j as u32 });
            } else {
                steps.extend((i..j).map(|l| Step::Layer(l as u32)));
            }
            i = j;
        } else {
            steps.push(Step::Layer(i as u32));
            i += 1;
        }
    }
    steps
}

/// What one solve did (for the item note's numbers and the tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveStats {
    /// Kernel dispatches of the solve phase (hint, R1C and run dispatches).
    pub dispatches: u64,
    /// Upload of the initial wires and reset of the error words.
    pub upload: Duration,
    /// Encoding the solve's dispatches and waiting for them (and the error words).
    pub solve: Duration,
    /// Encoding the A/B/C pass (with the checks) and waiting for it.
    pub emit: Duration,
    /// Copying the wires and A, B, C back.
    pub download: Duration,
}

/// A device buffer owned by the solver.
struct Buf {
    region: Arc<Region>,
}

impl Buf {
    fn new(bytes: usize, what: &str) -> Result<Self, String> {
        let region = alloc::alloc_device(bytes.max(16) as u64, None)
            .map_err(|e| format!("allocating {bytes} bytes for {what}: {e:?}"))?;
        Ok(Self { region })
    }
    fn ptr(&self) -> u64 {
        self.region.gpu
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        let _ = alloc::free_device(self.region.gpu, None);
    }
}

/// A circuit-bound solver (the C handle).
pub struct Solver {
    n_wires: u64,
    n_constraints: u64,
    n_layers: u32,
    n_coeffs: u32,
    /// Per layer: (first hint call, hint calls, first R1C, R1Cs).
    layers: Vec<[u32; 4]>,
    steps: Vec<Step>,
    limits: RunLimits,
    stream: Arc<Stream>,
    k: &'static Kernels,
    coeffs: Buf,
    coeff_inv: Buf,
    terms: Buf,
    descs: Buf,
    calls: Buf,
    le_off: Buf,
    le_terms: Buf,
    decl: Buf,
    layer_hints: Buf,
    layer_descs: Buf,
    wires: Buf,
    out_a: Buf,
    out_b: Buf,
    out_c: Buf,
    err: Buf,
    /// The last solve's numbers.
    stats: Mutex<SolveStats>,
}

fn read_file(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    std::fs::read(dir.join(name)).map_err(|e| format!("reading {}: {e}", dir.join(name).display()))
}

fn meta_value(meta: &str, key: &str) -> Result<u64, String> {
    meta.lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
        .ok_or_else(|| format!("circuit_meta.txt has no {key}"))?
        .trim()
        .parse()
        .map_err(|_| format!("circuit_meta.txt: {key} is not a number"))
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().expect("4 bytes"))
}

fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().expect("8 bytes"))
}

impl Solver {
    /// Reads, checks and uploads the circuit data in `dir`.
    pub fn create(dir: &Path) -> Result<Self, String> {
        Self::create_with(dir, RunLimits::from_env()?)
    }

    /// [`Solver::create`] with the run schedule's limits given instead of read from the
    /// environment (tests).
    pub fn create_with(dir: &Path, limits: RunLimits) -> Result<Self, String> {
        let k = kernels()?;
        let meta = String::from_utf8_lossy(&read_file(dir, "circuit_meta.txt")?).into_owned();
        let n_wires = meta_value(&meta, "n_wires")?;
        let n_descs = meta_value(&meta, "n_descs")?;
        let n_terms = meta_value(&meta, "n_terms")?;
        if n_wires == 0 || n_wires > u64::from(u32::MAX) / 2 || n_descs > u64::from(u32::MAX) {
            return Err(format!(
                "circuit_meta.txt: n_wires {n_wires}, n_descs {n_descs} out of range"
            ));
        }
        if n_terms > u64::from(u32::MAX) {
            return Err(format!("circuit_meta.txt: n_terms {n_terms} does not fit 32 bits"));
        }

        let coeffs = read_file(dir, "coeffs.bin")?;
        if coeffs.is_empty()
            || coeffs.len() % FR_BYTES != 0
            || coeffs.len() / FR_BYTES > u32::MAX as usize
        {
            return Err(format!("coeffs.bin: {} bytes is not a coefficient table", coeffs.len()));
        }
        let n_coeffs = (coeffs.len() / FR_BYTES) as u32;
        // The kernels take coefficients 1 and 3 as gnark's constants 1 and -1 without reading
        // them (and skip terms on coefficient 0): check that the table says so.
        if n_coeffs < 4 {
            return Err(format!(
                "coeffs.bin: {n_coeffs} coefficients, gnark's table starts with 4"
            ));
        }
        for (id, want) in gnark_constant_coefficients().iter().enumerate() {
            if coeffs[id * FR_BYTES..(id + 1) * FR_BYTES] != want[..] {
                return Err(format!(
                    "coeffs.bin: coefficient {id} is not gnark's constant {}",
                    ["0", "1", "2", "-1"][id]
                ));
            }
        }

        // Layers (layers.idx: u32 count, then per layer u32 n_descs, u64 descs_off, u64 terms_off;
        // hints.idx: u32 count, then per layer u32 n_calls, u64 calls_off).
        let idx = read_file(dir, "layers.idx")?;
        let hidx = read_file(dir, "hints.idx")?;
        if idx.len() < 4 || hidx.len() < 4 {
            return Err("layers.idx / hints.idx: too short".into());
        }
        let n_layers = u32_at(&idx, 0);
        if idx.len() != 4 + 20 * n_layers as usize
            || hidx.len() != 4 + 12 * n_layers as usize
            || u32_at(&hidx, 0) != n_layers
            || n_layers == 0
        {
            return Err(format!("layers.idx / hints.idx do not describe {n_layers} layers"));
        }
        let calls_raw = read_file(dir, "layers_hints.bin")?;
        if calls_raw.len() % HINT_BYTES != 0 {
            return Err("layers_hints.bin: not a whole number of hint calls".into());
        }
        let n_calls = (calls_raw.len() / HINT_BYTES) as u64;
        let mut layers = Vec::with_capacity(n_layers as usize);
        let (mut next_desc, mut next_call) = (0u64, 0u64);
        for l in 0..n_layers as usize {
            let nd = u64::from(u32_at(&idx, 4 + 20 * l));
            let doff = u64_at(&idx, 8 + 20 * l);
            let nc = u64::from(u32_at(&hidx, 4 + 12 * l));
            let coff = u64_at(&hidx, 8 + 12 * l);
            // Layers are contiguous and in order (as emitProdCircuit writes them); the run kernel
            // and the A/B/C emit rely on it.
            if doff != next_desc || coff != next_call {
                return Err(format!("layer {l}: offsets ({doff}, {coff}) are not contiguous"));
            }
            next_desc += nd;
            next_call += nc;
            layers.push([coff as u32, nc as u32, doff as u32, nd as u32]);
        }
        if next_desc != n_descs || next_call != n_calls {
            return Err(format!(
                "layers hold {next_desc} R1Cs and {next_call} hint calls; the files {n_descs} and {n_calls}"
            ));
        }

        // Hint input expressions (hint_in_les.bin: per expression u32 count, then (cid, vid) pairs).
        let les = read_file(dir, "hint_in_les.bin")?;
        let mut le_off: Vec<u32> = Vec::new();
        let mut le_terms: Vec<u8> = Vec::new();
        let mut p = 0usize;
        while p < les.len() {
            if p + 4 > les.len() {
                return Err("hint_in_les.bin: truncated".into());
            }
            let cnt = u32_at(&les, p) as usize;
            p += 4;
            let bytes = cnt.checked_mul(TERM_BYTES).filter(|b| p + b <= les.len());
            let Some(bytes) = bytes else { return Err("hint_in_les.bin: truncated".into()) };
            le_off.push((le_terms.len() / TERM_BYTES) as u32);
            check_terms(&les[p..p + bytes], n_coeffs, n_wires, "hint_in_les.bin")?;
            le_terms.extend_from_slice(&les[p..p + bytes]);
            p += bytes;
        }
        let n_les = le_off.len() as u64;
        le_off.push((le_terms.len() / TERM_BYTES) as u32);
        drop(les);

        // Hint calls: kind, input expressions and output wires in range.
        for c in 0..n_calls as usize {
            let b = &calls_raw[c * HINT_BYTES..];
            let n_in = u64::from(u32_at(b, 4));
            let n_out = u64::from(u32_at(b, 8));
            let first_le = u64::from(u32_at(b, 12));
            let out_first = u64::from(u32_at(b, 16));
            if first_le + n_in > n_les || out_first + n_out > n_wires {
                return Err(format!("layers_hints.bin: hint call {c} reaches out of range"));
            }
        }

        let descs_raw = read_file(dir, "layers_descs.bin")?;
        if descs_raw.len() as u64 != n_descs * DESC_BYTES as u64 {
            return Err(format!("layers_descs.bin: {} bytes for {n_descs} R1Cs", descs_raw.len()));
        }
        for d in 0..n_descs as usize {
            let b = &descs_raw[d * DESC_BYTES..];
            for (o, c) in [(0, 4), (8, 12), (16, 20)] {
                if u64::from(u32_at(b, o)) + u64::from(u32_at(b, c)) > n_terms {
                    return Err(format!("layers_descs.bin: R1C {d} reaches past the terms"));
                }
            }
            let loc = b[32];
            if loc > 3
                || (loc != 0 && (u32_at(b, 24) >= n_coeffs || u64::from(u32_at(b, 28)) >= n_wires))
            {
                return Err(format!("layers_descs.bin: R1C {d} has an invalid unknown"));
            }
        }
        let decl_raw = read_file(dir, "desc_decl_idx.bin")?;
        if decl_raw.len() as u64 != n_descs * 4 {
            return Err(format!("desc_decl_idx.bin: {} bytes for {n_descs} R1Cs", decl_raw.len()));
        }
        if decl_raw.as_chunks::<4>().0.iter().any(|c| u64::from(u32::from_le_bytes(*c)) >= n_descs)
        {
            return Err("desc_decl_idx.bin: an index out of range".into());
        }

        // Within each layer, the R1Cs that solve a wire first and the checks (loc 0) after them:
        // the layer passes solve only the former (layers[l][3] counts them), and the A/B/C pass,
        // which computes every R1C's sums anyway, checks the latter. gnark checks each where it
        // solves it; the result (solved wires, A/B/C, and whether the witness is refused) is the
        // same, and checks no longer sit on the layer-by-layer critical path. desc_decl_idx is
        // permuted with the descriptors, so A/B/C still land at gnark's indices.
        let (mut descs_raw, mut decl_raw) = (descs_raw, decl_raw);
        reorder_solving_first(&mut layers, &mut descs_raw, &mut decl_raw);

        let stream = Stream::new(StreamConfig::default());
        let up = |what: &str, bytes: &[u8]| -> Result<Buf, String> {
            let buf = Buf::new(bytes.len(), what)?;
            upload(&stream, &buf, 0, bytes, what)?;
            Ok(buf)
        };
        let coeffs_buf = up("coeffs", &coeffs)?;
        let descs = up("descs", &descs_raw)?;
        drop(descs_raw);
        let calls = up("hint calls", &calls_raw)?;
        drop(calls_raw);
        let le_off_buf = up("hint expression offsets", bytes_of(&le_off))?;
        let le_terms_buf = up("hint expression terms", &le_terms)?;
        let decl = up("declaration indices", &decl_raw)?;
        drop(decl_raw);
        let lh: Vec<u32> = layers.iter().flat_map(|l| [l[0], l[1]]).collect();
        let ld: Vec<u32> = layers.iter().flat_map(|l| [l[2], l[3]]).collect();
        let layer_hints = up("layer hint table", bytes_of(&lh))?;
        let layer_descs = up("layer R1C table", bytes_of(&ld))?;
        let terms = stream_terms(dir, &stream, n_terms, n_coeffs, n_wires)?;

        let n_c = n_descs as usize;
        let coeff_inv = Buf::new(coeffs.len(), "inverse coefficients")?;
        let wires = Buf::new(n_wires as usize * FR_BYTES, "wires")?;
        let out_a = Buf::new(n_c * FR_BYTES, "A")?;
        let out_b = Buf::new(n_c * FR_BYTES, "B")?;
        let out_c = Buf::new(n_c * FR_BYTES, "C")?;
        let err = Buf::new(16, "error words")?;

        let steps = schedule(&layers, limits);
        let solver = Self {
            n_wires,
            n_constraints: n_descs,
            n_layers,
            n_coeffs,
            layers,
            steps,
            limits,
            stream,
            k,
            coeffs: coeffs_buf,
            coeff_inv,
            terms,
            descs,
            calls,
            le_off: le_off_buf,
            le_terms: le_terms_buf,
            decl,
            layer_hints,
            layer_descs,
            wires,
            out_a,
            out_b,
            out_c,
            err,
            stats: Mutex::new(SolveStats::default()),
        };
        solver.invert_coefficients()?;
        Ok(solver)
    }

    pub fn n_wires(&self) -> u64 {
        self.n_wires
    }
    pub fn n_constraints(&self) -> u64 {
        self.n_constraints
    }
    pub fn n_layers(&self) -> u32 {
        self.n_layers
    }
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
    pub fn limits(&self) -> RunLimits {
        self.limits
    }
    pub fn stats(&self) -> SolveStats {
        *self.stats.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn launch(
        &self,
        k: &Kernel,
        groups: u32,
        block: u32,
        args: &[*const c_void],
    ) -> Result<(), String> {
        debug_assert_eq!(args.len(), k.desc.args.len());
        // SAFETY: each pointer points at a value of its parameter's kind (the callers below), and
        // the device pointers are this solver's buffers, whose contents were checked at create.
        unsafe {
            launch_pipeline(
                k.desc,
                &k.pipeline,
                Dim3::x(groups.max(1)),
                Dim3::x(block_for(k, block)),
                args.as_ptr() as *const *mut c_void,
                0,
                &self.stream,
            )
        }
        .map_err(|e| cuda_err(k.desc.name, e))
    }

    fn sync(&self) -> Result<(), String> {
        self.stream.synchronize().map_err(|e| cuda_err("R1CS solver stream", e))
    }

    fn invert_coefficients(&self) -> Result<(), String> {
        let (c, ci, n) = (self.coeffs.ptr(), self.coeff_inv.ptr(), self.n_coeffs);
        let groups = u64::from(n).div_ceil(u64::from(BLOCK)).clamp(1, MAX_GROUPS) as u32;
        self.launch(&self.k.coeff_inv, groups, BLOCK, &args![c, ci, n])?;
        self.sync()
    }

    /// One solve: `wires_initial` (n_wires × 32 bytes, Montgomery form) in; the wires (Montgomery)
    /// and, when `abc` is given, A, B, C (canonical, n_constraints × 32 bytes each) out.
    ///
    /// # Safety
    /// `wires_initial` and `wires_out` are valid for n_wires × 32 bytes, each of `abc`'s for
    /// n_constraints × 32 bytes.
    pub unsafe fn solve(
        &self,
        wires_initial: *const u8,
        wires_out: *mut u8,
        abc: Option<[*mut u8; 3]>,
    ) -> Result<(), SolveError> {
        profile::set_stage("r1cs_solve");
        let mut stats = SolveStats::default();
        let t0 = Instant::now();
        let wire_bytes = self.n_wires as usize * FR_BYTES;
        let abc_bytes = self.n_constraints as usize * FR_BYTES;
        // SAFETY: the caller's contract; the destination is this solver's wire buffer.
        unsafe {
            copy_h2d(
                self.wires.ptr() as *mut c_void,
                wires_initial as *const c_void,
                wire_bytes,
                &self.stream,
            )
        }
        .map_err(|e| SolveError::Gpu(cuda_err("uploading the initial wires", e)))?;
        let init: [u32; 4] = [u32::MAX, 0, u32::MAX, 0];
        // SAFETY: 16 bytes from a local array into the 16-byte error buffer.
        unsafe {
            copy_h2d(
                self.err.ptr() as *mut c_void,
                init.as_ptr() as *const c_void,
                16,
                &self.stream,
            )
        }
        .map_err(|e| SolveError::Gpu(cuda_err("resetting the error words", e)))?;
        stats.upload = t0.elapsed();

        let t1 = Instant::now();
        stats.dispatches = self.encode_solve().map_err(SolveError::Gpu)?;
        let mut err = [0u32; 4];
        // SAFETY: 16 bytes from the error buffer into a local array (waits for the solve).
        unsafe {
            copy_d2h(
                err.as_mut_ptr() as *mut c_void,
                self.err.ptr() as *const c_void,
                16,
                &self.stream,
            )
        }
        .map_err(|e| SolveError::Gpu(cuda_err("reading the error words", e)))?;
        stats.solve = t1.elapsed();
        if err[ERR_BITS] != 0 {
            *self.stats.lock().unwrap_or_else(|e| e.into_inner()) = stats;
            return Err(self.describe(err));
        }
        // A, B, C (when asked for) and the checks (always).
        let t_emit = Instant::now();
        self.encode_emit(abc.is_some()).map_err(SolveError::Gpu)?;
        // SAFETY: as above (waits for the emit pass).
        unsafe {
            copy_d2h(
                err.as_mut_ptr() as *mut c_void,
                self.err.ptr() as *const c_void,
                16,
                &self.stream,
            )
        }
        .map_err(|e| SolveError::Gpu(cuda_err("reading the error words", e)))?;
        stats.emit = t_emit.elapsed();
        if err[ERR_BITS] != 0 {
            *self.stats.lock().unwrap_or_else(|e| e.into_inner()) = stats;
            return Err(self.describe(err));
        }

        let t2 = Instant::now();
        // SAFETY: the caller's contract for the destinations; the sources are this solver's buffers.
        unsafe {
            copy_d2h(
                wires_out as *mut c_void,
                self.wires.ptr() as *const c_void,
                wire_bytes,
                &self.stream,
            )
            .map_err(|e| SolveError::Gpu(cuda_err("reading the wires", e)))?;
            if let Some(abc) = abc {
                for (dst, src) in abc.iter().zip([&self.out_a, &self.out_b, &self.out_c]) {
                    if !dst.is_null() {
                        copy_d2h(
                            *dst as *mut c_void,
                            src.ptr() as *const c_void,
                            abc_bytes,
                            &self.stream,
                        )
                        .map_err(|e| SolveError::Gpu(cuda_err("reading A, B, C", e)))?;
                    }
                }
            }
        }
        stats.download = t2.elapsed();
        *self.stats.lock().unwrap_or_else(|e| e.into_inner()) = stats;
        Ok(())
    }

    /// Encodes the layer schedule; returns the number of dispatches.
    fn encode_solve(&self) -> Result<u64, String> {
        let k = self.k;
        let (calls, le_off, le_terms) = (self.calls.ptr(), self.le_off.ptr(), self.le_terms.ptr());
        let (descs, terms, coeffs, coeff_inv) =
            (self.descs.ptr(), self.terms.ptr(), self.coeffs.ptr(), self.coeff_inv.ptr());
        let (wires, err) = (self.wires.ptr(), self.err.ptr());
        let (lh, ld) = (self.layer_hints.ptr(), self.layer_descs.ptr());
        let sg_per_group = u64::from(block_for(&k.r1c_layer, BLOCK) / 32);
        let mut dispatches = 0u64;
        for step in &self.steps {
            match *step {
                Step::Layer(l) => {
                    let [hfirst, hcount, dfirst, dcount] = self.layers[l as usize];
                    if hcount > 0 {
                        let groups = u64::from(hcount)
                            .div_ceil(u64::from(BLOCK))
                            .clamp(1, MAX_GROUPS) as u32;
                        self.launch(
                            &k.hint_layer,
                            groups,
                            BLOCK,
                            &args![calls, le_off, le_terms, coeffs, wires, err, hfirst, hcount],
                        )?;
                        dispatches += 1;
                    }
                    if dcount > 0 {
                        let groups =
                            u64::from(dcount).div_ceil(sg_per_group).clamp(1, MAX_GROUPS) as u32;
                        self.launch(
                            &k.r1c_layer,
                            groups,
                            BLOCK,
                            &args![descs, terms, coeffs, coeff_inv, wires, err, dfirst, dcount],
                        )?;
                        dispatches += 1;
                    }
                }
                Step::Run { first, end } => {
                    self.launch(
                        &k.solve_run,
                        1,
                        RUN_BLOCK,
                        &args![
                            lh, ld, calls, le_off, le_terms, descs, terms, coeffs, coeff_inv,
                            wires, err, first, end
                        ],
                    )?;
                    dispatches += 1;
                }
            }
        }
        Ok(dispatches)
    }

    /// The A/B/C pass over every R1C: checks A*B = C of the checks (loc 0), and writes A, B, C
    /// when `write`.
    fn encode_emit(&self, write: bool) -> Result<(), String> {
        let k = self.k;
        let (descs, terms, coeffs, wires, decl) = (
            self.descs.ptr(),
            self.terms.ptr(),
            self.coeffs.ptr(),
            self.wires.ptr(),
            self.decl.ptr(),
        );
        let (a, b, c, err) = (self.out_a.ptr(), self.out_b.ptr(), self.out_c.ptr(), self.err.ptr());
        let n = self.n_constraints as u32;
        let write = u32::from(write);
        let groups = u64::from(n).div_ceil(u64::from(BLOCK)).clamp(1, MAX_GROUPS) as u32;
        self.launch(
            &k.emit_abc,
            groups,
            BLOCK,
            &args![descs, terms, coeffs, wires, decl, a, b, c, err, n, write],
        )
    }

    fn describe(&self, err: [u32; 4]) -> SolveError {
        let r1c = (err[ERR_R1C_MIN] != u32::MAX).then(|| {
            let mut decl = 0u32;
            // SAFETY: 4 bytes of the declaration table at a layered index below n_constraints.
            let ok = unsafe {
                copy_d2h(
                    &mut decl as *mut u32 as *mut c_void,
                    (self.decl.ptr() + 4 * u64::from(err[ERR_R1C_MIN])) as *const c_void,
                    4,
                    &self.stream,
                )
            };
            (err[ERR_R1C_MIN], ok.is_ok().then_some(decl))
        });
        let hint = (err[ERR_HINT_MIN] != u32::MAX).then_some(err[ERR_HINT_MIN]);
        SolveError::Unsatisfied { bits: err[ERR_BITS], r1c, hint }
    }
}

/// Why a solve failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SolveError {
    /// The witness does not solve the circuit (gnark's Solve fails too): the reasons (`bits`: 1
    /// unsatisfied R1C, 2 division by coefficient 0, 4 invalid hint input, 8 invalid hint shape),
    /// the smallest failing R1C as (layered index, declaration index), and the smallest failing
    /// hint call.
    Unsatisfied { bits: u32, r1c: Option<(u32, Option<u32>)>, hint: Option<u32> },
    /// A Metal runtime error.
    Gpu(String),
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SolveError::Unsatisfied { bits, r1c, hint } => {
                write!(f, "the witness does not solve the circuit (reasons {bits:#x}")?;
                if let Some((layered, decl)) = r1c {
                    write!(f, "; first failing constraint: layered {layered}")?;
                    if let Some(d) = decl {
                        write!(f, ", gnark constraint #{d}")?;
                    }
                }
                if let Some(h) = hint {
                    write!(f, "; first failing hint call {h}")?;
                }
                write!(f, ")")
            }
            SolveError::Gpu(m) => write!(f, "{m}"),
        }
    }
}

/// BN254 Fr modulus, 8 little-endian 32-bit limbs.
const FR_P: [u32; 8] = [
    0xf0000001, 0x43e1f593, 0x79b97091, 0x2833e848, 0x8181585d, 0xb85045b6, 0xe131a029, 0x30644e72,
];
/// R = 2^256 mod P: one in Montgomery form.
const FR_ONE: [u32; 8] = [
    0x4ffffffb, 0xac96341c, 0x9f60cd29, 0x36fc7695, 0x7879462e, 0x666ea36f, 0x9a07df2f, 0x0e0a77c1,
];

/// gnark's constant coefficients 0, 1, 2, -1 (ids 0..3: constraint.CoeffIdZero, CoeffIdOne,
/// CoeffIdTwo, CoeffIdMinusOne) in Montgomery form, as coeffs.bin holds them.
fn gnark_constant_coefficients() -> [[u8; 32]; 4] {
    let add = |a: [u32; 8], b: [u32; 8]| {
        let (mut r, mut c) = ([0u32; 8], 0u64);
        for i in 0..8 {
            let t = u64::from(a[i]) + u64::from(b[i]) + c;
            r[i] = t as u32;
            c = t >> 32;
        }
        r
    };
    let sub = |a: [u32; 8], b: [u32; 8]| {
        let (mut r, mut br) = ([0u32; 8], 0i64);
        for i in 0..8 {
            let t = i64::from(a[i]) - i64::from(b[i]) - br;
            r[i] = t as u32;
            br = i64::from(t < 0);
        }
        r
    };
    let ge =
        |a: [u32; 8], b: [u32; 8]| (0..8).rev().find(|&i| a[i] != b[i]).is_none_or(|i| a[i] > b[i]);
    let two = add(FR_ONE, FR_ONE);
    let two = if ge(two, FR_P) { sub(two, FR_P) } else { two };
    let minus_one = sub(FR_P, FR_ONE);
    let bytes = |v: [u32; 8]| {
        let mut b = [0u8; 32];
        v.iter()
            .enumerate()
            .for_each(|(i, l)| b[4 * i..4 * i + 4].copy_from_slice(&l.to_le_bytes()));
        b
    };
    [[0u8; 32], bytes(FR_ONE), bytes(two), bytes(minus_one)]
}

/// Puts the solving R1Cs (loc != 0) of each layer before its checks (stable), permuting the
/// declaration indices the same way, and sets each layer's R1C count to its solving R1Cs.
fn reorder_solving_first(layers: &mut [[u32; 4]], descs: &mut [u8], decl: &mut [u8]) {
    let mut d_tmp = Vec::new();
    let mut i_tmp = Vec::new();
    for l in layers.iter_mut() {
        let (first, count) = (l[2] as usize, l[3] as usize);
        let ds = &mut descs[first * DESC_BYTES..(first + count) * DESC_BYTES];
        let ix = &mut decl[first * 4..(first + count) * 4];
        let solving = |k: usize, ds: &[u8]| ds[k * DESC_BYTES + 32] != 0;
        let n_solving = (0..count).filter(|&k| solving(k, ds)).count();
        if n_solving != count && n_solving != 0 {
            d_tmp.clear();
            i_tmp.clear();
            for pass in [true, false] {
                for k in (0..count).filter(|&k| solving(k, ds) == pass) {
                    d_tmp.extend_from_slice(&ds[k * DESC_BYTES..(k + 1) * DESC_BYTES]);
                    i_tmp.extend_from_slice(&ix[k * 4..(k + 1) * 4]);
                }
            }
            ds.copy_from_slice(&d_tmp);
            ix.copy_from_slice(&i_tmp);
        }
        l[3] = n_solving as u32;
    }
}

fn bytes_of(v: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and any byte is a valid u8.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Every term's coefficient id below `n_coeffs` and wire id below `n_wires`.
fn check_terms(b: &[u8], n_coeffs: u32, n_wires: u64, what: &str) -> Result<(), String> {
    for (i, t) in b.as_chunks::<TERM_BYTES>().0.iter().enumerate() {
        let cid = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
        let vid = u32::from_le_bytes([t[4], t[5], t[6], t[7]]);
        if cid >= n_coeffs || u64::from(vid) >= n_wires {
            return Err(format!(
                "{what}: term {i} names coefficient {cid} / wire {vid}, out of range"
            ));
        }
    }
    Ok(())
}

/// Copies `bytes` to `buf` at `offset` (stream-ordered).
fn upload(stream: &Stream, buf: &Buf, offset: u64, bytes: &[u8], what: &str) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    // SAFETY: the source is a live slice; the destination range is inside `buf` (callers size it).
    unsafe {
        copy_h2d(
            (buf.ptr() + offset) as *mut c_void,
            bytes.as_ptr() as *const c_void,
            bytes.len(),
            stream,
        )
    }
    .map_err(|e| cuda_err(&format!("uploading {what}"), e))
}

/// `layers_terms.bin` (2 GB for SP1's circuit) streamed to the GPU in chunks, each checked.
fn stream_terms(
    dir: &Path,
    stream: &Stream,
    n_terms: u64,
    n_coeffs: u32,
    n_wires: u64,
) -> Result<Buf, String> {
    let path: PathBuf = dir.join("layers_terms.bin");
    let mut f = File::open(&path).map_err(|e| format!("opening {}: {e}", path.display()))?;
    let len = f.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
    if len != n_terms * TERM_BYTES as u64 {
        return Err(format!("layers_terms.bin: {len} bytes for {n_terms} terms"));
    }
    // At least one term: the kernels read term 0 for an expression without terms (unused).
    let buf = Buf::new((len as usize).max(TERM_BYTES), "terms")?;
    if len == 0 {
        upload(stream, &buf, 0, &[0u8; TERM_BYTES], "terms")?;
    }
    let mut chunk = vec![0u8; CHUNK];
    let mut off = 0u64;
    while off < len {
        let n = CHUNK.min((len - off) as usize);
        f.read_exact(&mut chunk[..n]).map_err(|e| format!("reading {}: {e}", path.display()))?;
        check_terms(&chunk[..n], n_coeffs, n_wires, "layers_terms.bin")?;
        upload(stream, &buf, off, &chunk[..n], "terms")?;
        // The staging copy of a pageable chunk is taken at encode time, so the chunk can be reused.
        off += n as u64;
    }
    stream.synchronize().map_err(|e| cuda_err("uploading terms", e))?;
    Ok(buf)
}

impl Drop for Solver {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

// ---- C ABI (sys/src/r1cs.rs) ----------------------------------------------------------------

/// `sp1_r1cs_solver_create`: a solver for the circuit data in `prep_circuit_dir`, or null (the
/// reason on stderr, prefixed `[r1cs-solver]` as CUDA's).
///
/// # Safety
/// `prep_circuit_dir` is a NUL-terminated path; the out pointers are null or writable.
#[no_mangle]
pub unsafe extern "C" fn sp1_r1cs_solver_create(
    prep_circuit_dir: *const c_char,
    n_wires_out: *mut u64,
    n_constraints_out: *mut u64,
) -> *mut sp1_r1cs_solver_t {
    if prep_circuit_dir.is_null() {
        eprintln!("[r1cs-solver] null prep_circuit_dir");
        return std::ptr::null_mut();
    }
    // SAFETY: the caller's contract.
    let dir = unsafe { CStr::from_ptr(prep_circuit_dir) }.to_string_lossy().into_owned();
    let t0 = Instant::now();
    match Solver::create(Path::new(&dir)) {
        Ok(s) => {
            let runs = s.steps.iter().filter(|s| matches!(s, Step::Run { .. })).count();
            eprintln!(
                "[r1cs-solver] ready (Metal): {} wires, {} constraints, {} layers; {} steps ({} runs, \
                 run limits {:?}) in {:.2?}",
                s.n_wires,
                s.n_constraints,
                s.n_layers,
                s.steps.len(),
                runs,
                s.limits,
                t0.elapsed()
            );
            // SAFETY: the caller's contract.
            unsafe {
                if !n_wires_out.is_null() {
                    *n_wires_out = s.n_wires;
                }
                if !n_constraints_out.is_null() {
                    *n_constraints_out = s.n_constraints;
                }
            }
            Box::into_raw(Box::new(s)) as *mut sp1_r1cs_solver_t
        }
        Err(e) => {
            eprintln!("[r1cs-solver] {dir}: {e}");
            std::ptr::null_mut()
        }
    }
}

/// `sp1_r1cs_solver_destroy`: frees the solver's buffers (null: nothing).
///
/// # Safety
/// `h` is null or a handle from [`sp1_r1cs_solver_create`] not destroyed yet.
#[no_mangle]
pub unsafe extern "C" fn sp1_r1cs_solver_destroy(h: *mut sp1_r1cs_solver_t) {
    if h.is_null() {
        return;
    }
    // SAFETY: the caller's contract: a live handle made by Box::into_raw above.
    let s = unsafe { Box::from_raw(h as *mut Solver) };
    let stream = s.stream.clone();
    // The buffers go back to the allocator after the stream's work (Solver's Drop waits), then the
    // stream goes.
    drop(s);
    if let Err(e) = stream.destroy() {
        eprintln!("[r1cs-solver] {}", cuda_err("destroying the solver's stream", e));
    }
}

/// `sp1_r1cs_solver_solve`: 0, -1 for an invalid handle or a GPU error, -2 when the witness does
/// not solve the circuit (CUDA's codes). A/B/C are written when `solution_a_out` is not null (as
/// on CUDA, its null skips all three).
///
/// # Safety
/// `h` is a live handle; `wires_initial`/`wires_out` hold n_wires × 32 bytes, each non-null
/// `solution_*_out` n_constraints × 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn sp1_r1cs_solver_solve(
    h: *mut sp1_r1cs_solver_t,
    wires_initial: *const c_void,
    wires_out: *mut c_void,
    solution_a_out: *mut c_void,
    solution_b_out: *mut c_void,
    solution_c_out: *mut c_void,
) -> c_int {
    if h.is_null() || wires_initial.is_null() || wires_out.is_null() {
        return -1;
    }
    // SAFETY: the caller's contract.
    let s = unsafe { &*(h as *const Solver) };
    let abc = (!solution_a_out.is_null()).then_some([
        solution_a_out as *mut u8,
        solution_b_out as *mut u8,
        solution_c_out as *mut u8,
    ]);
    // SAFETY: the caller's contract.
    match unsafe { s.solve(wires_initial as *const u8, wires_out as *mut u8, abc) } {
        Ok(()) => 0,
        Err(e @ SolveError::Unsatisfied { .. }) => {
            eprintln!("[r1cs-solver] {e}");
            -2
        }
        Err(e) => {
            eprintln!("[r1cs-solver] {e}");
            -1
        }
    }
}
