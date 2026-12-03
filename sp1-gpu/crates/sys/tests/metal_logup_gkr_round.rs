//! I2b: the LogUp-GKR sumcheck rounds on host rounds (`metal/kernels/logup_gkr_round.metal`,
//! ported from `sys/lib/logup_gkr/{round,lookahead}.cu`), checked as a whole sumcheck.
//!
//! `HostRounds` drives the kernels as `logup_gkr/src/sumcheck.rs` does on host rounds
//! (`logup_gkr_device_rounds() == 0`): the same kernels, launch shapes (`fill_grid`), argument
//! structs and per-round host work (`finalize_univariate`, `two_round_univariates`, the eq and
//! padding adjustments), the same reduction of the per-block partial sums (`reduce_partials_to_host`:
//! a `blockSum` launch when the grid has more than one block, then one copy into pageable memory),
//! and the same eq-polynomial folds (`mle_fix_last_variable_koala_bear_ext_ext_constant_padding`),
//! all through the C ABI on a stream of its own. The jagged metadata of each fold is computed on the
//! host, as `fold_jagged_metadata_dev_tracked` does with the host mirror the prover's first layer
//! carries (its `jagged_fold_metadata_kernel` launch is I4b's and is not made here; it reads
//! nothing back in that mode).
//!
//! The oracle does not depend on the CUDA index model: `DenseSumcheck` runs the same sumcheck on
//! the padded dense multilinear polynomials (numerators padded with 0, denominators with 1, as
//! `logup_gkr/src/utils.rs` get_polys_from_layer) on the CPU, with the same challenges. Every round
//! message (all four coefficients) and the four final component evaluations must be equal, and the
//! last claim must equal eq(point, r) * (lambda * (n0 d1 + n1 d0) + d0 d1) at the final point r.
//! The challenges are derived from the messages (a stand-in for Fiat-Shamir), so a wrong message
//! also changes every later round.
//!
//! With `SP1_METAL_PROFILE` counters (always kept; the per-stage table with SP1_METAL_PROFILE=1)
//! every round's readbacks, host waits and launches are recorded (E-W1b-4) and checked against the
//! host-round formula; `readbacks_per_round` prints the table for the item note.
//!
//! I2c adds the device rounds (`GkrRoundFinalize`, `round.cu:247-364`): `HostRounds` in
//! `Rounds::Device` mode runs a layer's remaining rounds as `materialized_rounds_on_device` does
//! (the same buffer layout, round constants, device challenges for the eq folds and the folds, one
//! readback at the end, then the host replays the messages through its own challenger and checks
//! the device's challenges). With `Transcript::Duplex` every challenge comes from Plonky3's
//! KoalaBear `DuplexChallenger` (the prover's), started from a state with pending inputs and ready
//! outputs; the device-round sumcheck must equal the host-round one and the dense oracle message
//! for message, challenge for challenge.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::time::Instant;

use slop_challenger::{CanObserve, CanSample, DuplexChallenger, FieldChallenger};

use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use sp1_gpu_sys::kernels;
use sp1_gpu_sys::metal::launch::profile;
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::runtime::{
    cuda_free_async, cuda_launch_kernel, cuda_malloc_async, cuda_mem_copy_device_to_device_async,
    cuda_mem_copy_device_to_host_async, cuda_mem_copy_host_to_device_async, cuda_mem_set_async,
    cuda_stream_create, cuda_stream_destroy, cuda_stream_synchronize, CudaRustError,
    CudaStreamHandle, Dim3, KernelPtr,
};
use sp1_primitives::{poseidon2_init, SP1ExtensionField, SP1Field, SP1Perm};

type F = SP1Field;
type EF = SP1ExtensionField;

const P: u32 = 0x7f00_0001;

// ---- runtime helpers ---------------------------------------------------------------------------

fn message_of(e: CudaRustError) -> Option<String> {
    // SAFETY: every error the Metal runtime returns is one of `status`'s values.
    unsafe { status::message(e) }.map(str::to_owned)
}

#[track_caller]
fn ok(e: CudaRustError) {
    assert!(e == status::SUCCESS, "expected success, got {:?}", message_of(e));
}

/// A stream of its own, as the prover's TaskScope has.
struct Stream(CudaStreamHandle);

impl Stream {
    fn new() -> Self {
        let mut h = std::mem::MaybeUninit::<CudaStreamHandle>::uninit();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_stream_create(h.as_mut_ptr()) });
        // SAFETY: initialised by the call above.
        Self(unsafe { h.assume_init() })
    }

    fn sync(&self) {
        // SAFETY: a live stream.
        ok(unsafe { cuda_stream_synchronize(self.0) });
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: a live stream, not used after this.
        ok(unsafe { cuda_stream_destroy(self.0) });
    }
}

/// Stream-ordered device memory (`cuda_malloc_async` / `cuda_free_async`, the prover path; E-W1b-5).
struct Dev {
    ptr: *mut c_void,
    bytes: usize,
    stream: CudaStreamHandle,
}

impl Dev {
    fn alloc(bytes: usize, s: &Stream) -> Self {
        let bytes = bytes.max(16);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot and a live stream.
        ok(unsafe { cuda_malloc_async(&mut ptr, bytes, s.0) });
        Self { ptr, bytes, stream: s.0 }
    }

    /// Like the prover's uploads: from pageable memory, in stream order (staged, no wait).
    fn upload<T: Copy>(values: &[T], s: &Stream) -> Self {
        let d = Self::alloc(std::mem::size_of_val(values), s);
        if !values.is_empty() {
            // SAFETY: `values` is readable for its size; the destination holds at least that.
            ok(unsafe {
                cuda_mem_copy_host_to_device_async(
                    d.ptr,
                    values.as_ptr().cast(),
                    std::mem::size_of_val(values),
                    s.0,
                )
            });
        }
        d
    }

    /// Fills the buffer with copies of `value` (a sentinel), in stream order.
    fn filled<T: Copy>(n: usize, value: T, s: &Stream) -> Self {
        Self::upload(&vec![value; n], s)
    }

    /// A readback into pageable memory (`DeviceBuffer::to_host` / `copy_into_host_vec`).
    fn download<T: Copy>(&self, n: usize, fill: T) -> Vec<T> {
        let mut out = vec![fill; n];
        let bytes = std::mem::size_of_val(out.as_slice());
        assert!(bytes <= self.bytes);
        if n > 0 {
            // SAFETY: both ranges hold `bytes` bytes; the copy waits for the stream.
            ok(unsafe {
                cuda_mem_copy_device_to_host_async(
                    out.as_mut_ptr().cast(),
                    self.ptr,
                    bytes,
                    self.stream,
                )
            });
        }
        out
    }

    fn addr(&self) -> u64 {
        self.ptr as u64
    }

    /// The address of element `i` of a buffer of `T`.
    fn at<T>(&self, i: usize) -> u64 {
        self.addr() + (i * std::mem::size_of::<T>()) as u64
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        // SAFETY: from cuda_malloc_async on this stream; later work on the stream is ordered.
        ok(unsafe { cuda_free_async(self.ptr, self.stream) });
    }
}

/// The address of a local, as one entry of CUDA's `void**` argument array.
fn arg<T>(x: &T) -> *mut c_void {
    x as *const T as *mut c_void
}

type K = unsafe extern "C" fn() -> KernelPtr;

#[track_caller]
fn launch(
    kernel: K,
    grid: (usize, usize),
    block: usize,
    args: &[*mut c_void],
    shmem: usize,
    s: &Stream,
) {
    let mut args = args.to_vec();
    // SAFETY: `args` points to locals of the caller that outlive the call (the packer copies the
    // values); every pointer argument is device memory from cuda_malloc_async.
    ok(unsafe {
        cuda_launch_kernel(
            kernel(),
            Dim3::new(grid.0 as u32, grid.1 as u32, 1),
            Dim3::new(block as u32, 1, 1),
            args.as_mut_ptr(),
            shmem,
            s.0,
        )
    });
}

// ---- field helpers -----------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn felt(&mut self) -> F {
        F::from_canonical_u32((self.next() % P as u64) as u32)
    }

    fn ext(&mut self) -> EF {
        EF::from_base_slice(&[self.felt(), self.felt(), self.felt(), self.felt()])
    }
}

/// The edge values in every coefficient position, then random values.
fn edge_or_random_ext(rng: &mut Rng, i: usize) -> EF {
    const EDGES: [u32; 7] = [0, 1, 2, P - 1, P - 2, (P - 1) / 2, P.div_ceil(2)];
    if i < EDGES.len() * 4 {
        let mut c = [F::zero(); 4];
        c[i % 4] = F::from_canonical_u32(EDGES[i / 4]);
        EF::from_base_slice(&c)
    } else {
        rng.ext()
    }
}

/// `z * a + (1 - z) * (1 - a)`, the eq factor of one coordinate.
fn eq1(z: EF, a: EF) -> EF {
    z * a + (EF::one() - z) * (EF::one() - a)
}

/// The coefficients (low to high) of the polynomial of degree < 4 through the 4 points
/// (`interpolate_univariate_polynomial`).
fn interpolate(xs: [EF; 4], ys: [EF; 4]) -> [EF; 4] {
    let mut out = [EF::zero(); 4];
    for i in 0..4 {
        // The Lagrange basis polynomial of node i, times ys[i].
        let mut basis = vec![EF::one()];
        let mut denom = EF::one();
        for (j, &xj) in xs.iter().enumerate() {
            if j == i {
                continue;
            }
            let mut next = vec![EF::zero(); basis.len() + 1];
            for (k, &c) in basis.iter().enumerate() {
                next[k + 1] += c;
                next[k] -= c * xj;
            }
            basis = next;
            denom *= xs[i] - xj;
        }
        let scale = ys[i] * denom.inverse();
        for k in 0..4 {
            out[k] += basis[k] * scale;
        }
    }
    out
}

fn eval(c: &[EF; 4], x: EF) -> EF {
    ((c[3] * x + c[2]) * x + c[1]) * x + c[0]
}

/// The next challenge, from the message (a stand-in for the challenger's observe and sample):
/// any change in a message changes every later challenge.
fn challenge(seed: &mut u64, message: &[EF; 4]) -> EF {
    for c in message {
        for f in AbstractExtensionField::<F>::as_base_slice(c) {
            *seed = (*seed ^ u64::from(f.as_canonical_u32())).wrapping_mul(0x100_0000_01b3);
        }
    }
    let mut rng = Rng(*seed);
    rng.ext()
}

/// The prover's challenger: Plonky3's KoalaBear duplex challenger (width 16, rate 8).
type Duplex = DuplexChallenger<F, SP1Perm, 16, 8>;

/// Where the challenges come from: the stand-in above (I2b's tests), or the prover's duplex
/// challenger (`process_univariate_polynomial`: observe the 16 base coefficients, sample an
/// extension element), which the device rounds continue on the device.
#[derive(Clone)]
enum Transcript {
    Stand(u64),
    Duplex(Box<Duplex>),
}

impl Transcript {
    /// A duplex challenger after a prefix of `seed % 23` observations and `seed % 5` samples, so
    /// that the device rounds start with pending inputs or ready outputs.
    fn duplex(seed: u64) -> Self {
        let mut c = Duplex::new(poseidon2_init());
        let mut rng = Rng(seed ^ 0xD0_D0);
        for _ in 0..seed % 23 {
            c.observe(rng.felt());
        }
        for _ in 0..seed % 5 {
            let _: F = c.sample();
        }
        Transcript::Duplex(Box::new(c))
    }

    fn next(&mut self, message: &[EF; 4]) -> EF {
        match self {
            Transcript::Stand(seed) => challenge(seed, message),
            Transcript::Duplex(c) => {
                let coefficients: Vec<F> = message
                    .iter()
                    .flat_map(|x| AbstractExtensionField::<F>::as_base_slice(x).to_vec())
                    .collect();
                c.observe_slice(&coefficients);
                c.sample_ext_element()
            }
        }
    }
}

/// How a layer's remaining rounds are finalized: on the host (`fix_and_sum_materialized_round`)
/// or on the device (`materialized_rounds_on_device`, when at least `DEVICE_ROUNDS_MIN` remain).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rounds {
    Host,
    Device,
    /// Device rounds whose interactions-layer rounds and last fix run in one threadgroup
    /// (`logup_gkr_interactions_rounds`, O5), as `materialized_rounds_on_device` does by default.
    Fused,
}

/// Launches of `logup_gkr_interactions_rounds` by the `Rounds::Fused` driver (the tests check that
/// the fused path ran).
static FUSED_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// sumcheck.rs `DEVICE_ROUNDS_MIN`.
const DEVICE_ROUNDS_MIN: usize = 3;
/// sumcheck.rs `ROUND_CONSTANTS`.
const ROUND_CONSTANTS: usize = 7;

// ---- layers --------------------------------------------------------------------------------------

/// The raw structs the Rust callers pass (`layer.rs`, `utils/src/jagged.rs`).
#[repr(C)]
#[derive(Clone, Copy)]
struct JaggedLayerRaw {
    col_index: u64,
    start_indices: u64,
    layer: u64,
    height: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct JaggedFirstRaw {
    col_index: u64,
    start_indices: u64,
    numerator: u64,
    denominator: u64,
    height: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseRaw {
    layer: u64,
    height: u64,
}

/// `GkrRoundFinalize`: constants, state, coefficients, the challenger's sponge_state,
/// input_buffer, buffer_sizes and output_buffer, counter; all null on host rounds
/// (`GkrRoundFinalize::on_host`).
#[repr(C)]
#[derive(Clone, Copy)]
struct Finalize([u64; 8]);

const ON_HOST: Finalize = Finalize([0; 8]);

fn start_indices(heights: &[u32]) -> Vec<u32> {
    let mut v = vec![0u32];
    for h in heights {
        v.push(v.last().unwrap() + h);
    }
    v
}

fn col_index(heights: &[u32]) -> Vec<u32> {
    heights
        .iter()
        .enumerate()
        .flat_map(|(c, &h)| std::iter::repeat_n(c as u32, h as usize))
        .collect()
}

/// `h.div_ceil(4) * 2`: the next layer's pair heights (`fold_jagged_metadata_dev_tracked`).
fn next_heights(heights: &[u32]) -> Vec<u32> {
    heights.iter().map(|h| h.div_ceil(4) * 2).collect()
}

/// A layer on the host: `heights` are the columns' pair heights (`column_heights`).
#[derive(Clone)]
struct HostLayer {
    heights: Vec<u32>,
    num_row_variables: u32,
    num_interaction_variables: u32,
    /// Circuit layer: n0 || n1 || d0 || d1, each 2 * height elements.
    layer: Vec<EF>,
    /// First layer: n0 || n1 in the base field and d0 || d1.
    first: Option<(Vec<F>, Vec<EF>)>,
}

impl HostLayer {
    fn height(&self) -> usize {
        self.heights.iter().map(|&h| h as usize).sum()
    }

    fn shape(heights: &[u32], num_row_variables: Option<u32>) -> (u32, u32) {
        let max_row = heights.iter().max().unwrap().next_power_of_two().ilog2() + 1;
        let rv = num_row_variables.unwrap_or(max_row);
        assert!(rv >= max_row);
        (rv, heights.len().next_power_of_two().ilog2())
    }

    fn random_circuit(rng: &mut Rng, heights: &[u32], rv: Option<u32>) -> Self {
        let (num_row_variables, num_interaction_variables) = Self::shape(heights, rv);
        let h: usize = heights.iter().map(|&h| h as usize).sum();
        let layer = (0..8 * h).map(|i| edge_or_random_ext(rng, i)).collect();
        Self {
            heights: heights.to_vec(),
            num_row_variables,
            num_interaction_variables,
            layer,
            first: None,
        }
    }

    fn random_first(rng: &mut Rng, heights: &[u32], rv: Option<u32>) -> Self {
        let (num_row_variables, num_interaction_variables) = Self::shape(heights, rv);
        let h: usize = heights.iter().map(|&h| h as usize).sum();
        let numerator = (0..4 * h).map(|_| rng.felt()).collect();
        let denominator = (0..4 * h).map(|i| edge_or_random_ext(rng, i)).collect();
        Self {
            heights: heights.to_vec(),
            num_row_variables,
            num_interaction_variables,
            layer: Vec::new(),
            first: Some((numerator, denominator)),
        }
    }

    /// The four padded dense polynomials over (interaction, row) variables, interaction bits high
    /// (`get_polys_from_layer`).
    fn dense(&self) -> [Vec<EF>; 4] {
        let h = self.height();
        let rows = 1usize << self.num_row_variables;
        let total = rows << self.num_interaction_variables;
        let section = |s: usize| -> Vec<EF> {
            match &self.first {
                None => self.layer[s * 2 * h..(s + 1) * 2 * h].to_vec(),
                Some((n, d)) => {
                    if s < 2 {
                        n[s * 2 * h..(s + 1) * 2 * h].iter().map(|&x| EF::from_base(x)).collect()
                    } else {
                        d[(s - 2) * 2 * h..(s - 1) * 2 * h].to_vec()
                    }
                }
            }
        };
        let starts = start_indices(&self.heights);
        std::array::from_fn(|s| {
            let pad = if s < 2 { EF::zero() } else { EF::one() };
            let values = section(s);
            let mut out = vec![pad; total];
            for (c, &ch) in self.heights.iter().enumerate() {
                // A layer with one row variable keeps two pairs per column, the second one padding
                // (the last circuit layer); only the first 2^rv elements are the polynomial's.
                let len = (2 * ch as usize).min(rows);
                let from = 2 * starts[c] as usize;
                out[c * rows..c * rows + len].copy_from_slice(&values[from..from + len]);
            }
            out
        })
    }
}

/// A circuit layer on the device (JaggedMle<JaggedGkrLayer>), with the host mirror of its column
/// heights.
struct DevLayer {
    layer: Dev,
    col_index: Dev,
    start_indices: Dev,
    heights: Vec<u32>,
    height: usize,
}

impl DevLayer {
    fn upload(l: &HostLayer, s: &Stream) -> Self {
        let height = l.height();
        Self {
            layer: Dev::upload(&l.layer, s),
            col_index: Dev::upload(&col_index(&l.heights), s),
            start_indices: Dev::upload(&start_indices(&l.heights), s),
            heights: l.heights.clone(),
            height,
        }
    }

    /// The next layer's buffers, as `fix_and_sum_materialized_round_partials` allocates them:
    /// metadata from the host mirror (uploaded), layer and colIndex uninitialised (`filled`: a
    /// sentinel instead, for the tests that check every element is written; the driver does not
    /// fill, so its counters are the prover's).
    fn output(heights: Vec<u32>, s: &Stream, filled: bool) -> Self {
        let height: usize = heights.iter().map(|&h| h as usize).sum();
        let (layer, col_index) = if filled {
            (Dev::filled(8 * height, sentinel(), s), Dev::filled(height, u32::MAX, s))
        } else {
            (Dev::alloc(8 * height * 16, s), Dev::alloc(height * 4, s))
        };
        Self {
            layer,
            col_index,
            start_indices: Dev::upload(&start_indices(&heights), s),
            heights,
            height,
        }
    }

    fn raw(&self) -> JaggedLayerRaw {
        JaggedLayerRaw {
            col_index: self.col_index.addr(),
            start_indices: self.start_indices.addr(),
            layer: self.layer.addr(),
            height: self.height as u64,
        }
    }
}

struct DevFirstLayer {
    numerator: Dev,
    denominator: Dev,
    col_index: Dev,
    start_indices: Dev,
    heights: Vec<u32>,
    height: usize,
}

impl DevFirstLayer {
    fn upload(l: &HostLayer, s: &Stream) -> Self {
        let (n, d) = l.first.as_ref().unwrap();
        Self {
            numerator: Dev::upload(n, s),
            denominator: Dev::upload(d, s),
            col_index: Dev::upload(&col_index(&l.heights), s),
            start_indices: Dev::upload(&start_indices(&l.heights), s),
            heights: l.heights.clone(),
            height: l.height(),
        }
    }

    fn raw(&self) -> JaggedFirstRaw {
        JaggedFirstRaw {
            col_index: self.col_index.addr(),
            start_indices: self.start_indices.addr(),
            numerator: self.numerator.addr(),
            denominator: self.denominator.addr(),
            height: self.height as u64,
        }
    }
}

fn sentinel() -> EF {
    EF::from_base_slice(&[F::from_canonical_u32(12345), F::zero(), F::zero(), F::one()])
}

// ---- the host-round driver (sumcheck.rs) ---------------------------------------------------------

const BLOCK: usize = 256;
const STRIDE: usize = 32;
const SHMEM: usize = (BLOCK / 32) * 16;

/// The grid of a launch: the production rule (`fill_grid`, `SP1_GPU_FILL_GRID` on), or a fixed
/// grid, to exercise the grid-stride loops and the single-block path of the reduction.
#[derive(Clone, Copy, Debug)]
enum Grid {
    Production,
    Fixed(usize),
}

impl Grid {
    /// `fill_grid(iters, block, old)` (sumcheck.rs:56); on Metal `fill_grid_one_wave` is the same
    /// (no per-SM cap, H3).
    fn pick(self, iters: usize, old: usize) -> usize {
        match self {
            Grid::Production => old.max(iters.div_ceil(BLOCK).min(512)).max(1),
            Grid::Fixed(g) => g,
        }
    }
}

enum Layer {
    First(DevFirstLayer, u32),
    Circuit(DevLayer, u32),
    /// `[4, height]`.
    Interactions(Dev, usize),
}

/// One round's counters (E-W1b-4): readbacks into pageable memory, host waits, launches, the
/// counted wait time and the round's wall time.
#[derive(Clone, Debug)]
struct RoundStat {
    what: &'static str,
    readbacks: u64,
    host_waits: u64,
    launches: u64,
    /// Host waits by kind: copy (the readbacks), stream sync, allocator.
    copy_waits: u64,
    stream_waits: u64,
    alloc_waits: u64,
    /// `SP1_METAL_DEBUG=1` waits after every launch; they are not the prover's.
    debug_waits: u64,
    wait_ns: u64,
    wall_ns: u64,
}

/// A round's challenge as the kernels take it (`Challenge::kernel_args`): a value, or (device
/// rounds) the address of the challenge in device memory, which the kernel reads instead.
#[derive(Clone, Copy)]
struct Alpha {
    value: EF,
    dev: u64,
}

impl From<EF> for Alpha {
    fn from(value: EF) -> Self {
        Alpha { value, dev: 0 }
    }
}

impl Alpha {
    fn device(dev: u64) -> Self {
        Alpha { value: EF::zero(), dev }
    }
}

struct HostRounds<'s> {
    s: &'s Stream,
    grid: Grid,
    layer: Layer,
    eq_row: Dev,
    eq_row_len: usize,
    eq_interaction: Dev,
    eq_interaction_len: usize,
    lambda: EF,
    point: Vec<EF>,
    eq_adjustment: EF,
    padding_adjustment: EF,
    fs: Transcript,
    rounds: Rounds,
    messages: Vec<[EF; 4]>,
    challenges: Vec<EF>,
    stats: Vec<RoundStat>,
    mark: (profile::Counters, Instant),
}

fn partial_lagrange(point: &[EF]) -> Vec<EF> {
    let mut v = vec![EF::one()];
    for &z in point {
        let mut next = Vec::with_capacity(2 * v.len());
        for &x in &v {
            next.push(x * (EF::one() - z));
            next.push(x * z);
        }
        v = next;
    }
    v
}

impl<'s> HostRounds<'s> {
    fn new(
        s: &'s Stream,
        grid: Grid,
        l: &HostLayer,
        point: &[EF],
        lambda: EF,
        fs: Transcript,
        rounds: Rounds,
    ) -> Self {
        let iv = l.num_interaction_variables as usize;
        let (ip, rp) = point.split_at(iv);
        let eq_i = partial_lagrange(ip);
        let eq_r = partial_lagrange(rp);
        let layer = match &l.first {
            Some(_) => Layer::First(DevFirstLayer::upload(l, s), l.num_row_variables),
            None => Layer::Circuit(DevLayer::upload(l, s), l.num_row_variables),
        };
        s.sync();
        Self {
            s,
            grid,
            layer,
            eq_row: Dev::upload(&eq_r, s),
            eq_row_len: eq_r.len(),
            eq_interaction: Dev::upload(&eq_i, s),
            eq_interaction_len: eq_i.len(),
            lambda,
            point: point.to_vec(),
            eq_adjustment: EF::one(),
            padding_adjustment: EF::one(),
            fs,
            rounds,
            messages: Vec::new(),
            challenges: Vec::new(),
            stats: Vec::new(),
            mark: (profile::snapshot(), Instant::now()),
        }
    }

    fn start_round(&mut self) {
        self.mark = (profile::snapshot(), Instant::now());
    }

    fn end_round(&mut self, what: &'static str) {
        let d = profile::snapshot().since(&self.mark.0);
        self.stats.push(RoundStat {
            what,
            readbacks: d.readbacks,
            host_waits: d.host_waits,
            launches: d.launches,
            copy_waits: d.copy_waits,
            stream_waits: d.stream_sync_waits,
            alloc_waits: d.alloc_waits,
            debug_waits: d.debug_waits,
            wait_ns: d.host_wait_nanos,
            wall_ns: self.mark.1.elapsed().as_nanos() as u64,
        });
    }

    /// `process_univariate_polynomial`: observe the message, sample the next challenge.
    fn process(&mut self, message: [EF; 4]) -> EF {
        let alpha = self.fs.next(&message);
        self.messages.push(message);
        self.challenges.push(alpha);
        alpha
    }

    fn last_claim(&self) -> EF {
        eval(self.messages.last().unwrap(), *self.challenges.last().unwrap())
    }

    /// `reduce_partials_to_host`: `rows` sums of `[rows, grid]` partials, read back once.
    fn reduce(&self, partials: &Dev, rows: usize, grid: usize) -> Vec<EF> {
        if grid == 1 {
            return partials.download(rows, EF::zero());
        }
        // `sum_dim(1)`: `Tensor::zeros_in` (a memset), then one `blockSum` launch for <= 512
        // partials (cuda/src/tensor/reduce.rs: block 512, grid (1, rows)).
        let dst = Dev::alloc(rows * 16, self.s);
        // SAFETY: device memory of `rows * 16` bytes.
        ok(unsafe { cuda_mem_set_async(dst.ptr, 0, rows * 16, self.s.0) });
        assert!(grid <= 512);
        let (src, out, width, height) = (partials.addr(), dst.addr(), rows as u64, grid as u64);
        launch(
            sp1_gpu_sys::reduce::koala_bear_extension_sum_block_reduce_kernel,
            (grid.div_ceil(512).div_ceil(8), rows),
            512,
            &[arg(&src), arg(&out), arg(&width), arg(&height)],
            0,
            self.s,
        );
        dst.download(rows, EF::zero())
    }

    /// `DeviceMle::fix_last_variable_constant_padding(alpha, 0)` of one eq polynomial.
    /// With `alpha_dev` not null, at the challenge in device memory
    /// (`fix_last_variable_constant_padding_at_device_challenge`).
    fn fold_eq(&self, eq: &Dev, len: usize, alpha: Alpha) -> (Dev, usize) {
        let out_len = len.div_ceil(2);
        let out = Dev::alloc(out_len * 16, self.s);
        let (input, output, pad, h, w) = (eq.addr(), out.addr(), EF::zero(), len as u64, 1u64);
        let (value, dev) = (alpha.value, alpha.dev);
        launch(
            kernels::mle_fix_last_variable_koala_bear_ext_ext_constant_padding,
            (out_len.div_ceil(BLOCK), 1),
            BLOCK,
            &[arg(&input), arg(&output), arg(&pad), arg(&value), arg(&dev), arg(&h), arg(&w)],
            0,
            self.s,
        );
        (out, out_len)
    }

    fn fold_eq_row(&mut self, alpha: impl Into<Alpha>) {
        let (d, n) = self.fold_eq(&self.eq_row, self.eq_row_len, alpha.into());
        self.eq_row = d;
        self.eq_row_len = n;
    }

    fn fold_eq_interaction(&mut self, alpha: impl Into<Alpha>) {
        let (d, n) = self.fold_eq(&self.eq_interaction, self.eq_interaction_len, alpha.into());
        self.eq_interaction = d;
        self.eq_interaction_len = n;
    }

    /// `finalize_univariate`, with this polynomial's point, adjustments and the round's claim.
    fn finalize(&self, evals: &[EF], claim: EF) -> [EF; 4] {
        let (mut eval_zero, mut eval_half, eq_sum) = (evals[0], evals[1], evals[2]);
        let point_last = *self.point.last().unwrap();
        let correction = self.padding_adjustment - eq_sum;
        eval_zero += correction * (EF::one() - point_last);
        eval_half += correction * EF::from_canonical_u16(4);
        let eval_half = eval_half * EF::from_canonical_u16(8).inverse();
        let eval_zero = eval_zero * self.eq_adjustment;
        let eval_half = eval_half * self.eq_adjustment;
        let b = (EF::one() - point_last) / (EF::one() - point_last.double());
        let eval_one = claim - eval_zero;
        interpolate(
            [EF::zero(), EF::one(), EF::two().inverse(), b],
            [eval_zero, eval_one, eval_half, EF::zero()],
        )
    }

    /// The round's per-block partials (`Tensor::with_sizes_in`, uninitialised).
    fn partials(rows: usize, grid: usize, s: &Stream) -> Dev {
        Dev::alloc(rows * grid * 16, s)
    }

    // ---- first rounds --------------------------------------------------------------------------

    /// `materialized_round_sumcheck` / `first_round_sumcheck` up to `remaining_rounds`; returns
    /// the rounds done.
    fn first_rounds(&mut self, claim: EF) -> usize {
        let lookahead = match &self.layer {
            Layer::First(_, rv) | Layer::Circuit(_, rv) => *rv > 2,
            Layer::Interactions(..) => unreachable!(),
        };
        if lookahead {
            self.start_round();
            let grid = self.two_round_sum();
            let n = self.point.len();
            let (z_y, z_x) = (self.point[n - 1], self.point[n - 2]);
            let (a1, a2, claim3) = self.two_round_univariates(grid, (z_y, z_x), claim);
            self.end_round("lookahead rounds 1-2");
            self.start_round();
            let message = self.two_round_fix_and_sum(a1, a2, claim3);
            self.process(message);
            self.end_round("lookahead round 3");
            3
        } else if matches!(self.layer, Layer::First(..)) {
            self.start_round();
            let message = self.sum_as_poly_first_layer(claim);
            let alpha = self.process(message);
            self.end_round("first layer round 1");
            self.start_round();
            let round_claim = self.last_claim();
            let message = self.fix_and_sum_first_layer(alpha, round_claim);
            self.process(message);
            self.end_round("first layer round 2");
            2
        } else {
            self.start_round();
            let message = self.sum_as_poly_circuit_layer(claim);
            self.process(message);
            self.end_round("circuit round 1");
            1
        }
    }

    /// `two_round_sum_as_poly`: the 10 grid values (one readback).
    fn two_round_sum(&mut self) -> [EF; 10] {
        let s = self.s;
        let (kernel, raw_c, raw_f, height): (K, Option<JaggedLayerRaw>, Option<JaggedFirstRaw>, _) =
            match &self.layer {
                Layer::Circuit(l, _) => {
                    (kernels::logup_gkr_two_round_sum_circuit_layer, Some(l.raw()), None, l.height)
                }
                Layer::First(l, _) => {
                    (kernels::logup_gkr_two_round_sum_first_layer, None, Some(l.raw()), l.height)
                }
                Layer::Interactions(..) => unreachable!(),
            };
        let grid = self.grid.pick(height >> 1, height.div_ceil(BLOCK * STRIDE * 2));
        let out = Self::partials(10, grid, s);
        let (o, er, ei, lambda) =
            (out.addr(), self.eq_row.addr(), self.eq_interaction.addr(), self.lambda);
        let input = match (&raw_c, &raw_f) {
            (Some(r), _) => arg(r),
            (_, Some(r)) => arg(r),
            _ => unreachable!(),
        };
        launch(
            kernel,
            (grid, 1),
            BLOCK,
            &[arg(&o), input, arg(&er), arg(&ei), arg(&lambda)],
            SHMEM,
            s,
        );
        self.reduce(&out, 10, grid).try_into().unwrap()
    }

    /// `two_round_univariates`: the first two messages from the grid, and both challenges.
    fn two_round_univariates(&mut self, g: [EF; 10], z: (EF, EF), claim: EF) -> (EF, EF, EF) {
        let [h00, h01, h0h, h10, h1h, hh0, hh1, hhh, eq_y0, eq_y1] = g;
        let (z_y, z_x) = z;
        let (eq_adjustment, padding_adjustment) = (self.eq_adjustment, self.padding_adjustment);
        let half = EF::two().inverse();
        let inv_eight = EF::from_canonical_u16(8).inverse();

        let correction = padding_adjustment - (eq_y0 + eq_y1);
        let ez = (h00 + h10 + correction * (EF::one() - z_y)) * eq_adjustment;
        let eh = (h0h + h1h + correction * EF::from_canonical_u16(4)) * inv_eight * eq_adjustment;
        let b_y = (EF::one() - z_y) / (EF::one() - z_y.double());
        let m1 = interpolate([EF::zero(), EF::one(), half, b_y], [ez, claim - ez, eh, EF::zero()]);
        let a1 = self.process(m1);
        let round_claim = eval(&m1, a1);

        let nodes = [EF::zero(), EF::one(), half, b_y];
        let column =
            |v0: EF, v1: EF, vh: EF| eval(&interpolate(nodes, [v0, v1, vh, EF::zero()]), a1);
        let fz = column(h00, h01, h0h * inv_eight);
        let fh = column(hh0, hh1, hhh * inv_eight);
        let padding_adjustment = padding_adjustment * eq1(z_y, a1);
        let eq_sum = eq_y0 + a1 * (eq_y1 - eq_y0);
        let correction = padding_adjustment - eq_sum;
        let ez = (fz + correction * (EF::one() - z_x)) * eq_adjustment;
        let eh = (fh + correction * EF::from_canonical_u16(4)) * inv_eight * eq_adjustment;
        let b_x = (EF::one() - z_x) / (EF::one() - z_x.double());
        let m2 =
            interpolate([EF::zero(), EF::one(), half, b_x], [ez, round_claim - ez, eh, EF::zero()]);
        let a2 = self.process(m2);
        (a1, a2, eval(&m2, a2))
    }

    /// `two_round_fix_and_sum_{circuit,first}_layer`: the round-3 message.
    fn two_round_fix_and_sum(&mut self, a1: EF, a2: EF, claim: EF) -> [EF; 4] {
        let s = self.s;
        let z_y = self.point.pop().unwrap();
        let z_x = self.point.pop().unwrap();
        let is_first = matches!(self.layer, Layer::First(..));
        self.padding_adjustment = if is_first { EF::one() } else { self.padding_adjustment }
            * eq1(z_y, a1)
            * eq1(z_x, a2);
        if is_first {
            self.eq_adjustment = EF::one();
        }
        self.fold_eq_row(a1);
        self.fold_eq_row(a2);

        let layer = std::mem::replace(&mut self.layer, Layer::Interactions(Dev::alloc(16, s), 0));
        let (heights, height, rv) = match &layer {
            Layer::Circuit(l, rv) => (l.heights.clone(), l.height, *rv),
            Layer::First(l, rv) => (l.heights.clone(), l.height, *rv),
            Layer::Interactions(..) => unreachable!(),
        };
        let out = DevLayer::output(next_heights(&next_heights(&heights)), s, false);
        let grid = self.grid.pick(height >> 1, height.div_ceil(BLOCK * STRIDE));
        let partials = Self::partials(3, grid, s);
        let (u, outraw, er, ei, lambda) = (
            partials.addr(),
            out.raw(),
            self.eq_row.addr(),
            self.eq_interaction.addr(),
            self.lambda,
        );
        match &layer {
            Layer::Circuit(l, _) => {
                let raw = l.raw();
                launch(
                    kernels::logup_gkr_two_round_fix_and_sum_circuit_layer,
                    (grid, 1),
                    BLOCK,
                    &[
                        arg(&u),
                        arg(&raw),
                        arg(&outraw),
                        arg(&a1),
                        arg(&a2),
                        arg(&er),
                        arg(&ei),
                        arg(&lambda),
                    ],
                    SHMEM,
                    s,
                );
            }
            Layer::First(l, _) => {
                let raw = l.raw();
                launch(
                    kernels::logup_gkr_two_round_fix_and_sum_first_layer,
                    (grid, 1),
                    BLOCK,
                    &[
                        arg(&u),
                        arg(&raw),
                        arg(&outraw),
                        arg(&a1),
                        arg(&a2),
                        arg(&er),
                        arg(&ei),
                        arg(&lambda),
                    ],
                    SHMEM,
                    s,
                );
            }
            Layer::Interactions(..) => unreachable!(),
        }
        drop(layer);
        self.layer = Layer::Circuit(out, rv - 2);
        let evals = self.reduce(&partials, 3, grid);
        self.finalize(&evals, claim)
    }

    /// `sum_as_poly_materialized_round` on a circuit layer.
    fn sum_as_poly_circuit_layer(&mut self, claim: EF) -> [EF; 4] {
        let s = self.s;
        let Layer::Circuit(l, _) = &self.layer else { unreachable!() };
        let height = l.height;
        let grid = self.grid.pick(height, height.div_ceil(BLOCK).div_ceil(STRIDE));
        let kernel: K = if self.eq_row_len == 2 {
            kernels::logup_gkr_first_sum_as_poly_circuit_layer
        } else {
            kernels::logup_gkr_sum_as_poly_circuit_layer
        };
        let out = Self::partials(3, grid, s);
        let (o, raw, er, ei, lambda) =
            (out.addr(), l.raw(), self.eq_row.addr(), self.eq_interaction.addr(), self.lambda);
        launch(
            kernel,
            (grid, 1),
            BLOCK,
            &[arg(&o), arg(&raw), arg(&er), arg(&ei), arg(&lambda)],
            SHMEM,
            s,
        );
        let evals = self.reduce(&out, 3, grid);
        self.finalize(&evals, claim)
    }

    /// `sum_as_poly_first_layer` (I2a's kernel).
    fn sum_as_poly_first_layer(&mut self, claim: EF) -> [EF; 4] {
        let s = self.s;
        let Layer::First(l, _) = &self.layer else { unreachable!() };
        let height = l.height >> 1;
        let grid = self.grid.pick(height, height.div_ceil(BLOCK).div_ceil(STRIDE));
        let out = Self::partials(3, grid, s);
        let (o, raw, er, ei, lambda) =
            (out.addr(), l.raw(), self.eq_row.addr(), self.eq_interaction.addr(), self.lambda);
        launch(
            kernels::logup_gkr_sum_as_poly_first_layer,
            (grid, 1),
            BLOCK,
            &[arg(&o), arg(&raw), arg(&er), arg(&ei), arg(&lambda)],
            SHMEM,
            s,
        );
        let evals = self.reduce(&out, 3, grid);
        // The first layer's correction: unit padding and eq adjustments.
        let (pa, ea) = (self.padding_adjustment, self.eq_adjustment);
        self.padding_adjustment = EF::one();
        self.eq_adjustment = EF::one();
        let m = self.finalize(&evals, claim);
        self.padding_adjustment = pa;
        self.eq_adjustment = ea;
        m
    }

    /// `fix_and_sum_first_layer` (I2a's kernel).
    fn fix_and_sum_first_layer(&mut self, alpha: EF, claim: EF) -> [EF; 4] {
        let s = self.s;
        let last = self.point.pop().unwrap();
        self.padding_adjustment = eq1(last, alpha);
        self.eq_adjustment = EF::one();
        let layer = std::mem::replace(&mut self.layer, Layer::Interactions(Dev::alloc(16, s), 0));
        let Layer::First(l, rv) = &layer else { unreachable!() };
        let height = l.height >> 1;
        let out = DevLayer::output(next_heights(&l.heights), s, false);
        self.fold_eq_row(alpha);
        let grid = self.grid.pick(height >> 1, height.div_ceil(BLOCK * STRIDE));
        let partials = Self::partials(3, grid, s);
        let (u, raw, outraw, er, ei, lambda) = (
            partials.addr(),
            l.raw(),
            out.raw(),
            self.eq_row.addr(),
            self.eq_interaction.addr(),
            self.lambda,
        );
        launch(
            kernels::logup_gkr_fix_and_sum_first_layer,
            (grid, 1),
            BLOCK,
            &[arg(&u), arg(&raw), arg(&outraw), arg(&er), arg(&ei), arg(&lambda), arg(&alpha)],
            SHMEM,
            s,
        );
        self.layer = Layer::Circuit(out, rv - 1);
        drop(layer);
        let evals = self.reduce(&partials, 3, grid);
        self.finalize(&evals, claim)
    }

    // ---- remaining rounds ----------------------------------------------------------------------

    /// `fix_and_sum_materialized_round` with the challenge on the host: folds `alpha` and returns
    /// the next message.
    fn fix_and_sum(&mut self, alpha: EF, claim: EF) -> ([EF; 4], &'static str) {
        let last = self.point.pop().unwrap();
        let padding_adjustment = self.padding_adjustment * eq1(last, alpha);
        let (partials, grid, what) = self.fold_and_sum(alpha.into(), ON_HOST);
        match what {
            "last circuit layer" => {
                self.eq_adjustment = padding_adjustment;
                self.padding_adjustment = EF::one();
            }
            _ => self.padding_adjustment = padding_adjustment,
        }
        let evals = self.reduce(&partials, 3, grid);
        (self.finalize(&evals, claim), what)
    }

    /// `fix_and_sum_materialized_round_partials`: the round's fold and per-block sums at `alpha`,
    /// finalized on the device by `fin` unless it is `ON_HOST`. Returns the partials, the grid and
    /// the kind of layer folded.
    fn fold_and_sum(&mut self, alpha: Alpha, fin: Finalize) -> (Dev, usize, &'static str) {
        let s = self.s;
        let lambda = self.lambda;
        let (alpha, alpha_dev) = (alpha.value, alpha.dev);
        let layer = std::mem::replace(&mut self.layer, Layer::Interactions(Dev::alloc(16, s), 0));
        match layer {
            Layer::Interactions(guts, height) => {
                self.fold_eq_interaction(Alpha { value: alpha, dev: alpha_dev });
                let output_height = height.div_ceil(2);
                let out = Dev::alloc(4 * output_height * 16, s);
                let grid = self
                    .grid
                    .pick(output_height.div_ceil(2), height.div_ceil(BLOCK).div_ceil(STRIDE));
                let partials = Self::partials(3, grid, s);
                let (u, g, o, h, oh, ei) = (
                    partials.addr(),
                    guts.addr(),
                    out.addr(),
                    height as u64,
                    output_height as u64,
                    self.eq_interaction.addr(),
                );
                launch(
                    kernels::logup_gkr_fix_and_sum_interactions_layer,
                    (grid, 1),
                    BLOCK,
                    &[
                        arg(&u),
                        arg(&g),
                        arg(&o),
                        arg(&alpha),
                        arg(&alpha_dev),
                        arg(&h),
                        arg(&oh),
                        arg(&ei),
                        arg(&lambda),
                        arg(&fin),
                    ],
                    SHMEM,
                    s,
                );
                drop(guts);
                self.layer = Layer::Interactions(out, output_height);
                (partials, grid, "interactions layer")
            }
            Layer::Circuit(l, 1) => {
                let height = l.height >> 1;
                let out = Dev::alloc(4 * height * 16, s);
                self.fold_eq_row(Alpha { value: alpha, dev: alpha_dev });
                let grid =
                    self.grid.pick(height.div_ceil(2), height.div_ceil(BLOCK).div_ceil(STRIDE));
                let partials = Self::partials(3, grid, s);
                let dense = DenseRaw { layer: l.layer.addr(), height: l.height as u64 };
                let (u, o, ei) = (partials.addr(), out.addr(), self.eq_interaction.addr());
                launch(
                    kernels::logup_gkr_fix_and_sum_last_circuit_layer,
                    (grid, 1),
                    BLOCK,
                    &[
                        arg(&u),
                        arg(&dense),
                        arg(&alpha),
                        arg(&alpha_dev),
                        arg(&o),
                        arg(&ei),
                        arg(&lambda),
                        arg(&fin),
                    ],
                    SHMEM,
                    s,
                );
                drop(l);
                self.layer = Layer::Interactions(out, height);
                (partials, grid, "last circuit layer")
            }
            Layer::Circuit(l, rv) => {
                self.fold_eq_row(Alpha { value: alpha, dev: alpha_dev });
                let height = l.height;
                let out = DevLayer::output(next_heights(&l.heights), s, false);
                let grid = self.grid.pick(height >> 1, height.div_ceil(BLOCK).div_ceil(STRIDE));
                let partials = Self::partials(3, grid, s);
                let (u, raw, outraw, er, ei) = (
                    partials.addr(),
                    l.raw(),
                    out.raw(),
                    self.eq_row.addr(),
                    self.eq_interaction.addr(),
                );
                launch(
                    kernels::logup_gkr_fix_and_sum_circuit_layer,
                    (grid, 1),
                    BLOCK,
                    &[
                        arg(&u),
                        arg(&raw),
                        arg(&outraw),
                        arg(&alpha),
                        arg(&alpha_dev),
                        arg(&er),
                        arg(&ei),
                        arg(&lambda),
                        arg(&fin),
                    ],
                    SHMEM,
                    s,
                );
                drop(l);
                self.layer = Layer::Circuit(out, rv - 1);
                (partials, grid, "circuit layer")
            }
            Layer::First(..) => unreachable!(),
        }
    }

    /// `fix_last_variable_materialized_round` on the interactions layer, then
    /// `get_component_poly_evals` (one readback).
    fn last_fix(&mut self, alpha: EF) -> [EF; 4] {
        self.last_fold(alpha.into()).download(4, EF::zero()).try_into().unwrap()
    }

    /// `fix_last_variable_materialized_round` on the interactions layer: the `[4, 1]` evaluations.
    fn last_fold(&mut self, alpha: Alpha) -> Dev {
        let s = self.s;
        let (alpha, alpha_dev) = (alpha.value, alpha.dev);
        self.point.pop().unwrap();
        let Layer::Interactions(guts, height) = &self.layer else {
            panic!("the last fix is on an interactions layer (at least two interactions)")
        };
        let height = *height;
        let output_height = height.div_ceil(2);
        let out = Dev::alloc(4 * output_height * 16, s);
        let grid = self.grid.pick(output_height, height.div_ceil(BLOCK * STRIDE));
        let (g, o, h, oh) = (guts.addr(), out.addr(), height as u64, output_height as u64);
        launch(
            kernels::logup_gkr_fix_last_variable_interactions_layer,
            (grid, 1),
            BLOCK,
            &[arg(&g), arg(&o), arg(&alpha), arg(&alpha_dev), arg(&h), arg(&oh)],
            0,
            s,
        );
        assert_eq!(output_height, 1);
        out
    }

    /// `materialized_rounds_on_device`: the last `rounds` rounds and the last fix with the
    /// challenges sampled on the device by the fix-and-sum kernels' finalize (one readback of the
    /// whole buffer at the end), then the host replays the messages through its own challenger
    /// and checks that it samples the device's challenges. Returns the component evaluations.
    fn device_rounds(&mut self, rounds: usize) -> [EF; 4] {
        let s = self.s;
        let Transcript::Duplex(duplex) = &self.fs else {
            panic!("device rounds continue the duplex challenger")
        };
        let alpha = *self.challenges.last().unwrap();
        let round_claim = self.last_claim();
        let layout = DeviceRoundsLayout { rounds };

        // The round constants, from the point and the layer's shape as the rounds change them.
        let half = EF::two().inverse();
        let mut constants = Vec::with_capacity(rounds * ROUND_CONSTANTS);
        let mut remaining_point = self.point.clone();
        let mut circuit_row_variables = match &self.layer {
            Layer::Circuit(_, rv) => Some(*rv),
            Layer::Interactions(..) => None,
            Layer::First(..) => unreachable!("the first layer's rounds are the first rounds"),
        };
        for _ in 0..rounds {
            let removed = remaining_point.pop().unwrap();
            let last = *remaining_point.last().unwrap();
            let transition = circuit_row_variables == Some(1);
            circuit_row_variables = circuit_row_variables.filter(|&k| k > 1).map(|k| k - 1);
            let root = (EF::one() - last) / (EF::one() - last.double());
            constants.extend([
                removed,
                last,
                if transition { EF::one() } else { EF::zero() },
                root,
                (-root).inverse(),
                (EF::one() - root).inverse(),
                (half - root).inverse(),
            ]);
        }

        // The buffer: the challenger, the counter (0), the state and the first challenge, the
        // other challenges and the messages (zero), the constants, the evaluations (zero).
        let mut words = vec![0u32; layout.words()];
        let width = DeviceRoundsLayout::CHALLENGER_WIDTH;
        words[..width].copy_from_slice(field_words(&duplex.sponge_state));
        words[width..width + duplex.input_buffer.len()]
            .copy_from_slice(field_words(&duplex.input_buffer));
        words[2 * width..2 * width + duplex.output_buffer.len()]
            .copy_from_slice(field_words(&duplex.output_buffer));
        for (i, size) in
            [duplex.input_buffer.len(), duplex.output_buffer.len()].into_iter().enumerate()
        {
            words[3 * width + 2 * i] = size as u32;
            words[3 * width + 2 * i + 1] = (size as u64 >> 32) as u32;
        }
        let ext_words = |index: usize| DeviceRoundsLayout::EXT_START + 4 * index;
        let start = [round_claim, self.padding_adjustment, self.eq_adjustment];
        words[ext_words(layout.state())..ext_words(layout.state() + 3)]
            .copy_from_slice(field_words(&start));
        words[ext_words(layout.alphas())..ext_words(layout.alphas() + 1)]
            .copy_from_slice(field_words(&[alpha]));
        words[ext_words(layout.constants())..ext_words(layout.evaluations())]
            .copy_from_slice(field_words(&constants));
        let buffer = Dev::upload(&words, s);
        let base = buffer.addr();
        let ext = |index: usize| base + 4 * ext_words(index) as u64;

        let mut fused = None;
        for round in 0..rounds {
            if self.rounds == Rounds::Fused && matches!(self.layer, Layer::Interactions(..)) {
                let fin = Finalize([
                    ext(layout.constants() + round * ROUND_CONSTANTS),
                    ext(layout.state()),
                    ext(layout.messages() + 4 * round),
                    base,
                    base + 4 * width as u64,
                    base + 4 * 3 * width as u64,
                    base + 4 * 2 * width as u64,
                    0,
                ]);
                fused = Some(self.interactions_rounds(
                    rounds - round,
                    ext(layout.alphas() + round),
                    fin,
                ));
                break;
            }
            self.point.pop().unwrap();
            let fin = Finalize([
                ext(layout.constants() + round * ROUND_CONSTANTS),
                ext(layout.state()),
                ext(layout.messages() + 4 * round),
                base,
                base + 4 * width as u64,
                base + 4 * 3 * width as u64,
                base + 4 * 2 * width as u64,
                base + 4 * DeviceRoundsLayout::COUNTER as u64,
            ]);
            // The partials go when the kernel is done (stream ordered).
            let (_partials, _grid, _what) =
                self.fold_and_sum(Alpha::device(ext(layout.alphas() + round)), fin);
        }
        let evaluations = match fused {
            Some(evaluations) => evaluations,
            None => self.last_fold(Alpha::device(ext(layout.alphas() + rounds))),
        };
        // SAFETY: both ranges hold 64 bytes of device memory; stream ordered.
        ok(unsafe {
            cuda_mem_copy_device_to_device_async(
                (ext(layout.evaluations())) as *mut c_void,
                evaluations.ptr,
                64,
                s.0,
            )
        });
        let host = buffer.download(layout.words(), 0u32);
        drop(evaluations);

        for round in 0..rounds {
            let message: [EF; 4] =
                std::array::from_fn(|k| ext_at(&host, layout.messages() + 4 * round + k));
            assert_eq!(
                message[0] + eval(&message, EF::one()),
                self.last_claim(),
                "the device's round {round} message does not sum to its claim"
            );
            let alpha = self.process(message);
            assert_eq!(
                alpha,
                ext_at(&host, layout.alphas() + round + 1),
                "the device challenger diverged from the host's in round {round}"
            );
        }
        assert_eq!(host[DeviceRoundsLayout::COUNTER], 0, "the finalize resets its counter");
        std::array::from_fn(|k| ext_at(&host, layout.evaluations() + k))
    }

    /// `interactions_rounds_on_device` (O5): the last `rounds` rounds of an interactions layer and
    /// the last fix in one threadgroup; `alphas` holds the first round's challenge, `fin` is the
    /// first round's finalize. Returns the `[4, 1]` evaluations.
    fn interactions_rounds(&mut self, rounds: usize, alphas: u64, fin: Finalize) -> Dev {
        let s = self.s;
        let layer = std::mem::replace(&mut self.layer, Layer::Interactions(Dev::alloc(16, s), 0));
        let Layer::Interactions(guts, height) = layer else { unreachable!() };
        let eq_height = self.eq_interaction_len;
        let mut final_height = height;
        for _ in 0..=rounds {
            final_height = final_height.div_ceil(2);
            self.point.pop().unwrap();
        }
        assert_eq!(final_height, 1);
        let layers = Dev::alloc(2 * 4 * height.div_ceil(2) * 16, s);
        let eqs = Dev::alloc(2 * eq_height.div_ceil(2) * 16, s);
        let partials = Self::partials(3, 1, s);
        let out = Dev::alloc(4 * final_height * 16, s);
        let (g, l, o, e, es, u) = (
            guts.addr(),
            layers.addr(),
            out.addr(),
            self.eq_interaction.addr(),
            eqs.addr(),
            partials.addr(),
        );
        let (h, eh, r) = (height as u64, eq_height as u64, rounds as u64);
        let lambda = self.lambda;
        launch(
            sp1_gpu_sys::logup_gkr::logup_gkr_interactions_rounds,
            (1, 1),
            BLOCK,
            &[
                arg(&g),
                arg(&l),
                arg(&o),
                arg(&e),
                arg(&es),
                arg(&u),
                arg(&alphas),
                arg(&h),
                arg(&eh),
                arg(&r),
                arg(&lambda),
                arg(&fin),
            ],
            SHMEM,
            s,
        );
        FUSED_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Stream ordered: the buffers go when the kernel is done.
        drop((guts, layers, eqs, partials));
        self.layer = Layer::Interactions(Dev::alloc(16, s), 0);
        out
    }

    /// The whole sumcheck: messages, challenges, component evaluations.
    fn run(mut self, claim: EF) -> Proof {
        sp1_gpu_sys::metal_profile_stage("logup_gkr_sumcheck");
        let num_variables = self.point.len();
        let done = self.first_rounds(claim);
        let remaining = num_variables - done;
        // `remaining_rounds`: on the device when asked for and worth it.
        let evals = if self.rounds != Rounds::Host && remaining >= DEVICE_ROUNDS_MIN {
            self.start_round();
            let evals = self.device_rounds(remaining);
            self.end_round("device rounds and openings");
            evals
        } else {
            for _ in done..num_variables {
                self.start_round();
                let alpha = *self.challenges.last().unwrap();
                let round_claim = self.last_claim();
                let (message, what) = self.fix_and_sum(alpha, round_claim);
                self.process(message);
                self.end_round(what);
            }
            self.start_round();
            let alpha = *self.challenges.last().unwrap();
            let evals = self.last_fix(alpha);
            self.end_round("last fix and openings");
            evals
        };
        self.s.sync();
        Proof { messages: self.messages, challenges: self.challenges, evals, stats: self.stats }
    }
}

/// sumcheck.rs `DeviceRoundsLayout`: one buffer of u32 words, read back whole at the end: the
/// challenger (sponge, input and output buffers, then the two buffer lengths as u64s), the
/// finalize's counter (word 56), then from word 64 extension elements: the state (claim, padding
/// adjustment, eq adjustment), the challenges, the messages, the round constants, the evaluations.
struct DeviceRoundsLayout {
    rounds: usize,
}

impl DeviceRoundsLayout {
    const CHALLENGER_WIDTH: usize = 16;
    const COUNTER: usize = 56;
    const EXT_START: usize = 64;

    fn state(&self) -> usize {
        0
    }
    fn alphas(&self) -> usize {
        3
    }
    fn messages(&self) -> usize {
        self.alphas() + self.rounds + 1
    }
    fn constants(&self) -> usize {
        self.messages() + 4 * self.rounds
    }
    fn evaluations(&self) -> usize {
        self.constants() + ROUND_CONSTANTS * self.rounds
    }
    fn words(&self) -> usize {
        Self::EXT_START + 4 * (self.evaluations() + 4)
    }
}

/// The Montgomery words of KoalaBear elements or extension elements (sumcheck.rs `field_words`).
fn field_words<T: Copy>(values: &[T]) -> &[u32] {
    const { assert!(std::mem::size_of::<F>() == 4 && std::mem::size_of::<EF>() == 16) };
    assert_eq!(std::mem::size_of::<T>() % 4, 0);
    // SAFETY: T is F or EF (sizes checked), made of u32s in memory, and u32 needs less alignment.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), std::mem::size_of_val(values) / 4)
    }
}

/// The extension element at extension index `index` of the words read back.
fn ext_at(words: &[u32], index: usize) -> EF {
    let at = DeviceRoundsLayout::EXT_START + 4 * index;
    EF::from_base_fn(|i| {
        // SAFETY: F is a repr(transparent) u32 holding the Montgomery form the device wrote.
        unsafe { std::mem::transmute::<u32, F>(words[at + i]) }
    })
}

struct Proof {
    messages: Vec<[EF; 4]>,
    challenges: Vec<EF>,
    evals: [EF; 4],
    stats: Vec<RoundStat>,
}

// ---- the oracle: the same sumcheck on the padded dense polynomials -------------------------------

fn dense_sumcheck(l: &HostLayer, point: &[EF], lambda: EF, claim: EF, fs: Transcript) -> Proof {
    let [mut n0, mut n1, mut d0, mut d1] = l.dense();
    let mut eq = partial_lagrange(point);
    let mut fs = fs;
    let mut messages = Vec::new();
    let mut challenges = Vec::new();
    let mut claim = claim;
    let nodes = [EF::zero(), EF::one(), EF::two(), EF::from_canonical_u16(3)];
    for _ in 0..point.len() {
        let mut g = [EF::zero(); 4];
        for i in 0..eq.len() / 2 {
            for (t, &x) in nodes.iter().enumerate() {
                let at = |v: &[EF]| v[2 * i] + x * (v[2 * i + 1] - v[2 * i]);
                let (a, b, c, d, e) = (at(&n0), at(&n1), at(&d0), at(&d1), at(&eq));
                g[t] += e * (lambda * (a * d + b * c) + c * d);
            }
        }
        let message = interpolate(nodes, g);
        assert_eq!(message[0] + eval(&message, EF::one()), claim, "the oracle's own round check");
        let alpha = fs.next(&message);
        claim = eval(&message, alpha);
        messages.push(message);
        challenges.push(alpha);
        let fold = |v: &mut Vec<EF>| {
            *v = (0..v.len() / 2).map(|i| v[2 * i] + alpha * (v[2 * i + 1] - v[2 * i])).collect();
        };
        fold(&mut n0);
        fold(&mut n1);
        fold(&mut d0);
        fold(&mut d1);
        fold(&mut eq);
    }
    Proof { messages, challenges, evals: [n0[0], n1[0], d0[0], d1[0]], stats: Vec::new() }
}

fn claim_of(l: &HostLayer, point: &[EF], lambda: EF) -> EF {
    let [n0, n1, d0, d1] = l.dense();
    let eq = partial_lagrange(point);
    (0..eq.len()).map(|i| eq[i] * (lambda * (n0[i] * d1[i] + n1[i] * d0[i]) + d0[i] * d1[i])).sum()
}

/// Runs the sumcheck on Metal and on the CPU oracle and checks every message, challenge and
/// opening, and the final claim (`partially_verify_sumcheck_proof` plus the opening check of
/// `bench_materialized_sumcheck`).
fn check_sumcheck(l: &HostLayer, grid: Grid, seed: u64) -> Proof {
    check_sumcheck_with(l, grid, seed, Transcript::Stand(seed), Rounds::Host)
}

/// [`check_sumcheck`] with the given challenger and round mode.
fn check_sumcheck_with(
    l: &HostLayer,
    grid: Grid,
    seed: u64,
    fs: Transcript,
    rounds: Rounds,
) -> Proof {
    let mut rng = Rng(seed);
    let num_variables = (l.num_row_variables + l.num_interaction_variables) as usize;
    let point: Vec<EF> = (0..num_variables).map(|_| rng.ext()).collect();
    let lambda = rng.ext();
    let claim = claim_of(l, &point, lambda);
    let s = Stream::new();
    let got = HostRounds::new(&s, grid, l, &point, lambda, fs.clone(), rounds).run(claim);
    let want = dense_sumcheck(l, &point, lambda, claim, fs);
    let case = format!(
        "heights {:?} rv {} grid {grid:?} rounds {rounds:?}",
        l.heights, l.num_row_variables
    );
    assert_eq!(got.messages.len(), num_variables, "{case}: rounds");
    for (r, (g, w)) in got.messages.iter().zip(&want.messages).enumerate() {
        assert_eq!(g, w, "{case}: first different message at round {r}");
    }
    assert_eq!(got.challenges, want.challenges, "{case}: challenges");
    assert_eq!(got.evals, want.evals, "{case}: component evaluations");
    // The verifier's checks: each message sums to the claim, and the last claim is the opening.
    let mut c = claim;
    for (m, &a) in got.messages.iter().zip(&got.challenges) {
        assert_eq!(m[0] + eval(m, EF::one()), c, "{case}: round sum");
        c = eval(m, a);
    }
    let r: Vec<EF> = got.challenges.iter().rev().copied().collect();
    let eq_eval: EF = point.iter().zip(&r).map(|(&z, &x)| eq1(z, x)).product();
    let [n0, n1, d0, d1] = got.evals;
    assert_eq!(c, eq_eval * (lambda * (n0 * d1 + n1 * d0) + d0 * d1), "{case}: final claim");
    got
}

/// Shapes: the crate tests' row counts (`sumcheck.rs`, `lib.rs`), short columns, a single short
/// column next to a long one, widths that are not powers of two, extra row variables.
const SHAPES: &[(&[u32], Option<u32>)] = &[
    (&[2, 2], None),
    (&[4, 2], None),
    (&[4, 6, 2], None),
    (&[2, 2, 2, 2, 2], Some(4)),
    (&[92, 100, 278, 220, 82, 82], None),
    (&[258, 1026, 256, 64, 1024, 256, 66], None),
    (&[6, 1024, 2, 38], Some(12)),
];

#[test]
fn circuit_layer_sumcheck_matches_the_dense_oracle() {
    for (i, &(heights, rv)) in SHAPES.iter().enumerate() {
        let mut rng = Rng(100 + i as u64);
        let l = HostLayer::random_circuit(&mut rng, heights, rv);
        for grid in [Grid::Production, Grid::Fixed(1), Grid::Fixed(3)] {
            check_sumcheck(&l, grid, 7 + i as u64);
        }
    }
}

#[test]
fn first_layer_sumcheck_matches_the_dense_oracle() {
    for (i, &(heights, rv)) in SHAPES.iter().enumerate() {
        let mut rng = Rng(200 + i as u64);
        let l = HostLayer::random_first(&mut rng, heights, rv);
        for grid in [Grid::Production, Grid::Fixed(1), Grid::Fixed(3)] {
            check_sumcheck(&l, grid, 17 + i as u64);
        }
    }
}

/// A circuit layer with one row variable (two pairs per column, the second padding, as the
/// circuit transitions leave the last circuit layer): round 1 takes
/// `logup_gkr_first_sum_as_poly_circuit_layer` (the eq row has 2 entries), round 2 turns it into
/// an interactions layer with `logup_gkr_fix_and_sum_last_circuit_layer`.
#[test]
fn one_row_variable_circuit_layer_matches_the_dense_oracle() {
    for (i, ncols) in [2usize, 3, 4, 5, 8, 33].into_iter().enumerate() {
        let mut rng = Rng(700 + i as u64);
        let heights = vec![2u32; ncols];
        let mut l = HostLayer::random_circuit(&mut rng, &heights, None);
        l.num_row_variables = 1;
        let h = l.height();
        for c in 0..ncols {
            // The second pair (elements 2 and 3 of the column) is padding.
            for e in [4 * c + 2, 4 * c + 3] {
                l.layer[e] = EF::zero();
                l.layer[2 * h + e] = EF::zero();
                l.layer[4 * h + e] = EF::one();
                l.layer[6 * h + e] = EF::one();
            }
        }
        for grid in [Grid::Production, Grid::Fixed(1), Grid::Fixed(3)] {
            check_sumcheck(&l, grid, 61 + i as u64);
        }
    }
}

/// A 2^17-entry dense layer (2^16 + 2 pairs in the widest column): many blocks, the 512-block
/// cap, and the two-step reduction.
#[test]
fn large_layer_sumcheck_matches_the_dense_oracle() {
    let mut rng = Rng(300);
    let l = HostLayer::random_circuit(&mut rng, &[65538, 3000, 30002, 2, 40000], None);
    check_sumcheck(&l, Grid::Production, 31);
    let f = HostLayer::random_first(&mut rng, &[65538, 3000, 30002, 2, 40000], None);
    check_sumcheck(&f, Grid::Production, 32);
}

/// The two-round fold (lookahead.cu) equals two single folds (`fixAndSumCircuitLayer` twice):
/// the next layer and its colIndex, element by element, including the pads and the trailing
/// colIndex entries (CUDA's claim for logupGkrTwoRoundFixAndSumLayer). (Its round-3 sums leave
/// out the all-padding output pairs that the single fold sums, which the host's eq correction
/// accounts for either way; the whole-sumcheck tests check the messages.)
#[test]
fn two_round_fold_equals_two_single_folds() {
    for (i, &(heights, rv)) in SHAPES.iter().enumerate() {
        let mut rng = Rng(400 + i as u64);
        let l = HostLayer::random_circuit(&mut rng, heights, rv);
        let s = Stream::new();
        let (a1, a2, lambda) = (rng.ext(), rng.ext(), rng.ext());
        let dl = DevLayer::upload(&l, &s);
        let h1 = next_heights(&l.heights);
        let h2 = next_heights(&h1);
        let mid_rows: usize = h1.iter().map(|&h| 2 * h as usize).sum::<usize>().max(2);
        let eq_mid: Vec<EF> = (0..mid_rows.next_power_of_two() * 2).map(|_| rng.ext()).collect();
        let eq_out: Vec<EF> = (0..mid_rows.next_power_of_two()).map(|_| rng.ext()).collect();
        let eq_i: Vec<EF> = (0..l.heights.len().next_power_of_two()).map(|_| rng.ext()).collect();
        let (dmid, dout, dei) =
            (Dev::upload(&eq_mid, &s), Dev::upload(&eq_out, &s), Dev::upload(&eq_i, &s));
        let null = 0u64;
        let fin = ON_HOST;

        // Two single folds.
        let mid = DevLayer::output(h1.clone(), &s, true);
        let p1 = Dev::filled(3, sentinel(), &s);
        let (u1, r_in, r_mid, em, ei) = (p1.addr(), dl.raw(), mid.raw(), dmid.addr(), dei.addr());
        launch(
            kernels::logup_gkr_fix_and_sum_circuit_layer,
            (1, 1),
            BLOCK,
            &[
                arg(&u1),
                arg(&r_in),
                arg(&r_mid),
                arg(&a1),
                arg(&null),
                arg(&em),
                arg(&ei),
                arg(&lambda),
                arg(&fin),
            ],
            SHMEM,
            &s,
        );
        let single = DevLayer::output(h2.clone(), &s, true);
        let p2 = Dev::filled(3, sentinel(), &s);
        let (u2, r_single, eo) = (p2.addr(), single.raw(), dout.addr());
        launch(
            kernels::logup_gkr_fix_and_sum_circuit_layer,
            (1, 1),
            BLOCK,
            &[
                arg(&u2),
                arg(&r_mid),
                arg(&r_single),
                arg(&a2),
                arg(&null),
                arg(&eo),
                arg(&ei),
                arg(&lambda),
                arg(&fin),
            ],
            SHMEM,
            &s,
        );

        // One two-round fold.
        let two = DevLayer::output(h2.clone(), &s, true);
        let p3 = Dev::filled(9, sentinel(), &s);
        let (u3, r_two) = (p3.addr(), two.raw());
        launch(
            kernels::logup_gkr_two_round_fix_and_sum_circuit_layer,
            (3, 1),
            BLOCK,
            &[
                arg(&u3),
                arg(&r_in),
                arg(&r_two),
                arg(&a1),
                arg(&a2),
                arg(&eo),
                arg(&ei),
                arg(&lambda),
            ],
            SHMEM,
            &s,
        );
        let n = 8 * two.height;
        let (want, got) = (single.layer.download(n, EF::zero()), two.layer.download(n, EF::zero()));
        let case = format!("heights {heights:?}");
        assert!(!want.contains(&sentinel()), "{case}: the single folds left an element unwritten");
        assert_eq!(got, want, "{case}: two-round layer");
        let (want_ci, got_ci) =
            (single.col_index.download(two.height, 0u32), two.col_index.download(two.height, 0u32));
        assert!(!want_ci.contains(&u32::MAX), "{case}: unwritten colIndex");
        assert_eq!(got_ci, want_ci, "{case}: two-round colIndex");
    }
}

/// Every output of a whole sumcheck is identical over repeated runs in one process (G-DET within
/// the process; the 20-process runs are in the item note).
#[test]
fn sumcheck_is_identical_across_runs() {
    let mut rng = Rng(500);
    let l = HostLayer::random_circuit(&mut rng, &[258, 1026, 256, 64, 1024, 256, 66], None);
    let first = check_sumcheck(&l, Grid::Production, 41);
    for _ in 0..20 {
        let again = check_sumcheck(&l, Grid::Production, 41);
        assert_eq!(again.messages, first.messages);
        assert_eq!(again.evals, first.evals);
    }
}

/// E-W1b-4: the readback count of every host round. Each round reads back its sums once (the two
/// lookahead rounds share one); the openings are one more. The table goes to stdout for the note.
/// The counters are process-wide, so the count runs in a child process of its own (other tests'
/// threads would add to them).
#[test]
fn readbacks_per_round() {
    let (okay, out) = run_child("child_readbacks_per_round");
    println!("{out}");
    assert!(okay, "child failed:\n{out}");
}

#[test]
#[ignore = "child process of readbacks_per_round"]
fn child_readbacks_per_round() {
    assert!(is_child());
    for (name, heights, first) in [
        ("circuit layer, lookahead", &[92u32, 100, 278, 220, 82, 82][..], false),
        ("first layer, lookahead", &[92, 100, 278, 220, 82, 82][..], true),
        ("circuit layer, no lookahead", &[2, 2], false),
        ("first layer, no lookahead", &[2, 2], true),
        ("large circuit layer", &[65538, 3000, 30002, 2, 40000][..], false),
    ] {
        let mut rng = Rng(600);
        let l = if first {
            HostLayer::random_first(&mut rng, heights, None)
        } else {
            HostLayer::random_circuit(&mut rng, heights, None)
        };
        let proof = check_sumcheck(&l, Grid::Production, 51);
        let rounds = proof.messages.len();
        let total_readbacks: u64 = proof.stats.iter().map(|r| r.readbacks).sum();
        println!(
            "I2b readbacks {name}: {rounds} rounds ({} row + {} interaction variables), \
             {total_readbacks} readbacks",
            l.num_row_variables, l.num_interaction_variables
        );
        for r in &proof.stats {
            println!(
                "I2b round   {:<24} readbacks {} host_waits {} (copy {} stream {} alloc {}) launches \
                 {:>2} counted wait {:>8.1} us wall {:>8.1} us",
                r.what,
                r.readbacks,
                r.host_waits,
                r.copy_waits,
                r.stream_waits,
                r.alloc_waits,
                r.launches,
                r.wait_ns as f64 / 1e3,
                r.wall_ns as f64 / 1e3
            );
        }
        // One readback per message, except that the two lookahead rounds share one, plus one for
        // the openings; never more than one in a round.
        let lookahead = l.num_row_variables > 2;
        let expected = rounds as u64 + 1 - u64::from(lookahead);
        assert_eq!(total_readbacks, expected, "{name}: readbacks");
        assert!(proof.stats.iter().all(|r| r.readbacks == 1), "{name}: {:?}", proof.stats);
        assert!(
            proof.stats.iter().all(|r| r.host_waits - r.debug_waits <= 1),
            "{name}: {:?}",
            proof.stats
        );
    }
    let report = profile::stage_report();
    if std::env::var(profile::PROFILE_ENV).is_ok_and(|v| v == "1") {
        let stage = report.iter().find(|(n, _)| n == "logup_gkr_sumcheck");
        assert!(stage.is_some_and(|(_, c)| c.readbacks > 0), "stage not recorded: {report:?}");
        println!("{}", profile::report());
    }
}

// ---- child processes ---------------------------------------------------------------------------------

fn is_child() -> bool {
    std::env::var("I2B_CHILD").is_ok_and(|v| v == "1")
}

fn run_child(name: &str) -> (bool, String) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1"])
        .env("I2B_CHILD", "1")
        .output()
        .unwrap();
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

/// `logup_gkr_device_rounds()` (read once per process; in child processes): by default 1 on the
/// GPUs where device rounds are validated (`DEVICE_ROUNDS_VERIFIED_CHIPS`, the M5 Max; O2,
/// owner decision E-W6b-11) and
/// 0 (host rounds) elsewhere; `SP1_METAL_GKR_DEVICE_ROUNDS=1` / `=0` override it both ways (I2c's
/// opt-in, O2's opt-out); an unknown value gives host rounds with a message.
#[test]
fn device_rounds_entry_point_default_and_overrides() {
    let name = sp1_gpu_sys::metal::info::device_name().unwrap_or("");
    // Spelled out, not taken from `select_logup_gkr_device_rounds`: the M5 Max defaults to
    // device rounds, every other GPU to host rounds.
    let m5 = name.starts_with("Apple M5 Max") && !name.split_whitespace().any(|w| w == "Ultra");
    let default = if m5 { "1" } else { "0" }.to_string();
    for (value, want) in [
        (None, default.as_str()),
        (Some("auto"), default.as_str()),
        (Some("0"), "0"),
        (Some("true"), "0"),
        (Some("1"), "1"),
    ] {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "child_entry_point", "--ignored", "--nocapture", "--test-threads=1"])
            .env("I2B_CHILD", "1");
        match value {
            Some(v) => cmd.env(sp1_gpu_sys::metal::entry::LOGUP_GKR_DEVICE_ROUNDS_ENV, v),
            None => cmd.env_remove(sp1_gpu_sys::metal::entry::LOGUP_GKR_DEVICE_ROUNDS_ENV),
        };
        let out = cmd.output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{text}{err}");
        assert!(
            text.contains(&format!("I2c logup_gkr_device_rounds = {want}")),
            "{value:?}: {text}"
        );
        if value == Some("true") {
            assert!(err.contains("using host rounds"), "{err}");
        }
    }
    println!("O2: {name:?} defaults to logup_gkr_device_rounds = {default}");
}

#[test]
#[ignore = "child process of device_rounds_entry_point_default_and_overrides"]
fn child_entry_point() {
    assert!(is_child());
    // SAFETY: takes nothing.
    let v = unsafe { kernels::logup_gkr_device_rounds() };
    // SAFETY: takes nothing; the value is read once per process.
    assert_eq!(unsafe { kernels::logup_gkr_device_rounds() }, v);
    println!("I2c logup_gkr_device_rounds = {v}");
}

/// A fix-and-sum launch asked to finalize its round on the device (a non-null
/// `GkrRoundFinalize::counter`) without a device challenge (`alphaDev` null, which the prover
/// never sends) fails the request with the kernel's name and FAULT_TRAP instead of writing
/// through a null pointer (positive control of the fault path). In a child process: the fault is
/// a sticky device error.
#[test]
fn device_round_without_a_device_challenge_traps() {
    let (okay, out) = run_child("child_device_round_without_challenge");
    assert!(okay, "child failed:\n{out}");
}

#[test]
#[ignore = "child process of device_round_without_a_device_challenge_traps"]
fn child_device_round_without_challenge() {
    assert!(is_child());
    let s = Stream::new();
    let input: Vec<EF> = (0..16).map(EF::from_canonical_u32).collect();
    let (din, dout, deq) =
        (Dev::upload(&input, &s), Dev::filled(8, sentinel(), &s), Dev::upload(&input, &s));
    let counter = Dev::upload(&[0u32; 4], &s);
    let partials = Dev::filled(3, sentinel(), &s);
    let mut fin = ON_HOST;
    fin.0[7] = counter.addr();
    let (u, i, o, alpha, null, h, oh, e, lambda) = (
        partials.addr(),
        din.addr(),
        dout.addr(),
        EF::two(),
        0u64,
        4u64,
        2u64,
        deq.at::<EF>(0),
        EF::one(),
    );
    let mut args = [
        arg(&u),
        arg(&i),
        arg(&o),
        arg(&alpha),
        arg(&null),
        arg(&h),
        arg(&oh),
        arg(&e),
        arg(&lambda),
        arg(&fin),
    ];
    // SAFETY: the arguments are locals that outlive the call; the pointers are device memory.
    let launched = unsafe {
        cuda_launch_kernel(
            kernels::logup_gkr_fix_and_sum_interactions_layer(),
            Dim3::new(1, 1, 1),
            Dim3::new(BLOCK as u32, 1, 1),
            args.as_mut_ptr(),
            SHMEM,
            s.0,
        )
    };
    // With SP1_METAL_DEBUG=1 the launch itself returns the fault (it waits); otherwise the
    // stream's synchronize does.
    let e = if launched == status::SUCCESS {
        // SAFETY: a live stream.
        message_of(unsafe { cuda_stream_synchronize(s.0) })
    } else {
        message_of(launched)
    }
    .expect("the request must fail");
    println!("I2c trap: {e}");
    assert!(e.contains("logup_gkr_fix_and_sum_interactions_layer"), "{e}");
    assert!(e.contains("0x2") && !e.contains("0x100"), "{e}");
    sp1_gpu_sys::metal::stream::clear_device_error();
    std::mem::forget(s);
    std::mem::forget((din, dout, deq, counter, partials));
}

/// I2c fix round 1: each fix-and-sum kernel is two pipelines. The getter's (host rounds) is I2b's
/// kernel without static threadgroup memory; `<name>_device_round` carries the finalize (16 B
/// since SB1); the launch path picks the device-round one exactly when the finalize's counter is
/// non-null.
#[test]
fn device_round_variants_are_separate_pipelines() {
    use sp1_gpu_sys::metal::gkr_device_rounds::{
        device_round_variant, variants, DEVICE_ROUND_STATIC_TG_BYTES, KERNEL_NAMES,
    };
    use sp1_gpu_sys::metal::kernels::KERNELS;
    let cache = sp1_gpu_sys::metal::pso::global().unwrap();
    for (v, name) in variants().iter().zip(KERNEL_NAMES) {
        let host = &KERNELS[v.host_id];
        assert_eq!(host.name, name);
        assert_eq!(v.desc.name, format!("{name}_device_round"));
        assert_eq!(v.desc.args, host.args, "{name}: same arguments");
        assert_eq!(v.finalize_arg, host.args.len() - 1);
        assert_eq!((v.desc.max_tg, v.desc.simd32), (host.max_tg, host.simd32));
        let hp = cache.get(name).unwrap();
        let dp = v.pipeline().ok().expect("the device-round pipeline");
        println!(
            "I2c pipelines {name}: host static_tg {} max_threads {} | device static_tg {} \
             max_threads {}",
            hp.static_threadgroup_memory_length,
            hp.max_total_threads_per_threadgroup,
            dp.static_threadgroup_memory_length,
            dp.max_total_threads_per_threadgroup
        );
        assert_eq!(hp.static_threadgroup_memory_length, 0, "{name}: host variant has no finalize");
        assert_eq!(host.static_tg_bytes, 0);
        // 16 (the one-word "last threadgroup" flag rounded up to 16 bytes; SB1 moved the warp
        // challenger's state out of threadgroup memory); with MTL_SHADER_VALIDATION=1 the pipeline
        // may report the unrounded 4.
        let dp_tg = dp.static_threadgroup_memory_length;
        assert!((4..=DEVICE_ROUND_STATIC_TG_BYTES).contains(&dp_tg), "{name}: {dp_tg}");
        assert_eq!(v.desc.static_tg_bytes, DEVICE_ROUND_STATIC_TG_BYTES);
        assert_eq!(hp.max_total_threads_per_threadgroup, 1024);
        assert_eq!(dp.max_total_threads_per_threadgroup, 1024);

        // The selection: only the counter word (the 8th) of the last argument matters.
        let mut fin = Finalize([1, 2, 3, 4, 5, 6, 7, 0]);
        let mut args = vec![std::ptr::null_mut::<c_void>(); host.args.len()];
        args[v.finalize_arg] = arg(&fin);
        // SAFETY: the finalize argument points at a live 64-byte Finalize.
        assert!(unsafe { device_round_variant(v.host_id, args.as_ptr()) }.is_none());
        fin.0[7] = 0x1000;
        args[v.finalize_arg] = arg(&fin);
        // SAFETY: as above.
        let (desc, _) = unsafe { device_round_variant(v.host_id, args.as_ptr()) }
            .unwrap()
            .ok()
            .expect("pipeline");
        assert!(std::ptr::eq(desc, &v.desc));
    }
    // Any other kernel: never redirected (its arguments are not read).
    let other =
        KERNELS.iter().position(|d| d.name == "logup_gkr_two_round_fix_and_sum_circuit_layer");
    // SAFETY: the arguments are not read for a kernel without a device-round variant.
    assert!(unsafe { device_round_variant(other.unwrap(), std::ptr::null()) }.is_none());
}

/// The host-round pipeline dispatched directly (bypassing the launch path's redirect) with a
/// non-null counter raises I2b's FAULT_DEVICE_ROUNDS (0x100) instead of leaving the round
/// unfinalized: positive control of the host variant's guard. In a child process (sticky fault).
#[test]
fn host_round_variant_with_a_counter_faults() {
    let (okay, out) = run_child("child_host_round_variant_with_a_counter");
    assert!(okay, "child failed:\n{out}");
}

#[test]
#[ignore = "child process of host_round_variant_with_a_counter_faults"]
fn child_host_round_variant_with_a_counter() {
    use sp1_gpu_sys::metal::kernels::KERNELS;
    assert!(is_child());
    let s = Stream::new();
    let input: Vec<EF> = (0..16).map(EF::from_canonical_u32).collect();
    let (din, dout, deq) =
        (Dev::upload(&input, &s), Dev::filled(8, sentinel(), &s), Dev::upload(&input, &s));
    let counter = Dev::upload(&[0u32; 4], &s);
    let alpha_dev = Dev::upload(&[EF::two(), EF::zero()], &s);
    let partials = Dev::filled(3, sentinel(), &s);
    let mut fin = ON_HOST;
    fin.0[7] = counter.addr();
    let (u, i, o, alpha, adev, h, oh, e, lambda) = (
        partials.addr(),
        din.addr(),
        dout.addr(),
        EF::two(),
        alpha_dev.addr(),
        4u64,
        2u64,
        deq.at::<EF>(0),
        EF::one(),
    );
    let args = [
        arg(&u),
        arg(&i),
        arg(&o),
        arg(&alpha),
        arg(&adev),
        arg(&h),
        arg(&oh),
        arg(&e),
        arg(&lambda),
        arg(&fin),
    ];
    let name = "logup_gkr_fix_and_sum_interactions_layer";
    let desc = KERNELS.iter().find(|d| d.name == name).unwrap();
    let pipeline = sp1_gpu_sys::metal::pso::global().unwrap().get(name).unwrap();
    // SAFETY: a live stream handle.
    let stream = unsafe { sp1_gpu_sys::metal::stream::stream_from_handle(s.0) };
    // SAFETY: the arguments are locals that outlive the call; the pointers are device memory.
    let launched = unsafe {
        sp1_gpu_sys::metal::launch::launch_pipeline(
            desc,
            &pipeline,
            Dim3::new(1, 1, 1),
            Dim3::new(BLOCK as u32, 1, 1),
            args.as_ptr(),
            SHMEM,
            &stream,
        )
    };
    let e = match launched {
        Ok(()) => message_of(unsafe { cuda_stream_synchronize(s.0) }),
        Err(err) => message_of(err),
    }
    .expect("the request must fail");
    println!("I2c host-variant guard: {e}");
    assert!(e.contains(name) && !e.contains("_device_round"), "{e}");
    assert!(e.contains("0x100"), "{e}");
    sp1_gpu_sys::metal::stream::clear_device_error();
    std::mem::forget(s);
    std::mem::forget((din, dout, deq, counter, alpha_dev, partials));
}

// ---- device rounds (I2c) ----------------------------------------------------------------------------

/// Runs the sumcheck with the duplex challenger on host rounds and on device rounds; both must
/// equal the dense oracle (checked by `check_sumcheck_with`) and each other, message for message.
/// Returns whether the device path was taken (at least `DEVICE_ROUNDS_MIN` remaining rounds).
fn check_device_rounds(l: &HostLayer, grid: Grid, seed: u64) -> bool {
    let host = check_sumcheck_with(l, grid, seed, Transcript::duplex(seed), Rounds::Host);
    let device = check_sumcheck_with(l, grid, seed, Transcript::duplex(seed), Rounds::Device);
    let fused = check_sumcheck_with(l, grid, seed, Transcript::duplex(seed), Rounds::Fused);
    let case = format!("heights {:?} rv {} grid {grid:?}", l.heights, l.num_row_variables);
    assert_eq!(device.messages, host.messages, "{case}: messages");
    assert_eq!(device.challenges, host.challenges, "{case}: challenges");
    assert_eq!(device.evals, host.evals, "{case}: evaluations");
    assert_eq!(fused.messages, host.messages, "{case}: fused messages");
    assert_eq!(fused.challenges, host.challenges, "{case}: fused challenges");
    assert_eq!(fused.evals, host.evals, "{case}: fused evaluations");
    // (The readback count of the device rounds is checked in a child process,
    // `readbacks_per_device_round`: the counters are process-wide.)
    device.stats.iter().any(|r| r.what == "device rounds and openings")
}

const DEVICE_GRIDS: [Grid; 5] =
    [Grid::Production, Grid::Fixed(1), Grid::Fixed(2), Grid::Fixed(3), Grid::Fixed(512)];

#[test]
fn device_rounds_circuit_layers_match_host_rounds() {
    let mut on_device = 0;
    for (i, &(heights, rv)) in SHAPES.iter().enumerate() {
        let mut rng = Rng(1100 + i as u64);
        let l = HostLayer::random_circuit(&mut rng, heights, rv);
        for grid in DEVICE_GRIDS {
            on_device += usize::from(check_device_rounds(&l, grid, 1107 + i as u64));
        }
    }
    // Every shape but [2, 2] (3 variables, 2 remaining rounds) and [4, 2] runs on the device.
    assert!(on_device >= 5 * DEVICE_GRIDS.len(), "{on_device}");
    // ... and its interactions-layer rounds in one threadgroup in the fused mode (O5).
    let fused = FUSED_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
    assert!(fused >= on_device, "fused launches {fused} for {on_device} device-round cases");
}

#[test]
fn device_rounds_first_layers_match_host_rounds() {
    let mut on_device = 0;
    for (i, &(heights, rv)) in SHAPES.iter().enumerate() {
        let mut rng = Rng(1200 + i as u64);
        let l = HostLayer::random_first(&mut rng, heights, rv);
        for grid in DEVICE_GRIDS {
            on_device += usize::from(check_device_rounds(&l, grid, 1217 + i as u64));
        }
    }
    assert!(on_device >= 5 * DEVICE_GRIDS.len(), "{on_device}");
}

/// Circuit layers of one row variable: the first device round is the transition into the
/// interactions layer (`consts[2]` = 1: eq adjustment = padding, padding = 1).
#[test]
fn device_rounds_one_row_variable_transition_matches_host_rounds() {
    for (i, ncols) in [5usize, 8, 33, 64].into_iter().enumerate() {
        let mut rng = Rng(1300 + i as u64);
        let heights = vec![2u32; ncols];
        let mut l = HostLayer::random_circuit(&mut rng, &heights, None);
        l.num_row_variables = 1;
        let h = l.height();
        for c in 0..ncols {
            for e in [4 * c + 2, 4 * c + 3] {
                l.layer[e] = EF::zero();
                l.layer[2 * h + e] = EF::zero();
                l.layer[4 * h + e] = EF::one();
                l.layer[6 * h + e] = EF::one();
            }
        }
        for grid in DEVICE_GRIDS {
            assert!(check_device_rounds(&l, grid, 1361 + i as u64), "ncols {ncols}");
        }
    }
}

/// The 138,542-pair layer (18 + 3 variables): 512-threadgroup launches in the first device
/// rounds.
#[test]
fn device_rounds_large_layer_matches_host_rounds() {
    let mut rng = Rng(1400);
    let l = HostLayer::random_circuit(&mut rng, &[65538, 3000, 30002, 2, 40000], None);
    assert!(check_device_rounds(&l, Grid::Production, 1431));
    let f = HostLayer::random_first(&mut rng, &[65538, 3000, 30002, 2, 40000], None);
    assert!(check_device_rounds(&f, Grid::Production, 1432));
}

/// G-DET within the process: 20 device-round sumchecks of one layer are identical (and equal
/// the host rounds and the oracle each time); `SP1_I2C_DET_REPEATS` raises the count for the
/// stress run of the note.
#[test]
fn device_rounds_are_identical_across_runs() {
    let repeats: usize =
        std::env::var("SP1_I2C_DET_REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let mut rng = Rng(1500);
    let l = HostLayer::random_circuit(&mut rng, &[258, 1026, 256, 64, 1024, 256, 66], None);
    let mut rng = Rng(1501);
    let point: Vec<EF> = (0..(l.num_row_variables + l.num_interaction_variables) as usize)
        .map(|_| rng.ext())
        .collect();
    let lambda = rng.ext();
    let claim = claim_of(&l, &point, lambda);
    let want = dense_sumcheck(&l, &point, lambda, claim, Transcript::duplex(1501));
    let s = Stream::new();
    for run in 0..repeats {
        for grid in [Grid::Production, Grid::Fixed(512)] {
            for mode in [Rounds::Device, Rounds::Fused] {
                let got =
                    HostRounds::new(&s, grid, &l, &point, lambda, Transcript::duplex(1501), mode)
                        .run(claim);
                assert_eq!(got.messages, want.messages, "run {run} {grid:?} {mode:?}");
                assert_eq!(got.challenges, want.challenges, "run {run} {grid:?} {mode:?}");
                assert_eq!(got.evals, want.evals, "run {run} {grid:?} {mode:?}");
            }
        }
    }
}

/// E-W1b-4 for the device rounds: a layer's device rounds and openings read back once and wait
/// once, where host rounds read back once per round. In a child process (the counters are
/// process-wide); the table goes to stdout for the note.
#[test]
fn readbacks_per_device_round() {
    let (okay, out) = run_child("child_readbacks_per_device_round");
    println!("{out}");
    assert!(okay, "child failed:\n{out}");
}

#[test]
#[ignore = "child process of readbacks_per_device_round"]
fn child_readbacks_per_device_round() {
    assert!(is_child());
    for (name, heights, first) in [
        ("circuit layer, lookahead", &[92u32, 100, 278, 220, 82, 82][..], false),
        ("first layer, lookahead", &[92, 100, 278, 220, 82, 82][..], true),
        ("circuit layer, no lookahead", &[4, 6, 2][..], false),
        ("large circuit layer", &[65538, 3000, 30002, 2, 40000][..], false),
    ] {
        let mut rng = Rng(1700);
        let l = if first {
            HostLayer::random_first(&mut rng, heights, None)
        } else {
            HostLayer::random_circuit(&mut rng, heights, None)
        };
        for rounds in [Rounds::Host, Rounds::Device] {
            let proof =
                check_sumcheck_with(&l, Grid::Production, 1751, Transcript::duplex(1751), rounds);
            let readbacks: u64 = proof.stats.iter().map(|r| r.readbacks).sum();
            let waits: u64 = proof.stats.iter().map(|r| r.host_waits - r.debug_waits).sum();
            println!(
                "I2c readbacks {name} {rounds:?}: {} rounds, {readbacks} readbacks, {waits} host waits",
                proof.messages.len()
            );
            if rounds == Rounds::Device {
                let r = proof.stats.last().unwrap();
                assert_eq!(r.what, "device rounds and openings", "{name}");
                println!(
                    "I2c device block {name}: readbacks {} host_waits {} launches {} counted wait \
                     {:.1} us wall {:.1} us",
                    r.readbacks,
                    r.host_waits - r.debug_waits,
                    r.launches,
                    r.wait_ns as f64 / 1e3,
                    r.wall_ns as f64 / 1e3
                );
                assert_eq!(r.readbacks, 1, "{name}: {r:?}");
                assert!(r.host_waits - r.debug_waits <= 1, "{name}: {r:?}");
            }
        }
    }
}

/// The measured win (for the note; `--ignored`, in its own process, nothing else on the GPU):
/// whole sumchecks of circuit layers of 2^8 .. 2^20 pairs, host rounds and device rounds
/// interleaved, median wall time and the host waits and readbacks of each.
#[test]
#[ignore = "measurement for the item note"]
fn device_rounds_win() {
    let reps: usize =
        std::env::var("SP1_I2C_WIN_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
    let s = Stream::new();
    for log_pairs in [8u32, 12, 16, 18, 20] {
        // Eight columns of 2^log_pairs / 8 pairs each (3 interaction variables).
        let heights = vec![1u32 << (log_pairs - 3); 8];
        let mut rng = Rng(1600 + u64::from(log_pairs));
        let l = HostLayer::random_circuit(&mut rng, &heights, None);
        let point: Vec<EF> = (0..(l.num_row_variables + l.num_interaction_variables) as usize)
            .map(|_| rng.ext())
            .collect();
        let lambda = rng.ext();
        let claim = rng.ext();
        // `SP1_I2C_WIN_MODES=host` times host rounds only (the A/B of the kernels' host-round
        // cost against a build without the device finalize).
        let host_only = std::env::var("SP1_I2C_WIN_MODES").is_ok_and(|v| v == "host");
        let mut results: Vec<(Rounds, Vec<f64>, u64, u64)> = Vec::new();
        for mode in [Rounds::Host, Rounds::Device] {
            if mode == Rounds::Device && host_only {
                continue;
            }
            results.push((mode, Vec::new(), 0, 0));
        }
        let mut reference: Option<Vec<[EF; 4]>> = None;
        for rep in 0..reps + 1 {
            for (mode, times, waits, readbacks) in results.iter_mut() {
                let t = Instant::now();
                let proof = HostRounds::new(
                    &s,
                    Grid::Production,
                    &l,
                    &point,
                    lambda,
                    Transcript::duplex(7),
                    *mode,
                )
                .run(claim);
                let wall = t.elapsed().as_secs_f64() * 1e3;
                // The claim is random, so the messages are not a valid proof; both modes must
                // still produce the same ones.
                match &reference {
                    None => reference = Some(proof.messages.clone()),
                    Some(r) => assert_eq!(&proof.messages, r, "{mode:?}"),
                }
                if rep == 0 {
                    continue; // warm-up (pipelines, allocator)
                }
                times.push(wall);
                *waits = proof.stats.iter().map(|r| r.host_waits - r.debug_waits).sum();
                *readbacks = proof.stats.iter().map(|r| r.readbacks).sum();
            }
        }
        for (mode, times, waits, readbacks) in results.iter_mut() {
            times.sort_by(f64::total_cmp);
            println!(
                "I2c win 2^{log_pairs} pairs ({} rounds): {mode:?} median {:.3} ms (min {:.3}, \
                 max {:.3}, n {}) host_waits {waits} readbacks {readbacks}",
                point.len(),
                times[times.len() / 2],
                times[0],
                times[times.len() - 1],
                times.len()
            );
        }
    }
}

// ---- G-MEM -----------------------------------------------------------------------------------------

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    fn getpid() -> i32;
}

/// (ri_phys_footprint, ri_lifetime_max_phys_footprint) of `rusage_info_v4`.
fn phys_footprint() -> (u64, u64) {
    let mut buf = [0u64; 64];
    // SAFETY: RUSAGE_INFO_V4 (4) fills a rusage_info_v4 (37 words) into a 64-word buffer.
    let rc = unsafe { proc_pid_rusage(getpid(), 4, buf.as_mut_ptr()) };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (buf[9], buf[30])
}

/// Peak GPU-resident bytes (the allocator's) and phys_footprint, for the note (G-MEM). Runs last
/// in the alphabetical order of a single-threaded run.
#[test]
fn zz_memory_report() {
    let stats = sp1_gpu_sys::metal::alloc::stats();
    let (now, peak) = phys_footprint();
    println!(
        "I2b G-MEM suite: peak allocator GPU-resident {} B, peak device allocated {} B, \
         phys_footprint {now} B (lifetime max {peak} B)",
        stats.peak_resident_bytes, stats.peak_device_allocated_bytes
    );
}

// ---- kernel times (I2c fix round 1; from the review-perf-r1 reviewer's measurement) -----------------

/// GPU time per launch (timing events around back-to-back launches) of the circuit and
/// interactions fix-and-sum kernels, host rounds and (`SP1_I2C_KERNEL_DEVICE=1`) device rounds, at
/// production grids: the host-round cost of the device-round code and the device finalize's tail.
mod kernel_times {
    use super::*;
    use sp1_gpu_sys::runtime::{
        cuda_event_create_timing, cuda_event_destroy, cuda_event_elapsed_time, cuda_event_record,
        cuda_event_synchronize, CudaEventHandle,
    };

    fn event() -> CudaEventHandle {
        let mut e = std::mem::MaybeUninit::<CudaEventHandle>::uninit();
        ok(unsafe { cuda_event_create_timing(e.as_mut_ptr()) });
        unsafe { e.assume_init() }
    }

    fn gpu_ms(s: &Stream, n: usize, mut f: impl FnMut()) -> f64 {
        let (a, b) = (event(), event());
        ok(unsafe { cuda_event_record(a, s.0) });
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            f();
        }
        let cpu = t0.elapsed();
        ok(unsafe { cuda_event_record(b, s.0) });
        if std::env::var("SP1_O5_CPU").is_ok() {
            println!("O5 cpu enqueue {:.4} ms/launch", cpu.as_secs_f64() * 1e3 / n as f64);
        }
        ok(unsafe { cuda_event_synchronize(b) });
        let mut ms = 0f32;
        ok(unsafe { cuda_event_elapsed_time(&mut ms, a, b) });
        ok(unsafe { cuda_event_destroy(a) });
        ok(unsafe { cuda_event_destroy(b) });
        f64::from(ms) / n as f64
    }

    /// Finalize buffers for device-mode launches: consts(7) state(3) coefficients(4) alpha(2)
    /// as ext, the challenger (16+16+16 words + 2 u64) and the counter.
    struct Fin {
        consts: Dev,
        state: Dev,
        coeffs: Dev,
        alpha: Dev,
        chal: Dev,
        counter: Dev,
    }

    impl Fin {
        fn new(rng: &mut Rng, s: &Stream) -> Self {
            let consts: Vec<EF> = (0..7).map(|_| rng.ext()).collect();
            let state: Vec<EF> = (0..3).map(|_| rng.ext()).collect();
            let alpha: Vec<EF> = (0..2).map(|_| rng.ext()).collect();
            let mut consts = consts;
            consts[2] = EF::zero();
            Self {
                consts: Dev::upload(&consts, s),
                state: Dev::upload(&state, s),
                coeffs: Dev::filled(4, EF::zero(), s),
                alpha: Dev::upload(&alpha, s),
                chal: Dev::filled(64, 0u32, s),
                counter: Dev::filled(4, 0u32, s),
            }
        }
        fn raw(&self) -> Finalize {
            let c = self.chal.addr();
            Finalize([
                self.consts.addr(),
                self.state.addr(),
                self.coeffs.addr(),
                c,
                c + 64,
                c + 192,
                c + 128,
                self.counter.addr(),
            ])
        }
    }

    /// O5: GPU time of one `logup_gkr_interactions_rounds` launch (all the rounds of an
    /// interactions layer of `2^log` values and the last fix), against the per-round launches it
    /// replaces (`SP1_O5_LOGS`, default 4,7,10,13).
    #[test]
    #[ignore = "measurement: run with --ignored --nocapture"]
    fn interactions_rounds_kernel_times() {
        let reps: usize =
            std::env::var("SP1_I2C_KERNEL_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
        let logs: Vec<usize> = std::env::var("SP1_O5_LOGS")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![4, 7, 10, 13]);
        let s = Stream::new();
        for log in logs {
            let mut rng = Rng(500 + log as u64);
            let height = 1usize << log;
            let rounds = log - 1;
            let guts: Vec<EF> = (0..4 * height).map(|_| rng.ext()).collect();
            let eq: Vec<EF> = (0..height).map(|_| rng.ext()).collect();
            let consts: Vec<EF> = (0..ROUND_CONSTANTS * rounds)
                .map(|i| if i % ROUND_CONSTANTS == 2 { EF::zero() } else { rng.ext() })
                .collect();
            let state: Vec<EF> = (0..3).map(|_| rng.ext()).collect();
            let alphas: Vec<EF> = (0..rounds + 1).map(|_| rng.ext()).collect();
            let (g, e, c, st, al) = (
                Dev::upload(&guts, &s),
                Dev::upload(&eq, &s),
                Dev::upload(&consts, &s),
                Dev::upload(&state, &s),
                Dev::upload(&alphas, &s),
            );
            let coeffs = Dev::filled(4 * rounds, EF::zero(), &s);
            let chal = Dev::filled(64, 0u32, &s);
            let layers = Dev::alloc(2 * 4 * height.div_ceil(2) * 16, &s);
            let eqs = Dev::alloc(2 * height.div_ceil(2) * 16, &s);
            let partials = Dev::alloc(3 * 16, &s);
            let out = Dev::alloc(4 * 16, &s);
            let ch = chal.addr();
            let fin =
                Finalize([c.addr(), st.addr(), coeffs.addr(), ch, ch + 64, ch + 192, ch + 128, 0]);
            let lambda = rng.ext();
            let (ga, la, oa, ea, esa, pa, ala) = (
                g.addr(),
                layers.addr(),
                out.addr(),
                e.addr(),
                eqs.addr(),
                partials.addr(),
                al.addr(),
            );
            let (h, eh, r) = (height as u64, height as u64, rounds as u64);
            let fused = || {
                launch(
                    sp1_gpu_sys::logup_gkr::logup_gkr_interactions_rounds,
                    (1, 1),
                    BLOCK,
                    &[
                        arg(&ga),
                        arg(&la),
                        arg(&oa),
                        arg(&ea),
                        arg(&esa),
                        arg(&pa),
                        arg(&ala),
                        arg(&h),
                        arg(&eh),
                        arg(&r),
                        arg(&lambda),
                        arg(&fin),
                    ],
                    SHMEM,
                    &s,
                );
            };
            gpu_ms(&s, 5, fused);
            let mut t: Vec<f64> = (0..7).map(|_| gpu_ms(&s, reps, fused)).collect();
            t.sort_by(f64::total_cmp);
            println!(
                "O5 interactions_rounds 2^{log} ({rounds} rounds): med {:.4} min {:.4} ms/launch, {:.1} us/round",
                t[3],
                t[0],
                1e3 * t[3] / rounds as f64
            );
        }
    }

    #[test]
    #[ignore = "measurement: run with --ignored --nocapture"]
    fn fix_and_sum_kernel_times() {
        let reps: usize =
            std::env::var("SP1_I2C_KERNEL_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
        let s = Stream::new();
        let cache = sp1_gpu_sys::metal::pso::global().unwrap();
        for name in [
            "logup_gkr_fix_and_sum_circuit_layer",
            "logup_gkr_fix_and_sum_last_circuit_layer",
            "logup_gkr_fix_and_sum_interactions_layer",
        ] {
            let p = cache.get(name).unwrap();
            println!(
                "I2c PSO {name}: maxTotalThreads {} width {} static_tg {} create {:?} {:?}",
                p.max_total_threads_per_threadgroup,
                p.thread_execution_width,
                p.static_threadgroup_memory_length,
                p.create_time,
                p.source
            );
        }
        let device_too = std::env::var("SP1_I2C_KERNEL_DEVICE").is_ok_and(|v| v == "1");
        // `SP1_I2C_KERNEL_LOGS=4,8,12` picks the sizes (log2 pairs, at least 4; default 12,16,18,20).
        let logs: Vec<u32> = std::env::var("SP1_I2C_KERNEL_LOGS")
            .ok()
            .map(|v| {
                v.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&x| x >= 4).collect()
            })
            .unwrap_or_else(|| vec![12, 16, 18, 20]);
        for log_pairs in logs {
            let mut rng = Rng(77 + u64::from(log_pairs));
            let heights = vec![1u32 << (log_pairs - 3); 8];
            let l = HostLayer::random_circuit(&mut rng, &heights, None);
            let iv = l.num_interaction_variables as usize;
            let nv = (l.num_row_variables + l.num_interaction_variables) as usize;
            let point: Vec<EF> = (0..nv).map(|_| rng.ext()).collect();
            let (ip, rp) = point.split_at(iv);
            let eq_i = partial_lagrange(ip);
            let eq_r = partial_lagrange(rp);
            let er = Dev::upload(&eq_r, &s);
            let ei = Dev::upload(&eq_i, &s);
            let lambda = rng.ext();
            let alpha = rng.ext();
            let dl = DevLayer::upload(&l, &s);
            let out = DevLayer::output(next_heights(&l.heights), &s, false);
            let height = dl.height;
            let grid = Grid::Production.pick(height >> 1, height.div_ceil(BLOCK).div_ceil(STRIDE));
            let partials = HostRounds::partials(3, grid, &s);
            let fin_dev = Fin::new(&mut rng, &s);
            // Interactions layer of the same number of pairs: [4, height] with height = pairs.
            let ih = 1usize << log_pairs;
            let guts: Vec<EF> = (0..4 * ih).map(|_| rng.ext()).collect();
            let guts = Dev::upload(&guts, &s);
            let ioh = ih.div_ceil(2);
            let iout = Dev::alloc(4 * ioh * 16, &s);
            let igrid = Grid::Production.pick(ioh.div_ceil(2), ih.div_ceil(BLOCK).div_ceil(STRIDE));
            let ipartials = HostRounds::partials(3, igrid, &s);
            s.sync();
            let circuit = |fin: &Finalize, adev: u64| {
                let (u, raw, outraw, erp, eip) =
                    (partials.addr(), dl.raw(), out.raw(), er.addr(), ei.addr());
                launch(
                    kernels::logup_gkr_fix_and_sum_circuit_layer,
                    (grid, 1),
                    BLOCK,
                    &[
                        arg(&u),
                        arg(&raw),
                        arg(&outraw),
                        arg(&alpha),
                        arg(&adev),
                        arg(&erp),
                        arg(&eip),
                        arg(&lambda),
                        arg(fin),
                    ],
                    SHMEM,
                    &s,
                );
            };
            let inter = |fin: &Finalize, adev: u64| {
                let (u, g, o, h, oh, eip) =
                    (ipartials.addr(), guts.addr(), iout.addr(), ih as u64, ioh as u64, ei.addr());
                launch(
                    kernels::logup_gkr_fix_and_sum_interactions_layer,
                    (igrid, 1),
                    BLOCK,
                    &[
                        arg(&u),
                        arg(&g),
                        arg(&o),
                        arg(&alpha),
                        arg(&adev),
                        arg(&h),
                        arg(&oh),
                        arg(&eip),
                        arg(&lambda),
                        arg(fin),
                    ],
                    SHMEM,
                    &s,
                );
            };
            // warm-up
            gpu_ms(&s, 5, || circuit(&ON_HOST, 0));
            gpu_ms(&s, 5, || inter(&ON_HOST, 0));
            let fd = fin_dev.raw();
            let adev = fin_dev.alpha.addr();
            if device_too {
                gpu_ms(&s, 5, || circuit(&fd, adev));
                gpu_ms(&s, 5, || inter(&fd, adev));
            }
            let mut ch = Vec::new();
            let mut ihs = Vec::new();
            let mut cd = Vec::new();
            let mut idv = Vec::new();
            for _ in 0..7 {
                ch.push(gpu_ms(&s, reps, || circuit(&ON_HOST, 0)));
                ihs.push(gpu_ms(&s, reps, || inter(&ON_HOST, 0)));
                if device_too {
                    cd.push(gpu_ms(&s, reps, || circuit(&fd, adev)));
                    idv.push(gpu_ms(&s, reps, || inter(&fd, adev)));
                }
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                if v.is_empty() {
                    (0.0, 0.0)
                } else {
                    (v[v.len() / 2], v[0])
                }
            };
            let (a, b, c, d) = (med(&mut ch), med(&mut ihs), med(&mut cd), med(&mut idv));
            println!(
                "I2c kernel 2^{log_pairs} grid {grid}/{igrid}: circuit host med {:.4} min {:.4} | \
                 circuit device med {:.4} min {:.4} | inter host med {:.4} min {:.4} | \
                 inter device med {:.4} min {:.4} ms/launch",
                a.0, a.1, c.0, c.1, b.0, b.1, d.0, d.1
            );
            if device_too {
                let cnt = fin_dev.counter.download(1, 7u32);
                assert_eq!(cnt[0], 0, "counter reset");
            }
        }
    }
}
