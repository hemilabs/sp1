//! I2a: bit-exactness of the LogUp-GKR circuit-generation kernels (`metal/kernels/logup_gkr.metal`)
//! against CPU models of the CUDA kernels (`sys/lib/logup_gkr/{execution,first_layer,round,
//! tracegen}.cu`), written with Plonky3's KoalaBear (`SP1Field`) and its degree-4 extension.
//!
//! Every kernel runs through the production path: its getter, `cuda_launch_kernel` (table lookup,
//! pipeline from the embedded `sp1_gpu.metallib`, parameter packing of the callers' `#[repr(C)]`
//! raw structs), memory from `cuda_malloc` and copies through the C ABI. Launch shapes are the
//! Rust callers' (`logup_gkr/src/{tracegen,execution,sumcheck}.rs`: 256-thread blocks, their
//! grids) plus small grids that exercise the grid-stride loops and non-power-of-two SIMD-group
//! counts in the block reductions. Every output buffer is compared whole (pre-filled with a
//! sentinel on both sides, so a stray or missing write shows), and the first difference is
//! reported.
//!
//! Two checks do not depend on the index model: `circuit_preserves_the_fraction_sum` builds a
//! circuit the way `generate_gkr_circuit` does (populate, first-layer transition, transitions,
//! extract) and checks that the sum of the fractions n/d is the LogUp sum of the interactions,
//! computed directly from the traces, after every layer.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;

use slop_algebra::{AbstractExtensionField, AbstractField, Field};
use sp1_gpu_sys::kernels;
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_launch_kernel, cuda_malloc, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device, cuda_stream_synchronize, CudaRustError, Dim3, KernelPtr,
    DEFAULT_STREAM,
};
use sp1_primitives::{SP1ExtensionField, SP1Field};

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

/// Device memory from `cuda_malloc`, freed on drop.
struct Dev {
    ptr: *mut c_void,
    bytes: usize,
}

impl Dev {
    fn upload<T: Copy>(values: &[T]) -> Self {
        let bytes = std::mem::size_of_val(values).max(16);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_malloc(&mut ptr, bytes) });
        let mut staged = vec![0u8; bytes];
        // SAFETY: plain-old-data values, copied as bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr() as *const u8,
                staged.as_mut_ptr(),
                std::mem::size_of_val(values),
            )
        };
        // SAFETY: `bytes` bytes on both sides.
        ok(unsafe { cuda_mem_copy_host_to_device(ptr, staged.as_ptr().cast(), bytes) });
        Self { ptr, bytes }
    }

    fn download<T: Copy>(&self, n: usize, fill: T) -> Vec<T> {
        let mut out = vec![fill; n];
        let bytes = std::mem::size_of_val(out.as_slice());
        assert!(bytes <= self.bytes);
        if n > 0 {
            // SAFETY: both ranges hold `bytes` bytes; the copy waits for the default stream.
            ok(unsafe { cuda_mem_copy_device_to_host(out.as_mut_ptr().cast(), self.ptr, bytes) });
        }
        out
    }

    fn addr(&self) -> u64 {
        self.ptr as u64
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        // SAFETY: from cuda_malloc; every use is finished (downloads wait for the stream).
        ok(unsafe { cuda_free(self.ptr) });
    }
}

/// The address of a local, as one entry of CUDA's `void**` argument array.
fn arg<T>(x: &T) -> *mut c_void {
    x as *const T as *mut c_void
}

type K = unsafe extern "C" fn() -> KernelPtr;

#[track_caller]
fn launch(kernel: K, grid: (usize, usize), block: usize, args: &[*mut c_void], shmem: usize) {
    let mut args = args.to_vec();
    // SAFETY: `args` points to locals of the caller that outlive the launch (the packer copies the
    // values at the call); every pointer argument is device memory from cuda_malloc.
    ok(unsafe {
        cuda_launch_kernel(
            kernel(),
            Dim3::new(grid.0 as u32, grid.1 as u32, 1),
            Dim3::new(block as u32, 1, 1),
            args.as_mut_ptr(),
            shmem,
            DEFAULT_STREAM,
        )
    });
}

fn sync() {
    // SAFETY: the default stream.
    ok(unsafe { cuda_stream_synchronize(DEFAULT_STREAM) });
}

#[track_caller]
fn assert_same<T: PartialEq + std::fmt::Debug>(what: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!(
            "{what}: first difference at index {i} of {}: got {:?}, want {:?}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

// ---- inputs ------------------------------------------------------------------------------------

/// SplitMix64: deterministic inputs, so every run (and the G-DET repeats) sees the same data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn felt(&mut self) -> F {
        F::from_canonical_u32((self.next() % P as u64) as u32)
    }

    fn ext(&mut self) -> EF {
        EF::from_base_slice(&[self.felt(), self.felt(), self.felt(), self.felt()])
    }

    /// Field elements whose first draws are the edge values 0, 1, 2, P - 1, P - 2, (P - 1) / 2,
    /// (P + 1) / 2.
    fn felts(&mut self, n: usize) -> Vec<F> {
        const EDGES: [u32; 7] = [0, 1, 2, P - 1, P - 2, (P - 1) / 2, P.div_ceil(2)];
        (0..n)
            .map(|i| if i < EDGES.len() { F::from_canonical_u32(EDGES[i]) } else { self.felt() })
            .collect()
    }

    /// Extension elements with the edge values in every coefficient position.
    fn exts(&mut self, n: usize) -> Vec<EF> {
        let base = self.felts(4 * n);
        (0..n)
            .map(|i| EF::from_base_slice(&[base[i], base[n + i], base[2 * n + i], base[3 * n + i]]))
            .collect()
    }
}

/// A sentinel the kernels never write in the tests (it marks untouched output slots).
fn sentinel_ext() -> EF {
    EF::from_base_slice(&[F::from_canonical_u32(12345), F::zero(), F::zero(), F::one()])
}
fn sentinel_felt() -> F {
    F::from_canonical_u32(54321)
}
const SENTINEL_U32: u32 = 0xdead_beef;

// ---- jagged metadata (utils/src/jagged.rs) ---------------------------------------------------------

/// start indices: the prefix sum of the column heights (entries; an entry holds 2 elements).
fn start_indices(heights: &[u32]) -> Vec<u32> {
    std::iter::once(0)
        .chain(heights.iter().scan(0u32, |acc, h| {
            *acc += h;
            Some(*acc)
        }))
        .collect()
}

/// colIndex: entry i belongs to column colIndex[i].
fn col_index(heights: &[u32]) -> Vec<u32> {
    heights.iter().enumerate().flat_map(|(c, &h)| vec![c as u32; h as usize]).collect()
}

/// The next layer's column heights (fold_jagged_metadata: h.div_ceil(4) * 2).
fn next_heights(heights: &[u32]) -> Vec<u32> {
    heights.iter().map(|h| h.div_ceil(4) * 2).collect()
}

// ---- host mirrors of the raw structs -------------------------------------------------------------

/// JaggedMleRaw<JaggedGkrLayer>: colIndex, startIndices, layer, height.
#[repr(C)]
#[derive(Clone, Copy)]
struct JaggedLayerRaw {
    col_index: u64,
    start_indices: u64,
    layer: u64,
    height: u64,
}

/// JaggedMleRaw<JaggedFirstGkrLayer>: colIndex, startIndices, numerator, denominator, height.
#[repr(C)]
#[derive(Clone, Copy)]
struct JaggedFirstLayerRaw {
    col_index: u64,
    start_indices: u64,
    numerator: u64,
    denominator: u64,
    height: u64,
}

/// A host GKR layer (JaggedGkrLayer): `layer` is 4 sections of 2 * height elements.
#[derive(Clone)]
struct HostLayer {
    heights: Vec<u32>,
    col_index: Vec<u32>,
    start: Vec<u32>,
    layer: Vec<EF>,
    height: usize,
}

/// A host first layer (JaggedFirstGkrLayer): 2 sections of 2 * height elements each.
#[derive(Clone)]
struct HostFirstLayer {
    heights: Vec<u32>,
    col_index: Vec<u32>,
    start: Vec<u32>,
    numerator: Vec<F>,
    denominator: Vec<EF>,
    height: usize,
}

impl HostLayer {
    fn random(rng: &mut Rng, heights: &[u32]) -> Self {
        let start = start_indices(heights);
        let height = *start.last().unwrap() as usize;
        Self {
            heights: heights.to_vec(),
            col_index: col_index(heights),
            start,
            layer: rng.exts(8 * height),
            height,
        }
    }

    /// An empty output layer for `heights` (sentinel data and colIndex).
    fn output(heights: &[u32]) -> Self {
        let start = start_indices(heights);
        let height = *start.last().unwrap() as usize;
        Self {
            heights: heights.to_vec(),
            col_index: vec![SENTINEL_U32; height],
            start,
            layer: vec![sentinel_ext(); 8 * height],
            height,
        }
    }

    fn values(&self, i: usize) -> [EF; 4] {
        let h = self.height;
        [self.layer[i], self.layer[2 * h + i], self.layer[4 * h + i], self.layer[6 * h + i]]
    }

    fn store(&mut self, i: usize, v: [EF; 4]) {
        let h = self.height;
        self.layer[i] = v[0];
        self.layer[2 * h + i] = v[1];
        self.layer[4 * h + i] = v[2];
        self.layer[6 * h + i] = v[3];
    }
}

impl HostFirstLayer {
    fn random(rng: &mut Rng, heights: &[u32]) -> Self {
        let start = start_indices(heights);
        let height = *start.last().unwrap() as usize;
        Self {
            heights: heights.to_vec(),
            col_index: col_index(heights),
            start,
            numerator: rng.felts(4 * height),
            denominator: rng.exts(4 * height),
            height,
        }
    }

    fn values(&self, i: usize) -> (F, F, EF, EF) {
        let h = self.height;
        (
            self.numerator[i],
            self.numerator[i + 2 * h],
            self.denominator[i],
            self.denominator[i + 2 * h],
        )
    }
}

fn padding() -> [EF; 4] {
    [EF::zero(), EF::zero(), EF::one(), EF::one()]
}

/// A layer on the device, with its raw struct.
struct DevLayer {
    col_index: Dev,
    start: Dev,
    layer: Dev,
    raw: JaggedLayerRaw,
}

impl DevLayer {
    fn upload(l: &HostLayer) -> Self {
        let col_index = Dev::upload(&l.col_index);
        let start = Dev::upload(&l.start);
        let layer = Dev::upload(&l.layer);
        let raw = JaggedLayerRaw {
            col_index: col_index.addr(),
            start_indices: start.addr(),
            layer: layer.addr(),
            height: l.height as u64,
        };
        Self { col_index, start, layer, raw }
    }

    fn download(&self, like: &HostLayer) -> HostLayer {
        let mut out = like.clone();
        out.col_index = self.col_index.download(like.col_index.len(), 0u32);
        out.layer = self.layer.download(like.layer.len(), EF::zero());
        let _ = &self.start;
        out
    }
}

struct DevFirstLayer {
    _col_index: Dev,
    _start: Dev,
    numerator: Dev,
    denominator: Dev,
    raw: JaggedFirstLayerRaw,
}

impl DevFirstLayer {
    fn upload(l: &HostFirstLayer) -> Self {
        let col_index = Dev::upload(&l.col_index);
        let start = Dev::upload(&l.start);
        let numerator = Dev::upload(&l.numerator);
        let denominator = Dev::upload(&l.denominator);
        let raw = JaggedFirstLayerRaw {
            col_index: col_index.addr(),
            start_indices: start.addr(),
            numerator: numerator.addr(),
            denominator: denominator.addr(),
            height: l.height as u64,
        };
        Self { _col_index: col_index, _start: start, numerator, denominator, raw }
    }
}

// ---- CPU models (the CUDA kernels, element by element) ---------------------------------------------

fn transition_values(zero: [EF; 4], one: [EF; 4]) -> [EF; 4] {
    [
        zero[0] * zero[3] + zero[1] * zero[2],
        one[0] * one[3] + one[1] * one[2],
        zero[2] * zero[3],
        one[2] * one[3],
    ]
}

fn first_transition_values(zero: (F, F, EF, EF), one: (F, F, EF, EF)) -> [EF; 4] {
    [
        zero.3 * zero.0 + zero.2 * zero.1,
        one.3 * one.0 + one.2 * one.1,
        zero.2 * zero.3,
        one.2 * one.3,
    ]
}

fn interpolate(alpha: EF, one: EF, zero: EF) -> EF {
    alpha * (one - zero) + zero
}

fn fix_values(zero: [EF; 4], one: [EF; 4], alpha: EF) -> [EF; 4] {
    std::array::from_fn(|k| interpolate(alpha, one[k], zero[k]))
}

fn first_as_ext(v: (F, F, EF, EF)) -> [EF; 4] {
    [EF::from_base(v.0), EF::from_base(v.1), v.2, v.3]
}

/// circuitTransitionTwoPadding / fixLastVariableTwoPadding's index arithmetic, with the dense
/// operation `op(restricted, zeroIdx, oneIdx)`, for input entry `i`; returns the restricted index.
fn two_padding_step(
    col_index: &[u32],
    start: &[u32],
    out: &mut HostLayer,
    i: usize,
    value: [EF; 4],
) -> usize {
    let col = col_index[i] as usize;
    let s = start[col] as usize;
    let h = (start[col + 1] - start[col]) as usize;
    let row = i - s;
    let restricted = ((out.start[col] as usize) << 1) + row;
    out.store(restricted, value);
    if h & 3 != 0 && h - 1 == row {
        out.store(restricted + 1, padding());
        out.store(restricted + 2, padding());
        out.col_index[(restricted >> 1) + 1] = col as u32;
    }
    if row & 1 != 0 {
        out.col_index[restricted >> 1] = col as u32;
    }
    restricted
}

fn model_circuit_transition(input: &HostLayer) -> HostLayer {
    let mut out = HostLayer::output(&next_heights(&input.heights));
    for i in 0..input.height {
        let v = transition_values(input.values(2 * i), input.values(2 * i + 1));
        two_padding_step(&input.col_index, &input.start, &mut out, i, v);
    }
    out
}

fn model_first_layer_transition(input: &HostFirstLayer) -> HostLayer {
    let mut out = HostLayer::output(&next_heights(&input.heights));
    for i in 0..input.height {
        let v = first_transition_values(input.values(2 * i), input.values(2 * i + 1));
        two_padding_step(&input.col_index, &input.start, &mut out, i, v);
    }
    out
}

fn model_fix_first_layer(
    input: &HostFirstLayer,
    alpha: EF,
    out: &mut HostLayer,
    i: usize,
) -> usize {
    let v =
        fix_values(first_as_ext(input.values(2 * i)), first_as_ext(input.values(2 * i + 1)), alpha);
    two_padding_step(&input.col_index, &input.start, out, i, v)
}

/// eq * ((n0 d1 + n1 d0) * lambda + d0 d1)
fn sum_as_poly(v: [EF; 4], lambda: EF, eq: EF) -> EF {
    eq * ((v[0] * v[3] + v[1] * v[2]) * lambda + v[2] * v[3])
}

/// Per-block sums [evalZero; grid] ++ [evalHalf; grid] ++ [eqSum; grid], with the CUDA grid-stride
/// assignment: work item `i` is done by block (i % (grid * block)) / block.
struct Partials {
    grid: usize,
    block: usize,
    sums: Vec<EF>,
}

impl Partials {
    fn new(grid: usize, block: usize) -> Self {
        Self { grid, block, sums: vec![EF::zero(); 3 * grid] }
    }

    fn add(&mut self, i: usize, zero: EF, half: EF, eq: EF) {
        let b = (i % (self.grid * self.block)) / self.block;
        self.sums[b] += zero;
        self.sums[self.grid + b] += half;
        self.sums[2 * self.grid + b] += eq;
    }
}

/// sumAsPolyCircuitLayerInner on the (complete) output layer at entry `i`.
fn sum_as_poly_inner(
    layer: &HostLayer,
    i: usize,
    eq_row: &[EF],
    eq_interaction: &[EF],
    lambda: EF,
) -> (EF, EF, EF) {
    let col = layer.col_index[i] as usize;
    let row = i - layer.start[col] as usize;
    let eqi = eq_interaction[col];
    let eq0 = eq_row[2 * row] * eqi;
    let eq1 = eq_row[2 * row + 1] * eqi;
    let zero = layer.values(2 * i);
    let one = layer.values(2 * i + 1);
    let half: [EF; 4] = std::array::from_fn(|k| zero[k] + one[k]);
    (sum_as_poly(zero, lambda, eq0), sum_as_poly(half, lambda, eq0 + eq1), eq0 + eq1)
}

// ---- launch shapes ---------------------------------------------------------------------------------

/// The callers' 256-thread grid (`fill_grid` off: height.div_ceil(256 * 32)) and small grids.
fn grids(work: usize) -> Vec<usize> {
    let mut g = vec![work.div_ceil(256 * 32).max(1), 1, 3, work.div_ceil(256).max(1)];
    g.sort_unstable();
    g.dedup();
    g
}

/// Column heights (entries) of the layer tests: even, including 2 and 0 mod 4, single columns,
/// many short columns, and one tall column.
fn height_sets() -> Vec<Vec<u32>> {
    vec![
        vec![2],
        vec![4],
        vec![6, 2],
        vec![(1 << 10) + 32, (1 << 10) - 2, 1 << 6, 1 << 8, (1 << 10) + 2],
        vec![2; 33],
        (0..40).map(|k| 2 * (k % 7 + 1)).collect(),
        vec![99064, 4, 25112, 56360, 2, 188896],
    ]
}

// ---- tests: transitions and extraction -------------------------------------------------------------

#[test]
fn layouts_match_the_kernels() {
    assert_eq!(std::mem::size_of::<JaggedLayerRaw>(), 32);
    assert_eq!(std::mem::size_of::<JaggedFirstLayerRaw>(), 40);
    assert_eq!(std::mem::size_of::<PairColRaw>(), 16);
    assert_eq!(std::mem::size_of::<InteractionsRaw>(), 80);
    assert_eq!(std::mem::size_of::<EF>(), 16);
}

#[test]
fn circuit_transitions() {
    let mut rng = Rng(1);
    for heights in height_sets() {
        let input = HostLayer::random(&mut rng, &heights);
        let want = model_circuit_transition(&input);
        for grid in grids(input.height) {
            for block in [256usize, 64, 1000] {
                let din = DevLayer::upload(&input);
                let dout = DevLayer::upload(&HostLayer::output(&want.heights));
                launch(
                    kernels::logup_gkr_circuit_transition,
                    (grid, 1),
                    block,
                    &[arg(&din.raw), arg(&dout.raw)],
                    0,
                );
                let got = dout.download(&want);
                let what = format!("circuit transition {heights:?} grid {grid} block {block}");
                assert_same(&format!("{what} layer"), &got.layer, &want.layer);
                assert_same(&format!("{what} colIndex"), &got.col_index, &want.col_index);
            }
        }
    }
}

#[test]
fn first_layer_transitions() {
    let mut rng = Rng(2);
    for heights in height_sets() {
        let input = HostFirstLayer::random(&mut rng, &heights);
        let want = model_first_layer_transition(&input);
        for grid in grids(input.height) {
            let din = DevFirstLayer::upload(&input);
            let dout = DevLayer::upload(&HostLayer::output(&want.heights));
            launch(
                kernels::logup_gkr_first_layer_transition,
                (grid, 1),
                256,
                &[arg(&din.raw), arg(&dout.raw)],
                0,
            );
            let got = dout.download(&want);
            let what = format!("first-layer transition {heights:?} grid {grid}");
            assert_same(&format!("{what} layer"), &got.layer, &want.layer);
            assert_same(&format!("{what} colIndex"), &got.col_index, &want.col_index);
        }
    }
}

#[test]
fn extract_outputs() {
    let mut rng = Rng(3);
    // A last circuit layer: every column has 2 entries (the fixed point of the fold).
    for ncols in [1usize, 2, 3, 5, 31, 32, 33, 64, 100, 1000, 4097] {
        let heights = vec![2u32; ncols];
        let input = HostLayer::random(&mut rng, &heights);
        let niv = ncols.next_power_of_two().ilog2();
        let output_height = 1usize << (niv + 1);
        let grid_height = output_height.div_ceil(2);
        let (mut num, mut den) = (vec![EF::zero(); output_height], vec![EF::zero(); output_height]);
        for i in 0..grid_height {
            let v = if (i << 1) < input.height {
                transition_values(input.values(i << 2), input.values((i << 2) + 1))
            } else {
                padding()
            };
            num[2 * i] = v[0];
            num[2 * i + 1] = v[1];
            den[2 * i] = v[2];
            den[2 * i + 1] = v[3];
        }
        for grid in [grid_height.div_ceil(256 * 4).max(1), 1, 2] {
            let din = DevLayer::upload(&input);
            let dn = Dev::upload(&vec![sentinel_ext(); output_height]);
            let dd = Dev::upload(&vec![sentinel_ext(); output_height]);
            let gh = grid_height as u64;
            launch(
                kernels::logup_gkr_extract_output,
                (grid, 1),
                256,
                &[arg(&din.raw), arg(&dn.ptr), arg(&dd.ptr), arg(&gh)],
                0,
            );
            let what = format!("extract output, {ncols} columns, grid {grid}");
            assert_same(
                &format!("{what} numerator"),
                &dn.download(output_height, EF::zero()),
                &num,
            );
            assert_same(
                &format!("{what} denominator"),
                &dd.download(output_height, EF::zero()),
                &den,
            );
        }
    }
}

// ---- tests: first-layer sumcheck kernels -----------------------------------------------------------

#[test]
fn fix_last_variable_first_layer() {
    let mut rng = Rng(4);
    for heights in height_sets() {
        let input = HostFirstLayer::random(&mut rng, &heights);
        let alpha = rng.ext();
        let mut want = HostLayer::output(&next_heights(&heights));
        for i in 0..input.height {
            model_fix_first_layer(&input, alpha, &mut want, i);
        }
        for grid in grids(input.height) {
            let din = DevFirstLayer::upload(&input);
            let dout = DevLayer::upload(&HostLayer::output(&want.heights));
            launch(
                kernels::logup_gkr_fix_last_variable_first_layer,
                (grid, 1),
                256,
                &[arg(&din.raw), arg(&dout.raw), arg(&alpha)],
                0,
            );
            let got = dout.download(&want);
            let what = format!("first-layer fix {heights:?} grid {grid}");
            assert_same(&format!("{what} layer"), &got.layer, &want.layer);
            assert_same(&format!("{what} colIndex"), &got.col_index, &want.col_index);
        }
    }
}

const REDUCE_BLOCKS: &[usize] = &[256, 32, 96, 288, 1024];

#[test]
fn sum_as_poly_first_layer() {
    let mut rng = Rng(5);
    for heights in height_sets() {
        let input = HostFirstLayer::random(&mut rng, &heights);
        let max_h = *heights.iter().max().unwrap() as usize;
        let eq_row = rng.exts(2 * max_h);
        let eq_interaction = rng.exts(heights.len());
        let lambda = rng.ext();
        let work = input.height;
        for &block in REDUCE_BLOCKS {
            for grid in grids(work) {
                let mut want = Partials::new(grid, block);
                for i in 0..work {
                    let col = input.col_index[i] as usize;
                    let row = i - input.start[col] as usize;
                    let eqi = eq_interaction[col];
                    let eq0 = eq_row[2 * row] * eqi;
                    let eq1 = eq_row[2 * row + 1] * eqi;
                    let zero = first_as_ext(input.values(2 * i));
                    let one = first_as_ext(input.values(2 * i + 1));
                    let half: [EF; 4] = std::array::from_fn(|k| zero[k] + one[k]);
                    want.add(
                        i,
                        sum_as_poly(zero, lambda, eq0),
                        sum_as_poly(half, lambda, eq0 + eq1),
                        eq0 + eq1,
                    );
                }
                let din = DevFirstLayer::upload(&input);
                let dres = Dev::upload(&vec![sentinel_ext(); 3 * grid]);
                let (de, di) = (Dev::upload(&eq_row), Dev::upload(&eq_interaction));
                launch(
                    kernels::logup_gkr_sum_as_poly_first_layer,
                    (grid, 1),
                    block,
                    &[arg(&dres.ptr), arg(&din.raw), arg(&de.ptr), arg(&di.ptr), arg(&lambda)],
                    (block / 32) * 16,
                );
                assert_same(
                    &format!("first-layer sum-as-poly {heights:?} grid {grid} block {block}"),
                    &dres.download(3 * grid, EF::zero()),
                    &want.sums,
                );
            }
        }
    }
}

#[test]
fn fix_and_sum_first_layer() {
    let mut rng = Rng(6);
    for heights in height_sets() {
        let input = HostFirstLayer::random(&mut rng, &heights);
        let alpha = rng.ext();
        let lambda = rng.ext();
        let next = next_heights(&heights);
        let max_h = *next.iter().max().unwrap() as usize;
        let eq_row = rng.exts(2 * max_h);
        let eq_interaction = rng.exts(heights.len());
        // Every fold first, then each thread's sum over the output pair of its second fold: the
        // kernel reads only pairs the same thread wrote (every column height is even).
        let mut out = HostLayer::output(&next);
        let mut second = Vec::with_capacity(input.height / 2);
        for i in 0..input.height / 2 {
            model_fix_first_layer(&input, alpha, &mut out, 2 * i);
            second.push(model_fix_first_layer(&input, alpha, &mut out, 2 * i + 1) >> 1);
        }
        for &block in REDUCE_BLOCKS {
            for grid in grids(input.height / 2) {
                let mut want = Partials::new(grid, block);
                for (i, &oi) in second.iter().enumerate() {
                    let (z, h, e) = sum_as_poly_inner(&out, oi, &eq_row, &eq_interaction, lambda);
                    want.add(i, z, h, e);
                }
                let din = DevFirstLayer::upload(&input);
                let dout = DevLayer::upload(&HostLayer::output(&next));
                let dres = Dev::upload(&vec![sentinel_ext(); 3 * grid]);
                let (de, di) = (Dev::upload(&eq_row), Dev::upload(&eq_interaction));
                launch(
                    kernels::logup_gkr_fix_and_sum_first_layer,
                    (grid, 1),
                    block,
                    &[
                        arg(&dres.ptr),
                        arg(&din.raw),
                        arg(&dout.raw),
                        arg(&de.ptr),
                        arg(&di.ptr),
                        arg(&lambda),
                        arg(&alpha),
                    ],
                    (block / 32) * 16,
                );
                let what = format!("first-layer fix-and-sum {heights:?} grid {grid} block {block}");
                let got = dout.download(&out);
                assert_same(&format!("{what} layer"), &got.layer, &out.layer);
                assert_same(&format!("{what} colIndex"), &got.col_index, &out.col_index);
                assert_same(
                    &format!("{what} sums"),
                    &dres.download(3 * grid, EF::zero()),
                    &want.sums,
                );
            }
        }
    }
}

// ---- tests: interactions-layer kernels -------------------------------------------------------------

const INTERACTION_HEIGHTS: &[usize] = &[
    1,
    2,
    3,
    7,
    31,
    32,
    33,
    63,
    64,
    65,
    255,
    256,
    257,
    1023,
    1024,
    1025,
    4097,
    1 << 16,
    (1 << 16) + 1,
];

fn interactions_values(layer: &[EF], height: usize, idx: usize) -> [EF; 4] {
    if (height & 1) != 0 && idx >= height {
        padding()
    } else {
        [layer[idx], layer[height + idx], layer[2 * height + idx], layer[3 * height + idx]]
    }
}

#[test]
fn sum_as_poly_interactions_layer() {
    let mut rng = Rng(7);
    for &height in INTERACTION_HEIGHTS {
        let out_h = height.div_ceil(2);
        let layer = rng.exts(4 * height);
        let eq = rng.exts(2 * out_h);
        let lambda = rng.ext();
        for &block in &[256usize, 96] {
            for grid in grids(out_h) {
                let mut want = Partials::new(grid, block);
                for i in 0..out_h {
                    let zero = interactions_values(&layer, height, 2 * i);
                    let one = interactions_values(&layer, height, 2 * i + 1);
                    let half: [EF; 4] = std::array::from_fn(|k| zero[k] + one[k]);
                    let (e0, e1) = (eq[2 * i], eq[2 * i + 1]);
                    want.add(
                        i,
                        sum_as_poly(zero, lambda, e0),
                        sum_as_poly(half, lambda, e0 + e1),
                        e0 + e1,
                    );
                }
                let (dl, de) = (Dev::upload(&layer), Dev::upload(&eq));
                let dres = Dev::upload(&vec![sentinel_ext(); 3 * grid]);
                let (h, oh) = (height as u64, out_h as u64);
                launch(
                    kernels::logup_gkr_sum_as_poly_interactions_layer,
                    (grid, 1),
                    block,
                    &[arg(&dres.ptr), arg(&dl.ptr), arg(&de.ptr), arg(&lambda), arg(&h), arg(&oh)],
                    (block / 32) * 16,
                );
                assert_same(
                    &format!("interactions sum-as-poly height {height} grid {grid} block {block}"),
                    &dres.download(3 * grid, EF::zero()),
                    &want.sums,
                );
            }
        }
    }
}

#[test]
fn fix_last_variable_interactions_layer() {
    let mut rng = Rng(8);
    for &height in INTERACTION_HEIGHTS {
        let out_h = height.div_ceil(2);
        let input = rng.exts(4 * height);
        let alpha = rng.ext();
        let alpha_dev_value = rng.ext();
        for device_alpha in [false, true] {
            let a = if device_alpha { alpha_dev_value } else { alpha };
            let mut want = vec![EF::zero(); 4 * out_h];
            for i in 0..out_h {
                let zero = interactions_values(&input, height, 2 * i);
                let one = if (height & 1) != 0 && i == out_h - 1 {
                    padding()
                } else {
                    interactions_values(&input, height, 2 * i + 1)
                };
                let v = fix_values(zero, one, a);
                for k in 0..4 {
                    want[k * out_h + i] = v[k];
                }
            }
            for grid in grids(out_h) {
                let din = Dev::upload(&input);
                let dout = Dev::upload(&vec![sentinel_ext(); 4 * out_h]);
                let dalpha = Dev::upload(&[alpha_dev_value]);
                let alpha_ptr: u64 = if device_alpha { dalpha.addr() } else { 0 };
                let (h, oh) = (height as u64, out_h as u64);
                launch(
                    kernels::logup_gkr_fix_last_variable_interactions_layer,
                    (grid, 1),
                    256,
                    &[
                        arg(&din.ptr),
                        arg(&dout.ptr),
                        arg(&alpha),
                        arg(&alpha_ptr),
                        arg(&h),
                        arg(&oh),
                    ],
                    0,
                );
                assert_same(
                    &format!(
                        "interactions fix height {height} device alpha {device_alpha} grid {grid}"
                    ),
                    &dout.download(4 * out_h, EF::zero()),
                    &want,
                );
            }
        }
    }
}

// ---- tests: populateLastCircuitLayer (interaction evaluation) ---------------------------------------

/// PairColDevice<KoalaBear>: column, is_preprocessed (one byte; the 3 padding bytes are set to a
/// junk value, which the kernel must ignore), weight.
#[repr(C)]
#[derive(Clone, Copy)]
struct PairColRaw {
    column_idx: u64,
    is_preprocessed: u8,
    junk: [u8; 3],
    weight: F,
}

/// InteractionsRaw<KoalaBear>.
#[repr(C)]
#[derive(Clone, Copy)]
struct InteractionsRaw {
    values_ptr: u64,
    multiplicities_ptr: u64,
    values_col_weights_ptr: u64,
    values_col_weights: u64,
    values_constants: u64,
    mult_col_weights: u64,
    mult_constants: u64,
    arg_indices: u64,
    is_send: u64,
    num_interactions: u64,
}

/// A (column, is_preprocessed, weight) term of an interaction value or multiplicity.
type Term = (usize, bool, F);

#[derive(Clone)]
struct HostInteraction {
    /// Each value: constant and (column, is_preprocessed, weight) terms.
    values: Vec<(F, Vec<Term>)>,
    mult: (F, Vec<Term>),
    arg: F,
    send: bool,
}

/// A chip: its interactions and its traces (column-major, `height` rows; the buffers carry two
/// extra rows of slack, which an odd height reads as CUDA does).
struct Chip {
    interactions: Vec<HostInteraction>,
    height: usize,
    preprocessed: Vec<F>,
    main: Vec<F>,
}

fn random_terms(rng: &mut Rng, n: usize, pre_cols: usize, main_cols: usize) -> Vec<Term> {
    (0..n)
        .map(|_| {
            let pre = pre_cols > 0 && rng.below(3) == 0;
            let col = if pre { rng.below(pre_cols) } else { rng.below(main_cols) };
            (col, pre, rng.felt())
        })
        .collect()
}

fn random_chip(rng: &mut Rng, height: usize, n_interactions: usize, max_values: usize) -> Chip {
    let (pre_cols, main_cols) = (rng.below(4), 1 + rng.below(40));
    let interactions = (0..n_interactions)
        .map(|_| {
            let nv = 1 + rng.below(max_values);
            let values = (0..nv)
                .map(|_| {
                    let n = rng.below(5);
                    (rng.felt(), random_terms(rng, n, pre_cols, main_cols))
                })
                .collect();
            let nm = rng.below(4);
            HostInteraction {
                values,
                mult: (rng.felt(), random_terms(rng, nm, pre_cols, main_cols)),
                arg: F::from_canonical_u32(rng.below(64) as u32),
                send: rng.below(2) == 0,
            }
        })
        .collect();
    Chip {
        interactions,
        height,
        preprocessed: rng.felts((pre_cols.max(1)) * height + 2),
        main: rng.felts(main_cols * height + 2),
    }
}

/// The interactions' device buffers (interactions.rs Interactions::new's flattening).
struct DevInteractions {
    _bufs: Vec<Dev>,
    raw: InteractionsRaw,
}

impl DevInteractions {
    fn upload(list: &[HostInteraction]) -> Self {
        let (mut values_ptr, mut vcw_ptr, mut mult_ptr) = (vec![], vec![], vec![]);
        let (mut vcw, mut vconst, mut mcw, mut mconst, mut args, mut send) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        let pc = |&(c, pre, w): &Term| PairColRaw {
            column_idx: c as u64,
            is_preprocessed: pre as u8,
            junk: [0xab; 3],
            weight: w,
        };
        for it in list {
            values_ptr.push(vconst.len() as u64);
            for (c, terms) in &it.values {
                vcw_ptr.push(vcw.len() as u64);
                vcw.extend(terms.iter().map(pc));
                vconst.push(*c);
            }
            mult_ptr.push(mcw.len() as u64);
            mcw.extend(it.mult.1.iter().map(pc));
            mconst.push(it.mult.0);
            args.push(it.arg);
            send.push(it.send as u8);
        }
        vcw_ptr.push(vcw.len() as u64);
        values_ptr.push(vconst.len() as u64);
        mult_ptr.push(mcw.len() as u64);
        let bufs = vec![
            Dev::upload(&values_ptr),
            Dev::upload(&mult_ptr),
            Dev::upload(&vcw_ptr),
            Dev::upload(&vcw),
            Dev::upload(&vconst),
            Dev::upload(&mcw),
            Dev::upload(&mconst),
            Dev::upload(&args),
            Dev::upload(&send),
        ];
        let raw = InteractionsRaw {
            values_ptr: bufs[0].addr(),
            multiplicities_ptr: bufs[1].addr(),
            values_col_weights_ptr: bufs[2].addr(),
            values_col_weights: bufs[3].addr(),
            values_constants: bufs[4].addr(),
            mult_col_weights: bufs[5].addr(),
            mult_constants: bufs[6].addr(),
            arg_indices: bufs[7].addr(),
            is_send: bufs[8].addr(),
            num_interactions: list.len() as u64,
        };
        Self { _bufs: bufs, raw }
    }
}

/// The interaction's (numerator, denominator) at `row` (tracegen.cu interactionValue). The
/// column-major index may run one row past the trace for an odd height, as on CUDA.
fn interaction_value(
    chip: &Chip,
    it: &HostInteraction,
    row: usize,
    alpha: EF,
    betas: &[EF],
) -> (F, EF) {
    let get = |&(c, pre, w): &Term| {
        let t = if pre { &chip.preprocessed } else { &chip.main };
        t[c * chip.height + row] * w
    };
    let mut den = alpha + betas[0] * it.arg;
    for (k, (c, terms)) in it.values.iter().enumerate() {
        let acc = terms.iter().fold(*c, |a, t| a + get(t));
        den += betas[k + 1] * acc;
    }
    let mut num = it.mult.1.iter().fold(it.mult.0, |a, t| a + get(t));
    if !it.send {
        num = -num;
    }
    (num, den)
}

/// Builds the first layer as `generate_first_layer` does: per-chip column heights
/// max(h, 8).div_ceil(4), one populate launch per chip. Returns the GPU's layer and the model's.
fn populate(
    chips: &[Chip],
    alpha: EF,
    betas: &[EF],
    grid_y_cap: usize,
) -> (HostFirstLayer, HostFirstLayer) {
    let heights: Vec<u32> = chips
        .iter()
        .flat_map(|c| vec![c.height.max(8).div_ceil(4) as u32; c.interactions.len()])
        .collect();
    let start = start_indices(&heights);
    let height = *start.last().unwrap() as usize;
    let mut want = HostFirstLayer {
        heights: heights.clone(),
        col_index: vec![SENTINEL_U32; height],
        start: start.clone(),
        numerator: vec![sentinel_felt(); 4 * height],
        denominator: vec![sentinel_ext(); 4 * height],
        height,
    };
    let d_start = Dev::upload(&start);
    let d_col = Dev::upload(&want.col_index);
    let d_num = Dev::upload(&want.numerator);
    let d_den = Dev::upload(&want.denominator);
    let d_betas = Dev::upload(betas);
    let mut offset = 0usize;
    let mut keep = Vec::new();
    for chip in chips {
        let n = chip.interactions.len();
        let is_padding = chip.height == 0;
        // Model.
        let half = chip.height.max(2).div_ceil(2);
        let half_trace = if chip.height == 0 { 1 } else { chip.height.div_ceil(2) };
        assert_eq!(half, half_trace);
        for (j, it) in chip.interactions.iter().enumerate() {
            let col = j + offset;
            let s = (start[col] as usize) << 1;
            for i in 0..half_trace {
                let r = s + i;
                let put = |w: &mut HostFirstLayer, idx: usize, n0: F, n1: F, d0: EF, d1: EF| {
                    w.numerator[idx] = n0;
                    w.numerator[idx + 2 * height] = n1;
                    w.denominator[idx] = d0;
                    w.denominator[idx + 2 * height] = d1;
                };
                if is_padding {
                    for k in 0..4 {
                        put(&mut want, r + k, F::zero(), F::zero(), EF::one(), EF::one());
                    }
                    want.col_index[(r >> 1) + 1] = col as u32;
                } else {
                    let (n0, d0) = interaction_value(chip, it, 2 * i, alpha, betas);
                    let (n1, d1) = interaction_value(chip, it, 2 * i + 1, alpha, betas);
                    put(&mut want, r, n0, n1, d0, d1);
                }
                if i & 1 == 0 {
                    want.col_index[r >> 1] = col as u32;
                }
            }
        }
        // Device.
        let di = DevInteractions::upload(&chip.interactions);
        let dp = Dev::upload(&chip.preprocessed);
        let dm = Dev::upload(&chip.main);
        let grid = (n, half.div_ceil(256).clamp(1, grid_y_cap));
        let (off, th, oh) = (offset as u64, chip.height as u64, height as u64);
        let alpha_v = alpha;
        launch(
            kernels::logup_gkr_populate_last_circuit_layer,
            grid,
            256,
            &[
                arg(&di.raw),
                arg(&d_start.ptr),
                arg(&d_col.ptr),
                arg(&d_num.ptr),
                arg(&d_den.ptr),
                arg(&dp.ptr),
                arg(&dm.ptr),
                arg(&alpha_v),
                arg(&d_betas.ptr),
                arg(&off),
                arg(&th),
                arg(&oh),
                arg(&is_padding),
            ],
            0,
        );
        keep.push((di, dp, dm));
        offset += n;
    }
    sync();
    let got = HostFirstLayer {
        col_index: d_col.download(height, 0u32),
        numerator: d_num.download(4 * height, F::zero()),
        denominator: d_den.download(4 * height, EF::zero()),
        ..want.clone()
    };
    drop(keep);
    (got, want)
}

fn check_layer(what: &str, got: &HostFirstLayer, want: &HostFirstLayer) {
    assert_same(&format!("{what} numerator"), &got.numerator, &want.numerator);
    assert_same(&format!("{what} denominator"), &got.denominator, &want.denominator);
    assert_same(&format!("{what} colIndex"), &got.col_index, &want.col_index);
}

#[test]
fn populate_first_layer() {
    let mut rng = Rng(9);
    let alpha = rng.ext();
    let betas = rng.exts(32);
    // Staged (<= 16 values, <= 48 weights) and global-memory (larger) interactions, padding chips
    // (height 0), short chips (height < 8) and odd heights (global path, as CUDA).
    let shapes: &[(usize, usize, usize)] = &[
        (8, 3, 4),
        (0, 2, 4),
        (2, 1, 3),
        (6, 4, 16),
        (16, 5, 30),
        (1000, 7, 8),
        (1024, 3, 25),
        (33, 2, 5),
        (0, 1, 1),
        (4096, 9, 16),
        (65536, 4, 6),
    ];
    let chips: Vec<Chip> = shapes.iter().map(|&(h, n, v)| random_chip(&mut rng, h, n, v)).collect();
    let staged = chips
        .iter()
        .flat_map(|c| c.interactions.iter().map(move |it| (c.height, it)))
        .filter(|(h, it)| {
            let w: usize = it.values.iter().map(|v| v.1.len()).sum::<usize>() + it.mult.1.len();
            h % 2 == 0 && *h > 0 && it.values.len() <= 16 && w <= 48
        })
        .count();
    let total: usize = chips.iter().map(|c| c.interactions.len()).sum();
    assert!(staged > 0 && staged < total, "both populate paths are covered ({staged} of {total})");
    for cap in [65535usize, 1, 3] {
        let (got, want) = populate(&chips, alpha, &betas, cap);
        check_layer(&format!("populate, grid y cap {cap}"), &got, &want);
    }
}

// ---- the whole circuit: the LogUp sum is preserved --------------------------------------------------

fn fraction_sum(num: &[EF], den: &[EF]) -> EF {
    num.iter().zip(den).fold(EF::zero(), |acc, (n, d)| acc + *n * d.inverse())
}

#[test]
fn circuit_preserves_the_fraction_sum() {
    let mut rng = Rng(10);
    let alpha = rng.ext();
    let betas = rng.exts(32);
    // Prover-shaped chips: heights multiples of 8 (every first-layer element is then written),
    // plus a padding chip.
    let shapes: &[(usize, usize, usize)] =
        &[(8, 3, 4), (1024, 5, 8), (0, 2, 3), (4096, 4, 20), (256, 9, 3), (16, 2, 2)];
    let chips: Vec<Chip> = shapes.iter().map(|&(h, n, v)| random_chip(&mut rng, h, n, v)).collect();

    // The LogUp sum, straight from the traces.
    let mut logup = EF::zero();
    for chip in &chips {
        for it in &chip.interactions {
            for row in 0..chip.height {
                let (n, d) = interaction_value(chip, it, row, alpha, &betas);
                logup += d.inverse() * n;
            }
        }
    }

    let (first, want_first) = populate(&chips, alpha, &betas, 65535);
    check_layer("populate", &first, &want_first);
    let num_ext: Vec<EF> = first.numerator.iter().map(|&n| EF::from_base(n)).collect();
    assert_eq!(fraction_sum(&num_ext, &first.denominator), logup, "first layer");

    // First-layer transition, then transitions until every column has 2 entries.
    let dfirst = DevFirstLayer::upload(&first);
    let mut heights = next_heights(&first.heights);
    let mut layer = HostLayer::output(&heights);
    let mut dlayer = DevLayer::upload(&layer);
    let grid = first.height.div_ceil(256 * 32).max(1);
    launch(
        kernels::logup_gkr_first_layer_transition,
        (grid, 1),
        256,
        &[arg(&dfirst.raw), arg(&dlayer.raw)],
        0,
    );
    layer = dlayer.download(&layer);
    assert_same("first transition", &layer.layer, &model_first_layer_transition(&first).layer);
    // The last layer is the one built from columns of 2 entries: then each column's second pair
    // is padding, which extractOutput drops (the prover's layer count, num_row_variables, ends
    // there too).
    let mut rounds = 0;
    let mut input_all_two = false;
    loop {
        let (num, den) = layer.layer.split_at(4 * layer.height);
        assert_eq!(fraction_sum(num, den), logup, "layer {rounds}");
        if input_all_two {
            break;
        }
        input_all_two = heights.iter().all(|&h| h == 2);
        heights = next_heights(&heights);
        let next = HostLayer::output(&heights);
        let dnext = DevLayer::upload(&next);
        let grid = layer.height.div_ceil(256 * 32).max(1);
        launch(
            kernels::logup_gkr_circuit_transition,
            (grid, 1),
            256,
            &[arg(&dlayer.raw), arg(&dnext.raw)],
            0,
        );
        let got = dnext.download(&next);
        assert_same(
            &format!("transition {rounds}"),
            &got.layer,
            &model_circuit_transition(&layer).layer,
        );
        layer = got;
        dlayer = dnext;
        rounds += 1;
    }
    assert!(rounds >= 4, "the circuit has several layers ({rounds})");

    // extract_outputs.
    let ncols = heights.len();
    let niv = ncols.next_power_of_two().ilog2();
    let output_height = 1usize << (niv + 1);
    let dn = Dev::upload(&vec![sentinel_ext(); output_height]);
    let dd = Dev::upload(&vec![sentinel_ext(); output_height]);
    let gh = output_height.div_ceil(2) as u64;
    launch(
        kernels::logup_gkr_extract_output,
        (output_height.div_ceil(2).div_ceil(1024).max(1), 1),
        256,
        &[arg(&dlayer.raw), arg(&dn.ptr), arg(&dd.ptr), arg(&gh)],
        0,
    );
    let (num, den) =
        (dn.download(output_height, EF::zero()), dd.download(output_height, EF::zero()));
    assert_eq!(fraction_sum(&num, &den), logup, "circuit output");
    assert!(logup != EF::zero());
}

// ---- repeats and memory ------------------------------------------------------------------------------

/// The reductions and the populate kernel give byte-identical outputs across 50 in-process runs.
#[test]
fn outputs_are_identical_across_runs() {
    let mut rng = Rng(11);
    let heights = vec![99064u32, 4, 25112, 56360, 2, 188896];
    let input = HostFirstLayer::random(&mut rng, &heights);
    let next = next_heights(&heights);
    let eq_row = rng.exts(2 * *next.iter().max().unwrap() as usize);
    let eq_interaction = rng.exts(heights.len());
    let (lambda, alpha) = (rng.ext(), rng.ext());
    let din = DevFirstLayer::upload(&input);
    let (de, di) = (Dev::upload(&eq_row), Dev::upload(&eq_interaction));
    let grid = 160;
    let mut first: Option<(Vec<EF>, Vec<EF>)> = None;
    for run in 0..50 {
        let dout = DevLayer::upload(&HostLayer::output(&next));
        let dres = Dev::upload(&vec![sentinel_ext(); 3 * grid]);
        launch(
            kernels::logup_gkr_fix_and_sum_first_layer,
            (grid, 1),
            256,
            &[
                arg(&dres.ptr),
                arg(&din.raw),
                arg(&dout.raw),
                arg(&de.ptr),
                arg(&di.ptr),
                arg(&lambda),
                arg(&alpha),
            ],
            128,
        );
        let got = (
            dres.download(3 * grid, EF::zero()),
            dout.layer.download(8 * dout.raw.height as usize, EF::zero()),
        );
        match &first {
            None => first = Some(got),
            Some(f) => {
                assert_same(&format!("run {run} sums"), &got.0, &f.0);
                assert_same(&format!("run {run} layer"), &got.1, &f.1);
            }
        }
    }
    let _ = (&din.numerator, &din.denominator);
}

/// A large layer: 2^22 entries through the first-layer transition and one circuit transition
/// (about 1.6 GiB of device memory; ignored, run it under plain `gpu-run`, release).
#[test]
#[ignore]
fn large_layers() {
    let mut rng = Rng(12);
    let heights = vec![1u32 << 21, (1 << 20) + 2, (1 << 20) - 2];
    let input = HostFirstLayer::random(&mut rng, &heights);
    let want1 = model_first_layer_transition(&input);
    let din = DevFirstLayer::upload(&input);
    let d1 = DevLayer::upload(&HostLayer::output(&want1.heights));
    let grid = input.height.div_ceil(256 * 32);
    launch(
        kernels::logup_gkr_first_layer_transition,
        (grid, 1),
        256,
        &[arg(&din.raw), arg(&d1.raw)],
        0,
    );
    let got1 = d1.download(&want1);
    assert_same("large first transition", &got1.layer, &want1.layer);
    assert_same("large first transition colIndex", &got1.col_index, &want1.col_index);
    let want2 = model_circuit_transition(&got1);
    let d2 = DevLayer::upload(&HostLayer::output(&want2.heights));
    launch(
        kernels::logup_gkr_circuit_transition,
        (got1.height.div_ceil(256 * 32), 1),
        256,
        &[arg(&d1.raw), arg(&d2.raw)],
        0,
    );
    let got2 = d2.download(&want2);
    assert_same("large transition", &got2.layer, &want2.layer);
    assert_same("large transition colIndex", &got2.col_index, &want2.col_index);
    memory_report("large_layers");
}

/// Peak GPU-resident bytes (the allocator's) and the process's phys_footprint (G-MEM, E-W1b-8).
fn memory_report(what: &str) {
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    let (now, peak) = phys_footprint();
    println!(
        "I2a G-MEM {what}: peak allocator GPU-resident {} B, peak device allocated {} B, \
         phys_footprint {now} B (lifetime max {peak} B)",
        stats.peak_resident_bytes, stats.peak_device_allocated_bytes
    );
}

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    fn getpid() -> i32;
}

/// (ri_phys_footprint, ri_lifetime_max_phys_footprint) of `rusage_info_v4` (<sys/resource.h>:
/// word 9 and word 30 of the struct, after the 16-byte uuid). The kernel updates the lifetime
/// maximum lazily, so it can read below the current footprint right after a burst of allocation.
fn phys_footprint() -> (u64, u64) {
    let mut buf = [0u64; 64];
    // SAFETY: RUSAGE_INFO_V4 (4) fills a rusage_info_v4 (37 words) into a 64-word buffer.
    let rc = unsafe { proc_pid_rusage(getpid(), 4, buf.as_mut_ptr()) };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (buf[9], buf[30])
}

/// Runs last in the alphabetical default order of a single-threaded run.
#[test]
fn zz_memory_report() {
    memory_report("suite");
}

/// `metal_profile_stage` names the stage of the SP1_METAL_PROFILE counters (E-W1b-6). Checked
/// only when the profile is on (`SP1_METAL_PROFILE=1`); otherwise the table stays empty.
#[test]
fn profile_stage_hook() {
    sp1_gpu_sys::metal_profile_stage("i2a_profile_stage_hook");
    let mut rng = Rng(13);
    let input = HostLayer::random(&mut rng, &[4, 2]);
    let din = DevLayer::upload(&input);
    let dout = DevLayer::upload(&HostLayer::output(&next_heights(&input.heights)));
    launch(kernels::logup_gkr_circuit_transition, (1, 1), 256, &[arg(&din.raw), arg(&dout.raw)], 0);
    sync();
    let report = sp1_gpu_sys::metal::launch::profile::stage_report();
    if std::env::var("SP1_METAL_PROFILE").is_ok_and(|v| v == "1") {
        let stage = report.iter().find(|(name, _)| name == "i2a_profile_stage_hook");
        assert!(stage.is_some_and(|(_, c)| c.launches >= 1), "stage not recorded: {report:?}");
    }
}
