//! I3a: bit-exactness of the zerocheck auxiliary kernels (`metal/kernels/zerocheck_aux.metal`)
//! and the zerocheck jagged-MLE kernels (`metal/kernels/jagged_mle.metal`) against CPU models of
//! the CUDA kernels (`sys/lib/zerocheck/{aggregate,geq_corrections,gkr_sweep,column_tile,pad_adj,
//! jagged_mle}.cu`), written with Plonky3's KoalaBear (`SP1Field`) and its degree-4 extension.
//!
//! Every kernel runs through the production path: its getter, `cuda_launch_kernel` (table lookup,
//! pipeline from the embedded `sp1_gpu.metallib`, parameter packing), memory from `cuda_malloc`
//! and copies through the C ABI. Device structs (`ChunkStatic`, `ChipLayout`, ...) are the
//! `#[repr(C)]` mirrors below, holding device pointers as their `cuda_malloc` addresses, as
//! `zerocheck/src/prover.rs` does. Launch shapes are the Rust callers' (`zerocheck/src/prover.rs`,
//! `zerocheck/src/primitives.rs`) plus block sizes with a non-power-of-two SIMD-group count for
//! the block reductions. The first difference is reported.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::process::Command;

use slop_algebra::{AbstractExtensionField, AbstractField};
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
    /// `bytes` bytes filled with `fill`.
    fn filled(bytes: usize, fill: u8) -> Self {
        let bytes = bytes.max(16);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_malloc(&mut ptr, bytes) });
        let init = vec![fill; bytes];
        // SAFETY: `bytes` bytes on both sides.
        ok(unsafe { cuda_mem_copy_host_to_device(ptr, init.as_ptr().cast(), bytes) });
        Self { ptr, bytes }
    }

    fn zeroed(bytes: usize) -> Self {
        Self::filled(bytes, 0)
    }

    /// A buffer of `bytes` bytes of 0xa5, so an element the kernel should write but does not
    /// cannot look like a zero.
    fn poisoned(bytes: usize) -> Self {
        Self::filled(bytes, 0xa5)
    }

    fn upload<T: Copy>(values: &[T]) -> Self {
        let dev = Self::zeroed(std::mem::size_of_val(values));
        if !values.is_empty() {
            // SAFETY: the buffer holds at least size_of_val(values) bytes.
            ok(unsafe {
                cuda_mem_copy_host_to_device(
                    dev.ptr,
                    values.as_ptr().cast(),
                    std::mem::size_of_val(values),
                )
            });
        }
        dev
    }

    fn download<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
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

/// A getter (`extern "C" fn() -> KernelPtr` of sys/src).
type K = unsafe extern "C" fn() -> KernelPtr;

/// Launches `kernel`'s kernel on the default stream (the copies use it too, so they are ordered).
#[track_caller]
fn launch(kernel: K, grid: Dim3, block: Dim3, args: &[*mut c_void], shmem: usize) {
    let mut args = args.to_vec();
    // SAFETY: `args` points to locals of the caller that outlive the launch (the packer copies the
    // values at the call); every pointer argument is device memory from cuda_malloc.
    ok(unsafe {
        cuda_launch_kernel(kernel(), grid, block, args.as_mut_ptr(), shmem, DEFAULT_STREAM)
    });
}

fn sync() {
    // SAFETY: the default stream.
    ok(unsafe { cuda_stream_synchronize(DEFAULT_STREAM) });
}

fn dim(x: usize, y: usize, z: usize) -> Dim3 {
    Dim3::new(x as u32, y as u32, z as u32)
}

/// Dynamic threadgroup memory of the block reductions: one extension element per SIMD-group.
fn reduce_smem(block: usize) -> usize {
    block / 32 * 16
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

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn felt(&mut self) -> F {
        F::from_canonical_u32((self.next() % P as u64) as u32)
    }

    /// Field elements; the first draws are the edge values 0, 1, 2, P - 1, P - 2, (P - 1) / 2,
    /// (P + 1) / 2.
    fn felts(&mut self, n: usize) -> Vec<F> {
        const EDGES: [u32; 7] = [0, 1, 2, P - 1, P - 2, (P - 1) / 2, P.div_ceil(2)];
        (0..n)
            .map(|i| if i < EDGES.len() { F::from_canonical_u32(EDGES[i]) } else { self.felt() })
            .collect()
    }

    fn exts(&mut self, n: usize) -> Vec<EF> {
        let base = self.felts(4 * n);
        // Interleave so the edge values land in every coefficient position.
        (0..n)
            .map(|i| EF::from_base_slice(&[base[i], base[n + i], base[2 * n + i], base[3 * n + i]]))
            .collect()
    }
}

/// Compares element by element and reports the first difference.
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

fn ef(x: F) -> EF {
    EF::from_base(x)
}

/// x * c for a small integer c.
fn times(x: EF, c: u32) -> EF {
    x * F::from_canonical_u32(c)
}

// ---- device structs (zerocheck/src/prover.rs, air/src/ir; MSL: metal/include/zerocheck) --------

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct ChipLayout {
    main_ptr: u64,
    preprocessed_ptr: u64,
    height: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct BlockDispatch {
    chunk_id: u32,
    row_offset: u32,
    n_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct ChipGkrInfo {
    main_width: u32,
    prep_width: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct VirtualGeqState {
    threshold: u32,
    num_vars: u32,
    geq_coefficient: EF,
    eq_coefficient: EF,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct ColumnTermEntry {
    leaf_idx: u32,
    coeff_kind: u32,
    coeff_idx: u32,
    alpha_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct LeafRef {
    source: u8,
    pad: u8,
    col: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct DagInstr {
    opcode: u8,
    pad: u8,
    out: u16,
    a: u16,
    b: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct ChunkStatic {
    instrs: u64,
    leaves: u64,
    consts: u64,
    publics: u64,
    assert_pos: u64,
    assert_alphas: u64,
    n_instrs: u32,
    n_asserts: u32,
    chip_idx: u32,
    gkr_main_width: u32,
    gkr_prep_width: u32,
    chip_alpha_offset: u32,
    coop_code: u64,
    coop_level_starts: u64,
    coop_assert_slots: u64,
    coop_n_levels: u32,
    coop_n_phys: u32,
    /// hemilabs/sp1 #22's top-degree descriptor (`ChunkStatic::inf`): always null on Metal.
    inf: u64,
}

/// `JaggedMleRaw` / `JaggedMleMutRaw` (utils/src/jagged.rs): passed by value.
#[repr(C)]
#[derive(Clone, Copy)]
struct JaggedRaw {
    col_index: u64,
    start_indices: u64,
    data: u64,
}

const LEAF_PREP: u8 = 2;
const LEAF_MAIN: u8 = 4;

#[test]
fn layouts_match_cuda() {
    // CUDA's sizes (sequential.cuh and friends; zerocheck/tests/ffi_layout.rs checks the offsets).
    assert_eq!(std::mem::size_of::<ChipLayout>(), 24);
    assert_eq!(std::mem::size_of::<BlockDispatch>(), 12);
    assert_eq!(std::mem::size_of::<VirtualGeqState>(), 40);
    assert_eq!(std::mem::size_of::<ColumnTermEntry>(), 16);
    assert_eq!(std::mem::size_of::<LeafRef>(), 8);
    assert_eq!(std::mem::size_of::<DagInstr>(), 8);
    assert_eq!(std::mem::size_of::<ChunkStatic>(), 112);
    assert_eq!(std::mem::size_of::<EF>(), 16);
    assert_eq!(std::mem::size_of::<F>(), 4);
}

/// The MSL layouts that `sys/src/metal/layout_probes.rs` measures equal the Rust mirrors here.
#[test]
fn layout_probes_report_the_msl_structs() {
    let read = |p: *const u32, n: usize| -> Vec<u32> {
        // SAFETY: each probe row holds 32 words.
        unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
    };
    use sp1_gpu_sys::kernels as k;
    // SAFETY: the probes take no arguments.
    unsafe {
        assert_eq!(read(k::zerocheck_layout_dag_instr(), 6), [8, 0, 1, 2, 4, 6]);
        assert_eq!(read(k::zerocheck_layout_leaf_ref(), 4), [8, 0, 1, 4]);
        assert_eq!(
            read(k::zerocheck_layout_chunk_static(), 19),
            [112, 0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 80, 88, 96, 100, 104]
        );
        assert_eq!(read(k::zerocheck_layout_chip_layout(), 5), [24, 0, 8, 16, 20]);
        assert_eq!(read(k::zerocheck_layout_block_dispatch(), 4), [12, 0, 4, 8]);
        assert_eq!(read(k::zerocheck_layout_column_term_entry(), 5), [16, 0, 4, 8, 12]);
        assert_eq!(read(k::zerocheck_layout_virtual_geq_state(), 5), [40, 0, 4, 8, 24]);
    }
    assert_eq!(std::mem::offset_of!(ChunkStatic, coop_code), 72);
    assert_eq!(std::mem::offset_of!(VirtualGeqState, eq_coefficient), 24);
}

// ---- aggregation (aggregate.cu) ------------------------------------------------------------------

#[test]
fn aggregate_partials() {
    let mut rng = Rng(1);
    for &n_triples in &[0usize, 1, 7, 31, 32, 33, 255, 256, 257, 1000, 4097] {
        let partials = rng.exts(3 * n_triples);
        let want: Vec<EF> =
            (0..3).map(|e| (0..n_triples).map(|b| partials[3 * b + e]).sum::<EF>()).collect();
        for &block in &[256usize, 96, 288, 32] {
            let (dp, out) = (Dev::upload(&partials), Dev::poisoned(3 * 16));
            let slots = (3 * n_triples) as u32;
            launch(
                kernels::zerocheck_aggregate_partials_kernel,
                dim(1, 1, 1),
                dim(block, 1, 1),
                &[arg(&dp.ptr), arg(&slots), arg(&out.ptr)],
                reduce_smem(block),
            );
            assert_same(&format!("aggregate n={n_triples} block={block}"), &out.download(3), &want);
        }
    }
}

#[test]
fn aggregate_partials_strided() {
    let mut rng = Rng(2);
    for &stride in &[12usize, 4, 1, 3] {
        for &groups in &[1usize, 2, 31, 33, 256, 257, 1500] {
            let partials = rng.exts(stride * groups);
            let want: Vec<EF> = (0..stride)
                .map(|e| (0..groups).map(|b| partials[b * stride + e]).sum::<EF>())
                .collect();
            for &block in &[256usize, 160] {
                let (dp, out) = (Dev::upload(&partials), Dev::poisoned(stride * 16));
                let (slots, st) = ((stride * groups) as u32, stride as u32);
                launch(
                    kernels::zerocheck_aggregate_partials_strided_kernel,
                    dim(stride, 1, 1),
                    dim(block, 1, 1),
                    &[arg(&dp.ptr), arg(&slots), arg(&st), arg(&out.ptr)],
                    reduce_smem(block),
                );
                assert_same(
                    &format!("strided stride={stride} groups={groups} block={block}"),
                    &out.download(stride),
                    &want,
                );
            }
        }
    }
}

// ---- VirtualGeq (geq_corrections.cu) -------------------------------------------------------------

fn random_geq_states(rng: &mut Rng, n: usize) -> Vec<VirtualGeqState> {
    let ex = rng.exts(2 * n);
    (0..n)
        .map(|i| VirtualGeqState {
            threshold: match i % 4 {
                0 => 0,
                1 => u32::MAX >> (i % 31),
                _ => rng.below(1 << 20) as u32,
            },
            num_vars: 1 + rng.below(30) as u32,
            // In practice geq_coefficient is 1; random values check the symbolic carry.
            geq_coefficient: if i % 3 == 0 { EF::one() } else { ex[2 * i] },
            eq_coefficient: ex[2 * i + 1],
        })
        .collect()
}

/// `slop_multilinear::VirtualGeq::fix_last_variable`, as `zerocheck_fix_geq_state` computes it.
fn fix_geq_model(s: VirtualGeqState, alpha: EF) -> VirtualGeqState {
    let eq = if s.threshold & 1 == 0 {
        (EF::one() - alpha) * s.eq_coefficient
    } else {
        alpha * (s.eq_coefficient + s.geq_coefficient) - s.geq_coefficient
    };
    VirtualGeqState {
        threshold: s.threshold >> 1,
        num_vars: s.num_vars - 1,
        eq_coefficient: eq,
        ..s
    }
}

#[test]
fn fix_geq_state() {
    let mut rng = Rng(3);
    for &n in &[1usize, 31, 32, 33, 127, 128, 129, 1000] {
        let states = random_geq_states(&mut rng, n);
        let alpha = rng.exts(1)[0];
        let want: Vec<_> = states.iter().map(|&s| fix_geq_model(s, alpha)).collect();
        let dev = Dev::upload(&states);
        let n32 = n as u32;
        // The launcher's shape (prover.rs: block 128) and a grid of 1 block of 32 with the excess
        // threads of the last block.
        launch(
            kernels::zerocheck_fix_geq_state_kernel,
            dim(n.div_ceil(128), 1, 1),
            dim(128, 1, 1),
            &[arg(&dev.ptr), arg(&n32), arg(&alpha)],
            0,
        );
        assert_same(&format!("fix_geq_state n={n}"), &dev.download(n), &want);
    }
}

fn geq_weight(idx: u32, s: &VirtualGeqState, lagr: EF) -> EF {
    if idx > s.threshold {
        lagr * s.geq_coefficient
    } else if idx == s.threshold {
        lagr * (s.geq_coefficient + s.eq_coefficient)
    } else {
        EF::zero()
    }
}

/// The CUDA bivariate node table (bivariate.cuh).
const NODES: [(u32, u32, u32); 12] = [
    (0, 2, 0),
    (0, 4, 0),
    (1, 2, 2),
    (1, 4, 4),
    (2, 0, 0),
    (2, 1, 2),
    (2, 2, 4),
    (2, 4, 8),
    (4, 0, 0),
    (4, 1, 4),
    (4, 2, 8),
    (4, 4, 16),
];

struct GeqCase {
    indices: Vec<u32>,
    states: Vec<VirtualGeqState>,
    pad_adj: Vec<EF>,
    lambda: Vec<EF>,
    layouts: Vec<ChipLayout>,
    lagrange: Vec<EF>,
    rest_point_dim: u32,
}

fn geq_case(rng: &mut Rng, n_chips: usize, rest_point_dim: u32) -> GeqCase {
    let mut states = random_geq_states(rng, n_chips);
    let limit = 1u64 << rest_point_dim;
    for (i, s) in states.iter_mut().enumerate() {
        // Thresholds inside the summed range, at its ends, and outside it.
        s.threshold = match i % 5 {
            0 => 0,
            1 => (2 * limit) as u32,
            2 => (2 * limit - 1) as u32,
            _ => rng.below(2 * limit + 3) as u32,
        };
    }
    let layouts = (0..n_chips)
        .map(|i| ChipLayout {
            height: match i % 4 {
                0 => 2,
                1 => (4 * limit + 6) as u32,
                _ => 2 * (1 + rng.below(3 * limit) as u32),
            },
            ..Default::default()
        })
        .collect();
    let indices = (0..n_chips as u32).filter(|i| i % 3 != 1).rev().collect();
    GeqCase {
        indices,
        states,
        pad_adj: rng.exts(n_chips),
        lambda: rng.exts(n_chips),
        layouts,
        lagrange: rng.exts(1 << rest_point_dim),
        rest_point_dim,
    }
}

fn run_geq(kernel: K, c: &GeqCase, block: usize, stride: usize) -> Vec<EF> {
    let n = c.indices.len();
    let bufs = [
        Dev::upload(&c.indices),
        Dev::upload(&c.states),
        Dev::upload(&c.pad_adj),
        Dev::upload(&c.lambda),
        Dev::upload(&c.layouts),
        Dev::upload(&c.lagrange),
    ];
    let out = Dev::poisoned(n * stride * 16);
    let (n32, rpd) = (n as u32, c.rest_point_dim);
    launch(
        kernel,
        dim(n, 1, 1),
        dim(block, 1, 1),
        &[
            arg(&bufs[0].ptr),
            arg(&n32),
            arg(&bufs[1].ptr),
            arg(&bufs[2].ptr),
            arg(&bufs[3].ptr),
            arg(&bufs[4].ptr),
            arg(&bufs[5].ptr),
            arg(&rpd),
            arg(&out.ptr),
        ],
        reduce_smem(block),
    );
    out.download(n * stride)
}

#[test]
fn geq_corrections() {
    let mut rng = Rng(4);
    for &(n_chips, rpd) in &[(1usize, 0u32), (5, 3), (40, 8), (17, 12)] {
        let c = geq_case(&mut rng, n_chips, rpd);
        let mut want = Vec::new();
        for &chip in &c.indices {
            let chip = chip as usize;
            let s = &c.states[chip];
            let in_limit = (c.layouts[chip].height / 2).min(1 << rpd);
            let (mut az, mut ao) = (EF::zero(), EF::zero());
            for row in 0..in_limit {
                let l = c.lagrange[row as usize];
                az += geq_weight(row << 1, s, l);
                ao += geq_weight(row << 1 | 1, s, l);
            }
            let coeff = c.lambda[chip] * c.pad_adj[chip];
            for ep in [0, 2, 4] {
                want.push(-(coeff * (az + times(ao - az, ep))));
            }
        }
        for &block in &[256usize, 96] {
            let got = run_geq(kernels::zerocheck_geq_corrections_kernel, &c, block, 3);
            assert_same(&format!("geq n={n_chips} rpd={rpd} block={block}"), &got, &want);
        }
    }
}

#[test]
fn geq_corrections_bivariate() {
    let mut rng = Rng(5);
    for &(n_chips, rpd) in &[(1usize, 0u32), (5, 3), (40, 8), (17, 11)] {
        let c = geq_case(&mut rng, n_chips, rpd);
        let mut want = Vec::new();
        for &chip in &c.indices {
            let chip = chip as usize;
            let s = &c.states[chip];
            let in_limit = c.layouts[chip].height.div_ceil(4).min(1 << rpd);
            let mut a = [EF::zero(); 4];
            for quad in 0..in_limit {
                let l = c.lagrange[quad as usize];
                for (corner, acc) in a.iter_mut().enumerate() {
                    *acc += geq_weight(quad << 2 | corner as u32, s, l);
                }
            }
            let coeff = c.lambda[chip] * c.pad_adj[chip];
            let (ax, ay) = (a[2] - a[0], a[1] - a[0]);
            let axy = (a[3] - a[2]) - ay;
            for &(cx, cy, cxy) in &NODES {
                let sv = a[0] + times(ax, cx) + times(ay, cy) + times(axy, cxy);
                want.push(-(coeff * sv));
            }
        }
        for &block in &[256usize, 224] {
            let got = run_geq(kernels::zerocheck_geq_corrections_bivariate_kernel, &c, block, 12);
            assert_same(&format!("geq biv n={n_chips} rpd={rpd} block={block}"), &got, &want);
        }
    }
}

// ---- traces and chips (gkr sweeps, column tile) --------------------------------------------------

/// A trace buffer in the base or the extension field, with the model's view in the extension.
enum Trace {
    Felt(Vec<F>),
    Ext(Vec<EF>),
}

impl Trace {
    fn random(rng: &mut Rng, n: usize, ext: bool) -> Self {
        if ext {
            Trace::Ext(rng.exts(n))
        } else {
            Trace::Felt(rng.felts(n))
        }
    }

    fn get(&self, i: u64) -> EF {
        match self {
            Trace::Felt(v) => ef(v[i as usize]),
            Trace::Ext(v) => v[i as usize],
        }
    }

    fn upload(&self) -> Dev {
        match self {
            Trace::Felt(v) => Dev::upload(v),
            Trace::Ext(v) => Dev::upload(v),
        }
    }
}

/// Chips laid out in one trace buffer: per chip a main region then a preprocessed region,
/// column-major with `height` elements per column.
struct Chips {
    layouts: Vec<ChipLayout>,
    gkr: Vec<ChipGkrInfo>,
    trace: Trace,
}

fn chips(rng: &mut Rng, shapes: &[(u32, u32, u32)], ext: bool) -> Chips {
    let mut layouts = Vec::new();
    let mut gkr = Vec::new();
    let mut offset = 0u64;
    for &(main_width, prep_width, height) in shapes {
        let main_ptr = offset;
        offset += u64::from(main_width) * u64::from(height);
        let preprocessed_ptr = offset;
        offset += u64::from(prep_width) * u64::from(height);
        layouts.push(ChipLayout { main_ptr, preprocessed_ptr, height, pad: 0 });
        gkr.push(ChipGkrInfo { main_width, prep_width });
    }
    // A few extra elements after the last chip, so an unguarded read past a chip would read
    // values the model does not use (and differ).
    let trace = Trace::random(rng, offset as usize + 64, ext);
    Chips { layouts, gkr, trace }
}

/// sequential.cuh interp_load_pair: node e in {0, 1, 2} is the point {0, 2, 4}.
fn interp(t: &Trace, base: u64, col: u32, height: u32, row: u32, e: u32) -> EF {
    let i = base + u64::from(col) * u64::from(height) + u64::from(row << 1);
    let (z, o) = (t.get(i), t.get(i + 1));
    z + times(o - z, 2 * e)
}

/// Dispatch tiles: per chip, tiles of at most `tile` rows (or quads) over [0, rows(chip)).
fn dispatch(rows: &[u32], tile: u32) -> Vec<BlockDispatch> {
    let mut d = Vec::new();
    for (chip, &n) in rows.iter().enumerate() {
        let mut off = 0;
        while off < n {
            let take = tile.min(n - off);
            d.push(BlockDispatch { chunk_id: chip as u32, row_offset: off, n_rows: take });
            off += take;
        }
    }
    d
}

struct GkrInputs {
    powers: Vec<EF>,
    lagrange: Vec<EF>,
    lambda: Vec<EF>,
}

fn gkr_inputs(rng: &mut Rng, max_width: usize, n_chips: usize, rpd: u32) -> GkrInputs {
    GkrInputs {
        powers: rng.exts(max_width),
        lagrange: rng.exts(1 << rpd),
        lambda: rng.exts(n_chips),
    }
}

/// Runs a GKR sweep (`zerocheck_gkr_sweep_*` with grid z = 3, or the corner sweep) with block 256
/// and returns `stride` partials per block.
fn run_gkr(
    kernel: K,
    c: &Chips,
    g: &GkrInputs,
    disp: &[BlockDispatch],
    rpd: u32,
    gz: usize,
    stride: usize,
) -> Vec<EF> {
    // The launchers' block (GKR_SWEEP_BLOCK_SIZE; the kernels refuse any other).
    let block = 256;
    let bufs = [
        Dev::upload(disp),
        Dev::upload(&c.layouts),
        Dev::upload(&c.gkr),
        c.trace.upload(),
        Dev::upload(&g.powers),
        Dev::upload(&g.lagrange),
        Dev::upload(&g.lambda),
    ];
    let out = Dev::poisoned(disp.len() * stride * 16);
    launch(
        kernel,
        dim(disp.len(), 1, gz),
        dim(block, 1, 1),
        &[
            arg(&bufs[0].ptr),
            arg(&bufs[1].ptr),
            arg(&bufs[2].ptr),
            arg(&bufs[3].ptr),
            arg(&bufs[4].ptr),
            arg(&bufs[5].ptr),
            arg(&bufs[6].ptr),
            arg(&rpd),
            arg(&out.ptr),
        ],
        reduce_smem(block),
    );
    out.download(disp.len() * stride)
}

/// Chip shapes (main width, preprocessed width, height): narrow (total <= 32), exactly 32, just
/// wide, wide (thousands of columns), main-only and preprocessed-only.
const GKR_SHAPES: &[(u32, u32, u32)] = &[
    (1, 0, 2),
    (5, 3, 64),
    (32, 0, 34),
    (20, 12, 130),
    (33, 0, 200),
    (0, 40, 66),
    (300, 17, 96),
    (2100, 0, 8),
];

#[test]
fn gkr_sweep() {
    let mut rng = Rng(6);
    for ext in [false, true] {
        for rpd in [2u32, 5, 7] {
            let c = chips(&mut rng, GKR_SHAPES, ext);
            let g = gkr_inputs(&mut rng, 2200, GKR_SHAPES.len(), rpd);
            let rows: Vec<u32> = c.layouts.iter().map(|l| l.height / 2).collect();
            let disp = dispatch(&rows, 37);
            let mut want = vec![EF::zero(); 3 * disp.len()];
            for (b, d) in disp.iter().enumerate() {
                let chip = d.chunk_id as usize;
                let (lay, gi) = (c.layouts[chip], c.gkr[chip]);
                for e in 0..3u32 {
                    let mut sum = EF::zero();
                    for row in d.row_offset..d.row_offset + d.n_rows {
                        let mut acc = EF::zero();
                        for i in 0..gi.main_width {
                            acc += g.powers[i as usize]
                                * interp(&c.trace, lay.main_ptr, i, lay.height, row, e);
                        }
                        for i in 0..gi.prep_width {
                            acc += g.powers[(gi.main_width + i) as usize]
                                * interp(&c.trace, lay.preprocessed_ptr, i, lay.height, row, e);
                        }
                        if row < 1 << rpd {
                            sum += acc * g.lagrange[row as usize];
                        }
                    }
                    want[3 * b + e as usize] = sum * g.lambda[chip];
                }
            }
            let kernel = if ext {
                kernels::zerocheck_gkr_sweep_ext_kernel
            } else {
                kernels::zerocheck_gkr_sweep_kb_kernel
            };
            let got = run_gkr(kernel, &c, &g, &disp, rpd, 3, 3);
            assert_same(&format!("gkr_sweep ext={ext} rpd={rpd}"), &got, &want);
        }
    }
}

#[test]
fn gkr_corner_sweep() {
    let mut rng = Rng(7);
    // Narrow (<= 256 columns) and wide, heights that are and are not multiples of four.
    let shapes: &[(u32, u32, u32)] = &[
        (1, 0, 2),
        (5, 3, 66),
        (200, 56, 64),
        (250, 7, 98),
        (257, 0, 36),
        (0, 300, 42),
        (1200, 33, 10),
    ];
    for rpd in [1u32, 3, 5] {
        let c = chips(&mut rng, shapes, false);
        let g = gkr_inputs(&mut rng, 1300, shapes.len(), rpd);
        let quads: Vec<u32> = c.layouts.iter().map(|l| l.height.div_ceil(4)).collect();
        let disp = dispatch(&quads, 5);
        let mut want = Vec::new();
        for d in &disp {
            let chip = d.chunk_id as usize;
            let (lay, gi) = (c.layouts[chip], c.gkr[chip]);
            let mut acc = [EF::zero(); 4];
            for quad in d.row_offset..d.row_offset + d.n_rows {
                if quad >= 1 << rpd {
                    continue;
                }
                let w = g.lagrange[quad as usize] * g.lambda[chip];
                for (corner, a) in acc.iter_mut().enumerate() {
                    let idx = (quad << 2) | corner as u32;
                    if idx >= lay.height {
                        continue;
                    }
                    let mut s = EF::zero();
                    let col_elem = |base: u64, col: u32| {
                        c.trace.get(base + u64::from(col) * u64::from(lay.height) + u64::from(idx))
                    };
                    for i in 0..gi.main_width {
                        s += g.powers[i as usize] * col_elem(lay.main_ptr, i);
                    }
                    for i in 0..gi.prep_width {
                        s += g.powers[(gi.main_width + i) as usize]
                            * col_elem(lay.preprocessed_ptr, i);
                    }
                    *a += s * w;
                }
            }
            want.extend(acc);
        }
        let got = run_gkr(kernels::zerocheck_gkr_corner_sweep_kb_kernel, &c, &g, &disp, rpd, 1, 4);
        assert_same(&format!("corner sweep rpd={rpd}"), &got, &want);
    }
}

// ---- ColumnTile (column_tile.cu) -----------------------------------------------------------------

#[test]
fn column_tile() {
    let mut rng = Rng(8);
    let shapes: &[(u32, u32, u32)] = &[(7, 4, 128), (3, 0, 34), (1, 5, 1026)];
    for ext in [false, true] {
        let c = chips(&mut rng, shapes, ext);
        for (chip, &(main_w, prep_w, height)) in shapes.iter().enumerate() {
            let n_leaves = 9;
            let leaves: Vec<LeafRef> = (0..n_leaves)
                .map(|i| {
                    let main = prep_w == 0 || (i % 2 == 0 && main_w > 0);
                    let width = if main { main_w } else { prep_w };
                    LeafRef {
                        source: if main { LEAF_MAIN } else { LEAF_PREP },
                        pad: 0xee,
                        col: rng.below(u64::from(width)) as u32,
                    }
                })
                .collect();
            let consts = rng.felts(6);
            let publics: Vec<u32> = (0..4).map(|_| rng.below(10) as u32).collect();
            let public_values = rng.felts(10);
            let alphas = rng.exts(40);
            let lambda = rng.exts(shapes.len());
            for &(n_terms, row_start, row_count, rpd, block, grid) in &[
                (1u32, 0u32, 1u32, 0u32, 128usize, 1usize),
                (13, 0, height / 2, 6, 128, 4),
                (5, 3, height / 2 - 3, 10, 128, 2),
                (40, 0, height / 2, 4, 96, 3),
            ] {
                let terms: Vec<ColumnTermEntry> = (0..n_terms)
                    .map(|i| {
                        let kind = i % 2;
                        let negate = if i % 3 == 0 { 0x8000_0000 } else { 0 };
                        ColumnTermEntry {
                            leaf_idx: rng.below(n_leaves) as u32,
                            coeff_kind: kind | negate,
                            coeff_idx: rng.below(if kind == 0 { 6 } else { 4 }) as u32,
                            alpha_idx: rng.below(40) as u32,
                        }
                    })
                    .collect();
                let lagrange = rng.exts(1 << rpd);
                let lay = c.layouts[chip];
                // The model's sum over (term, row), split by block like the kernel's grid-stride.
                let total = u64::from(n_terms) * u64::from(row_count);
                let stride = (block * grid) as u64;
                let mut want = vec![EF::zero(); 3 * grid];
                for lane in 0..total {
                    let b = ((lane % stride) / block as u64) as usize;
                    let term = terms[(lane / u64::from(row_count)) as usize];
                    let row = row_start + (lane % u64::from(row_count)) as u32;
                    let leaf = leaves[term.leaf_idx as usize];
                    let base =
                        if leaf.source == LEAF_MAIN { lay.main_ptr } else { lay.preprocessed_ptr };
                    let mut coeff = if term.coeff_kind & 0x7fff_ffff == 0 {
                        consts[term.coeff_idx as usize]
                    } else {
                        public_values[publics[term.coeff_idx as usize] as usize]
                    };
                    if term.coeff_kind & 0x8000_0000 != 0 {
                        coeff = -coeff;
                    }
                    if row < 1 << rpd {
                        let w = lagrange[row as usize] * lambda[chip];
                        for e in 0..3u32 {
                            let v = interp(&c.trace, base, leaf.col, lay.height, row, e);
                            want[3 * b + e as usize] +=
                                alphas[term.alpha_idx as usize] * v * coeff * w;
                        }
                    }
                }
                let bufs = [
                    Dev::upload(&terms),
                    Dev::upload(&leaves),
                    Dev::upload(&consts),
                    Dev::upload(&publics),
                    c.trace.upload(),
                    Dev::upload(&c.layouts),
                    Dev::upload(&public_values),
                    Dev::upload(&alphas),
                    Dev::upload(&lagrange),
                    Dev::upload(&lambda),
                ];
                let out = Dev::poisoned(3 * grid * 16);
                let chip32 = chip as u32;
                let kernel = if ext {
                    kernels::zerocheck_column_tile_ext_kernel
                } else {
                    kernels::zerocheck_column_tile_kb_kernel
                };
                launch(
                    kernel,
                    dim(grid, 1, 1),
                    dim(block, 1, 1),
                    &[
                        arg(&bufs[0].ptr),
                        arg(&n_terms),
                        arg(&bufs[1].ptr),
                        arg(&bufs[2].ptr),
                        arg(&bufs[3].ptr),
                        arg(&bufs[4].ptr),
                        arg(&bufs[5].ptr),
                        arg(&bufs[6].ptr),
                        arg(&bufs[7].ptr),
                        arg(&bufs[8].ptr),
                        arg(&bufs[9].ptr),
                        arg(&chip32),
                        arg(&rpd),
                        arg(&row_start),
                        arg(&row_count),
                        arg(&out.ptr),
                    ],
                    reduce_smem(block),
                );
                assert_same(
                    &format!("column_tile ext={ext} chip={chip} terms={n_terms} rows={row_count}"),
                    &out.download(3 * grid),
                    &want,
                );
            }
        }
    }
}

// ---- padded_row_adjustment (pad_adj.cu) ----------------------------------------------------------

const OPS: u8 = 8;
const OP_LEAF: u8 = 0;
const OP_CONST: u8 = 1;
const OP_PUBLIC: u8 = 2;
const OP_ADD: u8 = 3;
const OP_SUB: u8 = 4;
const OP_MUL: u8 = 5;
const OP_NEG: u8 = 6;
const OP_MUL_CONST: u8 = 7;

/// One chunk's bytecode, its asserts and its level schedule (when it has one).
struct Chunk {
    instrs: Vec<DagInstr>,
    consts: Vec<F>,
    publics: Vec<u32>,
    assert_pos: Vec<u16>,
    assert_alphas: Vec<u32>,
    alpha_offset: u32,
    /// The level schedule (SSA chunks only).
    coop: Option<Coop>,
}

/// A chunk's level schedule (`ChunkStatic::coop_*`).
struct Coop {
    code: Vec<[u32; 2]>,
    level_starts: Vec<u16>,
    assert_slots: Vec<u16>,
    n_phys: u32,
}

/// One operation of the bytecode on values, at the zero trace.
fn apply(op: u8, a: F, b: F, c: &Chunk, ai: u16, bi: u16, public_values: &[F]) -> F {
    match op {
        OP_LEAF => F::zero(),
        OP_CONST => c.consts[ai as usize],
        OP_PUBLIC => public_values[c.publics[ai as usize] as usize],
        OP_ADD => a + b,
        OP_SUB => a - b,
        OP_MUL => a * b,
        OP_NEG => F::zero() - a,
        OP_MUL_CONST => a * c.consts[bi as usize],
        _ => unreachable!(),
    }
}

/// Picks an operation and operands; registers are read only after a write (`written`).
fn random_op(rng: &mut Rng, written: &[u16], n_consts: u16, n_publics: u16) -> (u8, u16, u16) {
    let op = if written.is_empty() { rng.below(3) as u8 } else { rng.below(u64::from(OPS)) as u8 };
    let reg = |rng: &mut Rng| written[rng.below(written.len() as u64) as usize];
    match op {
        OP_LEAF => (op, rng.next() as u16, rng.next() as u16),
        OP_CONST => (op, rng.below(u64::from(n_consts)) as u16, rng.next() as u16),
        OP_PUBLIC => (op, rng.below(u64::from(n_publics)) as u16, rng.next() as u16),
        OP_NEG => (op, reg(rng), rng.next() as u16),
        OP_MUL_CONST => (op, reg(rng), rng.below(u64::from(n_consts)) as u16),
        _ => (op, reg(rng), reg(rng)),
    }
}

/// A chunk with register reuse in [0, max_reg): the sequential interpreter's shape.
fn random_chunk(rng: &mut Rng, n_instrs: usize, max_reg: u16) -> Chunk {
    let consts = rng.felts(11);
    let publics: Vec<u32> = (0..5).map(|_| rng.below(9) as u32).collect();
    let mut written: Vec<u16> = Vec::new();
    let mut instrs = Vec::new();
    let (mut assert_pos, mut assert_alphas) = (Vec::new(), Vec::new());
    for i in 0..n_instrs {
        let (opcode, a, b) = random_op(rng, &written, 11, 5);
        let out = rng.below(u64::from(max_reg)) as u16;
        if !written.contains(&out) {
            written.push(out);
        }
        // Random forwarding flags: pad_adj must ignore them.
        instrs.push(DagInstr { opcode, pad: rng.below(8) as u8, out, a, b });
        // 0, 1 or 2 asserts rooted at instruction i.
        for _ in 0..[0, 0, 1, 2][rng.below(4) as usize] {
            assert_pos.push(i as u16);
            assert_alphas.push(rng.below(50) as u32);
        }
    }
    Chunk {
        instrs,
        consts,
        publics,
        assert_pos,
        assert_alphas,
        alpha_offset: rng.below(14) as u32,
        coop: None,
    }
}

/// An SSA chunk (one slot per value) in level order, with its level schedule: the cooperative
/// kernel's shape, which the sequential kernel also runs (registers = slots).
fn ssa_chunk(rng: &mut Rng, n_values: usize) -> Chunk {
    let consts = rng.felts(11);
    let publics: Vec<u32> = (0..5).map(|_| rng.below(9) as u32).collect();
    // Values in creation order, with their levels.
    let mut defs: Vec<(u8, u16, u16, u32)> = Vec::new();
    let mut written = Vec::new();
    for v in 0..n_values {
        let (op, a, b) = random_op(rng, &written, 11, 5);
        let level = match op {
            OP_LEAF | OP_CONST | OP_PUBLIC => 0,
            OP_NEG | OP_MUL_CONST => defs[a as usize].3 + 1,
            _ => defs[a as usize].3.max(defs[b as usize].3) + 1,
        };
        defs.push((op, a, b, level));
        written.push(v as u16);
    }
    // Level order; slots keep the creation index.
    let mut order: Vec<usize> = (0..n_values).collect();
    order.sort_by_key(|&v| (defs[v].3, v));
    let n_levels = defs.iter().map(|d| d.3).max().map_or(0, |m| m + 1);
    let mut level_starts = vec![0u16; n_levels as usize + 1];
    for &v in &order {
        level_starts[defs[v].3 as usize + 1] += 1;
    }
    for l in 0..n_levels as usize {
        level_starts[l + 1] += level_starts[l];
    }
    let mut instrs = Vec::new();
    let mut coop_code = Vec::new();
    for &v in &order {
        let (op, a, b, _) = defs[v];
        instrs.push(DagInstr { opcode: op, pad: 0, out: v as u16, a, b });
        coop_code.push([u32::from(op) | (u32::from(a) << 16), u32::from(b) | ((v as u32) << 16)]);
    }
    let (mut assert_pos, mut assert_alphas, mut assert_slots) =
        (Vec::new(), Vec::new(), Vec::new());
    for (pos, &v) in order.iter().enumerate() {
        if rng.below(3) == 0 {
            assert_pos.push(pos as u16);
            assert_alphas.push(rng.below(50) as u32);
            assert_slots.push(v as u16);
        }
    }
    Chunk {
        instrs,
        consts,
        publics,
        assert_pos,
        assert_alphas,
        alpha_offset: rng.below(14) as u32,
        coop: Some(Coop { code: coop_code, level_starts, assert_slots, n_phys: n_values as u32 }),
    }
}

/// The model: run the bytecode at the zero trace and sum the asserts.
fn pad_adj_model(c: &Chunk, alphas: &[EF], public_values: &[F]) -> EF {
    let mut regs = vec![F::zero(); 1024];
    let mut acc = EF::zero();
    let mut k = 0;
    for (i, ins) in c.instrs.iter().enumerate() {
        let x = apply(
            ins.opcode,
            regs[ins.a as usize % 1024],
            regs[ins.b as usize % 1024],
            c,
            ins.a,
            ins.b,
            public_values,
        );
        regs[ins.out as usize] = x;
        while k < c.assert_pos.len() && c.assert_pos[k] as usize == i {
            acc += alphas[(c.alpha_offset + c.assert_alphas[k]) as usize] * x;
            k += 1;
        }
    }
    acc
}

/// The chunks' buffers on the device and their `ChunkStatic` table.
struct DevChunks {
    _bufs: Vec<Dev>,
    statics: Dev,
}

fn upload_chunks(chunks: &[Chunk]) -> DevChunks {
    let mut bufs = Vec::new();
    let mut statics = Vec::new();
    let mut keep = |d: Dev| {
        let a = d.addr();
        bufs.push(d);
        a
    };
    for (i, c) in chunks.iter().enumerate() {
        let mut s = ChunkStatic {
            instrs: keep(Dev::upload(&c.instrs)),
            leaves: 0,
            consts: keep(Dev::upload(&c.consts)),
            publics: keep(Dev::upload(&c.publics)),
            assert_pos: keep(Dev::upload(&c.assert_pos)),
            assert_alphas: keep(Dev::upload(&c.assert_alphas)),
            n_instrs: c.instrs.len() as u32,
            n_asserts: c.assert_pos.len() as u32,
            chip_idx: i as u32,
            chip_alpha_offset: c.alpha_offset,
            ..Default::default()
        };
        if let Some(coop) = &c.coop {
            s.coop_code = keep(Dev::upload(&coop.code));
            s.coop_level_starts = keep(Dev::upload(&coop.level_starts));
            s.coop_assert_slots = keep(Dev::upload(&coop.assert_slots));
            s.coop_n_levels = (coop.level_starts.len() - 1) as u32;
            s.coop_n_phys = coop.n_phys;
        }
        statics.push(s);
    }
    DevChunks { _bufs: bufs, statics: Dev::upload(&statics) }
}

fn run_pad_adj(kernel: K, chunks: &[Chunk], alphas: &[EF], pv: &[F], coop: bool) -> Vec<EF> {
    let dc = upload_chunks(chunks);
    let (dpv, dal) = (Dev::upload(pv), Dev::upload(alphas));
    let out = Dev::poisoned(chunks.len() * 16);
    let n = chunks.len() as u32;
    let args = [arg(&dc.statics.ptr), arg(&n), arg(&dpv.ptr), arg(&dal.ptr), arg(&out.ptr)];
    if coop {
        let max_phys =
            chunks.iter().map(|c| c.coop.as_ref().unwrap().n_phys).max().unwrap() as usize;
        launch(kernel, dim(chunks.len(), 1, 1), dim(32, 1, 1), &args, (max_phys * 4).max(32));
    } else {
        launch(kernel, dim(chunks.len().div_ceil(64), 1, 1), dim(64, 1, 1), &args, 0);
    }
    out.download(chunks.len())
}

const PAD_ADJ_TIERS: [(u16, K); 6] = [
    (32, kernels::zerocheck_pad_adj_32_kernel),
    (64, kernels::zerocheck_pad_adj_64_kernel),
    (128, kernels::zerocheck_pad_adj_128_kernel),
    (256, kernels::zerocheck_pad_adj_256_kernel),
    (512, kernels::zerocheck_pad_adj_512_kernel),
    (1024, kernels::zerocheck_pad_adj_1024_kernel),
];

#[test]
fn pad_adj_tiers() {
    let mut rng = Rng(9);
    let pv = rng.felts(9);
    let alphas = rng.exts(64);
    for (max_reg, kernel) in PAD_ADJ_TIERS {
        // Register numbers up to the tier's top register; chunk counts across a 64-thread block.
        for &(n_chunks, n_instrs) in &[(1usize, 1usize), (3, 40), (65, 300), (130, 25)] {
            let chunks: Vec<Chunk> = (0..n_chunks)
                .map(|i| random_chunk(&mut rng, if i % 7 == 6 { 0 } else { n_instrs }, max_reg))
                .collect();
            let want: Vec<EF> = chunks.iter().map(|c| pad_adj_model(c, &alphas, &pv)).collect();
            let got = run_pad_adj(kernel, &chunks, &alphas, &pv, false);
            assert_same(
                &format!("pad_adj<{max_reg}> chunks={n_chunks} instrs={n_instrs}"),
                &got,
                &want,
            );
        }
    }
}

#[test]
fn pad_adj_coop_matches_the_sequential_kernel() {
    let mut rng = Rng(10);
    let pv = rng.felts(9);
    let alphas = rng.exts(64);
    for &(n_chunks, n_values) in &[(1usize, 1usize), (4, 37), (9, 700), (2, 1024)] {
        let chunks: Vec<Chunk> = (0..n_chunks).map(|_| ssa_chunk(&mut rng, n_values)).collect();
        let want: Vec<EF> = chunks.iter().map(|c| pad_adj_model(c, &alphas, &pv)).collect();
        let coop = run_pad_adj(kernels::zerocheck_pad_adj_coop_kernel, &chunks, &alphas, &pv, true);
        assert_same(&format!("pad_adj_coop chunks={n_chunks} values={n_values}"), &coop, &want);
        let seq = run_pad_adj(kernels::zerocheck_pad_adj_1024_kernel, &chunks, &alphas, &pv, false);
        assert_same(&format!("pad_adj<1024> (SSA) values={n_values}"), &seq, &want);
    }
}

// ---- fault paths (child processes) ---------------------------------------------------------------

fn is_child() -> bool {
    std::env::var("I3A_CHILD").is_ok_and(|v| v == "1")
}

fn run_child(name: &str) -> String {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1"]);
    cmd.env("I3A_CHILD", "1");
    cmd.env_remove("SP1_METAL_DEBUG");
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("I3A CHILD DONE"), "{text}");
    text
}

/// Syncs, expects a fault naming `kernel`, and clears the device error.
fn expect_fault(kernel: &str) -> String {
    // SAFETY: the default stream.
    let e = unsafe { cuda_stream_synchronize(DEFAULT_STREAM) };
    let msg = message_of(e).unwrap_or_default();
    assert!(e != status::SUCCESS, "the fault of {kernel} was not reported");
    assert!(msg.contains(kernel), "{msg}");
    sp1_gpu_sys::metal::stream::clear_device_error();
    msg
}

#[test]
fn pad_adj_faults_on_bad_bytecode() {
    run_child("child_pad_adj_bad_bytecode");
}

#[test]
#[ignore = "child process of pad_adj_faults_on_bad_bytecode"]
fn child_pad_adj_bad_bytecode() {
    assert!(is_child());
    let mut rng = Rng(11);
    let pv = rng.felts(9);
    let alphas = rng.exts(64);
    // A register above the tier, then an unknown opcode: each raises a fault and writes nothing.
    let mut bad_reg = random_chunk(&mut rng, 10, 32);
    bad_reg.instrs[3].out = 32;
    let mut bad_op = random_chunk(&mut rng, 10, 32);
    bad_op.instrs[5].opcode = 9;
    for (what, chunk, code) in [("register", bad_reg, "index"), ("opcode", bad_op, "trap")] {
        let dc = upload_chunks(std::slice::from_ref(&chunk));
        let (dpv, dal) = (Dev::upload(&pv), Dev::upload(&alphas));
        let out = Dev::zeroed(16);
        let n = 1u32;
        launch(
            kernels::zerocheck_pad_adj_32_kernel,
            dim(1, 1, 1),
            dim(64, 1, 1),
            &[arg(&dc.statics.ptr), arg(&n), arg(&dpv.ptr), arg(&dal.ptr), arg(&out.ptr)],
            0,
        );
        let msg = expect_fault("zerocheck_pad_adj_32_kernel");
        assert!(msg.to_lowercase().contains(code), "{what}: {msg}");
        let got: Vec<EF> = out.download(1);
        assert_eq!(got[0], EF::zero(), "{what}: the kernel wrote output after the fault");
    }
    // An exhausted VirtualGeq state (CUDA traps; the host panics).
    let mut states = random_geq_states(&mut rng, 3);
    states[1].num_vars = 0;
    let dev = Dev::upload(&states);
    let (n, alpha) = (3u32, rng.exts(1)[0]);
    launch(
        kernels::zerocheck_fix_geq_state_kernel,
        dim(1, 1, 1),
        dim(32, 1, 1),
        &[arg(&dev.ptr), arg(&n), arg(&alpha)],
        0,
    );
    expect_fault("zerocheck_fix_geq_state_kernel");
    assert_eq!(dev.download::<VirtualGeqState>(3)[1], states[1], "the exhausted state changed");
    // A GKR sweep with a block other than 256 (its wide path counts warps from 256).
    let c = chips(&mut rng, &[(40, 0, 8)], false);
    let g = gkr_inputs(&mut rng, 40, 1, 2);
    let disp = dispatch(&[4], 4);
    let bufs = [
        Dev::upload(&disp),
        Dev::upload(&c.layouts),
        Dev::upload(&c.gkr),
        c.trace.upload(),
        Dev::upload(&g.powers),
        Dev::upload(&g.lagrange),
        Dev::upload(&g.lambda),
    ];
    let out = Dev::zeroed(3 * 16);
    let rpd = 2u32;
    let mut a: Vec<*mut c_void> = bufs.iter().map(|b| arg(&b.ptr)).collect();
    a.push(arg(&rpd));
    a.push(arg(&out.ptr));
    launch(kernels::zerocheck_gkr_sweep_kb_kernel, dim(1, 1, 3), dim(128, 1, 1), &a, 64);
    expect_fault("zerocheck_gkr_sweep_kb_kernel");
    assert!(out.download::<EF>(3).iter().all(|v| *v == EF::zero()));
    println!("I3A CHILD DONE");
}

// ---- jagged MLE (jagged_mle.cu, jagged.cuh) -----------------------------------------------------

/// A jagged MLE on the host: per column a pair height (even), pairs `start..start+h` of the
/// column index, data of 2 * total pairs.
struct HostJagged<T> {
    heights: Vec<u32>,
    starts: Vec<u32>,
    col_index: Vec<u32>,
    data: Vec<T>,
}

fn jagged_layout(heights: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut starts = vec![0u32];
    let mut col_index = Vec::new();
    for (c, &h) in heights.iter().enumerate() {
        starts.push(starts[c] + h);
        col_index.extend(std::iter::repeat_n(c as u32, h as usize));
    }
    (starts, col_index)
}

/// The fold-metadata recurrence of the jagged layout: `h.div_ceil(4) * 2` pairs after a fold.
fn folded_heights(heights: &[u32]) -> Vec<u32> {
    heights.iter().map(|h| h.div_ceil(4) * 2).collect()
}

/// fixLastVariableTwoPadding over every pair, on the host.
fn fold_model<T: Copy>(j: &HostJagged<T>, alpha: EF, to_ext: impl Fn(T) -> EF) -> HostJagged<EF> {
    let heights = folded_heights(&j.heights);
    let (starts, col_index) = jagged_layout(&heights);
    let mut data = vec![EF::zero(); 2 * *starts.last().unwrap() as usize];
    for (c, &h) in j.heights.iter().enumerate() {
        let (si, so) = (j.starts[c] as usize, 2 * starts[c] as usize);
        for r in 0..h as usize {
            let (z, o) = (to_ext(j.data[2 * (si + r)]), to_ext(j.data[2 * (si + r) + 1]));
            data[so + r] = alpha * (o - z) + z;
        }
    }
    HostJagged { heights, starts, col_index, data }
}

fn random_heights(rng: &mut Rng, n: usize, max: u64) -> Vec<u32> {
    (0..n)
        .map(|i| match i % 6 {
            0 => 2,
            1 => 4,
            2 => 6,
            _ => 2 * (1 + rng.below(max) as u32),
        })
        .collect()
}

/// Uploads a jagged MLE; returns its buffers.
fn upload_jagged<T: Copy>(j: &HostJagged<T>) -> [Dev; 3] {
    [Dev::upload(&j.col_index), Dev::upload(&j.starts), Dev::upload(&j.data)]
}

fn raw(b: &[Dev; 3]) -> JaggedRaw {
    JaggedRaw { col_index: b[0].addr(), start_indices: b[1].addr(), data: b[2].addr() }
}

/// An output jagged MLE: poisoned column index and data, the given start indices.
fn output_jagged(starts: &[u32]) -> [Dev; 3] {
    let total = *starts.last().unwrap() as usize;
    [Dev::poisoned(4 * total), Dev::upload(starts), Dev::poisoned(2 * 16 * total)]
}

fn check_jagged(what: &str, out: &[Dev; 3], want: &HostJagged<EF>) {
    let total = want.col_index.len();
    assert_same(&format!("{what}: col_index"), &out[0].download::<u32>(total), &want.col_index);
    assert_same(&format!("{what}: data"), &out[2].download::<EF>(2 * total), &want.data);
}

/// Launch shape of `evaluate_jagged_fix_last_variable` (primitives.rs): block 256, grid
/// max(ceil(n / 2^16), 2 x cores); plus a single small block to exercise the grid-stride loop.
const FOLD_SHAPES: &[(usize, usize)] = &[(64, 256), (1, 32)];

#[test]
fn fix_last_variable_jagged() {
    let mut rng = Rng(12);
    for &n_cols in &[1usize, 5, 64, 300] {
        let heights = random_heights(&mut rng, n_cols, 300);
        let (starts, col_index) = jagged_layout(&heights);
        let pairs = *starts.last().unwrap() as usize;
        let alpha = rng.exts(1)[0];
        for ext in [false, true] {
            let (want, input) = if ext {
                let j = HostJagged {
                    heights: heights.clone(),
                    starts: starts.clone(),
                    col_index: col_index.clone(),
                    data: rng.exts(2 * pairs),
                };
                (fold_model(&j, alpha, |x| x), upload_jagged(&j))
            } else {
                let j = HostJagged {
                    heights: heights.clone(),
                    starts: starts.clone(),
                    col_index: col_index.clone(),
                    data: rng.felts(2 * pairs),
                };
                (fold_model(&j, alpha, ef), upload_jagged(&j))
            };
            for &(grid, block) in FOLD_SHAPES {
                let out = output_jagged(&want.starts);
                let (ri, ro, len) = (raw(&input), raw(&out), pairs as u32);
                let kernel = if ext {
                    kernels::fix_last_variable_jagged_ext
                } else {
                    kernels::fix_last_variable_jagged_felt
                };
                launch(
                    kernel,
                    dim(grid, 1, 1),
                    dim(block, 1, 1),
                    &[arg(&ri), arg(&ro), arg(&len), arg(&alpha)],
                    0,
                );
                check_jagged(&format!("fold ext={ext} cols={n_cols} grid={grid}"), &out, &want);
            }
        }
    }
}

#[test]
fn fix_last_two_variables_jagged_equals_two_folds() {
    let mut rng = Rng(13);
    for &n_cols in &[1usize, 7, 64, 200] {
        let heights = random_heights(&mut rng, n_cols, 400);
        let (starts, col_index) = jagged_layout(&heights);
        let pairs = *starts.last().unwrap() as usize;
        let j = HostJagged { heights, starts, col_index, data: rng.felts(2 * pairs) };
        let (a1, a2) = (rng.exts(1)[0], rng.exts(1)[0]);
        let want = fold_model(&fold_model(&j, a1, ef), a2, |x| x);
        let input = upload_jagged(&j);
        for &(grid, block) in FOLD_SHAPES {
            let out = output_jagged(&want.starts);
            let (ri, ro, quads) = (raw(&input), raw(&out), (pairs / 2) as u32);
            launch(
                kernels::fix_last_two_variables_jagged_felt,
                dim(grid, 1, 1),
                dim(block, 1, 1),
                &[arg(&ri), arg(&ro), arg(&quads), arg(&a1), arg(&a2)],
                0,
            );
            check_jagged(&format!("two folds cols={n_cols} grid={grid}"), &out, &want);
        }
    }
}

#[test]
fn jagged_info_kernels() {
    let mut rng = Rng(14);
    let heights = random_heights(&mut rng, 50, 200);
    let (starts, col_index) = jagged_layout(&heights);
    let pairs = *starts.last().unwrap() as usize;
    let values: Vec<u64> = (0..heights.len()).map(|_| rng.next()).collect();
    // initialize_jagged_info: both elements of every pair take their column's value.
    let info = [Dev::poisoned(4 * pairs), Dev::upload(&starts), Dev::poisoned(16 * pairs)];
    let dv = Dev::upload(&values);
    let (r, len, ncols) = (raw(&info), pairs as u32, heights.len() as u32);
    launch(
        kernels::initialize_jagged_info,
        dim(4, 1, 1),
        dim(128, 1, 1),
        &[arg(&r), arg(&dv.ptr), arg(&len), arg(&ncols)],
        0,
    );
    let data: Vec<u64> = col_index.iter().flat_map(|&c| [values[c as usize]; 2]).collect();
    assert_same("init info: col_index", &info[0].download::<u32>(pairs), &col_index);
    assert_same("init info: data", &info[2].download::<u64>(2 * pairs), &data);
    // fix_last_variable_jagged_info: the zero element, repeated into the padding.
    let folded = folded_heights(&heights);
    let (fstarts, fcols) = jagged_layout(&folded);
    let fpairs = *fstarts.last().unwrap() as usize;
    let mut fdata = vec![0u64; 2 * fpairs];
    for (c, &h) in heights.iter().enumerate() {
        let so = 2 * fstarts[c] as usize;
        for r in 0..h as usize {
            fdata[so + r] = data[2 * (starts[c] as usize + r)];
        }
        if h % 4 != 0 {
            fdata[so + h as usize] = fdata[so + h as usize - 1];
            fdata[so + h as usize + 1] = fdata[so + h as usize - 1];
        }
    }
    let out = [Dev::poisoned(4 * fpairs), Dev::upload(&fstarts), Dev::poisoned(16 * fpairs)];
    let (ri, ro) = (raw(&info), raw(&out));
    launch(
        kernels::fix_last_variable_jagged_info,
        dim(3, 1, 1),
        dim(64, 1, 1),
        &[arg(&ri), arg(&ro), arg(&len)],
        0,
    );
    assert_same("fold info: col_index", &out[0].download::<u32>(fpairs), &fcols);
    assert_same("fold info: data", &out[2].download::<u64>(2 * fpairs), &fdata);
}

/// evaluate_jagged_mle_chunked (primitives.rs): 2^15 pairs per block, block 256, dynamic
/// threadgroup memory for the reduction, 17 start indices and 16 column coefficients.
#[test]
fn jagged_eval_chunked() {
    const CHUNK: usize = 1 << 15;
    let smem = 256 / 32 * 16 + 17 * 4 + 16 * 16;
    let mut rng = Rng(15);
    // Few large columns (the threadgroup path), many tiny ones (more than 16 columns in a chunk:
    // the global path), and a mix spanning several chunks.
    let cases: Vec<Vec<u32>> = vec![
        vec![2],
        vec![70000, 2, 4000],
        (0..3000).map(|i| 2 * (1 + (i % 7))).collect(),
        random_heights(&mut rng, 40, 9000),
    ];
    for heights in cases {
        let (starts, col_index) = jagged_layout(&heights);
        let pairs = *starts.last().unwrap() as usize;
        let max_h = *heights.iter().max().unwrap() as usize;
        let (rowc, colc) = (rng.exts(2 * max_h), rng.exts(heights.len()));
        let n_chunks = pairs.div_ceil(CHUNK);
        for ext in [false, true] {
            let data: Vec<EF> = if ext {
                rng.exts(2 * pairs)
            } else {
                rng.felts(2 * pairs).into_iter().map(ef).collect()
            };
            let mut want = vec![EF::zero(); n_chunks];
            for i in 0..pairs {
                let c = col_index[i] as usize;
                let row = i - starts[c] as usize;
                want[i / CHUNK] +=
                    colc[c] * (rowc[2 * row] * data[2 * i] + rowc[2 * row + 1] * data[2 * i + 1]);
            }
            let dense = if ext {
                Dev::upload(&data)
            } else {
                let felts: Vec<F> = data.iter().map(|x| x.as_base_slice()[0]).collect();
                Dev::upload(&felts)
            };
            let bufs = [Dev::upload(&col_index), Dev::upload(&starts), dense];
            let (dr, dc) = (Dev::upload(&rowc), Dev::upload(&colc));
            let out = Dev::poisoned(n_chunks * 16);
            let (j, l, nc) = (raw(&bufs), pairs as u32, heights.len() as u32);
            let kernel = if ext {
                kernels::jagged_eval_kernel_chunked_ext
            } else {
                kernels::jagged_eval_kernel_chunked_felt
            };
            launch(
                kernel,
                dim(n_chunks, 1, 1),
                dim(256, 1, 1),
                &[arg(&j), arg(&dr.ptr), arg(&dc.ptr), arg(&l), arg(&nc), arg(&out.ptr)],
                smem,
            );
            assert_same(
                &format!("jagged eval ext={ext} cols={} pairs={pairs}", heights.len()),
                &out.download(n_chunks),
                &want,
            );
        }
    }
}

// ---- the largest tier (ignored: about 4 GiB of device memory; plain `gpu-run`) -----------------

/// 2^26 pairs (the 2^27-element trace of the 2^28 tier's folds): the felt fold, the two-variable
/// fold and the chunked evaluation, plus a GKR sweep over a 2^24-row chip, against the models.
#[test]
#[ignore = "largest tier: run alone under plain gpu-run (about 4 GiB GPU-resident)"]
fn largest_tier() {
    let mut rng = Rng(16);
    let heights: Vec<u32> = vec![(1 << 26) - 2000, 1000, 998, 2];
    let (starts, col_index) = jagged_layout(&heights);
    let pairs = *starts.last().unwrap() as usize;
    assert_eq!(pairs, 1 << 26);
    let j = HostJagged { heights, starts, col_index, data: rng.felts(2 * pairs) };
    let (a1, a2) = (rng.exts(1)[0], rng.exts(1)[0]);
    let input = upload_jagged(&j);
    let grid = 64usize.max(pairs.div_ceil(1 << 16));
    {
        let want = fold_model(&j, a1, ef);
        let out = output_jagged(&want.starts);
        let (ri, ro, len) = (raw(&input), raw(&out), pairs as u32);
        launch(
            kernels::fix_last_variable_jagged_felt,
            dim(grid, 1, 1),
            dim(256, 1, 1),
            &[arg(&ri), arg(&ro), arg(&len), arg(&a1)],
            0,
        );
        check_jagged("largest fold", &out, &want);
        let want2 = fold_model(&want, a2, |x| x);
        drop(out);
        let out = output_jagged(&want2.starts);
        let (ro, quads) = (raw(&out), (pairs / 2) as u32);
        launch(
            kernels::fix_last_two_variables_jagged_felt,
            dim(grid, 1, 1),
            dim(256, 1, 1),
            &[arg(&ri), arg(&ro), arg(&quads), arg(&a1), arg(&a2)],
            0,
        );
        check_jagged("largest two folds", &out, &want2);
    }
    {
        const CHUNK: usize = 1 << 15;
        let max_h = *j.heights.iter().max().unwrap() as usize;
        let (rowc, colc) = (rng.exts(2 * max_h), rng.exts(j.heights.len()));
        let n_chunks = pairs.div_ceil(CHUNK);
        let mut want = vec![EF::zero(); n_chunks];
        for i in 0..pairs {
            let c = j.col_index[i] as usize;
            let row = i - j.starts[c] as usize;
            want[i / CHUNK] +=
                colc[c] * (rowc[2 * row] * j.data[2 * i] + rowc[2 * row + 1] * j.data[2 * i + 1]);
        }
        let (dr, dc) = (Dev::upload(&rowc), Dev::upload(&colc));
        let out = Dev::poisoned(n_chunks * 16);
        let (r, l, nc) = (raw(&input), pairs as u32, j.heights.len() as u32);
        launch(
            kernels::jagged_eval_kernel_chunked_felt,
            dim(n_chunks, 1, 1),
            dim(256, 1, 1),
            &[arg(&r), arg(&dr.ptr), arg(&dc.ptr), arg(&l), arg(&nc), arg(&out.ptr)],
            256 / 32 * 16 + 17 * 4 + 16 * 16,
        );
        assert_same("largest jagged eval", &out.download(n_chunks), &want);
    }
    drop(input);
    {
        // One 3-column chip of 2^25 elements per column (2^24 rows) and a 40-column one.
        let shapes: &[(u32, u32, u32)] = &[(2, 1, 1 << 25), (40, 0, 4096)];
        let c = chips(&mut rng, shapes, false);
        let rpd = 24;
        let g = gkr_inputs(&mut rng, 40, 2, rpd);
        let rows: Vec<u32> = c.layouts.iter().map(|l| l.height / 2).collect();
        let disp = dispatch(&rows, 1 << 14);
        let got = run_gkr(kernels::zerocheck_gkr_sweep_kb_kernel, &c, &g, &disp, rpd, 3, 3);
        for (b, d) in disp.iter().enumerate() {
            let chip = d.chunk_id as usize;
            let (lay, gi) = (c.layouts[chip], c.gkr[chip]);
            for e in 0..3u32 {
                let mut sum = EF::zero();
                for row in d.row_offset..d.row_offset + d.n_rows {
                    let mut acc = EF::zero();
                    for i in 0..gi.main_width {
                        acc += g.powers[i as usize]
                            * interp(&c.trace, lay.main_ptr, i, lay.height, row, e);
                    }
                    for i in 0..gi.prep_width {
                        acc += g.powers[(gi.main_width + i) as usize]
                            * interp(&c.trace, lay.preprocessed_ptr, i, lay.height, row, e);
                    }
                    if row < 1 << rpd {
                        sum += acc * g.lagrange[row as usize];
                    }
                }
                assert_eq!(
                    got[3 * b + e as usize],
                    sum * g.lambda[chip],
                    "largest gkr block {b} e {e}"
                );
            }
        }
    }
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    let (_, peak) = phys_footprint().unwrap_or_default();
    println!(
        "I3a largest tier G-MEM: peak allocator GPU-resident {} B, peak device allocated {} B, \
         lifetime peak phys_footprint {peak} B",
        stats.peak_resident_bytes, stats.peak_device_allocated_bytes
    );
}

// ---- G-MEM -------------------------------------------------------------------------------------

/// This process's current and lifetime-peak `phys_footprint` (`proc_pid_rusage`, flavor 4).
fn phys_footprint() -> Option<(u64, u64)> {
    #[repr(C)]
    struct RusageInfoV4 {
        uuid: [u8; 16],
        words: [u64; 40],
    }
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut c_void) -> i32;
    }
    // SAFETY: plain data, filled in by the call (rusage_info_v4 is 36 u64 after the uuid).
    let mut info: RusageInfoV4 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is at least a `rusage_info_v4`, valid for writes.
    let rc = unsafe {
        proc_pid_rusage(std::process::id() as i32, 4, (&mut info as *mut RusageInfoV4).cast())
    };
    // ri_phys_footprint is word 7, ri_lifetime_max_phys_footprint word 28.
    (rc == 0).then_some((info.words[7], info.words[28]))
}

/// Run last with `--test-threads=1` for the suite's peaks (G-MEM).
#[test]
fn zz_memory_report() {
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    let (now, peak) = phys_footprint().unwrap_or_default();
    println!(
        "I3a G-MEM: peak allocator GPU-resident {} B, peak device allocated {} B, phys_footprint \
         {now} B (lifetime peak {peak} B)",
        stats.peak_resident_bytes, stats.peak_device_allocated_bytes
    );
}
