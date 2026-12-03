//! I4a: bit-exactness of the jagged-sumcheck and hadamard-sumcheck Metal kernels
//! (`metal/kernels/jagged_sumcheck.metal`) against CPU models of the CUDA kernels
//! (`lib/jagged_sumcheck/{hadamard,jagged_sumcheck}.cu`) written with Plonky3's KoalaBear
//! (`SP1Field`) and its degree-4 extension (`SP1ExtensionField`).
//!
//! Every kernel runs through the production path: its getter, `cuda_launch_kernel` (table lookup,
//! pipeline from the embedded metallib, parameter packing), memory from `cuda_malloc` and copies
//! through the C ABI. The models reproduce each kernel's outputs and its per-block partial sums
//! (thread `t` of block `b` takes the grid-stride indices `b * B + t + k * B * grid`), so a wrong
//! block reduction, a wrong slot or a lost partial is a first-difference report, not only a wrong
//! total. Launch shapes: the Rust callers' (block 256, their grids) plus small grids that exercise
//! the grid-stride loops and blocks of 32, 96 and 160 threads (1, 3 and 5 SIMD-groups, the
//! non-power-of-two tail of the block reduction). Heights cover 1, 2, 3, 31/32/33, powers of two
//! +-1 up to 2^20 (odd heights reach every zero-padding branch). `large_shapes` (ignored; plain
//! `gpu-run`) runs the jagged kernels at 2^26 dense pairs.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::process::Command;

use slop_algebra::{AbstractExtensionField, AbstractField};
use sp1_gpu_sys::kernels;
use sp1_gpu_sys::metal::kernels::ArgKind;
use sp1_gpu_sys::metal::launch::pack;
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
    fn zeroed(bytes: usize) -> Self {
        let bytes = bytes.max(16);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_malloc(&mut ptr, bytes) });
        let zeros = vec![0u8; bytes];
        // SAFETY: `bytes` bytes on both sides.
        ok(unsafe { cuda_mem_copy_host_to_device(ptr, zeros.as_ptr().cast(), bytes) });
        Self { ptr, bytes }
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

/// Launches `kernel`'s kernel on the default stream with one ext per SIMD-group of dynamic
/// threadgroup memory (the callers' `shared_mem`).
#[track_caller]
fn launch(kernel: K, grid: (usize, usize), block: usize, args: &[*mut c_void]) {
    let mut args = args.to_vec();
    let shmem = (block / 32) * std::mem::size_of::<EF>();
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

    /// Field elements; the first draws are the edge values 0, 1, 2, P - 1, P - 2, (P - 1) / 2,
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

/// Heights of the playground and tail kernels.
const HEIGHTS: &[usize] = &[
    1,
    2,
    3,
    4,
    5,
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
    511,
    512,
    513,
    1023,
    1024,
    1025,
    4095,
    4096,
    4097,
    (1 << 16) - 1,
    1 << 16,
    (1 << 16) + 1,
    (1 << 20) - 1,
    1 << 20,
];

/// The block that takes grid-stride index `i` (one-dimensional grid of `grid` blocks of `block`).
fn block_of(i: usize, block: usize, grid: usize) -> usize {
    (i / block) % grid
}

/// The launch shapes for `work` grid-stride items: the callers' (256 threads, one item each) plus
/// a 3-block grid, 32-, 96- and 160-thread blocks.
fn shapes(work: usize) -> Vec<(usize, usize)> {
    let w = work.max(1);
    vec![(256, w.div_ceil(256)), (256, 3.min(w.div_ceil(256))), (32, 5), (96, 2), (160, 7)]
}

fn fold(alpha: EF, one: EF, zero: EF) -> EF {
    alpha * one + (EF::one() - alpha) * zero
}

// ---- hadamardSumAsPoly ---------------------------------------------------------------------------

/// The model: partial slots [2][gy][gx] (eval_zero, then eval_half).
fn hadamard_sum_model<B: Copy + Into<EF>>(
    base: &[B],
    ext: &[EF],
    nv_minus_one: usize,
    num_polys: usize,
    block: usize,
    grid: (usize, usize),
) -> Vec<EF> {
    let height = 1usize << nv_minus_one;
    let (gx, gy) = grid;
    let mut out = vec![EF::zero(); 2 * gx * gy];
    for j in 0..num_polys {
        let by = j % gy;
        for i in 0..height {
            let slot = gx * by + block_of(i, block, gx);
            let e = j * 2 * height + 2 * i;
            let (b0, b1): (EF, EF) = (base[e].into(), base[e + 1].into());
            out[slot] += ext[e] * b0;
            out[gx * gy + slot] += (ext[e] + ext[e + 1]) * (b0 + b1);
        }
    }
    out
}

fn check_hadamard_sum<B: Copy + Default + Into<EF>>(
    kernel: K,
    name: &str,
    rng: &mut Rng,
    draw: impl Fn(&mut Rng, usize) -> Vec<B>,
) {
    for &(nvm1, num_polys) in &[(0, 1), (1, 1), (4, 3), (5, 2), (8, 1), (10, 5), (16, 2), (19, 1)] {
        let n = num_polys << (nvm1 + 1);
        let base = draw(rng, n);
        let ext = rng.exts(n);
        let (db, de) = (Dev::upload(&base), Dev::upload(&ext));
        let height = 1usize << nvm1;
        let mut grids: Vec<(usize, (usize, usize))> =
            shapes(height).into_iter().map(|(b, gx)| (b, (gx, num_polys))).collect();
        // A grid.y below the polynomial count exercises the y grid-stride loop.
        grids.push((256, (height.div_ceil(256), num_polys.div_ceil(2))));
        for (block, grid) in grids {
            let res = Dev::zeroed(2 * grid.0 * grid.1 * 16);
            let (a, b) = (nvm1 as u64, num_polys as u64);
            launch(
                kernel,
                grid,
                block,
                &[arg(&res.ptr), arg(&db.ptr), arg(&de.ptr), arg(&a), arg(&b)],
            );
            let got: Vec<EF> = res.download(2 * grid.0 * grid.1);
            let want = hadamard_sum_model(&base, &ext, nvm1, num_polys, block, grid);
            assert_same(
                &format!("{name} nv-1 {nvm1} polys {num_polys} block {block} grid {grid:?}"),
                &got,
                &want,
            );
        }
    }
}

#[test]
fn hadamard_sum_as_poly_kernels() {
    let mut rng = Rng(1);
    check_hadamard_sum::<F>(
        kernels::hadamard_sum_as_poly_base_ext_kernel,
        "base_ext",
        &mut rng,
        |r, n| r.felts(n),
    );
    check_hadamard_sum::<EF>(
        kernels::hadamard_sum_as_poly_ext_ext_kernel,
        "ext_ext",
        &mut rng,
        |r, n| r.exts(n),
    );
}

// ---- hadamardFixLastVariableAndSumAsPoly ---------------------------------------------------------

/// The model: (base_output, ext_output, partials [2][gx]).
fn hadamard_fix_and_sum_model<B: Copy + Into<EF>>(
    base: &[B],
    ext: &[EF],
    alpha: EF,
    block: usize,
    gx: usize,
) -> (Vec<EF>, Vec<EF>, Vec<EF>) {
    let h = base.len();
    let out_h = h.div_ceil(2);
    let padding = h % 2 == 1;
    let mut bo = vec![EF::zero(); out_h];
    let mut eo = vec![EF::zero(); out_h];
    let mut sums = vec![EF::zero(); 2 * gx];
    for i in 0..out_h {
        let last = padding && i + 1 >= out_h;
        let b1: EF = if last { EF::zero() } else { base[2 * i + 1].into() };
        let e1 = if last { EF::zero() } else { ext[2 * i + 1] };
        bo[i] = fold(alpha, b1, base[2 * i].into());
        eo[i] = fold(alpha, e1, ext[2 * i]);
        let s = block_of(i, block, gx);
        if i % 2 == 0 {
            sums[s] += eo[i] * bo[i];
        } else {
            sums[gx + s] += (eo[i - 1] + eo[i]) * (bo[i - 1] + bo[i]);
        }
    }
    (bo, eo, sums)
}

fn check_hadamard_fix_and_sum<B: Copy + Default + Into<EF>>(
    kernel: K,
    name: &str,
    rng: &mut Rng,
    draw: impl Fn(&mut Rng, usize) -> Vec<B>,
) {
    for &h in HEIGHTS {
        let base = draw(rng, h);
        let ext = rng.exts(h);
        let alpha = rng.ext();
        let (db, de) = (Dev::upload(&base), Dev::upload(&ext));
        let out_h = h.div_ceil(2);
        for (block, gx) in shapes(out_h) {
            let (bo, eo, res) =
                (Dev::zeroed(out_h * 16), Dev::zeroed(out_h * 16), Dev::zeroed(2 * gx * 16));
            let h64 = h as u64;
            launch(
                kernel,
                (gx, 1),
                block,
                &[
                    arg(&db.ptr),
                    arg(&de.ptr),
                    arg(&bo.ptr),
                    arg(&eo.ptr),
                    arg(&alpha),
                    arg(&res.ptr),
                    arg(&h64),
                ],
            );
            let (wb, we, ws) = hadamard_fix_and_sum_model(&base, &ext, alpha, block, gx);
            let what = format!("{name} height {h} block {block} grid {gx}");
            assert_same(&format!("{what} base_output"), &bo.download::<EF>(out_h), &wb);
            assert_same(&format!("{what} ext_output"), &eo.download::<EF>(out_h), &we);
            assert_same(&format!("{what} partials"), &res.download::<EF>(2 * gx), &ws);
        }
    }
}

#[test]
fn hadamard_fix_last_variable_and_sum_kernels() {
    let mut rng = Rng(2);
    check_hadamard_fix_and_sum::<F>(
        kernels::hadamard_fix_last_variable_and_sum_as_poly_base_ext_kernel,
        "base_ext",
        &mut rng,
        |r, n| r.felts(n),
    );
    check_hadamard_fix_and_sum::<EF>(
        kernels::hadamard_fix_last_variable_and_sum_as_poly_ext_ext_kernel,
        "ext_ext",
        &mut rng,
        |r, n| r.exts(n),
    );
}

// ---- paddedHadamardFixAndSum ---------------------------------------------------------------------

fn padded_fix_and_sum_model(
    p: &[EF],
    q: &[EF],
    alpha: EF,
    block: usize,
    gx: usize,
) -> (Vec<EF>, Vec<EF>, Vec<EF>) {
    let h = p.len();
    let out_h = h.div_ceil(2);
    let at = |v: &[EF], k: usize| if k < h { v[k] } else { EF::zero() };
    let po: Vec<EF> = (0..out_h).map(|i| fold(alpha, at(p, 2 * i + 1), p[2 * i])).collect();
    let qo: Vec<EF> = (0..out_h).map(|i| fold(alpha, at(q, 2 * i + 1), q[2 * i])).collect();
    let mut sums = vec![EF::zero(); 2 * gx];
    for i in 0..out_h.div_ceil(2) {
        let s = block_of(i, block, gx);
        let (p2, q2) = if 2 * i + 1 < out_h {
            (po[2 * i + 1], qo[2 * i + 1])
        } else {
            (EF::zero(), EF::zero())
        };
        sums[s] += po[2 * i] * qo[2 * i];
        sums[gx + s] += (po[2 * i] + p2) * (qo[2 * i] + q2);
    }
    (po, qo, sums)
}

/// Output buffers one element longer than the output height, filled with a sentinel: the kernel
/// must not write past the end (CUDA's guarded store at `secondIdx`).
const SENTINEL: u32 = 0x5a5a_5a5a;

#[test]
fn padded_hadamard_fix_and_sum_kernel() {
    let mut rng = Rng(3);
    for &h in HEIGHTS {
        let (p, q, alpha) = (rng.exts(h), rng.exts(h), rng.ext());
        let (dp, dq) = (Dev::upload(&p), Dev::upload(&q));
        let out_h = h.div_ceil(2);
        let sentinel = vec![SENTINEL; 4 * (out_h + 1)];
        for (block, gx) in shapes(out_h.div_ceil(2)) {
            let (po, qo, res) =
                (Dev::upload(&sentinel), Dev::upload(&sentinel), Dev::zeroed(2 * gx * 16));
            let h64 = h as u64;
            launch(
                kernels::padded_hadamard_fix_and_sum,
                (gx, 1),
                block,
                &[
                    arg(&dp.ptr),
                    arg(&dq.ptr),
                    arg(&po.ptr),
                    arg(&qo.ptr),
                    arg(&alpha),
                    arg(&res.ptr),
                    arg(&h64),
                ],
            );
            let (wp, wq, ws) = padded_fix_and_sum_model(&p, &q, alpha, block, gx);
            let what = format!("padded height {h} block {block} grid {gx}");
            let gp: Vec<u32> = po.download(4 * (out_h + 1));
            let gq: Vec<u32> = qo.download(4 * (out_h + 1));
            assert_eq!(&gp[4 * out_h..], &[SENTINEL; 4], "{what}: p written past the end");
            assert_eq!(&gq[4 * out_h..], &[SENTINEL; 4], "{what}: q written past the end");
            assert_same(&format!("{what} p"), &po.download::<EF>(out_h), &wp);
            assert_same(&format!("{what} q"), &qo.download::<EF>(out_h), &wq);
            assert_same(&format!("{what} partials"), &res.download::<EF>(2 * gx), &ws);
        }
    }
}

// ---- hadamardFoldAndGrid<FOLDS, ROUNDS> --------------------------------------------------------

/// The model of `hadamard_fold<FOLDS>_grid<ROUNDS>` with challenges `(a1, a2)`: (p_out, q_out,
/// partials [nacc][gx]).
fn fold_and_grid_model(
    p: &[EF],
    q: &[EF],
    (folds, rounds): (usize, usize),
    (a1, a2): (EF, EF),
    block: usize,
    gx: usize,
) -> (Vec<EF>, Vec<EF>, Vec<EF>) {
    let fold_vec = |v: &[EF], a: EF| -> Vec<EF> {
        let h = v.len();
        (0..h.div_ceil(2))
            .map(|o| fold(a, if 2 * o + 1 < h { v[2 * o + 1] } else { EF::zero() }, v[2 * o]))
            .collect()
    };
    let (mut po, mut qo) = (fold_vec(p, a1), fold_vec(q, a1));
    if folds == 2 {
        po = fold_vec(&po, a2);
        qo = fold_vec(&qo, a2);
    }
    let out_h = po.len();
    let g = 1usize << rounds;
    let nacc = if rounds == 1 { 2 } else { 8 };
    let mut sums = vec![EF::zero(); nacc * gx];
    let at = |v: &[EF], k: usize| if k < out_h { v[k] } else { EF::zero() };
    for grp in 0..out_h.div_ceil(g) {
        let s = block_of(grp, block, gx);
        let pv: Vec<EF> = (0..g).map(|t| at(&po, grp * g + t)).collect();
        let qv: Vec<EF> = (0..g).map(|t| at(&qo, grp * g + t)).collect();
        let accs: Vec<EF> = if rounds == 1 {
            vec![pv[0] * qv[0], (pv[0] + pv[1]) * (qv[0] + qv[1])]
        } else {
            vec![
                pv[0] * qv[0],
                pv[1] * qv[1],
                (pv[0] + pv[1]) * (qv[0] + qv[1]),
                pv[2] * qv[2],
                (pv[2] + pv[3]) * (qv[2] + qv[3]),
                (pv[0] + pv[2]) * (qv[0] + qv[2]),
                (pv[1] + pv[3]) * (qv[1] + qv[3]),
                (pv[0] + pv[1] + pv[2] + pv[3]) * (qv[0] + qv[1] + qv[2] + qv[3]),
            ]
        };
        for (k, a) in accs.into_iter().enumerate() {
            sums[k * gx + s] += a;
        }
    }
    (po, qo, sums)
}

#[test]
fn hadamard_fold_and_grid_kernels() {
    let mut rng = Rng(4);
    let variants: [(K, usize, usize, &str); 4] = [
        (kernels::hadamard_fold1_grid1, 1, 1, "fold1_grid1"),
        (kernels::hadamard_fold2_grid1, 2, 1, "fold2_grid1"),
        (kernels::hadamard_fold1_grid2, 1, 2, "fold1_grid2"),
        (kernels::hadamard_fold2_grid2, 2, 2, "fold2_grid2"),
    ];
    for &h in HEIGHTS {
        let (p, q) = (rng.exts(h), rng.exts(h));
        let (a1, a2) = (rng.ext(), rng.ext());
        let (dp, dq) = (Dev::upload(&p), Dev::upload(&q));
        for &(kernel, folds, rounds, name) in &variants {
            let mut out_h = h;
            for _ in 0..folds {
                out_h = out_h.div_ceil(2);
            }
            let groups = out_h.div_ceil(1 << rounds);
            let nacc = if rounds == 1 { 2 } else { 8 };
            // A fold-1 kernel ignores a2 (the caller passes zero); a random a2 checks that.
            let a2_arg = if folds == 1 { rng.ext() } else { a2 };
            let sentinel = vec![SENTINEL; 4 * (out_h + 1)];
            for (block, gx) in shapes(groups) {
                let (po, qo, res) =
                    (Dev::upload(&sentinel), Dev::upload(&sentinel), Dev::zeroed(nacc * gx * 16));
                let h64 = h as u64;
                launch(
                    kernel,
                    (gx, 1),
                    block,
                    &[
                        arg(&dp.ptr),
                        arg(&dq.ptr),
                        arg(&po.ptr),
                        arg(&qo.ptr),
                        arg(&a1),
                        arg(&a2_arg),
                        arg(&res.ptr),
                        arg(&h64),
                    ],
                );
                let (wp, wq, ws) =
                    fold_and_grid_model(&p, &q, (folds, rounds), (a1, a2), block, gx);
                let what = format!("{name} height {h} block {block} grid {gx}");
                let gp: Vec<u32> = po.download(4 * (out_h + 1));
                let gq: Vec<u32> = qo.download(4 * (out_h + 1));
                assert_eq!(&gp[4 * out_h..], &[SENTINEL; 4], "{what}: p written past the end");
                assert_eq!(&gq[4 * out_h..], &[SENTINEL; 4], "{what}: q written past the end");
                assert_same(&format!("{what} p"), &po.download::<EF>(out_h), &wp);
                assert_same(&format!("{what} q"), &qo.download::<EF>(out_h), &wq);
                assert_same(&format!("{what} partials"), &res.download::<EF>(nacc * gx), &ws);
            }
        }
    }
}

// ---- the jagged kernels --------------------------------------------------------------------------

/// A jagged first-round polynomial: columns of `heights[c]` dense pairs each (multiples of 8 pairs,
/// the 16-element column padding the kernels rely on), the dense base values, the column and row
/// eq tables.
struct Jagged {
    col_index: Vec<u32>,
    start_indices: Vec<u32>,
    base: Vec<F>,
    eq_z_col: Vec<EF>,
    eq_z_row: Vec<EF>,
}

impl Jagged {
    fn random(rng: &mut Rng, pairs_per_col: &[usize]) -> Self {
        let mut col_index = Vec::new();
        let mut start_indices = vec![0u32];
        for (c, &h) in pairs_per_col.iter().enumerate() {
            col_index.extend(std::iter::repeat_n(c as u32, h));
            start_indices.push(start_indices[c] + h as u32);
        }
        let pairs = col_index.len();
        let max_rows = pairs_per_col.iter().copied().max().unwrap_or(0);
        Self {
            col_index,
            start_indices,
            base: rng.felts(2 * pairs),
            eq_z_col: rng.exts(pairs_per_col.len().max(1)),
            eq_z_row: rng.exts((2 * max_rows).max(2)),
        }
    }

    fn pairs(&self) -> usize {
        self.col_index.len()
    }

    /// q at pair j, element y.
    fn q(&self, j: usize, y: usize) -> EF {
        let c = self.col_index[j] as usize;
        let row = j - self.start_indices[c] as usize;
        self.eq_z_col[c] * self.eq_z_row[2 * row + y]
    }

    fn p(&self, j: usize, y: usize) -> EF {
        self.base[2 * j + y].into()
    }
}

/// The device copy plus the 56-byte `JaggedMle<JaggedSumcheckData>` (`JaggedFirstRoundPolyRaw`):
/// five pointers, the factored table's pointer (null here: the full table) and the height.
struct DevJagged {
    _bufs: [Dev; 5],
    raw: [u64; 7],
}

fn upload_jagged(j: &Jagged) -> DevJagged {
    let bufs = [
        Dev::upload(&j.col_index),
        Dev::upload(&j.start_indices),
        Dev::upload(&j.base),
        Dev::upload(&j.eq_z_col),
        Dev::upload(&j.eq_z_row),
    ];
    let raw = [
        bufs[0].ptr as u64,
        bufs[1].ptr as u64,
        bufs[2].ptr as u64,
        bufs[3].ptr as u64,
        bufs[4].ptr as u64,
        0,
        j.pairs() as u64,
    ];
    DevJagged { _bufs: bufs, raw }
}

/// Column heights (in dense pairs, multiples of 8): a mix of short and long columns.
fn jagged_layouts(rng: &mut Rng) -> Vec<Vec<usize>> {
    let mut layouts = vec![vec![8], vec![8, 8], vec![16, 8, 24], vec![1024], vec![8; 33]];
    for &(cols, max) in &[(5usize, 64usize), (40, 512), (17, 4096), (300, 1024), (3, 1 << 17)] {
        layouts.push((0..cols).map(|_| 8 * (1 + rng.below(max / 8))).collect());
    }
    layouts
}

fn two_round_sum_model(j: &Jagged, block: usize, gx: usize) -> Vec<EF> {
    let mut out = vec![EF::zero(); 8 * gx];
    for i in 0..j.pairs() / 2 {
        let s = block_of(i, block, gx);
        let (a, b) = (2 * i, 2 * i + 1);
        let (q00, q01, q10, q11) = (j.q(a, 0), j.q(a, 1), j.q(b, 0), j.q(b, 1));
        let (b00, b01, b10, b11) = (j.p(a, 0), j.p(a, 1), j.p(b, 0), j.p(b, 1));
        let v = [
            b00 * q00,
            b01 * q01,
            (b00 + b01) * (q00 + q01),
            b10 * q10,
            (b10 + b11) * (q10 + q11),
            (b00 + b10) * (q00 + q10),
            (b01 + b11) * (q01 + q11),
            (b00 + b01 + b10 + b11) * (q00 + q01 + q10 + q11),
        ];
        for (k, x) in v.into_iter().enumerate() {
            out[k * gx + s] += x;
        }
    }
    out
}

#[test]
fn jagged_two_round_sum_as_poly_kernel() {
    let mut rng = Rng(5);
    for layout in jagged_layouts(&mut rng) {
        let j = Jagged::random(&mut rng, &layout);
        let dj = upload_jagged(&j);
        let work = j.pairs() / 2;
        // The caller's grid: pairs.div_ceil(256 * 32 * 2) blocks of 256.
        let mut grids = shapes(work);
        grids.push((256, j.pairs().div_ceil(256 * 32 * 2)));
        for (block, gx) in grids {
            let res = Dev::zeroed(8 * gx * 16);
            launch(
                kernels::jagged_two_round_sum_as_poly,
                (gx, 1),
                block,
                &[arg(&res.ptr), arg(&dj.raw)],
            );
            let want = two_round_sum_model(&j, block, gx);
            assert_same(
                &format!(
                    "two-round sum, {} columns, {} pairs, block {block} grid {gx}",
                    layout.len(),
                    j.pairs()
                ),
                &res.download::<EF>(8 * gx),
                &want,
            );
        }
    }
}

fn two_round_fix_model(
    j: &Jagged,
    a1: EF,
    a2: EF,
    block: usize,
    gx: usize,
) -> (Vec<EF>, Vec<EF>, Vec<EF>) {
    let n = j.pairs() / 2;
    let once = |pair: usize| -> (EF, EF) {
        (
            a1 * (j.p(pair, 1) - j.p(pair, 0)) + j.p(pair, 0),
            a1 * (j.q(pair, 1) - j.q(pair, 0)) + j.q(pair, 0),
        )
    };
    let mut po = vec![EF::zero(); n];
    let mut qo = vec![EF::zero(); n];
    for k in 0..n {
        let ((p0, q0), (p1, q1)) = (once(2 * k), once(2 * k + 1));
        po[k] = a2 * (p1 - p0) + p0;
        qo[k] = a2 * (q1 - q0) + q0;
    }
    let mut sums = vec![EF::zero(); 2 * gx];
    for i in 0..n / 2 {
        let s = block_of(i, block, gx);
        sums[s] += qo[2 * i] * po[2 * i];
        sums[gx + s] += (qo[2 * i] + qo[2 * i + 1]) * (po[2 * i] + po[2 * i + 1]);
    }
    (po, qo, sums)
}

#[test]
fn jagged_two_round_fix_and_sum_kernel() {
    let mut rng = Rng(6);
    for layout in jagged_layouts(&mut rng) {
        let j = Jagged::random(&mut rng, &layout);
        let dj = upload_jagged(&j);
        let (a1, a2) = (rng.ext(), rng.ext());
        let n = j.pairs() / 2;
        let mut grids = shapes(n / 2);
        grids.push((256, j.pairs().div_ceil(256 * 32 * 4)));
        for (block, gx) in grids {
            let (po, qo, res) =
                (Dev::zeroed(n * 16), Dev::zeroed(n * 16), Dev::zeroed(2 * gx * 16));
            launch(
                kernels::jagged_two_round_fix_and_sum,
                (gx, 1),
                block,
                &[arg(&res.ptr), arg(&dj.raw), arg(&po.ptr), arg(&qo.ptr), arg(&a1), arg(&a2)],
            );
            let (wp, wq, ws) = two_round_fix_model(&j, a1, a2, block, gx);
            let what = format!(
                "two-round fix, {} columns, {} pairs, block {block} grid {gx}",
                layout.len(),
                j.pairs()
            );
            assert_same(&format!("{what} p"), &po.download::<EF>(n), &wp);
            assert_same(&format!("{what} q"), &qo.download::<EF>(n), &wq);
            assert_same(&format!("{what} partials"), &res.download::<EF>(2 * gx), &ws);
        }
    }
}

/// The two-round grid of the first two rounds must agree with the plain sumcheck identity: with
/// h(1,1) deduced from the claim, the round-1 message's h(0, Y) + h(1, Y) at Y = 0 and 1 sum to the
/// claim (a cross-check of the model itself, independent of the kernel).
#[test]
fn two_round_model_matches_the_claim() {
    let mut rng = Rng(7);
    let j = Jagged::random(&mut rng, &[8, 16, 40]);
    let claim: EF = (0..j.pairs()).map(|k| j.p(k, 0) * j.q(k, 0) + j.p(k, 1) * j.q(k, 1)).sum();
    let s = two_round_sum_model(&j, 256, 1);
    // h(1,1) = sum over odd pairs of the y = 1 products.
    let h11: EF = (0..j.pairs() / 2).map(|i| j.p(2 * i + 1, 1) * j.q(2 * i + 1, 1)).sum();
    assert_eq!(s[0] + s[1] + s[3] + h11, claim);
}

// ---- eq(z_row, ·) factored (hemilabs/sp1 #22): the `*_factored` kernels ---------------------------

/// A jagged polynomial whose row eq table factors as eq_z_row[4m + l] = quad[m] · e[l] (what
/// `EqZRow::Factored` describes), with its full table filled in from the factors, so that the
/// factored kernels can be checked against the full-table kernels and their models.
struct FactoredJagged {
    full: Jagged,
    quad: Vec<EF>,
    e: [EF; 4],
}

impl FactoredJagged {
    fn random(rng: &mut Rng, pairs_per_col: &[usize]) -> Self {
        let mut full = Jagged::random(rng, pairs_per_col);
        let rows = full.eq_z_row.len();
        let quad = rng.exts(rows.div_ceil(4).max(1));
        let e = [rng.ext(), rng.ext(), rng.ext(), rng.ext()];
        for (r, v) in full.eq_z_row.iter_mut().enumerate() {
            *v = quad[r >> 2] * e[r & 3];
        }
        Self { full, quad, e }
    }

    /// The device copy with the factored table: eqZRow null, eqZRowQuad the quad table.
    fn upload(&self) -> DevJagged {
        let j = &self.full;
        let bufs = [
            Dev::upload(&j.col_index),
            Dev::upload(&j.start_indices),
            Dev::upload(&j.base),
            Dev::upload(&j.eq_z_col),
            Dev::upload(&self.quad),
        ];
        let raw = [
            bufs[0].ptr as u64,
            bufs[1].ptr as u64,
            bufs[2].ptr as u64,
            bufs[3].ptr as u64,
            0,
            bufs[4].ptr as u64,
            j.pairs() as u64,
        ];
        DevJagged { _bufs: bufs, raw }
    }

    /// The combinations of e that `sumcheck.rs` multiplies the factored sum's 8 values by.
    fn sum_scales(&self) -> [EF; 8] {
        let [e00, e01, e10, e11] = self.e;
        [e00, e01, e00 + e01, e10, e10 + e11, e00 + e10, e01 + e11, e00 + e01 + e10 + e11]
    }

    /// `q_scale` of the factored fix-and-sum, as `sumcheck.rs` computes it.
    fn q_scale(&self, a1: EF, a2: EF) -> EF {
        let [e00, e01, e10, e11] = self.e;
        let fold_y0 = e00 + a1 * (e01 - e00);
        let fold_y1 = e10 + a1 * (e11 - e10);
        fold_y0 + a2 * (fold_y1 - fold_y0)
    }
}

/// The factored sum-as-poly kernel, scaled on the host as the prover does, equals the full-table
/// model value for value and block for block.
#[test]
fn jagged_two_round_sum_as_poly_factored_kernel() {
    let mut rng = Rng(11);
    for layout in jagged_layouts(&mut rng) {
        let fj = FactoredJagged::random(&mut rng, &layout);
        let dj = fj.upload();
        let j = &fj.full;
        let mut grids = shapes(j.pairs() / 2);
        grids.push((256, j.pairs().div_ceil(256 * 32 * 2)));
        for (block, gx) in grids {
            let res = Dev::zeroed(8 * gx * 16);
            launch(
                kernels::jagged_two_round_sum_as_poly_factored,
                (gx, 1),
                block,
                &[arg(&res.ptr), arg(&dj.raw)],
            );
            let scales = fj.sum_scales();
            let got: Vec<EF> = res
                .download::<EF>(8 * gx)
                .into_iter()
                .enumerate()
                .map(|(i, v)| v * scales[i / gx])
                .collect();
            assert_same(
                &format!(
                    "factored two-round sum, {} columns, {} pairs, block {block} grid {gx}",
                    layout.len(),
                    j.pairs()
                ),
                &got,
                &two_round_sum_model(j, block, gx),
            );
        }
    }
}

/// The factored fix-and-sum kernel gives the full-table model's folded (p, q) and partials.
#[test]
fn jagged_two_round_fix_and_sum_factored_kernel() {
    let mut rng = Rng(12);
    for layout in jagged_layouts(&mut rng) {
        let fj = FactoredJagged::random(&mut rng, &layout);
        let dj = fj.upload();
        let j = &fj.full;
        let (a1, a2) = (rng.ext(), rng.ext());
        let q_scale = fj.q_scale(a1, a2);
        let n = j.pairs() / 2;
        let mut grids = shapes(n / 2);
        grids.push((256, j.pairs().div_ceil(256 * 32 * 4)));
        for (block, gx) in grids {
            let (po, qo, res) =
                (Dev::zeroed(n * 16), Dev::zeroed(n * 16), Dev::zeroed(2 * gx * 16));
            launch(
                kernels::jagged_two_round_fix_and_sum_factored,
                (gx, 1),
                block,
                &[
                    arg(&res.ptr),
                    arg(&dj.raw),
                    arg(&po.ptr),
                    arg(&qo.ptr),
                    arg(&a1),
                    arg(&a2),
                    arg(&q_scale),
                ],
            );
            let (wp, wq, ws) = two_round_fix_model(j, a1, a2, block, gx);
            let what = format!(
                "factored two-round fix, {} columns, {} pairs, block {block} grid {gx}",
                layout.len(),
                j.pairs()
            );
            assert_same(&format!("{what} p"), &po.download::<EF>(n), &wp);
            assert_same(&format!("{what} q"), &qo.download::<EF>(n), &wq);
            assert_same(&format!("{what} partials"), &res.download::<EF>(2 * gx), &ws);
        }
    }
}

// ---- the JaggedMle argument: six pointer words, then a scalar ------------------------------------

/// The packer collects only the first six words of a `bytes:56:8:ptrs6` struct as pointers, so
/// `SP1_METAL_DEBUG` does not report the `height` field (a plain `bytes:56:8:ptrs` would). A null
/// word (eqZRow or eqZRowQuad, whichever the table is not) is one of them.
#[test]
fn the_jagged_struct_packs_six_pointer_words() {
    let kinds = [ArgKind::Ptr, ArgKind::BytesPtrPrefix { size: 56, align: 8, ptr_words: 6 }];
    let (a, raw) = (0xA000u64, [0xB000u64, 0xB100, 0xB200, 0xB300, 0xB400, 0, 12345]);
    let args = [arg(&a), arg(&raw)];
    let mut ptrs = Vec::new();
    // SAFETY: values of the listed kinds.
    let params = unsafe { pack("k", &kinds, args.as_ptr() as _, &mut ptrs) }.unwrap();
    assert_eq!(params.as_bytes().len(), 64);
    assert_eq!(params.as_bytes()[56..64], 12345u64.to_le_bytes());
    assert_eq!(
        ptrs,
        vec![(0, 0xA000), (1, 0xB000), (1, 0xB100), (1, 0xB200), (1, 0xB300), (1, 0xB400), (1, 0)]
    );
}

fn is_child() -> bool {
    std::env::var("I4A_CHILD").is_ok_and(|v| v == "1")
}

/// With `SP1_METAL_DEBUG=1` a bad pointer inside the struct is refused at launch, naming the
/// kernel and the argument, and the same struct with valid pointers launches (child process: the
/// debug flag is read once per process).
#[test]
fn the_debug_check_covers_the_jagged_struct() {
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "child_debug_jagged_struct",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("I4A_CHILD", "1")
        .env("SP1_METAL_DEBUG", "1")
        .output()
        .expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("I4A CHILD DONE"), "{text}");
}

#[test]
#[ignore = "child process of the_debug_check_covers_the_jagged_struct"]
fn child_debug_jagged_struct() {
    assert!(is_child());
    let mut rng = Rng(10);
    let j = Jagged::random(&mut rng, &[8, 16]);
    let mut dj = upload_jagged(&j);
    let res = Dev::zeroed(8 * 16);
    launch(kernels::jagged_two_round_sum_as_poly, (1, 1), 256, &[arg(&res.ptr), arg(&dj.raw)]);
    assert_same("debug launch", &res.download::<EF>(8), &two_round_sum_model(&j, 256, 1));
    for word in 0..5 {
        let saved = dj.raw[word];
        dj.raw[word] = 0x10;
        let mut args = [arg(&res.ptr), arg(&dj.raw)];
        // SAFETY: as `launch`; the bad word is refused before anything is encoded.
        let e = unsafe {
            cuda_launch_kernel(
                kernels::jagged_two_round_sum_as_poly(),
                Dim3::new(1, 1, 1),
                Dim3::new(256, 1, 1),
                args.as_mut_ptr(),
                8 * 16,
                DEFAULT_STREAM,
            )
        };
        let msg = message_of(e).unwrap_or_default();
        assert!(e != status::SUCCESS, "word {word}: the bad pointer was not reported");
        assert!(
            msg.contains("jagged_two_round_sum_as_poly") && msg.contains("argument 1"),
            "{msg}"
        );
        dj.raw[word] = saved;
    }
    println!("I4A CHILD DONE");
}

// ---- G-DET and G-MEM -----------------------------------------------------------------------------

/// 20 launches of each jagged kernel and of the 2-round tail on the same input give the same
/// bytes (the reductions are fixed trees; no atomics).
#[test]
fn outputs_are_identical_across_runs() {
    let mut rng = Rng(8);
    let layout: Vec<usize> = (0..64).map(|_| 8 * (1 + rng.below(256))).collect();
    let j = Jagged::random(&mut rng, &layout);
    let dj = upload_jagged(&j);
    let (a1, a2) = (rng.ext(), rng.ext());
    let n = j.pairs() / 2;
    let (p, q) = (rng.exts(n + 1), rng.exts(n + 1));
    let (dp, dq) = (Dev::upload(&p), Dev::upload(&q));
    let run = || -> Vec<EF> {
        let gx = 7;
        let res = Dev::zeroed(8 * gx * 16);
        launch(kernels::jagged_two_round_sum_as_poly, (gx, 1), 256, &[arg(&res.ptr), arg(&dj.raw)]);
        let (po, qo, res2) = (Dev::zeroed(n * 16), Dev::zeroed(n * 16), Dev::zeroed(2 * gx * 16));
        launch(
            kernels::jagged_two_round_fix_and_sum,
            (gx, 1),
            256,
            &[arg(&res2.ptr), arg(&dj.raw), arg(&po.ptr), arg(&qo.ptr), arg(&a1), arg(&a2)],
        );
        let out_h = (n + 1).div_ceil(4);
        let (to_p, to_q, res3) =
            (Dev::zeroed(out_h * 16), Dev::zeroed(out_h * 16), Dev::zeroed(8 * gx * 16));
        let h64 = (n + 1) as u64;
        launch(
            kernels::hadamard_fold2_grid2,
            (gx, 1),
            256,
            &[
                arg(&dp.ptr),
                arg(&dq.ptr),
                arg(&to_p.ptr),
                arg(&to_q.ptr),
                arg(&a1),
                arg(&a2),
                arg(&res3.ptr),
                arg(&h64),
            ],
        );
        let mut all = res.download::<EF>(8 * gx);
        all.extend(po.download::<EF>(n));
        all.extend(qo.download::<EF>(n));
        all.extend(res2.download::<EF>(2 * gx));
        all.extend(to_p.download::<EF>(out_h));
        all.extend(res3.download::<EF>(8 * gx));
        all
    };
    let first = run();
    assert_same("run 0 vs model", &first[..8 * 7], &two_round_sum_model(&j, 256, 7));
    for r in 1..20 {
        assert_same(&format!("run {r}"), &run(), &first);
    }
}

/// The 2^26-pair jagged kernels (2^27 base values, 512 MiB; outputs 2 x 512 MiB). Ignored: run
/// alone under plain `gpu-run` (about 2.3 GiB GPU-resident). Checks the partial totals against the
/// model on a sample of blocks and the outputs on a sample of indices.
#[test]
#[ignore = "large: run alone under plain gpu-run (about 2.3 GiB GPU-resident)"]
fn large_shapes() {
    let mut rng = Rng(9);
    let cols = 64usize;
    let layout: Vec<usize> = vec![(1usize << 26) / cols; cols];
    let j = Jagged::random(&mut rng, &layout);
    let dj = upload_jagged(&j);
    let pairs = j.pairs();
    let gx = pairs.div_ceil(256 * 32 * 2);
    let res = Dev::zeroed(8 * gx * 16);
    let t = std::time::Instant::now();
    launch(kernels::jagged_two_round_sum_as_poly, (gx, 1), 256, &[arg(&res.ptr), arg(&dj.raw)]);
    let got = res.download::<EF>(8 * gx);
    println!("two-round sum, 2^26 pairs: {:?} (incl. readback)", t.elapsed());
    assert_same("large two-round sum", &got, &two_round_sum_model(&j, 256, gx));

    let (a1, a2) = (rng.ext(), rng.ext());
    let n = pairs / 2;
    let gx = pairs.div_ceil(256 * 32 * 4);
    let (po, qo, res) = (Dev::zeroed(n * 16), Dev::zeroed(n * 16), Dev::zeroed(2 * gx * 16));
    let t = std::time::Instant::now();
    launch(
        kernels::jagged_two_round_fix_and_sum,
        (gx, 1),
        256,
        &[arg(&res.ptr), arg(&dj.raw), arg(&po.ptr), arg(&qo.ptr), arg(&a1), arg(&a2)],
    );
    sync();
    println!("two-round fix, 2^26 pairs: {:?}", t.elapsed());
    let (wp, wq, ws) = two_round_fix_model(&j, a1, a2, 256, gx);
    assert_same("large fix p", &po.download::<EF>(n), &wp);
    assert_same("large fix q", &qo.download::<EF>(n), &wq);
    assert_same("large fix partials", &res.download::<EF>(2 * gx), &ws);
    zz_memory_report();
}

/// This process's `phys_footprint` (`proc_pid_rusage`, `rusage_info_v0`).
fn phys_footprint() -> u64 {
    #[repr(C)]
    struct RusageInfoV0 {
        uuid: [u8; 16],
        user_time: u64,
        system_time: u64,
        pkg_idle_wkups: u64,
        interrupt_wkups: u64,
        pageins: u64,
        wired_size: u64,
        resident_size: u64,
        phys_footprint: u64,
        proc_start_abstime: u64,
        proc_exit_abstime: u64,
    }
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut c_void) -> i32;
    }
    // SAFETY: plain data, filled in by the call below.
    let mut info: RusageInfoV0 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a `rusage_info_v0` (flavor 0), valid for writes.
    let rc = unsafe {
        proc_pid_rusage(std::process::id() as i32, 0, (&mut info as *mut RusageInfoV0).cast())
    };
    assert_eq!(rc, 0, "proc_pid_rusage");
    info.phys_footprint
}

#[test]
fn zz_memory_report() {
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    println!(
        "I4a G-MEM: peak allocator GPU-resident {} B, peak device allocated {} B, phys_footprint {} B",
        stats.peak_resident_bytes,
        stats.peak_device_allocated_bytes,
        phys_footprint()
    );
}
