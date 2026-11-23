//! K1: bit-exactness of the basic Metal kernels (`metal/kernels/{basic,reduce,mle}.metal`)
//! against CPU models of the CUDA kernels written with Plonky3's KoalaBear (`SP1Field`) and its
//! degree-4 extension (`SP1ExtensionField`).
//!
//! Every kernel runs through the production path: its getter, `cuda_launch_kernel` (H1c: table
//! lookup, pipeline from the embedded `sp1_gpu.metallib`, parameter packing), memory from
//! `cuda_malloc` and copies through the C ABI. The launch shapes are the Rust callers' (block 256,
//! the grids of `cuda/src/{tensor,mle}`) plus small grids that exercise the grid-stride loops and
//! the non-power-of-two SIMD-group counts of the block reductions (96, 160, 224, 288 threads).
//! Sizes cover n = 1, 31/32/33, powers of two +-1 up to 2^20; `largest_tier` (ignored; run it
//! under plain `gpu-run`) covers 2^28 elements. The first difference is reported.
//!
//! Field elements cross the C ABI in their in-memory form, which is the Montgomery word layout
//! the kernels use (the `sp1-gpu-cudart` crate copies `SP1Field` slices to the device the same
//! way); `layouts_match_the_kernels` checks it.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::process::Command;

use slop_algebra::{AbstractExtensionField, AbstractField, PrimeField32};
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_launch_kernel, cuda_malloc, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device, cuda_stream_synchronize, CudaRustError, Dim3, KernelPtr,
    DEFAULT_STREAM,
};
use sp1_gpu_sys::{algebra, kernels, mle, reduce, transpose};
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

    fn u32(&mut self) -> u32 {
        self.next() as u32
    }

    /// A field element; the first draws of every vector are the edge values 0, 1, 2, P - 1,
    /// P - 2, (P - 1) / 2, (P + 1) / 2 (see `felts`).
    fn felt(&mut self) -> F {
        F::from_canonical_u32((self.next() % P as u64) as u32)
    }

    fn ext(&mut self) -> EF {
        EF::from_base_slice(&[self.felt(), self.felt(), self.felt(), self.felt()])
    }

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

    fn u32s(&mut self, n: usize) -> Vec<u32> {
        (0..n).map(|i| if i < 3 { [0, 1, u32::MAX][i] } else { self.u32() }).collect()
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

const SIZES: &[usize] = &[
    1,
    2,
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
    4095,
    4096,
    4097,
    (1 << 16) - 1,
    1 << 16,
    (1 << 16) + 1,
    1 << 20,
];

/// The Rust callers' 1-D shape: 256 threads, one per element.
fn grid_256(n: usize) -> usize {
    n.div_ceil(256).max(1)
}

// ---- layout ------------------------------------------------------------------------------------

#[test]
fn layouts_match_the_kernels() {
    assert_eq!(std::mem::size_of::<F>(), 4);
    assert_eq!(std::mem::size_of::<EF>(), 16);
    // One in Montgomery form (R = 2^32 mod P) is the word kb31_t::ONE of kb31.h.
    let one = F::one();
    // SAFETY: F is one u32 (checked above).
    let word: u32 = unsafe { std::mem::transmute_copy(&one) };
    assert_eq!(word, 0x01ff_fffe);
    let e = EF::from_base_slice(&[F::one(), F::zero(), F::two(), F::zero()]);
    // SAFETY: EF is four F (checked above).
    let words: [u32; 4] = unsafe { std::mem::transmute_copy(&e) };
    assert_eq!(words, [0x01ff_fffe, 0, (2u64 << 32).rem_euclid(P as u64) as u32, 0]);
    assert_eq!(F::from_canonical_u32(P - 1).as_canonical_u32(), P - 1);
}

// ---- add, add-assign, sum (basic.metal) ----------------------------------------------------------

/// c = a + b with a: U, b: T through `kernel` (addKernel / sumKernel argument order).
fn run_add<U, T>(kernel: K, a: &[U], b: &[T], grid: usize, block: usize) -> Vec<U>
where
    U: Copy + Default,
    T: Copy,
{
    let n = a.len();
    let (da, db, dc) = (Dev::upload(a), Dev::upload(b), Dev::zeroed(std::mem::size_of_val(a)));
    let n64 = n as u64;
    launch(
        kernel,
        dim(grid, 1, 1),
        dim(block, 1, 1),
        &[arg(&da.ptr), arg(&db.ptr), arg(&dc.ptr), arg(&n64)],
        0,
    );
    dc.download(n)
}

#[test]
fn add_and_sum_kernels() {
    let mut rng = Rng(1);
    for &n in SIZES {
        for (grid, block) in [(grid_256(n), 256), (3, 64)] {
            let what = |k: &str| format!("{k} n={n} grid={grid} block={block}");
            // u32 (wrapping, as CUDA's uint32_t).
            let (a, b) = (rng.u32s(n), rng.u32s(n));
            let want: Vec<u32> = a.iter().zip(&b).map(|(x, y)| x.wrapping_add(*y)).collect();
            for (name, k) in [
                ("addKernelu32Ptr", algebra::addKernelu32Ptr as K),
                ("sum_kernel_u32", kernels::sum_kernel_u32),
            ] {
                assert_same(&what(name), &run_add(k, &a, &b, grid, block), &want);
            }
            // Base field.
            let (a, b) = (rng.felts(n), rng.felts(n));
            let want: Vec<F> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();
            for (name, k) in [
                ("add_koala_bear_kernel", algebra::add_koala_bear_kernel as K),
                ("sum_kernel_felt", kernels::sum_kernel_felt),
            ] {
                assert_same(&what(name), &run_add(k, &a, &b, grid, block), &want);
            }
            // Extension field, and extension + base.
            let (a, b, c) = (rng.exts(n), rng.exts(n), rng.felts(n));
            let want: Vec<EF> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();
            for (name, k) in [
                ("add_koala_bear_ext_ext_kernel", algebra::add_koala_bear_ext_ext_kernel as K),
                ("sum_kernel_ext", kernels::sum_kernel_ext),
            ] {
                assert_same(&what(name), &run_add(k, &a, &b, grid, block), &want);
            }
            let want: Vec<EF> = a.iter().zip(&c).map(|(x, y)| *x + *y).collect();
            let k = algebra::add_koala_bear_base_ext_kernel;
            assert_same(
                &what("add_koala_bear_base_ext_kernel"),
                &run_add(k, &a, &c, grid, block),
                &want,
            );
        }
    }
}

#[test]
fn add_assign_kernels() {
    let mut rng = Rng(2);
    for &n in SIZES {
        for (grid, block) in [(grid_256(n), 256), (2, 96)] {
            let a = rng.felts(n);
            let b = rng.felt();
            let da = Dev::upload(&a);
            let n64 = n as u64;
            let k = algebra::add_assign_koala_bear_kernel;
            launch(k, dim(grid, 1, 1), dim(block, 1, 1), &[arg(&da.ptr), arg(&b), arg(&n64)], 0);
            let want: Vec<F> = a.iter().map(|x| *x + b).collect();
            assert_same(&format!("add_assign felt n={n}"), &da.download::<F>(n), &want);

            let a = rng.exts(n);
            let b = rng.ext();
            let da = Dev::upload(&a);
            let k = algebra::add_assign_koala_bear_ext_kernel;
            launch(k, dim(grid, 1, 1), dim(block, 1, 1), &[arg(&da.ptr), arg(&b), arg(&n64)], 0);
            let want: Vec<EF> = a.iter().map(|x| *x + b).collect();
            assert_same(&format!("add_assign ext n={n}"), &da.download::<EF>(n), &want);
        }
    }
}

// ---- transposes (basic.metal) ------------------------------------------------------------------

const TRANSPOSE_SHAPES: &[(usize, usize, usize)] = &[
    (1, 1, 1),
    (1, 33, 1),
    (33, 1, 1),
    (31, 32, 2),
    (32, 32, 1),
    (33, 65, 3),
    (64, 64, 1),
    (1024, 6, 1),
    (6, 1024, 1),
    (100, 6, 2),
    (257, 129, 2),
    (1024, 1024, 1),
];

/// The tiled kernel through the Rust launch (block (32, 8, 1), grid (ceil(x/32), ceil(y/32), z)):
/// out[z][y][x] = in[z][x][y].
fn check_tiled<T: Copy + Default + PartialEq + std::fmt::Debug>(
    name: &str,
    kernel: K,
    gen: &mut dyn FnMut(usize) -> Vec<T>,
) {
    for &(x, y, z) in TRANSPOSE_SHAPES {
        let input = gen(x * y * z);
        let (din, dout) =
            (Dev::upload(&input), Dev::zeroed(input.len() * std::mem::size_of::<T>()));
        let (dx, dy, dz) = (x as u64, y as u64, z as u64);
        launch(
            kernel,
            dim(x.div_ceil(32), y.div_ceil(32), z),
            dim(32, 8, 1),
            &[arg(&din.ptr), arg(&dout.ptr), arg(&dx), arg(&dy), arg(&dz)],
            0,
        );
        let mut want = vec![T::default(); input.len()];
        for m in 0..z {
            for i in 0..x {
                for j in 0..y {
                    want[m * x * y + j * x + i] = input[m * x * y + i * y + j];
                }
            }
        }
        assert_same(&format!("{name} {x}x{y}x{z}"), &dout.download::<T>(input.len()), &want);
    }
}

#[test]
fn tiled_transposes() {
    let mut rng = Rng(3);
    check_tiled("transpose_kernel_u32", transpose::transpose_kernel_u32, &mut |n| rng.u32s(n));
    let mut rng = Rng(4);
    check_tiled("transpose_kernel_koala_bear", transpose::transpose_kernel_koala_bear, &mut |n| {
        rng.felts(n)
    });
    let mut rng = Rng(5);
    check_tiled(
        "transpose_kernel_koala_bear_extension",
        transpose::transpose_kernel_koala_bear_extension,
        &mut |n| rng.exts(n),
    );
}

/// The digest kernel (rows of 8) through the Rust launch (block (32, 32, 1)) and a small grid
/// whose swapped grid strides must still cover everything: CUDA's
/// out[z][x * dimY + y] = in[z][y * dimX + x].
fn check_digest<T: Copy + Default + PartialEq + std::fmt::Debug>(
    name: &str,
    kernel: K,
    gen: &mut dyn FnMut(usize) -> Vec<T>,
) {
    for &(x, y, z) in TRANSPOSE_SHAPES.iter().filter(|s| s.0 * s.1 * s.2 <= 1 << 17) {
        for (grid, block) in [
            (dim(x.div_ceil(32), y.div_ceil(32), z), dim(32, 32, 1)),
            (dim(1, 2, 1), dim(16, 8, 1)),
        ] {
            let flat = gen(8 * x * y * z);
            let input: Vec<[T; 8]> =
                flat.chunks(8).map(|c| std::array::from_fn(|k| c[k])).collect();
            let (din, dout) =
                (Dev::upload(&input), Dev::zeroed(input.len() * 8 * std::mem::size_of::<T>()));
            let (dx, dy, dz) = (x as u64, y as u64, z as u64);
            launch(
                kernel,
                grid,
                block,
                &[arg(&din.ptr), arg(&dout.ptr), arg(&dx), arg(&dy), arg(&dz)],
                0,
            );
            let mut want = vec![[T::default(); 8]; input.len()];
            for m in 0..z {
                for i in 0..x {
                    for j in 0..y {
                        want[m * x * y + i * y + j] = input[m * x * y + j * x + i];
                    }
                }
            }
            assert_same(
                &format!("{name} {x}x{y}x{z} grid={grid:?}"),
                &dout.download::<[T; 8]>(input.len()),
                &want,
            );
        }
    }
}

#[test]
fn digest_transposes() {
    let mut rng = Rng(6);
    check_digest("transpose_kernel_u32_digest", transpose::transpose_kernel_u32_digest, &mut |n| {
        rng.u32s(n)
    });
    let mut rng = Rng(7);
    check_digest(
        "transpose_kernel_koala_bear_digest",
        transpose::transpose_kernel_koala_bear_digest,
        &mut |n| rng.felts(n),
    );
}

// ---- reductions (reduce.metal) -----------------------------------------------------------------

/// Block shapes of the reduction tests: the Rust callers' 256, the power-of-two extremes and the
/// non-power-of-two SIMD-group counts the CUDA tail fold exists for.
const REDUCE_BLOCKS: &[usize] = &[32, 96, 160, 224, 256, 288, 512, 1024];

/// The partial grid of `partial_sum_reduction_into` (cuda/src/tensor/reduce.rs, stride 4).
fn partial_grid(height: usize, block: usize) -> usize {
    height.div_ceil(block).div_ceil(4).max(1)
}

/// The block (of `grid` blocks of `block` threads) whose grid-stride loop visits element i.
fn block_of(i: usize, block: usize, grid: usize) -> usize {
    (i / block) % grid
}

/// partial[b * grid + bx] = sum over i of this block of term(b, i) (the partial kernels' model).
fn partial_model<T: Copy + std::ops::Add<Output = T>>(
    width: usize,
    height: usize,
    block: usize,
    grid: usize,
    zero: T,
    term: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    let mut out = vec![zero; width * grid];
    for b in 0..width {
        for i in 0..height {
            let slot = b * grid + block_of(i, block, grid);
            out[slot] = out[slot] + term(b, i);
        }
    }
    out
}

/// Launches a partial kernel (partial, A, [B,] width, height) with the Rust shape and returns
/// the partials.
fn run_partial<T: Copy + Default>(
    kernel: K,
    a: &Dev,
    b: Option<&Dev>,
    width: usize,
    height: usize,
    block: usize,
    grid: usize,
) -> Vec<T> {
    let partial = Dev::zeroed(width * grid * std::mem::size_of::<T>());
    let (w, h) = (width as u64, height as u64);
    let shmem = (block / 32) * std::mem::size_of::<T>();
    let mut args = vec![arg(&partial.ptr), arg(&a.ptr)];
    if let Some(b) = b {
        args.push(arg(&b.ptr));
    }
    args.extend([arg(&w), arg(&h)]);
    launch(kernel, dim(grid, width, 1), dim(block, 1, 1), &args, shmem);
    partial.download(width * grid)
}

/// The reduction shapes: (width, height, block, grid). Grids are the Rust callers' and a fixed
/// small one (multiple grid-stride iterations per thread).
fn reduce_shapes() -> Vec<(usize, usize, usize, usize)> {
    let mut shapes = Vec::new();
    for &height in SIZES {
        for &block in REDUCE_BLOCKS {
            for width in [1, 3] {
                if height >= 1 << 16 && (width > 1 || block != 256) {
                    continue;
                }
                shapes.push((width, height, block, partial_grid(height, block)));
                shapes.push((width, height, block, 2));
            }
        }
    }
    shapes
}

#[test]
fn partial_sums() {
    let mut rng = Rng(8);
    for (width, height, block, grid) in reduce_shapes() {
        let what = |k: &str| format!("{k} width={width} height={height} block={block} grid={grid}");
        let a = rng.felts(width * height);
        let da = Dev::upload(&a);
        let k = reduce::koala_bear_sum_partial_block_reduce_kernel;
        let want = partial_model(width, height, block, grid, F::zero(), |b, i| a[b * height + i]);
        assert_same(
            &what("partial sum felt"),
            &run_partial::<F>(k, &da, None, width, height, block, grid),
            &want,
        );

        let a = rng.exts(width * height);
        let da = Dev::upload(&a);
        let k = reduce::koala_bear_extension_sum_partial_block_reduce_kernel;
        let want = partial_model(width, height, block, grid, EF::zero(), |b, i| a[b * height + i]);
        assert_same(
            &what("partial sum ext"),
            &run_partial::<EF>(k, &da, None, width, height, block, grid),
            &want,
        );
    }
}

/// blockSum adds the row sums into `result`, which holds a start value (the callers zero it; a
/// non-zero start checks that the kernel adds rather than stores).
fn run_block_sum<T: Copy + Default>(
    kernel: K,
    a: &[T],
    start: &[T],
    width: usize,
    height: usize,
    block: usize,
    grid: usize,
) -> Vec<T> {
    let (da, dr) = (Dev::upload(a), Dev::upload(start));
    let (w, h) = (width as u64, height as u64);
    launch(
        kernel,
        dim(grid, width, 1),
        dim(block, 1, 1),
        &[arg(&da.ptr), arg(&dr.ptr), arg(&w), arg(&h)],
        0,
    );
    dr.download(width)
}

#[test]
fn block_sums() {
    let mut rng = Rng(9);
    for (width, height, block, grid) in reduce_shapes() {
        let what = |k: &str| format!("{k} width={width} height={height} block={block} grid={grid}");
        let a = rng.felts(width * height);
        let start = rng.felts(width);
        let want: Vec<F> = (0..width)
            .map(|b| a[b * height..][..height].iter().fold(start[b], |s, x| s + *x))
            .collect();
        let k = reduce::koala_bear_sum_block_reduce_kernel;
        assert_same(
            &what("block sum felt"),
            &run_block_sum(k, &a, &start, width, height, block, grid),
            &want,
        );

        let a = rng.exts(width * height);
        let start = rng.exts(width);
        let want: Vec<EF> = (0..width)
            .map(|b| a[b * height..][..height].iter().fold(start[b], |s, x| s + *x))
            .collect();
        let k = reduce::koala_bear_extension_sum_block_reduce_kernel;
        assert_same(
            &what("block sum ext"),
            &run_block_sum(k, &a, &start, width, height, block, grid),
            &want,
        );
    }
}

/// The whole sum pipeline of `partial_sum_reduction_into` (partial pass, repeated partial passes
/// until at most 2 * 256 partials, block sum into a zeroed result) against a plain row sum.
fn pipeline_sum<T: Copy + Default>(
    partial_k: K,
    block_k: K,
    a: &[T],
    width: usize,
    height: usize,
) -> Vec<T> {
    let mut cur = Dev::upload(a);
    let mut h = height;
    loop {
        let grid = partial_grid(h, 256);
        let partials: Vec<T> = run_partial(partial_k, &cur, None, width, h, 256, grid);
        cur = Dev::upload(&partials);
        h = grid;
        if h <= 2 * 256 {
            break;
        }
    }
    let start = vec![T::default(); width];
    let flat: Vec<T> = cur.download(width * h);
    run_block_sum(block_k, &flat, &start, width, h, 256, partial_grid(h, 256))
}

#[test]
fn sum_pipeline() {
    let mut rng = Rng(10);
    for (width, height) in [(1, 1), (2, 1000), (1, 1 << 20), (4, (1 << 18) + 3), (1, (1 << 22) - 1)]
    {
        let a = rng.felts(width * height);
        let want: Vec<F> =
            (0..width).map(|b| a[b * height..][..height].iter().copied().sum()).collect();
        let got = pipeline_sum(
            reduce::koala_bear_sum_partial_block_reduce_kernel,
            reduce::koala_bear_sum_block_reduce_kernel,
            &a,
            width,
            height,
        );
        assert_same(&format!("sum pipeline felt {width}x{height}"), &got, &want);
        let a = rng.exts(width * height);
        let want: Vec<EF> =
            (0..width).map(|b| a[b * height..][..height].iter().copied().sum()).collect();
        let got = pipeline_sum(
            reduce::koala_bear_extension_sum_partial_block_reduce_kernel,
            reduce::koala_bear_extension_sum_block_reduce_kernel,
            &a,
            width,
            height,
        );
        assert_same(&format!("sum pipeline ext {width}x{height}"), &got, &want);
    }
}

#[test]
fn partial_dots_and_inner_products() {
    let mut rng = Rng(11);
    for (width, height, block, grid) in reduce_shapes() {
        let what = |k: &str| format!("{k} width={width} height={height} block={block} grid={grid}");
        let (fa, fb) = (rng.felts(width * height), rng.felts(width * height));
        let (ea, eb) = (rng.exts(width * height), rng.exts(width * height));
        let (fv, ev) = (rng.felts(height), rng.exts(height));
        let (dfa, dfb, dea, deb) =
            (Dev::upload(&fa), Dev::upload(&fb), Dev::upload(&ea), Dev::upload(&eb));
        let (dfv, dev_) = (Dev::upload(&fv), Dev::upload(&ev));

        // partialBlockInnerProductKernel: A[b, i] * B[b, i].
        let k = reduce::partial_inner_product_koala_bear_kernel;
        let want = partial_model(width, height, block, grid, F::zero(), |b, i| {
            fa[b * height + i] * fb[b * height + i]
        });
        assert_same(
            &what("inner product felt"),
            &run_partial::<F>(k, &dfa, Some(&dfb), width, height, block, grid),
            &want,
        );
        let k = reduce::partial_inner_product_koala_bear_extension_kernel;
        let want = partial_model(width, height, block, grid, EF::zero(), |b, i| {
            ea[b * height + i] * eb[b * height + i]
        });
        assert_same(
            &what("inner product ext"),
            &run_partial::<EF>(k, &dea, Some(&deb), width, height, block, grid),
            &want,
        );
        let k = reduce::partial_inner_product_koala_bear_base_extension_kernel;
        let want = partial_model(width, height, block, grid, EF::zero(), |b, i| {
            ea[b * height + i] * fb[b * height + i]
        });
        assert_same(
            &what("inner product ext*base"),
            &run_partial::<EF>(k, &dea, Some(&dfb), width, height, block, grid),
            &want,
        );

        // partialBlockDotKernel: B[i] * A[b, i] (B shared by the rows).
        let k = reduce::partial_dot_koala_bear_kernel;
        let want =
            partial_model(width, height, block, grid, F::zero(), |b, i| fv[i] * fa[b * height + i]);
        assert_same(
            &what("partial dot felt"),
            &run_partial::<F>(k, &dfa, Some(&dfv), width, height, block, grid),
            &want,
        );
        let k = reduce::partial_dot_koala_bear_extension_kernel;
        let want = partial_model(width, height, block, grid, EF::zero(), |b, i| {
            ev[i] * ea[b * height + i]
        });
        assert_same(
            &what("partial dot ext"),
            &run_partial::<EF>(k, &dea, Some(&dev_), width, height, block, grid),
            &want,
        );
        let k = reduce::partial_dot_koala_bear_base_extension_kernel;
        let want = partial_model(width, height, block, grid, EF::zero(), |b, i| {
            ev[i] * fa[b * height + i]
        });
        assert_same(
            &what("partial dot base*ext"),
            &run_partial::<EF>(k, &dfa, Some(&dev_), width, height, block, grid),
            &want,
        );
    }
}

#[test]
fn dots_along_the_short_dimension() {
    let mut rng = Rng(12);
    for &height in SIZES {
        for width in [1, 2, 7, 33] {
            if height >= 1 << 16 && width > 2 {
                continue;
            }
            for grid in [grid_256(height), 2] {
                let what = |k: &str| format!("{k} width={width} height={height} grid={grid}");
                let (fa, ea) = (rng.felts(width * height), rng.exts(width * height));
                let (fb, eb) = (rng.felts(width), rng.exts(width));
                let run = |k: K, a: &Dev, b: &Dev, out_bytes: usize| {
                    let r = Dev::zeroed(height * out_bytes);
                    let (w, h) = (width as u64, height as u64);
                    launch(
                        k,
                        dim(grid, 1, 1),
                        dim(256, 1, 1),
                        &[arg(&r.ptr), arg(&a.ptr), arg(&b.ptr), arg(&w), arg(&h)],
                        0,
                    );
                    r
                };
                let (dfa, dea, dfb, deb) =
                    (Dev::upload(&fa), Dev::upload(&ea), Dev::upload(&fb), Dev::upload(&eb));

                let r = run(
                    reduce::dot_along_short_dimension_kernel_koala_bear_base_base,
                    &dfa,
                    &dfb,
                    4,
                );
                let want: Vec<F> = (0..height)
                    .map(|i| (0..width).fold(F::zero(), |s, j| s + fb[j] * fa[j * height + i]))
                    .collect();
                assert_same(&what("dot short base_base"), &r.download::<F>(height), &want);

                let r = run(
                    reduce::dot_along_short_dimension_kernel_koala_bear_base_extension,
                    &dfa,
                    &deb,
                    16,
                );
                let want: Vec<EF> = (0..height)
                    .map(|i| (0..width).fold(EF::zero(), |s, j| s + eb[j] * fa[j * height + i]))
                    .collect();
                assert_same(&what("dot short base_ext"), &r.download::<EF>(height), &want);

                let r = run(
                    reduce::dot_along_short_dimension_kernel_koala_bear_extension_extension,
                    &dea,
                    &deb,
                    16,
                );
                let want: Vec<EF> = (0..height)
                    .map(|i| (0..width).fold(EF::zero(), |s, j| s + eb[j] * ea[j * height + i]))
                    .collect();
                assert_same(&what("dot short ext_ext"), &r.download::<EF>(height), &want);
            }
        }
    }
}

/// reduceKernel: a grid-stride loop over columns j (y), partial sums per x block.
#[test]
fn column_reductions() {
    let mut rng = Rng(13);
    for &height in SIZES.iter().filter(|&&h| h <= 1 << 16) {
        for width in [1, 5] {
            for (gx, gy) in [(partial_grid(height, 256), width), (1, 1), (4, 2)] {
                let what = |k: &str| format!("{k} width={width} height={height} grid=({gx},{gy})");
                let run = |k: K, input: &Dev, size: usize| {
                    let out = Dev::zeroed(width * gx * size);
                    let (w, h) = (width as u64, height as u64);
                    launch(
                        k,
                        dim(gx, gy, 1),
                        dim(256, 1, 1),
                        &[arg(&input.ptr), arg(&out.ptr), arg(&w), arg(&h)],
                        8 * size,
                    );
                    out
                };
                let a = rng.felts(width * height);
                let out = run(kernels::reduce_kernel_felt, &Dev::upload(&a), 4);
                let want =
                    partial_model(width, height, 256, gx, F::zero(), |b, i| a[b * height + i]);
                assert_same(&what("reduce_kernel_felt"), &out.download::<F>(width * gx), &want);
                let a = rng.exts(width * height);
                let out = run(kernels::reduce_kernel_ext, &Dev::upload(&a), 16);
                let want =
                    partial_model(width, height, 256, gx, EF::zero(), |b, i| a[b * height + i]);
                assert_same(&what("reduce_kernel_ext"), &out.download::<EF>(width * gx), &want);
            }
        }
    }
}

// ---- MLE kernels (mle.metal) ---------------------------------------------------------------------

/// eq(point, i) = prod_k (bit_k(i) ? z_k : 1 - z_k), bits MSB first, by doubling (an independent
/// construction from the kernels' per-element product).
fn eq_table<T: AbstractField + Copy>(point: &[T]) -> Vec<T> {
    let mut table = vec![T::one()];
    for z in point {
        table = table.iter().flat_map(|v| [*v * (T::one() - *z), *v * *z]).collect();
    }
    table
}

fn run_partial_lagrange<T: Copy + Default>(
    kernel: K,
    point: &[T],
    grid: usize,
    block: usize,
) -> Vec<T> {
    let n = point.len();
    let (dp, out) = (Dev::upload(point), Dev::zeroed((1usize << n) * std::mem::size_of::<T>()));
    let n64 = n as u64;
    launch(kernel, dim(grid, 1, 1), dim(block, 1, 1), &[arg(&out.ptr), arg(&dp.ptr), arg(&n64)], 0);
    out.download(1 << n)
}

#[test]
fn partial_lagrange_tables() {
    let mut rng = Rng(14);
    for n in 0..=20usize {
        let grid = (1usize << n).div_ceil(256);
        let point = rng.felts(n);
        let got = run_partial_lagrange(mle::partial_lagrange_koala_bear, &point, grid, 256);
        assert_same(&format!("partial_lagrange felt n={n}"), &got, &eq_table(&point));
        let got = run_partial_lagrange(mle::partial_lagrange_koala_bear, &point, 1, 64);
        assert_same(&format!("partial_lagrange felt n={n} grid=1"), &got, &eq_table(&point));

        let point = rng.exts(n);
        let want = eq_table(&point);
        let got =
            run_partial_lagrange(mle::partial_lagrange_koala_bear_extension, &point, grid, 256);
        assert_same(&format!("partial_lagrange ext n={n}"), &got, &want);
        if n >= 8 {
            // The tiled kernel with eval.rs's grid, and with one block (tile-stride loop).
            let tiled = mle::partial_lagrange_tiled_koala_bear_extension;
            let g = (1usize << (n - 8)).div_ceil(32).clamp(1, 2720);
            assert_same(
                &format!("partial_lagrange_tiled n={n}"),
                &run_partial_lagrange(tiled, &point, g, 256),
                &want,
            );
            assert_same(
                &format!("partial_lagrange_tiled n={n} grid=1"),
                &run_partial_lagrange(tiled, &point, 1, 256),
                &want,
            );
        }
    }
}

#[test]
fn partial_geq_tables() {
    for n in [0usize, 1, 5, 10, 17] {
        let size = 1usize << n;
        for threshold in [0, 1, size / 2, size.saturating_sub(1), size, size + 3] {
            let out = Dev::zeroed(size * 4);
            let (t, n64) = (threshold as u64, n as u64);
            launch(
                mle::partial_geq_koala_bear,
                dim(grid_256(size), 1, 1),
                dim(256, 1, 1),
                &[arg(&out.ptr), arg(&t), arg(&n64)],
                0,
            );
            let want: Vec<F> =
                (0..size).map(|i| if i >= threshold { F::one() } else { F::zero() }).collect();
            assert_same(
                &format!("partial_geq n={n} threshold={threshold}"),
                &out.download::<F>(size),
                &want,
            );
        }
    }
}

/// The fold shapes: (output height, width). The heights include 1 and odd values.
const FOLD_SHAPES: &[(usize, usize)] = &[
    (1, 1),
    (1, 3),
    (31, 2),
    (32, 1),
    (33, 3),
    (255, 1),
    (1024, 4),
    (4097, 2),
    (1 << 16, 1),
    ((1 << 19) + 1, 1),
];

fn run_fold<Fi: Copy, Eo: Copy + Default, B: Copy>(
    kernel: K,
    input: &[Fi],
    beta: B,
    out_h: usize,
    width: usize,
    grid: Dim3,
) -> Vec<Eo> {
    let (din, out) = (Dev::upload(input), Dev::zeroed(out_h * width * std::mem::size_of::<Eo>()));
    let (h, w) = (out_h as u64, width as u64);
    launch(
        kernel,
        grid,
        dim(256, 1, 1),
        &[arg(&din.ptr), arg(&out.ptr), arg(&beta), arg(&h), arg(&w)],
        0,
    );
    out.download(out_h * width)
}

#[test]
fn mle_folds() {
    let mut rng = Rng(15);
    for &(out_h, width) in FOLD_SHAPES {
        // fold.rs: block 256, grid (ceil(h / (256 * 16)), width); and a small grid.
        for grid in [dim(out_h.div_ceil(256 * 16), width, 1), dim(1, 1, 1)] {
            let what = |k: &str| format!("{k} out_h={out_h} width={width} grid={grid:?}");
            let fin = rng.felts(2 * out_h * width);
            let (fbeta, ebeta) = (rng.felt(), rng.ext());
            let want: Vec<F> = (0..width * out_h)
                .map(|t| {
                    let (j, i) = (t / out_h, t % out_h);
                    fbeta * fin[j * 2 * out_h + 2 * i + 1] + fin[j * 2 * out_h + 2 * i]
                })
                .collect();
            let got = run_fold::<F, F, F>(
                mle::mle_fold_koala_bear_base_base,
                &fin,
                fbeta,
                out_h,
                width,
                grid,
            );
            assert_same(&what("mle_fold base_base"), &got, &want);

            let want: Vec<EF> = (0..width * out_h)
                .map(|t| {
                    let (j, i) = (t / out_h, t % out_h);
                    ebeta * fin[j * 2 * out_h + 2 * i + 1] + fin[j * 2 * out_h + 2 * i]
                })
                .collect();
            let got = run_fold::<F, EF, EF>(
                mle::mle_fold_koala_bear_base_extension,
                &fin,
                ebeta,
                out_h,
                width,
                grid,
            );
            assert_same(&what("mle_fold base_ext"), &got, &want);

            let ein = rng.exts(2 * out_h * width);
            let want: Vec<EF> = (0..width * out_h)
                .map(|t| {
                    let (j, i) = (t / out_h, t % out_h);
                    ebeta * ein[j * 2 * out_h + 2 * i + 1] + ein[j * 2 * out_h + 2 * i]
                })
                .collect();
            let got = run_fold::<EF, EF, EF>(
                mle::mle_fold_koala_bear_ext_ext,
                &ein,
                ebeta,
                out_h,
                width,
                grid,
            );
            assert_same(&what("mle_fold ext_ext"), &got, &want);
        }
    }
}

/// fixLastVariableInPlace with one thread (its only well-defined launch; see mle.metal), width 1.
#[test]
fn fix_last_variable_in_place() {
    let mut rng = Rng(16);
    for out_h in [1usize, 2, 33, 1000] {
        let fin = rng.felts(2 * out_h);
        let alpha = rng.felt();
        let d = Dev::upload(&fin);
        let (h, w) = (out_h as u64, 1u64);
        launch(
            mle::mle_fix_last_variable_in_place_koala_bear_base,
            dim(1, 1, 1),
            dim(1, 1, 1),
            &[arg(&d.ptr), arg(&alpha), arg(&h), arg(&w)],
            0,
        );
        let want: Vec<F> =
            (0..out_h).map(|i| alpha * (fin[2 * i + 1] - fin[2 * i]) + fin[2 * i]).collect();
        assert_same(&format!("in place felt out_h={out_h}"), &d.download::<F>(out_h), &want);

        let ein = rng.exts(2 * out_h);
        let alpha = rng.ext();
        let d = Dev::upload(&ein);
        launch(
            mle::mle_fix_last_variable_in_place_koala_bear_extension,
            dim(1, 1, 1),
            dim(1, 1, 1),
            &[arg(&d.ptr), arg(&alpha), arg(&h), arg(&w)],
            0,
        );
        let want: Vec<EF> =
            (0..out_h).map(|i| alpha * (ein[2 * i + 1] - ein[2 * i]) + ein[2 * i]).collect();
        assert_same(&format!("in place ext out_h={out_h}"), &d.download::<EF>(out_h), &want);
    }
}

/// The fix-last-variable model: out[j][i] = alpha * (one - zero) + zero over the input height h,
/// with the last `one` of an odd height replaced by pad(j).
fn fix_model<T: Copy>(
    input: &[T],
    h: usize,
    width: usize,
    alpha: EF,
    pad: impl Fn(usize) -> T,
    lift: impl Fn(T) -> EF,
) -> Vec<EF> {
    let out_h = h.div_ceil(2);
    (0..width * out_h)
        .map(|t| {
            let (j, i) = (t / out_h, t % out_h);
            let zero = lift(input[j * h + 2 * i]);
            let one = if 2 * i + 1 < h { lift(input[j * h + 2 * i + 1]) } else { lift(pad(j)) };
            alpha * (one - zero) + zero
        })
        .collect()
}

/// The input heights of the fix-last-variable tests (odd ones use the padding).
const FIX_HEIGHTS: &[usize] = &[1, 2, 3, 31, 32, 33, 255, 256, 257, 4097, (1 << 17) + 1, 1 << 17];

/// restrict.rs's grid (fill-grid on): block 256, grid
/// (max(ceil(oh / (256 * 128)), min(ceil(oh / 256), 1024 / width)), width).
fn fix_grid(out_h: usize, width: usize) -> Dim3 {
    let x = out_h.div_ceil(256 * 128).max(out_h.div_ceil(256).min(1024 / width.max(1)).max(1));
    dim(x, width, 1)
}

#[test]
fn fix_last_variable_with_padding_values() {
    let mut rng = Rng(17);
    for &h in FIX_HEIGHTS {
        for width in [1usize, 3] {
            for grid in [fix_grid(h.div_ceil(2), width), dim(1, 1, 1)] {
                let what = |k: &str| format!("{k} h={h} width={width} grid={grid:?}");
                let alpha = rng.ext();
                let (h64, w64) = (h as u64, width as u64);
                let out_h = h.div_ceil(2);

                let fin = rng.felts(h * width);
                let pads = rng.felts(width);
                let (din, dpad, out) =
                    (Dev::upload(&fin), Dev::upload(&pads), Dev::zeroed(out_h * width * 16));
                launch(
                    kernels::fix_last_variable_felt_ext_kernel,
                    grid,
                    dim(256, 1, 1),
                    &[
                        arg(&din.ptr),
                        arg(&out.ptr),
                        arg(&dpad.ptr),
                        arg(&alpha),
                        arg(&h64),
                        arg(&w64),
                    ],
                    0,
                );
                let want = fix_model(&fin, h, width, alpha, |j| pads[j], EF::from_base);
                assert_same(
                    &what("fix_last_variable felt_ext"),
                    &out.download::<EF>(out_h * width),
                    &want,
                );

                let ein = rng.exts(h * width);
                let epads = rng.exts(width);
                let (din, dpad, out) =
                    (Dev::upload(&ein), Dev::upload(&epads), Dev::zeroed(out_h * width * 16));
                launch(
                    kernels::fix_last_variable_ext_ext_kernel,
                    grid,
                    dim(256, 1, 1),
                    &[
                        arg(&din.ptr),
                        arg(&out.ptr),
                        arg(&dpad.ptr),
                        arg(&alpha),
                        arg(&h64),
                        arg(&w64),
                    ],
                    0,
                );
                let want = fix_model(&ein, h, width, alpha, |j| epads[j], |x| x);
                assert_same(
                    &what("fix_last_variable ext_ext"),
                    &out.download::<EF>(out_h * width),
                    &want,
                );
            }
        }
    }
}

/// An even height never reads the padding values: a null pointer is fine there (as on CUDA).
#[test]
fn fix_last_variable_even_height_ignores_null_padding() {
    let mut rng = Rng(18);
    let (h, width) = (64usize, 2usize);
    let fin = rng.felts(h * width);
    let alpha = rng.ext();
    let (din, out) = (Dev::upload(&fin), Dev::zeroed(h / 2 * width * 16));
    let null: *mut c_void = std::ptr::null_mut();
    let (h64, w64) = (h as u64, width as u64);
    launch(
        kernels::fix_last_variable_felt_ext_kernel,
        fix_grid(h / 2, width),
        dim(256, 1, 1),
        &[arg(&din.ptr), arg(&out.ptr), arg(&null), arg(&alpha), arg(&h64), arg(&w64)],
        0,
    );
    let want = fix_model(&fin, h, width, alpha, |_| unreachable!(), EF::from_base);
    assert_same("fix_last_variable null padding", &out.download::<EF>(h / 2 * width), &want);
}

#[test]
fn fix_last_variable_constant_and_zero_padding() {
    let mut rng = Rng(19);
    for &h in FIX_HEIGHTS {
        for width in [1usize, 3] {
            for grid in [fix_grid(h.div_ceil(2), width), dim(1, 1, 1)] {
                let what = |k: &str| format!("{k} h={h} width={width} grid={grid:?}");
                let out_h = h.div_ceil(2);
                let (h64, w64) = (h as u64, width as u64);
                // `alpha` on the host, or (alpha_device not null) on the device with a decoy host
                // value that must be ignored.
                let alpha = rng.ext();
                let dalpha = Dev::upload(&[alpha]);
                let null: *mut c_void = std::ptr::null_mut();
                for device_alpha in [false, true] {
                    let host_alpha = if device_alpha { rng.ext() } else { alpha };
                    let alpha_ptr = if device_alpha { dalpha.ptr } else { null };

                    let fin = rng.felts(h * width);
                    let pad = rng.felt();
                    let (din, out) = (Dev::upload(&fin), Dev::zeroed(out_h * width * 16));
                    launch(
                        kernels::mle_fix_last_variable_koala_bear_base_extension_constant_padding,
                        grid,
                        dim(256, 1, 1),
                        &[
                            arg(&din.ptr),
                            arg(&out.ptr),
                            arg(&pad),
                            arg(&host_alpha),
                            arg(&alpha_ptr),
                            arg(&h64),
                            arg(&w64),
                        ],
                        0,
                    );
                    let want = fix_model(&fin, h, width, alpha, |_| pad, EF::from_base);
                    assert_same(
                        &what(&format!("constant padding base_ext dev_alpha={device_alpha}")),
                        &out.download::<EF>(out_h * width),
                        &want,
                    );

                    let ein = rng.exts(h * width);
                    let epad = rng.ext();
                    let (din, out) = (Dev::upload(&ein), Dev::zeroed(out_h * width * 16));
                    launch(
                        kernels::mle_fix_last_variable_koala_bear_ext_ext_constant_padding,
                        grid,
                        dim(256, 1, 1),
                        &[
                            arg(&din.ptr),
                            arg(&out.ptr),
                            arg(&epad),
                            arg(&host_alpha),
                            arg(&alpha_ptr),
                            arg(&h64),
                            arg(&w64),
                        ],
                        0,
                    );
                    let want = fix_model(&ein, h, width, alpha, |_| epad, |x| x);
                    assert_same(
                        &what(&format!("constant padding ext_ext dev_alpha={device_alpha}")),
                        &out.download::<EF>(out_h * width),
                        &want,
                    );
                }

                let ein = rng.exts(h * width);
                let (din, out) = (Dev::upload(&ein), Dev::zeroed(out_h * width * 16));
                launch(
                    kernels::mle_fix_last_variable_koala_bear_ext_ext_zero_padding,
                    grid,
                    dim(256, 1, 1),
                    &[arg(&din.ptr), arg(&out.ptr), arg(&alpha), arg(&h64), arg(&w64)],
                    0,
                );
                let want = fix_model(&ein, h, width, alpha, |_| EF::zero(), |x| x);
                assert_same(
                    &what("zero padding ext_ext"),
                    &out.download::<EF>(out_h * width),
                    &want,
                );
            }
        }
    }
}

// ---- determinism (G-DET) -----------------------------------------------------------------------

/// The cross-threadgroup accumulation (blockSum's atomic compare-and-swap adds) and the block
/// trees, 50 times on the same input with 64 blocks racing per row: the bytes never change.
#[test]
fn reductions_are_identical_across_runs() {
    let mut rng = Rng(20);
    let (width, height) = (3usize, 1usize << 18);
    let a = rng.exts(width * height);
    let start = vec![EF::zero(); width];
    let want: Vec<EF> =
        (0..width).map(|b| a[b * height..][..height].iter().copied().sum()).collect();
    let k = reduce::koala_bear_extension_sum_block_reduce_kernel;
    let pk = reduce::koala_bear_extension_sum_partial_block_reduce_kernel;
    let da = Dev::upload(&a);
    let first: Vec<EF> = run_partial(pk, &da, None, width, height, 288, 37);
    for run in 0..50 {
        assert_same(
            &format!("block sum run {run}"),
            &run_block_sum(k, &a, &start, width, height, 256, 64),
            &want,
        );
        assert_same(
            &format!("partial sum run {run}"),
            &run_partial::<EF>(pk, &da, None, width, height, 288, 37),
            &first,
        );
    }
}

// ---- launch-shape fault (child process: a fault is the device's sticky error) --------------------

fn is_child() -> bool {
    std::env::var("K1_CHILD").is_ok_and(|v| v == "1")
}

#[test]
fn tiled_partial_lagrange_refuses_a_wrong_block() {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "--exact",
        "child_tiled_partial_lagrange_wrong_block",
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]);
    cmd.env("K1_CHILD", "1");
    cmd.env_remove("SP1_METAL_DEBUG");
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("K1 CHILD DONE"), "{text}");
}

#[test]
#[ignore = "child process of tiled_partial_lagrange_refuses_a_wrong_block"]
fn child_tiled_partial_lagrange_wrong_block() {
    assert!(is_child());
    let mut rng = Rng(21);
    let point = rng.exts(10);
    let (dp, out) = (Dev::upload(&point), Dev::zeroed((1 << 10) * 16));
    let n64 = 10u64;
    // 128 threads instead of 256: the kernel raises FAULT_SHAPE and writes nothing.
    launch(
        mle::partial_lagrange_tiled_koala_bear_extension,
        dim(1, 1, 1),
        dim(128, 1, 1),
        &[arg(&out.ptr), arg(&dp.ptr), arg(&n64)],
        0,
    );
    // SAFETY: the default stream.
    let e = unsafe { cuda_stream_synchronize(DEFAULT_STREAM) };
    let msg = message_of(e).unwrap_or_default();
    assert!(e != status::SUCCESS, "the wrong block size was not reported");
    assert!(msg.contains("partial_lagrange_tiled_koala_bear_extension"), "{msg}");
    sp1_gpu_sys::metal::stream::clear_device_error();
    let got: Vec<EF> = out.download(1 << 10);
    assert!(got.iter().all(|v| *v == EF::zero()), "the kernel wrote output after the fault");
    println!("K1 CHILD DONE: {msg}");
}

// ---- the largest tier (ignored: about 6 GiB of device memory; plain `gpu-run`) -------------------

#[test]
#[ignore = "largest tier: run alone under plain gpu-run (about 6 GiB GPU-resident)"]
fn largest_tier() {
    let n = 1usize << 28;
    let mut rng = Rng(22);
    let t0 = std::time::Instant::now();
    // add: 3 GiB.
    {
        let (a, b) = (rng.felts(n), rng.felts(n));
        let got = run_add::<F, F>(algebra::add_koala_bear_kernel, &a, &b, grid_256(n), 256);
        let want: Vec<F> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();
        assert_same("add 2^28", &got, &want);
    }
    // the sum pipeline over 2^28 base elements.
    {
        let a = rng.felts(n);
        let want: F = a.iter().copied().sum();
        let got = pipeline_sum(
            reduce::koala_bear_sum_partial_block_reduce_kernel,
            reduce::koala_bear_sum_block_reduce_kernel,
            &a,
            1,
            n,
        );
        assert_same("sum 2^28", &got, &[want]);
    }
    // base fold 2^28 -> 2^27.
    {
        let fin = rng.felts(n);
        let beta = rng.felt();
        let out_h = n / 2;
        let got = run_fold::<F, F, F>(
            mle::mle_fold_koala_bear_base_base,
            &fin,
            beta,
            out_h,
            1,
            dim(out_h.div_ceil(256 * 16), 1, 1),
        );
        let want: Vec<F> = (0..out_h).map(|i| beta * fin[2 * i + 1] + fin[2 * i]).collect();
        assert_same("fold 2^28", &got, &want);
    }
    // transpose of a 2^14 x 2^14 base matrix (2 GiB in + out).
    {
        let s = 1usize << 14;
        let input = rng.felts(s * s);
        let (din, dout) = (Dev::upload(&input), Dev::zeroed(s * s * 4));
        let (dx, dy, dz) = (s as u64, s as u64, 1u64);
        launch(
            transpose::transpose_kernel_koala_bear,
            dim(s / 32, s / 32, 1),
            dim(32, 8, 1),
            &[arg(&din.ptr), arg(&dout.ptr), arg(&dx), arg(&dy), arg(&dz)],
            0,
        );
        let got: Vec<F> = dout.download(s * s);
        let first = (0..s * s).find(|&t| got[t] != input[(t % s) * s + t / s]);
        assert!(first.is_none(), "transpose 2^14 x 2^14: first difference at {first:?}");
    }
    // eq table of dimension 26 (1 GiB of extension elements).
    {
        let point = rng.exts(26);
        let tiled = mle::partial_lagrange_tiled_koala_bear_extension;
        let g = (1usize << 18).div_ceil(32).clamp(1, 2720);
        assert_same(
            "partial_lagrange_tiled 26",
            &run_partial_lagrange(tiled, &point, g, 256),
            &eq_table(&point),
        );
    }
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    println!(
        "largest_tier: {:.1} s; peak allocator GPU-resident {} B ({:.2} GiB), peak device allocated {} B",
        t0.elapsed().as_secs_f64(),
        stats.peak_resident_bytes,
        stats.peak_resident_bytes as f64 / (1u64 << 30) as f64,
        stats.peak_device_allocated_bytes
    );
}

/// G-MEM record of the default suite: the peak GPU-resident bytes of this process. With
/// `--test-threads=1 --nocapture` it runs last (tests run in name order), after every other test.
#[test]
fn zz_memory_report() {
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    println!(
        "K1 G-MEM: peak allocator GPU-resident {} B, peak device allocated {} B",
        stats.peak_resident_bytes, stats.peak_device_allocated_bytes
    );
}
