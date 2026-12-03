//! I5: bit-exactness of the basefold / FRI batching and folding kernels
//! (and O6's Metal-only FRI codeword fold, against p3's `fold_even_odd`)
//! (`metal/kernels/basefold.metal`, ported from `lib/basefold/basefold.cu`) against CPU models of
//! the CUDA kernels.
//!
//! Every kernel runs through the production path: its getter (`sys/src/basefold.rs`),
//! `cuda_launch_kernel`, memory from `cuda_malloc` and copies through the C ABI. The launch shapes
//! are the Rust callers' (`basefold/src/fri.rs`: block 256 with a `div_ceil` grid) plus small grids
//! and other block sizes that exercise the grid-stride loops. Sentinels after each output range
//! check that nothing is written past it; the first difference is reported.
//!
//! Field elements cross the C ABI in their in-memory (Montgomery) form, as `sp1-gpu-cudart` copies
//! `SP1Field` / `SP1ExtensionField` slices (K1's `layouts_match_the_kernels` checks the layout).
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;

use slop_algebra::{AbstractExtensionField, AbstractField, Field, TwoAdicField};
use sp1_gpu_sys::basefold;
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

// ---- runtime helpers (as metal_stacking.rs) ----------------------------------------------------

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
        let mut init = vec![0u8; bytes];
        // SAFETY: plain data, size_of_val(values) <= bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                init.as_mut_ptr(),
                std::mem::size_of_val(values),
            )
        };
        // SAFETY: `bytes` bytes on both sides.
        ok(unsafe { cuda_mem_copy_host_to_device(ptr, init.as_ptr().cast(), bytes) });
        Self { ptr, bytes }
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

type K = unsafe extern "C" fn() -> KernelPtr;

/// Launches on the default stream (the copies use it too, so they are ordered).
#[track_caller]
fn launch(kernel: K, grid: usize, block: usize, args: &[*mut c_void]) {
    let mut a = args.to_vec();
    // SAFETY: `args` points to locals of the caller that outlive the call (the packer copies the
    // values); every pointer argument is device memory from cuda_malloc.
    ok(unsafe {
        cuda_launch_kernel(
            kernel(),
            Dim3::new(grid as u32, 1, 1),
            Dim3::new(block as u32, 1, 1),
            a.as_mut_ptr(),
            0,
            DEFAULT_STREAM,
        )
    });
}

fn sync() {
    // SAFETY: the default stream.
    ok(unsafe { cuda_stream_synchronize(DEFAULT_STREAM) });
}

/// SplitMix64: deterministic inputs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Mostly uniform, with the edge values 0, 1, P-1 and P-2 one time in eight.
    fn felt(&mut self) -> F {
        let r = self.next();
        let v = match r & 31 {
            0 => 0,
            1 => 1,
            2 => P - 1,
            3 => P - 2,
            _ => ((r >> 8) % P as u64) as u32,
        };
        F::from_canonical_u32(v)
    }

    fn ext(&mut self) -> EF {
        EF::from_base_slice(&[self.felt(), self.felt(), self.felt(), self.felt()])
    }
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

fn sentinel_felt() -> F {
    F::from_canonical_u32(0x1234_5678)
}

fn sentinel_ext() -> EF {
    EF::from_base_slice(&[sentinel_felt(); 4])
}

/// The grids a test runs: the caller's (`div_ceil(n, 256)` x 256), one threadgroup of 256, three of
/// 32 and seven of 64 (grid-stride loops with several iterations per thread).
fn grids(n: usize) -> Vec<(usize, usize)> {
    vec![(n.div_ceil(256).max(1), 256), (1, 256), (3, 32), (7, 64)]
}

// ---- CPU models of the CUDA kernels (basefold.cu) ----------------------------------------------

/// batchKernel: out[row] = sum_col beta[col] * input[col * height + row], columns in order.
fn model_batch(input: &[F], beta: &[EF], height: usize, width: usize) -> Vec<EF> {
    (0..height)
        .map(|row| {
            let mut acc = EF::zero();
            for (col, b) in beta.iter().enumerate().take(width) {
                acc += *b * input[col * height + row];
            }
            acc
        })
        .collect()
}

/// transposeEvenOdd on a [4, 2h] base matrix: out[k][i] = in[k][2i], out[k + 4][i] = in[k][2i + 1].
fn model_transpose_even_odd(input: &[F], h: usize) -> Vec<F> {
    let mut out = vec![F::zero(); 8 * h];
    for k in 0..4 {
        for i in 0..h {
            out[k * h + i] = input[k * 2 * h + 2 * i];
            out[(k + 4) * h + i] = input[k * 2 * h + 2 * i + 1];
        }
    }
    out
}

/// flattenToBase: out[k * h + i] = in[i].value[k].
fn model_flatten(input: &[EF], h: usize) -> Vec<F> {
    let mut out = vec![F::zero(); 4 * h];
    for (i, v) in input.iter().enumerate().take(h) {
        for (k, c) in v.as_base_slice().iter().enumerate() {
            out[k * h + i] = *c;
        }
    }
    out
}

// ---- runners -----------------------------------------------------------------------------------

/// Runs `batch_koala_bear_base_ext_kernel` once and returns the output (without the sentinels).
fn run_batch(
    input: &[F],
    beta: &[EF],
    height: usize,
    width: usize,
    grid: usize,
    block: usize,
) -> Vec<EF> {
    let din = Dev::upload(input);
    let dbeta = Dev::upload(beta);
    let init = vec![sentinel_ext(); height + 3];
    let dout = Dev::upload(&init);
    let (i, o, b, h, w) = (din.ptr, dout.ptr, dbeta.ptr, height, width);
    launch(
        basefold::batch_koala_bear_base_ext_kernel,
        grid,
        block,
        &[arg(&i), arg(&o), arg(&b), arg(&h), arg(&w)],
    );
    let got: Vec<EF> = dout.download(height + 3);
    assert_same("batch sentinels", &got[height..], &init[height..]);
    got[..height].to_vec()
}

fn check_batch(height: usize, width: usize, seed: u64) {
    let mut rng = Rng(seed);
    let input: Vec<F> = (0..height * width).map(|_| rng.felt()).collect();
    let beta: Vec<EF> = (0..width.max(1)).map(|_| rng.ext()).collect();
    let want = model_batch(&input, &beta, height, width);
    for (grid, block) in grids(height) {
        let got = run_batch(&input, &beta, height, width, grid, block);
        assert_same(
            &format!("batch_koala_bear_base_ext_kernel h {height} w {width} grid {grid}x{block}"),
            &got,
            &want,
        );
    }
}

fn check_batch_flattened(height: usize, width: usize, seed: u64) {
    let mut rng = Rng(seed);
    let input: Vec<F> = (0..height * width).map(|_| rng.felt()).collect();
    let beta: Vec<EF> = (0..width.max(1)).map(|_| rng.ext()).collect();
    // A non-zero initial output: the kernel accumulates into it.
    let init: Vec<F> = (0..4 * height).map(|_| rng.felt()).collect();
    let sums = model_batch(&input, &beta, height, width);
    let mut want = init.clone();
    for (row, s) in sums.iter().enumerate() {
        for (k, c) in s.as_base_slice().iter().enumerate() {
            want[k * height + row] += *c;
        }
    }
    for (grid, block) in grids(height) {
        let din = Dev::upload(&input);
        let dbeta = Dev::upload(&beta);
        let mut with_sentinels = init.clone();
        with_sentinels.extend([sentinel_felt(); 3]);
        let dout = Dev::upload(&with_sentinels);
        let (i, o, b, h, w) = (din.ptr, dout.ptr, dbeta.ptr, height, width);
        launch(
            basefold::batch_koala_bear_base_ext_kernel_flattened,
            grid,
            block,
            &[arg(&i), arg(&o), arg(&b), arg(&h), arg(&w)],
        );
        let got: Vec<F> = dout.download(4 * height + 3);
        assert_same(
            &format!("batch_flattened h {height} w {width} grid {grid}x{block}"),
            &got[..4 * height],
            &want,
        );
        assert_same("batch_flattened sentinels", &got[4 * height..], &[sentinel_felt(); 3]);
    }
}

fn run_transpose(input: &[F], h: usize, grid: usize, block: usize) -> Vec<F> {
    let din = Dev::upload(input);
    let init = vec![sentinel_felt(); 8 * h + 3];
    let dout = Dev::upload(&init);
    let (i, o, oh) = (din.ptr, dout.ptr, h);
    launch(
        basefold::transpose_even_odd_koala_bear_base_ext_kernel,
        grid,
        block,
        &[arg(&i), arg(&o), arg(&oh)],
    );
    let got: Vec<F> = dout.download(8 * h + 3);
    assert_same("transpose sentinels", &got[8 * h..], &init[8 * h..]);
    got[..8 * h].to_vec()
}

fn check_transpose(h: usize, seed: u64) {
    let mut rng = Rng(seed);
    let input: Vec<F> = (0..8 * h).map(|_| rng.felt()).collect();
    let want = model_transpose_even_odd(&input, h);
    for (grid, block) in grids(h) {
        let got = run_transpose(&input, h, grid, block);
        assert_same(&format!("transpose_even_odd h {h} grid {grid}x{block}"), &got, &want);
    }
}

fn run_flatten(input: &[EF], h: usize, grid: usize, block: usize) -> Vec<F> {
    let din = Dev::upload(input);
    let init = vec![sentinel_felt(); 4 * h + 3];
    let dout = Dev::upload(&init);
    let (i, o, hh) = (din.ptr, dout.ptr, h);
    launch(
        basefold::flatten_to_base_koala_bear_base_ext_kernel,
        grid,
        block,
        &[arg(&i), arg(&o), arg(&hh)],
    );
    let got: Vec<F> = dout.download(4 * h + 3);
    assert_same("flatten sentinels", &got[4 * h..], &init[4 * h..]);
    got[..4 * h].to_vec()
}

fn check_flatten(h: usize, seed: u64) {
    let mut rng = Rng(seed);
    let input: Vec<EF> = (0..h).map(|_| rng.ext()).collect();
    let want = model_flatten(&input, h);
    for (grid, block) in grids(h) {
        let got = run_flatten(&input, h, grid, block);
        assert_same(&format!("flatten_to_base h {h} grid {grid}x{block}"), &got, &want);
    }
}

// ---- tests -------------------------------------------------------------------------------------

/// Heights: 0, 1, around a SIMD group and a threadgroup, powers of two +-1, and 2^16 + 3.
const HEIGHTS: &[usize] = &[0, 1, 2, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, (1 << 16) + 3];

#[test]
fn batch_matches_cuda() {
    for (n, &h) in HEIGHTS.iter().enumerate() {
        for &w in &[0usize, 1, 2, 7, 33] {
            check_batch(h, w, 1000 + n as u64 * 31 + w as u64);
        }
    }
    // A wide batch (FriCudaProver batches every committed column of both rounds).
    check_batch(4096, 300, 7);
}

/// The prover's largest shape class: 2^21 rows (LOG_STACKING_HEIGHT 21) of 16 columns.
#[test]
fn batch_matches_cuda_at_stacking_height() {
    let h = 1 << 21;
    let w = 16;
    let mut rng = Rng(99);
    let input: Vec<F> = (0..h * w).map(|_| rng.felt()).collect();
    let beta: Vec<EF> = (0..w).map(|_| rng.ext()).collect();
    let want = model_batch(&input, &beta, h, w);
    let got = run_batch(&input, &beta, h, w, h.div_ceil(256), 256);
    assert_same("batch 2^21 x 16", &got, &want);
}

#[test]
fn batch_flattened_matches_cuda() {
    for (n, &h) in HEIGHTS.iter().enumerate() {
        for &w in &[0usize, 1, 3, 17] {
            check_batch_flattened(h, w, 2000 + n as u64 * 31 + w as u64);
        }
    }
}

#[test]
fn transpose_even_odd_matches_cuda() {
    for (n, &h) in HEIGHTS.iter().enumerate() {
        check_transpose(h, 3000 + n as u64);
    }
    // A commit-phase round at the stacking height: a codeword of 2^22 (blowup 2) halves to 2^21.
    check_transpose(1 << 21, 3999);
}

#[test]
fn flatten_to_base_matches_cuda() {
    for (n, &h) in HEIGHTS.iter().enumerate() {
        check_flatten(h, 4000 + n as u64);
    }
    check_flatten(1 << 21, 4999);
}

/// G-DET: 20 repeats of each kernel on one shape give the same bytes (each also equals the model).
#[test]
fn repeated_runs_are_identical() {
    let (h, w) = ((1 << 14) + 5, 40);
    let mut rng = Rng(5);
    let input: Vec<F> = (0..h * w).map(|_| rng.felt()).collect();
    let beta: Vec<EF> = (0..w).map(|_| rng.ext()).collect();
    let exts: Vec<EF> = (0..h).map(|_| rng.ext()).collect();
    let want_batch = model_batch(&input, &beta, h, w);
    let want_t = model_transpose_even_odd(&input[..8 * h], h);
    let want_f = model_flatten(&exts, h);
    for rep in 0..20 {
        let (grid, block) = grids(h)[rep % 4];
        assert_same(
            &format!("batch rep {rep}"),
            &run_batch(&input, &beta, h, w, grid, block),
            &want_batch,
        );
        assert_same(
            &format!("transpose rep {rep}"),
            &run_transpose(&input[..8 * h], h, grid, block),
            &want_t,
        );
        assert_same(&format!("flatten rep {rep}"), &run_flatten(&exts, h, grid, block), &want_f);
    }
}

// ---- O6: the FRI codeword fold (Metal only) -----------------------------------------------------

/// p3's `fold_even_odd(poly, beta)` (p3-fri `fold_even_odd.rs`), written out with the same steps:
/// rows (poly[2j], poly[2j + 1]); powers = (beta / 2) g_inv^i for i < h, bit-reversed;
/// out[j] = (1/2 + p_j) poly[2j] + (1/2 - p_j) poly[2j + 1]. The fold is applied to the codeword
/// whose even entries are `even[j]` = poly[2j] and odd entries `odd[j]` = poly[2j + 1].
fn model_fold_even_odd(even: &[EF], odd: &[EF], beta: EF) -> Vec<EF> {
    let h = even.len();
    let log_h = h.trailing_zeros() as usize;
    let g_inv = F::two_adic_generator(log_h + 1).inverse();
    let one_half = F::two().inverse();
    let half_beta = beta * one_half;
    let mut powers = Vec::with_capacity(h);
    let mut cur = half_beta;
    for _ in 0..h {
        powers.push(cur);
        cur *= g_inv;
    }
    // reverse_slice_index_bits
    let rev =
        |i: usize| if log_h == 0 { 0 } else { i.reverse_bits() >> (usize::BITS as usize - log_h) };
    (0..h)
        .map(|j| {
            let p = powers[rev(j)];
            (p + one_half) * even[j] + (EF::from_base(one_half) - p) * odd[j]
        })
        .collect()
}

/// Runs `fold_even_odd_koala_bear_base_ext_kernel` on the `[8, h]` leaves and returns the `[4, h]`
/// output (without the sentinels).
fn run_fold(leaves: &[F], h: usize, beta: EF, grid: usize, block: usize) -> Vec<F> {
    let din = Dev::upload(leaves);
    let init = vec![sentinel_felt(); 4 * h + 3];
    let dout = Dev::upload(&init);
    let log_h = h.trailing_zeros();
    let one_half = F::two().inverse();
    let half_beta = beta * one_half;
    let g_inv = F::two_adic_generator(log_h as usize + 1).inverse();
    let (i, o) = (din.ptr, dout.ptr);
    launch(
        basefold::fold_even_odd_koala_bear_base_ext_kernel,
        grid,
        block,
        &[arg(&i), arg(&o), arg(&half_beta), arg(&one_half), arg(&g_inv), arg(&log_h), arg(&h)],
    );
    let got: Vec<F> = dout.download(4 * h + 3);
    assert_same("fold sentinels", &got[4 * h..], &init[4 * h..]);
    got[..4 * h].to_vec()
}

/// Leaves `[8, h]` (rows 0-3 the even entries' coefficients, 4-7 the odd ones'), and the model's
/// `[4, h]` fold of them, flattened like the kernel's output.
fn fold_case(h: usize, seed: u64) -> (Vec<F>, EF, Vec<F>) {
    let mut rng = Rng(seed);
    let even: Vec<EF> = (0..h).map(|_| rng.ext()).collect();
    let odd: Vec<EF> = (0..h).map(|_| rng.ext()).collect();
    let beta = rng.ext();
    let mut leaves = model_flatten(&even, h);
    leaves.extend(model_flatten(&odd, h));
    let want = model_flatten(&model_fold_even_odd(&even, &odd, beta), h);
    (leaves, beta, want)
}

fn check_fold(h: usize, seed: u64) {
    let (leaves, beta, want) = fold_case(h, seed);
    for (grid, block) in grids(h) {
        assert_same(
            &format!("fold_even_odd_koala_bear_base_ext_kernel h {h} grid {grid}x{block}"),
            &run_fold(&leaves, h, beta, grid, block),
            &want,
        );
    }
}

/// O6 G-BX: the codeword fold equals p3's `fold_even_odd` at every power-of-two height the commit
/// phase uses (1 .. 2^21: the last rounds down to one pair, and the first round at
/// LOG_STACKING_HEIGHT 21 with blowup 2), on every grid of `grids`.
#[test]
fn fold_even_odd_matches_p3() {
    for log_h in 0..=16 {
        check_fold(1 << log_h, 6000 + log_h as u64);
    }
    // The first commit-phase round of a core shard (codeword 2^22): the caller's grid only.
    let h = 1 << 21;
    let (leaves, beta, want) = fold_case(h, 6100);
    assert_same("fold h 2^21", &run_fold(&leaves, h, beta, h.div_ceil(256), 256), &want);
}

/// O6 G-DET: 20 repeats of the fold on one shape, rotating the grids, each equal to the model.
#[test]
fn fold_even_odd_repeats_are_identical() {
    let h = 1 << 14;
    let (leaves, beta, want) = fold_case(h, 6300);
    for rep in 0..20 {
        let (grid, block) = grids(h)[rep % 4];
        assert_same(&format!("fold rep {rep}"), &run_fold(&leaves, h, beta, grid, block), &want);
    }
}

/// G-MEM record of the default suite: the peak GPU-resident bytes of this process and its
/// `phys_footprint`. With `--test-threads=1 --nocapture` it runs last (tests run in name order).
#[test]
fn zz_memory_report() {
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    let (now, peak) = footprint();
    println!(
        "I5 G-MEM: peak allocator GPU-resident {} B, peak device allocated {} B, phys_footprint {} B \
         (lifetime max {} B)",
        stats.peak_resident_bytes, stats.peak_device_allocated_bytes, now, peak
    );
}

/// This process's `phys_footprint` and its lifetime maximum, from `proc_pid_rusage` with
/// `RUSAGE_INFO_V4` (`<sys/resource.h>`: `ri_phys_footprint` is the 8th and
/// `ri_lifetime_max_phys_footprint` the 29th 64-bit field after the 16-byte uuid).
fn footprint() -> (u64, u64) {
    #[repr(C)]
    struct RusageInfoV4 {
        uuid: [u8; 16],
        fields: [u64; 40],
    }
    const RUSAGE_INFO_V4: i32 = 4;
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut c_void) -> i32;
    }
    let mut info = RusageInfoV4 { uuid: [0; 16], fields: [0; 40] };
    // SAFETY: `info` is larger than a `rusage_info_v4` and valid for writes.
    let rc = unsafe {
        proc_pid_rusage(
            std::process::id() as i32,
            RUSAGE_INFO_V4,
            (&mut info as *mut RusageInfoV4).cast(),
        )
    };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (info.fields[7], info.fields[28])
}
