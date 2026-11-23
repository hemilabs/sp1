//! X3: the Metal NTT behind `batch_coset_dft` (`src/metal/{dft,ntt_tables}.rs`,
//! `metal/kernels/ntt.metal`), against Plonky3.
//!
//! - The twiddle tables equal p3's powers of `two_adic_generator`.
//! - `batch_coset_dft` equals p3's `Radix2DitParallel::coset_dft_batch` bit for bit, in both
//!   output orders (natural, and bit-reversed as `is_bit_rev`), for every domain size 2^1..2^24
//!   (blowups 0..3 where the extension fits the two-adicity 24), column counts 1..512, and the
//!   shifts the encoder uses (none, the generator's powers, a random one).
//! - Determinism (G-DET): 20 runs give identical bytes.
//! - Edge cases: an empty domain writes nothing; a too-large domain, a null pointer and
//!   overlapping input and output are refused; the input is never modified.
//!
//! Every transform goes through the C entry point, as `sp1-gpu-basefold`'s encoder calls it.
//! Run under `gpu-run --light` (at most ~200 MiB of GPU memory). The throughput benchmark
//! (`bench_coset_dft`, ignored) needs `gpu-run` without `--light`.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;

use slop_algebra::{AbstractField, PrimeField32, TwoAdicField};
use slop_dft::p3::{Radix2DitParallel, TwoAdicSubgroupDft};
use slop_matrix::{bitrev::BitReversableMatrix, dense::RowMajorMatrix, Matrix};
use sp1_gpu_sys::{
    dft::{batch_coset_dft, dft_init_twiddles, sppark_init},
    metal::{alloc, dft::kernel_names, ntt_tables, pso, status},
    runtime::{
        cuda_free, cuda_malloc, cuda_mem_copy_device_to_host, cuda_mem_copy_host_to_device,
        cuda_stream_create, cuda_stream_destroy, cuda_stream_synchronize, CudaRustError,
        CudaStreamHandle,
    },
};
use sp1_primitives::SP1Field;

type F = SP1Field;

/// The default stream (a null handle, as `DEFAULT_STREAM` holds).
const DEFAULT_STREAM: CudaStreamHandle = CudaStreamHandle(std::ptr::null_mut());

#[track_caller]
fn ok(e: CudaRustError) {
    // SAFETY: every error the Metal runtime returns comes from `status`.
    assert!(e == status::SUCCESS, "Metal error: {:?}", unsafe { status::message(e) });
}

fn message(e: CudaRustError) -> String {
    // SAFETY: as above.
    unsafe { status::message(e) }.unwrap_or("<sentinel>").to_owned()
}

/// A deterministic pseudo-random field element stream (splitmix64).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn felt(&mut self) -> F {
        F::from_canonical_u32((self.next_u64() % u64::from(ntt_tables::P)) as u32)
    }

    fn felts(&mut self, n: usize) -> Vec<F> {
        (0..n).map(|_| self.felt()).collect()
    }
}

/// Device memory from the allocator, freed on drop.
struct DeviceBuf {
    ptr: *mut c_void,
    len: usize,
}

impl DeviceBuf {
    fn new(len: usize) -> Self {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_malloc(&mut ptr, len * 4) });
        Self { ptr, len }
    }

    fn from_host(data: &[F]) -> Self {
        let b = Self::new(data.len());
        // SAFETY: `b` holds `data.len()` elements.
        ok(unsafe {
            cuda_mem_copy_host_to_device(b.ptr, data.as_ptr() as *const c_void, b.len * 4)
        });
        b
    }

    fn to_host(&self) -> Vec<F> {
        let mut out = vec![F::zero(); self.len];
        // SAFETY: `out` holds `len` elements.
        ok(unsafe {
            cuda_mem_copy_device_to_host(out.as_mut_ptr() as *mut c_void, self.ptr, self.len * 4)
        });
        out
    }

    fn felts(&self) -> *mut F {
        self.ptr as *mut F
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: from `cuda_malloc`.
        ok(unsafe { cuda_free(self.ptr) });
    }
}

/// A stream of its own, destroyed on drop.
struct TestStream(CudaStreamHandle);

impl TestStream {
    fn new() -> Self {
        let mut h = CudaStreamHandle(std::ptr::null_mut());
        // SAFETY: a writable slot.
        ok(unsafe { cuda_stream_create(&mut h) });
        Self(h)
    }

    fn sync(&self) {
        // SAFETY: a live stream.
        ok(unsafe { cuda_stream_synchronize(self.0) });
    }
}

impl Drop for TestStream {
    fn drop(&mut self) {
        // SAFETY: created by `new`.
        ok(unsafe { cuda_stream_destroy(self.0) });
    }
}

/// One transform's shape.
#[derive(Clone, Copy, Debug)]
struct Shape {
    lg_n: u32,
    lg_blowup: u32,
    cols: usize,
    /// The coset shift of the evaluations (the caller's shift; the entry point gets
    /// `shift / generator`, as the encoder passes it).
    shift: F,
    bit_rev: bool,
}

/// The input columns (column-major, as the device tensor of the encoder).
fn input_for(shape: Shape, seed: u64) -> Vec<F> {
    Rng(seed ^ (u64::from(shape.lg_n) << 32) ^ shape.cols as u64).felts(shape.cols << shape.lg_n)
}

/// `batch_coset_dft` of `input` on `stream`; the output, column-major.
fn gpu_dft(shape: Shape, input: &[F], stream: CudaStreamHandle) -> Vec<F> {
    let n = 1usize << shape.lg_n;
    let ext = n << shape.lg_blowup;
    let d_in = DeviceBuf::from_host(input);
    let d_out = DeviceBuf::new(shape.cols * ext);
    // SAFETY: the buffers hold the shape's elements.
    ok(unsafe {
        batch_coset_dft(
            d_out.felts(),
            d_in.felts(),
            shape.lg_n,
            shape.lg_blowup,
            shape.shift / F::generator(),
            shape.cols as u32,
            shape.bit_rev,
            stream,
        )
    });
    // SAFETY: a live stream (or the default stream).
    ok(unsafe { cuda_stream_synchronize(stream) });
    assert!(d_in.to_host() == input, "{shape:?}: the DFT modified its input");
    d_out.to_host()
}

/// p3's coset DFT of the columns of `input` (column-major), column-major.
fn p3_dft(shape: Shape, input: &[F]) -> Vec<F> {
    let n = 1usize << shape.lg_n;
    let ext = n << shape.lg_blowup;
    let cols = shape.cols;
    let mut values = vec![F::zero(); ext * cols];
    for c in 0..cols {
        for i in 0..n {
            values[i * cols + c] = input[c * n + i];
        }
    }
    let evals = Radix2DitParallel.coset_dft_batch(RowMajorMatrix::new(values, cols), shape.shift);
    let rows = if shape.bit_rev {
        evals.bit_reverse_rows().to_row_major_matrix()
    } else {
        evals.to_row_major_matrix()
    };
    let mut out = vec![F::zero(); ext * cols];
    for i in 0..ext {
        for c in 0..cols {
            out[c * ext + i] = rows.values[i * cols + c];
        }
    }
    out
}

#[track_caller]
fn check(shape: Shape, seed: u64, stream: CudaStreamHandle) {
    let input = input_for(shape, seed);
    let actual = gpu_dft(shape, &input, stream);
    let expected = p3_dft(shape, &input);
    if let Some(i) = actual.iter().zip(&expected).position(|(a, e)| a != e) {
        let ext = 1usize << (shape.lg_n + shape.lg_blowup);
        panic!(
            "{shape:?}: first difference at column {} row {}: {:?} != p3 {:?}",
            i / ext,
            i % ext,
            actual[i],
            expected[i]
        );
    }
}

#[test]
fn tables_equal_p3_powers() {
    assert_eq!(F::two_adic_generator(24).as_canonical_u32(), ntt_tables::ROOT_2_24);
    assert_eq!(F::generator().as_canonical_u32(), ntt_tables::GROUP_GEN);
    // SAFETY: the default stream.
    ok(unsafe { sppark_init(DEFAULT_STREAM) });
    let tables = ntt_tables::tables().unwrap();
    let (top, levels) = tables.host_views();
    let as_felt = |raw: u32| F::from_canonical_u32(ntt_tables::from_monty(raw));
    // Every top entry: w^k for k < 2^23 (running product).
    let w = F::two_adic_generator(24);
    let mut a = F::one();
    for (k, &t) in top.iter().enumerate() {
        assert_eq!(as_felt(t), a, "top[{k}]");
        a *= w;
    }
    // Level m holds the powers of p3's 2^(m+1)-th root.
    for m in 0..=ntt_tables::CONTIGUOUS_LEVELS {
        let w = F::two_adic_generator(m as usize + 1);
        let base = (1usize << m) - 1;
        let mut a = F::one();
        for j in 0..(1usize << m) {
            assert_eq!(as_felt(levels[base + j]), a, "level {m} j {j}");
            a *= w;
        }
    }
    // Montgomery form as KoalaBear stores it.
    // SAFETY: KoalaBear is a repr(transparent) Montgomery u32.
    let raw = |x: F| unsafe { std::mem::transmute::<F, u32>(x) };
    assert_eq!(raw(w), top[1]);
}

#[test]
fn every_ntt_pipeline_builds() {
    let cache = pso::global().unwrap();
    let names: Vec<_> = kernel_names().collect();
    assert_eq!(names.len(), 14);
    for name in names {
        let p = cache.get(name).unwrap();
        let limit = if name == "kb_ntt_dif_tile" { 512 } else { 256 };
        assert!(
            p.max_total_threads_per_threadgroup >= limit,
            "{name}: {}",
            p.max_total_threads_per_threadgroup
        );
        if name == "kb_ntt_dif_tile" {
            // 16 KiB; Metal's shader validation reports more (32,768 measured on M5, still
            // within the launch check's 32 KiB with no dynamic memory).
            let tg = p.static_threadgroup_memory_length;
            if std::env::var_os("MTL_SHADER_VALIDATION").is_some() {
                assert!((16384..=32768).contains(&tg), "{name}: {tg}");
            } else {
                assert_eq!(tg, 16384, "{name}");
            }
        }
    }
    // SAFETY: the default stream.
    ok(unsafe { dft_init_twiddles(24, DEFAULT_STREAM) });
}

#[test]
fn coset_dft_equals_p3_for_every_size() {
    let s = TestStream::new();
    let g5 = F::generator().exp_u64(5);
    let random = Rng(7).felt();
    for lg_n in 1..=24u32 {
        for lg_blowup in 0..=3u32 {
            if lg_n + lg_blowup > 24 {
                continue;
            }
            let lg_ext = lg_n + lg_blowup;
            // Keep the host reference quick: a few columns on large domains.
            let cols = match lg_ext {
                0..=14 => 3,
                15..=20 => 2,
                _ => 1,
            };
            let shift = [F::one(), g5, random][(lg_n + lg_blowup) as usize % 3];
            let bit_rev = (lg_n + 2 * lg_blowup) % 2 == 0;
            check(Shape { lg_n, lg_blowup, cols, shift, bit_rev }, 1, s.0);
        }
    }
    s.sync();
}

#[test]
fn coset_dft_equals_p3_in_both_orders_and_shifts() {
    let s = TestStream::new();
    let shifts = [F::one(), F::generator(), F::generator().exp_u64(5), Rng(11).felt()];
    for (lg_n, lg_blowup) in [(1, 0), (1, 2), (8, 1), (11, 1), (12, 0), (13, 3), (15, 2), (17, 1)] {
        for shift in shifts {
            for bit_rev in [false, true] {
                check(Shape { lg_n, lg_blowup, cols: 3, shift, bit_rev }, 2, s.0);
            }
        }
    }
}

#[test]
fn coset_dft_equals_p3_for_column_counts() {
    let s = TestStream::new();
    for cols in [1, 2, 3, 5, 16, 31, 32, 33, 64, 127, 255, 256, 511, 512] {
        check(Shape { lg_n: 8, lg_blowup: 1, cols, shift: F::one(), bit_rev: true }, 3, s.0);
        check(Shape { lg_n: 10, lg_blowup: 2, cols, shift: F::one(), bit_rev: false }, 4, s.0);
    }
    // The encoder's large shapes, at a few columns (fused first pass, 3 global passes).
    check(Shape { lg_n: 21, lg_blowup: 1, cols: 4, shift: F::one(), bit_rev: true }, 5, s.0);
    check(Shape { lg_n: 16, lg_blowup: 1, cols: 32, shift: F::one(), bit_rev: true }, 6, s.0);
}

#[test]
fn coset_dft_on_the_default_stream() {
    check(
        Shape { lg_n: 14, lg_blowup: 1, cols: 2, shift: F::one(), bit_rev: true },
        8,
        DEFAULT_STREAM,
    );
}

#[test]
fn coset_dft_is_deterministic() {
    let s = TestStream::new();
    for shape in [
        Shape { lg_n: 20, lg_blowup: 1, cols: 8, shift: F::one(), bit_rev: true },
        Shape { lg_n: 9, lg_blowup: 2, cols: 64, shift: F::generator(), bit_rev: false },
    ] {
        let input = input_for(shape, 9);
        let first = gpu_dft(shape, &input, s.0);
        assert!(first == p3_dft(shape, &input), "{shape:?}");
        for run in 1..20 {
            assert!(gpu_dft(shape, &input, s.0) == first, "{shape:?}: run {run} differs");
        }
    }
}

#[test]
fn edge_cases() {
    let s = TestStream::new();
    let shift = F::one();
    // An empty domain or no column: success, nothing written.
    let out = DeviceBuf::from_host(&[F::from_canonical_u32(77); 8]);
    let inp = DeviceBuf::from_host(&[F::one(); 8]);
    // SAFETY: nothing is accessed for these shapes.
    unsafe {
        ok(batch_coset_dft(out.felts(), inp.felts(), 0, 3, shift, 1, false, s.0));
        ok(batch_coset_dft(out.felts(), inp.felts(), 3, 0, shift, 0, false, s.0));
    }
    s.sync();
    assert!(out.to_host().iter().all(|&x| x == F::from_canonical_u32(77)));
    // Beyond the two-adicity: refused with a message.
    // SAFETY: refused before any access.
    let e = unsafe { batch_coset_dft(out.felts(), inp.felts(), 24, 1, shift, 1, true, s.0) };
    assert!(message(e).contains("two-adicity"), "{}", message(e));
    // SAFETY: refused before any access.
    let e = unsafe { batch_coset_dft(out.felts(), inp.felts(), 25, 0, shift, 1, true, s.0) };
    assert!(message(e).contains("two-adicity"), "{}", message(e));
    // Null pointers.
    // SAFETY: refused before any access.
    let e =
        unsafe { batch_coset_dft(std::ptr::null_mut(), inp.felts(), 2, 1, shift, 1, true, s.0) };
    assert!(message(e).contains("null"), "{}", message(e));
    // Output overlapping the input (in place is a different entry point on CUDA).
    // SAFETY: refused before any access.
    let e = unsafe { batch_coset_dft(out.felts(), out.felts(), 2, 1, shift, 1, true, s.0) };
    assert!(message(e).contains("overlaps"), "{}", message(e));
    // The largest domain: 2^23 coefficients to 2^24 evaluations.
    check(Shape { lg_n: 23, lg_blowup: 1, cols: 1, shift: F::one(), bit_rev: true }, 10, s.0);
    check(
        Shape { lg_n: 24, lg_blowup: 0, cols: 1, shift: F::generator(), bit_rev: false },
        10,
        s.0,
    );
}

/// G-MEM: the GPU-resident bytes the NTT adds (run alone, so no other test allocates):
/// `cargo test --release -p sp1-gpu-sys --test metal_ntt measure_memory -- --ignored --exact
/// --nocapture`.
#[test]
#[ignore]
fn measure_memory() {
    let before = alloc::stats();
    // SAFETY: the default stream.
    ok(unsafe { sppark_init(DEFAULT_STREAM) });
    let tables = alloc::stats();
    let (cols, lg_n, lg_blowup) = (16usize, 21u32, 1u32);
    let n = 1usize << lg_n;
    let input = Rng(5).felts(cols * n);
    let d_in = DeviceBuf::from_host(&input);
    let d_out = DeviceBuf::new(cols * (n << lg_blowup));
    let buffers = alloc::stats();
    let s = TestStream::new();
    // SAFETY: the buffers hold the shape's elements.
    ok(unsafe {
        batch_coset_dft(
            d_out.felts(),
            d_in.felts(),
            lg_n,
            lg_blowup,
            F::one(),
            cols as u32,
            true,
            s.0,
        )
    });
    s.sync();
    let after = alloc::stats();
    println!(
        "SP1MEM ntt tables: {} B resident ({} B live device) added by the twiddle tables",
        tables.resident_bytes - before.resident_bytes,
        tables.live_device_bytes - before.live_device_bytes
    );
    println!(
        "SP1MEM ntt transform cols={cols} lg_n={lg_n} lg_blowup={lg_blowup}: buffers {} B; peak \
         resident {} B, i.e. {} B above the caller's buffers; device currentAllocatedSize peak {} B",
        buffers.resident_bytes - tables.resident_bytes,
        after.peak_resident_bytes,
        after.peak_resident_bytes - buffers.resident_bytes,
        after.peak_device_allocated_bytes
    );
}

/// Coset DFT throughput at the encoder's shapes (`gpu-run`, not `--light`):
/// `cargo test --release -p sp1-gpu-sys --test metal_ntt bench_coset_dft -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_coset_dft() {
    let s = TestStream::new();
    for (cols, lg_n, lg_blowup) in
        [(64usize, 21u32, 1u32), (16, 22, 1), (256, 16, 1), (512, 12, 1), (32, 20, 2), (1, 23, 1)]
    {
        let n = 1usize << lg_n;
        let ext = n << lg_blowup;
        let input = Rng(42).felts(cols * n);
        let d_in = DeviceBuf::from_host(&input);
        let d_out = DeviceBuf::new(cols * ext);
        for bit_rev in [true, false] {
            let mut times = Vec::new();
            for _ in 0..20 {
                s.sync();
                let start = std::time::Instant::now();
                // SAFETY: the buffers hold the shape's elements.
                ok(unsafe {
                    batch_coset_dft(
                        d_out.felts(),
                        d_in.felts(),
                        lg_n,
                        lg_blowup,
                        F::one() / F::generator(),
                        cols as u32,
                        bit_rev,
                        s.0,
                    )
                });
                s.sync();
                times.push(start.elapsed().as_secs_f64());
            }
            // The GPU's clocks ramp up over the first runs: best and median of the last ten.
            let mut last: Vec<f64> = times[10..].to_vec();
            last.sort_by(f64::total_cmp);
            let (best, median) = (last[0], last[5]);
            let out_bytes = (cols * ext * 4) as f64;
            let moved = out_bytes + (cols * n * 4) as f64;
            println!(
                "SP1BENCH ntt cols={cols} lg_n={lg_n} lg_blowup={lg_blowup} bit_rev={bit_rev}: \
                 best {:.3} ms, median {:.3} ms; {:.1} GB/s of output, {:.1} GB/s in+out (best)",
                best * 1e3,
                median * 1e3,
                out_bytes / best / 1e9,
                moved / best / 1e9
            );
        }
    }
}
