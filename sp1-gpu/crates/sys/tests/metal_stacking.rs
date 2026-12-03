//! I1: bit-exactness of the jagged trace stacking kernels (`metal/kernels/jagged_stacking.metal`,
//! ported from `lib/tracegen/jagged_tracegen/tracegen.cu`) against CPU models of the CUDA kernels.
//!
//! Every kernel runs through the production path: its getter (`sys/src/kernels.rs`),
//! `cuda_launch_kernel`, memory from `cuda_malloc` and copies through the C ABI. The launch shapes
//! are the Rust callers' (`jagged_tracegen/src/lib.rs`: block 256 with `div_ceil` grids for the
//! index kernels, block 16 x grid 1024 plus 16 KiB of dynamic threadgroup memory for
//! `count_and_add_kernel`, block 128 x grid 32 for `sum_to_trace_kernel`) plus small grids and
//! other block sizes that exercise the grid-stride loops. The first difference is reported.
//!
//! Field elements cross the C ABI in their in-memory (Montgomery) form, as `sp1-gpu-cudart` copies
//! `SP1Field` slices (K1's `layouts_match_the_kernels` checks the layout).
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::process::Command;

use slop_algebra::{AbstractField, PrimeField32};
use sp1_gpu_sys::kernels;
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_launch_kernel, cuda_malloc, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device, cuda_stream_synchronize, CudaRustError, Dim3, KernelPtr,
    DEFAULT_STREAM,
};
use sp1_primitives::SP1Field;

type F = SP1Field;

const P: u32 = 0x7f00_0001;

// ---- runtime helpers (as metal_k1.rs) ----------------------------------------------------------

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
fn launch(kernel: K, grid: usize, block: usize, args: &[*mut c_void], shmem: usize) {
    let mut a = args.to_vec();
    // SAFETY: `args` points to locals of the caller that outlive the call (the packer copies the
    // values); every pointer argument is device memory from cuda_malloc.
    ok(unsafe {
        cuda_launch_kernel(
            kernel(),
            Dim3::new(grid as u32, 1, 1),
            Dim3::new(block as u32, 1, 1),
            a.as_mut_ptr(),
            shmem,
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

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn felt(&mut self) -> F {
        F::from_canonical_u32(self.below(P as u64) as u32)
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

/// A sentinel the kernels must not write over outside their range.
const SENTINEL: u32 = 0xdead_beef;

// ---- CPU models of the CUDA kernels (tracegen.cu) ----------------------------------------------

fn model_col_index(out: &mut [u32], starting_cols: u32, cols: usize, rows: usize) {
    let total = (cols * rows) >> 1;
    for (i, o) in out.iter_mut().enumerate().take(total) {
        *o = ((i / (rows >> 1)) as u64 + starting_cols as u64) as u32;
    }
}

fn model_start_indices(out: &mut [u32], offset: usize, cols: usize, rows: usize) {
    for (i, o) in out.iter_mut().enumerate().take(cols) {
        *o = (offset.wrapping_add(i.wrapping_mul(rows)) >> 1) as u32;
    }
}

fn model_fill(out: &mut [u32], val: u32, max_log_row_count: u32, len: usize) {
    for (i, o) in out.iter_mut().enumerate().take(len) {
        *o = (val as u64 + (i as u64 / (1u64 << (max_log_row_count - 1)))) as u32;
    }
}

const NUM_BINS: usize = 320;

fn model_count_and_add(dst: &mut [u32], src: &[F], len: usize) {
    for idx in 0..len {
        if src[5 * len + idx].as_canonical_u32() == 1 {
            for c in 0..4 {
                dst[src[c * len + idx].as_canonical_u32() as usize] += 1;
            }
            dst[src[4 * len + idx].as_canonical_u32() as usize + 256] += 1;
        }
    }
}

fn model_sum_to_trace(dst: &mut [F], src: &[u32]) {
    for (i, &s) in src.iter().enumerate().take(NUM_BINS) {
        let at =
            if i < 256 { 3 * (1 << 16) + i } else { 4 * (1 << 16) + (i - 256) * (1 << 8) + 63 };
        dst[at] += F::from_canonical_u32(s);
    }
}

// ---- runners -----------------------------------------------------------------------------------

fn run_col_index(cols: usize, rows: usize, starting_cols: u32, grid: usize, block: usize) {
    let total = (cols * rows) >> 1;
    let mut want = vec![SENTINEL; total + 3];
    let out = Dev::upload(&want);
    let (ptr, sc, c, r) = (out.ptr, starting_cols, cols, rows);
    launch(kernels::generate_col_index, grid, block, &[arg(&ptr), arg(&sc), arg(&c), arg(&r)], 0);
    model_col_index(&mut want, starting_cols, cols, rows);
    let got: Vec<u32> = out.download(want.len());
    assert_same(
        &format!(
            "generate_col_index cols {cols} rows {rows} start {starting_cols} grid {grid}x{block}"
        ),
        &got,
        &want,
    );
}

fn run_start_indices(offset: usize, cols: usize, rows: usize, grid: usize, block: usize) {
    let mut want = vec![SENTINEL; cols + 3];
    let out = Dev::upload(&want);
    let (ptr, o, c, r) = (out.ptr, offset, cols, rows);
    launch(
        kernels::generate_start_indices,
        grid,
        block,
        &[arg(&ptr), arg(&o), arg(&c), arg(&r)],
        0,
    );
    model_start_indices(&mut want, offset, cols, rows);
    let got: Vec<u32> = out.download(want.len());
    assert_same(
        &format!(
            "generate_start_indices offset {offset} cols {cols} rows {rows} grid {grid}x{block}"
        ),
        &got,
        &want,
    );
}

fn run_fill(val: u32, max_log_row_count: u32, len: usize, grid: usize, block: usize) {
    let mut want = vec![SENTINEL; len + 3];
    let out = Dev::upload(&want);
    let (ptr, v, m, l) = (out.ptr, val, max_log_row_count, len);
    launch(kernels::fill_buffer, grid, block, &[arg(&ptr), arg(&v), arg(&m), arg(&l)], 0);
    model_fill(&mut want, val, max_log_row_count, len);
    let got: Vec<u32> = out.download(want.len());
    assert_same(
        &format!("fill_buffer val {val} m {max_log_row_count} len {len} grid {grid}x{block}"),
        &got,
        &want,
    );
}

/// A Global-chip-like trace: `len` rows, 6+ columns; column 5 is the "is real" flag (0, 1 and, as
/// a control, 2, which CUDA also does not count), columns 0-3 bytes, column 4 below 64. Columns
/// past 5 are noise.
fn global_like_trace(rng: &mut Rng, len: usize, extra_cols: usize) -> Vec<F> {
    let cols = 6 + extra_cols;
    let mut t = vec![F::zero(); cols * len];
    for idx in 0..len {
        for c in 0..4 {
            t[c * len + idx] = F::from_canonical_u32(rng.below(256) as u32);
        }
        t[4 * len + idx] = F::from_canonical_u32(rng.below(64) as u32);
        let r = rng.below(10);
        t[5 * len + idx] = F::from_canonical_u32(if r < 6 {
            1
        } else if r < 9 {
            0
        } else {
            2
        });
        for c in 6..cols {
            t[c * len + idx] = rng.felt();
        }
    }
    t
}

fn run_count_and_add(
    rng: &mut Rng,
    len: usize,
    grid: usize,
    block: usize,
    shmem: usize,
) -> Vec<u32> {
    let src = global_like_trace(rng, len, 1);
    // `dst` accumulates (the Rust caller zeroes it first; nonzero start values check the add).
    let mut want: Vec<u32> = (0..NUM_BINS).map(|_| rng.below(1000) as u32).collect();
    want.push(SENTINEL);
    let dst = Dev::upload(&want);
    let dsrc = Dev::upload(&src);
    let (d, s, l) = (dst.ptr, dsrc.ptr, len);
    launch(kernels::count_and_add_kernel, grid, block, &[arg(&d), arg(&s), arg(&l)], shmem);
    model_count_and_add(&mut want, &src, len);
    let got: Vec<u32> = dst.download(want.len());
    assert_same(&format!("count_and_add len {len} grid {grid}x{block}"), &got, &want);
    got
}

// ---- tests -------------------------------------------------------------------------------------

#[test]
fn col_index_matches_cuda() {
    let shapes: &[(usize, usize)] = &[
        (0, 4),
        (3, 0),
        (1, 2),
        (1, 3),
        (2, 2),
        (1, 4),
        (3, 6),
        (5, 7),
        (7, 32),
        (31, 64),
        (33, 1024),
        (1, 1 << 16),
        (5, (1 << 17) + 2),
        (64, 1 << 14),
    ];
    for &(cols, rows) in shapes {
        for starting_cols in [0u32, 1, 12_345, u32::MAX - 3] {
            let total = (cols * rows) >> 1;
            run_col_index(cols, rows, starting_cols, total.div_ceil(256).max(1), 256);
            run_col_index(cols, rows, starting_cols, 1, 256);
            run_col_index(cols, rows, starting_cols, 3, 32);
        }
    }
}

#[test]
fn start_indices_match_cuda() {
    for &cols in &[0usize, 1, 2, 31, 32, 33, 255, 256, 257, 1000] {
        for &rows in &[1usize, 2, 7, 64, 1 << 16, (1 << 22) - 2] {
            for &offset in &[0usize, 1, 7, (1 << 27) + 3, (1 << 33) + 5] {
                run_start_indices(offset, cols, rows, cols.div_ceil(256).max(1), 256);
                run_start_indices(offset, cols, rows, 1, 32);
            }
        }
    }
}

#[test]
fn fill_buffer_matches_cuda() {
    for &len in &[0usize, 1, 2, 31, 33, 255, 256, 257, 4097, 70_000] {
        for &m in &[1u32, 2, 3, 8, 22, 31] {
            for &val in &[0u32, 1, 1 << 20, u32::MAX - 1] {
                run_fill(val, m, len, len.div_ceil(256).max(1), 256);
                run_fill(val, m, len, 2, 64);
            }
        }
    }
}

#[test]
fn count_and_add_matches_cuda() {
    let mut rng = Rng(11);
    // The Rust caller's launch: 1024 x 16 threads, 16 KiB of dynamic threadgroup memory.
    let caller_shmem = 256 * 4 * 16;
    for &len in &[0usize, 1, 2, 15, 16, 17, 255, 1023, 1024, 1025, 16_384, 16_385, 100_003] {
        run_count_and_add(&mut rng, len, 1024, 16, caller_shmem);
        run_count_and_add(&mut rng, len, 1, 16, caller_shmem);
        run_count_and_add(&mut rng, len, 7, 32, 0);
        run_count_and_add(&mut rng, len, 64, 256, 0);
        run_count_and_add(&mut rng, len, 3, 1, 0);
    }
    // A Global chip of 2^20 rows (above the fixtures' 16,672).
    run_count_and_add(&mut rng, 1 << 20, 1024, 16, caller_shmem);
}

#[test]
fn count_and_add_is_identical_across_runs() {
    // Order-independent atomics (PLAN 4.13): 50 runs of 1024 threadgroups racing on `dst` give the
    // same counts (each run also equals the CPU model).
    let mut first = None;
    for i in 0..50 {
        let mut rng = Rng(12);
        let got = run_count_and_add(&mut rng, 200_000, 1024, 16, 256 * 4 * 16);
        match &first {
            None => first = Some(got),
            Some(f) => assert_same(&format!("count_and_add run {i}"), &got, f),
        }
    }
}

#[test]
fn sum_to_trace_matches_cuda() {
    let mut rng = Rng(13);
    let n = 4 * (1 << 16) + 64 * (1 << 8);
    for (grid, block) in [(32usize, 128usize), (1, 128), (1, 1), (3, 32), (2, 256)] {
        let mut want: Vec<F> = (0..n)
            .map(|i| {
                if i < 7 {
                    [F::zero(), F::one(), -F::one(), F::two(), -F::two(), F::zero(), F::one()][i]
                } else {
                    rng.felt()
                }
            })
            .collect();
        // Counts from a histogram: below P (a count of trace rows); edge values included.
        let src: Vec<u32> = (0..NUM_BINS)
            .map(|i| match i {
                0 => 0,
                1 => 1,
                2 => P - 1,
                3 => P - 2,
                _ => rng.below(P as u64) as u32,
            })
            .collect();
        let ddst = Dev::upload(&want);
        let dsrc = Dev::upload(&src);
        let (d, s) = (ddst.ptr, dsrc.ptr);
        launch(kernels::sum_to_trace_kernel, grid, block, &[arg(&d), arg(&s)], 0);
        model_sum_to_trace(&mut want, &src);
        let got: Vec<F> = ddst.download(n);
        assert_same(&format!("sum_to_trace grid {grid}x{block}"), &got, &want);
    }
}

/// The whole flow of `jagged_tracegen::update_global_dependencies`' device path: zeroed counts,
/// count_and_add over a Global trace, then sum_to_trace into a byte table, with the callers'
/// shapes; equal to the CPU models composed.
#[test]
fn count_then_sum_pipeline() {
    let mut rng = Rng(14);
    let len = 16_672; // the zkop fixture's Global height
    let src = global_like_trace(&mut rng, len, 4);
    let zeros = vec![0u32; NUM_BINS];
    let n = 4 * (1 << 16) + 64 * (1 << 8);
    let mut table: Vec<F> = (0..n).map(|_| rng.felt()).collect();
    let (dcounts, dsrc, dtable) = (Dev::upload(&zeros), Dev::upload(&src), Dev::upload(&table));
    let (c, s, l, t) = (dcounts.ptr, dsrc.ptr, len, dtable.ptr);
    launch(kernels::count_and_add_kernel, 1024, 16, &[arg(&c), arg(&s), arg(&l)], 256 * 4 * 16);
    launch(kernels::sum_to_trace_kernel, 32, 128, &[arg(&t), arg(&c)], 0);
    let mut counts = zeros.clone();
    model_count_and_add(&mut counts, &src, len);
    model_sum_to_trace(&mut table, &counts);
    assert_same("pipeline counts", &dcounts.download::<u32>(NUM_BINS), &counts);
    assert_same("pipeline table", &dtable.download::<F>(n), &table);
}

// ---- preconditions CUDA leaves undefined: a fault, nothing written (child processes) -----------

fn is_child() -> bool {
    std::env::var("I1_CHILD").is_ok_and(|v| v == "1")
}

#[test]
fn undefined_shapes_fault_with_the_kernel_name() {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "child_undefined_shapes", "--ignored", "--nocapture", "--test-threads=1"]);
    cmd.env("I1_CHILD", "1");
    cmd.env_remove("SP1_METAL_DEBUG");
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("I1 CHILD DONE 3"), "{text}");
}

/// Syncs, expects a fault naming `kernel`, clears it and checks `out` still holds the sentinels.
#[track_caller]
fn expect_fault(kernel: &str, out: &Dev, n: usize) {
    // SAFETY: the default stream.
    let e = unsafe { cuda_stream_synchronize(DEFAULT_STREAM) };
    let msg = message_of(e).unwrap_or_default();
    assert!(e != status::SUCCESS, "{kernel}: the fault was not reported");
    assert!(msg.contains(kernel), "{msg}");
    sp1_gpu_sys::metal::stream::clear_device_error();
    let got: Vec<u32> = out.download(n);
    assert!(got.iter().all(|&v| v == SENTINEL), "{kernel} wrote output after the fault");
    println!("I1 CHILD fault: {msg}");
}

#[test]
#[ignore = "child process of undefined_shapes_fault_with_the_kernel_name"]
fn child_undefined_shapes() {
    assert!(is_child());
    let mut done = 0;
    // generate_col_index with one row: CUDA divides by zero.
    {
        let out = Dev::upload(&[SENTINEL; 8]);
        let (ptr, sc, c, r) = (out.ptr, 0u32, 6usize, 1usize);
        launch(kernels::generate_col_index, 1, 256, &[arg(&ptr), arg(&sc), arg(&c), arg(&r)], 0);
        expect_fault("generate_col_index", &out, 8);
        done += 1;
    }
    // fill_buffer with max_log_row_count 0: CUDA shifts by -1.
    {
        let out = Dev::upload(&[SENTINEL; 8]);
        let (ptr, v, m, l) = (out.ptr, 5u32, 0u32, 8usize);
        launch(kernels::fill_buffer, 1, 256, &[arg(&ptr), arg(&v), arg(&m), arg(&l)], 0);
        expect_fault("fill_buffer", &out, 8);
        done += 1;
    }
    // count_and_add with a column-4 value of 64 and a byte column value of 256: CUDA indexes its
    // shared histogram out of range. Here they are not counted (the other values are).
    {
        let len = 4;
        let mut src = vec![F::zero(); 6 * len];
        for idx in 0..len {
            src[5 * len + idx] = F::one();
        }
        src[4 * len + 1] = F::from_canonical_u32(64);
        src[2 * len + 2] = F::from_canonical_u32(256);
        let dst = Dev::upload(&[0u32; NUM_BINS]);
        let dsrc = Dev::upload(&src);
        let (d, s, l) = (dst.ptr, dsrc.ptr, len);
        launch(kernels::count_and_add_kernel, 1024, 16, &[arg(&d), arg(&s), arg(&l)], 256 * 4 * 16);
        // SAFETY: the default stream.
        let e = unsafe { cuda_stream_synchronize(DEFAULT_STREAM) };
        let msg = message_of(e).unwrap_or_default();
        assert!(e != status::SUCCESS && msg.contains("count_and_add_kernel"), "{msg}");
        sp1_gpu_sys::metal::stream::clear_device_error();
        let got: Vec<u32> = dst.download(NUM_BINS);
        // Rows 0..4, columns 0-3 all 0 except row 2 column 2 (256, dropped): 15 counts in bin 0;
        // column 4 is 0 except row 1 (64, dropped): 3 counts in bin 256.
        assert_eq!(got[0], 15, "{got:?}");
        assert_eq!(got[256], 3, "{got:?}");
        assert_eq!(got.iter().map(|&c| c as u64).sum::<u64>(), 18);
        println!("I1 CHILD fault: {msg}");
        done += 1;
    }
    println!("I1 CHILD DONE {done}");
}

/// G-MEM record of the default suite: the peak GPU-resident bytes of this process and its
/// `phys_footprint`. With `--test-threads=1 --nocapture` it runs last (tests run in name order).
#[test]
fn zz_memory_report() {
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    let (now, peak) = footprint();
    println!(
        "I1 G-MEM: peak allocator GPU-resident {} B, peak device allocated {} B, phys_footprint {} B \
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
