//! I4b: the JaggedMle fold-metadata scan and the chip-layout kernel on Metal
//! (`metal/kernels/jagged_fold_metadata.metal`) against CPU models of the CUDA kernels
//! (`lib/jagged_assist/{fold_metadata,chip_layouts}.cu`), in both look-back modes
//! (`SP1_METAL_LOOKBACK`, `sys/src/metal/lookback.rs`).
//!
//! Every launch goes through the production path: the getter, `cuda_launch_kernel` (which routes
//! the fold-metadata getter to the multi-pass kernels in multi-pass mode), the table, the
//! pipeline and the packer, with `cuda_malloc` memory and the callers' launch shape (grid
//! `max(1, ceil(n / 512))`, block 256, the scratch zeroed as `utils/src/jagged.rs` does).
//!
//! The look-back mode is chosen once per process, so `ticketed_mode` and `multipass_mode` rerun
//! the suite in a child process with `SP1_METAL_LOOKBACK=ticketed` / `multipass`; each child checks
//! that the mode took effect (the ticketed kernel hands out one ticket per threadgroup through
//! `block_counter`; the multi-pass kernels never touch it) and the outputs against the model:
//! `new_column_heights[i] = ceil(h[i] / 4) * 2`, `new_start_indices` its exclusive prefix sum
//! (n + 1 words, u32 wrap-around as on CUDA) and `scan_values[t + 1]` the inclusive prefix of the
//! tile sums. Column counts: 0, 1, the tile edges 255..1025, more than 512 and 1024 tiles (the
//! multi-pass scan's chunk loop), and 2^22 columns (8192 threadgroups chained by the look-back).
//! The parent runs the suite in the default mode (`auto`: ticketed on the M5 Max). Run under
//! `gpu-run --light`.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::process::Command;

use sp1_gpu_sys::kernels;
use sp1_gpu_sys::metal::lookback::{self, Mode};
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_launch_kernel, cuda_malloc, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device, cuda_stream_synchronize, CudaRustError, Dim3, DEFAULT_STREAM,
};

const SECTION: usize = 512;
const BLOCK: u32 = 256;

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
    fn filled(bytes: usize, byte: u8) -> Self {
        let bytes = bytes.max(16);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_malloc(&mut ptr, bytes) });
        let fill = vec![byte; bytes];
        // SAFETY: `bytes` bytes on both sides.
        ok(unsafe { cuda_mem_copy_host_to_device(ptr, fill.as_ptr().cast(), bytes) });
        Self { ptr, bytes }
    }

    fn upload<T: Copy>(values: &[T]) -> Self {
        let dev = Self::filled(std::mem::size_of_val(values), 0);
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

fn arg<T>(x: &T) -> *mut c_void {
    x as *const T as *mut c_void
}

fn sync() {
    // SAFETY: the default stream.
    ok(unsafe { cuda_stream_synchronize(DEFAULT_STREAM) });
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Column heights: mostly small (as in a shard), with the edge values 0..=5 and a few words near
/// u32::MAX (the u32 wrap-around of CUDA's transform and prefix sum).
fn heights(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| match i % 97 {
            0..=5 => i as u32 % 6,
            7 if i % 3 == 0 => u32::MAX - (rng.next() % 8) as u32,
            _ => (rng.next() % (1 << 22)) as u32,
        })
        .collect()
}

/// The CPU model: (new heights, new start indices, inclusive tile-sum prefix scan_values[1..]).
fn model(h: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let new_h: Vec<u32> = h.iter().map(|&x| (x.wrapping_add(3) / 4).wrapping_mul(2)).collect();
    let mut start = Vec::with_capacity(h.len() + 1);
    let mut acc = 0u32;
    start.push(0);
    for &x in &new_h {
        acc = acc.wrapping_add(x);
        start.push(acc);
    }
    let tiles = h.len().div_ceil(SECTION).max(1);
    let scan = (0..tiles).map(|t| start[((t + 1) * SECTION).min(h.len())]).collect();
    (new_h, start, scan)
}

/// One fold-metadata launch with the callers' shape; returns (new heights, new start indices,
/// block counter, scan_values[1..=tiles]).
fn fold(h: &[u32]) -> (Vec<u32>, Vec<u32>, u32, Vec<u32>) {
    let n = h.len();
    let tiles = n.div_ceil(SECTION).max(1);
    let input = Dev::upload(h);
    let new_h = Dev::filled(4 * n, 0xa5);
    let new_s = Dev::filled(4 * (n + 1), 0xa5);
    // [block_counter | flags (tiles + 1) | scan_values (tiles + 1)], zeroed (utils/src/jagged.rs).
    let scratch = Dev::filled(4 * (1 + 2 * (tiles + 1)), 0);
    let counter = scratch.ptr;
    // SAFETY: inside the scratch allocation.
    let (flags, scan) =
        unsafe { (counter.cast::<u32>().add(1), counter.cast::<u32>().add(2 + tiles)) };
    let n32 = n as u32;
    let mut args = [
        arg(&input.ptr),
        arg(&n32),
        arg(&new_h.ptr),
        arg(&new_s.ptr),
        arg(&counter),
        arg(&flags),
        arg(&scan),
    ];
    // SAFETY: `args` points to locals that outlive the call; the pointers are device memory.
    ok(unsafe {
        cuda_launch_kernel(
            kernels::jagged_fold_metadata_kernel(),
            Dim3::new(tiles as u32, 1, 1),
            Dim3::new(BLOCK, 1, 1),
            args.as_mut_ptr(),
            0,
            DEFAULT_STREAM,
        )
    });
    sync();
    let words: Vec<u32> = scratch.download(1 + 2 * (tiles + 1));
    (new_h.download(n), new_s.download(n + 1), words[0], words[3 + tiles..].to_vec())
}

#[track_caller]
fn assert_same(what: &str, got: &[u32], want: &[u32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!(
            "{what}: first difference at {i} of {}: got {}, want {}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

const COLUMNS: &[usize] = &[
    0,
    1,
    2,
    3,
    255,
    256,
    257,
    511,
    512,
    513,
    1023,
    1024,
    1025,
    4097,
    100_000,
    512 * 512,      // 512 tiles: one chunk of the multi-pass scan
    512 * 512 + 1,  // 513 tiles: the second chunk
    512 * 1024 + 7, // 1025 tiles
    (1 << 20) + 3,
    1 << 22, // 8192 tiles
];

/// The suite in the current process's look-back mode.
fn fold_suite(mode: Mode) {
    let mut rng = Rng(7);
    for &n in COLUMNS {
        let h = heights(&mut rng, n);
        let (want_h, want_s, want_scan) = model(&h);
        let (got_h, got_s, counter, got_scan) = fold(&h);
        let tiles = n.div_ceil(SECTION).max(1);
        assert_same(&format!("n={n} new_column_heights"), &got_h, &want_h);
        assert_same(&format!("n={n} new_start_indices"), &got_s, &want_s);
        assert_same(&format!("n={n} scan_values"), &got_scan, &want_scan);
        match mode {
            Mode::Ticketed => assert_eq!(counter as usize, tiles, "n={n}: one ticket per tile"),
            Mode::Multipass => assert_eq!(counter, 0, "n={n}: the multi-pass kernels ran"),
        }
    }
    // G-DET: 20 launches of the largest case give the same words.
    let h = heights(&mut rng, 1 << 20);
    let first = fold(&h);
    for k in 1..20 {
        let again = fold(&h);
        assert!(again == first, "fold metadata run {k} differs from run 0");
    }
    assert_same("repeat vs model", &first.1, &model(&h).1);
}

fn is_child() -> bool {
    std::env::var("I4B_CHILD").is_ok_and(|v| v == "1")
}

fn run_child(lookback: &str, test: &str) {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--ignored", "--nocapture", "--test-threads=1"])
        .env("I4B_CHILD", "1")
        .env(lookback::MODE_ENV, lookback)
        .output()
        .expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child ({lookback}) failed:\n{text}");
    assert!(text.contains("I4B CHILD DONE"), "{text}");
}

#[test]
fn fold_metadata_default_mode() {
    let mode = lookback::mode();
    let name = sp1_gpu_sys::metal::alloc::device().map(|d| d.name().to_owned()).unwrap_or_default();
    if name.starts_with("Apple M5 Max") && std::env::var(lookback::MODE_ENV).is_err() {
        assert_eq!(mode, Mode::Ticketed, "auto is ticketed on {name}");
    }
    fold_suite(mode);
}

#[test]
fn ticketed_mode() {
    run_child("ticketed", "child_fold_suite_ticketed");
}

#[test]
fn multipass_mode() {
    run_child("multipass", "child_fold_suite_multipass");
}

#[test]
fn invalid_mode_is_refused_naming_the_values() {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_invalid_mode", "--ignored", "--nocapture", "--test-threads=1"])
        .env("I4B_CHILD", "1")
        .env(lookback::MODE_ENV, "fastest")
        .output()
        .expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(!out.status.success(), "the child must panic:\n{text}");
    assert!(
        text.contains("SP1_METAL_LOOKBACK=\"fastest\"") && text.contains("multipass"),
        "{text}"
    );
}

#[test]
#[ignore = "child process of ticketed_mode"]
fn child_fold_suite_ticketed() {
    assert!(is_child());
    assert_eq!(lookback::mode(), Mode::Ticketed);
    fold_suite(Mode::Ticketed);
    println!("I4B CHILD DONE");
}

#[test]
#[ignore = "child process of multipass_mode"]
fn child_fold_suite_multipass() {
    assert!(is_child());
    assert_eq!(lookback::mode(), Mode::Multipass);
    fold_suite(Mode::Multipass);
    chip_layouts_suite();
    println!("I4B CHILD DONE");
}

/// The look-back modes' cost by tile count (PARITY / BASELINES-SP1: the ticketed chain is serial
/// in the tiles, the multi-pass fallback is three launches). Launches `K` folds back to back on
/// the default stream (each with its own zeroed scratch, the callers' launch shape), waits once,
/// and prints the best of 5 batches per launch, in this process's mode. Ignored: run once per
/// mode with `SP1_METAL_LOOKBACK=ticketed` / `multipass` under `gpu-run --light`.
#[test]
#[ignore = "timing; run once per SP1_METAL_LOOKBACK mode"]
fn fold_timing_by_mode() {
    const K: usize = 200;
    let mode = lookback::mode();
    let mut rng = Rng(9);
    for n in [1160usize, 3000, 8000, 20_000, 41_640, 1 << 20] {
        let h = heights(&mut rng, n);
        let (want_h, want_s, _) = model(&h);
        let tiles = n.div_ceil(SECTION).max(1);
        let input = Dev::upload(&h);
        let new_h = Dev::filled(4 * n, 0xa5);
        let new_s = Dev::filled(4 * (n + 1), 0xa5);
        let words = 1 + 2 * (tiles + 1);
        let scratch = Dev::filled(4 * words * K, 0);
        let zeros = vec![0u32; words * K];
        let n32 = n as u32;
        let mut best = f64::MAX;
        for _ in 0..5 {
            // SAFETY: the scratch holds `words * K` words.
            ok(unsafe {
                cuda_mem_copy_host_to_device(scratch.ptr, zeros.as_ptr().cast(), 4 * words * K)
            });
            sync();
            let start = std::time::Instant::now();
            for k in 0..K {
                // SAFETY: inside the scratch allocation.
                let counter = unsafe { scratch.ptr.cast::<u32>().add(k * words) };
                // SAFETY: inside the scratch allocation.
                let (flags, scan) = unsafe { (counter.add(1), counter.add(2 + tiles)) };
                let mut args = [
                    arg(&input.ptr),
                    arg(&n32),
                    arg(&new_h.ptr),
                    arg(&new_s.ptr),
                    arg(&counter),
                    arg(&flags),
                    arg(&scan),
                ];
                // SAFETY: `args` points to locals that outlive the call; device pointers.
                ok(unsafe {
                    cuda_launch_kernel(
                        kernels::jagged_fold_metadata_kernel(),
                        Dim3::new(tiles as u32, 1, 1),
                        Dim3::new(BLOCK, 1, 1),
                        args.as_mut_ptr(),
                        0,
                        DEFAULT_STREAM,
                    )
                });
            }
            sync();
            best = best.min(start.elapsed().as_secs_f64() * 1e6 / K as f64);
        }
        assert_same(&format!("n={n} new_column_heights"), &new_h.download(n), &want_h);
        assert_same(&format!("n={n} new_start_indices"), &new_s.download(n + 1), &want_s);
        println!(
            "I4b fold {mode:?} n={n} tiles={tiles}: {best:.2} us per launch (best of 5 x {K})"
        );
    }
}

#[test]
#[ignore = "child process of invalid_mode_is_refused_naming_the_values"]
fn child_invalid_mode() {
    assert!(is_child());
    let _ = lookback::mode();
}

// ---- chip layouts ----

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Entry {
    prep_col_idx: u32,
    main_col_idx: u32,
    prep_width: u32,
    main_width: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct ChipLayout {
    main_ptr: u64,
    preprocessed_ptr: u64,
    height: u32,
    pad: u32,
}

fn chip_layouts_suite() {
    let mut rng = Rng(11);
    for &(n_chips, block) in
        &[(1usize, 128u32), (5, 128), (127, 128), (128, 128), (129, 128), (1000, 128), (300, 32)]
    {
        let n_cols = 4 * n_chips + 3;
        let start: Vec<u32> = (0..=n_cols).map(|_| (rng.next() % (1 << 30)) as u32).collect();
        let heights: Vec<u32> = (0..n_cols).map(|_| (rng.next() % (1 << 20)) as u32).collect();
        let entries: Vec<Entry> = (0..n_chips)
            .map(|c| {
                let kind = rng.next() % 4; // both, main only, prep only, neither
                Entry {
                    prep_col_idx: (rng.next() % n_cols as u64) as u32,
                    main_col_idx: (rng.next() % n_cols as u64) as u32,
                    prep_width: if kind == 0 || kind == 2 { 1 + c as u32 % 7 } else { 0 },
                    main_width: if kind <= 1 { 1 + c as u32 % 5 } else { 0 },
                }
            })
            .collect();
        let want: Vec<ChipLayout> = entries
            .iter()
            .map(|e| ChipLayout {
                main_ptr: if e.main_width > 0 {
                    start[e.main_col_idx as usize] as u64 * 2
                } else {
                    0
                },
                preprocessed_ptr: if e.prep_width > 0 {
                    start[e.prep_col_idx as usize] as u64 * 2
                } else {
                    0
                },
                height: 2 * if e.main_width > 0 {
                    heights[e.main_col_idx as usize]
                } else if e.prep_width > 0 {
                    heights[e.prep_col_idx as usize]
                } else {
                    0
                },
                pad: 0,
            })
            .collect();
        let d_start = Dev::upload(&start);
        let d_heights = Dev::upload(&heights);
        let d_entries = Dev::upload(&entries);
        let out = Dev::filled(24 * n_chips, 0x5a);
        let n32 = n_chips as u32;
        let mut args =
            [arg(&d_start.ptr), arg(&d_heights.ptr), arg(&d_entries.ptr), arg(&n32), arg(&out.ptr)];
        // SAFETY: as in `fold`.
        ok(unsafe {
            cuda_launch_kernel(
                kernels::jagged_chip_layouts_kernel(),
                Dim3::new(n32.div_ceil(block), 1, 1),
                Dim3::new(block, 1, 1),
                args.as_mut_ptr(),
                0,
                DEFAULT_STREAM,
            )
        });
        sync();
        let got: Vec<ChipLayout> = out.download(n_chips);
        if let Some(i) = (0..n_chips).find(|&i| got[i] != want[i]) {
            panic!(
                "{n_chips} chips: first difference at chip {i}: got {:?}, want {:?}",
                got[i], want[i]
            );
        }
    }
}

#[test]
fn chip_layouts_match_the_model() {
    chip_layouts_suite();
}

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

/// G-MEM of this binary (run it last, `--test-threads=1`).
#[test]
fn zz_memory_report() {
    if is_child() {
        return;
    }
    sync();
    let stats = sp1_gpu_sys::metal::alloc::stats();
    println!(
        "I4b G-MEM (fold metadata): peak allocator GPU-resident {} B, peak device allocated {} B, phys_footprint {} B",
        stats.peak_resident_bytes,
        stats.peak_device_allocated_bytes,
        phys_footprint()
    );
}
