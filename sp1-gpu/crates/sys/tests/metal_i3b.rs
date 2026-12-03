//! I3b: bit-exactness of the zerocheck DAG-bytecode interpreter kernels
//! (`metal/kernels/zerocheck_seq.metal`) against the CPU model of CUDA's
//! `sys/lib/zerocheck/sequential.cu` (`tests/support/zc_seq.rs`), written with Plonky3's KoalaBear
//! (`SP1Field`) and its degree-4 extension.
//!
//! Every kernel runs through the production path: its getter, `cuda_launch_kernel` (table lookup,
//! pipeline from the embedded `sp1_gpu.metallib`, parameter packing, the launch check), memory
//! from `cuda_malloc` and copies through the C ABI. Device structs hold `cuda_malloc` addresses,
//! as `zerocheck/src/prover.rs` builds them. Launch shapes are the Rust launcher's (block 256,
//! univariate tiles of 4 rows per thread, bivariate tiles of 1 quadruple per thread, dynamic
//! threadgroup memory of one extension element per SIMD-group) plus smaller blocks, blocks with a
//! non-power-of-two SIMD-group count, and tiles larger than the block. Outputs are poisoned before
//! each launch and the first difference is reported.
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "support/zc_seq.rs"]
mod zc_seq;

use std::ffi::c_void;
use std::process::Command;

use sp1_gpu_sys::kernels;
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_launch_kernel, cuda_malloc, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device, cuda_stream_synchronize, CudaRustError, Dim3, KernelPtr,
    DEFAULT_STREAM,
};
use zc_seq::{Case, CaseShape, ChipShape, Flat, Rng, EF};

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

    /// 0xa5 bytes, so an element the kernel should write but does not cannot look like a zero.
    fn poisoned(bytes: usize) -> Self {
        Self::filled(bytes, 0xa5)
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

// ---- the kernels -------------------------------------------------------------------------------

/// The univariate tiers: (max_reg, base-field kernel, extension-field kernel).
const SEQ_TIERS: [(u16, K, K); 3] = [
    (
        32,
        kernels::zerocheck_fused_sequential_kb_32_kernel,
        kernels::zerocheck_fused_sequential_ext_32_kernel,
    ),
    (
        64,
        kernels::zerocheck_fused_sequential_kb_64_kernel,
        kernels::zerocheck_fused_sequential_ext_64_kernel,
    ),
    (
        128,
        kernels::zerocheck_fused_sequential_kb_128_kernel,
        kernels::zerocheck_fused_sequential_ext_128_kernel,
    ),
];

/// The bivariate tiers.
const BIV_TIERS: [(u16, K); 3] = [
    (32, kernels::zerocheck_fused_sequential_bivariate_kb_32_kernel),
    (64, kernels::zerocheck_fused_sequential_bivariate_kb_64_kernel),
    (128, kernels::zerocheck_fused_sequential_bivariate_kb_128_kernel),
];

/// A case's buffers on the device.
struct DevCase {
    _tables: Vec<Dev>,
    statics: Dev,
    dispatch: Dev,
    layouts: Dev,
    trace: Dev,
    pv: Dev,
    alphas: Dev,
    lagrange: Dev,
    lambda: Dev,
    gkr: Dev,
}

fn upload_case(c: &Case) -> DevCase {
    let flat = Flat::new(&c.chunks);
    let tables = vec![
        Dev::upload(&flat.instrs),
        Dev::upload(&flat.leaves),
        Dev::upload(&flat.consts),
        Dev::upload(&flat.publics),
        Dev::upload(&flat.assert_pos),
        Dev::upload(&flat.assert_alphas),
    ];
    let base = [0, 1, 2, 3, 4, 5].map(|i| tables[i].addr());
    let statics = flat.statics(&c.chunks, base);
    DevCase {
        statics: Dev::upload(&statics),
        _tables: tables,
        dispatch: Dev::upload(&c.dispatch),
        layouts: Dev::upload(&c.layouts),
        trace: if c.ext { Dev::upload(&c.trace_ext) } else { Dev::upload(&c.trace_felt) },
        pv: Dev::upload(&c.public_values),
        alphas: Dev::upload(&c.alphas),
        lagrange: Dev::upload(&c.lagrange),
        lambda: Dev::upload(&c.lambda),
        gkr: Dev::upload(&c.gkr_powers),
    }
}

/// `zerocheck_fused_sequential_*`: grid (3 n_tiles), as `evaluate_zerocheck_round` launches it.
fn run_univariate(kernel: K, c: &Case, block: usize) -> Vec<EF> {
    let d = upload_case(c);
    let n = 3 * c.dispatch.len();
    let out = Dev::poisoned(n * 16);
    let rpd = c.rest_point_dim;
    launch(kernel, dim(n, 1, 1), dim(block, 1, 1), &univariate_args(&d, &rpd, &out), shmem(block));
    out.download(n)
}

/// Dynamic threadgroup memory of a launch: one extension element per SIMD-group.
fn shmem(block: usize) -> usize {
    (block / 32).max(1) * 16
}

/// The univariate kernels' arguments, in CUDA's order.
fn univariate_args(d: &DevCase, rpd: &u32, out: &Dev) -> [*mut c_void; 11] {
    [
        arg(&d.dispatch.ptr),
        arg(&d.statics.ptr),
        arg(&d.layouts.ptr),
        arg(&d.trace.ptr),
        arg(&d.pv.ptr),
        arg(&d.alphas.ptr),
        arg(&d.lagrange.ptr),
        arg(&d.lambda.ptr),
        arg(&d.gkr.ptr),
        arg(rpd),
        arg(&out.ptr),
    ]
}

/// The bivariate kernels' arguments, in CUDA's order.
fn bivariate_args(d: &DevCase, rpd: &u32, out: &Dev) -> [*mut c_void; 10] {
    [
        arg(&d.dispatch.ptr),
        arg(&d.statics.ptr),
        arg(&d.layouts.ptr),
        arg(&d.trace.ptr),
        arg(&d.pv.ptr),
        arg(&d.alphas.ptr),
        arg(&d.lagrange.ptr),
        arg(&d.lambda.ptr),
        arg(rpd),
        arg(&out.ptr),
    ]
}

/// `zerocheck_fused_sequential_bivariate_*`: grid (n_tiles), as `evaluate_zerocheck_bivariate`
/// launches it.
fn run_bivariate(kernel: K, c: &Case, block: usize) -> Vec<EF> {
    let d = upload_case(c);
    let n = c.dispatch.len();
    let out = Dev::poisoned(12 * n * 16);
    let rpd = c.rest_point_dim;
    launch(kernel, dim(n, 1, 1), dim(block, 1, 1), &bivariate_args(&d, &rpd, &out), shmem(block));
    out.download(12 * n)
}

/// Chip shapes: narrow and wide, main-only and preprocessed-only, heights 2 (one pair, a partial
/// quadruple), 6 (a partial last quadruple), multiples of 4, and taller than a tile.
const CHIPS: &[ChipShape] =
    &[(7, 3, 64), (1, 0, 2), (0, 5, 6), (24, 0, 1000), (3, 9, 4100), (12, 1, 36)];

// ---- univariate rounds -------------------------------------------------------------------------

#[test]
fn univariate_tiers_match_the_model() {
    let mut rng = Rng(0x13b0);
    for (max_reg, kb, ext) in SEQ_TIERS {
        for is_ext in [false, true] {
            let kernel = if is_ext { ext } else { kb };
            // (block, tile rows, rest_point_dim): the launcher's 256 x 4; a 96-thread block (three
            // SIMD-groups); one SIMD-group with tiles of 1 and of 33 rows; a row limit below the
            // tallest chip's rows.
            for &(block, tile, rpd) in
                &[(256usize, 1024u32, 11u32), (96, 384, 11), (32, 1, 6), (32, 33, 11), (64, 256, 9)]
            {
                let shape = CaseShape {
                    ext: is_ext,
                    bivariate: false,
                    chips: CHIPS,
                    chunks_per_chip: 2,
                    n_instrs: 150,
                    max_reg,
                    tile,
                    rest_point_dim: rpd,
                };
                let c = Case::random(&mut rng, &shape);
                let got = run_univariate(kernel, &c, block);
                let want = c.univariate_model();
                assert_same(
                    &format!(
                        "fused_sequential<{}, {max_reg}> block={block} tile={tile} rpd={rpd}",
                        if is_ext { "ext" } else { "kb" }
                    ),
                    &got,
                    &want,
                );
            }
        }
    }
}

/// A chunk whose registers fit a lower tier gives the same partials on every higher tier.
#[test]
fn univariate_tiers_agree() {
    let mut rng = Rng(0x13b1);
    for is_ext in [false, true] {
        let shape = CaseShape {
            ext: is_ext,
            bivariate: false,
            chips: &[(5, 2, 512), (2, 0, 30)],
            chunks_per_chip: 3,
            n_instrs: 400,
            max_reg: 32,
            tile: 1024,
            rest_point_dim: 8,
        };
        let c = Case::random(&mut rng, &shape);
        let want = c.univariate_model();
        for (max_reg, kb, ext) in SEQ_TIERS {
            let got = run_univariate(if is_ext { ext } else { kb }, &c, 256);
            assert_same(&format!("tier {max_reg} ext={is_ext}"), &got, &want);
        }
    }
}

// ---- fused first two rounds --------------------------------------------------------------------

#[test]
fn bivariate_tiers_match_the_model() {
    let mut rng = Rng(0x13b2);
    for (max_reg, kernel) in BIV_TIERS {
        // The launcher's 256 x 1; three SIMD-groups with tiles larger than the block (several
        // quadruples per thread); one SIMD-group; a row limit below the chips' quadruples.
        for &(block, tile, rpd) in
            &[(256usize, 256u32, 10u32), (96, 300, 10), (32, 32, 10), (64, 64, 5)]
        {
            let shape = CaseShape {
                ext: false,
                bivariate: true,
                chips: CHIPS,
                chunks_per_chip: 2,
                n_instrs: 120,
                max_reg,
                tile,
                rest_point_dim: rpd,
            };
            let c = Case::random(&mut rng, &shape);
            let got = run_bivariate(kernel, &c, block);
            let want = c.bivariate_model();
            assert_same(
                &format!(
                    "fused_sequential_bivariate<{max_reg}> block={block} tile={tile} rpd={rpd}"
                ),
                &got,
                &want,
            );
        }
    }
}

/// Long bytecode at the top tier on the launcher's shapes: closer to real chips (the measured
/// core maximum is 94 registers, 1.67 M instructions over 6,235 chunks, about 270 per chunk).
#[test]
fn long_chunks_at_the_top_tier() {
    let mut rng = Rng(0x13b3);
    let chips: &[ChipShape] = &[(40, 4, 2048), (90, 0, 512)];
    for &(n_instrs, rpd) in &[(1500usize, 10u32), (3000, 9)] {
        let mut shape = CaseShape {
            ext: false,
            bivariate: false,
            chips,
            chunks_per_chip: 1,
            n_instrs,
            max_reg: 128,
            tile: 1024,
            rest_point_dim: rpd,
        };
        let c = Case::random(&mut rng, &shape);
        assert_same("kb_128 long", &run_univariate(SEQ_TIERS[2].1, &c, 256), &c.univariate_model());
        shape.ext = true;
        let c = Case::random(&mut rng, &shape);
        assert_same(
            "ext_128 long",
            &run_univariate(SEQ_TIERS[2].2, &c, 256),
            &c.univariate_model(),
        );
        shape.ext = false;
        shape.bivariate = true;
        shape.tile = 256;
        let c = Case::random(&mut rng, &shape);
        assert_same("biv_128 long", &run_bivariate(BIV_TIERS[2].1, &c, 256), &c.bivariate_model());
    }
}

/// The pipelines accept the launcher's block of 256 threads (the launch check refuses a block
/// above the pipeline's `maxTotalThreadsPerThreadgroup`, PLAN 3.1): one tiny launch per kernel.
#[test]
fn every_tier_launches_with_the_launchers_block() {
    let mut rng = Rng(0x13b4);
    let shape = |ext, bivariate, max_reg| CaseShape {
        ext,
        bivariate,
        chips: &[(2, 1, 8)],
        chunks_per_chip: 1,
        n_instrs: 10,
        max_reg,
        tile: 4,
        rest_point_dim: 2,
    };
    for (max_reg, kb, ext) in SEQ_TIERS {
        for (is_ext, kernel) in [(false, kb), (true, ext)] {
            let c = Case::random(&mut rng, &shape(is_ext, false, max_reg));
            assert_same("tiny", &run_univariate(kernel, &c, 256), &c.univariate_model());
        }
    }
    for (max_reg, kernel) in BIV_TIERS {
        let c = Case::random(&mut rng, &shape(false, true, max_reg));
        assert_same("tiny biv", &run_bivariate(kernel, &c, 256), &c.bivariate_model());
    }
}

// ---- G-PERF (informational) ---------------------------------------------------------------------

/// Kernel-only time of each interpreter kernel per tier (PLAN row I3b: "stack size per tier
/// recorded", G-PERF): inputs uploaded once, one untimed launch, then launch + sync timed, median
/// and minimum of `I3B_TIMING_REPS` (default 21). Each tier runs bytecode that uses 32 registers
/// (the same work on every tier, so only the private register file's size differs) and bytecode
/// that uses the whole tier (the register traffic real chips at that tier have; core chips reach
/// max_reg 94, tier 128). The upload of the case is timed separately. Ignored: a timing, not a
/// gate; run with `--ignored --nocapture` on a quiet machine.
#[test]
#[ignore = "timing (G-PERF, informational)"]
fn tier_timings() {
    let reps: usize =
        std::env::var("I3B_TIMING_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(21).max(1);
    let chips: &[ChipShape] = &[(40, 4, 1 << 16), (90, 0, 1 << 14), (12, 2, 1 << 12)];
    let stats = |mut t: Vec<f64>| {
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (t[t.len() / 2], t[0])
    };
    for (bivariate, is_ext) in [(false, false), (false, true), (true, false)] {
        let tiers: Vec<(u16, K)> = if bivariate {
            BIV_TIERS.to_vec()
        } else {
            SEQ_TIERS.iter().map(|&(m, kb, ext)| (m, if is_ext { ext } else { kb })).collect()
        };
        for (tier, kernel) in tiers {
            let used_regs: &[u16] = if tier == 32 { &[32] } else { &[32, tier] };
            for &used in used_regs {
                let mut rng = Rng(0x13b6 ^ u64::from(used));
                let c = Case::random(
                    &mut rng,
                    &CaseShape {
                        ext: is_ext,
                        bivariate,
                        chips,
                        chunks_per_chip: 4,
                        n_instrs: 270,
                        max_reg: used,
                        tile: if bivariate { 256 } else { 1024 },
                        rest_point_dim: if bivariate { 14 } else { 15 },
                    },
                );
                let (upload_ms, _) = stats(
                    (0..5)
                        .map(|_| {
                            let t0 = std::time::Instant::now();
                            let d = upload_case(&c);
                            sync();
                            let ms = t0.elapsed().as_secs_f64() * 1e3;
                            drop(d);
                            ms
                        })
                        .collect(),
                );
                let d = upload_case(&c);
                let n = if bivariate { c.dispatch.len() } else { 3 * c.dispatch.len() };
                let out = Dev::poisoned(if bivariate { 12 * n * 16 } else { n * 16 });
                let rpd = c.rest_point_dim;
                let uni = univariate_args(&d, &rpd, &out);
                let biv = bivariate_args(&d, &rpd, &out);
                let args: &[*mut c_void] = if bivariate { &biv } else { &uni };
                launch(kernel, dim(n, 1, 1), dim(256, 1, 1), args, shmem(256));
                sync();
                let (median, min) = stats(
                    (0..reps)
                        .map(|_| {
                            let t0 = std::time::Instant::now();
                            launch(kernel, dim(n, 1, 1), dim(256, 1, 1), args, shmem(256));
                            sync();
                            t0.elapsed().as_secs_f64() * 1e3
                        })
                        .collect(),
                );
                let rows: u32 = c.dispatch.iter().map(|d| d.n_rows).sum();
                let (name, unit, nodes) = if bivariate {
                    ("fused_sequential_bivariate<kb", "quads", 12)
                } else if is_ext {
                    ("fused_sequential<ext", "rows", 3)
                } else {
                    ("fused_sequential<kb", "rows", 3)
                };
                let elem = if is_ext { 16 } else { 4 };
                println!(
                    "I3b G-PERF {name}, {tier}> regs used {used}: kernel {median:.2} ms median \
                     (min {min:.2}) of {reps}, upload_case {upload_ms:.2} ms ({rows} {unit} x \
                     {nodes} nodes x 270 instructions; private regs {} B/thread)",
                    usize::from(tier) * elem
                );
            }
        }
    }
}

// ---- fault paths (child process) ---------------------------------------------------------------

fn is_child() -> bool {
    std::env::var("I3B_CHILD").is_ok_and(|v| v == "1")
}

fn run_child(name: &str) -> String {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1"]);
    cmd.env("I3B_CHILD", "1");
    cmd.env_remove("SP1_METAL_DEBUG");
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("I3B CHILD DONE"), "{text}");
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
fn interpreter_faults_on_bad_bytecode() {
    run_child("child_interpreter_bad_bytecode");
}

#[test]
#[ignore = "child process of interpreter_faults_on_bad_bytecode"]
fn child_interpreter_bad_bytecode() {
    assert!(is_child());
    let mut rng = Rng(0x13b5);
    let shape = |bivariate| CaseShape {
        ext: false,
        bivariate,
        chips: &[(4, 2, 64)],
        chunks_per_chip: 1,
        n_instrs: 40,
        max_reg: 32,
        tile: 64,
        rest_point_dim: 5,
    };
    let stored = |c: &Case| {
        c.chunks[0].instrs.iter().position(|i| i.pad & zc_seq::FLAG_NO_STORE == 0).unwrap()
    };
    for bivariate in [false, true] {
        let (name, kernel): (&str, K) = if bivariate {
            ("zerocheck_fused_sequential_bivariate_kb_32_kernel", BIV_TIERS[0].1)
        } else {
            ("zerocheck_fused_sequential_kb_32_kernel", SEQ_TIERS[0].1)
        };
        let run = |c: &Case, block: Dim3| {
            let d = upload_case(c);
            let n = if bivariate { 12 * c.dispatch.len() } else { 3 * c.dispatch.len() };
            let out = Dev::poisoned(n * 16);
            let rpd = c.rest_point_dim;
            let mut a = vec![
                arg(&d.dispatch.ptr),
                arg(&d.statics.ptr),
                arg(&d.layouts.ptr),
                arg(&d.trace.ptr),
                arg(&d.pv.ptr),
                arg(&d.alphas.ptr),
                arg(&d.lagrange.ptr),
                arg(&d.lambda.ptr),
            ];
            if !bivariate {
                a.push(arg(&d.gkr.ptr));
            }
            a.push(arg(&rpd));
            a.push(arg(&out.ptr));
            let grid = if bivariate { c.dispatch.len() } else { 3 * c.dispatch.len() };
            launch(kernel, dim(grid, 1, 1), block, &a, 4 * 16);
            expect_fault(name)
        };
        // A stored register above the tier (FAULT_INDEX).
        let mut c = Case::random(&mut rng, &shape(bivariate));
        let i = stored(&c);
        c.chunks[0].instrs[i].out = 32;
        let msg = run(&c, dim(128, 1, 1));
        assert!(msg.to_lowercase().contains("index"), "register: {msg}");
        // An unknown opcode (FAULT_TRAP).
        let mut c = Case::random(&mut rng, &shape(bivariate));
        c.chunks[0].instrs[5].opcode = 9;
        let msg = run(&c, dim(128, 1, 1));
        assert!(msg.to_lowercase().contains("trap"), "opcode: {msg}");
        // A 2-D block (FAULT_SHAPE).
        let c = Case::random(&mut rng, &shape(bivariate));
        let msg = run(&c, dim(32, 2, 1));
        assert!(msg.to_lowercase().contains("shape"), "shape: {msg}");
    }
    // A forwarded operand's register field is never read: garbage beyond the tier is no fault.
    let c = Case::random(&mut rng, &shape(false));
    assert!(c.chunks[0]
        .instrs
        .iter()
        .any(|i| i.pad & (zc_seq::FLAG_A_PREV | zc_seq::FLAG_B_PREV) != 0));
    let got = run_univariate(SEQ_TIERS[0].1, &c, 64);
    sync();
    assert_same("forwarded garbage", &got, &c.univariate_model());
    println!("I3B CHILD DONE");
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
        "I3b G-MEM: peak allocator GPU-resident {} B, peak device allocated {} B, phys_footprint \
         {now} B (lifetime peak {peak} B)",
        stats.peak_resident_bytes, stats.peak_device_allocated_bytes
    );
}
