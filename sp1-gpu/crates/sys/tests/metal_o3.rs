//! O3: the node-vectorised bivariate zerocheck kernels
//! (`zerocheck_fused_sequential_bivariate_vec{2,4}_kb_128_kernel`, `metal/kernels/zerocheck_seq.metal`)
//! against the CPU model of CUDA's `sys/lib/zerocheck/sequential.cu` (`tests/support/zc_seq.rs`) and
//! against the scalar bivariate kernel (`zerocheck_fused_sequential_bivariate_kb_128_kernel`), word
//! for word.
//!
//! Every kernel runs through the production path: its getter, `cuda_launch_kernel` (table lookup,
//! pipeline from the embedded `sp1_gpu.metallib`, parameter packing, the launch check), memory from
//! `cuda_malloc` and copies through the C ABI. The launch shape is the Rust launcher's
//! (`evaluate_zerocheck_bivariate` with `bivariate_sequential_kernel_for`): grid `12 / G` blocks per
//! dispatch tile, block 256, one quadruple per thread, one extension element of dynamic threadgroup
//! memory per SIMD-group; plus smaller blocks, a block with three SIMD-groups and tiles larger than
//! the block. Outputs are poisoned before each launch and the first difference is reported.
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

// ---- runtime helpers (as metal_i3b.rs) ---------------------------------------------------------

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

/// The scalar tier-128 bivariate kernel (G = 1, the I3b kernel).
const SCALAR: K = kernels::zerocheck_fused_sequential_bivariate_kb_128_kernel;

/// The node-vectorised kernels: (G, getter, name). All are tier 128, as on CUDA.
const VEC: [(usize, K, &str); 2] = [
    (
        2,
        kernels::zerocheck_fused_sequential_bivariate_vec2_kb_128_kernel,
        "zerocheck_fused_sequential_bivariate_vec2_kb_128_kernel",
    ),
    (
        4,
        kernels::zerocheck_fused_sequential_bivariate_vec4_kb_128_kernel,
        "zerocheck_fused_sequential_bivariate_vec4_kb_128_kernel",
    ),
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

/// Dynamic threadgroup memory of a launch: one extension element per SIMD-group.
fn shmem(block: usize) -> usize {
    (block / 32).max(1) * 16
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

/// Blocks per dispatch tile with `g` nodes per pass (`bivariate_sequential_kernel_for`): `12 / g`
/// for the node-vectorised kernels, one for the scalar kernel (g = 1), which runs all 12 nodes.
fn blocks_per_tile(g: usize) -> usize {
    if g == 1 {
        1
    } else {
        12 / g
    }
}

/// One bivariate launch with `g` nodes per pass, as `evaluate_zerocheck_bivariate` launches it.
fn run(kernel: K, g: usize, c: &Case, block: usize) -> Vec<EF> {
    let d = upload_case(c);
    let n = c.dispatch.len();
    let out = Dev::poisoned(12 * n * 16);
    let rpd = c.rest_point_dim;
    launch(
        kernel,
        dim(blocks_per_tile(g) * n, 1, 1),
        dim(block, 1, 1),
        &bivariate_args(&d, &rpd, &out),
        shmem(block),
    );
    out.download(12 * n)
}

/// Chip shapes: narrow and wide, main-only and preprocessed-only, heights 2 (one pair, a partial
/// quadruple), 6 (a partial last quadruple), multiples of 4, and taller than a tile.
const CHIPS: &[ChipShape] =
    &[(7, 3, 64), (1, 0, 2), (0, 5, 6), (24, 0, 1000), (3, 9, 4100), (12, 1, 36)];

fn shape(chips: &[ChipShape], n_instrs: usize, max_reg: u16, tile: u32, rpd: u32) -> CaseShape<'_> {
    CaseShape {
        ext: false,
        bivariate: true,
        chips,
        chunks_per_chip: 2,
        n_instrs,
        max_reg,
        tile,
        rest_point_dim: rpd,
    }
}

// ---- G-BX ---------------------------------------------------------------------------------------

/// Every G against the model: register counts that fill tiers 32, 64 and 128 (the vec kernels are
/// tier 128 only, so smaller chunks run there too, as on CUDA), on the launcher's block and tile,
/// three SIMD-groups with several quadruples per thread, one SIMD-group, and a row limit below the
/// chips' quadruples.
#[test]
fn bivariate_vec_matches_the_model() {
    let mut rng = Rng(0x03b1);
    for (g, kernel, name) in VEC {
        for max_reg in [32u16, 64, 128] {
            for &(block, tile, rpd) in
                &[(256usize, 256u32, 10u32), (96, 300, 10), (32, 32, 10), (64, 64, 5)]
            {
                let c = Case::random(&mut rng, &shape(CHIPS, 120, max_reg, tile, rpd));
                let got = run(kernel, g, &c, block);
                assert_same(
                    &format!("{name} regs={max_reg} block={block} tile={tile} rpd={rpd}"),
                    &got,
                    &c.bivariate_model(),
                );
            }
        }
    }
}

/// Long bytecode filling the tier, on the launcher's shape: every G against the scalar kernel and
/// the model.
#[test]
fn bivariate_vec_long_chunks_equal_the_scalar_kernel() {
    let mut rng = Rng(0x03b2);
    let chips: &[ChipShape] = &[(40, 4, 2048), (90, 0, 512), (5, 2, 6)];
    for &(n_instrs, rpd) in &[(1500usize, 10u32), (3000, 9)] {
        let c = Case::random(&mut rng, &shape(chips, n_instrs, 128, 256, rpd));
        let want = c.bivariate_model();
        assert_same("scalar biv_128", &run(SCALAR, 1, &c, 256), &want);
        for (g, kernel, name) in VEC {
            assert_same(&format!("{name} n_instrs={n_instrs}"), &run(kernel, g, &c, 256), &want);
        }
    }
}

/// The pipelines accept the launcher's block of 256 threads (the launch check refuses a block
/// above the pipeline's `maxTotalThreadsPerThreadgroup`, PLAN 3.1).
#[test]
fn bivariate_vec_launches_with_the_launchers_block() {
    let mut rng = Rng(0x03b3);
    for (g, kernel, name) in VEC {
        let c = Case::random(&mut rng, &shape(&[(2, 1, 8)], 10, 128, 4, 2));
        assert_same(name, &run(kernel, g, &c, 256), &c.bivariate_model());
    }
}

// ---- fault paths (child process) ---------------------------------------------------------------

fn is_child() -> bool {
    std::env::var("O3_CHILD").is_ok_and(|v| v == "1")
}

fn run_child(name: &str) -> String {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1"]);
    cmd.env("O3_CHILD", "1");
    cmd.env_remove("SP1_METAL_DEBUG");
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("O3 CHILD DONE"), "{text}");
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
fn bivariate_vec_faults_on_bad_bytecode() {
    run_child("child_bivariate_vec_bad_bytecode");
}

#[test]
#[ignore = "child process of bivariate_vec_faults_on_bad_bytecode"]
fn child_bivariate_vec_bad_bytecode() {
    assert!(is_child());
    let mut rng = Rng(0x03b5);
    let small = shape(&[(4, 2, 64)], 40, 32, 64, 5);
    for (g, kernel, name) in VEC {
        let go = |c: &Case, block: Dim3| {
            let d = upload_case(c);
            let n = c.dispatch.len();
            let out = Dev::poisoned(12 * n * 16);
            let rpd = c.rest_point_dim;
            launch(
                kernel,
                dim(blocks_per_tile(g) * n, 1, 1),
                block,
                &bivariate_args(&d, &rpd, &out),
                4 * 16,
            );
            expect_fault(name)
        };
        // A stored register above the tier (FAULT_INDEX).
        let mut c = Case::random(&mut rng, &small);
        let i = c.chunks[0].instrs.iter().position(|i| i.pad & zc_seq::FLAG_NO_STORE == 0).unwrap();
        c.chunks[0].instrs[i].out = 128;
        let msg = go(&c, dim(128, 1, 1));
        assert!(msg.to_lowercase().contains("index"), "register: {msg}");
        // An unknown opcode (FAULT_TRAP).
        let mut c = Case::random(&mut rng, &small);
        c.chunks[0].instrs[5].opcode = 9;
        let msg = go(&c, dim(128, 1, 1));
        assert!(msg.to_lowercase().contains("trap"), "opcode: {msg}");
        // A 2-D block (FAULT_SHAPE).
        let c = Case::random(&mut rng, &small);
        let msg = go(&c, dim(32, 2, 1));
        assert!(msg.to_lowercase().contains("shape"), "shape: {msg}");
    }
    println!("O3 CHILD DONE");
}

// ---- G-PERF (informational) ---------------------------------------------------------------------

/// Kernel-only time of the scalar bivariate kernel and of each node-vectorised one on the same
/// case (O3): inputs uploaded once, one untimed launch per kernel, then rounds of one launch + sync
/// per kernel in turn (interleaved), median and minimum of `O3_TIMING_REPS` rounds (default 15).
/// Bytecode of `O3_TIMING_INSTRS` instructions (default 270, the core machine's mean chunk length)
/// over `O3_TIMING_REGS` registers (default 94, the core maximum), block and tile `O3_TIMING_BLOCK`
/// (default 256, the launcher's). Every output is checked equal to
/// the scalar kernel's. Ignored: a timing, not a gate; run with `--ignored --nocapture` under an
/// exclusive gpu-run.
#[test]
#[ignore = "timing (G-PERF, informational)"]
fn o3_bivariate_timings() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let reps = env("O3_TIMING_REPS", 15).max(1);
    let n_instrs = env("O3_TIMING_INSTRS", 270);
    let regs = env("O3_TIMING_REGS", 94) as u16;
    // The launcher's block and tile (one quadruple per thread).
    let block = env("O3_TIMING_BLOCK", 256);
    let chips: &[ChipShape] = &[(40, 4, 1 << 17), (90, 0, 1 << 15), (12, 2, 1 << 14)];
    let mut rng = Rng(0x03b6);
    let c = Case::random(
        &mut rng,
        &CaseShape {
            ext: false,
            bivariate: true,
            chips,
            chunks_per_chip: 4,
            n_instrs,
            max_reg: regs,
            tile: block as u32,
            rest_point_dim: 15,
        },
    );
    let d = upload_case(&c);
    let n = c.dispatch.len();
    let rpd = c.rest_point_dim;
    let mut all: Vec<(usize, K, &str)> = vec![(1, SCALAR, "scalar (G = 1)")];
    all.extend(VEC);
    let outs: Vec<Dev> = all.iter().map(|_| Dev::poisoned(12 * n * 16)).collect();
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); all.len()];
    for round in 0..=reps {
        for (j, &(g, kernel, _)) in all.iter().enumerate() {
            let args = bivariate_args(&d, &rpd, &outs[j]);
            let t0 = std::time::Instant::now();
            launch(
                kernel,
                dim(blocks_per_tile(g) * n, 1, 1),
                dim(block, 1, 1),
                &args,
                shmem(block),
            );
            sync();
            if round > 0 {
                times[j].push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    let want: Vec<EF> = outs[0].download(12 * n);
    let quads: u32 = c.dispatch.iter().map(|d| d.n_rows).sum();
    for (j, &(_, _, name)) in all.iter().enumerate() {
        assert_same(name, &outs[j].download::<EF>(12 * n), &want);
        let mut t = times[j].clone();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "O3 G-PERF bivariate {name}: kernel {:.3} ms median (min {:.3}) of {reps} ({quads} \
             quads x 12 nodes x {n_instrs} instructions, {regs} registers, block {block})",
            t[t.len() / 2],
            t[0]
        );
    }
}

/// Kernel-only time of the univariate extension-field rounds' kernel (`zerocheck_fused_sequential_
/// ext_128_kernel`, unchanged by O3) at the blocks `SP1_GPU_ZEROCHECK_SEQ_BLOCK` allows (256, the
/// default, 128 and 64), with the launcher's tiles of one row per thread and grid `3 n_tiles`, on
/// a case whose tallest chip has `2^O3_TIMING_ROWS_LOG` rows (default 17; smaller values model the
/// late rounds). Records the measurement behind keeping the default block (O3 note); every output
/// is checked against the CPU model. Interleaved as [`o3_bivariate_timings`].
#[test]
#[ignore = "timing (G-PERF, informational)"]
fn o3_ext_round_block_timings() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let reps = env("O3_TIMING_REPS", 15).max(1);
    let n_instrs = env("O3_TIMING_INSTRS", 270);
    let regs = env("O3_TIMING_REGS", 94) as u16;
    let lg = env("O3_TIMING_ROWS_LOG", 17).clamp(6, 20) as u32;
    let chips: Vec<ChipShape> =
        vec![(40, 4, 1 << lg), (90, 0, 1 << (lg - 2)), (12, 2, 1 << (lg - 3))];
    let kernel: K = kernels::zerocheck_fused_sequential_ext_128_kernel;
    let blocks = [256usize, 128, 64];
    let cases: Vec<Case> = blocks
        .iter()
        .map(|&block| {
            Case::random(
                &mut Rng(0x03c6),
                &CaseShape {
                    ext: true,
                    bivariate: false,
                    chips: &chips,
                    chunks_per_chip: 4,
                    n_instrs,
                    max_reg: regs,
                    tile: block as u32,
                    rest_point_dim: lg - 1,
                },
            )
        })
        .collect();
    let devs: Vec<DevCase> = cases.iter().map(upload_case).collect();
    let outs: Vec<Dev> = cases.iter().map(|c| Dev::poisoned(3 * c.dispatch.len() * 16)).collect();
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); blocks.len()];
    for round in 0..=reps {
        for (j, &block) in blocks.iter().enumerate() {
            let rpd = cases[j].rest_point_dim;
            let d = &devs[j];
            let args = [
                arg(&d.dispatch.ptr),
                arg(&d.statics.ptr),
                arg(&d.layouts.ptr),
                arg(&d.trace.ptr),
                arg(&d.pv.ptr),
                arg(&d.alphas.ptr),
                arg(&d.lagrange.ptr),
                arg(&d.lambda.ptr),
                arg(&d.gkr.ptr),
                arg(&rpd),
                arg(&outs[j].ptr),
            ];
            let t0 = std::time::Instant::now();
            launch(
                kernel,
                dim(3 * cases[j].dispatch.len(), 1, 1),
                dim(block, 1, 1),
                &args,
                shmem(block),
            );
            sync();
            if round > 0 {
                times[j].push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    for (j, &block) in blocks.iter().enumerate() {
        let c = &cases[j];
        assert_same(
            &format!("ext_128 block {block}"),
            &outs[j].download::<EF>(3 * c.dispatch.len()),
            &c.univariate_model(),
        );
        let mut t = times[j].clone();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let rows: u32 = c.dispatch.iter().map(|d| d.n_rows).sum();
        println!(
            "O3 G-PERF ext round ext_128 block {block}: kernel {:.3} ms median (min {:.3}) of \
             {reps} ({rows} rows x 3 points x {n_instrs} instructions, {regs} registers)",
            t[t.len() / 2],
            t[0]
        );
    }
}
