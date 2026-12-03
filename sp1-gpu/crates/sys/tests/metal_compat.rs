//! F3: the CUDA-to-MSL compatibility layer `metal/include/compat.h`.
//!
//! The test kernels in `tests/metal/compat_kernels.metal` are compiled with the build's flags
//! (`-std=metal3.2 -mmacosx-version-min=<min>`, `-Werror`) at -O2, -O0 and -Oz, and at -O2 with
//! the compiler deciding the inlining (`SP1_FN` redefined), and run on the GPU. Each result is
//! compared with a CPU model of the CUDA semantics the header promises:
//! - index parameters, `sp1::launch_ctx`, `cg::thread_block` for 1D/2D/3D blocks, and the lane
//!   layout tiles rely on (linear thread order fills SIMD-groups in order);
//! - `thread_block_tile<W>` shfl/shfl_down/shfl_up/shfl_xor for W = 2..32 on a 16-byte value,
//!   tile ballot/any/all, `cg::reduce` (every lane gets the tile's total), meta-group ranks and
//!   sub-tiles; the CUDA/HIP full-warp spellings on a 64-bit value; warp votes;
//! - relaxed device and threadgroup atomics, including the CAS increment loop;
//! - the fault word: assert, trap, index clamp and kernel codes, one word per launch (bound with
//!   an offset at buffer 30), and zero when nothing faults;
//! - `PtrBox` tables and `ptr_from_addr` over resident buffers;
//! - dynamic and static threadgroup memory with barriers;
//! - `__threadfence` in the last-threadgroup counter pattern over 4,096 threadgroups;
//! - the integer intrinsics.
//!
//! It also checks that the CUDA spellings that need a rewrite fail to compile with a message
//! naming the replacement.
//!
//! Needs the Metal toolchain on PATH or in `METAL_TC` (as `metal_build`). Run it under
//! `gpu-run --light` (it allocates under 8 MiB on the GPU).
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::Command;

use metal::{
    Buffer, CommandQueue, ComputePipelineState, Device, Library, MTLResourceOptions,
    MTLResourceUsage, MTLSize,
};
use sp1_gpu_sys::metal::METAL_MACOS_MIN;

const KB_P: u32 = 0x7f00_0001;
const FAULT_BUFFER_INDEX: u64 = 30;

// ---------------------------------------------------------------------------------------------
// Compiling the test kernels
// ---------------------------------------------------------------------------------------------

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// `metal` and `metallib`: from `METAL_TC` when set, else from PATH (the build's search without
/// xcrun, which finds the same tools on the zk-miner Macs once env.sh is sourced).
fn tools() -> (PathBuf, PathBuf) {
    match std::env::var_os("METAL_TC").filter(|v| !v.is_empty()) {
        Some(tc) => {
            let bin = PathBuf::from(tc).join("usr/bin");
            (bin.join("metal"), bin.join("metallib"))
        }
        None => (PathBuf::from("metal"), PathBuf::from("metallib")),
    }
}

/// The build's flags plus `-Werror` for a variant: an optimisation level (`-O2`, `-O0`, `-Oz`),
/// or `inline`, which is -O2 with SP1_FN redefined so the compiler decides the inlining (the G-IR
/// inlining variant).
fn flags(variant: &str) -> Vec<String> {
    let (opt, define) = match variant {
        "inline" => ("-O2", Some("-DSP1_FN=inline __attribute__((internal_linkage))")),
        opt => (opt, None),
    };
    let mut f = vec!["-std=metal3.2".to_string(), opt.to_string(), "-Werror".to_string()];
    f.extend(define.map(str::to_string));
    if METAL_MACOS_MIN != "sdk" {
        f.push(format!("-mmacosx-version-min={METAL_MACOS_MIN}"));
    }
    f.push(format!("-I{}", crate_dir().join("metal/include").display()));
    f
}

fn out_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_compat").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compiles `source` to an `.air`; Err(stderr) on failure.
fn compile_air(source: &Path, opt: &str, air: &Path) -> Result<(), String> {
    let (metal, _) = tools();
    let out = Command::new(&metal)
        .args(flags(opt))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(air)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", metal.display()));
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

fn build_library(device: &Device, opt: &str) -> Library {
    let dir = out_dir(&format!("lib{opt}"));
    let air = dir.join("compat_kernels.air");
    let lib = dir.join("compat_kernels.metallib");
    let source = crate_dir().join("tests/metal/compat_kernels.metal");
    compile_air(&source, opt, &air).unwrap_or_else(|e| panic!("{opt}: {e}"));
    let (_, metallib) = tools();
    let status = Command::new(&metallib).arg(&air).arg("-o").arg(&lib).status().unwrap();
    assert!(status.success(), "metallib failed");
    let bytes = std::fs::read(&lib).unwrap();
    if METAL_MACOS_MIN != "sdk" {
        let triple = format!("-apple-macosx{METAL_MACOS_MIN}.0");
        assert!(bytes.windows(triple.len()).any(|w| w == triple.as_bytes()), "{opt}: {triple}");
    }
    device.new_library_with_data(&bytes).unwrap()
}

// ---------------------------------------------------------------------------------------------
// Running kernels
// ---------------------------------------------------------------------------------------------

struct Gpu {
    device: Device,
    queue: CommandQueue,
    library: Library,
    /// The fault word bound at buffer 30 on every dispatch, as the runtime does for every kernel
    /// (H1c); a launch can bind its own instead.
    fault: Buffer,
}

impl Gpu {
    fn new(opt: &str) -> Self {
        let device = Device::system_default().expect("no Metal device");
        let library = build_library(&device, opt);
        let queue = device.new_command_queue();
        let fault = device.new_buffer(16, MTLResourceOptions::StorageModeShared);
        Gpu { device, queue, library, fault }
    }

    fn pipeline(&self, name: &str) -> ComputePipelineState {
        let f = self.library.get_function(name, None).unwrap();
        self.device.new_compute_pipeline_state_with_function(&f).unwrap()
    }

    fn buffer<T: Copy>(&self, data: &[T]) -> Buffer {
        let len = std::mem::size_of_val(data).max(16) as u64;
        let b = self.device.new_buffer(len, MTLResourceOptions::StorageModeShared);
        // SAFETY: the buffer is shared, at least `data`'s size, and no GPU work uses it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                b.contents().cast::<u8>(),
                std::mem::size_of_val(data),
            )
        };
        b
    }

    fn zeroed<T: Copy + Default>(&self, n: usize) -> Buffer {
        self.buffer(&vec![T::default(); n])
    }
}

fn read<T: Copy>(b: &Buffer, n: usize) -> Vec<T> {
    assert!(n * std::mem::size_of::<T>() <= b.length() as usize);
    // SAFETY: the command buffer that wrote `b` has completed; `b` holds at least n values.
    unsafe { std::slice::from_raw_parts(b.contents() as *const T, n).to_vec() }
}

/// One dispatch, beside its parameter struct.
struct Launch<'a> {
    kernel: &'a str,
    /// (index, buffer, offset) bindings besides the parameters at buffer 0.
    extra: &'a [(u64, &'a Buffer, u64)],
    /// Buffers reached through pointers (gpuAddress fields), made resident with `useResource`.
    resident: &'a [&'a Buffer],
    /// Dynamic threadgroup memory in bytes (0: none).
    smem: u64,
    grid: (u64, u64, u64),
    block: (u64, u64, u64),
}

impl Launch<'_> {
    fn new<'a>(kernel: &'a str, resident: &'a [&'a Buffer], grid: u64, block: u64) -> Launch<'a> {
        Launch { kernel, extra: &[], resident, smem: 0, grid: (grid, 1, 1), block: (block, 1, 1) }
    }
}

/// Runs `launch` with `params` at buffer 0 and waits for completion.
fn run<P>(gpu: &Gpu, launch: &Launch<'_>, params: &P) {
    let pso = gpu.pipeline(launch.kernel);
    let cb = gpu.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_bytes(0, std::mem::size_of::<P>() as u64, (params as *const P).cast::<c_void>());
    enc.set_buffer(FAULT_BUFFER_INDEX, Some(&gpu.fault), 0);
    for &(index, b, offset) in launch.extra {
        enc.set_buffer(index, Some(b), offset);
    }
    for b in launch.resident {
        enc.use_resource(b, MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
    if launch.smem > 0 {
        enc.set_threadgroup_memory_length(0, launch.smem);
    }
    let (g, b) = (launch.grid, launch.block);
    enc.dispatch_thread_groups(MTLSize::new(g.0, g.1, g.2), MTLSize::new(b.0, b.1, b.2));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{}", launch.kernel);
    // Kernels that do not take SP1_FAULT_ARG ignore the binding; none of them may fault.
    assert_eq!(read::<u32>(&gpu.fault, 1)[0], 0, "{}: the shared fault word", launch.kernel);
}

/// A deterministic generator (splitmix64), so every run sees the same inputs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn felt(&mut self) -> u32 {
        (self.next() % KB_P as u64) as u32
    }
}

// ---------------------------------------------------------------------------------------------
// The checks, per optimisation level
// ---------------------------------------------------------------------------------------------

fn check_index(gpu: &Gpu, grid: (u32, u32, u32), block: (u32, u32, u32)) {
    let bsize = block.0 * block.1 * block.2;
    let groups = grid.0 * grid.1 * grid.2;
    let n = (bsize * groups) as usize;
    let out = gpu.zeroed::<u32>(16 * n);
    #[repr(C)]
    struct P {
        out: u64,
    }
    let resident = [&out];
    let launch = Launch {
        grid: (grid.0 as u64, grid.1 as u64, grid.2 as u64),
        block: (block.0 as u64, block.1 as u64, block.2 as u64),
        ..Launch::new("f3_index", &resident, 0, 0)
    };
    run(gpu, &launch, &P { out: out.gpu_address() });
    let got = read::<u32>(&out, 16 * n);
    let mut seen = 0;
    for bz in 0..grid.2 {
        for by in 0..grid.1 {
            for bx in 0..grid.0 {
                for tz in 0..block.2 {
                    for ty in 0..block.1 {
                        for tx in 0..block.0 {
                            let rank = tx + ty * block.0 + tz * block.0 * block.1;
                            let bl = bx + by * grid.0 + bz * grid.0 * grid.1;
                            let g = (bl * bsize + rank) as usize;
                            let want = [
                                tx,
                                ty,
                                tz,
                                bx,
                                by,
                                bz,
                                block.0 | (block.1 << 10) | (block.2 << 20),
                                grid.0 | (grid.1 << 10) | (grid.2 << 20),
                                rank,
                                rank % 32,
                                32,
                                bx * block.0 + tx,
                                by * block.1 + ty,
                                block.0 * grid.0,
                                block.1 * grid.1,
                                rank | (bsize << 12) | ((rank / 32) << 24),
                            ];
                            assert_eq!(
                                &got[16 * g..16 * g + 16],
                                &want,
                                "f3_index grid {grid:?} block {block:?} thread {g}"
                            );
                            seen += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(seen, n);
}

const ARGS: [u32; 6] = [0, 1, 3, 5, 17, 31];
const WIDTHS: [u32; 5] = [2, 4, 8, 16, 32];
const PER_WIDTH: usize = 4 * ARGS.len() * 4 + 10;
const SHUFFLE_WORDS: usize = WIDTHS.len() * PER_WIDTH + 8 * ARGS.len() * 2 + 4;

/// CUDA's source lane of a segmented shuffle (gpu_backend.cuh's rules).
fn src_lane(op: usize, lane: u32, arg: u32, w: u32) -> u32 {
    let base = lane & !(w - 1);
    let pos = lane & (w - 1);
    match op {
        0 => base + (arg & (w - 1)),
        1 => {
            if pos + arg < w {
                lane + arg
            } else {
                lane
            }
        }
        2 => {
            if pos >= arg {
                lane - arg
            } else {
                lane
            }
        }
        _ => {
            let src = lane ^ arg;
            if src & !(w - 1) == base {
                src
            } else {
                lane
            }
        }
    }
}

fn check_shuffle(gpu: &Gpu) {
    const BLOCK: u32 = 128;
    const GROUPS: u32 = 4;
    let n = (BLOCK * GROUPS) as usize;
    let mut rng = Rng(0xf3_5eed);
    let input: Vec<u32> = (0..4 * n).map(|_| rng.felt()).collect();
    let inb = gpu.buffer(&input);
    let out = gpu.zeroed::<u32>(SHUFFLE_WORDS * n);
    #[repr(C)]
    struct P {
        input: u64,
        out: u64,
    }
    run(
        gpu,
        &Launch::new("f3_shuffle", &[&inb, &out], GROUPS as u64, BLOCK as u64),
        &P { input: inb.gpu_address(), out: out.gpu_address() },
    );
    let got = read::<u32>(&out, SHUFFLE_WORDS * n);
    let quad = |g: usize| &input[4 * g..4 * g + 4];
    let pred = |g: usize| input[4 * g] & 3 != 0;
    for g in 0..n {
        let rank = g as u32 % BLOCK;
        let lane = rank % 32;
        let simd_base = g - lane as usize;
        let at = |l: u32| simd_base + l as usize;
        let o = &got[SHUFFLE_WORDS * g..SHUFFLE_WORDS * (g + 1)];
        for (wi, &w) in WIDTHS.iter().enumerate() {
            let ow = &o[wi * PER_WIDTH..(wi + 1) * PER_WIDTH];
            for op in 0..4 {
                for (a, &arg) in ARGS.iter().enumerate() {
                    let src = src_lane(op, lane, arg, w);
                    let k = (op * ARGS.len() + a) * 4;
                    assert_eq!(
                        &ow[k..k + 4],
                        quad(at(src)),
                        "thread {g} width {w} op {op} arg {arg}"
                    );
                }
            }
            let t = &ow[4 * ARGS.len() * 4..];
            let base = lane & !(w - 1);
            let mut ballot = 0u32;
            let mut sum = [0u32; 4];
            let mut wsum = 0u32;
            for r in 0..w {
                let h = at(base + r);
                if pred(h) {
                    ballot |= 1 << r;
                }
                for (s, &x) in sum.iter_mut().zip(quad(h)) {
                    *s = ((*s as u64 + x as u64) % KB_P as u64) as u32;
                }
                wsum = wsum.wrapping_add(input[4 * h]);
            }
            let full = if w == 32 { u32::MAX } else { (1 << w) - 1 };
            assert_eq!(t[0], ballot, "thread {g} width {w} ballot");
            assert_eq!(t[1], (ballot != 0) as u32, "thread {g} width {w} any");
            assert_eq!(t[2], (ballot == full) as u32, "thread {g} width {w} all");
            assert_eq!(&t[3..7], &sum, "thread {g} width {w} reduce (every lane)");
            assert_eq!(t[7], wsum, "thread {g} width {w} uint reduce");
            let ranks = (rank % w) | ((rank / w) << 8) | ((BLOCK / w) << 16) | (w << 24);
            assert_eq!(t[8], ranks, "thread {g} width {w} ranks");
            let in_tile = rank % w;
            let partner = input[4 * at(lane ^ 1)];
            let sub = (in_tile % 2)
                | ((in_tile / 2) << 8)
                | ((w / 2) << 16)
                | if partner == input[4 * g] { 0 } else { 1 << 31 };
            assert_eq!(t[9], sub, "thread {g} width {w} sub-tile");
        }
        let c = &o[WIDTHS.len() * PER_WIDTH..];
        let x = |h: usize| ((input[4 * h + 1] as u64) << 32) | input[4 * h + 2] as u64;
        for k in 0..8 {
            for (a, &arg) in ARGS.iter().enumerate() {
                let src = src_lane(k % 4, lane, arg, 32);
                let v = x(at(src));
                let i = (k * ARGS.len() + a) * 2;
                assert_eq!(
                    [c[i], c[i + 1]],
                    [(v >> 32) as u32, v as u32],
                    "thread {g} CUDA spelling {k} arg {arg}"
                );
            }
        }
        let vt = &c[8 * ARGS.len() * 2..];
        let ballot = (0..32).filter(|&l| pred(at(l))).fold(0u32, |m, l| m | (1 << l));
        assert_eq!(vt[0], ballot, "thread {g} __ballot_sync");
        assert_eq!(vt[1], if ballot != 0 { 3 } else { 0 }, "thread {g} __any");
        assert_eq!(vt[2], if ballot == u32::MAX { 3 } else { 0 }, "thread {g} __all");
        assert_eq!(vt[3], 0, "thread {g} __activemask");
    }
}

fn check_atomics(gpu: &Gpu) {
    const BLOCK: u32 = 256;
    const GROUPS: u32 = 4;
    let n = BLOCK * GROUPS;
    let mut u0 = [0u32; 16];
    u0[2] = u32::MAX;
    u0[5] = u32::MAX;
    u0[6] = 10_000;
    u0[8] = u32::MAX;
    let u = gpu.buffer(&u0);
    let s = gpu.buffer(&[i32::MIN, i32::MAX, 0, 0]);
    let groups = gpu.zeroed::<u32>(9 * GROUPS as usize);
    #[repr(C)]
    struct P {
        u: u64,
        s: u64,
        groups: u64,
    }
    run(
        gpu,
        &Launch::new("f3_atomics", &[&u, &s, &groups], GROUPS as u64, BLOCK as u64),
        &P { u: u.gpu_address(), s: s.gpu_address(), groups: groups.gpu_address() },
    );
    let gu = read::<u32>(&u, 16);
    let want_xor = (0..n).fold(0, |a, g| a ^ g);
    assert_eq!(gu[0], n, "atomicAdd");
    assert_eq!(gu[1], (n - 1) * 7, "atomicMax");
    assert_eq!(gu[2], 1000, "atomicMin");
    assert_eq!(gu[3], u32::MAX, "atomicOr");
    assert_eq!(gu[4], want_xor, "atomicXor");
    assert_eq!(gu[5], 0x8000_0000, "atomicAnd");
    assert_eq!(gu[6], 10_000 - 2 * n, "atomicSub");
    assert_eq!(gu[7], 3 * n, "atomicCAS loop");
    assert!(gu[8] < n, "atomicExch left {}", gu[8]);
    assert_eq!(gu[9], 0, "atomicCAS with a non-matching cmp must not store");
    assert_eq!(gu[10], 0, "atomicCAS must return the value found");
    let gs = read::<i32>(&s, 4);
    let sum: i32 = (0..n as i32).map(|g| g - 500).sum();
    assert_eq!(gs, [n as i32 - 1 - 500, -500, sum, -sum], "int atomics");
    let gg = read::<u32>(&groups, 9 * GROUPS as usize);
    let tg_xor = (0..BLOCK).fold(0, |a, t| a ^ t);
    let want = [
        BLOCK * (BLOCK - 1) / 2,
        BLOCK - 1,
        9,
        u32::MAX,
        tg_xor,
        0x8000_0000,
        0u32.wrapping_sub(BLOCK),
        BLOCK,
        77,
    ];
    for b in 0..GROUPS as usize {
        assert_eq!(&gg[9 * b..9 * b + 9], &want, "threadgroup atomics, group {b}");
    }
}

fn check_fault(gpu: &Gpu) {
    const N: u32 = 256;
    #[repr(C)]
    struct P {
        out: u64,
        n: u32,
        assert_thread: u32,
        trap_thread: u32,
        index_limit: u32,
        custom_thread: u32,
    }
    // (assert, trap, index limit, custom) and the fault word each launch must leave.
    let cases: [(u32, u32, u32, u32, u32); 6] = [
        (N, N, N, N, 0),
        (5, N, N, N, 1),
        (N, 7, N, N, 2),
        (N, N, 100, N, 4),
        (N, N, N, 9, 0x200),
        (3, 4, 10, 11, 0x207),
    ];
    // One word per launch, bound with an offset, as the runtime gives each launch its own word.
    let words = gpu.zeroed::<u32>(cases.len());
    for (k, &(assert_thread, trap_thread, index_limit, custom_thread, want)) in
        cases.iter().enumerate()
    {
        let out = gpu.zeroed::<u32>(N as usize);
        let p = P {
            out: out.gpu_address(),
            n: N,
            assert_thread,
            trap_thread,
            index_limit,
            custom_thread,
        };
        let extra = [(FAULT_BUFFER_INDEX, &words, 4 * k as u64)];
        let resident = [&out];
        let launch =
            Launch { extra: &extra, ..Launch::new("f3_fault", &resident, N as u64 / 64, 64) };
        run(gpu, &launch, &p);
        let w = read::<u32>(&words, cases.len());
        assert_eq!(w[k], want, "fault word of case {k}");
        assert!(w[k + 1..].iter().all(|&x| x == 0), "case {k} wrote a later launch's word");
        let got = read::<u32>(&out, N as usize);
        for g in 0..N {
            let mut r = if g == trap_thread { 0 } else { g };
            if g == assert_thread {
                r = u32::MAX;
            }
            let idx = if g < index_limit { g } else { index_limit - 1 };
            r = r.wrapping_add(idx << 16);
            assert_eq!(got[g as usize], r, "case {k} thread {g}");
        }
    }
}

fn check_ptrbox(gpu: &Gpu) {
    const N: usize = 1000;
    let mut rng = Rng(77);
    let data: Vec<Vec<u32>> = (0..3).map(|_| (0..N).map(|_| rng.next() as u32).collect()).collect();
    let targets: Vec<Buffer> = data.iter().map(|d| gpu.buffer(d)).collect();
    let addrs: Vec<u64> = targets.iter().map(|b| b.gpu_address()).collect();
    let table = gpu.buffer(&addrs);
    let addr_buf = gpu.buffer(&addrs);
    let out = gpu.zeroed::<u32>(N);
    let out_box = gpu.buffer(&[out.gpu_address()]);
    #[repr(C)]
    struct P {
        table: u64,
        addrs: u64,
        out_box: u64,
        n: u32,
    }
    let p = P {
        table: table.gpu_address(),
        addrs: addr_buf.gpu_address(),
        out_box: out_box.gpu_address(),
        n: N as u32,
    };
    let mut resident: Vec<&Buffer> = targets.iter().collect();
    resident.extend([&table, &addr_buf, &out_box, &out]);
    run(gpu, &Launch::new("f3_ptrbox", &resident, N.div_ceil(64) as u64, 64), &p);
    let got = read::<u32>(&out, N);
    for (g, &v) in got.iter().enumerate() {
        let mut acc = 0u32;
        for d in &data {
            acc = acc.wrapping_mul(31).wrapping_add(d[g]);
            acc = acc.wrapping_mul(7).wrapping_add(d[g]);
        }
        assert_eq!(v, acc, "f3_ptrbox element {g}");
    }
}

fn check_smem(gpu: &Gpu, block: u32) {
    const GROUPS: u32 = 8;
    let n = (block * GROUPS) as usize;
    let mut rng = Rng(block as u64);
    let input: Vec<u32> = (0..n).map(|_| rng.next() as u32).collect();
    let inb = gpu.buffer(&input);
    let out = gpu.zeroed::<u32>(2 * GROUPS as usize);
    #[repr(C)]
    struct P {
        input: u64,
        out: u64,
    }
    // One partial per 32-wide tile, rounded up to the 16-byte granularity Metal requires.
    let smem = ((block / 32 * 4) as u64).next_multiple_of(16);
    let resident = [&inb, &out];
    let launch = Launch { smem, ..Launch::new("f3_smem", &resident, GROUPS as u64, block as u64) };
    run(gpu, &launch, &P { input: inb.gpu_address(), out: out.gpu_address() });
    let got = read::<u32>(&out, 2 * GROUPS as usize);
    for b in 0..GROUPS as usize {
        let s = input[b * block as usize..(b + 1) * block as usize]
            .iter()
            .fold(0u32, |a, &x| a.wrapping_add(x));
        assert_eq!([got[2 * b], got[2 * b + 1]], [s, s], "f3_smem block {block} group {b}");
    }
}

fn check_fence(gpu: &Gpu) {
    const BLOCK: u32 = 64;
    const GROUPS: u32 = 4096;
    let n = (BLOCK * GROUPS) as usize;
    let mut rng = Rng(4096);
    let input: Vec<u32> = (0..n).map(|_| rng.next() as u32).collect();
    let want = input.iter().fold(0u32, |a, &x| a.wrapping_add(x));
    let inb = gpu.buffer(&input);
    let partials = gpu.zeroed::<u32>(GROUPS as usize);
    #[repr(C)]
    struct P {
        input: u64,
        partials: u64,
        counter: u64,
        out: u64,
    }
    for rep in 0..20 {
        let counter = gpu.zeroed::<u32>(1);
        let out = gpu.zeroed::<u32>(1);
        let p = P {
            input: inb.gpu_address(),
            partials: partials.gpu_address(),
            counter: counter.gpu_address(),
            out: out.gpu_address(),
        };
        let resident = [&inb, &partials, &counter, &out];
        run(gpu, &Launch::new("f3_fence", &resident, GROUPS as u64, BLOCK as u64), &p);
        assert_eq!(read::<u32>(&counter, 1)[0], GROUPS, "rep {rep}: tickets");
        assert_eq!(read::<u32>(&out, 1)[0], want, "rep {rep}: last-threadgroup sum");
    }
}

fn check_intrinsics(gpu: &Gpu) {
    let mut rng = Rng(13);
    let mut input: Vec<u64> = vec![
        0,
        1,
        u64::MAX,
        1 << 63,
        0x8000_0000,
        0xffff_ffff,
        0x1_0000_0000,
        0x7f00_0001,
        0xdead_beef_0000_0000,
        2,
    ];
    while input.len() < 512 {
        let v = rng.next();
        input.push(v >> (rng.next() % 64));
    }
    let n = input.len();
    let inb = gpu.buffer(&input);
    let out = gpu.zeroed::<u32>(13 * n);
    #[repr(C)]
    struct P {
        input: u64,
        out: u64,
    }
    run(
        gpu,
        &Launch::new("f3_intrinsics", &[&inb, &out], (n / 64) as u64, 64),
        &P { input: inb.gpu_address(), out: out.gpu_address() },
    );
    let got = read::<u32>(&out, 13 * n);
    for g in 0..n {
        let x = input[g];
        let y = input[g ^ 1];
        let (a, b) = (x as u32, y as u32);
        let ffs32 = if a == 0 { 0 } else { a.trailing_zeros() + 1 };
        let ffs64 = if x == 0 { 0 } else { x.trailing_zeros() + 1 };
        let h = ((x as u128 * y as u128) >> 64) as u64;
        let want = [
            a.count_ones(),
            x.count_ones(),
            a.leading_zeros(),
            x.leading_zeros(),
            a.reverse_bits(),
            (x.reverse_bits() >> 32) as u32,
            ffs32,
            ffs64,
            ((a as u64 * b as u64) >> 32) as u32,
            h as u32,
            (h >> 32) as u32,
            ((a as i32 as i64 * b as i32 as i64) >> 32) as u32,
            x.reverse_bits() as u32,
        ];
        assert_eq!(&got[13 * g..13 * g + 13], &want, "intrinsics of {x:#x}, {y:#x}");
    }
}

fn check_all(opt: &str) {
    let gpu = Gpu::new(opt);
    check_index(&gpu, (3, 2, 2), (8, 4, 2));
    check_index(&gpu, (5, 1, 1), (96, 1, 1));
    check_index(&gpu, (2, 3, 1), (12, 8, 1));
    check_index(&gpu, (1, 1, 1), (32, 32, 1));
    check_shuffle(&gpu);
    check_atomics(&gpu);
    check_fault(&gpu);
    check_ptrbox(&gpu);
    check_smem(&gpu, 256);
    check_smem(&gpu, 1024);
    check_fence(&gpu);
    check_intrinsics(&gpu);
}

#[test]
fn compat_layer_at_o2() {
    check_all("-O2");
}

#[test]
fn compat_layer_at_o0() {
    // With shader validation on, the AGX compiler service crashes
    // (XPC_ERROR_CONNECTION_INTERRUPTED) building any -O0 pipeline that has a device atomic, with
    // or without compat.h (macOS 27.2, M5; scratch/sp1/W1/F3/val-crash). The -O0 run is therefore
    // the unvalidated one.
    if std::env::var("MTL_SHADER_VALIDATION").is_ok_and(|v| v == "1") {
        eprintln!("compat_layer_at_o0: skipped under MTL_SHADER_VALIDATION=1 (AGX -O0 crash)");
        return;
    }
    check_all("-O0");
}

#[test]
fn compat_layer_at_oz() {
    check_all("-Oz");
}

#[test]
fn compat_layer_with_compiler_inlining() {
    check_all("inline");
}

/// The CUDA spellings that need a rewrite fail to compile, and the error names the replacement.
#[test]
fn cuda_spellings_that_need_a_rewrite_do_not_compile() {
    let cases = [
        ("__global__ void k() {}", "SP1_write_kernel_void_and_SP1_KERNEL_INDEX_ARGS"),
        ("__constant__ uint t[2] = {1, 2};", "SP1_write_a_program_scope_constant_array"),
        (
            "kernel void k(SP1_KERNEL_INDEX_ARGS) { __shared__ uint s[4]; s[0] = 1; }",
            "SP1_use_SP1_SHARED_ARRAY",
        ),
        ("__launch_bounds__(256) kernel void k() {}", "SP1_write_SP1_LAUNCH_BOUNDS"),
        ("__device__ __noinline__ uint f(uint x) { return x; }", "SP1_write_SP1_NOINLINE_FN"),
        ("SP1_FN void f() { __trap(); }", "SP1_write_SP1_TRAP_with_a_sp1_fault"),
        ("SP1_FN void f(uint x) { assert(x < 3); }", "SP1_write_SP1_ASSERT_with_a_sp1_fault"),
        // 64-bit atomics do not exist (PLAN 4.12).
        ("SP1_FN void f(device ulong* p) { atomicAdd(p, 1ul); }", "atomicAdd"),
        // Shuffled types are whole 32-bit words.
        ("SP1_FN ushort f(ushort x) { return __shfl_xor(x, 1u); }", "whole number of 32-bit words"),
        // A tile is a power of two of at most 32 threads.
        (
            "kernel void k(SP1_KERNEL_INDEX_ARGS) { const sp1::launch_ctx c = SP1_LAUNCH_CTX; \
             auto t = cg::tiled_partition<64>(cg::this_thread_block(c)); (void)t; }",
            "a tile is a power of two",
        ),
    ];
    let dir = out_dir("negative");
    for (i, (body, needle)) in cases.iter().enumerate() {
        let src = dir.join(format!("case{i}.metal"));
        std::fs::write(&src, format!("#include \"compat.h\"\nusing namespace metal;\n{body}\n"))
            .unwrap();
        let err = compile_air(&src, "-O2", &dir.join(format!("case{i}.air")))
            .expect_err(&format!("case {i} compiled: {body}"));
        assert!(err.contains(needle), "case {i}: the error does not name `{needle}`:\n{err}");
    }
    // The positive control: the same harness compiles a correct use.
    let ok = dir.join("ok.metal");
    std::fs::write(
        &ok,
        "#include \"compat.h\"\nusing namespace metal;\nstruct P { device uint* o; };\n\
         SP1_LAUNCH_BOUNDS(256) kernel void k(constant P& p [[buffer(0)]], SP1_FAULT_ARG, \
         SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) { const sp1::fault f = SP1_FAULT; \
         SP1_EXTERN_SHARED(uint, s); s[threadIdx.x] = 1; __syncthreads(); \
         if (!SP1_ASSERT(f, s[0] == 1)) { SP1_TRAP(f); return; } printf(\"x\"); p.o[0] = 1; }\n",
    )
    .unwrap();
    compile_air(&ok, "-O2", &dir.join("ok.air")).unwrap();
}
