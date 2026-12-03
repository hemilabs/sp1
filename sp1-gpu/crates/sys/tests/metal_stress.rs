//! T1: determinism stress of the Metal kernels (PLAN section 7 G-DET: "R17-shaped kernels run
//! 1,000x via `run_stress.sh` with 0 diffs and a positive control that must fail").
//!
//! Every stress case runs one kernel `SP1_STRESS_REPS` times (default 30) on fixed inputs and prints
//!
//! ```text
//! SP1AUDIT <family> <case>: k/n reps differ from rep 0, m/n differ from CPU
//! ```
//!
//! `k` or `m` above 0 is a P0 (a nondeterministic or wrong kernel); the test then fails. The
//! families are `smoke` (H0's library kernel), `fields` (F1's conformance kernels), `zerocheck`
//! (I3a's `pad_adj` interpreters, a private register file in a loop), `zerocheck_seq` (I3b's
//! zerocheck interpreter kernels, the same shape inside row and node loops), `x1` (X1's Poseidon2
//! KoalaBear-16 permutation and Merkle leaf/compress kernels, added by I1 for E-W1b-8: a 16-word
//! private state in non-unrolled loops), `g16h` (B3's BN254 computeH kernels: fused NTT passes over
//! threadgroup memory, the power-table loop, the coset multiply, the quotient) and `control`:
//! - `control race`: a kernel whose output depends on GPU scheduling (an atomic ticket per thread).
//!   The driver must see k > 0 for it, or it could not see a nondeterministic kernel either; the
//!   test fails if k = 0.
//! - `control r17-repro`: risc0's R17 reproducer (`tools/metal/controls/ctl_r17_repro.metal`).
//!   It reports whether the Apple GPU private-array defect is present on this machine and
//!   toolchain (k = n so far on risc0's M5 Max runs); `r17-index-init` is its correct control,
//!   which must be 0.
//!
//! `run_stress.sh` runs these with `--ignored`. `SP1_STRESS_LIB_DIR=<dir>` loads
//! `<dir>/{kernels,tests,controls}.metallib` (built by `tools/metal/build_variant.sh` at -O0/-Oz or a
//! compiler-inlining setting) instead of the embedded library and the libraries this test builds
//! with the production flags. `SP1_STRESS_N` sets the element count (default 2^20). Run under
//! `gpu-run --light` (about 60 MiB of GPU memory at the default size).
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use build_metal::{MacosMin, MetalBuild, MetalToolchain};
use metal::{Buffer, CommandQueue, Device, Library, MTLResourceOptions, MTLResourceUsage, MTLSize};
use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use slop_symmetric::{
    CryptographicHasher, PaddingFreeSponge, Permutation, PseudoCompressionFunction,
    TruncatedPermutation,
};
use sp1_gpu_sys::metal::{METALLIB, METAL_MACOS_MIN};
use sp1_primitives::{poseidon2_init, SP1ExtensionField, SP1Field, SP1Perm};

type F = SP1Field;
type EF = SP1ExtensionField;

const P: u64 = 0x7f00_0001;
/// The largest `currentAllocatedSize` of the device seen at a dispatch (G-MEM record).
static PEAK_ALLOCATED: AtomicU64 = AtomicU64::new(0);

fn report_memory(family: &str) {
    println!(
        "SP1AUDIT-MEM {family}: peak device currentAllocatedSize {:.1} MiB",
        PEAK_ALLOCATED.load(Ordering::Relaxed) as f64 / (1 << 20) as f64
    );
}

fn env_or(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn reps() -> usize {
    env_or("SP1_STRESS_REPS", 30).max(2)
}

fn elements() -> usize {
    env_or("SP1_STRESS_N", 1 << 20).max(1)
}

// ---- The comparison driver ----

/// Result of one stress case.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    reps: usize,
    /// Reps whose output differs from rep 0's.
    differ_rep0: usize,
    /// Reps whose output differs from the CPU reference (0 without one).
    differ_cpu: usize,
    /// (rep, word index) of the first difference from rep 0.
    first: Option<(usize, usize)>,
}

/// Runs `run` `reps` times and compares every output with rep 0 and with `cpu`.
fn compare(reps: usize, mut run: impl FnMut() -> Vec<u32>, cpu: Option<&[u32]>) -> Outcome {
    let rep0 = run();
    let differs = |a: &[u32], b: &[u32]| {
        a.len() != b.len() || a.iter().zip(b).position(|(x, y)| x != y).is_some()
    };
    let mut out = Outcome { reps, differ_rep0: 0, differ_cpu: 0, first: None };
    if cpu.is_some_and(|c| differs(&rep0, c)) {
        out.differ_cpu += 1;
    }
    for rep in 1..reps {
        let got = run();
        if differs(&got, &rep0) {
            out.differ_rep0 += 1;
            if out.first.is_none() {
                let i = got.iter().zip(&rep0).position(|(x, y)| x != y).unwrap_or(got.len());
                out.first = Some((rep, i));
            }
        }
        if cpu.is_some_and(|c| differs(&got, c)) {
            out.differ_cpu += 1;
        }
    }
    out
}

fn report(family: &str, case: &str, o: &Outcome) {
    println!(
        "SP1AUDIT {family} {case}: {}/{} reps differ from rep 0, {}/{} differ from CPU{}",
        o.differ_rep0,
        o.reps,
        o.differ_cpu,
        o.reps,
        o.first.map(|(r, i)| format!(" (first: rep {r}, word {i})")).unwrap_or_default()
    );
}

/// A stress case that must be deterministic and equal to the CPU.
fn must_be_exact(family: &str, case: &str, o: &Outcome) {
    report(family, case, o);
    assert_eq!((o.differ_rep0, o.differ_cpu), (0, 0), "{family} {case}: {o:?}");
}

#[test]
fn compare_counts_differences() {
    let mut i = 0u32;
    let o = compare(
        5,
        || {
            i += 1;
            vec![1, if i == 3 { 9 } else { 2 }]
        },
        Some(&[1, 2]),
    );
    assert_eq!(o, Outcome { reps: 5, differ_rep0: 1, differ_cpu: 1, first: Some((2, 1)) });
    let o = compare(3, || vec![7], None);
    assert_eq!(o, Outcome { reps: 3, differ_rep0: 0, differ_cpu: 0, first: None });
    let o = compare(3, || vec![7], Some(&[7, 7]));
    assert_eq!(o.differ_cpu, 3, "a length difference counts");
}

// ---- GPU plumbing ----

struct Gpu {
    device: Device,
    queue: CommandQueue,
    kernels: Library,
    tests: Library,
    controls: Library,
}

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn build_library(name: &str, kernels_dir: PathBuf) -> PathBuf {
    let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
    let toolchain = MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain");
    let build = MetalBuild {
        crate_dir: crate_dir(),
        kernels_dir,
        include_dirs: vec![crate_dir().join("metal/include")],
        out_dir: Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("metal_stress_{name}")),
        cache_dir: None,
        macos_min: MacosMin::parse(Some(METAL_MACOS_MIN)).unwrap(),
        debug_sources: false,
        jobs: Some(2),
    };
    let built = build.build(&toolchain).unwrap_or_else(|e| panic!("{name}: {e}"));
    eprintln!(
        "stress library {name} built ({:?}, key {}, {} inputs, record {})",
        built.origin,
        built.key,
        built.inputs.len(),
        built.buildinfo.display()
    );
    built.metallib
}

fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let device = Device::system_default().expect("no Metal device");
        let dir = std::env::var_os("SP1_STRESS_LIB_DIR").map(PathBuf::from);
        let load = |name: &str, build: &dyn Fn() -> PathBuf| {
            let path =
                dir.as_ref().map(|d| d.join(format!("{name}.metallib"))).unwrap_or_else(build);
            eprintln!("stress library {name}: {}", path.display());
            device
                .new_library_with_file(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        };
        let kernels = match &dir {
            Some(_) => load("kernels", &|| unreachable!()),
            None => {
                eprintln!("stress library kernels: the embedded sp1_gpu.metallib");
                device.new_library_with_data(METALLIB).expect("embedded metallib")
            }
        };
        let tests = load("tests", &|| build_library("tests", crate_dir().join("metal/tests")));
        let controls = load("controls", &|| {
            build_library("controls", crate_dir().join("../../tools/metal/controls"))
        });
        let queue = device.new_command_queue();
        Gpu { device, queue, kernels, tests, controls }
    })
}

fn buffer<T: Copy>(data: &[T]) -> Buffer {
    let bytes = std::mem::size_of_val(data).max(4) as u64;
    gpu().device.new_buffer_with_data(
        data.as_ptr().cast(),
        bytes,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Dispatches `name` from `lib` over `threads` threads (256 per threadgroup) with `buffers` at
/// indices 0.., `bytes` (if any) set at the next index, after `before` ran; returns `out_words`
/// words of buffer `out`.
fn dispatch(
    lib: &Library,
    name: &str,
    buffers: &[&Buffer],
    bytes: Option<&[u32]>,
    threads: usize,
    out: &Buffer,
    out_words: usize,
) -> Vec<u32> {
    let g = gpu();
    let f = lib.get_function(name, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    let pso = g.device.new_compute_pipeline_state_with_function(&f).unwrap();
    // Poison the output, so a skipped write cannot look like a repeatable result.
    // SAFETY: shared storage, no command buffer uses `out` at this point.
    unsafe { std::ptr::write_bytes(out.contents() as *mut u32, 0xa5, out_words) };
    PEAK_ALLOCATED.fetch_max(g.device.current_allocated_size(), Ordering::Relaxed);
    let cb = g.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    for (i, b) in buffers.iter().enumerate() {
        enc.set_buffer(i as u64, Some(b), 0);
    }
    if let Some(w) = bytes {
        enc.set_bytes(buffers.len() as u64, std::mem::size_of_val(w) as u64, w.as_ptr().cast());
    }
    let groups = (threads as u64).div_ceil(256).max(1);
    enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(256, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{name}");
    // SAFETY: the command buffer completed; `out` holds at least `out_words` u32 values.
    unsafe { std::slice::from_raw_parts(out.contents() as *const u32, out_words) }.to_vec()
}

/// splitmix64 (fixed inputs).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn felt_word(&mut self) -> u32 {
        (self.next() % P) as u32
    }
}

// ---- Families ----

/// `control`: the positive controls. See the module docs.
#[test]
#[ignore = "GPU stress; run_stress.sh runs it"]
fn stress_control() {
    let g = gpu();
    let n = elements();
    let reps = reps();
    // The race: a fresh counter each rep, one ticket per thread.
    let counter = buffer(&[0u32]);
    let out = buffer(&vec![0u32; n]);
    let prm = [n as u32, 0, 0, 0];
    let o = compare(
        reps,
        || {
            // SAFETY: shared storage, the previous command buffer has completed.
            unsafe { *(counter.contents() as *mut u32) = 0 };
            dispatch(&g.controls, "t1_ticket_race", &[&counter, &out], Some(&prm), n, &out, n)
        },
        None,
    );
    report("control", "race", &o);
    assert!(
        o.differ_rep0 > 0,
        "the positive control did not differ in {reps} reps: the driver cannot see nondeterminism"
    );
    // R17: risc0's defect reproducer and its index-init control (codes are 0 when correct).
    let stride = 4u32;
    let scratch = buffer(&vec![0u32; n * stride as usize]);
    let prm = [n as u32, 0, stride, 0];
    let zeros = vec![0u32; n];
    for (case, kernel) in [("r17-repro", "t1_r17_repro"), ("r17-index-init", "t1_r17_index_init")] {
        let o = compare(
            reps,
            || dispatch(&g.controls, kernel, &[&scratch, &out], Some(&prm), n, &out, n),
            Some(&zeros),
        );
        report("control", case, &o);
        if case == "r17-repro" {
            println!(
                "SP1AUDIT control r17-defect: {} (the reproducer was wrong in {}/{reps} dispatches)",
                if o.differ_cpu > 0 { "present" } else { "not seen" },
                o.differ_cpu
            );
        } else {
            assert_eq!(
                (o.differ_rep0, o.differ_cpu),
                (0, 0),
                "the index-init control must be correct"
            );
        }
    }
    report_memory("control");
}

/// `smoke`: H0's `sp1_h0_smoke` from the kernel library.
#[test]
#[ignore = "GPU stress; run_stress.sh runs it"]
fn stress_smoke() {
    let g = gpu();
    let n = elements();
    let seed = 0x5eed_1234u32;
    let out = buffer(&vec![0u32; n]);
    let (nb, sb) = (buffer(&[n as u32]), buffer(&[seed]));
    let cpu: Vec<u32> =
        (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(seed)).collect();
    let o = compare(
        reps(),
        || dispatch(&g.kernels, "sp1_h0_smoke", &[&out, &nb, &sb], None, n, &out, n),
        Some(&cpu),
    );
    must_be_exact("smoke", "sp1_h0_smoke", &o);
    report_memory("smoke");
}

fn r_inv() -> u64 {
    // 2^-32 mod P by Fermat.
    let (mut acc, mut base, mut e) = (1u64, (1u64 << 32) % P, P - 2);
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * base % P;
        }
        base = base * base % P;
        e >>= 1;
    }
    acc
}

fn felt(raw: u32, rinv: u64) -> F {
    F::from_canonical_u32((raw as u64 * rinv % P) as u32)
}

fn word(x: F) -> u32 {
    (((x.as_canonical_u32() as u64) << 32) % P) as u32
}

fn ext(raw: &[u32], rinv: u64) -> EF {
    EF::from_base_slice(&[
        felt(raw[0], rinv),
        felt(raw[1], rinv),
        felt(raw[2], rinv),
        felt(raw[3], rinv),
    ])
}

fn ext_words(x: EF) -> [u32; 4] {
    let c: &[F] = x.as_base_slice();
    [word(c[0]), word(c[1]), word(c[2]), word(c[3])]
}

/// `fields`: F1's conformance kernels (buffers a, b, out, aux, n) against Plonky3. The inverse
/// kernels run square-and-multiply loops on private aggregates: the R17-suspect shape of F1.
#[test]
#[ignore = "GPU stress; run_stress.sh runs it"]
fn stress_fields() {
    let g = gpu();
    let n = elements();
    let rinv = r_inv();
    let mut rng = Rng(0x7131);
    let a: Vec<u32> = (0..4 * n).map(|_| rng.felt_word()).collect();
    let b: Vec<u32> = (0..4 * n).map(|_| rng.felt_word()).collect();
    let aux = buffer(&vec![0u32; n]);
    let (ba, bb) = (buffer(&a), buffer(&b));
    let out = buffer(&vec![0u32; 4 * n]);
    let nn = [n as u32];
    let base = |op: fn(F, F) -> F| -> Vec<u32> {
        (0..n).map(|i| word(op(felt(a[i], rinv), felt(b[i], rinv)))).collect()
    };
    let exts = |op: fn(EF, EF) -> EF| -> Vec<u32> {
        (0..n)
            .flat_map(|i| {
                ext_words(op(ext(&a[4 * i..4 * i + 4], rinv), ext(&b[4 * i..4 * i + 4], rinv)))
            })
            .collect()
    };
    let cases: [(&str, usize, Vec<u32>); 4] = [
        ("f1_kb_mul", 1, base(|x, y| x * y)),
        ("f1_kb_inv", 1, base(|x, _| x.try_inverse().unwrap_or(F::zero()))),
        ("f1_ext_mul", 4, exts(|x, y| x * y)),
        ("f1_ext_inv", 4, exts(|x, _| x.try_inverse().unwrap_or(EF::zero()))),
    ];
    for (kernel, width, cpu) in cases {
        let o = compare(
            reps(),
            || dispatch(&g.tests, kernel, &[&ba, &bb, &out, &aux], Some(&nn), n, &out, width * n),
            Some(&cpu),
        );
        must_be_exact("fields", kernel, &o);
    }
    report_memory("fields");
}

/// Dispatches `name` from `lib` with `params` as `constant P& p [[buffer(0)]]` (PLAN 3.3: device
/// pointers inside are `gpuAddress`es, so every buffer they reach is made resident with
/// `use_resource`) and a fault word at buffer 30, over `threads` threads in groups of `group`.
/// The caller prepares (and poisons) the buffers; returns nothing.
fn dispatch_params(
    lib: &Library,
    name: &str,
    params: &[u8],
    resident: &[&Buffer],
    threads: usize,
    group: usize,
) {
    let g = gpu();
    let f = lib.get_function(name, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    let pso = g.device.new_compute_pipeline_state_with_function(&f).unwrap();
    let fault = buffer(&[0u32]);
    PEAK_ALLOCATED.fetch_max(g.device.current_allocated_size(), Ordering::Relaxed);
    let cb = g.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_bytes(0, params.len() as u64, params.as_ptr().cast());
    enc.set_buffer(30, Some(&fault), 0);
    for b in resident {
        enc.use_resource(b, MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
    let groups = (threads as u64).div_ceil(group as u64).max(1);
    enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(group as u64, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{name}");
    // SAFETY: the command buffer completed.
    let fw = unsafe { *(fault.contents() as *const u32) };
    assert_eq!(fw, 0, "{name}: fault word {fw:#x}");
}

/// A buffer's words (shared storage; no command buffer in flight).
fn words(b: &Buffer, n: usize) -> Vec<u32> {
    // SAFETY: shared storage holding at least `n` words; the last command buffer completed.
    unsafe { std::slice::from_raw_parts(b.contents() as *const u32, n) }.to_vec()
}

/// Overwrites the first `data.len()` words of `b` (shared storage, nothing in flight).
fn write_words(b: &Buffer, data: &[u32]) {
    // SAFETY: shared storage holding at least data.len() words; no command buffer uses it.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.contents() as *mut u32, data.len()) };
}

/// `MerkleTreeHasherRaw<SP1Field>` (merkle_tree/src/hasher.rs, 32 bytes): the KoalaBear kernels
/// read none of it (X1 note); dangling pointers and the Montgomery one, as the Rust caller.
fn kb_hasher_bytes() -> Vec<u8> {
    let mut v = Vec::with_capacity(32);
    for _ in 0..3 {
        v.extend_from_slice(&8u64.to_le_bytes());
    }
    v.extend_from_slice(&word(F::one()).to_le_bytes());
    v.extend_from_slice(&[0u8; 4]);
    v
}

fn x1_perm() -> &'static SP1Perm {
    static PERM: OnceLock<SP1Perm> = OnceLock::new();
    PERM.get_or_init(poseidon2_init)
}

/// `x1`: X1's Poseidon2 KoalaBear-16 kernels (E-W1b-8: X1 ran 20x20 commits but no stress
/// family, although its kernels keep a 16-word private state in non-unrolled loops, the R17
/// shape). Cases: the test library's one-thread and quad permutations (`x1_permute`,
/// `x1_permute_quad`, X1's conformance kernels) and the production library's leaf hash and
/// one-thread-per-node layer compression (`leaf_hash_merkle_tree_koala_bear_16_kernel`,
/// `compress_merkle_tree_koala_bear_16_kernel`, packed parameters as the runtime binds them).
/// Every rep is compared with rep 0 and with Plonky3 (permutation, `PaddingFreeSponge`,
/// `TruncatedPermutation`). Sizes follow `SP1_STRESS_N` (default 2^20 words: 2^16 states, a
/// 33-column leaf matrix of 2^14 rows, a compression layer of 2^14 nodes).
#[test]
#[ignore = "GPU stress; run_stress.sh runs it"]
fn stress_x1() {
    const WIDTH: usize = 16;
    let g = gpu();
    let n = elements();
    let rinv = r_inv();
    let mut rng = Rng(0x5831_5354);
    let states = (n / WIDTH).max(1);
    let input: Vec<u32> = (0..states * WIDTH).map(|_| rng.felt_word()).collect();
    let cpu_perm: Vec<u32> = input
        .chunks(WIDTH)
        .flat_map(|st| {
            let mut s: [F; WIDTH] = std::array::from_fn(|i| felt(st[i], rinv));
            x1_perm().permute_mut(&mut s);
            s.map(word)
        })
        .collect();
    let bin = buffer(&input);
    let out = buffer(&vec![0u32; states * WIDTH]);
    let cnt = [states as u32];
    let o = compare(
        reps(),
        || {
            dispatch(
                &g.tests,
                "x1_permute",
                &[&bin, &out],
                Some(&cnt),
                states,
                &out,
                states * WIDTH,
            )
        },
        Some(&cpu_perm),
    );
    must_be_exact("x1", "x1_permute", &o);
    let o = compare(
        reps(),
        || {
            dispatch(
                &g.tests,
                "x1_permute_quad",
                &[&bin, &out],
                Some(&cnt),
                4 * states,
                &out,
                states * WIDTH,
            )
        },
        Some(&cpu_perm),
    );
    must_be_exact("x1", "x1_permute_quad", &o);

    // Leaf hash: a column-major 33 x 2^h matrix (33 crosses the sponge rate of 8 four times).
    let cols = 33usize;
    let h = ((n / cols).max(2).ilog2() as usize).max(1);
    let rows = 1usize << h;
    let matrix: Vec<u32> = (0..cols * rows).map(|_| rng.felt_word()).collect();
    let sponge = PaddingFreeSponge::<SP1Perm, WIDTH, 8, 8>::new(x1_perm().clone());
    let leaves: Vec<u32> = (0..rows)
        .flat_map(|r| {
            sponge.hash_iter((0..cols).map(|c| felt(matrix[c * rows + r], rinv))).map(word)
        })
        .collect();
    let nodes = 2 * rows - 1;
    let bm = buffer(&matrix);
    let digests = buffer(&vec![0u32; nodes * 8]);
    let mut prm = kb_hasher_bytes();
    for v in [bm.gpu_address(), digests.gpu_address(), cols as u64, h as u64] {
        prm.extend_from_slice(&v.to_le_bytes());
    }
    let poison = vec![0xa5a5_a5a5u32; nodes * 8];
    let o = compare(
        reps(),
        || {
            write_words(&digests, &poison);
            dispatch_params(
                &g.kernels,
                "leaf_hash_merkle_tree_koala_bear_16_kernel",
                &prm,
                &[&bm, &digests],
                rows,
                256,
            );
            words(&digests, nodes * 8)[(rows - 1) * 8..].to_vec()
        },
        Some(&leaves),
    );
    must_be_exact("x1", "leaf_hash_merkle_tree_koala_bear_16_kernel", &o);

    // One layer of compression: the parents (layer h - 1) of the leaves above, one thread per
    // node in blocks of 128 (FAST_COMPRESS_BLOCK), the children rewritten before every rep.
    let compressor = TruncatedPermutation::<SP1Perm, 2, 8, WIDTH>::new(x1_perm().clone());
    let digest = |i: usize| -> [F; 8] { std::array::from_fn(|k| felt(leaves[8 * i + k], rinv)) };
    let parents = rows / 2;
    let cpu_parents: Vec<u32> = (0..parents)
        .flat_map(|j| compressor.compress([digest(2 * j), digest(2 * j + 1)]).map(word))
        .collect();
    let mut tree = vec![0xa5a5_a5a5u32; nodes * 8];
    tree[(rows - 1) * 8..].copy_from_slice(&leaves);
    let mut prm = kb_hasher_bytes();
    for v in [digests.gpu_address(), (h - 1) as u64] {
        prm.extend_from_slice(&v.to_le_bytes());
    }
    let o = compare(
        reps(),
        || {
            write_words(&digests, &tree);
            dispatch_params(
                &g.kernels,
                "compress_merkle_tree_koala_bear_16_kernel",
                &prm,
                &[&digests],
                parents,
                128,
            );
            words(&digests, nodes * 8)[(parents - 1) * 8..(2 * parents - 1) * 8].to_vec()
        },
        Some(&cpu_parents),
    );
    must_be_exact("x1", "compress_merkle_tree_koala_bear_16_kernel", &o);
    report_memory("x1");
}

/// A short run of every family (3 reps, 2^16 elements) in the normal test suite, so the driver and
/// the libraries keep working between stress runs; the positive control must still be seen.
#[test]
fn stress_quick() {
    let g = gpu();
    let n = 1 << 16;
    let counter = buffer(&[0u32]);
    let out = buffer(&vec![0u32; n]);
    let prm = [n as u32, 0, 0, 0];
    // Up to 20 reps for the race, stopping at the first difference.
    let mut seen = false;
    let mut first: Option<Vec<u32>> = None;
    for _ in 0..20 {
        // SAFETY: shared storage, no command buffer in flight.
        unsafe { *(counter.contents() as *mut u32) = 0 };
        let got =
            dispatch(&g.controls, "t1_ticket_race", &[&counter, &out], Some(&prm), n, &out, n);
        let mut sorted = got.clone();
        sorted.sort_unstable();
        assert!(
            sorted.iter().enumerate().all(|(i, &v)| v == i as u32),
            "tickets are a permutation"
        );
        match &first {
            None => first = Some(got),
            Some(f) if *f != got => {
                seen = true;
                break;
            }
            Some(_) => {}
        }
    }
    assert!(seen, "the ticket race gave the same order 20 times");
    let (nb, sb) = (buffer(&[n as u32]), buffer(&[7u32]));
    let cpu: Vec<u32> =
        (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(7)).collect();
    let o = compare(
        3,
        || dispatch(&g.kernels, "sp1_h0_smoke", &[&out, &nb, &sb], None, n, &out, n),
        Some(&cpu),
    );
    must_be_exact("quick", "sp1_h0_smoke", &o);
}

// ---- zerocheck (I3a): the pad_adj bytecode interpreters ----

/// The `pad_adj` tiers of `zerocheck_aux.metal`: a runtime-indexed private register file
/// (`felt_t regs[MAX_REGS]`) in the interpreter loop, the R17 shape.
const PAD_ADJ_TIERS: [(u32, &str); 6] = [
    (32, "zerocheck_pad_adj_32_kernel"),
    (64, "zerocheck_pad_adj_64_kernel"),
    (128, "zerocheck_pad_adj_128_kernel"),
    (256, "zerocheck_pad_adj_256_kernel"),
    (512, "zerocheck_pad_adj_512_kernel"),
    (1024, "zerocheck_pad_adj_1024_kernel"),
];

/// Random chunks for one tier: the device `ChunkStatic` table (14 words each, `ChunkStaticC`), the
/// buffers it points into, and the CPU result words (4 per chunk).
struct PadAdjInputs {
    statics: Buffer,
    buffers: Vec<Buffer>,
    public_values: Buffer,
    alphas: Buffer,
    cpu: Vec<u32>,
}

fn pad_adj_inputs(n_chunks: usize, n_instrs: usize, max_reg: u32, seed: u64) -> PadAdjInputs {
    let rinv = r_inv();
    let mut rng = Rng(seed);
    let consts: Vec<u32> = (0..64).map(|_| rng.felt_word()).collect();
    let pv: Vec<u32> = (0..16).map(|_| rng.felt_word()).collect();
    let publics: Vec<u32> = (0..16).map(|_| (rng.next() % 16) as u32).collect();
    let alphas: Vec<u32> = (0..4 * 128).map(|_| rng.felt_word()).collect();
    let (mut instrs, mut pos, mut alpha_idx) = (Vec::new(), Vec::new(), Vec::new());
    let mut chunks = Vec::new();
    let mut cpu = Vec::with_capacity(4 * n_chunks);
    for _ in 0..n_chunks {
        let (i0, a0) = (instrs.len(), pos.len());
        let offset = (rng.next() % 64) as u32;
        let mut regs = vec![F::zero(); max_reg as usize];
        let mut written: Vec<u32> = Vec::new();
        let mut acc = EF::zero();
        for i in 0..n_instrs {
            let op = if written.len() < 2 { rng.next() % 3 } else { rng.next() % 8 } as u32;
            let reg = |rng: &mut Rng| written[(rng.next() % written.len() as u64) as usize];
            let (a, b) = match op {
                0 => (0, 0),
                1 => ((rng.next() % 64) as u32, 0),
                2 => ((rng.next() % 16) as u32, 0),
                6 => (reg(&mut rng), 0),
                7 => (reg(&mut rng), (rng.next() % 64) as u32),
                _ => (reg(&mut rng), reg(&mut rng)),
            };
            let out = (rng.next() % u64::from(max_reg)) as u32;
            let (ra, rb) = (regs[(a % max_reg) as usize], regs[(b % max_reg) as usize]);
            let x = match op {
                0 => F::zero(),
                1 => felt(consts[a as usize], rinv),
                2 => felt(pv[publics[a as usize] as usize], rinv),
                3 => ra + rb,
                4 => ra - rb,
                5 => ra * rb,
                6 => F::zero() - ra,
                _ => ra * felt(consts[b as usize], rinv),
            };
            regs[out as usize] = x;
            if !written.contains(&out) {
                written.push(out);
            }
            instrs.push(
                u64::from(op)
                    | (rng.next() % 8) << 8
                    | u64::from(out) << 16
                    | u64::from(a) << 32
                    | u64::from(b) << 48,
            );
            for _ in 0..[0, 0, 1, 2][(rng.next() % 4) as usize] {
                let k = (rng.next() % 64) as u32;
                pos.push(i as u16);
                alpha_idx.push(k);
                let o = 4 * (offset + k) as usize;
                acc += ext(&alphas[o..o + 4], rinv) * x;
            }
        }
        cpu.extend(ext_words(acc));
        chunks.push((i0, a0, instrs.len() - i0, pos.len() - a0, offset));
    }
    let (bi, bc, bp) = (buffer(&instrs), buffer(&consts), buffer(&publics));
    let (bpos, bal) = (buffer(&pos), buffer(&alpha_idx));
    let mut statics = Vec::with_capacity(14 * n_chunks);
    for (c, &(i0, a0, ni, na, offset)) in chunks.iter().enumerate() {
        statics.extend([
            bi.gpu_address() + 8 * i0 as u64,
            0,
            bc.gpu_address(),
            bp.gpu_address(),
            bpos.gpu_address() + 2 * a0 as u64,
            bal.gpu_address() + 4 * a0 as u64,
            ni as u64 | (na as u64) << 32,
            c as u64,
            u64::from(offset) << 32,
            0,
            0,
            0,
            0,
            // `inf` (hemilabs/sp1 #22): null, never read on Metal.
            0,
        ]);
    }
    PadAdjInputs {
        statics: buffer(&statics),
        buffers: vec![bi, bc, bp, bpos, bal],
        public_values: buffer(&pv),
        alphas: buffer(&alphas),
        cpu,
    }
}

/// Dispatches a `pad_adj` tier the way the runtime does: the parameters (`PadAdjParams`, device
/// pointers as gpuAddress) by `set_bytes` at buffer 0, the fault word at buffer 30, and every
/// buffer reached through a pointer made resident with `use_resource`. Returns the output words;
/// asserts the fault word is 0.
fn dispatch_pad_adj(
    lib: &Library,
    name: &str,
    inp: &PadAdjInputs,
    n: usize,
    out: &Buffer,
) -> Vec<u32> {
    let g = gpu();
    let f = lib.get_function(name, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    let pso = g.device.new_compute_pipeline_state_with_function(&f).unwrap();
    // SAFETY: shared storage, no command buffer uses `out` at this point.
    unsafe { std::ptr::write_bytes(out.contents() as *mut u32, 0xa5, 4 * n) };
    let fault = buffer(&[0u32; 4]);
    PEAK_ALLOCATED.fetch_max(g.device.current_allocated_size(), Ordering::Relaxed);
    let params: [u64; 5] = [
        inp.statics.gpu_address(),
        n as u64,
        inp.public_values.gpu_address(),
        inp.alphas.gpu_address(),
        out.gpu_address(),
    ];
    let cb = g.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_bytes(0, std::mem::size_of_val(&params) as u64, params.as_ptr().cast());
    enc.set_buffer(30, Some(&fault), 0);
    let read = metal::MTLResourceUsage::Read;
    for b in inp.buffers.iter().chain([&inp.statics, &inp.public_values, &inp.alphas]) {
        enc.use_resource(b, read);
    }
    enc.use_resource(out, metal::MTLResourceUsage::Write);
    enc.dispatch_thread_groups(MTLSize::new(n.div_ceil(64) as u64, 1, 1), MTLSize::new(64, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{name}");
    // SAFETY: the command buffer completed.
    let word = unsafe { *(fault.contents() as *const u32) };
    assert_eq!(word, 0, "{name}: fault word {word:#x}");
    // SAFETY: `out` holds 4 n words.
    unsafe { std::slice::from_raw_parts(out.contents() as *const u32, 4 * n) }.to_vec()
}

fn zerocheck_family(n_chunks: usize, n_instrs: usize, reps: usize, family: &str) {
    let g = gpu();
    let out = buffer(&vec![0u32; 4 * n_chunks]);
    for (i, (max_reg, kernel)) in PAD_ADJ_TIERS.into_iter().enumerate() {
        let inp = pad_adj_inputs(n_chunks, n_instrs, max_reg, 0x13a0 + i as u64);
        let o = compare(
            reps,
            || dispatch_pad_adj(&g.kernels, kernel, &inp, n_chunks, &out),
            Some(&inp.cpu),
        );
        must_be_exact(family, kernel, &o);
    }
}

/// `zerocheck`: every `pad_adj` tier on `SP1_STRESS_N / 256` chunks of 256 instructions with
/// registers across the whole tier, against the CPU.
#[test]
#[ignore = "GPU stress; run_stress.sh runs it"]
fn stress_zerocheck() {
    zerocheck_family((elements() / 256).max(1), 256, reps(), "zerocheck");
    report_memory("zerocheck");
}

/// A short run of the `zerocheck` family (3 reps, 256 chunks) in the normal test suite.
#[test]
fn stress_zerocheck_quick() {
    zerocheck_family(256, 256, 3, "quick-zerocheck");
}

// ---- zerocheck_seq (I3b): the zerocheck DAG-bytecode interpreters ----

#[path = "support/zc_seq.rs"]
mod zc_seq;

/// The interpreter kernels of `zerocheck_seq.metal`: (name, max_reg, ext trace, bivariate). A
/// runtime-indexed private register file (`K regs[MAX_REGS]`) in the interpreter loop, inside the
/// row loop (and the node loop of the bivariate kernel): the R17 shape.
const ZC_SEQ_KERNELS: [(&str, u16, bool, bool); 9] = [
    ("zerocheck_fused_sequential_kb_32_kernel", 32, false, false),
    ("zerocheck_fused_sequential_kb_64_kernel", 64, false, false),
    ("zerocheck_fused_sequential_kb_128_kernel", 128, false, false),
    ("zerocheck_fused_sequential_ext_32_kernel", 32, true, false),
    ("zerocheck_fused_sequential_ext_64_kernel", 64, true, false),
    ("zerocheck_fused_sequential_ext_128_kernel", 128, true, false),
    ("zerocheck_fused_sequential_bivariate_kb_32_kernel", 32, false, true),
    ("zerocheck_fused_sequential_bivariate_kb_64_kernel", 64, false, true),
    ("zerocheck_fused_sequential_bivariate_kb_128_kernel", 128, false, true),
];

/// O3's node-vectorised bivariate kernels (tier 128): (name, G). Their register file is
/// `felt_t regs[MAX_REGS][G]`, runtime-indexed in the interpreter loop (the R17 shape), and they
/// run `12 / G` blocks per dispatch tile.
const ZC_SEQ_VEC_KERNELS: [(&str, usize); 2] = [
    ("zerocheck_fused_sequential_bivariate_vec2_kb_128_kernel", 2),
    ("zerocheck_fused_sequential_bivariate_vec4_kb_128_kernel", 4),
];

/// One case on the device: every buffer, the parameter words and the CPU result words.
struct ZcSeqInputs {
    buffers: Vec<Buffer>,
    params: Vec<u64>,
    n_out: usize,
    grid: usize,
    cpu: Vec<u32>,
}

/// The raw words of field values (the device representation is the Plonky3 one: Montgomery).
fn raw_words<T: Copy>(v: &[T]) -> Vec<u32> {
    let n = std::mem::size_of_val(v) / 4;
    // SAFETY: field elements are plain u32 words.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u32>(), n) }.to_vec()
}

fn zc_seq_inputs(scale: usize, max_reg: u16, ext: bool, bivariate: bool, seed: u64) -> ZcSeqInputs {
    let mut rng = zc_seq::Rng(seed);
    let s = scale as u32;
    let chips: Vec<zc_seq::ChipShape> =
        vec![(16, 4, 1024 * s), (40, 0, 256 * s), (3, 2, 66), (1, 0, 2), (0, 6, 30)];
    let shape = zc_seq::CaseShape {
        ext,
        bivariate,
        chips: &chips,
        chunks_per_chip: 2,
        n_instrs: 256,
        max_reg,
        // The Rust launcher's tiles: 256 threads x 4 rows (univariate) or x 1 quadruple.
        tile: if bivariate { 256 } else { 1024 },
        rest_point_dim: if bivariate { 8 + scale.ilog2() } else { 9 + scale.ilog2() },
    };
    let c = zc_seq::Case::random(&mut rng, &shape);
    let cpu = if bivariate { c.bivariate_model() } else { c.univariate_model() };
    let flat = zc_seq::Flat::new(&c.chunks);
    let tables = [
        buffer(&flat.instrs),
        buffer(&flat.leaves),
        buffer(&flat.consts),
        buffer(&flat.publics),
        buffer(&flat.assert_pos),
        buffer(&flat.assert_alphas),
    ];
    let statics =
        buffer(&flat.statics(&c.chunks, [0, 1, 2, 3, 4, 5].map(|i| tables[i].gpu_address())));
    let trace = if ext { buffer(&c.trace_ext) } else { buffer(&c.trace_felt) };
    let rest = [
        buffer(&c.dispatch),
        statics,
        buffer(&c.layouts),
        trace,
        buffer(&c.public_values),
        buffer(&c.alphas),
        buffer(&c.lagrange),
        buffer(&c.lambda),
        buffer(&c.gkr_powers),
    ];
    // FusedSeqParams / FusedBivParams: the pointers in order, then rest_point_dim (a u32 in an
    // 8-byte slot), then the output (appended by the dispatcher).
    let n_ptrs = if bivariate { 8 } else { 9 };
    let mut params: Vec<u64> = rest[..n_ptrs].iter().map(|b| b.gpu_address()).collect();
    params.push(u64::from(c.rest_point_dim));
    let grid = if bivariate { c.dispatch.len() } else { 3 * c.dispatch.len() };
    let mut buffers: Vec<Buffer> = tables.into_iter().collect();
    buffers.extend(rest);
    ZcSeqInputs { buffers, params, n_out: cpu.len(), grid, cpu: raw_words(&cpu) }
}

/// Dispatches an interpreter kernel the way the runtime does: parameters by `set_bytes` at buffer
/// 0, the fault word at buffer 30, one extension element of dynamic threadgroup memory per
/// SIMD-group, `use_resource` for every buffer reached through a pointer, block 256. Returns the
/// output words; asserts the fault word is 0.
fn dispatch_zc_seq(lib: &Library, name: &str, inp: &ZcSeqInputs, out: &Buffer) -> Vec<u32> {
    let g = gpu();
    let f = lib.get_function(name, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    let pso = g.device.new_compute_pipeline_state_with_function(&f).unwrap();
    assert!(pso.max_total_threads_per_threadgroup() >= 256, "{name}: max threads below 256");
    let words = 4 * inp.n_out;
    // SAFETY: shared storage, no command buffer uses `out` at this point.
    unsafe { std::ptr::write_bytes(out.contents() as *mut u32, 0xa5, words) };
    let fault = buffer(&[0u32; 4]);
    PEAK_ALLOCATED.fetch_max(g.device.current_allocated_size(), Ordering::Relaxed);
    let mut params = inp.params.clone();
    params.push(out.gpu_address());
    let cb = g.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_bytes(0, std::mem::size_of_val(params.as_slice()) as u64, params.as_ptr().cast());
    enc.set_buffer(30, Some(&fault), 0);
    enc.set_threadgroup_memory_length(0, 8 * 16);
    for b in &inp.buffers {
        enc.use_resource(b, metal::MTLResourceUsage::Read);
    }
    enc.use_resource(out, metal::MTLResourceUsage::Write);
    enc.dispatch_thread_groups(MTLSize::new(inp.grid as u64, 1, 1), MTLSize::new(256, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{name}");
    // SAFETY: the command buffer completed.
    let word = unsafe { *(fault.contents() as *const u32) };
    assert_eq!(word, 0, "{name}: fault word {word:#x}");
    // SAFETY: `out` holds `words` words.
    unsafe { std::slice::from_raw_parts(out.contents() as *const u32, words) }.to_vec()
}

fn zc_seq_family(scale: usize, reps: usize, family: &str) {
    let g = gpu();
    for (i, (kernel, max_reg, ext, bivariate)) in ZC_SEQ_KERNELS.into_iter().enumerate() {
        let inp = zc_seq_inputs(scale, max_reg, ext, bivariate, 0x13b0_5000 + i as u64);
        let out = buffer(&vec![0u32; 4 * inp.n_out]);
        let o = compare(reps, || dispatch_zc_seq(&g.kernels, kernel, &inp, &out), Some(&inp.cpu));
        must_be_exact(family, kernel, &o);
    }
    for (i, (kernel, nodes)) in ZC_SEQ_VEC_KERNELS.into_iter().enumerate() {
        let mut inp = zc_seq_inputs(scale, 128, false, true, 0x03b0_5000 + i as u64);
        inp.grid *= 12 / nodes;
        let out = buffer(&vec![0u32; 4 * inp.n_out]);
        let o = compare(reps, || dispatch_zc_seq(&g.kernels, kernel, &inp, &out), Some(&inp.cpu));
        must_be_exact(family, kernel, &o);
    }
}

/// `zerocheck_seq`: every interpreter kernel (3 tiers x kb/ext univariate, 3 tiers bivariate, and
/// O3's two node-vectorised bivariate kernels) on five chips (the tallest `SP1_STRESS_N / 1024`
/// rows, at least 1,024) with 256-instruction chunks whose registers span the tier, forwarding
/// flags and skipped stores, against the CPU.
#[test]
#[ignore = "GPU stress; run_stress.sh runs it"]
fn stress_zerocheck_seq() {
    zc_seq_family((elements() / (1 << 20)).max(1).next_power_of_two(), reps(), "zerocheck_seq");
    report_memory("zerocheck_seq");
}

/// A short run of the `zerocheck_seq` family (3 reps) in the normal test suite.
#[test]
fn stress_zerocheck_seq_quick() {
    zc_seq_family(1, 3, "quick-zerocheck_seq");
}

// ---- g16h (B3): gnark's computeH kernels over BN254 Fr (groth16_h.metal) ----

/// [`dispatch_params`] with `tg_bytes` of dynamic threadgroup memory at index 0.
fn dispatch_params_tg(
    lib: &Library,
    name: &str,
    params: &[u8],
    resident: &[&Buffer],
    groups: usize,
    group: usize,
    tg_bytes: usize,
) {
    let g = gpu();
    let f = lib.get_function(name, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    let pso = g.device.new_compute_pipeline_state_with_function(&f).unwrap();
    PEAK_ALLOCATED.fetch_max(g.device.current_allocated_size(), Ordering::Relaxed);
    let cb = g.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_bytes(0, params.len() as u64, params.as_ptr().cast());
    enc.set_threadgroup_memory_length(0, tg_bytes as u64);
    for b in resident {
        enc.use_resource(b, MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
    enc.dispatch_thread_groups(MTLSize::new(groups as u64, 1, 1), MTLSize::new(group as u64, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{name}");
}

mod g16h {
    use sp1_gpu_sys::metal::groth16_h::host_fr::{self, Fr};

    pub fn random(rng: &mut super::Rng, n: usize) -> Vec<Fr> {
        (0..n)
            .map(|_| [rng.next(), rng.next(), rng.next(), rng.next() & 0x2fff_ffff_ffff_ffff])
            .collect()
    }

    pub fn to_words(v: &[Fr]) -> Vec<u32> {
        v.iter().flat_map(host_fr::to_words).collect()
    }

    /// All lg levels of `ntt.metal`'s butterfly network over `x` with the table `tw` (n/2):
    /// ascending DIT, or descending DIF; `inverse` reads w^-j as -tw[n/2 - j].
    pub fn levels(x: &mut [Fr], tw: &[Fr], lg: u32, dif: bool, inverse: bool) {
        let half = x.len() / 2;
        let order: Vec<u32> = if dif { (0..lg).rev().collect() } else { (0..lg).collect() };
        for q in order {
            for i0 in 0..x.len() {
                if i0 & (1 << q) != 0 {
                    continue;
                }
                let i1 = i0 + (1 << q);
                let jj = (i0 & ((1 << q) - 1)) << (lg - 1 - q);
                let (u, v) = (x[i0], x[i1]);
                if jj == 0 {
                    x[i0] = host_fr::add(&u, &v);
                    x[i1] = host_fr::sub(&u, &v);
                    continue;
                }
                let t = tw[if inverse { half - jj } else { jj }];
                if !dif {
                    let vt = host_fr::mul(&v, &t);
                    let (s, d) = (host_fr::add(&u, &vt), host_fr::sub(&u, &vt));
                    (x[i0], x[i1]) = if inverse { (d, s) } else { (s, d) };
                } else {
                    x[i0] = host_fr::add(&u, &v);
                    let d = if inverse { host_fr::sub(&v, &u) } else { host_fr::sub(&u, &v) };
                    x[i1] = host_fr::mul(&d, &t);
                }
            }
        }
    }
}

fn g16h_family(lg: u32, reps: usize, family: &str) {
    use sp1_gpu_sys::metal::groth16_h::{host_fr, passes, FUSED_LOG, LG_LO};
    let k = &gpu().kernels;
    let n = 1usize << lg;
    let mut rng = Rng(0x4231_3648);
    let le = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let pad = 0u32;

    // g16h_powers: out[j] = c * base^j.
    let cb = g16h::random(&mut rng, 2);
    let (c, base) = (cb[0], cb[1]);
    let mut sq = Vec::new();
    let mut s = base;
    for _ in 0..32 {
        sq.extend(host_fr::to_words(&s));
        s = host_fr::sqr(&s);
    }
    let mut cpu = Vec::with_capacity(n);
    let mut acc = c;
    for _ in 0..n {
        cpu.push(acc);
        acc = host_fr::mul(&acc, &base);
    }
    let out = buffer(&vec![0u32; 8 * n]);
    let mut prm = le(&[out.gpu_address()]);
    prm.extend(le32(&[n as u32, pad]));
    prm.extend(le32(&host_fr::to_words(&c)));
    prm.extend(le32(&sq));
    let poison = vec![0xa5a5_a5a5u32; 8 * n];
    let o = compare(
        reps,
        || {
            write_words(&out, &poison);
            dispatch_params(k, "g16h_powers", &prm, &[&out], n, 256);
            words(&out, 8 * n)
        },
        Some(&g16h::to_words(&cpu)),
    );
    must_be_exact(family, "g16h_powers", &o);

    // g16h_ntt_fused: a whole transform (every pass of the fused schedule), DIT forward and DIF
    // inverse, on random data with a random table (the arithmetic is what is checked).
    let tw = g16h::random(&mut rng, (n / 2).max(1));
    let input = g16h::random(&mut rng, n);
    let twb = buffer(&g16h::to_words(&tw));
    let x = buffer(&vec![0u32; 8 * n]);
    for (dif, inverse, case) in
        [(false, false, "g16h_ntt_fused dit"), (true, true, "g16h_ntt_fused dif-inverse")]
    {
        let mut want = input.clone();
        g16h::levels(&mut want, &tw, lg, dif, inverse);
        let flags = u32::from(inverse) | (u32::from(dif) << 1);
        let mut ps = passes(lg, FUSED_LOG);
        if dif {
            ps.reverse();
        }
        let o = compare(
            reps,
            || {
                write_words(&x, &g16h::to_words(&input));
                for p in &ps {
                    let log_m = p.ns + p.cols;
                    let mut prm = le(&[x.gpu_address(), twb.gpu_address()]);
                    prm.extend(le32(&[lg, p.q0, p.ns, p.cols, flags, pad]));
                    dispatch_params_tg(
                        k,
                        "g16h_ntt_fused",
                        &prm,
                        &[&x, &twb],
                        n >> log_m,
                        1 << (log_m - 1),
                        32 << log_m,
                    );
                }
                words(&x, 8 * n)
            },
            Some(&g16h::to_words(&want)),
        );
        must_be_exact(family, case, &o);
    }

    // g16h_mul_powers (bit-reversed) and g16h_quotient.
    let lg_lo = lg.min(LG_LO);
    let lo = g16h::random(&mut rng, 1 << lg_lo);
    let hi = g16h::random(&mut rng, 1 << (lg - lg_lo));
    let want: Vec<_> = (0..n)
        .map(|i| {
            let kk = if lg == 0 { i } else { (i as u32).reverse_bits() as usize >> (32 - lg) };
            host_fr::mul(&input[i], &host_fr::mul(&lo[kk & ((1 << lg_lo) - 1)], &hi[kk >> lg_lo]))
        })
        .collect();
    let (lob, hib) = (buffer(&g16h::to_words(&lo)), buffer(&g16h::to_words(&hi)));
    let mut prm = le(&[x.gpu_address(), lob.gpu_address(), hib.gpu_address()]);
    prm.extend(le32(&[lg, lg_lo, 1, pad]));
    let o = compare(
        reps,
        || {
            write_words(&x, &g16h::to_words(&input));
            dispatch_params(k, "g16h_mul_powers", &prm, &[&x, &lob, &hib], n, 256);
            words(&x, 8 * n)
        },
        Some(&g16h::to_words(&want)),
    );
    must_be_exact(family, "g16h_mul_powers", &o);
    let (b, cc, den) =
        (g16h::random(&mut rng, n), g16h::random(&mut rng, n), g16h::random(&mut rng, 1)[0]);
    let want: Vec<_> = (0..n)
        .map(|i| host_fr::mul(&host_fr::sub(&host_fr::mul(&input[i], &b[i]), &cc[i]), &den))
        .collect();
    let (bb, cbuf) = (buffer(&g16h::to_words(&b)), buffer(&g16h::to_words(&cc)));
    let mut prm = le(&[x.gpu_address(), bb.gpu_address(), cbuf.gpu_address()]);
    prm.extend(le32(&[n as u32, pad]));
    prm.extend(le32(&host_fr::to_words(&den)));
    let o = compare(
        reps,
        || {
            write_words(&x, &g16h::to_words(&input));
            dispatch_params(k, "g16h_quotient", &prm, &[&x, &bb, &cbuf], n, 256);
            words(&x, 8 * n)
        },
        Some(&g16h::to_words(&want)),
    );
    must_be_exact(family, "g16h_quotient", &o);
}

/// `g16h`: B3's computeH kernels (fused NTT passes with threadgroup barriers, the power-table loop,
/// the coset multiply, the quotient) on 2^lg elements, lg = log2(SP1_STRESS_N / 4) capped at 18
/// (2^18 elements by default: three fused passes of 9, 7 and 2 levels, two of them strided).
#[test]
#[ignore = "GPU stress; run_stress.sh runs it"]
fn stress_g16h() {
    let lg = (elements() / 4).max(1).ilog2().min(18);
    g16h_family(lg, reps(), "g16h");
    report_memory("g16h");
}

/// A short run of the `g16h` family (3 reps, 2^12) in the normal test suite.
#[test]
fn stress_g16h_quick() {
    g16h_family(12, 3, "quick-g16h");
}
