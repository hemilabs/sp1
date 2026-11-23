//! F1: conformance of the Metal KoalaBear headers (`metal/include/fields/{kb31,kb31_ext}.h`)
//! against Plonky3 (`p3-koala-bear` as `SP1Field`/`SP1ExtensionField`, field traits through
//! `slop-algebra`).
//!
//! The kernels in `metal/tests/**` are compiled into their own library with the build's code
//! (`build_metal.rs`: the same flags, include directory and minimum macOS as `sp1_gpu.metallib`),
//! so the production library carries no test kernels. Every operation runs on every pair of edge
//! values plus `SP1_F1_N` (default 10^6) random inputs, and the output words must equal the
//! Plonky3 result exactly (reduced Montgomery words, first difference reported).
//!
//! `SP1_F1_METALLIB=<path>` runs the same checks on a library built elsewhere (the -O0/-Oz and
//! compiler-inlining variants of the F1 note). Run under `gpu-run --light` (about 100 MiB of GPU
//! memory at the default size).
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use build_metal::{air_targets, sha256_hex, MacosMin, MetalBuild, MetalToolchain};
use metal::{
    Buffer, CommandQueue, ComputePipelineState, Device, Library, MTLResourceOptions, MTLSize,
};
use slop_algebra::extension::HasFrobenius;
use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use sp1_gpu_sys::metal::{buildinfo_value, METAL_MACOS_MIN};
use sp1_primitives::{SP1ExtensionField, SP1Field};

type F = SP1Field;
type EF = SP1ExtensionField;

const P: u32 = 0x7f00_0001;
/// 2^-32 mod P.
const R_INV: u64 = {
    // R * R_INV = 1 mod P with R = 2^32 mod P; found by Fermat (R^(P-2)) at compile time.
    let r = (1u64 << 32) % P as u64;
    let mut acc = 1u64;
    let mut base = r;
    let mut e = P as u64 - 2;
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * base % P as u64;
        }
        base = base * base % P as u64;
        e >>= 1;
    }
    acc
};
const THREADS_PER_GROUP: u64 = 256;
/// The largest `currentAllocatedSize` of the device seen at a dispatch (G-MEM record).
static PEAK_ALLOCATED: AtomicU64 = AtomicU64::new(0);

// ---- Montgomery words <-> Plonky3 values (no unsafe: canonical values and R = 2^32) ----

fn to_monty(x: u32) -> u32 {
    (((x as u64) << 32) % P as u64) as u32
}

fn from_monty(raw: u32) -> u32 {
    (raw as u64 * R_INV % P as u64) as u32
}

fn felt(raw: u32) -> F {
    assert!(raw < P, "input word {raw:#x} is not reduced");
    F::from_canonical_u32(from_monty(raw))
}

fn word(x: F) -> u32 {
    to_monty(x.as_canonical_u32())
}

fn ext(raw: &[u32]) -> EF {
    EF::from_base_slice(&[felt(raw[0]), felt(raw[1]), felt(raw[2]), felt(raw[3])])
}

fn ext_words(x: EF) -> [u32; 4] {
    let c: &[F] = x.as_base_slice();
    [word(c[0]), word(c[1]), word(c[2]), word(c[3])]
}

fn inv_or_zero(x: F) -> F {
    x.try_inverse().unwrap_or(F::zero())
}

fn ext_inv_or_zero(x: EF) -> EF {
    x.try_inverse().unwrap_or(EF::zero())
}

// ---- Inputs ----

/// splitmix64 (the generator is part of the test so its inputs are fixed).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn word(&mut self) -> u32 {
        (self.next() % P as u64) as u32
    }
}

fn random_count() -> usize {
    std::env::var("SP1_F1_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1_000_000)
}

/// Edge words: the Montgomery forms of small, large and structured canonical values, plus raw
/// words at the ends of the range.
fn edge_words() -> Vec<u32> {
    let canonical = [
        0,
        1,
        2,
        3,
        5,
        7,
        (P - 1) / 2,
        P.div_ceil(2),
        P - 3,
        P - 2,
        P - 1,
        (1 << 16) - 1,
        1 << 16,
        (1 << 24) - 1,
        1 << 24,
        (1 << 24) + 1,
        1 << 30,
        (1u32 << 31) % P,
        2_113_994_754, // 3^((p-1)/4)
    ];
    let raw = [1, 2, 3, P - 1, P - 2, (P - 1) / 2, 0x00ff_ffff, 0x0100_0000, 0x17f7_efe4];
    let mut v: Vec<u32> = canonical.iter().map(|&c| to_monty(c)).collect();
    v.extend_from_slice(&raw);
    v.sort_unstable();
    v.dedup();
    v
}

/// Edge extension elements (4 words each): zero, one, the basis monomials, all coefficients at
/// an edge value, and single-coefficient elements.
fn edge_exts() -> Vec<[u32; 4]> {
    let e = edge_words();
    let one = to_monty(1);
    let m1 = to_monty(P - 1);
    let mut v = vec![[0, 0, 0, 0], [one, 0, 0, 0], [0, one, 0, 0], [0, 0, one, 0], [0, 0, 0, one]];
    v.push([m1, m1, m1, m1]);
    v.push([one, one, one, one]);
    for (k, &w) in e.iter().enumerate() {
        v.push([w, w, w, w]);
        let mut s = [0; 4];
        s[k % 4] = w;
        v.push(s);
        v.push([w, e[(k + 1) % e.len()], e[(k + 5) % e.len()], e[(k + 11) % e.len()]]);
    }
    v
}

/// Every ordered pair of edges, then `random_count()` random pairs (words).
fn felt_pairs(seed: u64) -> (Vec<u32>, Vec<u32>) {
    let e = edge_words();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for &x in &e {
        for &y in &e {
            a.push(x);
            b.push(y);
        }
    }
    let mut rng = Rng(seed);
    for _ in 0..random_count() {
        a.push(rng.word());
        b.push(rng.word());
    }
    (a, b)
}

/// As `felt_pairs` for extension elements, flattened to words.
fn ext_pairs(seed: u64) -> (Vec<u32>, Vec<u32>) {
    let e = edge_exts();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for x in &e {
        for y in &e {
            a.extend_from_slice(x);
            b.extend_from_slice(y);
        }
    }
    let mut rng = Rng(seed);
    for _ in 0..random_count() {
        for _ in 0..4 {
            a.push(rng.word());
            b.push(rng.word());
        }
    }
    (a, b)
}

/// `n` third operands (felt words), edges first.
fn felt_aux(n: usize, seed: u64) -> Vec<u32> {
    let e = edge_words();
    let mut rng = Rng(seed);
    (0..n).map(|i| if i < e.len() { e[i] } else { rng.word() }).collect()
}

/// `n` 32-bit exponents (or flags), edges first.
fn exponents_u32(n: usize, seed: u64) -> Vec<u32> {
    let edges = [0, 1, 2, 3, 4, 5, 7, P - 2, P - 1, P, P + 1, u32::MAX, 1 << 31, 1 << 16];
    let mut rng = Rng(seed);
    (0..n).map(|i| if i < edges.len() { edges[i] } else { rng.next() as u32 }).collect()
}

/// `n` 64-bit exponents, edges first.
fn exponents_u64(n: usize, seed: u64) -> Vec<u64> {
    let p = P as u64;
    let edges = [0, 1, 2, p - 2, p - 1, p, p + 1, p * p - 2, p * p - 1, u64::MAX - 1, u64::MAX];
    let mut rng = Rng(seed);
    (0..n).map(|i| if i < edges.len() { edges[i] } else { rng.next() }).collect()
}

// ---- The test library and the runner ----

struct Gpu {
    device: Device,
    queue: CommandQueue,
    library: Library,
}

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Builds `metal/tests/**` with the production build's settings, or loads `SP1_F1_METALLIB`.
fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let device = Device::system_default().expect("no Metal device");
        let path = match std::env::var_os("SP1_F1_METALLIB") {
            Some(p) => PathBuf::from(p),
            None => build_test_library(),
        };
        let library = device
            .new_library_with_file(&path)
            .unwrap_or_else(|e| panic!("loading {}: {e}", path.display()));
        let queue = device.new_command_queue();
        Gpu { device, queue, library }
    })
}

fn build_test_library() -> PathBuf {
    let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
    let toolchain = MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain");
    let dir = crate_dir().join("metal");
    let build = MetalBuild {
        crate_dir: crate_dir(),
        kernels_dir: dir.join("tests"),
        include_dirs: vec![dir.join("include")],
        out_dir: Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_fields"),
        cache_dir: None,
        macos_min: MacosMin::parse(Some(METAL_MACOS_MIN)).unwrap(),
        debug_sources: false,
        jobs: Some(2),
    };
    let built = build.build(&toolchain).unwrap_or_else(|e| panic!("{e}"));
    // The same flags and compiler as the production library.
    let record = std::fs::read_to_string(&built.buildinfo).unwrap();
    let value =
        |key: &str| record.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')).unwrap();
    assert_eq!(Some(value("metal_flags")), buildinfo_value("metal_flags"));
    assert_eq!(Some(value("metal_compiler")), buildinfo_value("metal_compiler"));
    let bytes = std::fs::read(&built.metallib).unwrap();
    let triples = air_targets(&bytes);
    if let Some(min) = buildinfo_value("metal_target") {
        let suffix = format!("-apple-macosx{min}.0");
        assert!(triples.iter().all(|t| t.ends_with(&suffix)), "{triples:?}");
    }
    // The library's key covers both field headers (an edit rebuilds it).
    for header in ["kb31.h", "kb31_ext.h"] {
        assert!(built.inputs.iter().any(|p| p.ends_with(header)), "{header} not in the key");
    }
    eprintln!(
        "F1 test library {} ({:?}, key {}, {} bytes, sha256 {})",
        built.metallib.display(),
        built.origin,
        built.key,
        bytes.len(),
        sha256_hex(&bytes)
    );
    built.metallib
}

fn pipeline(name: &str) -> ComputePipelineState {
    let g = gpu();
    let f = g.library.get_function(name, None).unwrap_or_else(|e| panic!("{name}: {e}"));
    g.device.new_compute_pipeline_state_with_function(&f).unwrap()
}

fn buffer<T: Copy>(data: &[T]) -> Buffer {
    let g = gpu();
    let bytes = std::mem::size_of_val(data).max(4) as u64;
    if data.is_empty() {
        return g.device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
    }
    g.device.new_buffer_with_data(
        data.as_ptr().cast(),
        bytes,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Runs `name` over `n` threads with a, b, aux bound at 0, 1, 3 and returns `out_words` words of
/// the output buffer (bound at 2, filled with 0xffffffff first). Returns the wall time too.
fn run<X: Copy>(
    name: &str,
    a: &[u32],
    b: &[u32],
    aux: &[X],
    n: usize,
    out_words: usize,
) -> (Vec<u32>, f64) {
    let g = gpu();
    let pso = pipeline(name);
    let (ba, bb, bx) = (buffer(a), buffer(b), buffer(aux));
    let out = buffer(&vec![u32::MAX; out_words.max(1)]);
    PEAK_ALLOCATED.fetch_max(g.device.current_allocated_size(), Ordering::Relaxed);
    let n32 = u32::try_from(n).unwrap();
    let cb = g.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&ba), 0);
    enc.set_buffer(1, Some(&bb), 0);
    enc.set_buffer(2, Some(&out), 0);
    enc.set_buffer(3, Some(&bx), 0);
    enc.set_bytes(4, 4, (&n32 as *const u32).cast());
    let groups = (n as u64).div_ceil(THREADS_PER_GROUP).max(1);
    enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(THREADS_PER_GROUP, 1, 1));
    enc.end_encoding();
    let t = Instant::now();
    cb.commit();
    cb.wait_until_completed();
    let secs = t.elapsed().as_secs_f64();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{name}");
    // SAFETY: the command buffer has completed, so the GPU no longer writes the shared buffer,
    // which holds out_words.max(1) u32 values.
    let words =
        unsafe { std::slice::from_raw_parts(out.contents() as *const u32, out_words.max(1)) };
    (words[..out_words].to_vec(), secs)
}

/// Compares GPU words with the expected words, element by element (`width` words each), and
/// reports the first difference with its inputs.
fn check(name: &str, got: &[u32], want: &[u32], width: usize, inputs: impl Fn(usize) -> String) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    if let Some(k) = (0..got.len()).find(|&k| got[k] != want[k]) {
        let e = k / width;
        panic!(
            "{name}: first difference at element {e} (word {}): gpu {:#010x?} want {:#010x?}; {}",
            k % width,
            &got[e * width..(e + 1) * width],
            &want[e * width..(e + 1) * width],
            inputs(e)
        );
    }
    eprintln!("{name}: {} elements bit-exact", got.len() / width);
}

// ---- Base field ----

/// A felt kernel `out[i] = op(a[i], b[i], aux[i])` against `reference`.
fn felt_case<X: Copy + std::fmt::Debug>(
    name: &str,
    seed: u64,
    aux: impl Fn(usize) -> Vec<X>,
    reference: impl Fn(F, F, X) -> F,
) {
    let (a, b) = felt_pairs(seed);
    let x = aux(a.len());
    let (got, _) = run(name, &a, &b, &x, a.len(), a.len());
    let want: Vec<u32> =
        (0..a.len()).map(|i| word(reference(felt(a[i]), felt(b[i]), x[i]))).collect();
    check(name, &got, &want, 1, |i| format!("a {:#x} b {:#x} aux {:?}", a[i], b[i], x[i]));
}

fn no_aux(n: usize) -> Vec<u32> {
    vec![0; n]
}

#[test]
fn kb31_add_sub_neg() {
    felt_case("f1_kb_add", 1, no_aux, |x, y, _| x + y);
    felt_case("f1_kb_sub", 2, no_aux, |x, y, _| x - y);
    felt_case("f1_kb_neg", 3, no_aux, |x, _, _| -x);
}

#[test]
fn kb31_mul_square_dot() {
    felt_case("f1_kb_mul", 4, no_aux, |x, y, _| x * y);
    felt_case("f1_kb_square", 5, no_aux, |x, _, _| x.square());

    let rows = random_count() / 5 + edge_words().len();
    let mut rng = Rng(6);
    let e = edge_words();
    let a: Vec<u32> = (0..rows * 5).map(|i| if i < e.len() { e[i] } else { rng.word() }).collect();
    let b: Vec<u32> =
        (0..rows * 5).map(|i| if i < e.len() { e[e.len() - 1 - i] } else { rng.word() }).collect();
    let (got, _) = run("f1_kb_dot5", &a, &b, &no_aux(1), rows, rows);
    let want: Vec<u32> = (0..rows)
        .map(|r| word((0..5).map(|k| felt(a[5 * r + k]) * felt(b[5 * r + k])).sum()))
        .collect();
    check("f1_kb_dot5", &got, &want, 1, |r| format!("row {r}"));
}

#[test]
fn kb31_inverse_and_division() {
    felt_case("f1_kb_inv", 7, no_aux, |x, _, _| inv_or_zero(x));
    felt_case("f1_kb_div", 8, no_aux, |x, y, _| x * inv_or_zero(y));
}

#[test]
fn kb31_exponentiation() {
    felt_case("f1_kb_pow", 9, |n| exponents_u32(n, 10), |x, _, e| x.exp_u64(e as u64));
    felt_case("f1_kb_xor_pow", 11, |n| exponents_u32(n, 12), |x, _, e| x.exp_u64(e as u64));
    felt_case("f1_kb_pow_u64", 13, |n| exponents_u64(n, 14), |x, _, e| x.exp_u64(e));
    felt_case(
        "f1_kb_exp_pow2",
        15,
        |n| exponents_u32(n, 16),
        |x, _, e| x.exp_power_of_2((e % 33) as usize),
    );
}

#[test]
fn kb31_shifts_and_interpolation() {
    let two = F::two();
    felt_case(
        "f1_kb_shl",
        17,
        |n| exponents_u32(n, 18),
        |x, _, e| x * two.exp_u64((e % 40) as u64),
    );
    let half = two.inverse();
    felt_case(
        "f1_kb_shr",
        19,
        |n| exponents_u32(n, 20),
        |x, _, e| x * half.exp_u64((e % 40) as u64),
    );
    felt_case("f1_kb_interp", 21, |n| felt_aux(n, 22), |x, y, z| felt(z) + x * (y - felt(z)));
}

#[test]
fn kb31_canonical_conversions() {
    // Any u32 (not only reduced ones) -> x mod p.
    let mut rng = Rng(23);
    let mut a: Vec<u32> = vec![0, 1, P - 1, P, P + 1, u32::MAX, u32::MAX - 1, 2 * P, 2 * P - 1];
    a.extend((0..random_count()).map(|_| rng.next() as u32));
    let (got, _) = run("f1_kb_from_canonical", &a, &a, &no_aux(1), a.len(), a.len());
    let want: Vec<u32> = a.iter().map(|&x| to_monty(x % P)).collect();
    check("f1_kb_from_canonical", &got, &want, 1, |i| format!("x {:#x}", a[i]));

    let (w, _) = felt_pairs(24);
    let (got, _) = run("f1_kb_as_canonical", &w, &w, &no_aux(1), w.len(), w.len());
    let want: Vec<u32> = w.iter().map(|&r| felt(r).as_canonical_u32()).collect();
    check("f1_kb_as_canonical", &got, &want, 1, |i| format!("word {:#x}", w[i]));
}

#[test]
fn kb31_compound_assignment_in_every_address_space() {
    let (a, b) = felt_pairs(25);
    let n = a.len();
    let (got, _) = run("f1_kb_compound", &a, &b, &no_aux(1), n, 3 * n);
    let mut want = Vec::with_capacity(3 * n);
    for i in 0..n {
        let (x, y) = (felt(a[i]), felt(b[i]));
        want.push(word(((x + y) * x - y) * inv_or_zero(y)));
        want.push(word((y * x + x - y).exp_u64(5)));
        want.push(word((x * F::from_canonical_u32(4) * y).exp_u64(7)));
    }
    check("f1_kb_compound", &got, &want, 3, |i| format!("a {:#x} b {:#x}", a[i], b[i]));
}

#[test]
fn kb31_selection_and_word_helpers() {
    let (a, b) = felt_pairs(26);
    let n = a.len();
    let flags = exponents_u32(n, 27);
    let (got, _) = run("f1_kb_misc", &a, &b, &flags, n, 8 * n);
    let one = to_monty(1);
    let mut want = Vec::with_capacity(8 * n);
    for i in 0..n {
        let (x, y, z) = (a[i], b[i], flags[i]);
        let fx = felt(x);
        want.push(if z & 2 != 0 { x } else { y });
        want.push(if z & 4 != 0 { 0 } else { x });
        want.push(if z & 1 != 0 { word(-fx) } else { x });
        want.push(
            (x == 0) as u32
                | ((x == one) as u32) << 1
                | ((x == y) as u32) << 2
                | ((x != y) as u32) << 3,
        );
        want.push(if z & 8 != 0 { one } else { 0 });
        want.push(to_monty(x)); // to(): the word read as a canonical value
        want.push(from_monty(x)); // from(): the canonical value of the word
        want.push(word(fx.square()));
    }
    check("f1_kb_misc", &got, &want, 8, |i| {
        format!("a {:#x} b {:#x} flags {:#x}", a[i], b[i], flags[i])
    });
}

#[test]
fn kb31_simdgroup_butterfly_shuffle() {
    let n = (random_count() / 32 + 1) * 32;
    let mut rng = Rng(28);
    let a: Vec<u32> = (0..n).map(|_| rng.word()).collect();
    let (got, _) = run("f1_kb_shfl_bfly", &a, &a, &no_aux(1), n, n);
    let want: Vec<u32> = (0..n).map(|i| a[i ^ ((i / 32) % 32)]).collect();
    check("f1_kb_shfl_bfly", &got, &want, 1, |i| format!("lane {i}"));
}

#[test]
fn program_scope_constants_fold_at_compile_time() {
    let (got, _) = run::<u32>("f1_constants", &[], &[], &[], 1, 48);
    let m = |n: i64| to_monty(n.rem_euclid(P as i64) as u32);
    let mut want = vec![
        m(0),
        m(1),
        m(2),
        m(3),
        m(1_423_960_925),
        m(2_130_706_432),
        m(16_777_216),
        m(-1),
        m(-5),
        m(2_147_483_647),
        0x1ff_fffe, // raw word: the Montgomery form of 1
        7,          // raw word
        m(1),
        m(2),
        0,
        m(3),
    ];
    for e in [[0, 0, 0, 0], [1, 0, 0, 0], [1, 2, 3, 4], [2_130_706_432, 0, 16_777_216, -1]] {
        want.extend(e.iter().map(|&c| m(c)));
    }
    want.extend([5, 6, 7, 8]);
    want.extend([9, 0, 0, 0]);
    want.extend([m(1), 0, 0, 0]);
    want.extend([m(2), 0, 0, 0]);
    assert_eq!(want[10], m(1));
    check("f1_constants", &got, &want, 4, |_| String::new());
}

/// The device layout claim of kb31.h: Plonky3's `KoalaBear` is `#[repr(transparent)]` over its
/// Montgomery word with R = 2^32, so a device buffer of `kb31_t` is bit-compatible with
/// `&[KoalaBear]`.
#[test]
fn p3_koala_bear_layout_is_the_montgomery_word() {
    assert_eq!(std::mem::size_of::<F>(), 4);
    assert_eq!(std::mem::size_of::<EF>(), 16);
    for x in [0u32, 1, 2, 3, 12345, P - 1, (P - 1) / 2] {
        let v = F::from_canonical_u32(x);
        // SAFETY: KoalaBear is #[repr(transparent)] over a u32.
        let raw: u32 = unsafe { std::mem::transmute::<F, u32>(v) };
        assert_eq!(raw, to_monty(x), "{x}");
    }
    let e = EF::from_base_slice(&[F::from_canonical_u32(5), F::one(), F::zero(), F::two()]);
    // SAFETY: BinomialExtensionField is #[repr(C)] over [KoalaBear; 4].
    let raw: [u32; 4] = unsafe { std::mem::transmute::<EF, [u32; 4]>(e) };
    assert_eq!(raw, [to_monty(5), to_monty(1), 0, to_monty(2)]);
}

// ---- Extension field ----

/// An extension kernel `out[i] = op(a[i], b[i])` with ext a and b (4 words each).
fn ext_case(name: &str, seed: u64, reference: impl Fn(EF, EF) -> EF) {
    let (a, b) = ext_pairs(seed);
    let n = a.len() / 4;
    let (got, _) = run(name, &a, &b, &no_aux(n), n, 4 * n);
    let want: Vec<u32> =
        (0..n).flat_map(|i| ext_words(reference(ext(&a[4 * i..]), ext(&b[4 * i..])))).collect();
    check(name, &got, &want, 4, |i| {
        format!("a {:#x?} b {:#x?}", &a[4 * i..4 * i + 4], &b[4 * i..4 * i + 4])
    });
}

/// An extension kernel with ext a and a per-element aux value (exponent or felt words).
fn ext_aux_case<X: Copy + std::fmt::Debug>(
    name: &str,
    seed: u64,
    b_is_felt: bool,
    aux: impl Fn(usize) -> Vec<X>,
    reference: impl Fn(EF, &[u32], X) -> EF,
) {
    let (a, b4) = ext_pairs(seed);
    let n = a.len() / 4;
    let b: Vec<u32> = if b_is_felt { felt_aux(n, seed + 1000) } else { b4 };
    let x = aux(n);
    let (got, _) = run(name, &a, &b, &x, n, 4 * n);
    let bw = if b_is_felt { 1 } else { 4 };
    let want: Vec<u32> = (0..n)
        .flat_map(|i| ext_words(reference(ext(&a[4 * i..]), &b[bw * i..bw * (i + 1)], x[i])))
        .collect();
    check(name, &got, &want, 4, |i| {
        format!("a {:#x?} b {:#x?} aux {:?}", &a[4 * i..4 * i + 4], &b[bw * i..bw * (i + 1)], x[i])
    });
}

#[test]
fn ext_add_sub_neg() {
    ext_case("f1_ext_add", 31, |x, y| x + y);
    ext_case("f1_ext_sub", 32, |x, y| x - y);
    ext_case("f1_ext_neg", 33, |x, _| -x);
}

#[test]
fn ext_mul_square() {
    ext_case("f1_ext_mul", 34, |x, y| x * y);
    ext_case("f1_ext_square", 35, |x, _| x.square());
}

#[test]
fn ext_inverse_and_division() {
    ext_case("f1_ext_inv", 36, |x, _| ext_inv_or_zero(x));
    ext_case("f1_ext_div", 37, |x, y| x * ext_inv_or_zero(y));
}

#[test]
fn ext_frobenius() {
    ext_case("f1_ext_frobenius", 38, |x, _| x.frobenius());
    // And the map is a^p.
    let mut rng = Rng(39);
    for _ in 0..64 {
        let x = ext(&[rng.word(), rng.word(), rng.word(), rng.word()]);
        assert_eq!(x.frobenius(), x.exp_u64(P as u64));
    }
}

#[test]
fn ext_exponentiation() {
    ext_aux_case("f1_ext_pow", 40, false, |n| exponents_u32(n, 41), |x, _, e| x.exp_u64(e as u64));
    ext_aux_case("f1_ext_pow_u64", 42, false, |n| exponents_u64(n, 43), |x, _, e| x.exp_u64(e));
    ext_aux_case(
        "f1_ext_exp_pow2",
        44,
        false,
        |n| exponents_u32(n, 45),
        |x, _, e| x.exp_power_of_2((e % 33) as usize),
    );
}

#[test]
fn ext_interpolation() {
    // aux holds a third extension element (4 words) per thread.
    let (a, b) = ext_pairs(46);
    let n = a.len() / 4;
    let (c, _) = ext_pairs(47);
    let (got, _) = run("f1_ext_interp", &a, &b, &c[..4 * n], n, 4 * n);
    let want: Vec<u32> = (0..n)
        .flat_map(|i| {
            let (x, y, z) = (ext(&a[4 * i..]), ext(&b[4 * i..]), ext(&c[4 * i..]));
            ext_words(z + x * (y - z))
        })
        .collect();
    check("f1_ext_interp", &got, &want, 4, |i| format!("element {i}"));

    ext_aux_case(
        "f1_ext_interp_base",
        48,
        true,
        |n| felt_aux(n, 49),
        |x, y, z| {
            let (one, zero) = (felt(y[0]), felt(z));
            x * (one - zero) + EF::from_base(zero)
        },
    );
}

#[test]
fn ext_mixed_with_base_field() {
    ext_aux_case("f1_ext_mul_base", 50, true, no_aux, |x, y, _| x * felt(y[0]));
    ext_aux_case("f1_ext_base_mul", 51, true, no_aux, |x, y, _| x * felt(y[0]));
    ext_aux_case("f1_ext_add_base", 52, true, no_aux, |x, y, _| x + felt(y[0]));
    ext_aux_case("f1_ext_div_base", 53, true, no_aux, |x, y, _| x * inv_or_zero(felt(y[0])));
    ext_aux_case("f1_ext_load_store", 54, true, no_aux, |x, y, _| x + felt(y[0]));
}

#[test]
fn ext_equality() {
    let (a, mut b) = ext_pairs(55);
    let n = a.len() / 4;
    // Make every third pair equal.
    for i in (0..n).step_by(3) {
        b[4 * i..4 * i + 4].copy_from_slice(&a[4 * i..4 * i + 4]);
    }
    let (got, _) = run("f1_ext_eq", &a, &b, &no_aux(1), n, n);
    let want: Vec<u32> = (0..n)
        .map(|i| {
            let (x, y) = (&a[4 * i..4 * i + 4], &b[4 * i..4 * i + 4]);
            (x == y) as u32 | ((x != y) as u32) << 1 | ((x == [0; 4]) as u32) << 2
        })
        .collect();
    check("f1_ext_eq", &got, &want, 1, |i| format!("element {i}"));
}

#[test]
fn ext_compound_assignment_in_every_address_space() {
    let (a, b) = ext_pairs(56);
    let n = a.len() / 4;
    let (got, _) = run("f1_ext_compound", &a, &b, &no_aux(1), n, 12 * n);
    let mut want = Vec::with_capacity(12 * n);
    for i in 0..n {
        let (x, y) = (ext(&a[4 * i..]), ext(&b[4 * i..]));
        let y0: F = y.as_base_slice()[0];
        want.extend(ext_words(((x + y) * x - y) * y0 * ext_inv_or_zero(y)));
        want.extend(ext_words((y * x + x - y) * ext_inv_or_zero(x)));
        want.extend(ext_words((x * x - y) * y));
    }
    check("f1_ext_compound", &got, &want, 12, |i| format!("element {i}"));
    eprintln!(
        "GPU allocated at the dispatch (peak so far): {:.1} MiB",
        PEAK_ALLOCATED.load(Ordering::Relaxed) as f64 / (1 << 20) as f64
    );
}

// ---- Determinism and throughput ----

/// G-DET: the same inputs give the same words on 20 runs (ext multiply and inverse, the two
/// longest code paths).
#[test]
fn repeated_runs_are_identical() {
    let (a, b) = ext_pairs(60);
    // (kernel, threads, output words): the base-field kernel reads the words as felts.
    for (name, n, words) in [
        ("f1_ext_mul", a.len() / 4, a.len()),
        ("f1_ext_inv", a.len() / 4, a.len()),
        ("f1_kb_inv", a.len(), a.len()),
    ] {
        let (first, _) = run(name, &a, &b, &no_aux(1), n, words);
        for r in 1..20 {
            let (again, _) = run(name, &a, &b, &no_aux(1), n, words);
            assert!(again == first, "{name}: run {r} differs from run 0");
        }
        eprintln!("{name}: 20 runs identical");
    }
}

/// G-PERF record (not asserted): chained multiplies per second, wall time of the command buffer
/// (commit to completion, best of 5), with the outputs checked against Plonky3.
#[test]
fn field_multiply_throughput() {
    let threads = 1 << 20;
    let mut rng = Rng(70);
    let a: Vec<u32> = (0..4 * threads).map(|_| rng.word()).collect();
    let b: Vec<u32> = (0..4 * threads).map(|_| rng.word()).collect();
    for (name, rounds, width) in [
        ("f1_bench_kb_mul", 4096u64, 1usize),
        ("f1_bench_kb_mul_u64", 4096, 1),
        ("f1_bench_ext_mul", 1024, 4),
    ] {
        let mut best = f64::MAX;
        let mut out = Vec::new();
        for _ in 0..5 {
            let (o, secs) = run(name, &a, &b, &no_aux(1), threads, width * threads);
            best = best.min(secs);
            out = o;
        }
        for i in (0..threads).step_by(4099) {
            if width == 1 {
                assert_eq!(out[i], word(felt(a[i]) * felt(b[i]).exp_u64(rounds)), "{name} {i}");
            } else {
                let want = ext(&a[4 * i..]) * ext(&b[4 * i..]).exp_u64(rounds);
                assert_eq!(&out[4 * i..4 * i + 4], ext_words(want), "{name} {i}");
            }
        }
        let muls = threads as f64 * rounds as f64;
        eprintln!(
            "{name}: {threads} threads x {rounds} chained muls in {:.3} ms (best of 5) = {:.1} G mul/s",
            best * 1e3,
            muls / best / 1e9
        );
    }
}
