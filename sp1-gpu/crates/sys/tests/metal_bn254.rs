//! B0: conformance of the MSL BN254 headers `metal/include/bn254/{bn254,bn254_fast,bn254_g12}.h`
//! (copied from risc0 groth16-sys, 5ac79f1c9) with SP1's references (docs/metal-port/PLAN.md
//! section 6, wave 5, item B0; gate G-BX; notes/B0.md):
//! - gnark-crypto, the version SP1's gnark-ffi pins, through `tools/metal/b0/gnark_ref` (Go): Fp,
//!   Fr, Fp2 ops and G1/G2 point ops on edge and random values, bit for bit in gnark's in-memory
//!   (Montgomery) layout;
//! - SP1's own Rust BN254 code (`sp1_gpu_plonk::{fields, g1}`, `sp1_gpu_groth16::{fq2, g2}`, what
//!   the GPU Groth16 prover's host side computes with), on random values;
//! - F2's `bn254_t` (fields/bn254_fr.h), which must give the same bits as the header's Fr;
//! - SP1's Groth16 proving key (`~/.sp1/circuits/groth16/v6.1.0/groth16_pk.bin`, gnark's dump):
//!   its point slices read as the header's Affine types are canonical and on the curve, and equal
//!   what SP1's exporter plus Rust loader produce (`#[ignore]`: reads the 5.86 GB key).
//!
//! The conformance kernels (`tests/metal_b0/b0_bn254.metal`) and the G-IR coverage kernels
//! (`metal/tests/bn254/b0_gate_*.metal`, which the gates scan) are compiled by this test with H0's
//! build module and the production flags; they are not part of `sp1_gpu.metallib`.
//!
//! Needs Go (`source ~/zkminer/env.sh`: Go 1.26 and the offline module cache) to write the gnark
//! vectors, or `SP1_B0_VECTORS=<dir>` with vectors written before by
//! `go run . vectors -out <dir>`. Run it under `gpu-run --light`. `SP1_B0_REPEAT=<n>` repeats every
//! GPU comparison n times and requires identical bits each time (G-DET).
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use build_metal::{MacosMin, MetalBuild, MetalToolchain};
use metal::{
    CommandQueue, ComputePipelineState, Device, FunctionConstantValues, Library, MTLDataType,
    MTLResourceOptions, MTLSize,
};
use sp1_gpu_groth16::fq2::Fq2;
use sp1_gpu_groth16::g2::{G2Affine, G2Jacobian};
use sp1_gpu_plonk::fields::{Fq, Fr};
use sp1_gpu_plonk::g1::{G1Affine, G1Jacobian};
use sp1_gpu_plonk::BN254Fq;
use sp1_gpu_sys::metal::METAL_MACOS_MIN;

const FQ_MODULUS: [u64; 4] =
    [0x3c208c16d87cfd47, 0x97816a916871ca8d, 0xb85045b68181585d, 0x30644e72e131a029];
const FR_MODULUS: [u64; 4] =
    [0x43e1f593f0000001, 0x2833e84879b97091, 0xb85045b68181585d, 0x30644e72e131a029];

// ---------------------------------------------------------------------------------------------
// GPU plumbing
// ---------------------------------------------------------------------------------------------

struct Gpu {
    device: Device,
    /// The conformance kernels (tests/metal_b0).
    library: Library,
    /// The G-IR coverage kernels (metal/tests/bn254, `b0_gate_*`).
    gate_library: Library,
    queue: CommandQueue,
    /// One pipeline per kernel: PSO creation of these fully unrolled kernels costs seconds.
    pipelines: Mutex<HashMap<String, ComputePipelineState>>,
}

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn metal_toolchain() -> MetalToolchain {
    let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
    MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain (source ~/zkminer/env.sh)")
}

/// Builds `kernels_dir` (relative to the crate) with H0's build module and the production flags.
fn build_library(device: &Device, kernels_dir: &str, out: &str) -> Library {
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(out);
    std::fs::create_dir_all(&out_dir).unwrap();
    let build = MetalBuild {
        crate_dir: crate_dir(),
        kernels_dir: crate_dir().join(kernels_dir),
        include_dirs: vec![crate_dir().join("metal/include")],
        out_dir,
        cache_dir: None,
        macos_min: MacosMin::parse(Some(METAL_MACOS_MIN)).unwrap(),
        debug_sources: false,
        jobs: Some(2),
    };
    let output = build.build(&metal_toolchain()).expect("B0 kernels compile");
    for header in ["bn254/bn254.h", "bn254/bn254_fast.h", "bn254/bn254_g12.h", "bn254_fr.h"] {
        assert!(output.inputs.iter().any(|p| p.ends_with(header)), "{header} not in the key");
    }
    assert!(output.buildinfo.is_file());
    eprintln!("B0 library {kernels_dir}: {:?}, key {}", output.origin, output.key);
    device.new_library_with_data(&std::fs::read(&output.metallib).unwrap()).expect("metallib loads")
}

fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let device = Device::system_default().expect("no Metal device");
        let library = build_library(&device, "tests/metal_b0", "metal_bn254");
        let gate_library = build_library(&device, "metal/tests/bn254", "metal_bn254_gate");
        let queue = device.new_command_queue();
        Gpu { device, library, gate_library, queue, pipelines: Mutex::new(HashMap::new()) }
    })
}

const SENTINEL: u32 = 0xdead_beef;
static PEAK_RESIDENT: AtomicU64 = AtomicU64::new(0);

/// B0Params of the kernels.
#[derive(Clone, Copy)]
struct Params {
    count: u32,
    op: u32,
    k: u32,
}

/// Runs `kernel` over `threads` threads (threadgroups of 64): `inputs` bound at their slots,
/// `outputs` (slot, words; prefilled with a sentinel) returned in order, B0Params at `params_slot`.
fn dispatch(
    kernel: &str,
    inputs: &[(u64, &[u32])],
    outputs: &[(u64, usize)],
    params_slot: u64,
    p: Params,
    threads: u32,
) -> Vec<Vec<u32>> {
    let run = || {
        let gpu = gpu();
        let pipeline = {
            let mut cache = gpu.pipelines.lock().unwrap();
            cache
                .entry(format!("{kernel}/{}", p.op))
                .or_insert_with(|| {
                    let values = FunctionConstantValues::new();
                    values.set_constant_value_at_index(
                        (&p.op as *const u32).cast(),
                        MTLDataType::UInt,
                        0,
                    );
                    let library = if kernel.starts_with("b0_gate_") {
                        &gpu.gate_library
                    } else {
                        &gpu.library
                    };
                    let function = library
                        .get_function(kernel, Some(values))
                        .unwrap_or_else(|e| panic!("{kernel}: {e}"));
                    let t = std::time::Instant::now();
                    let pso =
                        gpu.device.new_compute_pipeline_state_with_function(&function).unwrap();
                    eprintln!(
                        "B0 PSO {kernel} op {}: {:.1} ms",
                        p.op,
                        t.elapsed().as_secs_f64() * 1e3
                    );
                    pso
                })
                .clone()
        };
        let opts = MTLResourceOptions::StorageModeShared;
        let new_buffer = |words: &[u32]| {
            let buf = gpu.device.new_buffer((words.len().max(1) * 4) as u64, opts);
            // SAFETY: the buffer is shared, at least words.len() u32 long, and not in use.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr(),
                    buf.contents() as *mut u32,
                    words.len(),
                )
            };
            buf
        };
        let ins: Vec<_> = inputs.iter().map(|(slot, w)| (*slot, new_buffer(w))).collect();
        let outs: Vec<_> =
            outputs.iter().map(|(slot, n)| (*slot, *n, new_buffer(&vec![SENTINEL; *n]))).collect();
        let params = [p.count, p.op, 0, p.k];
        let cb = gpu.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pipeline);
        for (slot, buf) in &ins {
            enc.set_buffer(*slot, Some(buf), 0);
        }
        for (slot, _, buf) in &outs {
            enc.set_buffer(*slot, Some(buf), 0);
        }
        enc.set_bytes(params_slot, 16, params.as_ptr().cast());
        enc.dispatch_thread_groups(
            MTLSize::new(threads.div_ceil(64).max(1) as u64, 1, 1),
            MTLSize::new(64, 1, 1),
        );
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{kernel}");
        let resident = gpu.device.current_allocated_size();
        PEAK_RESIDENT.fetch_max(resident, Ordering::Relaxed);
        outs.iter()
            .map(|(_, n, buf)| {
                // SAFETY: the command buffer completed; the GPU no longer writes the buffer.
                unsafe { std::slice::from_raw_parts(buf.contents() as *const u32, *n) }.to_vec()
            })
            .collect::<Vec<_>>()
    };
    let first = run();
    for rep in 1..repeat() {
        assert!(run() == first, "{kernel} op {}: repetition {rep} differs (G-DET)", p.op);
    }
    first
}

fn repeat() -> usize {
    std::env::var("SP1_B0_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}

/// An elementwise field kernel: out = op(a, b), `w` words per element.
fn field_op(kernel: &str, op: u32, a: &[u32], b: &[u32], w: usize) -> Vec<u32> {
    let n = a.len() / w;
    let p = Params { count: n as u32, op, k: 0 };
    dispatch(kernel, &[(1, a), (2, b)], &[(0, a.len())], 3, p, n as u32).remove(0)
}

/// The curve kernel (b0_{g1,g2,g1w,g2w}_op) on `n` points with inputs [a Xyzz, b Affine,
/// c Xyzz, d Jacobian, k u32]: returns (Xyzz, Affine, Jacobian) outputs.
fn curve_op(
    kernel: &str,
    op: u32,
    fw: usize,
    n: usize,
    ins: [&[u32]; 5],
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let p = Params { count: n as u32, op, k: 0 };
    let [a, b, c, d, k] = ins;
    let mut o = dispatch(
        kernel,
        &[(3, a), (4, b), (5, c), (6, d), (7, k)],
        &[(0, 4 * fw * n), (1, 2 * fw * n), (2, 3 * fw * n)],
        8,
        p,
        n as u32,
    );
    let j = o.pop().unwrap();
    let af = o.pop().unwrap();
    (o.pop().unwrap(), af, j)
}

// ---------------------------------------------------------------------------------------------
// gnark vectors
// ---------------------------------------------------------------------------------------------

fn gnark_tool() -> PathBuf {
    crate_dir().join("../../tools/metal/b0/gnark_ref")
}

/// Runs the Go reference tool (`go run . <args>`) offline with the module cache of env.sh.
fn run_gnark_tool(args: &[&str]) {
    let status = Command::new("go")
        .current_dir(gnark_tool())
        .env("GOFLAGS", "-mod=mod")
        .env("GOPROXY", "off")
        .arg("run")
        .arg(".")
        .args(args)
        .status()
        .expect("run go (source ~/zkminer/env.sh for Go and its module cache)");
    assert!(status.success(), "go run . {args:?} failed");
}

fn vectors_dir() -> &'static PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        if let Some(d) = std::env::var_os("SP1_B0_VECTORS") {
            return PathBuf::from(d);
        }
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("b0_gnark_vectors");
        run_gnark_tool(&["vectors", "-out", dir.to_str().unwrap(), "-n", "4096", "-seed", "1"]);
        dir
    })
}

fn words(path: &Path) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{}", path.display());
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn vec_words(name: &str) -> Vec<u32> {
    words(&vectors_dir().join(format!("{name}.bin")))
}

/// Compares element-wise (`stride` words each); the first difference names the element.
fn check(what: &str, got: &[u32], want: &[u32], stride: usize) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(w) = (0..got.len()).find(|&w| got[w] != want[w]) {
        let i = w / stride;
        let bad = (0..got.len() / stride)
            .filter(|&e| got[e * stride..(e + 1) * stride] != want[e * stride..(e + 1) * stride])
            .count();
        panic!(
            "{what}: {bad} of {} elements differ; first at element {i} (word {}): got {:08x?}, \
             want {:08x?}",
            got.len() / stride,
            w % stride,
            &got[i * stride..(i + 1) * stride],
            &want[i * stride..(i + 1) * stride],
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Limb helpers
// ---------------------------------------------------------------------------------------------

fn u64s_to_u32s(v: &[u64; 4]) -> [u32; 8] {
    std::array::from_fn(|i| (v[i / 2] >> (32 * (i % 2))) as u32)
}

fn u32s_to_u64s(v: &[u32]) -> [u64; 4] {
    std::array::from_fn(|i| v[2 * i] as u64 | (v[2 * i + 1] as u64) << 32)
}

fn fq_words(xs: &[Fq]) -> Vec<u32> {
    xs.iter().flat_map(|x| u64s_to_u32s(&x.0)).collect()
}

fn fr_words(xs: &[Fr]) -> Vec<u32> {
    xs.iter().flat_map(|x| u64s_to_u32s(&x.0)).collect()
}

fn fq2_words(xs: &[Fq2]) -> Vec<u32> {
    xs.iter().flat_map(|x| u64s_to_u32s(&x.c0.0).into_iter().chain(u64s_to_u32s(&x.c1.0))).collect()
}

fn fq_of(w: &[u32]) -> Fq {
    Fq(u32s_to_u64s(w))
}

fn fq2_of(w: &[u32]) -> Fq2 {
    Fq2::new(fq_of(&w[0..8]), fq_of(&w[8..16]))
}

/// splitmix64 (sp1-gpu-sys has no rand dependency).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn limbs(&mut self) -> [u64; 4] {
        std::array::from_fn(|_| self.next_u64())
    }
    /// Uniform-ish elements: any 256-bit integer, reduced and put in Montgomery form.
    fn fq(&mut self) -> Fq {
        Fq::from_canonical(&self.limbs())
    }
    fn fr(&mut self) -> Fr {
        Fr::from_canonical(&self.limbs())
    }
}

/// The Montgomery form of a canonical integer: v R mod m, with v < 2^256 reduced first.
fn integer_lt(a: &[u64; 4], m: &[u64; 4]) -> bool {
    (0..4).rev().find(|&i| a[i] != m[i]).is_some_and(|i| a[i] < m[i])
}

// ---------------------------------------------------------------------------------------------
// IR shape
// ---------------------------------------------------------------------------------------------

/// The B0 TU at -O2 with the production flags keeps no private-memory (stack) alloca: risc0's
/// loop-indexed limb arrays are written out (SP1_UNROLL*), because loop-indexed arrays left as
/// allocas gave nondeterministic wrong results under MTL_SHADER_VALIDATION (notes/F2.md). Before
/// B0's rewrite the same TU had 21,442 allocas.
#[test]
fn headers_leave_no_private_arrays_in_the_air() {
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_bn254_ir");
    std::fs::create_dir_all(&out_dir).unwrap();
    let metal = match std::env::var_os("METAL_TC").filter(|v| !v.is_empty()) {
        Some(tc) => PathBuf::from(tc).join("usr/bin/metal"),
        None => PathBuf::from("metal"),
    };
    for (tu, min_kernels) in [
        ("tests/metal_b0/b0_bn254.metal", 20),
        ("metal/tests/bn254/b0_gate_fields.metal", 1),
        ("metal/tests/bn254/b0_gate_fp2.metal", 1),
        ("metal/tests/bn254/b0_gate_g1.metal", 9),
        ("metal/tests/bn254/b0_gate_g2.metal", 9),
    ] {
        let ll = out_dir.join(Path::new(tu).file_name().unwrap()).with_extension("ll");
        let status = Command::new(&metal)
            .arg("-std=metal3.2")
            .arg("-O2")
            .arg(format!("-mmacosx-version-min={METAL_MACOS_MIN}"))
            .arg("-I")
            .arg(crate_dir().join("metal/include"))
            .args(["-S", "-emit-llvm"])
            .arg(crate_dir().join(tu))
            .arg("-o")
            .arg(&ll)
            .status()
            .expect("run metal (source ~/zkminer/env.sh or set METAL_TC)");
        assert!(status.success(), "{tu}: metal -S -emit-llvm failed");
        let ir = std::fs::read_to_string(&ll).unwrap();
        let allocas: Vec<&str> = ir.lines().filter(|l| l.contains(" = alloca ")).collect();
        assert!(allocas.is_empty(), "{tu}: {} allocas, first {:?}", allocas.len(), allocas[0]);
        // Only kernels are defined: every header function was inlined (BN254_FN). The function
        // constant's static initializer (section air.static_init) is the one other definition.
        let defined: Vec<&str> = ir
            .lines()
            .filter(|l| l.starts_with("define ") && !l.contains("\"air.static_init\""))
            .collect();
        assert!(defined.len() >= min_kernels, "{tu}: {} kernels in the IR", defined.len());
        assert!(
            defined.iter().all(|l| l.contains("@b0_")),
            "{tu}: a helper is out of line: {defined:?}"
        );
        // No 128-bit integers (PLAN 4.6).
        assert!(!ir.contains("i128"), "{tu}: i128 in the IR");
        // The IR is large: keep only the conformance TU's for inspection.
        if !tu.starts_with("tests/") {
            std::fs::remove_file(&ll).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fields against gnark
// ---------------------------------------------------------------------------------------------

/// Fp and Fr (bn254.h `Mont`): + − × sqr neg dbl inv (0 → 0, as gnark) pow from_mont, and
/// to_mont of the canonical integer, over gnark's 22 × 22 edge pairs and 4,096 random pairs.
#[test]
fn mont_fields_match_gnark() {
    for f in ["fp", "fr"] {
        let a = vec_words(&format!("{f}_a"));
        let b = vec_words(&format!("{f}_b"));
        let kernel = format!("b0_{f}_op");
        for (op, name) in [
            (0, "add"),
            (1, "sub"),
            (2, "mul"),
            (3, "sqr"),
            (4, "neg"),
            (5, "dbl"),
            (6, "inv"),
            (8, "canon"),
        ] {
            let got = field_op(&kernel, op, &a, &b, 8);
            check(&format!("{f} {name}"), &got, &vec_words(&format!("{f}_{name}")), 8);
        }
        // pow: the exponent is b's canonical integer (gnark Exp(a, b.BigInt)).
        let canon_b = field_op(&kernel, 8, &b, &b, 8);
        let got = field_op(&kernel, 10, &a, &canon_b, 8);
        check(&format!("{f} pow"), &got, &vec_words(&format!("{f}_exp")), 8);
        // to_mont(canonical) is the identity's inverse.
        let canon = vec_words(&format!("{f}_canon"));
        check(&format!("{f} to_mont"), &field_op(&kernel, 7, &canon, &canon, 8), &a, 8);
        // Every input is canonical; == / != / is_zero.
        let flags = field_op(&kernel, 9, &a, &b, 8);
        assert!(flags.chunks(8).all(|c| c[0] == 1), "{f}: an input is not canonical");
        let eq = field_op(&kernel, 11, &a, &b, 8);
        for (i, c) in eq.chunks(8).enumerate() {
            let (x, y) = (&a[8 * i..8 * i + 8], &b[8 * i..8 * i + 8]);
            assert_eq!(c[0], (x == y) as u32, "{f} == at {i}");
            assert_eq!(c[1], (x != y) as u32, "{f} != at {i}");
            assert_eq!(c[2], x.iter().all(|&w| w == 0) as u32, "{f} is_zero at {i}");
        }
    }
}

/// Raw 256-bit integers at and above the modulus: is_canonical is exactly `v < m`, to_mont reduces
/// any v (vs SP1's Rust from_canonical) and from_mont accepts any v.
#[test]
fn mont_fields_take_non_canonical_integers() {
    for (f, m) in [("fp", FQ_MODULUS), ("fr", FR_MODULUS)] {
        let mut rng = Rng(0xb0b0_0001);
        let mut raw: Vec<[u64; 4]> = vec![m, [u64::MAX; 4]];
        let mut m1 = m;
        m1[0] += 1;
        raw.push(m1);
        let mut mm = m;
        mm[0] -= 1;
        raw.push(mm);
        for k in 1..6u64 {
            // k m (top limbs up to 5m < 2^256).
            let mut acc = [0u64; 4];
            let mut carry = 0u128;
            for i in 0..4 {
                let s = m[i] as u128 * k as u128 + carry;
                acc[i] = s as u64;
                carry = s >> 64;
            }
            raw.push(acc);
        }
        for _ in 0..4096 {
            raw.push(rng.limbs());
        }
        let w: Vec<u32> = raw.iter().flat_map(u64s_to_u32s).collect();
        let kernel = format!("b0_{f}_op");
        let flags = field_op(&kernel, 9, &w, &w, 8);
        for (i, v) in raw.iter().enumerate() {
            assert_eq!(flags[8 * i], integer_lt(v, &m) as u32, "{f} is_canonical({v:x?})");
        }
        let to = field_op(&kernel, 7, &w, &w, 8);
        let want: Vec<u32> = raw
            .iter()
            .flat_map(|v| {
                if f == "fp" {
                    u64s_to_u32s(&Fq::from_canonical(v).0)
                } else {
                    u64s_to_u32s(&Fr::from_canonical(v).0)
                }
            })
            .collect();
        check(&format!("{f} to_mont(any)"), &to, &want, 8);
        // from_mont(any v) = v R^-1 mod m, canonical: to_mont of it gives v mod m back in
        // Montgomery form, i.e. from_mont(v) R = v mod m.
        let from = field_op(&kernel, 8, &w, &w, 8);
        let back = field_op(&kernel, 7, &from, &from, 8);
        let want: Vec<u32> = raw
            .iter()
            .flat_map(|v| {
                // to_mont(from_mont(v)) = (v R^-1) R = v mod m: Montgomery limbs v mod m.
                let mut reduced = *v;
                while !integer_lt(&reduced, &m) {
                    let mut borrow = 0i128;
                    for i in 0..4 {
                        let d = reduced[i] as i128 - m[i] as i128 - borrow;
                        reduced[i] = d as u64;
                        borrow = (d < 0) as i128;
                    }
                }
                u64s_to_u32s(&reduced)
            })
            .collect();
        check(&format!("{f} to_mont(from_mont(any))"), &back, &want, 8);
    }
}

/// bn254_fast.h's MontF variants (mul_nc, sqr_wide, add/sub_wide, mul_wide) and bn254_g12.h's
/// MontH (mul_nch): the same bits as gnark for ops 0..6, and mul_loose over unreduced sums.
#[test]
fn fast_fields_match_gnark() {
    for (kernel, f) in [
        ("b0_fpf_op", "fp"),
        ("b0_fps_op", "fp"),
        ("b0_fpa_op", "fp"),
        ("b0_fpw_op", "fp"),
        ("b0_fph_op", "fp"),
        ("b0_frf_op", "fr"),
    ] {
        let a = vec_words(&format!("{f}_a"));
        let b = vec_words(&format!("{f}_b"));
        for (op, name) in
            [(0, "add"), (1, "sub"), (2, "mul"), (3, "sqr"), (4, "neg"), (5, "dbl"), (6, "inv")]
        {
            let got = field_op(kernel, op, &a, &b, 8);
            check(&format!("{kernel} {name}"), &got, &vec_words(&format!("{f}_{name}")), 8);
        }
        // mul_loose(a + b unreduced, b + a unreduced) = (a + b)^2.
        let sum = vec_words(&format!("{f}_add"));
        let want = field_op(&format!("b0_{f}_op"), 3, &sum, &sum, 8);
        check(&format!("{kernel} mul_loose"), &field_op(kernel, 7, &a, &b, 8), &want, 8);
    }
}

/// F2's bn254_t (the port's Fr) and the header's Fr give the same bits for every op, and the
/// bridge (fr_from_f2 / fr_to_f2) keeps them.
#[test]
fn f2_fr_and_header_fr_are_the_same_bits() {
    let a = vec_words("fr_a");
    let b = vec_words("fr_b");
    for op in 0..9 {
        let f2 = field_op("b0_fr_f2_op", op, &a, &b, 8);
        let hdr = field_op("b0_fr_op", op, &a, &b, 8);
        check(&format!("F2 bn254_t vs bn254::Fr, op {op}"), &f2, &hdr, 8);
    }
    let bridged = field_op("b0_fr_f2_op", 9, &a, &b, 8);
    check("F2 bridge product", &bridged, &vec_words("fr_mul"), 8);
}

/// Fp2 (bn254.h) and every bn254_fast.h / bn254_g12.h variant: + − × sqr neg dbl inv against
/// gnark's E2, over 10 × 10 edge components and 4,096 random pairs.
#[test]
fn fp2_matches_gnark() {
    let a = vec_words("fp2_a");
    let b = vec_words("fp2_b");
    for kernel in [
        "b0_fp2_op",
        "b0_fp2l_op",
        "b0_fp2f_op",
        "b0_fp2w_op",
        "b0_fp2rf_op",
        "b0_fp2rh_op",
        "b0_fp2lh_op",
    ] {
        for (op, name) in
            [(0, "add"), (1, "sub"), (2, "mul"), (3, "sqr"), (4, "neg"), (5, "dbl"), (6, "inv")]
        {
            let got = field_op(kernel, op, &a, &b, 16);
            check(&format!("{kernel} {name}"), &got, &vec_words(&format!("fp2_{name}")), 16);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fields against SP1's Rust
// ---------------------------------------------------------------------------------------------

/// Fq, Fr (sp1_gpu_plonk::fields) and Fq2 (sp1_gpu_groth16::fq2) on 2^16 random values.
#[test]
fn fields_match_sp1_rust() {
    const N: usize = 1 << 16;
    let mut rng = Rng(0xb0b0_0002);
    let a: Vec<Fq> = (0..N).map(|_| rng.fq()).collect();
    let b: Vec<Fq> = (0..N).map(|_| rng.fq()).collect();
    let (aw, bw) = (fq_words(&a), fq_words(&b));
    type FqOp = fn(Fq, Fq) -> Fq;
    let fq_ops: [(u32, &str, FqOp); 7] = [
        (0, "add", |x, y| x + y),
        (1, "sub", |x, y| x - y),
        (2, "mul", |x, y| x * y),
        (3, "sqr", |x, _| x.square()),
        (4, "neg", |x, _| -x),
        (5, "dbl", |x, _| x.double()),
        (6, "inv", |x, _| if x.is_zero() { Fq::ZERO } else { x.inv() }),
    ];
    for (op, name, f) in fq_ops {
        let want: Vec<Fq> = a.iter().zip(&b).map(|(x, y)| f(*x, *y)).collect();
        check(&format!("Fq {name}"), &field_op("b0_fp_op", op, &aw, &bw, 8), &fq_words(&want), 8);
        check(&format!("FpF {name}"), &field_op("b0_fpf_op", op, &aw, &bw, 8), &fq_words(&want), 8);
    }
    let canon: Vec<u32> = a.iter().flat_map(|x| u64s_to_u32s(&x.to_canonical())).collect();
    check("Fq from_mont", &field_op("b0_fp_op", 8, &aw, &bw, 8), &canon, 8);

    let a: Vec<Fr> = (0..N).map(|_| rng.fr()).collect();
    let b: Vec<Fr> = (0..N).map(|_| rng.fr()).collect();
    let (aw, bw) = (fr_words(&a), fr_words(&b));
    type FrOp = fn(&Fr, &Fr) -> Fr;
    let fr_ops: [(u32, &str, FrOp); 7] = [
        (0, "add", |x, y| x.add(y)),
        (1, "sub", |x, y| x.sub(y)),
        (2, "mul", |x, y| x.mul(y)),
        (3, "sqr", |x, _| x.square()),
        (4, "neg", |x, _| x.neg()),
        (5, "dbl", |x, _| x.double()),
        (6, "inv", |x, _| if x.is_zero() { Fr::ZERO } else { x.inv() }),
    ];
    for (op, name, f) in fr_ops {
        let want: Vec<Fr> = a.iter().zip(&b).map(|(x, y)| f(x, y)).collect();
        for kernel in ["b0_fr_op", "b0_frf_op", "b0_fr_f2_op"] {
            check(
                &format!("{kernel} {name}"),
                &field_op(kernel, op, &aw, &bw, 8),
                &fr_words(&want),
                8,
            );
        }
    }
    let exp: Vec<u32> = b.iter().flat_map(|y| u64s_to_u32s(&y.to_canonical())).collect();
    let want: Vec<Fr> = a.iter().zip(&b).map(|(x, y)| x.pow(&y.to_canonical())).collect();
    check("Fr pow", &field_op("b0_fr_op", 10, &aw, &exp, 8), &fr_words(&want), 8);

    let a: Vec<Fq2> = (0..N).map(|_| Fq2::new(rng.fq(), rng.fq())).collect();
    let b: Vec<Fq2> = (0..N).map(|_| Fq2::new(rng.fq(), rng.fq())).collect();
    let (aw, bw) = (fq2_words(&a), fq2_words(&b));
    type Fq2Op = fn(&Fq2, &Fq2) -> Fq2;
    let fq2_ops: [(u32, &str, Fq2Op); 7] = [
        (0, "add", |x, y| x.add(y)),
        (1, "sub", |x, y| x.sub(y)),
        (2, "mul", |x, y| x.mul(y)),
        (3, "sqr", |x, _| x.square()),
        (4, "neg", |x, _| x.neg()),
        (5, "dbl", |x, _| x.double()),
        (6, "inv", |x, _| x.inverse().unwrap_or(Fq2::ZERO)),
    ];
    for (op, name, f) in fq2_ops {
        let want: Vec<Fq2> = a.iter().zip(&b).map(|(x, y)| f(x, y)).collect();
        for kernel in ["b0_fp2_op", "b0_fp2l_op", "b0_fp2rh_op"] {
            check(
                &format!("{kernel} {name}"),
                &field_op(kernel, op, &aw, &bw, 16),
                &fq2_words(&want),
                16,
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Curves against gnark and SP1's Rust
// ---------------------------------------------------------------------------------------------

/// Field width in words: 8 (G1) or 16 (G2).
fn one_words(fw: usize) -> Vec<u32> {
    let mut v = u64s_to_u32s(&Fq::ONE.0).to_vec();
    v.resize(fw, 0);
    v
}

/// Xyzz::from_affine on the host: (x, y, 1, 1), infinity (0, 0) -> all zero.
fn xyzz_of_affine(aff: &[u32], fw: usize) -> Vec<u32> {
    let one = one_words(fw);
    aff.chunks(2 * fw)
        .flat_map(|p| {
            if p.iter().all(|&w| w == 0) {
                vec![0; 4 * fw]
            } else {
                [p, &one, &one].concat()
            }
        })
        .collect()
}

/// Every Xyzz -> affine through the kernel's to_affine (op 7).
fn to_affine(kernel: &str, fw: usize, xyzz: &[u32]) -> Vec<u32> {
    let n = xyzz.len() / (4 * fw);
    let z = vec![0u32; 4 * fw * n];
    curve_op(kernel, 7, fw, n, [xyzz, &z, &z, &z, &vec![0; n]]).1
}

/// G1/G2 point ops in Xyzz (bn254.h, and over bn254_fast.h's FpF / Fp2L), against gnark's affine
/// results: mixed add (from affine and from a random-Z Jacobian), full add, dbl, dbl_affine, neg,
/// from_jacobian, to_jacobian, mul_small; edge cases P + P, P + (−P), ∞ + P, P + ∞, ∞ + ∞, k = 0..7.
/// The FpF / Fp2L instantiations must give the same Xyzz bits as Fp / Fp2.
#[test]
fn curves_match_gnark() {
    for (g, fw, kernels) in
        [("g1", 8usize, ["b0_g1_op", "b0_g1w_op"]), ("g2", 16usize, ["b0_g2_op", "b0_g2w_op"])]
    {
        let p = vec_words(&format!("{g}_p"));
        let q = vec_words(&format!("{g}_q"));
        let pj = vec_words(&format!("{g}_pj"));
        let k = vec_words(&format!("{g}_k"));
        let n = p.len() / (2 * fw);
        let (add, dbl, neg, mul) = (
            vec_words(&format!("{g}_add")),
            vec_words(&format!("{g}_dbl")),
            vec_words(&format!("{g}_neg")),
            vec_words(&format!("{g}_mul")),
        );
        let xp = xyzz_of_affine(&p, fw);
        let xq = xyzz_of_affine(&q, fw);
        let zero = vec![0u32; 4 * fw * n];
        let mut xyzz_bits: Vec<Vec<Vec<u32>>> = Vec::new();
        for kernel in kernels {
            let op = |op: u32, a: &[u32], b: &[u32], c: &[u32], d: &[u32]| {
                curve_op(kernel, op, fw, n, [a, b, c, d, &k])
            };
            let mut bits = Vec::new();
            // from_jacobian(pj) is p, with ZZ != 1.
            let (xpj, _, _) = op(6, &zero, &zero, &zero, &pj);
            check(&format!("{kernel} from_jacobian"), &to_affine(kernel, fw, &xpj), &p, 2 * fw);
            check(
                &format!("{kernel} jacobian->affine"),
                &op(10, &zero, &zero, &zero, &pj).1,
                &p,
                2 * fw,
            );
            let (x, _, _) = op(0, &xp, &q, &zero, &zero);
            check(&format!("{kernel} add_affine"), &to_affine(kernel, fw, &x), &add, 2 * fw);
            bits.push(x);
            let (x, _, _) = op(0, &xpj, &q, &zero, &zero);
            check(
                &format!("{kernel} add_affine (Z != 1)"),
                &to_affine(kernel, fw, &x),
                &add,
                2 * fw,
            );
            bits.push(x);
            let (x, _, _) = op(1, &xpj, &zero, &xq, &zero);
            check(&format!("{kernel} add"), &to_affine(kernel, fw, &x), &add, 2 * fw);
            bits.push(x);
            let (x, _, _) = op(2, &xpj, &zero, &zero, &zero);
            check(&format!("{kernel} dbl"), &to_affine(kernel, fw, &x), &dbl, 2 * fw);
            bits.push(x);
            let (x, _, _) = op(3, &zero, &p, &zero, &zero);
            check(&format!("{kernel} dbl_affine"), &to_affine(kernel, fw, &x), &dbl, 2 * fw);
            bits.push(x);
            let (x, _, _) = op(4, &xpj, &zero, &zero, &zero);
            check(&format!("{kernel} neg"), &to_affine(kernel, fw, &x), &neg, 2 * fw);
            bits.push(x);
            let (x, _, _) = op(5, &zero, &p, &zero, &zero);
            check(&format!("{kernel} from_affine"), &x, &xp, 4 * fw);
            let (x, _, _) = op(9, &xpj, &zero, &zero, &zero);
            check(&format!("{kernel} mul_small"), &to_affine(kernel, fw, &x), &mul, 2 * fw);
            bits.push(x);
            // to_jacobian(from_jacobian(pj)), then SP1's Rust to_affine: p again.
            let (_, _, jac) = op(8, &xpj, &zero, &zero, &zero);
            let back: Vec<u32> = jac
                .chunks(3 * fw)
                .flat_map(|j| {
                    if fw == 8 {
                        let pt = G1Jacobian {
                            x: fq_of(&j[0..8]),
                            y: fq_of(&j[8..16]),
                            z: fq_of(&j[16..24]),
                        };
                        let a = pt.to_affine();
                        fq_words(&[a.x, a.y])
                    } else {
                        let pt = G2Jacobian {
                            x: fq2_of(&j[0..16]),
                            y: fq2_of(&j[16..32]),
                            z: fq2_of(&j[32..48]),
                        };
                        let a = pt.to_affine();
                        fq2_words(&[a.x, a.y])
                    }
                })
                .collect();
            check(&format!("{kernel} to_jacobian -> SP1 to_affine"), &back, &p, 2 * fw);
            xyzz_bits.push(bits);
        }
        // The fast-field instantiation computes the same Xyzz bits, op by op.
        for (i, (x, y)) in xyzz_bits[0].iter().zip(&xyzz_bits[1]).enumerate() {
            check(
                &format!("{g} {} vs {} Xyzz bits, case {i}", kernels[0], kernels[1]),
                y,
                x,
                4 * fw,
            );
        }
        if g == "g2" {
            // pair:: (one G2 value on two lanes): add_affine and dbl_affine, the same bits as Fp2L.
            let pair = |op: u32, a: &[u32], b: &[u32]| {
                let pr = Params { count: n as u32, op, k: 0 };
                let threads = (2 * n as u32).div_ceil(32) * 32;
                dispatch("b0_g2_pair_op", &[(3, a), (4, b)], &[(0, 4 * fw * n)], 8, pr, threads)
                    .remove(0)
            };
            let (xpj, _, _) = curve_op("b0_g2_op", 6, fw, n, [&zero, &zero, &zero, &pj, &k]);
            let x = pair(0, &xpj, &q);
            check("pair add_affine (Z != 1)", &x, &xyzz_bits[1][1], 4 * fw);
            check("pair add_affine -> affine", &to_affine("b0_g2_op", fw, &x), &add, 2 * fw);
            let x = pair(3, &zero, &p);
            check("pair dbl_affine", &x, &xyzz_bits[1][4], 4 * fw);
        }
    }
}

/// G1 (sp1_gpu_plonk::g1) and G2 (sp1_gpu_groth16::g2) Jacobian add / add_affine / double from
/// SP1's Rust, on gnark's random points, against the GPU's Xyzz results (as affine).
#[test]
fn curves_match_sp1_rust() {
    for (g, fw) in [("g1", 8usize), ("g2", 16usize)] {
        let p = vec_words(&format!("{g}_p"));
        let q = vec_words(&format!("{g}_q"));
        let n = p.len() / (2 * fw);
        let kernel = format!("b0_{g}_op");
        let zero = vec![0u32; 4 * fw * n];
        let k = vec![0u32; n];
        let (xp, xq) = (xyzz_of_affine(&p, fw), xyzz_of_affine(&q, fw));
        let gpu_add =
            to_affine(&kernel, fw, &curve_op(&kernel, 1, fw, n, [&xp, &zero, &xq, &zero, &k]).0);
        let gpu_madd =
            to_affine(&kernel, fw, &curve_op(&kernel, 0, fw, n, [&xp, &q, &zero, &zero, &k]).0);
        let gpu_dbl =
            to_affine(&kernel, fw, &curve_op(&kernel, 2, fw, n, [&xp, &zero, &zero, &zero, &k]).0);
        let (mut add, mut madd, mut dbl) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            let (pw, qw) = (&p[2 * fw * i..2 * fw * (i + 1)], &q[2 * fw * i..2 * fw * (i + 1)]);
            if fw == 8 {
                let pa = G1Affine { x: fq_of(&pw[..8]), y: fq_of(&pw[8..]) };
                let qa = G1Affine { x: fq_of(&qw[..8]), y: fq_of(&qw[8..]) };
                let aff = |j: G1Jacobian| {
                    let a = j.to_affine();
                    fq_words(&[a.x, a.y])
                };
                add.extend(aff(pa.to_jacobian().add(&qa.to_jacobian())));
                madd.extend(aff(pa.to_jacobian().add_affine(&qa)));
                dbl.extend(aff(pa.to_jacobian().double()));
            } else {
                let pa = G2Affine { x: fq2_of(&pw[..16]), y: fq2_of(&pw[16..]) };
                let qa = G2Affine { x: fq2_of(&qw[..16]), y: fq2_of(&qw[16..]) };
                let aff = |j: G2Jacobian| {
                    let a = j.to_affine();
                    fq2_words(&[a.x, a.y])
                };
                add.extend(aff(pa.to_jacobian().add(&qa.to_jacobian())));
                dbl.extend(aff(pa.to_jacobian().double()));
                // SP1's G2 add_affine has no P + (−P) branch (h = 0, r != 0 gives Z = 0 by the
                // formula, which to_affine maps to infinity): the same result.
                madd.extend(aff(pa.to_jacobian().add_affine(&qa)));
            }
        }
        check(&format!("{g} add vs SP1 Rust"), &gpu_add, &add, 2 * fw);
        check(&format!("{g} add_affine vs SP1 Rust"), &gpu_madd, &madd, 2 * fw);
        check(&format!("{g} dbl vs SP1 Rust"), &gpu_dbl, &dbl, 2 * fw);
    }
}

// ---------------------------------------------------------------------------------------------
// G-IR coverage kernels
// ---------------------------------------------------------------------------------------------

/// Every group of `w` words of `v`, interleaved: element i's `groups` outputs are contiguous.
fn group(outs: &[Vec<u32>], w: usize) -> Vec<u32> {
    let n = outs[0].len() / w;
    (0..n).flat_map(|i| outs.iter().flat_map(move |o| o[w * i..w * (i + 1)].to_vec())).collect()
}

/// The gate kernels (metal/tests/bn254/b0_gate_*.metal, which the G-IR gates scan) compute what
/// the conformance kernels and gnark compute, so the gated IR is code that is tested.
#[test]
fn gate_kernels_match() {
    // Fields, on gnark's Fr vectors (below r, so valid Fp and Fr inputs).
    let a = vec_words("fr_a");
    let b = vec_words("fr_b");
    let n = a.len() / 8;
    let pr = Params { count: n as u32, op: 0, k: 0 };
    let got = dispatch("b0_gate_fields", &[(1, &a), (2, &b)], &[(0, 18 * 8 * n)], 3, pr, n as u32)
        .remove(0);
    let fp = |op| field_op("b0_fp_op", op, &a, &b, 8);
    let canon_b = field_op("b0_fp_op", 8, &b, &b, 8);
    let flags: Vec<u32> = (0..n)
        .flat_map(|i| {
            let (x, y) = (&a[8 * i..8 * i + 8], &b[8 * i..8 * i + 8]);
            let mut f = [0u32; 8];
            f[0] = 1;
            f[1] = (x == y) as u32;
            f
        })
        .collect();
    let fr_mul = field_op("b0_fr_op", 2, &a, &b, 8);
    let want = group(
        &[
            fp(0),
            fp(1),
            fp(2),
            fp(3),
            fp(4),
            fp(5),
            fp(6),
            field_op("b0_fp_op", 10, &a, &canon_b, 8),
            fp(8),
            fp(7),
            flags,
            fp(2),
            fp(3),
            fp(1),
            fp(2),
            fp(2),
            field_op("b0_fr_op", 0, &fr_mul, &fr_mul, 8),
            field_op("b0_fr_op", 6, &a, &b, 8),
        ],
        8,
    );
    check("b0_gate_fields", &got, &want, 18 * 8);

    let a = vec_words("fp2_a");
    let b = vec_words("fp2_b");
    let n = a.len() / 16;
    let pr = Params { count: n as u32, op: 0, k: 0 };
    let got =
        dispatch("b0_gate_fp2", &[(1, &a), (2, &b)], &[(0, 7 * 16 * n)], 3, pr, n as u32).remove(0);
    let mul = vec_words("fp2_mul");
    let want = group(
        &[
            mul.clone(),
            vec_words("fp2_sqr"),
            vec_words("fp2_inv"),
            mul.clone(),
            mul.clone(),
            mul.clone(),
            mul,
        ],
        16,
    );
    check("b0_gate_fp2", &got, &want, 7 * 16);

    for (g, fw, conf) in [("g1", 8usize, "b0_g1w_op"), ("g2", 16usize, "b0_g2w_op")] {
        let p = vec_words(&format!("{g}_p"));
        let q = vec_words(&format!("{g}_q"));
        let pj = vec_words(&format!("{g}_pj"));
        let k = vec_words(&format!("{g}_k"));
        let n = p.len() / (2 * fw);
        let zero = vec![0u32; 4 * fw * n];
        let (xpj, _, _) = curve_op(conf, 6, fw, n, [&zero, &zero, &zero, &pj, &k]);
        let xq = xyzz_of_affine(&q, fw);
        let pr = Params { count: n as u32, op: 0, k: 0 };
        let gate = |op: u32| {
            dispatch(
                &format!("b0_gate_{g}_{op}"),
                &[(1, &xpj), (2, &q), (4, &k)],
                &[(0, 4 * fw * n)],
                3,
                pr,
                n as u32,
            )
            .remove(0)
        };
        let conf_op = |op: u32, a: &[u32], b: &[u32], c: &[u32]| {
            curve_op(conf, op, fw, n, [a, b, c, &zero, &k]).0
        };
        for (op, want) in [
            (0, conf_op(0, &xpj, &q, &zero)),
            (1, conf_op(1, &xpj, &zero, &xq)),
            (2, conf_op(2, &xpj, &zero, &zero)),
            (3, conf_op(3, &zero, &q, &zero)),
            (4, conf_op(4, &xpj, &zero, &zero)),
            (6, conf_op(9, &xpj, &zero, &zero)),
        ] {
            check(&format!("b0_gate_{g}_{op}"), &gate(op), &want, 4 * fw);
        }
        check(&format!("b0_gate_{g}_5"), &to_affine(conf, fw, &gate(5)), &p, 2 * fw);
        let aff: Vec<u32> = gate(7).chunks(4 * fw).flat_map(|c| c[..2 * fw].to_vec()).collect();
        check(&format!("b0_gate_{g}_7"), &aff, &p, 2 * fw);
        if g == "g1" {
            let (xp, _, _) = curve_op("b0_g1_op", 6, fw, n, [&zero, &zero, &zero, &pj, &k]);
            let got = dispatch(
                "b0_gate_g1_fp",
                &[(1, &xp), (2, &q)],
                &[(0, 4 * fw * n)],
                3,
                pr,
                n as u32,
            )
            .remove(0);
            check(
                "b0_gate_g1_fp",
                &got,
                &curve_op("b0_g1_op", 0, fw, n, [&xp, &q, &zero, &zero, &k]).0,
                4 * fw,
            );
        } else {
            let threads = (2 * n as u32).div_ceil(32) * 32;
            let got = dispatch(
                "b0_gate_g2_pair",
                &[(1, &xpj), (2, &q)],
                &[(0, 4 * fw * n)],
                3,
                pr,
                threads,
            )
            .remove(0);
            check("b0_gate_g2_pair", &got, &conf_op(0, &xpj, &q, &zero), 4 * fw);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// SP1's proving key
// ---------------------------------------------------------------------------------------------

fn pk_path() -> PathBuf {
    match std::env::var_os("SP1_B0_PK") {
        Some(p) => PathBuf::from(p),
        None => dirs_home().join(".sp1/circuits/groth16/v6.1.0/groth16_pk.bin"),
    }
}

fn dirs_home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").expect("HOME"))
}

fn pk_meta(dir: &Path) -> std::collections::HashMap<String, String> {
    std::fs::read_to_string(dir.join("pk_meta.txt"))
        .unwrap()
        .lines()
        .filter_map(|l| l.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect()
}

/// SP1's Groth16 proving key (gnark ProvingKey dump) read in the headers' layout: every sampled
/// point of G1.A/B/Z/K and G2.B (first, last and strided samples, plus every infinity), and the
/// five scalar points, are canonical and on their curve when read as `Affine<Fp>` / `Affine<Fp2>`;
/// from_mont of the dump's words equals SP1's export bytes (writeG1File / writeG2File), to_mont of
/// the export equals the dump, and SP1's Rust loader (types.rs load_g1/g2_points:
/// `Fq::from_bn254fq_canonical`, G2 words A1-first swapped) gives the dump's words too. The domain
/// generator omega: omega^(2^k) = 1, omega^(2^(k−1)) = −1, its canonical bytes match.
///
/// `#[ignore]`: reads the 5.86 GB key (about 14 s and 3.3 GB of host memory in the Go sampler).
/// `SP1_B0_PK_SAMPLE=<dir>` reuses a sample written by `go run . pk -pk <key> -out <dir>`.
#[test]
#[ignore]
fn sp1_proving_key_layout_matches_the_headers() {
    let dir = match std::env::var_os("SP1_B0_PK_SAMPLE") {
        Some(d) => PathBuf::from(d),
        None => {
            let pk = pk_path();
            assert!(pk.is_file(), "{} missing (V2 installs it)", pk.display());
            let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("b0_pk_sample");
            run_gnark_tool(&[
                "pk",
                "-pk",
                pk.to_str().unwrap(),
                "-out",
                dir.to_str().unwrap(),
                "-samples",
                "4096",
            ]);
            dir
        }
    };
    let meta = pk_meta(&dir);
    let get = |k: &str| -> u64 { meta[k].parse().unwrap_or_else(|_| panic!("{k}={}", meta[k])) };
    eprintln!("pk meta: {meta:?}");
    assert_eq!(get("consumed_bytes"), get("file_bytes"), "the dump layout was not read to its end");
    assert_eq!(get("mask_infinity_a"), get("nb_infinity_a"));
    assert_eq!(get("mask_infinity_b"), get("nb_infinity_b"));
    let nb_wires = get("nb_wires");
    let domain = get("domain_cardinality");
    assert!(domain.is_power_of_two());
    // SP1's loader's size checks (types.rs Groth16ProvingData::load) on the dump's lengths.
    assert_eq!(get("g1_a_len"), nb_wires - get("nb_infinity_a"));
    assert_eq!(get("g1_b_len"), nb_wires - get("nb_infinity_b"));
    assert_eq!(get("g2_b_len"), nb_wires - get("nb_infinity_b"));
    assert_eq!(get("g1_z_len"), domain - 1);

    let load = |name: &str| words(&dir.join(format!("pk_{name}.bin")));
    for (slice, g, fw) in [
        ("g1_a", "g1", 8usize),
        ("g1_b", "g1", 8),
        ("g1_z", "g1", 8),
        ("g1_k", "g1", 8),
        ("g2_b", "g2", 16),
        ("scalars_g1", "g1", 8),
        ("scalars_g2", "g2", 16),
    ] {
        if !slice.starts_with("scalars") {
            assert_eq!(get(&format!("{slice}_noncanonical")), 0, "{slice}");
            assert_eq!(get(&format!("{slice}_sample_offcurve")), 0, "{slice} (gnark IsOnCurve)");
        }
        let raw = load(&format!("{slice}_raw"));
        let export = load(&format!("{slice}_export"));
        let n = raw.len() / (2 * fw);
        assert!(n > 0, "{slice}: empty sample");
        // The export's G2 words are [X.A1, X.A0, Y.A1, Y.A0]: SP1's loader swaps them; do the same.
        let export_c0c1: Vec<u32> = if fw == 16 {
            export
                .chunks(32)
                .flat_map(|p| [&p[8..16], &p[0..8], &p[24..32], &p[16..24]].concat())
                .collect()
        } else {
            export.clone()
        };
        let pr = Params { count: n as u32, op: 0, k: 0 };
        let mut o = dispatch(
            &format!("b0_pk_{g}_check"),
            &[(3, &raw), (4, &export_c0c1)],
            &[(0, n), (1, raw.len()), (2, raw.len())],
            5,
            pr,
            n as u32,
        );
        let mont = o.pop().unwrap();
        let canon = o.pop().unwrap();
        let flags = o.pop().unwrap();
        let mut infinities = 0;
        for (i, f) in flags.iter().enumerate() {
            assert_eq!(f & 1, 1, "{slice} sample {i}: a raw coordinate is not canonical");
            let inf = f & 2 != 0;
            infinities += inf as usize;
            assert!(inf || f & 4 != 0, "{slice} sample {i}: not on the curve");
            assert_eq!(f & 8, 8, "{slice} sample {i}: to_mont(export) != dump");
        }
        if slice.starts_with("g") {
            let want = if get(&format!("{slice}_infinities")) > 0 { 1 } else { 0 };
            assert_eq!((infinities > 0) as u32, want, "{slice}: infinities in the sample");
        }
        check(&format!("{slice} from_mont(dump) = export"), &canon, &export_c0c1, 2 * fw);
        check(&format!("{slice} to_mont(export) = dump"), &mont, &raw, 2 * fw);
        // SP1's Rust loader on the export bytes gives the dump's words.
        let loaded: Vec<u32> = export_c0c1
            .chunks(8)
            .flat_map(|c| {
                Fq::from_bn254fq_canonical(&BN254Fq { limbs: c.try_into().unwrap() })
                    .to_bn254fq_raw()
                    .limbs
            })
            .collect();
        check(&format!("{slice} SP1 loader(export) = dump"), &loaded, &raw, 2 * fw);
        eprintln!("{slice}: {n} points checked, {infinities} at infinity");
    }

    // omega (pk.Domain.Generator): raw Montgomery then canonical limbs.
    let om = load("omega");
    let k = domain.trailing_zeros();
    let o =
        dispatch("b0_omega", &[(1, &om[0..8])], &[(0, 32)], 2, Params { count: 1, op: 0, k }, 1)
            .remove(0);
    let one = u64s_to_u32s(&Fr::ONE.0);
    let minus_one = u64s_to_u32s(&Fr::ONE.neg().0);
    assert_eq!(&o[0..8], &one, "omega^(2^{k}) != 1");
    assert_eq!(&o[8..16], &minus_one, "omega^(2^{}) != -1", k - 1);
    assert_eq!(&o[16..24], &om[8..16], "omega's canonical limbs");
    assert_eq!(&o[24..32], &one, "omega^5: F2 bn254_t vs bn254::Fr");
    // SP1's metadata loader (load_single_fr: canonical LE -> Fr::from_bn254fr) gives the dump's.
    let fr = Fr::from_canonical(&u32s_to_u64s(&om[8..16]));
    assert_eq!(u64s_to_u32s(&fr.0), om[0..8], "SP1 load_single_fr(omega) != dump");
}

/// Peak GPU-resident bytes and phys_footprint of the suite (G-MEM; runs last alphabetically in
/// a single-threaded run).
#[test]
fn zz_memory_report() {
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        fn getpid() -> i32;
    }
    let mut buf = [0u64; 64];
    // SAFETY: RUSAGE_INFO_V4 (4) fills a rusage_info_v4 (37 words) into a 64-word buffer.
    let rc = unsafe { proc_pid_rusage(getpid(), 4, buf.as_mut_ptr()) };
    assert_eq!(rc, 0, "proc_pid_rusage");
    println!(
        "B0 G-MEM: peak GPU-resident (device currentAllocatedSize) {} B, phys_footprint {} B \
         (lifetime max {} B)",
        PEAK_RESIDENT.load(Ordering::Relaxed),
        buf[9],
        buf[30]
    );
}
