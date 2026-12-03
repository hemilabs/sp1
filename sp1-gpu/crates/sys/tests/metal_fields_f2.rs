//! F2: conformance of the MSL headers `metal/include/fields/{septic,bn254_fr}.h` with the Rust
//! references (docs/metal-port/PLAN.md section 6, wave 1, item F2; gate G-BX):
//! - the KoalaBear septic extension against `sp1_hypercube::septic_extension::SepticExtension`;
//! - the septic curve and digests against `sp1_hypercube::{septic_curve, septic_digest}`;
//! - BN254 Fr against `slop_bn254::Bn254Fr` (p3-bn254-fr).
//!
//! The kernels in `tests/metal_f2/` are compiled with H0's build module and the production flags
//! (`-std=metal3.2 -O2 -mmacosx-version-min=<METAL_MACOS_MIN>`); they are not part of
//! `sp1_gpu.metallib`. Every output word is compared bit for bit (Montgomery form), and the first
//! difference names the op, the index and the inputs.
//!
//! Run it under `gpu-run --light` (it allocates a few tens of MiB on the GPU). Set
//! `SP1_F2_REPEAT=<n>` to run the random suites with n seeds (G-DET).
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use build_metal::{MacosMin, MetalBuild, MetalToolchain};
use metal::{Device, FunctionConstantValues, Library, MTLDataType, MTLResourceOptions, MTLSize};
use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField, PrimeField32};
use slop_bn254::Bn254Fr;
use sp1_gpu_sys::metal::METAL_MACOS_MIN;
use sp1_hypercube::septic_curve::{SepticCurve, SepticCurveComplete};
use sp1_hypercube::septic_digest::SepticDigest;
use sp1_hypercube::septic_extension::SepticExtension;
use sp1_primitives::SP1Field as KoalaBear;

type Ext = SepticExtension<KoalaBear>;
type Point = SepticCurve<KoalaBear>;

const P: u32 = 0x7f00_0001;

// ---------------------------------------------------------------------------------------------
// GPU plumbing
// ---------------------------------------------------------------------------------------------

struct Gpu {
    device: Device,
    library: Library,
}

fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_fields_f2");
        std::fs::create_dir_all(&out_dir).unwrap();
        let build = MetalBuild {
            crate_dir: crate_dir.clone(),
            kernels_dir: crate_dir.join("tests/metal_f2"),
            include_dirs: vec![crate_dir.join("metal/include")],
            out_dir,
            cache_dir: None,
            macos_min: MacosMin::parse(Some(METAL_MACOS_MIN)).unwrap(),
            debug_sources: false,
            jobs: Some(2),
        };
        let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
        let tc = MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain");
        let output = build.build(&tc).expect("F2 conformance kernels compile");
        // Both headers are inputs of the library's key, and the build record exists.
        for header in ["fields/septic.h", "fields/bn254_fr.h"] {
            assert!(output.inputs.iter().any(|p| p.ends_with(header)), "{header} not in the key");
        }
        assert!(output.buildinfo.is_file());
        eprintln!("F2 conformance library: {:?}, key {}", output.origin, output.key);
        let device = Device::system_default().expect("no Metal device");
        let library = device
            .new_library_with_data(&std::fs::read(&output.metallib).unwrap())
            .expect("F2 conformance metallib loads");
        Gpu { device, library }
    })
}

/// Runs `kernel` over n threads (threadgroups of 64), with the function constant `F2_OP = op`
/// when given. The buffers are `inputs`, then the output (`out_words` words, prefilled with a
/// sentinel), then `scalars` as `constant uint&`.
fn dispatch(
    kernel: &str,
    inputs: &[&[u32]],
    out_words: usize,
    op: Option<u32>,
    scalars: &[u32],
    n: u32,
) -> Vec<u32> {
    let gpu = gpu();
    let constants = op.map(|op| {
        let values = FunctionConstantValues::new();
        values.set_constant_value_at_index((&op as *const u32).cast(), MTLDataType::UInt, 0);
        values
    });
    let function = gpu
        .library
        .get_function(kernel, constants)
        .unwrap_or_else(|e| panic!("{kernel} with F2_OP={op:?}: {e}"));
    let pipeline = gpu.device.new_compute_pipeline_state_with_function(&function).unwrap();
    let opts = MTLResourceOptions::StorageModeShared;
    let bufs: Vec<_> = inputs
        .iter()
        .map(|words| {
            // A zero-length input still needs a buffer to bind.
            let len = (words.len().max(1) * 4) as u64;
            let buf = gpu.device.new_buffer(len, opts);
            // SAFETY: the buffer is shared, at least words.len() u32 long, and not in use.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr(),
                    buf.contents() as *mut u32,
                    words.len(),
                )
            };
            buf
        })
        .collect();
    let out = gpu.device.new_buffer((out_words.max(1) * 4) as u64, opts);
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts_mut(out.contents() as *mut u32, out_words) }.fill(SENTINEL);

    let queue = gpu.device.new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipeline);
    let mut slot = 0;
    for buf in &bufs {
        enc.set_buffer(slot, Some(buf), 0);
        slot += 1;
    }
    enc.set_buffer(slot, Some(&out), 0);
    slot += 1;
    for s in scalars {
        enc.set_bytes(slot, 4, (s as *const u32).cast());
        slot += 1;
    }
    enc.dispatch_thread_groups(MTLSize::new(n.div_ceil(64) as u64, 1, 1), MTLSize::new(64, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{kernel}");
    // G-MEM: the process's GPU-resident bytes while this dispatch's buffers are alive.
    let resident = gpu.device.current_allocated_size();
    if resident > PEAK_RESIDENT.fetch_max(resident, Ordering::Relaxed) {
        eprintln!("F2 peak GPU-resident bytes so far: {resident}");
    }
    // SAFETY: the command buffer has completed, so the GPU no longer writes the buffer.
    unsafe { std::slice::from_raw_parts(out.contents() as *const u32, out_words) }.to_vec()
}

const SENTINEL: u32 = 0xdead_beef;

static PEAK_RESIDENT: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

/// splitmix64 (no rand dependency in sp1-gpu-sys).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    fn kb(&mut self) -> KoalaBear {
        KoalaBear::from_canonical_u32((self.next_u64() % P as u64) as u32)
    }
    fn ext(&mut self) -> Ext {
        SepticExtension(std::array::from_fn(|_| self.kb()))
    }
    fn fr(&mut self) -> Bn254Fr {
        fr_from_limbs(std::array::from_fn(|_| self.next_u32()))
    }
}

fn seeds() -> Vec<u64> {
    let repeat: u64 = std::env::var("SP1_F2_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    (0..repeat).map(|k| 0xf2f2_0000 + k).collect()
}

/// The Montgomery word of a KoalaBear (its in-memory representation; KoalaBear is
/// `repr(transparent)` over that u32).
fn kb_word(x: KoalaBear) -> u32 {
    // SAFETY: KoalaBear is #[repr(transparent)] over its u32 Montgomery value.
    unsafe { std::mem::transmute::<KoalaBear, u32>(x) }
}

fn mont(x: u32) -> u32 {
    (((x as u64) << 32) % P as u64) as u32
}

fn ext_words(xs: &[Ext]) -> Vec<u32> {
    xs.iter().flat_map(|x| x.0.map(kb_word)).collect()
}

fn ext_of_canonical(v: [u32; 7]) -> Ext {
    SepticExtension(v.map(KoalaBear::from_canonical_u32))
}

fn point_words(ps: &[Point]) -> Vec<u32> {
    ps.iter().flat_map(|p| p.x.0.iter().chain(p.y.0.iter()).map(|&v| kb_word(v))).collect()
}

/// Edge elements: zero, one, -1, two, z, z^6, all-ones, all p-1, each single coefficient 1 or
/// p-1, base edge values, and z^6-coefficient values at the digest class boundaries.
fn septic_edges() -> Vec<Ext> {
    let mut v = Vec::new();
    for base in [0, 1, 2, P - 1, P - 2, (P - 1) / 2, P / 2 + 1, 1 << 24, 3, 5] {
        v.push(ext_of_canonical([base, 0, 0, 0, 0, 0, 0]));
    }
    for i in 0..7 {
        for c in [1, P - 1, 2] {
            let mut a = [0; 7];
            a[i] = c;
            v.push(ext_of_canonical(a));
        }
    }
    v.push(ext_of_canonical([1; 7]));
    v.push(ext_of_canonical([P - 1; 7]));
    v.push(ext_of_canonical([5, 3, 0, 0, 0, 0, P - 1])); // z^7 - 3z - 5 coefficients, negated
    let bound = 63 << 24;
    for top in [0, 1, bound, bound + 1, P - bound - 1, P - bound, P - 1] {
        v.push(ext_of_canonical([7, 11, 13, 17, 19, 23, top]));
    }
    v
}

/// Random elements, then the edges, then every pair of edges for binary ops (a and b lists).
fn septic_inputs(rng: &mut Rng, n_random: usize) -> (Vec<Ext>, Vec<Ext>) {
    let mut a: Vec<Ext> = (0..n_random).map(|_| rng.ext()).collect();
    let mut b: Vec<Ext> = (0..n_random).map(|_| rng.ext()).collect();
    let edges = septic_edges();
    for x in &edges {
        for y in &edges {
            a.push(*x);
            b.push(*y);
        }
    }
    (a, b)
}

// ---------------------------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------------------------

fn check_words(
    what: &str,
    got: &[u32],
    want: &[u32],
    stride: usize,
    inputs: &dyn Fn(usize) -> String,
) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(w) = (0..got.len()).find(|&w| got[w] != want[w]) {
        let i = w / stride;
        let bad: Vec<usize> = (0..got.len() / stride)
            .filter(|&e| got[e * stride..(e + 1) * stride] != want[e * stride..(e + 1) * stride])
            .collect();
        panic!(
            "{what}: {} of {} elements differ (last {}); first difference at element {i} (word \
             {}): got {:?}, want {:?}; inputs {}",
            bad.len(),
            got.len() / stride,
            bad.last().unwrap(),
            w % stride,
            &got[i * stride..(i + 1) * stride],
            &want[i * stride..(i + 1) * stride],
            inputs(i)
        );
    }
}

// ---------------------------------------------------------------------------------------------
// KoalaBear base field (septic.h's private septic_kb31_t)
// ---------------------------------------------------------------------------------------------

/// The conformance TUs, compiled to AIR with the production flags, keep no private-memory
/// (stack) alloca. Loop-indexed coefficient and limb arrays left as allocas gave nondeterministic
/// wrong results under MTL_SHADER_VALIDATION (notes/F2.md, "Shader validation finding"); the
/// headers write those loops out (fields/field_common.h), and this keeps it that way.
#[test]
fn headers_leave_no_private_arrays_in_the_air() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_fields_f2_ir");
    std::fs::create_dir_all(&out_dir).unwrap();
    let metal = match std::env::var_os("METAL_TC").filter(|v| !v.is_empty()) {
        Some(tc) => PathBuf::from(tc).join("usr/bin/metal"),
        None => PathBuf::from("metal"),
    };
    for tu in ["septic_conformance", "bn254_fr_conformance"] {
        let ll = out_dir.join(format!("{tu}.ll"));
        let status = std::process::Command::new(&metal)
            .arg("-std=metal3.2")
            .arg("-O2")
            .arg(format!("-mmacosx-version-min={METAL_MACOS_MIN}"))
            .arg("-I")
            .arg(crate_dir.join("metal/include"))
            .args(["-S", "-emit-llvm"])
            .arg(crate_dir.join(format!("tests/metal_f2/{tu}.metal")))
            .arg("-o")
            .arg(&ll)
            .status()
            .expect("run metal (source ~/zkminer/env.sh or set METAL_TC)");
        assert!(status.success(), "{tu}: metal -S -emit-llvm failed");
        let ir = std::fs::read_to_string(&ll).unwrap();
        let allocas: Vec<&str> = ir.lines().filter(|l| l.contains(" = alloca ")).collect();
        assert!(ir.contains("define "), "{tu}: no kernel in the IR");
        assert!(allocas.is_empty(), "{tu}: {} allocas, first {:?}", allocas.len(), allocas[0]);
    }
}

#[test]
fn koala_bear_representation_matches() {
    for x in [0, 1, 2, P - 1, P - 2, 1 << 24, 12345] {
        assert_eq!(kb_word(KoalaBear::from_canonical_u32(x)), mont(x), "{x}");
    }
    assert_eq!(KoalaBear::order().to_u32_digits(), vec![P]);
}

#[test]
fn septic_base_field_matches_koala_bear() {
    for seed in seeds() {
        let mut rng = Rng(seed);
        let n = 1 << 18;
        let edges = [0, 1, 2, P - 1, P - 2, (P - 1) / 2, P / 2 + 1, 1 << 24, (1 << 24) + 1];
        let mut a: Vec<KoalaBear> = (0..n).map(|_| rng.kb()).collect();
        let mut b: Vec<KoalaBear> = (0..n).map(|_| rng.kb()).collect();
        for &x in &edges {
            for &y in &edges {
                a.push(KoalaBear::from_canonical_u32(x));
                b.push(KoalaBear::from_canonical_u32(y));
            }
        }
        let n = a.len() as u32;
        let aw: Vec<u32> = a.iter().map(|&x| kb_word(x)).collect();
        let bw: Vec<u32> = b.iter().map(|&x| kb_word(x)).collect();
        let exps: Vec<u32> =
            (0..a.len()).map(|i| if i % 7 == 0 { i as u32 } else { rng.next_u32() }).collect();
        let canon: Vec<u32> = (0..a.len())
            .map(|i| if i < edges.len() { edges[i] } else { (rng.next_u64() % P as u64) as u32 })
            .collect();
        type Ref<'a> = Box<dyn Fn(usize) -> u32 + 'a>;
        let ops: Vec<(u32, &str, &[u32], Ref)> = vec![
            (0, "add", &bw, Box::new(|i| kb_word(a[i] + b[i]))),
            (1, "sub", &bw, Box::new(|i| kb_word(a[i] - b[i]))),
            (2, "mul", &bw, Box::new(|i| kb_word(a[i] * b[i]))),
            (3, "neg", &bw, Box::new(|i| kb_word(-a[i]))),
            (
                4,
                "reciprocal",
                &bw,
                Box::new(|i| kb_word(a[i].try_inverse().unwrap_or(KoalaBear::zero()))),
            ),
            (5, "exp", &exps, Box::new(|i| kb_word(a[i].exp_u64(exps[i] as u64)))),
            (7, "as_canonical_u32", &bw, Box::new(|i| a[i].as_canonical_u32())),
            (8, "square", &bw, Box::new(|i| kb_word(a[i].square()))),
        ];
        for (op, name, second, reference) in ops {
            let got = dispatch("f2_kb_op", &[&aw, second], a.len(), Some(op), &[n], n);
            let want: Vec<u32> = (0..a.len()).map(reference).collect();
            check_words(&format!("kb {name}"), &got, &want, 1, &|i| {
                format!("a={} b={}", a[i], second[i])
            });
        }
        let got = dispatch("f2_kb_op", &[&canon, &bw], a.len(), Some(6), &[n], n);
        let want: Vec<u32> = canon.iter().map(|&c| mont(c)).collect();
        check_words("kb from_canonical_u32", &got, &want, 1, &|i| format!("{}", canon[i]));
    }
}

// ---------------------------------------------------------------------------------------------
// Septic extension
// ---------------------------------------------------------------------------------------------

fn frob(x: Ext) -> Ext {
    x.exp_u64(P as u64)
}

/// this^(r-1) = prod_{k=1..6} this^(p^k).
fn pow_r_1(x: Ext) -> Ext {
    let mut acc = Ext::one();
    let mut f = x;
    for _ in 1..7 {
        f = frob(f);
        acc *= f;
    }
    acc
}

/// The norm this^r, checked to be a base element.
fn norm(x: Ext) -> KoalaBear {
    let n = pow_r_1(x) * x;
    assert!(n.0[1..].iter().all(|c| c.is_zero()), "the norm of {x} is not in the base field");
    n.0[0]
}

const A_EC_LOGUP: [u32; 7] =
    [0x31415926, 0x53589793, 0x23846264, 0x33832795, 0x02884197, 0x16939937, 0x51058209];
const B_EC_LOGUP: [u32; 7] =
    [0x74944592, 0x30781640, 0x62862089, 0x9862803, 0x48253421, 0x17067982, 0x14808651];

/// The 8-word output of f2_septic_op: 7 coefficients and a flag.
fn out8(x: Ext, flag: u32) -> [u32; 8] {
    let w = x.0.map(kb_word);
    [w[0], w[1], w[2], w[3], w[4], w[5], w[6], flag]
}

type SepticRef<'a> = Box<dyn Fn(usize) -> [u32; 8] + 'a>;

fn run_septic_ops(a: &[Ext], b: &[Ext], ops: Vec<(u32, &str, SepticRef)>) {
    let aw = ext_words(a);
    let bw = ext_words(b);
    let n = a.len() as u32;
    for (op, name, reference) in ops {
        let got = dispatch("f2_septic_op", &[&aw, &bw], 8 * a.len(), Some(op), &[n], n);
        let want: Vec<u32> = (0..a.len()).flat_map(reference).collect();
        check_words(&format!("septic {name}"), &got, &want, 8, &|i| {
            format!("a={} b={}", a[i], b[i])
        });
    }
}

#[test]
fn septic_arithmetic_matches_rust() {
    for seed in seeds() {
        let mut rng = Rng(seed);
        let (a, b) = septic_inputs(&mut rng, 1 << 18);
        let (a, b) = (&a, &b);
        let a_ec = ext_of_canonical(A_EC_LOGUP);
        let b_ec = ext_of_canonical(B_EC_LOGUP);
        let ops: Vec<(u32, &str, SepticRef)> = vec![
            (0, "add", Box::new(|i| out8(a[i] + b[i], 0))),
            (1, "sub", Box::new(|i| out8(a[i] - b[i], 0))),
            (2, "mul", Box::new(|i| out8(a[i] * b[i], 0))),
            (3, "neg", Box::new(|i| out8(-a[i], 0))),
            (4, "square", Box::new(|i| out8(a[i].square(), 0))),
            (14, "curve_formula", Box::new(|i| out8(Point::curve_formula(a[i]), 0))),
            (15, "universal_hash", Box::new(move |i| out8(a[i] * a_ec + b_ec, 0))),
            (
                16,
                "is_receive/is_send/is_exception",
                Box::new(|i| {
                    let f = a[i].is_receive() as u32
                        | (a[i].is_send() as u32) << 1
                        | (a[i].is_exception() as u32) << 2;
                    out8(Ext::zero(), f)
                }),
            ),
            (17, "add base", Box::new(|i| out8(a[i] + b[i].0[0], 0))),
            (18, "sub base", Box::new(|i| out8(a[i] - b[i].0[0], 0))),
            (19, "mul base", Box::new(|i| out8(a[i] * b[i].0[0], 0))),
            (
                21,
                "== / != / is_zero",
                Box::new(|i| {
                    let f = (a[i] == b[i]) as u32
                        | ((a[i] != b[i]) as u32) << 1
                        | (a[i].is_zero() as u32) << 2;
                    out8(Ext::zero(), f)
                }),
            ),
            (22, "+= *= -=", Box::new(|i| out8((a[i] + b[i]) * a[i] - b[i], 0))),
        ];
        run_septic_ops(a, b, ops);
    }
}

#[test]
fn septic_inverse_frobenius_and_norm_match_rust() {
    for seed in seeds() {
        let mut rng = Rng(seed);
        let (a, b) = septic_inputs(&mut rng, 1 << 13);
        let (a, b) = (&a, &b);
        let inv = |x: Ext| x.try_inverse().unwrap_or(Ext::zero());
        let ops: Vec<(u32, &str, SepticRef)> = vec![
            (5, "reciprocal", Box::new(|i| out8(inv(a[i]), 0))),
            (6, "div", Box::new(|i| out8(a[i] * inv(b[i]), 0))),
            (20, "/=", Box::new(|i| out8(a[i] * inv(b[i]), 0))),
            (7, "frobenius", Box::new(|i| out8(frob(a[i]), 0))),
            (8, "double_frobenius", Box::new(|i| out8(frob(frob(a[i])), 0))),
            (9, "pow_r_1", Box::new(|i| out8(pow_r_1(a[i]), 0))),
            (10, "pow_r", Box::new(|i| out8(Ext::from_base(norm(a[i])), 0))),
        ];
        run_septic_ops(a, b, ops);
        // Rust's own inverse agrees with the reference used above.
        for x in a.iter().take(64) {
            if !x.is_zero() {
                assert_eq!(inv(*x) * *x, Ext::one());
            }
        }
    }
}

#[test]
fn septic_sqrt_matches_rust() {
    for seed in seeds() {
        let mut rng = Rng(seed);
        // Random elements (about half are squares), squares, curve_formula values (the lift_x
        // shape) and the edges.
        let mut a: Vec<Ext> = Vec::new();
        for _ in 0..(1 << 11) {
            a.push(rng.ext());
            let s = rng.ext();
            a.push(s * s);
            a.push(Point::curve_formula(rng.ext()));
        }
        a.extend(septic_edges());
        a.extend(septic_edges().into_iter().map(|x| x * x));
        let b = a.clone();
        let (a, b) = (&a, &b);
        let sqrt: Vec<Option<Ext>> = a.iter().map(|x| x.sqrt()).collect();
        let half = ((P - 1) / 2) as u64;
        let ops: Vec<(u32, &str, SepticRef)> = vec![
            (
                11,
                "sqrt_checked (Rust sqrt)",
                Box::new(|i| match sqrt[i] {
                    Some(r) => out8(r, 1),
                    None => out8(Ext::zero(), 0),
                }),
            ),
            (
                12,
                "is_square",
                Box::new(|i| {
                    let nm = norm(a[i]);
                    out8(Ext::from_base(nm), (nm.exp_u64(half) == KoalaBear::one()) as u32)
                }),
            ),
            (
                13,
                "sqrt(pow_r) as global.cu calls it",
                Box::new(|i| {
                    let nm = norm(a[i]);
                    if nm.exp_u64(half) == KoalaBear::one() {
                        out8(sqrt[i].expect("square norm but no Rust root"), 1)
                    } else {
                        out8(Ext::zero(), 0)
                    }
                }),
            ),
        ];
        run_septic_ops(a, b, ops);
        // The roots are roots, and both branches were exercised.
        let squares = sqrt.iter().filter(|r| r.is_some()).count();
        assert!(squares > a.len() / 2 && squares < a.len(), "{squares} of {}", a.len());
        for (x, r) in a.iter().zip(&sqrt) {
            if let Some(r) = r {
                assert_eq!(*r * *r, *x);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Septic curve and digests
// ---------------------------------------------------------------------------------------------

/// Distinct points on the curve: a chain dummy, dummy + start, dummy + 2 start, ...
fn curve_points(n: usize) -> Vec<Point> {
    let step = SepticDigest::<KoalaBear>::zero().0;
    let mut p = Point::dummy();
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        assert!(p.check_on_point());
        v.push(p);
        p = p.add_incomplete(step);
    }
    v
}

fn infinity() -> Point {
    SepticCurve { x: Ext::zero(), y: Ext::zero() }
}

fn complete(p: Point) -> SepticCurveComplete<KoalaBear> {
    if p == infinity() {
        SepticCurveComplete::Infinity
    } else {
        SepticCurveComplete::Affine(p)
    }
}

fn from_complete(p: SepticCurveComplete<KoalaBear>) -> Point {
    match p {
        SepticCurveComplete::Infinity => infinity(),
        SepticCurveComplete::Affine(p) => p,
    }
}

/// The 15-word output of f2_curve_op: 14 coordinates and a flag.
fn out15(p: Point, flag: u32) -> Vec<u32> {
    let mut w = point_words(&[p]);
    w.push(flag);
    w
}

#[test]
fn septic_curve_matches_rust() {
    for seed in seeds() {
        let mut rng = Rng(seed);
        let pts = curve_points(1 << 11);
        let n_rand = 1 << 12;
        // Generic pairs (distinct x), then the complete-addition cases.
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();
        for _ in 0..n_rand {
            let i = (rng.next_u64() % pts.len() as u64) as usize;
            let j = (i + 1 + (rng.next_u64() % (pts.len() as u64 - 1)) as usize) % pts.len();
            a.push(pts[i]);
            b.push(pts[j]);
            c.push(if rng.next_u32() & 1 == 0 {
                pts[i].add_incomplete(pts[j])
            } else {
                pts[(rng.next_u64() % pts.len() as u64) as usize]
            });
        }
        let generic = a.len();
        for k in 0..64 {
            let p = pts[k];
            let q = pts[k + 64];
            for (x, y) in [
                (p, p),
                (p, p.neg()),
                (p, infinity()),
                (infinity(), p),
                (infinity(), infinity()),
                (p, q),
            ] {
                a.push(x);
                b.push(y);
                c.push(q);
            }
        }
        // Off-curve points for check_on_point.
        for k in 0..64 {
            let mut p = pts[k];
            p.y.0[k % 7] += KoalaBear::one();
            a.push(p);
            b.push(pts[k + 1]);
            c.push(pts[k + 2]);
        }
        let n = a.len() as u32;
        let (aw, bw, cw) = (point_words(&a), point_words(&b), point_words(&c));
        let start = SepticDigest::<KoalaBear>::zero().0;
        let digest_start = SepticDigest::<KoalaBear>::starting_digest().0;
        type Ref<'a> = Box<dyn Fn(usize) -> Vec<u32> + 'a>;
        let (ar, br, cr) = (&a, &b, &c);
        let ops: Vec<(u32, &str, bool, Ref)> = vec![
            (0, "add_incomplete", true, Box::new(|i| out15(ar[i].add_incomplete(br[i]), 0))),
            (1, "sub_incomplete", true, Box::new(|i| out15(ar[i].sub_incomplete(br[i]), 0))),
            (2, "double", true, Box::new(|i| out15(ar[i].double(), 0))),
            (
                3,
                "complete add",
                false,
                Box::new(|i| out15(from_complete(complete(ar[i]) + complete(br[i])), 0)),
            ),
            (
                13,
                "complete +=",
                false,
                Box::new(|i| out15(from_complete(complete(ar[i]) + complete(br[i])), 0)),
            ),
            (4, "neg", false, Box::new(|i| out15(ar[i].neg(), 0))),
            (
                5,
                "check_on_point",
                false,
                Box::new(|i| out15(infinity(), ar[i].check_on_point() as u32)),
            ),
            (
                6,
                "sum_checker_x",
                true,
                Box::new(|i| {
                    out15(
                        SepticCurve {
                            x: Point::sum_checker_x(ar[i], br[i], cr[i]),
                            y: Ext::zero(),
                        },
                        0,
                    )
                }),
            ),
            (
                7,
                "sum_checker_y",
                true,
                Box::new(|i| {
                    out15(
                        SepticCurve {
                            x: Point::sum_checker_y(ar[i], br[i], cr[i]),
                            y: Ext::zero(),
                        },
                        0,
                    )
                }),
            ),
            (
                8,
                "digest add",
                true,
                Box::new(|i| out15((SepticDigest(ar[i]) + SepticDigest(br[i])).0, 0)),
            ),
            (9, "dummy_point", false, Box::new(|_| out15(Point::dummy(), 0))),
            (10, "start_point", false, Box::new(move |_| out15(start, 0))),
            (11, "digest_start_point", false, Box::new(move |_| out15(digest_start, 0))),
            (
                12,
                "is_infinity / digest is_zero / == / !=",
                false,
                Box::new(|i| {
                    let f = (ar[i] == infinity()) as u32
                        | (SepticDigest(ar[i]).is_zero() as u32) << 1
                        | ((ar[i] == br[i]) as u32) << 2
                        | ((ar[i] != br[i]) as u32) << 3;
                    out15(infinity(), f)
                }),
            ),
        ];
        for (op, name, generic_only, reference) in ops {
            let got = dispatch("f2_curve_op", &[&aw, &bw, &cw], 15 * a.len(), Some(op), &[n], n);
            let count = if generic_only { generic } else { a.len() };
            let want: Vec<u32> = (0..count).flat_map(&reference).collect();
            check_words(&format!("curve {name}"), &got[..15 * count], &want, 15, &|i| {
                format!("p={:?} q={:?} s={:?}", ar[i], br[i], cr[i])
            });
        }
        // The sum checkers vanish on p3 = p1 + p2.
        // (The exception cases past `generic` get the point itself, so nothing inverts zero.)
        let sums: Vec<Point> = (0..a.len())
            .map(|i| if i < generic { a[i].add_incomplete(b[i]) } else { a[i] })
            .collect();
        let got = dispatch(
            "f2_curve_op",
            &[&aw, &bw, &point_words(&sums)],
            15 * a.len(),
            Some(6),
            &[n],
            n,
        );
        assert!(got[..15 * generic].chunks(15).all(|w| w[..7].iter().all(|&v| v == 0)));
        // Every op wrote its whole output (no sentinel left).
        assert!(!got.contains(&SENTINEL));
    }
}

#[test]
fn septic_curve_through_threadgroup_memory() {
    let pts = curve_points(256);
    let got =
        dispatch("f2_curve_threadgroup", &[&point_words(&pts)], 14 * pts.len(), None, &[256], 256);
    let want: Vec<Point> =
        (0..pts.len()).map(|i| from_complete(complete(pts[i]) + complete(pts[i ^ 1]))).collect();
    check_words("curve via threadgroup", &got, &point_words(&want), 14, &|i| format!("{i}"));
}

#[test]
fn dispatch_shapes_leave_other_slots_untouched() {
    let mut rng = Rng(0x5a5e);
    for n in [1u32, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025] {
        let a: Vec<Ext> = (0..1100).map(|_| rng.ext()).collect();
        let b: Vec<Ext> = (0..1100).map(|_| rng.ext()).collect();
        let got =
            dispatch("f2_septic_op", &[&ext_words(&a), &ext_words(&b)], 8 * 1100, Some(2), &[n], n);
        for i in 0..1100 {
            let w = &got[8 * i..8 * i + 8];
            if (i as u32) < n {
                assert_eq!(w, out8(a[i] * b[i], 0), "n={n} i={i}");
            } else {
                assert!(w.iter().all(|&v| v == SENTINEL), "n={n}: slot {i} written");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// BN254 Fr
// ---------------------------------------------------------------------------------------------

const FR_R: [u32; 8] = [
    0xf0000001, 0x43e1f593, 0x79b97091, 0x2833e848, 0x8181585d, 0xb85045b6, 0xe131a029, 0x30644e72,
];

/// The integer sum limbs[i] * 2^(32 i), reduced mod r.
fn fr_from_limbs(limbs: [u32; 8]) -> Bn254Fr {
    let base = Bn254Fr::from_canonical_u64(1 << 32);
    limbs.iter().rev().fold(Bn254Fr::zero(), |acc, &l| acc * base + Bn254Fr::from_canonical_u32(l))
}

fn fr_canonical(x: Bn254Fr) -> [u32; 8] {
    let digits = x.as_canonical_biguint().to_u32_digits();
    std::array::from_fn(|i| digits.get(i).copied().unwrap_or(0))
}

/// R = 2^256 mod r.
fn fr_r() -> Bn254Fr {
    Bn254Fr::from_canonical_u64(1 << 32).exp_u64(8)
}

/// Montgomery limbs (the in-memory representation): canonical(x * R).
fn fr_mont(x: Bn254Fr) -> [u32; 8] {
    fr_canonical(x * fr_r())
}

/// limbs >= r as integers.
fn limbs_ge_r(l: &[u32; 8]) -> bool {
    for i in (0..8).rev() {
        if l[i] != FR_R[i] {
            return l[i] > FR_R[i];
        }
    }
    true
}

#[test]
fn bn254_fr_representation_matches() {
    let mut rng = Rng(7);
    for x in [Bn254Fr::zero(), Bn254Fr::one(), -Bn254Fr::one(), rng.fr(), rng.fr()] {
        // SAFETY: Bn254Fr is a single [u64; 4] (ff's PrimeField derive); the sizes match, and the
        // GPU crates already copy Bn254Fr buffers to the device byte for byte.
        let raw = unsafe { std::mem::transmute::<Bn254Fr, [u32; 8]>(x) };
        assert_eq!(raw, fr_mont(x));
    }
    let mut r_minus_1 = FR_R;
    r_minus_1[0] -= 1;
    assert_eq!(fr_canonical(-Bn254Fr::one()), r_minus_1);
}

fn fr_edges() -> Vec<Bn254Fr> {
    let r_minus = |k: u32| -Bn254Fr::from_canonical_u32(k);
    let mut v = vec![
        Bn254Fr::zero(),
        Bn254Fr::one(),
        Bn254Fr::two(),
        r_minus(1),
        r_minus(2),
        Bn254Fr::from_canonical_u32(u32::MAX),
        Bn254Fr::from_canonical_u64(u64::MAX),
        Bn254Fr::from_canonical_u64(1 << 32).exp_u64(4),
        Bn254Fr::two().inverse(), // (r + 1) / 2
        fr_r(),
        fr_r().inverse(),
        fr_from_limbs([u32::MAX; 8]),
    ];
    for i in 0..8 {
        let mut l = [0; 8];
        l[i] = 1;
        v.push(fr_from_limbs(l));
        l[i] = u32::MAX;
        v.push(fr_from_limbs(l));
    }
    v
}

#[test]
fn bn254_fr_matches_rust() {
    for seed in seeds() {
        let mut rng = Rng(seed);
        let n_random = 1 << 16;
        let mut a: Vec<Bn254Fr> = (0..n_random).map(|_| rng.fr()).collect();
        let mut b: Vec<Bn254Fr> = (0..n_random).map(|_| rng.fr()).collect();
        let edges = fr_edges();
        for x in &edges {
            for y in &edges {
                a.push(*x);
                b.push(*y);
            }
        }
        let len = a.len();
        let n = len as u32;
        let aw: Vec<u32> = a.iter().flat_map(|&x| fr_mont(x)).collect();
        let bw: Vec<u32> = b.iter().flat_map(|&x| fr_mont(x)).collect();
        // Raw 256-bit integers (any value, many >= r) for the reducing conversions and gte_p.
        let mut raw: Vec<[u32; 8]> =
            (0..len).map(|_| std::array::from_fn(|_| rng.next_u32())).collect();
        raw[0] = FR_R;
        raw[1] = [u32::MAX; 8];
        raw[2] = [0; 8];
        raw[3] = FR_R;
        raw[3][0] -= 1;
        raw[4] = FR_R;
        raw[4][0] += 1;
        for (i, r) in raw.iter_mut().enumerate().skip(5).step_by(3) {
            // Values just around r and 2r..5r (the top limb decides most comparisons).
            r[7] = FR_R[7].wrapping_mul(1 + (i as u32 % 5));
        }
        let raw_words: Vec<u32> = raw.iter().flatten().copied().collect();
        let first_words: Vec<u32> =
            (0..len).flat_map(|i| [raw[i][0], 0, 0, 0, 0, 0, 0, 0]).collect();
        let (ar, br, rawr) = (&a, &b, &raw);
        type Ref<'a> = Box<dyn Fn(usize) -> [u32; 8] + 'a>;
        let ops: Vec<(u32, &str, &[u32], Ref)> = vec![
            (0, "add", &aw, Box::new(|i| fr_mont(ar[i] + br[i]))),
            (1, "sub", &aw, Box::new(|i| fr_mont(ar[i] - br[i]))),
            (2, "mul", &aw, Box::new(|i| fr_mont(ar[i] * br[i]))),
            (3, "neg", &aw, Box::new(|i| fr_mont(-ar[i]))),
            (4, "sqr", &aw, Box::new(|i| fr_mont(ar[i].square()))),
            (5, "dbl", &aw, Box::new(|i| fr_mont(ar[i].double()))),
            (7, "pow5", &aw, Box::new(|i| fr_mont(ar[i].exp_u64(5)))),
            (13, "^= 5", &aw, Box::new(|i| fr_mont(ar[i].exp_u64(5)))),
            (
                8,
                "from_canonical_u32",
                &first_words,
                Box::new(|i| fr_mont(Bn254Fr::from_canonical_u32(rawr[i][0]))),
            ),
            (9, "to_canonical", &aw, Box::new(|i| fr_canonical(ar[i]))),
            (10, "from_canonical_limbs", &raw_words, Box::new(|i| fr_mont(fr_from_limbs(rawr[i])))),
            (
                11,
                "== / != / is_zero / gte_p",
                &raw_words,
                Box::new(|i| {
                    // a is the raw integer, b the Montgomery element.
                    let x = rawr[i];
                    let y = fr_mont(br[i]);
                    let f = (x == y) as u32
                        | ((x != y) as u32) << 1
                        | ((x == [0; 8]) as u32) << 2
                        | (limbs_ge_r(&x) as u32) << 3;
                    [f, 0, 0, 0, 0, 0, 0, 0]
                }),
            ),
            (
                12,
                "csel",
                &aw,
                Box::new(|i| if i & 1 == 1 { fr_mont(ar[i]) } else { fr_mont(br[i]) }),
            ),
            (14, "one", &aw, Box::new(|_| fr_mont(Bn254Fr::one()))),
            (15, "+= *= -=", &aw, Box::new(|i| fr_mont((ar[i] + br[i]) * ar[i] - br[i]))),
            (
                16,
                "to() then from()",
                &raw_words,
                Box::new(|i| fr_canonical(fr_from_limbs(rawr[i]))),
            ),
        ];
        for (op, name, first, reference) in ops {
            let got = dispatch("f2_fr_op", &[first, &bw], 8 * len, Some(op), &[n], n);
            let want: Vec<u32> = (0..len).flat_map(&reference).collect();
            check_words(&format!("fr {name}"), &got, &want, 8, &|i| {
                format!("a={:?} b={:?} raw={:x?}", ar[i], br[i], rawr[i])
            });
        }
        // inv on a subset (253 squarings per element).
        let k = 1 << 12;
        let inv_in: Vec<u32> = aw[..8 * k].iter().chain(&aw[8 * n_random..]).copied().collect();
        let idx: Vec<usize> = (0..k).chain(n_random..len).collect();
        let m = idx.len() as u32;
        let got =
            dispatch("f2_fr_op", &[&inv_in, &bw[..inv_in.len()]], inv_in.len(), Some(6), &[m], m);
        let want: Vec<u32> = idx
            .iter()
            .flat_map(|&i| fr_mont(ar[i].try_inverse().unwrap_or(Bn254Fr::zero())))
            .collect();
        check_words("fr inv", &got, &want, 8, &|j| format!("a={:?}", ar[idx[j]]));
    }
}
