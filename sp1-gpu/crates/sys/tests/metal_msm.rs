//! B2 (docs/metal-port/PLAN.md W5; notes/B2.md): the Metal BN254 G1/G2 MSM
//! (`src/metal/msm.rs`, `metal/kernels/groth16_msm*.metal`) against gnark-crypto's CPU MSM, the
//! one SP1's Groth16 prover runs (`tools/metal/b2/gnark_msm`, at the gnark-crypto version SP1's
//! gnark-ffi pins), on random inputs, edge inputs (zero scalars, repeated points, P and -P,
//! infinity) and SP1's real proving-key slices.
//!
//! Every comparison is of the affine result in gnark's in-memory layout (Montgomery limbs,
//! (0, 0) = infinity), byte for byte. `SP1_B2_REPEAT=<k>` runs every GPU MSM k times and checks
//! the results are identical (G-DET).
//!
//! The Go tool is built once into `$CARGO_TARGET_DIR/b2gnarkmsm` (Go from env.sh, offline);
//! inputs and gnark's outputs go to `SP1_B2_SCRATCH` (default
//! `~/zkminer/scratch/sp1/W5/B2/tmp`). The `#[ignore]` tests read SP1's 5.86 GB proving key
//! (`SP1_B2_PK`, default `~/.sp1/circuits/groth16/v6.1.0/groth16_pk.bin`) and need an exclusive
//! `gpu-run`; the others run under `gpu-run --light`.
#![cfg(all(target_os = "macos", metal_backend))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;

use sp1_gpu_sys::metal::alloc;
use sp1_gpu_sys::metal::bn254_host::{FP, FR};
use sp1_gpu_sys::metal::msm::{
    groth16_msm_g1, groth16_msm_g2, msm_slices, Curve, HostInputs, MsmOptions,
};

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").expect("HOME"))
}

fn scratch() -> &'static PathBuf {
    static D: OnceLock<PathBuf> = OnceLock::new();
    D.get_or_init(|| {
        let d = std::env::var_os("SP1_B2_SCRATCH")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join("zkminer/scratch/sp1/W5/B2/tmp"));
        std::fs::create_dir_all(&d).unwrap();
        d
    })
}

fn tool() -> &'static PathBuf {
    static T: OnceLock<PathBuf> = OnceLock::new();
    T.get_or_init(|| {
        let target = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target"));
        let bin = target.join("b2gnarkmsm");
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/metal/b2/gnark_msm");
        let status = Command::new("go")
            .args(["build", "-o"])
            .arg(&bin)
            .arg(".")
            .current_dir(&src)
            .env("GOFLAGS", "-mod=readonly")
            .env("GOPROXY", "off")
            .status()
            .expect("run go (source ~/zkminer/env.sh for Go and its module cache)");
        assert!(status.success(), "go build of {}", src.display());
        bin
    })
}

fn run_tool(args: &[&str]) {
    let status = Command::new(tool()).args(args).status().expect("run b2gnarkmsm");
    assert!(status.success(), "b2gnarkmsm {args:?}");
}

fn curve_name(c: Curve) -> &'static str {
    match c {
        Curve::G1 => "g1",
        Curve::G2 => "g2",
    }
}

fn to_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn to_words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

/// `n` random points k_i * generator from gnark (cached by curve, n and seed).
fn random_points(c: Curve, n: usize, seed: u64) -> Vec<u32> {
    let f = scratch().join(format!("points_{}_{n}_{seed}.bin", curve_name(c)));
    if !f.exists() {
        run_tool(&[
            "points",
            "-curve",
            curve_name(c),
            "-n",
            &n.to_string(),
            "-seed",
            &seed.to_string(),
            "-out",
            f.to_str().unwrap(),
        ]);
    }
    to_words(&std::fs::read(&f).unwrap())
}

/// gnark's MSM of the `n` points at byte `poff` of `points_file` and `scalars` (Montgomery Fr).
fn gnark_msm_file(c: Curve, points_file: &Path, poff: u64, scalars: &[u32], tag: &str) -> Vec<u32> {
    let n = scalars.len() / 8;
    let sf = scratch().join(format!("scalars_{tag}.bin"));
    let of = scratch().join(format!("gnark_{tag}.bin"));
    std::fs::write(&sf, to_bytes(scalars)).unwrap();
    run_tool(&[
        "msm",
        "-curve",
        curve_name(c),
        "-points",
        points_file.to_str().unwrap(),
        "-poff",
        &poff.to_string(),
        "-n",
        &n.to_string(),
        "-scalars",
        sf.to_str().unwrap(),
        "-out",
        of.to_str().unwrap(),
    ]);
    let r = to_words(&std::fs::read(&of).unwrap());
    let _ = std::fs::remove_file(&sf);
    r
}

fn gnark_msm(c: Curve, points: &[u32], scalars: &[u32], tag: &str) -> Vec<u32> {
    let pf = scratch().join(format!("points_{tag}.bin"));
    std::fs::write(&pf, to_bytes(points)).unwrap();
    let r = gnark_msm_file(c, &pf, 0, scalars, tag);
    let _ = std::fs::remove_file(&pf);
    r
}

fn repeat() -> usize {
    std::env::var("SP1_B2_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1)
}

/// [`msm_slices`], panicking with the error's message.
fn msm_ok(
    c: Curve,
    points: &[u32],
    scalars: &[u32],
    o: &MsmOptions,
    inputs: HostInputs,
) -> Vec<u32> {
    msm_slices(c, points, scalars, o, inputs).unwrap_or_else(|e| {
        // SAFETY: the backend's errors come from its status module.
        panic!("GPU MSM: {:?}", unsafe { sp1_gpu_sys::metal::status::message(e) })
    })
}

/// The GPU MSM, `repeat()` times, asserting identical results.
fn gpu_msm(
    c: Curve,
    points: &[u32],
    scalars: &[u32],
    o: &MsmOptions,
    inputs: HostInputs,
) -> Vec<u32> {
    let first = msm_ok(c, points, scalars, o, inputs);
    for k in 1..repeat() {
        let again = msm_ok(c, points, scalars, o, inputs);
        assert_eq!(again, first, "run {k} differs from run 0 ({c:?}, n = {})", scalars.len() / 8);
    }
    first
}

fn check(c: Curve, points: &[u32], scalars: &[u32], o: &MsmOptions, what: &str) {
    let want = gnark_msm(c, points, scalars, &format!("{}_{}", curve_name(c), what));
    let got = gpu_msm(c, points, scalars, o, HostInputs::NoCopy);
    assert_eq!(got, want, "{what}: {c:?} n = {} differs from gnark", scalars.len() / 8);
}

/// xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// A uniform-ish element below r, as 4 limbs (canonical).
    fn fr_canonical(&mut self) -> [u64; 4] {
        loop {
            let mut v = [self.next(), self.next(), self.next(), self.next()];
            v[3] &= (1 << 62) - 1;
            if lt(&v, &FR.p) {
                return v;
            }
        }
    }
}

fn lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

fn words_of(l: &[u64; 4]) -> [u32; 8] {
    std::array::from_fn(|i| (l[i / 2] >> (32 * (i % 2))) as u32)
}

/// The Montgomery-form scalar words of the canonical values `vals`.
fn mont_scalars(vals: &[[u64; 4]]) -> Vec<u32> {
    vals.iter().flat_map(|v| words_of(&FR.to_mont(v))).collect()
}

/// Canonical scalars of a witness's shape: 0, 1, small integers, -1 and uniform field elements
/// (SP1's A/B/K wire values are mostly bits and small values, which leave a few huge buckets).
fn witness_like(rng: &mut Rng, n: usize) -> Vec<[u64; 4]> {
    let minus_one = [FR.p[0] - 1, FR.p[1], FR.p[2], FR.p[3]];
    (0..n)
        .map(|_| match rng.next() % 10 {
            0..=3 => [0; 4],
            4..=6 => [1, 0, 0, 0],
            7 => [rng.next() % 1024, 0, 0, 0],
            8 => minus_one,
            _ => rng.fr_canonical(),
        })
        .collect()
}

fn random_scalars(rng: &mut Rng, n: usize) -> Vec<[u64; 4]> {
    (0..n).map(|_| rng.fr_canonical()).collect()
}

/// Edge scalars: 0, 1, 2, r - 1, r - 2, 2^253, 2^128, 2^64 - 1, (r - 1) / 2, cycled.
fn edge_scalars(n: usize) -> Vec<[u64; 4]> {
    let r = FR.p;
    let e = [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [2, 0, 0, 0],
        [r[0] - 1, r[1], r[2], r[3]],
        [r[0] - 2, r[1], r[2], r[3]],
        [0, 0, 0, 1 << 61],
        [0, 0, 1, 0],
        [u64::MAX, 0, 0, 0],
        [
            (r[0] >> 1) | (r[1] << 63),
            (r[1] >> 1) | (r[2] << 63),
            (r[2] >> 1) | (r[3] << 63),
            r[3] >> 1,
        ],
    ];
    (0..n).map(|i| e[i % e.len()]).collect()
}

/// The negation of affine point `i` of `pts` (y -> p - y in each coordinate; infinity stays).
fn negate_point(c: Curve, pts: &mut [u32], i: usize) {
    let cw = c.coord_words();
    let y = &mut pts[(2 * i + 1) * cw..(2 * i + 2) * cw];
    for comp in y.as_chunks_mut::<8>().0 {
        let l = sp1_gpu_sys::metal::bn254_host::limbs_of(comp);
        if l != [0; 4] {
            let neg = FP.sub(&[0; 4], &l);
            *comp = words_of(&neg);
        }
    }
}

const SIZES: &[usize] = &[1, 2, 3, 31, 32, 33, 255, 1000, 4095, 4096, 4097, 65535, 65536, 65537];

#[test]
fn random_msms_match_gnark() {
    for c in [Curve::G1, Curve::G2] {
        let pts = random_points(c, 1 << 17, 1);
        let mut rng = Rng(0x1234_5678 + c as u64);
        for &n in SIZES.iter().chain([(1 << 17) - 1, 1 << 17].iter()) {
            let p = &pts[..n * 2 * c.coord_words()];
            let s = mont_scalars(&random_scalars(&mut rng, n));
            let t = Instant::now();
            check(c, p, &s, &MsmOptions::default(), &format!("random_{n}"));
            let s = mont_scalars(&witness_like(&mut rng, n));
            check(c, p, &s, &MsmOptions::default(), &format!("witness_{n}"));
            eprintln!("{c:?} n = {n}: ok ({:.2?})", t.elapsed());
        }
    }
}

#[test]
fn edge_inputs_match_gnark() {
    for c in [Curve::G1, Curve::G2] {
        let cw = c.coord_words();
        let base = random_points(c, 4097, 2);
        let mut rng = Rng(99 + c as u64);
        for &n in &[1usize, 2, 33, 1000, 4097] {
            let p = &base[..n * 2 * cw];
            // All-zero scalars: infinity.
            let zero = mont_scalars(&vec![[0; 4]; n]);
            let got = gpu_msm(c, p, &zero, &MsmOptions::default(), HostInputs::NoCopy);
            assert!(got.iter().all(|&w| w == 0), "zero scalars give infinity");
            check(c, p, &zero, &MsmOptions::default(), &format!("zero_{n}"));
            // Edge scalar values.
            check(
                c,
                p,
                &mont_scalars(&edge_scalars(n)),
                &MsmOptions::default(),
                &format!("edge_{n}"),
            );
            // All ones: the sum of the points (one bucket in window 0).
            check(
                c,
                p,
                &mont_scalars(&vec![[1, 0, 0, 0]; n]),
                &MsmOptions::default(),
                &format!("ones_{n}"),
            );
            // One point repeated n times (bucket doublings, P + P in add_affine).
            let rep: Vec<u32> = p[..2 * cw].repeat(n);
            check(
                c,
                &rep,
                &mont_scalars(&random_scalars(&mut rng, n)),
                &MsmOptions::default(),
                &format!("repeat_{n}"),
            );
            check(
                c,
                &rep,
                &mont_scalars(&vec![[7, 0, 0, 0]; n]),
                &MsmOptions::default(),
                &format!("repeat7_{n}"),
            );
            // P and -P alternating with equal scalars (P + (-P) = infinity in a bucket).
            let mut pm = rep.clone();
            for i in (1..n).step_by(2) {
                negate_point(c, &mut pm, i);
            }
            let same = mont_scalars(&vec![[5, 0, 0, 0]; n]);
            check(c, &pm, &same, &MsmOptions::default(), &format!("pm_{n}"));
            // Infinity points mixed in (every third point (0, 0)).
            let mut inf = p.to_vec();
            for i in (0..n).step_by(3) {
                inf[2 * i * cw..2 * (i + 1) * cw].fill(0);
            }
            check(
                c,
                &inf,
                &mont_scalars(&random_scalars(&mut rng, n)),
                &MsmOptions::default(),
                &format!("inf_{n}"),
            );
            check(
                c,
                &inf,
                &mont_scalars(&witness_like(&mut rng, n)),
                &MsmOptions::default(),
                &format!("infw_{n}"),
            );
            // Every point infinity.
            let allinf = vec![0u32; n * 2 * cw];
            let got = gpu_msm(
                c,
                &allinf,
                &mont_scalars(&random_scalars(&mut rng, n)),
                &MsmOptions::default(),
                HostInputs::NoCopy,
            );
            assert!(got.iter().all(|&w| w == 0), "infinity points give infinity");
        }
        // No term.
        let got = msm_ok(c, &[], &[], &MsmOptions::default(), HostInputs::NoCopy);
        assert_eq!(got, vec![0; 2 * cw]);
    }
}

#[test]
fn every_variant_matches_gnark() {
    // The tuning switches (all give the same group element) and window groups.
    let variants: Vec<(&str, MsmOptions)> = vec![
        ("default", MsmOptions::default()),
        ("no_lenperm", MsmOptions { lenperm: false, ..Default::default() }),
        ("no_booth", MsmOptions { booth: false, ..Default::default() }),
        ("dense", MsmOptions { dense: true, ..Default::default() }),
        ("groups", MsmOptions { piece_bytes: 1, ..Default::default() }),
        ("groups3", MsmOptions { piece_bytes: 3 << 20, ..Default::default() }),
        ("c4", MsmOptions { wbits: Some(4), ..Default::default() }),
        ("c8_seg3", MsmOptions { wbits: Some(8), seg: Some(3), ..Default::default() }),
        (
            "c13_plain",
            MsmOptions { wbits: Some(13), booth: false, lenperm: false, ..Default::default() },
        ),
        ("c16_small", MsmOptions { wbits: Some(16), ..Default::default() }),
    ];
    for c in [Curve::G1, Curve::G2] {
        let pts = random_points(c, 1 << 16, 3);
        let mut rng = Rng(7 + c as u64);
        for &n in &[33usize, 4097, 1 << 16] {
            let p = &pts[..n * 2 * c.coord_words()];
            for (kind, vals) in
                [("random", random_scalars(&mut rng, n)), ("witness", witness_like(&mut rng, n))]
            {
                let s = mont_scalars(&vals);
                let want = gnark_msm(c, p, &s, &format!("{}_var_{kind}_{n}", curve_name(c)));
                for (name, o) in &variants {
                    let got = gpu_msm(c, p, &s, o, HostInputs::NoCopy);
                    assert_eq!(got, want, "{c:?} {kind} n = {n}, variant {name}");
                }
                // Canonical (mont = false) scalars, and raw 256-bit integers >= r: s * P for the
                // integer s, which is (s mod r) * P.
                let canon: Vec<u32> = vals.iter().flat_map(words_of).collect();
                let o = MsmOptions { mont: false, ..Default::default() };
                assert_eq!(
                    gpu_msm(c, p, &canon, &o, HostInputs::NoCopy),
                    want,
                    "{c:?} canonical {kind} n = {n}"
                );
                let raw: Vec<[u64; 4]> = vals
                    .iter()
                    .map(|v| {
                        let (s, carry) = add4(v, &FR.p);
                        if carry {
                            *v
                        } else {
                            s
                        }
                    })
                    .collect();
                let raw_w: Vec<u32> = raw.iter().flat_map(words_of).collect();
                for booth in [true, false] {
                    let o = MsmOptions { mont: false, booth, ..Default::default() };
                    assert_eq!(
                        gpu_msm(c, p, &raw_w, &o, HostInputs::NoCopy),
                        want,
                        "{c:?} raw+r {kind} n = {n} booth {booth}"
                    );
                }
            }
            eprintln!("{c:?} n = {n}: every variant ok");
        }
    }
}

fn add4(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let mut r = [0u64; 4];
    let mut carry = false;
    for i in 0..4 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(carry as u64);
        r[i] = s;
        carry = c1 || c2;
    }
    (r, carry)
}

#[test]
fn hooks_match_gnark() {
    // The gnark hook signature, through registered (no-copy) and copied inputs, and a page-
    // unaligned slice.
    for c in [Curve::G1, Curve::G2] {
        let n = 5000;
        let pts = random_points(c, n + 1, 4);
        let mut rng = Rng(11 + c as u64);
        let s = mont_scalars(&witness_like(&mut rng, n + 1));
        let cw = c.coord_words();
        for (off, len) in [(0usize, n), (1, n)] {
            let p = &pts[off * 2 * cw..(off + len) * 2 * cw];
            let sc = &s[off * 8..(off + len) * 8];
            let want = gnark_msm(c, p, sc, &format!("{}_hook_{off}", curve_name(c)));
            for inputs in [HostInputs::NoCopy, HostInputs::Copy] {
                assert_eq!(
                    gpu_msm(c, p, sc, &MsmOptions::default(), inputs),
                    want,
                    "{c:?} {inputs:?} off {off}"
                );
            }
            let mut out = vec![0u32; 2 * cw];
            let f = match c {
                Curve::G1 => groth16_msm_g1,
                Curve::G2 => groth16_msm_g2,
            };
            // SAFETY: the buffers hold len terms and one output point.
            let rc =
                unsafe { f(out.as_mut_ptr().cast(), p.as_ptr().cast(), sc.as_ptr().cast(), len) };
            assert_eq!(rc, 0);
            assert_eq!(out, want, "{c:?} hook off {off}");
        }
        // n = 0: infinity, success.
        let mut out = vec![1u32; 2 * cw];
        let f = match c {
            Curve::G1 => groth16_msm_g1,
            Curve::G2 => groth16_msm_g2,
        };
        // SAFETY: n = 0 reads nothing.
        assert_eq!(unsafe { f(out.as_mut_ptr().cast(), std::ptr::null(), std::ptr::null(), 0) }, 0);
        assert!(out.iter().all(|&w| w == 0));
    }
}

#[test]
fn refused_registrations_fall_back_to_copies_and_are_not_kept() {
    // W6 G16 (E-W5-8 c): where Metal refuses the caller's pages, the hook copies them, and the
    // registration without a buffer does not outlive the call (it kept the pages from being
    // registered again).
    let c = Curve::G1;
    let n = 2000;
    let pts = random_points(c, n, 6);
    let mut rng = Rng(17);
    let s = mont_scalars(&witness_like(&mut rng, n));
    let want = gnark_msm(c, &pts, &s, "g1_refused");
    let before = alloc::stats().counters.unbacked_registrations;
    // The points' registration refused (the next buffer creation fails, as a nil from Metal);
    // their copy and the scalars' registration then succeed.
    alloc::inject_buffer_failures(1);
    let got = msm_ok(c, &pts, &s, &MsmOptions::default(), HostInputs::NoCopy);
    alloc::inject_buffer_failures(0);
    assert_eq!(got, want, "refused points, copied");
    assert_eq!(alloc::stats().counters.unbacked_registrations - before, 1);
    let (ptr, bytes) = (pts.as_ptr() as usize, pts.len() as u64 * 4);
    // SAFETY: the vector outlives its registration, which ends here.
    assert_eq!(unsafe { alloc::register_host(ptr, bytes) }, Ok(true), "points still registered");
    alloc::unregister_host(ptr).unwrap();
    // And the registered path is unchanged after it.
    assert_eq!(msm_ok(c, &pts, &s, &MsmOptions::default(), HostInputs::NoCopy), want);
}

// ---------------------------------------------------------------------------------------------
// SP1's proving key
// ---------------------------------------------------------------------------------------------

fn pk_path() -> PathBuf {
    std::env::var_os("SP1_B2_PK")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".sp1/circuits/groth16/v6.1.0/groth16_pk.bin"))
}

/// The point slices of SP1's v6.1.0 Groth16 key (gnark WriteDump), as B0's sampler read them
/// (notes/B0.md; `scratch/sp1/W5/B0/pk/pk_meta.txt`): name, curve, byte offset, length.
const PK_SLICES: &[(&str, Curve, u64, usize)] = &[
    ("g1_a", Curve::G1, 31_494_949, 12_768_345),
    ("g1_b", Curve::G1, 848_669_037, 15_270_549),
    ("g1_z", Curve::G1, 1_825_984_181, 16_777_215),
    ("g1_k", Curve::G1, 2_899_725_949, 15_747_138),
    ("g2_b", Curve::G2, 3_907_542_789, 15_270_549),
];
const PK_BYTES: u64 = 5_862_173_061;

fn pk_slice(name: &str) -> (Curve, u64, usize) {
    let &(_, c, off, len) = PK_SLICES.iter().find(|s| s.0 == name).expect("slice");
    (c, off, len)
}

fn read_pk_points(c: Curve, off: u64, n: usize) -> Vec<u32> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::File::open(pk_path()).expect("SP1's groth16_pk.bin (V2's copy)");
    assert_eq!(f.metadata().unwrap().len(), PK_BYTES, "the v6.1.0 key");
    let mut buf = vec![0u8; n * c.affine_bytes() as usize];
    f.read_exact_at(&mut buf, off).unwrap();
    to_words(&buf)
}

/// One MSM over the first `n` points of a key slice (`n = 0`: all), scalars of `kind`.
fn pk_case(name: &str, n: usize, kind: &str, seed: u64) {
    let (c, off, len) = pk_slice(name);
    let n = if n == 0 { len } else { n.min(len) };
    let mut rng = Rng(seed);
    let vals = match kind {
        "random" => random_scalars(&mut rng, n),
        "witness" => witness_like(&mut rng, n),
        _ => unreachable!(),
    };
    let s = mont_scalars(&vals);
    let t = Instant::now();
    let pts = read_pk_points(c, off, n);
    let t_read = t.elapsed();
    let t = Instant::now();
    let want = gnark_msm_file(c, &pk_path(), off, &s, &format!("pk_{name}_{n}_{kind}"));
    let t_gnark = t.elapsed();
    // The first GPU run includes the pipelines' creation and first touch; the second is warm.
    let o = MsmOptions { dense: kind == "random", ..MsmOptions::from_env() };
    let mut times = Vec::new();
    let mut got = Vec::new();
    for _ in 0..2 {
        let t = Instant::now();
        got = gpu_msm(c, &pts, &s, &o, HostInputs::NoCopy);
        times.push(t.elapsed());
        assert_eq!(got, want, "{name} n = {n} {kind}: GPU differs from gnark");
    }
    eprintln!(
        "pk {name} n = {n} {kind}: equal to gnark; read {t_read:.2?}, gnark (incl. its read) \
         {t_gnark:.2?}, GPU {:.2?} / {:.2?} (dense {})",
        times[0], times[1], o.dense
    );
    drop(got);
}

#[test]
fn pk_slices_match_gnark_light() {
    // The first 2^16 points of every slice (G1.K's six infinities at 30222..30227 included),
    // witness-shaped and uniform scalars: fits the light budget.
    if !pk_path().exists() {
        panic!("{} missing (V2's copy of the Groth16 circuit)", pk_path().display());
    }
    for (i, &(name, ..)) in PK_SLICES.iter().enumerate() {
        pk_case(name, 1 << 16, "witness", 100 + i as u64);
        pk_case(name, 1 << 16, "random", 200 + i as u64);
    }
}

/// Every full slice of SP1's key at the prover's sizes (A, B1, Z, K over G1; B2 over G2), each
/// with the scalars the prover gives it: witness-shaped for A, B, K, uniform for Z (h).
/// Exclusive `gpu-run` (up to ~5 GiB GPU-resident for G2).
#[test]
#[ignore]
fn pk_full_slices_match_gnark() {
    let only = std::env::var("SP1_B2_PK_ONLY").ok();
    for (i, &(name, ..)) in PK_SLICES.iter().enumerate() {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let kind = if name == "g1_z" { "random" } else { "witness" };
        pk_case(name, 0, kind, 300 + i as u64);
    }
}

/// The MSMs of a real SP1 Groth16 proof's witness (A, B1, B2, K: the wire values the gnark
/// prover gives them, `groth16_gpu.go`) over the full key slices, through the gnark hook (its
/// dense-scalar heuristic included). The witness is B1's gnark solve of SP1's wrap circuit
/// (`SP1_B2_WIRES`, default `scratch/sp1/W5/B1/ref-sp1/wires.bin`: 15,747,144 Montgomery Fr).
/// Exclusive `gpu-run`. `SP1_B2_PK_ONLY` selects MSMs (a, b1, b2, k).
#[test]
#[ignore]
fn pk_real_witness_matches_gnark() {
    let wires_path = std::env::var_os("SP1_B2_WIRES")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join("zkminer/scratch/sp1/W5/B1/ref-sp1/wires.bin"));
    let wires = to_words(&std::fs::read(&wires_path).expect("the solved witness (SP1_B2_WIRES)"));
    let nb_wires = wires.len() / 8;
    assert_eq!(nb_wires, 15_747_144);
    let masks = scratch().join("masks");
    std::fs::create_dir_all(&masks).unwrap();
    if !masks.join("infinity_b.bin").exists() {
        run_tool(&[
            "masks",
            "-points",
            pk_path().to_str().unwrap(),
            "-out",
            masks.to_str().unwrap(),
        ]);
    }
    let inf_a = std::fs::read(masks.join("infinity_a.bin")).unwrap();
    let inf_b = std::fs::read(masks.join("infinity_b.bin")).unwrap();
    assert_eq!((inf_a.len(), inf_b.len()), (nb_wires, nb_wires));
    let keep = |mask: &[u8]| -> Vec<u32> {
        (0..nb_wires)
            .filter(|&i| mask[i] == 0)
            .flat_map(|i| wires[8 * i..8 * i + 8].to_vec())
            .collect()
    };
    let (_, _, k_len) = pk_slice("g1_k");
    let nb_public = nb_wires - k_len;
    let cases: Vec<(&str, &str, Vec<u32>)> = vec![
        ("a", "g1_a", keep(&inf_a)),
        ("b1", "g1_b", keep(&inf_b)),
        ("b2", "g2_b", keep(&inf_b)),
        ("k", "g1_k", wires[8 * nb_public..].to_vec()),
    ];
    let only = std::env::var("SP1_B2_PK_ONLY").ok();
    for (msm, slice, s) in cases {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == msm)) {
            continue;
        }
        let (c, off, len) = pk_slice(slice);
        assert_eq!(s.len() / 8, len, "MSM {msm}: scalars = points");
        let zeros = s.as_chunks::<8>().0.iter().filter(|w| w.iter().all(|&x| x == 0)).count();
        let one = sp1_gpu_sys::metal::bn254_host::FR.one();
        let ones = s
            .as_chunks::<8>()
            .0
            .iter()
            .filter(|w| sp1_gpu_sys::metal::bn254_host::limbs_of(*w) == one)
            .count();
        let want = gnark_msm_file(c, &pk_path(), off, &s, &format!("real_{msm}"));
        let pts = read_pk_points(c, off, len);
        let f = match c {
            Curve::G1 => groth16_msm_g1,
            Curve::G2 => groth16_msm_g2,
        };
        let mut times = Vec::new();
        for _ in 0..repeat().max(2) {
            let mut out = vec![0u32; 2 * c.coord_words()];
            let t = Instant::now();
            // SAFETY: the buffers hold len terms and one output point.
            let rc =
                unsafe { f(out.as_mut_ptr().cast(), pts.as_ptr().cast(), s.as_ptr().cast(), len) };
            times.push(t.elapsed());
            assert_eq!(rc, 0);
            assert_eq!(out, want, "real MSM {msm}: GPU differs from gnark");
        }
        eprintln!(
            "real {msm} ({slice}, n = {len}, {zeros} zero and {ones} one scalars): equal to gnark; \
             hook times {times:.2?}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// G-DET stress
// ---------------------------------------------------------------------------------------------

/// The G-DET stress of the MSM (PLAN 7; the R17-shaped loops of the point kernels): every case
/// `SP1_STRESS_REPS` times (default 30), each result compared with rep 0 and with gnark, while
/// a child process (`msm_load`) keeps the GPU busy with other MSMs (risc0 G12 saw its R17 G2
/// window-sum defect only under concurrent GPU load). Prints `SP1AUDIT msm <case>: k/n reps
/// differ from rep 0, m/n differ from CPU` (run_stress.sh's format; its `control` family is the
/// positive control). `SP1_METAL_MSM_LIB` selects a variant library (build_variant.sh).
/// Exclusive `gpu-run`.
#[test]
#[ignore]
fn stress_msm() {
    let reps: usize =
        std::env::var("SP1_STRESS_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(30).max(2);
    let mut load = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "msm_load", "--test-threads=1"])
        .env("SP1_B2_LOAD", "1")
        .stdout(std::process::Stdio::null())
        .spawn()
        .expect("start the load process");
    let small = MsmOptions { wbits: Some(1), booth: false, lenperm: false, ..Default::default() };
    let cases: Vec<(String, Curve, usize, &str, MsmOptions)> = vec![
        ("g1-c1-1000".into(), Curve::G1, 1000, "random", small),
        ("g2-c1-1000".into(), Curve::G2, 1000, "random", small),
        ("g1-4096".into(), Curve::G1, 4096, "random", MsmOptions::default()),
        ("g2-4096".into(), Curve::G2, 4096, "random", MsmOptions::default()),
        (
            "g1-65536-witness-dense".into(),
            Curve::G1,
            1 << 16,
            "witness",
            MsmOptions { dense: true, ..Default::default() },
        ),
        ("g2-65536-witness".into(), Curve::G2, 1 << 16, "witness", MsmOptions::default()),
        (
            "g2-65536-groups".into(),
            Curve::G2,
            1 << 16,
            "random",
            MsmOptions { piece_bytes: 1, lenperm: false, ..Default::default() },
        ),
    ];
    let mut bad = 0;
    // `SP1_B2_STRESS_ONLY=<case,...>` runs some cases only.
    let only = std::env::var("SP1_B2_STRESS_ONLY").ok();
    for (name, c, n, kind, o) in cases {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|x| x == name)) {
            continue;
        }
        let pts = random_points(c, n, 21);
        let mut rng = Rng(0x5eed + n as u64);
        let vals =
            if kind == "random" { random_scalars(&mut rng, n) } else { witness_like(&mut rng, n) };
        let sc = mont_scalars(&vals);
        let want = gnark_msm(c, &pts, &sc, &format!("stress_{name}"));
        let first = msm_ok(c, &pts, &sc, &o, HostInputs::NoCopy);
        let (mut k, mut m) = (0, (first != want) as usize);
        for _ in 1..reps {
            let r = msm_ok(c, &pts, &sc, &o, HostInputs::NoCopy);
            k += (r != first) as usize;
            m += (r != want) as usize;
        }
        println!(
            "SP1AUDIT msm {name}: {k}/{reps} reps differ from rep 0, {m}/{reps} differ from CPU"
        );
        bad += k + m;
    }
    let _ = load.kill();
    let _ = load.wait();
    assert_eq!(bad, 0, "the MSM stress found differences");
}

/// The load process of [`stress_msm`]: G2 and G1 MSMs in a loop until killed (only with
/// `SP1_B2_LOAD=1`; a no-op otherwise).
#[test]
#[ignore]
fn msm_load() {
    if std::env::var("SP1_B2_LOAD").as_deref() != Ok("1") {
        return;
    }
    let n = 1 << 16;
    let p2 = random_points(Curve::G2, n, 22);
    let p1 = random_points(Curve::G1, n, 22);
    let mut rng = Rng(77);
    let s = mont_scalars(&random_scalars(&mut rng, n));
    loop {
        msm_ok(Curve::G2, &p2, &s, &MsmOptions::default(), HostInputs::NoCopy);
        msm_ok(Curve::G1, &p1, &s, &MsmOptions::default(), HostInputs::NoCopy);
    }
}

#[test]
fn zz_memory_report() {
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        fn getpid() -> i32;
    }
    // rusage_info_v4: ri_phys_footprint is word 9, ri_lifetime_max_phys_footprint word 30 (as B0).
    let mut info = [0u64; 64];
    // SAFETY: a buffer larger than rusage_info_v4 (flavor 4).
    let rc = unsafe { proc_pid_rusage(getpid(), 4, info.as_mut_ptr()) };
    let st = sp1_gpu_sys::metal::alloc::stats();
    assert_eq!(rc, 0, "proc_pid_rusage");
    eprintln!(
        "B2 G-MEM: allocator peak resident {} B, peak device currentAllocatedSize {} B, \
         registered now {} B; phys_footprint {} B, lifetime max {} B",
        st.peak_resident_bytes,
        st.peak_device_allocated_bytes,
        st.registered_bytes,
        info[9],
        info[30]
    );
}
