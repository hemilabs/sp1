//! The Metal Groth16 prover's proof assembly and serialisation (sp1-gpu docs/metal-port/PLAN.md W5
//! B4, notes/B4.md): gnark's GPU prover (`go/sp1/groth16_gpu.go` `proveGroth16Gpu`: gnark's proof
//! assembly and SP1's serialisation, the HIP/SYCL path) with the Metal entry points of sp1-gpu-sys
//! registered as its hooks: B1's R1CS solver, B3's computeH and B2's G1/G2 MSMs.
//!
//! - `metal_proofs_with_fixed_blinding_equal_cpu_gnark` (feature `groth16-fixed-blinding`): with the
//!   blinding scalars fixed (`SP1_GROTH16_FIXED_BLINDING`), the proof (`raw_proof`, gnark's
//!   `WriteRawTo`; `encoded_proof`, the on-chain encoding; the public inputs) equals, byte for byte,
//!   the one SP1's CPU path (gnark's unmodified `groth16.Prove`) makes with the same r and s
//!   (`sp1-gpu/tools/metal/b4/gnark_ref`), for every case and blinding, `SP1_B4_REPEAT` times.
//! - `metal_proofs_verify_and_their_seals_are_accepted` (no fixed blinding): proofs with random r
//!   and s differ from each other, verify with gnark (gnark-ffi's `VerifyGroth16`) and with SP1's
//!   Rust verifier; the on-chain seal of a real witness (`SP1_B4_CAPTURE`, from sp1-cuda's
//!   `metal_groth16_capture` test) is accepted by `sp1_verifier::Groth16Verifier::verify` with the
//!   program's public values and vkey hash, and rejected once altered.
//!
//! Both check, from gnark-ffi's own log (fd 1, captured per proof), that the proof is the GPU
//! prover's (`Verifying the GPU proof took`), that it solved on the GPU R1CS solver (on gnark's
//! solver without `SP1_B4_PREP`) and that it did not fall back to gnark's CPU prover, and count
//! the calls of each Metal entry point.
//!
//! `SP1_B4_ENTRY=with-r1cs` (B5) proves through the Groth16 helper's entry instead
//! (`ffi::prove_groth16_bn254_with_r1cs`, gnark-ffi's `ProveGroth16Bn254WithR1cs`, with the
//! stripped circuit `SP1_B4_R1CS`, by default the cached one beside the circuit), which the Metal
//! server's Groth16 helper uses once it has armed the GPU prover; without `SP1_B4_PREP` it solves
//! with gnark's solver, as the helper does by default.
//!
//! `#[ignore]`: they need the GPU, the installed Groth16 circuit (never downloaded) and ~20 GB of
//! memory. Run them alone under exclusive `gpu-run`:
//!
//! ```text
//! SP1_B4_PREP=<r1cs_solve_plan prep-circuit-prod output for the circuit>  # optional (B5)
//! SP1_B4_ENTRY=with-r1cs         # optional (B5): the helper's entry; SP1_B4_R1CS=<stripped>
//! SP1_B4_CASES='<name>=<witness.json>:<reference dir>;...'  # reference: <dir>/<blinding>.json
//! SP1_B4_BLINDINGS='<name>=<r>,<s>;...'                     # as given to gnark_ref
//! SP1_B4_CAPTURE=<dir with witness.json, capture.txt>       # the real-witness seal check
//! SP1_B4_CIRCUIT=<circuit dir>   # default ~/.sp1/circuits/groth16/<SP1_CIRCUIT_VERSION>
//! SP1_B4_REPEAT=<n>              # default 1
//! SP1_GPU_R1CS_KEEP=1            # keep the solver between proofs
//! SP1_GROTH16_G2_ON_CPU=1        # optional: the G2 MSM on the CPU (default here: on Metal)
//! cargo test --release -p sp1-recursion-gnark-ffi --features native,groth16-fixed-blinding \
//!     --test metal_groth16 -- --ignored --test-threads=1 --nocapture
//! ```
#![cfg(all(target_os = "macos", feature = "native"))]

use num_bigint::BigUint;
use sp1_recursion_gnark_ffi::{ffi, Groth16Bn254Proof, Groth16Bn254Prover};
use sp1_verifier::{Groth16Verifier, GROTH16_VK_BYTES};
use std::{
    collections::BTreeMap,
    ffi::{c_char, c_int, c_void},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex, OnceLock,
    },
    time::Instant,
};

/// Held by every test: they register process-wide hooks and change the environment.
static LOCK: Mutex<()> = Mutex::new(());

const FIXED_BLINDING_ENV: &str = "SP1_GROTH16_FIXED_BLINDING";

// ---- The Metal entry points, behind counting wrappers ----

static ENTRY: OnceLock<sp1_gpu_sys::MetalGroth16EntryPoints> = OnceLock::new();

#[derive(Default)]
struct Calls {
    compute_h: AtomicUsize,
    msm_g1: AtomicUsize,
    msm_g2: AtomicUsize,
    create: AtomicUsize,
    solve: AtomicUsize,
    destroy: AtomicUsize,
}

static CALLS: OnceLock<Calls> = OnceLock::new();

fn calls() -> &'static Calls {
    CALLS.get_or_init(Calls::default)
}

fn entry() -> &'static sp1_gpu_sys::MetalGroth16EntryPoints {
    ENTRY.get().expect("hooks not registered")
}

type MsmFn = unsafe extern "C" fn(*mut c_void, *const c_void, *const c_void, usize) -> i32;
type HFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *const c_void,
    usize,
    u32,
    *const c_void,
) -> i32;
type CreateFn = unsafe extern "C" fn(*const c_char, *mut u64, *mut u64) -> *mut c_void;
type SolveFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> c_int;
type DestroyFn = unsafe extern "C" fn(*mut c_void);

/// # Safety
/// gnark's call contract for `sp1_groth16_msm_g1`.
unsafe extern "C" fn msm_g1(
    out: *mut c_void,
    points: *const c_void,
    scalars: *const c_void,
    n: usize,
) -> i32 {
    calls().msm_g1.fetch_add(1, Ordering::Relaxed);
    let f: MsmFn = std::mem::transmute(entry().msm_g1);
    f(out, points, scalars, n)
}

/// # Safety
/// gnark's call contract for `sp1_groth16_msm_g2`.
unsafe extern "C" fn msm_g2(
    out: *mut c_void,
    points: *const c_void,
    scalars: *const c_void,
    n: usize,
) -> i32 {
    calls().msm_g2.fetch_add(1, Ordering::Relaxed);
    let f: MsmFn = std::mem::transmute(entry().msm_g2);
    f(out, points, scalars, n)
}

/// # Safety
/// gnark's call contract for `sp1_groth16_compute_h`.
unsafe extern "C" fn compute_h(
    h: *mut c_void,
    a: *const c_void,
    b: *const c_void,
    c: *const c_void,
    n_in: usize,
    lg: u32,
    consts: *const c_void,
) -> i32 {
    calls().compute_h.fetch_add(1, Ordering::Relaxed);
    let f: HFn = std::mem::transmute(entry().compute_h);
    let rc = f(h, a, b, c, n_in, lg, consts);
    if rc == 0 && control() == "corrupt-h" {
        // Positive control: one bit of H[7] (its lowest Montgomery word) flipped.
        *(h as *mut u64).add(4 * 7) ^= 1 << 3;
    }
    rc
}

/// `SP1_B4_CONTROL`: a positive control that must make the tests fail ("corrupt-h": the proof is
/// wrong, gnark-ffi falls back to its CPU prover; "swap-blinding": the Metal proof is made with s, r
/// for r, s and must differ from the reference).
fn control() -> String {
    std::env::var("SP1_B4_CONTROL").unwrap_or_default()
}

/// # Safety
/// gnark's call contract for `sp1_r1cs_solver_create`.
unsafe extern "C" fn r1cs_create(
    dir: *const c_char,
    n_wires: *mut u64,
    n_constraints: *mut u64,
) -> *mut c_void {
    calls().create.fetch_add(1, Ordering::Relaxed);
    let f: CreateFn = std::mem::transmute(entry().r1cs_create);
    f(dir, n_wires, n_constraints)
}

/// # Safety
/// gnark's call contract for `sp1_r1cs_solver_solve`.
unsafe extern "C" fn r1cs_solve(
    h: *mut c_void,
    initial: *const c_void,
    wires: *mut c_void,
    a: *mut c_void,
    b: *mut c_void,
    c: *mut c_void,
) -> c_int {
    calls().solve.fetch_add(1, Ordering::Relaxed);
    let f: SolveFn = std::mem::transmute(entry().r1cs_solve);
    f(h, initial, wires, a, b, c)
}

/// # Safety
/// gnark's call contract for `sp1_r1cs_solver_destroy`.
unsafe extern "C" fn r1cs_destroy(h: *mut c_void) {
    calls().destroy.fetch_add(1, Ordering::Relaxed);
    let f: DestroyFn = std::mem::transmute(entry().r1cs_destroy);
    f(h)
}

fn circuit_dir() -> PathBuf {
    std::env::var_os("SP1_B4_CIRCUIT").map(PathBuf::from).unwrap_or_else(|| {
        let version = include_str!("../../../../SP1_CIRCUIT_VERSION").trim();
        PathBuf::from(std::env::var_os("HOME").expect("HOME"))
            .join(".sp1/circuits/groth16")
            .join(version)
    })
}

/// Registers the counting wrappers of the Metal entry points with gnark-ffi, the solver's circuit
/// data (`SP1_B4_PREP`, if set: else gnark solves) for the circuit, and the G2 MSM on Metal (unless
/// `SP1_GROTH16_G2_ON_CPU`).
fn register(build_dir: &Path) {
    let points = sp1_gpu_sys::metal_groth16_entry_points()
        .expect("this sp1-gpu-sys build is not the Metal backend (SP1_GPU_BACKEND)");
    let _ = ENTRY.set(points);
    ffi::set_groth16_gpu_hooks(
        compute_h as *const () as usize,
        msm_g1 as *const () as usize,
        msm_g2 as *const () as usize,
        0,
    );
    ffi::set_groth16_g2_msm_on_gpu(true);
    ffi::set_groth16_gpu_r1cs_solver(
        r1cs_create as *const () as usize,
        r1cs_solve as *const () as usize,
        r1cs_destroy as *const () as usize,
    );
    match std::env::var_os("SP1_B4_PREP").map(PathBuf::from) {
        Some(prep) => {
            assert!(
                prep.join("circuit_meta.txt").is_file(),
                "no solver data in {}",
                prep.display()
            );
            ffi::set_groth16_r1cs_prep_dir(
                build_dir.to_str().unwrap(),
                Some(prep.to_str().unwrap()),
            );
        }
        None => ffi::set_groth16_r1cs_prep_dir(build_dir.to_str().unwrap(), None),
    }
}

/// Whether the proofs solve on the GPU R1CS solver (`SP1_B4_PREP` set).
fn gpu_solve() -> bool {
    std::env::var_os("SP1_B4_PREP").is_some()
}

/// `SP1_B4_ENTRY=with-r1cs`: the stripped circuit the helper's entry reads (`SP1_B4_R1CS`, else
/// the cached one beside the circuit); `None` for gnark-ffi's in-process entry.
fn with_r1cs(build_dir: &Path) -> Option<PathBuf> {
    match std::env::var("SP1_B4_ENTRY").as_deref() {
        Ok("with-r1cs") => {}
        Ok("") | Err(_) => return None,
        Ok(other) => panic!("SP1_B4_ENTRY={other:?}: only with-r1cs"),
    }
    let path = std::env::var_os("SP1_B4_R1CS").map(PathBuf::from).unwrap_or_else(|| {
        let hash = hex::encode(Groth16Bn254Prover::get_vkey_hash(build_dir));
        build_dir
            .parent()
            .unwrap()
            .join(format!("sp1_groth16_r1cs_v1_{hash}"))
            .join("groth16_circuit_stripped.bin")
    });
    assert!(path.is_file(), "no stripped circuit at {}", path.display());
    Some(path)
}

fn snapshot() -> [usize; 6] {
    let c = calls();
    [&c.compute_h, &c.msm_g1, &c.msm_g2, &c.create, &c.solve, &c.destroy]
        .map(|a| a.load(Ordering::Relaxed))
}

/// One proof through gnark-ffi with its fd-1 log captured: the proof, the log, the entry-point
/// calls it made (computeH, MSM G1, MSM G2, create, solve, destroy) and its wall time. Asserts that
/// it is the GPU prover's proof, solved on the GPU solver.
fn prove(build_dir: &Path, witness: &Path, log_dir: &Path, tag: &str) -> Groth16Bn254Proof {
    let before = snapshot();
    let log_path = log_dir.join(format!("{tag}.gnark.log"));
    std::io::stdout().flush().unwrap();
    let file = std::fs::File::create(&log_path).unwrap();
    let t = Instant::now();
    // SAFETY: fd juggling around one synchronous call; stdout is flushed first and restored.
    let proof = unsafe {
        use std::os::fd::AsRawFd;
        let saved = libc::dup(1);
        assert!(saved >= 0);
        assert!(libc::dup2(file.as_raw_fd(), 1) >= 0);
        let proof = std::panic::catch_unwind(|| match with_r1cs(build_dir) {
            Some(r1cs) => ffi::prove_groth16_bn254_with_r1cs(
                build_dir.to_str().unwrap(),
                r1cs.to_str().unwrap(),
                witness.to_str().unwrap(),
            )
            .unwrap_or_else(|e| panic!("{tag}: {e}")),
            None => {
                ffi::prove_groth16_bn254(build_dir.to_str().unwrap(), witness.to_str().unwrap())
            }
        });
        libc::dup2(saved, 1);
        libc::close(saved);
        proof.unwrap_or_else(|e| std::panic::resume_unwind(e))
    };
    let secs = t.elapsed().as_secs_f64();
    let log = std::fs::read_to_string(&log_path).unwrap();
    let after = snapshot();
    let delta: Vec<usize> = after.iter().zip(before).map(|(a, b)| a - b).collect();
    let fallback = ["proving on the CPU", "Reading R1CS for the CPU solver", "solving on the CPU"];
    for marker in fallback {
        assert!(!log.contains(marker), "{tag}: gnark-ffi fell back ({marker:?}); see {log_path:?}");
    }
    assert!(log.contains("Verifying the GPU proof took"), "{tag}: not the GPU prover's proof");
    assert_eq!(
        log.contains("GPU R1CS solve took"),
        gpu_solve(),
        "{tag}: solved on the GPU R1CS solver unless SP1_B4_PREP is unset"
    );
    if with_r1cs(build_dir).is_some() {
        assert!(log.contains("Reading R1CS ("), "{tag}: not the helper's entry");
    }
    let g2_on_cpu = std::env::var("SP1_GROTH16_G2_ON_CPU").is_ok_and(|v| v != "0");
    assert_eq!(delta[0], 1, "{tag}: computeH calls");
    assert_eq!(delta[1], 4, "{tag}: G1 MSM calls (A, B1, Z, K)");
    assert_eq!(delta[2], usize::from(!g2_on_cpu), "{tag}: G2 MSM calls");
    assert_eq!(delta[4], usize::from(gpu_solve()), "{tag}: GPU R1CS solves");
    let timing: Vec<&str> = log
        .lines()
        .filter(|l| {
            l.contains("took")
                && (l.contains("Solving")
                    || l.contains("GPU")
                    || l.contains("MSMs")
                    || l.contains("msm")
                    || l.contains("Generating proof"))
        })
        .collect();
    eprintln!(
        "B4: {tag}: {secs:.3} s wall (calls h/g1/g2/create/solve/destroy {delta:?}); {}",
        timing.join(" | ")
    );
    proof
}

fn read_ref(path: &Path) -> serde_json::Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// `name=a:b;...` lists.
fn named_list(key: &str) -> Vec<(String, String)> {
    let v = std::env::var(key).unwrap_or_else(|_| panic!("{key} must be set"));
    v.split(';')
        .filter(|s| !s.trim().is_empty())
        .map(|item| {
            let (name, rest) =
                item.trim().split_once('=').unwrap_or_else(|| panic!("{key}: {item}"));
            (name.to_string(), rest.to_string())
        })
        .collect()
}

fn cases() -> Vec<(String, PathBuf, PathBuf)> {
    named_list("SP1_B4_CASES")
        .into_iter()
        .map(|(name, rest)| {
            let (w, r) = rest.split_once(':').expect("SP1_B4_CASES: name=<witness>:<ref dir>");
            (name, PathBuf::from(w), PathBuf::from(r))
        })
        .collect()
}

fn log_dir() -> PathBuf {
    let dir = std::env::var_os("SP1_B4_LOGS")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("sp1-b4-gnark-logs"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn report_memory() {
    eprintln!(
        "B4: Metal allocator peak GPU-resident {} B; now: {}",
        (entry().peak_gpu_resident_bytes)(),
        sp1_gpu_sys::metal_alloc_breakdown().unwrap_or_default()
    );
}

/// With fixed blinding, every Metal proof equals SP1's CPU gnark proof with the same r and s.
#[cfg(feature = "groth16-fixed-blinding")]
#[test]
#[ignore = "needs the GPU, the installed Groth16 circuit and ~20 GB of memory"]
fn metal_proofs_with_fixed_blinding_equal_cpu_gnark() {
    let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let build_dir = circuit_dir();
    register(&build_dir);
    let logs = log_dir();
    let repeat: usize = std::env::var("SP1_B4_REPEAT").map_or(1, |v| v.parse().unwrap());
    let blindings = named_list("SP1_B4_BLINDINGS");
    let mut compared = 0;
    for rep in 0..repeat {
        for (case, witness, ref_dir) in cases() {
            let mut raws = BTreeMap::new();
            for (name, rs) in &blindings {
                let reference = read_ref(&ref_dir.join(format!("{name}.json")));
                assert_eq!(reference["blinding"].as_str(), Some(rs.as_str()), "{case}/{name}");
                let given = if control() == "swap-blinding" {
                    let (r, s) = rs.split_once(',').unwrap();
                    format!("{s},{r}")
                } else {
                    rs.clone()
                };
                std::env::set_var(FIXED_BLINDING_ENV, &given);
                let tag = format!("fixed-{case}-{name}-{rep}");
                let proof = prove(&build_dir, &witness, &logs, &tag);
                std::env::remove_var(FIXED_BLINDING_ENV);
                let field = |k: &str| reference[k].as_str().unwrap().to_string();
                assert_eq!(proof.raw_proof, field("raw_proof"), "{tag}: raw_proof differs");
                assert_eq!(proof.encoded_proof, field("encoded_proof"), "{tag}: encoded differs");
                let ref_inputs: Vec<String> = reference["public_inputs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect();
                assert_eq!(proof.public_inputs.to_vec(), ref_inputs, "{tag}: public inputs");
                assert_eq!(
                    proof.raw_proof.len(),
                    2 * (64 + 128 + 64 + 4 + 64),
                    "{tag}: WriteRawTo of a proof without commitments"
                );
                assert_eq!(proof.encoded_proof.len(), 2 * (3 * 32 + 256), "{tag}: encoding");
                raws.insert(name.clone(), proof.raw_proof);
                compared += 1;
                eprintln!("B4: {tag}: raw and encoded proof bytes equal CPU gnark's");
            }
            let distinct: std::collections::BTreeSet<_> = raws.values().collect();
            assert_eq!(distinct.len(), raws.len(), "{case}: two blindings gave the same proof");
        }
    }
    report_memory();
    eprintln!("B4: {compared} Metal proofs byte-equal to CPU gnark");
}

fn hex_decode(s: &str) -> Vec<u8> {
    hex::decode(s).unwrap_or_else(|e| panic!("hex: {e}"))
}

fn be32(decimal: &str) -> [u8; 32] {
    let bytes = BigUint::parse_bytes(decimal.as_bytes(), 10).unwrap().to_bytes_be();
    assert!(bytes.len() <= 32);
    let mut out = [0u8; 32];
    out[32 - bytes.len()..].copy_from_slice(&bytes);
    out
}

/// The on-chain seal (`SP1ProofWithPublicValues::bytes` for Groth16): the Groth16 vk hash's first
/// 4 bytes, then the encoded proof (exit code, vk root, nonce, then gnark's `MarshalSolidity`).
fn onchain_seal(proof: &Groth16Bn254Proof) -> Vec<u8> {
    [proof.groth16_vkey_hash[..4].to_vec(), hex_decode(&proof.encoded_proof)].concat()
}

fn gnark_verify(proof: &Groth16Bn254Proof, build_dir: &Path) -> anyhow::Result<()> {
    let n = |i: usize| BigUint::parse_bytes(proof.public_inputs[i].as_bytes(), 10).unwrap();
    Groth16Bn254Prover::new().verify(proof, &n(0), &n(1), &n(2), &n(3), &n(4), build_dir)
}

fn capture_field(text: &str, key: &str) -> String {
    text.lines()
        .find_map(|l| l.strip_prefix(&format!("{key}=")))
        .unwrap_or_else(|| panic!("capture.txt has no {key}"))
        .to_string()
}

/// With random blinding (the product mode), Metal proofs verify with gnark and SP1's Rust
/// verifier, and a real witness's on-chain seal is accepted by `Groth16Verifier::verify`.
#[test]
#[ignore = "needs the GPU, the installed Groth16 circuit and ~20 GB of memory"]
fn metal_proofs_verify_and_their_seals_are_accepted() {
    let _lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(std::env::var_os(FIXED_BLINDING_ENV).is_none(), "unset {FIXED_BLINDING_ENV}");
    let build_dir = circuit_dir();
    register(&build_dir);
    let logs = log_dir();
    let repeat: usize = std::env::var("SP1_B4_REPEAT").map_or(2, |v| v.parse::<usize>().unwrap());
    let repeat = repeat.max(2);
    let vk_hash = Groth16Bn254Prover::get_vkey_hash(&build_dir);

    let mut list: Vec<(String, PathBuf, Option<PathBuf>)> =
        cases().into_iter().map(|(n, w, r)| (n, w, Some(r))).collect();
    let capture = std::env::var_os("SP1_B4_CAPTURE").map(PathBuf::from);
    if let Some(dir) = &capture {
        list.push(("capture".into(), dir.join("witness.json"), None));
    }
    for (case, witness, ref_dir) in list {
        let mut seen = std::collections::BTreeSet::new();
        for rep in 0..repeat {
            let tag = format!("random-{case}-{rep}");
            let proof = prove(&build_dir, &witness, &logs, &tag);
            let proof = Groth16Bn254Proof { groth16_vkey_hash: vk_hash, ..proof };
            assert!(seen.insert(proof.raw_proof.clone()), "{tag}: the same proof twice");
            if let Some(dir) = &ref_dir {
                for entry in std::fs::read_dir(dir).unwrap() {
                    let r = read_ref(&entry.unwrap().path());
                    assert_ne!(r["raw_proof"].as_str(), Some(proof.raw_proof.as_str()), "{tag}");
                }
            }
            gnark_verify(&proof, &build_dir).unwrap_or_else(|e| panic!("{tag}: gnark: {e:#}"));

            // SP1's Rust verifier on the gnark proof (the 256 bytes after the 96-byte prefix of
            // the encoded proof), with the five public inputs.
            let encoded = hex_decode(&proof.encoded_proof);
            let inputs: Vec<[u8; 32]> = proof.public_inputs.iter().map(|s| be32(s)).collect();
            Groth16Verifier::verify_gnark_proof(&encoded[96..], &inputs, &GROTH16_VK_BYTES)
                .unwrap_or_else(|e| panic!("{tag}: sp1-verifier: {e}"));
            let mut other = inputs.clone();
            other[1][31] ^= 1;
            assert!(
                Groth16Verifier::verify_gnark_proof(&encoded[96..], &other, &GROTH16_VK_BYTES)
                    .is_err(),
                "{tag}: other public inputs must be rejected"
            );
            let mut flipped = encoded.clone();
            flipped[96 + 40] ^= 1;
            assert!(
                Groth16Verifier::verify_gnark_proof(&flipped[96..], &inputs, &GROTH16_VK_BYTES)
                    .is_err(),
                "{tag}: a flipped proof byte must be rejected"
            );

            if case == "capture" {
                let text =
                    std::fs::read_to_string(capture.as_ref().unwrap().join("capture.txt")).unwrap();
                let vkey_hash = capture_field(&text, "vkey_hash");
                let public_values = hex_decode(&capture_field(&text, "public_values"));
                let seal = onchain_seal(&proof);
                assert_eq!(seal.len(), 356, "{tag}: seal length");
                Groth16Verifier::verify(&seal, &public_values, &vkey_hash, &GROTH16_VK_BYTES)
                    .unwrap_or_else(|e| panic!("{tag}: the on-chain seal is refused: {e}"));
                let cpu_seal =
                    [vk_hash[..4].to_vec(), hex_decode(&capture_field(&text, "encoded_proof"))]
                        .concat();
                assert_ne!(seal, cpu_seal, "{tag}: equal to the server's CPU proof");
                assert_eq!(seal[..100], cpu_seal[..100], "{tag}: prefix differs from the CPU's");
                let mut altered = seal.clone();
                let last = altered.len() - 1;
                altered[last] ^= 1;
                assert!(
                    Groth16Verifier::verify(
                        &altered,
                        &public_values,
                        &vkey_hash,
                        &GROTH16_VK_BYTES
                    )
                    .is_err(),
                    "{tag}: a seal with a flipped byte must be rejected"
                );
                let mut other_values = public_values.clone();
                other_values.push(0);
                assert!(
                    Groth16Verifier::verify(&seal, &other_values, &vkey_hash, &GROTH16_VK_BYTES)
                        .is_err(),
                    "{tag}: other public values must be rejected"
                );
                eprintln!(
                    "B4: {tag}: on-chain seal of {} bytes accepted by Groth16Verifier::verify \
                     (vkey hash {vkey_hash}); altered seal and public values rejected",
                    seal.len()
                );
            }
            eprintln!("B4: {tag}: verifies (gnark, sp1-verifier); controls rejected");
        }
    }
    report_memory();
}
