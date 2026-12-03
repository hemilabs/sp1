//! B1: the Metal R1CS solver (`src/metal/r1cs.rs`, `metal/kernels/r1cs_solver.metal`) against
//! gnark's `R1CS.Solve` and against a CPU interpreter of gnark's rules.
//!
//! - `synthetic_circuits_match_gnark`: gnark circuits (tools/metal/b1/gnark_ref `synth`: every
//!   hint kind, unknowns in R and O, 0/0 divisions, 300-term expressions, a 3,000-layer chain,
//!   layers of every width around the run limits), prepped by SP1's own `r1cs_solve_plan
//!   prep-circuit-prod`, solved on the GPU through the C ABI (`sp1_r1cs_solver_*`, what
//!   gnark-ffi calls) and compared with gnark's wires and A, B, C in full; with runs (the
//!   default), without runs, and with every layer in a run.
//! - `bad_witnesses_are_refused`: witnesses gnark refuses (an unsatisfied assertion, a
//!   SplitLimbsHint input >= p) give -2, and the solver still solves a good witness afterwards.
//! - `random_circuits_match_the_cpu_interpreter`: random prep-format circuits written here, with
//!   what gnark's frontend never emits (unknowns in L, coefficients other than +-1, zero divisors
//!   with C = 0 and C != 0, division by coefficient 0, every hint kind on edge inputs, empty
//!   layers, very wide and very long layers), against a CPU interpreter of gnark's solver rules
//!   (constraint/bn254/solver.go solveR1C, divByCoeff, the hints) on SP1's own Rust BN254 Fr and
//!   Plonky3's KoalaBear extension inverse.
//! - `corrupt_circuit_data_is_refused`: out-of-range ids and offsets fail at create.
//! - `sp1_wrap_circuit_witness_matches_gnark` (ignored; `gpu-run` exclusive): SP1's Groth16 wrap
//!   circuit (v6.1.0: 15,747,144 wires, 15,972,262 constraints, 135,583 layers) and its witness,
//!   full wire and A/B/C compare against gnark; `SP1_B1_PREP` (a `prep-circuit-prod` output
//!   directory) and `SP1_B1_REF` (a `gnark_ref solve` output directory).
//! - `schedule_*`: the run schedule.
//!
//! `SP1_B1_REPEAT=n` repeats every GPU solve n times and requires identical bytes (G-DET).
//! `SP1_B1_SYNTH=<dir>` reuses generated synthetic fixtures (else they are built under the cargo
//! target's tmp directory with the offline Go toolchain from env.sh).
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::{c_void, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use sp1_gpu_plonk::fields::Fr;
use sp1_gpu_sys::metal::{alloc, r1cs as mr1cs};
use sp1_gpu_sys::r1cs::{sp1_r1cs_solver_create, sp1_r1cs_solver_destroy, sp1_r1cs_solver_solve};
use sp1_primitives::{SP1ExtensionField, SP1Field};

use mr1cs::{schedule, RunLimits, SolveError, Solver, Step};

const KB_P: u64 = 2130706433;

/// One GPU at a time per test binary (the tests share the device and the allocator's peak).
static GPU: Mutex<()> = Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn repeat() -> usize {
    std::env::var("SP1_B1_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1)
}

static PEAK_RESIDENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_peak() {
    let peak = alloc::stats().peak_resident_bytes;
    PEAK_RESIDENT.fetch_max(peak, std::sync::atomic::Ordering::Relaxed);
}

// ---- Fixtures -------------------------------------------------------------------------------

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn go_build(pkg_dir: &Path, pkg: &str, out: &Path) {
    let st = Command::new("go")
        .current_dir(pkg_dir)
        .env("GOFLAGS", "-mod=readonly")
        .env("GOPROXY", "off")
        .args(["build", "-o"])
        .arg(out)
        .arg(pkg)
        .status()
        .expect("go (source ~/zkminer/env.sh)");
    assert!(st.success(), "go build {pkg} in {}", pkg_dir.display());
}

/// The synthetic fixtures: `SP1_B1_SYNTH`, or generated once per process.
fn synth_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        if let Ok(d) = std::env::var("SP1_B1_SYNTH") {
            return PathBuf::from(d);
        }
        let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_r1cs");
        let bin = tmp.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let repo = manifest().join("../../..");
        go_build(&manifest().join("../../tools/metal/b1/gnark_ref"), ".", &bin.join("gnark_ref"));
        go_build(
            &repo.join("crates/recursion/gnark-ffi/go"),
            "./sp1/r1cs_solve_plan",
            &bin.join("r1cs_solve_plan"),
        );
        let root = tmp.join("synth");
        let _ = std::fs::remove_dir_all(&root);
        let st = Command::new(bin.join("gnark_ref")).arg("synth").arg(&root).status().unwrap();
        assert!(st.success(), "gnark_ref synth");
        for case in std::fs::read_dir(&root).unwrap() {
            let case = case.unwrap().path();
            let st = Command::new(bin.join("r1cs_solve_plan"))
                .arg("prep-circuit-prod")
                .arg(case.join("build"))
                .arg(case.join("prep"))
                .status()
                .unwrap();
            assert!(st.success(), "prep-circuit-prod {}", case.display());
        }
        root
    })
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn meta(path: &Path, key: &str) -> u64 {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("{key} in {}", path.display()))
        .trim()
        .parse()
        .unwrap()
}

/// The initial wires: `inputs.bin` (ONE and the witness, Montgomery) then zeros.
fn wires_initial(ref_dir: &Path, n_wires: u64) -> Vec<u8> {
    let mut w = read(&ref_dir.join("inputs.bin"));
    assert!(w.len() as u64 <= n_wires * 32);
    w.resize(n_wires as usize * 32, 0);
    w
}

/// Asserts `got == want` element by element (32-byte elements), naming the first difference.
#[track_caller]
fn assert_elems(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    if got == want {
        return;
    }
    let n = got.len() / 32;
    let diffs: Vec<usize> =
        (0..n).filter(|&i| got[32 * i..32 * i + 32] != want[32 * i..32 * i + 32]).collect();
    let i = diffs[0];
    panic!(
        "{what}: {} of {n} elements differ; first at {i}: got {} want {}",
        diffs.len(),
        hex(&got[32 * i..32 * i + 32]),
        hex(&want[32 * i..32 * i + 32])
    );
}

fn hex(b: &[u8]) -> String {
    b.iter().rev().map(|x| format!("{x:02x}")).collect()
}

/// The GPU's output of one solve.
struct Out {
    wires: Vec<u8>,
    a: Vec<u8>,
    b: Vec<u8>,
    c: Vec<u8>,
}

/// One solve through the C ABI (`sp1_r1cs_solver_solve`), as gnark-ffi calls it.
fn solve_c(
    h: *mut sp1_gpu_sys::r1cs::sp1_r1cs_solver_t,
    init: &[u8],
    nw: u64,
    nc: u64,
) -> Result<Out, i32> {
    let mut out = Out {
        wires: vec![0u8; nw as usize * 32],
        a: vec![0u8; nc as usize * 32],
        b: vec![0u8; nc as usize * 32],
        c: vec![0u8; nc as usize * 32],
    };
    // SAFETY: a live handle; the buffers have the sizes the solver reported.
    let rc = unsafe {
        sp1_r1cs_solver_solve(
            h,
            init.as_ptr() as *const c_void,
            out.wires.as_mut_ptr() as *mut c_void,
            out.a.as_mut_ptr() as *mut c_void,
            out.b.as_mut_ptr() as *mut c_void,
            out.c.as_mut_ptr() as *mut c_void,
        )
    };
    if rc == 0 {
        Ok(out)
    } else {
        Err(rc)
    }
}

fn solve_rust(s: &Solver, init: &[u8]) -> Result<Out, SolveError> {
    let nw = s.n_wires() as usize;
    let nc = s.n_constraints() as usize;
    let mut out = Out {
        wires: vec![0u8; nw * 32],
        a: vec![0u8; nc * 32],
        b: vec![0u8; nc * 32],
        c: vec![0u8; nc * 32],
    };
    // SAFETY: the buffers have the solver's sizes.
    unsafe {
        s.solve(
            init.as_ptr(),
            out.wires.as_mut_ptr(),
            Some([out.a.as_mut_ptr(), out.b.as_mut_ptr(), out.c.as_mut_ptr()]),
        )
    }?;
    Ok(out)
}

fn check_against(what: &str, out: &Out, ref_dir: &Path) {
    assert_elems(&format!("{what} wires"), &out.wires, &read(&ref_dir.join("wires.bin")));
    assert_elems(&format!("{what} A"), &out.a, &read(&ref_dir.join("solution_a.bin")));
    assert_elems(&format!("{what} B"), &out.b, &read(&ref_dir.join("solution_b.bin")));
    assert_elems(&format!("{what} C"), &out.c, &read(&ref_dir.join("solution_c.bin")));
}

/// The modes every circuit is solved in: runs (default limits), no runs, everything in runs.
fn modes() -> [(&'static str, RunLimits); 3] {
    [
        ("runs", RunLimits { max_descs: mr1cs::RUN_MAX_DESCS, max_calls: mr1cs::RUN_MAX_CALLS }),
        ("per-layer", RunLimits { max_descs: 0, max_calls: 0 }),
        ("all-runs", RunLimits { max_descs: u32::MAX, max_calls: u32::MAX }),
    ]
}

// ---- gnark-made circuits --------------------------------------------------------------------

const GOOD: [&str; 4] = ["mix-small", "mix-a", "mix-b", "layers"];

#[test]
fn synthetic_circuits_match_gnark() {
    let root = synth_root();
    let _g = gpu_lock();
    for case in GOOD {
        let dir = root.join(case);
        let prep = dir.join("prep");
        assert!(!dir.join("expect_fail.txt").exists(), "{case}: gnark refused its witness");
        let nw = meta(&dir.join("ref.txt"), "n_wires");
        let init = wires_initial(&dir, nw);

        // Through the C ABI with the default (environment) limits.
        let c_dir = CString::new(prep.to_str().unwrap()).unwrap();
        let (mut cw, mut cc) = (0u64, 0u64);
        // SAFETY: a NUL-terminated path and two writable counters.
        let h = unsafe { sp1_r1cs_solver_create(c_dir.as_ptr(), &mut cw, &mut cc) };
        assert!(!h.is_null(), "{case}: create");
        assert_eq!(cw, nw, "{case}: wires");
        assert_eq!(cc, meta(&dir.join("ref.txt"), "n_constraints"), "{case}: constraints");
        let first = solve_c(h, &init, cw, cc).unwrap_or_else(|rc| panic!("{case}: solve {rc}"));
        check_against(&format!("{case} (C ABI)"), &first, &dir);
        for r in 1..repeat() {
            let again = solve_c(h, &init, cw, cc).unwrap();
            assert!(
                again.wires == first.wires
                    && again.a == first.a
                    && again.b == first.b
                    && again.c == first.c,
                "{case}: repeat {r} differs"
            );
        }
        // SAFETY: the live handle, destroyed once.
        unsafe { sp1_r1cs_solver_destroy(h) };

        for (mode, limits) in modes() {
            let s = Solver::create_with(&prep, limits).unwrap();
            let runs = s.steps().iter().filter(|s| matches!(s, Step::Run { .. })).count();
            for r in 0..repeat() {
                let out = solve_rust(&s, &init).unwrap_or_else(|e| panic!("{case} {mode}: {e}"));
                check_against(&format!("{case} {mode} rep {r}"), &out, &dir);
            }
            println!(
                "{case} {mode}: {} layers, {} steps ({runs} runs), {} dispatches: ok",
                s.n_layers(),
                s.steps().len(),
                s.stats().dispatches
            );
            note_peak();
        }
    }
}

#[test]
fn bad_witnesses_are_refused() {
    let root = synth_root();
    let _g = gpu_lock();
    for case in ["bad-assert", "bad-split"] {
        let dir = root.join(case);
        assert!(dir.join("expect_fail.txt").exists(), "{case}: gnark accepted the witness");
        let init = wires_initial(&dir, meta(&dir.join("prep/circuit_meta.txt"), "n_wires"));
        for (mode, limits) in modes() {
            let s = Solver::create_with(&dir.join("prep"), limits).unwrap();
            match solve_rust(&s, &init) {
                Err(SolveError::Unsatisfied { bits, .. }) => {
                    let e = solve_rust(&s, &init).err().unwrap();
                    println!("{case} {mode}: refused ({e})");
                    let want = if case == "bad-split" { 4 } else { 1 };
                    assert!(bits & want != 0, "{case} {mode}: reasons {bits:#x}");
                }
                Err(e) => panic!("{case} {mode}: {e}"),
                Ok(_) => panic!("{case} {mode}: solved a witness gnark refuses"),
            }
        }
        // Through the C ABI: -2.
        let c_dir = CString::new(dir.join("prep").to_str().unwrap()).unwrap();
        let (mut nw, mut nc) = (0, 0);
        // SAFETY: as above.
        let h = unsafe { sp1_r1cs_solver_create(c_dir.as_ptr(), &mut nw, &mut nc) };
        assert!(!h.is_null());
        assert_eq!(solve_c(h, &init, nw, nc).err(), Some(-2), "{case}");
        // SAFETY: as above.
        unsafe { sp1_r1cs_solver_destroy(h) };
    }
    // The process and the device are still fine: a good witness solves.
    let dir = root.join("mix-small");
    let s = Solver::create(&dir.join("prep")).unwrap();
    let init = wires_initial(&dir, s.n_wires());
    check_against("mix-small after refusals", &solve_rust(&s, &init).unwrap(), &dir);
}

// ---- Random circuits against a CPU interpreter of gnark's rules ------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn fr(&mut self) -> Fr {
        Fr::from_canonical(&[self.next(), self.next(), self.next(), self.next() >> 3])
    }
}

#[derive(Clone)]
struct Term {
    cid: u32,
    vid: u32,
}

#[derive(Clone)]
struct R1c {
    l: Vec<Term>,
    r: Vec<Term>,
    o: Vec<Term>,
    loc: u8,
    out_coeff: u32,
    out_wire: u32,
}

#[derive(Clone)]
struct Hint {
    kind: u8,
    inputs: Vec<Vec<Term>>,
    out_first: u32,
    n_out: u32,
}

/// A circuit in the prep format's terms: per layer, its hint calls and its R1Cs.
struct Circuit {
    coeffs: Vec<Fr>,
    n_wires: u32,
    n_inputs: u32,
    layers: Vec<(Vec<Hint>, Vec<R1c>)>,
    /// Gnark declaration order: decl[layered index].
    decl: Vec<u32>,
}

fn fr_bytes(x: &Fr) -> [u8; 32] {
    let mut b = [0u8; 32];
    for (i, l) in x.0.iter().enumerate() {
        b[8 * i..8 * i + 8].copy_from_slice(&l.to_le_bytes());
    }
    b
}

fn canon_bytes(x: &Fr) -> [u8; 32] {
    let c = x.to_canonical();
    let mut b = [0u8; 32];
    for (i, l) in c.iter().enumerate() {
        b[8 * i..8 * i + 8].copy_from_slice(&l.to_le_bytes());
    }
    b
}

impl Circuit {
    /// Writes the prep directory `r1cs_solve_plan prep-circuit-prod` would.
    fn write(&self, dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let u32b = |v: u32| v.to_le_bytes();
        let mut coeffs = Vec::new();
        self.coeffs.iter().for_each(|c| coeffs.extend_from_slice(&fr_bytes(c)));
        let (mut idx, mut hidx, mut descs, mut terms, mut calls, mut les, mut decl) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        idx.extend_from_slice(&u32b(self.layers.len() as u32));
        hidx.extend_from_slice(&u32b(self.layers.len() as u32));
        let (mut nd, mut nt, mut nh, mut nle) = (0u64, 0u64, 0u64, 0u32);
        let mut li = 0usize;
        for (hints, r1cs) in &self.layers {
            idx.extend_from_slice(&u32b(r1cs.len() as u32));
            idx.extend_from_slice(&nd.to_le_bytes());
            idx.extend_from_slice(&nt.to_le_bytes());
            for r in r1cs {
                let mut offs = [0u32; 6];
                for (k, le) in [&r.l, &r.r, &r.o].into_iter().enumerate() {
                    offs[2 * k] = nt as u32;
                    offs[2 * k + 1] = le.len() as u32;
                    for t in le {
                        terms.extend_from_slice(&u32b(t.cid));
                        terms.extend_from_slice(&u32b(t.vid));
                    }
                    nt += le.len() as u64;
                }
                offs.iter().for_each(|o| descs.extend_from_slice(&u32b(*o)));
                descs.extend_from_slice(&u32b(r.out_coeff));
                descs.extend_from_slice(&u32b(r.out_wire));
                descs.extend_from_slice(&[r.loc, 0, 0, 0]);
                decl.extend_from_slice(&u32b(self.decl[li]));
                li += 1;
            }
            nd += r1cs.len() as u64;
            hidx.extend_from_slice(&u32b(hints.len() as u32));
            hidx.extend_from_slice(&nh.to_le_bytes());
            for h in hints {
                calls.extend_from_slice(&[h.kind, 0, 0, 0]);
                calls.extend_from_slice(&u32b(h.inputs.len() as u32));
                calls.extend_from_slice(&u32b(h.n_out));
                calls.extend_from_slice(&u32b(nle));
                calls.extend_from_slice(&u32b(h.out_first));
                for le in &h.inputs {
                    les.extend_from_slice(&u32b(le.len() as u32));
                    for t in le {
                        les.extend_from_slice(&u32b(t.cid));
                        les.extend_from_slice(&u32b(t.vid));
                    }
                    nle += 1;
                }
            }
            nh += hints.len() as u64;
        }
        let w = |name: &str, b: &[u8]| std::fs::write(dir.join(name), b).unwrap();
        w("coeffs.bin", &coeffs);
        w("layers.idx", &idx);
        w("hints.idx", &hidx);
        w("layers_descs.bin", &descs);
        w("layers_terms.bin", &terms);
        w("layers_hints.bin", &calls);
        w("hint_in_les.bin", &les);
        w("desc_decl_idx.bin", &decl);
        w(
            "circuit_meta.txt",
            format!(
                "n_wires={}\nn_inputs={}\nn_coefficients={}\nn_layers={}\nn_descs={nd}\nn_terms={nt}\nn_hint_calls={nh}\nn_hint_input_les={nle}\nproduction=true\n",
                self.n_wires,
                self.n_inputs,
                self.coeffs.len(),
                self.layers.len()
            )
            .as_bytes(),
        );
    }
}

fn le_value(le: &[Term], coeffs: &[Fr], w: &[Fr], skip: Option<u32>) -> Fr {
    le.iter()
        .filter(|t| Some(t.vid) != skip)
        .fold(Fr::ZERO, |acc, t| acc + coeffs[t.cid as usize] * w[t.vid as usize])
}

/// (quotient, remainder) of the canonical value of x by p.
fn divrem_p(x: &Fr) -> ([u64; 4], u64) {
    let c = x.to_canonical();
    let mut q = [0u64; 4];
    let mut rem: u128 = 0;
    for i in (0..4).rev() {
        let cur = (rem << 64) | u128::from(c[i]);
        q[i] = (cur / u128::from(KB_P)) as u64;
        rem = cur % u128::from(KB_P);
    }
    (q, rem as u64)
}

fn kb_inv(a: u64) -> u64 {
    if a == 0 {
        0
    } else {
        SP1Field::from_canonical_u64(a).inverse().as_canonical_u32().into()
    }
}

/// gnark's solve of `c` (constraint/bn254/solver.go rules; hints as gnark-ffi's), in layer order.
/// Err where gnark returns an error (or panics: division by coefficient 0).
/// The solved wires and A, B, C (declaration order).
type Solution = (Vec<Fr>, Vec<Fr>, Vec<Fr>, Vec<Fr>);

fn cpu_solve(c: &Circuit, init: &[Fr]) -> Result<Solution, String> {
    let mut w = init.to_vec();
    let n_c = c.decl.len();
    let (mut a_out, mut b_out, mut c_out) =
        (vec![Fr::ZERO; n_c], vec![Fr::ZERO; n_c], vec![Fr::ZERO; n_c]);
    let cf = &c.coeffs;
    for (hints, r1cs) in &c.layers {
        for h in hints {
            // The GPU solver's shape rule (stricter than gnark, whose hints ignore extra outputs;
            // gnark's frontend never emits other shapes).
            let shape_ok = match h.kind {
                0 => h.inputs.len() == 1,
                1 | 4 => h.inputs.len() == 1 && h.n_out == 1,
                2 | 3 => h.inputs.len() == 1 && h.n_out == 2,
                5 => h.inputs.len() == 4 && h.n_out == 4,
                _ => false,
            };
            if !shape_ok {
                return Err("hint shape".to_string());
            }
            let ins: Vec<Fr> = h.inputs.iter().map(|le| le_value(le, cf, &w, None)).collect();
            let o = h.out_first as usize;
            match h.kind {
                0 => {
                    let can = ins[0].to_canonical();
                    for i in 0..h.n_out as usize {
                        let bit = if i < 256 { (can[i / 64] >> (i % 64)) & 1 } else { 0 };
                        w[o + i] = Fr::from_u64(bit);
                    }
                }
                1 => w[o] = if ins[0].is_zero() { Fr::ZERO } else { ins[0].inv() },
                2 => {
                    let can = ins[0].to_canonical();
                    if can[1] != 0 || can[2] != 0 || can[3] != 0 || can[0] >= KB_P {
                        return Err("SplitLimbsHint input >= p".to_string());
                    }
                    w[o] = Fr::from_u64(can[0] % (1 << 24));
                    w[o + 1] = Fr::from_u64(can[0] >> 24);
                }
                3 => {
                    let (q, r) = divrem_p(&ins[0]);
                    w[o] = Fr::from_canonical(&q);
                    w[o + 1] = Fr::from_u64(r);
                }
                4 => w[o] = Fr::from_u64(kb_inv(divrem_p(&ins[0]).1)),
                5 => {
                    let e: Vec<SP1Field> =
                        ins.iter().map(|x| SP1Field::from_canonical_u64(divrem_p(x).1)).collect();
                    let x = SP1ExtensionField::from_base_slice(&e);
                    let inv = x.try_inverse().unwrap_or(SP1ExtensionField::zero());
                    let limbs: &[SP1Field] = inv.as_base_slice();
                    for (k, v) in limbs.iter().enumerate() {
                        w[o + k] = Fr::from_u64(v.as_canonical_u32().into());
                    }
                }
                _ => return Err("hint kind".to_string()),
            }
        }
        for r in r1cs {
            let skip = |loc: u8| (r.loc == loc).then_some(r.out_wire);
            let a = le_value(&r.l, cf, &w, skip(1));
            let b = le_value(&r.r, cf, &w, skip(2));
            let cc = le_value(&r.o, cf, &w, skip(3));
            if r.loc == 0 {
                if a * b != cc {
                    return Err("unsatisfied check".to_string());
                }
            } else {
                let mut wire = Fr::ZERO;
                match r.loc {
                    3 => wire = a * b - cc,
                    1 | 2 => {
                        let (div, part) = if r.loc == 1 { (b, a) } else { (a, b) };
                        if div.is_zero() {
                            if a * b != cc {
                                return Err("zero divisor with C != 0".to_string());
                            }
                        } else {
                            wire = cc * div.inv() - part;
                        }
                    }
                    _ => return Err("loc".to_string()),
                }
                match r.out_coeff {
                    0 => return Err("division by coefficient 0".to_string()),
                    1 => {}
                    3 => wire = -wire,
                    id => wire *= cf[id as usize].inv(),
                }
                w[r.out_wire as usize] = wire;
            }
        }
    }
    // A, B, C: full sums over the solved wires, at the declaration index.
    let mut li = 0usize;
    for (_, r1cs) in &c.layers {
        for r in r1cs {
            let d = c.decl[li] as usize;
            a_out[d] = le_value(&r.l, cf, &w, None);
            b_out[d] = le_value(&r.r, cf, &w, None);
            c_out[d] = le_value(&r.o, cf, &w, None);
            li += 1;
        }
    }
    Ok((w, a_out, b_out, c_out))
}

/// Options of one random circuit.
#[derive(Clone, Copy)]
struct Shape {
    seed: u64,
    layers: usize,
    /// Widths (R1Cs per layer) are drawn from this list.
    widths: &'static [usize],
    /// Hint calls per layer, drawn from this list.
    hints: &'static [usize],
    /// Longest linear expression.
    max_terms: usize,
    /// Every R1C solves a wire (no loc 0 checks other than true ones) unless `bad` names one.
    bad: Bad,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bad {
    None,
    /// One verify R1C that does not hold.
    Unsatisfied,
    /// A zero divisor with C != 0.
    ZeroDivisor,
    /// The unknown's coefficient is coefficient 0.
    CoeffZero,
    /// A SplitLimbsHint input >= p.
    SplitInput,
    /// A hint with the wrong number of outputs.
    HintShape,
}

/// A random circuit and its initial wires. Wires: [0] ONE, [1, n_inputs) inputs, of which the
/// first `n_small` are KoalaBear-sized; every later wire is solved once, at a layer above all of
/// its inputs' layers.
fn random_circuit(s: Shape) -> (Circuit, Vec<Fr>) {
    let mut rng = Rng(s.seed);
    // Coefficients: gnark's constant ids 0 = 0, 1 = 1, 2 = 2, 3 = -1, then random ones.
    let mut coeffs = vec![Fr::ZERO, Fr::ONE, Fr::from_u64(2), -Fr::ONE];
    coeffs.extend((0..28).map(|_| rng.fr()));
    let n_cf = coeffs.len() as u64;
    let n_small = 24u32;
    let n_inputs = 1 + n_small + 40;
    let mut init: Vec<Fr> = vec![Fr::ONE];
    init.extend((0..n_small).map(|i| {
        if i % 6 == 0 {
            Fr::ZERO
        } else {
            Fr::from_u64(rng.below(KB_P))
        }
    }));
    init.extend((0..40).map(|_| rng.fr()));
    // Solved wires so far (any value), and the KoalaBear-sized ones among them.
    let mut solved: Vec<u32> = (0..n_inputs).collect();
    let mut small: Vec<u32> = (1..=n_small).collect();
    let mut next_wire = n_inputs;
    let mut layers = Vec::new();
    let mut n_decl = 0u32;
    let mut bad_left = s.bad;
    let rand_le = |rng: &mut Rng, solved: &[u32], max: usize| -> Vec<Term> {
        let n = if rng.below(16) == 0 { max } else { rng.below(6) as usize };
        (0..n)
            .map(|_| Term {
                cid: rng.below(n_cf) as u32,
                vid: solved[rng.below(solved.len() as u64) as usize],
            })
            .collect()
    };
    layers.push((Vec::new(), Vec::new())); // layer 0: inputs only (as prep-circuit-prod writes)
    for _ in 1..s.layers {
        let mut hints = Vec::new();
        let mut new_small = Vec::new();
        let mut new_solved = Vec::new();
        let nh = s.hints[rng.below(s.hints.len() as u64) as usize];
        for _ in 0..nh {
            let kind = rng.below(6) as u8;
            let (n_in, n_out) = match kind {
                0 => (1, [1u32, 8, 31, 64, 254, 256, 260][rng.below(7) as usize]),
                1 | 4 => (1, 1),
                2 | 3 => (1, 2),
                _ => (4, 4),
            };
            let inputs: Vec<Vec<Term>> = (0..n_in)
                .map(|_| {
                    if kind == 2 {
                        // A KoalaBear-sized wire with coefficient 1 (SplitLimbs needs x < p).
                        vec![Term { cid: 1, vid: small[rng.below(small.len() as u64) as usize] }]
                    } else {
                        rand_le(&mut rng, &solved, s.max_terms)
                    }
                })
                .collect();
            let mut h = Hint { kind, inputs, out_first: next_wire, n_out };
            if bad_left == Bad::SplitInput && kind == 2 {
                h.inputs = vec![vec![Term { cid: 1, vid: solved[n_inputs as usize - 1] }]];
                bad_left = Bad::None;
            }
            if bad_left == Bad::HintShape && kind == 1 {
                h.n_out = 2;
                bad_left = Bad::None;
            }
            for k in 0..h.n_out {
                new_solved.push(next_wire + k);
                // Bits, remainders, limbs and KoalaBear inverses are below p.
                if kind != 1 && !(kind == 3 && k == 0) {
                    new_small.push(next_wire + k);
                }
            }
            next_wire += h.n_out;
            hints.push(h);
        }
        // R1Cs see this layer's hint outputs.
        let mut visible = solved.clone();
        visible.extend_from_slice(&new_solved);
        let nr = s.widths[rng.below(s.widths.len() as u64) as usize];
        let mut r1cs = Vec::new();
        for _ in 0..nr {
            let kind = rng.below(10);
            let mut r = R1c {
                l: rand_le(&mut rng, &visible, s.max_terms),
                r: rand_le(&mut rng, &visible, s.max_terms),
                o: rand_le(&mut rng, &visible, s.max_terms),
                loc: 0,
                out_coeff: 0,
                out_wire: 0,
            };
            if kind == 0 {
                // A true check: X * 1 = X.
                r.r = vec![Term { cid: 1, vid: 0 }];
                r.o = r.l.clone();
                if bad_left == Bad::Unsatisfied {
                    r.o.push(Term { cid: 1, vid: 0 });
                    bad_left = Bad::None;
                }
            } else {
                let loc = match kind {
                    1..=3 => 1,
                    4..=6 => 2,
                    _ => 3,
                };
                let cid = match rng.below(4) {
                    0 => 3,
                    1 => 1,
                    2 => 2,
                    _ => 4 + rng.below(n_cf - 4) as u32,
                };
                let t = Term { cid, vid: next_wire };
                // A divisor that is not zero (a random constant term on the ONE wire), unless
                // the zero-divisor case below clears it.
                let konst = Term { cid: 4 + rng.below(n_cf - 4) as u32, vid: 0 };
                match loc {
                    1 => r.r.push(konst),
                    2 => r.l.push(konst),
                    _ => {}
                }
                if loc != 3 && rng.below(8) == 0 {
                    // Zero divisor; gnark accepts it when C = 0 (the unknown stays 0).
                    if loc == 1 {
                        r.r.clear()
                    } else {
                        r.l.clear()
                    }
                    r.o.clear();
                    if bad_left == Bad::ZeroDivisor {
                        r.o = vec![Term { cid: 1, vid: 0 }];
                        bad_left = Bad::None;
                    }
                }
                let le = match loc {
                    1 => &mut r.l,
                    2 => &mut r.r,
                    _ => &mut r.o,
                };
                let at = rng.below(le.len() as u64 + 1) as usize;
                le.insert(at, t);
                r.loc = loc;
                r.out_coeff = cid;
                r.out_wire = next_wire;
                if bad_left == Bad::CoeffZero {
                    r.out_coeff = 0;
                    le[at].cid = 0;
                    bad_left = Bad::None;
                }
                new_solved.push(next_wire);
                next_wire += 1;
            }
            r1cs.push(r);
            n_decl += 1;
        }
        solved.extend_from_slice(&new_solved);
        small.extend_from_slice(&new_small);
        layers.push((hints, r1cs));
    }
    // A random declaration order (a permutation).
    let mut decl: Vec<u32> = (0..n_decl).collect();
    for i in (1..decl.len()).rev() {
        decl.swap(i, rng.below(i as u64 + 1) as usize);
    }
    init.resize(next_wire as usize, Fr::ZERO);
    (Circuit { coeffs, n_wires: next_wire, n_inputs, layers, decl }, init)
}

fn as_bytes(v: &[Fr], canonical: bool) -> Vec<u8> {
    v.iter().flat_map(|x| if canonical { canon_bytes(x) } else { fr_bytes(x) }).collect()
}

fn tmp_dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("metal_r1cs").join(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

const WIDTHS: &[usize] = &[0, 1, 1, 2, 3, 31, 32, 33, 255, 256, 257, 1500];
const HINTS: &[usize] = &[0, 0, 0, 1, 2, 7, 1023, 1024, 1025];

#[test]
fn random_circuits_match_the_cpu_interpreter() {
    let shapes = [
        Shape { seed: 11, layers: 60, widths: WIDTHS, hints: HINTS, max_terms: 70, bad: Bad::None },
        Shape {
            seed: 12,
            layers: 400,
            widths: &[1, 2, 5],
            hints: &[0, 1, 3],
            max_terms: 40,
            bad: Bad::None,
        },
        Shape {
            seed: 13,
            layers: 8,
            widths: &[20000, 40000],
            hints: &[0, 5000],
            max_terms: 300,
            bad: Bad::None,
        },
        Shape { seed: 14, layers: 2, widths: &[1], hints: &[0], max_terms: 3, bad: Bad::None },
    ];
    let _g = gpu_lock();
    for shape in shapes {
        let (circuit, init) = random_circuit(shape);
        let dir = tmp_dir(&format!("random-{}", shape.seed));
        circuit.write(&dir);
        let (w, a, b, c) =
            cpu_solve(&circuit, &init).expect("the CPU interpreter refuses a good circuit");
        let init_b = as_bytes(&init, false);
        let (w, a, b, c) =
            (as_bytes(&w, false), as_bytes(&a, true), as_bytes(&b, true), as_bytes(&c, true));
        for (mode, limits) in modes() {
            let s = Solver::create_with(&dir, limits).unwrap();
            for r in 0..repeat() {
                let out = solve_rust(&s, &init_b)
                    .unwrap_or_else(|e| panic!("seed {} {mode}: {e}", shape.seed));
                let what = format!("random seed {} {mode} rep {r}", shape.seed);
                assert_elems(&format!("{what} wires"), &out.wires, &w);
                assert_elems(&format!("{what} A"), &out.a, &a);
                assert_elems(&format!("{what} B"), &out.b, &b);
                assert_elems(&format!("{what} C"), &out.c, &c);
            }
            println!(
                "random seed {} {mode}: {} wires, {} R1Cs, {} layers, {} steps: ok",
                shape.seed,
                circuit.n_wires,
                circuit.decl.len(),
                circuit.layers.len(),
                s.steps().len()
            );
            note_peak();
        }
    }
}

#[test]
fn random_bad_circuits_are_refused_as_gnark_refuses_them() {
    let _g = gpu_lock();
    for (i, bad) in
        [Bad::Unsatisfied, Bad::ZeroDivisor, Bad::CoeffZero, Bad::SplitInput, Bad::HintShape]
            .into_iter()
            .enumerate()
    {
        let shape = Shape {
            seed: 100 + i as u64,
            layers: 40,
            widths: WIDTHS,
            hints: &[1, 4, 9],
            max_terms: 20,
            bad,
        };
        let (circuit, init) = random_circuit(shape);
        assert!(cpu_solve(&circuit, &init).is_err(), "{bad:?}: the CPU interpreter accepts it");
        let dir = tmp_dir(&format!("bad-{bad:?}"));
        circuit.write(&dir);
        let init_b = as_bytes(&init, false);
        for (mode, limits) in modes() {
            let s = Solver::create_with(&dir, limits).unwrap();
            match solve_rust(&s, &init_b) {
                Err(e @ SolveError::Unsatisfied { .. }) => println!("{bad:?} {mode}: {e}"),
                Err(e) => panic!("{bad:?} {mode}: {e}"),
                Ok(_) => panic!("{bad:?} {mode}: solved"),
            }
        }
    }
}

/// A change to one prep file.
type Corrupt = dyn Fn(&mut Vec<u8>);

#[test]
fn corrupt_circuit_data_is_refused() {
    let _g = gpu_lock();
    let shape = Shape {
        seed: 7,
        layers: 10,
        widths: &[3, 40],
        hints: &[0, 2],
        max_terms: 8,
        bad: Bad::None,
    };
    let (circuit, _) = random_circuit(shape);
    let good = tmp_dir("corrupt-base");
    circuit.write(&good);
    assert!(Solver::create(&good).is_ok());
    let cases: [(&str, &Corrupt); 6] = [
        ("layers_terms.bin", &|b| b[4..8].copy_from_slice(&u32::MAX.to_le_bytes())), // wire id
        ("layers_terms.bin", &|b| b[0..4].copy_from_slice(&1000u32.to_le_bytes())),  // coeff id
        ("layers_descs.bin", &|b| b[4..8].copy_from_slice(&u32::MAX.to_le_bytes())), // L count
        ("layers_hints.bin", &|b| b[16..20].copy_from_slice(&u32::MAX.to_le_bytes())), // outputs
        ("desc_decl_idx.bin", &|b| b[0..4].copy_from_slice(&u32::MAX.to_le_bytes())),
        ("layers.idx", &|b| b.truncate(b.len() - 1)),
    ];
    for (i, (file, f)) in cases.iter().enumerate() {
        let dir = tmp_dir(&format!("corrupt-{i}"));
        std::fs::create_dir_all(&dir).unwrap();
        for e in std::fs::read_dir(&good).unwrap() {
            let p = e.unwrap().path();
            std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
        let mut b = read(&dir.join(file));
        if b.len() < 20 {
            continue;
        }
        f(&mut b);
        std::fs::write(dir.join(file), &b).unwrap();
        match Solver::create(&dir) {
            Ok(_) => panic!("{file} case {i}: accepted"),
            Err(e) => println!("{file} case {i}: refused: {e}"),
        }
    }
}

// ---- SP1's wrap circuit ---------------------------------------------------------------------

#[test]
#[ignore = "SP1's Groth16 wrap circuit (~5 GB of GPU memory): gpu-run exclusive, SP1_B1_PREP and SP1_B1_REF"]
fn sp1_wrap_circuit_witness_matches_gnark() {
    let prep =
        PathBuf::from(std::env::var("SP1_B1_PREP").expect("SP1_B1_PREP: prep-circuit-prod output"));
    let refd =
        PathBuf::from(std::env::var("SP1_B1_REF").expect("SP1_B1_REF: gnark_ref solve output"));
    let _g = gpu_lock();
    let nw = meta(&refd.join("ref.txt"), "n_wires");
    let init = wires_initial(&refd, nw);
    let want_w = read(&refd.join("wires.bin"));
    let want_a = read(&refd.join("solution_a.bin"));
    let want_b = read(&refd.join("solution_b.bin"));
    let want_c = read(&refd.join("solution_c.bin"));
    let only = std::env::var("SP1_B1_MODES").ok();
    // SP1_B1_LIMITS="d,c;d,c": extra modes with these run limits (timing comparisons).
    let mut all: Vec<(String, RunLimits)> =
        modes().iter().map(|(m, l)| (m.to_string(), *l)).collect();
    if let Ok(v) = std::env::var("SP1_B1_LIMITS") {
        for p in v.split(';').filter(|p| !p.is_empty()) {
            let (d, c) = p.split_once(',').expect("SP1_B1_LIMITS: d,c;d,c");
            let limits = RunLimits {
                max_descs: d.trim().parse().unwrap(),
                max_calls: c.trim().parse().unwrap(),
            };
            all.push((format!("limits-{d}-{c}"), limits));
        }
    }
    for (mode, limits) in all {
        let mode = mode.as_str();
        if only.as_deref().is_some_and(|m| !m.split(',').any(|x| x == mode)) {
            continue;
        }
        let t0 = Instant::now();
        let s = Solver::create_with(&prep, limits).unwrap();
        let created = t0.elapsed();
        assert_eq!(s.n_wires(), nw);
        let runs = s.steps().iter().filter(|s| matches!(s, Step::Run { .. })).count();
        let mut first: Option<Out> = None;
        for r in 0..repeat() {
            let t = Instant::now();
            let out = solve_rust(&s, &init).unwrap_or_else(|e| panic!("{mode}: {e}"));
            let wall = t.elapsed();
            let st = s.stats();
            println!(
                "sp1 {mode} rep {r}: solve() {:.3} s (upload {:.3}, solve {:.3}, emit {:.3}, download {:.3}); \
                 {} dispatches; {} steps ({runs} runs); create {:.2} s",
                wall.as_secs_f64(),
                st.upload.as_secs_f64(),
                st.solve.as_secs_f64(),
                st.emit.as_secs_f64(),
                st.download.as_secs_f64(),
                st.dispatches,
                s.steps().len(),
                created.as_secs_f64()
            );
            match &first {
                None => {
                    assert_elems(&format!("sp1 {mode} wires"), &out.wires, &want_w);
                    assert_elems(&format!("sp1 {mode} A"), &out.a, &want_a);
                    assert_elems(&format!("sp1 {mode} B"), &out.b, &want_b);
                    assert_elems(&format!("sp1 {mode} C"), &out.c, &want_c);
                    println!("sp1 {mode}: wires, A, B, C equal gnark's ({nw} wires)");
                    first = Some(out);
                }
                Some(f) => assert!(
                    f.wires == out.wires && f.a == out.a && f.b == out.b && f.c == out.c,
                    "sp1 {mode}: repeat {r} differs"
                ),
            }
            note_peak();
        }
    }
    let st = alloc::stats();
    let (fp, fp_max) = footprint();
    println!(
        "sp1 G-MEM: GPU-resident now {} B, peak {} B; phys_footprint {fp} B (lifetime max {fp_max} B)",
        st.resident_bytes, st.peak_resident_bytes
    );
}

// ---- Schedule -------------------------------------------------------------------------------

#[test]
fn schedule_groups_runs_of_small_layers() {
    let l = |d: u32, h: u32| [0, h, 0, d];
    let layers = [l(0, 0), l(1, 0), l(300, 0), l(2, 1), l(3, 2000), l(1, 1), l(1, 0), l(5, 5)];
    let lim = RunLimits { max_descs: 256, max_calls: 1024 };
    assert_eq!(
        schedule(&layers, lim),
        vec![
            Step::Run { first: 0, end: 2 },
            Step::Layer(2),
            Step::Layer(3), // a run of one layer goes alone
            Step::Layer(4),
            Step::Run { first: 5, end: 8 },
        ]
    );
    let off = RunLimits { max_descs: 0, max_calls: 0 };
    assert_eq!(schedule(&layers, off), (0..8).map(Step::Layer).collect::<Vec<_>>());
    let all = RunLimits { max_descs: u32::MAX, max_calls: u32::MAX };
    assert_eq!(schedule(&layers, all), vec![Step::Run { first: 0, end: 8 }]);
}

/// This process's phys_footprint and its lifetime maximum (rusage_info_v4).
fn footprint() -> (u64, u64) {
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        fn getpid() -> i32;
    }
    let mut buf = [0u64; 64];
    // SAFETY: RUSAGE_INFO_V4 (4) fills a rusage_info_v4 (37 words) into a 64-word buffer.
    let rc = unsafe { proc_pid_rusage(getpid(), 4, buf.as_mut_ptr()) };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (buf[9], buf[30])
}

/// G-MEM (runs last by name): peak GPU-resident bytes and phys_footprint of the suite.
#[test]
fn zz_memory_report() {
    let _g = gpu_lock();
    note_peak();
    let (fp, fp_max) = footprint();
    println!(
        "B1 G-MEM: peak GPU-resident (allocator) {} B, phys_footprint {fp} B (lifetime max {fp_max} B)",
        PEAK_RESIDENT.load(std::sync::atomic::Ordering::Relaxed),
    );
}

/// Timing only (no compare): SP1's circuit solved `SP1_B1_REPEAT` times per mode of `SP1_B1_LIMITS`
/// (`d,c;d,c`, default: the default limits and per-layer). `gpu-run` exclusive.
#[test]
#[ignore = "timing of SP1's wrap circuit solve: gpu-run exclusive, SP1_B1_PREP and SP1_B1_REF"]
fn sp1_wrap_circuit_timing() {
    let prep = PathBuf::from(std::env::var("SP1_B1_PREP").expect("SP1_B1_PREP"));
    let refd = PathBuf::from(std::env::var("SP1_B1_REF").expect("SP1_B1_REF"));
    let _g = gpu_lock();
    let init = wires_initial(&refd, meta(&refd.join("ref.txt"), "n_wires"));
    let spec = std::env::var("SP1_B1_LIMITS").unwrap_or_else(|_| "32,128;0,0".into());
    for p in spec.split(';').filter(|p| !p.is_empty()) {
        let (d, c) = p.split_once(',').unwrap();
        let limits = RunLimits {
            max_descs: d.trim().parse().unwrap(),
            max_calls: c.trim().parse().unwrap(),
        };
        let s = Solver::create_with(&prep, limits).unwrap();
        for r in 0..repeat() {
            let res = solve_rust(&s, &init);
            let st = s.stats();
            println!(
                "timing {d},{c} rep {r}: solve {:.3} s, emit {:.3} s, upload {:.3}, download {:.3}; {} dispatches; {}",
                st.solve.as_secs_f64(),
                st.emit.as_secs_f64(),
                st.upload.as_secs_f64(),
                st.download.as_secs_f64(),
                st.dispatches,
                if res.is_ok() { "solved".to_string() } else { format!("{}", res.err().unwrap()) }
            );
        }
    }
}

/// Latency probe (timing only): chains of single-R1C layers, and of layers with one hint of each
/// kind, per-layer and in runs. `gpu-run --light`.
#[test]
#[ignore = "timing probe"]
fn latency_probe() {
    let _g = gpu_lock();
    let chain = |name: &str, layers: usize, kind: Option<u8>| {
        let mut rng = Rng(99);
        let coeffs = vec![Fr::ZERO, Fr::ONE, Fr::from_u64(2), -Fr::ONE, rng.fr()];
        let mut init = vec![Fr::ONE, Fr::from_u64(12345), rng.fr()];
        let mut prev = 2u32;
        let mut next = 3u32;
        let mut ls = vec![(Vec::new(), Vec::new())];
        for _ in 1..layers {
            let mut hints = Vec::new();
            let mut src = prev;
            if let Some(k) = kind.filter(|&k| k < 9) {
                let (n_in, n_out) = match k {
                    0 => (1, 254),
                    1 | 4 => (1, 1),
                    2 | 3 => (1, 2),
                    _ => (4, 4),
                };
                let inp = if k == 2 { 1 } else { prev };
                hints.push(Hint {
                    kind: k,
                    inputs: (0..n_in).map(|_| vec![Term { cid: 1, vid: inp }]).collect(),
                    out_first: next,
                    n_out,
                });
                src = next;
                next += n_out;
            }
            let light = kind == Some(9);
            let r = R1c {
                l: if light {
                    vec![Term { cid: 1, vid: src }]
                } else {
                    vec![Term { cid: 1, vid: src }, Term { cid: 4, vid: 0 }]
                },
                r: if light {
                    vec![Term { cid: 1, vid: 0 }]
                } else {
                    vec![Term { cid: 1, vid: prev }]
                },
                o: vec![Term { cid: 1, vid: next }],
                loc: 3,
                out_coeff: 1,
                out_wire: next,
            };
            prev = next;
            next += 1;
            ls.push((hints, vec![r]));
        }
        let n = ls.iter().map(|l| l.1.len()).sum::<usize>() as u32;
        let c = Circuit { coeffs, n_wires: next, n_inputs: 3, layers: ls, decl: (0..n).collect() };
        init.resize(next as usize, Fr::ZERO);
        let dir = tmp_dir(&format!("probe-{name}"));
        c.write(&dir);
        let init_b = as_bytes(&init, false);
        let want = cpu_solve(&c, &init).unwrap().0;
        for (mode, limits) in modes() {
            let s = Solver::create_with(&dir, limits).unwrap();
            let mut best = f64::MAX;
            for _ in 0..3 {
                let out = solve_rust(&s, &init_b).unwrap();
                assert_elems(name, &out.wires, &as_bytes(&want, false));
                best = best.min(s.stats().solve.as_secs_f64());
            }
            println!(
                "probe {name} {mode}: {layers} layers, best solve {:.3} ms = {:.2} us/layer",
                best * 1e3,
                best * 1e6 / layers as f64
            );
        }
    };
    chain("r1c", 4000, None);
    chain("r1c-light", 4000, Some(9));
    for k in 0..6u8 {
        chain(&format!("hint{k}"), 1000, Some(k));
    }
}
