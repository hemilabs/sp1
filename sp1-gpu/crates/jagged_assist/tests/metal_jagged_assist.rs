//! I4b (docs/metal-port/PLAN.md section 6, W2): the jagged evaluation proof of the shard prover
//! (`prove_jagged_evaluation_sync`, the `basefold_jagged_eval` phase of
//! `shard_prover/src/prover.rs`) on the Metal backend, against the CPU prover's
//! (`slop_jagged::JaggedAssistProver<GC>`, i.e. `JaggedEvalSumcheckProver` over
//! `JaggedAssistSumAsPolyCPUImpl`), with both device challengers: the KoalaBear duplex challenger
//! (core and compress, `KoalaBearDegree4Duplex`) and the MultiField32 challenger (wrap,
//! `Poseidon2Bn254GlobalConfig`; E-W1b-7: the MultiField32 instantiation of
//! `observe_exts_sample_ext(c0, c1, c2)` runs in `interpolateAndObserve_kernel_multi_field_32` and
//! `bp_cached_interpolate_kernel_multi_field_32`).
//!
//! Each case is a set of row counts (with empty columns and repeated prefix sums, which the
//! prover condenses), random `z_row`, `z_col`, `z_trace`, and a CPU challenger that has absorbed a
//! random prefix. The GPU run gets the claim the shard prover passes (the jagged little polynomial's
//! value, as the CPU prover computes it). Required, element for element: every round message (the
//! transcript of this stage), the claimed sum, the point and the final evaluation, and the state of
//! the host challenger after the stage (its next sampled extension element). The proof also passes
//! `partially_verify_sumcheck_proof`, and the final evaluation equals the verifier's formula.
//!
//! The three device paths of `prove_jagged_eval_sumcheck_sync`, each read once per process from the
//! environment, run in child processes:
//! - default: the cached branching program with the v2 round kernel (`bp_cached_precompute`,
//!   `bp_cached_round2`, `bp_cached_interpolate_*`);
//! - `SP1_GPU_BP_ROUND2=0`: the v1 round kernel (`bp_cached_round`);
//! - `SP1_GPU_JAGGED_ASSIST_CACHED=0`: round by round (`branching_program_kernel`,
//!   `interpolateAndObserve_kernel_*`, `fixLastVariable_kernel`).
//!
//! The kernels exist on the Metal backend only: with another backend the tests return at once.
//! Run under `gpu-run --light` with `--test-threads=1`.
#![cfg(target_os = "macos")]

use std::process::Command;

use rand::{rngs::StdRng, Rng, SeedableRng};
use slop_algebra::AbstractField;
use slop_alloc::CpuBackend;
use slop_bn254::{Bn254Fr, Poseidon2Bn254GlobalConfig};
use slop_challenger::{CanObserve, FieldChallenger, IopCtx};
use slop_jagged::{
    JaggedAssistProver, JaggedEvalProver, JaggedLittlePolynomialProverParams,
    JaggedSumcheckEvalProof,
};
use slop_koala_bear::KoalaBearDegree4Duplex;
use slop_multilinear::{Mle, Point};
use slop_sumcheck::partially_verify_sumcheck_proof;
use sp1_gpu_challenger::{DuplexChallenger, MultiField32Challenger};
use sp1_gpu_cudart::TaskScope;
use sp1_gpu_jagged_assist::prove_jagged_evaluation_sync;
use sp1_primitives::{SP1ExtensionField, SP1Field};

type F = SP1Field;
type EF = SP1ExtensionField;
type DuplexGC = KoalaBearDegree4Duplex;
type Mf32GC = Poseidon2Bn254GlobalConfig<F, EF>;

fn on_metal() -> bool {
    sp1_gpu_cudart::sys::BACKEND == "metal"
}

fn log2_ceil(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as usize
    }
}

/// One jagged-eval case: row counts and the three points.
struct Case {
    name: String,
    row_counts: Vec<usize>,
    log_max_row_count: usize,
    z_row: Point<EF>,
    z_col: Point<EF>,
    z_trace: Point<EF>,
    prefix: Vec<u32>,
}

impl Case {
    fn new(rng: &mut StdRng, name: &str, row_counts: Vec<usize>) -> Self {
        let max = row_counts.iter().copied().max().unwrap_or(1).max(1);
        let log_max_row_count = log2_ceil(max).max(1);
        let total: usize = row_counts.iter().sum();
        let log_m = log2_ceil(total.max(1));
        Case {
            name: name.to_owned(),
            log_max_row_count,
            z_row: (0..log_max_row_count).map(|_| rng.gen::<EF>()).collect(),
            z_col: (0..log2_ceil(row_counts.len()).max(1)).map(|_| rng.gen::<EF>()).collect(),
            z_trace: (0..log_m + 1).map(|_| rng.gen::<EF>()).collect(),
            prefix: (0..rng.gen_range(0..40)).map(|_| rng.gen_range(0..0x7f00_0001)).collect(),
            row_counts,
        }
    }

    fn params(&self) -> JaggedLittlePolynomialProverParams {
        JaggedLittlePolynomialProverParams::new(self.row_counts.clone(), self.log_max_row_count)
    }

    fn challenger<GC: IopCtx<F = F, EF = EF>>(&self) -> GC::Challenger {
        let mut c = GC::default_challenger();
        for &x in &self.prefix {
            c.observe(F::from_canonical_u32(x));
        }
        c
    }

    /// The claim the shard prover passes: the jagged little polynomial at the points.
    fn expected_sum(&self) -> EF {
        self.params().into_verifier_params::<F>().full_jagged_little_polynomial_evaluation(
            &self.z_row,
            &self.z_col,
            &self.z_trace,
        )
    }
}

fn cases() -> Vec<Case> {
    let mut rng = StdRng::seed_from_u64(0x14b);
    let mut out = vec![
        Case::new(&mut rng, "slop test shape", vec![12, 1, 0, 0, 17, 0]),
        Case::new(&mut rng, "one column", vec![5]),
        Case::new(&mut rng, "two columns, one empty", vec![0, 64]),
        Case::new(&mut rng, "powers of two", vec![1 << 10, 1 << 10, 1 << 8, 1 << 12]),
    ];
    // Shard-like layouts: chips with several columns of one height, empty chips, and padding.
    for (name, chips, max_log) in
        [("40 chips", 40usize, 12u32), ("300 chips", 300, 16), ("1500 chips", 1500, 20)]
    {
        let mut counts = Vec::new();
        for _ in 0..chips {
            let h = if rng.gen_ratio(1, 6) { 0 } else { rng.gen_range(1..=1usize << max_log) };
            for _ in 0..rng.gen_range(1..8) {
                counts.push(h);
            }
        }
        out.push(Case::new(&mut rng, name, counts));
    }
    // Many columns: more than 1024 threadgroups of `bp_cached_round2` (64 columns each), the
    // round kernels' grid clamp, so its grid-stride loop runs.
    let counts = (0..70_000).map(|_| rng.gen_range(0..64usize)).collect();
    out.push(Case::new(&mut rng, "70000 columns", counts));
    // More than 1024 threadgroups of the v1 round kernel `bp_cached_round` (256 columns each:
    // over 262,144 columns), so that its grid-stride loop runs too (SP1_GPU_BP_ROUND2=0).
    let counts = (0..300_001).map(|_| rng.gen_range(0..4usize)).collect();
    out.push(Case::new(&mut rng, "300001 columns", counts));
    out
}

/// The CPU prover's proof and the host challenger's next sample after it.
fn cpu_proof<GC: IopCtx<F = F, EF = EF>>(case: &Case) -> (JaggedSumcheckEvalProof<EF>, EF) {
    let mut challenger = case.challenger::<GC>();
    let proof = JaggedAssistProver::<GC>::default().prove_jagged_evaluation(
        &case.params(),
        &case.z_row,
        &case.z_col,
        &case.z_trace,
        &mut challenger,
        CpuBackend,
    );
    let next: EF = challenger.sample_ext_element();
    (proof, next)
}

#[track_caller]
fn assert_same(what: &str, got: &JaggedSumcheckEvalProof<EF>, want: &JaggedSumcheckEvalProof<EF>) {
    let (g, w) = (&got.partial_sumcheck_proof, &want.partial_sumcheck_proof);
    assert_eq!(g.univariate_polys.len(), w.univariate_polys.len(), "{what}: number of rounds");
    for (r, (a, b)) in g.univariate_polys.iter().zip(&w.univariate_polys).enumerate() {
        assert_eq!(a.coefficients, b.coefficients, "{what}: round {r} message");
    }
    assert_eq!(g.claimed_sum, w.claimed_sum, "{what}: claimed sum");
    assert_eq!(g.point_and_eval.0.to_vec(), w.point_and_eval.0.to_vec(), "{what}: point");
    assert_eq!(g.point_and_eval.1, w.point_and_eval.1, "{what}: evaluation");
}

/// The proof verifies and its evaluation is the verifier's formula.
fn check_verifies<GC: IopCtx<F = F, EF = EF>>(case: &Case, proof: &JaggedSumcheckEvalProof<EF>) {
    let p = &proof.partial_sumcheck_proof;
    let mut challenger = case.challenger::<GC>();
    challenger.observe_ext_element(case.expected_sum());
    let rounds = p.univariate_polys.len();
    partially_verify_sumcheck_proof(p, &mut challenger, rounds, 2)
        .unwrap_or_else(|e| panic!("{}: the proof does not verify: {e:?}", case.name));
    // h(point) = sum_c eq(z_col, c) eq(merged prefix sums of c, point) BP(point halves).
    let params = case.params().into_verifier_params::<F>();
    let point = &p.point_and_eval.0;
    let (lower, upper) = point.split_at(point.dimension() / 2);
    let bp = slop_jagged::BranchingProgram::new(case.z_row.clone(), case.z_trace.clone());
    let h = bp.eval(&lower, &upper);
    let eq_col = Mle::blocking_partial_lagrange(&case.z_col);
    let eq_col = eq_col.guts().as_slice();
    let mut want = EF::zero();
    for (c, w) in params.col_prefix_sums.windows(2).enumerate() {
        let mut merged = w[0].clone();
        merged.extend(&w[1]);
        let merged: Point<EF> = merged.iter().map(|&x| EF::from(x)).collect();
        want += eq_col[c] * Mle::full_lagrange_eval(&merged, point) * h;
    }
    assert_eq!(p.point_and_eval.1, want, "{}: final evaluation", case.name);
}

/// The Metal proof with device challenger `DC` and the host challenger's next sample after it.
fn metal_proof<GC, DC>(t: &TaskScope, case: &Case) -> (JaggedSumcheckEvalProof<EF>, EF)
where
    GC: IopCtx<F = F, EF = EF>,
    DC: sp1_gpu_jagged_assist::AsMutRawChallenger
        + sp1_gpu_challenger::FromHostChallengerSync<GC::Challenger>
        + Clone
        + Send
        + Sync,
    TaskScope: sp1_gpu_jagged_assist::BranchingProgramKernel<F, EF, DC>,
{
    let mut challenger = case.challenger::<GC>();
    let proof = prove_jagged_evaluation_sync::<F, EF, GC::Challenger, DC>(
        &case.params(),
        &case.z_row,
        &case.z_col,
        &case.z_trace,
        &mut challenger,
        case.expected_sum(),
        t,
    );
    let next: EF = challenger.sample_ext_element();
    (proof, next)
}

/// Every case, both challengers, in this process's device path.
fn stage_suite(path: &str) {
    let cases = cases();
    sp1_gpu_cudart::run_sync_in_place(|t| {
        for case in &cases {
            let what = format!("{path}, {}, duplex", case.name);
            let (want, want_next) = cpu_proof::<DuplexGC>(case);
            let (got, got_next) = metal_proof::<DuplexGC, DuplexChallenger<F, TaskScope>>(&t, case);
            assert_same(&what, &got, &want);
            assert_eq!(got_next, want_next, "{what}: challenger state after the stage");
            check_verifies::<DuplexGC>(case, &got);

            let what = format!("{path}, {}, multi_field_32", case.name);
            let (want, want_next) = cpu_proof::<Mf32GC>(case);
            let (got, got_next) =
                metal_proof::<Mf32GC, MultiField32Challenger<F, Bn254Fr, TaskScope>>(&t, case);
            assert_same(&what, &got, &want);
            assert_eq!(got_next, want_next, "{what}: challenger state after the stage");
            check_verifies::<Mf32GC>(case, &got);
            eprintln!("{what}: {} rounds equal", got.partial_sumcheck_proof.univariate_polys.len());
        }
    })
    .unwrap();
}

fn is_child() -> bool {
    std::env::var("I4B_CHILD").is_ok_and(|v| v == "1")
}

fn run_child(envs: &[(&str, &str)]) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "child_stage_suite", "--ignored", "--nocapture", "--test-threads=1"])
        .env("I4B_CHILD", "1");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child {envs:?} failed:\n{text}");
    assert!(text.contains("I4B CHILD DONE"), "{text}");
}

#[test]
fn cached_round2_matches_cpu() {
    if !on_metal() {
        return;
    }
    run_child(&[("SP1_GPU_JAGGED_ASSIST_CACHED", "1"), ("SP1_GPU_BP_ROUND2", "1")]);
}

#[test]
fn cached_round1_matches_cpu() {
    if !on_metal() {
        return;
    }
    run_child(&[("SP1_GPU_JAGGED_ASSIST_CACHED", "1"), ("SP1_GPU_BP_ROUND2", "0")]);
}

#[test]
fn round_by_round_matches_cpu() {
    if !on_metal() {
        return;
    }
    run_child(&[("SP1_GPU_JAGGED_ASSIST_CACHED", "0")]);
}

#[test]
#[ignore = "child process of the *_matches_cpu tests"]
fn child_stage_suite() {
    assert!(is_child());
    let path = format!(
        "cached={} round2={}",
        std::env::var("SP1_GPU_JAGGED_ASSIST_CACHED").unwrap_or_default(),
        std::env::var("SP1_GPU_BP_ROUND2").unwrap_or_default()
    );
    stage_suite(&path);
    eprintln!("I4B CHILD DONE");
}

/// G-DET: 20 runs of the largest shard-like case on the default path give the same proof and
/// challenger state, equal to the CPU's.
#[test]
fn repeated_runs_are_identical() {
    if !on_metal() {
        return;
    }
    let case = cases().into_iter().find(|c| c.name == "1500 chips").unwrap();
    let (want, want_next) = cpu_proof::<DuplexGC>(&case);
    let (want_mf, want_mf_next) = cpu_proof::<Mf32GC>(&case);
    sp1_gpu_cudart::run_sync_in_place(|t| {
        for k in 0..20 {
            let (got, next) = metal_proof::<DuplexGC, DuplexChallenger<F, TaskScope>>(&t, &case);
            assert_same(&format!("run {k}, duplex"), &got, &want);
            assert_eq!(next, want_next, "run {k}, duplex: challenger");
            let (got, next) =
                metal_proof::<Mf32GC, MultiField32Challenger<F, Bn254Fr, TaskScope>>(&t, &case);
            assert_same(&format!("run {k}, multi_field_32"), &got, &want_mf);
            assert_eq!(next, want_mf_next, "run {k}, multi_field_32: challenger");
        }
    })
    .unwrap();
}

/// G-MEM / timing at the T2' fixtures' scale (threshold 2^27), the default path: chips of 1 to 39
/// columns of one power-of-two height (2^4 to 2^21) until the heights sum to at least
/// 2^27 - 2^21 (seed 27: 1160 columns, 185,889,952 rows, since the last chip can add up to
/// 39 x 2^21). Prints the wall time of the second run, the allocator's peak GPU-resident bytes
/// over it (the binding G-MEM figure, E-W1b-8), `sp1-gpu-cudart`'s live-byte peak and
/// `phys_footprint`. With `SP1_METAL_PROFILE=1` the exit report's stage `"jagged_eval"` holds the
/// counters of both runs (the warm-up and the timed one; the test sets another stage after each).
/// Ignored: run with plain `gpu-run`.
#[test]
#[ignore = "fixture scale; run under plain gpu-run"]
fn stage_at_fixture_scale() {
    if !on_metal() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(27);
    let mut counts = Vec::new();
    while counts.iter().sum::<usize>() < (1 << 27) - (1 << 21) {
        let h = 1usize << rng.gen_range(4..=21);
        for _ in 0..rng.gen_range(1..40) {
            counts.push(h);
        }
    }
    let case = Case::new(&mut rng, "fixture scale", counts);
    eprintln!(
        "columns {}, total {}, rounds {}",
        case.row_counts.len(),
        case.row_counts.iter().sum::<usize>(),
        2 * case.z_trace.dimension()
    );
    let (want, want_next) = cpu_proof::<DuplexGC>(&case);
    sp1_gpu_cudart::run_sync_in_place(|t| {
        // Warm the pipelines, then time.
        let _ = metal_proof::<DuplexGC, DuplexChallenger<F, TaskScope>>(&t, &case);
        sp1_gpu_cudart::sys::metal_profile_stage("i4b_test");
        let footprint_before = phys_footprint();
        sp1_gpu_cudart::vram_reset_peak();
        sp1_gpu_cudart::sys::metal_alloc_begin_phase("i4b_jagged_eval");
        let start = std::time::Instant::now();
        let (got, next) = metal_proof::<DuplexGC, DuplexChallenger<F, TaskScope>>(&t, &case);
        let elapsed = start.elapsed();
        sp1_gpu_cudart::sys::metal_profile_stage("i4b_test");
        let alloc_peak = sp1_gpu_cudart::sys::metal_alloc_phase_peak_resident_bytes();
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        let footprint_after = phys_footprint();
        assert_same("fixture scale", &got, &want);
        assert_eq!(next, want_next, "fixture scale: challenger");
        eprintln!(
            "I4b fixture-scale jagged eval: {:.3} ms wall; allocator peak GPU-resident {} B; \
             live-byte peak {peak_mib} MiB, current {cur_mib} MiB; phys_footprint \
             {footprint_before} B before, {footprint_after} B after",
            elapsed.as_secs_f64() * 1e3,
            alloc_peak.unwrap_or_default(),
        );
    })
    .unwrap();
}

/// `phys_footprint` of this process (`proc_pid_rusage`, flavor 0).
fn phys_footprint() -> u64 {
    #[repr(C)]
    struct RusageInfoV0 {
        uuid: [u8; 16],
        user_time: u64,
        system_time: u64,
        pkg_idle_wkups: u64,
        interrupt_wkups: u64,
        pageins: u64,
        wired_size: u64,
        resident_size: u64,
        phys_footprint: u64,
        proc_start_abstime: u64,
        proc_exit_abstime: u64,
    }
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    // SAFETY: plain data, filled in by the call below.
    let mut info: RusageInfoV0 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a `rusage_info_v0` (flavor 0), valid for writes.
    let rc = unsafe {
        proc_pid_rusage(std::process::id() as i32, 0, (&mut info as *mut RusageInfoV0).cast())
    };
    assert_eq!(rc, 0, "proc_pid_rusage");
    info.phys_footprint
}
