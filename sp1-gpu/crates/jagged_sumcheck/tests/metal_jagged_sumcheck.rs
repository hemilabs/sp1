//! I4a (docs/metal-port/PLAN.md section 6, W2): the jagged sumcheck of the shard prover
//! (`jagged_sumcheck`, the `basefold_jagged_sumcheck` phase of `shard_prover/src/prover.rs`) and
//! the playground hadamard sumcheck (`simple_hadamard_sumcheck`) on the Metal backend, against the
//! CPU sumcheck the CPU prover runs (`slop_sumcheck::reduce_sumcheck_to_evaluation` over a
//! `slop_jagged::HadamardProduct`, as `JaggedProver::prove_trusted_evaluations` does).
//!
//! Each case builds a jagged trace on the host (`JaggedTraceMle::from_chip_layout`), the eq tables
//! of random `z_row` / `z_col` on the host (`Mle::blocking_partial_lagrange`), uploads them, and
//! runs the device sumcheck with a clone of a CPU challenger that has absorbed a random prefix.
//! The CPU reference is the same polynomials as dense vectors, zero-padded to the hypercube, and
//! the same challenger state. Required, field element for field element: every round message (the
//! transcript of this stage), the claimed sum, the point and its evaluation, the two component
//! evaluations, the `stacked_evals` snapshot (the dense p folded `log_stacking_height` times),
//! and the challenger state after the stage (the next sampled extension element).
//!
//! The multi-round tail is on by default (`SP1_GPU_HADAMARD_2R`, read once per process);
//! `one_round_tail_matches_cpu` reruns the cases in a child process with `SP1_GPU_HADAMARD_2R=0`.
//!
//! The kernels exist on the Metal backend only: with another backend the tests return at once.
//! Run under `gpu-run --light`.
#![cfg(target_os = "macos")]

use std::process::Command;

use rand::{rngs::StdRng, Rng, SeedableRng};
use slop_algebra::{AbstractExtensionField, AbstractField};
use slop_challenger::{CanObserve, FieldChallenger, IopCtx};
use slop_jagged::{HadamardProduct, LongMle};
use slop_multilinear::{Mle, Point};
use slop_sumcheck::{reduce_sumcheck_to_evaluation, PartialSumcheckProof};
use sp1_gpu_cudart::{DeviceMle, TaskScope};
use sp1_gpu_jagged_sumcheck::{
    generate_jagged_sumcheck_poly, jagged_sumcheck, simple_hadamard_sumcheck, EqZRow,
};
use sp1_gpu_utils::config::{Ext, Felt, TestGC};
use sp1_gpu_utils::{AbstractChipLayoutWithHeights, JaggedTraceMle};

type Challenger = <TestGC as IopCtx>::Challenger;

fn on_metal() -> bool {
    sp1_gpu_cudart::sys::BACKEND == "metal"
}

/// A CPU challenger that has absorbed `n` random base elements.
fn challenger(rng: &mut StdRng, n: usize) -> Challenger {
    let mut c = TestGC::default_challenger();
    for _ in 0..n {
        c.observe(Felt::from_canonical_u32(rng.gen_range(0..0x7f00_0001)));
    }
    c
}

/// Reports the first differing round message, then the rest of the proof.
#[track_caller]
fn assert_same_proof(
    what: &str,
    got: &PartialSumcheckProof<Ext>,
    want: &PartialSumcheckProof<Ext>,
) {
    assert_eq!(got.univariate_polys.len(), want.univariate_polys.len(), "{what}: number of rounds");
    for (r, (g, w)) in got.univariate_polys.iter().zip(&want.univariate_polys).enumerate() {
        assert_eq!(g, w, "{what}: round {r} message");
    }
    assert_eq!(got.claimed_sum, want.claimed_sum, "{what}: claimed sum");
    assert_eq!(got.point_and_eval.0.to_vec(), want.point_and_eval.0.to_vec(), "{what}: point");
    assert_eq!(got.point_and_eval.1, want.point_and_eval.1, "{what}: evaluation");
}

/// Folds `v` (zero-padded on odd lengths) at `alpha`, the last variable.
fn fold(v: &[Ext], alpha: Ext) -> Vec<Ext> {
    (0..v.len().div_ceil(2))
        .map(|o| {
            let zero = v[2 * o];
            let one = if 2 * o + 1 < v.len() { v[2 * o + 1] } else { Ext::zero() };
            alpha * (one - zero) + zero
        })
        .collect()
}

/// One jagged sumcheck case: chips `(name, prep_width, main_width, height)`.
fn jagged_case(t: &TaskScope, rng: &mut StdRng, chips: &[(usize, usize, usize)], lsh: u32) {
    let entries: Vec<(String, usize, usize, usize)> =
        chips.iter().enumerate().map(|(i, &(p, m, h))| (format!("chip{i}"), p, m, h)).collect();
    let stacking = 1usize << lsh;
    let prep: usize = chips.iter().map(|&(p, _, h)| p * h).sum();
    let main: usize = chips.iter().map(|&(_, m, h)| m * h).sum();
    let len = prep.next_multiple_of(stacking).max(stacking)
        + main.next_multiple_of(stacking).max(stacking);
    let dense: Vec<Felt> =
        (0..len).map(|_| Felt::from_canonical_u32(rng.gen_range(0..0x7f00_0001))).collect();
    let layout = AbstractChipLayoutWithHeights::new(entries);
    let host = JaggedTraceMle::from_chip_layout(dense.clone().into(), &layout, lsh);

    // Host copies of the jagged metadata (pairs -> column) for the CPU q.
    let col_index: Vec<u32> = host.col_index.to_vec();
    let start: Vec<u32> = host.start_indices.to_vec();
    let num_cols = host.column_heights.len();
    let max_half = host.column_heights.iter().copied().max().unwrap_or(1) as usize;
    let log_rows = (2 * max_half).next_power_of_two().ilog2().max(1);
    let log_cols = num_cols.next_power_of_two().ilog2();

    let z_row: Point<Ext> = (0..log_rows).map(|_| rng.gen::<Ext>()).collect();
    let z_col: Point<Ext> = (0..log_cols).map(|_| rng.gen::<Ext>()).collect();
    let eq_row = Mle::blocking_partial_lagrange(&z_row);
    let eq_col = Mle::blocking_partial_lagrange(&z_col);
    let eq_row_v: Vec<Ext> = eq_row.guts().as_slice().to_vec();
    let eq_col_v: Vec<Ext> = eq_col.guts().as_slice().to_vec();

    // Dense p and q, zero-padded to the hypercube.
    let nv = len.next_power_of_two().ilog2();
    let full = 1usize << nv;
    let mut p: Vec<Ext> = dense.iter().map(|&x| Ext::from_base(x)).collect();
    let mut q: Vec<Ext> = (0..len)
        .map(|k| {
            let j = k / 2;
            let c = col_index[j] as usize;
            let row = j - start[c] as usize;
            eq_col_v[c] * eq_row_v[2 * row + (k & 1)]
        })
        .collect();
    let claim: Ext = p.iter().zip(&q).map(|(a, b)| *a * *b).sum();
    p.resize(full, Ext::zero());
    q.resize(full, Ext::zero());

    let prefix = rng.gen_range(0..20);
    let mut cpu_ch = challenger(rng, prefix);
    let mut gpu_ch = cpu_ch.clone();

    // CPU: the hadamard product of the base-field p and the jagged q.
    let base_mle: Mle<Felt> = {
        let mut b = dense.clone();
        b.resize(full, Felt::zero());
        Mle::from(b)
    };
    let cpu_poly = HadamardProduct {
        base: LongMle::from_components(vec![base_mle], nv),
        ext: LongMle::from_components(vec![Mle::from(q.clone())], nv),
    };
    let (want, want_evals) =
        reduce_sumcheck_to_evaluation(vec![cpu_poly], &mut cpu_ch, vec![claim], 1, Ext::one());

    // Metal.
    let device = host.into_device(t);
    let eq_z_row = DeviceMle::from_host(&eq_row, t).unwrap();
    let eq_z_col = DeviceMle::from_host(&eq_col, t).unwrap();
    let poly = generate_jagged_sumcheck_poly(&device, eq_z_col, EqZRow::Full(eq_z_row.into()));
    let (got, got_evals, stacked) = jagged_sumcheck(poly, &mut gpu_ch, claim, lsh as usize);

    let what =
        format!("jagged chips {chips:?} lsh {lsh} (dense {len}, nv {nv}, {num_cols} columns)");
    assert_same_proof(&what, &got, &want);
    assert_eq!(got_evals, want_evals[0], "{what}: component evaluations");

    // stacked_evals: p folded lsh times (point is newest-first), when the loop reached round lsh.
    let stacked: Vec<Ext> = stacked.to_host().unwrap();
    if (lsh as usize) < nv as usize {
        let mut f = dense.iter().map(|&x| Ext::from_base(x)).collect::<Vec<_>>();
        let point = want.point_and_eval.0.to_vec();
        for k in 0..lsh as usize {
            f = fold(&f, point[nv as usize - 1 - k]);
        }
        assert_eq!(stacked, f, "{what}: stacked_evals");
    } else {
        assert!(stacked.is_empty(), "{what}: stacked_evals without a round lsh");
    }

    let (a, b): (Ext, Ext) = (cpu_ch.sample_ext_element(), gpu_ch.sample_ext_element());
    assert_eq!(a, b, "{what}: challenger state after the stage");
}

/// Layouts: tiny (nv = 3..6, lsh up to nv), uneven chips, one large main trace.
fn jagged_cases(t: &TaskScope) {
    let mut rng = StdRng::seed_from_u64(0x14a);
    let small = [(0usize, 1usize, 16usize)];
    for lsh in 3..=6 {
        jagged_case(t, &mut rng, &small, lsh);
    }
    let mixed = [(2, 3, 16), (0, 5, 32), (1, 7, 64), (0, 2, 128)];
    for lsh in [3, 4, 5, 6, 8, 10, 11, 12] {
        jagged_case(t, &mut rng, &mixed, lsh);
    }
    let uneven: Vec<(usize, usize, usize)> = (0..24)
        .map(|_| (rng.gen_range(0..3), rng.gen_range(1..40), 16 << rng.gen_range(0..9)))
        .collect();
    for lsh in [5, 9, 13, 16] {
        jagged_case(t, &mut rng, &uneven, lsh);
    }
    // About 2^21 elements, lsh 16 and 19 (near the shard prover's 21 at smaller scale).
    let big = [(1, 8, 1 << 16), (0, 20, 1 << 15), (0, 3, 1 << 12), (2, 1, 48)];
    for lsh in [16, 19] {
        jagged_case(t, &mut rng, &big, lsh);
    }
}

#[test]
fn jagged_sumcheck_matches_cpu() {
    if !on_metal() {
        return;
    }
    sp1_gpu_cudart::run_sync_in_place(|t| jagged_cases(&t)).unwrap();
    eprintln!(
        "I4a: jagged cases pass (SP1_GPU_HADAMARD_2R={:?})",
        std::env::var("SP1_GPU_HADAMARD_2R").ok()
    );
}

#[test]
fn one_round_tail_matches_cpu() {
    if !on_metal() || std::env::var("I4A_CHILD").is_ok() {
        return;
    }
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "jagged_sumcheck_matches_cpu", "--nocapture", "--test-threads=1"])
        .env("I4A_CHILD", "1")
        .env("SP1_GPU_HADAMARD_2R", "0")
        .output()
        .expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "child failed:\n{text}");
    assert!(text.contains("I4a: jagged cases pass (SP1_GPU_HADAMARD_2R=Some(\"0\"))"), "{text}");
}

/// `simple_hadamard_sumcheck` (base-ext and ext-ext first rounds, then padded_hadamard_fix_and_sum)
/// against the CPU on power-of-two heights (the playground kernels do not handle other heights).
#[test]
fn simple_hadamard_sumcheck_matches_cpu() {
    if !on_metal() {
        return;
    }
    sp1_gpu_cudart::run_sync_in_place(|t| {
        let mut rng = StdRng::seed_from_u64(0x14b);
        for nv in [2u32, 3, 4, 7, 10, 14, 18] {
            let n = 1usize << nv;
            let base: Vec<Felt> =
                (0..n).map(|_| Felt::from_canonical_u32(rng.gen_range(0..0x7f00_0001))).collect();
            let ext: Vec<Ext> = (0..n).map(|_| rng.gen::<Ext>()).collect();
            let claim: Ext = base.iter().zip(&ext).map(|(a, b)| *b * *a).sum();
            let ch = challenger(&mut rng, 3);

            // base-ext
            let mut cpu_ch = ch.clone();
            let cpu = HadamardProduct {
                base: LongMle::from_components(vec![Mle::from(base.clone())], nv),
                ext: LongMle::from_components(vec![Mle::from(ext.clone())], nv),
            };
            let (want, want_evals) =
                reduce_sumcheck_to_evaluation(vec![cpu], &mut cpu_ch, vec![claim], 1, Ext::one());
            let mut gpu_ch = ch.clone();
            let db = DeviceMle::from_host(&Mle::from(base.clone()), &t).unwrap();
            let de = DeviceMle::from_host(&Mle::from(ext.clone()), &t).unwrap();
            let (got, got_evals) =
                simple_hadamard_sumcheck(db.into(), de.into(), &mut gpu_ch, claim);
            assert_same_proof(&format!("base-ext nv {nv}"), &got, &want);
            assert_eq!(got_evals, want_evals[0], "base-ext nv {nv}: evaluations");
            assert_eq!(cpu_ch.sample_ext_element::<Ext>(), gpu_ch.sample_ext_element::<Ext>());

            // ext-ext (the base polynomial lifted to the extension)
            let lifted: Vec<Ext> = base.iter().map(|&x| Ext::from_base(x)).collect();
            let mut cpu_ch = ch.clone();
            let cpu = HadamardProduct {
                base: LongMle::from_components(vec![Mle::from(lifted.clone())], nv),
                ext: LongMle::from_components(vec![Mle::from(ext.clone())], nv),
            };
            let (want, want_evals) =
                reduce_sumcheck_to_evaluation(vec![cpu], &mut cpu_ch, vec![claim], 1, Ext::one());
            let mut gpu_ch = ch.clone();
            let db = DeviceMle::from_host(&Mle::from(lifted), &t).unwrap();
            let de = DeviceMle::from_host(&Mle::from(ext.clone()), &t).unwrap();
            let (got, got_evals) =
                simple_hadamard_sumcheck(db.into(), de.into(), &mut gpu_ch, claim);
            assert_same_proof(&format!("ext-ext nv {nv}"), &got, &want);
            assert_eq!(got_evals, want_evals[0], "ext-ext nv {nv}: evaluations");
            assert_eq!(cpu_ch.sample_ext_element::<Ext>(), gpu_ch.sample_ext_element::<Ext>());
        }
    })
    .unwrap();
}

/// This process's `phys_footprint` (`proc_pid_rusage`, `rusage_info_v0`).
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

/// The stage at the T2′ fixtures' trace area: 2^27 dense elements (the pinned element threshold),
/// 128 columns of 2^20 rows, log stacking height 21 (the shard prover's), 22 row variables. No CPU
/// reference (too large for a light run): the proof must pass slop's sumcheck verifier from the
/// same challenger state, the final evaluation must equal p_eval * q_eval, and p_eval must equal
/// the dense trace evaluated at the point on the host. Records the stage's peak of the
/// `sp1-gpu-cudart` live-byte counter (the CUDA prover's `basefold_jagged_sumcheck` phase metric),
/// the wall time and `phys_footprint`. Ignored: run alone under plain `gpu-run`.
#[test]
#[ignore = "fixture scale: run alone under plain gpu-run (a few GiB)"]
fn stage_at_fixture_scale() {
    if !on_metal() {
        return;
    }
    sp1_gpu_cudart::run_sync_in_place(|t| {
        let mut rng = StdRng::seed_from_u64(0x14c);
        let (lsh, rows, cols) = (21u32, 1usize << 20, 128usize);
        let len = rows * cols;
        let dense: Vec<Felt> =
            (0..len).map(|_| Felt::from_canonical_u32(rng.gen_range(0..0x7f00_0001))).collect();
        let layout = AbstractChipLayoutWithHeights::new(vec![("chip".to_string(), 0, cols, rows)]);
        // No preprocessed columns: the preprocessed section is one padding column of 2^lsh zeros.
        let mut buffer = vec![Felt::zero(); 1 << lsh];
        buffer.extend_from_slice(&dense);
        let host = JaggedTraceMle::from_chip_layout(buffer.into(), &layout, lsh);
        let num_cols = host.column_heights.len();
        let z_row: Point<Ext> = (0..22).map(|_| rng.gen::<Ext>()).collect();
        let z_col: Point<Ext> =
            (0..num_cols.next_power_of_two().ilog2()).map(|_| rng.gen::<Ext>()).collect();
        let eq_row = Mle::blocking_partial_lagrange(&z_row);
        let eq_col = Mle::blocking_partial_lagrange(&z_col);
        // The claim: sum over columns c and rows r of base * eq_col[c] * eq_row[r] (the layout has
        // no padding: 128 full columns, prep section one empty padding column).
        let eq_row_v = eq_row.guts().as_slice();
        let eq_col_v = eq_col.guts().as_slice();
        let col_index: Vec<u32> = host.col_index.to_vec();
        let start: Vec<u32> = host.start_indices.to_vec();
        let prep = host.dense().preprocessed_offset;
        assert_eq!(prep, 1 << lsh);
        let claim: Ext = (0..host.dense().dense.len())
            .map(|k| {
                let j = k / 2;
                let c = col_index[j] as usize;
                let row = j - start[c] as usize;
                let x = if k < prep { Felt::zero() } else { dense[k - prep] };
                eq_col_v[c] * eq_row_v[2 * row + (k & 1)] * x
            })
            .sum();

        let device = host.into_device(&t);
        let eq_z_row = DeviceMle::from_host(&eq_row, &t).unwrap();
        let eq_z_col = DeviceMle::from_host(&eq_col, &t).unwrap();
        let mut ch = challenger(&mut rng, 5);
        let mut verifier_ch = ch.clone();
        t.synchronize_blocking().unwrap();
        let fp_before = phys_footprint();
        sp1_gpu_cudart::vram_reset_peak();
        let start_t = std::time::Instant::now();
        let poly = generate_jagged_sumcheck_poly(&device, eq_z_col, EqZRow::Full(eq_z_row.into()));
        let (proof, evals, stacked) = jagged_sumcheck(poly, &mut ch, claim, lsh as usize);
        t.synchronize_blocking().unwrap();
        let elapsed = start_t.elapsed();
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        let fp_after = phys_footprint();
        eprintln!(
            "I4a stage at 2^27 dense elements, lsh {lsh}: {elapsed:?}; cudart live-byte peak \
             {peak_mib} MiB (current {cur_mib} MiB after); phys_footprint {fp_before} B before, \
             {fp_after} B after; stacked_evals {}",
            stacked.len()
        );

        let nv = host_nv(len, prep);
        slop_sumcheck::partially_verify_sumcheck_proof(&proof, &mut verifier_ch, nv, 2)
            .expect("the sumcheck proof verifies");
        assert_eq!(proof.claimed_sum, claim);
        assert_eq!(proof.point_and_eval.1, evals[0] * evals[1], "final evaluation");
        // p at the point: the dense data (prep padding then main), zero-padded.
        let mut full: Vec<Felt> = vec![Felt::zero(); prep];
        full.extend_from_slice(&dense);
        full.resize(1 << nv, Felt::zero());
        let p_eval = Mle::from(full).blocking_eval_at(&proof.point_and_eval.0);
        assert_eq!(p_eval[0], evals[0], "p_eval");
        let (a, b): (Ext, Ext) = (ch.sample_ext_element(), verifier_ch.sample_ext_element());
        assert_eq!(a, b, "challenger state after the stage");
    })
    .unwrap();
}

/// The number of variables of a dense trace of `main` main and `prep` preprocessed elements.
fn host_nv(main: usize, prep: usize) -> usize {
    (main + prep).next_power_of_two().ilog2() as usize
}
