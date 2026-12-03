//! I5 (docs/metal-port/PLAN.md section 6, W2): the stage oracle of the basefold / FRI PCS opening
//! on the Metal backend.
//!
//! The Metal prover's `FriCudaProver::prove_trusted_evaluations_basefold` (batch grind, batching,
//! FRI commit phase with a Merkle commitment per round, final polynomial, PoW grind, query
//! openings of the committed rounds and of every commit-phase round) runs against the CPU prover
//! the CPU shard prover uses (`slop_basefold_prover::BasefoldProver` over
//! `Poseidon2KoalaBear16Prover`) on the same committed traces (fibonacci, the T3 stand-in on
//! macOS), the same evaluation point and claims, and fresh challengers.
//!
//! - In the deterministic-grind test mode (`SP1_METAL_DETERMINISTIC_GRIND=1`, built with
//!   `--features sp1-gpu-challenger/deterministic-grind`; both grinds take the smallest witness)
//!   every field of the two proofs must be equal (univariate messages, FRI commitments, every
//!   opened value and Merkle path, final polynomial, both witnesses), and so must the challenger
//!   state after the stage (the next sample). This is the PLAN row's "byte-equal in
//!   deterministic-grind mode" at stage level.
//! - Outside it (first-wins grinds, as on CUDA) the two proofs are equal up to the first grind,
//!   which is the stage's first transcript step; both must verify.
//!
//! Every proof is also checked by the unchanged CPU verifier. Variants: the codewords kept on the
//! device (the default), dropped and encoded again at the opening (`drop_ldes`), and kept in
//! pinned host memory (`SP1_GPU_HOST_CODEWORDS=1`, off by default on Metal; a child process,
//! because the switch is read once per process).
#![cfg(target_os = "macos")]

use std::process::Command;
use std::sync::Arc;

use slop_alloc::{CpuBackend, ToHost};
use slop_basefold::{BasefoldProof, BasefoldVerifier};
use slop_basefold_prover::BasefoldProver;
use slop_challenger::{FieldChallenger, IopCtx};
use slop_commit::Message;
use slop_futures::queue::WorkerQueue;
use slop_merkle_tree::{MerkleTreeOpeningAndProof, Poseidon2KoalaBear16Prover};
use slop_multilinear::{Evaluations, Mle, MleEval, Point};
use slop_stacked::interleave_multilinears_with_fixed_rate;
use sp1_core_machine::io::SP1Stdin;
use sp1_gpu_basefold::FriCudaProver;
use sp1_gpu_cudart::{run_sync_in_place, PinnedBuffer};
use sp1_gpu_jagged_tracegen::test_utils::tracegen_setup::{
    self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT,
};
use sp1_gpu_jagged_tracegen::{full_tracegen, CORE_MAX_TRACE_SIZE};
use sp1_gpu_merkle_tree::{CudaTcsProver, Poseidon2SP1Field16CudaProver};
use sp1_gpu_tracegen::CudaTraceGenerator;
use sp1_gpu_utils::{Ext, Felt, TestGC};
use sp1_hypercube::prover::{ProverSemaphore, TraceGenerator};
use sp1_primitives::fri_params::core_fri_config;
use sp1_primitives::SP1GlobalContext;

type GC = SP1GlobalContext;

/// The first field in which two proofs differ, or `None` when they are equal.
fn first_difference(a: &BasefoldProof<GC>, b: &BasefoldProof<GC>) -> Option<String> {
    if a.batch_grinding_witness != b.batch_grinding_witness {
        return Some(format!(
            "batch_grinding_witness: {} vs {}",
            a.batch_grinding_witness, b.batch_grinding_witness
        ));
    }
    if a.univariate_messages.len() != b.univariate_messages.len() {
        return Some("univariate_messages: length".into());
    }
    if let Some(i) = (0..a.univariate_messages.len())
        .find(|&i| a.univariate_messages[i] != b.univariate_messages[i])
    {
        return Some(format!("univariate_messages[{i}]"));
    }
    if a.fri_commitments.len() != b.fri_commitments.len() {
        return Some("fri_commitments: length".into());
    }
    if let Some(i) =
        (0..a.fri_commitments.len()).find(|&i| a.fri_commitments[i] != b.fri_commitments[i])
    {
        return Some(format!("fri_commitments[{i}]"));
    }
    if a.final_poly != b.final_poly {
        return Some("final_poly".into());
    }
    if a.pow_witness != b.pow_witness {
        return Some(format!("pow_witness: {} vs {}", a.pow_witness, b.pow_witness));
    }
    for (what, x, y) in [
        (
            "component_polynomials_query_openings_and_proofs",
            &a.component_polynomials_query_openings_and_proofs,
            &b.component_polynomials_query_openings_and_proofs,
        ),
        (
            "query_phase_openings_and_proofs",
            &a.query_phase_openings_and_proofs,
            &b.query_phase_openings_and_proofs,
        ),
    ] {
        if x.len() != y.len() {
            return Some(format!("{what}: length {} vs {}", x.len(), y.len()));
        }
        for (i, (p, q)) in x.iter().zip(y.iter()).enumerate() {
            if let Some(d) = opening_difference(p, q) {
                return Some(format!("{what}[{i}].{d}"));
            }
        }
    }
    None
}

fn opening_difference(
    a: &MerkleTreeOpeningAndProof<GC>,
    b: &MerkleTreeOpeningAndProof<GC>,
) -> Option<String> {
    if a.values.sizes() != b.values.sizes() {
        return Some(format!("values: sizes {:?} vs {:?}", a.values.sizes(), b.values.sizes()));
    }
    if let Some(i) =
        (0..a.values.as_slice().len()).find(|&i| a.values.as_slice()[i] != b.values.as_slice()[i])
    {
        return Some(format!("values (flat index {i} of shape {:?})", a.values.sizes()));
    }
    let (p, q) = (&a.proof, &b.proof);
    if p.merkle_root != q.merkle_root {
        return Some("proof.merkle_root".into());
    }
    if (p.log_tensor_height, p.width) != (q.log_tensor_height, q.width) {
        return Some(format!(
            "proof shape: log height {} width {} vs {} {}",
            p.log_tensor_height, p.width, q.log_tensor_height, q.width
        ));
    }
    if p.paths.sizes() != q.paths.sizes() {
        return Some(format!("proof.paths: sizes {:?} vs {:?}", p.paths.sizes(), q.paths.sizes()));
    }
    if let Some(i) =
        (0..p.paths.as_slice().len()).find(|&i| p.paths.as_slice()[i] != q.paths.as_slice()[i])
    {
        return Some(format!("proof.paths (flat index {i} of shape {:?})", p.paths.sizes()));
    }
    None
}

/// How the Metal prover keeps the committed codewords until the opening.
#[derive(Clone, Copy, Debug)]
enum Codewords {
    /// Kept on the device (the default).
    Device,
    /// Dropped (`drop_ldes`): pinned host memory with `SP1_GPU_HOST_CODEWORDS=1`, else encoded
    /// again at the opening.
    Dropped,
}

/// Runs the CPU and the Metal PCS opening on fibonacci's traces `repeats` times per variant and
/// checks them as the module doc says. Returns the number of proofs compared.
fn run_stage(variants: &[Codewords], repeats: usize) -> usize {
    let det = slop_challenger::deterministic_grind_enabled();
    let requested = std::env::var(slop_challenger::DETERMINISTIC_GRIND_ENV).is_ok_and(|v| v == "1");
    assert_eq!(
        det,
        requested,
        "{}=1 needs a build with --features sp1-gpu-challenger/deterministic-grind",
        slop_challenger::DETERMINISTIC_GRIND_ENV
    );
    let n: usize = std::env::var("I5_FIB_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
    let mut stdin = SP1Stdin::new();
    stdin.write(&n);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (machine, record, program) =
        rt.block_on(tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, stdin));
    let mut compared = 0;

    run_sync_in_place(|scope| {
        let verifier = BasefoldVerifier::<GC>::new(core_fri_config(), 2);
        let cpu_prover = BasefoldProver::<GC, Poseidon2KoalaBear16Prover>::new(&verifier);
        let metal_prover = FriCudaProver::<TestGC, _, Felt>::new(
            Poseidon2SP1Field16CudaProver::new(&scope),
            verifier.fri_config,
            LOG_STACKING_HEIGHT,
        );

        // CPU side: host traces, interleaved as the CPU stacked PCS does.
        let semaphore = ProverSemaphore::new(1);
        let trace_generator = CudaTraceGenerator::new_in(machine.clone(), scope.clone());
        let host_traces = rt.block_on(trace_generator.generate_traces(
            program.clone(),
            record.clone(),
            CORE_MAX_LOG_ROW_COUNT as usize,
            semaphore,
        ));
        let to_host = |traces: Vec<Mle<Felt, _>>| -> Message<Mle<Felt, CpuBackend>> {
            traces
                .into_iter()
                .map(|mle| sp1_gpu_cudart::DeviceMle::from(mle.into_guts()).to_host().unwrap())
                .collect()
        };
        let preprocessed = to_host(
            host_traces
                .preprocessed_traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect(),
        );
        let main = to_host(
            host_traces
                .main_trace_data
                .traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect(),
        );
        let interleave = |m: Message<Mle<Felt, CpuBackend>>| -> Message<Mle<Felt, CpuBackend>> {
            interleave_multilinears_with_fixed_rate(32, m, LOG_STACKING_HEIGHT)
                .into_iter()
                .map(|x| x.as_ref().clone())
                .collect()
        };
        let preprocessed = interleave(preprocessed);
        let main = interleave(main);

        // Metal side: the jagged traces of the production tracegen.
        let capacity = CORE_MAX_TRACE_SIZE as usize;
        let queue = Arc::new(WorkerQueue::new(vec![PinnedBuffer::<Felt>::with_capacity(capacity)]));
        let buffer = rt.block_on(queue.pop()).unwrap();
        let (_, jagged_traces, _, _) = rt.block_on(full_tracegen(
            &machine,
            program,
            Arc::new(record),
            &buffer,
            capacity,
            LOG_STACKING_HEIGHT,
            CORE_MAX_LOG_ROW_COUNT,
            &scope,
            ProverSemaphore::new(1),
            false,
        ));

        let (cpu_prep_commit, cpu_prep_data) =
            cpu_prover.commit_mles(preprocessed.clone()).unwrap();
        let (cpu_main_commit, cpu_main_data) = cpu_prover.commit_mles(main.clone()).unwrap();

        // A fixed evaluation point, and the claims at it.
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(0x15);
        let point = Point::<Ext>::rand(&mut rng, LOG_STACKING_HEIGHT);
        let claims = |m: &Message<Mle<Felt, CpuBackend>>| -> Evaluations<Ext> {
            Evaluations {
                round_evaluations: m.clone().into_iter().map(|mle| mle.eval_at(&point)).collect(),
            }
        };
        let (claims_prep, claims_main) = (claims(&preprocessed), claims(&main));
        let flat_claims_of = |e: &Evaluations<Ext>| -> MleEval<Ext, CpuBackend> {
            MleEval::new(
                e.round_evaluations
                    .iter()
                    .flat_map(|x| x.to_host().unwrap().evaluations().storage.to_vec())
                    .collect(),
            )
        };
        let verifier_claims = vec![flat_claims_of(&claims_prep), flat_claims_of(&claims_main)];
        let metal_claims: Vec<Ext> = claims_prep
            .round_evaluations
            .iter()
            .chain(claims_main.round_evaluations.iter())
            .flat_map(|e| e.iter().copied())
            .collect();

        let mut cpu_challenger = GC::default_challenger();
        let cpu_proof = cpu_prover
            .prove_trusted_mle_evaluations(
                point.clone(),
                vec![preprocessed, main].into_iter().collect(),
                vec![claims_prep, claims_main].into_iter().collect(),
                vec![cpu_prep_data, cpu_main_data].into_iter().collect(),
                &mut cpu_challenger,
            )
            .unwrap();
        let cpu_next: Ext = cpu_challenger.sample_ext_element();
        verifier
            .verify_mle_evaluations(
                &[cpu_prep_commit, cpu_main_commit],
                point.clone(),
                &verifier_claims,
                &cpu_proof,
                &mut GC::default_challenger(),
            )
            .expect("the CPU proof verifies");

        for &variant in variants {
            let drop = matches!(variant, Codewords::Dropped);
            let (prep_commit, prep_data) =
                metal_prover.encode_and_commit(true, drop, &jagged_traces).unwrap();
            let (main_commit, main_data) =
                metal_prover.encode_and_commit(false, drop, &jagged_traces).unwrap();
            assert_eq!(prep_commit, cpu_prep_commit, "{variant:?}: preprocessed commitment");
            assert_eq!(main_commit, cpu_main_commit, "{variant:?}: main commitment");
            for rep in 0..repeats {
                let mut challenger = GC::default_challenger();
                // G-MEM (E-W1b-8): the stage's peak GPU-resident bytes (allocator phase) and
                // cudart's live peak, and the process's phys_footprint, on each variant's first run.
                sp1_gpu_cudart::sys::metal_alloc_begin_phase("i5_pcs");
                sp1_gpu_cudart::vram_reset_peak();
                let footprint_before = phys_footprint();
                let start = std::time::Instant::now();
                let proof = metal_prover
                    .prove_trusted_evaluations_basefold(
                        point.clone(),
                        metal_claims.clone(),
                        &jagged_traces,
                        [&prep_data, &main_data].into_iter().collect(),
                        &mut challenger,
                    )
                    .unwrap();
                scope.synchronize_blocking().unwrap();
                let secs = start.elapsed().as_secs_f64();
                if rep == 0 {
                    let alloc_peak = sp1_gpu_cudart::sys::metal_alloc_phase_peak_resident_bytes();
                    let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
                    let (now, max) = phys_footprint();
                    eprintln!(
                        "I5 G-MEM {variant:?}: stage peak GPU-resident {} B (allocator phase); \
                         cudart live {cur_mib} MiB, stage peak {peak_mib} MiB; phys_footprint \
                         before {} B, after {now} B (lifetime max {max} B)",
                        alloc_peak.map_or("n/a".to_string(), |b| b.to_string()),
                        footprint_before.0,
                    );
                }
                let next: Ext = challenger.sample_ext_element();
                verifier
                    .verify_mle_evaluations(
                        &[prep_commit, main_commit],
                        point.clone(),
                        &verifier_claims,
                        &proof,
                        &mut GC::default_challenger(),
                    )
                    .unwrap_or_else(|e| panic!("{variant:?} rep {rep}: the Metal proof: {e:?}"));
                let diff = first_difference(&cpu_proof, &proof);
                if det {
                    assert!(
                        diff.is_none(),
                        "{variant:?} rep {rep}: the Metal proof differs from the CPU's at {}",
                        diff.unwrap()
                    );
                    assert_eq!(next, cpu_next, "{variant:?} rep {rep}: challenger after the stage");
                }
                eprintln!(
                    "I5 pcs {variant:?} rep {rep}: verifies; {}; opening {:.1} ms; batch witness \
                     {}, pow witness {}",
                    match (&diff, det) {
                        (None, _) => "equal to the CPU proof".to_string(),
                        (Some(d), false) => format!("first-wins mode, first difference {d}"),
                        (Some(_), true) => unreachable!(),
                    },
                    secs * 1e3,
                    proof.batch_grinding_witness,
                    proof.pow_witness,
                );
                compared += 1;
            }
        }
    })
    .unwrap();
    compared
}

/// Codewords on the device and dropped (encoded again), 3 repeats each.
#[test]
fn pcs_stage_matches_cpu() {
    let n = run_stage(&[Codewords::Device, Codewords::Dropped], 3);
    assert_eq!(n, 6);
}

/// G-DET: 20 repeats of the default variant (`I5_REPEATS` overrides the count).
#[test]
#[ignore = "I5 G-DET: 20 repeats; run under gpu-run"]
fn pcs_stage_repeats() {
    let repeats = std::env::var("I5_REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    assert_eq!(run_stage(&[Codewords::Device], repeats), repeats);
}

/// The pinned host codeword path, in a child process with `SP1_GPU_HOST_CODEWORDS=1`.
#[test]
fn pcs_stage_matches_cpu_with_host_codewords() {
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args(["--exact", "host_codewords_child", "--ignored", "--nocapture", "--test-threads=1"])
        .env("SP1_GPU_HOST_CODEWORDS", "1")
        .output()
        .unwrap();
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    eprintln!("{text}");
    assert!(out.status.success(), "child failed");
    assert!(text.contains("I5 HOST CHILD DONE 2"), "child did not finish");
}

#[test]
#[ignore = "child of pcs_stage_matches_cpu_with_host_codewords"]
fn host_codewords_child() {
    assert!(sp1_gpu_basefold::host_codewords_enabled(), "SP1_GPU_HOST_CODEWORDS=1");
    let n = run_stage(&[Codewords::Dropped], 2);
    eprintln!("I5 HOST CHILD DONE {n}");
}

/// This process's `phys_footprint` and its lifetime maximum, from `proc_pid_rusage` with
/// `RUSAGE_INFO_V4` (`<sys/resource.h>`: `ri_phys_footprint` is the 8th and
/// `ri_lifetime_max_phys_footprint` the 29th 64-bit field after the 16-byte uuid), as I1's tests.
fn phys_footprint() -> (u64, u64) {
    #[repr(C)]
    struct RusageInfoV4 {
        uuid: [u8; 16],
        fields: [u64; 40],
    }
    const RUSAGE_INFO_V4: i32 = 4;
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    let mut info = RusageInfoV4 { uuid: [0; 16], fields: [0; 40] };
    // SAFETY: `info` is larger than a `rusage_info_v4` and valid for writes.
    let rc = unsafe {
        proc_pid_rusage(
            std::process::id() as i32,
            RUSAGE_INFO_V4,
            (&mut info as *mut RusageInfoV4).cast(),
        )
    };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (info.fields[7], info.fields[28])
}
