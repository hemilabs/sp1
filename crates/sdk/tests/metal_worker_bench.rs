//! V8 (sp1-gpu docs/metal-port/PLAN.md, Wave 3): the zk-miner worker's `zkop-mix` scoring
//! benchmark, run against the Metal `sp1-gpu-server` exactly as the worker runs it.
//!
//! The worker (zk-miner `crates/zkminer-prove-sp1/src/main.rs`, `score_zkop_mix` and
//! `benchmark_program`, at `metal-3.1-v2` `4d61d56`) drives `sp1_sdk::blocking::CudaProver`
//! (`ProverClient::builder().cuda().build()`), and for every proof:
//! 1. executes the guest on the client (untimed) for the cycle count;
//! 2. runs `setup` (untimed) and keeps the key for the rest of the run (`keys.push`);
//! 3. times `prove(pk, stdin).compressed().run()`: this is `stark_secs`;
//! 4. verifies the proof with `prover.verify`.
//!
//! `measure_zkop_mix` (zk-miner `crates/zkminer-prover-protocol/src/types.rs`) proves the input
//! 200 once and discards it, then proves the input 3202 (50,007,139 cycles) at most three times,
//! starting no further proof once 60 s of proving have been spent, and reports the median;
//! zkOP/s = 50,007,139 / median. The constants and the loop below are copied from there.
//!
//! The test also prints what PLAN section 8 asks V8 to report beside the score: the client's
//! server start (`build`, which starts and connects to the server) and its first setup, the
//! execution and setup time of each proof, and the idle time before each proof (H1f hand-off: a
//! GPU idle for 2.5 s or more pays a wake-up). The server's own `metal-mem` and `metal-waits`
//! lines (stderr) give GPU-resident bytes, `phys_footprint` and host waits per proof.
//!
//! `#[ignore]`: it needs a built Metal server and the GPU. Run it under exclusive `gpu-run --huge`:
//!
//! ```text
//! SP1_V8_SERVER=<target>/release/sp1-gpu-server  # the Metal build
//! SP1_V8_HOME=<scratch dir>                       # HOME for the client and the server
//! SP1_V8_REPEAT=1                                 # whole measurements in this process (default 1)
//! SP1_V8_TRIM_ROUNDS=<n> SP1_V8_TRIM_WAIT_SECS=<s> # IT1: n rounds of [idle s, proof, warm proof]
//! cargo test --release -p sp1-sdk --features blocking,cuda --test metal_worker_bench \
//!     -- --ignored --nocapture
//! ```
//!
//! W5 B6 adds `metal_worker_zkop_mix_compressed_and_groth16`: the worker's wrap measurement
//! (`benchmark_program` with `measure_wrap`: the compressed proof, then a Groth16 proof of the same
//! program and input, wrap = Groth16 − compressed) on `zkop-mix`, with the checks the worker's job
//! path makes on a Groth16 proof (`prove_job`: the public values are the executed ones, `verify`)
//! plus the on-chain seal check. Its knobs are listed on the test.
#![cfg(all(target_os = "macos", target_arch = "aarch64", feature = "blocking", feature = "cuda"))]

use sp1_sdk::blocking::{Elf, ProveRequest, Prover, ProverClient, SP1Stdin};
use sp1_verifier::{Groth16Verifier, GROTH16_VK_BYTES};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

/// `zkop-mix` input for one scored proof (`ZKOP_MIX_ITERATIONS`).
const ZKOP_MIX_ITERATIONS: u32 = 3202;
/// Its SP1 cycles, the numerator of zkOP/s (`ZKOP_MIX_SP1_CYCLES`).
const ZKOP_MIX_SP1_CYCLES: u64 = 50_007_139;
/// The discarded warm-up proof's input (`ZKOP_MIX_WARMUP_ITERATIONS`).
const ZKOP_MIX_WARMUP_ITERATIONS: u32 = 200;
/// At most this many scored proofs (`ZKOP_MIX_MAX_RUNS`).
const ZKOP_MIX_MAX_RUNS: usize = 3;
/// No further scored proof starts once this much proving time has been spent
/// (`ZKOP_MIX_BUDGET_SECS`).
const ZKOP_MIX_BUDGET_SECS: f64 = 60.0;

/// The name `sp1-cuda` looks for on an Apple-silicon Mac when `SP1_GPU_SERVER_NAME` is unset.
const METAL_SERVER_NAME: &str = "sp1-gpu-server-metal";

/// One proof's figures: the worker's `BenchmarkEntry` fields that matter here (the untimed parts
/// and the idle time before the timed call are printed per proof).
#[derive(Clone, Debug)]
struct Run {
    cycles: u64,
    /// `stark_secs`: the timed `compressed().run()`.
    duration_secs: f64,
}

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} must be set")))
}

/// Installs the server under test as `<SP1_V8_HOME>/.sp1/bin/sp1-gpu-server-metal` and points
/// `HOME` there (the server inherits this environment). Returns the developer's `HOME`.
fn install_server() -> PathBuf {
    let real_home = env_path("HOME");
    let server = env_path("SP1_V8_SERVER");
    assert!(server.is_file(), "SP1_V8_SERVER {} is not a file", server.display());
    let home = env_path("SP1_V8_HOME");
    let bin = home.join(".sp1").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let installed = bin.join(METAL_SERVER_NAME);
    let _ = std::fs::remove_file(&installed);
    if std::fs::hard_link(&server, &installed).is_err() {
        std::fs::copy(&server, &installed).unwrap();
    }
    std::env::set_var("HOME", &home);
    std::env::remove_var("SP1_GPU_SERVER_NAME");
    real_home
}

/// `measure_zkop_mix`, copied: one discarded warm-up, then up to three scored proofs inside the
/// time budget, reporting the median (`None` if a proof failed). Returns the median and the
/// scored runs in the order they ran.
fn measure_zkop_mix(mut prove: impl FnMut(u32) -> Option<Run>) -> Option<(f64, Vec<Run>)> {
    prove(ZKOP_MIX_WARMUP_ITERATIONS)?;
    let mut runs: Vec<Run> = Vec::new();
    let mut spent = 0.0;
    while runs.len() < ZKOP_MIX_MAX_RUNS && (runs.is_empty() || spent < ZKOP_MIX_BUDGET_SECS) {
        let run = prove(ZKOP_MIX_ITERATIONS)?;
        spent += run.duration_secs;
        runs.push(run);
    }
    let in_order = runs.clone();
    runs.sort_by(|a, b| a.duration_secs.total_cmp(&b.duration_secs));
    let mid = runs.len() / 2;
    let median = if runs.len() % 2 == 1 {
        runs[mid].duration_secs
    } else {
        (runs[mid - 1].duration_secs + runs[mid].duration_secs) / 2.0
    };
    Some((median, in_order))
}

/// The median of a run list, as `measure_zkop_mix` takes it.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    if v.len() % 2 == 1 {
        v[mid]
    } else {
        (v[mid - 1] + v[mid]) / 2.0
    }
}

#[test]
fn the_median_is_the_workers() {
    assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(vec![4.0, 1.0]), 2.5);
    assert_eq!(median(vec![7.0]), 7.0);
    // The loop's stopping rule: a 70 s first proof is the only one; 25 s proofs give three.
    let mut times = vec![70.0, 1.0, 1.0].into_iter();
    let mut inputs = Vec::new();
    let (m, runs) = measure_zkop_mix(|input| {
        inputs.push(input);
        let d = if input == ZKOP_MIX_WARMUP_ITERATIONS { 0.5 } else { times.next().unwrap() };
        Some(Run { cycles: 0, duration_secs: d })
    })
    .unwrap();
    assert_eq!((m, runs.len()), (70.0, 1));
    assert_eq!(inputs, [ZKOP_MIX_WARMUP_ITERATIONS, ZKOP_MIX_ITERATIONS]);
    let mut times = vec![25.0, 24.0, 26.0, 1.0].into_iter();
    let (m, runs) = measure_zkop_mix(|input| {
        let d = if input == ZKOP_MIX_WARMUP_ITERATIONS { 0.5 } else { times.next().unwrap() };
        Some(Run { cycles: 0, duration_secs: d })
    })
    .unwrap();
    assert_eq!((m, runs.len()), (25.0, 3));
}

/// The worker's scoring benchmark through the Metal server, `SP1_V8_REPEAT` times (default 1) in
/// one process (one server), as a worker that is asked to benchmark again would.
#[test]
#[ignore = "needs the Metal sp1-gpu-server (SP1_V8_SERVER) and the GPU"]
fn metal_worker_zkop_mix_benchmark() {
    // Z0: the Groth16 circuit artifacts stay under the developer's HOME (never downloaded here).
    if std::env::var_os("SP1_Z0_GROTH16").is_some()
        && std::env::var_os("SP1_GROTH16_CIRCUIT_PATH").is_none()
    {
        std::env::set_var(
            "SP1_GROTH16_CIRCUIT_PATH",
            env_path("HOME").join(".sp1/circuits/groth16"),
        );
    }
    let real_home = install_server();
    let dir = std::env::var_os("SP1_V8_ELF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| real_home.join("zkminer/fixtures/sp1/elf"));
    let bytes = std::fs::read(dir.join("zkop-mix-sp1-guest")).expect("zkop-mix-sp1-guest");
    let elf: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    let repeat: usize = std::env::var("SP1_V8_REPEAT").map_or(1, |v| v.parse().unwrap());

    // `build_prover`: starts the server and connects (the worker builds it lazily on its first
    // Benchmark command).
    let t = Instant::now();
    let prover = ProverClient::builder().cuda().build();
    let build_secs = t.elapsed().as_secs_f64();
    eprintln!("V8: server start (ProverClient::builder().cuda().build()) {build_secs:.3} s");

    // `keys` in `score_zkop_mix`: every setup's key stays held for the whole measurement.
    let mut keys = Vec::new();
    let mut last_end = Instant::now();
    let mut proof_index = 0usize;
    let mut medians = Vec::new();
    for measurement in 0..repeat {
        let scored = measure_zkop_mix(|iterations| {
            let mut stdin = SP1Stdin::new();
            stdin.write_slice(&iterations.to_le_bytes());
            let t = Instant::now();
            let (_, report) =
                prover.execute(Elf::from(elf), stdin.clone()).run().expect("execute failed");
            let execute_secs = t.elapsed().as_secs_f64();
            // `benchmark_cycles`: zkop-mix counts instructions.
            let cycles = report.total_instruction_count();
            let t = Instant::now();
            keys.push(prover.setup(Elf::from(elf)).expect("setup"));
            let pk = keys.last().expect("just pushed");
            let setup_secs = t.elapsed().as_secs_f64();
            let idle_before_secs = last_end.elapsed().as_secs_f64();
            let t = Instant::now();
            let proof = prover.prove(pk, stdin).compressed().run().expect("prove failed");
            let duration_secs = t.elapsed().as_secs_f64();
            last_end = Instant::now();
            let t = Instant::now();
            prover.verify(&proof, pk.verifying_key(), None).expect("proof verification FAILED");
            let verify_secs = t.elapsed().as_secs_f64();
            let run = Run { cycles, duration_secs };
            eprintln!(
                "V8: measurement {measurement} proof {proof_index}: zkop-mix({iterations}) \
                 {cycles} cycles; stark_secs {duration_secs:.3} s ({:.0} c/s); execute \
                 {execute_secs:.3} s, setup {setup_secs:.3} s (untimed); idle before \
                 {idle_before_secs:.3} s; verified in {verify_secs:.3} s",
                cycles as f64 / duration_secs
            );
            proof_index += 1;
            Some(run)
        });
        let (med, runs) = scored.expect("a proof failed");
        assert!(
            runs.iter().all(|r| r.cycles == ZKOP_MIX_SP1_CYCLES),
            "zkop-mix: {:?} cycles where {ZKOP_MIX_SP1_CYCLES} were expected",
            runs.iter().map(|r| r.cycles).collect::<Vec<_>>()
        );
        let times: Vec<String> = runs.iter().map(|r| format!("{:.3}", r.duration_secs)).collect();
        eprintln!(
            "V8: measurement {measurement}: scored runs [{}] s; median stark_secs {med:.3} s; \
             zkOP/s {:.0} ({:.3} M)",
            times.join(", "),
            ZKOP_MIX_SP1_CYCLES as f64 / med,
            ZKOP_MIX_SP1_CYCLES as f64 / med / 1e6
        );
        medians.push(med);
    }
    if repeat > 1 {
        eprintln!(
            "V8: medians over {repeat} measurements [{}] s",
            medians.iter().map(|m| format!("{m:.3}")).collect::<Vec<_>>().join(", ")
        );
    }
    // IT1 (Wave 7, PLAN E-W6b-16): `SP1_V8_TRIM_ROUNDS=<n>` with `SP1_V8_TRIM_WAIT_SECS=<s>`
    // measures the first proof after an idle period against a warm one, in this server: each
    // round waits `s` seconds with the keys held (a server started with
    // `SP1_METAL_IDLE_TRIM_SECS` below `s` trims meanwhile and prints a `metal-idle-trim` line;
    // one started with `SP1_METAL_IDLE_TRIM_SECS=0` only idles, the control), then proves
    // zkop-mix(3202) twice with the last key, as the worker proves a job with a cached key: the
    // first proof after the wait, then a warm one at once.
    let trim_rounds: usize = std::env::var("SP1_V8_TRIM_ROUNDS").map_or(0, |v| v.parse().unwrap());
    if trim_rounds > 0 {
        let wait: f64 = std::env::var("SP1_V8_TRIM_WAIT_SECS")
            .expect("SP1_V8_TRIM_ROUNDS needs SP1_V8_TRIM_WAIT_SECS")
            .parse()
            .expect("SP1_V8_TRIM_WAIT_SECS");
        let pk = keys.last().expect("a key from the measurement");
        let mut stdin = SP1Stdin::new();
        stdin.write_slice(&ZKOP_MIX_ITERATIONS.to_le_bytes());
        let prove = || {
            let t = Instant::now();
            let proof = prover.prove(pk, stdin.clone()).compressed().run().expect("prove failed");
            let secs = t.elapsed().as_secs_f64();
            prover.verify(&proof, pk.verifying_key(), None).expect("proof verification FAILED");
            secs
        };
        let (mut after_idle, mut warm) = (Vec::new(), Vec::new());
        for round in 0..trim_rounds {
            std::thread::sleep(Duration::from_secs_f64(wait));
            let first = prove();
            let next = prove();
            eprintln!(
                "V8: idle round {round}: after {wait:.1} s idle, stark_secs {first:.3} s; warm \
                 {next:.3} s (+{:.3} s); both verified",
                first - next
            );
            after_idle.push(first);
            warm.push(next);
        }
        let list = |v: &[f64]| v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(", ");
        eprintln!(
            "V8: idle rounds: after-idle [{}] median {:.3} s; warm [{}] median {:.3} s",
            list(&after_idle),
            median(after_idle.clone()),
            list(&warm),
            median(warm.clone())
        );
    }
    // Z0 (Wave 4): `SP1_Z0_GROTH16=<input>` ends the run with one Groth16 proof of zkop-mix(input)
    // in the same server, after the scored proofs, as the worker's suite ends with a Groth16 after
    // its benchmark: the 2^28 tier's memory has to hold for both.
    if let Some(input) = std::env::var("SP1_Z0_GROTH16").ok().map(|v| v.parse::<u32>().unwrap()) {
        let mut stdin = SP1Stdin::new();
        stdin.write_slice(&input.to_le_bytes());
        keys.push(prover.setup(Elf::from(elf)).expect("setup"));
        let pk = keys.last().expect("just pushed");
        let t = Instant::now();
        let proof = prover.prove(pk, stdin).groth16().run().expect("Groth16 prove failed");
        let groth16_secs = t.elapsed().as_secs_f64();
        assert!(
            matches!(&proof.proof, sp1_sdk::SP1Proof::Groth16(g) if !g.encoded_proof.is_empty()),
            "expected a real (non-mock) Groth16 proof"
        );
        prover.verify(&proof, pk.verifying_key(), None).expect("Groth16 verification FAILED");
        eprintln!("Z0: Groth16 zkop-mix({input}) {groth16_secs:.3} s (client), verified");
    }
    // `drop_on_runtime`: the key and client drops spawn on tokio (the server's Destroy, and the
    // end of the server), which panics outside a runtime. Without `SP1_V8_IDLE_SECS` the spawned
    // Destroy tasks never run (nothing awaits) and the server ends with its keys. W6b gate:
    // `SP1_V8_IDLE_SECS=<s>` awaits that long after dropping the keys, so their Destroy requests
    // reach the server, and the server's idle footprint after Destroy can be sampled.
    let idle_secs: Option<f64> =
        std::env::var("SP1_V8_IDLE_SECS").ok().map(|v| v.parse().expect("SP1_V8_IDLE_SECS"));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("a tokio runtime");
    rt.block_on(async move {
        drop(keys);
        if let Some(secs) = idle_secs {
            tokio::time::sleep(Duration::from_secs_f64(secs)).await;
            eprintln!("V8: idle {secs:.1} s after dropping the keys (Destroy sent)");
        }
        drop(prover);
    });
    std::thread::sleep(Duration::from_millis(500));
}

/// The server's log (`SP1_B6_SERVER_LOG`, the file this test's stderr goes to; the server and its
/// Groth16 helper inherit it): how many times a helper armed the Metal GPU prover, gnark-ffi
/// checked a GPU proof, and fell back to its CPU prover (the markers of sp1-cuda's `metal_wrap`).
fn metal_groth16_markers(log: &std::path::Path) -> [usize; 3] {
    let text = std::fs::read(log).unwrap_or_else(|e| panic!("{}: {e}", log.display()));
    let text = String::from_utf8_lossy(&text);
    [
        "Groth16 helper: the GPU prover is armed",
        "Verifying the GPU proof took",
        "proving on the CPU",
    ]
    .map(|marker| text.matches(marker).count())
}

/// The wrap time the worker reports for one program (`benchmark_program`): Groth16 − compressed,
/// or none when the Groth16 run was faster than its own STARK (noise, not a measurement).
fn wrap_by_difference(stark_secs: f64, groth16_secs: f64) -> Option<f64> {
    (groth16_secs >= stark_secs).then_some(groth16_secs - stark_secs)
}

#[test]
fn the_wrap_is_the_workers_difference() {
    assert_eq!(wrap_by_difference(18.5, 33.0), Some(14.5));
    assert_eq!(wrap_by_difference(2.0, 2.0), Some(0.0));
    assert_eq!(wrap_by_difference(18.5, 18.4), None);
}

/// W5 B6: zkop-mix compressed and Groth16 through the Metal server as the zk-miner worker drives
/// it (zk-miner `crates/zkminer-prove-sp1/src/main.rs` at `sp1-metal-int` `ecf86537`):
/// - `benchmark_program` with `measure_wrap`: execute (untimed), `setup` (untimed, key kept),
///   the timed `compressed()` proof and `verify`, then the timed `groth16()` proof of the same
///   program and input and `verify`; the wrap is the difference;
/// - the job path's checks on the Groth16 proof (`prove_job`): its public values are the ones the
///   execution committed, it verifies, and it is a real (non-mock) Groth16 proof; plus the seal a
///   contract verifies (`bytes()`, 356 bytes) accepted by `Groth16Verifier` and rejected with a
///   flipped byte.
///
/// Knobs: `SP1_B6_INPUT` (zkop-mix input, default 3202: the scored 50,007,139-cycle proof),
/// `SP1_B6_REPEAT` (rounds in this server, default 1), `SP1_B6_WARMUP` (default 1: one discarded
/// zkop-mix(200) compressed proof first, as `measure_zkop_mix`; 0 makes the first round the
/// server's first proof), `SP1_B6_SERVER_LOG` with `SP1_B6_GROTH16=gpu|cpu` (asserts per round
/// which gnark prover made the proof, from the server's log; needs `RUST_LOG=info`), and
/// `SP1_V8_SERVER`, `SP1_V8_HOME`, `SP1_V8_ELF_DIR`, `SP1_GROTH16_CIRCUIT_PATH` as above (the
/// installed circuit under the developer's HOME by default; never downloaded).
#[test]
#[ignore = "needs the Metal sp1-gpu-server (SP1_V8_SERVER), the GPU and the Groth16 circuit"]
fn metal_worker_zkop_mix_compressed_and_groth16() {
    if std::env::var_os("SP1_GROTH16_CIRCUIT_PATH").is_none() {
        std::env::set_var(
            "SP1_GROTH16_CIRCUIT_PATH",
            env_path("HOME").join(".sp1/circuits/groth16"),
        );
    }
    let real_home = install_server();
    let dir = std::env::var_os("SP1_V8_ELF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| real_home.join("zkminer/fixtures/sp1/elf"));
    let bytes = std::fs::read(dir.join("zkop-mix-sp1-guest")).expect("zkop-mix-sp1-guest");
    let elf: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    let input: u32 =
        std::env::var("SP1_B6_INPUT").map_or(ZKOP_MIX_ITERATIONS, |v| v.parse().unwrap());
    let repeat: usize = std::env::var("SP1_B6_REPEAT").map_or(1, |v| v.parse().unwrap());
    let warmup = std::env::var("SP1_B6_WARMUP").map_or(true, |v| v != "0");
    let server_log = std::env::var_os("SP1_B6_SERVER_LOG").map(PathBuf::from);
    let expect = std::env::var("SP1_B6_GROTH16").ok();
    assert!(
        matches!(expect.as_deref(), None | Some("gpu" | "cpu")),
        "SP1_B6_GROTH16 is gpu or cpu"
    );
    assert!(expect.is_none() || server_log.is_some(), "SP1_B6_GROTH16 needs SP1_B6_SERVER_LOG");

    let t = Instant::now();
    let prover = ProverClient::builder().cuda().build();
    eprintln!(
        "B6: server start (ProverClient::builder().cuda().build()) {:.3} s",
        t.elapsed().as_secs_f64()
    );
    let mut keys = Vec::new();
    let stdin_of = |iterations: u32| {
        let mut stdin = SP1Stdin::new();
        stdin.write_slice(&iterations.to_le_bytes());
        stdin
    };
    if warmup {
        keys.push(prover.setup(Elf::from(elf)).expect("setup"));
        let pk = keys.last().expect("just pushed");
        let t = Instant::now();
        let proof = prover
            .prove(pk, stdin_of(ZKOP_MIX_WARMUP_ITERATIONS))
            .compressed()
            .run()
            .expect("warm-up prove failed");
        prover.verify(&proof, pk.verifying_key(), None).expect("warm-up verification FAILED");
        eprintln!(
            "B6: warm-up zkop-mix({ZKOP_MIX_WARMUP_ITERATIONS}) compressed {:.3} s, verified",
            t.elapsed().as_secs_f64()
        );
    }
    for round in 0..repeat {
        let stdin = stdin_of(input);
        let t = Instant::now();
        let (public_values, report) =
            prover.execute(Elf::from(elf), stdin.clone()).run().expect("execute failed");
        let execute_secs = t.elapsed().as_secs_f64();
        let cycles = report.total_instruction_count();
        let t = Instant::now();
        keys.push(prover.setup(Elf::from(elf)).expect("setup"));
        let pk = keys.last().expect("just pushed");
        let setup_secs = t.elapsed().as_secs_f64();

        let t = Instant::now();
        let compressed = prover.prove(pk, stdin.clone()).compressed().run().expect("prove failed");
        let stark_secs = t.elapsed().as_secs_f64();
        prover.verify(&compressed, pk.verifying_key(), None).expect("proof verification FAILED");

        let markers_before = server_log.as_deref().map(metal_groth16_markers);
        let t = Instant::now();
        let proof = prover.prove(pk, stdin).groth16().run().expect("Groth16 prove failed");
        let groth16_secs = t.elapsed().as_secs_f64();
        assert_eq!(
            proof.public_values.to_vec(),
            public_values.to_vec(),
            "the Groth16 proof is not of this input (its public values differ from the execution's)"
        );
        let t = Instant::now();
        prover.verify(&proof, pk.verifying_key(), None).expect("Groth16 verification FAILED");
        let verify_secs = t.elapsed().as_secs_f64();
        let sp1_sdk::SP1Proof::Groth16(groth16) = &proof.proof else {
            panic!("expected a Groth16 proof, got {}", proof.proof)
        };
        assert!(!groth16.encoded_proof.is_empty(), "expected a real (non-mock) Groth16 proof");
        let seal = proof.bytes();
        assert_eq!(seal.len(), 4 + 32 * 8 + 3 * 32, "the on-chain seal's length");
        assert_eq!(seal[..4], groth16.groth16_vkey_hash[..4], "the seal's verifier selector");
        let vkey_hash = sp1_sdk::HashableKey::bytes32(pk.verifying_key());
        let values = proof.public_values.as_slice();
        Groth16Verifier::verify(&seal, values, &vkey_hash, &GROTH16_VK_BYTES)
            .expect("the on-chain seal is accepted by the CPU verifier");
        let mut altered = seal.clone();
        let last = altered.len() - 1;
        altered[last] ^= 1;
        assert!(
            Groth16Verifier::verify(&altered, values, &vkey_hash, &GROTH16_VK_BYTES).is_err(),
            "a seal with a flipped byte must be rejected"
        );
        let wrap = wrap_by_difference(stark_secs, groth16_secs)
            .map_or("none (Groth16 faster than its STARK)".to_string(), |w| format!("{w:.3} s"));
        eprintln!(
            "B6: round {round}: zkop-mix({input}) {cycles} cycles; stark_secs {stark_secs:.3} s; \
             Groth16 {groth16_secs:.3} s (client); wrap by difference {wrap}; execute \
             {execute_secs:.3} s, setup {setup_secs:.3} s (untimed); both verified (Groth16 in \
             {verify_secs:.3} s), public values equal the execution's, {}-byte seal accepted \
             (vkey hash {vkey_hash}), altered seal rejected",
            seal.len()
        );
        if let (Some(expect), Some(log), Some(before)) =
            (expect.as_deref(), server_log.as_deref(), markers_before)
        {
            let after = metal_groth16_markers(log);
            let delta: Vec<usize> = after.iter().zip(before).map(|(a, b)| a - b).collect();
            let want = if expect == "gpu" { [1, 1, 0] } else { [0, 0, 0] };
            assert_eq!(
                delta,
                want,
                "round {round}: helper armed / GPU proof checked / CPU fallback counts for this \
                 Groth16 proof in {} (SP1_B6_GROTH16={expect})",
                log.display()
            );
            eprintln!("B6: round {round}: the Groth16 proof was made by gnark's {expect} prover");
        }
    }
    let rt = tokio::runtime::Builder::new_current_thread().build().expect("a tokio runtime");
    rt.block_on(async move {
        drop(keys);
        drop(prover);
    });
    std::thread::sleep(Duration::from_millis(500));
}
