//! The Metal bring-up hybrid through `sp1-gpu-server` (sp1-gpu docs/metal-port/PLAN.md V2): with
//! `SP1_METAL_HYBRID=1` the server proves core shards on Metal and compress, shrink and wrap on
//! the CPU, then the Groth16 proof with gnark's CPU prover (S11). The gate: a `zkop-mix` Groth16
//! proof verifies, and its on-chain-format seal (`SP1ProofWithPublicValues::bytes`: the Groth16
//! vk hash's first 4 bytes, then the encoded proof) is accepted by the CPU verifier
//! (`sp1_verifier::Groth16Verifier`) and rejected once altered.
//!
//! Every test is `#[ignore]`: they need a built Metal server, the GPU, the Groth16 circuit
//! artifacts (7.8 GB, never downloaded by these tests) and about 30 GB of memory. Run them under
//! exclusive `gpu-run`, one at a time, with
//!
//! ```text
//! SP1_V0_SERVER=<target>/release/sp1-gpu-server  # the Metal build
//! SP1_V0_HOME=<scratch dir>                       # HOME for the client and the server
//! SP1_GROTH16_CIRCUIT_PATH=~/.sp1/circuits/groth16  # optional; this is the default (real HOME)
//! SP1_V2_GUEST=zkop-mix-sp1-guest SP1_V2_INPUT=200  # optional; these are the defaults
//! cargo test --release -p sp1-cuda --test metal_groth16 -- --ignored --test-threads=1
//! ```
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use sp1_core_executor::SP1Context;
use sp1_core_machine::io::SP1Stdin;
use sp1_cuda::CudaProver;
use sp1_hypercube::HashableKey;
use sp1_primitives::Elf;
use sp1_prover::worker::{SP1LightNode, SP1Proof};
use sp1_prover_types::network_base_types::ProofMode;
use sp1_verifier::{Groth16Verifier, GROTH16_VK_BYTES};
use std::{path::PathBuf, sync::Mutex, time::Instant};

/// Held by every test: they change process-wide environment variables.
static ENV: Mutex<()> = Mutex::new(());

const METAL_SERVER_NAME: &str = "sp1-gpu-server-metal";

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} must be set")))
}

/// The developer's HOME, before [`install_server`] replaces it.
fn real_home() -> PathBuf {
    if std::env::var_os("HOME_ORIG").is_none() {
        std::env::set_var("HOME_ORIG", std::env::var_os("HOME").expect("HOME"));
    }
    env_path("HOME_ORIG")
}

/// Installs the server under test as `<SP1_V0_HOME>/.sp1/bin/sp1-gpu-server-metal`, points `HOME`
/// there, selects the hybrid and points the server (which inherits this environment) at the
/// installed Groth16 circuit artifacts, which must be there: nothing is downloaded.
fn install_hybrid_server() {
    let real_home = real_home();
    let circuits = std::env::var_os("SP1_GROTH16_CIRCUIT_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| real_home.join(".sp1/circuits/groth16"));
    let version = include_str!("../../../SP1_CIRCUIT_VERSION").trim();
    let build_dir = circuits.join(version);
    assert!(
        build_dir.join(".complete").is_file() && build_dir.join("groth16_pk.bin").is_file(),
        "no installed Groth16 circuit artifacts at {}",
        build_dir.display()
    );
    std::env::set_var("SP1_GROTH16_CIRCUIT_PATH", &circuits);

    let server = env_path("SP1_V0_SERVER");
    assert!(server.is_file(), "SP1_V0_SERVER {} is not a file", server.display());
    let home = env_path("SP1_V0_HOME");
    let bin = home.join(".sp1").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let installed = bin.join(METAL_SERVER_NAME);
    let _ = std::fs::remove_file(&installed);
    if std::fs::hard_link(&server, &installed).is_err() {
        std::fs::copy(&server, &installed).unwrap();
    }
    std::env::set_var("HOME", &home);
    std::env::remove_var("SP1_GPU_SERVER_NAME");
    std::env::set_var("SP1_METAL_HYBRID", "1");
}

fn guest() -> (String, Elf, u32) {
    let name = std::env::var("SP1_V2_GUEST").unwrap_or_else(|_| "zkop-mix-sp1-guest".into());
    let dir = std::env::var_os("SP1_V0_ELF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| real_home().join("zkminer/fixtures/sp1/elf"));
    let bytes = std::fs::read(dir.join(&name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let input = std::env::var("SP1_V2_INPUT").map_or(200, |v| v.parse().unwrap());
    (name, Elf::Dynamic(bytes.into()), input)
}

/// The guest input as the zk-miner worker writes it: one `u32`, little endian.
fn stdin(input: u32) -> SP1Stdin {
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&input.to_le_bytes());
    stdin
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
}

fn hex_decode(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2), "odd hex length {}", hex.len());
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect()
}

/// The seal a contract verifies: `SP1ProofWithPublicValues::bytes` for a Groth16 proof without a
/// TEE proof (sp1-sdk `proof.rs`).
fn onchain_seal(proof: &SP1Proof) -> Vec<u8> {
    let SP1Proof::Groth16(groth16) = proof else { panic!("expected a Groth16 proof, got {proof}") };
    assert!(!groth16.encoded_proof.is_empty(), "a mock (empty) Groth16 proof");
    [groth16.groth16_vkey_hash[..4].to_vec(), hex_decode(&groth16.encoded_proof)].concat()
}

/// The V2 gate: a Groth16 proof of `zkop-mix` (input `SP1_V2_INPUT`, default 200: 3 core shards
/// at the 24 GB tier's 2^27) from the hybrid server verifies with the node verifier, and its
/// on-chain-format seal is accepted by `Groth16Verifier` with the proof's public values and the
/// program's vkey hash; a seal with one byte flipped, or other public values, is rejected.
#[test]
#[ignore = "needs the Metal sp1-gpu-server, the GPU, the Groth16 circuit and ~30 GB of memory"]
fn metal_hybrid_groth16_proof_verifies_and_its_seal_is_accepted() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let (name, elf, input) = guest();
    install_hybrid_server();
    runtime().block_on(async {
        let prover = CudaProver::new().await.expect("start and connect to the Metal server");
        let t = Instant::now();
        let pk = prover.setup(elf).await.expect("Setup");
        eprintln!("V2: Setup {:.3} s", t.elapsed().as_secs_f64());

        let t = Instant::now();
        let proof = prover
            .prove_with_mode(&pk, stdin(input), SP1Context::default(), ProofMode::Groth16)
            .await
            .expect("ProveWithMode Groth16");
        let secs = t.elapsed().as_secs_f64();

        let t = Instant::now();
        SP1LightNode::new()
            .await
            .verify(pk.verifying_key(), &proof.proof)
            .expect("the Groth16 proof verifies");
        eprintln!(
            "V2: Groth16 proof of {name}({input}) {secs:.3} s (client), version {}, verified by \
             the node verifier in {:.3} s",
            proof.sp1_version,
            t.elapsed().as_secs_f64()
        );

        let seal = onchain_seal(&proof.proof);
        let public_values = proof.public_values.as_slice();
        let vkey_hash = pk.verifying_key().bytes32();
        Groth16Verifier::verify(&seal, public_values, &vkey_hash, &GROTH16_VK_BYTES)
            .expect("the on-chain-format seal is accepted by the CPU verifier");
        eprintln!(
            "V2: on-chain seal of {} bytes accepted (vkey hash {vkey_hash}, {} public value bytes)",
            seal.len(),
            public_values.len()
        );

        // Positive controls: the verifier is not accepting anything.
        let mut altered = seal.clone();
        let last = altered.len() - 1;
        altered[last] ^= 1;
        assert!(
            Groth16Verifier::verify(&altered, public_values, &vkey_hash, &GROTH16_VK_BYTES)
                .is_err(),
            "a seal with a flipped byte must be rejected"
        );
        let mut other_values = public_values.to_vec();
        other_values.push(0);
        assert!(
            Groth16Verifier::verify(&seal, &other_values, &vkey_hash, &GROTH16_VK_BYTES).is_err(),
            "other public values must be rejected"
        );
        eprintln!("V2: altered seal and altered public values rejected");

        drop(pk);
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
    std::env::remove_var("SP1_METAL_HYBRID");
}

/// The hybrid's compressed proof (the scoring mode's proof, though the hybrid cannot score: E9)
/// verifies with the node verifier.
#[test]
#[ignore = "needs the Metal sp1-gpu-server and the GPU"]
fn metal_hybrid_compressed_proof_verifies() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let (name, elf, input) = guest();
    install_hybrid_server();
    runtime().block_on(async {
        let prover = CudaProver::new().await.expect("start and connect to the Metal server");
        let pk = prover.setup(elf).await.expect("Setup");
        let t = Instant::now();
        let proof = prover
            .prove_with_mode(&pk, stdin(input), SP1Context::default(), ProofMode::Compressed)
            .await
            .expect("ProveWithMode Compressed");
        let secs = t.elapsed().as_secs_f64();
        assert!(matches!(proof.proof, SP1Proof::Compressed(_)), "got {}", proof.proof);
        SP1LightNode::new()
            .await
            .verify(pk.verifying_key(), &proof.proof)
            .expect("the compressed proof verifies");
        eprintln!("V2: compressed proof of {name}({input}) {secs:.3} s (client), verified");
        drop(pk);
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
    std::env::remove_var("SP1_METAL_HYBRID");
}

/// G-BUD for the hybrid: under a 16 GB Mac's budget (10.7 GiB) Setup is refused with the sizing
/// error before anything is allocated, as an `InternalError` and not a crash (the server answers
/// a second Setup the same way).
#[test]
#[ignore = "needs the Metal sp1-gpu-server and the GPU"]
fn metal_hybrid_refuses_a_16gb_budget_cleanly() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let (_, elf, _) = guest();
    install_hybrid_server();
    let saved = std::env::var_os("SP1_METAL_MAX_WORKING_SET_BYTES");
    let budget: u64 = 11_489_037_516;
    std::env::set_var("SP1_METAL_MAX_WORKING_SET_BYTES", budget.to_string());
    runtime().block_on(async {
        let prover = CudaProver::new_with_id(5).await.expect("start the Metal server");
        for attempt in 0..2 {
            let err = match prover.setup(elf.clone()).await {
                Ok(_) => panic!("Setup under a {budget} B budget was not refused"),
                Err(e) => e.to_string(),
            };
            eprintln!("V2: hybrid refusal {attempt}: {err}");
            assert!(err.contains("Failed to create prover"), "{err}");
            assert!(err.contains("below the SP1 Metal prover's minimum"), "{err}");
            assert!(err.contains(&format!("({budget} bytes)")), "{err}");
        }
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
    match saved {
        Some(v) => std::env::set_var("SP1_METAL_MAX_WORKING_SET_BYTES", v),
        None => std::env::remove_var("SP1_METAL_MAX_WORKING_SET_BYTES"),
    }
    std::env::remove_var("SP1_METAL_HYBRID");
}
