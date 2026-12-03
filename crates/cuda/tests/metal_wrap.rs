//! Shrink and wrap on Metal through `sp1-gpu-server` (sp1-gpu docs/metal-port/PLAN.md V5): a
//! Groth16 proof with every STARK on the Metal shard prover, as the server builds it by default
//! (`try_cuda_worker_builder_with_machine`): core, compress, **shrink and the BN254 wrap STARK**
//! (instead of the CPU wrap STARK of V2's bring-up hybrid, which `SP1_METAL_HYBRID` selects and
//! these tests refuse). The Groth16 proof itself is gnark's prover in the server's Groth16 helper:
//! since W5 B5 on the Metal entry points (the Metal tier's `groth16_gpu`), with
//! `SP1_METAL_GROTH16=cpu` gnark's CPU prover.
//!
//! Byte equality of the shrink and wrap proofs with the CPU prover in the deterministic-grind mode
//! is checked in-process by T2′ (`sp1-gpu/tools/metal/t2p/t2p.sh shrinkwrap-metal`); this test
//! checks the product path: the server's Groth16 proof verifies, its on-chain-format seal is
//! accepted by the CPU verifier (and rejected once altered), and how long it takes.
//!
//! Every test is `#[ignore]`: they need a built Metal server, the GPU and the installed Groth16
//! circuit artifacts (never downloaded here). Run them under exclusive `gpu-run`, one at a time,
//! with
//!
//! ```text
//! SP1_V0_SERVER=<target>/release/sp1-gpu-server  # the Metal build
//! SP1_V0_HOME=<scratch dir>                       # HOME for the client and the server
//! SP1_GROTH16_CIRCUIT_PATH=~/.sp1/circuits/groth16  # optional; this is the default (real HOME)
//! SP1_V5_GUEST=zkop-mix-sp1-guest SP1_V5_INPUT=200 SP1_V5_REPEAT=2  # optional; the defaults
//! SP1_V5_SERVER_LOG=<file this test's stderr goes to>  # optional, with RUST_LOG=info: asserts
//!                                                     # the wrap ran on Metal (below)
//! SP1_V5_PAUSE_SECS=<s>                               # optional: idle time after each Groth16
//! SP1_B5_GROTH16=gpu|cpu                              # optional, with SP1_V5_SERVER_LOG: asserts
//!                                                     # which gnark prover made each proof (B5)
//! cargo test --release -p sp1-cuda --test metal_wrap -- --ignored --test-threads=1 2>> <file>
//! ```
//!
//! The server inherits this test's stderr. With `SP1_V5_SERVER_LOG` naming the file it goes to,
//! the test asserts after every Groth16 proof that the server logged, for that proof, the release
//! of an idle pinned trace buffer of `WRAP_TRACE_ALLOCATION` elements: the Metal wrap prover's
//! pool starts empty (V1′), so that buffer exists only if the Metal wrap prover proved the wrap
//! shard (a CPU wrap, as `SP1_METAL_HYBRID`'s, never allocates it).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use sp1_core_executor::SP1Context;
use sp1_core_machine::io::SP1Stdin;
use sp1_cuda::CudaProver;
use sp1_hypercube::HashableKey;
use sp1_primitives::Elf;
use sp1_prover::worker::{SP1LightNode, SP1Proof};
use sp1_prover_types::network_base_types::ProofMode;
use sp1_verifier::{Groth16Verifier, GROTH16_VK_BYTES};
use std::{path::PathBuf, time::Instant};

/// The source of `sp1_gpu_prover::WRAP_TRACE_ALLOCATION` (this crate does not link the GPU
/// prover), read at build time so that the test follows the constant.
const GPU_BUILDER_SOURCE: &str =
    include_str!("../../../sp1-gpu/crates/prover_components/src/builder.rs");

/// `sp1_gpu_prover::WRAP_TRACE_ALLOCATION`, parsed from [`GPU_BUILDER_SOURCE`]: the elements of
/// the Metal wrap prover's pinned trace buffer, which the server's Metal releaser logs when it
/// frees it before and after gnark. Checked to differ from the other provers' sizes, so that a
/// release of another buffer is never taken for the wrap prover's.
fn wrap_trace_allocation() -> String {
    let constant = |name: &str| -> String {
        let prefix = format!("pub const {name}: usize = ");
        let line = GPU_BUILDER_SOURCE
            .lines()
            .find_map(|line| line.trim().strip_prefix(prefix.as_str()))
            .unwrap_or_else(|| panic!("builder.rs no longer defines {name}"));
        let value = line.trim_end_matches(';').trim().replace('_', "");
        if let Some((base, exp)) = value.split_once(" << ") {
            (base.parse::<u64>().unwrap() << exp.parse::<u32>().unwrap()).to_string()
        } else {
            value.parse::<u64>().unwrap_or_else(|e| panic!("{name} = {value}: {e}")).to_string()
        }
    };
    let wrap = constant("WRAP_TRACE_ALLOCATION");
    for other in ["RECURSION_TRACE_ALLOCATION", "SHRINK_TRACE_ALLOCATION"] {
        assert_ne!(constant(other), wrap, "{other} equals WRAP_TRACE_ALLOCATION");
    }
    wrap
}

/// The server's log (`SP1_V5_SERVER_LOG`, which the Groth16 helper's output joins): how many
/// times a helper armed the Metal GPU prover, gnark-ffi checked a GPU proof (`Verifying the GPU
/// proof took`), and fell back to its CPU prover (`proving on the CPU`). W5 B5.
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

/// The server's log lines (in `SP1_V5_SERVER_LOG`) of the Metal releaser that freed the Metal wrap
/// prover's idle trace buffer.
fn metal_wrap_buffer_releases(log: &std::path::Path) -> usize {
    let wrap = wrap_trace_allocation();
    let text = std::fs::read(log).unwrap_or_else(|e| panic!("{}: {e}", log.display()));
    String::from_utf8_lossy(&text)
        .lines()
        .filter(|line| {
            line.contains("idle trace buffers freed")
                && line
                    .split_once("(elements [")
                    .and_then(|(_, rest)| rest.split_once(']'))
                    .is_some_and(|(list, _)| list.split(',').any(|n| n.trim() == wrap))
        })
        .count()
}

/// The name `sp1-cuda` looks for on an Apple-silicon Mac when `SP1_GPU_SERVER_NAME` is unset.
const METAL_SERVER_NAME: &str = "sp1-gpu-server-metal";

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} must be set")))
}

/// Installs the server under test as `<SP1_V0_HOME>/.sp1/bin/sp1-gpu-server-metal`, points `HOME`
/// there (the server inherits this environment) and the server at the installed Groth16 circuit
/// artifacts, which must be there: nothing is downloaded. Returns the developer's `HOME`.
fn install_server() -> PathBuf {
    let real_home = env_path("HOME");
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
    real_home
}

/// The guest input as the zk-miner worker writes it: one `u32`, little endian.
fn stdin(input: u32) -> SP1Stdin {
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&input.to_le_bytes());
    stdin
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

/// V5 through the server: for each of `SP1_V5_REPEAT` runs (default 2) of `SP1_V5_GUEST` (default
/// `zkop-mix-sp1-guest`) with input `SP1_V5_INPUT` (default 200, the worker's warm-up input: 3
/// core shards at the 24 GB tier), a compressed proof and then a Groth16 proof on one server
/// (the order the zk-miner worker's wrap timing assumes: wrap time = Groth16 − compressed, PLAN
/// §8). Both verify with the CPU verifier; the Groth16 seal is accepted by `Groth16Verifier` and
/// rejected with a flipped byte or other public values. The server's `metal-mem` line after each
/// proof (stderr) has its GPU-resident and `phys_footprint` figures.
#[test]
#[ignore = "needs the Metal sp1-gpu-server (SP1_V0_SERVER), the GPU and the Groth16 circuit"]
fn metal_server_groth16_with_metal_wrap_verifies() {
    assert!(
        std::env::var_os("SP1_METAL_HYBRID").is_none(),
        "SP1_METAL_HYBRID selects V2's CPU recursion and wrap; unset it to test the Metal wrap"
    );
    let real_home = install_server();
    let name = std::env::var("SP1_V5_GUEST").unwrap_or_else(|_| "zkop-mix-sp1-guest".into());
    let dir = std::env::var_os("SP1_V0_ELF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| real_home.join("zkminer/fixtures/sp1/elf"));
    let elf = Elf::Dynamic(
        std::fs::read(dir.join(&name)).unwrap_or_else(|e| panic!("{name}: {e}")).into(),
    );
    let input = std::env::var("SP1_V5_INPUT").map_or(200, |v| v.parse().unwrap());
    let repeat = std::env::var("SP1_V5_REPEAT").map_or(2, |v| v.parse().unwrap());
    let pause = std::env::var("SP1_V5_PAUSE_SECS").map_or(0, |v| v.parse::<u64>().unwrap());
    let server_log = std::env::var_os("SP1_V5_SERVER_LOG").map(PathBuf::from);
    let expect_groth16 = std::env::var("SP1_B5_GROTH16").ok();
    assert!(
        matches!(expect_groth16.as_deref(), None | Some("gpu" | "cpu")),
        "SP1_B5_GROTH16 is gpu or cpu"
    );
    assert!(
        expect_groth16.is_none() || server_log.is_some(),
        "SP1_B5_GROTH16 needs SP1_V5_SERVER_LOG"
    );
    if server_log.is_none() {
        eprintln!("V5: SP1_V5_SERVER_LOG unset: the Metal wrap is not checked in the server's log");
    }
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    runtime.block_on(async {
        let t = Instant::now();
        let prover = CudaProver::new().await.expect("start and connect to the Metal server");
        let pk = prover.setup(elf).await.expect("Setup");
        eprintln!("V5: server started and Setup done in {:.3} s", t.elapsed().as_secs_f64());
        let verifier = SP1LightNode::new().await;
        let vkey_hash = pk.verifying_key().bytes32();
        for run in 0..repeat {
            let releases_before = server_log.as_deref().map(metal_wrap_buffer_releases);
            let groth16_before = server_log.as_deref().map(metal_groth16_markers);
            let t = Instant::now();
            let compressed = prover
                .prove_with_mode(&pk, stdin(input), SP1Context::default(), ProofMode::Compressed)
                .await
                .expect("ProveWithMode Compressed");
            let compressed_secs = t.elapsed().as_secs_f64();
            verifier
                .verify(pk.verifying_key(), &compressed.proof)
                .expect("the compressed proof verifies");

            let t = Instant::now();
            let proof = prover
                .prove_with_mode(&pk, stdin(input), SP1Context::default(), ProofMode::Groth16)
                .await
                .expect("ProveWithMode Groth16");
            let groth16_secs = t.elapsed().as_secs_f64();
            let t = Instant::now();
            verifier.verify(pk.verifying_key(), &proof.proof).expect("the Groth16 proof verifies");
            let verify_secs = t.elapsed().as_secs_f64();

            let seal = onchain_seal(&proof.proof);
            let public_values = proof.public_values.as_slice();
            Groth16Verifier::verify(&seal, public_values, &vkey_hash, &GROTH16_VK_BYTES)
                .expect("the on-chain-format seal is accepted by the CPU verifier");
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
                Groth16Verifier::verify(&seal, &other_values, &vkey_hash, &GROTH16_VK_BYTES)
                    .is_err(),
                "other public values must be rejected"
            );
            eprintln!(
                "V5: run {run}: {name}({input}) compressed {compressed_secs:.3} s, Groth16 \
                 {groth16_secs:.3} s (client; wrap time = Groth16 - compressed = {:.3} s, derived), \
                 Groth16 verified by the node verifier in {verify_secs:.3} s; on-chain seal of {} \
                 bytes accepted (vkey hash {vkey_hash}, {} public value bytes); altered seal and \
                 altered public values rejected",
                groth16_secs - compressed_secs,
                seal.len(),
                public_values.len()
            );
            if let (Some(log), Some(before)) = (server_log.as_deref(), releases_before) {
                // The release before gnark frees it; the one after gnark finds it already freed.
                let after = metal_wrap_buffer_releases(log);
                assert!(
                    after > before,
                    "run {run}: the server logged no release of the Metal wrap prover's trace \
                     buffer ({} elements) for this Groth16 proof in {}: the \
                     wrap did not run on Metal (or RUST_LOG is above info)",
                    wrap_trace_allocation(),
                    log.display()
                );
                eprintln!("V5: run {run}: the server freed the Metal wrap prover's trace buffer");
            }
            if let (Some(expect), Some(log), Some(before)) =
                (expect_groth16.as_deref(), server_log.as_deref(), groth16_before)
            {
                let after = metal_groth16_markers(log);
                let delta: Vec<usize> = after.iter().zip(before).map(|(a, b)| a - b).collect();
                let want = if expect == "gpu" { [1, 1, 0] } else { [0, 0, 0] };
                assert_eq!(
                    delta, want,
                    "run {run}: helper armed / GPU proof checked / CPU fallback counts for this \
                     Groth16 proof in {} (SP1_B5_GROTH16={expect})",
                    log.display()
                );
                eprintln!("B5: run {run}: the Groth16 proof was made by gnark's {expect} prover");
            }
            if pause > 0 {
                eprintln!("V5: run {run}: idle {pause} s");
                tokio::time::sleep(std::time::Duration::from_secs(pause)).await;
            }
        }
        drop(pk); // Destroy
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
}
