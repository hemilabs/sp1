//! Compress on Metal through `sp1-gpu-server` (sp1-gpu docs/metal-port/PLAN.md V4): the scoring
//! mode's proof (`prove(...).compressed()`, the `stark_secs` path of the zk-miner benchmark),
//! with the core shards **and** the recursion (normalize and compose) shards proven by the Metal
//! shard prover, as the server builds it by default (`try_cuda_worker_builder_with_machine`; not
//! V2's bring-up hybrid, which `SP1_METAL_HYBRID` selects and these tests refuse).
//!
//! Byte equality with the CPU prover in the deterministic-grind mode is checked in-process by T2′
//! (`sp1-gpu/tools/metal/t2p/t2p.sh compress-metal`); this test checks the product path: the
//! server's compressed proof verifies with the CPU verifier, and how long it takes.
//!
//! Every test is `#[ignore]`: they need a built Metal server and the GPU. Run them under exclusive
//! `gpu-run`, one at a time, with
//!
//! ```text
//! SP1_V0_SERVER=<target>/release/sp1-gpu-server  # the Metal build
//! SP1_V0_HOME=<scratch dir>                       # HOME for the client and the server
//! SP1_V4_GUEST=zkop-mix-sp1-guest SP1_V4_INPUT=200 SP1_V4_REPEAT=2  # optional; the defaults
//! cargo test --release -p sp1-cuda --test metal_compress -- --ignored --test-threads=1
//! ```
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use sp1_core_executor::SP1Context;
use sp1_core_machine::io::SP1Stdin;
use sp1_cuda::CudaProver;
use sp1_primitives::Elf;
use sp1_prover::worker::{SP1LightNode, SP1Proof};
use sp1_prover_types::network_base_types::ProofMode;
use std::{path::PathBuf, time::Instant};

/// The name `sp1-cuda` looks for on an Apple-silicon Mac when `SP1_GPU_SERVER_NAME` is unset.
const METAL_SERVER_NAME: &str = "sp1-gpu-server-metal";

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} must be set")))
}

/// Installs the server under test as `<SP1_V0_HOME>/.sp1/bin/sp1-gpu-server-metal` and points
/// `HOME` there (the server inherits this environment). Returns the developer's `HOME`.
fn install_server() -> PathBuf {
    let real_home = env_path("HOME");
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

/// V4 through the server: `SP1_V4_REPEAT` compressed proofs (default 2) of `SP1_V4_GUEST`
/// (default `zkop-mix-sp1-guest`) with input `SP1_V4_INPUT` (default 200, the worker's warm-up
/// input: 3 core shards at the 24 GB tier) on one server, each verified with the CPU verifier.
/// The server's `metal-mem` line after each proof (stderr) has its GPU-resident and
/// `phys_footprint` figures.
#[test]
#[ignore = "needs the Metal sp1-gpu-server (SP1_V0_SERVER) and the GPU"]
fn metal_server_compressed_proof_verifies() {
    assert!(
        std::env::var_os("SP1_METAL_HYBRID").is_none(),
        "SP1_METAL_HYBRID selects V2's CPU recursion; unset it to test Metal compress"
    );
    let real_home = install_server();
    let name = std::env::var("SP1_V4_GUEST").unwrap_or_else(|_| "zkop-mix-sp1-guest".into());
    let dir = std::env::var_os("SP1_V0_ELF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| real_home.join("zkminer/fixtures/sp1/elf"));
    let elf = Elf::Dynamic(
        std::fs::read(dir.join(&name)).unwrap_or_else(|e| panic!("{name}: {e}")).into(),
    );
    let input = std::env::var("SP1_V4_INPUT").map_or(200, |v| v.parse().unwrap());
    let repeat = std::env::var("SP1_V4_REPEAT").map_or(2, |v| v.parse().unwrap());
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    runtime.block_on(async {
        let t = Instant::now();
        let prover = CudaProver::new().await.expect("start and connect to the Metal server");
        let pk = prover.setup(elf).await.expect("Setup");
        eprintln!("V4: server started and Setup done in {:.3} s", t.elapsed().as_secs_f64());
        let verifier = SP1LightNode::new().await;
        for run in 0..repeat {
            let t = Instant::now();
            let proof = prover
                .prove_with_mode(&pk, stdin(input), SP1Context::default(), ProofMode::Compressed)
                .await
                .expect("ProveWithMode Compressed");
            let secs = t.elapsed().as_secs_f64();
            assert!(matches!(proof.proof, SP1Proof::Compressed(_)), "got {}", proof.proof);
            let t = Instant::now();
            verifier
                .verify(pk.verifying_key(), &proof.proof)
                .expect("the compressed proof verifies");
            eprintln!(
                "V4: run {run}: compressed proof of {name}({input}) {secs:.3} s (client), \
                 verified on the CPU in {:.3} s",
                t.elapsed().as_secs_f64()
            );
        }
        drop(pk); // Destroy
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
}
