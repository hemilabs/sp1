//! The Metal build of `sp1-gpu-server` driven through `sp1-cuda`, the way the SDK and zk-miner
//! drive it (sp1-gpu docs/metal-port/PLAN.md V0): `start_server` on an Apple-silicon Mac finds the
//! installed `sp1-gpu-server-metal` (never a download), checks its version, starts it and talks
//! the unchanged bincode protocol over the unchanged socket.
//!
//! Every test here is `#[ignore]`: they need a built Metal server and the GPU. Run them under
//! `gpu-run` with
//!
//! ```text
//! SP1_V0_SERVER=<target>/release/sp1-gpu-server  # the Metal build (SP1_GPU_BACKEND=metal)
//! SP1_V0_HOME=<scratch dir>                       # HOME for the client: <HOME>/.sp1/bin is made here
//! SP1_V0_ELF_DIR=~/zkminer/fixtures/sp1/elf       # optional; this is the default
//! cargo test --release -p sp1-cuda --test metal_server -- --ignored --test-threads=1
//! ```
//!
//! The tests set `HOME` and `SP1_GPU_SERVER_NAME` for the whole process, so they hold [`ENV`]
//! and must run one at a time.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use sp1_core_executor::SP1Context;
use sp1_core_machine::io::SP1Stdin;
use sp1_cuda::CudaProver;
use sp1_hypercube::HashableKey;
use sp1_primitives::Elf;
use sp1_prover::worker::SP1LightNode;
use sp1_prover_types::network_base_types::ProofMode;
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

/// Held by every test: they change process-wide environment variables.
static ENV: Mutex<()> = Mutex::new(());

/// The name `sp1-cuda` looks for on an Apple-silicon Mac when `SP1_GPU_SERVER_NAME` is unset.
const METAL_SERVER_NAME: &str = "sp1-gpu-server-metal";

/// The 16 GB Mac budget of the G-BUD gate (10.7 GiB, as `t2p.sh refuse`).
const SIXTEEN_GB_MAC_BUDGET: u64 = 11_489_037_516;

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} must be set")))
}

/// Installs the server under test as `<SP1_V0_HOME>/.sp1/bin/<name>` and points `HOME` there.
fn install_server(name: &str) -> PathBuf {
    let server = env_path("SP1_V0_SERVER");
    assert!(server.is_file(), "SP1_V0_SERVER {} is not a file", server.display());
    let home = env_path("SP1_V0_HOME");
    let bin = home.join(".sp1").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let installed = bin.join(name);
    let _ = std::fs::remove_file(&installed);
    // A hard link where the scratch directory is on the same volume, else a copy.
    if std::fs::hard_link(&server, &installed).is_err() {
        std::fs::copy(&server, &installed).unwrap();
    }
    std::env::set_var("HOME", &home);
    installed
}

fn elf(name: &str) -> Elf {
    let dir = std::env::var_os("SP1_V0_ELF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME_ORIG").unwrap_or(std::env::var_os("HOME").unwrap()))
            .join("zkminer/fixtures/sp1/elf")
    });
    let bytes = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    Elf::Dynamic(bytes.into())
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

/// Remembers the developer's `HOME` before a test replaces it, for the default ELF directory.
fn remember_home() {
    if std::env::var_os("HOME_ORIG").is_none() {
        if let Some(home) = std::env::var_os("HOME") {
            std::env::set_var("HOME_ORIG", home);
        }
    }
}

fn socket_exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

/// S1/S2/S3 and the protocol: the default name on a Mac, the version check, a core proof of
/// `SP1_V0_GUEST` (default `fibonacci-sp1-guest`) with input `SP1_V0_INPUT` (default 208,000,
/// the T2′ fib input; the core proof has 2 shards) through Setup / ProveWithMode / Destroy,
/// verified by the CPU verifier. Proves `SP1_V0_REPEAT` times (default 2) on one server, so the
/// later proofs reuse its prover and caches.
///
/// Both key handles are held until every proof is done. The server keys its proving keys by ELF
/// hash and a dropped handle sends `Destroy` asynchronously, so dropping a key and calling Setup
/// on the same ELF again can lose the new key to the late `Destroy` ("Missing proving key").
/// That is upstream protocol behaviour, not changed here (V0 hand-off to ZS1/V3).
#[test]
#[ignore = "needs the Metal sp1-gpu-server (SP1_V0_SERVER) and the GPU"]
fn metal_server_proves_core_and_the_proof_verifies() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    remember_home();
    let guest = std::env::var("SP1_V0_GUEST").unwrap_or_else(|_| "fibonacci-sp1-guest".into());
    let fib = elf(&guest);
    std::env::remove_var("SP1_GPU_SERVER_NAME");
    install_server(METAL_SERVER_NAME);
    let input = std::env::var("SP1_V0_INPUT").map_or(208_000, |v| v.parse().unwrap());
    let repeat = std::env::var("SP1_V0_REPEAT").map_or(2, |v| v.parse().unwrap());
    // The unchanged socket: `sp1-cuda-<id>` while SP1_GPU_SERVER_NAME is unset.
    let socket = sp1_cuda::client::socket_path(0);
    assert_eq!(socket, PathBuf::from("/tmp/sp1-cuda-0.sock"));

    runtime().block_on(async {
        let t = Instant::now();
        let prover = CudaProver::new().await.expect("start and connect to the Metal server");
        eprintln!("V0: server started and connected in {:.3} s", t.elapsed().as_secs_f64());
        assert!(socket_exists(&socket), "no socket at {}", socket.display());

        let t = Instant::now();
        let pk = prover.setup(fib.clone()).await.expect("Setup");
        eprintln!("V0: Setup {:.3} s", t.elapsed().as_secs_f64());
        // Setup of the same ELF again is answered from the server's key cache.
        let pk_again = prover.setup(fib).await.expect("Setup again");
        assert_eq!(pk.verifying_key().bytes32(), pk_again.verifying_key().bytes32());

        let verifier = SP1LightNode::new().await;
        for run in 0..repeat {
            let t = Instant::now();
            let proof = prover
                .prove_with_mode(&pk, stdin(input), SP1Context::default(), ProofMode::Core)
                .await
                .expect("ProveWithMode Core");
            let secs = t.elapsed().as_secs_f64();
            let shards = match &proof.proof {
                sp1_prover::worker::SP1Proof::Core(shards) => shards.len(),
                _ => panic!("expected a core proof, got {}", proof.proof),
            };
            // The proof carries the circuit version (`v6.1.0` at 6.8.1), not the crate version.
            assert!(!proof.sp1_version.is_empty());
            let t = Instant::now();
            verifier.verify(pk.verifying_key(), &proof.proof).expect("the core proof verifies");
            eprintln!(
                "V0: run {run}: core proof of {guest}({input}) {secs:.3} s, {shards} shard(s), \
                 version {}, verified on the CPU in {:.3} s",
                proof.sp1_version,
                t.elapsed().as_secs_f64()
            );
        }
        drop(pk_again);
        drop(pk); // Destroy
        drop(prover);
        // Give the client's async shutdown and the child's kill a moment to run.
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
}

/// `SP1_GPU_SERVER_NAME=sp1-gpu-server-metal` (what zk-miner sets, ZS1) names both the binary and
/// the socket, as for the HIP and SYCL builds; `CUDA_VISIBLE_DEVICES` is set by `sp1-cuda` and only
/// names the socket.
#[test]
#[ignore = "needs the Metal sp1-gpu-server (SP1_V0_SERVER) and the GPU"]
fn metal_server_named_by_env_uses_its_own_socket() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    remember_home();
    let fib = elf("fibonacci-sp1-guest");
    std::env::set_var("SP1_GPU_SERVER_NAME", METAL_SERVER_NAME);
    install_server(METAL_SERVER_NAME);
    let socket = sp1_cuda::client::socket_path(2);
    assert_eq!(socket, PathBuf::from("/tmp/sp1-gpu-server-metal-2.sock"));
    runtime().block_on(async {
        let prover = CudaProver::new_with_id(2).await.expect("start the named Metal server");
        assert!(socket_exists(&socket), "no socket at {}", socket.display());
        let pk = prover.setup(fib).await.expect("Setup");
        let proof = prover
            .prove_with_mode(&pk, stdin(1_000), SP1Context::default(), ProofMode::Core)
            .await
            .expect("ProveWithMode Core");
        SP1LightNode::new().await.verify(pk.verifying_key(), &proof.proof).expect("verifies");
        drop(pk);
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
    std::env::remove_var("SP1_GPU_SERVER_NAME");
}

/// G-BUD in the server: under a 16 GB Mac's budget (10.7 GiB) Setup is refused with the sizing
/// error, as an `InternalError` response and not a crash: the server answers a second Setup the
/// same way on the same connection.
#[test]
#[ignore = "needs the Metal sp1-gpu-server (SP1_V0_SERVER) and the GPU"]
fn metal_server_refuses_a_16gb_budget_cleanly() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    remember_home();
    let fib = elf("fibonacci-sp1-guest");
    std::env::remove_var("SP1_GPU_SERVER_NAME");
    install_server(METAL_SERVER_NAME);
    let budget =
        std::env::var("SP1_V0_REFUSE_BUDGET").map_or(SIXTEEN_GB_MAC_BUDGET, |v| v.parse().unwrap());
    let saved = std::env::var_os("SP1_METAL_MAX_WORKING_SET_BYTES");
    // Inherited by the server the client starts.
    std::env::set_var("SP1_METAL_MAX_WORKING_SET_BYTES", budget.to_string());
    runtime().block_on(async {
        let prover = CudaProver::new_with_id(3).await.expect("start the Metal server");
        for attempt in 0..2 {
            let err = match prover.setup(fib.clone()).await {
                Ok(_) => panic!("Setup under a {budget} B budget was not refused"),
                Err(e) => e.to_string(),
            };
            eprintln!("V0: refusal {attempt}: {err}");
            assert!(err.contains("Failed to create prover"), "{err}");
            assert!(err.contains("below the SP1 Metal prover's minimum"), "{err}");
            assert!(err.contains(&format!("({budget} bytes)")), "{err}");
            assert!(err.contains("SP1_METAL_MAX_WORKING_SET_BYTES"), "{err}");
        }
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
    match saved {
        Some(v) => std::env::set_var("SP1_METAL_MAX_WORKING_SET_BYTES", v),
        None => std::env::remove_var("SP1_METAL_MAX_WORKING_SET_BYTES"),
    }
}

/// S1: with no server installed, connecting is an error naming the Metal build, not a panic and
/// not a download.
#[test]
#[ignore = "sets HOME; run with the other metal_server tests"]
fn no_installed_server_is_an_error_not_a_download() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    remember_home();
    std::env::remove_var("SP1_GPU_SERVER_NAME");
    let home = env_path("SP1_V0_HOME").join("empty-home");
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    std::env::set_var("HOME", &home);
    let err = match runtime().block_on(CudaProver::new_with_id(4)) {
        Ok(_) => panic!("connected without a server installed"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("no release to download for macOS"), "{err}");
    assert!(err.contains(METAL_SERVER_NAME), "{err}");
    // Nothing was written under HOME: no `.sp1/bin`, no tarball.
    assert_eq!(std::fs::read_dir(&home).unwrap().count(), 0, "{}", home.display());
}
