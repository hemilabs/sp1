//! A real SP1 Groth16 wrap witness for the Metal Groth16 prover's tests (sp1-gpu
//! docs/metal-port/PLAN.md W5 B4, notes/B4.md): one Groth16 proof of a guest through the Metal
//! `sp1-gpu-server` (core, compress, shrink and wrap on Metal; gnark's prover in the server's
//! Groth16 helper: its CPU prover before B5, the Metal GPU prover since), with the helper wrapped
//! so that the gnark witness JSON it is handed is kept. The circuit's shipped
//! `groth16_witness.json` is a dummy (its vk root is not this SP1 version's), so only such a
//! witness lets B4 check a Metal proof's on-chain seal with
//! `sp1_verifier::Groth16Verifier::verify`, the server's verifier path.
//!
//! `#[ignore]`: it needs a built Metal server, the GPU and the installed Groth16 circuit (never
//! downloaded here). Run it alone under exclusive `gpu-run`:
//!
//! ```text
//! SP1_V0_SERVER=<target>/release/sp1-gpu-server  # the Metal build
//! SP1_V0_HOME=<scratch dir>                       # HOME for the client and the server
//! SP1_B4_CAPTURE=<dir>                            # written: see `capture_a_real_wrap_witness`
//! SP1_B4_GUEST=zkop-mix-sp1-guest SP1_B4_INPUT=200  # optional; the defaults
//! cargo test --release -p sp1-cuda --test metal_groth16_capture -- --ignored --nocapture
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
use std::{fmt::Write as _, os::unix::fs::PermissionsExt, path::PathBuf};

const METAL_SERVER_NAME: &str = "sp1-gpu-server-metal";

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} must be set")))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        write!(s, "{b:02x}").unwrap();
        s
    })
}

fn hex_decode(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2), "odd hex length {}", hex.len());
    (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect()
}

/// Writes into `SP1_B4_CAPTURE`:
/// - `witness.json`: the gnark witness (SP1's `GnarkWitness` JSON) the server's CPU helper proved;
/// - `capture.txt`: `guest`, `input`, `vkey_hash` (`vk.bytes32()`), `public_values` (hex) and the
///   CPU proof's `public_input_<i>`, `encoded_proof`, `raw_proof`, `groth16_vkey_hash` (hex);
/// - `helper.sh`: the helper wrapper (`SP1_GROTH16_CPU_HELPER`), which copies the witness and runs
///   the server binary as its own CPU helper.
///
/// The proof is checked as V2 checks it (node verifier; seal accepted by `Groth16Verifier`).
#[test]
#[ignore = "needs the Metal sp1-gpu-server, the GPU, the Groth16 circuit and ~25 GB of memory"]
fn capture_a_real_wrap_witness() {
    let real_home = PathBuf::from(std::env::var_os("HOME").expect("HOME"));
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
    let server = env_path("SP1_V0_SERVER");
    assert!(server.is_file(), "SP1_V0_SERVER {} is not a file", server.display());
    let out = env_path("SP1_B4_CAPTURE");
    std::fs::create_dir_all(&out).unwrap();
    let witness = out.join("witness.json");
    let _ = std::fs::remove_file(&witness);

    let helper = out.join("helper.sh");
    let script = format!(
        "#!/bin/bash\n# B4: keep the witness, then prove as the server's own CPU helper.\nset -e\n\
         prev=\nfor a in \"$@\"; do\n  if [ \"$prev\" = --witness-json ]; then cp \"$a\" '{}'; fi\n  \
         prev=\"$a\"\ndone\nexec '{}' {} \"$@\"\n",
        witness.display(),
        server.display(),
        sp1_recursion_gnark_ffi_arg(),
    );
    std::fs::write(&helper, script).unwrap();
    std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).unwrap();

    let home = env_path("SP1_V0_HOME");
    let bin = home.join(".sp1").join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let installed = bin.join(METAL_SERVER_NAME);
    let _ = std::fs::remove_file(&installed);
    if std::fs::hard_link(&server, &installed).is_err() {
        std::fs::copy(&server, &installed).unwrap();
    }
    std::env::set_var("SP1_GROTH16_CIRCUIT_PATH", &circuits);
    std::env::set_var("HOME", &home);
    std::env::remove_var("SP1_GPU_SERVER_NAME");
    std::env::remove_var("SP1_METAL_HYBRID");
    std::env::set_var("SP1_GROTH16_CPU_HELPER", &helper);

    let guest = std::env::var("SP1_B4_GUEST").unwrap_or_else(|_| "zkop-mix-sp1-guest".into());
    let elf_dir = std::env::var_os("SP1_V0_ELF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| real_home.join("zkminer/fixtures/sp1/elf"));
    let elf = std::fs::read(elf_dir.join(&guest)).unwrap_or_else(|e| panic!("{guest}: {e}"));
    let input: u32 = std::env::var("SP1_B4_INPUT").map_or(200, |v| v.parse().unwrap());
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&input.to_le_bytes());

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let prover = CudaProver::new().await.expect("start and connect to the Metal server");
        let pk = prover.setup(Elf::Dynamic(elf.into())).await.expect("Setup");
        let proof = prover
            .prove_with_mode(&pk, stdin, SP1Context::default(), ProofMode::Groth16)
            .await
            .expect("ProveWithMode Groth16");
        SP1LightNode::new()
            .await
            .verify(pk.verifying_key(), &proof.proof)
            .expect("the Groth16 proof verifies");
        let SP1Proof::Groth16(g) = &proof.proof else { panic!("not a Groth16 proof") };
        let seal = [g.groth16_vkey_hash[..4].to_vec(), hex_decode(&g.encoded_proof)].concat();
        let vkey_hash = pk.verifying_key().bytes32();
        let public_values = proof.public_values.as_slice();
        Groth16Verifier::verify(&seal, public_values, &vkey_hash, &GROTH16_VK_BYTES)
            .expect("the on-chain-format seal is accepted");

        assert!(
            witness.is_file(),
            "the CPU helper wrapper kept no witness at {}",
            witness.display()
        );
        let mut text = format!(
            "guest={guest}\ninput={input}\nvkey_hash={vkey_hash}\npublic_values={}\n",
            hex(public_values)
        );
        for (i, v) in g.public_inputs.iter().enumerate() {
            writeln!(text, "public_input_{i}={v}").unwrap();
        }
        writeln!(text, "encoded_proof={}", g.encoded_proof).unwrap();
        writeln!(text, "raw_proof={}", g.raw_proof).unwrap();
        writeln!(text, "groth16_vkey_hash={}", hex(&g.groth16_vkey_hash)).unwrap();
        std::fs::write(out.join("capture.txt"), text).unwrap();
        eprintln!(
            "B4: captured {} ({} bytes) and capture.txt for {guest}({input}); seal of {} bytes \
             accepted",
            witness.display(),
            std::fs::metadata(&witness).unwrap().len(),
            seal.len()
        );
        drop(pk);
        drop(prover);
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    });
}

/// gnark-ffi's `CPU_HELPER_ARG` (this crate does not depend on gnark-ffi directly).
fn sp1_recursion_gnark_ffi_arg() -> &'static str {
    "--sp1-groth16-cpu-helper"
}
