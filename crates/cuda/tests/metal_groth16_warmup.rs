//! The Groth16 warm-up on a Mac (sp1-gpu docs/metal-port/PLAN.md V6): the Metal `sp1-gpu-server`
//! is its own Groth16 CPU helper, answers the warm-up's probe (`--sp1-groth16-cpu-helper --help`,
//! as zk-miner's `warmup.rs` asks it), and builds the stripped circuit with `--prepare` once, so
//! that no proof pays for it (~10 s on this Mac, reading the full circuit); a second `--prepare`
//! finds it built and returns at once.
//!
//! `#[ignore]`: it needs a built Metal server and the Groth16 circuit artifacts (7.8 GB, never
//! downloaded here), and building reads the full circuit (~14 GB). Run it under exclusive
//! `gpu-run --huge`, with
//!
//! ```text
//! SP1_V0_SERVER=<target>/release/sp1-gpu-server   # the Metal build
//! SP1_V6_R1CS_CACHE=<scratch dir>                  # the stripped circuit's cache root; emptied
//! SP1_GROTH16_CIRCUIT_PATH=~/.sp1/circuits/groth16 # optional; this is the default
//! cargo test --release -p sp1-cuda --test metal_groth16_warmup -- --ignored --nocapture
//! ```
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
    time::Instant,
};

/// What the helper's `--help` says about itself (zk-miner's `CPU_HELPER_ABOUT`).
const CPU_HELPER_ABOUT: &str = "Runs gnark's CPU Groth16 prover";
const MARKER: &str = ".sp1_r1cs_cache_complete";
const STRIPPED: &str = "groth16_circuit_stripped.bin";

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} must be set")))
}

fn build_dir() -> PathBuf {
    let circuits =
        std::env::var_os("SP1_GROTH16_CIRCUIT_PATH").map(PathBuf::from).unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".sp1/circuits/groth16")
        });
    let version = include_str!("../../../SP1_CIRCUIT_VERSION").trim();
    let dir = circuits.join(version);
    assert!(
        dir.join(".complete").is_file() && dir.join("groth16_circuit.bin").is_file(),
        "no installed Groth16 circuit artifacts at {}",
        dir.display()
    );
    dir
}

/// Runs the server as its helper under `/usr/bin/time -l`, with the stripped circuit cached
/// under `cache` and a private final-wrap queue. Returns the output and the process's peak
/// `phys_footprint` ("peak memory footprint").
fn helper(server: &Path, cache: &Path, args: &[&str]) -> (Output, Option<u64>) {
    let output = Command::new("/usr/bin/time")
        .arg("-l")
        .arg(server)
        .arg("--sp1-groth16-cpu-helper")
        .args(args)
        .env("SP1_GROTH16_R1CS_CACHE", cache)
        .env("SP1_GROTH16_QUEUE_DIR", cache.join("queue"))
        .env_remove("SP1_GROTH16_R1CS_CACHE_DISABLE")
        .env("RUST_LOG", "info")
        .output()
        .expect("run the server as its Groth16 helper");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let peak = stderr
        .lines()
        .find(|l| l.contains("peak memory footprint"))
        .and_then(|l| l.split_whitespace().next().and_then(|n| n.parse().ok()));
    (output, peak)
}

fn gib(bytes: Option<u64>) -> String {
    bytes.map_or("?".into(), |b| format!("{:.2} GiB ({b} B)", b as f64 / (1u64 << 30) as f64))
}

#[test]
#[ignore = "needs the Metal sp1-gpu-server, the Groth16 circuit and ~16 GB of memory"]
fn the_metal_server_prepares_the_stripped_circuit_once() {
    let server = env_path("SP1_V0_SERVER");
    assert!(server.is_file(), "SP1_V0_SERVER {} is not a file", server.display());
    let cache = env_path("SP1_V6_R1CS_CACHE");
    let build_dir = build_dir();
    let build = build_dir.to_str().unwrap();

    // The warm-up's probe.
    let (output, _) = helper(&server, &cache, &["--help"]);
    assert!(output.status.success(), "--help: {:?}", output.status);
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(help.contains(CPU_HELPER_ABOUT), "--help says: {help}");
    assert!(help.contains("--prepare"), "--help says: {help}");

    // A cold build, into an empty cache root.
    if cache.exists() {
        std::fs::remove_dir_all(&cache).unwrap();
    }
    std::fs::create_dir_all(&cache).unwrap();
    let t = Instant::now();
    let (output, peak) = helper(&server, &cache, &["--prepare", "--build-dir", build]);
    let cold = t.elapsed().as_secs_f64();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "--prepare: {:?}\n{stderr}", output.status);
    let entries: Vec<PathBuf> = std::fs::read_dir(&cache)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("sp1_groth16_r1cs_v1_"))
        .filter(|p| p.is_dir())
        .collect();
    assert_eq!(entries.len(), 1, "one stripped circuit under {}: {entries:?}", cache.display());
    let dir = &entries[0];
    assert!(dir.join(MARKER).is_file(), "no {MARKER} in {}", dir.display());
    let size = std::fs::metadata(dir.join(STRIPPED)).unwrap().len();
    let full = std::fs::metadata(build_dir.join("groth16_circuit.bin")).unwrap().len();
    assert!(size > 0 && size < full, "stripped {size} B, full {full} B");
    eprintln!(
        "V6: cold --prepare {cold:.2} s, peak phys_footprint {}, stripped circuit {size} B (full \
         {full} B) at {}",
        gib(peak),
        dir.display()
    );

    // Warm: nothing to build.
    let t = Instant::now();
    let (output, peak) = helper(&server, &cache, &["--prepare", "--build-dir", build]);
    let warm = t.elapsed().as_secs_f64();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "second --prepare: {:?}\n{stderr}", output.status);
    assert!(stderr.contains("the stripped circuit is ready"), "{stderr}");
    assert!(warm < 10.0, "a second --prepare took {warm:.2} s: it built again");
    eprintln!("V6: warm --prepare {warm:.2} s, peak phys_footprint {}", gib(peak));
}
