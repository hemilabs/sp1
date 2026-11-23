//! H3's W1 gate (docs/metal-port/PLAN.md section 6 "Gate W1→W2", E15): no backend comparison in
//! the sp1-gpu crates without an explicit Metal arm.
//!
//! A source scan of every `.rs` file under `sp1-gpu/crates/*/{src,tests,examples,benches}`. A
//! *site* is a code line (not a comment) that branches on the backend:
//! - `sys::BACKEND` (as `sp1_gpu_cudart::sys::BACKEND` or `sp1_gpu_sys::BACKEND`), or `BACKEND`
//!   inside `sys/src/lib.rs`;
//! - `is_hip_backend()`;
//! - `std::env::var("SP1_GPU_BACKEND")` read at run time;
//! - a `cfg`/`cfg!` naming `hip_backend` or `sycl_backend`.
//!
//! A site is armed when its own line names `metal_backend`, or when a comment citing
//! `Metal arm (docs/metal-port/PLAN.md H3` is at most [`BEFORE`] lines above it or [`AFTER`]
//! lines below it. The citation is where each site says what Metal does there. Not scanned: the
//! build scripts (`sys/build.rs`, `sys/build_metal.rs`, H0's backend selection), the Metal
//! backend itself (`sys/src/metal/`) and the Metal tests (`tests/metal_*.rs`).
//!
//! [`PENDING`] lists files whose sites another item arms; the test fails once such a file has no
//! unarmed site left, so that its entry is removed.
#![cfg(all(target_os = "macos", metal_backend))]

use std::{
    fs,
    path::{Path, PathBuf},
};

/// Lines above a site that the citation may be on.
const BEFORE: usize = 12;
/// Lines below a site that the citation may be on (a helper's `match` just below its call, or
/// the arm itself).
const AFTER: usize = 8;
const CITATION: &str = "Metal arm (docs/metal-port/PLAN.md H3";

/// Files (relative to `sp1-gpu/crates`) whose sites another item gives their Metal arms, with
/// that item. `builder.rs` is V1′'s (PLAN H3 row: "not `builder.rs`, owned by V1′"; E-W0-7).
const PENDING: &[(&str, &str)] = &[("prover_components/src/builder.rs", "V1′")];

fn crates_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The files to scan, relative to `sp1-gpu/crates`.
fn scanned_files() -> Vec<String> {
    let root = crates_dir();
    let mut files = Vec::new();
    let Ok(crates) = fs::read_dir(&root) else { panic!("cannot read {}", root.display()) };
    let mut crates: Vec<_> = crates.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    crates.sort();
    for krate in crates {
        for sub in ["src", "tests", "examples", "benches"] {
            rust_files(&krate.join(sub), &mut files);
        }
    }
    files
        .into_iter()
        .map(|p| p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/"))
        .filter(|rel| {
            !rel.starts_with("sys/src/metal/")
                && !Path::new(rel)
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("metal_"))
        })
        .collect()
}

/// Whether the code part of `line` (before a `//` comment) branches on the backend.
fn is_site(rel: &str, line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with("//") {
        return false;
    }
    let code = match trimmed.find("//") {
        Some(i) => &trimmed[..i],
        None => trimmed,
    };
    let names_backend_const = code.contains("sys::BACKEND")
        || (rel == "sys/src/lib.rs" && code.contains("BACKEND") && !code.contains("SP1_GPU"));
    let cfg_site = code.contains("cfg")
        && (code.contains("hip_backend") || code.contains("sycl_backend"))
        && !code.contains("is_hip_backend");
    names_backend_const
        || code.contains("is_hip_backend()")
        || code.contains("var(\"SP1_GPU_BACKEND\")")
        || cfg_site
}

struct Site {
    file: String,
    line: usize,
    text: String,
    armed: bool,
}

fn sites() -> Vec<Site> {
    let root = crates_dir();
    let mut out = Vec::new();
    for rel in scanned_files() {
        let text = fs::read_to_string(root.join(&rel)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            if !is_site(&rel, line) {
                continue;
            }
            let lo = i.saturating_sub(BEFORE);
            let hi = (i + AFTER).min(lines.len() - 1);
            let armed = line.contains("metal_backend")
                || lines[lo..=hi].iter().any(|l| l.contains(CITATION));
            out.push(Site { file: rel.clone(), line: i + 1, text: line.trim().into(), armed });
        }
    }
    out
}

#[test]
fn every_backend_comparison_has_an_explicit_metal_arm() {
    let sites = sites();
    let mut report = String::new();
    for site in &sites {
        let pending = PENDING.iter().find(|(f, _)| *f == site.file);
        let status = match (site.armed, pending) {
            (true, _) => "armed".to_string(),
            (false, Some((_, item))) => format!("pending {item}"),
            (false, None) => "MISSING".to_string(),
        };
        report.push_str(&format!("{status:>12}  {}:{}  {}\n", site.file, site.line, site.text));
    }
    println!("{report}");
    let armed = sites.iter().filter(|s| s.armed).count();
    println!("{} sites, {armed} armed", sites.len());

    let missing: Vec<_> = sites
        .iter()
        .filter(|s| !s.armed && !PENDING.iter().any(|(f, _)| *f == s.file))
        .map(|s| format!("{}:{}", s.file, s.line))
        .collect();
    assert!(
        missing.is_empty(),
        "backend comparisons without a `{CITATION}` Metal arm: {missing:?}"
    );

    for (file, item) in PENDING {
        let open = sites.iter().any(|s| s.file == *file && !s.armed);
        assert!(open, "{file} has no unarmed site left ({item} armed it): remove it from PENDING");
    }
}

/// The scan finds the sites PLAN E15 names, so a change in how they are written cannot make the
/// gate pass by not seeing them.
#[test]
fn the_scan_finds_the_known_sites() {
    let sites = sites();
    for (file, needle) in [
        ("zerocheck/src/prover.rs", "tuned_defaults_for(sp1_gpu_cudart::sys::BACKEND)"),
        ("zerocheck/src/prover.rs", "match sp1_gpu_cudart::sys::BACKEND"),
        ("logup_gkr/src/sumcheck.rs", "sys::BACKEND == \"hip\""),
        ("merkle_tree/src/single_layer.rs", "sys::BACKEND"),
        ("server/src/main.rs", "sys::BACKEND"),
        ("prover_components/src/builder.rs", "sys::BACKEND"),
        ("plonk/src/g1.rs", "is_hip_backend()"),
        ("groth16/src/prover.rs", "SP1_GPU_BACKEND"),
        ("sys/src/lib.rs", "cfg!(hip_backend)"),
        ("sys/tests/free_live_blocks.rs", "cfg"),
    ] {
        assert!(
            sites.iter().any(|s| s.file == file && s.text.contains(needle)),
            "no site `{needle}` found in {file}"
        );
    }
    // Comments are not sites; a `metal_backend` cfg is armed by itself.
    assert!(!is_site("x.rs", "    // if sp1_gpu_cudart::sys::BACKEND == \"hip\""));
    assert!(is_site("x.rs", "    if sp1_gpu_cudart::sys::BACKEND == \"hip\" { // hip"));
    assert!(is_site("x.rs", "#[cfg(hip_backend)]"));
    assert!(!is_site("x.rs", "use slop_alloc::GLOBAL_CPU_BACKEND;"));
}
