//! T1: the runtime half of `metal_audit` (PLAN 4.5, 4.8 and risk 13). `tools/metal/metal_audit.py`
//! sizes threadgroup memory from the IR; this test asks Metal itself. For every kernel of the
//! embedded `sp1_gpu.metallib` (and of each library in `SP1_AUDIT_METALLIBS`, a `:`-separated list,
//! e.g. the -O0/-Oz variants from `tools/metal/build_variant.sh`) it creates the pipeline and checks:
//! - `staticThreadgroupMemoryLength` <= 32,768 bytes;
//! - for a ported getter, the table's `static_tg_bytes` (H2's `tg=` annotation) is at least the
//!   pipeline's, because the launch check adds dynamic memory to the table value;
//! - for a `simd32` getter, `threadExecutionWidth` is 32;
//! - every ported getter has a kernel in the library.
//!
//! The pipeline's `maxTotalThreadsPerThreadgroup` is printed next to the table's `max_tg`: it can
//! be lower for register-heavy kernels, which the launch check enforces (PLAN 3.1), so a lower value
//! is reported, not failed. Run under `gpu-run --light`.
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;

use std::path::{Path, PathBuf};

use build_metal::{MacosMin, MetalBuild, MetalToolchain};
use metal::{Device, Library};
use sp1_gpu_sys::metal::{
    kernels::{KernelStatus, KERNELS},
    METALLIB, METAL_MACOS_MIN,
};

const TG_LIMIT: u64 = 32 * 1024;

fn audit(device: &Device, label: &str, lib: &Library) -> Vec<String> {
    let mut names = lib.function_names();
    names.sort();
    audit_names(device, label, lib, &names)
}

fn audit_names(device: &Device, label: &str, lib: &Library, names: &[String]) -> Vec<String> {
    let mut bad = Vec::new();
    assert!(!names.is_empty(), "{label}: no functions");
    println!("{label}: {} kernels", names.len());
    println!(
        "{:<44} {:>7} {:>6} {:>7} {:>6} {:>6}",
        "kernel", "tg", "table", "maxthr", "max_tg", "width"
    );
    for name in names {
        let f = lib.get_function(name, None).unwrap_or_else(|e| panic!("{label} {name}: {e}"));
        let pso = match device.new_compute_pipeline_state_with_function(&f) {
            Ok(p) => p,
            Err(e) => {
                bad.push(format!("{label} {name}: no pipeline: {e}"));
                continue;
            }
        };
        let tg = pso.static_threadgroup_memory_length();
        let width = pso.thread_execution_width();
        let max = pso.max_total_threads_per_threadgroup();
        let desc = KERNELS.iter().find(|d| d.name == name && d.status != KernelStatus::Unported);
        println!(
            "{name:<44} {tg:>7} {:>6} {max:>7} {:>6} {width:>6}",
            desc.map_or("-".into(), |d| d.static_tg_bytes.to_string()),
            desc.map_or("-".into(), |d| d.max_tg.to_string())
        );
        if tg > TG_LIMIT {
            bad.push(format!("{label} {name}: static threadgroup memory {tg} > {TG_LIMIT}"));
        }
        if let Some(d) = desc {
            if u64::from(d.static_tg_bytes) < tg {
                bad.push(format!(
                    "{label} {name}: table static_tg_bytes {} < the pipeline's {tg}",
                    d.static_tg_bytes
                ));
            }
            if d.simd32 && width != 32 {
                bad.push(format!("{label} {name}: simd32 kernel with execution width {width}"));
            }
            if max < u64::from(d.max_tg) {
                println!(
                    "  note: {name}: pipeline limit {max} < table max_tg {} (launch check)",
                    d.max_tg
                );
            }
        }
    }
    bad
}

#[test]
fn pipelines_respect_threadgroup_limits() {
    let device = Device::system_default().expect("no Metal device");
    let lib = device.new_library_with_data(METALLIB).expect("embedded metallib");
    let mut bad = audit(&device, "sp1_gpu.metallib", &lib);
    let names = lib.function_names();
    for d in KERNELS.iter().filter(|d| d.status != KernelStatus::Unported) {
        if !names.iter().any(|n| n == d.name) {
            bad.push(format!("ported getter {} has no kernel in sp1_gpu.metallib", d.name));
        }
    }
    if let Some(list) = std::env::var_os("SP1_AUDIT_METALLIBS") {
        for path in std::env::split_paths(&list) {
            let lib = device
                .new_library_with_file(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            bad.extend(audit(&device, &path.display().to_string(), &lib));
        }
    }
    assert!(bad.is_empty(), "metal_audit (pipelines):\n  {}", bad.join("\n  "));
}

/// Positive control: `tools/metal/controls/ctl_audit.metal`'s `t1_audit_tg` has 33,792 bytes of
/// static threadgroup memory. The pipeline audit must flag it (Metal either refuses the pipeline or
/// reports the size). `t1_audit_simd` (1,024 bytes) must pass. No other control gets a pipeline:
/// `t1_i128` would crash the compiler service (PLAN 4.6).
#[test]
fn oversized_threadgroup_control_is_flagged() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
    let toolchain = MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain");
    let build = MetalBuild {
        crate_dir: crate_dir.clone(),
        kernels_dir: crate_dir.join("../../tools/metal/controls"),
        include_dirs: vec![crate_dir.join("metal/include")],
        out_dir: Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_audit_controls"),
        cache_dir: None,
        macos_min: MacosMin::parse(Some(METAL_MACOS_MIN)).unwrap(),
        debug_sources: false,
        jobs: Some(2),
    };
    let built = build.build(&toolchain).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "controls library {} ({:?}, key {}, {} inputs, record {})",
        built.metallib.display(),
        built.origin,
        built.key,
        built.inputs.len(),
        built.buildinfo.display()
    );
    let device = Device::system_default().expect("no Metal device");
    let lib = device.new_library_with_file(&built.metallib).unwrap();
    let bad = audit_names(&device, "controls", &lib, &["t1_audit_tg".to_string()]);
    println!("{bad:?}");
    assert_eq!(bad.len(), 1, "{bad:?}");
    assert!(bad[0].contains("t1_audit_tg"), "{bad:?}");
    assert!(audit_names(&device, "controls", &lib, &["t1_audit_simd".to_string()]).is_empty());
}

/// `tools/metal/metal_aot/build_archive.py` output is accepted by H1d's loader (PLAN 3.6, O8's
/// skeleton check): with `SP1_T1_AOT_DIR` holding an archive of the embedded library for this GPU
/// and OS, `sp1_h0_smoke` loads from the archive, not from a compile. Ignored without the variable
/// (the archive has to be built for this exact library first; see the tool's docs).
#[test]
#[ignore = "needs SP1_T1_AOT_DIR from build_archive.py"]
fn aot_archive_from_build_archive_py_is_hit() {
    use sp1_gpu_sys::metal::{info, pso};
    let dir = PathBuf::from(std::env::var_os("SP1_T1_AOT_DIR").expect("SP1_T1_AOT_DIR"));
    let device = info::device().expect("no Metal device");
    let cache = pso::PsoCache::new(device, METALLIB, Some(&dir)).unwrap();
    println!("{:?}", cache.archive_report());
    let p = cache.get("sp1_h0_smoke").unwrap();
    println!("sp1_h0_smoke: {:?} in {:?}; {:?}", p.source, p.create_time, cache.stats());
    assert_eq!(p.source, pso::PsoSource::Archive, "{:?}", cache.archive_report());
}
