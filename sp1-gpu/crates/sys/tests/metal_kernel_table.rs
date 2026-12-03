//! H2: the Metal getter table (`src/metal/kernels.rs`, generated `src/metal/kernels/table.rs`) and
//! the C-ABI coverage audit (PLAN sections 3.1 and 3.2).
//!
//! * `table_is_current` is the golden test: the checked-in table equals what
//!   `sp1-gpu/tools/metal/gen_kernel_table.py` generates from the getter declarations and the MSL
//!   sources.
//! * `abi_coverage` runs the generator's `--coverage` audit. With `SP1_METAL_ABI_STRICT=1` (the
//!   W1 -> W2 gate) every required symbol must be exported by the Metal backend; without it, the
//!   symbols that Wave 1 items still owe are listed and allowed.
//! * `metallib_matches_the_table` loads the embedded metallib on the GPU (run it under
//!   `gpu-run --light`).
//!
//! The generator needs `python3` (Command Line Tools ship one); `SP1_PYTHON` overrides it.
#![cfg(all(target_os = "macos", metal_backend))]

use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;

use sp1_gpu_sys::metal::kernels::{
    declared_getter_pointers, kernel_by_name, kernel_desc, kernel_id, launchable_kernel,
    ported_kernels, ArgKind, KernelStatus, KernelUsage, KERNELS, KERNEL_COUNT, KERNEL_PTR_TAG,
};
use sp1_gpu_sys::metal::METALLIB;
use sp1_gpu_sys::runtime::KernelPtr;

fn tool_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/metal")
}

fn python(args: &[&str]) -> (bool, String) {
    let python = std::env::var("SP1_PYTHON").unwrap_or_else(|_| "python3".into());
    let out = Command::new(&python)
        .arg("-I")
        .args(args)
        .current_dir(tool_dir())
        .output()
        .unwrap_or_else(|e| panic!("cannot run {python}: {e} (set SP1_PYTHON)"));
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

#[test]
fn table_is_current() {
    let (ok, out) = python(&["gen_kernel_table.py", "--check"]);
    assert!(ok, "{out}");
}

#[test]
fn generator_self_tests() {
    let (ok, out) = python(&["test_gen_kernel_table.py"]);
    assert!(ok, "{out}");
}

#[test]
fn abi_coverage() {
    let strict = std::env::var("SP1_METAL_ABI_STRICT").is_ok_and(|v| v == "1");
    let mut args = vec!["gen_kernel_table.py", "--coverage"];
    if strict {
        args.push("--strict");
    }
    let (ok, out) = python(&args);
    println!("{out}");
    assert!(ok, "{out}");
    // The counts are part of the audit; check the summary lines too.
    for line in [
        "getters_declared: 282",
        "getters_live: 186",
        "runtime_fns: 49",
        "runtime_statics: 4",
        "entry_points: 10",
        "off_path_entry_points: 42",
    ] {
        assert!(out.contains(line), "missing `{line}` in:\n{out}");
    }
}

#[test]
fn every_declared_getter_returns_its_own_entry() {
    let pointers = declared_getter_pointers();
    assert_eq!(pointers.len(), KERNEL_COUNT);
    for (id, ptr) in &pointers {
        let name = KERNELS[*id].name;
        assert_eq!(kernel_id(ptr), Some(*id), "{name}");
        assert!(std::ptr::eq(kernel_desc(ptr).unwrap(), &KERNELS[*id]), "{name}");
        assert_eq!(kernel_by_name(name).map(|(i, _)| i), Some(*id));
    }
    // Spot check one getter by its declaration path and value.
    // SAFETY: a Metal getter only computes a constant.
    let ptr = unsafe { sp1_gpu_sys::algebra::add_koala_bear_kernel() };
    assert_eq!(kernel_desc(&ptr).unwrap().name, "add_koala_bear_kernel");
    assert_eq!(ptr.0 as usize & !0xFFFF_FFFF, KERNEL_PTR_TAG);
}

#[test]
fn table_is_sorted_and_counts_match_the_plan() {
    assert!(KERNELS.windows(2).all(|w| w[0].name < w[1].name));
    // PLAN section 3.2 says 272/175; 5 of P0's 272 are in commented-out extern blocks
    // (`sys/src/logup_gkr.rs`), so 267 are declared in compiled code (see notes/H2.md).
    // X2 added the two Metal-only deterministic-grind getters (269 declared); live is 175 after
    // T3's test_cut fix plus those two (177; notes/X2.md). X5 adds four test-only transcript-replay
    // getters (273 declared, live unchanged; notes/X5.md). O6 adds the Metal-only FRI codeword fold
    // (274 declared, 178 live) and, in its fix round 1, three query-window kernels (277 declared,
    // 181 live; notes/O6.md). W7 O5 adds the Metal-only LogUp-GKR interactions-rounds kernel (278
    // declared, 182 live; notes/O5.md). The rebase onto hemilabs/sp1 02d758e20 adds upstream's two
    // factored jagged two-round kernels (ported) and two wave-uniform `v8` zerocheck kernels
    // (unported): 282 declared, 186 live (notes/REBASE-02d758e20.md).
    assert_eq!(KERNEL_COUNT, 282);
    assert_eq!(KERNELS.iter().filter(|k| k.usage == KernelUsage::Live).count(), 186);
    let live_unported = KERNELS
        .iter()
        .filter(|k| k.usage == KernelUsage::Live && k.status == KernelStatus::Unported)
        .count();
    println!("{} ported, {live_unported} live getters unported", ported_kernels().count());
}

#[test]
fn ported_entries_respect_the_metal_limits() {
    for (_, k) in ported_kernels() {
        assert!(k.max_tg > 0 && k.max_tg <= 1024, "{}", k.name);
        assert!(k.static_tg_bytes <= 32 * 1024, "{}", k.name);
        assert!(!k.simd32 || k.max_tg % 32 == 0, "{}", k.name);
        let params: usize = k.args.iter().map(|a| a.size().next_multiple_of(a.align())).sum();
        assert!(params <= 4096, "{}: parameters exceed the 4 KB setBytes limit", k.name);
    }
    for k in KERNELS.iter().filter(|k| k.status == KernelStatus::Unported) {
        assert!(k.args.is_empty() && k.max_tg == 0 && k.static_tg_bytes == 0, "{}", k.name);
    }
}

#[test]
fn foreign_pointers_are_not_kernels() {
    for raw in [0usize, 1, 0x1000, KERNEL_PTR_TAG | KERNEL_COUNT, (KERNEL_PTR_TAG << 1) | 3] {
        assert!(kernel_desc(&KernelPtr(raw as *const c_void)).is_none(), "{raw:#x}");
    }
    assert!(kernel_by_name("no_such_kernel").is_none());
}

#[test]
#[should_panic(expected = "which no sp1-gpu-sys getter returned")]
fn launching_a_foreign_pointer_panics() {
    launchable_kernel(&KernelPtr(0x1234 as *const c_void));
}

#[test]
fn launching_an_unported_kernel_panics_with_its_name() {
    let unported: Vec<_> = declared_getter_pointers()
        .into_iter()
        .filter(|(id, _)| KERNELS[*id].status == KernelStatus::Unported)
        .collect();
    assert!(!unported.is_empty() || ported_kernels().count() == KERNEL_COUNT);
    for (id, ptr) in unported.into_iter().take(3) {
        let name = KERNELS[id].name;
        let err = std::panic::catch_unwind(|| launchable_kernel(&ptr)).unwrap_err();
        let msg = err.downcast_ref::<String>().expect("panic message");
        assert!(msg.contains(&format!("`{name}`")) && msg.contains("not ported"), "{msg}");
    }
}

#[test]
fn arg_kinds_have_c_layouts() {
    assert_eq!((ArgKind::Ptr.size(), ArgKind::Ptr.align()), (8, 8));
    assert_eq!((ArgKind::Ext.size(), ArgKind::Ext.align()), (16, 4));
    assert_eq!((ArgKind::Bool.size(), ArgKind::Felt.size(), ArgKind::U16.align()), (1, 4, 2));
    assert_eq!(ArgKind::Bytes { size: 24, align: 8, ptrs: true }.align(), 8);
    assert_eq!(ArgKind::Bytes { size: 12, align: 4, ptrs: false }.size(), 12);
}

/// The embedded library agrees with the table: every ported kernel is in it, builds a pipeline,
/// has the static threadgroup memory its annotation states and a thread limit no higher than the
/// table's `max_tg`; no unported getter's name is in
/// it (that would mean the table is stale). GPU: run under `gpu-run --light`.
#[test]
fn metallib_matches_the_table() {
    let device = metal::Device::system_default().expect("no Metal device");
    let library = device.new_library_with_data(METALLIB).expect("embedded metallib does not load");
    let names = library.function_names();
    for k in KERNELS.iter() {
        let present = names.iter().any(|n| n == k.name);
        match k.status {
            KernelStatus::Unported => {
                assert!(!present, "{} is in the metallib but the table says Unported", k.name)
            }
            KernelStatus::Ported => {
                assert!(present, "{} is Ported but not in the metallib", k.name);
                let function = library.get_function(k.name, None).unwrap();
                let pso = device
                    .new_compute_pipeline_state_with_function(&function)
                    .unwrap_or_else(|e| panic!("{}: {e}", k.name));
                assert_eq!(
                    pso.static_threadgroup_memory_length(),
                    u64::from(k.static_tg_bytes),
                    "{}: static threadgroup memory differs from its annotation",
                    k.name
                );
                // The table's limit is the kernel's attribute (or 1024); the compiler may lower
                // the PSO's limit further (register pressure), never raise it.
                assert!(
                    pso.max_total_threads_per_threadgroup() <= u64::from(k.max_tg),
                    "{}: PSO maxTotalThreadsPerThreadgroup {} exceeds the table's max_tg {}",
                    k.name,
                    pso.max_total_threads_per_threadgroup(),
                    k.max_tg
                );
            }
        }
    }
}
