//! H1d: the Metal runtime's status statics and default stream, the device-info and profiling
//! runtime functions, the 7 non-getter entry points, and the PSO cache with its prewarm and
//! offline binary-archive loader (fail on miss, checksum before Metal opens a file).
//!
//! Every exported symbol is reached through the `extern` declarations of `runtime.rs`, `dft.rs`
//! and `kernels.rs`, as the crates above `sys` reach them, so these tests also prove the symbols
//! link. Run under `gpu-run --light` (a few KiB of GPU memory and the smoke kernel's PSO).
#![cfg(all(target_os = "macos", metal_backend))]

use std::{
    ffi::{c_char, CStr},
    path::{Path, PathBuf},
    sync::Arc,
};

use metal::{
    BinaryArchiveDescriptor, ComputePipelineDescriptor, Device, MTLResourceOptions, MTLSize,
};
use sp1_gpu_sys::{
    metal::{
        entry, info,
        pso::{
            self, archive_checksum, archive_file_name, file_url, os_keys_for, parallel_digest,
            PsoCache, PsoSource,
        },
        status, METALLIB,
    },
    runtime::{self, CudaRustError, CudaStreamHandle},
};
use sp1_primitives::SP1Field;

const SMOKE: &str = "sp1_h0_smoke";

fn device() -> &'static Device {
    info::device().expect("no Metal device")
}

/// A fresh directory under cargo's per-target temporary directory (inside `target/`).
fn scratch_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_h1d").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs the smoke kernel's `pipeline` over 1,000 outputs and checks them (as H0's test does).
fn run_smoke(pipeline: &metal::ComputePipelineStateRef, seed: u32) {
    const N: u32 = 1000;
    let out = device().new_buffer(1024 * 4, MTLResourceOptions::StorageModeShared);
    let queue = device().new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(&out), 0);
    enc.set_bytes(1, 4, (&N as *const u32).cast());
    enc.set_bytes(2, 4, (&seed as *const u32).cast());
    enc.dispatch_thread_groups(MTLSize::new(N.div_ceil(64) as u64, 1, 1), MTLSize::new(64, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);
    // SAFETY: the command buffer has completed; the buffer is shared and 1,024 u32 long.
    let host = unsafe { std::slice::from_raw_parts(out.contents() as *const u32, N as usize) };
    for (i, &v) in host.iter().enumerate() {
        assert_eq!(v, (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed), "slot {i}");
    }
}

fn message(e: CudaRustError) -> String {
    // SAFETY: errors of the Metal runtime carry a static NUL-terminated message.
    unsafe { CStr::from_ptr(e.message) }.to_string_lossy().into_owned()
}

// ---------------------------------------------------------------------------------------------
// Statics and errors (E-W0-6)
// ---------------------------------------------------------------------------------------------

#[test]
fn status_statics_use_the_sycl_encoding() {
    // SAFETY: immutable statics exported by the Metal runtime.
    unsafe {
        assert!(runtime::CUDA_SUCCESS_CSL.message.is_null());
        assert_eq!(runtime::CUDA_OUT_OF_MEMORY.message as usize, 1);
        assert_eq!(runtime::CUDA_ERROR_NOT_READY_SLOP.message as usize, 2);
        assert!(runtime::DEFAULT_STREAM.0.is_null());
        assert!(runtime::CUDA_SUCCESS_CSL == status::SUCCESS);
        assert!(runtime::CUDA_OUT_OF_MEMORY == status::OUT_OF_MEMORY);
        assert!(runtime::CUDA_ERROR_NOT_READY_SLOP == status::NOT_READY);
    }
}

#[test]
fn errors_are_interned_messages() {
    let a = status::error("H1d test: something failed");
    let b = status::error(String::from("H1d test: something failed"));
    assert!(a == b, "the same message is stored once");
    assert_eq!(message(a), "H1d test: something failed");
    // SAFETY: made by `error` or the sentinels.
    unsafe {
        assert_eq!(status::message(a), Some("H1d test: something failed"));
        assert_eq!(status::message(status::SUCCESS), None);
        assert_eq!(status::message(status::OUT_OF_MEMORY), None);
        assert_eq!(status::message(status::NOT_READY), None);
    }
    let c = status::error("H1d test: another");
    assert!(a != c);
    for e in [a, c, status::error(""), status::error("nul\0inside")] {
        assert!(e.message as usize > 2, "never a sentinel");
    }
    assert_eq!(message(status::error("")), "Metal error");
    assert_eq!(message(status::error("nul\0inside")), "nul?inside");
}

// ---------------------------------------------------------------------------------------------
// Device info and profiling (the 9 runtime functions of H1d)
// ---------------------------------------------------------------------------------------------

#[test]
fn device_name_is_the_metal_device_name() {
    let mut buf = [0x55u8; 256];
    // SAFETY: 256 writable bytes.
    let e = unsafe { runtime::cuda_get_device_name(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
    assert!(e == status::SUCCESS);
    let name = CStr::from_bytes_until_nul(&buf).unwrap().to_str().unwrap();
    assert_eq!(name, device().name());
    assert_eq!(Some(name), info::device_name());
    assert!(name.starts_with("Apple"), "{name}");

    // snprintf semantics: cut to len - 1 bytes plus the NUL, nothing past it.
    let mut small = [0x55u8; 8];
    // SAFETY: 4 of the 8 bytes are offered.
    let e = unsafe { runtime::cuda_get_device_name(small.as_mut_ptr().cast::<c_char>(), 4) };
    assert!(e == status::SUCCESS);
    assert_eq!(&small[..4], &[name.as_bytes()[0], name.as_bytes()[1], name.as_bytes()[2], 0]);
    assert_eq!(&small[4..], &[0x55; 4]);

    // len 0 writes nothing, even through a null pointer.
    // SAFETY: nothing is written for len 0.
    let e = unsafe { runtime::cuda_get_device_name(std::ptr::null_mut(), 0) };
    assert!(e == status::SUCCESS);
    // SAFETY: a null buffer with len > 0 is refused, not written.
    let e = unsafe { runtime::cuda_get_device_name(std::ptr::null_mut(), 16) };
    assert!(message(e).contains("null buffer"));
}

#[test]
fn sm_count_is_the_gpu_core_count() {
    let mut count = -1i32;
    // SAFETY: a writable i32.
    let e = unsafe { runtime::cuda_sm_count(&mut count) };
    assert!(e == status::SUCCESS, "{}", message(e));
    assert!(count > 0);
    assert_eq!(Some(count as u32), info::gpu_core_count());
    assert_eq!(info::gpu_core_count_uncached(), info::gpu_core_count());
    // Cross-check with `ioreg`, the registry System Information reads.
    let ioreg = std::process::Command::new("/usr/sbin/ioreg")
        .args(["-r", "-c", "AGXAccelerator", "-d", "1"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&ioreg.stdout);
    let from_ioreg = text
        .lines()
        .find_map(|l| l.split("\"gpu-core-count\" = ").nth(1))
        .map(|v| v.trim().parse::<i32>().unwrap());
    assert_eq!(from_ioreg, Some(count), "{text}");
    // SAFETY: a null pointer is refused, not written.
    let e = unsafe { runtime::cuda_sm_count(std::ptr::null_mut()) };
    assert!(message(e).contains("null pointer"));
    eprintln!("GPU: {} with {count} cores", device().name());
}

#[test]
fn hip_and_windows_queries_are_zero() {
    // SAFETY: these take nothing.
    unsafe {
        assert_eq!(runtime::sp1_hip_wave64(), 0);
        assert_eq!(runtime::sp1_hip_arena_bytes(), 0);
        assert_eq!(runtime::sp1_hip_arena_scatters(), 0);
        assert_eq!(runtime::sp1_video_memory_budget(), 0);
    }
}

static FLUSHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn count_flush() {
    FLUSHES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

#[test]
fn profile_flush_calls_the_hook_and_nvtx_is_a_no_op() {
    // SAFETY: no hook yet in this test's view, or ours; either way the call is defined.
    unsafe { runtime::sp1_profile_flush() };
    info::set_profile_flush_hook(count_flush).expect("first hook");
    assert!(info::set_profile_flush_hook(count_flush).is_err(), "only one hook");
    let before = FLUSHES.load(std::sync::atomic::Ordering::SeqCst);
    // SAFETY: calls the hook.
    unsafe { runtime::sp1_profile_flush() };
    assert_eq!(FLUSHES.load(std::sync::atomic::Ordering::SeqCst), before + 1);

    let name = c"h1d-range";
    // SAFETY: a NUL-terminated name; the id is opaque.
    let id = unsafe { runtime::nvtx_range_start(name.as_ptr()) };
    assert!(format!("{id:?}").contains('0'));
    // SAFETY: ends the range just started.
    unsafe { runtime::nvtx_range_end(id) };
}

#[test]
fn os_and_architecture_are_known() {
    let arch = info::gpu_architecture().expect("MTLDevice.architecture");
    assert!(arch.starts_with("applegpu_"), "{arch}");
    let build = info::os_build().expect("ProductBuildVersion");
    let version = info::os_version().expect("ProductVersion");
    let keys = pso::os_keys();
    assert_eq!(keys[0], format!("os{build}"));
    assert_eq!(keys[1], format!("macos{}", version.split('.').next().unwrap()));
    eprintln!("arch {arch}, OS {version} ({build}), keys {keys:?}");
}

// ---------------------------------------------------------------------------------------------
// The 7 non-getter entry points (E5)
// ---------------------------------------------------------------------------------------------

#[test]
fn policy_entry_points_have_the_plan_values() {
    // SAFETY: these take nothing.
    unsafe {
        assert_eq!(sp1_gpu_sys::kernels::zerocheck_coop_smem_cap(), 32 * 1024);
        assert_eq!(sp1_gpu_sys::kernels::jagged_fold_metadata_section_size(), 512);
        assert_eq!(sp1_gpu_sys::kernels::jagged_fold_metadata_block_dim(), 256);
        // O2: device rounds by default on the validated GPUs only (PLAN rule P5). The expected
        // value is spelled out here, not taken from `select_logup_gkr_device_rounds`, so a wrong
        // default on this machine fails.
        let name = sp1_gpu_sys::metal::info::device_name().unwrap_or("");
        let env = std::env::var(entry::LOGUP_GKR_DEVICE_ROUNDS_ENV).ok();
        let want = expected_device_rounds(env.as_deref(), name);
        assert_eq!(sp1_gpu_sys::kernels::logup_gkr_device_rounds(), want, "{name:?} {env:?}");
        if env.is_none() && name == "Apple M5 Max" {
            assert_eq!(want, 1, "the validated M5 Max defaults to device rounds");
        }
    }
    assert_eq!(entry::ZEROCHECK_COOP_SMEM_CAP, 32 * 1024);
}

/// The O2 default written out independently of `entry`: device rounds on the M5 Max (E-W6b-11),
/// host rounds elsewhere, `1` / `0` override, anything else host rounds.
fn expected_device_rounds(env: Option<&str>, name: &str) -> u32 {
    match env.map(str::trim) {
        Some("1") => 1,
        None | Some("") | Some("auto") => u32::from(
            name.starts_with("Apple M5 Max") && !name.split_whitespace().any(|w| w == "Ultra"),
        ),
        _ => 0,
    }
}

/// O2: LogUp-GKR device rounds are the default only on [`entry::DEVICE_ROUNDS_VERIFIED_CHIPS`]
/// (the M5 Max, owner decision E-W6b-11; `Ultra` parts are left out, [`entry::DEVICE_ROUNDS_UNVERIFIED_MARKERS`]),
/// host rounds on every other GPU and without one;
/// `SP1_METAL_GKR_DEVICE_ROUNDS` overrides both ways; an unknown value is an error.
#[test]
fn logup_gkr_device_rounds_default_follows_the_verified_chips() {
    let select = entry::select_logup_gkr_device_rounds;
    for name in ["Apple M5 Max"] {
        for value in [None, Some(""), Some("auto"), Some(" auto ")] {
            assert_eq!(select(value, name), Ok(1), "{name} {value:?}");
        }
        assert_eq!(select(Some("0"), name), Ok(0));
        assert_eq!(select(Some("1"), name), Ok(1));
    }
    for name in [
        "Apple M5",
        "Apple M5 Pro",
        "Apple M1",
        "Apple M2 Max",
        "Apple M3 Pro",
        "Apple M4",
        "Apple M4 Max",
        "Apple M2 Ultra",
        "Apple M5 Ultra",
        "",
        "AMD",
    ] {
        for value in [None, Some(""), Some("auto")] {
            assert_eq!(select(value, name), Ok(0), "{name} {value:?}");
        }
        assert_eq!(select(Some("0"), name), Ok(0));
        assert_eq!(select(Some("1"), name), Ok(1), "the override enables them on {name:?}");
    }
    for bad in ["true", "yes", "2", "device"] {
        let e = select(Some(bad), "Apple M5 Max").unwrap_err();
        assert!(e.contains("SP1_METAL_GKR_DEVICE_ROUNDS") && e.contains("auto"), "{e}");
    }
    assert_eq!(entry::DEVICE_ROUNDS_VERIFIED_CHIPS, &["Apple M5 Max"]);
    assert_eq!(entry::DEVICE_ROUNDS_UNVERIFIED_MARKERS, &["Ultra"]);
    for name in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M5 Ultra", "Apple M1", ""] {
        for value in [None, Some("auto"), Some("0"), Some("1"), Some("x")] {
            let got = select(value, name).unwrap_or(0);
            assert_eq!(got, expected_device_rounds(value, name), "{name} {value:?}");
        }
    }
}

#[test]
fn dft_entry_points_are_defined() {
    // SAFETY: the init calls take a stream handle; on Metal they build the NTT's tables (X3).
    unsafe {
        assert!(sp1_gpu_sys::dft::dft_init_default_stream() == status::SUCCESS);
        assert!(
            sp1_gpu_sys::dft::dft_init_twiddles(20, CudaStreamHandle(std::ptr::null_mut()))
                == status::SUCCESS
        );
        assert!(sp1_gpu_sys::dft::sppark_init(runtime::DEFAULT_STREAM) == status::SUCCESS);
    }
    let shift = SP1Field::default();
    let null = std::ptr::null_mut();
    // SAFETY: an empty domain reads and writes nothing.
    let empty = unsafe {
        sp1_gpu_sys::dft::batch_coset_dft(
            null,
            null,
            0,
            1,
            shift,
            1,
            false,
            runtime::DEFAULT_STREAM,
        )
    };
    assert!(empty == status::SUCCESS);
    // SAFETY: a null pointer is refused before anything is read (tests/metal_ntt.rs covers the
    // transforms themselves).
    let e = unsafe {
        sp1_gpu_sys::dft::batch_coset_dft(null, null, 4, 1, shift, 1, true, runtime::DEFAULT_STREAM)
    };
    assert!(e != status::SUCCESS && e.message as usize > 2);
    assert!(message(e).contains("null"), "{}", message(e));
}

// ---------------------------------------------------------------------------------------------
// PSO cache
// ---------------------------------------------------------------------------------------------

#[test]
fn global_cache_creates_each_pso_once_and_it_runs() {
    let cache = pso::global().expect("global cache");
    let a = cache.get(SMOKE).unwrap();
    let b = cache.get(SMOKE).unwrap();
    assert!(Arc::ptr_eq(&a, &b), "one PSO per kernel");
    assert!(cache.cached(SMOKE).is_some_and(|c| Arc::ptr_eq(&c, &a)));
    assert_eq!(a.name, SMOKE);
    assert_eq!(a.thread_execution_width, 32);
    assert!(
        a.max_total_threads_per_threadgroup >= 64 && a.max_total_threads_per_threadgroup <= 1024
    );
    assert_eq!(a.static_threadgroup_memory_length, 0);
    run_smoke(&a.state, 0x1d1d_0001);
    eprintln!("{SMOKE}: {:?} in {:?}; {:?}", a.source, a.create_time, cache.stats());
}

#[test]
fn missing_kernels_fail_with_their_name_and_stay_failed() {
    let cache = PsoCache::new_for(device(), METALLIB, None, None, &[]).unwrap();
    let e = cache.get("sp1_no_such_kernel").err().expect("error");
    assert!(e.contains("sp1_no_such_kernel"), "{e}");
    assert!(cache.get("sp1_no_such_kernel").is_err());
    assert_eq!(cache.stats().failed, 1, "the error is cached, not retried");
    assert!(cache.cached("sp1_no_such_kernel").is_none());
}

#[test]
fn concurrent_requests_compile_once() {
    let cache = PsoCache::new_for(device(), METALLIB, None, None, &[]).unwrap();
    let got: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..8).map(|_| s.spawn(|| cache.get(SMOKE).unwrap())).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got.iter().all(|p| Arc::ptr_eq(p, &got[0])));
    let stats = cache.stats();
    assert_eq!((stats.compiled, stats.archive_hits, stats.failed), (1, 0, 0));
    assert_eq!(got[0].source, PsoSource::Compiled);
}

#[test]
fn prewarm_creates_every_kernel() {
    let cache = PsoCache::new_for(device(), METALLIB, None, None, &[]).unwrap();
    let names = cache.function_names();
    assert!(names.iter().any(|n| n == SMOKE));
    let report = cache.prewarm(&names, pso::PREWARM_THREADS);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.kernels, names.len());
    for n in &names {
        assert!(cache.cached(n).is_some(), "{n} was not prewarmed");
    }
    assert_eq!(cache.stats().compiled as usize, names.len());
    // A second prewarm finds everything cached.
    cache.prewarm(&names, 2);
    assert_eq!(cache.stats().compiled as usize, names.len());
}

// ---------------------------------------------------------------------------------------------
// Offline archive
// ---------------------------------------------------------------------------------------------

#[test]
fn parallel_digest_matches_build_archive_py() {
    // Reference values from the Python of `tools/metal_aot/build_archive.py`'s `chunked_digest`.
    assert_eq!(
        parallel_digest(b""),
        "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc"
    );
    assert_eq!(
        parallel_digest(b"abc"),
        "80a67215aff0c585b6c055e38aa04b76d4b208e2d0c3eb31bfd02822ae62e1c0"
    );
    let big: Vec<u8> = (0..5 * (1usize << 19) + 17).map(|i| ((i * 7 + 3) % 251) as u8).collect();
    assert_eq!(
        parallel_digest(&big),
        "fd2f5fbe045478c5c1dd38e54bce55cd6dbc469a3ae3158457ab0a73869605ce"
    );
    assert_eq!(archive_checksum(b"abc"), "80a67215aff0c585");
}

#[test]
fn os_keys_take_the_build_first() {
    assert_eq!(os_keys_for(Some("25A354"), Some("27.2.1")), ["os25A354", "macos27"]);
    assert_eq!(os_keys_for(None, Some("26.0")), ["macos26"]);
    assert_eq!(os_keys_for(Some("bad-build"), Some("x.1")), Vec::<String>::new());
}

/// Serializes an archive holding the smoke kernel, or (`with_smoke` false) only a kernel of
/// another library compiled from source here, and returns its bytes. (Metal refuses to
/// serialize an empty archive: "Nothing to serialize".)
fn make_archive(dir: &Path, with_smoke: bool) -> Vec<u8> {
    let desc = BinaryArchiveDescriptor::new();
    let archive = device().new_binary_archive_with_descriptor(&desc).unwrap();
    let library = if with_smoke {
        device().new_library_with_data(METALLIB).unwrap()
    } else {
        let src = "kernel void h1d_other(device uint* out [[buffer(0)]], \
                   uint i [[thread_position_in_grid]]) { out[i] = i; }";
        device().new_library_with_source(src, &metal::CompileOptions::new()).unwrap()
    };
    let function =
        library.get_function(if with_smoke { SMOKE } else { "h1d_other" }, None).unwrap();
    let pdesc = ComputePipelineDescriptor::new();
    pdesc.set_compute_function(Some(&function));
    archive.add_compute_pipeline_functions_with_descriptor(&pdesc).unwrap();
    let path = dir.join(if with_smoke { "made.tmp" } else { "made-other.tmp" });
    archive.serialize_to_url(&file_url(&path)).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    bytes
}

const ARCH: &str = "testarch_g0";

/// The source an archived kernel's PSO has: an archive hit, except under Metal shader validation
/// (`MTL_SHADER_VALIDATION=1`, G-VAL), which instruments every pipeline, so the stored binary is a
/// miss and the kernel is compiled (measured: that is what Metal does; fail on miss then compiles).
fn archived() -> PsoSource {
    if std::env::var("MTL_SHADER_VALIDATION").is_ok_and(|v| v == "1") {
        PsoSource::Compiled
    } else {
        PsoSource::Archive
    }
}

fn keys() -> Vec<String> {
    vec!["os99Z999".to_owned(), "macos99".to_owned()]
}

fn put(dir: &Path, os_key: &str, content: &[u8], name_content: &[u8]) -> PathBuf {
    let path = dir.join(archive_file_name(METALLIB, ARCH, os_key, name_content));
    std::fs::write(&path, content).unwrap();
    path
}

#[test]
fn archive_hit_loads_without_compiling() {
    let dir = scratch_dir("hit");
    let bytes = make_archive(&dir, true);
    let path = put(&dir, "macos99", &bytes, &bytes);
    let cache = PsoCache::new_for(device(), METALLIB, Some(&dir), Some(ARCH), &keys()).unwrap();
    let report = cache.archive_report();
    assert_eq!(report.path.as_deref(), Some(path.as_path()), "{report:?}");
    assert!(report.rejected.is_empty(), "{report:?}");
    let p = cache.get(SMOKE).unwrap();
    assert_eq!(p.source, archived());
    let stats = cache.stats();
    assert_eq!(stats.archive_hits + stats.compiled, 1);
    assert_eq!(stats.archive_hits, u64::from(archived() == PsoSource::Archive));
    run_smoke(&p.state, 0x1d1d_0002);
}

#[test]
fn archive_miss_compiles_from_the_library() {
    let dir = scratch_dir("miss");
    let other = make_archive(&dir, false);
    let path = put(&dir, "os99Z999", &other, &other);
    let cache = PsoCache::new_for(device(), METALLIB, Some(&dir), Some(ARCH), &keys()).unwrap();
    assert_eq!(cache.archive_report().path.as_deref(), Some(path.as_path()));
    let p = cache.get(SMOKE).unwrap();
    assert_eq!(p.source, PsoSource::Compiled, "fail on miss, then compile");
    run_smoke(&p.state, 0x1d1d_0003);
}

#[test]
fn corrupt_archive_is_never_opened() {
    let dir = scratch_dir("corrupt");
    let bytes = make_archive(&dir, true);
    // The name carries the good content's checksum; the file has bytes flipped in the middle,
    // which Metal would load and then abort on (risc0 K8).
    let mut bad = bytes.clone();
    let mid = bad.len() / 2;
    for b in &mut bad[mid..mid + 64] {
        *b ^= 0xa5;
    }
    let bad_path = put(&dir, "os99Z999", &bad, &bytes);
    let cache = PsoCache::new_for(device(), METALLIB, Some(&dir), Some(ARCH), &keys()).unwrap();
    let report = cache.archive_report();
    assert!(report.path.is_none(), "{report:?}");
    assert_eq!(report.rejected.len(), 1, "{report:?}");
    assert!(report.rejected[0].contains("does not match the checksum"), "{report:?}");
    assert!(bad_path.exists(), "the read-only directory is never written");
    let p = cache.get(SMOKE).unwrap();
    assert_eq!(p.source, PsoSource::Compiled);
    run_smoke(&p.state, 0x1d1d_0004);

    // With a good file of the next OS key beside it, that one is used.
    let good = put(&dir, "macos99", &bytes, &bytes);
    let cache = PsoCache::new_for(device(), METALLIB, Some(&dir), Some(ARCH), &keys()).unwrap();
    assert_eq!(cache.archive_report().path.as_deref(), Some(good.as_path()));
    assert_eq!(cache.archive_report().rejected.len(), 1);
    assert_eq!(cache.get(SMOKE).unwrap().source, archived());
}

#[test]
fn archive_selection_follows_metallib_arch_and_os_keys() {
    let dir = scratch_dir("select");
    let bytes = make_archive(&dir, true);
    let other = make_archive(&dir, false);
    // The exact-build key wins over the major-version key.
    let build = put(&dir, "os99Z999", &bytes, &bytes);
    put(&dir, "macos99", &other, &other);
    let cache = PsoCache::new_for(device(), METALLIB, Some(&dir), Some(ARCH), &keys()).unwrap();
    assert_eq!(cache.archive_report().path.as_deref(), Some(build.as_path()));

    // Another architecture, another OS or another metallib: nothing is opened or rejected.
    for (arch, os) in [("othergpu_g1", keys()), (ARCH, vec!["os11A1".to_owned()])] {
        let cache = PsoCache::new_for(device(), METALLIB, Some(&dir), Some(arch), &os).unwrap();
        let report = cache.archive_report();
        assert!(report.path.is_none() && report.rejected.is_empty(), "{report:?}");
    }
    let other_lib_dir = scratch_dir("select-other-lib");
    let name = archive_file_name(b"another metallib", ARCH, "os99Z999", &bytes);
    std::fs::write(other_lib_dir.join(name), &bytes).unwrap();
    let cache =
        PsoCache::new_for(device(), METALLIB, Some(&other_lib_dir), Some(ARCH), &keys()).unwrap();
    assert!(cache.archive_report().path.is_none());

    // A missing directory and no directory are fine.
    let missing = dir.join("does-not-exist");
    let cache = PsoCache::new_for(device(), METALLIB, Some(&missing), Some(ARCH), &keys()).unwrap();
    assert!(cache.archive_report().path.is_none());
    assert_eq!(cache.get(SMOKE).unwrap().source, PsoSource::Compiled);
}

// ---------------------------------------------------------------------------------------------
// Environment: SP1_METAL_PREWARM and SP1_METAL_ARCHIVE_DIR (in a child process, so that the
// process-wide cache of the other tests is not affected)
// ---------------------------------------------------------------------------------------------

#[test]
fn prewarm_and_archive_dir_come_from_the_environment() {
    let dir = scratch_dir("env");
    let bytes = make_archive(&dir, true);
    let arch = info::gpu_architecture().unwrap();
    let os_key = &pso::os_keys()[0];
    let path = dir.join(archive_file_name(METALLIB, arch, os_key, &bytes));
    std::fs::write(&path, &bytes).unwrap();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_prewarm_from_env", "--ignored", "--nocapture"])
        .env("SP1_METAL_PREWARM", "1")
        .env("SP1_METAL_ARCHIVE_DIR", &dir)
        .env("H1D_EXPECT_ARCHIVE", &path)
        .output()
        .unwrap();
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "{log}");
    assert!(log.contains("1 passed"), "{log}");

    // `off` disables the archive.
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child_archive_off", "--ignored"])
        .env("SP1_METAL_ARCHIVE_DIR", "off")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
}

#[test]
#[ignore = "run by prewarm_and_archive_dir_come_from_the_environment"]
fn child_prewarm_from_env() {
    assert!(pso::prewarm_enabled());
    // The first device use starts the prewarm.
    info::device().unwrap();
    let report = pso::wait_for_prewarm().expect("prewarm started").expect("prewarm ran");
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let cache = pso::global().unwrap();
    assert_eq!(report.kernels, cache.function_names().len());
    let expect = PathBuf::from(std::env::var_os("H1D_EXPECT_ARCHIVE").unwrap());
    assert_eq!(cache.archive_report().path.as_deref(), Some(expect.as_path()));
    assert_eq!(cache.cached(SMOKE).unwrap().source, archived());
    assert!(!pso::start_prewarm(), "once per process");
    eprintln!("prewarm: {} kernels in {:?}; {:?}", report.kernels, report.elapsed, cache.stats());
}

#[test]
#[ignore = "run by prewarm_and_archive_dir_come_from_the_environment"]
fn child_archive_off() {
    assert_eq!(pso::archive_dir(), None);
    assert!(!pso::prewarm_enabled());
    info::device().unwrap();
    assert!(pso::wait_for_prewarm().is_none(), "no prewarm without SP1_METAL_PREWARM=1");
    assert!(pso::global().unwrap().archive_report().dir.is_none());
}
