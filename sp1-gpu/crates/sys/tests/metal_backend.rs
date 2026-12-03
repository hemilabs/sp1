//! H0: a Metal build of sp1-gpu-sys reports the Metal backend, embeds a kernel library for the
//! minimum macOS that loads and runs on this Mac's GPU, and (since W5 B5) hands gnark's Groth16
//! prover the Metal Groth16/R1CS GPU entry points.
//!
//! Run it under `gpu-run --light` (it allocates 4 KiB on the GPU).
#![cfg(all(target_os = "macos", metal_backend))]

use metal::{Device, MTLResourceOptions, MTLSize};
use sp1_gpu_sys::metal::{buildinfo_value, METALLIB, METALLIB_BUILDINFO, METAL_MACOS_MIN};

#[test]
fn backend_is_metal_with_gpu_groth16() {
    assert_eq!(sp1_gpu_sys::BACKEND, "metal");
    assert!(!sp1_gpu_sys::is_hip_backend());
    // Since W5 B5 the Groth16 hooks are the Metal entry points (B1 solver, B2 MSMs, B3 computeH).
    let metal = sp1_gpu_sys::metal_groth16_entry_points().expect("Metal Groth16 entry points");
    assert_eq!(
        sp1_gpu_sys::groth16_entry_points(),
        Some((metal.compute_h, metal.msm_g1, metal.msm_g2))
    );
    assert_eq!(
        sp1_gpu_sys::r1cs_solver_entry_points(),
        Some((metal.r1cs_create, metal.r1cs_solve, metal.r1cs_destroy))
    );
}

#[test]
fn library_targets_the_minimum_macos() {
    assert_eq!(buildinfo_value("min_macos"), Some(METAL_MACOS_MIN));
    let triples = buildinfo_value("metal_triples").expect("metal_triples");
    assert!(!triples.is_empty(), "{METALLIB_BUILDINFO}");
    if METAL_MACOS_MIN != "sdk" {
        assert_eq!(buildinfo_value("metal_target"), Some(METAL_MACOS_MIN));
        let suffix = format!("-apple-macosx{METAL_MACOS_MIN}.0");
        assert!(triples.split(',').all(|t| t.ends_with(&suffix)), "{triples}");
        let flags = buildinfo_value("metal_flags").unwrap();
        assert!(flags.contains(&format!("-mmacosx-version-min={METAL_MACOS_MIN}")), "{flags}");
    }
    assert!(buildinfo_value("metal_flags").unwrap().starts_with("-std=metal3.2 -O2"));
    // The record lists exactly the triples that are in the embedded bytes.
    for triple in triples.split(',') {
        assert!(
            METALLIB.windows(triple.len()).any(|w| w == triple.as_bytes()),
            "{triple} is not in the embedded library"
        );
    }
}

#[test]
fn embedded_library_runs_on_the_gpu() {
    let device = Device::system_default().expect("no Metal device");
    let library = device.new_library_with_data(METALLIB).expect("embedded metallib does not load");
    assert!(library.function_names().iter().any(|n| n == "sp1_h0_smoke"));
    let function = library.get_function("sp1_h0_smoke", None).unwrap();
    let pipeline = device.new_compute_pipeline_state_with_function(&function).unwrap();

    // 1,000 outputs in threadgroups of 64, so the last threadgroup is partly out of range; the
    // buffer has 1,024 slots, and the 24 past n must stay untouched.
    const N: u32 = 1000;
    const SLOTS: usize = 1024;
    const SEED: u32 = 0x5eed_1234;
    let out = device.new_buffer((SLOTS * 4) as u64, MTLResourceOptions::StorageModeShared);
    // SAFETY: the buffer is shared, SLOTS u32 long, and no GPU work uses it yet.
    let host = unsafe { std::slice::from_raw_parts_mut(out.contents() as *mut u32, SLOTS) };
    host.fill(u32::MAX);

    let queue = device.new_command_queue();
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(0, Some(&out), 0);
    enc.set_bytes(1, 4, (&N as *const u32).cast());
    enc.set_bytes(2, 4, (&SEED as *const u32).cast());
    enc.dispatch_thread_groups(MTLSize::new(N.div_ceil(64) as u64, 1, 1), MTLSize::new(64, 1, 1));
    enc.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);

    // SAFETY: the command buffer has completed, so the GPU no longer writes the buffer.
    let host = unsafe { std::slice::from_raw_parts(out.contents() as *const u32, SLOTS) };
    for (i, &v) in host.iter().enumerate() {
        let want = if (i as u32) < N {
            (i as u32).wrapping_mul(2_654_435_761).wrapping_add(SEED)
        } else {
            u32::MAX
        };
        assert_eq!(v, want, "slot {i}");
    }
}
