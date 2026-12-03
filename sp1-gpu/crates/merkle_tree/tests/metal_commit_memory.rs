//! G-MEM of the W1 Merkle commits (I1, PLAN errata E-W1b-8: X1, X2 and X4 recorded allocator
//! bytes only, with no `phys_footprint` and, for X4, no per-phase peak). Each test commits a
//! 64-column matrix the size X1/X4 measured (KoalaBear Poseidon2-16, 64 x 2^22: X1's kernels
//! through X4's host orchestration) or the wrap's BN254 tree (64 x 2^20: X2's hasher through X4),
//! then opens 124 queries, and prints per phase:
//! - the device bytes `sp1-gpu-cudart` holds and the phase's peak (`vram_snapshot_mib`, reset at
//!   the start of each phase): the per-phase peak of live device bytes;
//! - `cuda_memory_info`'s budget minus free: the allocator's bytes in use (live device blocks,
//!   pinned and registered host memory; not its cache) plus the budget's host reserve;
//! - this process's `phys_footprint` and its lifetime maximum (`proc_pid_rusage`).
//!
//! Run each test in a process of its own (the lifetime maximum is per process), under plain
//! `gpu-run` (about 1.5 GiB of trace and tree, over the `--light` budget):
//! `gpu-run -- cargo test --release -p sp1-gpu-merkle-tree --test metal_commit_memory -- --ignored --exact <name> --nocapture`.
#![cfg(target_os = "macos")]

use slop_algebra::AbstractField;
use slop_bn254::BNGC;
use slop_challenger::IopCtx;
use slop_tensor::Tensor;
use sp1_gpu_cudart::{run_in_place, TaskScope};
use sp1_gpu_merkle_tree::{CudaTcsProver, Poseidon2Bn254CudaProver, Poseidon2SP1Field16CudaProver};
use sp1_primitives::{SP1ExtensionField, SP1Field, SP1GlobalContext};

/// This process's `phys_footprint` and its lifetime maximum, from
/// `proc_pid_rusage(RUSAGE_INFO_V4)`: `ri_phys_footprint` is the 8th and
/// `ri_lifetime_max_phys_footprint` the 29th 64-bit field after the 16-byte uuid
/// (`<sys/resource.h>`).
fn phys_footprint() -> (u64, u64) {
    #[repr(C)]
    struct RusageInfoV4 {
        uuid: [u8; 16],
        fields: [u64; 40],
    }
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    let mut info = RusageInfoV4 { uuid: [0; 16], fields: [0; 40] };
    // SAFETY: `info` is larger than a `rusage_info_v4` and valid for writes.
    let rc = unsafe {
        proc_pid_rusage(std::process::id() as i32, 4, (&mut info as *mut RusageInfoV4).cast())
    };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (info.fields[7], info.fields[28])
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn memory_line(label: &str, phase: &str) {
    let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
    let (free, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    let (fp, fp_max) = phys_footprint();
    eprintln!(
        "G-MEM {label} {phase}: cudart live {cur_mib} MiB (phase peak {peak_mib} MiB), budget - \
         free {:.2} GiB, phys_footprint {:.2} GiB (lifetime max {:.2} GiB)",
        gib((total - free) as u64),
        gib(fp),
        gib(fp_max)
    );
}

async fn measure<GC: IopCtx<F = SP1Field>, P: CudaTcsProver<GC>>(
    label: &str,
    scope: &TaskScope,
    log_height: usize,
) where
    GC::Digest: PartialEq + std::fmt::Debug,
{
    let width = 64usize;
    let n = width << log_height;
    assert_eq!(sp1_gpu_cudart::sys::BACKEND, "metal", "a Metal measurement");
    memory_line(label, "start");
    sp1_gpu_cudart::vram_reset_peak();
    let host: Vec<SP1Field> = (0..n)
        .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2_654_435_761) >> 2))
        .collect();
    let tensor = sp1_gpu_cudart::DeviceTensor::from_host(
        &Tensor::from(host).reshape([width, 1 << log_height]),
        scope,
    )
    .unwrap()
    .into_inner();
    scope.synchronize().await.unwrap();
    memory_line(label, &format!("upload 64 x 2^{log_height}"));
    let prover = P::new(scope);
    let indices =
        (0..124).map(|k| (k * 2_654_435_761usize) % (1 << log_height)).collect::<Vec<_>>();
    let mut first = None;
    for rep in 0..3 {
        sp1_gpu_cudart::vram_reset_peak();
        let t = std::time::Instant::now();
        let (commitment, data) = prover.commit_tensors(&tensor).unwrap();
        scope.synchronize().await.unwrap();
        let commit = t.elapsed().as_secs_f64();
        memory_line(label, &format!("rep {rep} commit ({:.1} ms)", commit * 1e3));
        sp1_gpu_cudart::vram_reset_peak();
        let proof = prover.prove_openings_at_indices(&data, &tensor, &indices).unwrap();
        let openings = prover.compute_openings_at_indices(&tensor, &indices);
        scope.synchronize().await.unwrap();
        assert_eq!(proof.paths.sizes()[0], openings.sizes()[0]);
        memory_line(label, &format!("rep {rep} 124 openings"));
        match &first {
            None => first = Some(commitment),
            Some(c) => assert_eq!(*c, commitment, "{label}: rep {rep} commitment differs"),
        }
        drop((proof, openings, data));
    }
    sp1_gpu_cudart::vram_reset_peak();
    drop(tensor);
    scope.synchronize().await.unwrap();
    memory_line(label, "after the trace and tree are dropped");
}

#[tokio::test]
#[ignore = "G-MEM measurement: run alone under plain gpu-run"]
async fn gmem_x1_x4_koala_bear_commit() {
    run_in_place(|scope| async move {
        measure::<SP1GlobalContext, Poseidon2SP1Field16CudaProver>("koala_bear_16", &scope, 22)
            .await;
    })
    .await;
}

#[tokio::test]
#[ignore = "G-MEM measurement: run alone under plain gpu-run"]
async fn gmem_x2_x4_bn254_commit() {
    run_in_place(|scope| async move {
        measure::<BNGC<SP1Field, SP1ExtensionField>, Poseidon2Bn254CudaProver>("bn254", &scope, 20)
            .await;
    })
    .await;
}
