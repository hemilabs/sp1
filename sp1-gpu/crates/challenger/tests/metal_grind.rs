//! X2 (docs/metal-port/PLAN.md section 6): the Metal grind kernels (`sys/metal/kernels/pow.metal`)
//! through the real device-grind functions, against the CPU challengers.
//!
//! - First wins (the CUDA behaviour): for every number of pending inputs (KoalaBear duplex 0..8,
//!   MultiField32 0..16, so both of its packed chunks hold the witness) and a range of `bits`, the
//!   witness passes the CPU `check_witness`, the device challenger observed it, and, with a small
//!   chunk, it lies in the last launched range while no candidate of the earlier ranges passes.
//! - Deterministic grind (feature `deterministic-grind`, `SP1_METAL_DETERMINISTIC_GRIND=1`): the
//!   device witness equals the CPU's smallest witness (`slop_challenger::grind_smallest`) for the
//!   same cases, at every chunk size, and 20 repeats give the same witness.
//!
//! Run under `gpu-run --light`, with and without `--features deterministic-grind`.
#![cfg(target_os = "macos")]

use slop_algebra::{AbstractField, PrimeField64};
use slop_bn254::{
    outer_perm, Bn254Fr, OuterPerm, OUTER_CHALLENGER_RATE, OUTER_CHALLENGER_STATE_WIDTH,
};
use slop_challenger::{CanObserve, CanSample, GrindingChallenger};
use sp1_gpu_challenger::{
    grind_duplex_challenger_on_device_chunked, grind_multi_field32_challenger_on_device_chunked,
    KoalaBearDuplexChallenger,
};
use sp1_gpu_cudart::sys::challenger::grind_koala_bear;
use sp1_gpu_cudart::sys::runtime::KernelPtr;
use sp1_gpu_cudart::TaskScope;
use sp1_hypercube::inner_perm;
use sp1_primitives::SP1Field;

type F = SP1Field;
type Mf32 = slop_challenger::MultiField32Challenger<
    F,
    Bn254Fr,
    OuterPerm,
    OUTER_CHALLENGER_STATE_WIDTH,
    OUTER_CHALLENGER_RATE,
>;

fn kb_kernel() -> KernelPtr {
    unsafe { grind_koala_bear() }
}

/// A duplex challenger with `pending` inputs (after a sample when `sampled`).
fn duplex(seed: u32, pending: u32, sampled: bool) -> KoalaBearDuplexChallenger {
    let mut c = KoalaBearDuplexChallenger::new(inner_perm());
    for j in 0..5 {
        c.observe(F::from_canonical_u32(seed * 31 + j));
    }
    if sampled {
        let _: F = c.sample();
    }
    for j in 0..pending {
        c.observe(F::from_canonical_u32(
            (seed * 17 + 100 + j).wrapping_mul(2654435761) % 0x7f00_0001,
        ));
    }
    c
}

/// A MultiField32 challenger with `pending` inputs (after a sample when `sampled`).
fn mf32(seed: u32, pending: u32, sampled: bool) -> Mf32 {
    let mut c = Mf32::new(outer_perm()).unwrap();
    for j in 0..3 {
        c.observe(F::from_canonical_u32(seed * 31 + j));
    }
    if sampled {
        let _: F = c.sample();
    }
    for j in 0..pending {
        c.observe(F::from_canonical_u32(
            (seed * 17 + 100 + j).wrapping_mul(2654435761) % 0x7f00_0001,
        ));
    }
    c
}

/// Checks a chunked grind's witness: valid on `original`, in the last launched range, no witness
/// in the earlier ranges (when `chunk` is small enough to scan them), and observed by `after`.
fn check_chunked<C: GrindingChallenger<Witness = F> + Clone + PartialEqState>(
    original: &C,
    after: &C,
    bits: usize,
    witness: F,
    launches: u64,
    chunk: u64,
    label: &str,
) {
    let w = witness.as_canonical_u64();
    assert!(
        chunk == u64::MAX || ((launches - 1) * chunk <= w && w < launches * chunk),
        "{label}: witness {w} outside the last range ({launches} launches of {chunk})"
    );
    if chunk != u64::MAX {
        for c in 0..(launches - 1) * chunk {
            assert!(
                !original.clone().check_witness(bits, F::from_canonical_u64(c)),
                "{label}: missed witness {c}"
            );
        }
    }
    let mut expected = original.clone();
    assert!(expected.check_witness(bits, witness), "{label}: witness {w} is not valid");
    assert!(expected.same_state(after), "{label}: the witness was not observed");
}

/// The challenger state a grind changes.
trait PartialEqState {
    fn same_state(&self, other: &Self) -> bool;
}

impl PartialEqState for KoalaBearDuplexChallenger {
    fn same_state(&self, o: &Self) -> bool {
        self.sponge_state == o.sponge_state
            && self.input_buffer == o.input_buffer
            && self.output_buffer == o.output_buffer
    }
}

impl PartialEqState for Mf32 {
    fn same_state(&self, o: &Self) -> bool {
        self.sponge_state == o.sponge_state
            && self.input_buffer == o.input_buffer
            && self.output_buffer == o.output_buffer
    }
}

/// The (pending, sampled, bits) cases: every pending count up to `max_pending`.
fn cases(max_pending: u32) -> Vec<(u32, bool, usize)> {
    let mut v = Vec::new();
    for pending in 0..max_pending {
        for (k, &bits) in [1usize, 5, 8, 12, 16].iter().enumerate() {
            v.push((pending, (pending + k as u32).is_multiple_of(2), bits));
        }
    }
    v
}

fn duplex_grind(
    c: &mut KoalaBearDuplexChallenger,
    bits: usize,
    chunk: u64,
    t: &TaskScope,
) -> (F, u64) {
    grind_duplex_challenger_on_device_chunked(c, bits, kb_kernel, chunk, t)
}

fn mf32_grind(c: &mut Mf32, bits: usize, chunk: u64, t: &TaskScope) -> (F, u64) {
    grind_multi_field32_challenger_on_device_chunked(c, bits, chunk, t)
}

#[test]
fn duplex_grind_is_valid_for_every_pending_count() {
    sp1_gpu_cudart::run_sync_in_place(|t| {
        for (seed, (pending, sampled, bits)) in cases(8).into_iter().enumerate() {
            for chunk in [8u64, 1000, u64::MAX] {
                let original = duplex(seed as u32, pending, sampled);
                let mut c = original.clone();
                let (w, launches) = duplex_grind(&mut c, bits, chunk, &t);
                let label =
                    format!("duplex pending {pending} sampled {sampled} bits {bits} chunk {chunk}");
                check_chunked(&original, &c, bits, w, launches, chunk, &label);
            }
        }
    })
    .unwrap();
}

#[test]
fn multi_field32_grind_is_valid_for_every_pending_count() {
    sp1_gpu_cudart::run_sync_in_place(|t| {
        for (seed, (pending, sampled, bits)) in cases(16).into_iter().enumerate() {
            // Chunk 8 scans every candidate below the witness on the CPU; keep it to small bits.
            let chunks: &[u64] = if bits <= 12 { &[8, 1000, u64::MAX] } else { &[1000, u64::MAX] };
            for &chunk in chunks {
                let original = mf32(seed as u32, pending, sampled);
                let mut c = original.clone();
                let (w, launches) = mf32_grind(&mut c, bits, chunk, &t);
                let label =
                    format!("mf32 pending {pending} sampled {sampled} bits {bits} chunk {chunk}");
                check_chunked(&original, &c, bits, w, launches, chunk, &label);
            }
        }
    })
    .unwrap();
}

#[cfg(feature = "deterministic-grind")]
mod deterministic {
    use super::*;
    use slop_challenger::{grind_smallest, DETERMINISTIC_GRIND_ENV};

    fn enable() {
        // Every test of this binary accepts the smallest witness, so switching the mode on for the
        // whole process is harmless.
        std::env::set_var(DETERMINISTIC_GRIND_ENV, "1");
        assert!(slop_challenger::deterministic_grind_enabled());
    }

    #[test]
    fn duplex_witness_is_the_cpu_smallest() {
        enable();
        sp1_gpu_cudart::run_sync_in_place(|t| {
            for (seed, (pending, sampled, bits)) in cases(8).into_iter().enumerate() {
                let original = duplex(seed as u32, pending, sampled);
                let mut cpu = original.clone();
                let want = grind_smallest(&mut cpu, bits);
                let chunks: &[u64] =
                    if bits <= 8 { &[1, 8, 1000, u64::MAX] } else { &[8, 1000, u64::MAX] };
                for &chunk in chunks {
                    let mut c = original.clone();
                    let (w, launches) = duplex_grind(&mut c, bits, chunk, &t);
                    let label = format!("duplex pending {pending} bits {bits} chunk {chunk}");
                    assert_eq!(w, want, "{label}");
                    check_chunked(&original, &c, bits, w, launches, chunk, &label);
                    assert!(cpu.same_state(&c), "{label}");
                }
            }
        })
        .unwrap();
    }

    #[test]
    fn multi_field32_witness_is_the_cpu_smallest() {
        enable();
        sp1_gpu_cudart::run_sync_in_place(|t| {
            for (seed, (pending, sampled, bits)) in cases(16).into_iter().enumerate() {
                let original = mf32(seed as u32, pending, sampled);
                let mut cpu = original.clone();
                let want = grind_smallest(&mut cpu, bits);
                for chunk in [8u64, 1000, u64::MAX] {
                    let mut c = original.clone();
                    let (w, launches) = mf32_grind(&mut c, bits, chunk, &t);
                    let label = format!("mf32 pending {pending} bits {bits} chunk {chunk}");
                    assert_eq!(w, want, "{label}");
                    assert!(cpu.same_state(&c), "{label}");
                    let _ = launches;
                }
            }
        })
        .unwrap();
    }

    /// G-DET in deterministic-grind mode: 20 repeats of the same grinds give the same witness.
    #[test]
    fn repeated_grinds_are_identical() {
        enable();
        sp1_gpu_cudart::run_sync_in_place(|t| {
            for bits in [12usize, 16] {
                let d = duplex(7, 3, false);
                let m = mf32(7, 11, false);
                let d0 = duplex_grind(&mut d.clone(), bits, u64::MAX, &t).0;
                let m0 = mf32_grind(&mut m.clone(), bits, u64::MAX, &t).0;
                for _ in 0..20 {
                    assert_eq!(duplex_grind(&mut d.clone(), bits, u64::MAX, &t).0, d0);
                    assert_eq!(mf32_grind(&mut m.clone(), bits, u64::MAX, &t).0, m0);
                }
            }
        })
        .unwrap();
    }
}

/// Grind timings (`--ignored --nocapture`, to stderr): best of 20 device grinds per (challenger, bits), first
/// wins, or the deterministic mode with `--features deterministic-grind` and
/// `SP1_METAL_DETERMINISTIC_GRIND=1`.
#[test]
#[ignore]
fn measure_grind() {
    sp1_gpu_cudart::run_sync_in_place(|t| {
        for bits in [5usize, 12, 16, 20] {
            let mut best_d = f64::MAX;
            let mut best_m = f64::MAX;
            for seed in 0..20u32 {
                let mut d = duplex(seed, 3, false);
                let s = std::time::Instant::now();
                duplex_grind(&mut d, bits, u64::MAX, &t);
                best_d = best_d.min(s.elapsed().as_secs_f64());
                let mut m = mf32(seed, 3, false);
                let s = std::time::Instant::now();
                mf32_grind(&mut m, bits, u64::MAX, &t);
                best_m = best_m.min(s.elapsed().as_secs_f64());
            }
            eprintln!(
                "bits {bits}: duplex KB {:.3} ms, multi-field32 {:.3} ms (best of 20, mode {})",
                best_d * 1e3,
                best_m * 1e3,
                if slop_challenger::deterministic_grind_enabled() {
                    "deterministic"
                } else {
                    "first wins"
                }
            );
        }
    })
    .unwrap();
}
