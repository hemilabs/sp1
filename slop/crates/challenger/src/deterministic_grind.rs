//! Proof-of-work grinding with an optional deterministic-grind test mode.
//!
//! A grind returns *some* witness: Plonky3's CPU grind takes the first one any rayon worker finds
//! (`find_any`), and the CUDA and Metal kernels the first one any GPU thread finds. The witness is
//! observed, so everything sampled after a grind depends on which one won, and two runs of the same
//! proof are equal only up to each grinding witness.
//!
//! The deterministic-grind test mode (sp1-gpu `docs/metal-port/PLAN.md` section 3.0, owner decision
//! X2) makes the witness the smallest one, on the CPU here (a sequential scan from 0, which is what
//! `find_first` returns) and on the Metal GPU (`sp1-gpu-challenger`, the `_min` kernels), so whole
//! proofs from the two provers can be compared byte for byte. It is compiled in only with the
//! `deterministic-grind` feature, which only test builds enable, on macOS, and is switched on at run
//! time with `SP1_METAL_DETERMINISTIC_GRIND=1`. Without the feature, [`grind_pow`] is exactly
//! `challenger.grind(bits)`.

use crate::GrindingChallenger;

/// The environment variable that switches the deterministic-grind test mode on (value `1`).
pub const DETERMINISTIC_GRIND_ENV: &str = "SP1_METAL_DETERMINISTIC_GRIND";

/// Whether the deterministic-grind test mode is compiled in and switched on.
pub fn deterministic_grind_enabled() -> bool {
    #[cfg(all(feature = "deterministic-grind", target_os = "macos"))]
    {
        std::env::var(DETERMINISTIC_GRIND_ENV).is_ok_and(|v| v == "1")
    }
    #[cfg(not(all(feature = "deterministic-grind", target_os = "macos")))]
    {
        false
    }
}

/// Grinds for a proof-of-work witness of `bits` bits and observes it, as
/// [`GrindingChallenger::grind`]; in the deterministic-grind test mode the witness is the smallest
/// one ([`grind_smallest`]).
#[inline]
pub fn grind_pow<C: GrindingChallenger + Clone>(challenger: &mut C, bits: usize) -> C::Witness {
    #[cfg(all(feature = "deterministic-grind", target_os = "macos"))]
    if deterministic_grind_enabled() {
        return grind_smallest(challenger, bits);
    }
    challenger.grind(bits)
}

/// The smallest witness (as a canonical integer) for `bits` bits of proof of work, observed by
/// `challenger` as a grind observes it: candidates 0, 1, 2, ... in order on a copy of the
/// challenger, the first that passes `check_witness` is checked again on `challenger` itself.
#[cfg(all(feature = "deterministic-grind", target_os = "macos"))]
pub fn grind_smallest<C: GrindingChallenger + Clone>(
    challenger: &mut C,
    bits: usize,
) -> C::Witness {
    use slop_algebra::AbstractField;
    // Every 31-bit field SP1 grinds over (KoalaBear, BabyBear) has more than 2^30 elements, and a
    // witness of `bits` <= 30 bits is found after about 2^bits candidates.
    const LIMIT: u64 = 1 << 30;
    let witness = (0..LIMIT)
        .map(C::Witness::from_canonical_u64)
        .find(|&w| challenger.clone().check_witness(bits, w))
        .expect("no proof-of-work witness below 2^30");
    assert!(challenger.check_witness(bits, witness));
    witness
}
