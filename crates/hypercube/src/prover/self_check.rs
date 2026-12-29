//! zk-miner: checks a shard prover runs on its own proof, with the transcript's real
//! challenges, right after the phase they cover and before the evaluation (PCS) proof. They are
//! the verifier's own functions (`LogUpGkrVerifier::verify_logup_gkr`,
//! `ShardVerifier::verify_zerocheck_parts`), so they accept exactly what the shard verifier
//! accepts at those two steps and cannot drift from it. A failure is deterministic in the shard's
//! traces; whether the traces were generated on a device is recorded, and the caller decides the
//! class (`sp1_prover::worker::ProvingFailure`).
//!
//! The same module carries the per-proof cancel: a shard prover stops a shard whose proof was
//! cancelled ([`stop_if_cancelled`]) between its phases.

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
};

use slop_alloc::CpuBackend;
use slop_challenger::{GrindingChallenger, IopCtx};
use slop_multilinear::Point;
use slop_sumcheck::PartialSumcheckProof;

use super::Traces;
use crate::{
    air::MachineAir, Chip, LogUpEvaluations, LogUpGkrVerifier, LogupGkrProof, ShardContext,
    ShardOpenedValues, ShardVerifier,
};

/// Which self-check failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardSelfCheck {
    /// The LogUp-GKR output does not balance against the public values (or has a zero
    /// denominator): the shard's sends and receives do not match.
    Interactions,
    /// The zerocheck's reduced evaluation is not the constraints' value at the opened point: some
    /// constraint does not vanish on some row.
    Constraints,
}

/// Why a shard prover stopped its own proof before the evaluation proof.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("shard self-check failed ({check:?}, traces on device: {traces_on_device}): {detail}")]
pub struct ShardSelfCheckFailure {
    /// The check that failed.
    pub check: ShardSelfCheck,
    /// Whether the traces were generated on a device (GPU): then the device may be at fault.
    pub traces_on_device: bool,
    /// The verifier's error, host-built text (for logs).
    pub detail: String,
}

/// Whether the fail-fast checks run (the shard self-checks, and the controller's final-state checks
/// in `sp1-prover`): on unless `SP1_SHARD_SELF_CHECK=0`.
#[must_use]
pub fn self_check_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SP1_SHARD_SELF_CHECK").map_or(true, |v| v != "0"))
}

/// Stops the shard's proof with `failure`. The prover traits return no `Result` (a proof either
/// completes or panics), so the failure travels as a typed panic payload; the worker recovers it
/// with [`self_check_failure_of`] and fails the task as fatal.
pub fn fail_shard(failure: ShardSelfCheckFailure) -> ! {
    tracing::error!("{failure}");
    std::panic::panic_any(failure)
}

/// The self-check failure a shard prover panicked with, if that is what `payload` is.
#[must_use]
pub fn self_check_failure_of(payload: &(dyn Any + Send)) -> Option<ShardSelfCheckFailure> {
    payload.downcast_ref::<ShardSelfCheckFailure>().cloned()
}

/// A shard prover stopped a shard because its proof was cancelled (the panic payload of
/// [`stop_if_cancelled`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the shard's proof was cancelled")]
pub struct ShardCancelled;

/// Stops the shard (a [`ShardCancelled`] panic payload) if `cancel` is set.
pub fn stop_if_cancelled(cancel: Option<&Arc<AtomicBool>>) {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        std::panic::panic_any(ShardCancelled)
    }
}

/// Whether `payload` is a shard prover's [`ShardCancelled`].
#[must_use]
pub fn shard_cancelled(payload: &(dyn Any + Send)) -> bool {
    payload.is::<ShardCancelled>()
}

/// A shard's LogUp-GKR proof.
pub type ShardGkrProof<GC> =
    LogupGkrProof<<<GC as IopCtx>::Challenger as GrindingChallenger>::Witness, <GC as IopCtx>::EF>;

/// Runs the verifier's LogUp-GKR check on a shard's own GKR proof, with `challenger` cloned from
/// the prover's right before the GKR proof, and stops the shard on a failure.
pub fn check_shard_interactions<GC: IopCtx, SC: ShardContext<GC>>(
    shard_chips: &BTreeSet<Chip<GC::F, SC::Air>>,
    traces: &Traces<GC::F, CpuBackend>,
    max_log_row_count: usize,
    proof: &ShardGkrProof<GC>,
    public_values: &[GC::F],
    challenger: GC::Challenger,
) {
    let heights = shard_chips
        .iter()
        .map(|chip| {
            (chip.name().to_string(), traces.get(chip.air.name()).unwrap().num_real_entries())
        })
        .collect::<BTreeMap<_, _>>();
    check_shard_interactions_with_heights::<GC, SC>(
        shard_chips,
        &heights,
        max_log_row_count,
        proof,
        public_values,
        challenger,
        false,
    );
}

/// [`check_shard_interactions`] given the chips' trace heights as the shard proof's transcript
/// observes them, for provers whose traces are not host `Traces` (the GPU provers' jagged device
/// traces, `traces_on_device`). A chip of the cluster with no trace has height 0.
pub fn check_shard_interactions_with_heights<GC: IopCtx, SC: ShardContext<GC>>(
    shard_chips: &BTreeSet<Chip<GC::F, SC::Air>>,
    heights: &BTreeMap<String, usize>,
    max_log_row_count: usize,
    proof: &ShardGkrProof<GC>,
    public_values: &[GC::F],
    mut challenger: GC::Challenger,
    traces_on_device: bool,
) {
    let degrees = shard_chips
        .iter()
        .map(|chip| {
            let height = heights.get(chip.name()).copied().unwrap_or(0);
            (chip.name().to_string(), Point::from_usize(height, max_log_row_count + 1))
        })
        .collect::<BTreeMap<_, _>>();
    LogUpGkrVerifier::<GC, SC>::verify_logup_gkr(
        shard_chips,
        &degrees,
        max_log_row_count,
        proof,
        public_values,
        &mut challenger,
    )
    .unwrap_or_else(|e| {
        fail_shard(ShardSelfCheckFailure {
            check: ShardSelfCheck::Interactions,
            traces_on_device,
            detail: e.to_string(),
        })
    });
}

/// What a shard's zerocheck claims: the openings at its point, the LogUp-GKR evaluations it
/// batches in, and its partial sumcheck proof.
#[derive(Clone, Copy)]
pub struct ZerocheckClaims<'a, F, EF> {
    /// The chips' opened values.
    pub opened_values: &'a ShardOpenedValues<F, EF>,
    /// The LogUp-GKR evaluations.
    pub gkr_evaluations: &'a LogUpEvaluations<EF>,
    /// The zerocheck's partial sumcheck proof.
    pub zerocheck_proof: &'a PartialSumcheckProof<EF>,
}

/// Runs the verifier's zerocheck check on a shard's own zerocheck proof and openings, with
/// `challenger` cloned from the prover's right after the GKR proof, and stops the shard on a
/// failure. `traces_on_device`: the traces were generated on a device (see
/// [`ShardSelfCheckFailure::traces_on_device`]).
pub fn check_shard_constraints<GC: IopCtx, SC: ShardContext<GC>>(
    shard_chips: &BTreeSet<Chip<GC::F, SC::Air>>,
    max_log_row_count: usize,
    claims: ZerocheckClaims<'_, GC::F, GC::EF>,
    public_values: &[GC::F],
    mut challenger: GC::Challenger,
    traces_on_device: bool,
) {
    ShardVerifier::<GC, SC>::verify_zerocheck_parts(
        max_log_row_count,
        shard_chips,
        claims.opened_values,
        claims.gkr_evaluations,
        claims.zerocheck_proof,
        public_values,
        &mut challenger,
    )
    .unwrap_or_else(|e| {
        fail_shard(ShardSelfCheckFailure {
            check: ShardSelfCheck::Constraints,
            traces_on_device,
            detail: e.to_string(),
        })
    });
}
