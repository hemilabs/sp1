//! zk-miner: a typed cause for a failed proof, carried from the task that failed to the
//! caller of `SP1LocalNode::prove_with_mode` and, through `ProofFailed`'s Display, over the
//! sp1-gpu-server socket (`Response::ProverError(e.to_string())`).
//!
//! The class of a failure comes only from a type, never from message text: every
//! [`ProvingFailure`] is built by host code from typed data, and its wire form is a closed table
//! matched by whole-string equality ([`ProofFailed::from_wire`]).
//!
//! A proof with a noted failure is also cancelled ([`cancel_flag`]): its shards that are still
//! queued or in flight stop at their next phase instead of running to the end.

use std::{
    collections::VecDeque,
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

use crate::worker::ProofId;

/// Where in the pipeline a proof stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailureStage {
    /// The splicer or the shard split, at this shard threshold (`SplitError`).
    Splice,
    /// The controller's final-state checks at the end of execution: the run's committed values
    /// and final state are checked for completeness.
    Completeness,
    /// The first global memory row is checked to be (address 0, value 0), a consistency check
    /// of the memory emitter.
    MemoryBoundary,
    /// A shard's LogUp-GKR output does not balance (shard self-check).
    ShardInteractions,
    /// A shard's constraints do not vanish (shard self-check after zerocheck).
    ShardConstraints,
}

impl FailureStage {
    const ALL: [Self; 5] = [
        Self::Splice,
        Self::Completeness,
        Self::MemoryBoundary,
        Self::ShardInteractions,
        Self::ShardConstraints,
    ];

    /// The stage's wire code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Splice => "splice",
            Self::Completeness => "completeness",
            Self::MemoryBoundary => "memory-boundary",
            Self::ShardInteractions => "shard-interactions",
            Self::ShardConstraints => "shard-constraints",
        }
    }
}

/// Who the failure is attributed to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FailureCause {
    /// The run itself cannot be proven: a check over host-computed data rejected it, which is
    /// deterministic in (program, input) on any hardware.
    GuestDeterministic,
    /// A device-side self-check failed, which could be the device, or several tasks failed for
    /// different reasons.
    Unknown,
    /// Host or device memory ran out.
    Resource,
    /// The device or the server failed (a result failed verification, the worker died).
    Hardware,
}

impl FailureCause {
    const ALL: [Self; 4] =
        [Self::GuestDeterministic, Self::Unknown, Self::Resource, Self::Hardware];

    /// The cause's wire code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::GuestDeterministic => "job",
            Self::Unknown => "ambiguous",
            Self::Resource => "resource",
            Self::Hardware => "hardware",
        }
    }
}

/// A typed proof failure. `detail` is host-built text, for logs only: nothing classifies on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvingFailure {
    pub stage: FailureStage,
    pub cause: FailureCause,
    pub detail: String,
}

impl ProvingFailure {
    #[must_use]
    pub fn guest(stage: FailureStage, detail: impl Into<String>) -> Self {
        Self { stage, cause: FailureCause::GuestDeterministic, detail: detail.into() }
    }
}

impl fmt::Display for ProvingFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed ({}): {}", self.stage.code(), self.cause.code(), self.detail)
    }
}

impl std::error::Error for ProvingFailure {}

/// The proof failures noted per proof, until the proof ends ([`take`]).
static NOTED: Mutex<Vec<(ProofId, ProvingFailure)>> = Mutex::new(Vec::new());

/// Notes `failure` for `proof`, and cancels the proof. Several tasks of one proof can fail: the
/// proof keeps the first failure of the highest-ranked cause
/// (`GuestDeterministic < Unknown < Resource < Hardware`).
pub(crate) fn note(proof: &ProofId, failure: ProvingFailure) {
    cancel(proof);
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    match noted.iter_mut().find(|(id, _)| id == proof) {
        Some((_, kept)) if failure.cause > kept.cause => *kept = failure,
        Some(_) => {}
        None => noted.push((proof.clone(), failure)),
    }
}

/// Notes the first [`ProvingFailure`] in `error`'s chain, if any.
pub(crate) fn note_from_chain(proof: &ProofId, error: &anyhow::Error) {
    if let Some(failure) = error.chain().find_map(|e| e.downcast_ref::<ProvingFailure>()) {
        note(proof, failure.clone());
    }
}

/// The failure noted for `proof`, clearing it.
pub(crate) fn take(proof: &ProofId) -> Option<ProvingFailure> {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let at = noted.iter().position(|(id, _)| id == proof)?;
    Some(noted.swap_remove(at).1)
}

/// The proofs with a cancel flag: the live ones, and the most recently cancelled (kept so that
/// a shard task that starts after its proof failed still sees the flag set).
static CANCEL_FLAGS: Mutex<VecDeque<(ProofId, Arc<AtomicBool>)>> = Mutex::new(VecDeque::new());

/// The most cancelled proofs whose flags are kept after the proof ended.
const KEPT_CANCELLED: usize = 1024;

/// The cancel flag of `proof`, created unset on first use. A shard task puts it on the records it
/// proves (`ExecutionRecord::cancel`); the shard prover checks it between its phases.
pub(crate) fn cancel_flag(proof: &ProofId) -> Arc<AtomicBool> {
    let mut flags = CANCEL_FLAGS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, flag)) = flags.iter().find(|(id, _)| id == proof) {
        return flag.clone();
    }
    let flag = Arc::new(AtomicBool::new(false));
    flags.push_back((proof.clone(), flag.clone()));
    flag
}

/// Cancels `proof`: its shard tasks stop at their next phase, and new ones do not start.
pub(crate) fn cancel(proof: &ProofId) {
    cancel_flag(proof).store(true, Ordering::Release);
    let mut flags = CANCEL_FLAGS.lock().unwrap_or_else(|e| e.into_inner());
    let cancelled = flags.iter().filter(|(_, f)| f.load(Ordering::Acquire)).count();
    if cancelled > KEPT_CANCELLED {
        if let Some(at) = flags.iter().position(|(_, f)| f.load(Ordering::Acquire)) {
            flags.remove(at);
        }
    }
}

/// Whether `proof` was cancelled.
pub(crate) fn is_cancelled(proof: &ProofId) -> bool {
    let flags = CANCEL_FLAGS.lock().unwrap_or_else(|e| e.into_inner());
    flags.iter().any(|(id, f)| id == proof && f.load(Ordering::Acquire))
}

/// Forgets the flag of `proof`: a proof that succeeded, or one whose id is used again (the
/// tasks that hold the flag keep it, set or not).
pub(crate) fn forget(proof: &ProofId) {
    let mut flags = CANCEL_FLAGS.lock().unwrap_or_else(|e| e.into_inner());
    flags.retain(|(id, _)| id != proof);
}

/// A proof that failed, with its typed failure if a task noted one. Its Display is the whole wire
/// text: `controller task failed` (unchanged) without a failure, else
/// `controller task failed (cause: <cause>/<stage>)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofFailed {
    pub failure: Option<ProvingFailure>,
}

impl ProofFailed {
    /// The (cause, stage) a server's error text names, by whole-string equality with the closed
    /// table [`ProofFailed`]'s Display writes: never a prefix or a parse.
    #[must_use]
    pub fn from_wire(text: &str) -> Option<(FailureCause, FailureStage)> {
        FailureCause::ALL.into_iter().find_map(|cause| {
            FailureStage::ALL
                .into_iter()
                .find(|stage| text == wire_text(cause, *stage))
                .map(|stage| (cause, stage))
        })
    }
}

fn wire_text(cause: FailureCause, stage: FailureStage) -> String {
    format!("controller task failed (cause: {}/{})", cause.code(), stage.code())
}

impl fmt::Display for ProofFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.failure {
            None => f.write_str("controller task failed"),
            Some(failure) => f.write_str(&wire_text(failure.cause, failure.stage)),
        }
    }
}

impl std::error::Error for ProofFailed {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_round_trip_and_merge() {
        for cause in FailureCause::ALL {
            for stage in FailureStage::ALL {
                let failed = ProofFailed {
                    failure: Some(ProvingFailure { stage, cause, detail: "x".into() }),
                };
                assert_eq!(ProofFailed::from_wire(&failed.to_string()), Some((cause, stage)));
                // No wire text reads as an out-of-memory message.
                let text = failed.to_string().to_lowercase();
                for phrase in
                    ["allocation failed", "out of memory", "out of gpu memory", "bad_alloc"]
                {
                    assert!(!text.contains(phrase), "{text}");
                }
            }
        }
        assert_eq!(ProofFailed::from_wire("controller task failed"), None);
        assert_eq!(
            ProofFailed::from_wire("controller task failed (cause: job/completeness) "),
            None
        );

        let id = ProofId::new("merge-test");
        note(&id, ProvingFailure::guest(FailureStage::ShardConstraints, "a"));
        note(
            &id,
            ProvingFailure {
                stage: FailureStage::ShardInteractions,
                cause: FailureCause::Resource,
                detail: "b".into(),
            },
        );
        note(&id, ProvingFailure::guest(FailureStage::Completeness, "c"));
        assert_eq!(take(&id).map(|f| f.cause), Some(FailureCause::Resource));
        assert_eq!(take(&id), None);
        // A noted failure cancels the proof.
        assert!(is_cancelled(&id));
    }

    #[test]
    fn a_cancelled_proof_stays_cancelled_and_a_finished_one_is_forgotten() {
        let live = ProofId::new("cancel-live");
        let flag = cancel_flag(&live);
        assert!(!flag.load(Ordering::Acquire) && !is_cancelled(&live));
        cancel(&live);
        // The flag a shard task already holds is set, and a task that starts now sees it too.
        assert!(flag.load(Ordering::Acquire));
        assert!(cancel_flag(&live).load(Ordering::Acquire));
        assert!(is_cancelled(&live));
        // Forgotten (the id used again), it starts afresh; the old flag stays set.
        forget(&live);
        assert!(!is_cancelled(&live));
        assert!(flag.load(Ordering::Acquire));
        forget(&live);

        let done = ProofId::new("cancel-done");
        let flag = cancel_flag(&done);
        forget(&done);
        assert!(!is_cancelled(&done));
        assert!(!Arc::ptr_eq(&flag, &cancel_flag(&done)));
        forget(&done);
    }
}
