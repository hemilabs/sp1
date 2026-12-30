//! zk-miner: completeness predicates on the executor's final state.
//!
//! The compress tree checks the run as a whole: every reduce chains its children's public values
//! (`recursion/circuit/src/machine/compress.rs`) and the root runs `assert_complete`
//! (`machine/complete.rs`). The guest-controlled inputs of those checks are functions of the
//! run's final state, so they are evaluated before proving: [`junction_check`] mirrors the chain
//! check between the last execution shard and the first global memory shard (whose public values
//! the controller sets), [`predicted_root_public_values`] builds the root's public values as the
//! compress tree accumulates them, and [`completeness_check`] runs the circuit's root assertions
//! on them natively ([`check_complete_native`], kept equal to the circuit by a differential test),
//! plus the timestamp range the core shards check.

use slop_algebra::AbstractField;
use sp1_core_executor::ExecutorFinalState;
#[cfg(test)]
use sp1_core_executor::HALT_PC;
use sp1_hypercube::septic_digest::SepticDigest;
use sp1_primitives::SP1Field;
use sp1_recursion_circuit::machine::{check_complete_native, CompleteViolation};
use sp1_recursion_executor::RecursionPublicValues;

type F = SP1Field;

/// The inputs of [`completeness_check`]: the portable executor's final state, the gas VM's
/// register timestamps (the same `FinalVmState` the controller emits the register rows from), and
/// the request.
#[derive(Debug, Clone, Copy)]
pub struct CompletenessInput {
    /// The portable executor's final state.
    pub state: ExecutorFinalState,
    /// Bit `i` set: register `i`'s final timestamp is non-zero, so the controller emits its global
    /// init and finalize rows. `None` when unknown (no gas VM final state).
    pub registers_touched: Option<u32>,
    /// The final timestamp (`clk`), when known.
    pub final_timestamp: Option<u64>,
    /// The number of deferred proofs the prover is given.
    pub num_deferred_proofs: usize,
}

/// A reduce's chain check (`machine/compress.rs`) between the last execution shard and the first
/// global memory shard. The controller builds every memory shard's public values from the final
/// state with both commit flags set and the deferred digest the prover reconstructs from the
/// proofs it was given (`PublicValues::update_finalized_state`, `worker/prover/core.rs`), so the
/// execution shards must arrive there with the same values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JunctionViolation {
    /// No constrained `COMMIT` ran: `commit_syscall` 0 meets the memory shard's `prev` 1.
    CommitFlag,
    /// No `COMMIT_DEFERRED_PROOFS` ran.
    DeferredFlag,
    /// The committed deferred-proofs digest is not the digest of the deferred proofs given (zero
    /// with none).
    DeferredDigest,
}

/// A completeness predicate the run's final state violates, by the check it belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompletenessFailure {
    /// The chain check between the last execution shard and the first memory shard (in a reduce,
    /// or in the root when the run has two shards).
    Junction(Vec<JunctionViolation>),
    /// The compress root's `assert_complete`.
    Root(Vec<CompleteViolation>),
    /// The final timestamp does not fit the public values' 48-bit limbs.
    Timestamp(u64),
}

impl std::fmt::Display for CompletenessFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Junction(v) => write!(
                f,
                "the compress tree's check between the last execution shard and the memory \
                 shards fails: {v:?}"
            ),
            Self::Root(v) => write!(f, "the compress root's completeness check fails: {v:?}"),
            Self::Timestamp(ts) => write!(f, "the final timestamp {ts} is at or above 2^48"),
        }
    }
}

fn limbs16(x: u64) -> [F; 3] {
    [0, 16, 32].map(|s| F::from_canonical_u64((x >> s) & 0xffff))
}

/// A timestamp as the public values carry it: `[high >> 8, high & 0xff, low >> 16, low & 0xffff]`
/// with `high = ts >> 24`, `low = ts & 0xff_ffff`.
fn timestamp_limbs(ts: u64) -> [F; 4] {
    let (high, low) = (ts >> 24, ts & 0xff_ffff);
    [high >> 8, high & 0xff, low >> 16, low & 0xffff].map(F::from_canonical_u64)
}

/// The root (complete) compress proof's public values as the compress tree would accumulate them
/// from this run, in the fields `assert_complete` reads. Host-chosen values (vk digest, vk root,
/// nonce, pc start, shard count) are left at zero: they are not guest-controlled and
/// `assert_complete` does not read them. `last_init_addr`/`last_finalize_addr` are the highest
/// register row (a lower bound: memory rows only raise them), which decides the `!= 0` assertions.
#[must_use]
pub fn predicted_root_public_values(input: &CompletenessInput) -> RecursionPublicValues<F> {
    let s = &input.state;
    // The register rows the controller emits (`emit_global_memory_shards`); a halted
    // run read t0 at its HALT ecall.
    let touched = input.registers_touched.unwrap_or(1 << 5) | 1;
    let highest_register = if touched == 0 { 0 } else { 31 - u64::from(touched.leading_zeros()) };
    // The global sum: zero when every word some shard accesses is initialized and finalized once
    // (it then telescopes). The executor tracks the two ways it does not.
    let mut global_cumulative_sum = SepticDigest::<F>::zero();
    if s.global_memory_unbalanced.is_some() {
        global_cumulative_sum.0.x.0[0] += F::one();
    }
    RecursionPublicValues::<F> {
        // First execution shard: the AIR forces these (`record.rs` `eval_first_execution_shard`),
        // and the controller starts there.
        initial_timestamp: timestamp_limbs(1),
        contains_first_shard: F::one(),
        is_complete: F::one(),
        next_pc: limbs16(s.pc),
        last_timestamp: input.final_timestamp.map_or([F::zero(); 4], timestamp_limbs),
        committed_value_digest: s
            .public_value_digest
            .map(|w| w.to_le_bytes().map(F::from_canonical_u8)),
        exit_code: F::from_wrapped_u32(s.exit_code),
        // The root's last shards are the global memory shards, whose public values the controller
        // sets: both commit flags 1, the deferred digest the reconstructed one (zero with no
        // deferred proofs; with some it hashes their public values, not predicted here, so taken
        // as matching). `junction_check` checks the execution shards' values against these.
        commit_syscall: F::one(),
        commit_deferred_syscall: F::one(),
        deferred_proof: F::from_canonical_usize(input.num_deferred_proofs),
        last_init_addr: limbs16(highest_register),
        last_finalize_addr: limbs16(highest_register),
        global_cumulative_sum,
        ..Default::default()
    }
}

/// The chain check between the last execution shard (the executor's final values) and the first
/// memory shard (the controller's), in the values the run decides. The committed digest, pc,
/// timestamp and exit code of both come from the same final state.
pub fn junction_check(input: &CompletenessInput) -> Result<(), Vec<JunctionViolation>> {
    let s = &input.state;
    let mut out = Vec::new();
    if s.public_value_digest_written == 0 {
        out.push(JunctionViolation::CommitFlag);
    }
    if s.deferred_proofs_digest_written == 0 {
        out.push(JunctionViolation::DeferredFlag);
    }
    // With no deferred proofs given, the reconstructed digest is zero.
    if input.num_deferred_proofs == 0 && s.deferred_proofs_digest.iter().any(|w| *w != 0) {
        out.push(JunctionViolation::DeferredDigest);
    }
    if out.is_empty() {
        Ok(())
    } else {
        Err(out)
    }
}

/// Every completeness predicate the executor's final state decides: the chain check into the
/// memory shards, the compress root's `assert_complete` (exact mirror) and the whole-run rows of
/// the core shards. `Ok` if all hold. Per-instruction AIR checks (the `unprovable` notes), shard
/// shapes and the splicer (the shape pass) are checked elsewhere.
pub fn completeness_check(input: &CompletenessInput) -> Result<(), Vec<CompletenessFailure>> {
    let mut failures = Vec::new();
    if let Some(ts) = input.final_timestamp {
        if ts >= 1 << 48 {
            failures.push(CompletenessFailure::Timestamp(ts));
        }
    }
    if let Err(v) = junction_check(input) {
        failures.push(CompletenessFailure::Junction(v));
    }
    if let Err(v) = check_complete_native(&predicted_root_public_values(input)) {
        failures.push(CompletenessFailure::Root(v));
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halted() -> CompletenessInput {
        CompletenessInput {
            state: ExecutorFinalState {
                pc: HALT_PC,
                exit_code: 0,
                public_value_digest_written: 0xff,
                deferred_proofs_digest_written: 0xff,
                public_value_digest: [7; 8],
                deferred_proofs_digest: [0; 8],
                global_memory_unbalanced: None,
            },
            registers_touched: Some(1 | 1 << 5 | 1 << 10 | 1 << 11),
            final_timestamp: Some(1 + 8 * 1000),
            num_deferred_proofs: 0,
        }
    }

    #[test]
    fn predicates_on_the_final_state() {
        use CompleteViolation as V;
        assert_eq!(completeness_check(&halted()), Ok(()));
        let root = |v| Err(vec![CompletenessFailure::Root(v)]);
        let junction = |v| Err(vec![CompletenessFailure::Junction(v)]);
        use JunctionViolation as J;
        let mut no_deferred = halted();
        no_deferred.state.deferred_proofs_digest_written = 0;
        assert_eq!(completeness_check(&no_deferred), junction(vec![J::DeferredFlag]));
        let mut one_word = halted();
        one_word.state.deferred_proofs_digest_written = 0b100;
        assert_eq!(completeness_check(&one_word), Ok(()));
        let mut no_commit = halted();
        no_commit.state.public_value_digest_written = 0;
        assert_eq!(completeness_check(&no_commit), junction(vec![J::CommitFlag]));
        let mut digest = halted();
        digest.state.deferred_proofs_digest[3] = 1;
        assert_eq!(completeness_check(&digest), junction(vec![J::DeferredDigest]));
        let mut running = halted();
        running.state.pc = 0x7800_1000;
        assert_eq!(completeness_check(&running), root(vec![V::NextPc]));
        let mut unbalanced = halted();
        unbalanced.state.global_memory_unbalanced = Some("x");
        assert_eq!(completeness_check(&unbalanced), root(vec![V::GlobalCumulativeSum]));
        let mut t0_only = halted();
        t0_only.registers_touched = Some(1 << 5);
        assert_eq!(completeness_check(&t0_only), Ok(()));
        let mut unknown = halted();
        unknown.registers_touched = None;
        assert_eq!(completeness_check(&unknown), Ok(()));
        let mut late = halted();
        late.final_timestamp = Some(1 << 48 | 1);
        assert_eq!(
            completeness_check(&late),
            Err(vec![CompletenessFailure::Timestamp(1 << 48 | 1)])
        );
    }
}
