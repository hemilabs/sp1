use crate::{air::SP1AirBuilder, InteractionKind};
use hashbrown::HashMap;
use slop_algebra::AbstractField;

/// A record that can be proven by a machine.
pub trait MachineRecord: Default + Sized + Send + Sync + Clone {
    /// The statistics of the record.
    fn stats(&self) -> HashMap<String, usize>;

    /// Appends two records together.
    fn append(&mut self, other: &mut Self);

    /// Called when the prover is done with the record, so that it can keep its allocations for
    /// the next records. Dropping it is the default.
    fn recycle(self) {}

    /// Whether the record's dependencies leave out those of the chips that generate them in their
    /// traces (`MachineAir::dependencies_in_trace`), which only a trace generator that runs those
    /// chips first (`generate_trace_into_with_dependencies`) can trace correctly.
    fn dependencies_in_trace(&self) -> bool {
        false
    }

    /// zk-miner: the flag that cancels the proof this record belongs to, if it has one. A shard
    /// prover checks it between its phases and stops a cancelled shard
    /// (`prover::ShardCancelled`).
    fn cancel_flag(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        None
    }

    /// Returns the public values of the record.
    fn public_values<F: AbstractField>(&self) -> Vec<F>;

    // /// Extracts the global cumulative sum from the public values.
    // fn global_cumulative_sum<F: Field>(public_values: &[F]) -> SepticDigest<F>;

    /// Constrains the public values of the record.
    fn eval_public_values<AB: SP1AirBuilder>(builder: &mut AB);

    /// The interaction kinds that appear in `eval_public_values`. Needed so that the shard verifier
    /// knows how much randomness to allocate for the `LogUpGkr` `beta_seed` challenge.
    fn interactions_in_public_values() -> Vec<InteractionKind>;
}

/// This exists only for the zerocheck unit test on `MinimalAddChip`.
impl MachineRecord for Vec<(u32, u32, u32)> {
    fn stats(&self) -> HashMap<String, usize> {
        let mut map = HashMap::new();
        map.insert("num_addi".to_string(), self.len());
        map
    }

    fn append(&mut self, other: &mut Self) {
        self.append(other);
    }

    fn public_values<F: AbstractField>(&self) -> Vec<F> {
        vec![]
    }

    fn eval_public_values<AB: SP1AirBuilder>(_builder: &mut AB) {}

    fn interactions_in_public_values() -> Vec<InteractionKind> {
        vec![]
    }
}
