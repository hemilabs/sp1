use std::{
    fmt::{Display, Formatter, Result as FmtResult},
    ops::{Add, AddAssign},
};

use enum_map::{EnumArray, EnumMap};
use hashbrown::HashMap;
use serde::{Deserialize, Serialize};

use crate::{
    events::{generate_execution_report, MemInstrEvent, PrecompileEvent, SyscallEvent},
    ITypeRecord, Opcode, SyscallCode,
};

/// This constant is chosen for backwards compatibility with the V4 gas model: with this factor,
/// the gas costs of op-succinct blocks in V6 will approximately match those in V4.
const GAS_NORMALIZATION_FACTOR: u64 = 191;

/// An execution report.
///
/// The serde format is stable only within a single SP1 version, since `Opcode`/`SyscallCode`
/// gain variants across releases. The serialized `gas` field is the raw value; call
/// [`ExecutionReport::gas`] for the normalized number.
#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReport {
    /// The opcode counts.
    pub opcode_counts: Box<EnumMap<Opcode, u64>>,
    /// The syscall counts.
    pub syscall_counts: Box<EnumMap<SyscallCode, u64>>,
    /// The cycle tracker counts.
    pub cycle_tracker: HashMap<String, u64>,
    /// Tracker for the number of `cycle-tracker-report-*` invocations for a specific label.
    pub invocation_tracker: HashMap<String, u64>,
    /// The unique memory address counts.
    pub touched_memory_addresses: u64,
    /// The final exit code of the execution.
    pub exit_code: u64,
    /// The unnormalized gas, if it was calculated. Should not be accessed directly. Use `gas()` instead.
    pub(crate) gas: Option<u64>,
    /// zk-miner: the deferred-proofs digest the guest committed, as `COMMIT_DEFERRED_PROOFS` words
    /// (all zero unless it verified another SP1 proof, whose proofs the prover must then supply).
    /// `None` when the executor did not keep it (the native executor, or a report of one chunk).
    #[serde(default)]
    pub deferred_proofs_digest: Option<[u32; 8]>,
    /// zk-miner: whether the run can be proven, as far as the executor checked: a guest can execute
    /// cleanly and still do something the prover rejects (see [`Provability::Unprovable`]).
    /// [`Provability::NotTracked`] when the executor did not check (the native executor, or a
    /// report of one gas chunk).
    #[serde(default)]
    pub provability: Provability,
    /// zk-miner: the shards the prover cuts at each threshold the context asked for
    /// (`SP1ContextBuilder::plan_shards`), in that order; empty when none was asked for.
    #[serde(default)]
    pub shard_plans: Vec<crate::plan::TierPlan>,
    /// zk-miner: the integrated provability check's report, when the context asked for it
    /// (`SP1ContextBuilder::provability_check`).
    #[serde(default)]
    pub provability_report: Option<crate::provability::ProvabilityReport>,
}

/// zk-miner: whether an execution can be proven, as far as the executor that ran it checked.
#[derive(Default, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Provability {
    /// The executor did not check (the native executor, or a report of one gas chunk).
    #[default]
    NotTracked,
    /// The executor checked and found nothing that rules out a proof.
    Provable,
    /// The run executed, but its proof must fail, for this reason (the first the executor noted;
    /// see `sp1_core_executor::unprovable`).
    Unprovable(String),
}

impl Provability {
    /// The reason the run cannot be proven, if the executor noted one.
    #[must_use]
    pub fn unprovable_reason(&self) -> Option<&str> {
        match self {
            Self::Unprovable(reason) => Some(reason),
            Self::NotTracked | Self::Provable => None,
        }
    }
}

impl AddAssign for Provability {
    /// A sum is unprovable once a part is (the left part's reason first), provable if a part was
    /// checked, and not tracked only when no part was.
    fn add_assign(&mut self, rhs: Self) {
        let keep = match self {
            Self::Unprovable(_) => true,
            Self::Provable => !matches!(rhs, Self::Unprovable(_)),
            Self::NotTracked => false,
        };
        if !keep {
            *self = rhs;
        }
    }
}

impl ExecutionReport {
    /// Compute the total number of instructions run during the execution.
    #[must_use]
    pub fn total_instruction_count(&self) -> u64 {
        self.opcode_counts.values().sum()
    }

    /// Compute the total number of syscalls made during the execution.
    #[must_use]
    pub fn total_syscall_count(&self) -> u64 {
        self.syscall_counts.values().sum()
    }

    /// The total size expected size (in bytes) of the execution report.
    #[must_use]
    pub fn total_record_size(&self) -> u64 {
        // todo!(n): make this precise.

        // Fix some average bound for each opcode.
        let avg_opcode_record_size = std::mem::size_of::<(MemInstrEvent, ITypeRecord)>();
        let total_opcode_records_size_bytes =
            self.opcode_counts.values().sum::<u64>() * avg_opcode_record_size as u64;

        // Take the maximum size of each precompile + 512 bytes for the vecs
        // todo: can we fix the array sizes in the precompile events?
        let syscall_avg_record_size = std::mem::size_of::<(SyscallEvent, PrecompileEvent)>() + 512;
        let total_syscall_records_size_bytes =
            self.syscall_counts.values().sum::<u64>() * syscall_avg_record_size as u64;

        total_opcode_records_size_bytes + total_syscall_records_size_bytes
    }

    /// Normalize the internal gas so that op-succinct blocks have approximately the same gas
    /// on v4 and v6.
    #[must_use]
    pub fn gas(&self) -> Option<u64> {
        // Using integer arithmetic to avoid f64 precision warnings.
        self.gas.map(|g| g * 10 / GAS_NORMALIZATION_FACTOR)
    }
}

/// Combines two `HashMap`s together. If a key is in both maps, the values are added together.
fn counts_add_assign<K, V>(lhs: &mut EnumMap<K, V>, rhs: EnumMap<K, V>)
where
    K: EnumArray<V>,
    V: AddAssign,
{
    for (k, v) in rhs {
        lhs[k] += v;
    }
}

impl AddAssign for ExecutionReport {
    fn add_assign(&mut self, rhs: Self) {
        counts_add_assign(&mut self.opcode_counts, *rhs.opcode_counts);
        counts_add_assign(&mut self.syscall_counts, *rhs.syscall_counts);
        self.touched_memory_addresses += rhs.touched_memory_addresses;

        // Merge cycle_tracker and invocation_tracker
        for (label, count) in rhs.cycle_tracker {
            *self.cycle_tracker.entry(label).or_insert(0) += count;
        }
        for (label, count) in rhs.invocation_tracker {
            *self.invocation_tracker.entry(label).or_insert(0) += count;
        }

        // Sum gas costs if both have gas
        self.gas = match (self.gas, rhs.gas) {
            (Some(c1), Some(c2)) => Some(c1 + c2),
            (Some(g), None) | (None, Some(g)) => Some(g),
            (None, None) => None,
        };

        // The exit code value must either be `0` or the final exit code, so taking an `OR` works.
        self.exit_code |= rhs.exit_code;
        if rhs.deferred_proofs_digest.is_some() {
            self.deferred_proofs_digest = rhs.deferred_proofs_digest;
        }
        if !rhs.shard_plans.is_empty() {
            self.shard_plans = rhs.shard_plans;
        }
        if rhs.provability_report.is_some() {
            self.provability_report = rhs.provability_report;
        }
        // Once a part is unprovable, the whole run is.
        self.provability += rhs.provability;
    }
}

impl Add for ExecutionReport {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        self += rhs;
        self
    }
}

impl Display for ExecutionReport {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        if let Some(gas) = self.gas() {
            writeln!(f, "gas: {gas:?}")?;
        }
        writeln!(f, "opcode counts ({} total instructions):", self.total_instruction_count())?;
        for line in generate_execution_report(self.opcode_counts.as_ref()) {
            writeln!(f, "  {line}")?;
        }

        writeln!(f, "syscall counts ({} total syscall instructions):", self.total_syscall_count())?;
        for line in generate_execution_report(self.syscall_counts.as_ref()) {
            writeln!(f, "  {line}")?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn populated_report() -> ExecutionReport {
        let mut report = ExecutionReport::default();
        report.opcode_counts[Opcode::ADD] = 7;
        report.opcode_counts[Opcode::SUB] = 3;
        report.syscall_counts[SyscallCode::HALT] = 1;
        report.cycle_tracker.insert("setup".to_string(), 100);
        report.invocation_tracker.insert("setup".to_string(), 2);
        report.touched_memory_addresses = 42;
        report.exit_code = 0;
        report.gas = Some(1_000);
        report
    }

    /// A populated `ExecutionReport` must round-trip through serde's human-readable (JSON) format.
    /// Derived `PartialEq` compares every field, including the `pub(crate)` `gas`.
    #[test]
    fn execution_report_json_round_trip() {
        let report = populated_report();
        let json = serde_json::to_string(&report).expect("serialize");
        let decoded: ExecutionReport = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(report, decoded);
    }

    /// `enum_map`'s `Serialize`/`Deserialize` takes a separate code path for non-human-readable
    /// formats (a fixed-length tuple rather than a map), and SP1 uses bincode for persistence, so
    /// prove the binary path round-trips too.
    #[test]
    fn execution_report_bincode_round_trip() {
        let report = populated_report();
        let bytes = bincode::serialize(&report).expect("serialize");
        let decoded: ExecutionReport = bincode::deserialize(&bytes).expect("deserialize");
        assert_eq!(report, decoded);
    }

    /// The `gas` field is `Option<u64>`; the `None` branch (e.g. a report whose gas was never
    /// computed) must also survive the round trip in both formats.
    #[test]
    fn execution_report_default_and_none_gas_round_trip() {
        let report = ExecutionReport::default();
        assert_eq!(report.gas, None);

        let json: ExecutionReport =
            serde_json::from_str(&serde_json::to_string(&report).expect("ser")).expect("de");
        assert_eq!(report, json);

        let bin: ExecutionReport =
            bincode::deserialize(&bincode::serialize(&report).expect("ser")).expect("de");
        assert_eq!(report, bin);
    }

    /// zk-miner: a part that noted a reason the run cannot be proven marks the sum, whatever the
    /// order, and the first part's reason is kept.
    #[test]
    fn an_unprovable_part_survives_a_sum() {
        use Provability::{NotTracked, Provable, Unprovable};
        let part = |provability| ExecutionReport { provability, ..Default::default() };
        let no = || Unprovable("no".to_string());
        let other = || Unprovable("other".to_string());
        for (a, b, sum) in [
            (NotTracked, NotTracked, NotTracked),
            (no(), Provable, no()),
            (Provable, no(), no()),
            (NotTracked, no(), no()),
            (no(), NotTracked, no()),
            (no(), other(), no()),
            (other(), no(), other()),
            (Provable, NotTracked, Provable),
            (NotTracked, Provable, Provable),
            (Provable, Provable, Provable),
        ] {
            let mut total = part(a.clone());
            total += part(b.clone());
            assert_eq!(total.provability, sum, "{a:?} + {b:?}");
        }
    }

    /// zk-miner: the three states survive both formats (a JSON `null` would merge two of them),
    /// and a report serialized before the field existed reads as not tracked.
    #[test]
    fn provability_round_trips() {
        for provability in
            [Provability::NotTracked, Provability::Provable, Provability::Unprovable("x".into())]
        {
            let report = ExecutionReport { provability, ..populated_report() };
            let json: ExecutionReport =
                serde_json::from_str(&serde_json::to_string(&report).expect("ser")).expect("de");
            assert_eq!(report, json);
            let bin: ExecutionReport =
                bincode::deserialize(&bincode::serialize(&report).expect("ser")).expect("de");
            assert_eq!(report, bin);
        }
        let mut old = serde_json::to_value(populated_report()).expect("ser");
        old.as_object_mut().expect("object").remove("provability");
        let old: ExecutionReport = serde_json::from_value(old).expect("de");
        assert_eq!(old.provability, Provability::NotTracked);
    }
}
