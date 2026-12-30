//! zk-miner: one provability check before proving, stacked on ONE execution.
//!
//! The measurement already runs the program once: the minimal executor cuts its trace into
//! chunks, the gas VMs replay them. [`ProvabilityOpts`] (set with
//! `SP1ContextBuilder::provability_check`) makes the same execution also feed:
//!
//! 1. the executor's own notes (`crate::unprovable`), as today;
//! 2. the completeness predicates on the final state (the compress root's `assert_complete`, the
//!    execution/memory junction, the global memory rows): `sp1_prover::complete`;
//! 3. the shape pass ([`crate::plan::ShardPlanner`]) at every element threshold the job may be
//!    proven at;
//! 4. a final-state global-memory check: the memory shards the controller would emit, built from
//!    the same final state, touched-word bitmap and hints, with the two memory-global chips traced
//!    and their constraints, control-chain balance and address chain checked;
//! 5. a selective precompile check: every precompile event the run makes, traced by the prover's
//!    own tracer and checked against its chips' AIR (constraints, and optionally local
//!    interaction balance);
//! 6. optionally, the full check (`sp1_prover::fullcheck`): every chip of every shard the prover
//!    would prove at one tier, traced on the CPU and checked against the whole AIR, the `LogUp`
//!    balance and the verifier's chain across shards ([`ProvabilityOpts::full_constraints`]). It
//!    runs on a second execution, only after every cheaper layer passed, and is priced from the
//!    shape plan first: above [`FullCheckSetting::cpu_secs_cap`] it refuses without running.
//!
//! Layers 3 and 5 replay the chunks on threads of their own while the executor runs; layers 2 and
//! 4 run on the final state once it halts. The result is a [`ProvabilityReport`]: every layer's
//! verdict and cost, so a refusal names its cause ([`Refusal`]), and the first refusal also becomes
//! `ExecutionReport::provability = Unprovable(..)`, which a caller that only reads that field
//! already refuses.

use serde::{Deserialize, Serialize};

use crate::plan::{PlanError, TierPlan};

/// How much of the precompile check to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecompileCheck {
    /// Do not run it.
    Off,
    /// Row constraints of every precompile record.
    Constraints,
    /// Row constraints plus the record's local interaction balance (the written values are the
    /// ones the chip carries).
    ConstraintsAndInteractions,
}

/// Which precompile codes the precompile check traces and checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrecompileCodes {
    /// Every precompile.
    All,
    /// The field-arithmetic precompiles only (Fp/Fp2, the curves, Edwards, U256). The hashes
    /// (SHA-256 extend/compress, Keccak, Poseidon2) read plain words their notes range-check
    /// exactly; they are still traced for the global-memory words, not checked.
    FieldArithmetic,
}

impl PrecompileCodes {
    /// Whether `code`'s events are checked.
    #[must_use]
    pub fn checks(self, code: crate::SyscallCode) -> bool {
        use crate::SyscallCode as S;
        match self {
            Self::All => true,
            Self::FieldArithmetic => {
                !matches!(code, S::SHA_EXTEND | S::SHA_COMPRESS | S::KECCAK_PERMUTE | S::POSEIDON2)
            }
        }
    }
}

/// What the integrated check runs, and its limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvabilityOpts {
    /// The element thresholds the job may be proven at. Empty: no shape pass.
    pub tiers: Vec<u64>,
    /// The shape pass's core-shard cap per tier ([`PlanError::ShardLimit`] past it).
    pub max_core_shards: u64,
    /// Run the final-state global-memory check.
    pub final_state_balance: bool,
    /// With more memory shards than this, the final-state check traces only the boundary ones:
    /// the first and the last, and any holding a word below 2^16 (a register row, a low hint).
    /// The others are built from the same sorted walk of the touched-word bitmap, so their rows
    /// cannot differ in kind from the checked ones; their counts and address chain are still
    /// checked. `u64::MAX`: trace every memory shard.
    pub final_state_full_shards: u64,
    /// The precompile check.
    pub precompile_check: PrecompileCheck,
    /// The codes it checks.
    pub precompile_codes: PrecompileCodes,
    /// Above this many precompile events, stop checking and refuse with
    /// [`Refusal::PrecompileCap`] (`None`: no cap). The events are known only while the replay
    /// runs, so the check stops at the cap rather than after paying for it.
    pub precompile_event_cap: Option<u64>,
    /// Count the executor's notes as a refusal (the production setting). `false` measures the
    /// other layers alone (tests): their verdicts are then the only ones that refuse.
    pub notes: bool,
    /// Run the full check (layer 6): every shard re-traced on the CPU and checked against the
    /// whole AIR. Costly; off by default.
    pub full_constraints: bool,
    /// How the full check runs, with [`Self::full_constraints`].
    pub full_check: FullCheckSetting,
    /// The most threads the replaying layers use beside the executor (`None`: their defaults).
    pub threads: Option<usize>,
}

impl Default for ProvabilityOpts {
    fn default() -> Self {
        Self {
            tiers: Vec::new(),
            max_core_shards: crate::plan::DEFAULT_MAX_CORE_SHARDS,
            final_state_balance: true,
            final_state_full_shards: 8,
            precompile_check: PrecompileCheck::Constraints,
            precompile_codes: PrecompileCodes::FieldArithmetic,
            precompile_event_cap: None,
            notes: true,
            full_constraints: false,
            full_check: FullCheckSetting::default(),
            threads: None,
        }
    }
}

/// When and how the full check runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullCheckSetting {
    /// The element threshold whose shards it checks (`None`: the largest of
    /// [`ProvabilityOpts::tiers`]). Row-local checks do not depend on the
    /// tier; shard-boundary ones do, and the shape pass covers those at every tier. The tier needs
    /// a plan (it must be one of the tiers) for a cap to price it.
    pub tier: Option<u64>,
    /// Refuse ([`Refusal::FullCheckCap`]) when the predicted cost is above this many CPU-seconds,
    /// before running anything. `None`: no cap.
    pub cpu_secs_cap: Option<u64>,
    /// Generate the dependencies as the GPU provers do (the chips count their byte lookups while
    /// writing their traces) rather than as the CPU prover does.
    pub dependencies_in_trace: bool,
    /// At most this many shard records, with their traces, at once (memory against wall time).
    pub records_in_flight: usize,
}

impl Default for FullCheckSetting {
    fn default() -> Self {
        Self { tier: None, cpu_secs_cap: None, dependencies_in_trace: true, records_in_flight: 2 }
    }
}

/// The layers, in the order a refusal is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Layer {
    /// The executor's notes.
    Notes,
    /// The completeness predicates on the final state.
    Completeness,
    /// The shape pass at the given tiers.
    ShapePlan,
    /// The final-state global-memory check.
    FinalStateBalance,
    /// The selective precompile check.
    Precompiles,
    /// The full check of every shard.
    FullCheck,
}

impl ProvabilityOpts {
    /// Whether these options ask for `layer`. A layer they ask for that does not run is a
    /// refusal ([`Refusal::LayerNotRun`]).
    #[must_use]
    pub fn requests(&self, layer: Layer) -> bool {
        match layer {
            Layer::Notes | Layer::Completeness => true,
            Layer::ShapePlan => !self.tiers.is_empty(),
            Layer::FinalStateBalance => self.final_state_balance,
            Layer::Precompiles => self.precompile_check != PrecompileCheck::Off,
            Layer::FullCheck => self.full_constraints,
        }
    }
}

/// Why a run is refused before proving: the typed cause reported as `failure-cause-v1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum Refusal {
    /// The execution itself failed (cycle cap, executor error, ...).
    #[error("execution failed: {0}")]
    Execution(String),
    /// The executor noted an instruction or syscall the AIR rejects.
    #[error("executor note: {0}")]
    Note(String),
    /// A completeness predicate fails (the compress junction or root checks it).
    #[error("completeness: {0}")]
    Completeness(String),
    /// The prover's splicer, `SplitOpts` or controller fails at this element threshold.
    #[error("shape pass at element threshold {tier}: {error}")]
    Plan {
        /// The element threshold.
        tier: u64,
        /// What fails.
        error: PlanError,
    },
    /// The memory shards the controller would emit fail the memory-global chips.
    #[error("final-state global memory: {0}")]
    FinalStateBalance(String),
    /// A precompile event fails its chip's AIR or trace generation.
    #[error("precompile check: {0}")]
    Precompile(String),
    /// More precompile events than the check's cap.
    #[error("precompile check: more than {cap} precompile events")]
    PrecompileCap {
        /// The cap.
        cap: u64,
    },
    /// A shard fails the full check (a constraint, an interaction, a height).
    #[error("full check: {0}")]
    FullCheck(String),
    /// The full check's predicted cost is above its cap ([`FullCheckSetting::cpu_secs_cap`]).
    #[error("full check: predicted {predicted_cpu_secs} CPU-s, above the cap of {cap}")]
    FullCheckCap {
        /// The predicted CPU-seconds.
        predicted_cpu_secs: u64,
        /// The cap.
        cap: u64,
    },
    /// A layer the options ask for did not run (its inputs were missing on this executor or for
    /// this job, or this build lacks it). The check fails closed: what was not checked does not
    /// pass.
    #[error("the {0:?} layer was asked for but did not run")]
    LayerNotRun(Layer),
}

impl Refusal {
    /// The layer that refused.
    #[must_use]
    pub fn layer(&self) -> Option<Layer> {
        match self {
            Self::Execution(_) => None,
            Self::Note(_) => Some(Layer::Notes),
            Self::Completeness(_) => Some(Layer::Completeness),
            Self::Plan { .. } => Some(Layer::ShapePlan),
            Self::FinalStateBalance(_) => Some(Layer::FinalStateBalance),
            Self::Precompile(_) | Self::PrecompileCap { .. } => Some(Layer::Precompiles),
            Self::FullCheck(_) | Self::FullCheckCap { .. } => Some(Layer::FullCheck),
            Self::LayerNotRun(layer) => Some(*layer),
        }
    }
}

/// One layer's verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerVerdict {
    /// The layer.
    pub layer: Layer,
    /// Whether it ran (it may be switched off, or lack its inputs).
    pub ran: bool,
    /// Its refusal, if it refused.
    pub refusal: Option<Refusal>,
    /// Its own wall time in microseconds: on its own thread for the replaying layers (3, 5),
    /// which overlap the execution; after the halt for the others.
    pub micros: u64,
    /// Counters, for logs (events, shards, rows checked).
    pub detail: String,
}

/// The integrated check's result.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvabilityReport {
    /// Every layer's verdict, in [`Layer`] order.
    pub layers: Vec<LayerVerdict>,
    /// The shape pass's plans, one per tier in [`ProvabilityOpts::tiers`] order.
    pub tier_plans: Vec<TierPlan>,
    /// The precompile events the precompile check saw.
    pub precompile_events: u64,
    /// The memory shards the final-state check built (at the smallest tier).
    pub memory_shards: u64,
    /// The wall time from the start of the execution to the end of the last layer, microseconds.
    pub total_micros: u64,
    /// The wall time the execution (executor plus gas VMs) took, microseconds.
    pub execute_micros: u64,
}

impl ProvabilityReport {
    /// The first refusal, in [`Layer`] order.
    #[must_use]
    pub fn first_refusal(&self) -> Option<&Refusal> {
        self.layers.iter().find_map(|l| l.refusal.as_ref())
    }

    /// The verdict of `layer`, if it is in the report.
    #[must_use]
    pub fn layer(&self, layer: Layer) -> Option<&LayerVerdict> {
        self.layers.iter().find(|l| l.layer == layer)
    }
}
