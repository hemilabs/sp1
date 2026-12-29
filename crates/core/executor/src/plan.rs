//! Shard planning: the shards the prover's controller cuts for a run, at each of several element
//! thresholds, from one execution, without proving.
//!
//! The controller (`sp1-prover`, `worker/controller`) proves three kinds of shards:
//!
//! - **core shards**, cut by [`SplicingVM`] (its [`ShapeChecker`]) at the element threshold less
//!   [`crate::HALT_AREA`] and the height threshold less [`crate::HALT_HEIGHT`], with the shard left
//!   open at the end of a trace chunk carried into the next chunk (`OpenShard`), so the cuts do not
//!   depend on the chunking;
//! - **global memory shards**: every touched, hint and memory-image word, plus each register with a
//!   non-zero final timestamp, finalized (and initialized unless it is an image word), cut every
//!   [`SplitOpts::memory`] events (`controller/global.rs`); page-prot shards likewise for untrusted
//!   programs ([`SplitOpts::page_prot`]);
//! - **precompile shards**: each deferred precompile code's events, cut every
//!   [`SplitOpts::syscall_threshold`] events (`controller/precompiles.rs`,
//!   `DeferredEvents::split`).
//!
//! The controller never packs global memory or precompile events into the last core shard (only the
//! test harness, `sp1_core_machine::utils::prove`, does, with [`SplitOpts::pack_trace_threshold`]).
//!
//! [`ShardPlanner`] replays the trace chunks of an execution through the prover's own
//! [`SplicingVM`] once per threshold (in parallel), carrying the open shard across chunks, then
//! derives the memory and precompile shards from the touched set, the hints, the image, the final
//! registers and the deferred event counts. It reports, per threshold, the shard counts and the
//! trace area (cells), and the first error the prover's sharding reports at that threshold:
//!
//! - [`PlanError::Split`]: the prover's [`SplitError`] at this threshold: the program's
//!   preprocessed area exceeds it ([`SplitOpts::try_new`]), or a deferred precompile's split
//!   threshold rounds down to 0 (a large program on a small threshold);
//! - [`PlanError::CommitLongBeforeHalt`]: the splicer's error for a shard that holds a COMMIT and
//!   outgrew the room kept for the halt;
//! - [`PlanError::PageProtThresholdZero`]: page-prot events with a page-prot threshold of 0, which
//!   the controller then never emits;
//! - [`PlanError::Splicing`], [`PlanError::Panicked`]: any other splicer error or panic;
//! - [`PlanError::NoTraceChunks`], [`PlanError::EndedInsideShard`]: the controller's own checks;
//! - [`PlanError::ShardLimit`]: more core shards than the planner was told to count (the planner
//!   stops replaying that threshold; the prover would prove them all).
//!
//! The area is the [`ShapeChecker`]'s estimate (the one the cuts use), without its per-shard slack
//! for padding and the last cycle, plus the preprocessed area every shard carries (Program, Byte,
//! Range). It is an upper bound on what the shard's traces hold.

use std::{panic::AssertUnwindSafe, sync::Arc};

use enum_map::EnumMap;
use serde::{Deserialize, Serialize};
use sp1_hypercube::air::PROOF_NONCE_NUM_WORDS;
use sp1_jit::MinimalTrace;

use crate::{
    chunked_memory_init_events, cost_and_height_per_syscall,
    events::MemoryRecord,
    rv64im_costs,
    vm::{
        memory::{CompressedMemory, CompressedPages},
        results::CycleResult,
        shapes::{ShapeChecker, MAXIMUM_CYCLE_AREA, MAXIMUM_PADDING_AREA},
    },
    ExecutionError, MinimalExecutorEnum, Program, RiscvAirId, SP1CoreOpts, SplicingVM, SplitError,
    SplitOpts, SupervisorMode, SyscallCode, UserMode,
};

/// The default cap on the core shards a [`ShardPlanner`] counts per threshold: past it the
/// threshold's plan is [`PlanError::ShardLimit`].
///
/// Programs cut about 0.8 core shards per million gas at 67M elements and 0.14 at 402M, so
/// 65,536 shards is about 80 billion gas at the smallest tier. A cut costs the planner a fresh
/// [`ShapeChecker`] (about 2 MiB zeroed), so the cap also bounds the planner's own time on a
/// program that cuts a shard every instruction.
pub const DEFAULT_MAX_CORE_SHARDS: u64 = 1 << 16;

/// Why a threshold's sharding is invalid, or why the planner stopped there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum PlanError {
    /// The run's deferred events do not split at this threshold (`SplitOpts::try_new`,
    /// `DeferredEvents::split`).
    #[error("the prover cannot split the shards: {0}")]
    Split(#[from] SplitError),
    /// The splicer's `commit_long_before_halt`: a COMMIT long before the HALT.
    #[error("the splicer fails: a commit syscall long before the halt (at clk {clk})")]
    CommitLongBeforeHalt {
        /// The VM clock where the splicer failed.
        clk: u64,
    },
    /// Any other splicer error.
    #[error("the splicer fails: {0}")]
    Splicing(String),
    /// The splicer panicked.
    #[error("the splicer panicked: {0}")]
    Panicked(String),
    /// Page-prot events with a page-prot split threshold of 0.
    #[error("{events} page-prot events with a page-prot threshold of 0")]
    PageProtThresholdZero {
        /// The page-prot finalize events.
        events: u64,
    },
    /// The execution produced no trace chunk (the controller's "zero trace chunks").
    #[error("the execution produced no trace chunk")]
    NoTraceChunks,
    /// The last trace chunk ended inside a shard, without the halt (the controller's check).
    #[error("the last trace chunk ended inside a shard")]
    EndedInsideShard,
    /// More core shards than the planner counts.
    #[error("more than {limit} core shards (the planner stopped counting)")]
    ShardLimit {
        /// The cap.
        limit: u64,
    },
}

/// The shards the prover cuts at one element threshold.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierPlan {
    /// The element threshold (`SP1CoreOpts::sharding_threshold.element_threshold`).
    pub element_threshold: u64,
    /// The preprocessed area every shard carries: Program, Byte and Range.
    pub fixed_area: u64,
    /// Core shards.
    pub core_shards: u64,
    /// Their trace area, fixed area included.
    pub core_area: u64,
    /// The largest core shard's area.
    pub core_area_max: u64,
    /// Global memory shards.
    pub memory_shards: u64,
    /// Their trace area, fixed area included.
    pub memory_area: u64,
    /// Memory initialize events.
    pub memory_init_events: u64,
    /// Memory finalize events.
    pub memory_finalize_events: u64,
    /// Page-prot shards (untrusted programs only).
    pub page_prot_shards: u64,
    /// Their trace area, fixed area included.
    pub page_prot_area: u64,
    /// Precompile shards, all codes.
    pub precompile_shards: u64,
    /// Their trace area, fixed area included.
    pub precompile_area: u64,
    /// Per deferred precompile code: (events, shards).
    pub precompiles: Vec<(SyscallCode, u64, u64)>,
    /// Cycles replayed.
    pub cycles: u64,
    /// The first error at this threshold. The counts above are then partial.
    pub error: Option<PlanError>,
}

impl TierPlan {
    /// All shards.
    #[must_use]
    pub fn shards(&self) -> u64 {
        self.core_shards + self.memory_shards + self.page_prot_shards + self.precompile_shards
    }

    /// All trace area.
    #[must_use]
    pub fn area(&self) -> u64 {
        self.core_area + self.memory_area + self.page_prot_area + self.precompile_area
    }
}

/// The preprocessed area every shard of `program` carries (as `SplitOpts::try_new` and
/// `ShapeChecker::new` compute it).
#[must_use]
pub fn fixed_trace_area(program: &Program) -> u64 {
    SplitOpts::fixed_trace_area(program.instructions.len())
}

/// The open shard a threshold carries from one chunk into the next.
enum Carried {
    Supervisor(ShapeChecker<SupervisorMode>),
    User(ShapeChecker<UserMode>),
}

/// One threshold's replay state.
struct Tier {
    opts: SP1CoreOpts,
    split: Option<SplitOpts>,
    carried: Option<Carried>,
    touched: CompressedMemory,
    pages: CompressedPages,
    deferred: EnumMap<SyscallCode, u64>,
    registers: Option<[MemoryRecord; 32]>,
    plan: TierPlan,
    halted: bool,
}

impl Tier {
    fn active(&self) -> bool {
        self.plan.error.is_none() && !self.halted
    }
}

/// Replays an execution's trace chunks, in order, at several element thresholds; see the module
/// docs.
///
/// Feed it every chunk of one execution with [`ShardPlanner::push_chunk`], in order (the chunk
/// size does not change the result), then call [`ShardPlanner::finish`] with the executor's hints.
pub struct ShardPlanner {
    program: Arc<Program>,
    nonce: [u32; PROOF_NONCE_NUM_WORDS],
    tiers: Vec<Tier>,
    max_core_shards: u64,
    chunks: u64,
    parallel: bool,
}

impl ShardPlanner {
    /// A planner for `program` at each of `element_thresholds`, with `opts` otherwise as the prover
    /// runs (its height threshold and retained precompiles matter; its element threshold is
    /// replaced). `nonce` is the proof nonce (it changes no cut).
    #[must_use]
    pub fn new(
        program: Arc<Program>,
        opts: &SP1CoreOpts,
        element_thresholds: &[u64],
        nonce: [u32; PROOF_NONCE_NUM_WORDS],
    ) -> Self {
        let fixed = fixed_trace_area(&program);
        let tiers = element_thresholds
            .iter()
            .map(|&t| {
                let mut opts = opts.clone();
                opts.sharding_threshold.element_threshold = t;
                let mut plan =
                    TierPlan { element_threshold: t, fixed_area: fixed, ..Default::default() };
                // The prover builds these at the proof's start, and fails there if it cannot.
                let split = match SplitOpts::try_new(
                    &opts,
                    program.instructions.len(),
                    program.enable_untrusted_programs,
                ) {
                    Ok(split) => Some(split),
                    Err(e) => {
                        plan.error = Some(e.into());
                        None
                    }
                };
                Tier {
                    opts,
                    split,
                    carried: None,
                    touched: CompressedMemory::new(),
                    pages: CompressedPages::new(),
                    deferred: EnumMap::default(),
                    registers: None,
                    plan,
                    halted: false,
                }
            })
            .collect();
        Self {
            program,
            nonce,
            tiers,
            max_core_shards: DEFAULT_MAX_CORE_SHARDS,
            chunks: 0,
            parallel: true,
        }
    }

    /// Count at most `limit` core shards per threshold (default [`DEFAULT_MAX_CORE_SHARDS`]).
    #[must_use]
    pub fn with_max_core_shards(mut self, limit: u64) -> Self {
        self.max_core_shards = limit;
        self
    }

    /// Replay the thresholds one after another rather than on one thread each.
    #[must_use]
    pub fn sequential(mut self) -> Self {
        self.parallel = false;
        self
    }

    /// Whether any threshold still replays (none has halted, failed or hit the cap).
    #[must_use]
    pub fn active(&self) -> bool {
        self.tiers.iter().any(Tier::active)
    }

    /// Replay the next trace chunk of the execution at every threshold still active.
    pub fn push_chunk<T: MinimalTrace + Sync>(&mut self, chunk: &T) {
        self.chunks += 1;
        let (program, nonce, limit) = (&self.program, self.nonce, self.max_core_shards);
        let active: Vec<&mut Tier> = self.tiers.iter_mut().filter(|t| t.active()).collect();
        if self.parallel && active.len() > 1 {
            std::thread::scope(|s| {
                for tier in active {
                    s.spawn(move || replay(tier, program, chunk, nonce, limit));
                }
            });
        } else {
            for tier in active {
                replay(tier, program, chunk, nonce, limit);
            }
        }
    }

    /// The plans, once every chunk was pushed. `hints` are the executor's hints (address, bytes),
    /// as the controller reads them (`MinimalExecutorRunner::hints`).
    #[must_use]
    pub fn finish(self, hints: &[(u64, Vec<u8>)]) -> Vec<TierPlan> {
        self.finish_with_touched(hints).0
    }

    /// [`ShardPlanner::finish`], also returning the words the splicer marked touched (before the
    /// hints and the image are added), as the controller's `TouchedAddresses` union them: what a
    /// global-memory check before proving needs to emit the memory shards the controller would.
    /// `None` when no threshold replayed to the halt.
    #[must_use]
    pub fn finish_with_touched(
        self,
        hints: &[(u64, Vec<u8>)],
    ) -> (Vec<TierPlan>, Option<CompressedMemory>) {
        let Self { program, mut tiers, chunks, .. } = self;
        let mut splicer_touched = None;
        let costs = rv64im_costs();
        let fixed = fixed_trace_area(&program);
        let page_protect = program.enable_untrusted_programs;

        // The touched words are the same at every threshold that replayed to the halt; take them
        // from the first, and add the hints and the image (`controller/global.rs`).
        let words = tiers.iter_mut().find(|t| t.halted && t.plan.error.is_none()).map(|t| {
            let mut touched = std::mem::replace(&mut t.touched, CompressedMemory::new());
            let mut copy = CompressedMemory::new();
            copy.merge(&touched);
            splicer_touched = Some(copy);
            for (addr, bytes) in hints {
                for event in chunked_memory_init_events(*addr, bytes) {
                    touched.insert(event.addr, true);
                }
            }
            let touched_n = touched.count_set() as u64;
            // |touched ∩ image|, walking the smaller side.
            let image = &program.memory_image;
            let both = if (touched_n as usize) < image.len() {
                touched.is_set().iter().filter(|a| image.contains_key(*a)).count() as u64
            } else {
                image.keys().filter(|&&a| touched.get(a)).count() as u64
            };
            let bitmap_n = touched_n + image.len() as u64 - both;
            // Registers use their index as the address and override a bitmap word there: only the
            // 8-aligned indices 0, 8, 16 and 24 can collide.
            let low: Vec<(u64, bool, bool)> = [0u64, 8, 16, 24]
                .iter()
                .map(|&a| (a, touched.get(a) || image.contains_key(&a), image.contains_key(&a)))
                .collect();
            let pages = std::mem::replace(&mut t.pages, CompressedPages::new());
            (bitmap_n, image.len() as u64, low, pages)
        });

        let per_memory = (costs[&RiscvAirId::MemoryGlobalInit] + costs[&RiscvAirId::Global]) as u64;
        let per_page_prot =
            (costs[&RiscvAirId::PageProtGlobalInit] + costs[&RiscvAirId::Global]) as u64;

        let plans = tiers
            .into_iter()
            .map(|mut tier| {
                if tier.plan.error.is_none() && chunks == 0 {
                    tier.plan.error = Some(PlanError::NoTraceChunks);
                }
                if tier.plan.error.is_none() && !tier.halted {
                    tier.plan.error = Some(PlanError::EndedInsideShard);
                }
                let (Some(split), Some((bitmap_n, image_n, low, pages)), None) =
                    (tier.split.as_ref(), words.as_ref(), tier.plan.error.as_ref())
                else {
                    return tier.plan;
                };
                let p = &mut tier.plan;

                // Global memory (`emit_global_memory_shards`).
                // The registers, as `emit_global_memory_shards` emits them.
                let regs = tier.registers.expect("a halted replay records its registers");
                let emitted = |i: usize| i == 0 || regs[i].timestamp != 0;
                let reg_n = (0..32).filter(|&i| emitted(i)).count() as u64;
                let mut collide = 0u64;
                let mut collide_image = 0u64;
                for &(a, in_bitmap, in_image) in low {
                    if emitted(a as usize) && in_bitmap {
                        collide += 1;
                        collide_image += u64::from(in_image);
                    }
                }
                let n_final = bitmap_n + reg_n - collide;
                // Non-register bitmap words that are not image words get an init event.
                let n_init = reg_n + (bitmap_n - collide) - (image_n - collide_image);
                p.memory_init_events = n_init;
                p.memory_finalize_events = n_final;
                // A shard is flushed once `threshold` finalize events are buffered (finalize
                // always leads init); with a threshold of 0, after every event.
                p.memory_shards =
                    if split.memory == 0 { n_final } else { n_final.div_ceil(split.memory as u64) };
                p.memory_area = p.memory_shards * fixed + (n_init + n_final) * per_memory;

                // Page prot (untrusted programs).
                if page_protect {
                    let mut pages = pages.is_set();
                    pages.extend(program.page_prot_image.keys().copied());
                    pages.sort_unstable();
                    pages.dedup();
                    let pp_final = pages.len() as u64;
                    let pp_init =
                        pages.iter().filter(|i| !program.page_prot_image.contains_key(*i)).count()
                            as u64;
                    if split.page_prot == 0 {
                        if pp_final > 0 {
                            p.error = Some(PlanError::PageProtThresholdZero { events: pp_final });
                        }
                    } else {
                        p.page_prot_shards = pp_final.div_ceil(split.page_prot as u64);
                        p.page_prot_area =
                            p.page_prot_shards * fixed + (pp_init + pp_final) * per_page_prot;
                    }
                }

                // Precompiles (`DeferredEvents::split`): ceil(events / threshold) per code.
                for (code, n) in tier.deferred.iter().filter(|(_, n)| **n > 0) {
                    let threshold = match split.syscall_threshold_for(code, *n as usize) {
                        Ok(threshold) => threshold as u64,
                        Err(e) => {
                            p.error.get_or_insert(e.into());
                            continue;
                        }
                    };
                    let (cost, _) = cost_and_height_per_syscall(code, &costs, page_protect);
                    let shards = n.div_ceil(threshold);
                    p.precompiles.push((code, *n, shards));
                    p.precompile_shards += shards;
                    p.precompile_area += shards * fixed + n * cost as u64;
                }
                tier.plan
            })
            .collect();
        (plans, splicer_touched)
    }
}

/// The message of a caught panic.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

fn splice_error(e: ExecutionError, clk: u64) -> PlanError {
    match e {
        ExecutionError::CommitLongBeforeHalt() => PlanError::CommitLongBeforeHalt { clk },
        ExecutionError::Split(e) => PlanError::Split(e),
        e => PlanError::Splicing(e.to_string()),
    }
}

/// One mode's replay loop (the two `SplicingVM`s share no `execute`).
macro_rules! replay_mode {
    (
        $mode:ty,
        $variant:ident,
        $tier:ident,
        $program:ident,
        $chunk:ident,
        $nonce:ident,
        $limit:ident
    ) => {{
        let slack = MAXIMUM_PADDING_AREA + MAXIMUM_CYCLE_AREA;
        let mut vm = SplicingVM::<$mode>::new(
            $chunk,
            $program.clone(),
            &mut $tier.touched,
            &mut $tier.pages,
            $nonce,
            $tier.opts.clone(),
        );
        vm.carry_open_shard = true;
        match $tier.carried.take() {
            Some(Carried::$variant(checker)) => vm.shape_checker = checker,
            Some(_) => unreachable!("one program, one mode"),
            None => {}
        }
        let plan = &mut $tier.plan;
        let close = |area: u64, plan: &mut TierPlan| {
            let area = area.saturating_sub(slack);
            plan.core_shards += 1;
            plan.core_area += area;
            plan.core_area_max = plan.core_area_max.max(area);
        };
        let start = vm.core.global_clk();
        loop {
            match vm.execute() {
                Ok(CycleResult::ShardBoundary) => {
                    close(vm.last_shard_area, plan);
                    if plan.core_shards >= $limit {
                        plan.error = Some(PlanError::ShardLimit { limit: $limit });
                        break;
                    }
                }
                Ok(CycleResult::TraceEnd) => {
                    // Keep the open shard for the next chunk.
                    let fresh = ShapeChecker::<$mode>::new(
                        $program.instructions.len() as u64,
                        0,
                        $tier.opts.sharding_threshold,
                    );
                    $tier.carried =
                        Some(Carried::$variant(std::mem::replace(&mut vm.shape_checker, fresh)));
                    break;
                }
                Ok(CycleResult::Done(_)) => {
                    close(vm.shape_checker.trace_area(), plan);
                    $tier.registers = Some(*vm.core.registers());
                    $tier.halted = true;
                    break;
                }
                Err(e) => {
                    plan.error = Some(splice_error(e, vm.core.clk()));
                    break;
                }
            }
        }
        plan.cycles += vm.core.global_clk() - start;
        for (code, n) in vm.deferred_events.iter() {
            $tier.deferred[code] += *n;
        }
    }};
}

/// Replays `chunk` at one threshold, resuming the shard carried from the previous chunk.
fn replay<T: MinimalTrace>(
    tier: &mut Tier,
    program: &Arc<Program>,
    chunk: &T,
    nonce: [u32; PROOF_NONCE_NUM_WORDS],
    limit: u64,
) {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if program.enable_untrusted_programs {
            replay_mode!(UserMode, User, tier, program, chunk, nonce, limit);
        } else {
            replay_mode!(SupervisorMode, Supervisor, tier, program, chunk, nonce, limit);
        }
    }));
    if let Err(payload) = result {
        tier.plan.error = Some(PlanError::Panicked(panic_message(payload.as_ref())));
    }
}

/// Execute `program` on `inputs` with the portable executor in chunks of `chunk_entries` memory
/// entries, and plan its shards at each of `element_thresholds` (see [`ShardPlanner`]).
///
/// A caller that already executes the program can feed its own chunks to a [`ShardPlanner`]
/// instead, so one execution serves both.
///
/// # Errors
///
/// The executor's error, if the execution fails.
pub fn plan_execution(
    program: Arc<Program>,
    inputs: &[Vec<u8>],
    opts: &SP1CoreOpts,
    element_thresholds: &[u64],
    chunk_entries: u64,
) -> Result<Vec<TierPlan>, ExecutionError> {
    let mut executor = MinimalExecutorEnum::new_with_limit(
        program.clone(),
        false,
        Some(chunk_entries),
        Some(opts.memory_limit),
    );
    for input in inputs {
        executor.with_input(input);
    }
    let mut planner = ShardPlanner::new(program, opts, element_thresholds, [0; 4]);
    while let Some(chunk) = executor.try_execute_chunk()? {
        planner.push_chunk(&chunk);
        if executor.is_done() || !planner.active() {
            break;
        }
    }
    Ok(planner.finish(executor.hints()))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{plan_execution, PlanError, ShardPlanner, TierPlan};
    use crate::{
        programs::tests::simple_program, utils::add_halt, Instruction, MinimalExecutorEnum, Opcode,
        Program, SP1CoreOpts,
    };

    /// Small thresholds, so the test programs cut several shards.
    const TIERS: [u64; 3] = [1 << 22, 3 << 22, 1 << 25];

    /// Stores to `words` fresh words, one after another: 3 instructions a word.
    fn store_sweep_program(words: u64) -> Program {
        let base = 0x1000_0000u64;
        let mut instructions = vec![
            Instruction::new(Opcode::ADD, 9, 0, base, false, true),
            Instruction::new(Opcode::ADD, 18, 0, base + 8 * words, false, true),
            Instruction::new(Opcode::SD, 10, 9, 0, false, true),
            Instruction::new(Opcode::ADD, 9, 9, 8, false, true),
            Instruction::new(Opcode::BNE, 9, 18, (-8i64) as u64, false, true),
        ];
        add_halt(&mut instructions);
        Program::new(instructions, 0, 0)
    }

    fn plan(program: &Program, chunk: u64) -> Vec<TierPlan> {
        plan_execution(Arc::new(program.clone()), &[], &SP1CoreOpts::default(), &TIERS, chunk)
            .unwrap()
    }

    fn plan_with(planner: ShardPlanner, program: &Arc<Program>, chunk: u64) -> Vec<TierPlan> {
        let mut planner = planner;
        let mut ex = MinimalExecutorEnum::new_with_limit(program.clone(), false, Some(chunk), None);
        while let Some(c) = ex.try_execute_chunk().unwrap() {
            planner.push_chunk(&c);
            if ex.is_done() || !planner.active() {
                break;
            }
        }
        planner.finish(ex.hints())
    }

    #[test]
    fn the_plan_does_not_depend_on_the_chunking() {
        let program = store_sweep_program(200_000);
        let whole = plan(&program, 1 << 22);
        assert!(whole.iter().all(|p| p.error.is_none()), "{whole:?}");
        assert!(whole[0].core_shards > whole[2].core_shards, "{whole:?}");
        assert!(whole[0].memory_shards > 1, "{whole:?}");
        // Every fresh word is initialized and finalized; so are the registers.
        assert!(whole[0].memory_finalize_events >= 200_000, "{whole:?}");
        for chunk in [1 << 10, 1 << 14, 1 << 18] {
            assert_eq!(plan(&program, chunk), whole, "chunk {chunk}");
        }
    }

    #[test]
    fn parallel_and_sequential_replays_agree() {
        let program = Arc::new(store_sweep_program(200_000));
        let opts = SP1CoreOpts::default();
        let sequential = plan_with(
            ShardPlanner::new(program.clone(), &opts, &TIERS, [0; 4]).sequential(),
            &program,
            1 << 14,
        );
        assert_eq!(sequential, plan(&program, 1 << 14));
    }

    #[test]
    fn a_threshold_below_the_preprocessed_area_is_refused() {
        let plans = plan_execution(
            Arc::new(simple_program()),
            &[],
            &SP1CoreOpts::default(),
            &[1 << 20, 1 << 22],
            1 << 20,
        )
        .unwrap();
        assert!(
            matches!(
                plans[0].error,
                Some(PlanError::Split(crate::SplitError::ThresholdTooLow { .. }))
            ),
            "{plans:?}"
        );
        assert_eq!(plans[1].error, None);
        assert_eq!((plans[1].core_shards, plans[1].memory_shards), (1, 1));
    }

    #[test]
    fn the_shard_cap_stops_a_threshold() {
        let program = Arc::new(store_sweep_program(200_000));
        let uncapped = plan(&program, 1 << 14);
        // A threshold fails once it cuts more shards than the cap, not at the cap.
        let cap = uncapped[2].core_shards;
        assert!(uncapped[0].core_shards > cap, "{uncapped:?}");
        let planner = ShardPlanner::new(program.clone(), &SP1CoreOpts::default(), &TIERS, [0; 4])
            .with_max_core_shards(cap);
        let plans = plan_with(planner, &program, 1 << 14);
        assert_eq!(plans[0].error, Some(PlanError::ShardLimit { limit: cap }));
        assert_eq!(plans[2], uncapped[2]);
    }
}
