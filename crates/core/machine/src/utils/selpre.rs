//! zk-miner: selective check of the precompile chips before proving.
//!
//! Before proving:
//! 1. run the minimal executor (as the measurement does) and replay its trace chunks through the
//!    prover's `SplicingVM` (as the shape pass does), WITHOUT cutting shards;
//! 2. at every precompile `ecall` the replay meets, splice a one-instruction trace and run the
//!    prover's own `TracingVM` (`trace_chunk`) on it: this yields exactly the `(SyscallEvent,
//!    PrecompileEvent)` pair the prover would record in the full shard (a precompile's memory
//!    reads carry their previous value and timestamp in the minimal trace, so they do not depend
//!    on the rest of the shard);
//! 3. group the events per syscall code into precompile records as `ExecutionRecord::split` does
//!    (`SplitOpts::syscall_threshold`), run `generate_dependencies`, the CPU trace generation of
//!    every chip the record includes, and evaluate every row of every included chip with the
//!    debug constraint builder; optionally also balance the record's local interactions by
//!    counting (no random challenges).
//!
//! It returns the first violated chip / row / constraint instead of logging. What it does NOT
//! check: the CPU, memory and ALU chips of core shards (they are never traced here), the global
//! (cross-shard) interactions, and anything shard-shaped (splicer, shapes, recursion).

use std::{
    collections::BTreeMap,
    panic::AssertUnwindSafe,
    sync::Arc,
    time::{Duration, Instant},
};

use hashbrown::HashMap;
use slop_algebra::{AbstractField, Field, PrimeField32};
use slop_matrix::{dense::RowMajorMatrix, Matrix};
use sp1_core_executor::{
    events::{PrecompileEvent, PrecompileLocalMemory, SyscallEvent},
    CompressedMemory, CompressedPages, CycleResult, ExecutionRecord, MinimalExecutorEnum, Opcode,
    Program, SP1CoreOpts, SplicingVMEnum, SplitOpts, SyscallCode,
};
use sp1_hypercube::{
    air::InteractionScope, air::MachineAir, first_failing_row, interaction_counts, Chip,
    InteractionKey, InteractionKind, MachineRecord,
};
use sp1_primitives::{SP1ExtensionField, SP1Field};

use crate::{executor::trace_chunk, riscv::RiscvAir};

type F = SP1Field;
type EF = SP1ExtensionField;

const NONCE: [u32; 4] = [0; 4];

/// One precompile event.
type Event = (SyscallEvent, PrecompileEvent);

/// What the selective check found wrong. The first violation stops the check.
#[derive(Debug, Clone)]
pub enum SelpreViolation {
    /// A constraint of `chip` fails on `row` of a precompile record.
    Constraint {
        chip: String,
        code: SyscallCode,
        row: usize,
        constraints: Vec<usize>,
        /// The event the row belongs to (row / rows per event of the code's own chip), with its
        /// clk and pointer arguments, when `chip` is the code's own chip.
        event: Option<(usize, u64, u64, u64)>,
    },
    /// The local interactions of a precompile record do not balance.
    Interaction { code: SyscallCode, kind: InteractionKind, values: Vec<u32>, by_chip: String },
    /// Trace generation or dependency generation stopped with a panic.
    TraceGen { code: SyscallCode, stage: &'static str, message: String },
    /// The executor, the splicing replay or the tracing VM returned an error.
    Execution(String),
    /// The program is not one this check handles (untrusted-program user mode).
    Unsupported(String),
}

/// Counters and timings of one check.
#[derive(Debug, Clone, Default)]
pub struct SelpreStats {
    pub cycles: u64,
    pub chunks: u64,
    pub precompile_events: BTreeMap<String, u64>,
    /// Events of codes `SelpreOpts::only` excludes (traced, not checked).
    pub unchecked_events: u64,
    pub records: u64,
    pub rows_checked: u64,
    pub chips_checked: BTreeMap<String, u64>,
    /// One-time setup: `RiscvAir::machine()` and `SplitOpts::new` (cacheable per process).
    pub t_setup: Duration,
    pub t_execute: Duration,
    pub t_replay: Duration,
    pub t_trace_events: Duration,
    pub t_dependencies: Duration,
    pub t_tracegen: Duration,
    pub t_constraints: Duration,
    pub t_interactions: Duration,
    pub t_total: Duration,
}

/// The check's result: its counters, or the first violation with the counters so far.
pub type SelpreOutcome = Result<SelpreStats, Box<(SelpreViolation, SelpreStats)>>;

/// Options of the selective check.
#[derive(Debug, Clone)]
pub struct SelpreOpts {
    /// Also balance each precompile record's local interactions by counting.
    pub interactions: bool,
    /// Group events per record as the prover does (`SplitOpts::syscall_threshold`), or per
    /// `group` events of a code when set.
    pub group: Option<usize>,
    /// Instead of one record per code, check every pending code in ONE record once about this
    /// many rows of the codes' own chips are pending (and at the end). The constraints are
    /// row-local and the interactions a multiset, so this is the same check; it pays the shared
    /// chips (Byte, Range, Program, Global, MemoryLocal, SyscallPrecompile) once per record.
    pub merge_rows: Option<usize>,
    /// Check only the codes this returns true for (the others are traced, for their memory
    /// words, but not checked). `None`: every code.
    pub only: Option<fn(SyscallCode) -> bool>,
}

impl Default for SelpreOpts {
    fn default() -> Self {
        Self { interactions: true, group: None, merge_rows: Some(1 << 20), only: None }
    }
}

/// Is `code` a precompile whose events go to `ExecutionRecord::precompile_events` (supervisor
/// mode)?
#[must_use]
pub fn is_checked_precompile(code: SyscallCode) -> bool {
    code.as_air_id().is_some() && !matches!(code, SyscallCode::MPROTECT | SyscallCode::SIG_RETURN)
}

/// `chip`'s trace of `record`, counting its byte lookups into `record` as it goes
/// (`MachineAir::generate_trace_into_with_dependencies`, the GPU prover's path).
fn trace_with_dependencies(
    chip: &Chip<F, RiscvAir<F>>,
    record: &ExecutionRecord,
) -> RowMajorMatrix<F> {
    let width = <RiscvAir<F> as slop_air::BaseAir<F>>::width(&chip.air);
    let n = chip.air.num_rows(record).unwrap_or(0) * width;
    let mut values = Vec::<F>::with_capacity(n);
    chip.air.generate_trace_into_with_dependencies(record, &mut values.spare_capacity_mut()[..n]);
    // SAFETY: `generate_trace_into_with_dependencies` writes every one of the `n` elements.
    unsafe { values.set_len(n) };
    RowMajorMatrix::new(values, width)
}

fn panic_text(e: &Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default()
}

/// Run the selective check on `program` with the given stdin buffers, executing it here.
///
/// A caller that already executes the program (the measurement) should feed its own trace
/// chunks to a [`SelectivePrecompileChecker`] instead, so that one execution serves both.
///
/// # Errors
/// The first violation found, with the counters up to that point.
pub fn selective_precompile_check(
    program: Arc<Program>,
    inputs: &[Vec<u8>],
    opts: &SP1CoreOpts,
    sel: &SelpreOpts,
) -> SelpreOutcome {
    let mut ck = match SelectivePrecompileChecker::new(program.clone(), opts, sel.clone()) {
        Ok(ck) => ck,
        Err(v) => return Err(Box::new((v, SelpreStats::default()))),
    };
    let mut ex = MinimalExecutorEnum::new_with_limit(
        program,
        false,
        Some(opts.minimal_trace_chunk_threshold),
        Some(opts.memory_limit),
    );
    for buf in inputs {
        ex.with_input(buf);
    }
    loop {
        let t = Instant::now();
        let chunk = match ex.try_execute_chunk() {
            Ok(Some(c)) => c,
            Ok(None) => break,
            Err(e) => {
                ck.fail(SelpreViolation::Execution(format!("executor: {e}")));
                break;
            }
        };
        let chunk: sp1_jit::TraceChunk = chunk.into();
        ck.stats.t_execute += t.elapsed();
        ck.push_chunk(&chunk);
        if ck.failed() {
            break;
        }
    }
    ck.stats.cycles = ex.global_clk();
    ck.finish()
}

/// The machine (chips, interactions, clusters), built once per process.
fn machine() -> &'static sp1_hypercube::Machine<F, RiscvAir<F>> {
    static MACHINE: std::sync::OnceLock<sp1_hypercube::Machine<F, RiscvAir<F>>> =
        std::sync::OnceLock::new();
    MACHINE.get_or_init(RiscvAir::<F>::machine)
}

struct Checker {
    program: Arc<Program>,
    machine: &'static sp1_hypercube::Machine<F, RiscvAir<F>>,
    split: SplitOpts,
    sel: SelpreOpts,
    pending: HashMap<SyscallCode, Vec<Event>>,
    preprocessed: HashMap<String, Option<RowMajorMatrix<F>>>,
}

/// The selective check as a consumer of an execution's trace chunks: feed it every chunk, in
/// order ([`SelectivePrecompileChecker::push_chunk`]; the chunk size does not matter), then
/// [`SelectivePrecompileChecker::finish`]. It keeps its own splicing replay (the shape pass's
/// replays cut shards; this one splices one-instruction traces at the precompile ecalls), so it
/// runs on a thread of its own next to the gas VMs and the planner.
pub struct SelectivePrecompileChecker {
    ck: Checker,
    opts: SP1CoreOpts,
    deferred_opts: SP1CoreOpts,
    violation: Option<SelpreViolation>,
    t_start: Instant,
    /// Counters and timings so far.
    pub stats: SelpreStats,
    /// Every word a precompile event accessed (its local memory accesses), for the global-memory
    /// check (`PRECOMPILE_ONLY_MEMORY`): each must also be a core access, hint or image word.
    pub precompile_words: CompressedMemory,
    /// Rows of the codes' own chips pending in `ck.pending`.
    pending_rows: usize,
}

/// One chunk's precompile events, traced by the prover's own tracer (see
/// [`SelectivePrecompileChecker::replayer`]).
pub struct ReplayedChunk {
    events: Vec<(SyscallCode, Vec<Event>)>,
    words: Vec<u64>,
    cycles: u64,
    t_replay: Duration,
    t_trace: Duration,
}

/// Replays chunks for a [`SelectivePrecompileChecker`]; `Send`, so chunks replay in parallel.
#[derive(Clone)]
pub struct ChunkReplayer {
    program: Arc<Program>,
    opts: SP1CoreOpts,
    deferred_opts: SP1CoreOpts,
    only: Option<fn(SyscallCode) -> bool>,
}

impl ChunkReplayer {
    /// Replay `chunk` through the prover's `SplicingVM`, splice a one-instruction trace at every
    /// checked precompile ecall, and trace each with the prover's `TracingVM`.
    ///
    /// # Errors
    /// The replay or the tracer returned an error or a panic.
    pub fn replay<T: sp1_jit::MinimalTrace + Clone>(
        &self,
        chunk: &T,
    ) -> Result<ReplayedChunk, SelpreViolation> {
        std::panic::catch_unwind(AssertUnwindSafe(|| self.replay_inner(chunk))).unwrap_or_else(
            |p| Err(SelpreViolation::Execution(format!("panic: {}", panic_text(&p)))),
        )
    }

    fn replay_inner<T: sp1_jit::MinimalTrace + Clone>(
        &self,
        chunk: &T,
    ) -> Result<ReplayedChunk, SelpreViolation> {
        let program = self.program.clone();
        let t = Instant::now();
        let mut splices = Vec::new();
        let mut touched = CompressedMemory::new();
        let mut pages = CompressedPages::new();
        let cycles;
        {
            let mut vm = SplicingVMEnum::new(
                chunk,
                program.clone(),
                &mut touched,
                &mut pages,
                NONCE,
                self.opts.clone(),
            );
            let SplicingVMEnum::Supervisor(v) = &mut vm else {
                return Err(SelpreViolation::Unsupported("user-mode splicing".into()));
            };
            let start_clk = v.core.global_clk();
            loop {
                if v.core.is_done() || v.core.is_trace_end() {
                    break;
                }
                let instruction = v.core.fetch();
                let start = if instruction.opcode == Opcode::ECALL
                    && is_checked_precompile(v.core.read_code())
                    && self.only.is_none_or(|only| only(v.core.read_code()))
                {
                    v.splice(chunk.clone())
                } else {
                    None
                };
                let r = v
                    .execute_instruction()
                    .map_err(|e| SelpreViolation::Execution(format!("replay: {e}")))?;
                if let Some(mut s) = start {
                    s.set_last_clk(v.core.clk());
                    splices.push(s);
                }
                match r {
                    CycleResult::Done(false) => {}
                    _ => break,
                }
            }
            cycles = v.core.global_clk() - start_clk;
        }
        let t_replay = t.elapsed();

        // Trace each precompile ecall alone.
        let t = Instant::now();
        let mut by_code: HashMap<SyscallCode, Vec<Event>> = HashMap::new();
        let mut words = Vec::new();
        for s in splices {
            let record =
                ExecutionRecord::new(program.clone(), NONCE, self.opts.global_dependencies_opt);
            let (_, mut record, _) =
                trace_chunk::<F>(program.clone(), self.deferred_opts.clone(), s, NONCE, record)
                    .map_err(|e| SelpreViolation::Execution(format!("tracing: {e}")))?;
            for (code, mut events) in std::mem::take(&mut record.precompile_events.events) {
                if events.is_empty() {
                    continue;
                }
                words.extend(events.get_local_mem_events().into_iter().map(|e| e.addr));
                by_code.entry(code).or_default().append(&mut events);
            }
        }
        Ok(ReplayedChunk {
            events: by_code.into_iter().collect(),
            words,
            cycles,
            t_replay,
            t_trace: t.elapsed(),
        })
    }
}

impl SelectivePrecompileChecker {
    /// A checker for `program` under the prover's `opts`.
    ///
    /// # Errors
    /// [`SelpreViolation::Unsupported`] for an untrusted-program (user mode) ELF.
    pub fn new(
        program: Arc<Program>,
        opts: &SP1CoreOpts,
        sel: SelpreOpts,
    ) -> Result<Self, SelpreViolation> {
        let t_start = Instant::now();
        if program.enable_untrusted_programs {
            return Err(SelpreViolation::Unsupported("untrusted-program (user mode) ELF".into()));
        }
        let mut stats = SelpreStats::default();
        let t = Instant::now();
        let split = SplitOpts::new(opts, program.instructions.len(), false);
        let ck = Checker {
            program,
            machine: machine(),
            split,
            sel,
            pending: HashMap::new(),
            preprocessed: HashMap::new(),
        };
        stats.t_setup = t.elapsed();
        // The ecalls are traced with no retained codes: a retained precompile (Fp, SHA-256,
        // Poseidon2, U256 ops by default) is proven inside its core shard, its syscall and memory
        // accesses chained with the CPU's there. Traced as deferred, its event carries its own
        // local memory accesses and is sent, so it is checked in a precompile record; the code's
        // own chip and its rows are the same either way.
        let mut deferred_opts = opts.clone();
        deferred_opts.retained_events_presets.clear();
        Ok(Self {
            ck,
            opts: opts.clone(),
            deferred_opts,
            violation: None,
            t_start,
            stats,
            precompile_words: CompressedMemory::new(),
            pending_rows: 0,
        })
    }

    /// Whether a violation was found (later chunks are then skipped).
    #[must_use]
    pub fn failed(&self) -> bool {
        self.violation.is_some()
    }

    /// The precompile events seen so far.
    #[must_use]
    pub fn events(&self) -> u64 {
        self.stats.precompile_events.values().sum()
    }

    fn fail(&mut self, v: SelpreViolation) {
        self.violation.get_or_insert(v);
    }

    /// Replay the next trace chunk of the execution and check the precompile events it holds.
    pub fn push_chunk<T: sp1_jit::MinimalTrace + Clone>(&mut self, chunk: &T) {
        if self.violation.is_some() {
            return;
        }
        let replayed = self.replayer().replay(chunk);
        self.absorb(replayed);
    }

    /// What replays one chunk: independent of every other chunk (a chunk's replay starts from the
    /// chunk's own state), so chunks can be replayed on several threads and absorbed in any order.
    #[must_use]
    pub fn replayer(&self) -> ChunkReplayer {
        ChunkReplayer {
            program: self.ck.program.clone(),
            opts: self.opts.clone(),
            deferred_opts: self.deferred_opts.clone(),
            only: self.ck.sel.only,
        }
    }

    /// Check the events of a replayed chunk (see [`ChunkReplayer::replay`]).
    pub fn absorb(&mut self, replayed: Result<ReplayedChunk, SelpreViolation>) {
        if self.violation.is_some() {
            return;
        }
        let r = std::panic::catch_unwind(AssertUnwindSafe(|| self.absorb_inner(replayed)));
        match r {
            Ok(Ok(())) => {}
            Ok(Err(v)) => self.fail(v),
            Err(p) => self.fail(SelpreViolation::Execution(format!("panic: {}", panic_text(&p)))),
        }
    }

    fn absorb_inner(
        &mut self,
        replayed: Result<ReplayedChunk, SelpreViolation>,
    ) -> Result<(), SelpreViolation> {
        let replayed = replayed?;
        let stats = &mut self.stats;
        stats.chunks += 1;
        stats.cycles += replayed.cycles;
        stats.t_replay += replayed.t_replay;
        stats.t_trace_events += replayed.t_trace;
        for addr in replayed.words {
            self.precompile_words.insert(addr, true);
        }
        for (code, mut events) in replayed.events {
            *stats.precompile_events.entry(format!("{code:?}")).or_default() += events.len() as u64;
            if self.ck.sel.only.is_some_and(|only| !only(code)) {
                stats.unchecked_events += events.len() as u64;
                continue;
            }
            // The budget is checked per code batch, not per chunk: the
            // measurement's gas chunks hold up to 2^27 entries, so a chunk can hold a million
            // SHA events (one record of ~50M rows, ~76 GB of trace, if checked once per chunk).
            let per = code.as_air_id().map_or(1, |id| id.rows_per_event());
            while !events.is_empty() {
                let room = self.ck.sel.merge_rows.map_or(events.len(), |budget| {
                    budget.saturating_sub(self.pending_rows).div_ceil(per).max(1)
                });
                let take = room.min(events.len());
                let rest = events.split_off(take);
                self.pending_rows += take * per;
                self.ck.pending.entry(code).or_default().append(&mut events);
                events = rest;
                if let Some(budget) = self.ck.sel.merge_rows {
                    if self.pending_rows >= budget {
                        let groups: Vec<_> =
                            self.ck.pending.drain().filter(|(_, e)| !e.is_empty()).collect();
                        self.pending_rows = 0;
                        self.ck.check_record(groups, stats)?;
                    }
                }
            }
        }

        let ck = &mut self.ck;
        if ck.sel.merge_rows.is_some() {
            return Ok(());
        }

        // Check every full group.
        let full: Vec<SyscallCode> = ck
            .pending
            .iter()
            .filter(|(code, ev)| ev.len() >= ck.threshold(**code))
            .map(|(code, _)| *code)
            .collect();
        for code in full {
            let mut events = ck.pending.remove(&code).unwrap();
            let th = ck.threshold(code);
            let rest = events.split_off(events.len() - events.len() % th);
            for group in events.chunks(th) {
                ck.check_record(vec![(code, group.to_vec())], stats)?;
            }
            if !rest.is_empty() {
                ck.pending.insert(code, rest);
            }
        }
        Ok(())
    }

    /// Check what is still pending, once every chunk was pushed.
    ///
    /// # Errors
    /// The first violation found, with the counters.
    pub fn finish(mut self) -> SelpreOutcome {
        if self.violation.is_none() {
            let groups: Vec<_> = self.ck.pending.drain().filter(|(_, e)| !e.is_empty()).collect();
            let (ck, stats) = (&mut self.ck, &mut self.stats);
            let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
                if ck.sel.merge_rows.is_some() {
                    if !groups.is_empty() {
                        ck.check_record(groups, stats)?;
                    }
                } else {
                    for g in groups {
                        ck.check_record(vec![g], stats)?;
                    }
                }
                Ok(())
            }));
            match r {
                Ok(Ok(())) => {}
                Ok(Err(v)) => self.fail(v),
                Err(p) => {
                    self.fail(SelpreViolation::Execution(format!("panic: {}", panic_text(&p))))
                }
            }
        }
        self.stats.t_total = self.t_start.elapsed();
        match self.violation {
            None => Ok(self.stats),
            Some(v) => Err(Box::new((v, self.stats))),
        }
    }
}

impl Checker {
    fn threshold(&self, code: SyscallCode) -> usize {
        self.sel.group.unwrap_or(self.split.syscall_threshold[code]).max(1)
    }

    fn check_record(
        &mut self,
        groups: Vec<(SyscallCode, Vec<Event>)>,
        stats: &mut SelpreStats,
    ) -> Result<(), SelpreViolation> {
        stats.records += 1;
        let code = groups[0].0;
        // Per code: its own chip's name, rows per event, and (clk, arg1, arg2) of each event.
        let mut own: Vec<(SyscallCode, String, usize, Vec<(u64, u64, u64)>)> = Vec::new();
        let mut record = ExecutionRecord::new(
            self.program.clone(),
            NONCE,
            false, // global_dependencies_opt: as the CPU prover's precompile shards
        );
        for (c, events) in groups {
            if let Some(id) = c.as_air_id() {
                own.push((
                    c,
                    id.to_string(),
                    id.rows_per_event(),
                    events.iter().map(|(s, _)| (s.clk, s.arg1, s.arg2)).collect(),
                ));
            }
            record.precompile_events.events.insert(c, events);
        }
        record.public_values.update_initialized_state(
            self.program.pc_start_abs,
            self.program.enable_untrusted_programs,
            self.program.trap_context,
            self.program.untrusted_memory,
        );

        let t = Instant::now();
        let machine = self.machine;
        // The chips that count their byte lookups while they write their trace do so here, as on
        // the GPU prover (`dependencies_in_trace`): the check then runs that fused counting code,
        // not only the separate `generate_dependencies` the CPU prover uses.
        record.dependencies_in_trace = true;
        let separate: Vec<String> = machine
            .chips()
            .iter()
            .filter(|chip| !chip.dependencies_in_trace())
            .map(|chip| chip.name().to_string())
            .collect();
        let deps = std::panic::catch_unwind(AssertUnwindSafe(|| {
            machine.generate_dependencies(std::iter::once(&mut record), Some(&separate));
        }));
        stats.t_dependencies += t.elapsed();
        if let Err(p) = deps {
            return Err(SelpreViolation::TraceGen {
                code,
                stage: "generate_dependencies",
                message: panic_text(&p),
            });
        }

        // CPU trace generation of every chip the record includes; the lookup tables last, once
        // the fused chips have counted into them.
        let t = Instant::now();
        let is_lookup_table = |chip: &Chip<F, RiscvAir<F>>| matches!(chip.name(), "Byte" | "Range");
        let chips: Vec<&Chip<F, RiscvAir<F>>> = machine
            .chips()
            .iter()
            .filter(|c| c.included(&record) && !is_lookup_table(c))
            .chain(machine.chips().iter().filter(|c| c.included(&record) && is_lookup_table(c)))
            .collect();
        let mut traces = Vec::with_capacity(chips.len());
        for chip in &chips {
            let tr = std::panic::catch_unwind(AssertUnwindSafe(|| {
                if chip.dependencies_in_trace() {
                    trace_with_dependencies(chip, &record)
                } else {
                    chip.generate_trace(&record, &mut ExecutionRecord::default())
                }
            }));
            match tr {
                Ok(tr) => traces.push(tr),
                Err(p) => {
                    return Err(SelpreViolation::TraceGen {
                        code,
                        stage: "generate_trace",
                        message: format!("{}: {}", chip.name(), panic_text(&p)),
                    })
                }
            }
        }
        for chip in &chips {
            if !self.preprocessed.contains_key(chip.name()) {
                let pre = chip.generate_preprocessed_trace(&self.program);
                self.preprocessed.insert(chip.name().to_string(), pre);
            }
        }
        // Public values after the traces (the Global chip writes the cumulative sum).
        let public_values: Vec<F> = record.public_values::<F>();
        stats.t_tracegen += t.elapsed();

        // Constraints, row by row, every included chip.
        let t = Instant::now();
        for (chip, main) in chips.iter().zip(traces.iter()) {
            let pre = self.preprocessed.get(chip.name()).and_then(Option::as_ref);
            stats.rows_checked += main.height() as u64;
            *stats.chips_checked.entry(chip.name().to_string()).or_default() +=
                main.height() as u64;
            if let Some((row, constraints)) =
                first_failing_row::<F, EF, RiscvAir<F>>(chip, pre, main, &public_values)
            {
                let mine = own.iter().find(|(_, name, _, _)| name == chip.name());
                let event = mine.and_then(|(_, _, rows_per_event, evs)| {
                    let i = row / (*rows_per_event).max(1);
                    evs.get(i).map(|(clk, a, b)| (i, *clk, *a, *b))
                });
                stats.t_constraints += t.elapsed();
                return Err(SelpreViolation::Constraint {
                    chip: chip.name().to_string(),
                    code: mine.map_or(code, |m| m.0),
                    row,
                    constraints,
                    event,
                });
            }
        }
        stats.t_constraints += t.elapsed();

        // Local interactions balance by counting, keyed by a hash of the values (SipHash with
        // this process's random key).
        if self.sel.interactions {
            use std::hash::{BuildHasher, Hash, Hasher};
            let t = Instant::now();
            let fp = std::collections::hash_map::RandomState::new();
            let per_chip: Vec<(String, hashbrown::HashMap<InteractionKey<F>, F>)> = chips
                .iter()
                .zip(traces.iter())
                .map(|(chip, main)| {
                    let pre = self.preprocessed.get(chip.name()).and_then(Option::as_ref);
                    let counts = interaction_counts(
                        chip,
                        pre,
                        main,
                        InteractionScope::Local,
                        Some(&fp),
                        None,
                    );
                    (chip.name().to_string(), counts)
                })
                .collect();
            let mut balance: hashbrown::HashMap<InteractionKey<F>, F> = hashbrown::HashMap::new();
            for (_, counts) in &per_chip {
                for (k, v) in counts {
                    *balance.entry(k.clone()).or_insert(F::zero()) += *v;
                }
            }
            // The interactions `eval_public_values` makes (range checks of the public values).
            let mut folder = sp1_hypercube::DebugPublicValuesConstraintFolder::<F> {
                perm_challenges: (&F::zero(), &[]),
                alpha: F::zero(),
                accumulator: F::zero(),
                interactions: vec![],
                public_values: &public_values,
                _marker: std::marker::PhantomData,
            };
            ExecutionRecord::eval_public_values(&mut folder);
            let mut pv: Vec<(u64, InteractionKind, Vec<F>, F)> = Vec::new();
            for (kind, scope, values, multiplicity) in folder.interactions {
                if scope == InteractionScope::Local {
                    let mut h = fp.build_hasher();
                    kind.hash(&mut h);
                    for v in &values {
                        v.hash(&mut h);
                    }
                    let f = h.finish();
                    let key = InteractionKey { kind, fingerprint: f, values: Box::new([]) };
                    *balance.entry(key).or_insert(F::zero()) += multiplicity;
                    pv.push((f, kind, values, multiplicity));
                }
            }
            stats.t_interactions += t.elapsed();
            let bad = balance
                .iter()
                .filter(|(_, v)| !v.is_zero())
                .map(|(k, _)| (k.kind, k.fingerprint))
                .min();
            if let Some((kind, f)) = bad {
                // Recover the values and the per-chip counts of that fingerprint.
                let mut values: Vec<u32> = Vec::new();
                let mut by_chip: Vec<String> = Vec::new();
                for (chip, main) in chips.iter().zip(traces.iter()) {
                    let pre = self.preprocessed.get(chip.name()).and_then(Option::as_ref);
                    let c = interaction_counts(
                        chip,
                        pre,
                        main,
                        InteractionScope::Local,
                        Some(&fp),
                        Some(f),
                    );
                    for (k, v) in c {
                        values = k.values.iter().map(PrimeField32::as_canonical_u32).collect();
                        by_chip.push(format!("{}: {v}", chip.name()));
                    }
                }
                for (pf, _, vals, m) in &pv {
                    if *pf == f {
                        values = vals.iter().map(PrimeField32::as_canonical_u32).collect();
                        by_chip.push(format!("EvalPublicValues: {m}"));
                    }
                }
                // Attribute to the code whose own chip takes part, if one does.
                let code = own
                    .iter()
                    .find(|(_, name, _, _)| {
                        by_chip.iter().any(|b| b.starts_with(&format!("{name}:")))
                    })
                    .map_or(code, |o| o.0);
                return Err(SelpreViolation::Interaction {
                    code,
                    kind,
                    values,
                    by_chip: by_chip.join(", "),
                });
            }
        }
        Ok(())
    }
}
