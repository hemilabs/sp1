//! The full check: every shard the controller would prove at one element threshold, checked
//! against everything the core verifier checks except the polynomial commitments, before
//! proving.
//!
//! The shards are the controller's own: the minimal executor runs the program, the controller's
//! splicer ([`ChunkSplicer`], carrying the open shard across trace chunks) cuts the core shards,
//! the controller's emitter ([`emit_global_memory_shards`], [`memory_shard_task`]) cuts the global
//! memory shards, and the
//! controller's deferred-event accumulator ([`DeferredEvents`]) cuts the precompile shards. Each
//! shard's record is built by the core worker's own code ([`shard_record`], [`shard_dependencies`])
//! from the same `TraceData` the controller sends it. Nothing here re-implements an emitter.
//!
//! For every shard:
//! 1. the shape: a machine cluster holds its chips (the prover `unwrap`s it), and every chip's
//!    height is at most `2^max_log_row_count` (the core verifier's bound; checked before any trace
//!    is allocated, so an over-tall shard costs nothing);
//! 2. CPU trace generation of every chip, with the dependencies generated the way the prover in
//!    use does ([`FullCheckOpts::dependencies_in_trace`]: `false` as the CPU prover, `true` as the
//!    GPU provers' host trace generation, the chips counting their byte lookups as they write);
//! 3. every AIR constraint on every row of every chip, and the chip's share of the shard's LogUp
//!    sum, in one packed pass over the rows ([`sp1_core_machine::utils::packed_eval`]);
//! 4. the LogUp balance: the chips' shares plus the public values' digest
//!    (`LogUpGkrVerifier::verify_public_values`, which also checks the public-values constraints)
//!    must add to zero. The challenges are secret: drawn from the OS CSPRNG when the check starts,
//!    after the program and input (hence every record) are fixed, so the test is Schwartz-Zippel
//!    with error about (fractions)/|EF| per shard.
//!
//! and across shards, in the controller's shard order (`ShardRange`): the core verifier's own
//! public-values checks ([`SP1Verifier::verify_core_public_values`]: the timestamp, pc, exit code,
//! nonce, memory address and commit chains, the shard count and the global cumulative sum).
//!
//! Memory is bounded: the executor streams its chunks, the splice channel holds at most two
//! shards, and at most [`FullCheckOpts::records_in_flight`] records (each with its chips' traces,
//! one chip at a time per rayon thread) exist at once. [`predict`] prices a job from its shape plan
//! before anything runs, so a caller can cap it.
//!
//! Not checked: the commitments (FRI/stacking, determined by a valid witness), recursion
//! (the vk map: `test_vk_map_per_cluster_membership`), and device trace generation: this is the
//! CPU's trace of each chip.

use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    panic::AssertUnwindSafe,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Instant,
};

use rand::RngCore;
use rayon::prelude::*;
use slop_air::BaseAir;
use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use slop_matrix::{dense::RowMajorMatrix, Matrix};
use sp1_core_executor::{
    plan::TierPlan, CompressedMemory, CompressedPages, ExecutionRecord, Program, SP1CoreOpts,
    SplitOpts,
};
use sp1_core_executor_runner::MinimalExecutorRunner;
use sp1_core_machine::{
    io::SP1Stdin,
    riscv::RiscvAir,
    utils::packed_eval::{check_chip, ChipVerdict, LogUpChallenges},
};
use sp1_hypercube::{
    air::{MachineAir, MachineProgram, ShardRange, PROOF_NONCE_NUM_WORDS},
    Chip, LogUpGkrVerifier, Machine, MachineRecord,
};
use sp1_primitives::{SP1ExtensionField, SP1Field, SP1GlobalContext};
use sp1_prover_types::InMemoryArtifactClient;
use tokio::{
    sync::{mpsc, Semaphore},
    task::JoinSet,
};

use crate::{
    components::CoreSC,
    verify::{CorePublicValuesKey, SP1Verifier},
    worker::{
        emit_global_memory_shards, global_memory_bitmap, memory_shard_task, shard_dependencies,
        shard_record, ChunkSplicer, DeferredEvents, FinalVmStateLock, SendSpliceTask, TraceData,
    },
};

type F = SP1Field;
type EF = SP1ExtensionField;

/// How the full check runs.
#[derive(Debug, Clone)]
pub struct FullCheckOpts {
    /// The prover's options: their element threshold is the tier the shards are cut at.
    pub core_opts: SP1CoreOpts,
    /// Generate the dependencies as the GPU provers do (`true`) or as the CPU prover does.
    pub dependencies_in_trace: bool,
    /// Check the constraints and the LogUp share in one pass over the rows (`false`: two passes).
    pub fused: bool,
    /// Check the LogUp balance (and the public values' constraints).
    pub logup: bool,
    /// At most this many shard records (with their traces) at once.
    pub records_in_flight: usize,
    /// The core verifier's `max_log_row_count`.
    pub max_log_row_count: usize,
    /// The proof nonce the shards carry.
    pub nonce: [u32; PROOF_NONCE_NUM_WORDS],
    /// Fail past this many cycles.
    pub max_cycles: Option<u64>,
    /// Run the record building and the checks on a pool of this many threads (`None`: the global
    /// rayon pool).
    pub threads: Option<usize>,
}

impl FullCheckOpts {
    /// The production check at element threshold `tier`, with the CPU prover's dependencies.
    #[must_use]
    pub fn at_tier(tier: u64) -> Self {
        let mut core_opts = SP1CoreOpts::default();
        core_opts.sharding_threshold.element_threshold = tier;
        Self {
            core_opts,
            dependencies_in_trace: false,
            fused: true,
            logup: true,
            records_in_flight: 2,
            max_log_row_count: crate::components::CORE_MAX_LOG_ROW_COUNT,
            nonce: [0; PROOF_NONCE_NUM_WORDS],
            max_cycles: None,
            threads: None,
        }
    }
}

/// Which shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardLabel {
    /// `core`, `memory` or `precompile <code>`.
    pub kind: String,
    /// Its range.
    pub range: ShardRange,
}

impl std::fmt::Display for ShardLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let r = &self.range;
        write!(
            f,
            "{} shard [clk {}..{}, init {:#x}..{:#x}, finalize {:#x}..{:#x}]",
            self.kind,
            r.timestamp_range.0,
            r.timestamp_range.1,
            r.initialized_address_range.0,
            r.initialized_address_range.1,
            r.finalized_address_range.0,
            r.finalized_address_range.1
        )
    }
}

/// What the full check found wrong.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FullCheckFailure {
    /// The executor or the splicer failed (or panicked).
    #[error("execution: {0}")]
    Execution(String),
    /// A program the check does not support (untrusted programs).
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Building a shard's record, its dependencies or a chip's trace panicked.
    #[error("{shard}: {stage} panicked{}: {message}", chip.as_ref().map_or(String::new(), |c| format!(" in {c}")))]
    TraceGen {
        /// The shard.
        shard: ShardLabel,
        /// Record, dependencies or trace.
        stage: &'static str,
        /// The chip, for a trace.
        chip: Option<String>,
        /// The panic message.
        message: String,
    },
    /// No machine cluster holds the shard's chips.
    #[error("{shard}: no shape cluster holds chips {chips:?}")]
    Shape {
        /// The shard.
        shard: ShardLabel,
        /// Its chips.
        chips: Vec<String>,
    },
    /// A chip is taller than the verifier allows.
    #[error("{shard}: {chip} has {rows} rows, more than {max}")]
    Height {
        /// The shard.
        shard: ShardLabel,
        /// The chip.
        chip: String,
        /// Its rows.
        rows: usize,
        /// The bound.
        max: usize,
    },
    /// A constraint fails.
    #[error(
        "{shard}: {chip} fails constraints {constraints:?} on row {first_row} ({rows_failing} rows fail)"
    )]
    Constraint {
        /// The shard.
        shard: ShardLabel,
        /// The chip.
        chip: String,
        /// Failing rows.
        rows_failing: u64,
        /// The first failing row.
        first_row: usize,
        /// Its failing constraints.
        constraints: Vec<usize>,
    },
    /// The shard's LogUp sum is not zero (or a fingerprint vanished, or the public values'
    /// constraints fail).
    #[error("{shard}: LogUp: {detail}")]
    LogUp {
        /// The shard.
        shard: ShardLabel,
        /// What.
        detail: String,
    },
    /// The core verifier's checks across shards fail.
    #[error("shard chain: {0}")]
    Chain(String),
}

/// A failed full check: why, and the counters up to the failure.
#[derive(Debug, Clone)]
pub struct FullCheckError {
    /// The first failure found.
    pub failure: FullCheckFailure,
    /// The counters so far.
    pub report: FullCheckReport,
}

/// One chip's outcome: its verdict and its trace, check and separate-LogUp seconds, or the panic
/// message of its trace generation.
type ChipOutcome = (String, Result<(ChipVerdict, f64, f64, f64), String>);

/// Counters and stage times (seconds of wall time per stage, summed over shards; the stages are
/// parallel inside, and up to `records_in_flight` shards overlap).
#[derive(Debug, Clone, Default)]
pub struct FullCheckReport {
    /// Cycles executed.
    pub cycles: u64,
    /// Core shards checked.
    pub core_shards: u64,
    /// Memory shards checked.
    pub memory_shards: u64,
    /// Precompile shards checked.
    pub precompile_shards: u64,
    /// Rows checked.
    pub rows: u64,
    /// Main-trace cells checked.
    pub cells: u64,
    /// Rows per chip.
    pub chip_rows: BTreeMap<String, u64>,
    /// Per chip: seconds of trace generation and of the packed pass (summed over shards).
    pub chip_secs: BTreeMap<String, (f64, f64)>,
    /// The most records in flight at once.
    pub peak_records: usize,
    /// Execution and splicing (the executor thread's wall time).
    pub execute_secs: f64,
    /// Building the records.
    pub record_secs: f64,
    /// Generating the dependencies.
    pub dependency_secs: f64,
    /// Generating the traces.
    pub trace_secs: f64,
    /// The packed constraint and LogUp pass (with `fused = false`: both passes).
    pub check_secs: f64,
    /// Of which the separate LogUp pass, with `fused = false`.
    pub logup_secs: f64,
    /// Cutting the precompile shards.
    pub precompile_split_secs: f64,
    /// The chain across shards.
    pub chain_secs: f64,
    /// The whole check.
    pub wall_secs: f64,
}

/// The cost model of [`predict`], in CPU-seconds.
#[derive(Debug, Clone, Copy)]
pub struct CostModel {
    /// Per Gcell of core-shard area.
    pub core_per_gcell: f64,
    /// Per Gcell of memory-shard area.
    pub memory_per_gcell: f64,
    /// Per Gcell of precompile-shard area.
    pub precompile_per_gcell: f64,
    /// Per shard (the fixed tables).
    pub per_shard: f64,
    /// Per million cycles (execution and splicing).
    pub per_mcycle: f64,
}

impl Default for CostModel {
    /// Least-squares fit on ten jobs (fib, sha2, keccak at 1e7/1e8 cycles, an ECDSA guest, three
    /// Ethereum blocks) at element threshold 402M, x86-64-v3 build, fused pass, the GPU provers'
    /// dependencies: within +-12% of the measured process CPU-seconds on every one.
    fn default() -> Self {
        Self {
            core_per_gcell: 29.0,
            memory_per_gcell: 152.0,
            precompile_per_gcell: 29.0,
            per_shard: 0.0,
            per_mcycle: 0.0,
        }
    }
}

/// The predicted cost of a full check.
#[derive(Debug, Clone, Copy)]
pub struct CostEstimate {
    /// CPU-seconds.
    pub cpu_secs: f64,
    /// Peak bytes of the check's records and traces (beyond the executor's own memory).
    pub peak_bytes: u64,
}

/// Prices the full check of a job from its shape plan at the tier it will be checked at, before
/// anything runs.
#[must_use]
pub fn predict(plan: &TierPlan, model: &CostModel, records_in_flight: usize) -> CostEstimate {
    let g = |a: u64| a as f64 / 1e9;
    let cpu_secs = model.core_per_gcell * g(plan.core_area)
        + model.memory_per_gcell * g(plan.memory_area + plan.page_prot_area)
        + model.precompile_per_gcell * g(plan.precompile_area)
        + model.per_shard * plan.shards() as f64
        + model.per_mcycle * plan.cycles as f64 / 1e6;
    // A record holds its events (about 3 words a cell) and, while it is checked, its traces.
    let shard_max = plan.core_area_max.max(plan.element_threshold.min(plan.area()));
    let peak_bytes = records_in_flight.max(1) as u64 * shard_max * 4 * 3;
    CostEstimate { cpu_secs, peak_bytes }
}

fn machine() -> &'static Machine<F, RiscvAir<F>> {
    static MACHINE: OnceLock<Machine<F, RiscvAir<F>>> = OnceLock::new();
    MACHINE.get_or_init(RiscvAir::<F>::machine)
}

fn panic_text(e: &Box<dyn std::any::Any + Send>) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_default()
}

/// A uniformly random extension element from the OS CSPRNG (rejection-sampled base limbs).
fn random_ef(rng: &mut rand::rngs::OsRng) -> EF {
    EF::from_base_fn(|_| loop {
        let x = rng.next_u32() & 0x7fff_ffff;
        if x < F::ORDER_U32 {
            break F::from_canonical_u32(x);
        }
    })
}

/// The check's secret LogUp challenges: `alpha`, the beta seed (expanded as the verifier expands
/// it) and the public-values challenge.
struct Challenges {
    chips: LogUpChallenges,
    beta_seed: slop_multilinear::Point<EF>,
    pv_challenge: EF,
}

impl Challenges {
    fn draw(machine: &Machine<F, RiscvAir<F>>) -> Self {
        let mut rng = rand::rngs::OsRng;
        let arity = machine
            .chips()
            .iter()
            .flat_map(|c| c.sends().iter().chain(c.receives().iter()))
            .map(|i| i.values.len() + 1)
            .chain(
                ExecutionRecord::interactions_in_public_values().iter().map(|k| k.num_values() + 1),
            )
            .max()
            .unwrap_or(1);
        let dim = arity.next_power_of_two().ilog2() as usize;
        let alpha = random_ef(&mut rng);
        let beta_seed: slop_multilinear::Point<EF> =
            (0..dim).map(|_| random_ef(&mut rng)).collect::<Vec<_>>().into();
        let betas =
            slop_multilinear::partial_lagrange_blocking(&beta_seed).into_buffer().into_vec();
        let pv_challenge = random_ef(&mut rng);
        Self { chips: LogUpChallenges { alpha, betas }, beta_seed, pv_challenge }
    }
}

/// What every shard task shares.
struct Ctx {
    program: Arc<Program>,
    opts: FullCheckOpts,
    split_opts: SplitOpts,
    preprocessed: HashMap<String, RowMajorMatrix<F>>,
    challenges: Option<Challenges>,
    client: InMemoryArtifactClient,
    deferred: tokio::sync::Mutex<DeferredEvents>,
    failed: OnceLock<FullCheckFailure>,
    stop: AtomicBool,
    report: Mutex<FullCheckReport>,
    /// Every checked shard's range and public values.
    shards: Mutex<Vec<(ShardRange, Vec<F>)>>,
    in_flight: AtomicUsize,
    /// The pool of [`FullCheckOpts::threads`], if set.
    pool: Option<rayon::ThreadPool>,
}

impl Ctx {
    fn fail(&self, f: FullCheckFailure) {
        let _ = self.failed.set(f);
        self.stop.store(true, Ordering::SeqCst);
    }
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
    /// Runs `f` on the check's pool.
    fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }
}

/// A shard waiting to be checked.
enum PendingShard {
    /// A core shard, as the splicer sends it.
    Splice(SendSpliceTask),
    /// A memory or precompile shard.
    Data(ShardRange, TraceData),
}

/// Runs the full check of `program` on `stdin`.
///
/// # Errors
/// The first failure found (shards are checked concurrently, so with several failing shards which
/// one is reported may vary), with the counters so far.
pub async fn full_check(
    program: Arc<Program>,
    stdin: SP1Stdin,
    opts: FullCheckOpts,
) -> Result<FullCheckReport, Box<FullCheckError>> {
    let started = Instant::now();
    if program.enable_untrusted_programs {
        return Err(Box::new(FullCheckError {
            failure: FullCheckFailure::Unsupported("untrusted (mprotect) programs".into()),
            report: FullCheckReport::default(),
        }));
    }
    let machine = machine();
    let preprocessed = {
        let program = program.clone();
        tokio::task::spawn_blocking(move || {
            machine
                .chips()
                .par_iter()
                .filter_map(|c| {
                    c.generate_preprocessed_trace(&program).map(|t| (c.name().to_string(), t))
                })
                .collect::<HashMap<_, _>>()
        })
        .await
        .expect("preprocessed traces")
    };
    // The verifying key's start values; the image's cumulative sum is a point per image word, so
    // it is computed while the shards are checked.
    let key = tokio::task::spawn_blocking({
        let program = program.clone();
        move || CorePublicValuesKey {
            pc_start: MachineProgram::<F>::pc_start(program.as_ref()),
            initial_global_cumulative_sum: MachineProgram::<F>::initial_global_cumulative_sum(
                program.as_ref(),
            ),
            untrusted_config: MachineProgram::<F>::untrusted_config(program.as_ref()),
        }
    });
    // The controller's split options, validated as the controller validates them.
    let split_opts = match SplitOpts::try_new(
        &opts.core_opts,
        program.instructions.len(),
        program.enable_untrusted_programs,
    ) {
        Ok(s) => s,
        Err(e) => {
            return Err(Box::new(FullCheckError {
                failure: FullCheckFailure::Execution(format!("split options: {e}")),
                report: FullCheckReport::default(),
            }))
        }
    };
    let pool = match opts.threads {
        Some(n) => match rayon::ThreadPoolBuilder::new().num_threads(n.max(1)).build() {
            Ok(pool) => Some(pool),
            Err(e) => {
                return Err(Box::new(FullCheckError {
                    failure: FullCheckFailure::Execution(format!("thread pool: {e}")),
                    report: FullCheckReport::default(),
                }))
            }
        },
        None => None,
    };
    let ctx = Arc::new(Ctx {
        pool,
        program: program.clone(),
        challenges: opts.logup.then(|| Challenges::draw(machine)),
        opts,
        split_opts,
        preprocessed,
        client: InMemoryArtifactClient::new(),
        deferred: tokio::sync::Mutex::new(DeferredEvents::empty()),
        failed: OnceLock::new(),
        stop: AtomicBool::new(false),
        report: Mutex::new(FullCheckReport::default()),
        shards: Mutex::new(Vec::new()),
        in_flight: AtomicUsize::new(0),
    });

    // The executor and the controller's splicer and memory emitter, on a thread of their own.
    let (splice_tx, mut splice_rx) = mpsc::channel::<SendSpliceTask>(2);
    let (memory_tx, mut memory_rx) = mpsc::channel::<(ShardRange, TraceData)>(2);
    let executor = tokio::task::spawn_blocking({
        let ctx = ctx.clone();
        move || {
            let t = Instant::now();
            let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
                execute_and_splice(&ctx, &stdin, splice_tx, memory_tx)
            }));
            ctx.report.lock().unwrap().execute_secs = t.elapsed().as_secs_f64();
            match r {
                Ok(Ok(cycles)) => ctx.report.lock().unwrap().cycles = cycles,
                Ok(Err(e)) => ctx.fail(FullCheckFailure::Execution(e)),
                Err(p) => {
                    ctx.fail(FullCheckFailure::Execution(format!("panic: {}", panic_text(&p))))
                }
            }
        }
    });

    let records = Arc::new(Semaphore::new(ctx.opts.records_in_flight.max(1)));
    let mut tasks: JoinSet<Vec<(ShardRange, TraceData)>> = JoinSet::new();
    let mut queue: VecDeque<PendingShard> = VecDeque::new();
    let (mut splices_done, mut memory_done, mut final_split_done) = (false, false, false);
    let mut executor = Some(executor);
    loop {
        let inputs_done = splices_done && memory_done;
        if inputs_done && queue.is_empty() && tasks.is_empty() {
            if let Some(handle) = executor.take() {
                handle.await.expect("executor thread");
            }
            if final_split_done || ctx.stopped() {
                break;
            }
            // The executor is done: the accumulated precompile events make the last shards.
            let t = Instant::now();
            let last = {
                let mut deferred = ctx.deferred.lock().await;
                deferred.split(true, ctx.split_opts, &ctx.client).await
            };
            let last = match last {
                Ok(last) => last,
                Err(e) => {
                    ctx.fail(FullCheckFailure::Execution(format!("precompile shards: {e}")));
                    break;
                }
            };
            ctx.report.lock().unwrap().precompile_split_secs += t.elapsed().as_secs_f64();
            queue.extend(last.into_iter().map(|d| PendingShard::Data(ShardRange::precompile(), d)));
            final_split_done = true;
            continue;
        }
        tokio::select! {
            biased;
            Some(done) = tasks.join_next(), if !tasks.is_empty() => {
                match done {
                    Ok(more) => queue.extend(more.into_iter().map(|(r, d)| PendingShard::Data(r, d))),
                    Err(e) => ctx.fail(FullCheckFailure::Execution(format!("shard task: {e}"))),
                }
            }
            permit = records.clone().acquire_owned(), if !queue.is_empty() || !inputs_done => {
                let permit = permit.expect("semaphore");
                let next = match queue.pop_front() {
                    Some(p) => Some(p),
                    None if !splices_done => match splice_rx.recv().await {
                        Some(s) => Some(PendingShard::Splice(s)),
                        None => { splices_done = true; None }
                    },
                    None => match memory_rx.recv().await {
                        Some((r, d)) => Some(PendingShard::Data(r, d)),
                        None => { memory_done = true; None }
                    },
                };
                if let Some(p) = next {
                    let ctx = ctx.clone();
                    tasks.spawn(async move {
                        let more = check_pending(&ctx, p).await;
                        drop(permit);
                        more
                    });
                }
            }
        }
    }

    let mut report = std::mem::take(&mut *ctx.report.lock().unwrap());
    if let Some(f) = ctx.failed.get() {
        report.wall_secs = started.elapsed().as_secs_f64();
        return Err(Box::new(FullCheckError { failure: f.clone(), report }));
    }
    let t = Instant::now();
    let chain = {
        let mut shards = std::mem::take(&mut *ctx.shards.lock().unwrap());
        shards.sort_by_key(|(range, _)| *range);
        let pvs: Vec<&[F]> = shards.iter().map(|(_, pv)| pv.as_slice()).collect();
        let key = key.await.expect("verifying key values");
        SP1Verifier::verify_core_public_values(&key, &pvs).map_err(|e| format!("{e}"))
    };
    report.chain_secs = t.elapsed().as_secs_f64();
    report.wall_secs = started.elapsed().as_secs_f64();
    match chain {
        Ok(()) => Ok(report),
        Err(e) => Err(Box::new(FullCheckError { failure: FullCheckFailure::Chain(e), report })),
    }
}

/// The executor thread: runs the program, splices every chunk with the controller's splicer, then
/// emits the global memory shards with the controller's emitter. Returns the cycles.
fn execute_and_splice(
    ctx: &Ctx,
    stdin: &SP1Stdin,
    splice_tx: mpsc::Sender<SendSpliceTask>,
    memory_tx: mpsc::Sender<(ShardRange, TraceData)>,
) -> Result<u64, String> {
    let opts = &ctx.opts.core_opts;
    let program = ctx.program.clone();
    let mut executor = MinimalExecutorRunner::new(
        program.clone(),
        false,
        Some(opts.minimal_trace_chunk_threshold),
        opts.memory_limit,
        opts.trace_chunk_slots,
    );
    executor.set_max_chunk_cycles(Some(opts.minimal_trace_chunk_cycles));
    for buf in &stdin.buffer {
        executor.with_input(buf);
    }
    let memory = executor.unsafe_memory();
    let final_vm_state = FinalVmStateLock::new();
    let mut touched = CompressedMemory::new();
    let mut touched_pages = CompressedPages::new();
    let mut carry = None;
    while let Some(chunk) = executor.try_execute_chunk().map_err(|e| format!("executor: {e}"))? {
        if ctx.stopped() {
            return Ok(executor.global_clk());
        }
        if let Some(cap) = ctx.opts.max_cycles {
            if chunk.global_clk_end() > cap {
                return Err(format!("more than {cap} cycles"));
            }
        }
        carry = ChunkSplicer {
            program: program.clone(),
            nonce: ctx.opts.nonce,
            opts: opts.clone(),
            num_deferred_proofs: 0,
            final_vm_state: &final_vm_state,
            splicing_tx: &splice_tx,
            touched_addresses: &mut touched,
            touched_pages: &mut touched_pages,
        }
        .splice_with_carry(chunk, carry)
        .map_err(|e| format!("splicer: {e}"))?;
    }
    drop(splice_tx);
    if carry.is_some() {
        return Err("the last trace chunk ended inside a shard".into());
    }
    let final_state =
        *final_vm_state.get().ok_or_else(|| "the splicer never reached the halt".to_string())?;
    let threshold = ctx.split_opts.memory;
    let hint_init_values = global_memory_bitmap(&mut touched, executor.hints(), &program);
    emit_global_memory_shards(
        &program,
        &touched,
        &hint_init_values,
        &final_state.registers,
        threshold,
        // SAFETY: the executor has halted; its memory is no longer written.
        |addr| {
            let v = unsafe { memory.get(addr) };
            (v.value, v.clk)
        },
        |shard| {
            let (range, task) = memory_shard_task(shard, final_state, 0);
            memory_tx
                .blocking_send((range, TraceData::Memory(Box::new(task))))
                .map_err(|_| "check stopped".to_string())
        },
    )
    .map_err(|e| format!("memory shards: {e}"))?;
    Ok(executor.global_clk())
}

/// Builds and checks one shard; returns the precompile shards its deferred events completed.
async fn check_pending(ctx: &Arc<Ctx>, pending: PendingShard) -> Vec<(ShardRange, TraceData)> {
    if ctx.stopped() {
        return Vec::new();
    }
    let n = ctx.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    {
        let mut r = ctx.report.lock().unwrap();
        r.peak_records = r.peak_records.max(n);
    }
    let more = check_pending_inner(ctx, pending).await;
    ctx.in_flight.fetch_sub(1, Ordering::SeqCst);
    more
}

async fn check_pending_inner(
    ctx: &Arc<Ctx>,
    pending: PendingShard,
) -> Vec<(ShardRange, TraceData)> {
    // Build the record, as the core worker does.
    let built = tokio::task::spawn_blocking({
        let ctx = ctx.clone();
        move || {
            let t = Instant::now();
            let (range, data) = match pending {
                PendingShard::Splice(task) => (task.range, TraceData::Core(task.chunk.to_bytes())),
                PendingShard::Data(range, data) => (range, data),
            };
            let kind = match &data {
                TraceData::Core(_) => "core".to_string(),
                TraceData::Memory(_) => "memory".to_string(),
                TraceData::Precompile(_, code) => format!("precompile {code:?}"),
            };
            let shard = ShardLabel { kind, range };
            let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
                ctx.install(|| {
                    shard_record(
                        &ctx.program,
                        &ctx.opts.core_opts,
                        ctx.opts.nonce,
                        [0; 8],
                        data,
                        &ctx.client,
                    )
                })
            }));
            ctx.report.lock().unwrap().record_secs += t.elapsed().as_secs_f64();
            match r {
                Ok(Ok((record, deferred, _))) => Ok((shard, record, deferred)),
                Ok(Err(e)) => Err(Box::new(FullCheckFailure::TraceGen {
                    shard,
                    stage: "record",
                    chip: None,
                    message: e.to_string(),
                })),
                Err(p) => Err(Box::new(FullCheckFailure::TraceGen {
                    shard,
                    stage: "record",
                    chip: None,
                    message: panic_text(&p),
                })),
            }
        }
    })
    .await
    .expect("record task");
    let (shard, record, deferred) = match built {
        Ok(x) => x,
        Err(f) => {
            ctx.fail(*f);
            return Vec::new();
        }
    };

    // Its deferred events go to the controller's accumulator, which cuts the precompile shards.
    let mut more = Vec::new();
    if let Some(deferred) = deferred {
        let t = Instant::now();
        let codes: Vec<String> = deferred
            .precompile_events
            .events
            .iter()
            .map(|(code, events)| {
                format!(
                    "{code:?} x{} (threshold {})",
                    events.len(),
                    ctx.split_opts.syscall_threshold[*code]
                )
            })
            .collect();
        match DeferredEvents::defer_record(deferred, &ctx.client, ctx.split_opts).await {
            Ok(events) => {
                let mut acc = ctx.deferred.lock().await;
                acc.append(events, &ctx.client).await;
                match acc.split(false, ctx.split_opts, &ctx.client).await {
                    Ok(split) => {
                        more = split.into_iter().map(|d| (ShardRange::precompile(), d)).collect();
                    }
                    Err(e) => {
                        ctx.fail(FullCheckFailure::Execution(format!("precompile shards: {e}")));
                        return Vec::new();
                    }
                }
            }
            Err(e) => {
                ctx.fail(FullCheckFailure::TraceGen {
                    shard: shard.clone(),
                    stage: "defer",
                    chip: None,
                    message: format!("{e} (deferred events: {})", codes.join(", ")),
                });
                return Vec::new();
            }
        }
        ctx.report.lock().unwrap().precompile_split_secs += t.elapsed().as_secs_f64();
    }

    let checked = tokio::task::spawn_blocking({
        let ctx = ctx.clone();
        move || ctx.install(|| check_shard(&ctx, &shard, record)).map(|pv| (shard, pv))
    })
    .await
    .expect("check task");
    match checked {
        Ok((shard, pv)) => {
            {
                let mut r = ctx.report.lock().unwrap();
                match shard.kind.as_str() {
                    "core" => r.core_shards += 1,
                    "memory" => r.memory_shards += 1,
                    _ => r.precompile_shards += 1,
                }
            }
            ctx.shards.lock().unwrap().push((shard.range, pv));
        }
        Err(f) => ctx.fail(*f),
    }
    more
}

/// Generates one chip's main trace as the prover in use does.
fn chip_trace(
    chip: &Chip<F, RiscvAir<F>>,
    record: &ExecutionRecord,
    dependencies_in_trace: bool,
) -> RowMajorMatrix<F> {
    if dependencies_in_trace && chip.air.dependencies_in_trace() {
        // As the GPU provers' host trace generation (`generate_trace_into_with_dependencies`).
        let height = chip.air.num_rows(record).expect("num_rows");
        let width = chip.air.width();
        let mut values: Vec<F> = Vec::with_capacity(height * width);
        chip.air.generate_trace_into_with_dependencies(
            record,
            &mut values.spare_capacity_mut()[..height * width],
        );
        // SAFETY: the chip wrote every cell of the `height * width` slice.
        unsafe { values.set_len(height * width) };
        RowMajorMatrix::new(values, width)
    } else {
        chip.generate_trace(record, &mut ExecutionRecord::default())
    }
}

/// The checks of one shard's record: dependencies, shape, heights, traces, constraints, LogUp.
/// Returns its public values.
fn check_shard(
    ctx: &Ctx,
    shard: &ShardLabel,
    mut record: ExecutionRecord,
) -> Result<Vec<F>, Box<FullCheckFailure>> {
    let machine = machine();
    let deps_in_trace = ctx.opts.dependencies_in_trace;

    let t = Instant::now();
    let deps = std::panic::catch_unwind(AssertUnwindSafe(|| {
        shard_dependencies(machine, &mut record, deps_in_trace);
    }));
    ctx.report.lock().unwrap().dependency_secs += t.elapsed().as_secs_f64();
    if let Err(p) = deps {
        return Err(Box::new(FullCheckFailure::TraceGen {
            shard: shard.clone(),
            stage: "dependencies",
            chip: None,
            message: panic_text(&p),
        }));
    }

    // Shape and heights, before any trace exists.
    let chips: Vec<&Chip<F, RiscvAir<F>>> =
        machine.chips().iter().filter(|c| c.included(&record)).collect();
    let set = chips.iter().map(|c| (*c).clone()).collect();
    if machine.smallest_cluster(&set).is_none() {
        return Err(Box::new(FullCheckFailure::Shape {
            shard: shard.clone(),
            chips: chips.iter().map(|c| c.name().to_string()).collect(),
        }));
    }
    let max = 1usize << ctx.opts.max_log_row_count;
    for chip in &chips {
        let rows = chip.air.num_rows(&record).unwrap_or(0);
        if rows > max {
            return Err(Box::new(FullCheckFailure::Height {
                shard: shard.clone(),
                chip: chip.name().to_string(),
                rows,
                max,
            }));
        }
    }
    // The Global chip's trace generation writes the shard's global cumulative sum into the record
    // (the prover reads the public values after every trace): generate it first.
    let t = Instant::now();
    let global = chips.iter().find(|c| matches!(c.air.as_ref(), RiscvAir::Global(_))).map(|chip| {
        std::panic::catch_unwind(AssertUnwindSafe(|| chip_trace(chip, &record, deps_in_trace)))
            .map_err(|p| panic_text(&p))
    });
    let global_secs = t.elapsed().as_secs_f64();
    let global = match global {
        Some(Err(message)) => {
            return Err(Box::new(FullCheckFailure::TraceGen {
                shard: shard.clone(),
                stage: "trace",
                chip: Some("Global".into()),
                message,
            }))
        }
        Some(Ok(trace)) => Some(trace),
        None => None,
    };
    let global = Mutex::new(global);
    ctx.report.lock().unwrap().trace_secs += global_secs;
    let public_values: Vec<F> = record.public_values::<F>();

    // Traces and the packed pass, chip by chip. With dependencies in the traces, the byte and
    // range tables count the other chips' lookups, so they go last (as on the GPU).
    let is_table = |c: &&Chip<F, RiscvAir<F>>| {
        deps_in_trace
            && matches!(c.air.as_ref(), RiscvAir::ByteLookup(_) | RiscvAir::RangeLookup(_))
    };
    let (tables, first): (Vec<_>, Vec<_>) = chips.iter().copied().partition(is_table);
    let ch = ctx.challenges.as_ref().map(|c| &c.chips);
    let mut verdicts: Vec<ChipOutcome> = Vec::new();
    for group in [first, tables] {
        let v: Vec<_> = group
            .par_iter()
            .map(|chip| {
                let t = Instant::now();
                let pregenerated = if matches!(chip.air.as_ref(), RiscvAir::Global(_)) {
                    global.lock().unwrap().take()
                } else {
                    None
                };
                let trace = match pregenerated {
                    Some(trace) => Ok(trace),
                    None => std::panic::catch_unwind(AssertUnwindSafe(|| {
                        chip_trace(chip, &record, deps_in_trace)
                    })),
                };
                let trace_secs = t.elapsed().as_secs_f64();
                let trace = match trace {
                    Ok(t) => t,
                    Err(p) => return (chip.name().to_string(), Err(panic_text(&p))),
                };
                let pre =
                    ctx.preprocessed.get(chip.name()).map(|p| (p.values.as_slice(), p.width()));
                let t = Instant::now();
                let (verdict, logup_secs) = if ctx.opts.fused {
                    (
                        check_chip(
                            chip,
                            pre,
                            &trace.values,
                            trace.width(),
                            &public_values,
                            true,
                            ch,
                        ),
                        0.0,
                    )
                } else {
                    let mut v = check_chip(
                        chip,
                        pre,
                        &trace.values,
                        trace.width(),
                        &public_values,
                        true,
                        None,
                    );
                    let tl = Instant::now();
                    if ch.is_some() {
                        v.logup = check_chip(
                            chip,
                            pre,
                            &trace.values,
                            trace.width(),
                            &public_values,
                            false,
                            ch,
                        )
                        .logup;
                    }
                    (v, tl.elapsed().as_secs_f64())
                };
                let check_secs = t.elapsed().as_secs_f64();
                let mut verdict = verdict;
                verdict.rows = trace.height();
                (chip.name().to_string(), Ok((verdict, trace_secs, check_secs, logup_secs)))
            })
            .collect();
        verdicts.extend(v);
    }

    // Counters, then the first failure in chip order.
    {
        let mut r = ctx.report.lock().unwrap();
        for (name, v) in &verdicts {
            if let Ok((cv, trace_secs, check_secs, logup_secs)) = v {
                r.trace_secs += trace_secs;
                r.check_secs += check_secs;
                r.logup_secs += logup_secs;
                r.rows += cv.rows as u64;
                let width =
                    machine.chips().iter().find(|c| c.name() == name).map_or(0, |c| c.width());
                r.cells += (cv.rows * width) as u64;
                *r.chip_rows.entry(name.clone()).or_default() += cv.rows as u64;
                let e = r.chip_secs.entry(name.clone()).or_default();
                e.0 += trace_secs;
                e.1 += check_secs;
            }
        }
    }
    verdicts.sort_by(|a, b| a.0.cmp(&b.0));
    let mut total = EF::zero();
    for (name, v) in &verdicts {
        match v {
            Err(message) => {
                return Err(Box::new(FullCheckFailure::TraceGen {
                    shard: shard.clone(),
                    stage: "trace",
                    chip: Some(name.clone()),
                    message: message.clone(),
                }))
            }
            Ok((cv, ..)) => {
                if cv.fail_rows > 0 {
                    return Err(Box::new(FullCheckFailure::Constraint {
                        shard: shard.clone(),
                        chip: name.clone(),
                        rows_failing: cv.fail_rows,
                        first_row: cv.first_rows[0],
                        constraints: cv.first_constraints.clone(),
                    }));
                }
                match cv.logup {
                    Some(Some(s)) => total += s,
                    Some(None) => {
                        return Err(Box::new(FullCheckFailure::LogUp {
                            shard: shard.clone(),
                            detail: format!("a fingerprint of {name} vanished"),
                        }))
                    }
                    None => {}
                }
            }
        }
    }
    if let Some(c) = &ctx.challenges {
        let pv = LogUpGkrVerifier::<SP1GlobalContext, CoreSC>::verify_public_values(
            c.pv_challenge,
            &c.chips.alpha,
            &c.beta_seed,
            &public_values,
        )
        .map_err(|e| {
            Box::new(FullCheckFailure::LogUp {
                shard: shard.clone(),
                detail: format!("public values: {e:?}"),
            })
        })?;
        total += pv;
        if total != EF::zero() {
            let detail = if std::env::var_os("FULLCHECK_DEBUG").is_some() {
                let d = debug_balance(ctx, &chips, &record, &public_values);
                eprintln!("FULLCHECK_DEBUG {shard}: {d}");
                d
            } else {
                String::new()
            };
            return Err(Box::new(FullCheckFailure::LogUp {
                shard: shard.clone(),
                detail: format!("the sends and receives do not balance{detail}"),
            }));
        }
    }
    Ok(public_values)
}

/// Debugging aid (`FULLCHECK_DEBUG`): the unbalanced interactions of a shard, counted exactly
/// (per kind and values, every scope), with each chip's share.
fn debug_balance(
    ctx: &Ctx,
    chips: &[&Chip<F, RiscvAir<F>>],
    record: &ExecutionRecord,
    public_values: &[F],
) -> String {
    use sp1_hypercube::{air::InteractionScope, interaction_counts, InteractionKey};
    let mut out = String::new();
    // Per chip: the byte lookups its dependencies count against the Byte/Range sends of its trace.
    for chip in chips {
        if matches!(chip.air.as_ref(), RiscvAir::ByteLookup(_) | RiscvAir::RangeLookup(_)) {
            continue;
        }
        let mut alone = record.clone();
        alone.byte_lookups.clear();
        alone.byte_lookup_counts.clear();
        let mut output = ExecutionRecord::default();
        chip.generate_dependencies(&alone, &mut output);
        let counted: u64 =
            alone.byte_lookup_counts.sum().iter().map(|c| u64::from(*c)).sum::<u64>()
                + output.byte_lookup_counts.sum().iter().map(|c| u64::from(*c)).sum::<u64>()
                + output.byte_lookups.values().map(|c| *c as u64).sum::<u64>();
        let main = chip_trace(chip, record, ctx.opts.dependencies_in_trace);
        let pre = ctx.preprocessed.get(chip.name());
        let sent: u64 = interaction_counts(
            chip,
            pre,
            &main,
            InteractionScope::Local,
            None::<&std::collections::hash_map::RandomState>,
            None,
        )
        .iter()
        .filter(|(k, _)| k.kind == sp1_hypercube::InteractionKind::Byte)
        .map(|(_, v)| u64::from(v.as_canonical_u32()))
        .sum();
        if counted != sent {
            out.push_str(&format!(" [{}: deps {counted} trace {sent}]", chip.name()));
        }
    }
    for scope in [InteractionScope::Local, InteractionScope::Global] {
        let mut balance: hashbrown::HashMap<InteractionKey<F>, F> = hashbrown::HashMap::new();
        let mut per_chip: Vec<(String, hashbrown::HashMap<InteractionKey<F>, F>)> = Vec::new();
        for chip in chips {
            let main = chip_trace(chip, record, ctx.opts.dependencies_in_trace);
            let pre = ctx.preprocessed.get(chip.name());
            let c = interaction_counts(
                chip,
                pre,
                &main,
                scope,
                None::<&std::collections::hash_map::RandomState>,
                None,
            );
            for (k, v) in &c {
                *balance.entry(k.clone()).or_insert(F::zero()) += *v;
            }
            per_chip.push((chip.name().to_string(), c));
        }
        let mut folder = sp1_hypercube::DebugPublicValuesConstraintFolder::<F> {
            perm_challenges: (&F::zero(), &[]),
            alpha: F::zero(),
            accumulator: F::zero(),
            interactions: vec![],
            public_values,
            _marker: std::marker::PhantomData,
        };
        ExecutionRecord::eval_public_values(&mut folder);
        let pv_kinds: Vec<_> =
            folder.interactions.iter().filter(|i| i.1 == scope).map(|i| (i.0, i.3)).collect();
        let mut pv_counts: hashbrown::HashMap<InteractionKey<F>, F> = hashbrown::HashMap::new();
        for (kind, s, values, m) in &folder.interactions {
            if *s == scope {
                let k =
                    InteractionKey { kind: *kind, fingerprint: 0, values: values.clone().into() };
                *balance.entry(k.clone()).or_insert(F::zero()) += *m;
                *pv_counts.entry(k).or_insert(F::zero()) += *m;
            }
        }
        per_chip.push(("PublicValues".into(), pv_counts));
        let bad: Vec<_> = balance.iter().filter(|(_, v)| !v.is_zero()).take(40).collect();
        out.push_str(&format!(
            "; {scope:?}: {} unbalanced keys (public-value interactions {})",
            balance.values().filter(|v| !v.is_zero()).count(),
            pv_kinds.len()
        ));
        for (k, v) in bad {
            let who: Vec<String> =
                per_chip.iter().filter_map(|(n, c)| c.get(k).map(|m| format!("{n}:{m}"))).collect();
            out.push_str(&format!(
                " [{:?} {:?} = {v} by {who:?}]",
                k.kind,
                k.values.iter().map(|x| x.as_canonical_u32()).collect::<Vec<_>>()
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use sp1_core_executor::{add_halt, Instruction, Opcode, Register, SyscallCode};

    use super::*;

    fn li(rd: Register, value: u64) -> Instruction {
        Instruction::new(Opcode::ADDI, rd as u8, 0, value, false, true)
    }

    /// Stores a word, commits both digests' words as `syscall_halt` does, and halts.
    fn program() -> Arc<Program> {
        let mut instructions = vec![
            li(Register::X6, 0x10_0000),
            li(Register::X7, 5),
            Instruction::new(Opcode::SD, Register::X7 as u8, Register::X6 as u64, 0, false, true),
        ];
        for code in [SyscallCode::COMMIT, SyscallCode::COMMIT_DEFERRED_PROOFS] {
            for i in 0..8 {
                instructions.extend([
                    li(Register::X5, code as u64),
                    li(Register::X10, i),
                    li(Register::X11, 0),
                    Instruction::new(
                        Opcode::ECALL,
                        Register::X5 as u8,
                        Register::X10 as u64,
                        Register::X11 as u64,
                        false,
                        false,
                    ),
                ]);
            }
        }
        add_halt(&mut instructions);
        Arc::new(Program::new(instructions, 0, 0))
    }

    #[tokio::test]
    async fn an_honest_run_passes_with_both_dependency_settings() {
        for deps in [false, true] {
            let mut opts = FullCheckOpts::at_tier(1 << 22);
            opts.dependencies_in_trace = deps;
            let report = full_check(program(), SP1Stdin::new(), opts).await.unwrap();
            assert_eq!(report.core_shards, 1);
            assert!(report.memory_shards >= 1);
        }
    }
}
