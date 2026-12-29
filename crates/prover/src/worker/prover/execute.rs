use futures::{stream::FuturesUnordered, StreamExt};
use slop_futures::pipeline::{AsyncEngine, AsyncWorker, Pipeline, SubmitHandle};
use sp1_core_executor::{
    ExecutionError, ExecutionReport, GasEstimatingVMEnum, Program, Provability, SP1Context,
    SP1CoreOpts, SP1RecursionProof,
};
use sp1_core_executor_runner::MinimalExecutorRunner;
use sp1_core_machine::io::SP1Stdin;
use sp1_core_machine::riscv::RiscvAir;
use sp1_hypercube::air::{PROOF_NONCE_NUM_WORDS, PV_DIGEST_NUM_WORDS};
use sp1_hypercube::{Machine, MachineVerifyingKey, SP1PcsProofInner, SP1VerifyingKey};
use sp1_jit::TraceChunkRaw;
use sp1_primitives::io::SP1PublicValues;
use sp1_primitives::{SP1Field, SP1GlobalContext};
use std::sync::Arc;
use tracing::Instrument;

use crate::verify::SP1Verifier;
#[cfg(feature = "mprotect")]
use crate::{recursion::RecursionVks, worker::DEFAULT_MAX_COMPOSE_ARITY};

type DeferredProofInput =
    (SP1RecursionProof<SP1GlobalContext, SP1PcsProofInner>, MachineVerifyingKey<SP1GlobalContext>);
use crate::worker::{
    FinalVmState, FinalVmStateLock, DEFAULT_GAS_EXECUTOR_BUFFER_SIZE,
    DEFAULT_NUM_GAS_EXECUTOR_WORKERS,
};

/// Configuration for the executor.
#[derive(Debug, Clone)]
pub struct SP1ExecutorConfig {
    /// The number of gas executors.
    pub num_gas_executors: usize,
    /// The buffer size for the gas executor.
    pub gas_executor_buffer_size: usize,
}

impl Default for SP1ExecutorConfig {
    fn default() -> Self {
        let num_gas_executors = std::env::var("SP1_WORKER_NUMBER_OF_GAS_EXECUTORS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_NUM_GAS_EXECUTOR_WORKERS);
        let gas_executor_buffer_size = std::env::var("SP1_WORKER_GAS_EXECUTOR_BUFFER_SIZE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_GAS_EXECUTOR_BUFFER_SIZE);
        Self { num_gas_executors, gas_executor_buffer_size }
    }
}

pub fn initialize_gas_engine(
    config: &SP1ExecutorConfig,
    program: Arc<Program>,
    nonce: [u32; PROOF_NONCE_NUM_WORDS],
    opts: SP1CoreOpts,
    calculate_gas: bool,
) -> GasExecutingEngine {
    let workers = (0..config.num_gas_executors)
        .map(|_| GasExecutingWorker::new(program.clone(), nonce, opts.clone(), calculate_gas))
        .collect();
    AsyncEngine::new(workers, config.gas_executor_buffer_size)
}

pub type GasExecutingEngine =
    AsyncEngine<GasExecutingTask, Result<ExecutionReport, ExecutionError>, GasExecutingWorker>;

/// A task for gas estimation on a trace chunk.
pub struct GasExecutingTask {
    pub chunk: TraceChunkRaw,
    /// Lock to store the final VM state when execution completes.
    pub final_vm_state: FinalVmStateLock,
}

#[derive(Debug, Clone)]
pub struct GasExecutingWorker {
    program: Arc<Program>,
    nonce: [u32; PROOF_NONCE_NUM_WORDS],
    opts: SP1CoreOpts,
    calculate_gas: bool,
}

impl GasExecutingWorker {
    pub fn new(
        program: Arc<Program>,
        nonce: [u32; PROOF_NONCE_NUM_WORDS],
        opts: SP1CoreOpts,
        calculate_gas: bool,
    ) -> Self {
        Self { program, nonce, opts, calculate_gas }
    }
}

impl AsyncWorker<GasExecutingTask, Result<ExecutionReport, ExecutionError>> for GasExecutingWorker {
    async fn call(&self, input: GasExecutingTask) -> Result<ExecutionReport, ExecutionError> {
        let GasExecutingTask { chunk, final_vm_state } = input;
        if !self.calculate_gas {
            return Ok(ExecutionReport::default());
        }
        let mut gas_estimating_vm =
            GasEstimatingVMEnum::new(&chunk, self.program.clone(), self.nonce, self.opts.clone());
        let report = gas_estimating_vm.execute()?;

        // If the VM has completed execution, set the final state.
        if gas_estimating_vm.is_done() {
            let final_state = FinalVmState::from_gas_estimating_vm_enum(&gas_estimating_vm);
            final_vm_state.set(final_state).map_err(|e| {
                ExecutionError::Other(format!("failed to set final vm state: {}", e))
            })?;
        }

        Ok(report)
    }
}

fn verify_deferred_proofs(
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
    proofs: &[DeferredProofInput],
) -> anyhow::Result<()> {
    if proofs.is_empty() {
        return Ok(());
    }
    #[cfg(feature = "mprotect")]
    let verifier_vks = RecursionVks::new(None, DEFAULT_MAX_COMPOSE_ARITY, false).to_verifier_vks();
    #[cfg(not(feature = "mprotect"))]
    let verifier_vks = crate::verify::VerifierRecursionVks::default();
    let verifier = SP1Verifier::new_with_machine(verifier_vks, machine.clone());
    for (index, (proof, vk)) in proofs.iter().enumerate() {
        let sp1_vk = SP1VerifyingKey { vk: vk.clone() };
        verifier
            .verify_compressed(proof, &sp1_vk)
            .map_err(|e| anyhow::anyhow!("deferred proof {index} failed verification: {e}"))?;
    }
    Ok(())
}

pub async fn execute_with_options(
    program: Arc<Program>,
    stdin: SP1Stdin,
    context: SP1Context<'static>,
    opts: SP1CoreOpts,
    executor_config: SP1ExecutorConfig,
) -> anyhow::Result<(SP1PublicValues, [u8; 32], ExecutionReport)> {
    execute_with_options_and_machine(
        program,
        stdin,
        context,
        opts,
        executor_config,
        RiscvAir::machine(),
    )
    .await
}

/// Same as [`execute_with_options`] but with a custom machine.
pub async fn execute_with_options_and_machine(
    program: Arc<Program>,
    stdin: SP1Stdin,
    context: SP1Context<'static>,
    opts: SP1CoreOpts,
    executor_config: SP1ExecutorConfig,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> anyhow::Result<(SP1PublicValues, [u8; 32], ExecutionReport)> {
    // The return values of the spawned tasks.
    enum ExecutorOutput {
        VerifyDone,
        Report(ExecutionReport),
        PublicValues {
            shard_plans: Vec<sp1_core_executor::plan::TierPlan>,
            check: Option<Box<CheckParts>>,
            public_values: SP1PublicValues,
            public_value_digest: [u32; PV_DIGEST_NUM_WORDS],
            deferred_proofs_digest: Option<[u32; 8]>,
            provability: Provability,
            final_state: Option<sp1_core_executor::ExecutorFinalState>,
            #[cfg(feature = "profiling")]
            cycle_tracker: hashbrown::HashMap<String, u64>,
            #[cfg(feature = "profiling")]
            invocation_tracker: hashbrown::HashMap<String, u64>,
        },
    }

    // zk-miner: what the blocking executor task hands the integrated check (the executor itself,
    // for the final memory, and the replaying layers' results).
    struct CheckParts {
        executor: MinimalExecutorRunner,
        touched: Option<sp1_core_executor::CompressedMemory>,
        plan_secs: f64,
        precompiles: Option<PrecompileOutcome>,
    }
    type PrecompileOutcome =
        (sp1_core_machine::utils::SelpreOutcome, bool, f64, sp1_core_executor::CompressedMemory);

    let started = std::time::Instant::now();
    let mut join_set = tokio::task::JoinSet::new();
    let SP1Stdin { buffer, proofs, .. } = stdin;
    // zk-miner: the full check re-traces the run from its input.
    let full_check_stdin = context
        .provability_check
        .as_ref()
        .is_some_and(|c| c.full_constraints)
        .then(|| buffer.clone());
    let num_deferred_proofs = proofs.len();

    let calculate_gas = context.calculate_gas;
    let nonce = context.proof_nonce;
    let max_cycles = context.max_cycles;
    let output_consumers = context.output_consumers.clone();
    // Gas estimation chunks at its own dedicated cadence, decoupled from
    // `minimal_trace_chunk_threshold`. The metered gas depends on the chunk size (each chunk is
    // treated as a shard for memory-boundary accounting), so it must not track the memory-only
    // knob that #2793 shrank. See `GAS_TRACE_CHUNK_THRESHOLD`.
    let minimal_trace_chunk_threshold =
        if context.calculate_gas { Some(opts.gas_trace_chunk_threshold) } else { None };
    let memory_limit = opts.memory_limit;
    // The gas path uses its own (smaller) slot count: gas chunks are 8× larger, so the SHM ring is
    // bounded by `gas_trace_chunk_slots × ~2.2 GiB`. This is the standalone gas-estimation run;
    // proving uses `trace_chunk_slots` on a different path and is unaffected.
    let trace_chunk_slots = opts.gas_trace_chunk_slots;
    // zk-miner: the shard plan rides on the same chunks as the gas, on a thread of its own (each
    // threshold replays on its own thread too), one chunk behind at most.
    // zk-miner: the integrated provability check (`sp1_core_executor::provability`) rides on this
    // same execution: its tiers are the planner's, and the precompile check replays the same
    // chunks on a thread of its own.
    let check = context.provability_check.clone();
    let plan_thresholds = match &check {
        Some(c) => c.tiers.clone(),
        None => context.shard_plan_thresholds.clone(),
    };
    let max_core_shards = check
        .as_ref()
        .map_or(sp1_core_executor::plan::DEFAULT_MAX_CORE_SHARDS, |c| c.max_core_shards);
    let threads = check.as_ref().and_then(|c| c.threads).map(|t| t.max(1));
    let planner = (!plan_thresholds.is_empty()).then(|| {
        let mut planner = sp1_core_executor::plan::ShardPlanner::new(
            program.clone(),
            &opts,
            &plan_thresholds,
            nonce,
        )
        .with_max_core_shards(max_core_shards);
        if threads == Some(1) {
            planner = planner.sequential();
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<sp1_jit::TraceChunkRaw>(1);
        let handle = std::thread::spawn(move || {
            let mut busy = std::time::Duration::ZERO;
            for chunk in rx {
                if planner.active() {
                    let t = std::time::Instant::now();
                    planner.push_chunk(&chunk);
                    busy += t.elapsed();
                }
            }
            (planner, busy)
        });
        (tx, handle)
    });
    let precompile_checker = check
        .as_ref()
        .filter(|c| c.precompile_check != sp1_core_executor::provability::PrecompileCheck::Off)
        .map(|c| {
            let sel = sp1_core_machine::utils::SelpreOpts {
                interactions: c.precompile_check
                    == sp1_core_executor::provability::PrecompileCheck::ConstraintsAndInteractions,
                group: None,
                merge_rows: Some(1 << 20),
                only: match c.precompile_codes {
                    sp1_core_executor::provability::PrecompileCodes::All => None,
                    sp1_core_executor::provability::PrecompileCodes::FieldArithmetic => {
                        Some(|code| {
                            sp1_core_executor::provability::PrecompileCodes::FieldArithmetic
                                .checks(code)
                        })
                    }
                },
            };
            let cap = c.precompile_event_cap;
            let ck = sp1_core_machine::utils::SelectivePrecompileChecker::new(
                program.clone(),
                &opts,
                sel,
            );
            let (tx, rx) = std::sync::mpsc::sync_channel::<sp1_jit::TraceChunkRaw>(1);
            let handle = std::thread::spawn(move || -> PrecompileOutcome {
                let t = std::time::Instant::now();
                let mut ck = match ck {
                    Ok(ck) => ck,
                    Err(v) => {
                        for _ in rx {}
                        return (
                            Err(Box::new((v, Default::default()))),
                            false,
                            t.elapsed().as_secs_f64(),
                            sp1_core_executor::CompressedMemory::new(),
                        );
                    }
                };
                // Chunks replay on up to 4 threads, or `ProvabilityOpts::threads` (each chunk's
                // replay is independent); their events are checked here, in arrival order.
                let replay_threads = threads.unwrap_or(4);
                let mut busy = std::time::Duration::ZERO;
                let mut capped = false;
                let replayer = ck.replayer();
                let mut inflight: std::collections::VecDeque<
                    std::thread::JoinHandle<
                        Result<
                            sp1_core_machine::utils::ReplayedChunk,
                            sp1_core_machine::utils::SelpreViolation,
                        >,
                    >,
                > = std::collections::VecDeque::new();
                let t_first = std::time::Instant::now();
                let absorb_one = |ck: &mut sp1_core_machine::utils::SelectivePrecompileChecker,
                                  h: std::thread::JoinHandle<_>,
                                  capped: &mut bool| {
                    let r = h.join().unwrap_or_else(|_| {
                        Err(sp1_core_machine::utils::SelpreViolation::Execution(
                            "the precompile replay panicked".into(),
                        ))
                    });
                    if !*capped {
                        ck.absorb(r);
                        if cap.is_some_and(|cap| ck.events() > cap) {
                            *capped = true;
                        }
                    }
                };
                for chunk in rx {
                    if capped || ck.failed() {
                        continue;
                    }
                    let rp = replayer.clone();
                    inflight.push_back(std::thread::spawn(move || rp.replay(&chunk)));
                    if inflight.len() >= replay_threads {
                        let h = inflight.pop_front().unwrap();
                        absorb_one(&mut ck, h, &mut capped);
                    }
                }
                while let Some(h) = inflight.pop_front() {
                    absorb_one(&mut ck, h, &mut capped);
                }
                busy += t_first.elapsed();
                let t = std::time::Instant::now();
                let words = std::mem::replace(
                    &mut ck.precompile_words,
                    sp1_core_executor::CompressedMemory::new(),
                );
                let result = if capped { Ok(ck.stats.clone()) } else { ck.finish() };
                busy += t.elapsed();
                (result, capped, busy.as_secs_f64(), words)
            });
            (tx, handle)
        });
    let selpre_opts = opts.clone();
    let gas_engine =
        initialize_gas_engine(&executor_config, program.clone(), nonce, opts, calculate_gas);

    if context.deferred_proof_verification {
        join_set.spawn_blocking(move || {
            verify_deferred_proofs(machine, &proofs)?;
            Ok::<_, anyhow::Error>(ExecutorOutput::VerifyDone)
        });
    }

    let mut minimal_executor = MinimalExecutorRunner::new(
        program.clone(),
        false,
        minimal_trace_chunk_threshold,
        memory_limit,
        trace_chunk_slots,
    );
    minimal_executor.set_output_consumers(output_consumers);
    // zk-miner: the cap is also enforced inside the executor, each instruction: the accumulator's
    // check below runs only when a gas chunk closes, which a guest that barely touches memory can
    // put off for ever.
    minimal_executor.set_max_cycles(max_cycles);

    // Feed stdin buffers to the executor
    for buf in buffer {
        minimal_executor.with_input(&buf);
    }

    // Create a shared final VM state lock that will be set when execution completes.
    let final_vm_state = FinalVmStateLock::new();

    // Execute the program to completion, collecting all trace chunks
    let (handle_sender, mut handle_receiver) = tokio::sync::mpsc::unbounded_channel();

    // Spawn a task that runs gas executors.
    join_set.spawn(async move {
        let mut report = ExecutionReport::default();
        let max_cycles = max_cycles.unwrap_or(u64::MAX);
        let mut gas_handles: FuturesUnordered<SubmitHandle<GasExecutingEngine>> =
            FuturesUnordered::new();
        loop {
            tokio::select! {
                Some(result) = handle_receiver.recv() => {
                    let gas_handles_len = gas_handles.len();
                    tracing::debug!(num_gas_handles = %gas_handles_len, "Received gas handle");
                    gas_handles.push(result);

                }

                Some(result) = gas_handles.next() => {
                    let chunk_report = result.map_err(|e| anyhow::anyhow!("gas task panicked: {}", e))??;
                    let gas_handles_len = gas_handles.len();
                    tracing::debug!(num_gas_handles = %gas_handles_len, "Gas task finished.");
                    report += chunk_report;

                    let total_instructions = report.total_instruction_count();
                    if total_instructions >= max_cycles {
                        tracing::debug!("Cycle limit reached, stopping execution");
                        return Err(anyhow::Error::new(ExecutionError::ExceededCycleLimit(
                            max_cycles,
                        )));
                    }
                }

                else => {
                    tracing::debug!("No more gas handles to receive");
                    break;
                }
            }
        }
        while let Some(result) = gas_handles.next().await {
            let chunk_report = result.map_err(|e| anyhow::anyhow!("gas task panicked: {}", e))??;
            report += chunk_report;
        }
        Ok::<_, anyhow::Error>(ExecutorOutput::Report(report))
    }.instrument(tracing::debug_span!("report_accumulator")));

    // Spawn a blocking task to run the minimal executor.
    let final_vm_state_clone = final_vm_state.clone();
    let check_requested = check.is_some();
    let pre_all_codes = check.as_ref().is_some_and(|c| {
        c.precompile_codes == sp1_core_executor::provability::PrecompileCodes::All
    });
    join_set.spawn_blocking(move || {
        let (plan_tx, plan_handle) = planner.unzip();
        let (pre_tx, pre_handle) = precompile_checker.unzip();
        let mut last_ecalls = Some((0u64, 0u64));
        while let Some(chunk) = minimal_executor.try_execute_chunk()? {
            if let Some(tx) = &plan_tx {
                tx.send(chunk.clone()).map_err(|_| anyhow::anyhow!("the shard planner stopped"))?;
            }
            if let Some(tx) = &pre_tx {
                // A chunk with no ecall of a checked precompile needs no precompile replay (the
                // replay of a chunk starts from the chunk's own state).
                let now = minimal_executor.precompile_ecalls();
                let checked = |c: (u64, u64)| if pre_all_codes { c.0 } else { c.0 - c.1 };
                let needed = match (now, last_ecalls) {
                    (Some(n), Some(l)) => checked(n) > checked(l),
                    _ => true,
                };
                last_ecalls = now;
                if needed {
                    tx.send(chunk.clone())
                        .map_err(|_| anyhow::anyhow!("the precompile check stopped"))?;
                }
            }
            let handle = gas_engine
                .blocking_submit(GasExecutingTask {
                    chunk,
                    final_vm_state: final_vm_state_clone.clone(),
                })
                .map_err(|e| anyhow::anyhow!("Gas engine submission failed: {}", e))?;
            handle_sender.send(handle)?;
        }
        tracing::debug!("minimal executor finished in {} cycles", minimal_executor.global_clk());

        // Extract cycle tracker data before consuming the executor
        #[cfg(feature = "profiling")]
        let cycle_tracker = minimal_executor.take_cycle_tracker_totals();
        #[cfg(feature = "profiling")]
        let invocation_tracker = minimal_executor.take_invocation_tracker();

        let public_value_digest = minimal_executor.public_value_digest();
        let deferred_proofs_digest = minimal_executor.deferred_proofs_digest();
        let provability = minimal_executor.provability();
        drop(plan_tx);
        drop(pre_tx);
        let mut plan_secs = 0.0;
        let (shard_plans, touched) = match plan_handle {
            Some(handle) => {
                let (planner, busy) =
                    handle.join().map_err(|_| anyhow::anyhow!("the shard planner panicked"))?;
                let t = std::time::Instant::now();
                let r = planner.finish_with_touched(minimal_executor.hints());
                plan_secs = (busy + t.elapsed()).as_secs_f64();
                r
            }
            None => (Vec::new(), None),
        };
        let precompiles = match pre_handle {
            Some(handle) => {
                Some(handle.join().map_err(|_| anyhow::anyhow!("the precompile check panicked"))?)
            }
            None => None,
        };
        let final_state = minimal_executor.final_state_summary();
        let (public_value_stream, check) = if check_requested {
            let stream = minimal_executor.public_values_stream().clone();
            let parts = CheckParts { executor: minimal_executor, touched, plan_secs, precompiles };
            (stream, Some(Box::new(parts)))
        } else {
            (minimal_executor.into_public_values_stream(), None)
        };
        let public_values = SP1PublicValues::from(&public_value_stream);

        tracing::info!("public_value_stream: {:?}", public_value_stream);
        Ok::<_, anyhow::Error>(ExecutorOutput::PublicValues {
            shard_plans,
            check,
            public_values,
            public_value_digest,
            deferred_proofs_digest,
            provability,
            final_state,
            #[cfg(feature = "profiling")]
            cycle_tracker,
            #[cfg(feature = "profiling")]
            invocation_tracker,
        })
    });

    // Wait for all gas calculations to complete.
    let mut final_report = ExecutionReport::default();
    let mut public_values = SP1PublicValues::default();
    let mut minimal_executor_digest: Option<[u32; PV_DIGEST_NUM_WORDS]> = None;
    let mut deferred_digest: Option<[u32; 8]> = None;
    let mut provability = Provability::NotTracked;
    let mut shard_plans = Vec::new();
    let mut check_parts: Option<Box<CheckParts>> = None;
    let mut executor_final_state = None;
    #[cfg(feature = "profiling")]
    let mut cycle_tracker_data: Option<(
        hashbrown::HashMap<String, u64>,
        hashbrown::HashMap<String, u64>,
    )> = None;

    while let Some(result) = join_set.join_next().await {
        match result {
            Ok(Ok(output)) => match output {
                ExecutorOutput::PublicValues {
                    shard_plans: plans,
                    check: parts,
                    public_values: pv,
                    public_value_digest: pvd,
                    deferred_proofs_digest: dpd,
                    provability: p,
                    final_state: fs,
                    #[cfg(feature = "profiling")]
                    cycle_tracker,
                    #[cfg(feature = "profiling")]
                    invocation_tracker,
                } => {
                    public_values = pv;
                    minimal_executor_digest = Some(pvd);
                    deferred_digest = dpd;
                    provability = p;
                    shard_plans = plans;
                    check_parts = parts;
                    executor_final_state = fs;
                    #[cfg(feature = "profiling")]
                    {
                        cycle_tracker_data = Some((cycle_tracker, invocation_tracker));
                    }
                }
                ExecutorOutput::Report(report) => final_report = report,
                ExecutorOutput::VerifyDone => {}
            },
            Ok(Err(e)) => {
                // Task returned an error.
                return Err(e);
            }
            Err(join_error) => {
                // Task panicked or was cancelled.
                return Err(join_error.into());
            }
        }
    }

    // Merge cycle tracker data from MinimalExecutorRunner into the final report
    // This must happen after all tasks complete to avoid race conditions
    #[cfg(feature = "profiling")]
    if let Some((cycle_tracker, invocation_tracker)) = cycle_tracker_data {
        final_report.cycle_tracker = cycle_tracker;
        final_report.invocation_tracker = invocation_tracker;
    }

    final_report.deferred_proofs_digest = deferred_digest;
    // zk-miner: the completeness predicates (the compress root's `assert_complete` and the
    // execution/memory junction) on the final state, checked before proving.
    let executor_note = provability.unprovable_reason().map(str::to_string);
    let notes_ran = provability != Provability::NotTracked;
    let completeness = executor_final_state.map(|state| {
        let gas_state = final_vm_state.get();
        let input = crate::complete::CompletenessInput {
            state,
            registers_touched: gas_state.map(|s| {
                s.registers
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| r.timestamp != 0)
                    .fold(0u32, |acc, (i, _)| acc | 1 << i)
            }),
            final_timestamp: gas_state.map(|s| s.timestamp),
            num_deferred_proofs,
        };
        crate::complete::completeness_check(&input)
            .map_err(|f| f.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "))
    });
    if provability == Provability::Provable {
        if let Some(Err(failures)) = &completeness {
            provability = Provability::Unprovable(format!("completeness: {failures}"));
        }
    }
    final_report.provability = provability;

    // zk-miner: the integrated check's final-state layers, then its report.
    if let (Some(check), Some(parts)) = (check, check_parts) {
        let execute_secs = started.elapsed().as_secs_f64();
        let CheckParts { executor, touched, plan_secs, precompiles } = *parts;
        let note = executor_note;
        let gas_state = final_vm_state.get();
        let (precompiles, precompile_words) = match precompiles {
            Some((r, capped, secs, words)) => (Some((r, capped, secs)), Some(words)),
            None => (None, None),
        };
        // The memory split is the smallest at the smallest tier: check there, among the tiers the
        // prover can start at all (a tier without `SplitOpts` is the shape pass's refusal already).
        let memory_tier = shard_plans
            .iter()
            .filter(|p| {
                !matches!(
                    p.error,
                    Some(sp1_core_executor::plan::PlanError::Split(
                        sp1_core_executor::SplitError::ThresholdTooLow { .. }
                    ))
                )
            })
            .map(|p| p.element_threshold)
            .min();
        // With deferred proofs the memory shards carry their reconstructed digest, which this
        // check does not compute: it runs only without them.
        let memory = match (check.final_state_balance, touched.as_ref(), gas_state) {
            (true, Some(touched), Some(fs))
                if num_deferred_proofs == 0
                    && (check.tiers.is_empty() || memory_tier.is_some()) =>
            {
                let t = std::time::Instant::now();
                let mut tier_opts = selpre_opts.clone();
                if let Some(min) = memory_tier {
                    tier_opts.sharding_threshold.element_threshold = min;
                }
                let input = crate::provability::GlobalMemoryInput {
                    program: &program,
                    opts: &tier_opts,
                    touched,
                    executor: &executor,
                    final_state: fs,
                    deferred_digest: [0; 8],
                    precompile_words: precompile_words.as_ref(),
                    full_shards: check.final_state_full_shards,
                };
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::provability::final_state_memory_check(&input)
                }))
                .unwrap_or_else(|_| Err("the global memory emission panicked".into()));
                Some((r, t.elapsed().as_secs_f64()))
            }
            _ => None,
        };
        // The memory check holds the halted executor; the full check runs an execution of its own.
        drop(executor);
        // The full check, once every cheaper layer passed.
        // (The commit-to-halt note gives way to the shape pass where it ran, as in the report.)
        let note_refuses = note.as_deref().is_some_and(|n| {
            check.notes
                && (shard_plans.is_empty()
                    || n != sp1_core_executor::unprovable::COMMIT_LONG_BEFORE_HALT)
        });
        let cheaper_refused = note_refuses
            || completeness.as_ref().is_some_and(Result::is_err)
            || shard_plans.iter().any(|p| p.error.is_some())
            || memory.as_ref().is_some_and(|(r, _)| r.is_err())
            || precompiles.as_ref().is_some_and(|(r, capped, _)| *capped || r.is_err());
        let full_check = match &full_check_stdin {
            Some(_) if cheaper_refused => Err("an earlier layer refused".to_string()),
            Some(stdin) => {
                crate::provability::full_check_layer(crate::provability::FullCheckInput {
                    program: &program,
                    stdin,
                    opts: &check,
                    plans: &shard_plans,
                    nonce,
                    max_cycles,
                })
                .await
            }
            None => Err(String::new()),
        };
        let report = crate::provability::assemble_report(crate::provability::LayerOutcomes {
            opts: check,
            notes_ran,
            note,
            completeness,
            plans: Some((shard_plans.clone(), plan_secs)),
            memory,
            precompiles,
            full_check,
            execute_secs,
            started,
        });
        final_report.provability = crate::provability::provability_of(&report);
        final_report.provability_report = Some(report);
    }
    final_report.shard_plans = shard_plans;

    // Extract the public value digest. Prefer the value tracked by the gas-estimating VM (set when
    // `calculate_gas` is enabled), and fall back to the digest captured by the minimal executor
    // when gas estimation is disabled and `final_vm_state` is therefore never populated.
    let digest_words: [u32; PV_DIGEST_NUM_WORDS] = final_vm_state
        .get()
        .map(|state| state.public_value_digest)
        .or(minimal_executor_digest)
        .ok_or(anyhow::anyhow!("Failed to extract public value digest"))?;
    let mut public_value_digest = [0u8; 32];
    digest_words.iter().enumerate().for_each(|(i, word)| {
        let bytes = word.to_le_bytes();
        public_value_digest[i * 4..(i + 1) * 4].copy_from_slice(&bytes);
    });

    Ok((public_values, public_value_digest, final_report))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use sp1_core_executor::{Program, SP1ContextBuilder, SP1CoreOpts};
    use sp1_core_machine::io::SP1Stdin;
    use sp1_primitives::{io::SP1PublicValues, Elf};

    use super::{execute_with_options, SP1ExecutorConfig};

    async fn run(elf: &Elf, calculate_gas: bool) -> (SP1PublicValues, [u8; 32]) {
        let program = Arc::new(Program::from(elf).unwrap());
        let mut stdin = SP1Stdin::new();
        stdin.write(&10usize);
        let opts = SP1CoreOpts::default();
        let executor_config = SP1ExecutorConfig::default();

        let mut context_builder = SP1ContextBuilder::new();
        context_builder.calculate_gas(calculate_gas);
        let context = context_builder.build();

        let (pv, digest, report) =
            execute_with_options(program, stdin, context, opts, executor_config).await.unwrap();
        assert_eq!(report.exit_code, 0);
        (pv, digest)
    }

    #[tokio::test]
    async fn test_execute_with_optional_gas() {
        // SHA-256 guest, gas estimation enabled (final_vm_state path).
        let (pv, digest) = run(&test_artifacts::FIBONACCI_ELF, true).await;
        assert_eq!(pv.hash(), digest.to_vec(), "sha guest digest must match pv.hash() (gas=on)");

        // SHA-256 guest, gas estimation disabled — regression for "Failed to extract public value
        // digest". The digest must come from the minimal executor's COMMIT tracking, since
        // `final_vm_state` is never populated when `calculate_gas` is false.
        let (pv, digest) = run(&test_artifacts::FIBONACCI_ELF, false).await;
        assert_eq!(pv.hash(), digest.to_vec(), "sha guest digest must match pv.hash() (gas=off)");

        // BLAKE3 guest, gas estimation disabled — guards against the tempting-but-wrong
        // "always fall back to SP1PublicValues::hash()" shortcut, which would silently use sha256
        // for a blake3-built guest.
        let (pv, digest) = run(&test_artifacts::FIBONACCI_BLAKE3_ELF, false).await;
        assert_eq!(
            pv.blake3_hash(),
            digest.to_vec(),
            "blake3 guest digest must match pv.blake3_hash() (gas=off)",
        );
        assert_ne!(
            pv.hash(),
            digest.to_vec(),
            "blake3 guest digest must NOT match pv.hash() (sha256)",
        );

        // BLAKE3 guest, gas estimation enabled — both paths must agree on the same digest.
        let (pv, digest) = run(&test_artifacts::FIBONACCI_BLAKE3_ELF, true).await;
        assert_eq!(
            pv.blake3_hash(),
            digest.to_vec(),
            "blake3 guest digest must match pv.blake3_hash() (gas=on)",
        );
    }

    /// The metered gas must not depend on `minimal_trace_chunk_threshold`, which is a memory-only
    /// knob (#2793 shrank it 8x). Gas chunks at the dedicated `gas_trace_chunk_threshold` cadence,
    /// so changing the memory threshold must leave the gas estimate unchanged.
    #[tokio::test]
    async fn test_gas_independent_of_memory_chunk_threshold() {
        async fn gas_with(min_chunk_threshold: u64) -> u64 {
            let program = Arc::new(Program::from(&test_artifacts::FIBONACCI_ELF).unwrap());
            let mut stdin = SP1Stdin::new();
            stdin.write(&100_000usize);

            let opts = SP1CoreOpts {
                minimal_trace_chunk_threshold: min_chunk_threshold,
                ..SP1CoreOpts::default()
            };
            let executor_config = SP1ExecutorConfig::default();

            let mut context_builder = SP1ContextBuilder::new();
            context_builder.calculate_gas(true);
            let context = context_builder.build();

            let (_pv, _digest, report) =
                execute_with_options(program, stdin, context, opts, executor_config).await.unwrap();
            report.gas().expect("gas should be present when calculate_gas is true")
        }

        // A tiny memory threshold forces many memory chunks but must not change gas, because the
        // gas path ignores it in favor of `gas_trace_chunk_threshold`.
        let tiny = gas_with(1000).await;
        let default = gas_with(SP1CoreOpts::default().minimal_trace_chunk_threshold).await;
        assert_eq!(
            tiny, default,
            "gas changed with minimal_trace_chunk_threshold ({tiny} vs {default}); \
             the memory knob is leaking into metered gas",
        );
    }
}
