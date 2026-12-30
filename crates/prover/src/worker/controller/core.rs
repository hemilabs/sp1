use std::{
    marker::PhantomData,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
};

use futures::{prelude::*, stream::FuturesUnordered};
use serde::{Deserialize, Serialize};
use slop_futures::pipeline::Pipeline;
use sp1_core_executor::{
    events::{MemoryInitializeFinalizeEvent, MemoryRecord, PageProtInitializeFinalizeEvent},
    CoreVM, ExecutionError, ExecutionRecord, Program, SP1CoreOpts, SyscallCode, UnsafeMemory,
};
use sp1_core_executor_runner::MinimalExecutorRunner;
use sp1_core_machine::{executor::ExecutionOutput, io::SP1Stdin, riscv::RiscvAir};
use sp1_hypercube::{
    air::{ShardRange, PROOF_NONCE_NUM_WORDS, PV_DIGEST_NUM_WORDS},
    Machine, SP1VerifyingKey, DIGEST_SIZE,
};
use sp1_jit::MinimalTrace;
use sp1_primitives::SP1Field;
use sp1_prover_types::{
    network_base_types::ProofMode, Artifact, ArtifactClient, ArtifactType,
    SerializableRiscvMachine, TaskType,
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};
use tracing::Instrument;

use crate::worker::{
    global_memory, precompile_channel, shared_program, DeferredMessage, MinimalExecutorCache,
    OpenShard, PrecompileArtifactSlice, ProofId, ProveShardTaskRequest, RawTaskRequest,
    SplicingEngine, SplicingTask, TaskContext, TaskError, TaskId, WorkerClient,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofData {
    pub task_id: TaskId,
    pub range: ShardRange,
    pub proof: Artifact,
}

#[derive(Debug, Clone)]
pub struct MessageSender<W: WorkerClient, T: Serialize> {
    worker_client: W,
    task_id: TaskId,
    _marker: PhantomData<T>,
}

impl<W: WorkerClient, T: Serialize> MessageSender<W, T> {
    pub fn new(worker_client: W, task_id: TaskId) -> Self {
        Self { worker_client, task_id, _marker: PhantomData }
    }

    pub async fn send(&self, message: T) -> anyhow::Result<()> {
        let payload = bincode::serialize(&message)?;
        self.worker_client.send_task_message(&self.task_id, payload).await
    }
}

#[derive(Serialize, Deserialize)]
struct CoreExecuteMetadata {
    num_deferred_proofs: usize,
    cycle_limit: Option<u64>,
    machine: SerializableRiscvMachine,
    #[serde(default)]
    stdin_private: bool,
}

pub struct CoreExecuteTaskRequest {
    pub elf: Artifact,
    pub stdin: Artifact,
    pub common_input: Artifact,
    pub execution_output: Artifact,
    pub num_deferred_proofs: usize,
    pub cycle_limit: Option<u64>,
    pub context: TaskContext,
    pub machine: Machine<SP1Field, RiscvAir<SP1Field>>,
    pub stdin_private: bool,
}

impl CoreExecuteTaskRequest {
    pub fn from_raw(request: RawTaskRequest) -> Result<Self, TaskError> {
        let RawTaskRequest { inputs, outputs, context } = request;
        let [elf, stdin, common_input, metadata] = inputs
            .try_into()
            .map_err(|e| TaskError::Fatal(anyhow::anyhow!("invalid task inputs: {e:?}")))?;
        let [execution_output] = outputs
            .try_into()
            .map_err(|e| TaskError::Fatal(anyhow::anyhow!("invalid task outputs: {e:?}")))?;
        let CoreExecuteMetadata { num_deferred_proofs, cycle_limit, machine, stdin_private } =
            serde_json::from_str(&metadata.to_id()).map_err(|e| {
                TaskError::Fatal(anyhow::anyhow!("failed to deserialize CoreExecuteMetadata: {e}"))
            })?;
        Ok(CoreExecuteTaskRequest {
            elf,
            stdin,
            common_input,
            execution_output,
            num_deferred_proofs,
            cycle_limit,
            context,
            machine: machine.into(),
            stdin_private,
        })
    }

    pub fn into_raw(self) -> Result<RawTaskRequest, TaskError> {
        let metadata = CoreExecuteMetadata {
            num_deferred_proofs: self.num_deferred_proofs,
            cycle_limit: self.cycle_limit,
            machine: self.machine.into(),
            stdin_private: self.stdin_private,
        };
        let metadata_str = serde_json::to_string(&metadata).map_err(|e| {
            TaskError::Fatal(anyhow::anyhow!("failed to serialize CoreExecuteMetadata: {e}"))
        })?;
        let metadata_artifact = Artifact::from(metadata_str);

        let inputs = vec![self.elf, self.stdin, self.common_input, metadata_artifact];
        let outputs = vec![self.execution_output];
        Ok(RawTaskRequest { inputs, outputs, context: self.context })
    }
}

#[derive(Serialize, Deserialize)]
pub enum TraceData {
    /// A core record to be proven: a bincode-encoded `TraceChunk`, sent as one byte buffer.
    Core(#[serde(with = "sp1_primitives::serde_bytes::vec")] Vec<u8>),
    // Precompile data. Several `PrecompileArtifactSlice`s, and the type of precompile.
    Precompile(Vec<PrecompileArtifactSlice>, SyscallCode),
    /// Memory data.
    Memory(Box<GlobalMemoryShard>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalMemoryShard {
    pub final_state: FinalVmState,
    pub initialize_events: Vec<MemoryInitializeFinalizeEvent>,
    pub finalize_events: Vec<MemoryInitializeFinalizeEvent>,
    pub page_prot_initialize_events: Vec<PageProtInitializeFinalizeEvent>,
    pub page_prot_finalize_events: Vec<PageProtInitializeFinalizeEvent>,
    pub previous_init_addr: u64,
    pub previous_finalize_addr: u64,
    pub previous_init_page_idx: u64,
    pub previous_finalize_page_idx: u64,
    pub last_init_addr: u64,
    pub last_finalize_addr: u64,
    pub last_init_page_idx: u64,
    pub last_finalize_page_idx: u64,
}

impl GlobalMemoryShard {
    /// zk-miner: the shard's execution record, with the public values the core worker proves it
    /// with: the run's final state, `deferred_digest` (the digest reconstructed from the deferred
    /// proofs given), and the shard's address and page bounds. The full check builds the same
    /// record from the same shard.
    pub fn into_record(
        self,
        program: Arc<Program>,
        nonce: [u32; PROOF_NONCE_NUM_WORDS],
        global_dependencies_opt: bool,
        deferred_digest: [u32; DIGEST_SIZE],
    ) -> ExecutionRecord {
        let GlobalMemoryShard {
            final_state,
            initialize_events,
            finalize_events,
            page_prot_initialize_events,
            page_prot_finalize_events,
            previous_init_addr,
            previous_finalize_addr,
            previous_init_page_idx,
            previous_finalize_page_idx,
            last_init_addr,
            last_finalize_addr,
            last_init_page_idx,
            last_finalize_page_idx,
        } = self;
        let enable_untrusted_programs = program.enable_untrusted_programs;
        let enable_trap_handler = program.trap_context.is_some() as u32;
        let trap_context =
            program.trap_context.map_or([0, 0, 0], |addr| [addr, addr + 8, addr + 16]);
        let untrusted_memory = program.untrusted_memory.map_or([0, 0], |(start, end)| [start, end]);
        let mut record = ExecutionRecord::new(program, nonce, global_dependencies_opt);
        record.global_memory_initialize_events = initialize_events;
        record.global_memory_finalize_events = finalize_events;
        record.global_page_prot_initialize_events = page_prot_initialize_events;
        record.global_page_prot_finalize_events = page_prot_finalize_events;

        // Update the public values
        record.public_values.update_finalized_state(
            final_state.timestamp,
            final_state.pc,
            final_state.exit_code,
            enable_untrusted_programs as u32,
            enable_trap_handler,
            trap_context,
            untrusted_memory,
            final_state.public_value_digest,
            deferred_digest,
            final_state.proof_nonce,
        );
        // Update previous init and finalize addresses and page indices from the oracle values
        // received from the controller.
        record.public_values.previous_init_addr = previous_init_addr;
        record.public_values.previous_finalize_addr = previous_finalize_addr;
        record.public_values.previous_init_page_idx = previous_init_page_idx;
        record.public_values.previous_finalize_page_idx = previous_finalize_page_idx;

        // Update last init and finalize addresses and page indices from the events of the shard.
        record.public_values.last_init_addr = last_init_addr;
        record.public_values.last_finalize_addr = last_finalize_addr;
        record.public_values.last_init_page_idx = last_init_page_idx;
        record.public_values.last_finalize_page_idx = last_finalize_page_idx;

        record.finalize_public_values::<SP1Field>(false);
        record
    }
}

pub struct ProveShardInput {
    pub elf: Vec<u8>,
    pub common_input: CommonProverInput,
    pub record: TraceData,
    pub opts: SP1CoreOpts,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct CommonProverInput {
    pub vk: SP1VerifyingKey,
    pub mode: ProofMode,
    pub deferred_digest: [u32; DIGEST_SIZE],
    pub num_deferred_proofs: usize,
    pub nonce: [u32; PROOF_NONCE_NUM_WORDS],
}

pub struct SP1CoreExecutor<A: ArtifactClient, W: WorkerClient> {
    splicing_engine: Arc<SplicingEngine<A, W>>,
    global_memory_buffer_size: usize,
    elf: Artifact,
    stdin: Arc<SP1Stdin>,
    common_input: Artifact,
    opts: SP1CoreOpts,
    num_deferred_proofs: usize,
    context: TaskContext,
    sender: MessageSender<W, ProofData>,
    artifact_client: A,
    worker_client: W,
    gate: super::ProveShardGate<A, W>,
    minimal_executor_cache: Option<MinimalExecutorCache>,
    cycle_limit: Option<u64>,
    _machine: Machine<SP1Field, RiscvAir<SP1Field>>,
}

impl<A: ArtifactClient, W: WorkerClient> SP1CoreExecutor<A, W> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        splicing_engine: Arc<SplicingEngine<A, W>>,
        global_memory_buffer_size: usize,
        elf: Artifact,
        stdin: Arc<SP1Stdin>,
        common_input: Artifact,
        opts: SP1CoreOpts,
        num_deferred_proofs: usize,
        context: TaskContext,
        sender: MessageSender<W, ProofData>,
        artifact_client: A,
        worker_client: W,
        gate: super::ProveShardGate<A, W>,
        minimal_executor_cache: Option<MinimalExecutorCache>,
        cycle_limit: Option<u64>,
        _machine: Machine<SP1Field, RiscvAir<SP1Field>>,
    ) -> Self {
        Self {
            splicing_engine,
            global_memory_buffer_size,
            elf,
            stdin,
            common_input,
            opts,
            num_deferred_proofs,
            context,
            sender,
            artifact_client,
            worker_client,
            gate,
            minimal_executor_cache,
            cycle_limit,
            _machine,
        }
    }
}

impl<A, W> SP1CoreExecutor<A, W>
where
    A: ArtifactClient,
    W: WorkerClient,
{
    pub async fn execute(self) -> Result<ExecutionOutput, TaskError> {
        let elf_bytes = self.artifact_client.download_program(&self.elf).await?;
        let stdin = self.stdin.clone();
        let opts = self.opts.clone();

        // Get the program from the elf; the core workers of this process reuse it.
        let program = shared_program(&self.elf, &elf_bytes).await.map_err(|e| {
            TaskError::Execution(ExecutionError::Other(format!(
                "failed to dissassemble program: {}",
                e
            )))
        })?;

        // Initialize the touched addresses map.
        let (all_touched_addresses, all_touched_pages, global_memory_handler) =
            global_memory(self.global_memory_buffer_size);
        let (deferred_marker_tx, precompile_handler) = precompile_channel(&program, &opts)
            .map_err(|e| TaskError::Execution(ExecutionError::Split(e)))?;
        // Initialize the final vm state.
        let final_vm_state = FinalVmStateLock::new();
        let (final_state_tx, final_state_rx) = oneshot::channel::<FinalVmState>();

        // Create a join set in order to be able to cancel all tasks
        let mut join_set = JoinSet::<Result<(), TaskError>>::new();
        // Set once the executor child was killed, before the executor stops: the tasks that wait
        // on the executor then fail too (no final vm state, say), maybe first.
        let child_killed = Arc::new(AtomicBool::new(false));

        // Start the minimal executor.
        let (memory_tx, memory_rx) = oneshot::channel::<UnsafeMemory>();
        let (minimal_executor_tx, minimal_executor_rx) =
            oneshot::channel::<MinimalExecutorRunner>();
        let (output_tx, output_rx) = oneshot::channel::<ExecutionOutput>();
        // Create a channel to send the splicing handles to be awaited and their task_ids being
        // sent after being submitted to the splicing pipeline.
        let (splicing_submit_tx, mut splicing_submit_rx) = mpsc::unbounded_channel();
        let span = tracing::debug_span!("minimal executor");

        let new_minimal_executor = || {
            let mut minimal_executor = MinimalExecutorRunner::new(
                program.clone(),
                false,
                Some(opts.minimal_trace_chunk_threshold),
                opts.memory_limit,
                opts.trace_chunk_slots,
            );
            // End chunks by cycles too, so splicing and the first shard start before the end of
            // a compute-bound execution.
            minimal_executor.set_max_chunk_cycles(Some(opts.minimal_trace_chunk_cycles));
            minimal_executor
        };
        // Making the minimal executor blocks the rest of execution anyway, so we initialize it before spawning the rest of the tokio tasks.
        let mut minimal_executor = if let Some(cache) = &self.minimal_executor_cache {
            let mut optional_minimal_executor = cache.lock().await;
            if let Some(minimal_executor) = optional_minimal_executor.take() {
                tracing::info!("minimal executor cache hit");
                minimal_executor
            } else {
                new_minimal_executor()
            }
        } else {
            new_minimal_executor()
        };
        join_set.spawn_blocking({
            let program = program.clone();
            let elf = self.elf.clone();
            let common_input_artifact = self.common_input.clone();
            let context = self.context.clone();
            let sender = self.sender.clone();
            let final_vm_state = final_vm_state.clone();
            let opts = opts.clone();
            let splicing_engine = self.splicing_engine.clone();
            let child_killed = child_killed.clone();

            move || {
                let _guard = span.enter();
                // Write input to the minimal executor.
                for buf in stdin.buffer.iter() {
                    minimal_executor.with_input(buf);
                }
                // Get the unsafe memory view of the minimal executor.
                let unsafe_memory = minimal_executor.unsafe_memory();
                // Send the unsafe memory view to the parent task.
                memory_tx
                    .send(unsafe_memory)
                    .map_err(|_| anyhow::anyhow!("failed to send unsafe memory"))?;
                tracing::debug!("Starting minimal executor");
                let now = std::time::Instant::now();
                let mut chunk_count = 0;
                // Hands the shard left open at the end of the previous chunk to the next splicer.
                let mut carry_rx: Option<oneshot::Receiver<Option<OpenShard>>> = None;
                while let Some(chunk) = minimal_executor.try_execute_chunk().map_err(|e| {
                    let e = classify_chunk_error(e);
                    if matches!(e, TaskError::Retryable(_)) {
                        child_killed.store(true, Ordering::SeqCst);
                    }
                    e
                })? {
                    tracing::debug!(
                        trace_chunk = chunk_count,
                        "mem reads chunk size bytes {}, program is done?: {}",
                        chunk.num_mem_reads() * std::mem::size_of::<sp1_jit::MemValue>() as u64,
                        minimal_executor.is_done()
                    );

                    // Check the `end_clk` for cycle limit
                    if let Some(cycle_limit) = self.cycle_limit {
                        let last_clk = chunk.global_clk_end();
                        if last_clk > cycle_limit {
                            tracing::error!("Cycle limit exceeded: last_clk = {last_clk}, cycle_limit = {cycle_limit}");
                            return Err(TaskError::Execution(ExecutionError::ExceededCycleLimit(
                                cycle_limit,
                            )));
                        }
                    }

                    // The next chunk resumes the previous chunk's open shard, so wait for it.
                    let carry = match carry_rx.take() {
                        Some(rx) => rx.blocking_recv().map_err(|_| {
                            anyhow::anyhow!("the previous chunk's splicer stopped before its end")
                        })?,
                        None => None,
                    };
                    let (carry_tx, next_carry_rx) = oneshot::channel();
                    carry_rx = Some(next_carry_rx);

                    // Create a splicing task
                    let task = SplicingTask {
                        program: program.clone(),
                        chunk,
                        elf_artifact: elf.clone(),
                        common_input_artifact: common_input_artifact.clone(),
                        num_deferred_proofs: self.num_deferred_proofs,
                        all_touched_addresses: all_touched_addresses.clone(),
                        all_touched_pages: all_touched_pages.clone(),
                        final_vm_state: final_vm_state.clone(),
                        prove_shard_tx: sender.clone(),
                        context: context.clone(),
                        opts: opts.clone(),
                        deferred_marker_tx: deferred_marker_tx.clone(),
                        carry,
                        carry_tx,
                    };

                    let splicing_handle = tracing::debug_span!("splicing", idx = chunk_count)
                        .in_scope(|| {
                            splicing_engine.blocking_submit(task).map_err(|e| {
                                anyhow::anyhow!("failed to submit splicing task: {}", e)
                            })
                        })?;
                    splicing_submit_tx
                        .send((chunk_count, splicing_handle))
                        .map_err(|e| anyhow::anyhow!("failed to send splicing handle: {}", e))?;

                    chunk_count += 1;
                }
                let elapsed = now.elapsed().as_secs_f64();
                tracing::debug!(
                    "minimal Executor finished. elapsed: {}s, mhz: {}",
                    elapsed,
                    minimal_executor.global_clk() as f64 / (elapsed * 1e6)
                );

                if chunk_count == 0 {
                    return Err(TaskError::Fatal(anyhow::anyhow!(
                        "executor produced zero trace chunks in {elapsed:.3}s \
                         (global_clk={}, is_done={})",
                        minimal_executor.global_clk(),
                        minimal_executor.is_done(),
                    )));
                }
                // The last chunk ends the program, so it leaves no shard open.
                if let Some(Ok(Some(_))) = carry_rx.map(|rx| rx.blocking_recv()) {
                    return Err(TaskError::Fatal(anyhow::anyhow!(
                        "the last trace chunk ended inside a shard"
                    )));
                }
                // Get the output and send it to the output channel.
                let cycles = minimal_executor.global_clk();
                let public_value_stream = minimal_executor.public_values_stream().clone();

                let output = ExecutionOutput { cycles, public_value_stream };
                output_tx.send(output).map_err(|_| anyhow::anyhow!("failed to send output"))?;
                // Send the hints to the global memory handler.
                minimal_executor_tx
                    .send(minimal_executor)
                    .map_err(|_| anyhow::anyhow!("failed to send minimal executor"))?;
                Ok::<_, TaskError>(())
            }
        });

        let memory =
            memory_rx.await.map_err(|_| anyhow::anyhow!("failed to receive unsafe memory"))?;

        join_set.spawn({
            async move {
                let mut splicing_handles = FuturesUnordered::new();
                loop {
                    tokio::select! {
                        Some((chunk_count, splicing_handle)) = splicing_submit_rx.recv() => {
                            tracing::debug!(chunk_count = chunk_count, "Received splicing handle");
                            let handle = splicing_handle.map_ok(move |spliced| (chunk_count, spliced));
                            splicing_handles.push(handle);
                        }
                        Some(result) = splicing_handles.next() => {
                            let (chunk_count, spliced) = result.map_err(|e| anyhow::anyhow!("splicing task panicked: {}", e))?;
                            // A splicer can fail after handing its carry to the next chunk (sending
                            // a shard to be proven, say): that chunk's shards are then missing.
                            spliced?;
                            tracing::debug!(chunk_count = chunk_count, "Splicing task finished");
                        }
                        else => {
                            tracing::debug!("No more splicing handles to receive");
                            break;
                        }
                    }
                }
                // Now that all the splicing tasks are finished, send the final vm state to the global memory handler.
                let final_state = *final_vm_state.get().ok_or(TaskError::Fatal(anyhow::anyhow!("final vm state not set")))?;
                final_state_tx.send(final_state).map_err(|_| anyhow::anyhow!("failed to send final vm state"))?;
                Ok::<_, TaskError>(())
            }
            .instrument(tracing::debug_span!("wait for splicers"))
        });

        // Emit the global memory shards.
        join_set.spawn(
            {
                let artifact_client = self.artifact_client.clone();
                let worker_client = self.worker_client.clone();
                let gate = self.gate.clone();
                let num_deferred_proofs = self.num_deferred_proofs;
                let sender = self.sender.clone();
                let elf = self.elf.clone();
                let common_input = self.common_input.clone();
                let context = self.context.clone();
                let minimal_executor_cache = self.minimal_executor_cache.clone();

                async move {
                    global_memory_handler
                        .emit_global_memory_shards(
                            program,
                            final_state_rx,
                            minimal_executor_rx,
                            sender,
                            elf,
                            common_input,
                            context,
                            memory,
                            opts,
                            num_deferred_proofs,
                            artifact_client,
                            worker_client,
                            gate,
                            minimal_executor_cache,
                        )
                        .await?;
                    Ok::<_, TaskError>(())
                }
            }
            .instrument(tracing::debug_span!("emit global memory shards")),
        );

        // Emit the precompile shards.
        join_set.spawn({
            let artifact_client = self.artifact_client.clone();
            let worker_client = self.worker_client.clone();
            let gate = self.gate.clone();
            let sender = self.sender.clone();
            let elf = self.elf.clone();
            let common_input = self.common_input.clone();
            let context = self.context.clone();
            async move {
                precompile_handler
                    .emit_precompile_shards(
                        elf,
                        common_input,
                        sender,
                        artifact_client,
                        worker_client,
                        gate,
                        context,
                    )
                    .await?;
                Ok::<_, TaskError>(())
            }
            .instrument(tracing::debug_span!("emit precompile shards"))
        });

        // Wait for tasks to finish
        while let Some(result) = join_set.join_next().await {
            match result.map_err(|e| TaskError::Fatal(e.into())).and_then(|result| result) {
                Ok(()) => {}
                // The kill is the cause, and retryable, whichever task failed first.
                Err(e) if child_killed.load(Ordering::SeqCst) => {
                    return Err(TaskError::Retryable(anyhow::anyhow!(
                        "the executor child was killed (first failure: {e})"
                    )))
                }
                Err(e) => return Err(e),
            }
        }

        let output = output_rx.await.map_err(|_| anyhow::anyhow!("failed to receive output"))?;

        Ok(output)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct FinalVmState {
    pub registers: [MemoryRecord; 32],
    pub timestamp: u64,
    pub pc: u64,
    pub exit_code: u32,
    pub public_value_digest: [u32; PV_DIGEST_NUM_WORDS],
    pub proof_nonce: [u32; PROOF_NONCE_NUM_WORDS],
}

impl FinalVmState {
    pub fn new<'a, 'b, M: sp1_core_executor::ExecutionMode>(vm: &'a CoreVM<'b, M>) -> Self {
        let registers = *vm.registers();
        let timestamp = vm.clk();
        let pc = vm.pc();
        let exit_code = vm.exit_code();
        let public_value_digest = vm.public_value_digest;
        let proof_nonce = vm.proof_nonce;

        Self { registers, timestamp, pc, exit_code, public_value_digest, proof_nonce }
    }

    /// Create from a `GasEstimatingVMEnum`.
    pub fn from_gas_estimating_vm_enum(vm: &sp1_core_executor::GasEstimatingVMEnum<'_>) -> Self {
        Self {
            registers: vm.registers(),
            timestamp: vm.clk(),
            pc: vm.pc(),
            exit_code: vm.exit_code(),
            public_value_digest: vm.public_value_digest(),
            proof_nonce: vm.proof_nonce(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FinalVmStateLock {
    inner: Arc<OnceLock<FinalVmState>>,
}

impl Default for FinalVmStateLock {
    fn default() -> Self {
        Self::new()
    }
}

impl FinalVmStateLock {
    pub fn new() -> Self {
        Self { inner: Arc::new(OnceLock::new()) }
    }

    pub fn set(&self, state: FinalVmState) -> Result<(), TaskError> {
        self.inner
            .set(state)
            .map_err(|_| TaskError::Fatal(anyhow::anyhow!("final vm state already set")))
    }

    pub fn get(&self) -> Option<&FinalVmState> {
        self.inner.get()
    }
}

pub struct SpawnProveOutput {
    pub deferred_message: Option<DeferredMessage>,
    pub proof_data: ProofData,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn create_core_proving_task<A: ArtifactClient, W: WorkerClient>(
    elf_artifact: Artifact,
    common_input_artifact: Artifact,
    context: TaskContext,
    range: ShardRange,
    trace_data: TraceData,
    worker_client: W,
    artifact_client: A,
    gate: &super::ProveShardGate<A, W>,
) -> Result<SpawnProveOutput, ExecutionError> {
    let record_artifact =
        artifact_client.create_artifact().map_err(|e| ExecutionError::Other(e.to_string()))?;

    // Reserve before upload; held across upload + submit + task completion.
    let shard_permit = gate.acquire(&record_artifact).await;

    // Make a deferred marker task. This is used for the worker to send
    // its deferred record back to the controller.
    let deferred_message = match &trace_data {
        TraceData::Core(_) => {
            let marker_task_id = worker_client
                .submit_task(
                    TaskType::MarkerDeferredRecord,
                    RawTaskRequest {
                        inputs: vec![],
                        outputs: vec![],
                        context: TaskContext {
                            proof_id: context.proof_id.clone(),
                            parent_id: None,
                            parent_context: None,
                            requester_id: context.requester_id.clone(),
                        },
                    },
                )
                .await
                .map_err(|e| ExecutionError::Other(e.to_string()))?;
            let deferred_output_artifact = artifact_client
                .create_artifact()
                .map_err(|e| ExecutionError::Other(e.to_string()))?;
            Some(DeferredMessage { task_id: marker_task_id, record: deferred_output_artifact })
        }
        TraceData::Memory(_) | TraceData::Precompile(_, _) => None,
    };

    // Not for a proof that has ended, which refuses the task: the record, tracked under its proof
    // only by the task, would stay stored for good.
    if worker_client.proof_ended(&context.proof_id) {
        return Err(ExecutionError::Other(format!("proof {} has ended", context.proof_id)));
    }
    artifact_client
        .upload(&record_artifact, trace_data)
        .await
        .map_err(|e| ExecutionError::Other(e.to_string()))?;

    // Allocate an artifact for the proof
    let proof_artifact = artifact_client
        .create_artifact()
        .map_err(|_| ExecutionError::Other("failed to create shard proof artifact".to_string()))?;

    let request = ProveShardTaskRequest {
        elf: elf_artifact,
        common_input: common_input_artifact,
        record: record_artifact.clone(),
        output: proof_artifact.clone(),
        deferred_marker_task: deferred_message
            .as_ref()
            .map(|m| Artifact::from(m.task_id.to_string()))
            .unwrap_or(Artifact::from("dummy marker task".to_string())),
        deferred_output: deferred_message.as_ref().map(|m| m.record.clone()),
        context,
    };

    let task = request.into_raw().map_err(|e| ExecutionError::Other(e.to_string()))?;

    // Send the task to the worker. A refused one (its proof ended meanwhile) leaves its record to
    // be deleted here.
    let task_id = match worker_client.submit_task(TaskType::ProveShard, task).await {
        Ok(task_id) => task_id,
        Err(e) => {
            let _ = artifact_client
                .try_delete(&record_artifact, ArtifactType::UnspecifiedArtifactType)
                .await;
            return Err(ExecutionError::Other(e.to_string()));
        }
    };

    gate.schedule_release(task_id.clone(), shard_permit);

    let proof_data = ProofData { task_id, range, proof: proof_artifact };
    Ok(SpawnProveOutput { deferred_message, proof_data })
}

/// How long the executor waits for the controller to upload the proof's common input.
const COMMON_INPUT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

/// Waits until the controller has uploaded the proof's common input.
///
/// The controller can start the executor while the proof's setup task is still running (the
/// common input holds the vk), so whatever reads the common input or hands it to a task waits
/// for it here first. Once it is there this is a single lookup.
pub(crate) async fn wait_for_common_input<A: ArtifactClient, W: WorkerClient>(
    artifact_client: &A,
    worker_client: &W,
    proof_id: &ProofId,
    common_input: &Artifact,
) -> anyhow::Result<()> {
    let start = std::time::Instant::now();
    while !artifact_client.exists(common_input, ArtifactType::UnspecifiedArtifactType).await? {
        if start.elapsed() > COMMON_INPUT_TIMEOUT {
            anyhow::bail!("timed out waiting for the common prover input {}", common_input.0);
        }
        // A failed proof's end deletes its common input while its executor still runs.
        if worker_client.proof_ended(proof_id) {
            anyhow::bail!("proof {proof_id} ended before its common prover input appeared");
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    Ok(())
}

/// Classifies a chunk-execution failure for the task retry policy.
///
/// A monitor kill acts on one host-dependent RSS sample and an external SIGKILL on host
/// memory pressure — neither proves the program is over budget, so both are retryable
/// (the scheduler bounds attempts). Everything else, including the in-process
/// [`ExecutionError::TooMuchMemory`] budget check, is deterministic for the program and
/// fails the proof immediately.
fn classify_chunk_error(e: ExecutionError) -> TaskError {
    let err = anyhow::anyhow!("failed to execute chunk: {e}");
    match e {
        ExecutionError::KilledByMemoryMonitor(_) | ExecutionError::ChildKilled() => {
            TaskError::Retryable(err)
        }
        _ => TaskError::Fatal(err),
    }
}

#[cfg(test)]
mod common_input_tests {
    use sp1_prover_types::{InMemoryArtifactClient, ProofRequestStatus};

    use super::*;
    use crate::worker::LocalWorkerClient;

    /// A failed proof's end deletes its common input while its executor may still run: the
    /// executor's wait for it stops at once instead of running out its 600 s.
    #[tokio::test]
    async fn the_wait_for_the_common_input_stops_once_the_proof_has_ended() {
        let artifacts = InMemoryArtifactClient::new();
        let common_input = artifacts.create_artifact().unwrap();
        let (client, _channels) = LocalWorkerClient::init();
        let proof_id = ProofId::new("proof");
        let wait = || wait_for_common_input(&artifacts, &client, &proof_id, &common_input);
        // Still waiting while the proof runs.
        assert!(tokio::time::timeout(std::time::Duration::from_millis(50), wait()).await.is_err());
        client.complete_proof(proof_id.clone(), None, ProofRequestStatus::Failed, "").await.ok();
        let ended = tokio::time::timeout(std::time::Duration::from_secs(5), wait()).await;
        assert!(ended.expect("the wait stopped").is_err());
    }
}

#[cfg(test)]
mod classify_chunk_error_tests {
    use super::*;

    fn is_retryable(e: ExecutionError) -> bool {
        matches!(classify_chunk_error(e), TaskError::Retryable(_))
    }

    #[test]
    fn monitor_and_external_kills_are_retryable() {
        assert!(is_retryable(ExecutionError::KilledByMemoryMonitor(25600)));
        assert!(is_retryable(ExecutionError::ChildKilled()));
    }

    #[test]
    fn deterministic_errors_stay_fatal() {
        assert!(!is_retryable(ExecutionError::TooMuchMemory()));
        assert!(!is_retryable(ExecutionError::Other("boom".to_string())));
        assert!(!is_retryable(ExecutionError::Unimplemented()));
    }
}

#[cfg(test)]
mod trace_data_encoding_tests {
    use super::TraceData;

    /// `TraceData` as it was before `Core` was serialized as bytes.
    #[derive(serde::Serialize, serde::Deserialize)]
    enum PlainTraceData {
        Core(Vec<u8>),
    }

    /// `TraceData::Core` keeps its bincode encoding (variant 0, `u64` length, raw bytes), so
    /// records written before the change read back after it and the other way around.
    #[test]
    fn core_encoding_unchanged() {
        let chunk: Vec<u8> = (0..100_000u32).map(|i| (i * 7 + 3) as u8).collect();
        let new = bincode::serialize(&TraceData::Core(chunk.clone())).unwrap();
        let old = bincode::serialize(&PlainTraceData::Core(chunk.clone())).unwrap();
        assert_eq!(new, old);
        assert_eq!(&new[..4], &0u32.to_le_bytes());
        assert_eq!(&new[4..12], &(chunk.len() as u64).to_le_bytes());
        assert_eq!(&new[12..], &chunk[..]);
        match bincode::deserialize::<TraceData>(&old).unwrap() {
            TraceData::Core(bytes) => assert_eq!(bytes, chunk),
            _ => panic!("expected a core record"),
        }
        let PlainTraceData::Core(bytes) = bincode::deserialize(&new).unwrap();
        assert_eq!(bytes, chunk);
    }
}
