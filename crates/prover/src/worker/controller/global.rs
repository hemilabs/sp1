use std::sync::Arc;

use itertools::Itertools;
use sp1_core_executor::{
    chunked_memory_init_events,
    events::{MemoryInitializeFinalizeEvent, MemoryRecord, PageProtInitializeFinalizeEvent},
    CompressedMemory, CompressedPages, ExecutionError, Program, SP1CoreOpts, SplitOpts,
    UnsafeMemory,
};
use sp1_core_executor_runner::MinimalExecutorRunner;
use sp1_hypercube::air::ShardRange;
use sp1_primitives::consts::DEFAULT_PAGE_PROT;
use sp1_prover_types::{Artifact, ArtifactClient};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};
use tracing::Instrument;

use crate::worker::{
    controller::create_core_proving_task, FinalVmState, GlobalMemoryShard, MessageSender,
    MinimalExecutorCache, ProofData, SpawnProveOutput, TaskContext, TaskError, TraceData,
    WorkerClient,
};

#[derive(Clone)]
pub struct TouchedAddresses {
    inner: mpsc::Sender<CompressedMemory>,
}

impl std::fmt::Debug for TouchedAddresses {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TouchedAddresses")
    }
}

impl TouchedAddresses {
    pub fn blocking_extend(&self, addresses: CompressedMemory) -> anyhow::Result<()> {
        self.inner.blocking_send(addresses)?;
        Ok(())
    }

    pub async fn extend(&self, addresses: CompressedMemory) -> anyhow::Result<()> {
        self.inner.send(addresses).await?;
        Ok(())
    }
}

#[derive(Clone)]
pub struct TouchedPages {
    inner: mpsc::UnboundedSender<CompressedPages>,
}

impl std::fmt::Debug for TouchedPages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TouchedPages")
    }
}

impl TouchedPages {
    pub fn blocking_extend(&self, pages: CompressedPages) -> anyhow::Result<()> {
        self.inner.send(pages)?;
        Ok(())
    }

    pub async fn extend(&self, pages: CompressedPages) -> anyhow::Result<()> {
        self.inner.send(pages)?;
        Ok(())
    }
}

pub struct GlobalMemoryHandler {
    addresses_rx: mpsc::Receiver<CompressedMemory>,
    pages_rx: mpsc::UnboundedReceiver<CompressedPages>,
}

pub fn global_memory(capacity: usize) -> (TouchedAddresses, TouchedPages, GlobalMemoryHandler) {
    let (addr_tx, addr_rx) = mpsc::channel(capacity);
    let (pages_tx, pages_rx) = mpsc::unbounded_channel();
    (
        TouchedAddresses { inner: addr_tx },
        TouchedPages { inner: pages_tx },
        GlobalMemoryHandler { addresses_rx: addr_rx, pages_rx },
    )
}

impl GlobalMemoryHandler {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn emit_global_memory_shards<A: ArtifactClient, W: WorkerClient>(
        mut self,
        program: Arc<Program>,
        final_state_rx: oneshot::Receiver<FinalVmState>,
        executor_rx: oneshot::Receiver<MinimalExecutorRunner>,
        prove_shard_tx: MessageSender<W, ProofData>,
        elf_artifact: Artifact,
        common_input_artifact: Artifact,
        context: TaskContext,
        memory: UnsafeMemory,
        opts: SP1CoreOpts,
        num_deferred_proofs: usize,
        artifact_client: A,
        worker_client: W,
        gate: super::ProveShardGate<A, W>,
        minimal_executor_cache: Option<MinimalExecutorCache>,
    ) -> Result<(), TaskError> {
        let (shard_data_tx, mut shard_data_rx) =
            mpsc::unbounded_channel::<(ShardRange, TraceData)>();

        let span = tracing::debug_span!("collect global memory events");
        let mut join_set = JoinSet::<Result<_, TaskError>>::new();
        join_set.spawn_blocking({
            let program = program.clone();
            move || {
                let _guard = span.enter();

                // Union the per-chunk touched-address bitmaps into a single global bitmap.
                // Each merge OR's the per-chunk pages into the global pages — addresses are
                // already 8-byte-aligned by construction (CompressedMemory's ALIGNMENT is 8).
                let mut touched_global = CompressedMemory::new();
                while let Some(chunk_mem) = self.addresses_rx.blocking_recv() {
                    touched_global.merge(&chunk_mem);
                }

                // Same for touched pages.
                let mut touched_pages = CompressedPages::new();
                while let Some(chunk_pages) = self.pages_rx.blocking_recv() {
                    touched_pages.merge(&chunk_pages);
                }

                // Get the minimal executor (now done with execution) so we can look up final
                // memory values via SHM-backed UnsafeMemory at drain time.
                let minimal_executor = executor_rx
                    .blocking_recv()
                    .map_err(|_| anyhow::anyhow!("failed to receive minimal executor"))?;

                // Add the hint words and the memory image to the bitmap.
                let hint_init_values =
                    global_memory_bitmap(&mut touched_global, minimal_executor.hints(), &program);

                // Wait for the final VM state (registers).
                let final_state = final_state_rx
                    .blocking_recv()
                    .map_err(|_| anyhow::anyhow!("failed to receive final state"))?;

                // zk-miner: the compress tree's whole-run checks (`crate::complete`) on the
                // executor's final state, before any memory shard is emitted.
                let fail_fast = sp1_hypercube::prover::self_check_enabled();
                if let Some(state) = minimal_executor.final_state_summary().filter(|_| fail_fast) {
                    let input = crate::complete::CompletenessInput {
                        state,
                        registers_touched: Some(
                            final_state
                                .registers
                                .iter()
                                .enumerate()
                                .filter(|(_, r)| r.timestamp != 0)
                                .fold(0u32, |acc, (i, _)| acc | 1 << i),
                        ),
                        final_timestamp: Some(final_state.timestamp),
                        num_deferred_proofs,
                    };
                    if let Err(failures) = crate::complete::completeness_check(&input) {
                        let why =
                            failures.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ");
                        return Err(TaskError::Fatal(anyhow::Error::new(
                            crate::worker::ProvingFailure::guest(
                                crate::worker::FailureStage::Completeness,
                                why,
                            ),
                        )));
                    }
                }

                // Get the split opts (needed up front to size shard buffers).
                let split_opts = SplitOpts::try_new(
                    &opts,
                    program.instructions.len(),
                    program.enable_untrusted_programs,
                )
                .map_err(|e| TaskError::Execution(ExecutionError::Split(e)))?;
                let threshold = split_opts.memory;

                let mut previous_init_page_idx = 0u64;
                let mut previous_finalize_page_idx = 0u64;

                // zk-miner: the events come from `emit_global_memory_shards`, which the check
                // before proving calls too (`crate::provability`); this sink turns each shard
                // into the task the core workers prove.
                let mut first_shard = true;
                let emitted = emit_global_memory_shards(
                    &program,
                    &touched_global,
                    &hint_init_values,
                    &final_state.registers,
                    threshold,
                    // SAFETY: the executor has finished; its memory is no longer written.
                    |addr| {
                        let v = unsafe { memory.get(addr) };
                        (v.value, v.clk)
                    },
                    |shard: MemoryShardEvents| {
                        // zk-miner: a consistency check of the emitter: the memory global
                        // chips start at (address 0, value 0) (`memory/global.rs`).
                        if fail_fast && std::mem::take(&mut first_shard) {
                            let first_ok = |e: Option<&MemoryInitializeFinalizeEvent>| {
                                e.is_some_and(|e| e.addr == 0 && e.value == 0)
                            };
                            if !first_ok(shard.initialize_events.first())
                                || !first_ok(shard.finalize_events.first())
                            {
                                return Err(anyhow::Error::new(
                                    crate::worker::ProvingFailure::guest(
                                        crate::worker::FailureStage::MemoryBoundary,
                                        "the first global memory rows are not (address 0, value 0)",
                                    ),
                                ));
                            }
                        }
                        tracing::debug!(
                            init_len = shard.initialize_events.len(),
                            final_len = shard.finalize_events.len(),
                            last_init_addr = shard.last_init_addr,
                            last_finalize_addr = shard.last_finalize_addr,
                            "emit global memory shard"
                        );
                        let (range, mem_global_shard) =
                            memory_shard_task(shard, final_state, num_deferred_proofs);
                        let data = TraceData::Memory(Box::new(mem_global_shard));
                        shard_data_tx
                            .send((range, data))
                            .map_err(|e| anyhow::anyhow!("failed to send shard data: {}", e))
                    },
                )?;
                let previous_init_addr = emitted.last_init_addr;
                let previous_finalize_addr = emitted.last_finalize_addr;
                tracing::debug!(
                    total_memory_shards = emitted.shards,
                    "memory shard emission complete"
                );

                // Collect page prot events if untrusted programs are enabled.
                let (page_prot_initialize_events, page_prot_finalize_events) =
                    if program.enable_untrusted_programs {
                        // Union the program's page_prot_image keys into the touched-pages bitmap.
                        for &page_idx in program.page_prot_image.keys() {
                            touched_pages.insert(page_idx, true);
                        }

                        let pages_sorted = touched_pages.is_set();
                        let mut init_events = Vec::with_capacity(pages_sorted.len());
                        let mut finalize_events = Vec::with_capacity(pages_sorted.len());

                        for &page_idx in &pages_sorted {
                            let record = minimal_executor.get_page_prot_record(page_idx).unwrap();

                            if !program.page_prot_image.contains_key(&page_idx) {
                                init_events.push(PageProtInitializeFinalizeEvent::initialize(
                                    page_idx,
                                    DEFAULT_PAGE_PROT,
                                ));
                            }

                            finalize_events.push(PageProtInitializeFinalizeEvent {
                                page_idx,
                                page_prot: record.value,
                                timestamp: record.timestamp,
                            });
                        }

                        // `pages_sorted` is already ascending; no need to re-sort.
                        (init_events, finalize_events)
                    } else {
                        assert_eq!(touched_pages.count_set(), 0);
                        (vec![], vec![])
                    };

                // Emit page prot shards (separate from memory shards).
                let page_prot_threshold = split_opts.page_prot;
                if page_prot_threshold > 0 {
                    for chunks in page_prot_initialize_events
                        .chunks(page_prot_threshold)
                        .zip_longest(page_prot_finalize_events.chunks(page_prot_threshold))
                    {
                        let (pp_init_events, pp_finalize_events) = match chunks {
                            itertools::EitherOrBoth::Left(init) => (init.to_vec(), vec![]),
                            itertools::EitherOrBoth::Right(fin) => (vec![], fin.to_vec()),
                            itertools::EitherOrBoth::Both(init, fin) => {
                                (init.to_vec(), fin.to_vec())
                            }
                        };
                        let last_init_page_idx = pp_init_events
                            .last()
                            .map(|e| e.page_idx)
                            .unwrap_or(previous_init_page_idx);
                        let last_finalize_page_idx = pp_finalize_events
                            .last()
                            .map(|e| e.page_idx)
                            .unwrap_or(previous_finalize_page_idx);

                        let range = ShardRange {
                            timestamp_range: (final_state.timestamp, final_state.timestamp),
                            initialized_address_range: (previous_init_addr, previous_init_addr),
                            finalized_address_range: (
                                previous_finalize_addr,
                                previous_finalize_addr,
                            ),
                            initialized_page_index_range: (
                                previous_init_page_idx,
                                last_init_page_idx,
                            ),
                            finalized_page_index_range: (
                                previous_finalize_page_idx,
                                last_finalize_page_idx,
                            ),
                            deferred_proof_range: (
                                num_deferred_proofs as u64,
                                num_deferred_proofs as u64,
                            ),
                        };
                        let page_prot_shard = GlobalMemoryShard {
                            final_state,
                            initialize_events: vec![],
                            finalize_events: vec![],
                            page_prot_initialize_events: pp_init_events,
                            page_prot_finalize_events: pp_finalize_events,
                            previous_init_addr,
                            previous_finalize_addr,
                            previous_init_page_idx,
                            previous_finalize_page_idx,
                            last_init_addr: previous_init_addr,
                            last_finalize_addr: previous_finalize_addr,
                            last_init_page_idx,
                            last_finalize_page_idx,
                        };

                        let data = TraceData::Memory(Box::new(page_prot_shard));
                        shard_data_tx.send((range, data)).map_err(|e| {
                            anyhow::anyhow!("failed to send page prot shard data: {}", e)
                        })?;

                        previous_init_page_idx = last_init_page_idx;
                        previous_finalize_page_idx = last_finalize_page_idx;
                    }
                }

                Ok(Some(minimal_executor))
            }
        });

        join_set.spawn(
            async move {
                let mut shard_join_set = JoinSet::new();
                while let Some((range, data)) = shard_data_rx.recv().await {
                    shard_join_set.spawn({
                        let worker_client = worker_client.clone();
                        let artifact_client = artifact_client.clone();
                        let elf_artifact = elf_artifact.clone();
                        let common_input_artifact = common_input_artifact.clone();
                        let context = context.clone();
                        let prove_shard_tx = prove_shard_tx.clone();
                        let gate = gate.clone();
                        async move {
                            let SpawnProveOutput { proof_data, .. } = create_core_proving_task(
                                elf_artifact.clone(),
                                common_input_artifact.clone(),
                                context.clone(),
                                range,
                                data,
                                worker_client,
                                artifact_client,
                                &gate,
                            )
                            .await?;

                            prove_shard_tx
                                .send(proof_data)
                                .await
                                .map_err(|e| anyhow::anyhow!("failed to send task id: {}", e))?;
                            Ok::<(), TaskError>(())
                        }
                        .in_current_span()
                    });
                }
                // Wait for all the shard task to be created
                while let Some(result) = shard_join_set.join_next().await {
                    result.map_err(|e| {
                        anyhow::anyhow!("failed to create a global memory shard task: {}", e)
                    })??;
                }
                Ok(None)
            }
            .instrument(tracing::debug_span!("create global memory shards")),
        );

        // Wait for the tasks to finish
        while let Some(result) = join_set.join_next().await {
            let maybe_minimal_executor = result
                .map_err(|e| anyhow::anyhow!("global memory shards task panicked: {}", e))??;
            if let Some(mut minimal_executor) = maybe_minimal_executor {
                if let Some(ref minimal_executor_cache) = minimal_executor_cache {
                    minimal_executor.reset();
                    let mut cache = minimal_executor_cache
                        .lock()
                        .instrument(tracing::debug_span!("wait for executor cache lock"))
                        .await;
                    if cache.is_some() {
                        tracing::warn!("Unexpected minimal executor cache is not empty");
                    }
                    *cache = Some(minimal_executor);
                }
            }
        }

        Ok(())
    }
}

/// zk-miner: completes the controller's global memory bitmap: `touched` (the splicer's touched
/// words) gains every hint word and every memory-image word. Returns each hint word's init value
/// (hints get init events whose value is the hint chunk, not 0). Image words get finalize events
/// but no init events (their initialization is folded into the program's cumulative sum).
pub fn global_memory_bitmap(
    touched: &mut CompressedMemory,
    hints: &[(u64, Vec<u8>)],
    program: &Program,
) -> hashbrown::HashMap<u64, u64> {
    let mut hint_init_values = hashbrown::HashMap::new();
    for (addr, value) in hints {
        for event in chunked_memory_init_events(*addr, value) {
            touched.insert(event.addr, true);
            hint_init_values.insert(event.addr, event.value);
        }
    }
    for &addr in program.memory_image.keys() {
        touched.insert(addr, true);
    }
    hint_init_values
}

/// zk-miner: one global memory shard's events, as [`emit_global_memory_shards`] cuts them.
#[derive(Debug, Clone, Default)]
pub struct MemoryShardEvents {
    /// The init events, ascending by address.
    pub initialize_events: Vec<MemoryInitializeFinalizeEvent>,
    /// The finalize events, ascending by address.
    pub finalize_events: Vec<MemoryInitializeFinalizeEvent>,
    /// The last init address of the shard before (0 for the first).
    pub previous_init_addr: u64,
    /// The last finalize address of the shard before (0 for the first).
    pub previous_finalize_addr: u64,
    /// This shard's last init address (the previous one if it has none).
    pub last_init_addr: u64,
    /// This shard's last finalize address (the previous one if it has none).
    pub last_finalize_addr: u64,
}

/// zk-miner: the task the controller sends a core worker for one memory shard: its range and its
/// [`GlobalMemoryShard`]. The memory shards come before the page-protection shards, so their page
/// indices are all 0. The full check (`crate::fullcheck`) builds its memory shards with it too.
#[must_use]
pub fn memory_shard_task(
    shard: MemoryShardEvents,
    final_state: FinalVmState,
    num_deferred_proofs: usize,
) -> (ShardRange, GlobalMemoryShard) {
    let range = ShardRange {
        timestamp_range: (final_state.timestamp, final_state.timestamp),
        initialized_address_range: (shard.previous_init_addr, shard.last_init_addr),
        finalized_address_range: (shard.previous_finalize_addr, shard.last_finalize_addr),
        initialized_page_index_range: (0, 0),
        finalized_page_index_range: (0, 0),
        deferred_proof_range: (num_deferred_proofs as u64, num_deferred_proofs as u64),
    };
    let task = GlobalMemoryShard {
        final_state,
        initialize_events: shard.initialize_events,
        finalize_events: shard.finalize_events,
        page_prot_initialize_events: vec![],
        page_prot_finalize_events: vec![],
        previous_init_addr: shard.previous_init_addr,
        previous_finalize_addr: shard.previous_finalize_addr,
        previous_init_page_idx: 0,
        previous_finalize_page_idx: 0,
        last_init_addr: shard.last_init_addr,
        last_finalize_addr: shard.last_finalize_addr,
        last_init_page_idx: 0,
        last_finalize_page_idx: 0,
    };
    (range, task)
}

/// zk-miner: what [`emit_global_memory_shards`] emitted.
#[derive(Debug, Clone, Copy, Default)]
pub struct MemoryEmission {
    /// The memory shards.
    pub shards: usize,
    /// The last shard's last init address.
    pub last_init_addr: u64,
    /// The last shard's last finalize address.
    pub last_finalize_addr: u64,
}

/// zk-miner: the global memory shards of a run, in order, each handed to `sink`: the words of
/// `bitmap` (from [`global_memory_bitmap`]) merged with the registers in ascending address order,
/// cut once `threshold` (`SplitOpts::memory`) init or finalize events are buffered. A register is
/// emitted if it is x0 or has a final timestamp, and overrides a bitmap word at its
/// address; every register and every non-image word gets an init event (a hint word's value, else
/// 0), every word a finalize event with its final `(value, clk)` from `final_memory`.
///
/// The controller proves what this emits, and the check before proving replays it, so both see the
/// same shards.
///
/// # Errors
///
/// The first error of `sink`, which stops the emission.
pub fn emit_global_memory_shards<E>(
    program: &Program,
    bitmap: &CompressedMemory,
    hint_init_values: &hashbrown::HashMap<u64, u64>,
    registers: &[MemoryRecord; 32],
    threshold: usize,
    final_memory: impl Fn(u64) -> (u64, u64),
    mut sink: impl FnMut(MemoryShardEvents) -> Result<(), E>,
) -> Result<MemoryEmission, E> {
    let mut emission = MemoryEmission::default();
    // Since the finalize buffer grows at least as fast as the init buffer at every step (image
    // words push a finalize event but no init event), it reaches `threshold` first or at the same
    // time: the shard count is `ceil(N_finalize / threshold)`.
    let mut init_buffer: Vec<MemoryInitializeFinalizeEvent> = Vec::with_capacity(threshold);
    let mut final_buffer: Vec<MemoryInitializeFinalizeEvent> = Vec::with_capacity(threshold);
    let mut flush = |init_buffer: &mut Vec<MemoryInitializeFinalizeEvent>,
                     final_buffer: &mut Vec<MemoryInitializeFinalizeEvent>,
                     emission: &mut MemoryEmission|
     -> Result<(), E> {
        if init_buffer.is_empty() && final_buffer.is_empty() {
            return Ok(());
        }
        let last_init_addr = init_buffer.last().map_or(emission.last_init_addr, |e| e.addr);
        let last_finalize_addr =
            final_buffer.last().map_or(emission.last_finalize_addr, |e| e.addr);
        sink(MemoryShardEvents {
            initialize_events: std::mem::replace(init_buffer, Vec::with_capacity(threshold)),
            finalize_events: std::mem::replace(final_buffer, Vec::with_capacity(threshold)),
            previous_init_addr: emission.last_init_addr,
            previous_finalize_addr: emission.last_finalize_addr,
            last_init_addr,
            last_finalize_addr,
        })?;
        emission.shards += 1;
        emission.last_init_addr = last_init_addr;
        emission.last_finalize_addr = last_finalize_addr;
        Ok(())
    };

    // Stream-merge the bitmap (8-byte-aligned memory addresses) and the register addresses (their
    // index; already ascending) in ascending order.
    let bitmap_addrs = bitmap.is_set();
    let register_addrs: Vec<u64> = registers
        .iter()
        .enumerate()
        // x0 and every register the run touched.
        .filter(|(i, e)| *i == 0 || e.timestamp != 0)
        .map(|(i, _)| i as u64)
        .collect();
    let mut bit_i = 0usize;
    let mut reg_i = 0usize;
    loop {
        let (use_reg, addr) =
            match (bitmap_addrs.get(bit_i).copied(), register_addrs.get(reg_i).copied()) {
                (Some(b), Some(r)) => (r <= b, r.min(b)),
                (None, Some(r)) => (true, r),
                (Some(b), None) => (false, b),
                (None, None) => break,
            };
        if use_reg {
            let entry = &registers[addr as usize];
            init_buffer.push(MemoryInitializeFinalizeEvent::initialize(addr, 0));
            final_buffer.push(MemoryInitializeFinalizeEvent::finalize(
                addr,
                entry.value,
                entry.timestamp,
            ));
            reg_i += 1;
            if bitmap_addrs.get(bit_i).copied() == Some(addr) {
                bit_i += 1;
            }
        } else {
            bit_i += 1;
            if !program.memory_image.contains_key(&addr) {
                let init_value = hint_init_values.get(&addr).copied().unwrap_or(0);
                init_buffer.push(MemoryInitializeFinalizeEvent::initialize(addr, init_value));
            }
            let (value, clk) = final_memory(addr);
            final_buffer.push(MemoryInitializeFinalizeEvent::finalize(addr, value, clk));
        }
        if init_buffer.len() >= threshold || final_buffer.len() >= threshold {
            flush(&mut init_buffer, &mut final_buffer, &mut emission)?;
        }
    }
    // The trailing partial shard.
    flush(&mut init_buffer, &mut final_buffer, &mut emission)?;
    Ok(emission)
}
