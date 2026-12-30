use crate::prep_cache::{prep_cache_commit_only, prep_cache_keeps_codeword, PrepCache, PrepEntry};
use crate::{MainTraceData, ShardData};
use slop_algebra::AbstractField;
use slop_alloc::{Buffer, HasBackend};
use slop_challenger::{CanObserve, FieldChallenger, FromChallenger, IopCtx};
use slop_commit::Rounds;
use slop_futures::queue::{Worker, WorkerQueue};
use slop_jagged::{
    unzip_and_prefix_sums, JaggedLittlePolynomialProverParams, JaggedPcsProof, JaggedProverData,
    JaggedProverError, PrefixSumsMaxLogRowCount,
};
use slop_multilinear::{MleEval, MultilinearPcsVerifier, Point};
use sp1_gpu_air::ir::{ChunkBudget, DagBuilder};
use sp1_gpu_basefold::{
    CudaB31Kernels, CudaStackedPcsProverData, DeviceGrindingChallenger, FriCudaProver,
};
use sp1_gpu_challenger::FromHostChallengerSync;
use sp1_gpu_cudart::PinnedBuffer;
use sp1_gpu_cudart::{DeviceMle, DevicePoint, TaskScope};
use sp1_gpu_jagged_assist::prove_jagged_evaluation_sync;
use sp1_gpu_jagged_sumcheck::{generate_jagged_sumcheck_poly, jagged_sumcheck, EqZRow};
use sp1_gpu_jagged_tracegen::{
    copy_preprocessed_traces, full_tracegen_permit, main_tracegen_permit, preprocessed_copy_bytes,
    CudaShardProverData, TracePrefetcher,
};
use sp1_gpu_logup_gkr::{prove_logup_gkr, CudaLogUpGkrOptions, Interactions};
use sp1_gpu_merkle_tree::{CudaTcsProver, SingleLayerMerkleTreeProverError};
use sp1_gpu_tracegen::CudaTracegenAir;
use sp1_gpu_utils::{Ext, Felt, JaggedTraceMle};
use sp1_gpu_zerocheck::prover::{upload_machine_bytecode, zerocheck, MachineBytecode};
use sp1_hypercube::prover::ZerocheckAir;
use sp1_hypercube::{
    air::{MachineAir, MachineProgram},
    prover::{AirProver, PreprocessedData, ProverPermit, ProverSemaphore, ProvingKey},
    Machine, MachineRecord, MachineVerifyingKey, ShardProof,
};
use sp1_hypercube::{septic_digest::SepticDigest, SP1PcsProof, ShardContextImpl};
use std::collections::{BTreeMap, BTreeSet};
use std::iter::once;
use std::vec;
use std::{
    marker::PhantomData,
    sync::{Arc, OnceLock},
};
use thiserror::Error;
use tokio::sync::Mutex;
use tracing::Instrument;

/// Runs host work done while holding the prover permit on its own rayon pool.
///
/// The GPU waits on this work, but in the global pool its `par_iter`s queue behind the host
/// tracegen and dependency generation of the shards waiting for the permit: a sub-millisecond
/// one (the LogUp-GKR first layer's chip scan) took up to 0.4 s under load. The results do not
/// depend on the pool. `SP1_GPU_PERMIT_POOL_THREADS` sets the pool size (default: a quarter of
/// the cores, at least 4); `0` keeps the global pool.
fn under_permit<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let default = std::thread::available_parallelism().map_or(4, |n| (n.get() / 4).max(4));
        let threads = std::env::var("SP1_GPU_PERMIT_POOL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default);
        (threads > 0).then(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("sp1-gpu-permit-{i}"))
                .build()
                .expect("failed to build the permit thread pool")
        })
    });
    match pool {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

/// Lowers the scheduling priority of the global rayon pool's threads, once per process.
///
/// The global pool runs the bulk host work: trace and dependency generation for the shards
/// queued for the GPU. The stages that feed it run on other threads: shard tracing
/// (`into_record`, one thread per shard), the executor and splicing, and the permit pool (see
/// [`under_permit`]). At equal priority the 32 pool threads time-slice with them (about 0.8 M
/// involuntary context switches per rsp proof), stretching the chain the GPU waits on. With a
/// higher nice value those threads run first, and the pool still gets every core they leave
/// idle. `SP1_GPU_GLOBAL_POOL_NICE` sets the nice value (default 10); `0` leaves the pool alone.
fn lower_global_pool_priority() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let nice = std::env::var("SP1_GPU_GLOBAL_POOL_NICE")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(10);
        if nice > 0 {
            // Nice values are per thread on Linux; raising one needs no privileges.
            #[cfg(target_os = "linux")]
            rayon::broadcast(|_| unsafe {
                libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, nice);
            });
        }
    });
}

pub trait CudaShardProverComponents<GC: IopCtx>: Send + Sync + 'static {
    type P: CudaTcsProver<GC>;
    type Air: CudaTracegenAir<GC::F>
        + ZerocheckAir<Felt, Ext>
        + for<'a> slop_air::Air<DagBuilder<'a>>;
    type C: MultilinearPcsVerifier<GC> + Send + Sync;
    /// The device challenger type used for GPU-based challenger operations.
    type DeviceChallenger: sp1_gpu_jagged_assist::AsMutRawChallenger
        + FromChallenger<GC::Challenger, TaskScope>
        + FromHostChallengerSync<GC::Challenger>
        + Clone
        + Send
        + Sync;
}

pub struct CudaShardProver<GC: IopCtx, PC: CudaShardProverComponents<GC>> {
    inner: Arc<CudaShardProverInner<GC, PC>>,
}

impl<GC: IopCtx, PC: CudaShardProverComponents<GC>> Clone for CudaShardProver<GC, PC> {
    fn clone(&self) -> Self {
        Self { inner: self.inner.clone() }
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>> CudaShardProver<GC, PC> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        trace_buffers: Arc<WorkerQueue<PinnedBuffer<GC::F>>>,
        max_log_row_count: u32,
        basefold_prover: FriCudaProver<GC, PC::P, GC::F>,
        machine: Machine<GC::F, PC::Air>,
        max_trace_size: usize,
        backend: TaskScope,
        all_interactions: BTreeMap<String, Arc<Interactions<GC::F, TaskScope>>>,
        recompute_first_layer: bool,
        drop_ldes: bool,
    ) -> Self {
        lower_global_pool_priority();
        let max_ntt_log_size =
            basefold_prover.log_height + basefold_prover.config.log_blowup() as u32;
        CudaB31Kernels::initialize_twiddles(max_ntt_log_size, &backend).unwrap();

        // Compile + upload the whole machine's zerocheck bytecode once.
        // It's machine-stable, so every shard reuses this single upload.
        let machine_bytecode = {
            let chip_set: BTreeSet<_> = machine.chips().iter().cloned().collect();
            Arc::new(upload_machine_bytecode(&chip_set, ChunkBudget::recommended(), &backend))
        };
        let prep_cache = PrepCache::new(backend.clone());
        // Metal arm (docs/metal-port/PLAN.md H3, V5): the idle buffers are registered so the server
        // can free them before gnark proves; other backends register nothing.
        #[cfg(target_os = "macos")]
        if sp1_gpu_cudart::sys::BACKEND == "metal" {
            crate::idle_trace_buffers::register(Arc::downgrade(&trace_buffers));
        }
        Self {
            inner: Arc::new(CudaShardProverInner {
                trace_buffers,
                max_log_row_count,
                basefold_prover,
                machine,
                max_trace_size,
                backend,
                all_interactions,
                machine_bytecode,
                recompute_first_layer,
                drop_ldes,
                trace_prefetcher: TracePrefetcher::new(),
                prep_cache,
                _marker: PhantomData,
            }),
        }
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>> CudaShardProver<GC, PC> {
    /// Prove trusted evaluations for a shard.
    #[allow(clippy::type_complexity)]
    pub fn prove_trusted_evaluations(
        &self,
        eval_point: Point<Ext>,
        evaluation_claims: Rounds<MleEval<Ext, TaskScope>>,
        all_mles: &JaggedTraceMle<Felt, TaskScope>,
        prover_data: Rounds<&JaggedProverData<GC, CudaStackedPcsProverData<GC>>>,
        challenger: &mut GC::Challenger,
    ) -> Result<
        JaggedPcsProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        JaggedProverError<CudaShardProverError>,
    >
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
        GC::Challenger: slop_challenger::FieldChallenger<
            <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
        >,
        SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        TaskScope:
            sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
    {
        self.inner.prove_trusted_evaluations(
            eval_point,
            evaluation_claims,
            all_mles,
            prover_data,
            challenger,
        )
    }
}

/// A prover for the hypercube STARK, given a configuration.
pub(crate) struct CudaShardProverInner<GC: IopCtx, PC: CudaShardProverComponents<GC>> {
    #[allow(clippy::type_complexity)]
    pub trace_buffers: Arc<WorkerQueue<PinnedBuffer<GC::F>>>,
    pub max_log_row_count: u32,
    pub basefold_prover: FriCudaProver<GC, PC::P, GC::F>,
    pub machine: Machine<GC::F, PC::Air>,
    pub max_trace_size: usize,
    pub backend: TaskScope,
    pub all_interactions: BTreeMap<String, Arc<Interactions<GC::F, TaskScope>>>,
    /// The whole machine's DAG-native bytecode, compiled and uploaded to
    /// the GPU once at prover construction. The bytecode is machine-stable
    /// (cluster-independent — see `compile_chips`), so every shard reuses
    /// this single upload instead of re-compiling + re-uploading per shard.
    pub machine_bytecode: Arc<MachineBytecode>,
    pub recompute_first_layer: bool,
    pub drop_ldes: bool,
    /// Uploads the next shard's host traces while a shard is proved (`None` if disabled).
    pub trace_prefetcher: Option<TracePrefetcher>,
    /// The preprocessed data of the programs set up last (`None` if disabled).
    pub(crate) prep_cache: Option<Arc<PrepCache<GC, PC::Air>>>,
    pub _marker: PhantomData<GC>,
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>>
    CudaShardProverInner<GC, PC>
{
    pub async fn get_buffer(&self) -> Worker<PinnedBuffer<GC::F>> {
        let mut buffer = self.trace_buffers.clone().pop().await.expect("buffer pool exhausted");
        // Metal arm (docs/metal-port/PLAN.md H3, V1′, X4): the shrink and wrap provers' pools
        // start with empty buffers (`sp1_gpu_prover::trace_buffers`), allocated here when first
        // taken and then kept in the pool. CUDA, HIP and SYCL pools are always full-size.
        if sp1_gpu_cudart::sys::BACKEND == "metal" && buffer.capacity() < self.max_trace_size {
            *buffer = PinnedBuffer::with_capacity(self.max_trace_size);
        }
        buffer
    }

    fn machine(&self) -> &Machine<GC::F, PC::Air> {
        &self.machine
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>>
    AirProver<GC, ShardContextImpl<GC, PC::C, PC::Air>> for CudaShardProver<GC, PC>
where
    GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
    GC::Challenger: slop_challenger::FieldChallenger<
        <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
    >,
    SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
    TaskScope: sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
{
    type PreprocessedData = Mutex<CudaShardProverData<GC, PC::Air>>;

    fn machine(&self) -> &Machine<GC::F, PC::Air> {
        &self.inner.machine
    }

    /// Setup a shard, using a verifying key if provided.
    async fn setup_from_vk(
        &self,
        program: Arc<<PC::Air as MachineAir<GC::F>>::Program>,
        vk: Option<MachineVerifyingKey<GC>>,
        prover_permits: ProverSemaphore,
    ) -> (
        PreprocessedData<ProvingKey<GC, ShardContextImpl<GC, PC::C, PC::Air>, Self>>,
        MachineVerifyingKey<GC>,
    ) {
        let inner = self.inner.clone();
        if let Some(vk) = vk {
            let initial_global_cumulative_sum = vk.initial_global_cumulative_sum;
            inner
                .setup_with_initial_global_cumulative_sum(
                    program,
                    initial_global_cumulative_sum,
                    prover_permits,
                )
                .await
        } else {
            let program_sent = program.clone();
            let initial_global_cumulative_sum =
                tokio::task::spawn_blocking(move || program_sent.initial_global_cumulative_sum())
                    .await
                    .unwrap();
            inner
                .setup_with_initial_global_cumulative_sum(
                    program,
                    initial_global_cumulative_sum,
                    prover_permits,
                )
                .await
        }
    }

    /// Setup and prove a shard.
    async fn setup_and_prove_shard(
        &self,
        program: Arc<<PC::Air as MachineAir<GC::F>>::Program>,
        record: <PC::Air as MachineAir<GC::F>>::Record,
        vk: Option<MachineVerifyingKey<GC>>,
        prover_permits: ProverSemaphore,
    ) -> (
        MachineVerifyingKey<GC>,
        ShardProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        ProverPermit,
    ) {
        // Get the initial global cumulative sum and pc start.
        let pc_start = program.pc_start();
        let untrusted_config = program.untrusted_config();
        let initial_global_cumulative_sum = if let Some(vk) = vk {
            vk.initial_global_cumulative_sum
        } else {
            let program = program.clone();
            tokio::task::spawn_blocking(move || program.initial_global_cumulative_sum())
                .instrument(tracing::debug_span!("initial_global_cumulative_sum"))
                .await
                .unwrap()
        };

        let prep_cache = self.inner.prep_cache.as_ref();
        // A shard of a program another shard is setting up waits for that setup's entry rather
        // than setting the program up too (see `PrepCache::get_or_claim`).
        let (cached, claim) = match prep_cache {
            Some(cache) => {
                cache
                    .get_or_claim(&program, &initial_global_cumulative_sum)
                    .instrument(tracing::debug_span!("get preprocessed data"))
                    .await
            }
            None => (None, None),
        };
        // Kept to cache the program's preprocessed data after the setup.
        let cache_program = (cached.is_none() && prep_cache.is_some()).then(|| program.clone());

        let buffer = self.inner.get_buffer().await;

        // A shard of a cancelled proof stops before each costly phase.
        let cancel = record.cancel_flag();
        sp1_hypercube::prover::stop_if_cancelled(cancel.as_ref());
        let record = Arc::new(record);

        // Generate trace. If the program's preprocessed traces and commitment are cached, the
        // traces are copied on the device instead of being generated and committed again. A
        // commitment-only entry (O11) has no traces: they are generated as for an uncached shard,
        // and only the commitment is reused (below).
        #[cfg(target_os = "macos")]
        let o1_shard =
            crate::metal_phases::mark_shard("setup_and_prove", std::any::type_name::<PC::Air>());
        #[cfg(target_os = "macos")]
        {
            let _task = o1_shard.enter();
            crate::metal_phases::begin("tracegen");
        }
        let tracegen = full_tracegen_permit(
            self.machine(),
            program,
            cached.as_ref().and_then(|entry| entry.traces.as_ref()),
            record,
            &buffer,
            self.inner.max_trace_size,
            self.inner.basefold_prover.log_height,
            self.inner.max_log_row_count,
            &self.inner.backend,
            prover_permits,
            true,
        );
        // O1 (E-W2-4): the tracegen runs inside the shard's own profile stage.
        #[cfg(target_os = "macos")]
        let tracegen = o1_shard.in_task(tracegen);
        let (public_values, trace_data, chip_set, permit) = tracegen
            .instrument(tracing::debug_span!("generate all traces", cached = cached.is_some()))
            .await;

        // Metal: the setup (the preprocessed commit) is its own phase, apart from tracegen (V5).
        #[cfg(target_os = "macos")]
        {
            let _task = o1_shard.enter();
            crate::metal_phases::begin("setup");
        }
        let (pk, vk) = if let Some(entry) = &cached {
            (
                CudaShardProverData::from_shared(entry.shared.clone(), vec![trace_data]),
                entry.vk.clone(),
            )
        } else {
            let inner = self.inner.clone();
            #[cfg(target_os = "macos")]
            let task = o1_shard.task();
            tokio::task::spawn_blocking({
                let span = tracing::debug_span!("setup_from_preprocessed_data_and_traces");
                move || {
                    under_permit(|| {
                        // O1 (E-W2-4): on the permit thread that runs the work.
                        #[cfg(target_os = "macos")]
                        let _task = task.enter();
                        let _guard = span.enter();
                        inner.setup_from_preprocessed_data_and_traces(
                            pc_start,
                            initial_global_cumulative_sum,
                            trace_data,
                            untrusted_config,
                        )
                    })
                }
            })
            .await
            .unwrap()
        };

        let trace_data = Mutex::new(pk);

        let pk = ProvingKey { vk: vk.clone(), preprocessed_data: trace_data };

        let pk = Arc::new(pk);

        // Cached before the shard is proved, so that the shards waiting for this setup (see
        // `claim`) need not wait for the proof too.
        if let (Some(program), Some(cache)) = (cache_program, prep_cache) {
            self.cache_prep_entry(
                cache,
                program,
                initial_global_cumulative_sum,
                &vk,
                &pk.preprocessed_data,
            )
            .await;
        }
        drop(claim);

        // `setup_from_preprocessed_data_and_traces` wrapped the freshly-built
        // buffer in a pool of N=1. `full_tracegen_permit` already filled both
        // preprocessed + main slots, so we just need to acquire that one
        // buffer as a `Worker` for prove to hold through `prove_shard_with_data`.
        // Explicit annotation pins `Self::PreprocessedData`, which the trait
        // resolver otherwise can't concretize here.
        let trace_data: &Mutex<CudaShardProverData<GC, PC::Air>> = &pk.preprocessed_data;
        let pool = trace_data.lock().await.trace_buffer_pool.clone();
        let trace_buffer = pool.pop().await.expect("acquire trace buffer from setup pool");

        let main_trace_data = MainTraceData {
            traces: pk.clone(),
            public_values,
            shard_chips: chip_set,
            permit,
            trace_buffer,
        };

        // Create a chanllenger
        let mut challenger = GC::default_challenger();
        // Observe the preprocessed information.
        vk.observe_into(&mut challenger);

        let shard_data = ShardData { main_trace_data, cancel };

        let inner = self.inner.clone();
        #[cfg(target_os = "macos")]
        let task = o1_shard.task();
        let (shard_proof, permit) = tokio::task::spawn_blocking({
            let span = tracing::debug_span!("prove_shard_with_data");
            move || {
                under_permit(|| {
                    // O1 (E-W2-4): on the permit thread that runs the work.
                    #[cfg(target_os = "macos")]
                    let _task = task.enter();
                    let _guard = span.enter();
                    inner.prove_shard_with_data(shard_data, challenger)
                })
            }
        })
        .await
        // A shard self-check failure, a cancel (or any panic) keeps its payload for the worker to
        // classify (`sp1_hypercube::prover::self_check_failure_of`, `shard_cancelled`).
        .unwrap_or_else(|e| std::panic::resume_unwind(e.into_panic()));
        #[cfg(target_os = "macos")]
        o1_shard.end();

        // tracing::debug_span!("prove shard with data")
        //     .in_scope(|| self.prove_shard_with_data(shard_data, challenger));
        drop(buffer);

        (vk, shard_proof, permit)
    }

    /// Prove a shard with a given proving key.
    async fn prove_shard_with_pk(
        &self,
        pk: Arc<ProvingKey<GC, ShardContextImpl<GC, PC::C, PC::Air>, Self>>,
        record: <PC::Air as MachineAir<GC::F>>::Record,
        prover_permits: ProverSemaphore,
    ) -> (ShardProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>, ProverPermit) {
        // A shard of a cancelled proof stops before each costly phase.
        let cancel = record.cancel_flag();
        sp1_hypercube::prover::stop_if_cancelled(cancel.as_ref());
        // Generate the traces.
        let record = Arc::new(record);

        let buffer = self.inner.get_buffer().await;

        #[cfg(target_os = "macos")]
        let o1_shard =
            crate::metal_phases::mark_shard("prove_with_pk", std::any::type_name::<PC::Air>());
        #[cfg(target_os = "macos")]
        {
            let _task = o1_shard.enter();
            crate::metal_phases::begin("tracegen");
        }
        let tracegen = main_tracegen_permit(
            &self.inner.machine,
            record,
            &pk.preprocessed_data,
            &buffer,
            self.inner.basefold_prover.log_height,
            self.inner.max_log_row_count,
            &self.inner.backend,
            prover_permits,
            true,
            self.inner.trace_prefetcher.as_ref(),
        );
        // O1 (E-W2-4): the tracegen runs inside the shard's own profile stage.
        #[cfg(target_os = "macos")]
        let tracegen = o1_shard.in_task(tracegen);
        let (public_values, chip_set, permit, trace_buffer) =
            tracegen.instrument(tracing::debug_span!("generate main traces")).await;

        let shard_data = ShardData {
            main_trace_data: MainTraceData {
                traces: pk.clone(),
                public_values,
                shard_chips: chip_set,
                permit,
                trace_buffer,
            },
            cancel,
        };

        let mut challenger = GC::default_challenger();
        pk.vk.observe_into(&mut challenger);

        let inner = self.inner.clone();
        #[cfg(target_os = "macos")]
        let task = o1_shard.task();
        let (shard_proof, permit) = tokio::task::spawn_blocking({
            let span = tracing::debug_span!("prove_shard_with_data");
            move || {
                under_permit(|| {
                    // O1 (E-W2-4): on the permit thread that runs the work.
                    #[cfg(target_os = "macos")]
                    let _task = task.enter();
                    let _guard = span.enter();
                    inner.prove_shard_with_data(shard_data, challenger)
                })
            }
        })
        .await
        // A shard self-check failure, a cancel (or any panic) keeps its payload for the worker to
        // classify (`sp1_hypercube::prover::self_check_failure_of`, `shard_cancelled`).
        .unwrap_or_else(|e| std::panic::resume_unwind(e.into_panic()));
        #[cfg(target_os = "macos")]
        o1_shard.end();

        drop(buffer);

        (shard_proof, permit)
    }

    async fn preprocessed_table_heights(
        pk: Arc<ProvingKey<GC, ShardContextImpl<GC, PC::C, PC::Air>, Self>>,
    ) -> BTreeMap<String, usize> {
        // After #3 the heights are cached on the shared (read-only) part of
        // `CudaShardProverData`, so a brief lock just to clone the BTreeMap
        // suffices — no need to reach into a trace buffer.
        let preprocessed_data = pk.preprocessed_data.lock().await;
        preprocessed_data.preprocessed_table_heights().clone()
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>> CudaShardProver<GC, PC>
where
    GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
    GC::Challenger: slop_challenger::FieldChallenger<
        <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
    >,
    SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
    TaskScope: sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
{
    /// Caches the preprocessed data of `program`, which `data` was just set up from (see
    /// [`PrepCache`]).
    async fn cache_prep_entry(
        &self,
        cache: &PrepCache<GC, PC::Air>,
        program: Arc<<PC::Air as MachineAir<GC::F>>::Program>,
        initial_global_cumulative_sum: SepticDigest<GC::F>,
        vk: &MachineVerifyingKey<GC>,
        data: &Mutex<CudaShardProverData<GC, PC::Air>>,
    ) {
        let (shared, pool) = {
            let data = data.lock().await;
            (data.shared.clone(), data.trace_buffer_pool.clone())
        };
        let traces = pool.pop().await.expect("trace buffer of a set-up shard");
        // A commitment-only entry (O11) copies no traces.
        let commit_only = prep_cache_commit_only();
        let traces_bytes = if commit_only { 0 } else { preprocessed_copy_bytes(&traces) as u64 };
        // A shard of the same program that missed the cache at the same time may have cached it
        // already: then nothing is copied (the device copies would only be dropped again).
        if traces.dense().preprocessed_offset == 0
            || !cache.admits(traces_bytes)
            || cache.contains(&program, &initial_global_cumulative_sum)
        {
            return;
        }
        // Ordered on the prover's stream after the setup; the shard's proof leaves the
        // preprocessed part of its traces as they were set up.
        let traces = (!commit_only).then(|| copy_preprocessed_traces(&traces, &self.inner.backend));
        // The codeword is most of the data (the traces at the FRI blowup, ~2.7x the cached traces
        // of a normalize program) and cheap to encode again when basefold opens it, unlike its
        // Merkle tree; `SP1_GPU_PREP_CACHE_CODEWORD=1` keeps it.
        // A commitment-only entry never keeps the codeword (its point is to hold next to nothing).
        let shared = if prep_cache_keeps_codeword() && !commit_only {
            shared
        } else {
            Arc::new(shared.without_codeword())
        };
        let entry =
            PrepEntry::new(program, initial_global_cumulative_sum, vk.clone(), shared, traces);
        tracing::debug!(bytes = entry.bytes(), "caching preprocessed data");
        if cache.admits(entry.bytes()) {
            cache.insert(entry);
        }
    }
}

// An error type for cuda jagged prover
#[derive(Debug, Error)]
pub enum CudaShardProverError {}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>>
    CudaShardProverInner<GC, PC>
{
    /// Commit to a batch of padded multilinears.
    ///
    /// The jagged polynomial commitments scheme is able to commit to sparse polynomials having
    /// very few or no real rows.
    /// **Note** the padding values will be ignored and treated as though they are zero.
    #[allow(clippy::type_complexity)]
    pub fn commit_multilinears(
        &self,
        multilinears: &JaggedTraceMle<Felt, TaskScope>,
        use_preprocessed_data: bool,
    ) -> Result<
        (GC::Digest, JaggedProverData<GC, CudaStackedPcsProverData<GC>>),
        JaggedProverError<SingleLayerMerkleTreeProverError>,
    > {
        sp1_gpu_commit::commit_multilinears::<GC, PC::P>(
            multilinears,
            self.max_log_row_count,
            use_preprocessed_data,
            self.drop_ldes,
            &self.basefold_prover,
        )
        .map_err(JaggedProverError::BatchPcsProverError)
    }

    /// Prove trusted evaluations (sync version).
    #[allow(clippy::type_complexity)]
    pub fn prove_trusted_evaluations(
        &self,
        eval_point: Point<Ext>,
        evaluation_claims: Rounds<MleEval<Ext, TaskScope>>,
        all_mles: &JaggedTraceMle<Felt, TaskScope>,
        prover_data: Rounds<&JaggedProverData<GC, CudaStackedPcsProverData<GC>>>,
        challenger: &mut GC::Challenger,
    ) -> Result<
        JaggedPcsProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        JaggedProverError<CudaShardProverError>,
    >
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
        GC::Challenger: slop_challenger::FieldChallenger<
            <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
        >,
        SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        TaskScope:
            sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
    {
        let num_col_variables = prover_data
            .iter()
            .map(|data| data.column_counts.iter().sum::<usize>())
            .sum::<usize>()
            .next_power_of_two()
            .ilog2();
        let z_col = (0..num_col_variables)
            .map(|_| challenger.sample_ext_element::<Ext>())
            .collect::<Point<_>>();

        let z_row = eval_point.clone();

        let backend = evaluation_claims[0].backend().clone();

        // First, allocate a buffer for all of the column claims on device.
        let total_column_claims =
            evaluation_claims.iter().map(|evals| evals.num_evaluations()).sum::<usize>();

        // Add in the dummy padding columns added during the stacked PCS commitment.
        let total_len = total_column_claims
            + prover_data.iter().map(|data| data.padding_column_count).sum::<usize>();

        let mut column_claims: Buffer<Ext, TaskScope> =
            Buffer::with_capacity_in(total_len, backend.clone());

        // Then, copy the column claims from the evaluation claims into the buffer, inserting extra
        // zeros for the dummy columns.
        for (column_claim_round, data) in evaluation_claims.into_iter().zip(prover_data.iter()) {
            column_claims
                .extend_from_device_slice(column_claim_round.into_evaluations().as_buffer())?;
            column_claims
                .extend_from_host_slice(vec![Ext::zero(); data.padding_column_count].as_slice())?;
        }

        assert!(prover_data
            .iter()
            .flat_map(|data| data.row_counts.iter())
            .all(|x| *x <= 1 << self.max_log_row_count));

        // Collect the jagged polynomial parameters.
        let params = JaggedLittlePolynomialProverParams::new(
            prover_data
                .iter()
                .flat_map(|data| {
                    data.row_counts
                        .iter()
                        .copied()
                        .zip(data.column_counts.iter().copied())
                        .flat_map(|(row_count, column_count)| {
                            std::iter::repeat_n(row_count, column_count)
                        })
                })
                .collect(),
            self.max_log_row_count as usize,
        );

        // Generate the jagged sumcheck proof.
        let z_col_device = DevicePoint::from_host(&z_col, &backend).unwrap();

        // The overall evaluation claim of the sparse polynomial is inferred from the individual
        // table claims.
        let device_column_claims = DeviceMle::from(column_claims);

        // Use the sync GPU evaluation
        let sumcheck_claims = device_column_claims.eval_at_point(&z_col_device);
        let sumcheck_claims_host = sumcheck_claims.to_host_vec().unwrap();
        let sumcheck_claim = sumcheck_claims_host[0];

        // Compute eq polynomials for the jagged sumcheck. eq(z_row, ·) is factored when every
        // column height is a multiple of 8 (core chips pad to multiples of 32).
        let columns_aligned =
            prover_data.iter().flat_map(|data| data.row_counts.iter()).all(|&rows| rows % 8 == 0);
        let eq_z_row = EqZRow::new(&z_row, columns_aligned, &backend);
        let eq_z_col = z_col_device.partial_lagrange();

        let sumcheck_poly = generate_jagged_sumcheck_poly(all_mles, eq_z_col, eq_z_row);

        let log_stacking_height = self.basefold_prover.log_height as usize;

        #[cfg(target_os = "macos")]
        crate::metal_phases::begin("jagged_sumcheck");
        sp1_gpu_cudart::vram_reset_peak();
        let (sumcheck_proof, component_poly_evals, column_evals) =
            tracing::debug_span!("jagged sumcheck").in_scope(|| {
                jagged_sumcheck(sumcheck_poly, challenger, sumcheck_claim, log_stacking_height)
            });
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_jagged_sumcheck",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );
        let final_eval_point = sumcheck_proof.point_and_eval.0.clone();

        #[cfg(target_os = "macos")]
        crate::metal_phases::begin("jagged_eval");
        sp1_gpu_cudart::vram_reset_peak();
        // Use sync GPU jagged evaluation proof
        let jagged_eval_proof = tracing::debug_span!("jagged evaluation proof").in_scope(|| {
            prove_jagged_evaluation_sync::<Felt, Ext, GC::Challenger, PC::DeviceChallenger>(
                &params,
                &z_row,
                &z_col,
                &final_eval_point,
                challenger,
                component_poly_evals[1],
                &backend,
            )
        });
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_jagged_eval",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );

        let (row_counts, column_counts): (Rounds<_>, Rounds<_>) = prover_data
            .iter()
            .map(|data| {
                (Clone::clone(data.row_counts.as_ref()), Clone::clone(data.column_counts.as_ref()))
            })
            .unzip();

        let original_commitments: Rounds<_> =
            prover_data.iter().map(|data| data.original_commitment).collect();

        let stacked_prover_data =
            prover_data.iter().map(|data| &data.pcs_prover_data).collect::<Rounds<_>>();

        let final_eval_point = sumcheck_proof.point_and_eval.0.clone();

        let (_, stack_point) =
            final_eval_point.split_at(final_eval_point.dimension() - log_stacking_height);

        // Copy column evals to host once and reuse for the challenger transcript, the basefold
        // call, and the SP1PcsProof field.
        let column_evals_host = column_evals.to_host().unwrap();

        challenger.observe_ext_element(component_poly_evals[0]);
        for &evaluation in &column_evals_host {
            challenger.observe_ext_element(evaluation);
        }

        #[cfg(target_os = "macos")]
        crate::metal_phases::begin("basefold");
        sp1_gpu_cudart::vram_reset_peak();
        let pcs_proof = tracing::debug_span!("prove trusted evaluations basefold")
            .in_scope(|| {
                self.basefold_prover.prove_trusted_evaluations_basefold(
                    stack_point,
                    column_evals_host.clone(),
                    all_mles,
                    stacked_prover_data,
                    challenger,
                )
            })
            .unwrap();
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_prove",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );

        let row_counts_and_column_counts: Rounds<Vec<(usize, usize)>> = row_counts
            .into_iter()
            .zip(column_counts)
            .map(|(r, c)| r.into_iter().zip(c).collect())
            .collect();

        let preprocessed_stacked_size =
            all_mles.dense().preprocessed_offset / (1 << log_stacking_height);
        let mut prep_evals_host = column_evals_host;
        let main_evals_host = prep_evals_host.split_off(preprocessed_stacked_size);

        let host_batch_evaluations: Rounds<MleEval<Ext>> = Rounds {
            rounds: vec![
                MleEval::new(prep_evals_host.into()),
                MleEval::new(main_evals_host.into()),
            ],
        };

        let stacked_basefold_proof =
            SP1PcsProof { basefold_proof: pcs_proof, batch_evaluations: host_batch_evaluations };

        let PrefixSumsMaxLogRowCount { log_m, .. } =
            unzip_and_prefix_sums(&row_counts_and_column_counts);

        Ok(JaggedPcsProof {
            pcs_proof: stacked_basefold_proof.into(),
            sumcheck_proof,
            jagged_eval_proof,
            row_counts_and_column_counts,
            merkle_tree_commitments: original_commitments,
            expected_eval: component_poly_evals[0],
            max_log_row_count: self.max_log_row_count as usize,
            log_m,
        })
    }

    fn commit_traces(
        &self,
        traces: &JaggedTraceMle<GC::F, TaskScope>,
        use_preprocessed: bool,
    ) -> (GC::Digest, JaggedProverData<GC, CudaStackedPcsProverData<GC>>) {
        self.commit_multilinears(traces, use_preprocessed).unwrap()
    }

    /// Prove a shard with the given data (sync version).
    /// This is the main proving function that runs on the GPU.
    #[allow(clippy::type_complexity)]
    pub fn prove_shard_with_data(
        &self,
        data: ShardData<GC, PC>,
        mut challenger: GC::Challenger,
    ) -> (ShardProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>, ProverPermit)
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
        GC::Challenger: slop_challenger::FieldChallenger<
            <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
        >,
        SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        TaskScope:
            sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
    {
        let ShardData { main_trace_data, cancel } = data;
        sp1_hypercube::prover::stop_if_cancelled(cancel.as_ref());
        let MainTraceData { traces: pk, public_values, shard_chips, permit, mut trace_buffer } =
            main_trace_data;

        let shard_chips = self.machine().smallest_cluster(&shard_chips).unwrap();

        // Observe the public values.
        challenger.observe_slice(&public_values);

        // #3: the per-shard trace MLE buffer travels through `MainTraceData`
        // as an owned `Worker` (popped from the PK's pool by tracegen);
        // `Drop` returns it to the pool when this function returns. The
        // shared (read-only) PCS data is cloned out of the brief outer Mutex
        // so no lock is held during prove.
        let shared = pk.preprocessed_data.blocking_lock().shared.clone();
        let traces = &*trace_buffer;
        let preprocessed_data = &shared.preprocessed_data;

        // Per-phase VRAM peak tracking. `vram_reset_peak()` snaps peak to
        // current at the start of each phase so the next `vram_snapshot_mib()`
        // reports just that phase's high-water mark. Used to attribute the
        // single-shard prove peak (~26 GiB on 5090 at 100K) to specific
        // phases and prioritise VRAM-reduction work.
        #[cfg(target_os = "macos")]
        crate::metal_phases::begin("commit");
        sp1_gpu_cudart::vram_reset_peak();
        // Commit to the traces.
        let (main_commit, main_data) =
            tracing::debug_span!("commit traces").in_scope(|| self.commit_traces(traces, false));
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "commit_traces",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );
        // Observe the commitments.
        <GC::Challenger as CanObserve<GC::Digest>>::observe(&mut challenger, main_commit);
        challenger.observe(GC::F::from_canonical_usize(shard_chips.len()));

        for (chip_name, chip_height) in traces.dense().main_table_index.iter() {
            let chip_height = chip_height.poly_size;
            challenger.observe(GC::F::from_canonical_usize(chip_height));
            challenger.observe(GC::F::from_canonical_usize(chip_name.len()));
            for byte in chip_name.as_bytes() {
                challenger.observe(GC::F::from_canonical_u8(*byte));
            }
        }

        #[cfg(target_os = "macos")]
        crate::metal_phases::begin("logup_gkr");
        sp1_gpu_cudart::vram_reset_peak();
        sp1_hypercube::prover::stop_if_cancelled(cancel.as_ref());
        // The transcript before the GKR proof, for the verifier's own check of it.
        let gkr_checking = sp1_hypercube::prover::self_check_enabled().then(|| challenger.clone());
        let logup_gkr_proof = tracing::debug_span!("logup gkr proof").in_scope(|| {
            prove_logup_gkr::<GC, _>(
                shard_chips,
                self.all_interactions.clone(),
                traces,
                CudaLogUpGkrOptions {
                    recompute_first_layer: self.recompute_first_layer,
                    num_row_variables: self.max_log_row_count,
                },
                &mut challenger,
            )
        });
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "logup_gkr",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );
        if let Some(checking) = gkr_checking {
            // The heights the transcript observed (`poly_size`), as the verifier reads them from
            // the proof.
            let heights = traces
                .dense()
                .main_table_index
                .iter()
                .map(|(name, offset)| (name.clone(), offset.poly_size))
                .collect::<BTreeMap<_, _>>();
            let started = std::time::Instant::now();
            sp1_hypercube::prover::check_shard_interactions_with_heights::<
                GC,
                ShardContextImpl<GC, PC::C, PC::Air>,
            >(
                shard_chips,
                &heights,
                self.max_log_row_count as usize,
                &logup_gkr_proof,
                &public_values,
                checking,
                true,
            );
            tracing::debug!(
                target: "sp1_self_check",
                check = "gkr",
                micros = started.elapsed().as_micros() as u64,
                "shard self-check passed"
            );
        }
        sp1_hypercube::prover::stop_if_cancelled(cancel.as_ref());
        // The transcript before the zerocheck challenges.
        let zerocheck_checking =
            sp1_hypercube::prover::self_check_enabled().then(|| challenger.clone());
        // Get the challenge for batching constraints.
        let batching_challenge = challenger.sample_ext_element::<GC::EF>();
        // Get the challenge for batching the evaluations from the GKR proof.
        let gkr_opening_batch_challenge = challenger.sample_ext_element::<GC::EF>();

        // Generate the zerocheck proof via the DAG-native fused-kernel path.
        // The bytecode is compiled + uploaded once per machine at prover
        // construction (see `machine_bytecode`); `zerocheck` just selects
        // this shard's chips from it.
        #[cfg(target_os = "macos")]
        crate::metal_phases::begin("zerocheck");
        sp1_gpu_cudart::vram_reset_peak();
        let (shard_open_values, zerocheck_partial_sumcheck_proof) =
            tracing::debug_span!("zerocheck").in_scope(|| {
                zerocheck(
                    shard_chips,
                    &self.machine_bytecode,
                    traces,
                    batching_challenge,
                    gkr_opening_batch_challenge,
                    &logup_gkr_proof.logup_evaluations,
                    public_values.clone(),
                    &mut challenger,
                    self.max_log_row_count,
                )
            });
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "zerocheck",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );
        if let Some(checking) = zerocheck_checking {
            let started = std::time::Instant::now();
            sp1_hypercube::prover::check_shard_constraints::<
                GC,
                ShardContextImpl<GC, PC::C, PC::Air>,
            >(
                shard_chips,
                self.max_log_row_count as usize,
                sp1_hypercube::prover::ZerocheckClaims {
                    opened_values: &shard_open_values,
                    gkr_evaluations: &logup_gkr_proof.logup_evaluations,
                    zerocheck_proof: &zerocheck_partial_sumcheck_proof,
                },
                &public_values,
                checking,
                true,
            );
            tracing::debug!(
                target: "sp1_self_check",
                check = "zerocheck",
                micros = started.elapsed().as_micros() as u64,
                "shard self-check passed"
            );
        }
        sp1_hypercube::prover::stop_if_cancelled(cancel.as_ref());

        #[cfg(target_os = "macos")]
        crate::metal_phases::begin("evaluation_claims");
        // Get the evaluation point for the trace polynomials.
        let evaluation_point = zerocheck_partial_sumcheck_proof.point_and_eval.0.clone();
        let mut preprocessed_host: Vec<GC::EF> = Vec::new();
        let mut main_host: Vec<GC::EF> = Vec::new();
        let mut has_preprocessed = false;

        let alloc = self.backend.clone();

        for open_values in shard_open_values.chips.values() {
            let prep_local = &open_values.preprocessed.local;
            let main_local = &open_values.main.local;
            if !prep_local.is_empty() {
                has_preprocessed = true;
                preprocessed_host.extend_from_slice(prep_local);
            }
            main_host.extend_from_slice(main_local);
        }

        let main_evaluation_claims = MleEval::new(
            sp1_gpu_cudart::DeviceTensor::from_host(
                &MleEval::from(main_host).into_evaluations(),
                &alloc,
            )
            .unwrap()
            .into_inner(),
        );
        let preprocessed_evaluation_claims = has_preprocessed.then(|| {
            MleEval::new(
                sp1_gpu_cudart::DeviceTensor::from_host(
                    &MleEval::from(preprocessed_host).into_evaluations(),
                    &alloc,
                )
                .unwrap()
                .into_inner(),
            )
        });

        let round_evaluation_claims = preprocessed_evaluation_claims
            .into_iter()
            .chain(once(main_evaluation_claims))
            .collect::<Rounds<_>>();

        let round_prover_data =
            once(preprocessed_data).chain(once(&main_data)).collect::<Rounds<_>>();

        // Generate the evaluation proof (sync call).
        sp1_gpu_cudart::vram_reset_peak();
        let evaluation_proof = tracing::debug_span!("prove evaluation claims").in_scope(|| {
            self.prove_trusted_evaluations(
                evaluation_point,
                round_evaluation_claims,
                traces,
                round_prover_data,
                &mut challenger,
            )
            .unwrap()
        });
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_eval",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );

        let proof = ShardProof {
            main_commitment: main_commit,
            opened_values: shard_open_values,
            logup_gkr_proof,
            evaluation_proof,
            zerocheck_proof: zerocheck_partial_sumcheck_proof,
            public_values,
        };

        // #3 follow-on: per-shard VRAM telemetry. `current` reflects live
        // device bytes at this instant; `peak` is the high-water mark since
        // process start (or last `vram_reset_peak()`). The peak tells us the
        // single-shard prove budget — N>1 needs ~N× this to fit on the GPU.
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "prove_shard_with_data done"
        );

        // A proving key kept between proofs gives back the room its main traces took.
        drop(main_data);
        shared.release_main_traces(&mut trace_buffer);
        #[cfg(target_os = "macos")]
        crate::metal_phases::finish();

        (proof, permit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use slop_basefold::BasefoldVerifier;
    use slop_jagged::JaggedPcsVerifier;
    use slop_multilinear::MultilinearPcsChallenger;
    use slop_tensor::Tensor;
    use sp1_core_machine::io::SP1Stdin;
    use sp1_core_machine::riscv::RiscvAir;
    use sp1_gpu_cudart::run_in_place;
    use sp1_gpu_jagged_tracegen::test_utils::tracegen_setup::{
        self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT,
    };
    use sp1_gpu_jagged_tracegen::{full_tracegen, CORE_MAX_TRACE_SIZE};
    use sp1_gpu_merkle_tree::{CudaTcsProver, Poseidon2SP1Field16CudaProver};
    use sp1_gpu_utils::TestGC;
    use sp1_gpu_zerocheck::primitives::round_batch_evaluations;
    use sp1_hypercube::SP1InnerPcs;
    use sp1_primitives::fri_params::core_fri_config;

    pub struct TestProverComponentsImpl {}

    impl CudaShardProverComponents<TestGC> for TestProverComponentsImpl {
        type P = Poseidon2SP1Field16CudaProver;
        type Air = RiscvAir<Felt>;
        type C = SP1InnerPcs;
        type DeviceChallenger = sp1_gpu_challenger::DuplexChallenger<Felt, TaskScope>;
    }

    #[tokio::test]
    #[serial]
    async fn test_prove_trusted_evaluations() {
        let (machine, record, program) =
            tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()).await;
        run_in_place(|scope| async move {
            // *********** Generate traces using the host tracegen. ***********
            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = queue.pop().await.unwrap();
            let (_public_values, jagged_trace_data, _shard_chips, _permit) = full_tracegen(
                &machine,
                program.clone(),
                Arc::new(record),
                &buffer,
                CORE_MAX_TRACE_SIZE as usize,
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT,
                &scope,
                ProverSemaphore::new(1),
                true,
            )
            .await;

            let jagged_trace_data = Arc::new(jagged_trace_data);

            let verifier = BasefoldVerifier::<TestGC>::new(core_fri_config(), 2);

            let basefold_prover = FriCudaProver::<TestGC, _, Felt>::new(
                Poseidon2SP1Field16CudaProver::new(&scope),
                verifier.fri_config,
                LOG_STACKING_HEIGHT,
            );

            let mut all_interactions = BTreeMap::new();

            for chip in machine.chips().iter() {
                let host_interactions = Interactions::new(chip.sends(), chip.receives());
                let device_interactions = host_interactions.copy_to_device(&scope).unwrap();
                all_interactions.insert(chip.name().to_string(), Arc::new(device_interactions));
            }

            let num_workers = 1;
            let mut trace_buffers = Vec::with_capacity(num_workers);
            for _ in 0..num_workers {
                let buffer = PinnedBuffer::<Felt>::with_capacity(CORE_MAX_TRACE_SIZE as usize);
                trace_buffers.push(buffer);
            }

            let machine_bytecode = {
                let chip_set: BTreeSet<_> = machine.chips().iter().cloned().collect();
                Arc::new(upload_machine_bytecode(&chip_set, ChunkBudget::recommended(), &scope))
            };
            let shard_prover_inner: CudaShardProverInner<TestGC, TestProverComponentsImpl> =
                CudaShardProverInner {
                    trace_buffers: Arc::new(WorkerQueue::new(trace_buffers)),
                    all_interactions,
                    machine_bytecode,
                    max_log_row_count: CORE_MAX_LOG_ROW_COUNT,
                    basefold_prover,
                    max_trace_size: CORE_MAX_TRACE_SIZE as usize,
                    machine,
                    recompute_first_layer: false,
                    drop_ldes: false,
                    backend: scope.clone(),
                    trace_prefetcher: None,
                    prep_cache: None,
                    _marker: PhantomData,
                };
            let shard_prover = CudaShardProver { inner: Arc::new(shard_prover_inner) };

            let mut challenger = TestGC::default_challenger();

            let eval_point = challenger.sample_point(CORE_MAX_LOG_ROW_COUNT);

            // round_batch_evaluations is now sync and returns host evaluations
            let evaluation_claims =
                round_batch_evaluations(&eval_point, jagged_trace_data.as_ref());

            let (preprocessed_digest, preprocessed_prover_data) =
                shard_prover.inner.commit_multilinears(jagged_trace_data.as_ref(), true).unwrap();

            let (main_digest, main_prover_data) =
                shard_prover.inner.commit_multilinears(jagged_trace_data.as_ref(), false).unwrap();

            let prover_data = Rounds::from_iter([&preprocessed_prover_data, &main_prover_data]);

            // The evaluation_claims are already on host (CpuBackend) and split per chip.
            // Pack each round's per-chip evaluations into a single host buffer, then upload
            // once per round to the device.
            let mut new_evaluation_claims = Vec::new();
            for round_evals in evaluation_claims.iter() {
                let mut round_host: Vec<Ext> = Vec::new();
                for eval in round_evals.iter() {
                    round_host.extend_from_slice(eval.to_vec().as_slice());
                }
                let device_tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                    &MleEval::from(round_host).into_evaluations(),
                    &scope,
                )
                .unwrap();
                new_evaluation_claims.push(MleEval::new(device_tensor.into_inner()));
            }

            let mut prover_challenger = challenger.clone();
            let proof = shard_prover
                .inner
                .prove_trusted_evaluations(
                    eval_point.clone(),
                    new_evaluation_claims.into_iter().collect(),
                    jagged_trace_data.as_ref(),
                    prover_data,
                    &mut prover_challenger,
                )
                .unwrap();

            let jagged_verifier = JaggedPcsVerifier::<_, SP1InnerPcs>::new_from_basefold_params(
                core_fri_config(),
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT as usize,
                2,
            );

            // evaluation_claims are already on host, just extract the values
            let mut all_evaluations = Vec::new();
            for round_evals in evaluation_claims.iter() {
                let mut host_evals = Vec::new();
                for eval in round_evals.iter() {
                    // eval is already MleEval<Ext, CpuBackend>
                    host_evals.extend_from_slice(eval.evaluations().as_buffer().as_slice());
                }
                let buf = Buffer::from(host_evals);
                let mle_eval = MleEval::new(Tensor::from(buf));
                all_evaluations.push(mle_eval);
            }

            let mut verifier_challenger = challenger.clone();
            jagged_verifier
                .verify_trusted_evaluations(
                    &[preprocessed_digest, main_digest],
                    eval_point,
                    &all_evaluations,
                    &proof,
                    &mut verifier_challenger,
                )
                .unwrap();
        })
        .await;
    }
}
