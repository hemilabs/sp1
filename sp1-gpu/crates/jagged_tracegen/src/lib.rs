use core::pin::pin;
use itertools::Itertools;
use slop_alloc::mem::DeviceMemory;
use slop_futures::queue::{Worker, WorkerQueue};
use slop_tensor::{Dimensions, Tensor};
use sp1_core_machine::global::GLOBAL_OFFSET_POS_COPY;
use std::collections::{BTreeMap, BTreeSet};
use std::future::ready;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::join;
use tokio::sync::Mutex;
use tracing::{instrument, Instrument};

use futures::stream::FuturesUnordered;
use futures::StreamExt;
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use slop_air::BaseAir;
use slop_alloc::{Backend, Buffer, HasBackend, Slice};
use slop_challenger::IopCtx;
use slop_jagged::JaggedProverData;
use slop_multilinear::Mle;
use sp1_gpu_cudart::sys::kernels::{
    count_and_add_kernel, fill_buffer, generate_col_index, generate_start_indices,
    sum_to_trace_kernel,
};
use sp1_gpu_cudart::{args, DeviceBuffer, DeviceTensor, PinnedBuffer, TaskScope};
use sp1_gpu_tracegen::{CudaTracegenAir, PreprocessedPrep, StagedInput};
use sp1_hypercube::prover::{ProverPermit, ProverSemaphore};

use sp1_core_executor::ELEMENT_THRESHOLD;
use sp1_hypercube::{air::MachineAir, Machine};
use sp1_hypercube::{Chip, ChipStatistics, MachineRecord};

use sp1_gpu_basefold::CudaStackedPcsProverData;
use sp1_gpu_utils::{Felt, JaggedMle, JaggedTraceMle, TraceDenseData, TraceOffset};

pub mod test_utils;

// ------------- The following logic is mostly copied from crates/tracegen/src/lib.rs -------------
// TODO: is this a reasonable upper bound on number of columns per trace? ~16k
pub const MAX_COLS_PER_TRACE: usize = 1 << 14;
pub const CORE_MAX_TRACE_SIZE: u32 = (ELEMENT_THRESHOLD + (ELEMENT_THRESHOLD >> 1)) as u32;

/// Metal (docs/metal-port/PLAN.md E-W1b-10, I6): the host traces of a phase end at `end` felts of
/// the shard's pinned trace buffer of `buffer_len` felts. They are written through
/// `from_raw_parts_mut` with no bounds check, and on Metal the Global and recursion chips are
/// generated on the host (G0), into this buffer, at full width. Checked before anything is
/// written; a shard that does not fit panics here with its sizes instead of writing past the
/// buffer. The largest fraction used is kept for [`pinned_trace_buffer_high_water`]. Compiled for
/// macOS only (the Metal backend; a macOS build without it never fills a pinned buffer), so the
/// CUDA, HIP and SYCL paths are unchanged.
#[cfg(target_os = "macos")]
fn check_host_traces_fit(phase: &str, end: usize, buffer_len: usize) {
    assert!(
        end <= buffer_len,
        "the host {phase} traces need {end} felts but the pinned trace buffer holds {buffer_len} \
         felts (E-W1b-10): raise the trace buffer size or lower the element threshold"
    );
    note_high_water(&HOST_TRACES_HIGH_WATER, end, buffer_len);
}

/// The largest fractions of a pinned trace buffer seen, as `(used felts, buffer felts)`.
#[cfg(target_os = "macos")]
static HOST_TRACES_HIGH_WATER: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));
#[cfg(target_os = "macos")]
static STAGED_HIGH_WATER: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));
/// The largest end of the device dense buffer written by [`generate_jagged_traces`] (V0,
/// E-W2-8: the padded traces fill it, and past its end the slice bound panics).
#[cfg(target_os = "macos")]
static DEVICE_DENSE_HIGH_WATER: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));

/// Records `used` felts of a buffer of `buffer_len` felts in `hw` if that is the largest
/// fraction seen.
#[cfg(target_os = "macos")]
fn note_high_water(hw: &std::sync::Mutex<(usize, usize)>, used: usize, buffer_len: usize) {
    let mut hw = hw.lock().unwrap_or_else(|e| e.into_inner());
    // used / buffer_len > hw.0 / hw.1, without division.
    if hw.1 == 0 || (used as u128) * (hw.1 as u128) > (hw.0 as u128) * (buffer_len as u128) {
        *hw = (used, buffer_len);
    }
}

/// Metal (docs/metal-port/PLAN.md E-W2-8, V3): the {phase} traces, padded to the next multiple of
/// the stacking height, end at `end` felts of the device dense trace buffer of `buffer_len` felts
/// (its column index is half as long). [`generate_jagged_traces`] checks this before it writes
/// anything, so a shard whose padded traces do not fit panics here with its sizes, not later in a
/// slice bound. The trace buffers are sized for the worst shard the executor cuts at the tier's
/// threshold (`metal_tier::metal_core_trace_buffer_len` in sp1-gpu-prover), so this is the
/// safety net. macOS only, like [`check_host_traces_fit`].
#[cfg(target_os = "macos")]
fn check_device_dense_fits(phase: &str, end: usize, buffer_len: usize) {
    assert!(
        end <= buffer_len,
        "the {phase} traces padded to the stacking height need {end} felts but the device dense \
         trace buffer holds {buffer_len} felts (E-W2-8): raise the trace buffer size or lower the \
         element threshold"
    );
}

/// Records the end of the device inputs staged past the host traces ([`InputStager`], which
/// never stages past the buffer: an input that does not fit is uploaded from where it is).
#[cfg(target_os = "macos")]
fn note_pinned_trace_buffer_use(used: usize, buffer_len: usize) {
    note_high_water(&STAGED_HIGH_WATER, used, buffer_len);
}

/// The use of a shard's pinned trace buffer (E-W1b-10), as `(used felts, buffer felts)`.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PinnedTraceBufferUse {
    /// The largest end of a phase's host traces (checked by [`check_host_traces_fit`]).
    pub host_traces: (usize, usize),
    /// The largest end of the staged device inputs past them (bounded by the stager).
    pub staged: (usize, usize),
    /// The largest end of the device dense buffer after the final padding (V0, E-W2-8), as
    /// `(used felts, dense buffer felts)`.
    pub device_dense: (usize, usize),
}

/// Metal (E-W1b-10): the largest use of a shard's pinned trace buffer seen by this process. All
/// zero before the first tracegen. macOS only.
#[cfg(target_os = "macos")]
pub fn pinned_trace_buffer_high_water() -> PinnedTraceBufferUse {
    let read = |m: &std::sync::Mutex<(usize, usize)>| *m.lock().unwrap_or_else(|e| e.into_inner());
    PinnedTraceBufferUse {
        host_traces: read(&HOST_TRACES_HIGH_WATER),
        staged: read(&STAGED_HIGH_WATER),
        device_dense: read(&DEVICE_DENSE_HIGH_WATER),
    }
}

/// The output of the host phase of the tracegen.
pub struct HostPhaseTracegen<A> {
    /// Which airs need to be generated on device.
    pub device_airs: Vec<Arc<A>>,
    /// The real traces generated in the host phase.
    pub host_traces: futures::channel::mpsc::UnboundedReceiver<(String, usize, usize, usize)>,
    /// Host-side preparation for each of `device_airs` (preprocessed phase only; empty for main),
    /// computed before the prover permit is taken.
    pub device_preps: Vec<Option<PreprocessedPrep>>,
    /// Pinned copy of the input of each of `device_airs`, if staged (see [`InputStager`]).
    pub device_staged: Vec<Option<StagedInput>>,
    /// Signals that the packed inputs among `device_staged` are written (they are packed by rayon
    /// jobs, see [`CudaTracegenAir::pack_main_device_input`]).
    pub device_staged_ready: Vec<futures::channel::oneshot::Receiver<()>>,
}

/// Whether device-tracegen inputs are staged in pinned memory (`SP1_GPU_STAGE_INPUTS=0` turns it
/// off, as an A/B switch).
fn stage_inputs() -> bool {
    static STAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("SP1_GPU_STAGE_INPUTS").map(|v| v != "0").unwrap_or(true))
}

/// Copies the inputs of the device-generated traces (recursion events and instructions, core
/// global interaction events) into the unused tail of the shard's pinned trace buffer, before the
/// prover permit is taken.
///
/// Uploaded from pageable memory, these inputs (about 6 GB per rsp proof) went through the
/// driver's bounce buffer at about 3 GB/s, each copy blocking its tokio worker until the stream
/// had drained up to it. From pinned memory the upload is an asynchronous DMA at full PCIe speed.
/// The trace buffer is held until the shard's prove (or setup) is done with the stream, as it
/// already must be for the host traces in it, so the staged copies outlive their uploads.
struct InputStager {
    base: usize,
    /// End of the used part of the buffer, in bytes.
    end: usize,
    /// Capacity of the buffer, in bytes.
    capacity: usize,
    staged_bytes: usize,
    unstaged_bytes: usize,
}

impl InputStager {
    /// Alignment of each staged input, in bytes.
    const ALIGN: usize = 64;

    /// A stager for the part of the buffer at `buffer_ptr` (`buffer_len` felts) past `start` felts.
    fn new(buffer_ptr: usize, buffer_len: usize, start: usize) -> Self {
        let size = std::mem::size_of::<Felt>();
        Self {
            base: buffer_ptr,
            end: start * size,
            capacity: buffer_len * size,
            staged_bytes: 0,
            unstaged_bytes: 0,
        }
    }

    /// Copies `input` into the buffer, or returns `None` if it does not fit (it is then uploaded
    /// from where it is).
    fn stage(&mut self, input: Option<&[MaybeUninit<u8>]>) -> Option<StagedInput> {
        let input = input.filter(|input| !input.is_empty() && stage_inputs())?;
        let start = self.end.next_multiple_of(Self::ALIGN);
        if start + input.len() > self.capacity {
            self.unstaged_bytes += input.len();
            return None;
        }
        let dst = (self.base + start) as *mut u8;
        // SAFETY: `[start, start + len)` is inside the buffer and past everything else written to
        // it (host traces and earlier inputs).
        unsafe { std::ptr::copy_nonoverlapping(input.as_ptr().cast(), dst, input.len()) };
        self.end = start + input.len();
        self.staged_bytes += input.len();
        // SAFETY: the buffer is pinned and outlives the upload (see the type docs).
        Some(unsafe { StagedInput::new(dst, input.len()) })
    }

    /// Reserves `len` bytes of the buffer for an input written later, or returns `None` if they
    /// do not fit (the input is then packed and uploaded by its device tracegen).
    fn reserve(&mut self, len: usize) -> Option<StagedInput> {
        if len == 0 || !stage_inputs() {
            return None;
        }
        let start = self.end.next_multiple_of(Self::ALIGN);
        if start + len > self.capacity {
            self.unstaged_bytes += len;
            return None;
        }
        self.end = start + len;
        self.staged_bytes += len;
        // SAFETY: the buffer is pinned and outlives the upload (see the type docs); the reserved
        // bytes are written before the upload (`device_staged_ready`).
        Some(unsafe { StagedInput::new((self.base + start) as *const u8, len) })
    }

    /// End of the used part of the buffer, in felts.
    fn end_felts(&self) -> usize {
        self.end.div_ceil(std::mem::size_of::<Felt>())
    }

    fn log(&self, phase: &str) {
        tracing::debug!(
            phase,
            staged_bytes = self.staged_bytes,
            unstaged_bytes = self.unstaged_bytes,
            "staged device tracegen inputs"
        );
    }
}

/// Stages the preprocessed inputs of `phase` into the buffer past `start` felts.
async fn stage_preprocessed_inputs<A: CudaTracegenAir<Felt>>(
    phase: HostPhaseTracegen<A>,
    buffer_ptr: usize,
    buffer_len: usize,
    start: usize,
) -> HostPhaseTracegen<A> {
    if !stage_inputs() {
        return phase;
    }
    tokio::task::spawn_blocking(move || {
        let mut phase = phase;
        let mut stager = InputStager::new(buffer_ptr, buffer_len, start);
        phase.device_staged = phase
            .device_airs
            .iter()
            .zip_eq(phase.device_preps.iter())
            .map(|(air, prep)| {
                stager.stage(prep.as_ref().and_then(|prep| air.preprocessed_device_input(prep)))
            })
            .collect();
        stager.log("preprocessed");
        #[cfg(target_os = "macos")]
        note_pinned_trace_buffer_use(stager.end_felts(), buffer_len);
        phase
    })
    .await
    .unwrap()
}

/// Information about the traces generated in the host phase.
pub struct HostPhaseShapeInfo<A> {
    /// The traces generated in the host phase.
    pub traces_by_name: BTreeMap<String, Trace<TaskScope>>,
    /// The set of chips we need to generate traces for.
    pub chip_set: BTreeSet<Chip<Felt, A>>,
    /// The total number of elements of the host traces.
    pub host_traces_len: usize,
}

/// Traces generated
pub enum Trace<B: Backend = TaskScope> {
    // Real trace
    Real(RealTrace<B>),
    // Number of columns
    Padding(usize),
}

/// The data of a real trace.
pub enum RealTrace<B: Backend = TaskScope> {
    /// Column-major, as an MLE (`[width, height]`).
    ColumnMajor(Mle<Felt, B>),
    /// Uploaded from the host in its row-major `[height, width]` layout. It is transposed
    /// straight into its slot of the jagged dense buffer, instead of into a temporary
    /// column-major copy that is then copied there.
    RowMajor(Tensor<Felt, B>),
}

impl<B: Backend> From<Mle<Felt, B>> for RealTrace<B> {
    fn from(mle: Mle<Felt, B>) -> Self {
        RealTrace::ColumnMajor(mle)
    }
}

impl RealTrace<TaskScope> {
    pub fn num_rows(&self) -> usize {
        match self {
            RealTrace::ColumnMajor(mle) => mle.num_non_zero_entries(),
            RealTrace::RowMajor(rows) => rows.sizes()[0],
        }
    }

    pub fn num_cols(&self) -> usize {
        match self {
            RealTrace::ColumnMajor(mle) => mle.num_polynomials(),
            RealTrace::RowMajor(rows) => rows.sizes()[1],
        }
    }
}

impl Trace<TaskScope> {
    pub fn num_real_entries(&self) -> usize {
        match self {
            Trace::Real(trace) => trace.num_rows(),
            Trace::Padding(_) => 0,
        }
    }
}

/// `SP1_GPU_TRACE_TRANSPOSE_INTO_DENSE=0` keeps the host traces' temporary column-major copy
/// (A/B switch).
fn transpose_into_dense() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SP1_GPU_TRACE_TRANSPOSE_INTO_DENSE").map(|v| v != "0").unwrap_or(true)
    })
}

/// A host trace uploaded in row-major layout, as a [`Trace`].
fn host_trace(storage: Buffer<Felt, TaskScope>, height: usize, width: usize) -> Trace<TaskScope> {
    let dims: Dimensions = [height, width].try_into().unwrap();
    let tensor = Tensor { storage, dimensions: dims };
    Trace::Real(if transpose_into_dense() {
        RealTrace::RowMajor(tensor)
    } else {
        Mle::new(DeviceTensor::from_raw(tensor).transpose().into_inner()).into()
    })
}

/// A host trace waiting in the pinned buffer: (chip name, start pointer, height, width).
type HostTraceRef = (String, usize, usize, usize);

/// Uploads a shard's host traces before it gets the prover, while the GPU proves the shard ahead
/// of it.
///
/// Without it, a shard's host traces are copied to the device after it takes the prover permit,
/// and the copies are ordered after the work on the prover's stream, so the GPU runs no kernels
/// during them (about 60 ms per rsp core shard, 2.4 s per rsp proof). Here the next shard's
/// traces are uploaded on a separate stream as they are generated, into their own device
/// buffers, and the prover's stream only waits for those uploads when it takes them over.
///
/// One shard uploads at a time, and the next one starts once this one's traces are in place, so
/// the extra device memory is at most one shard's host traces. The prefetch is skipped for a
/// shard whose host traces exceed `SP1_GPU_TRACE_PREFETCH_MIB` (default 4096 off Windows on CUDA
/// cards with more than 24 GiB and HIP cards of 64 GiB or more, else 0; `0` disables the
/// prefetch). On Windows CUDA it spilled
/// too: on an RTX 5090 most proofs of a 1.44B-cycle program took 35-69 s instead of ~8.7 s, the
/// memory pool's reserve (outside this limit) pushing the card past its memory, and with it
/// 144M-cycle proofs were no faster. It is off by default on SYCL and smaller HIP cards:
/// their device memory caches hold freed blocks this limit doesn't see, and on an Arc Pro B70
/// (32 GB, Windows) a third of compressed proofs then spilled to shared system memory (4.3 s ->
/// 10-26 s), with an occasional device loss, while proofs that didn't spill were no faster than
/// without the prefetch. On an MI300X (192 GB, Linux), core proofs were 2.9% faster with it.
/// The uploads also only use memory the prover
/// does not: they keep the live device memory `SP1_GPU_TRACE_PREFETCH_HEADROOM_MIB` (default
/// 1536) below what the process can use (on an otherwise idle 32 GiB card, the pool's peak then
/// stays where it was without them), and are dropped when the prover needs that memory (see
/// [`sp1_gpu_cudart::StagedUpload`]). A trace not uploaded or dropped is copied after the
/// permit, as before.
pub struct TracePrefetcher {
    stream: sp1_gpu_cudart::UploadStream,
    slot: Arc<tokio::sync::Semaphore>,
    max_bytes: usize,
}

impl TracePrefetcher {
    /// Returns `None` if the prefetch is disabled.
    pub fn new() -> Option<Self> {
        const MIB: usize = 1 << 20;
        let env_mib = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok());
        let (_, total) = sp1_gpu_cudart::cuda_memory_info().ok()?;
        let large = match sp1_gpu_cudart::sys::BACKEND {
            "cuda" => total > 24 << 30,
            "hip" => total >= 64 << 30,
            // Metal arm (docs/metal-port/PLAN.md H3, 2.2, PAR8): off by default. Host and device
            // memory are one pool, so the prefetch is a second copy of up to 4 GiB of traces in
            // the working set rather than an overlapped transfer; `SP1_GPU_TRACE_PREFETCH_MIB`
            // still turns it on.
            "metal" => false,
            _ => false,
        };
        let default_mib = if large && !cfg!(windows) { 4096 } else { 0 };
        let max_mib = env_mib("SP1_GPU_TRACE_PREFETCH_MIB").unwrap_or(default_mib);
        if max_mib == 0 {
            return None;
        }
        // The memory this process can use (with HIP's arena, the arena's).
        let usable = sp1_gpu_cudart::usable_device_memory().ok()?;
        let headroom = env_mib("SP1_GPU_TRACE_PREFETCH_HEADROOM_MIB").unwrap_or(1536) * MIB;
        let limit = usable.saturating_sub(headroom as u64);
        tracing::debug!(limit_mib = limit >> 20, "trace prefetch enabled");
        Some(Self {
            stream: sp1_gpu_cudart::UploadStream::create(limit).ok()?,
            slot: Arc::new(tokio::sync::Semaphore::new(1)),
            max_bytes: max_mib * MIB,
        })
    }

    /// Whether a shard whose host traces have `host_traces_len` elements is prefetched.
    fn accepts(&self, host_traces_len: usize) -> bool {
        host_traces_len * std::mem::size_of::<Felt>() <= self.max_bytes
    }

    /// Waits for the prefetch slot, then uploads the shard's host traces as they are generated.
    /// The slot is released when the returned permit is dropped.
    ///
    /// The packed inputs of the device tracegens (`packed_inputs`, written once `ready`) go first.
    async fn prefetch(
        &self,
        host_traces: impl futures::Stream<Item = HostTraceRef>,
        packed_inputs: Vec<Option<StagedInput>>,
        ready: Vec<futures::channel::oneshot::Receiver<()>>,
    ) -> (PrefetchedTraces, tokio::sync::OwnedSemaphorePermit) {
        let slot = self.slot.clone().acquire_owned().await.unwrap();
        for ready in ready {
            ready.await.expect("packing a device tracegen input failed");
        }
        let inputs = packed_inputs
            .into_iter()
            .map(|input| {
                // Packed inputs are whole 8-byte words (`CudaTracegenAir::pack_main_device_input`).
                let input = input.filter(|input| input.len() % 8 == 0)?;
                // SAFETY: the input lives in the shard's pinned buffer, which the shard holds until
                // its proof is done, after the upload.
                unsafe { self.stream.upload(input.as_ptr() as *const u64, input.len() / 8) }
            })
            .collect();
        let mut prefetched = PrefetchedTraces { uploads: Vec::new(), rest: Vec::new(), inputs };
        let mut host_traces = pin!(host_traces);
        while let Some(host_trace_ref) = host_traces.next().await {
            let (_, ptr, height, width) = host_trace_ref;
            // SAFETY: the trace lives in the shard's pinned buffer, which the shard holds until
            // its proof is done, after the upload.
            match unsafe { self.stream.upload(ptr as *const Felt, height * width) } {
                Some(upload) => prefetched.uploads.push((host_trace_ref, upload)),
                None => prefetched.rest.push(host_trace_ref),
            }
        }
        (prefetched, slot)
    }
}

/// Host traces uploaded by a [`TracePrefetcher`].
struct PrefetchedTraces {
    uploads: Vec<(HostTraceRef, Arc<sp1_gpu_cudart::StagedUpload>)>,
    /// The traces that could not be uploaded.
    rest: Vec<HostTraceRef>,
    /// The uploads of the device tracegens' packed inputs, by device chip.
    inputs: Vec<Option<Arc<sp1_gpu_cudart::StagedUpload>>>,
}

impl PrefetchedTraces {
    /// Hands the uploaded traces over to the prover's stream. Returns them and the traces still
    /// to copy (those not uploaded, or whose upload was reclaimed).
    fn into_traces(self, backend: &TaskScope) -> (Vec<(String, Trace)>, Vec<HostTraceRef>) {
        let mut uploaded = Vec::new();
        let mut rest = self.rest;
        assert!(self.inputs.is_empty(), "take the packed inputs first");
        for (host_trace_ref, upload) in self.uploads {
            match upload.take::<Felt>(backend).unwrap() {
                Some(storage) => {
                    let (name, _, height, width) = host_trace_ref;
                    uploaded.push((name, host_trace(storage, height, width)));
                }
                None => rest.push(host_trace_ref),
            }
        }
        (uploaded, rest)
    }
}

/// Read-only data shared across all concurrent shards using this proving key:
/// the preprocessed PCS commitment and the derived per-table heights.
///
/// Split out of `CudaShardProverData` so the *mutable* per-shard trace MLE
/// buffer can live in a pool while the (large, read-only) PCS data stays a
/// single shared `Arc` — see #3 in `sp1-gpu/docs/5090_optimization_plan.md`.
pub struct CudaShardProverShared<GC: IopCtx, Air: MachineAir<GC::F>> {
    /// The pcs data for the preprocessed traces.
    pub preprocessed_data: JaggedProverData<GC, CudaStackedPcsProverData<GC>>,
    /// Preprocessed table heights (derived once from any trace buffer; all
    /// pool buffers share identical preprocessed slots).
    pub preprocessed_table_heights: BTreeMap<String, usize>,
    /// The dense capacity a proof needs: the preprocessed traces plus room for the main ones.
    full_trace_size: usize,
    /// Whether this is a proving key kept between proofs, whose trace buffers then hold only the
    /// preprocessed traces while in the pool (see `CudaShardProverData::make_persistent`).
    persistent: bool,
    phantom: PhantomData<Air>,
}

impl<GC: IopCtx, Air: MachineAir<GC::F>> CudaShardProverShared<GC, Air> {
    /// Before a proof: a persistent key's trace buffer back at full size, the preprocessed traces
    /// at its start.
    pub fn grow_for_main(&self, traces: &mut JaggedTraceMle<Felt, TaskScope>) {
        if !self.persistent {
            return;
        }
        let full = self.full_trace_size;
        let JaggedMle { dense_data, col_index, .. } = &mut **traces;
        if dense_data.dense.capacity() >= full {
            return;
        }
        let pre = dense_data.preprocessed_offset;
        let backend = dense_data.dense.backend().clone();
        let mut dense = Buffer::with_capacity_in(full, backend.clone());
        dense.extend_from_device_slice(&dense_data.dense[..pre]).unwrap();
        let mut cols = Buffer::with_capacity_in(full >> 1, backend);
        cols.extend_from_device_slice(&col_index[..pre >> 1]).unwrap();
        dense_data.dense = dense;
        *col_index = cols;
    }

    /// After a proof: a persistent key's trace buffer drops its main traces and the room for them.
    pub fn release_main_traces(&self, traces: &mut JaggedTraceMle<Felt, TaskScope>) {
        if self.persistent {
            shrink_to_preprocessed(traces);
        }
    }

    /// A copy without the preprocessed codeword, which basefold then encodes again from the
    /// traces when it opens them. The Merkle tree is copied on the device.
    pub fn without_codeword(&self) -> Self {
        let mut preprocessed_data = self.preprocessed_data.clone();
        preprocessed_data.pcs_prover_data.codeword_mle = None;
        Self {
            preprocessed_data,
            preprocessed_table_heights: self.preprocessed_table_heights.clone(),
            full_trace_size: self.full_trace_size,
            persistent: self.persistent,
            phantom: PhantomData,
        }
    }
}

/// A trace buffer reduced to its preprocessed traces.
fn shrink_to_preprocessed(traces: &mut JaggedTraceMle<Felt, TaskScope>) {
    let JaggedMle { dense_data, col_index, .. } = &mut **traces;
    let pre = dense_data.preprocessed_offset;
    if dense_data.dense.capacity() == pre {
        return;
    }
    let backend = dense_data.dense.backend().clone();
    let mut dense = Buffer::with_capacity_in(pre, backend.clone());
    dense.extend_from_device_slice(&dense_data.dense[..pre]).unwrap();
    let mut cols = Buffer::with_capacity_in(pre >> 1, backend);
    cols.extend_from_device_slice(&col_index[..pre >> 1]).unwrap();
    dense_data.dense = dense;
    *col_index = cols;
    dense_data.main_table_index.clear();
    dense_data.main_padding = 0;
}

pub struct CudaShardProverData<GC: IopCtx, Air: MachineAir<GC::F>> {
    /// Read-only PCS data + metadata, shared across all concurrent shards.
    pub shared: Arc<CudaShardProverShared<GC, Air>>,
    /// Pool of N trace MLE buffers — one per concurrent in-flight shard.
    /// Each buffer is pre-initialised with the preprocessed slots; per-shard
    /// `main_tracegen` pops a buffer, writes its main slots, and on drop the
    /// buffer is returned to the pool. N=1 preserves the original
    /// single-buffer behaviour byte-identically.
    pub trace_buffer_pool: Arc<WorkerQueue<JaggedTraceMle<Felt, TaskScope>>>,
}

impl<GC: IopCtx, Air: MachineAir<GC::F>> CudaShardProverData<GC, Air> {
    pub fn new(
        trace_buffers: Vec<JaggedTraceMle<Felt, TaskScope>>,
        preprocessed_data: JaggedProverData<GC, CudaStackedPcsProverData<GC>>,
    ) -> Self {
        assert!(
            !trace_buffers.is_empty(),
            "CudaShardProverData::new requires a non-empty trace buffer pool"
        );
        // Derive table heights from the first buffer; all pool buffers were
        // initialised with the same preprocessed slots, so any will do.
        let preprocessed_table_heights = trace_buffers[0]
            .dense()
            .preprocessed_table_index
            .iter()
            .map(|(name, offset)| (name.clone(), offset.poly_size))
            .collect();
        let full_trace_size = trace_buffers[0].dense().dense.capacity();
        let shared = Arc::new(CudaShardProverShared {
            preprocessed_data,
            preprocessed_table_heights,
            full_trace_size,
            persistent: false,
            phantom: PhantomData,
        });
        let trace_buffer_pool = Arc::new(WorkerQueue::new(trace_buffers));
        Self { shared, trace_buffer_pool }
    }

    /// Data for `trace_buffers`, whose preprocessed slots hold the traces `shared` commits to.
    pub fn from_shared(
        shared: Arc<CudaShardProverShared<GC, Air>>,
        trace_buffers: Vec<JaggedTraceMle<Felt, TaskScope>>,
    ) -> Self {
        assert!(!trace_buffers.is_empty(), "CudaShardProverData requires a trace buffer");
        Self { shared, trace_buffer_pool: Arc::new(WorkerQueue::new(trace_buffers)) }
    }

    pub fn preprocessed_table_heights(&self) -> &BTreeMap<String, usize> {
        &self.shared.preprocessed_table_heights
    }

    /// Makes this a key kept between proofs: its trace buffers shrink to the preprocessed traces
    /// now and after each proof, and grow back to full size for the next.
    ///
    /// The full-size buffers are the bulk of a key's device memory (a recursion key's are 2^27
    /// elements plus a column index, about 768 MiB), and several keys stay alive at once: without
    /// this the recursion keys alone held several GB from startup, which on a 16 GB card under
    /// Windows' video memory budget pushed proving into shared system memory.
    pub fn make_persistent(&mut self) {
        Arc::get_mut(&mut self.shared)
            .expect("a new key's shared data is not shared yet")
            .persistent = true;
        let mut buffers = Vec::new();
        while let Ok(buffer) = self.trace_buffer_pool.clone().try_pop() {
            buffers.push(buffer);
        }
        for buffer in &mut buffers {
            shrink_to_preprocessed(buffer);
        }
    }
}

fn fill_buf(dst: *mut u32, val: u32, len: usize, max_log_row_count: u32, backend: &TaskScope) {
    let args = args!(dst, val, max_log_row_count, len);
    const BLOCK_DIM: usize = 256;
    let grid_dim = len.div_ceil(BLOCK_DIM);

    unsafe {
        backend.launch_kernel(fill_buffer(), grid_dim, BLOCK_DIM, &args, 0).unwrap();
    }
}

fn count_and_add(dst: *mut u32, src: *const Felt, len: usize, backend: &TaskScope) {
    let args = args!(dst, src, len);
    const BLOCK_DIM: usize = 16;
    const NUM_BINS: usize = 256;
    let grid_dim: usize = 1024;

    let shared_mem = NUM_BINS * std::mem::size_of::<u32>() * BLOCK_DIM;

    unsafe {
        backend
            .launch_kernel(count_and_add_kernel(), grid_dim, BLOCK_DIM, &args, shared_mem)
            .unwrap();
    }
}

fn sum_to_trace(dst: *mut Felt, src: *const u32, backend: &TaskScope) {
    let args = args!(dst, src);
    const BLOCK_DIM: usize = 128;
    let grid_dim: usize = 32;

    unsafe {
        backend.launch_kernel(sum_to_trace_kernel(), grid_dim, BLOCK_DIM, &args, 0).unwrap();
    }
}

/// Sets up the jagged traces. TODO: can use fewer arguments by packing the mutable stuff into TraceDenseData.
///
/// Returns the final offset, the final number of columns, the amount of padding, and the table index.
/// dense_data, col_index, etc. are preallocated and filled in during this function
#[allow(clippy::too_many_arguments)]
#[instrument(skip_all, level = "debug")]
async fn generate_jagged_traces(
    dense_data: &mut Buffer<Felt, TaskScope>,
    col_index: &mut Buffer<u32, TaskScope>,
    start_indices: &mut Buffer<u32, TaskScope>,
    column_heights: &mut Vec<u32>,
    traces: BTreeMap<String, Trace>,
    initial_offset: usize,
    initial_cols: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
) -> (usize, usize, usize, usize, BTreeMap<String, TraceOffset>) {
    // Returns (final_offset, final_cols, padding_size_elements,
    // padding_col_count, table_index). `padding_col_count` is the number of
    // padding *columns* the "final padding" closure appended (always ≥ 1);
    // both callers (prep and main phases) propagate it into
    // `TraceDenseData.{prep,main}_padding_col_count` so downstream consumers
    // don't have to guess.
    let mut offset = initial_offset;
    let mut cols_so_far = initial_cols;
    let mut table_index = BTreeMap::new();
    let backend = dense_data.backend().clone();
    column_heights.truncate(initial_cols);

    // Maps chip name -> (dense range, col index range, start indices range)
    let mut trace_offsets = BTreeMap::new();

    // First, get the offsets for each trace.
    for (name, trace) in traces.iter() {
        match trace {
            Trace::Real(trace) => {
                let trace_num_rows = trace.num_rows();
                let trace_num_cols = trace.num_cols();
                let trace_size = trace_num_rows * trace_num_cols;

                let dense_range = offset..offset + trace_size;
                let col_index_range = offset >> 1..((offset + trace_size) >> 1);
                let start_indices_range = cols_so_far..cols_so_far + trace_num_cols;

                trace_offsets.insert(
                    name.clone(),
                    (dense_range.clone(), col_index_range, start_indices_range),
                );

                let current_column_heights = vec![(trace_num_rows >> 1) as u32; trace_num_cols];
                column_heights.extend_from_slice(&current_column_heights);

                table_index.insert(
                    name.clone(),
                    TraceOffset {
                        dense_offset: dense_range,
                        poly_size: trace_num_rows,
                        num_polys: trace_num_cols,
                    },
                );
                offset += trace_size;
                cols_so_far += trace_num_cols;
            }
            Trace::Padding(padding_cols) => {
                column_heights.extend_from_slice(&vec![0; *padding_cols]);
                table_index.insert(
                    name.clone(),
                    TraceOffset {
                        dense_offset: offset..offset,
                        poly_size: 0,
                        num_polys: *padding_cols,
                    },
                );
                trace_offsets.insert(
                    name.clone(),
                    (
                        usize::MAX..usize::MAX,
                        usize::MAX..usize::MAX,
                        cols_so_far..cols_so_far + *padding_cols,
                    ),
                );
                cols_so_far += *padding_cols;
            }
        }
    }
    // Metal (E-W2-8, V3): the padded end must fit the device dense buffer before anything is
    // written (the final padding below ends at the next multiple of the stacking height).
    #[cfg(target_os = "macos")]
    check_device_dense_fits(
        if initial_offset == 0 { "preprocessed" } else { "main" },
        offset.next_multiple_of(1 << log_stacking_height),
        dense_data.len(),
    );
    offset = initial_offset;
    cols_so_far = initial_cols;

    for (name, trace) in traces.into_iter() {
        let (dense_range, col_index_range, start_indices_range) = trace_offsets.get(&name).unwrap();
        match trace {
            Trace::Real(trace) => {
                let trace_num_rows = trace.num_rows();
                let trace_num_cols = trace.num_cols();
                let trace_size = trace_num_rows * trace_num_cols;

                tracing::trace_span!("dense buffer copy", chip = %name).in_scope(|| {
                    let dst_slice: &mut Slice<_, _> = &mut dense_data[dense_range.clone()];
                    match trace {
                        RealTrace::ColumnMajor(mle) => {
                            let src_slice: &Slice<_, _> = &mle.guts().as_buffer()[..];
                            assert_eq!(trace_size, src_slice.len());
                            unsafe {
                                dst_slice.copy_from_slice(src_slice, &backend).unwrap();
                            }
                        }
                        // Into the column-major layout of a `RealTrace::ColumnMajor` MLE.
                        RealTrace::RowMajor(rows) => unsafe {
                            DeviceTensor::from_raw(rows).transpose_into_ptr(dst_slice.as_mut_ptr());
                        },
                    }
                });

                tracing::trace_span!("col index gen", chip = %name).in_scope(|| unsafe {
                    let args = args!(
                        col_index.as_mut_ptr().add(col_index_range.start),
                        cols_so_far as u32,
                        trace_num_cols,
                        trace_num_rows
                    );
                    const BLOCK_SIZE: usize = 256;
                    let grid_dim = ((trace_num_cols * trace_num_rows) >> 1).div_ceil(BLOCK_SIZE);
                    backend
                        .launch_kernel(generate_col_index(), grid_dim, BLOCK_SIZE, &args, 0)
                        .unwrap();
                });

                tracing::trace_span!("start indices gen", chip = %name).in_scope(|| unsafe {
                    let args = args!(
                        start_indices.as_mut_ptr().add(start_indices_range.start),
                        offset,
                        trace_num_cols,
                        trace_num_rows
                    );
                    const BLOCK_SIZE: usize = 256;
                    let grid_dim = trace_num_cols.div_ceil(BLOCK_SIZE);
                    backend
                        .launch_kernel(generate_start_indices(), grid_dim, BLOCK_SIZE, &args, 0)
                        .unwrap();
                });

                offset += trace_size;
                cols_so_far += trace_num_cols;
            }
            Trace::Padding(padding_cols) => {
                // Don't touch the dense data. This trace isn't real.
                // We just need to add some dummy values to start_indices.

                tracing::trace_span!("padding start indices gen and copy", chip = %name, padding_cols = %padding_cols).in_scope(
                    || unsafe {
                        fill_buf(start_indices.as_mut_ptr().add(start_indices_range.start), (offset >> 1) as u32, padding_cols, max_log_row_count, &backend);
                    },
                );

                cols_so_far += padding_cols;
            }
        }
    }

    let result = tracing::trace_span!("final padding").in_scope(|| {
        // Now, pad the dense data with 0's to the next multiple of 2^log_stacking_height.
        let next_multiple = offset.next_multiple_of(1 << log_stacking_height);
        let num_added_vals = next_multiple - offset;
        let num_added_cols = num_added_vals.div_ceil(1 << max_log_row_count).max(1);
        let remainder = num_added_vals % (1 << max_log_row_count);
        if next_multiple == offset {
            tracing::warn!("Perfect multiple of 2^{}", log_stacking_height);
            // commit_multilinears always creates at least one padding column via .max(1).
            // Write two identical start indices for the phantom 0-height padding column
            // so that start_indices stays in sync with row_counts/column_counts.
            let end_idx = [(offset >> 1) as u32, (offset >> 1) as u32];
            unsafe {
                backend
                    .copy_nonoverlapping(
                        end_idx.as_ptr() as *const u8,
                        start_indices.as_mut_ptr().add(cols_so_far) as *mut u8,
                        std::mem::size_of::<u32>() * 2,
                        slop_alloc::mem::CopyDirection::HostToDevice,
                    )
                    .unwrap();
            }
            column_heights.push(0);
            cols_so_far += 1;
            return (next_multiple, cols_so_far, 0, 1, table_index);
        }
        let dst_dense_slice = &mut dense_data[offset..next_multiple];
        let dst_col_idx_slice = &mut col_index[offset >> 1..(next_multiple >> 1)];
        let dst_start_idx_slice = &mut start_indices[cols_so_far..cols_so_far + 1 + num_added_cols];

        unsafe {
            backend
                .write_bytes(
                    dst_dense_slice.as_mut_ptr() as *mut u8,
                    0u8,
                    (next_multiple - offset) * size_of::<Felt>(),
                )
                .unwrap();
        }

        fill_buf(
            dst_col_idx_slice.as_mut_ptr(),
            cols_so_far as u32,
            (next_multiple - offset) >> 1,
            max_log_row_count,
            &backend,
        );

        let mut start_idx_vec = vec![(offset >> 1) as u32];

        for i in 0..num_added_cols - 1 {
            start_idx_vec
                .push((offset >> 1) as u32 + ((i + 1) * (1 << (max_log_row_count - 1))) as u32);
        }

        start_idx_vec.push((next_multiple >> 1) as u32);

        let start_idx_buf = Buffer::from(start_idx_vec);
        let start_idx = DeviceBuffer::from_host(&start_idx_buf, &backend).unwrap().into_inner();

        unsafe {
            dst_start_idx_slice.copy_from_slice(&start_idx[..], &backend).unwrap();
        }

        column_heights
            .extend((0..num_added_cols - 1).map(|_| (1 << (max_log_row_count - 1)) as u32));
        column_heights.push((remainder >> 1) as u32);
        cols_so_far += num_added_cols;
        (next_multiple, cols_so_far, next_multiple - offset, num_added_cols, table_index)
    });

    // Metal (docs/metal-port/PLAN.md E-W2-8, V0): record how full the device dense buffer got.
    #[cfg(target_os = "macos")]
    note_high_water(&DEVICE_DENSE_HIGH_WATER, result.0, dense_data.len());

    result
}

#[instrument(skip_all, level = "debug")]
async fn host_preprocessed_tracegen<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    buffer_ptr: usize,
    buffer_len: usize,
    program: Arc<<A as MachineAir<Felt>>::Program>,
) -> (HostPhaseTracegen<A>, usize) {
    #[cfg(not(target_os = "macos"))]
    let _ = buffer_len;
    // Clone chips so we can move them into spawn_blocking.
    let chips: Vec<_> = machine.chips().iter().map(|chip| chip.air.clone()).collect();

    // Move ALL CPU-intensive work into spawn_blocking to avoid blocking the async runtime.
    let (device_airs, device_preps, host_traces, total_size) =
        tokio::task::spawn_blocking(move || {
            // Split chips based on where we will generate their traces.
            let (device_airs, host_airs): (Vec<_>, Vec<_>) =
                chips.into_iter().partition(|air| air.supports_device_preprocessed_tracegen());

            // Scan the program for each device chip now, in parallel and before the prover permit is
            // taken, instead of serially inside `device_preprocessed_tracegen` while holding it.
            // `SP1_GPU_PREP_UNDER_PERMIT=1` restores the old behaviour (A/B switch).
            let prep_outside =
                std::env::var("SP1_GPU_PREP_UNDER_PERMIT").map(|v| v != "1").unwrap_or(true);
            let device_preps: Vec<Option<PreprocessedPrep>> = if prep_outside {
                device_airs
                    .par_iter()
                    .map(|air| air.prepare_preprocessed_device(&program))
                    .collect()
            } else {
                device_airs.iter().map(|_| None).collect()
            };

            let mut total_size = 0;
            let mut jobs = Vec::new();
            for air in host_airs.iter() {
                let height = air.preprocessed_num_rows(&program);
                let width = air.preprocessed_width();
                jobs.push((air.clone(), total_size, height, width));
                if let Some(height) = height {
                    total_size += height * width;
                }
            }
            #[cfg(target_os = "macos")]
            check_host_traces_fit("preprocessed", total_size, buffer_len);

            // Spawn a rayon task to generate the traces on the CPU.
            // `traces` is a futures Stream that will immediately begin buffering traces.
            let (host_traces_tx, host_traces) = futures::channel::mpsc::unbounded();
            rayon::spawn(move || {
                jobs.into_par_iter().for_each_with(
                    host_traces_tx,
                    |tx, (air, offset, height, width)| {
                        let base_ptr = buffer_ptr as *mut MaybeUninit<Felt>;
                        if let Some(height) = height {
                            let trace_len = height * width;
                            let slice: &mut [MaybeUninit<Felt>] = unsafe {
                                std::slice::from_raw_parts_mut(base_ptr.add(offset), trace_len)
                            };
                            air.generate_preprocessed_trace_into(&program, slice);
                            let start_pointer = unsafe { base_ptr.add(offset) as usize };
                            // Since it's unbounded, it will only error if the receiver is disconnected.
                            // If the receiver dropped (task cancelled), exit gracefully instead of panicking.
                            let _ = tx.unbounded_send((
                                air.name().to_string(),
                                start_pointer,
                                height,
                                width,
                            ));
                        }
                    },
                );
                // Make this explicit.
                // If we are the last users of the program, this will expensively drop it.
                drop(program);
            });
            (device_airs, device_preps, host_traces, total_size)
        })
        .await
        .unwrap();

    (
        HostPhaseTracegen {
            device_airs,
            host_traces,
            device_preps,
            device_staged: Vec::new(),
            device_staged_ready: Vec::new(),
        },
        total_size,
    )
}

#[instrument(skip_all, level = "debug")]
async fn device_preprocessed_tracegen<A: CudaTracegenAir<Felt>>(
    program: Arc<<A as MachineAir<Felt>>::Program>,
    host_phase_tracegen: HostPhaseTracegen<A>,
    backend: &TaskScope,
) -> BTreeMap<String, Trace<TaskScope>> {
    let HostPhaseTracegen { device_airs, host_traces, device_preps, device_staged, .. } =
        host_phase_tracegen;
    let mut device_preps = device_preps.into_iter();
    let mut device_staged = device_staged.into_iter();

    // Stream that, when polled, copies the host traces to the device.
    let copied_host_traces =
        pin!(host_traces.then(|(name, start_pointer, height, width)| async move {
            let inner_name = name.clone();
            let trace_len = height * width;
            let mut storage: Buffer<Felt, TaskScope> =
                Buffer::with_capacity_in(trace_len, backend.clone());
            // Run the H2D on the task's aux stream so it doesn't queue
            // behind kernel work on the primary stream. The driver's
            // per-stream command buffer fills up under heavy kernel
            // launch volume and starts blocking `cudaMemcpyAsync` host
            // returns; nsys 2026-06-18 attributed 24.7 s (56% of 5090
            // 100K wall) to that effect. The aux helper handles the
            // cross-stream alloc/copy ordering via cudaEvents.
            let byte_count = trace_len * std::mem::size_of::<Felt>();
            unsafe {
                backend
                    .copy_host_to_device_aux_async(
                        storage.as_mut_ptr() as *mut std::ffi::c_void,
                        start_pointer as *const std::ffi::c_void,
                        byte_count,
                    )
                    .unwrap();
                storage.set_len(trace_len);
            }
            (inner_name, host_trace(storage, height, width))
        }));

    // Stream that, when polled, copies events to the device and generates traces.
    let device_traces = device_airs
        .into_iter()
        .map(|air| {
            // We want to borrow the program and move the air.
            let program = program.as_ref();
            let prep = device_preps.next().flatten();
            let staged = device_staged.next().flatten();
            async move {
                let maybe_trace = air
                    .generate_preprocessed_trace_device_prepared(program, prep, staged, backend)
                    .await
                    .unwrap();
                (air, maybe_trace)
            }
        })
        .collect::<FuturesUnordered<_>>()
        .filter_map(|(air, maybe_trace)| {
            ready(maybe_trace.map(|trace| {
                (air.name().to_string(), Trace::Real(RealTrace::ColumnMajor(trace.into())))
            }))
        });

    let named_traces = futures::stream_select!(copied_host_traces, device_traces)
        .collect::<BTreeMap<_, _>>()
        .await;

    // If we're the last users of the program, expensively drop it in a separate task.
    // TODO: in general, figure out the best way to drop expensive-to-drop things.
    tokio::task::spawn_blocking(move || drop(program));

    named_traces
}

async fn allocate_and_initialize_traces(
    preprocessed_traces: BTreeMap<String, Trace<TaskScope>>,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
) -> JaggedTraceMle<Felt, TaskScope> {
    let total_bytes = max_trace_size * std::mem::size_of::<Felt>()
        + (max_trace_size >> 1) * std::mem::size_of::<u32>()
        + MAX_COLS_PER_TRACE * std::mem::size_of::<u32>();

    let total_gb = total_bytes as f64 / (1 << 30) as f64;
    tracing::debug!("Allocating {:?} GB of traces", total_gb);
    let mut dense_data: Buffer<Felt, TaskScope> =
        Buffer::with_capacity_in(max_trace_size, backend.clone());
    let mut col_index: Buffer<u32, TaskScope> =
        Buffer::with_capacity_in(max_trace_size >> 1, backend.clone());

    let mut start_indices: Buffer<u32, TaskScope> =
        Buffer::with_capacity_in(MAX_COLS_PER_TRACE, backend.clone());

    let mut column_heights: Vec<u32> = Vec::with_capacity(MAX_COLS_PER_TRACE);

    unsafe {
        dense_data.assume_init();
        col_index.assume_init();
        start_indices.assume_init();
    }

    // Put them in right places. Todo: parallelize.
    let (
        preprocessed_offset,
        preprocessed_cols,
        preprocessed_padding,
        prep_padding_col_count,
        preprocessed_table_index,
    ) = generate_jagged_traces(
        &mut dense_data,
        &mut col_index,
        &mut start_indices,
        &mut column_heights,
        preprocessed_traces,
        0,
        0,
        log_stacking_height,
        max_log_row_count,
    )
    .await;

    let trace_dense_data: TraceDenseData<Felt, TaskScope> = TraceDenseData {
        dense: dense_data,
        preprocessed_offset,
        preprocessed_cols,
        preprocessed_table_index,
        main_table_index: BTreeMap::new(),
        preprocessed_padding,
        main_padding: 0,
        prep_padding_col_count,
        // Main phase hasn't run yet; updated in `copy_main_jagged_traces`.
        main_padding_col_count: 0,
    };

    // Upload column_heights once at the end of tracegen — the rest of the
    // pipeline (zerocheck, fix-last-variable) consumes it on device.
    let column_heights_dev =
        DeviceBuffer::from_host_slice(&column_heights, backend).unwrap().into_inner();
    JaggedTraceMle(JaggedMle {
        dense_data: trace_dense_data,
        col_index,
        start_indices,
        column_heights: column_heights_dev,
        host_column_heights: None,
    })
}

fn update_global_dependencies(
    dense_data: &mut Buffer<Felt, TaskScope>,
    main_table_index: &BTreeMap<String, TraceOffset>,
) {
    let global_trace_offset = main_table_index.get("Global").unwrap();
    let global_dependencies_offset = global_trace_offset.dense_offset.start
        + global_trace_offset.poly_size * GLOBAL_OFFSET_POS_COPY;
    let len = global_trace_offset.poly_size;
    let byte_trace_offset = main_table_index.get("Byte").unwrap().dense_offset.start;

    let backend = dense_data.backend().clone();
    let mut cnt_buf = Tensor::<u32, TaskScope>::zeros_in([320], backend.clone());

    count_and_add(
        cnt_buf.as_mut_ptr(),
        unsafe { dense_data.as_ptr().add(global_dependencies_offset) },
        len,
        &backend,
    );

    sum_to_trace(
        unsafe { dense_data.as_mut_ptr().add(byte_trace_offset) },
        cnt_buf.as_ptr(),
        &backend,
    );
}

async fn copy_main_jagged_traces(
    traces: BTreeMap<String, Trace<TaskScope>>,
    jagged_traces: &mut JaggedTraceMle<Felt, TaskScope>,
    log_stacking_height: u32,
    max_log_row_count: u32,
    global_dependencies_opt: bool,
    lookup_counts: Option<Buffer<u32, TaskScope>>,
) {
    // At this point, all traces are on device. Now we need to copy them into the Jagged MLE struct.
    let JaggedMle {
        dense_data: trace_dense_data, col_index, start_indices, column_heights, ..
    } = &mut **jagged_traces;

    let TraceDenseData {
        dense: dense_data,
        preprocessed_offset,
        preprocessed_cols,
        main_table_index,
        main_padding,
        main_padding_col_count,
        ..
    } = trace_dense_data;

    unsafe {
        dense_data.set_len(dense_data.capacity());
        col_index.set_len(col_index.capacity());
        start_indices.set_len(start_indices.capacity());
    }

    // `column_heights` is device-resident; download for the host-side
    // generation loop, then upload the new vector back. The loop is the
    // host's tracegen — no benefit to keeping the device buffer live during
    // it.
    let backend = dense_data.backend().clone();
    let mut column_heights_host: Vec<u32> = unsafe { column_heights.copy_into_host_vec() };

    // Put them in right places. Todo: parallelize.
    let (
        final_offset,
        final_cols,
        final_main_padding,
        final_main_padding_col_count,
        new_main_table_index,
    ) = generate_jagged_traces(
        dense_data,
        col_index,
        start_indices,
        &mut column_heights_host,
        traces,
        *preprocessed_offset,
        *preprocessed_cols,
        log_stacking_height,
        max_log_row_count,
    )
    .await;

    *column_heights =
        DeviceBuffer::from_host_slice(&column_heights_host, &backend).unwrap().into_inner();
    *main_table_index = new_main_table_index;
    *main_padding = final_main_padding;
    *main_padding_col_count = final_main_padding_col_count;

    if main_table_index.contains_key("Global") && global_dependencies_opt {
        update_global_dependencies(dense_data, main_table_index);
    }

    // The byte lookups the device traces counted, as the host traces count theirs into the
    // record before the Byte and Range traces are generated.
    if let Some(counts) = lookup_counts {
        let byte = main_table_index.get("Byte").expect("the Byte trace counts the lookups");
        let range = main_table_index.get("Range").expect("the Range trace counts the lookups");
        assert_eq!(byte.num_polys * byte.poly_size, byte.dense_offset.len());
        assert_eq!(range.num_polys * range.poly_size, range.dense_offset.len());
        assert_eq!(range.poly_size, 1 << 17);
        unsafe {
            sp1_gpu_tracegen::add_lookup_counts_to_traces(
                dense_data.as_mut_ptr().add(byte.dense_offset.start),
                byte.poly_size,
                dense_data.as_mut_ptr().add(range.dense_offset.start),
                counts.as_ptr(),
                &backend,
            );
        }
        // Freed in stream order, after the kernel.
        drop(counts);
    }

    // Shrink the len of the dense data to match the actual size.
    unsafe {
        dense_data.set_len(final_offset);
        col_index.set_len(final_offset >> 1);
        start_indices.set_len(final_cols + 1);
    }
}

/// Corresponds to `generate_preprocessed_traces`.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub async fn setup_tracegen<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    buffer_ptr: usize,
    buffer_len: usize,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    prover_permit: ProverSemaphore,
    backend: &TaskScope,
) -> (JaggedTraceMle<Felt, TaskScope>, ProverPermit) {
    // Generate traces on host.
    let (host_phase_tracegen, host_size) =
        host_preprocessed_tracegen(machine, buffer_ptr, buffer_len, Arc::clone(&program)).await;
    let host_phase_tracegen =
        stage_preprocessed_inputs(host_phase_tracegen, buffer_ptr, buffer_len, host_size).await;

    let permit = prover_permit.acquire().await.unwrap();
    // - Copying host traces to the device.
    // - Generating traces on the device.
    let preprocessed_traces =
        device_preprocessed_tracegen(program, host_phase_tracegen, backend).await;

    let jagged_traces = allocate_and_initialize_traces(
        preprocessed_traces,
        max_trace_size,
        log_stacking_height,
        max_log_row_count,
        backend,
    )
    .await;

    (jagged_traces, permit)
}

#[allow(clippy::too_many_arguments)]
pub async fn setup_tracegen_permit<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    prover_permit: ProverSemaphore,
    backend: &TaskScope,
) -> (JaggedTraceMle<Felt, TaskScope>, ProverPermit) {
    let (jagged_traces, permit) = setup_tracegen(
        machine,
        program,
        buffer.as_ptr() as usize,
        buffer.capacity(),
        max_trace_size,
        log_stacking_height,
        max_log_row_count,
        prover_permit,
        backend,
    )
    .await;
    (jagged_traces, permit)
}

type HostTraceSender = futures::channel::mpsc::UnboundedSender<(String, usize, usize, usize)>;

/// The host main tracegen of one shard, shared by its per-chip rayon tasks.
///
/// Every chip is its own `rayon::spawn` and the traces that read dependencies generated by the
/// other host traces (`late_jobs`) are spawned by whichever chip finishes last, so no rayon thread
/// blocks waiting for this shard's chips. A blocking wait (a `par_iter` inside a rayon task) lets
/// the waiting thread steal another shard's chips and finish them first: at the start of a proof
/// this held a shard's last traces back for up to 0.7 s after its other chips were done while the
/// GPU waited. Spawned from outside the pool, the chips also queue in arrival order, so the oldest
/// shard's chips run first. The traces are unchanged.
struct HostMainTracegenJob<A: MachineAir<Felt>> {
    /// `None` only once dropped.
    record: Option<Arc<A::Record>>,
    buffer_ptr: usize,
    outer_span: tracing::Span,
    /// Chips not finished yet in the current phase (main chips, then late chips).
    pending: AtomicUsize,
    late_jobs: std::sync::Mutex<Vec<(Arc<A>, usize)>>,
    /// The shard's host tracegen turn (see [`host_tracegen_gate`]), given back when its last chip
    /// is done.
    _turn: Option<tokio::sync::OwnedSemaphorePermit>,
}

/// Lets only a few core shards generate their host main traces at a time, in arrival order.
///
/// The chips of a shard run in the global rayon pool, and a chip's own parallel loops wait for
/// each other. While the chips of several shards share the pool, a waiting thread runs another
/// shard's work first, so at the start of a proof the shards finished their traces together, up to
/// 0.9 s late, while the GPU waited for the first of them. In turns the oldest shard has the pool
/// and reaches the GPU first; one shard's traces still take a fraction of a GPU shard proof. The
/// traces are unchanged. `SP1_GPU_HOST_TRACEGEN_TURNS` sets how many shards run at once (default
/// 1; `0` lets them all run). Only machines with [`CudaTracegenAir::HOST_MAIN_TRACEGEN_IN_TURNS`]
/// take turns.
fn host_tracegen_gate() -> Option<Arc<tokio::sync::Semaphore>> {
    static GATE: std::sync::OnceLock<Option<Arc<tokio::sync::Semaphore>>> =
        std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        let turns = std::env::var("SP1_GPU_HOST_TRACEGEN_TURNS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1);
        (turns > 0).then(|| Arc::new(tokio::sync::Semaphore::new(turns)))
    })
    .clone()
}

impl<A: CudaTracegenAir<Felt>> HostMainTracegenJob<A> {
    fn run(self: Arc<Self>, (air, offset): (Arc<A>, usize), tx: HostTraceSender, main: bool) {
        tracing::trace_span!(parent: &self.outer_span, "chip host main tracegen", chip = %air.name())
            .in_scope(|| {
                let record = self.record.as_deref().unwrap();
                let base_ptr = self.buffer_ptr as *mut MaybeUninit<Felt>;
                let height = air.num_rows(record).unwrap();
                let width = air.width();
                let trace_len = height * width;
                let slice: &mut [MaybeUninit<Felt>] =
                    unsafe { std::slice::from_raw_parts_mut(base_ptr.add(offset), trace_len) };
                if air.host_trace_generates_dependencies(record) {
                    air.generate_trace_into_with_dependencies(record, slice);
                } else {
                    air.generate_trace_into(record, &mut A::Record::default(), slice);
                }
                let start_pointer = unsafe { base_ptr.add(offset) as usize };
                // If the receiver dropped (task cancelled), exit gracefully instead of panicking.
                let _ = tx.unbounded_send((air.name().to_string(), start_pointer, height, width));
            });
        if self.pending.fetch_sub(1, Ordering::AcqRel) == 1 && main {
            Self::spawn_late_jobs(&self, tx);
        }
    }

    /// Runs the late chips once every main chip is done.
    fn spawn_late_jobs(this: &Arc<Self>, tx: HostTraceSender) {
        let late_jobs = std::mem::take(&mut *this.late_jobs.lock().unwrap());
        this.pending.store(late_jobs.len(), Ordering::Release);
        for air_job in late_jobs {
            let job = this.clone();
            let tx = tx.clone();
            rayon::spawn(move || job.run(air_job, tx, false));
        }
    }
}

impl<A: MachineAir<Felt>> Drop for HostMainTracegenJob<A> {
    /// Runs when the shard's last chip is done. If it was the last user of the record, gives it
    /// back for reuse.
    fn drop(&mut self) {
        if let Some(record) = self.record.take().and_then(Arc::into_inner) {
            record.recycle();
        }
    }
}

/// Returns a tuple of (host phase tracegen, shape info).
#[instrument(skip_all, level = "debug")]
async fn host_main_tracegen<A>(
    machine: &Machine<Felt, A>,
    buffer_ptr: usize,
    buffer_len: usize,
    start_idx: usize,
    record: Arc<<A as MachineAir<Felt>>::Record>,
) -> (HostPhaseTracegen<A>, HostPhaseShapeInfo<A>, usize)
where
    A: CudaTracegenAir<Felt>,
{
    // Clone the chips and shape so we can move them into spawn_blocking.
    let chips: Vec<_> = machine.chips().to_vec();
    let shape = machine.shape().clone();
    let outer_span = tracing::Span::current();
    let turn = match host_tracegen_gate() {
        Some(gate) if A::HOST_MAIN_TRACEGEN_IN_TURNS => Some(
            gate.acquire_owned()
                .instrument(tracing::debug_span!("host tracegen turn"))
                .await
                .unwrap(),
        ),
        _ => None,
    };

    // Move ALL CPU-intensive work into spawn_blocking to avoid blocking the async runtime.
    // This includes: chip filtering, num_rows() calls, and trace generation.
    let (
        device_airs,
        host_traces,
        chip_set,
        shard_chips,
        host_traces_len,
        device_staged,
        device_staged_ready,
        staged_end,
    ) = tokio::task::spawn_blocking(move || {
        // Set of chips we need to generate traces for.
        let chip_set: BTreeSet<_> =
            chips.iter().filter(|chip| chip.included(&record)).cloned().collect();

        // Split chips based on where we will generate their traces.
        let (device_airs, host_airs): (Vec<_>, Vec<_>) = chip_set
            .iter()
            .map(|chip| chip.air.clone())
            .partition(|c| c.supports_device_main_tracegen());

        let mut total_size = start_idx;
        let mut jobs = Vec::new();
        for air in host_airs.iter() {
            jobs.push((air.clone(), total_size));
            total_size += air.num_rows(&record).unwrap() * air.width();
        }
        #[cfg(target_os = "macos")]
        check_host_traces_fit("main", total_size, buffer_len);

        // Get the smallest cluster containing our tracegen chip set.
        let shard_chips = shape.smallest_cluster(&chip_set).unwrap().clone();

        // Traces that read dependencies generated by other host traces come last.
        let (late_jobs, jobs): (Vec<_>, Vec<_>) =
            jobs.into_iter().partition(|(air, _)| air.host_trace_after_dependencies(&record));

        // Stage the device chips' inputs past the host traces, while those are generated.
        let mut stager = InputStager::new(buffer_ptr, buffer_len, total_size);
        let staging_record = stage_inputs().then(|| record.clone());

        // Pack the inputs of the device chips that upload packed events, first: rayon runs jobs
        // spawned from outside the pool in order, so the packing is done well before the permit.
        let mut packed_staged = vec![None; device_airs.len()];
        let mut device_staged_ready = Vec::new();
        if let Some(record) = &staging_record {
            for (air, packed_staged) in device_airs.iter().zip(packed_staged.iter_mut()) {
                let Some(staged) =
                    air.packed_main_device_input_len(record).and_then(|len| stager.reserve(len))
                else {
                    continue;
                };
                *packed_staged = Some(staged);
                let (ready_tx, ready_rx) = futures::channel::oneshot::channel();
                device_staged_ready.push(ready_rx);
                let air = air.clone();
                let record = record.clone();
                let span = tracing::trace_span!(parent: &outer_span, "pack device tracegen input", chip = %air.name());
                rayon::spawn(move || {
                    span.in_scope(|| {
                        // SAFETY: the bytes are reserved for this input in the shard's pinned
                        // buffer, which outlives its upload.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                staged.as_ptr() as *mut MaybeUninit<u8>,
                                staged.len(),
                            )
                        };
                        air.pack_main_device_input(&record, out);
                    });
                    let _ = ready_tx.send(());
                });
            }
        }

        // Generate the traces on the CPU, one rayon task per chip. `host_traces` is a futures
        // Stream that will immediately begin buffering traces.
        let (host_traces_tx, host_traces) = futures::channel::mpsc::unbounded();
        let job = Arc::new(HostMainTracegenJob {
            record: Some(record),
            buffer_ptr,
            outer_span,
            pending: AtomicUsize::new(jobs.len()),
            late_jobs: std::sync::Mutex::new(late_jobs),
            _turn: turn,
        });
        if jobs.is_empty() {
            HostMainTracegenJob::spawn_late_jobs(&job, host_traces_tx);
        } else {
            for air_job in jobs {
                let job = job.clone();
                let tx = host_traces_tx.clone();
                rayon::spawn(move || job.run(air_job, tx, true));
            }
        }

        let device_staged: Vec<_> = match staging_record {
            Some(record) => device_airs
                .iter()
                .zip(packed_staged)
                .map(|(air, packed)| {
                    packed.or_else(|| stager.stage(air.main_device_input(&record)))
                })
                .collect(),
            None => Vec::new(),
        };
        stager.log("main");
        let staged_end = stager.end_felts();
        #[cfg(target_os = "macos")]
        note_pinned_trace_buffer_use(staged_end, buffer_len);

        (
            device_airs,
            host_traces,
            chip_set,
            shard_chips,
            total_size - start_idx,
            device_staged,
            device_staged_ready,
            staged_end,
        )
    })
    .await
    .unwrap();

    // For every AIR in the cluster, make a (virtual) padded trace.
    let initial_traces = shard_chips
        .iter()
        .filter(|chip| !chip_set.contains(chip))
        .map(|chip| {
            let num_polynomials = chip.width();
            (chip.name().to_string(), Trace::Padding(num_polynomials))
        })
        .collect::<BTreeMap<_, _>>();

    let host_phase_shape_info =
        HostPhaseShapeInfo { traces_by_name: initial_traces, chip_set, host_traces_len };

    let host_phase_tracegen = HostPhaseTracegen {
        device_airs,
        host_traces,
        device_preps: Vec::new(),
        device_staged,
        device_staged_ready,
    };

    (host_phase_tracegen, host_phase_shape_info, staged_end)
}

/// The staged inputs of the device chips, and the signals that their packed ones are written.
type DeviceInputs = (Vec<Option<StagedInput>>, Vec<futures::channel::oneshot::Receiver<()>>);

/// The traces, the public values, and the byte lookups the device traces counted (to add into the
/// Byte and Range traces).
type DeviceMainTraces = (BTreeMap<String, Trace>, Vec<Felt>, Option<Buffer<u32, TaskScope>>);

/// Puts traces on device. Returns (traces, public values, device lookup counts).
#[instrument(skip_all, level = "debug")]
async fn device_main_tracegen<A: CudaTracegenAir<Felt>>(
    device_airs: Vec<Arc<A>>,
    host_traces: impl futures::Stream<Item = HostTraceRef>,
    (device_staged, device_staged_ready): DeviceInputs,
    prefetched: Option<PrefetchedTraces>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    initial_traces: BTreeMap<String, Trace>,
    backend: &TaskScope,
) -> DeviceMainTraces {
    // The device chips' byte lookups that the Byte and Range traces must count, if any.
    let mut lookup_counts =
        device_airs.iter().any(|air| air.device_trace_counts_lookups(&record)).then(|| {
            let mut counts = Buffer::<u32, TaskScope>::with_capacity_in(
                sp1_gpu_tracegen::BYTE_LOOKUP_SLOTS,
                backend.clone(),
            );
            unsafe {
                backend
                    .write_bytes(
                        counts.as_mut_ptr() as *mut u8,
                        0u8,
                        sp1_gpu_tracegen::BYTE_LOOKUP_SLOTS * std::mem::size_of::<u32>(),
                    )
                    .unwrap();
                counts.set_len(sp1_gpu_tracegen::BYTE_LOOKUP_SLOTS);
            }
            counts
        });
    let counts_ptr = lookup_counts
        .as_mut()
        .map(|counts| unsafe { sp1_gpu_tracegen::DeviceLookupCounts::new(counts.as_mut_ptr()) });
    // The packed inputs must be written before they are uploaded.
    for ready in device_staged_ready {
        ready.await.expect("packing a device tracegen input failed");
    }

    let mut all_traces = initial_traces;
    let mut prefetched = prefetched;
    let mut input_uploads =
        prefetched.as_mut().map(|p| std::mem::take(&mut p.inputs)).unwrap_or_default().into_iter();
    let (uploaded, rest) = prefetched.map(|p| p.into_traces(backend)).unwrap_or_default();
    all_traces.extend(uploaded);
    let host_traces = host_traces.chain(futures::stream::iter(rest));
    let mut device_staged = device_staged.into_iter();

    let outer_span = tracing::Span::current();
    // Stream that, when polled, copies the host traces to the device.
    let copied_host_traces = pin!(host_traces.then(|(name, start_pointer, height, width)| {
        let inner_name = name.clone();
        let trace_len = height * width;
        let mut storage: Buffer<Felt, TaskScope> =
            Buffer::with_capacity_in(trace_len, backend.clone());
        // Aux-stream H2D — see device_preprocessed_tracegen for the
        // motivation. This is the per-shard main trace upload (the big
        // copies in the nsys profile).
        let byte_count = trace_len * std::mem::size_of::<Felt>();
        unsafe {
            backend
                .copy_host_to_device_aux_async(
                    storage.as_mut_ptr() as *mut std::ffi::c_void,
                    start_pointer as *const std::ffi::c_void,
                    byte_count,
                )
                .unwrap();
            storage.set_len(trace_len);
        }
        let trace = host_trace(storage, height, width);
        async move { (inner_name, trace) }
    }
    .instrument(
        tracing::debug_span!(parent: &outer_span, "copy host trace to device", chip = %name)
    )));

    // Stream that, when polled, copies events to the device and generates traces.
    let device_traces = device_airs
        .into_iter()
        .map(|air| {
            // We want to borrow the record and move the chip.
            let record = record.as_ref();
            let outer_span = outer_span.clone();
            let staged = sp1_gpu_tracegen::StagedDeviceInput {
                pinned: device_staged.next().flatten(),
                uploaded: input_uploads.next().flatten(),
            };
            let counts = counts_ptr.filter(|_| air.device_trace_counts_lookups(record));
            async move {
                let trace = air
                    .generate_trace_device_counted(
                        record,
                        &mut A::Record::default(),
                        staged,
                        counts,
                        backend,
                    )
                    .instrument(tracing::trace_span!(parent: &outer_span, "device chip tracegen", chip = %air.name()))
                    .await
                    .unwrap();
                (air.name().to_string(), Trace::Real(RealTrace::ColumnMajor(trace.into())))
            }
        })
        .collect::<FuturesUnordered<_>>();

    // Combine the host and device trace streams and insert them into `all_traces`.
    futures::stream_select!(copied_host_traces, device_traces)
        .for_each(|(name, trace)| {
            all_traces.insert(name, trace);
            ready(())
        })
        .instrument(tracing::debug_span!("wait for device traces"))
        .await;

    // All traces are now generated, so the public values are ready.
    // That is, this value will have the correct global cumulative sum.
    let public_values = record.public_values::<Felt>();

    // If we're the last users of the record, give it back for reuse in a separate task.
    tokio::task::spawn_blocking(move || {
        if let Some(record) = Arc::into_inner(record) {
            record.recycle();
        }
    });

    (all_traces, public_values, lookup_counts)
}

/// The public values, the shard's chips, the prover permit, and the trace buffer holding the main
/// traces.
type MainTraces<A> =
    (Vec<Felt>, BTreeSet<Chip<Felt, A>>, ProverPermit, Worker<JaggedTraceMle<Felt, TaskScope>>);

/// Corresponds to `generate_main_traces`.
/// Pops a trace buffer from the per-PK pool, fills its main slots, and
/// returns the owned `Worker` handle alongside the public values. The
/// `Worker`'s `Drop` returns the buffer to the pool after prove completes.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub async fn main_tracegen<GC: IopCtx<F = Felt>, A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    jagged_traces: &Mutex<CudaShardProverData<GC, A>>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permit: ProverSemaphore,
    global_dependencies_opt: bool,
    prefetcher: Option<&TracePrefetcher>,
) -> MainTraces<A> {
    // Start generating traces on host.
    tracegen_profile_stage("tracegen_host");
    let (host_phase_tracegen, host_phase_shape_info, _) =
        host_main_tracegen(machine, buffer.as_ptr() as usize, buffer.capacity(), 0, record.clone())
            .await;

    let HostPhaseShapeInfo { traces_by_name: initial_traces, chip_set, host_traces_len } =
        host_phase_shape_info;

    // Acquire a trace buffer from the per-PK pool. With N=1 (default) this
    // serialises shards identically to the old single-buffer Mutex; with N>1
    // (env-gated, future) it lets shard N+1's tracegen begin while shard N's
    // prove still holds its buffer.
    let pool = jagged_traces.lock().await.trace_buffer_pool.clone();
    let HostPhaseTracegen {
        device_airs, host_traces, device_staged, mut device_staged_ready, ..
    } = host_phase_tracegen;

    // If another shard holds the trace buffer, it is being proved: upload this shard's host traces
    // meanwhile (see `TracePrefetcher`). Otherwise copy them as they are generated. The next
    // shard's upload waits until this shard's traces are in place (`slot`): the device
    // tracegen's own copies would queue behind it.
    let mut slot = None;
    let (trace_buffer, host_traces, prefetched) = match (pool.clone().try_pop(), prefetcher) {
        (Ok(trace_buffer), _) => (Ok(trace_buffer), host_traces.left_stream(), None),
        (Err(_), Some(prefetcher)) if prefetcher.accepts(host_traces_len) => {
            // The packed inputs of the device chips, uploaded with the host traces.
            let packed_inputs = device_airs
                .iter()
                .zip(device_staged.iter().chain(std::iter::repeat(&None)))
                .map(|(air, staged)| {
                    staged.filter(|_| air.packed_main_device_input_len(&record).is_some())
                })
                .collect();
            let ready = std::mem::take(&mut device_staged_ready);
            let (prefetched, prefetch_slot) = prefetcher
                .prefetch(host_traces, packed_inputs, ready)
                .instrument(tracing::debug_span!("prefetch host traces"))
                .await;
            slot = Some(prefetch_slot);
            (Err(()), futures::stream::empty().right_stream(), Some(prefetched))
        }
        (Err(_), _) => (Err(()), host_traces.left_stream(), None),
    };
    let mut trace_buffer = match trace_buffer {
        Ok(trace_buffer) => trace_buffer,
        Err(()) => pool
            .pop()
            .instrument(tracing::debug_span!("acquire trace buffer"))
            .await
            .expect("acquire trace buffer from pool"),
    };

    let permit =
        prover_permit.acquire().instrument(tracing::debug_span!("acquire permit")).await.unwrap();
    jagged_traces.lock().await.shared.grow_for_main(&mut trace_buffer);

    // Now that the permit is acquired, we can begin the following two tasks:
    // - Copying host traces to the device.
    // - Generating traces on the device.
    tracegen_profile_stage("tracegen_device");
    let (traces, public_values, lookup_counts) = device_main_tracegen(
        device_airs,
        host_traces,
        (device_staged, device_staged_ready),
        prefetched,
        record,
        initial_traces,
        backend,
    )
    .await;

    log_chip_stats(machine, &chip_set, &traces);

    tracegen_profile_stage("tracegen_jagged");
    copy_main_jagged_traces(
        traces,
        &mut trace_buffer,
        log_stacking_height,
        max_log_row_count,
        global_dependencies_opt,
        lookup_counts,
    )
    .await;
    drop(slot);

    (public_values, chip_set, permit, trace_buffer)
}

#[allow(clippy::too_many_arguments)]
pub async fn main_tracegen_permit<GC: IopCtx<F = Felt>, A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    jagged_traces: &Mutex<CudaShardProverData<GC, A>>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permit: ProverSemaphore,
    global_dependencies_opt: bool,
    prefetcher: Option<&TracePrefetcher>,
) -> (Vec<Felt>, BTreeSet<Chip<Felt, A>>, ProverPermit, Worker<JaggedTraceMle<Felt, TaskScope>>) {
    main_tracegen(
        machine,
        record,
        jagged_traces,
        buffer,
        log_stacking_height,
        max_log_row_count,
        backend,
        prover_permit,
        global_dependencies_opt,
        prefetcher,
    )
    .await
}

/// Names the `SP1_METAL_PROFILE` stage (docs/metal-port/PLAN.md V5): the host, device and jagged
/// parts of a shard's tracegen, so that its host waits are counted per part. A no-op off macOS
/// and on macOS builds of the other backends.
fn tracegen_profile_stage(name: &str) {
    #[cfg(target_os = "macos")]
    sp1_gpu_cudart::sys::metal_profile_stage(name);
    #[cfg(not(target_os = "macos"))]
    let _ = name;
}

/// Does tracegen for both preprocessed and main.
///
/// TODO: output a `MainTraceData` (from shard_prover/types.rs)
#[instrument(skip_all, level = "debug")]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub async fn full_tracegen<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permits: ProverSemaphore,
    global_dependencies_opt: bool,
) -> (Vec<Felt>, JaggedTraceMle<Felt, TaskScope>, BTreeSet<Chip<Felt, A>>, ProverPermit) {
    tracegen_profile_stage("tracegen_host");
    let (prep_host_phase_tracegen, start_idx) = host_preprocessed_tracegen(
        machine,
        buffer.as_ptr() as usize,
        buffer.capacity(),
        program.clone(),
    )
    .await;

    let (
        main_host_phase_tracegen,
        HostPhaseShapeInfo { traces_by_name: initial_traces, chip_set, .. },
        staged_end,
    ) = host_main_tracegen(
        machine,
        buffer.as_ptr() as usize,
        buffer.capacity(),
        start_idx,
        record.clone(),
    )
    .await;
    let prep_host_phase_tracegen = stage_preprocessed_inputs(
        prep_host_phase_tracegen,
        buffer.as_ptr() as usize,
        buffer.capacity(),
        staged_end,
    )
    .await;

    // Wait for a prover to be available.
    let permit =
        prover_permits.acquire().instrument(tracing::debug_span!("acquire")).await.unwrap();

    // Now that the permit is acquired, we can begin the following two tasks:
    // - Copying host traces to the device.
    // - Generating traces on the device.
    tracegen_profile_stage("tracegen_device");

    let (preprocessed_traces, (main_traces, public_values, lookup_counts)) = join!(
        device_preprocessed_tracegen(program, prep_host_phase_tracegen, backend),
        device_main_tracegen(
            main_host_phase_tracegen.device_airs,
            main_host_phase_tracegen.host_traces,
            (main_host_phase_tracegen.device_staged, main_host_phase_tracegen.device_staged_ready),
            None,
            record,
            initial_traces,
            backend
        )
    );

    log_chip_stats(machine, &chip_set, &main_traces);

    tracegen_profile_stage("tracegen_jagged");
    let mut jagged_mle = allocate_and_initialize_traces(
        preprocessed_traces,
        max_trace_size,
        log_stacking_height,
        max_log_row_count,
        backend,
    )
    .await;

    copy_main_jagged_traces(
        main_traces,
        &mut jagged_mle,
        log_stacking_height,
        max_log_row_count,
        global_dependencies_opt,
        lookup_counts,
    )
    .await;

    (public_values, jagged_mle, chip_set, permit)
}

/// Copies the first `len` elements of `src` into a new device buffer of `capacity` elements.
fn copy_prefix_into<T: Copy>(
    src: &Buffer<T, TaskScope>,
    len: usize,
    capacity: usize,
    backend: &TaskScope,
) -> Buffer<T, TaskScope> {
    let mut dst: Buffer<T, TaskScope> = Buffer::with_capacity_in(capacity, backend.clone());
    unsafe {
        dst.assume_init();
        dst[..len].copy_from_slice(&src[..len], backend).unwrap();
    }
    dst
}

/// Copies the preprocessed part of `traces` (what [`setup_tracegen`] and [`full_tracegen`] put
/// there before the main traces) into device buffers of its own size, to be reused by
/// [`full_tracegen_permit`] for later shards of the same program.
///
/// The main traces never write below `preprocessed_offset` (nor below `preprocessed_cols` in the
/// column tables), so this can be taken after the shard is proved.
pub fn copy_preprocessed_traces(
    traces: &JaggedTraceMle<Felt, TaskScope>,
    backend: &TaskScope,
) -> JaggedTraceMle<Felt, TaskScope> {
    let dense = traces.dense();
    let (offset, cols) = (dense.preprocessed_offset, dense.preprocessed_cols);
    copy_preprocessed_into(traces, offset, cols + 1, backend)
}

/// The preprocessed part of `traces` (the layout `allocate_and_initialize_traces` gives it)
/// copied into new device buffers, with no main part: dense values and column indices with room
/// for `dense_capacity` values, start indices for `start_indices_capacity` columns. The cache's
/// copy ([`copy_preprocessed_traces`]) has room for just the preprocessed part; a shard's traces
/// for the shard's main traces too.
fn copy_preprocessed_into(
    traces: &JaggedTraceMle<Felt, TaskScope>,
    dense_capacity: usize,
    start_indices_capacity: usize,
    backend: &TaskScope,
) -> JaggedTraceMle<Felt, TaskScope> {
    let dense = traces.dense();
    let (offset, cols) = (dense.preprocessed_offset, dense.preprocessed_cols);
    let dense_data = TraceDenseData {
        dense: copy_prefix_into(&dense.dense, offset, dense_capacity, backend),
        preprocessed_offset: offset,
        preprocessed_cols: cols,
        preprocessed_table_index: dense.preprocessed_table_index.clone(),
        main_table_index: BTreeMap::new(),
        preprocessed_padding: dense.preprocessed_padding,
        main_padding: 0,
        prep_padding_col_count: dense.prep_padding_col_count,
        main_padding_col_count: 0,
    };
    JaggedTraceMle(JaggedMle {
        dense_data,
        col_index: copy_prefix_into(&traces.col_index, offset >> 1, dense_capacity >> 1, backend),
        start_indices: copy_prefix_into(
            &traces.start_indices,
            cols + 1,
            start_indices_capacity,
            backend,
        ),
        column_heights: copy_prefix_into(&traces.column_heights, cols, cols, backend),
        host_column_heights: None,
    })
}

/// The device bytes [`copy_preprocessed_traces`] would copy out of `traces` (a shard's whole
/// traces), for deciding whether to copy them at all. Kept beside the copy, which allocates these
/// lengths.
pub fn preprocessed_copy_bytes(traces: &JaggedTraceMle<Felt, TaskScope>) -> usize {
    let dense = traces.dense();
    let (offset, cols) = (dense.preprocessed_offset, dense.preprocessed_cols);
    offset * std::mem::size_of::<Felt>()
        + ((offset >> 1) + (cols + 1) + cols) * std::mem::size_of::<u32>()
}

/// The device bytes held by a copy made by [`copy_preprocessed_traces`].
pub fn preprocessed_traces_bytes(traces: &JaggedTraceMle<Felt, TaskScope>) -> usize {
    traces.dense().dense.capacity() * std::mem::size_of::<Felt>()
        + (traces.col_index.capacity()
            + traces.start_indices.capacity()
            + traces.column_heights.capacity())
            * std::mem::size_of::<u32>()
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub async fn full_tracegen_permit<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    preprocessed: Option<&JaggedTraceMle<Felt, TaskScope>>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permits: ProverSemaphore,
    global_dependencies_opt: bool,
) -> (Vec<Felt>, JaggedTraceMle<Felt, TaskScope>, BTreeSet<Chip<Felt, A>>, ProverPermit) {
    let Some(preprocessed) = preprocessed else {
        return full_tracegen(
            machine,
            program,
            record,
            buffer,
            max_trace_size,
            log_stacking_height,
            max_log_row_count,
            backend,
            prover_permits,
            global_dependencies_opt,
        )
        .await;
    };
    // The program's preprocessed traces were copied by [`copy_preprocessed_traces`]: copy them
    // on the device into the shard's traces instead of generating (and uploading) them again.
    // The traces are the same.
    drop(program);
    tracegen_profile_stage("tracegen_host");
    let (
        main_host_phase_tracegen,
        HostPhaseShapeInfo { traces_by_name: initial_traces, chip_set, .. },
        _,
    ) = host_main_tracegen(machine, buffer.as_ptr() as usize, buffer.capacity(), 0, record.clone())
        .await;

    let permit =
        prover_permits.acquire().instrument(tracing::debug_span!("acquire")).await.unwrap();

    tracegen_profile_stage("tracegen_device");
    let (main_traces, public_values, lookup_counts) = device_main_tracegen(
        main_host_phase_tracegen.device_airs,
        main_host_phase_tracegen.host_traces,
        (main_host_phase_tracegen.device_staged, main_host_phase_tracegen.device_staged_ready),
        None,
        record,
        initial_traces,
        backend,
    )
    .await;

    log_chip_stats(machine, &chip_set, &main_traces);

    tracegen_profile_stage("tracegen_jagged");
    let mut jagged_mle =
        copy_preprocessed_into(preprocessed, max_trace_size, MAX_COLS_PER_TRACE, backend);

    copy_main_jagged_traces(
        main_traces,
        &mut jagged_mle,
        log_stacking_height,
        max_log_row_count,
        global_dependencies_opt,
        lookup_counts,
    )
    .await;

    (public_values, jagged_mle, chip_set, permit)
}

fn log_chip_stats<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    chip_set: &BTreeSet<Chip<Felt, A>>,
    traces: &BTreeMap<String, Trace<TaskScope>>,
) {
    let mut total_number_of_cells = 0;
    tracing::debug!("Proving shard");
    for (chip, trace) in machine.smallest_cluster(chip_set).unwrap().iter().zip_eq(traces.values())
    {
        let height = trace.num_real_entries();
        let stats = ChipStatistics::new(chip, height);
        tracing::debug!("{}", stats);
        total_number_of_cells += stats.total_number_of_cells();
    }

    tracing::debug!(
        "Total number of cells: {}, number of variables: {}",
        total_number_of_cells,
        total_number_of_cells.next_power_of_two().ilog2(),
    );
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use slop_algebra::PrimeField32;
    use slop_futures::queue::WorkerQueue;
    use slop_multilinear::{Mle, Point};
    use slop_tensor::Tensor;

    use serial_test::serial;
    use slop_algebra::AbstractField;
    use slop_alloc::{Buffer, GLOBAL_CPU_BACKEND};
    use sp1_gpu_cudart::sys::kernels::jagged_eval_kernel_chunked_felt;
    use sp1_gpu_cudart::{
        run_in_place, DeviceBuffer, DevicePoint, DeviceTensor, PinnedBuffer, TaskScope,
    };
    use sp1_gpu_tracing::init_tracer;
    use sp1_gpu_utils::traces::{JaggedTraceMle, TraceDenseData};
    use sp1_gpu_utils::{Ext, Felt};
    use sp1_gpu_zerocheck::primitives::{evaluate_jagged_mle_chunked, evaluate_traces};
    use sp1_hypercube::prover::{DefaultTraceGenerator, ProverSemaphore, TraceGenerator};

    use crate::test_utils::tracegen_setup::{self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT};
    use crate::{
        count_and_add, fill_buf, full_tracegen, generate_jagged_traces, RealTrace, Trace,
        CORE_MAX_TRACE_SIZE,
    };
    use sp1_core_machine::io::SP1Stdin;

    use rand::SeedableRng;
    use rand::{rngs::StdRng, Rng};

    /// Takes a pre-generated proof and vk, and generates traces for the shrink program.
    /// Then, asserts that the jagged traces generated are the same as the traces in the old format.
    #[tokio::test]
    #[serial]
    async fn test_jagged_tracegen() {
        init_tracer();
        let (machine, record, program) =
            tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()).await;

        let mut rng = StdRng::seed_from_u64(4);
        run_in_place(|scope| async move {
            let z_row: Point<Ext, _> = Point::rand(&mut rng, CORE_MAX_LOG_ROW_COUNT);

            let semaphore = ProverSemaphore::new(1);

            // Generate traces using the host tracegen.
            let trace_generator =
                DefaultTraceGenerator::new_in(machine.clone(), GLOBAL_CPU_BACKEND);

            scope.synchronize().await.unwrap();
            let now = std::time::Instant::now();
            let old_traces = trace_generator
                .generate_traces(
                    program.clone(),
                    record.clone(),
                    CORE_MAX_LOG_ROW_COUNT as usize,
                    semaphore.clone(),
                )
                .await;
            scope.synchronize().await.unwrap();
            tracing::info!("host traces generated in {:?}", now.elapsed());

            let record = Arc::new(record);

            let mut num_cols = 0;
            let mut all_evals_host = vec![];

            // Evaluate all of the real traces at z_row. Concatenate evaluations into `all_evals_host`.
            for trace in old_traces.preprocessed_traces.values() {
                assert_eq!(trace.num_variables(), CORE_MAX_LOG_ROW_COUNT);

                let trace = trace.eval_at(&z_row);

                num_cols += trace.num_evaluations();
                let tensor = trace.into_evaluations();

                all_evals_host.extend_from_slice(tensor.as_buffer());
            }

            // Add zero evaluation for preprocessed padding to next multiple of 2^log stacking height.
            num_cols += 1;
            all_evals_host.extend_from_slice(&[Ext::zero()]);

            for trace in old_traces.main_trace_data.traces.values() {
                assert_eq!(trace.num_variables(), CORE_MAX_LOG_ROW_COUNT);

                let trace = trace.eval_at(&z_row);

                num_cols += trace.num_evaluations();
                let tensor = trace.into_evaluations();

                all_evals_host.extend_from_slice(tensor.as_buffer());
            }

            num_cols += 1;
            all_evals_host.extend_from_slice(&[Ext::zero()]);

            // Evaluate `all_evals_host` as an MLE at z_col.
            let all_evals_mle = Mle::from_buffer(all_evals_host.into());
            let num_col_variables = num_cols.next_power_of_two().ilog2();
            let z_col: Point<Ext, _> = Point::rand(&mut rng, num_col_variables);
            let old_tracegen_eval = all_evals_mle.eval_at(&z_col).evaluations().as_slice()[0];

            scope.synchronize().await.unwrap();
            drop(old_traces.main_trace_data.permit);
            let now = std::time::Instant::now();

            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = queue.pop().await.unwrap();

            // Do tracegen with the new setup.
            let (_public_values, jagged_trace_data, _chip_set_, _permit) = full_tracegen(
                &machine,
                program.clone(),
                record,
                &buffer,
                CORE_MAX_TRACE_SIZE as usize,
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT,
                &scope,
                semaphore.clone(),
                false,
            )
            .await;

            scope.synchronize().await.unwrap();
            tracing::info!(
                "new traces generated in ( inaccurate, needs warmup ) {:?}",
                now.elapsed()
            );

            let num_dense_cols = jagged_trace_data.start_indices.len() - 1;
            tracing::info!("num dense cols: {}", num_dense_cols);

            let z_row_device = DevicePoint::from_host(&z_row, &scope).unwrap().into_inner();
            let z_col_device = DevicePoint::from_host(&z_col, &scope).unwrap().into_inner();

            let total_len = jagged_trace_data.dense_data.dense.len() / 2;
            tracing::info!("total len: {}", total_len);
            let zerocheck_eval = evaluate_jagged_mle_chunked(
                jagged_trace_data,
                z_row_device,
                z_col_device,
                num_dense_cols,
                total_len,
                jagged_eval_kernel_chunked_felt,
            );

            let zerocheck_eval_host = DeviceTensor::from_raw(zerocheck_eval).to_host().unwrap();
            assert_eq!(old_tracegen_eval, zerocheck_eval_host.as_slice()[0]);
        })
        .await;
    }

    #[tokio::test]
    async fn test_fill_buf() {
        let mut rng = StdRng::seed_from_u64(5);
        let val = rng.gen::<u32>();

        let randoms = vec![val; 1024];

        run_in_place(|scope| async move {
            let copied_buf =
                DeviceBuffer::from_host(&Buffer::from(randoms), &scope).unwrap().into_inner();

            let mut generated_buf: Buffer<u32, _> = Buffer::with_capacity_in(1024, scope.clone());
            fill_buf(generated_buf.as_mut_ptr(), val, 1024, 11, &scope);

            unsafe {
                generated_buf.set_len(1024);
            }

            let host_copied_buf = DeviceBuffer::from_raw(copied_buf).to_host().unwrap();
            let host_generated_buf = DeviceBuffer::from_raw(generated_buf).to_host().unwrap();

            assert_eq!(host_copied_buf.as_slice(), host_generated_buf.as_slice());
        })
        .await;
    }

    /// A host trace uploaded row-major and transposed straight into the dense buffer
    /// (`RealTrace::RowMajor`) must produce the same jagged layout, bit for bit, as the
    /// column-major copy path, including heights that are not multiples of the 32-row tile.
    #[tokio::test]
    #[serial]
    async fn test_row_major_traces_match_column_major() {
        init_tracer();
        run_in_place(|scope| async move {
            let (log_stacking_height, max_log_row_count) = (10u32, 12u32);
            let shapes = [("A", 1000usize, 7usize), ("B", 64, 33), ("C", 4096, 1), ("D", 37, 100)];
            let mut rng = StdRng::seed_from_u64(7);
            let mut row_major = BTreeMap::new();
            let mut col_major = BTreeMap::new();
            for (name, height, width) in shapes {
                let host: Vec<Felt> = (0..height * width)
                    .map(|_| Felt::from_canonical_u32(rng.gen_range(0..2013265921)))
                    .collect();
                let buf =
                    DeviceBuffer::from_host(&Buffer::from(host), &scope).unwrap().into_inner();
                let dims: slop_tensor::Dimensions = [height, width].try_into().unwrap();
                let rows = Tensor { storage: buf, dimensions: dims };
                let cols = DeviceTensor::from_raw(rows.clone()).transpose().into_inner();
                row_major.insert(name.to_string(), Trace::Real(RealTrace::RowMajor(rows)));
                col_major.insert(name.to_string(), Trace::Real(Mle::new(cols).into()));
            }
            row_major.insert("E".to_string(), Trace::Padding(3));
            col_major.insert("E".to_string(), Trace::Padding(3));

            let mut outputs = Vec::new();
            for traces in [row_major, col_major] {
                let capacity = 1 << 20;
                let mut dense: Buffer<Felt, TaskScope> =
                    Buffer::with_capacity_in(capacity, scope.clone());
                let mut col_index: Buffer<u32, TaskScope> =
                    Buffer::with_capacity_in(capacity >> 1, scope.clone());
                let mut start_indices: Buffer<u32, TaskScope> =
                    Buffer::with_capacity_in(1024, scope.clone());
                let mut heights = Vec::new();
                unsafe {
                    dense.assume_init();
                    col_index.assume_init();
                    start_indices.assume_init();
                }
                let (offset, cols, ..) = generate_jagged_traces(
                    &mut dense,
                    &mut col_index,
                    &mut start_indices,
                    &mut heights,
                    traces,
                    0,
                    0,
                    log_stacking_height,
                    max_log_row_count,
                )
                .await;
                unsafe {
                    dense.set_len(offset);
                    col_index.set_len(offset >> 1);
                    start_indices.set_len(cols + 1);
                }
                let dense = DeviceBuffer::from_raw(dense).to_host().unwrap();
                let col_index = DeviceBuffer::from_raw(col_index).to_host().unwrap();
                let start_indices = DeviceBuffer::from_raw(start_indices).to_host().unwrap();
                outputs.push((dense.to_vec(), col_index.to_vec(), start_indices.to_vec(), heights));
            }
            assert!(outputs[0] == outputs[1]);
        })
        .await;
    }

    /// Tests the "Perfect multiple of 2^{}" edge case in generate_jagged_traces.
    /// Constructs traces whose total size is exactly 2^log_stacking_height, builds a
    /// JaggedTraceMle, evaluates it via the GPU pipeline, and compares against a CPU reference.
    #[tokio::test]
    #[serial]
    async fn test_generate_jagged_traces_perfect_multiple() {
        init_tracer();
        run_in_place(|scope| async move {
            let log_stacking_height = 3u32;
            let max_log_row_count = 4u32;
            let num_rows = 8usize; // 2^3
            let num_cols = 1usize;
            let trace_size = num_rows * num_cols; // 8 = 2^3, perfect multiple
            assert_eq!(trace_size, 1 << log_stacking_height);

            let mut rng = StdRng::seed_from_u64(42);

            // Build a trace Mle on device.
            let host_data: Vec<Felt> =
                (0..trace_size).map(|i| Felt::from_canonical_u32(i as u32 + 1)).collect();
            let host_buf = Buffer::from(host_data.clone());
            let device_buf = DeviceBuffer::from_host(&host_buf, &scope).unwrap().into_inner();
            let dims: slop_tensor::Dimensions = [num_cols, num_rows].try_into().unwrap();
            let tensor = Tensor { storage: device_buf, dimensions: dims };
            let mle: Mle<Felt, TaskScope> = Mle::new(tensor);

            let mut traces = BTreeMap::new();
            traces.insert("TestChip".to_string(), Trace::Real(mle.into()));

            // Allocate device buffers.
            let mut dense_data: Buffer<Felt, TaskScope> =
                Buffer::with_capacity_in(trace_size * 2, scope.clone());
            let mut col_index: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(trace_size, scope.clone());
            let mut start_indices: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(16, scope.clone());
            let mut column_heights: Vec<u32> = Vec::new();

            unsafe {
                dense_data.assume_init();
                col_index.assume_init();
                start_indices.assume_init();
            }

            let (final_offset, final_cols, padding, prep_padding_col_count, table_index) =
                generate_jagged_traces(
                    &mut dense_data,
                    &mut col_index,
                    &mut start_indices,
                    &mut column_heights,
                    traces,
                    0,
                    0,
                    log_stacking_height,
                    max_log_row_count,
                )
                .await;

            assert_eq!(padding, 0, "Expected zero padding for perfect multiple");

            // Set buffer lengths to match actual data.
            unsafe {
                dense_data.set_len(final_offset);
                col_index.set_len(final_offset >> 1);
                start_indices.set_len(final_cols + 1);
            }

            // Build a JaggedTraceMle for evaluation.
            let trace_dense_data = TraceDenseData {
                dense: dense_data,
                preprocessed_offset: final_offset,
                preprocessed_cols: final_cols,
                preprocessed_table_index: table_index,
                main_table_index: BTreeMap::new(),
                preprocessed_padding: padding,
                main_padding: 0,
                prep_padding_col_count,
                main_padding_col_count: 0,
            };
            let column_heights_dev =
                DeviceBuffer::from_host_slice(&column_heights, &scope).unwrap().into_inner();
            let jagged_trace_mle =
                JaggedTraceMle::new(trace_dense_data, col_index, start_indices, column_heights_dev);

            // Evaluate the jagged MLE at a random point using the GPU pipeline.
            let z_row: Point<Ext, _> = Point::rand(&mut rng, max_log_row_count);
            let gpu_evals = evaluate_traces(&jagged_trace_mle, &z_row);

            // Compute reference evaluations on CPU using standard Mle::eval_at.
            let max_rows = 1usize << max_log_row_count;
            for (col, &eval) in gpu_evals.iter().enumerate().take(num_cols) {
                let col_start = col * num_rows;
                let col_end = col_start + num_rows;
                let col_data = &host_data[col_start..col_end];

                // Pad column to 2^max_log_row_count rows (zeros beyond num_rows).
                let mut padded: Vec<Felt> = col_data.to_vec();
                padded.resize(max_rows, Felt::zero());
                let cpu_mle = Mle::<Felt, _>::from_buffer(Buffer::from(padded));
                let expected = cpu_mle.eval_at(&z_row).evaluations().as_slice()[0];

                assert_eq!(
                    eval, expected,
                    "Column {col} evaluation mismatch: GPU={:?}, CPU={:?}",
                    eval, expected
                );
            }
        })
        .await;
    }

    /// Same evaluation test but with a NON-perfect-multiple trace size (goes through the normal
    /// padding path). This should pass, confirming the bug is specific to the perfect-multiple path.
    #[tokio::test]
    #[serial]
    async fn test_generate_jagged_traces_not_perfect_multiple() {
        init_tracer();
        run_in_place(|scope| async move {
            let log_stacking_height = 3u32;
            let max_log_row_count = 4u32;
            let num_rows = 4usize;
            let num_cols = 1usize;
            let trace_size = num_rows * num_cols; // 4, NOT a multiple of 2^3=8
            assert_ne!(trace_size % (1 << log_stacking_height), 0);

            let mut rng = StdRng::seed_from_u64(42);

            let host_data: Vec<Felt> =
                (0..trace_size).map(|i| Felt::from_canonical_u32(i as u32 + 1)).collect();
            let host_buf = Buffer::from(host_data.clone());
            let device_buf = DeviceBuffer::from_host(&host_buf, &scope).unwrap().into_inner();
            let dims: slop_tensor::Dimensions = [num_cols, num_rows].try_into().unwrap();
            let tensor = Tensor { storage: device_buf, dimensions: dims };
            let mle: Mle<Felt, TaskScope> = Mle::new(tensor);

            let mut traces = BTreeMap::new();
            traces.insert("TestChip".to_string(), Trace::Real(mle.into()));

            let mut dense_data: Buffer<Felt, TaskScope> =
                Buffer::with_capacity_in(trace_size * 4, scope.clone());
            let mut col_index: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(trace_size * 2, scope.clone());
            let mut start_indices: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(16, scope.clone());
            let mut column_heights: Vec<u32> = Vec::new();

            unsafe {
                dense_data.assume_init();
                col_index.assume_init();
                start_indices.assume_init();
            }

            let (final_offset, final_cols, padding, prep_padding_col_count, table_index) =
                generate_jagged_traces(
                    &mut dense_data,
                    &mut col_index,
                    &mut start_indices,
                    &mut column_heights,
                    traces,
                    0,
                    0,
                    log_stacking_height,
                    max_log_row_count,
                )
                .await;

            assert!(padding > 0, "Expected non-zero padding for non-perfect-multiple");

            unsafe {
                dense_data.set_len(final_offset);
                col_index.set_len(final_offset >> 1);
                start_indices.set_len(final_cols + 1);
            }

            let trace_dense_data = TraceDenseData {
                dense: dense_data,
                preprocessed_offset: final_offset,
                preprocessed_cols: final_cols,
                preprocessed_table_index: table_index,
                main_table_index: BTreeMap::new(),
                preprocessed_padding: padding,
                main_padding: 0,
                prep_padding_col_count,
                main_padding_col_count: 0,
            };
            let column_heights_dev =
                DeviceBuffer::from_host_slice(&column_heights, &scope).unwrap().into_inner();
            let jagged_trace_mle =
                JaggedTraceMle::new(trace_dense_data, col_index, start_indices, column_heights_dev);

            let z_row: Point<Ext, _> = Point::rand(&mut rng, max_log_row_count);
            let gpu_evals = evaluate_traces(&jagged_trace_mle, &z_row);

            // Only check the real columns (skip padding columns).
            let max_rows = 1usize << max_log_row_count;
            for (col, &eval) in gpu_evals.iter().enumerate().take(num_cols) {
                let col_start = col * num_rows;
                let col_end = col_start + num_rows;
                let col_data = &host_data[col_start..col_end];

                // Pad column to 2^max_log_row_count rows (zeros beyond num_rows).
                let mut padded: Vec<Felt> = col_data.to_vec();
                padded.resize(max_rows, Felt::zero());
                let cpu_mle = Mle::<Felt, _>::from_buffer(Buffer::from(padded));
                let expected = cpu_mle.eval_at(&z_row).evaluations().as_slice()[0];

                assert_eq!(
                    eval, expected,
                    "Column {col} evaluation mismatch: GPU={:?}, CPU={:?}",
                    eval, expected
                );
            }
        })
        .await;
    }

    #[tokio::test]
    async fn test_count_and_add() {
        init_tracer();

        let mut rng = StdRng::seed_from_u64(5);
        let len = 1 << 20;
        let mut randoms = Vec::with_capacity(len * 6);
        for _ in 0..4 * len {
            randoms.push(Felt::from_canonical_u8(rng.gen::<u8>()));
        }
        for _ in 0..len {
            randoms.push(Felt::from_canonical_u8(rng.gen::<u8>() % 64));
        }
        for _ in 0..len {
            randoms.push(Felt::from_canonical_u8(rng.gen::<u8>() % 2));
        }
        let mut cnt = vec![0u32; 320];
        for i in 0..len {
            if randoms[5 * len + i].as_canonical_u32() == 1 {
                cnt[randoms[i].as_canonical_u32() as usize] += 1;
                cnt[randoms[len + i].as_canonical_u32() as usize] += 1;
                cnt[randoms[2 * len + i].as_canonical_u32() as usize] += 1;
                cnt[randoms[3 * len + i].as_canonical_u32() as usize] += 1;
                cnt[randoms[4 * len + i].as_canonical_u32() as usize + 256] += 1;
            }
        }

        run_in_place(|scope| async move {
            let random_buf =
                DeviceBuffer::from_host(&Buffer::from(randoms), &scope).unwrap().into_inner();
            scope.synchronize().await.unwrap();

            let t = std::time::Instant::now();
            let mut cnt_buf = Tensor::<u32, TaskScope>::zeros_in([320], scope.clone());
            count_and_add(cnt_buf.as_mut_ptr(), random_buf.as_ptr(), len, &scope);
            let final_cnt_host =
                DeviceTensor::from_raw(cnt_buf).to_host().unwrap().into_buffer().to_vec();

            tracing::info!("elapsed time for [1 << 20] x [6] elements: {:?}", t.elapsed());

            assert_eq!(cnt, final_cnt_host);
        })
        .await;
    }
}

/// E-W1b-10 (I6): the pinned trace buffer bounds check.
#[cfg(all(test, target_os = "macos"))]
mod pinned_buffer_bounds_tests {
    use super::*;

    #[test]
    fn host_traces_that_fit_are_accepted_and_recorded() {
        check_host_traces_fit("main", 0, 0);
        check_host_traces_fit("main", 100, 100);
        // Recorded as 100 % (other tests in the process may record too, never more than 100 %).
        assert_eq!(pinned_trace_buffer_high_water().host_traces, (100, 100));
        note_pinned_trace_buffer_use(7, 8);
        let (used, len) = pinned_trace_buffer_high_water().staged;
        assert!(len > 0 && used * 8 >= 7 * len, "{used} of {len}");
    }

    #[test]
    #[should_panic(expected = "pinned trace buffer holds 100 felts (E-W1b-10)")]
    fn host_traces_past_the_buffer_are_refused() {
        check_host_traces_fit("main", 101, 100);
    }

    #[test]
    fn padded_traces_that_fit_the_device_buffer_are_accepted() {
        check_device_dense_fits("main", 0, 0);
        check_device_dense_fits("main", 1 << 21, 1 << 21);
    }

    #[test]
    #[should_panic(expected = "the main traces padded to the stacking height need 4194304 felts \
                               but the device dense trace buffer holds 2097152 felts (E-W2-8)")]
    fn padded_traces_past_the_device_buffer_are_refused() {
        check_device_dense_fits("main", 1 << 22, 1 << 21);
    }
}
