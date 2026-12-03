//! Kernel launches on Metal (H1c; PLAN sections 3.1 "Launch", 3.3 and 3.5).
//!
//! `cuda_launch_kernel(kernel, grid, block, args, shmem, stream)` becomes one dispatch in the
//! stream's open command buffer:
//!
//! - **Kernel and pipeline.** `kernel` is a getter's tagged id (H2's table): its [`KernelDesc`]
//!   comes from [`launchable_kernel`], which panics with the kernel's name when it is not ported.
//!   The pipeline comes from H1d's PSO cache by kernel **name** (E-W1-8), once per kernel id, and
//!   is then kept in a per-id slot, so a launch never takes the cache's mutex again (about
//!   0.77 µs per call with 8 contending threads, E-W1-8).
//! - **Parameters** (PLAN 3.3). CUDA passes `void** args`, one pointer per parameter. They are
//!   packed in declaration order into one C-layout `Params` struct (each field at its natural
//!   alignment, the size rounded up to the largest alignment), at most 4,096 bytes, bound with
//!   `setBytes` at `[[buffer(0)]]`. A device pointer is its `gpuAddress` (H1a), packed as 8
//!   bytes.
//! - **Checks on every launch** (PLAN 3.1, E13): the block is no larger than the PSO's
//!   `maxTotalThreadsPerThreadgroup`; for `simd32` kernels it is a multiple of the PSO's
//!   `threadExecutionWidth`; static plus dynamic threadgroup memory (the dynamic size rounded up
//!   to 16 bytes, F3) is at most 32,768 bytes (and the device's limit); every grid dimension
//!   (threadgroups × threads) fits the 32-bit `thread_position_in_grid`. A failed check is an
//!   error that names the kernel; nothing is encoded. A grid with a zero dimension encodes
//!   nothing and succeeds (the SYCL backend's rule, `sycl/runtime.cpp:1053`).
//! - **Encoding** goes through the stream's serial compute encoder ([`Stream::encode_compute`],
//!   H1b), never an encoder of its own, so the stream's order waits and fences apply. Between
//!   two dispatches of one encoder a `memoryBarrierWithScope:MTLBarrierScopeBuffers` is encoded
//!   (PLAN 3.5: free insurance; the serial encoder already orders `gpuAddress`-only write→read,
//!   E12). In heap mode (H1e) the encoder declares the heaps with `use_resident` once, and again
//!   only when that declaration is no longer current. The PSO and the threadgroup memory length
//!   are set only when they change within the encoder.
//! - **Flush rule** (PLAN 3.5, E-W1-6): a command buffer is committed after
//!   [`dispatches_per_command_buffer`] dispatches (2,048, `SP1_METAL_DISPATCHES_PER_CB`), never
//!   per launch. Every other flush (sync, D2H to pageable memory, event record, query, host
//!   callback) is a stream or copy operation (H1b, `copy.rs`).
//! - **Fault word** (PLAN 3.5, 4.11, E-W1-11; F3's `SP1_FAULT_ARG`). Every dispatch binds a word
//!   of its own at `[[buffer(30)]]`: each command buffer that has launches owns a page of
//!   [`dispatches_per_command_buffer`] zeroed words, and the n-th launch in it gets word n. After
//!   the command buffer completes, [`check_faults`] reads the page; a non-zero word becomes the
//!   process-wide sticky device error (as a device fault poisons a CUDA context), naming the
//!   kernel, the stream and the fault bits. The pages are checked at every host wait the runtime
//!   makes (stream, event and device synchronize, stream and event query, copies that wait,
//!   including a copy that finds its stream idle, which first settles the stream's last command
//!   buffers) and whenever a command buffer takes a new page, so in release mode a fault is
//!   reported at the next stage boundary. With `SP1_METAL_DEBUG=1` every launch commits and
//!   waits for its command buffer and then checks its word, so the failing launch itself
//!   returns the error.
//! - **Debug pointer check** (H1e, PLAN 3.3). With `SP1_METAL_DEBUG=1` every device pointer
//!   packed into the parameters (the `Ptr` arguments, and every 8-byte word of a
//!   `Bytes { ptrs: true }` argument) must resolve in the address map and be resident, and in
//!   heap mode be covered by the encoder's declaration ([`residency::check_pointers`]). A
//!   failure is an error naming the kernel, the argument and the pointer; nothing is encoded.
//!   Lengths are not known from the arguments, so the check is for the address only
//!   (E-W1-7). **Deviation from PLAN 3.3:** in release mode no pointer is resolved (the
//!   pointers are not even collected); an unmapped non-null pointer is packed and dispatched as
//!   CUDA would, and its kernel reads whatever the GPU address holds. The interval-map lookup
//!   per pointer is a lock and a search per argument on the hot path; the debug mode is the
//!   check.
//!
//! The `SP1_METAL_PROFILE` counters (host waits, readbacks, host callbacks; PLAN 3.1
//! "Profiling", E11) live in [`profile`].

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex, OnceLock};

use metal::foreign_types::ForeignTypeRef;
use metal::objc::runtime::{Object, Sel};
use metal::objc::Message;
use metal::{
    Buffer, CommandBuffer, CommandBufferRef, ComputeCommandEncoderRef, MTLCommandBufferStatus,
    MTLResourceOptions, MTLSize,
};

use super::kernels::{launchable_kernel, ArgKind, KernelDesc, KERNEL_COUNT};
use super::pso::{self, Pipeline};
use super::residency::{self, Declared};
use super::status;
use super::stream::{self, Stream};
use super::timeline;
use crate::runtime::{CudaRustError, CudaStreamHandle, Dim3, KernelPtr};

/// The buffer index of the kernel's `Params` struct (PLAN 3.3).
pub const PARAMS_BUFFER_INDEX: u64 = 0;

/// The buffer index of the fault word (F3's `SP1_FAULT_BUFFER_INDEX`).
pub const FAULT_BUFFER_INDEX: u64 = 30;

/// The largest `Params` struct: Metal's `setBytes` limit.
pub const MAX_PARAMS_BYTES: usize = 4096;

/// The threadgroup memory limit of the port (PLAN 4.5): static plus dynamic, per threadgroup.
pub const MAX_THREADGROUP_MEMORY: u64 = 32 * 1024;

/// Overrides the dispatches per command buffer (PLAN 3.7).
pub const DISPATCHES_ENV: &str = "SP1_METAL_DISPATCHES_PER_CB";

/// The default dispatches per command buffer (PLAN 3.5; risc0 measured no encoding limit up to
/// 262,144 and chose 2,048 to bound the latency of the first committed work).
pub const DEFAULT_DISPATCHES_PER_CB: u32 = 2048;

/// The largest accepted `SP1_METAL_DISPATCHES_PER_CB` (a fault page is 4 bytes per dispatch).
pub const MAX_DISPATCHES_PER_CB: u32 = 1 << 16;

/// The largest index `thread_position_in_grid` (a `uint`) can hold per dimension, plus one.
const MAX_GRID_THREADS: u64 = 1 << 32;

/// `MTLBarrierScopeBuffers`.
const BARRIER_SCOPE_BUFFERS: u64 = 1;

/// Dispatches after which a command buffer is committed: `SP1_METAL_DISPATCHES_PER_CB`
/// (1..=65,536), else [`DEFAULT_DISPATCHES_PER_CB`]. An invalid value panics with the accepted
/// range rather than being ignored. Read once.
pub fn dispatches_per_command_buffer() -> u32 {
    static CAP: OnceLock<u32> = OnceLock::new();
    *CAP.get_or_init(|| parse_dispatches(std::env::var(DISPATCHES_ENV).ok().as_deref()))
}

/// The value of `SP1_METAL_DISPATCHES_PER_CB` (`None`: unset).
pub fn parse_dispatches(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        None | Some("") => DEFAULT_DISPATCHES_PER_CB,
        Some(v) => match v.parse::<u32>() {
            Ok(n) if (1..=MAX_DISPATCHES_PER_CB).contains(&n) => n,
            _ => panic!(
                "sp1-gpu (Metal): {DISPATCHES_ENV}={v:?}: expected 1..={MAX_DISPATCHES_PER_CB}"
            ),
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Per command buffer and per encoder state (kept in the stream's open command buffer)
// ---------------------------------------------------------------------------------------------

/// The launch layer's state of one open command buffer, kept by the stream ([`ComputePass`]
/// hands it to the launcher). It holds the command buffer's fault page and the bindings of its
/// open compute encoder.
///
/// [`ComputePass`]: super::stream::ComputePass
#[derive(Default)]
pub struct CommandBufferState {
    page: Option<Arc<FaultPage>>,
    encoder: EncoderState,
    /// Bytes of pageable uploads staged into this command buffer (`copy.rs`): it is committed
    /// once they reach [`super::copy::STAGING_FLUSH_BYTES`].
    pub(crate) staged_bytes: u64,
    /// WH1: the stream's launches since its last commit other than an eager one, before this
    /// command buffer's first (0 without eager commit). A fault's launch index adds it.
    launch_base: usize,
}

/// What the open compute encoder has bound and declared.
#[derive(Default)]
struct EncoderState {
    /// Heap mode: what `use_resident` declared on this encoder (None: not called yet).
    declared: Option<Declared>,
    /// The PSO bound last (its object pointer; 0: none).
    pso: usize,
    /// The threadgroup memory length at index 0 set last.
    tg_len: u64,
    /// A dispatch has been encoded: the next one is preceded by a barrier.
    dispatched: bool,
}

impl CommandBufferState {
    /// WH1: the state of a command buffer opened after `launch_base` launches went out in
    /// eagerly committed command buffers since the stream's last other commit.
    pub(crate) fn starting_at(launch_base: usize) -> Self {
        Self { launch_base, ..Default::default() }
    }

    /// WH1: see [`Self::starting_at`].
    pub(crate) fn launch_base(&self) -> usize {
        self.launch_base
    }

    /// The stream opened a new compute encoder: nothing is bound or declared on it yet.
    pub(crate) fn new_compute_encoder(&mut self) {
        self.encoder = EncoderState::default();
    }

    /// The launches encoded into this command buffer so far.
    pub fn launches(&self) -> usize {
        self.page.as_ref().map_or(0, |p| p.used())
    }

    /// O1, `SP1_GPU_KERNEL_PROFILE`: the pass descriptor of the compute encoder for the next
    /// launch, which samples the GPU timestamp at the encoder's start and end into the command
    /// buffer's page (creating the page). `None` when the page has no sample buffer or the
    /// launch is past its sampled slots (the launch is not timed and is counted as a dispatch
    /// without valid samples), or the page is full (the launch flushes and retries).
    pub(crate) fn kernel_profile_pass(
        &mut self,
        cb: &CommandBufferRef,
        stream: u64,
    ) -> Option<metal::ComputePassDescriptor> {
        let base = self.launch_base;
        let page = self.page.get_or_insert_with(|| new_page(cb, stream, base));
        let (samples, slots) = page.samples.as_ref()?;
        let slot = page.used();
        (slot < page.capacity && slot < *slots).then(|| timeline::sampled_pass(samples, slot))
    }
}

// ---------------------------------------------------------------------------------------------
// Fault pages
// ---------------------------------------------------------------------------------------------

/// The fault words of one command buffer: word n belongs to its n-th launch.
struct FaultPage {
    buffer: Buffer,
    /// The command buffer (retained, so its address is not reused while the page is pending).
    cb: CommandBuffer,
    stream: u64,
    /// WH1: the stream's launches before this command buffer's first since its last commit
    /// other than an eager one (fault messages count from there).
    base: usize,
    /// The kernel of each launch, in order; its length is the words in use.
    names: Mutex<Vec<&'static str>>,
    capacity: usize,
    /// O1, `SP1_GPU_KERNEL_PROFILE` only: two GPU timestamps for each of the first `.1`
    /// launches, and each launch's thread count and first parameter bytes (for the timeline's
    /// per-dispatch records).
    samples: Option<(metal::CounterSampleBuffer, usize)>,
    launches: Mutex<Vec<timeline::Launch>>,
}

// SAFETY: Metal buffers and command buffers may be used from any thread; the page's words are
// only read on the CPU after its command buffer completed, and `names` is behind a mutex.
unsafe impl Send for FaultPage {}
// SAFETY: as above.
unsafe impl Sync for FaultPage {}

impl FaultPage {
    fn used(&self) -> usize {
        self.names.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// The words of the page's launches. Only valid once its command buffer completed.
    fn words(&self) -> Vec<u32> {
        let used = self.used();
        // SAFETY: a shared buffer of `capacity` u32, written by the GPU only while the command
        // buffer ran.
        unsafe { std::slice::from_raw_parts(self.buffer.contents() as *const u32, used) }.to_vec()
    }
}

/// Pages whose command buffers have not been seen complete, and zeroed pages ready for reuse.
struct Pages {
    pending: Vec<Arc<FaultPage>>,
    free: Vec<Buffer>,
}

static PAGES: Mutex<Pages> = Mutex::new(Pages { pending: Vec::new(), free: Vec::new() });

/// Free pages kept for reuse; more are released.
const FREE_PAGES_KEPT: usize = 256;

fn pages() -> std::sync::MutexGuard<'static, Pages> {
    PAGES.lock().unwrap_or_else(|e| e.into_inner())
}

/// A new page for `cb`, registered as pending. Completed pages are checked first.
fn new_page(cb: &CommandBufferRef, stream: u64, base: usize) -> Arc<FaultPage> {
    check_faults();
    let capacity = dispatches_per_command_buffer() as usize;
    let bytes = (capacity * 4) as u64;
    let reused = {
        let mut p = pages();
        p.free.pop()
    };
    let buffer = match reused {
        Some(b) if b.length() == bytes => b,
        _ => stream::device().new_buffer(
            bytes,
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
        ),
    };
    // A fresh shared buffer is zero; a reused page was zeroed when it was returned.
    let page = Arc::new(FaultPage {
        buffer,
        cb: cb.to_owned(),
        stream,
        base,
        names: Mutex::new(Vec::with_capacity(64)),
        capacity,
        samples: if timeline::kernel_profile_enabled() {
            timeline::new_sample_buffer(capacity)
        } else {
            None
        },
        launches: Mutex::new(Vec::new()),
    });
    pages().pending.push(Arc::clone(&page));
    page
}

/// What a fault word's bits mean (F3's codes in `compat.h`).
pub fn describe_fault(word: u32) -> String {
    const NAMES: [(u32, &str); 5] = [
        (1 << 0, "assert"),
        (1 << 1, "trap"),
        (1 << 2, "index clamped"),
        (1 << 3, "SIMD-group not 32 wide"),
        (1 << 4, "launch shape"),
    ];
    let mut parts: Vec<String> =
        NAMES.iter().filter(|(bit, _)| word & bit != 0).map(|(_, n)| n.to_string()).collect();
    let kernel = word & !0xFF;
    if kernel != 0 {
        parts.push(format!("kernel-specific {kernel:#x}"));
    }
    let unknown = word & 0xE0;
    if unknown != 0 {
        parts.push(format!("unknown {unknown:#x}"));
    }
    parts.join(", ")
}

/// Reads the fault pages of every command buffer that has completed; the first non-zero word
/// becomes the process-wide sticky device error, which every later runtime call returns.
/// Returns the number of faults found. The runtime calls it at every host wait; it never waits.
pub fn check_faults() -> usize {
    let done: Vec<Arc<FaultPage>> = {
        let mut p = pages();
        let failed = stream::device_error().is_some();
        let mut done = Vec::new();
        p.pending.retain(|page| {
            let finished = matches!(
                page.cb.status(),
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
            );
            // A command buffer dropped uncommitted after an error never completes.
            let abandoned = failed && page.cb.status() == MTLCommandBufferStatus::NotEnqueued;
            if finished || abandoned {
                done.push(Arc::clone(page));
            }
            !(finished || abandoned)
        });
        done
    };
    let mut faults = 0;
    for page in &done {
        if page.cb.status() == MTLCommandBufferStatus::NotEnqueued {
            continue;
        }
        let words = page.words();
        let names = page.names.lock().unwrap_or_else(|e| e.into_inner());
        match &page.samples {
            Some((samples, slots)) => {
                let launches = page.launches.lock().unwrap_or_else(|e| e.into_inner());
                timeline::add_dispatches(samples, *slots, &names, &launches);
            }
            // O1: a command buffer Metal gave no sample buffer is not silently left out.
            None if timeline::kernel_profile_enabled() => timeline::add_unsampled(names.len()),
            None => {}
        }
        for (i, &word) in words.iter().enumerate() {
            if word != 0 {
                faults += 1;
                profile::count_fault();
                // WH1: with eager commit the launch's index counts from the stream's last other
                // commit, as with one batched command buffer; its own command buffer is named too.
                let at = if page.base == 0 {
                    format!("launch {i} of its command buffer")
                } else {
                    format!(
                        "launch {} since the stream's last batched commit; {i} of its eagerly \
                         started command buffer",
                        page.base + i
                    )
                };
                stream::set_device_error(status::error(format!(
                    "sp1-gpu (Metal): kernel {} ({at} on stream {}) raised fault word {word:#x} \
                     ({})",
                    names[i],
                    page.stream,
                    describe_fault(word)
                )));
            }
        }
    }
    let mut p = pages();
    for page in done {
        let Ok(page) = Arc::try_unwrap(page) else { continue };
        // The stream may still hold the page of a command buffer it abandoned; it is dropped
        // with it then. Only complete pages come here.
        let used = page.names.into_inner().unwrap_or_else(|e| e.into_inner()).len();
        if p.free.len() < FREE_PAGES_KEPT && page.cb.status() != MTLCommandBufferStatus::NotEnqueued
        {
            // SAFETY: the command buffer completed, so the GPU no longer writes the page.
            unsafe { std::ptr::write_bytes(page.buffer.contents() as *mut u32, 0, used) };
            p.free.push(page.buffer);
        }
    }
    faults
}

/// The fault pages whose command buffers have not been seen complete (for tests).
#[doc(hidden)]
pub fn pending_fault_pages() -> usize {
    pages().pending.len()
}

// ---------------------------------------------------------------------------------------------
// Parameter packing (PLAN 3.3)
// ---------------------------------------------------------------------------------------------

/// A packed `Params` struct, 16-byte aligned as Metal's `setBytes` data may be read.
/// Only its first `len` bytes are initialized (zeroed, then the arguments copied in), so a
/// launch does not clear all 4,096.
#[repr(C, align(16))]
pub struct Params {
    bytes: [MaybeUninit<u8>; MAX_PARAMS_BYTES],
    len: usize,
}

impl Params {
    /// The packed bytes.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: the first `len` bytes were initialized by `pack`.
        unsafe { std::slice::from_raw_parts(self.bytes.as_ptr() as *const u8, self.len) }
    }

    fn word(&self, offset: usize) -> u64 {
        u64::from_ne_bytes(self.as_bytes()[offset..offset + 8].try_into().unwrap())
    }
}

/// The C layout of `kinds`: each field's offset, and the struct's size (rounded up to its
/// largest alignment), as MSL lays out the kernel's `Params` struct.
pub fn layout(kinds: &[ArgKind]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(kinds.len());
    let mut end = 0usize;
    let mut align = 1usize;
    for kind in kinds {
        let a = kind.align().max(1);
        let offset = end.next_multiple_of(a);
        offsets.push(offset);
        end = offset + kind.size();
        align = align.max(a);
    }
    (offsets, end.next_multiple_of(align))
}

/// Packs the parameters `args` (CUDA's `void** args`: `args[i]` points at parameter i) of a kernel
/// whose parameters are `kinds` into a `Params` struct, and collects its device pointers as
/// `(argument, address)`: the `Ptr` arguments and, for `Bytes { ptrs: true }`, every 8-byte word
/// (for `BytesPtrPrefix`, its first `ptr_words` words).
///
/// # Safety
///
/// `args` points at `kinds.len()` pointers, each valid for a read of its kind's size.
pub unsafe fn pack(
    name: &str,
    kinds: &[ArgKind],
    args: *const *mut c_void,
    ptrs: &mut Vec<(usize, u64)>,
) -> Result<Params, String> {
    // SAFETY: the caller's contract.
    unsafe { pack_into(name, kinds, args, Some(ptrs)) }
}

/// [`pack`], collecting the device pointers only when `ptrs` is given (`SP1_METAL_DEBUG`).
///
/// # Safety
///
/// As [`pack`].
unsafe fn pack_into(
    name: &str,
    kinds: &[ArgKind],
    args: *const *mut c_void,
    mut ptrs: Option<&mut Vec<(usize, u64)>>,
) -> Result<Params, String> {
    let (offsets, size) = layout(kinds);
    if size > MAX_PARAMS_BYTES {
        return Err(format!(
            "kernel {name}: its parameters take {size} bytes, more than setBytes' \
             {MAX_PARAMS_BYTES}"
        ));
    }
    if !kinds.is_empty() && args.is_null() {
        return Err(format!("kernel {name}: null argument array for {} parameters", kinds.len()));
    }
    let mut params = Params { bytes: [MaybeUninit::uninit(); MAX_PARAMS_BYTES], len: size };
    // SAFETY: `size` <= MAX_PARAMS_BYTES (checked). Zeroed so that padding bytes are defined.
    unsafe { std::ptr::write_bytes(params.bytes.as_mut_ptr(), 0, size) };
    for (i, (kind, &offset)) in kinds.iter().zip(&offsets).enumerate() {
        // SAFETY: `args` has `kinds.len()` entries (the caller's contract).
        let src = unsafe { *args.add(i) } as *const u8;
        if src.is_null() {
            return Err(format!("kernel {name}: argument {i} is a null pointer"));
        }
        let n = kind.size();
        // SAFETY: the caller's contract; the destination is inside `bytes` (size checked).
        unsafe {
            std::ptr::copy_nonoverlapping(src, params.bytes.as_mut_ptr().add(offset) as *mut u8, n);
        }
        let Some(ptrs) = ptrs.as_deref_mut() else { continue };
        match kind {
            ArgKind::Ptr => ptrs.push((i, params.word(offset))),
            ArgKind::Bytes { ptrs: true, size, .. } => {
                let start = offset.next_multiple_of(8);
                let end = offset + *size as usize;
                let mut w = start;
                while w + 8 <= end {
                    ptrs.push((i, params.word(w)));
                    w += 8;
                }
            }
            ArgKind::BytesPtrPrefix { ptr_words, .. } => {
                // The struct is 8-aligned (checked by the table generator), so its words start at
                // `offset`.
                for k in 0..*ptr_words as usize {
                    ptrs.push((i, params.word(offset + 8 * k)));
                }
            }
            _ => {}
        }
    }
    Ok(params)
}

// ---------------------------------------------------------------------------------------------
// Launch checks
// ---------------------------------------------------------------------------------------------

/// The limits a launch is checked against.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// The PSO's `maxTotalThreadsPerThreadgroup`.
    pub max_threads: u32,
    /// The PSO's `threadExecutionWidth`.
    pub execution_width: u32,
    /// The PSO's `staticThreadgroupMemoryLength`.
    pub static_tg_bytes: u32,
    /// The kernel assumes 32-wide SIMD-groups.
    pub simd32: bool,
    /// The threadgroup memory limit (the port's 32 KiB, or the device's limit when lower).
    pub max_tg_bytes: u64,
}

impl Limits {
    /// The limits of `pipeline` for kernel `desc` on this device.
    pub fn of(desc: &KernelDesc, pipeline: &Pipeline) -> Self {
        Self {
            max_threads: pipeline.max_total_threads_per_threadgroup,
            execution_width: pipeline.thread_execution_width,
            static_tg_bytes: pipeline.static_threadgroup_memory_length,
            simd32: desc.simd32,
            max_tg_bytes: max_threadgroup_memory(),
        }
    }
}

/// The threadgroup memory limit: [`MAX_THREADGROUP_MEMORY`], or the device's when lower.
pub fn max_threadgroup_memory() -> u64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| {
        MAX_THREADGROUP_MEMORY.min(stream::device().max_threadgroup_memory_length())
    })
}

/// The dynamic threadgroup memory a launch sets: `shmem` rounded up to 16 bytes (Metal's rule).
pub fn dynamic_tg_bytes(shmem: usize) -> u64 {
    (shmem as u64).next_multiple_of(16)
}

/// Checks a launch of `name` with `grid` threadgroups of `block` threads and `shmem` bytes of
/// dynamic threadgroup memory against `limits`. `Ok(false)`: the grid is empty and nothing is to
/// be encoded. The error names the kernel.
pub fn check_launch(
    name: &str,
    grid: Dim3,
    block: Dim3,
    shmem: usize,
    limits: &Limits,
) -> Result<bool, String> {
    if block.x == 0 || block.y == 0 || block.z == 0 {
        return Err(format!(
            "kernel {name}: block ({}, {}, {}) has a zero dimension",
            block.x, block.y, block.z
        ));
    }
    let threads = u64::from(block.x) * u64::from(block.y) * u64::from(block.z);
    if threads > u64::from(limits.max_threads) {
        return Err(format!(
            "kernel {name}: block ({}, {}, {}) of {threads} threads exceeds the pipeline's \
             maxTotalThreadsPerThreadgroup {}",
            block.x, block.y, block.z, limits.max_threads
        ));
    }
    if limits.simd32 && threads % u64::from(limits.execution_width.max(1)) != 0 {
        return Err(format!(
            "kernel {name}: block of {threads} threads is not a multiple of the SIMD-group width \
             {} that the kernel assumes",
            limits.execution_width
        ));
    }
    let tg = u64::from(limits.static_tg_bytes) + dynamic_tg_bytes(shmem);
    if tg > limits.max_tg_bytes {
        return Err(format!(
            "kernel {name}: threadgroup memory {} static + {} dynamic = {tg} bytes exceeds \
             {} bytes",
            limits.static_tg_bytes,
            dynamic_tg_bytes(shmem),
            limits.max_tg_bytes
        ));
    }
    if grid.x == 0 || grid.y == 0 || grid.z == 0 {
        return Ok(false);
    }
    for (dim, g, b) in [("x", grid.x, block.x), ("y", grid.y, block.y), ("z", grid.z, block.z)] {
        if u64::from(g) * u64::from(b) > MAX_GRID_THREADS {
            return Err(format!(
                "kernel {name}: grid dimension {dim} of {g} threadgroups x {b} threads exceeds \
                 the 32-bit thread_position_in_grid"
            ));
        }
    }
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// Launch
// ---------------------------------------------------------------------------------------------

/// What one encode attempt did.
enum Encoded {
    /// Encoded; the command buffer now has this many dispatches.
    Done(u32),
    /// The command buffer's fault page is full (other threads launched on the stream between
    /// this thread's last launch and its flush): flush and retry, as often as it takes.
    Full,
}

fn barrier(encoder: &ComputeCommandEncoderRef) {
    static SEL: OnceLock<Sel> = OnceLock::new();
    let sel = *SEL.get_or_init(|| Sel::register("memoryBarrierWithScope:"));
    // SAFETY: a live compute encoder; the selector takes one NSUInteger (MTLBarrierScope).
    unsafe {
        let obj = &*(encoder.as_ptr() as *const Object);
        obj.send_message::<(u64,), ()>(sel, (BARRIER_SCOPE_BUFFERS,))
            .expect("memoryBarrierWithScope:");
    }
}

/// Launches `pipeline` (kernel `desc`) on `stream`: `grid` threadgroups of `block` threads, with
/// `shmem` bytes of dynamic threadgroup memory at `[[threadgroup(0)]]`. See the module
/// documentation for the checks, the flush rule and the fault word.
///
/// # Safety
///
/// `args` points at `desc.args.len()` pointers, each valid for a read of its parameter's size;
/// the device pointers among them are what the kernel may access.
pub unsafe fn launch_pipeline(
    desc: &KernelDesc,
    pipeline: &Pipeline,
    grid: Dim3,
    block: Dim3,
    args: *const *mut c_void,
    shmem: usize,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    let name = desc.name;
    let limits = Limits::of(desc, pipeline);
    match check_launch(name, grid, block, shmem, &limits) {
        Ok(true) => {}
        Ok(false) => {
            profile::count_empty_launch();
            return stream::device_error().map_or(Ok(()), Err);
        }
        Err(e) => return Err(status::error(format!("sp1-gpu (Metal): {e}"))),
    }
    let debug = residency::debug_enabled();
    // Release mode resolves no pointer (PLAN 3.3 deviation, see the module documentation).
    let mut ptrs = Vec::new();
    // SAFETY: the caller's contract.
    let params = unsafe { pack_into(name, desc.args, args, debug.then_some(&mut ptrs)) }
        .map_err(|e| status::error(format!("sp1-gpu (Metal): {e}")))?;
    let cap = dispatches_per_command_buffer();
    let tg_len = dynamic_tg_bytes(shmem);
    let groups = MTLSize::new(grid.x.into(), grid.y.into(), grid.z.into());
    let threads = MTLSize::new(block.x.into(), block.y.into(), block.z.into());
    let pso_key = pipeline.state.as_ptr() as usize;
    let stream_id = stream.id();
    // A full page means other threads filled the command buffer since this thread's last look:
    // flush and try again until the launch is encoded (each flush opens a new page; a stream
    // error ends the loop through `flush` or `encode_compute`).
    loop {
        let encoded = stream.encode_compute(|pass| -> Result<Encoded, CudaRustError> {
            let enc = pass.encoder;
            let st = &mut *pass.launch;
            let page = match &st.page {
                Some(page) => Arc::clone(page),
                None => {
                    let page = new_page(pass.command_buffer, stream_id, st.launch_base);
                    st.page = Some(Arc::clone(&page));
                    page
                }
            };
            let mut names = page.names.lock().unwrap_or_else(|e| e.into_inner());
            let slot = names.len();
            if slot >= page.capacity {
                return Ok(Encoded::Full);
            }
            let e = &mut st.encoder;
            if !e.declared.is_some_and(Declared::is_current) {
                e.declared = Some(residency::use_resident(enc));
            }
            if debug {
                residency::check_pointers(name, e.declared, ptrs.iter().copied())
                    .map_err(|err| status::error(err.to_string()))?;
            }
            if e.dispatched {
                barrier(enc);
            }
            if e.pso != pso_key {
                enc.set_compute_pipeline_state(&pipeline.state);
                e.pso = pso_key;
            }
            if !params.as_bytes().is_empty() {
                enc.set_bytes(
                    PARAMS_BUFFER_INDEX,
                    params.as_bytes().len() as u64,
                    params.as_bytes().as_ptr() as *const c_void,
                );
            }
            enc.set_buffer(FAULT_BUFFER_INDEX, Some(&page.buffer), (slot * 4) as u64);
            if e.tg_len != tg_len {
                enc.set_threadgroup_memory_length(0, tg_len);
                e.tg_len = tg_len;
            }
            enc.dispatch_thread_groups(groups, threads);
            e.dispatched = true;
            names.push(name);
            if page.samples.is_some() {
                let t = |d: MTLSize| d.width * d.height * d.depth;
                page.launches
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(timeline::Launch::new(t(groups) * t(threads), params.as_bytes()));
            }
            *pass.dispatches += 1;
            Ok(Encoded::Done(*pass.dispatches))
        })??;
        match encoded {
            Encoded::Done(dispatches) => {
                profile::count_launch();
                if debug {
                    // Commit and wait, so that this launch's own fault word is read now.
                    let _wait = profile::HostWait::start(profile::WaitKind::Debug);
                    stream.drain_gpu()?;
                    check_faults();
                    return stream::device_error().map_or(Ok(()), Err);
                }
                if dispatches >= cap {
                    profile::count_full_flush();
                    stream.flush()?;
                } else if stream::eager_commit() && stream.flush_if_idle()? {
                    profile::count_eager_flush();
                }
                return Ok(());
            }
            Encoded::Full => {
                profile::count_full_flush();
                stream.flush()?;
            }
        }
    }
}

/// The pipeline of kernel `id` (`desc`), created once through H1d's PSO cache and then kept per
/// id, so a launch takes no lock.
pub fn pipeline_for(id: usize, desc: &KernelDesc) -> Result<Arc<Pipeline>, CudaRustError> {
    static SLOTS: [OnceLock<Arc<Pipeline>>; KERNEL_COUNT] =
        [const { OnceLock::new() }; KERNEL_COUNT];
    if let Some(p) = SLOTS[id].get() {
        return Ok(Arc::clone(p));
    }
    let pipeline = pso::global()
        .and_then(|cache| cache.get(desc.name))
        .map_err(|e| status::error(format!("sp1-gpu (Metal): {e}")))?;
    Ok(Arc::clone(SLOTS[id].get_or_init(|| pipeline)))
}

/// `cudaLaunchKernel` (`stream.cu:1592`): one dispatch of the getter's kernel on `stream`.
///
/// # Panics
///
/// When `kernel` did not come from a getter or its kernel is not ported to MSL
/// ([`launchable_kernel`]); the message names the kernel (PLAN 3.2: never silently).
///
/// # Safety
///
/// `args` points at one pointer per kernel parameter, each valid for a read of the parameter;
/// `stream` is null (the default stream) or a live stream handle.
#[no_mangle]
pub unsafe extern "C" fn cuda_launch_kernel(
    kernel: KernelPtr,
    grid: Dim3,
    block: Dim3,
    args: *mut *mut c_void,
    shared_mem: usize,
    stream: CudaStreamHandle,
) -> CudaRustError {
    let desc = launchable_kernel(&kernel);
    let id = super::kernels::kernel_id(&kernel).expect("launchable_kernel checked the pointer");
    // SAFETY: the caller passes a live stream handle.
    let stream = unsafe { stream::stream_from_handle(stream) };
    // I4b: the multi-pass look-back fallback (SP1_METAL_LOOKBACK) replaces some kernels.
    // SAFETY: the caller's contract.
    if let Some(r) = unsafe { super::lookback::route(id, grid, block, args, &stream) } {
        return status::from_result(r);
    }
    // I2c: a LogUp-GKR fix-and-sum launch that finalizes its round on the device (non-null
    // counter) runs the kernel's device-round variant.
    // SAFETY: the caller's contract (`args` is the kernel's argument array).
    let (desc, pipeline) = match unsafe { super::gkr_device_rounds::device_round_variant(id, args) }
    {
        Some(Ok(variant)) => variant,
        Some(Err(e)) => return e,
        None => match pipeline_for(id, desc) {
            Ok(p) => (desc, p),
            Err(e) => return e,
        },
    };
    // SAFETY: the caller's contract.
    status::from_result(unsafe {
        launch_pipeline(desc, &pipeline, grid, block, args, shared_mem, &stream)
    })
}

// ---------------------------------------------------------------------------------------------
// SP1_METAL_PROFILE
// ---------------------------------------------------------------------------------------------

/// The `SP1_METAL_PROFILE` counters (PLAN 3.1 "Profiling", E11): host waits (the unit of cost on
/// Metal, 106–154 µs per round trip whatever the mechanism), readbacks into pageable memory, host
/// callbacks, and what the launch and copy paths did.
///
/// The counters are always kept (relaxed atomics). With `SP1_METAL_PROFILE=1` every counter is
/// also added to the current **stage** ([`set_stage`]; `""` until one is set), and the table is
/// written to stderr by `sp1_profile_flush` and at process exit (both registered by the first
/// counted event or [`set_stage`] call). Stage code (W2) calls [`set_stage`] at its boundaries, or diffs [`snapshot`]s.
pub mod profile {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::marker::PhantomData;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    /// Turns on the per-stage table and its report.
    pub const PROFILE_ENV: &str = "SP1_METAL_PROFILE";

    /// A readback of at most this many bytes counts as small (HIP's staging threshold,
    /// `stream.cu`'s `READBACK_STAGING_BYTES`).
    pub const SMALL_READBACK_BYTES: u64 = 64 * 1024;

    /// True when `SP1_METAL_PROFILE=1`.
    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var(PROFILE_ENV).is_ok_and(|v| v == "1");
            if on {
                register_report();
            }
            on
        })
    }

    /// Why the host waited.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum WaitKind {
        /// `cuda_stream_synchronize` (and the stream syncs of the copy paths).
        StreamSync,
        /// `cuda_device_synchronize`.
        DeviceSync,
        /// A copy that waits for its stream: into or out of pageable memory, or a sync copy.
        Copy,
        /// `SP1_METAL_DEBUG`: the wait after every launch.
        Debug,
        /// `cuda_event_synchronize`.
        EventSync,
        /// The allocator's synchronous drains (`cuda_malloc` / `cuda_free` reusing memory that
        /// a stream may still use, H1a's `synchronize` and `synchronize_all`).
        Alloc,
    }

    impl WaitKind {
        /// The kind's name in O1's timeline.
        pub fn label(self) -> &'static str {
            match self {
                WaitKind::StreamSync => "stream",
                WaitKind::DeviceSync => "device",
                WaitKind::Copy => "copy",
                WaitKind::Debug => "debug",
                WaitKind::EventSync => "event",
                WaitKind::Alloc => "alloc",
            }
        }
    }

    /// The counters.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Counters {
        /// Dispatches encoded.
        pub launches: u64,
        /// Launches with an empty grid (nothing encoded).
        pub empty_launches: u64,
        /// Command buffers committed because they reached the dispatch cap.
        pub full_flushes: u64,
        /// WH1: command buffers committed by a launch on an idle stream (eager commit).
        pub eager_flushes: u64,
        /// Host waits for the GPU, of every kind, and their total time.
        pub host_waits: u64,
        pub host_wait_nanos: u64,
        pub stream_sync_waits: u64,
        pub device_sync_waits: u64,
        pub copy_waits: u64,
        pub debug_waits: u64,
        pub event_sync_waits: u64,
        pub alloc_waits: u64,
        /// Copies into pageable host memory (each waits for its stream), and their bytes.
        pub readbacks: u64,
        pub readback_bytes: u64,
        /// Readbacks of at most [`SMALL_READBACK_BYTES`].
        pub small_readbacks: u64,
        /// `cuda_launch_host_function` calls.
        pub host_callbacks: u64,
        /// Uploads from pageable memory through a staging buffer (no wait), and their bytes.
        pub staged_uploads: u64,
        pub staged_bytes: u64,
        /// Copies done by the CPU (`memcpy` after the stream was idle or waited for).
        pub cpu_copies: u64,
        pub cpu_copy_bytes: u64,
        /// Blit copies and fills encoded in a stream.
        pub blit_copies: u64,
        pub blit_bytes: u64,
        pub fills: u64,
        /// Kernel fault words found non-zero.
        pub faults: u64,
    }

    impl Counters {
        /// `self - earlier`, field by field.
        pub fn since(&self, earlier: &Counters) -> Counters {
            let mut d = *self;
            d.for_each_mut(earlier, |a, b| *a = a.wrapping_sub(b));
            d
        }

        fn add(&mut self, other: &Counters) {
            self.for_each_mut(other, |a, b| *a = a.wrapping_add(b));
        }

        fn for_each_mut(&mut self, other: &Counters, f: impl Fn(&mut u64, u64)) {
            let o = other;
            for (a, b) in [
                (&mut self.launches, o.launches),
                (&mut self.empty_launches, o.empty_launches),
                (&mut self.full_flushes, o.full_flushes),
                (&mut self.eager_flushes, o.eager_flushes),
                (&mut self.host_waits, o.host_waits),
                (&mut self.host_wait_nanos, o.host_wait_nanos),
                (&mut self.stream_sync_waits, o.stream_sync_waits),
                (&mut self.device_sync_waits, o.device_sync_waits),
                (&mut self.copy_waits, o.copy_waits),
                (&mut self.debug_waits, o.debug_waits),
                (&mut self.event_sync_waits, o.event_sync_waits),
                (&mut self.alloc_waits, o.alloc_waits),
                (&mut self.readbacks, o.readbacks),
                (&mut self.readback_bytes, o.readback_bytes),
                (&mut self.small_readbacks, o.small_readbacks),
                (&mut self.host_callbacks, o.host_callbacks),
                (&mut self.staged_uploads, o.staged_uploads),
                (&mut self.staged_bytes, o.staged_bytes),
                (&mut self.cpu_copies, o.cpu_copies),
                (&mut self.cpu_copy_bytes, o.cpu_copy_bytes),
                (&mut self.blit_copies, o.blit_copies),
                (&mut self.blit_bytes, o.blit_bytes),
                (&mut self.fills, o.fills),
                (&mut self.faults, o.faults),
            ] {
                f(a, b);
            }
        }
    }

    macro_rules! atomics {
        ($($field:ident),* $(,)?) => {
            struct Atomics { $($field: AtomicU64,)* }
            static TOTALS: Atomics = Atomics { $($field: AtomicU64::new(0),)* };
            /// The counters since the process started.
            pub fn snapshot() -> Counters {
                Counters { $($field: TOTALS.$field.load(Ordering::Relaxed),)* }
            }
        };
    }
    atomics!(
        launches,
        empty_launches,
        full_flushes,
        eager_flushes,
        host_waits,
        host_wait_nanos,
        stream_sync_waits,
        device_sync_waits,
        copy_waits,
        debug_waits,
        event_sync_waits,
        alloc_waits,
        readbacks,
        readback_bytes,
        small_readbacks,
        host_callbacks,
        staged_uploads,
        staged_bytes,
        cpu_copies,
        cpu_copy_bytes,
        blit_copies,
        blit_bytes,
        fills,
        faults,
    );

    struct Stages {
        current: String,
        table: BTreeMap<String, Counters>,
    }

    static STAGES: Mutex<Stages> =
        Mutex::new(Stages { current: String::new(), table: BTreeMap::new() });

    /// Adds `delta` to the totals and, when [`enabled`], to the current stage. The first call
    /// reads `SP1_METAL_PROFILE` (and registers the report).
    fn record(delta: Counters) {
        let t = &TOTALS;
        let pairs = [
            (&t.launches, delta.launches),
            (&t.empty_launches, delta.empty_launches),
            (&t.full_flushes, delta.full_flushes),
            (&t.eager_flushes, delta.eager_flushes),
            (&t.host_waits, delta.host_waits),
            (&t.host_wait_nanos, delta.host_wait_nanos),
            (&t.stream_sync_waits, delta.stream_sync_waits),
            (&t.device_sync_waits, delta.device_sync_waits),
            (&t.copy_waits, delta.copy_waits),
            (&t.debug_waits, delta.debug_waits),
            (&t.event_sync_waits, delta.event_sync_waits),
            (&t.alloc_waits, delta.alloc_waits),
            (&t.readbacks, delta.readbacks),
            (&t.readback_bytes, delta.readback_bytes),
            (&t.small_readbacks, delta.small_readbacks),
            (&t.host_callbacks, delta.host_callbacks),
            (&t.staged_uploads, delta.staged_uploads),
            (&t.staged_bytes, delta.staged_bytes),
            (&t.cpu_copies, delta.cpu_copies),
            (&t.cpu_copy_bytes, delta.cpu_copy_bytes),
            (&t.blit_copies, delta.blit_copies),
            (&t.blit_bytes, delta.blit_bytes),
            (&t.fills, delta.fills),
            (&t.faults, delta.faults),
        ];
        for (atomic, v) in pairs {
            if v != 0 {
                atomic.fetch_add(v, Ordering::Relaxed);
            }
        }
        if enabled() {
            // O1 (E-W2-4): a thread inside a shard task counts into that task's stage.
            let task_stage = task_stage();
            let mut guard = STAGES.lock().unwrap_or_else(|e| e.into_inner());
            let s = &mut *guard;
            let stage = task_stage.as_deref().unwrap_or(s.current.as_str());
            match s.table.get_mut(stage) {
                Some(c) => c.add(&delta),
                None => {
                    let mut c = Counters::default();
                    c.add(&delta);
                    s.table.insert(stage.to_string(), c);
                }
            }
        }
    }

    /// Makes `name` the current stage of the per-stage table (and, with `SP1_METAL_TIMELINE`
    /// on, writes the change to the timeline, O1). On a thread inside a shard [`Task`] it is
    /// that task's stage too (O1, E-W2-4).
    pub fn set_stage(name: &str) {
        enabled();
        {
            let mut s = STAGES.lock().unwrap_or_else(|e| e.into_inner());
            name.clone_into(&mut s.current);
        }
        let task = TASK.with(|t| {
            t.borrow().as_ref().map(|t| {
                name.clone_into(&mut t.stage.lock().unwrap_or_else(|e| e.into_inner()));
                t.id
            })
        });
        if super::timeline::timeline_enabled() {
            super::timeline::stage(name, task.unwrap_or(0));
        }
    }

    /// The current stage and task of the calling thread: the stage of its shard [`Task`] when
    /// it is inside one (its id, else 0), else the process-wide stage. O1's timeline records it
    /// with each host wait and command buffer.
    pub fn current_stage() -> (String, u64) {
        let task = TASK.with(|t| {
            t.borrow()
                .as_ref()
                .map(|t| (t.stage.lock().unwrap_or_else(|e| e.into_inner()).clone(), t.id))
        });
        match task {
            Some(s) => s,
            None => (STAGES.lock().unwrap_or_else(|e| e.into_inner()).current.clone(), 0),
        }
    }

    /// The id of the shard [`Task`] the calling thread is in (0: none).
    pub fn current_task() -> u64 {
        TASK.with(|t| t.borrow().as_ref().map_or(0, |t| t.id))
    }

    fn task_stage() -> Option<String> {
        TASK.with(|t| {
            t.borrow().as_ref().map(|t| t.stage.lock().unwrap_or_else(|e| e.into_inner()).clone())
        })
    }

    /// O1 (E-W2-4, the scoped stage): one shard proof's own profile stage. `set_stage` is
    /// process-wide, so with two shards in flight each overwrote the other's stage. A shard
    /// task is entered ([`enter_task`]) on every thread that runs a piece of the shard (the
    /// prover's blocking sections, and every poll of its tracegen future); while a thread is
    /// inside it, [`set_stage`] also names the task's stage, and the host waits, the
    /// `SP1_METAL_PROFILE` per-stage counters and the timeline's waits, stage changes and
    /// command buffers of that thread are attributed to the task's stage and id. Threads outside
    /// any task (rayon and `spawn_blocking` helpers the shard code starts itself) keep the
    /// process-wide stage, with task id 0.
    pub struct Task {
        id: u64,
        stage: Mutex<String>,
    }

    impl Task {
        /// The task's id (the shard id of O1's timeline marks).
        pub fn id(&self) -> u64 {
            self.id
        }
    }

    thread_local! {
        static TASK: std::cell::RefCell<Option<std::sync::Arc<Task>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// A new shard task with id `id`, when `SP1_METAL_PROFILE` or the timeline is on; `None`
    /// otherwise (nothing is attributed per task then, and entering `None` is free).
    pub fn new_task(id: u64) -> Option<std::sync::Arc<Task>> {
        (enabled() || super::timeline::timeline_enabled())
            .then(|| std::sync::Arc::new(Task { id, stage: Mutex::new(String::new()) }))
    }

    /// Makes `task` the calling thread's task; returns the previous one (to restore).
    pub fn enter_task(task: Option<std::sync::Arc<Task>>) -> Option<std::sync::Arc<Task>> {
        TASK.with(|t| t.replace(task))
    }

    /// True inside a [`HostWait`] on this thread (O1: the timeline's uncounted waits are only
    /// recorded outside one, since a counted wait already covers them).
    pub(crate) fn in_host_wait() -> bool {
        DEPTH.with(Cell::get) > 0
    }

    /// The per-stage table (empty unless [`enabled`]).
    pub fn stage_report() -> Vec<(String, Counters)> {
        let s = STAGES.lock().unwrap_or_else(|e| e.into_inner());
        s.table.iter().map(|(k, v)| (k.clone(), *v)).collect()
    }

    /// The report: one line of totals, then one line per stage.
    pub fn report() -> String {
        fn line(label: &str, c: &Counters) -> String {
            format!(
                "{label}: host_waits={} ({:.3} ms; stream {} device {} copy {} debug {} event {} \
                 alloc {}) \
                 readbacks={} ({} small, {} B) host_callbacks={} launches={} full_flushes={} \
                 staged_uploads={} ({} B) cpu_copies={} ({} B) blits={} ({} B) fills={} faults={} \
                 eager_flushes={}",
                c.host_waits,
                c.host_wait_nanos as f64 / 1e6,
                c.stream_sync_waits,
                c.device_sync_waits,
                c.copy_waits,
                c.debug_waits,
                c.event_sync_waits,
                c.alloc_waits,
                c.readbacks,
                c.small_readbacks,
                c.readback_bytes,
                c.host_callbacks,
                c.launches,
                c.full_flushes,
                c.staged_uploads,
                c.staged_bytes,
                c.cpu_copies,
                c.cpu_copy_bytes,
                c.blit_copies,
                c.blit_bytes,
                c.fills,
                c.faults,
                c.eager_flushes
            )
        }
        let mut out = line("sp1-gpu (Metal) profile, total", &snapshot());
        for (stage, c) in stage_report() {
            out.push('\n');
            out.push_str(&line(
                &format!("sp1-gpu (Metal) profile, stage {:?}", stage.as_str()),
                &c,
            ));
        }
        out
    }

    /// Writes [`report`] to stderr when [`enabled`] (H1d's `sp1_profile_flush` hook, and at
    /// process exit).
    pub fn write_report() {
        if enabled() {
            eprintln!("{}", report());
        }
    }

    extern "C" fn write_report_at_exit() {
        write_report();
    }

    extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }

    fn register_report() {
        let _ = super::super::info::set_profile_flush_hook(write_report);
        // SAFETY: libSystem's atexit with a plain function.
        unsafe { atexit(write_report_at_exit) };
    }

    thread_local! {
        /// The [`HostWait`]s open on this thread.
        static DEPTH: Cell<u32> = const { Cell::new(0) };
        /// The outermost open [`HostWait`] blocked for the GPU or a host callback.
        static WAITED: Cell<bool> = const { Cell::new(false) };
    }

    /// Times one host wait. Only the outermost `HostWait` of a thread counts (a copy that
    /// synchronizes its stream, or a device synchronize over every stream, is one wait), and only
    /// when something inside it actually blocked ([`mark_waited`]): a synchronize of an idle
    /// stream is not a host wait. It is counted, with the time of the outermost interval, when
    /// dropped. Not `Send`: the nesting is per thread.
    pub struct HostWait {
        kind: WaitKind,
        start: Instant,
        /// O1: the start on the timeline's clock (0 when the timeline is off).
        start_ns: u64,
        outermost: bool,
        _thread: PhantomData<*const ()>,
    }

    impl HostWait {
        pub fn start(kind: WaitKind) -> Self {
            let depth = DEPTH.with(|d| d.replace(d.get() + 1));
            let outermost = depth == 0;
            if outermost {
                WAITED.with(|w| w.set(false));
            }
            let start_ns = if outermost && super::timeline::timeline_enabled() {
                super::timeline::now_ns()
            } else {
                0
            };
            Self { kind, start: Instant::now(), start_ns, outermost, _thread: PhantomData }
        }
    }

    /// The thread is about to block for work that was not done yet (the stream's timeline, a
    /// host callback, a dropped stream's work): the open [`HostWait`], if any, is a real wait.
    pub(crate) fn mark_waited() {
        if DEPTH.with(Cell::get) > 0 {
            WAITED.with(|w| w.set(true));
        }
    }

    impl Drop for HostWait {
        fn drop(&mut self) {
            DEPTH.with(|d| d.set(d.get() - 1));
            if !self.outermost || !WAITED.with(|w| w.replace(false)) {
                return;
            }
            let mut d = Counters {
                host_waits: 1,
                host_wait_nanos: self.start.elapsed().as_nanos() as u64,
                ..Default::default()
            };
            match self.kind {
                WaitKind::StreamSync => d.stream_sync_waits = 1,
                WaitKind::DeviceSync => d.device_sync_waits = 1,
                WaitKind::Copy => d.copy_waits = 1,
                WaitKind::Debug => d.debug_waits = 1,
                WaitKind::EventSync => d.event_sync_waits = 1,
                WaitKind::Alloc => d.alloc_waits = 1,
            }
            record(d);
            if self.start_ns != 0 {
                super::timeline::wait(self.kind.label(), self.start_ns);
            }
        }
    }

    pub(crate) fn count_launch() {
        record(Counters { launches: 1, ..Default::default() });
    }

    pub(crate) fn count_empty_launch() {
        record(Counters { empty_launches: 1, ..Default::default() });
    }

    pub(crate) fn count_full_flush() {
        record(Counters { full_flushes: 1, ..Default::default() });
    }

    /// WH1: a command buffer committed by [`super::stream::eager_commit`].
    pub(crate) fn count_eager_flush() {
        record(Counters { eager_flushes: 1, ..Default::default() });
    }

    pub(crate) fn count_fault() {
        record(Counters { faults: 1, ..Default::default() });
    }

    /// A `cuda_launch_host_function` call (H1b's).
    pub(crate) fn count_host_callback() {
        record(Counters { host_callbacks: 1, ..Default::default() });
    }

    pub(crate) fn count_readback(bytes: u64) {
        let small = u64::from(bytes <= SMALL_READBACK_BYTES);
        record(Counters {
            readbacks: 1,
            readback_bytes: bytes,
            small_readbacks: small,
            cpu_copies: 1,
            cpu_copy_bytes: bytes,
            ..Default::default()
        });
    }

    pub(crate) fn count_staged_upload(bytes: u64) {
        record(Counters { staged_uploads: 1, staged_bytes: bytes, ..Default::default() });
    }

    pub(crate) fn count_cpu_copy(bytes: u64) {
        record(Counters { cpu_copies: 1, cpu_copy_bytes: bytes, ..Default::default() });
    }

    pub(crate) fn count_blit(bytes: u64) {
        record(Counters { blit_copies: 1, blit_bytes: bytes, ..Default::default() });
    }

    pub(crate) fn count_fill() {
        record(Counters { fills: 1, ..Default::default() });
    }
}
