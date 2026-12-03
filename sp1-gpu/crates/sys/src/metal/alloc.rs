//! The Metal memory runtime (`docs/metal-port/PLAN.md` sections 2.2, 3.1 and 3.4; item H1a):
//! device memory from a stream-ordered caching allocator over shared `MTLBuffer`s, pinned host
//! memory, `cuda_host_register`, the working-set budget, and GPU-resident byte counters.
//!
//! # Device memory
//!
//! Every block is a shared-storage `MTLBuffer` of its own, and its device pointer is the buffer's
//! `gpuAddress` (see [`super::addr`]). Freed blocks are cached by size, as the SYCL and HIP
//! allocators do (`lib/sycl/runtime.cpp` `cached_malloc`/`cached_free`, whose policy this ports):
//! - sizes up to 1 MiB are rounded up to 4 KiB, larger ones to a sixteenth of their power of two,
//!   so that a cached block fits the next shard's slightly different request;
//! - a request takes a cached block of its size, else one up to twice its size (the sumcheck
//!   rounds halve their buffers);
//! - **first touch is the cost** (a fresh 1 GiB buffer costs about 58 ms on first touch, E17):
//!   when a new block of at least 16 MiB would not fit in the budget, the smallest cached block
//!   that is large enough (and at most four times its size) is reused before anything is evicted
//!   (SYCL's floor; the ratio bound is Metal's), and only then are cached blocks evicted, largest
//!   first, only until the request fits;
//! - when Metal itself refuses a buffer (nil), the whole cache is released and the allocation
//!   is tried once more (drain and retry), then it fails with out-of-memory;
//! - a freed block is kept while the cache holds at most [`super::budget::POOL_CAP_ENV`] bytes,
//!   else released.
//!
//! **Arena (R1).** A fresh buffer's pages are populated and wired when the residency set is next
//! committed: about 19 ms per GiB on an M5 Max, against ~0 for a block that is reused
//! (`tests/metal_r1_residency_cost.rs`; re-adding an already populated buffer to the set costs
//! microseconds). At the 2^28 setting the per-shard tensors (64 MiB to 4 GiB, in ~45 size
//! classes) overflowed the 4 GiB cache cap, and cached blocks of one size could not serve the
//! next stage's other sizes, so every core shard released and re-created ~13 GiB of buffers and
//! the commits idled the GPU for ~2.5 s per proof. So, when the arena is on ([`arena_enabled`],
//! `SP1_METAL_POOL_ARENA`: unset, it is `auto` on Macs with at least
//! [`ARENA_DEFAULT_MIN_RAM_BYTES`] of memory and off below, an owner decision after W6b since it
//! raises the Groth16 group bound at 2^28 by ~0.15 GiB; `auto` turns it on in the shard prover's
//! process, [`set_arena_auto`]), blocks of at least [`ARENA_MIN_BYTES`] are carved out of a few
//! large shared buffers, the
//! chunks (at least [`ARENA_CHUNK_BYTES`] each, or the block's own size when it is larger), best
//! fit, with freed ranges merged with their free neighbours. A block is a region of its chunk at
//! an offset (`Region::buffer_offset`): kernels reach it by GPU address, copies and fills by
//! buffer and offset, and residency is the chunk's (it joined the set once, when it was
//! created). A freed range remembers the streams that freed it and is taken in their order, as a
//! cached block is. Free memory inside chunks counts as GPU-resident (as cached blocks do). For
//! `cuda_mem_get_info` only chunks that hold no block count as free (they can be released, as
//! cached blocks can be evicted); the free ranges of a chunk that still holds a block count as
//! used: they cannot be released, serve no block under [`ARENA_MIN_BYTES`] and no block larger
//! than the range, so reporting them free would overstate what a caller (the Groth16 helper's
//! budget, B5) can have. Chunks that hold no block are released when the cache is (drains,
//! `release_cached`, `cuda_free_live_blocks`), under budget pressure, and after each proof down
//! to the cache cap ([`trim_pool`], called by the server), so the freed memory held between
//! proofs is bounded by the cap as before. **Within a proof the cap does not bound it**: a freed
//! range stays in its chunk (no check against the cap at free), so the arena's free bytes can
//! exceed the cap until the trim; only the budget bounds them then. Because freed memory is
//! reused across sizes, the resident peak measured lower than with per-size caching (R1 note).
//! Fragmentation: a request that fits the budget by live bytes can be refused (`OverBudget`)
//! when the free space is in chunks that still hold blocks, where the per-block cache would
//! have evicted cached blocks; the production budgets (14 GiB and up) never came near it.
//! Validation: Metal's shader validation (`MTL_SHADER_VALIDATION`) bounds-checks a buffer, here
//! the whole chunk, so an out-of-bounds access into a neighbouring block of the same chunk is
//! caught only by `SP1_METAL_DEBUG`'s region check of pointer arguments, not by Metal.
//!
//! **No double cache.** `sp1-gpu-cudart` keeps a per-stream cache of blocks up to 1 MiB in front
//! of `cuda_malloc_async` (`cuda/src/stream.rs` `small_blocks`); those blocks stay live here.
//! This allocator has no per-stream cache of its own: it sees only the blocks cudart frees, and
//! when cudart's out-of-memory path returns its small blocks and retries, they land in this cache,
//! which the retried allocation evicts.
//!
//! **Stream order.** A freed block remembers the stream that freed it. Taking it on the same
//! stream needs nothing (the stream's later work runs after its earlier work); on another stream,
//! the taking stream is made to wait for the freeing stream's work so far
//! ([`StreamOrder::order_after`]), as the SYCL allocator does with an event. Releasing a buffer for
//! real first waits for every stream ([`StreamOrder::synchronize_all`]): kernels reach buffers by
//! GPU address (through a residency set), so a command buffer does not keep them alive. The
//! stream layer (H1b) installs its [`StreamOrder`] with [`set_stream_order`]; until then there is
//! no GPU work to wait for and the default does nothing.
//!
//! **Residency.** The residency layer (H1e, [`super::residency`]) is the default
//! [`BufferObserver`], told about every buffer when it is created and when it is released. In its
//! heap mode, device and pinned buffers come from its heaps. Cached blocks stay resident, so
//! membership changes only on fresh allocations and real releases.
//!
//! # Host memory
//!
//! `cuda_malloc_host` returns the `contents()` of a shared buffer, mapped by CPU address so that
//! copies and kernels can find its buffer. `cuda_host_register` wraps the caller's pages (the
//! range rounded out to whole pages) in a no-copy shared buffer; when Metal refuses them, it
//! succeeds without a buffer, as SYCL's does, and copies from that memory are pageable copies.
//!
//! # Budget and counters
//!
//! See [`super::budget`]. The binding memory metric is **GPU-resident bytes** (PLAN 2.2.7):
//! [`stats`] reports live, cached, pinned and registered bytes, their peak, and the device's
//! `currentAllocatedSize`; [`begin_phase`] and [`phase_report`] keep the peaks per phase.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, VecDeque},
    ffi::{c_int, c_void, CStr},
    fmt,
    sync::{atomic::AtomicBool, Arc, Mutex, MutexGuard, OnceLock, RwLock},
    time::Instant,
};

use metal::{
    foreign_types::ForeignType,
    objc::{
        runtime::{Object, Sel},
        Message,
    },
    Buffer, Device, MTLBuffer, MTLResourceOptions,
};

use super::{
    addr::{self, Region, RegionKind},
    budget::{self, Budget, BudgetScope},
};
use crate::runtime::{CudaDevice, CudaMemPool, CudaRustError, CudaStreamHandle};

// ---------------------------------------------------------------------------------------------
// Error values
// ---------------------------------------------------------------------------------------------

/// Success: a null message, as SYCL's `CUDA_SUCCESS_CSL` (`lib/sycl/sycl_errors.c`). The runtime's
/// `CUDA_SUCCESS_CSL` static (H1d, E-W0-6) must have this value.
pub const SUCCESS: CudaRustError = CudaRustError { message: std::ptr::null() };

/// Out of memory: the message pointer 1, as SYCL's `CUDA_OUT_OF_MEMORY`. Callers compare it by
/// value and never read the message. The runtime's `CUDA_OUT_OF_MEMORY` static (H1d) must have
/// this value.
pub const OUT_OF_MEMORY: CudaRustError = CudaRustError { message: std::ptr::without_provenance(1) };

fn error(message: &'static CStr) -> CudaRustError {
    CudaRustError { message: message.as_ptr() }
}

/// Why a memory operation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AllocError {
    /// There is no Metal device.
    NoDevice,
    /// A single buffer cannot be this large (`maxBufferLength`).
    TooLarge { bytes: u64, max_buffer_length: u64 },
    /// The allocation does not fit in the working-set budget, even with the cache evicted.
    OverBudget { bytes: u64, in_use: u64, limit: u64 },
    /// Metal refused the buffer twice, the second time with the cache released.
    OutOfMemory { bytes: u64 },
    /// The pointer is not one this allocator handed out (or it was freed already).
    InvalidPointer,
    /// The host memory overlaps memory that is already registered or pinned.
    AlreadyRegistered,
    /// The host memory was not registered.
    NotRegistered,
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const GIB: f64 = (1u64 << 30) as f64;
        match self {
            Self::NoDevice => write!(f, "no Metal device"),
            Self::TooLarge { bytes, max_buffer_length } => write!(
                f,
                "a {bytes}-byte Metal buffer exceeds this GPU's maxBufferLength \
                 ({max_buffer_length} bytes)"
            ),
            Self::OverBudget { bytes, in_use, limit } => write!(
                f,
                "a {:.3} GiB allocation does not fit in the Metal working-set budget: \
                 {:.3} GiB in use of {:.3} GiB ({}, {} or recommendedMaxWorkingSetSize)",
                *bytes as f64 / GIB,
                *in_use as f64 / GIB,
                *limit as f64 / GIB,
                budget::MAX_WORKING_SET_ENV,
                budget::MAX_WORKING_SET_ALIAS_ENV
            ),
            Self::OutOfMemory { bytes } => {
                write!(f, "Metal could not allocate a {bytes}-byte buffer, with the cache released")
            }
            Self::InvalidPointer => write!(f, "not a live Metal device allocation"),
            Self::AlreadyRegistered => write!(f, "host memory is already registered or pinned"),
            Self::NotRegistered => write!(f, "host memory is not registered"),
        }
    }
}

impl std::error::Error for AllocError {}

impl AllocError {
    /// The C ABI value: out-of-memory for the budget and Metal refusals (so that callers release
    /// their caches and retry, as on CUDA), else a static message.
    pub fn to_ffi(&self) -> CudaRustError {
        match self {
            Self::OverBudget { .. } | Self::OutOfMemory { .. } => OUT_OF_MEMORY,
            Self::NoDevice => error(c"Metal: no Metal device"),
            Self::TooLarge { .. } => error(c"Metal: allocation exceeds maxBufferLength"),
            Self::InvalidPointer => error(c"Metal: not a live device allocation"),
            Self::AlreadyRegistered => error(c"Metal: host memory already registered"),
            Self::NotRegistered => error(c"Metal: host memory not registered"),
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<Option<AllocError>> = const { RefCell::new(None) };
}

/// The last error a C entry point of this module returned on this thread (its details: the C
/// value carries only a static message).
pub fn last_error() -> Option<AllocError> {
    LAST_ERROR.with(|e| e.borrow().clone())
}

fn ffi_result(result: Result<(), AllocError>) -> CudaRustError {
    match result {
        Ok(()) => SUCCESS,
        Err(e) => {
            if matches!(e, AllocError::OverBudget { .. } | AllocError::OutOfMemory { .. }) {
                eprintln!("sp1-gpu-sys (Metal): {e}");
            }
            let value = e.to_ffi();
            LAST_ERROR.with(|l| *l.borrow_mut() = Some(e));
            value
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Device and hooks
// ---------------------------------------------------------------------------------------------

/// The system's default Metal device, or `None` without one: the process's one device singleton,
/// [`super::info::device`], whose first call also starts the PSO prewarm when
/// `SP1_METAL_PREWARM=1`.
pub fn device() -> Option<&'static Device> {
    super::info::device()
}

/// A stream, as the allocator knows it: the value of its `CudaStreamHandle`.
pub type StreamKey = usize;

/// What the allocator needs from the stream layer (H1b).
pub trait StreamOrder: Send + Sync {
    /// Makes the work enqueued on `waiter` from now on run after all the work enqueued on
    /// `signaler` so far (an event recorded on `signaler` that `waiter` waits for).
    fn order_after(&self, waiter: StreamKey, signaler: StreamKey);
    /// Waits on the host until all the work enqueued on `stream` so far has completed.
    fn synchronize(&self, stream: StreamKey);
    /// Waits on the host until all the work enqueued on every stream so far has completed
    /// (flushing open command buffers first). The allocator never holds its lock across this.
    fn synchronize_all(&self);
    /// Whether GPU work may still be running after [`Self::synchronize_all`] returned: the wait
    /// gives up once the device has failed (a failed command buffer or a kernel's fault word),
    /// while other command buffers may still be executing (SEC1). The default: never.
    fn may_still_run(&self) -> bool {
        false
    }
}

/// Told about every buffer the allocator creates and releases (the residency layer, H1e).
pub trait BufferObserver: Send + Sync {
    /// A buffer was created and is about to be handed out.
    fn created(&self, buffer: &Buffer);
    /// A buffer is about to be released (after every stream is idle).
    fn released(&self, buffer: &Buffer);
    /// Every buffer of a batch has had [`Self::released`], and none has been dropped yet (H1e
    /// commits its set here, so the committed set never lists a dropped buffer and their memory
    /// is returned at once).
    fn release_done(&self) {}
    /// The batch's buffers have been dropped (H1e releases heaps that became empty).
    fn release_dropped(&self) {}
}

/// Before the stream layer exists there is no GPU work, so there is nothing to wait for.
struct NoStreams;

impl StreamOrder for NoStreams {
    fn order_after(&self, _: StreamKey, _: StreamKey) {}
    fn synchronize(&self, _: StreamKey) {}
    fn synchronize_all(&self) {}
}

static STREAM_ORDER: RwLock<&'static dyn StreamOrder> = RwLock::new(&NoStreams);
/// The residency layer (H1e) by default: every buffer must be resident for kernels that reach it
/// through a pointer in a struct (E2).
static OBSERVER: RwLock<Option<&'static dyn BufferObserver>> =
    RwLock::new(Some(&super::residency::RESIDENCY));

/// Installs the stream layer's ordering (H1b).
pub fn set_stream_order(order: &'static dyn StreamOrder) {
    *STREAM_ORDER.write().unwrap_or_else(|e| e.into_inner()) = order;
}

/// Installs the buffer observer (H1e), or removes it.
pub fn set_buffer_observer(observer: Option<&'static dyn BufferObserver>) {
    *OBSERVER.write().unwrap_or_else(|e| e.into_inner()) = observer;
}

fn stream_order() -> &'static dyn StreamOrder {
    *STREAM_ORDER.read().unwrap_or_else(|e| e.into_inner())
}

fn observe_created(buffer: &Buffer) {
    if let Some(o) = *OBSERVER.read().unwrap_or_else(|e| e.into_inner()) {
        o.created(buffer);
    }
}

/// Buffers kept alive (and resident) instead of released because the device failed while GPU
/// work may still have been running (see [`release_buffers`]).
static QUARANTINE: Mutex<Vec<Buffer>> = Mutex::new(Vec::new());

/// The bytes of the buffers that were not released because the device had failed with GPU work
/// possibly still running (SEC1). They stay allocated and resident until the process exits.
pub fn quarantined_bytes() -> u64 {
    QUARANTINE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|b| b.length()).sum()
}

/// Releases buffers no stream uses any more: waits for every stream, then tells the observer.
///
/// Kernels reach buffers by GPU address, so no command buffer keeps them alive. Once the device
/// has failed, the wait for the streams gives up at once (a stream blocked on a failed stream's
/// event would never finish), while command buffers of other streams may still be executing.
/// Releasing then would let their writes land in whatever Metal maps at those addresses next,
/// including shared buffers the host reads (SEC1: use after release). So after a device failure
/// the buffers are kept, resident, for the rest of the process instead; the failure is sticky,
/// so the process does no more GPU work.
fn release_buffers(buffers: Vec<Buffer>) {
    if buffers.is_empty() {
        return;
    }
    stream_order().synchronize_all();
    if stream_order().may_still_run() {
        let bytes: u64 = buffers.iter().map(|b| b.length()).sum();
        let mut q = QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            eprintln!(
                "sp1-gpu-sys (Metal): the device failed with GPU work possibly still running; \
                 {bytes} bytes of buffers are kept instead of released (SEC1)"
            );
        }
        q.extend(buffers);
        return;
    }
    let observer = *OBSERVER.read().unwrap_or_else(|e| e.into_inner());
    if let Some(o) = observer {
        for buffer in &buffers {
            o.released(buffer);
        }
        o.release_done();
    }
    // O1: releases (after the drain above) are on the SP1_METAL_TIMELINE timeline.
    let t0 = if super::timeline::timeline_enabled() { super::timeline::now_ns() } else { 0 };
    let released =
        (t0 != 0).then(|| (buffers.len() as u64, buffers.iter().map(|b| b.length()).sum::<u64>()));
    drop(buffers);
    if let Some((n, bytes)) = released {
        super::timeline::buffer_event("R", bytes, n, t0);
    }
    if let Some(o) = observer {
        o.release_dropped();
    }
}

// ---------------------------------------------------------------------------------------------
// Buffer creation
// ---------------------------------------------------------------------------------------------

/// Test hook: the next `n` buffer creations fail as if Metal returned nil.
static FAIL_NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Makes the next `n` Metal buffer creations of this allocator fail as if Metal had returned nil
/// (for tests of the drain-and-retry path).
pub fn inject_buffer_failures(n: usize) {
    FAIL_NEXT.store(n, std::sync::atomic::Ordering::SeqCst);
}

fn injected_failure() -> bool {
    use std::sync::atomic::Ordering;
    let mut n = FAIL_NEXT.load(Ordering::SeqCst);
    while n > 0 {
        match FAIL_NEXT.compare_exchange(n, n - 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(now) => n = now,
        }
    }
    false
}

const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;

/// Wraps a +1 reference returned by a `new...` message, or `None` for nil. metal-rs's own
/// `new_buffer` wraps nil in a non-null type (undefined behaviour), so the pointer is checked
/// first.
fn heap_mode() -> bool {
    super::residency::mode() == super::residency::Mode::Heap
}

fn owned_buffer(ptr: *mut Object) -> Option<Buffer> {
    // SAFETY: `ptr` is a +1 (owned) `id<MTLBuffer>` or nil; `from_ptr` takes over the reference.
    (!ptr.is_null()).then(|| unsafe { Buffer::from_ptr(ptr as *mut MTLBuffer) })
}

/// A new shared-storage buffer of `len` bytes (`newBufferWithLength:options:`), or `None`. In
/// heap mode a new heap it needs is at most `max_new_heap` bytes ([`State::fresh_charge`]).
fn new_shared_buffer(device: &Device, len: u64, max_new_heap: u64) -> Option<Buffer> {
    if injected_failure() {
        return None;
    }
    // H1e: the heap fallback takes the allocator's shared buffers from its untracked heaps.
    if heap_mode() {
        return super::residency::new_heap_buffer(device, len, max_new_heap);
    }
    let obj = device.as_ptr() as *mut Object;
    // O1: buffer creations are on the SP1_METAL_TIMELINE timeline.
    let t0 = if super::timeline::timeline_enabled() { super::timeline::now_ns() } else { 0 };
    // SAFETY: a valid device; the selector takes (NSUInteger, MTLResourceOptions) and returns an
    // owned id or nil.
    let ptr: *mut Object = unsafe {
        (*obj).send_message(Sel::register("newBufferWithLength:options:"), (len, SHARED.bits()))
    }
    .ok()?;
    if t0 != 0 {
        super::timeline::buffer_event("N", len, 1, t0);
    }
    owned_buffer(ptr)
}

/// A shared buffer over the caller's page-aligned memory (`newBufferWithBytesNoCopy:...`, no
/// deallocator), or `None`.
fn new_no_copy_buffer(device: &Device, ptr: *mut c_void, len: u64) -> Option<Buffer> {
    if injected_failure() {
        return None;
    }
    let obj = device.as_ptr() as *mut Object;
    let no_deallocator: *mut c_void = std::ptr::null_mut();
    // SAFETY: a valid device; `ptr..ptr + len` is page-aligned memory the caller keeps alive while
    // it is registered. Returns an owned id or nil.
    let buf: *mut Object = unsafe {
        (*obj).send_message(
            Sel::register("newBufferWithBytesNoCopy:length:options:deallocator:"),
            (ptr, len, SHARED.bits(), no_deallocator),
        )
    }
    .ok()?;
    owned_buffer(buf)
}

fn page_size() -> usize {
    extern "C" {
        fn getpagesize() -> c_int;
    }
    static PAGE: OnceLock<usize> = OnceLock::new();
    // SAFETY: getpagesize takes nothing and cannot fail.
    *PAGE.get_or_init(|| unsafe { getpagesize() } as usize)
}

/// The size class of a request (SYCL's `round_alloc_size`): up to 1 MiB, a multiple of 4 KiB;
/// above it, a multiple of a sixteenth of its power of two. Saturates at `u64::MAX` (no class
/// that large can be allocated; [`alloc_device`] refuses it as too large).
pub fn size_class(bytes: u64) -> u64 {
    if bytes <= 1 << 20 {
        return bytes.max(1).div_ceil(4096) * 4096;
    }
    let step = 1u64 << (63 - bytes.leading_zeros() - 4);
    bytes.div_ceil(step).saturating_mul(step)
}

/// The capacity [`alloc_device`] gives a request of `bytes`, or `None` when no buffer can be that
/// large: its size class, or, when only the rounding goes past `maxBufferLength`, the request
/// rounded up to whole pages (or the request itself).
pub fn block_size(bytes: u64, max_buffer_length: u64) -> Option<u64> {
    if bytes > max_buffer_length {
        return None;
    }
    let class = size_class(bytes);
    if class <= max_buffer_length {
        return Some(class);
    }
    let page = page_size() as u64;
    let paged = bytes.div_ceil(page).saturating_mul(page);
    Some(if paged <= max_buffer_length { paged } else { bytes })
}

/// Pressure reuse (a larger cached block instead of a fresh one) only serves requests of at least
/// this many bytes, as SYCL's `cached_malloc` (`s >= 16 MiB`): smaller requests evict instead, so
/// that a small request near the budget does not pin a large block.
pub const PRESSURE_REUSE_MIN_BYTES: u64 = 16 << 20;

/// Pressure reuse takes a cached block of at most this many times the request (a Metal addition:
/// SYCL takes any larger block). Past it the cached blocks are evicted, so that a request does not
/// hold a block far larger than itself while later requests are refused.
pub const PRESSURE_REUSE_MAX_RATIO: u64 = 4;

/// How many ended phases [`phase_report`] keeps (the oldest are dropped past it), so that a
/// long-running server that begins phases per proof does not grow without bound.
pub const PHASE_HISTORY: usize = 4096;

// ---------------------------------------------------------------------------------------------
// Allocator state
// ---------------------------------------------------------------------------------------------

/// A freed block in the cache.
struct Cached {
    buffer: Buffer,
    /// The stream that freed it, or `None` when no work may still use it.
    freed_on: Option<StreamKey>,
}

/// A block handed out.
struct Live {
    region: Arc<Region>,
    /// From `cuda_malloc_async` (freed by `cuda_free_live_blocks`).
    is_async: bool,
    /// R1: the base GPU address of the arena chunk that holds it (the block is
    /// `region.buffer_offset..+region.capacity` of the chunk), or `None` for a block of its own.
    chunk: Option<u64>,
}

/// R1: a free range of an arena chunk.
struct Extent {
    len: u64,
    /// The streams whose work enqueued before they freed (part of) it may still use it; taking
    /// it orders the taker after each (as a cached block's `freed_on`).
    freed_on: Vec<StreamKey>,
}

/// R1: an arena chunk: one shared buffer that large blocks are carved out of.
struct Chunk {
    buffer: Buffer,
    size: u64,
    /// Bytes handed out.
    used: u64,
    /// Free ranges by offset, never adjacent (merged on free).
    free: BTreeMap<u64, Extent>,
}

/// Peaks and counts of one phase (see [`begin_phase`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhaseStats {
    /// The phase's name.
    pub name: String,
    /// GPU-resident bytes of this allocator when the phase began.
    pub start_resident_bytes: u64,
    /// Peak GPU-resident bytes of this allocator during the phase (live, cached, pinned and
    /// registered).
    pub peak_resident_bytes: u64,
    /// Peak live device bytes during the phase.
    pub peak_live_device_bytes: u64,
    /// Peak of the device's `currentAllocatedSize` seen at allocations during the phase.
    pub peak_device_allocated_bytes: u64,
    /// Bytes of fresh (first-touch) buffers created during the phase.
    pub fresh_bytes: u64,
    /// Bytes served from the cache during the phase.
    pub reused_bytes: u64,
}

#[derive(Default)]
struct State {
    live: HashMap<u64, Live>,
    cache: BTreeMap<u64, Vec<Cached>>,
    /// Host memory `cuda_host_register` accepted without a buffer (Metal refused its pages):
    /// start to end of each range.
    unbacked_registrations: BTreeMap<usize, usize>,
    /// Host ranges being registered (start to end), so that two concurrent registrations of
    /// overlapping memory cannot both pass the overlap check.
    registering: BTreeMap<usize, usize>,
    live_device_bytes: u64,
    cached_bytes: u64,
    host_bytes: u64,
    registered_bytes: u64,
    /// Being created (counted against the budget before Metal is asked).
    pending_bytes: u64,
    /// Taken out of the cache or freed, waiting for the streams before release.
    releasing_bytes: u64,
    peak_resident_bytes: u64,
    peak_device_allocated_bytes: u64,
    counters: Counters,
    /// After `cuda_free_live_blocks`: `cuda_free_async` of an unknown pointer does nothing.
    live_blocks_freed: bool,
    /// R1: the arena chunks by base GPU address, their total size, and the bytes handed out.
    chunks: BTreeMap<u64, Chunk>,
    arena_bytes: u64,
    arena_live_bytes: u64,
    phase: PhaseStats,
    /// The last [`PHASE_HISTORY`] ended phases.
    phases: VecDeque<PhaseStats>,
    /// IT1: what the idle trims released since the last [`refill_idle_pool`].
    idle_shape: Option<PoolShape>,
}

/// Counts since process start (see [`MemStats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Device blocks created fresh, and their bytes.
    pub fresh_allocs: u64,
    pub fresh_bytes: u64,
    /// Device blocks served from the cache, and their bytes.
    pub reused_allocs: u64,
    pub reused_bytes: u64,
    /// Of those, blocks reused under budget pressure (a larger block instead of a fresh one).
    pub pressure_reuses: u64,
    /// Cached bytes evicted to make an allocation fit.
    pub evicted_bytes: u64,
    /// Bytes released to Metal (evictions, frees past the cache cap, drains, host frees).
    pub released_bytes: u64,
    /// Device frees that found the cache full ([`super::budget::POOL_CAP_ENV`]) and released the
    /// block at once, their bytes, and the host time they spent waiting for every stream and
    /// releasing (nanoseconds): the cost a larger cache cap would save (W6 tuning).
    pub over_cap_releases: u64,
    pub over_cap_bytes: u64,
    pub over_cap_wait_ns: u64,
    /// Times the whole cache was released after Metal refused a buffer.
    pub drain_retries: u64,
    /// Allocations refused (budget or Metal).
    pub failures: u64,
    /// `cuda_host_register` calls that Metal refused to wrap (accepted without a buffer).
    pub unbacked_registrations: u64,
    /// R1: device blocks carved out of arena chunks, and their bytes (also counted as reused
    /// when the range had been used before, as fresh when it came with a new chunk).
    pub arena_allocs: u64,
    pub arena_alloc_bytes: u64,
    /// R1: arena chunks created and their bytes; chunks released and their bytes.
    pub arena_chunks_created: u64,
    pub arena_chunk_bytes: u64,
    pub arena_chunks_released: u64,
    pub arena_released_bytes: u64,
}

/// What a fresh buffer is charged against the budget ([`State::fresh_charge`]): `own` on the
/// allocator's own bytes, `device` on `currentAllocatedSize` (device scope), and the largest
/// heap it may create in heap mode.
#[derive(Clone, Copy, Debug)]
struct Charge {
    own: u64,
    device: u64,
    max_new_heap: u64,
}

impl Charge {
    /// The bytes counted as pending while the buffer is created (both terms see them).
    fn pending(self) -> u64 {
        self.own.max(self.device)
    }
}

fn state() -> MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

impl State {
    fn resident(&self) -> u64 {
        self.live_device_bytes
            + self.cached_bytes
            + self.arena_idle()
            + self.host_bytes
            + self.registered_bytes
            + self.releasing_bytes
    }

    fn note_peaks(&mut self, device: &Device) {
        let resident = self.resident();
        let allocated = device.current_allocated_size();
        self.peak_resident_bytes = self.peak_resident_bytes.max(resident);
        self.peak_device_allocated_bytes = self.peak_device_allocated_bytes.max(allocated);
        let p = &mut self.phase;
        p.peak_resident_bytes = p.peak_resident_bytes.max(resident);
        p.peak_live_device_bytes = p.peak_live_device_bytes.max(self.live_device_bytes);
        p.peak_device_allocated_bytes = p.peak_device_allocated_bytes.max(allocated);
    }

    /// The bytes counted against the budget.
    fn in_use(&self, budget: &Budget, device: &Device) -> u64 {
        let own = self.resident() + self.pending_bytes;
        match budget.scope {
            BudgetScope::Allocator => own,
            BudgetScope::Device => own.max(device.current_allocated_size() + self.pending_bytes),
        }
    }

    /// What a fresh buffer of `len` bytes is charged against the budget ([`Charge`]). Normally
    /// `len` on both terms. In heap mode under the device scope the device term is the heap
    /// memory the buffer makes Metal allocate: the whole new heap when one is needed (a new
    /// shared heap is cut to the remaining budget), and nothing when an existing heap has room.
    /// So `currentAllocatedSize` cannot pass the limit by up to a heap's size, and the room
    /// left in the last heap is still granted (H1e review R1).
    fn fresh_charge(&self, len: u64, budget: &Budget, device: &Device) -> Charge {
        if budget.scope != BudgetScope::Device || !heap_mode() {
            return Charge { own: len, device: len, max_new_heap: u64::MAX };
        }
        let on_device = device.current_allocated_size() + self.pending_bytes;
        let headroom = budget.limit.saturating_sub(on_device);
        let growth = super::residency::heap_growth(device, len, headroom);
        // A heap created after all (a race filled the room) is at most the block's own size.
        Charge { own: len, device: growth, max_new_heap: growth.max(len) }
    }

    /// Whether a fresh buffer with charge `c` fits the budget.
    fn fits_charge(&self, c: Charge, budget: &Budget, device: &Device) -> bool {
        let own = self.resident() + self.pending_bytes;
        let fits = own.saturating_add(c.own) <= budget.limit;
        match budget.scope {
            BudgetScope::Allocator => fits,
            BudgetScope::Device => {
                let on_device = device.current_allocated_size() + self.pending_bytes;
                fits && on_device.saturating_add(c.device) <= budget.limit
            }
        }
    }

    /// A cached block of exactly `class`, else one of up to twice it.
    fn take_close(&mut self, class: u64) -> Option<(u64, Cached)> {
        let (&size, _) =
            self.cache.range(class..=class.saturating_mul(2)).find(|(_, v)| !v.is_empty())?;
        self.take_at(size)
    }

    /// Under budget pressure: the smallest cached block of at least `class` and at most
    /// [`PRESSURE_REUSE_MAX_RATIO`] times it, for requests of at least
    /// [`PRESSURE_REUSE_MIN_BYTES`].
    fn take_for_pressure(&mut self, class: u64) -> Option<(u64, Cached)> {
        if class < PRESSURE_REUSE_MIN_BYTES {
            return None;
        }
        let max = class.saturating_mul(PRESSURE_REUSE_MAX_RATIO);
        let (&size, _) = self.cache.range(class..=max).find(|(_, v)| !v.is_empty())?;
        self.take_at(size)
    }

    fn take_at(&mut self, size: u64) -> Option<(u64, Cached)> {
        let blocks = self.cache.get_mut(&size)?;
        let block = blocks.pop()?;
        if blocks.is_empty() {
            self.cache.remove(&size);
        }
        self.cached_bytes -= size;
        Some((size, block))
    }

    /// Cached blocks, largest first, until a fresh buffer with charge `c` would fit; moved to
    /// `releasing`.
    fn evict_for(&mut self, c: Charge, budget: &Budget, device: &Device) -> Vec<Buffer> {
        if budget.scope == BudgetScope::Device && heap_mode() {
            return self.evict_whole_heaps_for(c, budget, device);
        }
        let bytes = c.own.max(c.device);
        let need = self.in_use(budget, device).saturating_add(bytes).saturating_sub(budget.limit);
        let mut victims = Vec::new();
        self.evict_largest(need, &mut victims);
        victims
    }

    /// Moves cached blocks, largest first, to `victims` until `need` bytes are freed; returns
    /// the bytes moved.
    fn evict_largest(&mut self, need: u64, victims: &mut Vec<Buffer>) -> u64 {
        let mut freed = 0u64;
        while freed < need {
            let Some(&size) = self.cache.keys().next_back() else { break };
            let Some((size, block)) = self.take_at(size) else { break };
            self.releasing_bytes += size;
            self.counters.evicted_bytes += size;
            freed += size;
            victims.push(block.buffer);
        }
        freed
    }

    /// Heap mode, device scope: evicting a cached block lowers `currentAllocatedSize` only when
    /// its heap then holds nothing else. So the device's excess is freed by whole heaps whose
    /// blocks are all cached (largest first), and when those cannot cover it nothing is evicted:
    /// the allocation is refused with the cache intact, instead of throwing the whole cache away
    /// and refusing anyway (H1e review R2). Then the allocator's own excess, if any is left, is
    /// freed largest first as in set mode.
    fn evict_whole_heaps_for(
        &mut self,
        c: Charge,
        budget: &Budget,
        device: &Device,
    ) -> Vec<Buffer> {
        let own = self.resident() + self.pending_bytes;
        let on_device = device.current_allocated_size() + self.pending_bytes;
        let need_own = own.saturating_add(c.own).saturating_sub(budget.limit);
        let need_device = on_device.saturating_add(c.device).saturating_sub(budget.limit);
        let footprint = super::residency::heap_footprint(
            self.cache.values().flatten().map(|c| -> &metal::BufferRef { &c.buffer }),
        );
        let mut whole: Vec<(usize, u64)> = footprint
            .into_iter()
            .filter(|(_, (_, all_cached))| *all_cached)
            .map(|(key, (size, _))| (key, size))
            .collect();
        if whole.iter().map(|&(_, size)| size).sum::<u64>() < need_device {
            return Vec::new();
        }
        whole.sort_by_key(|&(_, size)| std::cmp::Reverse(size));
        let mut chosen = std::collections::BTreeSet::new();
        let mut device_freed = 0u64;
        for (key, size) in whole {
            if device_freed >= need_device {
                break;
            }
            chosen.insert(key);
            device_freed += size;
        }
        let mut victims = Vec::new();
        let mut own_freed = 0u64;
        let sizes: Vec<u64> = self.cache.keys().copied().collect();
        for size in sizes {
            let Some(blocks) = self.cache.get_mut(&size) else { continue };
            let mut i = 0;
            while i < blocks.len() {
                let in_chosen = super::residency::heap_key(&blocks[i].buffer)
                    .is_some_and(|key| chosen.contains(&key));
                if in_chosen {
                    victims.push(blocks.swap_remove(i).buffer);
                    own_freed += size;
                } else {
                    i += 1;
                }
            }
            if blocks.is_empty() {
                self.cache.remove(&size);
            }
        }
        self.cached_bytes -= own_freed;
        self.releasing_bytes += own_freed;
        self.counters.evicted_bytes += own_freed;
        self.evict_largest(need_own.saturating_sub(own_freed), &mut victims);
        victims
    }

    /// Every cached block and every empty arena chunk, moved to `releasing`.
    fn drain(&mut self) -> Vec<Buffer> {
        let cache = std::mem::take(&mut self.cache);
        self.releasing_bytes += self.cached_bytes;
        self.cached_bytes = 0;
        let mut all: Vec<Buffer> = cache.into_values().flatten().map(|c| c.buffer).collect();
        all.extend(self.take_empty_chunks());
        all
    }

    /// R1: the bytes of the arena chunks that are not handed out.
    fn arena_idle(&self) -> u64 {
        self.arena_bytes - self.arena_live_bytes
    }

    /// R1: the bytes of the arena chunks that hold no block: the arena's free space that can be
    /// released (the rest of [`Self::arena_idle`] is pinned by the blocks of its chunks).
    fn arena_releasable(&self) -> u64 {
        self.chunks.values().filter(|c| c.used == 0).map(|c| c.size).sum()
    }

    /// R1: a range of `len` bytes from the arena for `stream` (`None`: a synchronous
    /// allocation), best fit among the free ranges that no other stream freed (no wait), else
    /// among all (the smallest free range that holds it; the lowest chunk and offset among
    /// equals), handed out: `(chunk base, offset, streams that freed it)`.
    fn arena_take(
        &mut self,
        len: u64,
        stream: Option<StreamKey>,
    ) -> Option<(u64, u64, Vec<StreamKey>)> {
        let mut best: Option<(bool, u64, u64, u64)> = None;
        for (&base, chunk) in &self.chunks {
            for (&off, e) in &chunk.free {
                if e.len < len {
                    continue;
                }
                let waits = e.freed_on.iter().any(|&f| Some(f) != stream);
                if best.is_none_or(|(w, l, _, _)| (waits, e.len) < (w, l)) {
                    best = Some((waits, e.len, base, off));
                }
            }
        }
        let (_, _, base, off) = best?;
        let chunk = self.chunks.get_mut(&base)?;
        let e = chunk.free.remove(&off)?;
        if e.len > len {
            chunk.free.insert(off + len, Extent { len: e.len - len, freed_on: e.freed_on.clone() });
        }
        chunk.used += len;
        self.arena_live_bytes += len;
        Some((base, off, e.freed_on))
    }

    /// R1: returns `[off, off + len)` of the chunk at `base`, freed in the order of `freer`
    /// (`None`: no work may still use it), merged with its free neighbours.
    fn arena_put(&mut self, base: u64, off: u64, len: u64, freer: Option<StreamKey>) {
        let Some(chunk) = self.chunks.get_mut(&base) else { return };
        chunk.used -= len;
        self.arena_live_bytes -= len;
        let mut start = off;
        let mut e = Extent { len, freed_on: freer.into_iter().collect() };
        let prev = chunk.free.range(..off).next_back().map(|(&o, p)| (o, p.len));
        if let Some((o, l)) = prev.filter(|&(o, l)| o + l == off) {
            let p = chunk.free.remove(&o).expect("the previous range");
            e.len += l;
            merge_streams(&mut e.freed_on, p.freed_on);
            start = o;
        }
        if let Some(next) = chunk.free.remove(&(off + len)) {
            e.len += next.len;
            merge_streams(&mut e.freed_on, next.freed_on);
        }
        chunk.free.insert(start, e);
    }

    /// R1: a new arena chunk of `size` bytes, all free.
    fn insert_chunk(&mut self, buffer: Buffer, size: u64) {
        let mut free = BTreeMap::new();
        free.insert(0, Extent { len: size, freed_on: Vec::new() });
        self.chunks.insert(buffer.gpu_address(), Chunk { buffer, size, used: 0, free });
        self.arena_bytes += size;
        self.counters.arena_chunks_created += 1;
        self.counters.arena_chunk_bytes += size;
    }

    /// R1: the arena chunks that hold no block, removed and moved to `releasing`.
    fn take_empty_chunks(&mut self) -> Vec<Buffer> {
        self.take_empty_chunks_over(0)
    }

    /// R1: empty arena chunks, largest first, removed and moved to `releasing` until the cached
    /// bytes plus the arena's free bytes are at most `cap` (or no empty chunk is left).
    fn take_empty_chunks_over(&mut self, cap: u64) -> Vec<Buffer> {
        let mut empty: Vec<(u64, u64)> =
            self.chunks.iter().filter(|(_, c)| c.used == 0).map(|(&b, c)| (c.size, b)).collect();
        empty.sort_unstable_by(|a, b| b.cmp(a));
        let mut out = Vec::with_capacity(empty.len());
        for (_, base) in empty {
            if self.cached_bytes + self.arena_idle() <= cap {
                break;
            }
            let chunk = self.chunks.remove(&base).expect("an empty chunk");
            self.arena_bytes -= chunk.size;
            self.releasing_bytes += chunk.size;
            self.counters.arena_chunks_released += 1;
            self.counters.arena_released_bytes += chunk.size;
            out.push(chunk.buffer);
        }
        out
    }
}

/// R1: adds the streams of `more` to `into`, once each.
fn merge_streams(into: &mut Vec<StreamKey>, more: Vec<StreamKey>) {
    for k in more {
        if !into.contains(&k) {
            into.push(k);
        }
    }
}

/// R1: the arena's switch. Unset (the default): `auto` on a Mac with at least
/// [`ARENA_DEFAULT_MIN_RAM_BYTES`] of physical memory, else off (owner decision after W6b: the
/// arena raises the Groth16 group bound at 2^28 by ~0.15 GiB, accepted on 32 GB+ Macs).
/// `0`/`off`/`false`: off, the W6 allocator. `auto`: on in a process that asked for it ([`set_arena_auto`]: the shard prover's worker
/// builder does, the Groth16 helper does not) while the residency set is in use (the verified
/// chips), not in heap mode: the R1 note's measured shape. `1`/`on`/`true`: on everywhere.
pub const ARENA_ENV: &str = "SP1_METAL_POOL_ARENA";

/// R1: with [`ARENA_ENV`] unset, the arena follows `auto` on Macs with at least this much
/// physical memory (`hw.memsize`): 32 GiB, the 32 GB Macs and up. Below it, and when the memory
/// is unknown, it stays off.
pub const ARENA_DEFAULT_MIN_RAM_BYTES: u64 = 32 << 30;

/// Whether the arena follows `auto` with [`ARENA_ENV`] unset, on a Mac with `ram` bytes of
/// physical memory (None: unknown).
pub fn arena_default_auto(ram: Option<u64>) -> bool {
    ram.is_some_and(|ram| ram >= ARENA_DEFAULT_MIN_RAM_BYTES)
}

/// [`set_arena_auto`]'s value.
static ARENA_AUTO: AtomicBool = AtomicBool::new(false);

/// R1: with [`ARENA_ENV`]`=auto`, turns the arena on (or off) for the rest of the process; with
/// any other value it does nothing. The shard prover's worker builder (sp1-gpu-prover
/// `register_metal_pool_cache`) calls it with `true` before its provers allocate; a process that
/// never calls it (the Groth16 helper, whose one proof per process measured a higher peak with
/// the arena: R1 note) keeps the per-block cache. Blocks already handed out keep their kind, so
/// switching is safe at any time.
pub fn set_arena_auto(on: bool) {
    ARENA_AUTO.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// R1: the size of an arena chunk in bytes (same suffixes as the budget), default
/// [`ARENA_CHUNK_BYTES`]. A block larger than it gets a chunk of its own size.
pub const ARENA_CHUNK_ENV: &str = "SP1_METAL_ARENA_CHUNK_BYTES";

/// R1: device blocks of at least this many bytes come from the arena: 64 MiB.
pub const ARENA_MIN_BYTES: u64 = 64 << 20;

/// R1: the default arena chunk size: 512 MiB. Of the sizes the R1 note simulated on recorded
/// allocation traces (256 MiB to 4 GiB), it gave the lowest resident peaks at the 2^28 setting,
/// at the 16 GiB budget and in the Groth16 helper together (4 GiB chunks raised the helper's
/// peak by ~1 GiB, measured).
pub const ARENA_CHUNK_BYTES: u64 = 512 << 20;

/// R1: whether blocks of at least [`ARENA_MIN_BYTES`] come from the arena ([`ARENA_ENV`], read
/// once: `1` on, `auto` [`set_arena_auto`] in residency-set mode, unset `auto` on Macs with at
/// least [`ARENA_DEFAULT_MIN_RAM_BYTES`], anything else off).
pub fn arena_enabled() -> bool {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    let forced =
        *FORCED.get_or_init(|| match std::env::var(ARENA_ENV).ok().as_deref().map(str::trim) {
            Some("1") | Some("on") | Some("true") => Some(true),
            Some("auto") => None,
            None if arena_default_auto(super::info::physical_memory_bytes()) => None,
            _ => Some(false),
        });
    forced.unwrap_or_else(|| {
        ARENA_AUTO.load(std::sync::atomic::Ordering::SeqCst)
            && super::residency::mode() == super::residency::Mode::Set
    })
}

/// R1: the arena chunk size ([`ARENA_CHUNK_ENV`], at least [`ARENA_MIN_BYTES`]; read once).
pub fn arena_chunk_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var(ARENA_CHUNK_ENV)
            .ok()
            .and_then(|v| budget::parse_bytes(&v))
            .unwrap_or(ARENA_CHUNK_BYTES)
            .max(ARENA_MIN_BYTES)
    })
}

/// R1: the allocator's device-block traffic on the SP1_METAL_TIMELINE timeline (for the churn
/// analysis, `sp1-gpu/tools/metal/r1/`): `kind` "h" a cache hit, "p" a pressure reuse, "n" a fresh
/// block, "a" an arena block (`bytes`: the request's size class), "c" a new arena chunk (its
/// size), "f" a free into the cache or the arena, "x" a free released at once (`bytes`: the
/// block's size); the count field is the block's GPU address. Pinned host memory: "H+"/"H-"
/// (bytes, CPU address); registered host memory "G+"/"G-".
fn trace_block(kind: &str, bytes: u64, addr: u64) {
    if super::timeline::timeline_enabled() {
        super::timeline::buffer_event(kind, bytes, addr, super::timeline::now_ns());
    }
}

/// Releases buffers that were moved to `releasing`, then takes their bytes off it.
fn release_moved(buffers: Vec<Buffer>) -> u64 {
    let bytes: u64 = buffers.iter().map(|b| b.length()).sum();
    release_buffers(buffers);
    let mut s = state();
    s.releasing_bytes -= bytes;
    s.counters.released_bytes += bytes;
    bytes
}

fn no_device() -> AllocError {
    AllocError::NoDevice
}

// ---------------------------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------------------------

/// Allocates `bytes` of device memory for use on `stream` (`None`: a synchronous allocation, for
/// any stream), and returns its region (device pointer `region.gpu`). Zero bytes is an error here;
/// the C entry points return a null pointer for it.
pub fn alloc_device(bytes: u64, stream: Option<StreamKey>) -> Result<Arc<Region>, AllocError> {
    let device = device().ok_or_else(no_device)?;
    let budget = budget::budget().ok_or_else(no_device)?;
    let Some(class) = block_size(bytes, budget.max_buffer_length) else {
        state().counters.failures += 1;
        return Err(AllocError::TooLarge { bytes, max_buffer_length: budget.max_buffer_length });
    };
    let mut drained = false;
    // R1: blocks of at least ARENA_MIN_BYTES come from the arena while it can make chunks.
    let mut use_arena = class >= ARENA_MIN_BYTES && arena_enabled();
    loop {
        if use_arena {
            match alloc_from_arena(device, &budget, bytes, class, stream) {
                ArenaAlloc::Done(region) => return Ok(region),
                ArenaAlloc::Retry => continue,
                ArenaAlloc::Fallback => use_arena = false,
            }
        }
        let mut s = state();
        let mut charge = Charge { own: class, device: class, max_new_heap: u64::MAX };
        let taken = match s.take_close(class) {
            Some(t) => Some((t, false)),
            None => {
                charge = s.fresh_charge(class, &budget, device);
                if s.fits_charge(charge, &budget, device) {
                    None
                } else {
                    s.take_for_pressure(class).map(|t| (t, true))
                }
            }
        };
        if let Some(((size, cached), pressure)) = taken {
            let region = Arc::new(device_region(cached.buffer, bytes, size));
            addr::insert(region.clone());
            s.live.insert(
                region.gpu,
                Live { region: region.clone(), is_async: stream.is_some(), chunk: None },
            );
            s.live_device_bytes += size;
            s.counters.reused_allocs += 1;
            s.counters.reused_bytes += size;
            s.counters.pressure_reuses += pressure as u64;
            s.phase.reused_bytes += size;
            s.note_peaks(device);
            drop(s);
            trace_block(if pressure { "p" } else { "h" }, class, region.gpu);
            match (cached.freed_on, stream) {
                (Some(freer), Some(taker)) if freer != taker => {
                    stream_order().order_after(taker, freer)
                }
                (Some(freer), None) => stream_order().synchronize(freer),
                _ => {}
            }
            return Ok(region);
        }
        if !s.fits_charge(charge, &budget, device) {
            let mut victims = s.evict_for(charge, &budget, device);
            if victims.is_empty() {
                victims = s.take_empty_chunks();
            }
            if victims.is_empty() {
                s.counters.failures += 1;
                let in_use = s.in_use(&budget, device);
                return Err(AllocError::OverBudget { bytes, in_use, limit: budget.limit });
            }
            drop(s);
            release_moved(victims);
            continue;
        }
        let pending = charge.pending();
        s.pending_bytes += pending;
        drop(s);
        let Some(buffer) = new_shared_buffer(device, class, charge.max_new_heap) else {
            let mut s = state();
            s.pending_bytes -= pending;
            if drained {
                s.counters.failures += 1;
                return Err(AllocError::OutOfMemory { bytes });
            }
            drained = true;
            s.counters.drain_retries += 1;
            let all = s.drain();
            drop(s);
            release_moved(all);
            continue;
        };
        // Still counted as pending, so that a concurrent budget check sees these bytes.
        observe_created(&buffer);
        let region = Arc::new(device_region(buffer, bytes, class));
        // Pending to live in one critical section.
        let mut s = state();
        addr::insert(region.clone());
        s.pending_bytes -= pending;
        s.live.insert(
            region.gpu,
            Live { region: region.clone(), is_async: stream.is_some(), chunk: None },
        );
        s.live_device_bytes += class;
        s.counters.fresh_allocs += 1;
        s.counters.fresh_bytes += class;
        s.phase.fresh_bytes += class;
        s.note_peaks(device);
        drop(s);
        trace_block("n", class, region.gpu);
        return Ok(region);
    }
}

/// What [`alloc_from_arena`] did.
enum ArenaAlloc {
    Done(Arc<Region>),
    /// Memory was released to make room: try again.
    Retry,
    /// No chunk can be made for the block (budget or Metal): allocate it on its own.
    Fallback,
}

/// R1: a block of `class` bytes (`bytes` requested) from the arena: a free range of a chunk,
/// else a new chunk of [`arena_chunk_bytes`] (or the block's size, when it is larger or only that
/// fits the budget).
fn alloc_from_arena(
    device: &Device,
    budget: &Budget,
    bytes: u64,
    class: u64,
    stream: Option<StreamKey>,
) -> ArenaAlloc {
    let mut s = state();
    if let Some((base, off, freed_on)) = s.arena_take(class, stream) {
        let region = arena_region(&s, base, off, bytes, class);
        addr::insert(region.clone());
        s.live.insert(
            region.gpu,
            Live { region: region.clone(), is_async: stream.is_some(), chunk: Some(base) },
        );
        s.live_device_bytes += class;
        s.counters.arena_allocs += 1;
        s.counters.arena_alloc_bytes += class;
        s.counters.reused_allocs += 1;
        s.counters.reused_bytes += class;
        s.phase.reused_bytes += class;
        s.note_peaks(device);
        drop(s);
        trace_block("a", class, region.gpu);
        order_after_freers(stream, freed_on);
        return ArenaAlloc::Done(region);
    }
    // A new chunk: the chunk size when it fits the budget, else the block's own size.
    let wanted = arena_chunk_bytes().max(class).min(budget.max_buffer_length);
    let mut size = wanted;
    let mut charge = s.fresh_charge(size, budget, device);
    if !s.fits_charge(charge, budget, device) && size > class {
        size = class;
        charge = s.fresh_charge(size, budget, device);
    }
    if !s.fits_charge(charge, budget, device) {
        // Empty chunks first (they hold nothing), then the normal path (which evicts cached
        // blocks or refuses).
        let victims = s.take_empty_chunks();
        drop(s);
        if victims.is_empty() {
            return ArenaAlloc::Fallback;
        }
        release_moved(victims);
        return ArenaAlloc::Retry;
    }
    let pending = charge.pending();
    s.pending_bytes += pending;
    drop(s);
    let Some(buffer) = new_shared_buffer(device, size, charge.max_new_heap) else {
        state().pending_bytes -= pending;
        return ArenaAlloc::Fallback;
    };
    // Still counted as pending, so that a concurrent budget check sees these bytes.
    observe_created(&buffer);
    let base = buffer.gpu_address();
    trace_block("c", size, base);
    let mut s = state();
    s.pending_bytes -= pending;
    s.insert_chunk(buffer, size);
    s.counters.fresh_allocs += 1;
    s.counters.fresh_bytes += size;
    s.phase.fresh_bytes += size;
    // Best fit again: another thread may have freed a closer range meanwhile.
    let (base, off, freed_on) = s.arena_take(class, stream).expect("a new chunk holds the block");
    let region = arena_region(&s, base, off, bytes, class);
    addr::insert(region.clone());
    s.live.insert(
        region.gpu,
        Live { region: region.clone(), is_async: stream.is_some(), chunk: Some(base) },
    );
    s.live_device_bytes += class;
    s.counters.arena_allocs += 1;
    s.counters.arena_alloc_bytes += class;
    s.note_peaks(device);
    drop(s);
    trace_block("a", class, region.gpu);
    order_after_freers(stream, freed_on);
    ArenaAlloc::Done(region)
}

/// R1: orders a block's new user (`stream`; `None`: the host, synchronously) after every stream
/// that freed its range.
fn order_after_freers(stream: Option<StreamKey>, freed_on: Vec<StreamKey>) {
    for freer in freed_on {
        match stream {
            Some(taker) if taker != freer => stream_order().order_after(taker, freer),
            Some(_) => {}
            None => stream_order().synchronize(freer),
        }
    }
}

/// R1: the region of `[off, off + class)` of the chunk at `base` (`bytes` requested).
fn arena_region(s: &State, base: u64, off: u64, bytes: u64, class: u64) -> Arc<Region> {
    let chunk = &s.chunks[&base];
    Arc::new(Region {
        gpu: base + off,
        cpu: chunk.buffer.contents() as usize + off as usize,
        buffer: chunk.buffer.clone(),
        kind: RegionKind::Device,
        buffer_offset: off,
        len: bytes,
        capacity: class,
    })
}

fn device_region(buffer: Buffer, len: u64, capacity: u64) -> Region {
    Region {
        gpu: buffer.gpu_address(),
        cpu: buffer.contents() as usize,
        buffer,
        kind: RegionKind::Device,
        buffer_offset: 0,
        len,
        capacity,
    }
}

/// Frees the device block that starts at `gpu`, in the order of `stream` (`None`: synchronously,
/// after every stream is idle, as `cudaFree` synchronizes the device).
pub fn free_device(gpu: u64, stream: Option<StreamKey>) -> Result<(), AllocError> {
    if stream.is_none() {
        stream_order().synchronize_all();
    }
    let mut s = state();
    let Some(live) = s.live.remove(&gpu) else {
        // As CUDA's `cuda_free_async` (`stream.cu`): only the stream-ordered free of a block
        // `cuda_free_live_blocks` already freed is a no-op; `cudaFree` still refuses it.
        return if s.live_blocks_freed && stream.is_some() {
            Ok(())
        } else {
            Err(AllocError::InvalidPointer)
        };
    };
    addr::remove(gpu);
    let size = live.region.capacity;
    s.live_device_bytes -= size;
    if let Some(base) = live.chunk {
        // R1: back to its arena chunk.
        s.arena_put(base, live.region.buffer_offset, size, stream);
        drop(s);
        trace_block("f", size, gpu);
        return Ok(());
    }
    let cap = budget::budget().map_or(0, |b| b.pool_cap);
    let buffer = live.region.buffer.clone();
    drop(live);
    if s.cached_bytes + size <= cap {
        s.cache.entry(size).or_default().push(Cached { buffer, freed_on: stream });
        s.cached_bytes += size;
        drop(s);
        trace_block("f", size, gpu);
        return Ok(());
    }
    s.releasing_bytes += size;
    drop(s);
    trace_block("x", size, gpu);
    let t = Instant::now();
    release_moved(vec![buffer]);
    let waited = t.elapsed().as_nanos() as u64;
    let mut s = state();
    s.counters.over_cap_releases += 1;
    s.counters.over_cap_bytes += size;
    s.counters.over_cap_wait_ns += waited;
    Ok(())
}

/// Releases every cached block and every empty arena chunk (once every stream is idle); returns
/// the bytes released.
pub fn release_cached() -> u64 {
    let all = state().drain();
    release_moved(all)
}

/// IT1 (docs/metal-port/PLAN.md E-W6b-16): the cached blocks (size and count) and the empty arena
/// chunks (sizes) an idle trim released, for [`refill_idle_pool`] to create again.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PoolShape {
    pub blocks: BTreeMap<u64, usize>,
    pub chunks: BTreeMap<u64, usize>,
}

impl PoolShape {
    /// The bytes of the blocks and chunks.
    pub fn bytes(&self) -> u64 {
        let sum = |m: &BTreeMap<u64, usize>| m.iter().map(|(&b, &n)| b * n as u64).sum::<u64>();
        sum(&self.blocks) + sum(&self.chunks)
    }

    /// The larger count of each size, of `self` and `other`.
    fn merge_max(&mut self, other: PoolShape) {
        for (mine, theirs) in [(&mut self.blocks, other.blocks), (&mut self.chunks, other.chunks)] {
            for (size, n) in theirs {
                let e = mine.entry(size).or_default();
                *e = (*e).max(n);
            }
        }
    }
}

impl State {
    /// IT1: the cache's blocks and the empty arena chunks, by size.
    fn pool_shape(&self) -> PoolShape {
        let mut shape = PoolShape::default();
        for (&size, blocks) in &self.cache {
            if !blocks.is_empty() {
                shape.blocks.insert(size, blocks.len());
            }
        }
        for chunk in self.chunks.values().filter(|c| c.used == 0) {
            *shape.chunks.entry(chunk.size).or_default() += 1;
        }
        shape
    }
}

/// IT1: [`release_cached`] for an idle server, which also remembers what it released (merged with
/// what an earlier idle trim released, when no [`refill_idle_pool`] came between), so that the
/// next proof can start from the same pool as a warm one. Returns the bytes released.
pub fn release_cached_for_idle() -> u64 {
    let mut s = state();
    let shape = s.pool_shape();
    s.idle_shape.get_or_insert_with(PoolShape::default).merge_max(shape);
    let all = s.drain();
    drop(s);
    release_moved(all)
}

/// IT1: what [`refill_idle_pool`] created.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdleRefill {
    /// Cached blocks and empty arena chunks created, and their bytes.
    pub buffers: u64,
    pub bytes: u64,
    /// Bytes not created: the cache already held them, or the cache cap or the budget left no
    /// room (never evicts), or Metal refused the buffer.
    pub skipped_bytes: u64,
}

/// IT1: creates again, fresh, the cached blocks and the empty arena chunks that the idle trims
/// released since the last call (`None` when none did), so that the proof that follows starts
/// from the pool a warm proof starts from and reaches the same peak. Without it, a proof that
/// refills an empty cache keeps a different mix of size classes and holds about 0.5 GiB more at
/// the 16 GiB budget with the arena off (IT1 note §4). Sizes the cache already holds count; a
/// block is created only while the cache stays within its cap and the budget has room (nothing is
/// evicted); every block is created with no stream to wait for. The caller makes sure that no
/// proof is in flight.
pub fn refill_idle_pool() -> Option<IdleRefill> {
    let shape = state().idle_shape.take()?;
    let mut out = IdleRefill { skipped_bytes: shape.bytes(), ..IdleRefill::default() };
    let (Some(device), Some(budget)) = (device(), budget::budget()) else { return Some(out) };
    let have = state().pool_shape();
    // The sizes missing from the pool, largest first; each is counted skipped until created.
    let missing = |shape: &BTreeMap<u64, usize>, have: &BTreeMap<u64, usize>| {
        let mut sizes = Vec::new();
        for (&size, &n) in shape.iter().rev() {
            let held = have.get(&size).copied().unwrap_or(0);
            sizes.extend(std::iter::repeat_n(size, n.saturating_sub(held)));
        }
        sizes
    };
    let blocks = missing(&shape.blocks, &have.blocks).into_iter().map(|size| (size, false));
    let chunks = missing(&shape.chunks, &have.chunks).into_iter().map(|size| (size, true));
    for (size, chunk) in blocks.chain(chunks) {
        if refill_one(device, &budget, size, chunk) {
            out.buffers += 1;
            out.bytes += size;
            out.skipped_bytes -= size;
        }
    }
    Some(out)
}

/// IT1: creates one cached block (or, `chunk`, one empty arena chunk) of `size` bytes for
/// [`refill_idle_pool`], when the cache cap and the budget have room; whether it did.
fn refill_one(device: &Device, budget: &Budget, size: u64, chunk: bool) -> bool {
    let mut s = state();
    let pooled = s.cached_bytes + if chunk { s.arena_idle() } else { 0 };
    if pooled.saturating_add(size) > budget.pool_cap {
        return false;
    }
    let charge = s.fresh_charge(size, budget, device);
    if !s.fits_charge(charge, budget, device) {
        return false;
    }
    let pending = charge.pending();
    s.pending_bytes += pending;
    drop(s);
    let Some(buffer) = new_shared_buffer(device, size, charge.max_new_heap) else {
        state().pending_bytes -= pending;
        return false;
    };
    // Still counted as pending, so that a concurrent budget check sees these bytes.
    observe_created(&buffer);
    let mut s = state();
    s.pending_bytes -= pending;
    s.counters.fresh_allocs += 1;
    s.counters.fresh_bytes += size;
    s.phase.fresh_bytes += size;
    if chunk {
        trace_block("c", size, buffer.gpu_address());
        s.insert_chunk(buffer, size);
    } else {
        trace_block("f", size, buffer.gpu_address());
        s.cache.entry(size).or_default().push(Cached { buffer, freed_on: None });
        s.cached_bytes += size;
    }
    s.note_peaks(device);
    true
}

/// R1: releases arena chunks that hold no block, largest first, until the cache and the
/// arena's free ranges together hold at most the cache cap (once every stream is idle); returns
/// the bytes released. The server calls it after each proof, so the freed memory kept between
/// proofs is bounded by the cap, as the cache's was.
pub fn trim_pool() -> u64 {
    let cap = budget::budget().map_or(0, |b| b.pool_cap);
    let empty = state().take_empty_chunks_over(cap);
    release_moved(empty)
}

/// Frees every block `cuda_malloc_async` handed out that is still live, once every stream is
/// idle, releases the cache (CUDA trims its pool to 0), and makes a later `cuda_free_async` of an
/// unknown pointer do nothing (as CUDA's `cuda_free_live_blocks`, for a process about to stop
/// using the GPU). Returns the requested bytes of the live blocks freed, as CUDA's.
pub fn free_live_blocks() -> u64 {
    let mut s = state();
    s.live_blocks_freed = true;
    let keys: Vec<u64> = s.live.iter().filter(|(_, l)| l.is_async).map(|(&k, _)| k).collect();
    let mut buffers = Vec::with_capacity(keys.len());
    let mut freed = 0;
    for k in keys {
        if let Some(live) = s.live.remove(&k) {
            addr::remove(k);
            s.live_device_bytes -= live.region.capacity;
            freed += live.region.len;
            match live.chunk {
                // R1: back to its chunk; the drain below releases the chunks left empty.
                Some(base) => {
                    s.arena_put(base, live.region.buffer_offset, live.region.capacity, None)
                }
                None => {
                    s.releasing_bytes += live.region.capacity;
                    buffers.push(live.region.buffer.clone());
                }
            }
        }
    }
    buffers.extend(s.drain());
    drop(s);
    release_moved(buffers);
    freed
}

/// Tells the allocator that `stream` is being destroyed with its work finished: blocks it freed no
/// longer wait for it (H1b calls this from `cuda_stream_destroy`, after synchronizing).
pub fn forget_stream(stream: StreamKey) {
    let mut s = state();
    for block in s.cache.values_mut().flatten() {
        if block.freed_on == Some(stream) {
            block.freed_on = None;
        }
    }
    for e in s.chunks.values_mut().flat_map(|c| c.free.values_mut()) {
        e.freed_on.retain(|&k| k != stream);
    }
}

// ---------------------------------------------------------------------------------------------
// Host memory
// ---------------------------------------------------------------------------------------------

/// Allocates `bytes` of pinned host memory (a shared buffer's `contents()`), counted against the
/// budget like device memory.
pub fn alloc_host(bytes: u64) -> Result<Arc<Region>, AllocError> {
    let device = device().ok_or_else(no_device)?;
    let budget = budget::budget().ok_or_else(no_device)?;
    if bytes > budget.max_buffer_length {
        state().counters.failures += 1;
        return Err(AllocError::TooLarge { bytes, max_buffer_length: budget.max_buffer_length });
    }
    let mut drained = false;
    loop {
        let mut s = state();
        let charge = s.fresh_charge(bytes, &budget, device);
        if !s.fits_charge(charge, &budget, device) {
            let mut victims = s.evict_for(charge, &budget, device);
            if victims.is_empty() {
                victims = s.take_empty_chunks();
            }
            if victims.is_empty() {
                s.counters.failures += 1;
                let in_use = s.in_use(&budget, device);
                return Err(AllocError::OverBudget { bytes, in_use, limit: budget.limit });
            }
            drop(s);
            release_moved(victims);
            continue;
        }
        let pending = charge.pending();
        s.pending_bytes += pending;
        drop(s);
        let Some(buffer) = new_shared_buffer(device, bytes, charge.max_new_heap) else {
            let mut s = state();
            s.pending_bytes -= pending;
            if drained {
                s.counters.failures += 1;
                return Err(AllocError::OutOfMemory { bytes });
            }
            drained = true;
            s.counters.drain_retries += 1;
            let all = s.drain();
            drop(s);
            release_moved(all);
            continue;
        };
        // Still counted as pending, so that a concurrent budget check sees these bytes.
        observe_created(&buffer);
        let region = Arc::new(Region {
            gpu: buffer.gpu_address(),
            cpu: buffer.contents() as usize,
            buffer,
            kind: RegionKind::Host,
            buffer_offset: 0,
            len: bytes,
            capacity: bytes,
        });
        // Pending to pinned in one critical section.
        let mut s = state();
        addr::insert(region.clone());
        s.pending_bytes -= pending;
        s.host_bytes += bytes;
        s.note_peaks(device);
        drop(s);
        trace_block("H+", bytes, region.cpu as u64);
        return Ok(region);
    }
}

/// Frees pinned host memory from [`alloc_host`] (after every stream is idle).
pub fn free_host(ptr: usize) -> Result<(), AllocError> {
    let region = addr::starting_at_host(ptr)
        .filter(|r| r.kind == RegionKind::Host)
        .ok_or(AllocError::InvalidPointer)?;
    addr::remove(region.gpu);
    let buffer = region.buffer.clone();
    drop(region);
    trace_block("H-", buffer.length(), ptr as u64);
    let mut s = state();
    s.host_bytes -= buffer.length();
    s.releasing_bytes += buffer.length();
    drop(s);
    release_moved(vec![buffer]);
    Ok(())
}

/// Registers the caller's host memory `[ptr, ptr + bytes)`: its pages are wrapped in a no-copy
/// shared buffer, so that copies and kernels reach it directly. Returns `Ok(false)` when Metal
/// refuses the pages: the registration then succeeds without a buffer (copies from it are
/// pageable copies), as SYCL's `cuda_host_register` does.
///
/// # Safety
/// The memory must stay allocated until [`unregister_host`].
pub unsafe fn register_host(ptr: usize, bytes: u64) -> Result<bool, AllocError> {
    let device = device().ok_or_else(no_device)?;
    let page = page_size();
    // The caller's range and its pages; a range past the address space is not memory.
    let user_end = usize::try_from(bytes)
        .ok()
        .and_then(|b| ptr.checked_add(b))
        .ok_or(AllocError::InvalidPointer)?;
    let end = user_end.checked_next_multiple_of(page).ok_or(AllocError::InvalidPointer)?;
    {
        let mut s = state();
        if addr::host_overlaps(ptr, bytes)
            || overlaps(&s.unbacked_registrations, ptr, user_end)
            || overlaps(&s.registering, ptr, user_end)
        {
            return Err(AllocError::AlreadyRegistered);
        }
        s.registering.insert(ptr, user_end);
    }
    let start = ptr & !(page - 1);
    let buffer = new_no_copy_buffer(device, start as *mut c_void, (end - start) as u64);
    let Some(buffer) = buffer else {
        let mut s = state();
        s.registering.remove(&ptr);
        s.unbacked_registrations.insert(ptr, user_end);
        s.counters.unbacked_registrations += 1;
        return Ok(false);
    };
    observe_created(&buffer);
    let offset = (ptr - start) as u64;
    let region = Arc::new(Region {
        gpu: buffer.gpu_address() + offset,
        cpu: ptr,
        buffer,
        kind: RegionKind::Registered,
        buffer_offset: offset,
        len: bytes,
        capacity: bytes,
    });
    let mut s = state();
    addr::insert(region);
    s.registering.remove(&ptr);
    s.registered_bytes += end as u64 - start as u64;
    s.note_peaks(device);
    drop(s);
    trace_block("G+", end as u64 - start as u64, ptr as u64);
    Ok(true)
}

/// Whether `[start, end)` overlaps a range of `ranges` (start to end, disjoint).
fn overlaps(ranges: &BTreeMap<usize, usize>, start: usize, end: usize) -> bool {
    ranges.range(..end).next_back().is_some_and(|(_, &e)| e > start)
}

/// Unregisters host memory registered at `ptr` (after every stream is idle).
pub fn unregister_host(ptr: usize) -> Result<(), AllocError> {
    let Some(region) = addr::starting_at_host(ptr).filter(|r| r.kind == RegionKind::Registered)
    else {
        return if state().unbacked_registrations.remove(&ptr).is_some() {
            Ok(())
        } else {
            Err(AllocError::NotRegistered)
        };
    };
    addr::remove(region.gpu);
    let buffer = region.buffer.clone();
    drop(region);
    trace_block("G-", buffer.length(), ptr as u64);
    let mut s = state();
    s.registered_bytes -= buffer.length();
    s.releasing_bytes += buffer.length();
    drop(s);
    release_moved(vec![buffer]);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Memory info and counters
// ---------------------------------------------------------------------------------------------

/// `(free, total)` as `cuda_mem_get_info` reports it: `total` is the budget; `free` is the budget
/// less the bytes in use (live device blocks, pinned and registered host memory; cached blocks
/// count as free, since an allocation evicts them) and less the host reserve.
pub fn mem_info() -> Result<(u64, u64), AllocError> {
    let device = device().ok_or_else(no_device)?;
    let budget = budget::budget().ok_or_else(no_device)?;
    let s = state();
    // Cached blocks and empty arena chunks (R1) count as free: an allocation reuses or releases
    // them. The free ranges of chunks that still hold a block do not: they cannot be released.
    let idle = s.cached_bytes + s.arena_releasable();
    let own = s.resident() + s.pending_bytes - idle;
    let used = match budget.scope {
        BudgetScope::Allocator => own,
        BudgetScope::Device => own.max(device.current_allocated_size().saturating_sub(idle)),
    };
    Ok((budget.limit.saturating_sub(used).saturating_sub(budget.host_reserve), budget.limit))
}

/// A snapshot of the allocator's memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemStats {
    /// Device blocks handed out (their size classes).
    pub live_device_bytes: u64,
    /// The number of device blocks handed out.
    pub live_device_blocks: usize,
    /// Freed device blocks in the cache.
    pub cached_bytes: u64,
    /// Pinned host memory.
    pub host_bytes: u64,
    /// Registered host memory (whole pages).
    pub registered_bytes: u64,
    /// Buffers waiting for the streams before release.
    pub releasing_bytes: u64,
    /// R1: the arena chunks' bytes (their blocks are in `live_device_bytes`, the rest is free),
    /// the bytes handed out of them, and how many chunks there are.
    pub arena_bytes: u64,
    pub arena_live_bytes: u64,
    pub arena_chunks: usize,
    /// R1: the bytes of the arena chunks that hold no block (free for `cuda_mem_get_info`; the
    /// rest of the arena's free bytes is pinned by its chunks' blocks).
    pub arena_releasable_bytes: u64,
    /// The sum of the above (live, cached, free arena, host, registered, releasing): this
    /// allocator's GPU-resident bytes.
    pub resident_bytes: u64,
    /// The peak of `resident_bytes` since process start.
    pub peak_resident_bytes: u64,
    /// The device's `currentAllocatedSize` now (every Metal allocation of the process).
    pub device_allocated_bytes: u64,
    /// The peak of `device_allocated_bytes` seen at this allocator's allocations.
    pub peak_device_allocated_bytes: u64,
    /// Counts since process start.
    pub counters: Counters,
}

/// The allocator's memory now.
pub fn stats() -> MemStats {
    let device_allocated = device().map_or(0, |d| d.current_allocated_size());
    let s = state();
    MemStats {
        live_device_bytes: s.live_device_bytes,
        live_device_blocks: s.live.len(),
        cached_bytes: s.cached_bytes,
        host_bytes: s.host_bytes,
        registered_bytes: s.registered_bytes,
        releasing_bytes: s.releasing_bytes,
        arena_bytes: s.arena_bytes,
        arena_live_bytes: s.arena_live_bytes,
        arena_chunks: s.chunks.len(),
        arena_releasable_bytes: s.arena_releasable(),
        resident_bytes: s.resident(),
        peak_resident_bytes: s.peak_resident_bytes,
        device_allocated_bytes: device_allocated,
        peak_device_allocated_bytes: s.peak_device_allocated_bytes.max(device_allocated),
        counters: s.counters,
    }
}

/// The live device blocks by size class, largest first: `(capacity, count)` (V5, for the G-MEM
/// breakdown of what stays resident before gnark).
pub fn live_block_sizes() -> Vec<(u64, usize)> {
    let s = state();
    let mut by_size: BTreeMap<u64, usize> = BTreeMap::new();
    for live in s.live.values() {
        *by_size.entry(live.region.capacity).or_default() += 1;
    }
    by_size.into_iter().rev().collect()
}

/// Ends the current phase and begins one named `name`, whose peaks start at the memory in use
/// now. The first phase, before any call, is named `start`.
pub fn begin_phase(name: &str) {
    let mut s = state();
    let resident = s.resident();
    let live = s.live_device_bytes;
    let mut ended = std::mem::replace(
        &mut s.phase,
        PhaseStats {
            name: name.to_string(),
            start_resident_bytes: resident,
            peak_resident_bytes: resident,
            peak_live_device_bytes: live,
            ..Default::default()
        },
    );
    if ended.name.is_empty() {
        ended.name = "start".to_string();
    }
    if s.phases.len() == PHASE_HISTORY {
        s.phases.pop_front();
    }
    s.phases.push_back(ended);
}

/// The last [`PHASE_HISTORY`] ended phases, then the current one (peaks so far).
pub fn phase_report() -> Vec<PhaseStats> {
    let s = state();
    let mut report: Vec<PhaseStats> = s.phases.iter().cloned().collect();
    let mut current = s.phase.clone();
    if current.name.is_empty() {
        current.name = "start".to_string();
    }
    report.push(current);
    report
}

// ---------------------------------------------------------------------------------------------
// The C ABI (sys/src/runtime.rs)
// ---------------------------------------------------------------------------------------------

/// Writes a device allocation's pointer, or null for zero bytes.
///
/// # Safety
/// `ptr` must be valid for a write.
unsafe fn write_device_ptr(
    ptr: *mut *mut c_void,
    bytes: usize,
    stream: Option<StreamKey>,
) -> CudaRustError {
    if ptr.is_null() {
        return ffi_result(Err(AllocError::InvalidPointer));
    }
    if bytes == 0 {
        *ptr = std::ptr::null_mut();
        return SUCCESS;
    }
    ffi_result(alloc_device(bytes as u64, stream).map(|r| *ptr = r.gpu as *mut c_void))
}

/// `cudaMalloc`: device memory for any stream.
///
/// # Safety
/// `ptr` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn cuda_malloc(ptr: *mut *mut c_void, count: usize) -> CudaRustError {
    write_device_ptr(ptr, count, None)
}

/// `cudaFree`: waits for every stream, then frees (null is a no-op).
///
/// # Safety
/// `ptr` must be null or a device pointer this allocator handed out.
#[no_mangle]
pub unsafe extern "C" fn cuda_free(ptr: *const c_void) -> CudaRustError {
    if ptr.is_null() {
        return SUCCESS;
    }
    ffi_result(free_device(ptr as u64, None))
}

/// `cudaMallocAsync`: device memory in the order of `stream`.
///
/// # Safety
/// `dev_ptr` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn cuda_malloc_async(
    dev_ptr: *mut *mut c_void,
    size: usize,
    stream: CudaStreamHandle,
) -> CudaRustError {
    write_device_ptr(dev_ptr, size, Some(stream.0 as StreamKey))
}

/// `cudaFreeAsync`: frees in the order of `stream` (null is a no-op).
///
/// # Safety
/// `dev_ptr` must be null or a device pointer this allocator handed out, which no work enqueued
/// on another stream after this call uses.
#[no_mangle]
pub unsafe extern "C" fn cuda_free_async(
    dev_ptr: *mut c_void,
    stream: CudaStreamHandle,
) -> CudaRustError {
    if dev_ptr.is_null() {
        return SUCCESS;
    }
    ffi_result(free_device(dev_ptr as u64, Some(stream.0 as StreamKey)))
}

/// `cudaMemGetInfo` against the working-set budget (see [`mem_info`]).
///
/// # Safety
/// `free` and `total` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn cuda_mem_get_info(free: *mut usize, total: *mut usize) -> CudaRustError {
    if free.is_null() || total.is_null() {
        return ffi_result(Err(AllocError::InvalidPointer));
    }
    ffi_result(mem_info().map(|(f, t)| {
        *free = f as usize;
        *total = t as usize;
    }))
}

/// Releases the cached device blocks, after waiting for every stream (as HIP's and SYCL's).
#[no_mangle]
pub extern "C" fn cuda_release_cached_memory() {
    release_cached();
}

/// See [`free_live_blocks`].
#[no_mangle]
pub extern "C" fn cuda_free_live_blocks() -> usize {
    free_live_blocks() as usize
}

/// `cudaMallocHost`: pinned host memory (null for zero bytes).
///
/// # Safety
/// `ptr` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn cuda_malloc_host(ptr: *mut *mut c_void, count: usize) -> CudaRustError {
    if ptr.is_null() {
        return ffi_result(Err(AllocError::InvalidPointer));
    }
    if count == 0 {
        *ptr = std::ptr::null_mut();
        return SUCCESS;
    }
    ffi_result(alloc_host(count as u64).map(|r| *ptr = r.cpu as *mut c_void))
}

/// CUDA's huge-page variant; on Metal the same shared buffer as [`cuda_malloc_host`].
///
/// # Safety
/// `ptr` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn cuda_malloc_host_huge(
    ptr: *mut *mut c_void,
    count: usize,
) -> CudaRustError {
    cuda_malloc_host(ptr, count)
}

/// `cudaFreeHost` (null is a no-op).
///
/// # Safety
/// `ptr` must be null or a pointer from [`cuda_malloc_host`] that nothing uses any more.
#[no_mangle]
pub unsafe extern "C" fn cuda_free_host(ptr: *const c_void) -> CudaRustError {
    if ptr.is_null() {
        return SUCCESS;
    }
    ffi_result(free_host(ptr as usize))
}

/// Frees [`cuda_malloc_host_huge`] memory.
///
/// # Safety
/// As [`cuda_free_host`].
#[no_mangle]
pub unsafe extern "C" fn cuda_free_host_huge(ptr: *const c_void, _count: usize) -> CudaRustError {
    cuda_free_host(ptr)
}

/// `cudaHostRegister` (see [`register_host`]; null or zero bytes is a no-op).
///
/// # Safety
/// The memory must stay allocated until [`cuda_host_unregister`].
#[no_mangle]
pub unsafe extern "C" fn cuda_host_register(ptr: *const c_void, count: usize) -> CudaRustError {
    if ptr.is_null() || count == 0 {
        return SUCCESS;
    }
    ffi_result(register_host(ptr as usize, count as u64).map(|_| ()))
}

/// `cudaHostUnregister`.
///
/// # Safety
/// No work may still use the memory.
#[no_mangle]
pub unsafe extern "C" fn cuda_host_unregister(ptr: *const c_void) -> CudaRustError {
    if ptr.is_null() {
        return SUCCESS;
    }
    ffi_result(unregister_host(ptr as usize))
}

/// Metal has no CUDA memory pools: the allocator above has its own policy (as SYCL's). The pool is
/// a null handle.
///
/// # Safety
/// `mem_pool` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn cuda_device_get_default_mem_pool(
    mem_pool: *mut CudaMemPool,
    _device: CudaDevice,
) -> CudaRustError {
    if !mem_pool.is_null() {
        *mem_pool = CudaMemPool(std::ptr::null_mut());
    }
    SUCCESS
}

/// See [`cuda_device_get_default_mem_pool`].
///
/// # Safety
/// `mem_pool` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn cuda_device_get_mem_pool(
    mem_pool: *mut CudaMemPool,
    device: CudaDevice,
) -> CudaRustError {
    cuda_device_get_default_mem_pool(mem_pool, device)
}

/// A no-op, as on SYCL: the cache's size is [`super::budget::POOL_CAP_ENV`]. Callers that trim
/// the pool on other backends call `cuda_release_cached_memory` (`prover_components` builder).
#[no_mangle]
pub extern "C" fn cuda_mem_pool_set_release_threshold(
    _mem_pool: CudaMemPool,
    _threshold: u64,
) -> CudaRustError {
    SUCCESS
}
