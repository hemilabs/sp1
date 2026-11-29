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
    sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock},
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
    phase: PhaseStats,
    /// The last [`PHASE_HISTORY`] ended phases.
    phases: VecDeque<PhaseStats>,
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

    /// Every cached block, moved to `releasing`.
    fn drain(&mut self) -> Vec<Buffer> {
        let cache = std::mem::take(&mut self.cache);
        self.releasing_bytes += self.cached_bytes;
        self.cached_bytes = 0;
        cache.into_values().flatten().map(|c| c.buffer).collect()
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
    loop {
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
            s.live.insert(region.gpu, Live { region: region.clone(), is_async: stream.is_some() });
            s.live_device_bytes += size;
            s.counters.reused_allocs += 1;
            s.counters.reused_bytes += size;
            s.counters.pressure_reuses += pressure as u64;
            s.phase.reused_bytes += size;
            s.note_peaks(device);
            drop(s);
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
            let victims = s.evict_for(charge, &budget, device);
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
        s.live.insert(region.gpu, Live { region: region.clone(), is_async: stream.is_some() });
        s.live_device_bytes += class;
        s.counters.fresh_allocs += 1;
        s.counters.fresh_bytes += class;
        s.phase.fresh_bytes += class;
        s.note_peaks(device);
        return Ok(region);
    }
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
    let cap = budget::budget().map_or(0, |b| b.pool_cap);
    let buffer = live.region.buffer.clone();
    drop(live);
    if s.cached_bytes + size <= cap {
        s.cache.entry(size).or_default().push(Cached { buffer, freed_on: stream });
        s.cached_bytes += size;
        return Ok(());
    }
    s.releasing_bytes += size;
    drop(s);
    let t = Instant::now();
    release_moved(vec![buffer]);
    let waited = t.elapsed().as_nanos() as u64;
    let mut s = state();
    s.counters.over_cap_releases += 1;
    s.counters.over_cap_bytes += size;
    s.counters.over_cap_wait_ns += waited;
    Ok(())
}

/// Releases every cached block (once every stream is idle); returns the bytes released.
pub fn release_cached() -> u64 {
    let all = state().drain();
    release_moved(all)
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
            s.releasing_bytes += live.region.capacity;
            freed += live.region.len;
            buffers.push(live.region.buffer.clone());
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
            let victims = s.evict_for(charge, &budget, device);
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
    let own = s.resident() + s.pending_bytes - s.cached_bytes;
    let used = match budget.scope {
        BudgetScope::Allocator => own,
        BudgetScope::Device => {
            own.max(device.current_allocated_size().saturating_sub(s.cached_bytes))
        }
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
    /// The sum of the above: this allocator's GPU-resident bytes.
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
