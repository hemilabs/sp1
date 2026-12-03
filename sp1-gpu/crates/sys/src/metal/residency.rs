//! The residency layer (`docs/metal-port/PLAN.md` sections 3.0 and 3.3; item H1e).
//!
//! SP1 keeps device pointers inside structs: in each kernel's `Params` (bound with `setBytes`)
//! and in pointer tables in device memory (`JaggedMle`, `ChunkStatic`, `ChipLayout`). A buffer
//! reached only through such a pointer is not bound to the encoder, and when it is not resident
//! the kernel reads zeros and its writes are lost, while the command buffer still completes
//! without an error (E2: 1,048,575 of 1,048,576 results wrong). Explicit binds cannot cover
//! pointers that live in device memory, so every buffer the allocator hands out is made
//! resident here, in one of two modes ([`Mode`], `SP1_METAL_RESIDENCY`):
//!
//! - **Residency set** (the default on verified chips). One `MTLResidencySet` for the process,
//!   attached to every command queue ([`attach_queue`]). The allocator's [`BufferObserver`] adds
//!   each buffer when it is created and removes it when it is really released; blocks in the
//!   allocator's cache stay members, so membership changes only on fresh allocations and real
//!   releases. The set is committed only when its membership changed: before a command buffer is
//!   committed ([`before_commit`], the stream layer's commit hook), and once after a batch of
//!   real releases so that their memory is returned at once (before the released buffers are
//!   dropped). Adding costs about 0.1 µs per buffer. A commit of 2,000 adds costs about
//!   0.1 ms when no queue that has run work carries the set, but 3.5–5.8 ms when one does, as in
//!   production (H1e note, M5 Max); flush and batching design must use the second figure. The
//!   bindings are hand-written `objc` messages (X3): metal-rs 0.29 has none for residency sets.
//! - **Heap** (the fallback). The allocator's shared buffers come from a few large untracked
//!   `MTLHeap`s, and each compute encoder declares them with `useHeap` before it dispatches
//!   ([`use_resident`], once per encoder and again only when [`Declared::is_current`] is false).
//!   Memory that cannot come from a heap (the caller's pages wrapped by `cuda_host_register`) is
//!   declared with `useResource`. This is what PLAN 3.3 keeps in case residency sets misbehave on
//!   M1–M4 or macOS 26 (P1-M14, still open). Heap buffers are hazard-untracked, so in this mode
//!   Metal does not order a blit encoder's writes before a later compute encoder's reads of the
//!   same buffer: the stream layer must fence between encoders (H1e note, hand-off to H1c). The
//!   device budget scope charges a new shared heap in full when it is created and sizes it to the
//!   remaining budget (`heap_growth`).
//!
//! `auto` (the default) picks the residency set on chips whose probe results are recorded
//! ([`VERIFIED_CHIPS`]; only the M5 family so far, E-W0-14) and the heap on every other chip.
//!
//! **Debug check.** With `SP1_METAL_DEBUG=1` the launcher (H1c) checks every device pointer it
//! packs into a kernel's parameters, including those inside by-value structs marked as holding
//! pointers, with [`check_pointers`]: a pointer must resolve in the address map, its range must
//! fit its region, and the region's buffer must be resident ([`is_resident`]); in heap mode it
//! must also be covered by the encoder's declaration (the [`Declared`] that [`use_resident`]
//! returned), so a missing or stale `use_resident` is reported. A null pointer is allowed (CUDA
//! kernels take optional pointers).

use std::{
    collections::BTreeMap,
    ffi::c_void,
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Mutex, MutexGuard, OnceLock,
    },
    time::Instant,
};

use metal::{
    foreign_types::{ForeignType, ForeignTypeRef},
    objc::{
        runtime::{Class, Object, Sel, BOOL, NO},
        Message,
    },
    Buffer, BufferRef, CommandBufferRef, CommandQueueRef, ComputeCommandEncoderRef, Device, Heap,
    HeapDescriptor, MTLHazardTrackingMode, MTLHeap, MTLHeapType, MTLResourceOptions,
    MTLResourceUsage, MTLStorageMode,
};

use super::{addr, alloc::BufferObserver};

/// Chooses the residency mode: `auto` (the default), `set` or `heap`.
pub const MODE_ENV: &str = "SP1_METAL_RESIDENCY";

/// The size of the shared heaps for small blocks in heap mode, in bytes (default
/// [`DEFAULT_HEAP_BYTES`]).
pub const HEAP_BYTES_ENV: &str = "SP1_METAL_HEAP_BYTES";

/// The default size of a shared heap in heap mode: 256 MiB.
pub const DEFAULT_HEAP_BYTES: u64 = 256 << 20;

/// Blocks of at least this size (the allocator's pressure-reuse floor), or of more than half a
/// shared heap, get a heap of their own size in heap mode. When the allocator releases one, its
/// heap is released with it, so `currentAllocatedSize` (the device budget scope) drops as it
/// does in set mode. Only the small blocks share heaps; the device scope charges a shared heap's
/// full size when it is created (`heap_growth`), and evicting cached blocks lowers
/// `currentAllocatedSize` only once their heap holds nothing else (`heap_footprint`).
pub const DEDICATED_HEAP_MIN: u64 = 16 << 20;

/// Device-name prefixes of the chips on which the probe pack (residency set, struct pointers)
/// passed (`BASELINES-SP1.md` section 1). `auto` uses the residency set only on these. P1-M14
/// adds the M1–M4 rows when the owner has run the pack there.
pub const VERIFIED_CHIPS: &[&str] = &["Apple M5"];

/// How buffers are made resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// A queue-level `MTLResidencySet` that holds every allocator buffer.
    Set,
    /// Allocator buffers come from untracked heaps that every compute encoder uses.
    Heap,
}

impl Mode {
    /// The mode for a `SP1_METAL_RESIDENCY` value (`None`: unset) on a device called
    /// `device_name` that does (`has_sets`) or does not support residency sets. An unknown value
    /// is an error naming the accepted ones.
    pub fn select(value: Option<&str>, device_name: &str, has_sets: bool) -> Result<Mode, String> {
        let auto = || {
            if has_sets && VERIFIED_CHIPS.iter().any(|chip| device_name.starts_with(chip)) {
                Mode::Set
            } else {
                Mode::Heap
            }
        };
        match value.map(str::trim) {
            None | Some("") | Some("auto") => Ok(auto()),
            Some("set") if has_sets => Ok(Mode::Set),
            Some("set") => Err(format!(
                "{MODE_ENV}=set: {device_name} has no MTLResidencySet (macOS 15 or later)"
            )),
            Some("heap") => Ok(Mode::Heap),
            Some(other) => Err(format!("{MODE_ENV}={other:?}: expected `auto`, `set` or `heap`")),
        }
    }
}

/// The process's residency mode, chosen once from `SP1_METAL_RESIDENCY` and the device. It is
/// [`Mode::Heap`] without a device (nothing is ever made resident then). An invalid value
/// panics with the accepted ones rather than being ignored.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let Some(device) = super::alloc::device() else { return Mode::Heap };
        let value = std::env::var(MODE_ENV).ok();
        let mode = Mode::select(value.as_deref(), device.name(), supports_sets(device))
            .unwrap_or_else(|e| panic!("sp1-gpu (Metal): {e}"));
        if debug_enabled() {
            eprintln!("sp1-gpu (Metal): residency mode {mode:?} on {}", device.name());
        }
        mode
    })
}

/// True when `SP1_METAL_DEBUG=1` (PLAN 3.7): the launcher then checks every packed pointer
/// with [`check_pointers`].
pub fn debug_enabled() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var("SP1_METAL_DEBUG").is_ok_and(|v| v == "1"))
}

/// Whether `device` can create residency sets (`newResidencySetWithDescriptor:error:`).
pub fn supports_sets(device: &Device) -> bool {
    let obj = device.as_ptr() as *mut Object;
    let sel = Sel::register("newResidencySetWithDescriptor:error:");
    // SAFETY: `respondsToSelector:` takes a selector and returns a BOOL.
    let yes: Result<BOOL, _> =
        unsafe { (*obj).send_message(Sel::register("respondsToSelector:"), (sel,)) };
    yes.is_ok_and(|b| b != NO)
}

// ---------------------------------------------------------------------------------------------
// Residency-set bindings (X3: hand-written objc messages)
// ---------------------------------------------------------------------------------------------

/// An owned `id<MTLResidencySet>`.
struct ResidencySet(*mut Object);

// SAFETY: Metal objects may be used from any thread; every message to the set is sent with the
// state lock held.
unsafe impl Send for ResidencySet {}

impl ResidencySet {
    /// A new residency set on `device` with room for `capacity` allocations, or the error text.
    fn new(device: &Device, capacity: u64) -> Result<Self, String> {
        let class = Class::get("MTLResidencySetDescriptor")
            .ok_or_else(|| "no MTLResidencySetDescriptor class".to_string())?;
        // SAFETY: `new` returns an owned descriptor; `setInitialCapacity:` takes an NSUInteger.
        // `newResidencySetWithDescriptor:error:` returns an owned set or nil with an autoreleased
        // error. The descriptor is released after use.
        unsafe {
            let desc: *mut Object = class
                .send_message(Sel::register("new"), ())
                .map_err(|e| format!("MTLResidencySetDescriptor new: {e:?}"))?;
            if desc.is_null() {
                return Err("MTLResidencySetDescriptor new returned nil".into());
            }
            let _: Result<(), _> =
                (*desc).send_message(Sel::register("setInitialCapacity:"), (capacity,));
            let mut error: *mut Object = std::ptr::null_mut();
            let obj = device.as_ptr() as *mut Object;
            let set: Result<*mut Object, _> = (*obj).send_message(
                Sel::register("newResidencySetWithDescriptor:error:"),
                (desc, &mut error as *mut *mut Object),
            );
            let _: Result<(), _> = (*desc).send_message(Sel::register("release"), ());
            match set {
                Ok(set) if !set.is_null() => Ok(ResidencySet(set)),
                Ok(_) => Err(format!("newResidencySetWithDescriptor failed: {}", describe(error))),
                Err(e) => Err(format!("newResidencySetWithDescriptor: {e:?}")),
            }
        }
    }

    fn send(&self, selector: &str, buffer: &BufferRef) {
        // SAFETY: `addAllocation:`/`removeAllocation:` take one `id<MTLAllocation>` (a buffer
        // is one) and return nothing.
        let _: Result<(), _> = unsafe {
            (*self.0).send_message(Sel::register(selector), (buffer.as_ptr() as *mut Object,))
        };
    }

    fn add(&self, buffer: &BufferRef) {
        self.send("addAllocation:", buffer);
    }

    fn remove(&self, buffer: &BufferRef) {
        self.send("removeAllocation:", buffer);
    }

    fn commit(&self) {
        // SAFETY: `commit` takes nothing and returns nothing.
        let _: Result<(), _> = unsafe { (*self.0).send_message(Sel::register("commit"), ()) };
    }

    fn contains(&self, buffer: &BufferRef) -> bool {
        // SAFETY: `containsAllocation:` takes an `id<MTLAllocation>` and returns a BOOL.
        let yes: Result<BOOL, _> = unsafe {
            (*self.0).send_message(
                Sel::register("containsAllocation:"),
                (buffer.as_ptr() as *mut Object,),
            )
        };
        yes.is_ok_and(|b| b != NO)
    }

    fn allocation_count(&self) -> u64 {
        // SAFETY: `allocationCount` returns an NSUInteger.
        unsafe { (*self.0).send_message(Sel::register("allocationCount"), ()) }.unwrap_or(0)
    }

    fn attach(&self, queue: &CommandQueueRef) {
        let q = queue.as_ptr() as *mut Object;
        // SAFETY: `addResidencySet:` takes an `id<MTLResidencySet>` and returns nothing.
        let _: Result<(), _> =
            unsafe { (*q).send_message(Sel::register("addResidencySet:"), (self.0,)) };
    }

    fn detach(&self, queue: &CommandQueueRef) {
        let q = queue.as_ptr() as *mut Object;
        // SAFETY: `removeResidencySet:` takes an `id<MTLResidencySet>` and returns nothing.
        let _: Result<(), _> =
            unsafe { (*q).send_message(Sel::register("removeResidencySet:"), (self.0,)) };
    }
}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        // SAFETY: the set is owned (+1).
        let _: Result<(), _> = unsafe { (*self.0).send_message(Sel::register("release"), ()) };
    }
}

/// The `localizedDescription` of an `NSError`, or `"no error"`.
fn describe(error: *mut Object) -> String {
    if error.is_null() {
        return "no error".into();
    }
    // SAFETY: `error` is an NSError; `localizedDescription` returns an NSString whose
    // `UTF8String` is valid while the string lives (autoreleased, so for this call).
    unsafe {
        let text: Result<*mut Object, _> =
            (*error).send_message(Sel::register("localizedDescription"), ());
        let Ok(text) = text.map_err(|_| ()).and_then(|t| (!t.is_null()).then_some(t).ok_or(()))
        else {
            return "unknown error".into();
        };
        let utf8: Result<*const std::ffi::c_char, _> =
            (*text).send_message(Sel::register("UTF8String"), ());
        match utf8 {
            Ok(p) if !p.is_null() => std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned(),
            _ => "unknown error".into(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

/// Counters of the residency layer (for tests, the item note and `SP1_METAL_PROFILE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    /// Buffers currently members (set mode) or tracked (heap mode).
    pub members: u64,
    /// Their bytes (buffer lengths).
    pub member_bytes: u64,
    /// Buffers added and removed since the start of the process.
    pub added: u64,
    pub removed: u64,
    /// Set commits, and how many commit requests found nothing changed (counted without the
    /// lock).
    pub commits: u64,
    pub skipped_commits: u64,
    /// Total time spent in `addAllocation:` and in `commit`, in nanoseconds.
    pub add_ns: u64,
    pub commit_ns: u64,
    /// Queues the set was attached to.
    pub queues: u64,
    /// Heap mode: live heaps, their total size, heaps created and released.
    pub heaps: u64,
    pub heap_bytes: u64,
    pub heaps_created: u64,
    pub heaps_released: u64,
    /// Heap mode: buffers that are not in a heap (registered host memory) and need
    /// `useResource`.
    pub loose: u64,
    /// Pointer checks run, and how many failed.
    pub pointer_checks: u64,
    pub pointer_failures: u64,
}

struct State {
    /// Set mode: the process's set (created with the first buffer or queue).
    set: Option<ResidencySet>,
    /// Buffers by object pointer: members of the set (set mode), or every allocator buffer
    /// (heap mode).
    members: BTreeMap<usize, Member>,
    /// Heap mode: the heaps, and the buffers not in a heap.
    heaps: Vec<HeapEntry>,
    loose: BTreeMap<usize, Buffer>,
    /// Heap mode under `MTL_SHADER_VALIDATION=1`: the heap buffers, declared one by one as well
    /// (see [`shader_validation`]).
    validated: BTreeMap<usize, Buffer>,
    stats: ResidencyStats,
}

// SAFETY: the Metal objects in the state are used only with its lock held.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State {
    set: None,
    members: BTreeMap::new(),
    heaps: Vec::new(),
    loose: BTreeMap::new(),
    validated: BTreeMap::new(),
    stats: ResidencyStats {
        members: 0,
        member_bytes: 0,
        added: 0,
        removed: 0,
        commits: 0,
        skipped_commits: 0,
        add_ns: 0,
        commit_ns: 0,
        queues: 0,
        heaps: 0,
        heap_bytes: 0,
        heaps_created: 0,
        heaps_released: 0,
        loose: 0,
        pointer_checks: 0,
        pointer_failures: 0,
    },
});

/// Set when the set's membership changed since its last commit. Read without the lock on every
/// command-buffer commit; written with the lock held.
static CHANGED: AtomicBool = AtomicBool::new(false);

/// Heap mode: bumped whenever a buffer joins or leaves or a heap is created or dropped (see
/// [`Declared`]).
static HEAP_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Commit requests that found nothing changed: an atomic, so the unchanged path of
/// [`commit_if_changed`] (every command-buffer commit) never takes the lock.
static SKIPPED_COMMITS: AtomicU64 = AtomicU64::new(0);

/// A member buffer: its length, and (heap mode) the generation at which it joined.
#[derive(Clone, Copy)]
struct Member {
    len: u64,
    generation: u64,
}

/// A heap of heap mode.
struct HeapEntry {
    heap: Heap,
    /// A shared heap for small blocks (else dedicated to one block).
    shared: bool,
    /// The generation at which it was created.
    generation: u64,
}

/// Bumps the heap generation (with the state lock held) and returns the new value.
fn bump_generation() -> u64 {
    HEAP_GENERATION.fetch_add(1, Ordering::AcqRel) + 1
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The initial capacity of the residency set: the allocator's blocks, about a few thousand in a
/// shard (the probe used 4,096).
const SET_CAPACITY: u64 = 4096;

impl State {
    /// The set, created on first use. `None` without a device or when Metal refuses one (then
    /// nothing is resident and the debug check reports every pointer).
    fn set(&mut self) -> Option<&ResidencySet> {
        if self.set.is_none() {
            let device = super::alloc::device()?;
            match ResidencySet::new(device, SET_CAPACITY) {
                Ok(set) => self.set = Some(set),
                Err(e) => {
                    eprintln!(
                        "sp1-gpu (Metal): no residency set ({e}); set SP1_METAL_RESIDENCY=heap"
                    );
                    return None;
                }
            }
        }
        self.set.as_ref()
    }

    fn commit_locked(&mut self) {
        if let Some(set) = &self.set {
            let t = Instant::now();
            // O1: residency set commits are on the SP1_METAL_TIMELINE timeline.
            let t0 =
                if super::timeline::timeline_enabled() { super::timeline::now_ns() } else { 0 };
            set.commit();
            if t0 != 0 {
                super::timeline::buffer_event("Z", 0, 1, t0);
            }
            self.stats.commit_ns += t.elapsed().as_nanos() as u64;
            self.stats.commits += 1;
        }
        CHANGED.store(false, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------------------------
// Membership (the allocator's observer)
// ---------------------------------------------------------------------------------------------

/// The allocator's buffer observer: the residency layer. `alloc` installs it by default.
pub struct Residency;

/// The observer instance `alloc` installs.
pub static RESIDENCY: Residency = Residency;

impl BufferObserver for Residency {
    fn created(&self, buffer: &Buffer) {
        join(buffer);
    }

    fn released(&self, buffer: &Buffer) {
        leave(buffer);
    }

    fn release_done(&self) {
        // Real releases are rare (eviction, drain, release_cached): commit their removal now,
        // while the allocator still holds the buffers, so the committed set never lists an
        // allocation whose last reference is gone, and their memory is returned at once instead
        // of at the next command-buffer commit.
        commit_if_changed();
    }

    fn release_dropped(&self) {
        if mode() == Mode::Heap {
            release_empty_heaps();
        }
    }
}

/// Makes `buffer` resident: adds it to the set (set mode; committed at the next flush), or
/// tracks it, as a loose buffer if it is not from one of the heaps (heap mode).
pub fn join(buffer: &BufferRef) {
    let key = buffer.as_ptr() as usize;
    let mode = mode();
    let mut s = state();
    if s.members.contains_key(&key) {
        return;
    }
    let mut generation = 0;
    match mode {
        Mode::Set => {
            let t = Instant::now();
            let Some(set) = s.set() else { return };
            set.add(buffer);
            s.stats.add_ns += t.elapsed().as_nanos() as u64;
            CHANGED.store(true, Ordering::Release);
        }
        Mode::Heap => {
            // Every join bumps the generation, sub-allocations in an already declared shared
            // heap included: whether `useHeap` covers a buffer created in the heap after the call
            // is not documented, so an encoder re-declares after any new buffer.
            generation = bump_generation();
            let heap = heap_of(buffer);
            if heap.is_null() || !s.heaps.iter().any(|h| h.heap.as_ptr() == heap) {
                s.loose.insert(key, buffer.to_owned());
                s.stats.loose = s.loose.len() as u64;
            } else if shader_validation() {
                s.validated.insert(key, buffer.to_owned());
            }
        }
    }
    s.members.insert(key, Member { len: buffer.length(), generation });
    s.stats.members += 1;
    s.stats.member_bytes += buffer.length();
    s.stats.added += 1;
}

/// Ends `buffer`'s residency (before the allocator really releases it, with every stream idle).
/// In set mode the removal takes effect at the next commit ([`commit_if_changed`]).
pub fn leave(buffer: &BufferRef) {
    let key = buffer.as_ptr() as usize;
    let mut s = state();
    let Some(Member { len, .. }) = s.members.remove(&key) else { return };
    s.stats.members -= 1;
    s.stats.member_bytes -= len;
    s.stats.removed += 1;
    if let Some(set) = &s.set {
        set.remove(buffer);
        CHANGED.store(true, Ordering::Release);
    }
    if s.loose.remove(&key).is_some() {
        s.stats.loose = s.loose.len() as u64;
        bump_generation();
    }
    if s.validated.remove(&key).is_some() {
        bump_generation();
    }
}

/// Commits the set if its membership changed since the last commit; returns whether it did.
/// When nothing changed it takes no lock: one atomic load and one relaxed atomic increment.
pub fn commit_if_changed() -> bool {
    if !CHANGED.load(Ordering::Acquire) {
        SKIPPED_COMMITS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let mut s = state();
    if !CHANGED.load(Ordering::Acquire) {
        SKIPPED_COMMITS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    s.commit_locked();
    true
}

/// Whether the set has uncommitted changes.
pub fn has_uncommitted_changes() -> bool {
    CHANGED.load(Ordering::Acquire)
}

/// The stream layer's commit hook (`stream::add_commit_hook`, H1b): commits the set if it
/// changed, before `cb` is committed.
pub fn before_commit(_cb: &CommandBufferRef) {
    commit_if_changed();
}

/// The stream layer's queue hook (`stream::add_queue_hook`, H1b): attaches the set to `queue`
/// (set mode). Every queue that runs kernels must be attached.
pub fn attach_queue(queue: &CommandQueueRef) {
    if mode() != Mode::Set {
        return;
    }
    let mut s = state();
    if let Some(set) = s.set() {
        set.attach(queue);
        s.stats.queues += 1;
    }
}

/// Detaches the set from `queue` (for tests that compare with and without residency).
pub fn detach_queue(queue: &CommandQueueRef) {
    let mut s = state();
    if let Some(set) = &s.set {
        set.detach(queue);
        s.stats.queues = s.stats.queues.saturating_sub(1);
    }
}

/// What one [`use_resident`] call declared on an encoder: the heap generation it saw. A buffer
/// that joined later, or a heap created later, is not covered by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declared(u64);

impl Declared {
    /// Whether nothing joined, left or was created since: the encoder need not call
    /// [`use_resident`] again before its next dispatch. Always true in set mode.
    pub fn is_current(self) -> bool {
        mode() == Mode::Set || self.0 == heap_generation()
    }

    /// The generation this declaration covers.
    pub fn generation(self) -> u64 {
        self.0
    }
}

/// Heap mode: declares every heap and loose buffer on `encoder` (`useHeap`, `useResource`) and
/// returns what it declared. The launcher calls it once per compute encoder, and again before a
/// dispatch only when the declaration is no longer [`Declared::is_current`] (PLAN 3.3: `useHeap`
/// once per encoder); calling it before every dispatch costs about 0.18 µs each (H1e note). It
/// passes the declaration to [`check_pointers`] under `SP1_METAL_DEBUG`. Does nothing in set
/// mode.
pub fn use_resident(encoder: &ComputeCommandEncoderRef) -> Declared {
    if mode() != Mode::Heap {
        return Declared(u64::MAX);
    }
    let s = state();
    let declared = Declared(HEAP_GENERATION.load(Ordering::Acquire));
    let heaps: Vec<&metal::HeapRef> = s.heaps.iter().map(|h| h.heap.as_ref()).collect();
    if !heaps.is_empty() {
        encoder.use_heaps(&heaps);
    }
    if !s.loose.is_empty() || !s.validated.is_empty() {
        let loose: Vec<&metal::ResourceRef> = s
            .loose
            .values()
            .chain(s.validated.values())
            .map(|b| -> &metal::ResourceRef { b })
            .collect();
        encoder.use_resources(&loose, MTLResourceUsage::Read | MTLResourceUsage::Write);
    }
    declared
}

/// Heap mode: a counter that changes whenever a buffer joins or leaves or a heap is created or
/// dropped, that is whenever [`use_resident`] might declare something new ([`Declared`]).
pub fn heap_generation() -> u64 {
    HEAP_GENERATION.load(Ordering::Acquire)
}

/// Whether `buffer` is resident: a member of the set (checked against the set itself, so a
/// buffer removed behind the layer's back is reported too), or, in heap mode, from one of the
/// heaps or a tracked loose buffer. In heap mode this says only that an encoder *can* make it
/// resident; [`is_declared`] says whether a given encoder did.
pub fn is_resident(buffer: &BufferRef) -> bool {
    resident_since(&state(), buffer).is_some()
}

/// Heap mode: whether the declaration `declared` (`None`: the encoder never called
/// [`use_resident`]) covers `buffer`. In set mode: [`is_resident`].
pub fn is_declared(buffer: &BufferRef, declared: Option<Declared>) -> bool {
    let s = state();
    match (mode(), resident_since(&s, buffer)) {
        (_, None) => false,
        (Mode::Set, Some(_)) => true,
        (Mode::Heap, Some(since)) => declared.is_some_and(|d| d.0 >= since),
    }
}

/// `Some(generation)` from which `buffer` is resident (0 in set mode), or `None` when it is not.
fn resident_since(s: &State, buffer: &BufferRef) -> Option<u64> {
    let key = buffer.as_ptr() as usize;
    let member = s.members.get(&key);
    match mode() {
        Mode::Set => (member.is_some() && s.set.as_ref().is_some_and(|set| set.contains(buffer)))
            .then_some(0),
        Mode::Heap => {
            if s.loose.contains_key(&key) {
                return member.map(|m| m.generation);
            }
            let heap = heap_of(buffer);
            let entry = s.heaps.iter().find(|h| !heap.is_null() && h.heap.as_ptr() == heap)?;
            // A heap buffer the observer never saw is covered from its heap's creation; under
            // shader validation it must also be a member (it is declared one by one).
            match member {
                Some(m) => Some(m.generation),
                None if shader_validation() => None,
                None => Some(entry.generation),
            }
        }
    }
}

/// The counters.
pub fn stats() -> ResidencyStats {
    let mut s = state();
    s.stats.heaps = s.heaps.len() as u64;
    s.stats.heap_bytes = s.heaps.iter().map(|h| h.heap.size()).sum();
    s.stats.skipped_commits = SKIPPED_COMMITS.load(Ordering::Relaxed);
    s.stats
}

/// The number of allocations in the set itself (`allocationCount`, including uncommitted
/// changes), or 0 without a set.
pub fn set_allocation_count() -> u64 {
    state().set.as_ref().map_or(0, ResidencySet::allocation_count)
}

/// Test hook: removes `buffer` from the residency set (and commits) without telling the layer,
/// as if the allocator had never added it. Only for tests of the debug check and of what a
/// missing member does.
#[doc(hidden)]
pub fn remove_behind_the_layers_back(buffer: &BufferRef) {
    let mut s = state();
    if let Some(set) = &s.set {
        set.remove(buffer);
        s.commit_locked();
    }
}

/// Test hook: adds `buffer` back after [`remove_behind_the_layers_back`].
#[doc(hidden)]
pub fn restore_behind_the_layers_back(buffer: &BufferRef) {
    let mut s = state();
    if let Some(set) = &s.set {
        set.add(buffer);
        s.commit_locked();
    }
}

// ---------------------------------------------------------------------------------------------
// Heap mode
// ---------------------------------------------------------------------------------------------

const HEAP_BUFFER: MTLResourceOptions =
    MTLResourceOptions::StorageModeShared.union(MTLResourceOptions::HazardTrackingModeUntracked);

/// True when Metal's shader validation is on (`MTL_SHADER_VALIDATION=1`). Under it, a kernel
/// that reaches a heap buffer only through a `gpuAddress` reads zeros although the encoder used
/// the heap: the critic's own probe (`h ptr`) gives 1,048,575/1,048,576 wrong for
/// "heap(untracked)+useHeap" with validation and 0 without (M5 Max, macOS 27.2; H1e note). So
/// heap mode then also declares every heap buffer with `useResource`, which validation honours.
/// Validation runs only for G-VAL; the cost does not matter there.
pub fn shader_validation() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MTL_SHADER_VALIDATION").is_ok_and(|v| v == "1"))
}

/// The heap of `buffer`, or null.
fn heap_of(buffer: &BufferRef) -> *mut MTLHeap {
    let obj = buffer.as_ptr() as *mut Object;
    // SAFETY: `heap` returns the buffer's heap (not retained) or nil.
    let heap: Result<*mut Object, _> = unsafe { (*obj).send_message(Sel::register("heap"), ()) };
    heap.map_or(std::ptr::null_mut(), |h| h as *mut MTLHeap)
}

/// The heap size of heap mode (`SP1_METAL_HEAP_BYTES`, at least 1 MiB).
pub fn heap_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var(HEAP_BYTES_ENV)
            .ok()
            .and_then(|v| super::budget::parse_bytes(&v))
            .unwrap_or(DEFAULT_HEAP_BYTES)
            .max(1 << 20)
    })
}

/// A new untracked shared heap of `size` bytes, or `None`.
fn new_heap(device: &Device, size: u64) -> Option<Heap> {
    let desc = HeapDescriptor::new();
    desc.set_size(size);
    desc.set_storage_mode(MTLStorageMode::Shared);
    desc.set_hazard_tracking_mode(MTLHazardTrackingMode::Untracked);
    desc.set_heap_type(MTLHeapType::Automatic);
    let obj = device.as_ptr() as *mut Object;
    // SAFETY: `newHeapWithDescriptor:` returns an owned heap or nil (metal-rs's `new_heap` wraps
    // nil in a non-null type, so the pointer is checked here).
    let heap: *mut Object = unsafe {
        (*obj)
            .send_message(Sel::register("newHeapWithDescriptor:"), (desc.as_ptr() as *mut c_void,))
    }
    .ok()?;
    // SAFETY: an owned (+1) heap.
    (!heap.is_null()).then(|| unsafe { Heap::from_ptr(heap as *mut MTLHeap) })
}

/// The size of a heap that would be created for a `len`-byte block, or `None` when a shared
/// heap has room for it. A dedicated heap has the block's size; a new shared heap has
/// [`heap_bytes`], cut to `max_new_heap` (but never below the block itself).
fn growth_locked(s: &State, device: &Device, len: u64, max_new_heap: u64) -> Option<u64> {
    let sa = device.heap_buffer_size_and_align(len, HEAP_BUFFER);
    let align = sa.align.max(1);
    let chunk = heap_bytes();
    let dedicated = sa.size >= DEDICATED_HEAP_MIN || sa.size > chunk / 2;
    if !dedicated
        && s.heaps
            .iter()
            .any(|h| h.shared && h.heap.max_available_size_with_alignment(sa.align) >= sa.size)
    {
        return None;
    }
    let size = if dedicated { sa.size } else { chunk.min(max_new_heap).max(sa.size) };
    Some(size.div_ceil(align) * align)
}

/// Heap mode: the bytes of new heap memory (`currentAllocatedSize` growth) that allocating a
/// `len`-byte block would cause, when new heaps may be at most `max_new_heap` bytes: 0 when a
/// shared heap has room, else the size of the heap [`new_heap_buffer`] would create. The device
/// budget scope charges this instead of the block's size class, so a small block that needs a
/// new shared heap is counted with the whole heap (H1e review: 168 MiB overshoot otherwise).
pub(crate) fn heap_growth(device: &Device, len: u64, max_new_heap: u64) -> u64 {
    growth_locked(&state(), device, len, max_new_heap).unwrap_or(0)
}

/// Heap mode: a shared buffer of `len` bytes from a heap, creating a heap of at most
/// `max_new_heap` bytes (but at least the block) when none has room. `None` when Metal refuses
/// (the allocator then drains its cache and retries).
pub(crate) fn new_heap_buffer(device: &Device, len: u64, max_new_heap: u64) -> Option<Buffer> {
    let mut s = state();
    let sa = device.heap_buffer_size_and_align(len, HEAP_BUFFER);
    let align = sa.align.max(1);
    let shared = !(sa.size >= DEDICATED_HEAP_MIN || sa.size > heap_bytes() / 2);
    let size = match growth_locked(&s, device, len, max_new_heap) {
        Some(size) => size,
        None => {
            for entry in s.heaps.iter().filter(|h| h.shared) {
                if entry.heap.max_available_size_with_alignment(sa.align) >= sa.size {
                    if let Some(buffer) = entry.heap.new_buffer(len, HEAP_BUFFER) {
                        return Some(buffer);
                    }
                }
            }
            // A heap claimed room but refused the buffer: a new shared heap after all.
            heap_bytes().min(max_new_heap).max(sa.size).div_ceil(align) * align
        }
    };
    let heap = match new_heap(device, size) {
        Some(h) => h,
        None => {
            drop_empty_heaps(&mut s);
            new_heap(device, size)?
        }
    };
    let buffer = heap.new_buffer(len, HEAP_BUFFER);
    let generation = bump_generation();
    s.heaps.push(HeapEntry { heap, shared, generation });
    s.stats.heaps_created += 1;
    if buffer.is_none() {
        drop_empty_heaps(&mut s);
    }
    buffer
}

/// Heap mode: what releasing the cached blocks `cached` would return to the device. For each
/// heap they come from: its key, its size, and whether they are all it holds (`usedSize` is no
/// more than their allocated sizes), in which case releasing them releases the heap and lowers
/// `currentAllocatedSize` by its size; otherwise it lowers it by nothing. Buffers that are not
/// in a heap are left out. Takes no lock.
pub(crate) fn heap_footprint<'a>(
    cached: impl IntoIterator<Item = &'a BufferRef>,
) -> BTreeMap<usize, (u64, bool)> {
    let mut held: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    for buffer in cached {
        let heap = heap_of(buffer);
        if heap.is_null() {
            continue;
        }
        // SAFETY: `heap` is the heap of a live buffer; the layer holds that heap until it is empty
        // (`drop_empty_heaps`), so it is live too.
        let heap_ref = unsafe { metal::HeapRef::from_ptr(heap) };
        let e = held.entry(heap as usize).or_insert((heap_ref.size(), 0));
        e.1 += buffer.allocated_size();
    }
    held.into_iter()
        .map(|(key, (size, cached_bytes))| {
            // SAFETY: as above: the heap of a live buffer of `cached`.
            let used = unsafe { metal::HeapRef::from_ptr(key as *mut MTLHeap) }.used_size();
            (key, (size, used <= cached_bytes))
        })
        .collect()
}

/// The key `heap_footprint` uses for `buffer`'s heap, or `None`.
pub(crate) fn heap_key(buffer: &BufferRef) -> Option<usize> {
    let heap = heap_of(buffer);
    (!heap.is_null()).then_some(heap as usize)
}

fn drop_empty_heaps(s: &mut State) {
    let before = s.heaps.len();
    s.heaps.retain(|h| h.heap.used_size() > 0);
    let dropped = (before - s.heaps.len()) as u64;
    if dropped > 0 {
        s.stats.heaps_released += dropped;
        bump_generation();
    }
}

/// Heap mode: releases the heaps that hold no buffer any more.
pub fn release_empty_heaps() {
    drop_empty_heaps(&mut state());
}

// ---------------------------------------------------------------------------------------------
// The debug pointer check
// ---------------------------------------------------------------------------------------------

/// Why a device pointer failed the residency check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointerFault {
    /// No allocator region holds the address (freed memory, a host pointer, or garbage).
    Unresolved,
    /// The region holds the address but not `len` bytes from it.
    OutOfRange { len: u64, remaining: u64 },
    /// The region's buffer is not resident: a kernel would read zeros and lose its writes with
    /// no error (E2).
    NotResident { region_gpu: u64 },
    /// Heap mode: the region's buffer is in the layer's heaps, but the encoder's declaration
    /// does not cover it (no [`use_resident`] on this encoder, or one from before the buffer or
    /// its heap was created): the same silent zeros.
    Undeclared { region_gpu: u64 },
}

/// A failed pointer check: which kernel, which argument, which pointer, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerError {
    pub kernel: String,
    /// The argument index, or the index of the pointer in the list the caller passed.
    pub arg: usize,
    pub addr: u64,
    pub fault: PointerFault,
}

impl fmt::Display for PointerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { kernel, arg, addr, fault } = self;
        write!(
            f,
            "sp1-gpu (Metal, SP1_METAL_DEBUG): kernel {kernel} argument {arg}: pointer {addr:#x} "
        )?;
        match fault {
            PointerFault::Unresolved => write!(f, "is not in any allocated region"),
            PointerFault::OutOfRange { len, remaining } => {
                write!(f, "needs {len} bytes but its region has {remaining} from it")
            }
            PointerFault::NotResident { region_gpu } => write!(
                f,
                "is in the region at {region_gpu:#x}, whose buffer is not resident \
                 (a kernel would silently read zeros)"
            ),
            PointerFault::Undeclared { region_gpu } => write!(
                f,
                "is in the region at {region_gpu:#x}, whose heap the encoder did not declare \
                 (use_resident missing or stale; a kernel would silently read zeros)"
            ),
        }
    }
}

impl std::error::Error for PointerError {}

/// Checks one device pointer: null passes; otherwise `[addr, addr + len)` must lie in an
/// allocator region (`len` 0: just the address) whose buffer is resident and, in heap mode,
/// covered by `declared`: what [`use_resident`] returned for the encoder the kernel runs on
/// (`None`: it was never called on it). `declared` is ignored in set mode.
pub fn check_pointer(addr: u64, len: u64, declared: Option<Declared>) -> Result<(), PointerFault> {
    if addr == 0 {
        return Ok(());
    }
    let resolved = addr::resolve_device(addr).ok_or(PointerFault::Unresolved)?;
    if len > resolved.remaining_capacity() {
        return Err(PointerFault::OutOfRange { len, remaining: resolved.remaining_capacity() });
    }
    let region_gpu = resolved.region.gpu;
    let s = state();
    match (mode(), resident_since(&s, resolved.buffer())) {
        (_, None) => Err(PointerFault::NotResident { region_gpu }),
        (Mode::Heap, Some(since)) if !declared.is_some_and(|d| d.0 >= since) => {
            Err(PointerFault::Undeclared { region_gpu })
        }
        _ => Ok(()),
    }
}

/// Checks the device pointers `(arg, addr)` packed for `kernel` (the `Ptr` arguments and the
/// pointer words of `Bytes { ptrs: true }` arguments) against the encoder's declaration (see
/// [`check_pointer`]); the first failure is returned. The launcher (H1c) calls it for every
/// launch when [`debug_enabled`].
pub fn check_pointers(
    kernel: &str,
    declared: Option<Declared>,
    ptrs: impl IntoIterator<Item = (usize, u64)>,
) -> Result<(), PointerError> {
    let mut checks = 0;
    let mut result = Ok(());
    for (arg, addr) in ptrs {
        checks += 1;
        if let Err(fault) = check_pointer(addr, 0, declared) {
            result = Err(PointerError { kernel: kernel.to_string(), arg, addr, fault });
            break;
        }
    }
    let mut s = state();
    s.stats.pointer_checks += checks;
    s.stats.pointer_failures += result.is_err() as u64;
    result
}

/// Checks a host-side table of device pointers (for example the words of a pointer table about
/// to be copied to the device), as [`check_pointers`] with the word index as the argument.
pub fn check_pointer_table(
    kernel: &str,
    declared: Option<Declared>,
    words: &[u64],
) -> Result<(), PointerError> {
    check_pointers(kernel, declared, words.iter().copied().enumerate())
}
