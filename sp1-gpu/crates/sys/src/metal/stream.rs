//! Streams and host callbacks on Metal (H1b; PLAN section 3.1 "Streams" and "Host callbacks",
//! section 3.5).
//!
//! A CUDA stream becomes a [`Stream`]: a command queue, one open command buffer with at most one
//! open encoder, a **timeline** `MTLSharedEvent` and an **order** `MTLEvent`. The k-th command
//! buffer the stream commits signals value k on its timeline and then value k on its order event,
//! as its last two commands. So "all work submitted so far is done" is `timeline >= committed`,
//! which is what `query`, `synchronize`, events and host callbacks test from the CPU, and GPU
//! waits use the order event, which is much cheaper to wait for on the GPU (the H1b note).
//!
//! - **Order inside a stream.** Each new command buffer starts by waiting for the order value of
//!   the one before it (`StreamConfig::order_command_buffers`), and each encoder after the first
//!   in a command buffer waits for a fence the previous one updated
//!   (`StreamConfig::fence_encoders`). Kernels reach memory through `gpuAddress` only, which
//!   Metal's hazard tracking does not see, so this order is stated explicitly instead of being
//!   left to the queue. Because the timeline signal comes before the order signal, the timeline
//!   only grows.
//! - **Cross-stream waits** (`cuda_stream_wait_event`, needed from day one: every task joins a
//!   main and an auxiliary H2D stream with events, `cuda/src/task.rs:544-614`) encode a wait for
//!   the recording stream's order event in the waiter's open command buffer. Recording always
//!   commits, so every value a command buffer waits for belongs to a command buffer that is
//!   already committed: no wait can deadlock, with one queue per stream or one shared queue.
//! - **Host callbacks** (`cuda_launch_host_function`) commit the open work and hand the callback
//!   to the stream's callback thread. The thread waits for the timeline, runs the callback, then
//!   signals the stream's **host gate** event. The next command buffer of the stream waits for
//!   the gate, so later work starts only after the callback has returned, as on CUDA. Callbacks
//!   run in launch order, one at a time per stream. The thread exits after a second without
//!   callbacks and is spawned again by the next one.
//! - **Command buffer limit.** A Metal queue blocks `commandBuffer` while 64 of its command
//!   buffers are created and not yet complete (`probe_command_buffer_limit`). A stream never
//!   calls it while it holds its lock: it keeps at most [`MAX_IN_FLIGHT`] command buffers in
//!   flight and waits for the oldest one without the lock, and it creates the command buffer
//!   with the lock released (a shared queue can still be full because of other streams). So a
//!   thread that enqueues far ahead of a host callback never stops `query`, `poll` or event
//!   queries on the stream, which the callback may depend on (cudart's `StreamCallbackFuture`
//!   calls `query` under the mutex its callback takes).
//! - **Errors** are sticky for the whole process, as a device fault is for a CUDA context. A
//!   command buffer that ends in `MTLCommandBufferStatusError` makes its stream's error sticky
//!   and sets the device error, which every later call on every stream returns
//!   ([`device_error`]). Nothing on the CPU waits forever for a failed command buffer: host waits
//!   look for failures every 20 ms. The timeline is never set from the CPU, so
//!   [`Stream::completed_value`] only ever reports work the GPU finished; command buffers that
//!   wait for a failed one stay blocked on the GPU, and never run on inputs that were not
//!   produced.
//!
//! [`Stream::encode_compute`] and [`Stream::encode_blit`] are the entry points for launches and
//! copies (H1c); [`add_queue_hook`] and [`add_commit_hook`] let the residency layer (H1e) attach
//! its set to every queue and commit it before a command buffer is committed.

use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock, Weak};
use std::time::Duration;

use metal::foreign_types::{ForeignType, ForeignTypeRef};
use metal::objc::rc::autoreleasepool;
use metal::objc::runtime::{Object, Sel};
use metal::objc::Message;
use metal::{
    BlitCommandEncoder, BlitCommandEncoderRef, CommandBuffer, CommandBufferRef, CommandQueue,
    CommandQueueRef, ComputeCommandEncoder, ComputeCommandEncoderRef, Device, Fence,
    MTLCommandBufferStatus, MTLDispatchType, SharedEvent, SharedEventRef,
};

use super::status;
use crate::runtime::{CudaRustError, CudaStreamHandle};

/// The Metal device every stream, buffer and pipeline of this process uses.
pub fn device() -> &'static Device {
    static DEVICE: OnceLock<Device> = OnceLock::new();
    DEVICE.get_or_init(|| Device::system_default().expect("sp1-gpu (Metal): no Metal device"))
}

/// Chooses how streams map to command queues: `per-stream` (the default) or `shared`.
pub const QUEUE_MODE_ENV: &str = "SP1_METAL_STREAM_QUEUES";

/// How a stream maps to a command queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueMode {
    /// Every stream owns a command queue (PLAN section 3.1's starting point and the default; see
    /// the H1b note for the measurement).
    PerStream,
    /// All streams share one command queue.
    Shared,
}

impl QueueMode {
    /// The mode `SP1_METAL_STREAM_QUEUES` selects (read once per process). An unknown value
    /// panics with the accepted ones, rather than being silently ignored.
    pub fn from_env() -> Self {
        static MODE: OnceLock<QueueMode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var(QUEUE_MODE_ENV) {
            Err(_) => QueueMode::PerStream,
            Ok(v) => match v.trim() {
                "" | "per-stream" => QueueMode::PerStream,
                "shared" => QueueMode::Shared,
                other => panic!("{QUEUE_MODE_ENV}={other:?}: expected `per-stream` or `shared`"),
            },
        })
    }
}

/// How a stream is built. [`StreamConfig::default`] is what `cuda_stream_create` uses; the
/// other settings exist for the H1b measurements and probes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamConfig {
    pub queue: QueueMode,
    /// Each command buffer waits for the order value of the one committed before it.
    pub order_command_buffers: bool,
    /// Each encoder after the first in a command buffer waits for a fence the previous one
    /// updated.
    pub fence_encoders: bool,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self { queue: QueueMode::from_env(), order_command_buffers: true, fence_encoders: true }
    }
}

/// Called with every command queue a stream creates (and, when added, with the live ones).
pub type QueueHook = fn(&CommandQueueRef);
/// Called with every command buffer just before it is committed.
pub type CommitHook = fn(&CommandBufferRef);

static QUEUE_HOOKS: RwLock<Vec<QueueHook>> = RwLock::new(Vec::new());
static COMMIT_HOOKS: RwLock<Vec<CommitHook>> = RwLock::new(Vec::new());
static SHARED_QUEUE: OnceLock<CommandQueue> = OnceLock::new();

/// Registers `hook` for every command queue: the live ones now, and every later one when it is
/// created. A stream created concurrently gets the hook exactly once either way: creation holds
/// the hook list from the moment its queue exists until the stream is registered. A hook must
/// not create streams or add hooks.
pub fn add_queue_hook(hook: QueueHook) {
    let mut hooks = QUEUE_HOOKS.write().unwrap_or_else(|e| e.into_inner());
    hooks.push(hook);
    let mut seen: Vec<*mut metal::MTLCommandQueue> = Vec::new();
    if let Some(queue) = SHARED_QUEUE.get() {
        seen.push(queue.as_ptr());
        hook(queue);
    }
    for stream in live_streams() {
        let queue = stream.queue.as_ptr();
        if !seen.contains(&queue) {
            seen.push(queue);
            hook(&stream.queue);
        }
    }
}

/// Registers `hook` for every command buffer a stream commits from now on.
pub fn add_commit_hook(hook: CommitHook) {
    COMMIT_HOOKS.write().unwrap_or_else(|e| e.into_inner()).push(hook);
}

fn shared_queue(hooks: &[QueueHook]) -> &'static CommandQueue {
    SHARED_QUEUE.get_or_init(|| {
        let queue = autoreleasepool(|| device().new_command_queue());
        queue.set_label("sp1-gpu shared");
        hooks.iter().for_each(|hook| hook(&queue));
        queue
    })
}

/// How long a host wait sleeps in `waitUntilSignaledValue:timeoutMS:` before it looks for a
/// failed command buffer.
const WAIT_SLICE_MS: u64 = 20;

/// The most command buffers a stream keeps committed and not seen complete before it waits for
/// the oldest one (without its lock). Metal blocks at 64 created and not complete per queue;
/// the margin covers command buffers that threads racing on one stream create at once.
pub const MAX_IN_FLIGHT: usize = 48;

/// How long a callback thread waits for a callback before it exits.
const CALLBACK_THREAD_IDLE: Duration = Duration::from_secs(1);

/// A sticky error. Its message is a `'static` C string (see `status`), so it may cross threads.
#[derive(Clone, Copy)]
struct Sticky(CudaRustError);
// SAFETY: the message pointer of a sticky error is a leaked or static C string, never freed.
unsafe impl Send for Sticky {}

static DEVICE_FAILED: AtomicBool = AtomicBool::new(false);
static DEVICE_ERROR: Mutex<Option<Sticky>> = Mutex::new(None);

/// The process-wide sticky error: the first command buffer failure of any stream, as a device
/// fault poisons a CUDA context. Once it is set, every stream call returns it, and memory freed
/// "on a stream" must not be reused (H1a), since the GPU may never reach the free's value.
pub fn device_error() -> Option<CudaRustError> {
    if !DEVICE_FAILED.load(Ordering::Acquire) {
        return None;
    }
    DEVICE_ERROR.lock().unwrap_or_else(|e| e.into_inner()).map(|Sticky(e)| e)
}

fn set_device_error(error: CudaRustError) {
    let mut slot = DEVICE_ERROR.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        *slot = Some(Sticky(error));
        DEVICE_FAILED.store(true, Ordering::Release);
    }
}

/// Clears the process-wide error so that one test binary can check several failures in a row.
/// The failed streams keep their own error. Not for production use: CUDA has no equivalent short
/// of resetting the device.
#[doc(hidden)]
pub fn clear_device_error() {
    *DEVICE_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = None;
    DEVICE_FAILED.store(false, Ordering::Release);
}

/// The open encoder of the open command buffer.
enum Encoder {
    None,
    Compute(ComputeCommandEncoder),
    Blit(BlitCommandEncoder),
}

struct Open {
    cb: CommandBuffer,
    encoder: Encoder,
    /// Encoders ended in this command buffer so far (each later one waits for the fence).
    encoders: u32,
    dispatches: u32,
}

struct InFlight {
    value: u64,
    cb: CommandBuffer,
    /// Committed by [`Stream::fail_next_command_buffer`]: treated as failed once it completes.
    injected: bool,
}

/// Drops completed command buffers from the front of `in_flight`; a failed one sets `error` and
/// the device error.
fn retire(id: u64, in_flight: &mut VecDeque<InFlight>, error: &mut Option<Sticky>) {
    while let Some(front) = in_flight.front() {
        match front.cb.status() {
            MTLCommandBufferStatus::Completed if !front.injected => {
                in_flight.pop_front();
            }
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error => {
                let failed = in_flight.pop_front().unwrap();
                if error.is_none() {
                    let reason = if failed.injected {
                        "injected failure (fail_next_command_buffer)".into()
                    } else {
                        command_buffer_error(&failed.cb)
                    };
                    let e = status::error_owned(format!(
                        "sp1-gpu (Metal): stream {id} command buffer {} failed: {reason}",
                        failed.value
                    ));
                    *error = Some(Sticky(e));
                    set_device_error(e);
                }
            }
            _ => break,
        }
    }
}

/// The in-flight command buffers of a stream that was dropped before they completed, so that a
/// failure among them still becomes the device error.
struct Orphan {
    id: u64,
    in_flight: VecDeque<InFlight>,
    error: Option<Sticky>,
}

static ORPHANS: Mutex<Vec<Orphan>> = Mutex::new(Vec::new());

fn poll_orphans() {
    prune_orphans(&mut ORPHANS.lock().unwrap_or_else(|e| e.into_inner()));
}

/// Looks for failed command buffers on every stream, live or dropped, without waiting for a
/// stream's lock: a stream whose lock is held is polled by the holder, so one busy stream never
/// stalls a host wait on another.
fn poll_all() {
    for stream in live_streams() {
        stream.try_poll();
    }
    if let Ok(mut orphans) = ORPHANS.try_lock() {
        prune_orphans(&mut orphans);
    }
}

/// Retires the orphans' completed command buffers and drops the orphans with nothing left.
fn prune_orphans(orphans: &mut Vec<Orphan>) {
    for o in orphans.iter_mut() {
        retire(o.id, &mut o.in_flight, &mut o.error);
    }
    // After a failure, nothing more is learned from them (and what waits for it never runs).
    let failed = device_error().is_some();
    orphans.retain(|o| !failed && o.error.is_none() && !o.in_flight.is_empty());
}

/// The number of dropped streams whose command buffers are still tracked (for tests).
#[doc(hidden)]
pub fn orphan_count() -> usize {
    ORPHANS.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// [`poll_all`] at most once per wait slice, for the `NOT_READY` path of queries: a query alone
/// then also finds a failure on a stream it depends on, even when no host wait runs.
pub(crate) fn poll_all_now_and_then() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    // Offset by a slice, so that the first call polls.
    let now =
        START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + WAIT_SLICE_MS;
    let last = LAST_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= WAIT_SLICE_MS
        && LAST_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        poll_all();
    }
}

struct State {
    open: Option<Open>,
    /// The timeline value of the last committed command buffer (0: none yet).
    committed: u64,
    /// Committed command buffers not yet seen complete, oldest first.
    in_flight: VecDeque<InFlight>,
    /// Host callbacks launched so far; callback k signals the host gate to k.
    callbacks: u64,
    /// The next command buffer must wait for the host gate to reach `callbacks`.
    gate_pending: bool,
    error: Option<Sticky>,
    /// Streams this one waited for since its last synchronize, with the highest value waited
    /// for: their failures are looked for before this stream reports its own work done.
    deps: Vec<(Weak<Stream>, u64)>,
}

/// A host callback waiting for its stream. It holds the stream, so a stream dropped with
/// callbacks pending lives until they have run.
struct HostJob {
    stream: Arc<Stream>,
    /// The timeline value the callback waits for.
    value: u64,
    /// The host gate value it signals once it has run.
    gate: u64,
    func: unsafe extern "C" fn(*mut c_void),
    data: *mut c_void,
}
// SAFETY: CUDA hands `data` to the callback on a driver thread too; the caller owns its safety.
unsafe impl Send for HostJob {}

/// How [`Stream::fail_next_command_buffer`] ends the next command buffer.
const FAIL_NONE: u8 = 0;
const FAIL_WITHOUT_SIGNALS: u8 = 1;
const FAIL_AFTER_SIGNALS: u8 = 2;

/// One CUDA stream. See the module documentation.
pub struct Stream {
    id: u64,
    config: StreamConfig,
    queue: CommandQueue,
    timeline: SharedEvent,
    order: metal::Event,
    host_gate: SharedEvent,
    fence: Fence,
    state: Mutex<State>,
    callbacks: Mutex<Option<mpsc::Sender<HostJob>>>,
    fail_next: AtomicU8,
    /// Set once `state.error` is: read by the callback thread without the lock.
    failed: AtomicBool,
}

/// The open compute encoder of a stream, for [`Stream::encode_compute`].
pub struct ComputePass<'a> {
    pub encoder: &'a ComputeCommandEncoderRef,
    pub command_buffer: &'a CommandBufferRef,
    /// Dispatches encoded into this command buffer so far; the launcher counts its own.
    pub dispatches: &'a mut u32,
}

/// What [`Stream::record`] captured: the timeline value that covers the work so far and, when a
/// command buffer was asked for, the command buffer that signals it.
pub struct Mark {
    pub value: u64,
    pub command_buffer: Option<CommandBuffer>,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static STREAMS: Mutex<Vec<Weak<Stream>>> = Mutex::new(Vec::new());

fn live_streams() -> Vec<Arc<Stream>> {
    STREAMS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect()
}

impl Stream {
    /// A new stream.
    pub fn new(config: StreamConfig) -> Arc<Self> {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        // Held until the stream is registered: see `add_queue_hook`.
        let hooks = QUEUE_HOOKS.read().unwrap_or_else(|e| e.into_inner());
        let (queue, timeline, order, host_gate, fence) = autoreleasepool(|| {
            let queue = match config.queue {
                QueueMode::PerStream => {
                    let queue = device().new_command_queue();
                    queue.set_label(&format!("sp1-gpu stream {id}"));
                    hooks.iter().for_each(|hook| hook(&queue));
                    queue
                }
                QueueMode::Shared => shared_queue(&hooks).clone(),
            };
            let timeline = device().new_shared_event();
            let order = device().new_event();
            let host_gate = device().new_shared_event();
            let fence = device().new_fence();
            (queue, timeline, order, host_gate, fence)
        });
        let stream = Arc::new(Self {
            id,
            config,
            queue,
            timeline,
            order,
            host_gate,
            fence,
            state: Mutex::new(State {
                open: None,
                committed: 0,
                in_flight: VecDeque::new(),
                callbacks: 0,
                gate_pending: false,
                error: None,
                deps: Vec::new(),
            }),
            callbacks: Mutex::new(None),
            fail_next: AtomicU8::new(FAIL_NONE),
            failed: AtomicBool::new(false),
        });
        let mut streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
        streams.retain(|s| s.strong_count() > 0);
        streams.push(Arc::downgrade(&stream));
        drop(streams);
        drop(hooks);
        stream
    }

    /// The process's default stream (`DEFAULT_STREAM`, a null handle on CUDA too).
    pub fn default_stream() -> &'static Arc<Self> {
        static DEFAULT: OnceLock<Arc<Stream>> = OnceLock::new();
        DEFAULT.get_or_init(|| Self::new(StreamConfig::default()))
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn config(&self) -> StreamConfig {
        self.config
    }

    pub fn queue(&self) -> &CommandQueueRef {
        &self.queue
    }

    /// The stream's timeline event: value k is signaled when the k-th committed command buffer
    /// is done. Only the GPU signals it.
    pub fn timeline(&self) -> &SharedEventRef {
        &self.timeline
    }

    /// The timeline value that covers all work submitted so far, including host callbacks: the
    /// value the open command buffer will signal once committed, or the last committed one when
    /// nothing is open. A host callback still pending opens a command buffer that waits for it.
    /// Memory freed "on the stream" now (H1a's `cuda_free_async`) is safe to reuse once
    /// [`Stream::completed_value`] reaches it, unless [`device_error`] is set, in which case the
    /// GPU may never reach it and the memory must not be reused.
    pub fn pending_value(&self) -> u64 {
        let mut st = self.lock();
        if st.gate_pending && self.error_locked(&st).is_none() {
            drop(st);
            st = self.lock_open().unwrap_or_else(|_| self.lock());
        }
        st.committed + u64::from(st.open.is_some())
    }

    /// The highest timeline value the GPU has signaled: the command buffers up to it are done.
    pub fn completed_value(&self) -> u64 {
        self.timeline.signaled_value()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The stream's own error, else the device error.
    fn error_locked(&self, st: &State) -> Option<CudaRustError> {
        st.error.map(|Sticky(e)| e).or_else(device_error)
    }

    fn sticky(&self) -> Result<(), CudaRustError> {
        let st = self.lock();
        self.error_locked(&st).map_or(Ok(()), Err)
    }

    /// The stream's lock, with a command buffer open (and no sticky error). Metal's
    /// `commandBuffer` can block (see "Command buffer limit" in the module documentation), so
    /// it is called without the lock, and only once fewer than [`MAX_IN_FLIGHT`] command
    /// buffers of this stream are in flight; the wait for that is made without the lock too.
    fn lock_open(&self) -> Result<MutexGuard<'_, State>, CudaRustError> {
        let mut spare: Option<CommandBuffer> = None;
        loop {
            let mut st = self.lock();
            if let Some(e) = self.error_locked(&st) {
                return Err(e);
            }
            if st.open.is_some() {
                // Another thread opened one meanwhile; `spare` is released uncommitted, which
                // gives its slot back to the queue.
                return Ok(st);
            }
            if let Some(cb) = spare.take() {
                self.install_locked(&mut st, cb);
                return Ok(st);
            }
            self.retire_locked(&mut st);
            if st.in_flight.len() >= MAX_IN_FLIGHT {
                let oldest = st.in_flight.front().map(|f| (f.value, f.cb.clone()));
                drop(st);
                if let Some((value, cb)) = oldest {
                    self.wait_without_lock(value, Some(&cb));
                }
                continue;
            }
            drop(st);
            spare = Some(autoreleasepool(|| self.queue.new_command_buffer().to_owned()));
        }
    }

    /// Makes `cb` the open command buffer, after the waits that keep it in stream order.
    fn install_locked(&self, st: &mut State, cb: CommandBuffer) {
        if self.config.order_command_buffers
            && st.committed > 0
            && self.timeline.signaled_value() < st.committed
        {
            cb.encode_wait_for_event(&self.order, st.committed);
        }
        if st.gate_pending {
            cb.encode_wait_for_event(&self.host_gate, st.callbacks);
            st.gate_pending = false;
        }
        st.open = Some(Open { cb, encoder: Encoder::None, encoders: 0, dispatches: 0 });
    }

    /// Ends the open encoder, updating the fence for the next one.
    fn end_encoder(&self, open: &mut Open) {
        match std::mem::replace(&mut open.encoder, Encoder::None) {
            Encoder::None => return,
            Encoder::Compute(enc) => {
                if self.config.fence_encoders {
                    enc.update_fence(&self.fence);
                }
                enc.end_encoding();
            }
            Encoder::Blit(enc) => {
                if self.config.fence_encoders {
                    enc.update_fence(&self.fence);
                }
                enc.end_encoding();
            }
        }
        open.encoders += 1;
    }

    /// Ends the open encoder and drops the open command buffer without committing it (after an
    /// error, when nothing more is submitted).
    fn discard_open_locked(&self, st: &mut State) {
        if let Some(mut open) = st.open.take() {
            autoreleasepool(|| self.end_encoder(&mut open));
        }
    }

    /// Runs `f` with the stream's open compute encoder (a serial one, PLAN section 3.5), opening
    /// a command buffer and an encoder as needed. `f` runs under the stream's lock, so it must
    /// not call back into this stream.
    pub fn encode_compute<R>(
        &self,
        f: impl FnOnce(ComputePass<'_>) -> R,
    ) -> Result<R, CudaRustError> {
        let mut st = self.lock_open()?;
        let open = st.open.as_mut().expect("lock_open opens a command buffer");
        if !matches!(open.encoder, Encoder::Compute(_)) {
            self.end_encoder(open);
            let enc = autoreleasepool(|| {
                open.cb
                    .compute_command_encoder_with_dispatch_type(MTLDispatchType::Serial)
                    .to_owned()
            });
            if self.config.fence_encoders && open.encoders > 0 {
                enc.wait_for_fence(&self.fence);
            }
            open.encoder = Encoder::Compute(enc);
        }
        let Open { cb, encoder: Encoder::Compute(enc), dispatches, .. } = open else {
            unreachable!("a compute encoder was just opened")
        };
        Ok(autoreleasepool(|| f(ComputePass { encoder: enc, command_buffer: cb, dispatches })))
    }

    /// Runs `f` with the stream's open blit encoder; see [`Stream::encode_compute`].
    pub fn encode_blit<R>(
        &self,
        f: impl FnOnce(&BlitCommandEncoderRef) -> R,
    ) -> Result<R, CudaRustError> {
        let mut st = self.lock_open()?;
        let open = st.open.as_mut().expect("lock_open opens a command buffer");
        if !matches!(open.encoder, Encoder::Blit(_)) {
            self.end_encoder(open);
            let enc = autoreleasepool(|| open.cb.new_blit_command_encoder().to_owned());
            if self.config.fence_encoders && open.encoders > 0 {
                enc.wait_for_fence(&self.fence);
            }
            open.encoder = Encoder::Blit(enc);
        }
        let Encoder::Blit(enc) = &open.encoder else {
            unreachable!("a blit encoder was just opened")
        };
        Ok(autoreleasepool(|| f(enc)))
    }

    /// Commits the open command buffer, if any; returns the timeline value that covers all work
    /// submitted so far. With `force`, the open command buffer (the caller opened one with
    /// [`Stream::lock_open`]) is returned.
    fn flush_locked(&self, st: &mut State, force: bool) -> (u64, Option<CommandBuffer>) {
        debug_assert!(!force || st.open.is_some(), "a forced flush needs an open command buffer");
        let mut committed = None;
        if let Some(mut open) = st.open.take() {
            autoreleasepool(|| {
                self.end_encoder(&mut open);
                let value = st.committed + 1;
                let fail = self.fail_next.swap(FAIL_NONE, Ordering::AcqRel);
                if fail != FAIL_WITHOUT_SIGNALS {
                    // Timeline first: a command buffer that waits for order value k starts only
                    // once timeline value k is signaled, so the timeline only grows.
                    open.cb.encode_signal_event(&self.timeline, value);
                    open.cb.encode_signal_event(&self.order, value);
                }
                for hook in COMMIT_HOOKS.read().unwrap_or_else(|e| e.into_inner()).iter() {
                    hook(&open.cb);
                }
                open.cb.commit();
                st.committed = value;
                if force {
                    committed = Some(open.cb.clone());
                }
                st.in_flight.push_back(InFlight {
                    value,
                    cb: open.cb,
                    injected: fail != FAIL_NONE,
                });
            });
        }
        self.retire_locked(st);
        (st.committed, committed)
    }

    /// Commits the open command buffer (PLAN section 3.5 flush); returns the timeline value that
    /// covers all work submitted so far.
    pub fn flush(&self) -> Result<u64, CudaRustError> {
        let mut st = self.lock();
        if let Some(e) = self.error_locked(&st) {
            return Err(e);
        }
        Ok(self.flush_locked(&mut st, false).0)
    }

    fn retire_locked(&self, st: &mut State) {
        let State { in_flight, error, .. } = st;
        retire(self.id, in_flight, error);
        if error.is_some() {
            self.failed.store(true, Ordering::Release);
        }
    }

    /// [`Stream::poll`] when the lock is free; otherwise nothing (the holder polls).
    fn try_poll(&self) {
        let mut st = match self.state.try_lock() {
            Ok(st) => st,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        self.retire_locked(&mut st);
    }

    /// Waits for timeline value `value` (and, when given, for `cb`, the command buffer that
    /// signals it, to complete), or until a command buffer of any stream fails. It never blocks
    /// on a stream's lock: the callback thread uses it, and so does [`Stream::lock_open`], which
    /// must not stall the callbacks of a thread that holds a lock the callback needs.
    fn wait_without_lock(&self, value: u64, cb: Option<&CommandBufferRef>) {
        let done = |cb: &CommandBufferRef| {
            matches!(cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
        };
        loop {
            if self.failed.load(Ordering::Acquire) || DEVICE_FAILED.load(Ordering::Acquire) {
                return;
            }
            if cb.is_some_and(done) {
                return;
            }
            if self.timeline.signaled_value() >= value
                || wait_until_signaled(&self.timeline, value, WAIT_SLICE_MS)
            {
                // The command buffer reports its status a moment after its last signal.
                if let Some(cb) = cb {
                    cb.wait_until_completed();
                }
                return;
            }
            poll_all();
        }
    }

    /// Looks for failed command buffers without waiting; returns the stream's error, else the
    /// device error.
    pub fn poll(&self) -> Result<(), CudaRustError> {
        let mut st = self.lock();
        self.retire_locked(&mut st);
        self.error_locked(&st).map_or(Ok(()), Err)
    }

    /// Polls the streams this one waited for since its last synchronize, so that a failure
    /// there becomes the device error before this stream reports its work done. This matters
    /// when a failed command buffer still signals its events; one that stops before its last
    /// commands leaves the waiters blocked on the GPU, and the host wait finds the failure.
    fn poll_dependencies(&self) {
        let deps = std::mem::take(&mut self.lock().deps);
        let mut dropped = false;
        for (dep, value) in deps {
            match dep.upgrade() {
                Some(stream) => stream.settle(value),
                None => dropped = true,
            }
        }
        if dropped {
            poll_orphans();
        }
    }

    /// Polls for failures up to timeline value `value`. When the GPU has signaled it, the command
    /// buffers up to it are waited for first: a command buffer reports its status a moment after
    /// its last signal, and a failed one must not be missed in that window. A value not signaled
    /// is not waited for (a failed command buffer may never signal it).
    pub(crate) fn settle(&self, value: u64) {
        if self.completed_value() >= value {
            let pending: Vec<CommandBuffer> = {
                let st = self.lock();
                st.in_flight.iter().filter(|f| f.value <= value).map(|f| f.cb.clone()).collect()
            };
            for cb in pending {
                cb.wait_until_completed();
            }
        }
        let _ = self.poll();
    }

    /// Makes the next command buffer this stream commits behave like one the GPU failed, and be
    /// reported as failed once it completes. It is committed without its timeline and order
    /// signals, as a command buffer aborted before its last commands would be. For tests of the
    /// error path, since a real GPU fault cannot be provoked (the H1b note).
    #[doc(hidden)]
    pub fn fail_next_command_buffer(&self) {
        self.fail_next.store(FAIL_WITHOUT_SIGNALS, Ordering::Release);
    }

    /// Like [`Stream::fail_next_command_buffer`], but the command buffer still signals its events
    /// (the other way a failed command buffer could end).
    #[doc(hidden)]
    pub fn fail_next_command_buffer_after_signals(&self) {
        self.fail_next.store(FAIL_AFTER_SIGNALS, Ordering::Release);
    }

    /// Blocks until the timeline reaches `value`, or a command buffer of any stream fails.
    pub fn wait_value(&self, value: u64) -> Result<(), CudaRustError> {
        loop {
            self.sticky()?;
            if self.timeline.signaled_value() >= value
                || wait_until_signaled(&self.timeline, value, WAIT_SLICE_MS)
            {
                break;
            }
            // Still waiting after a slice: look for a failed command buffer on every stream,
            // since this stream may be waiting on the GPU for another stream that failed.
            poll_all();
        }
        self.settle(value);
        self.sticky()
    }

    /// `cuda_stream_query`: commits the open work; `NOT_READY` until it and every host callback
    /// launched so far are done.
    pub fn query(&self) -> CudaRustError {
        let value = {
            let mut st = self.lock();
            if let Some(e) = self.error_locked(&st) {
                return e;
            }
            let (value, _) = self.flush_locked(&mut st, false);
            if let Some(e) = self.error_locked(&st) {
                return e;
            }
            if self.timeline.signaled_value() >= value
                && self.host_gate.signaled_value() >= st.callbacks
            {
                Some(value)
            } else {
                None
            }
        };
        let Some(value) = value else {
            // A stream this one waits for may have failed and left it blocked on the GPU: look
            // for that now and then, so that a query alone reports it, as CUDA does.
            poll_all_now_and_then();
            return match self.sticky() {
                Ok(()) => status::NOT_READY,
                Err(e) => e,
            };
        };
        self.settle(value);
        self.poll_dependencies();
        status::from_result(self.sticky())
    }

    /// `cuda_stream_synchronize`: commits the open work and waits for it and for every host
    /// callback launched so far.
    pub fn synchronize(&self) -> Result<(), CudaRustError> {
        let (value, callbacks) = {
            let mut st = self.lock();
            if let Some(e) = self.error_locked(&st) {
                return Err(e);
            }
            (self.flush_locked(&mut st, false).0, st.callbacks)
        };
        self.wait_value(value)?;
        while self.host_gate.signaled_value() < callbacks {
            // The callback thread always signals the gate, also after a failure.
            wait_until_signaled(&self.host_gate, callbacks, WAIT_SLICE_MS);
        }
        self.poll_dependencies();
        self.sticky()
    }

    /// Records the position of the stream for an event (`cuda_event_record`): commits the open
    /// work and returns the timeline value that covers it. With `need_command_buffer` (timing
    /// events), the mark always has its own command buffer. A host callback launched since the
    /// last command buffer is covered too: a command buffer that waits for it is committed.
    pub fn record(&self, need_command_buffer: bool) -> Result<Mark, CudaRustError> {
        let mut st = self.lock();
        if let Some(e) = self.error_locked(&st) {
            return Err(e);
        }
        let force = need_command_buffer || st.gate_pending;
        if force {
            drop(st);
            st = self.lock_open()?;
        }
        let (value, command_buffer) = self.flush_locked(&mut st, force);
        Ok(Mark { value, command_buffer: command_buffer.filter(|_| need_command_buffer) })
    }

    /// `cuda_stream_wait_event`: work submitted to this stream from now on waits until `source`
    /// has completed the command buffer that signals `value`, which must already be committed
    /// (events commit when recorded). Nothing is encoded when it is already done.
    pub fn wait_for_event(&self, source: &Arc<Stream>, value: u64) -> Result<(), CudaRustError> {
        let mut st = self.lock();
        if let Some(e) = self.error_locked(&st) {
            return Err(e);
        }
        match st.deps.iter_mut().find(|(d, _)| std::ptr::eq(d.as_ptr(), Arc::as_ptr(source))) {
            Some((_, v)) => *v = (*v).max(value),
            None => {
                st.deps.retain(|(d, _)| d.strong_count() > 0);
                st.deps.push((Arc::downgrade(source), value));
            }
        }
        if source.completed_value() >= value {
            return Ok(());
        }
        drop(st);
        let mut st = self.lock_open()?;
        let open = st.open.as_mut().expect("lock_open opens a command buffer");
        // Metal encodes event waits between encoders; the fence keeps the encoders after it in
        // order with the ones before.
        self.end_encoder(open);
        open.cb.encode_wait_for_event(&source.order, value);
        Ok(())
    }

    /// `cuda_launch_host_function`: commits the open work; `func(data)` runs on the stream's
    /// callback thread once that work is done, and later work on the stream waits for it to
    /// return.
    pub fn launch_host_function(
        self: &Arc<Self>,
        func: unsafe extern "C" fn(*mut c_void),
        data: *mut c_void,
    ) -> Result<(), CudaRustError> {
        let mut st = self.lock();
        if let Some(e) = self.error_locked(&st) {
            return Err(e);
        }
        let (value, _) = self.flush_locked(&mut st, false);
        st.callbacks += 1;
        let job = HostJob { stream: Arc::clone(self), value, gate: st.callbacks, func, data };
        // Sent under the state lock, so callbacks queue in launch order; and under the sender
        // lock, which an idle callback thread takes before it exits, so no job is left behind.
        let mut sender = self.callbacks.lock().unwrap_or_else(|e| e.into_inner());
        let sender = sender.get_or_insert_with(|| self.spawn_callback_thread());
        if sender.send(job).is_err() {
            // The thread is gone only if a callback panicked through it.
            st.callbacks -= 1;
            return Err(status::error(c"sp1-gpu (Metal): the stream's callback thread has exited"));
        }
        st.gate_pending = true;
        Ok(())
    }

    /// The callback thread holds only a weak reference to the stream; each queued job holds a
    /// strong one, so a stream dropped with callbacks pending is released after the last one, and
    /// the thread exits once the stream (and with it the sender) is gone.
    fn spawn_callback_thread(self: &Arc<Self>) -> mpsc::Sender<HostJob> {
        let (sender, receiver) = mpsc::channel::<HostJob>();
        let weak = Arc::downgrade(self);
        std::thread::Builder::new()
            .name(format!("sp1-metal-callbacks-{}", self.id))
            .spawn(move || loop {
                let job = match receiver.recv_timeout(CALLBACK_THREAD_IDLE) {
                    Ok(job) => job,
                    Err(RecvTimeoutError::Disconnected) => return,
                    Err(RecvTimeoutError::Timeout) => {
                        // Idle: exit, unless a job arrived while the sender lock was being taken.
                        let Some(stream) = weak.upgrade() else { return };
                        let mut slot = stream.callbacks.lock().unwrap_or_else(|e| e.into_inner());
                        match receiver.try_recv() {
                            Ok(job) => job,
                            Err(_) => {
                                *slot = None;
                                return;
                            }
                        }
                    }
                };
                autoreleasepool(|| {
                    // After a failure the callback still runs (the error is sticky, and cudart's
                    // futures read it through `cuda_stream_query`), so nothing waits for a
                    // callback forever.
                    job.stream.wait_without_lock(job.value, None);
                    // SAFETY: the caller of `cuda_launch_host_function` vouches for the pair.
                    unsafe { (job.func)(job.data) };
                    job.stream.host_gate.set_signaled_value(job.gate);
                });
            })
            .expect("sp1-gpu (Metal): cannot spawn a callback thread");
        sender
    }

    /// `cuda_stream_destroy`: commits the open work and releases the stream. As on CUDA, work
    /// and callbacks already submitted still run; the callback thread exits after the last one.
    pub fn destroy(self: Arc<Self>) -> Result<(), CudaRustError> {
        let result = {
            let mut st = self.lock();
            match self.error_locked(&st) {
                Some(e) => {
                    self.discard_open_locked(&mut st);
                    Err(e)
                }
                None => {
                    self.flush_locked(&mut st, false);
                    Ok(())
                }
            }
        };
        self.callbacks.lock().unwrap_or_else(|e| e.into_inner()).take();
        result
    }
}

impl Drop for Stream {
    /// A stream dropped without `destroy` commits its open work too. Command buffers still in
    /// flight are kept in a list that host waits poll, so that a failure among them is not lost.
    fn drop(&mut self) {
        let mut st = self.lock();
        if self.error_locked(&st).is_some() {
            self.discard_open_locked(&mut st);
            return;
        }
        self.flush_locked(&mut st, false);
        if self.error_locked(&st).is_none() && !st.in_flight.is_empty() {
            let orphan =
                Orphan { id: self.id, in_flight: std::mem::take(&mut st.in_flight), error: None };
            drop(st);
            // Pruned here too, so that dropping many busy streams between host waits does not
            // grow the list.
            let mut orphans = ORPHANS.lock().unwrap_or_else(|e| e.into_inner());
            prune_orphans(&mut orphans);
            orphans.push(orphan);
        }
    }
}

/// Every live stream committed and waited for (for `cuda_device_synchronize`, H1c). Returns the
/// first error.
pub fn synchronize_all() -> Result<(), CudaRustError> {
    let mut first = Ok(());
    for stream in live_streams() {
        let result = stream.synchronize();
        if first.is_ok() {
            first = result;
        }
    }
    // Work of dropped streams: wait until it is done, or a failure makes waiting pointless.
    loop {
        poll_orphans();
        let idle = ORPHANS.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        if idle || device_error().is_some() {
            break;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    match (first, device_error()) {
        (Ok(()), Some(e)) => Err(e),
        (first, _) => first,
    }
}

/// `waitUntilSignaledValue:timeoutMS:` (macOS 12; metal-rs 0.29 has no binding).
pub fn wait_until_signaled(event: &SharedEventRef, value: u64, timeout_ms: u64) -> bool {
    static SEL: OnceLock<Sel> = OnceLock::new();
    let sel = *SEL.get_or_init(|| Sel::register("waitUntilSignaledValue:timeoutMS:"));
    // SAFETY: a live MTLSharedEvent; the selector takes two uint64_t and returns BOOL.
    unsafe {
        let obj = &*(event.as_ptr() as *const Object);
        obj.send_message::<(u64, u64), bool>(sel, (value, timeout_ms))
            .expect("waitUntilSignaledValue:timeoutMS:")
    }
}

/// A command buffer's `GPUEndTime`, in seconds (0 while it has not run).
pub fn gpu_end_time(cb: &CommandBufferRef) -> f64 {
    static SEL: OnceLock<Sel> = OnceLock::new();
    let sel = *SEL.get_or_init(|| Sel::register("GPUEndTime"));
    // SAFETY: a live MTLCommandBuffer; `GPUEndTime` returns a CFTimeInterval (double).
    unsafe {
        let obj = &*(cb.as_ptr() as *const Object);
        obj.send_message::<(), f64>(sel, ()).expect("GPUEndTime")
    }
}

/// The `localizedDescription` of a command buffer's `error`.
fn command_buffer_error(cb: &CommandBufferRef) -> String {
    // The error and its description are autoreleased; this may run on a thread without a pool.
    // SAFETY: plain messages on live objects; nil results are checked.
    autoreleasepool(|| unsafe {
        let obj = &*(cb.as_ptr() as *const Object);
        let Ok(err) = obj.send_message::<(), *mut Object>(Sel::register("error"), ()) else {
            return "unknown error".into();
        };
        if err.is_null() {
            return "unknown error".into();
        }
        let Ok(desc) =
            (*err).send_message::<(), *mut Object>(Sel::register("localizedDescription"), ())
        else {
            return "unknown error".into();
        };
        if desc.is_null() {
            return "unknown error".into();
        }
        let Ok(text) = (*desc).send_message::<(), *const c_char>(Sel::register("UTF8String"), ())
        else {
            return "unknown error".into();
        };
        if text.is_null() {
            return "unknown error".into();
        }
        CStr::from_ptr(text).to_string_lossy().into_owned()
    })
}

// ---- handles --------------------------------------------------------------------------------

/// Hands a stream to C as a handle; [`stream_from_handle`] gives it back and `cuda_stream_destroy`
/// releases it.
pub fn into_handle(stream: Arc<Stream>) -> CudaStreamHandle {
    CudaStreamHandle(Arc::into_raw(stream) as *mut c_void)
}

/// The stream behind a handle (the null handle is the default stream).
///
/// # Safety
/// `handle` is null or came from [`into_handle`] and has not been destroyed.
pub unsafe fn stream_from_handle(handle: CudaStreamHandle) -> Arc<Stream> {
    if handle.0.is_null() {
        return Arc::clone(Stream::default_stream());
    }
    let ptr = handle.0 as *const Stream;
    // SAFETY: the handle holds one strong count, which stays with it.
    unsafe {
        Arc::increment_strong_count(ptr);
        Arc::from_raw(ptr)
    }
}

// ---- C ABI (sys/src/runtime.rs) -------------------------------------------------------------

/// Creates a stream (`cudaStreamCreateWithFlags(.., cudaStreamNonBlocking)`).
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_stream_create(stream: *mut CudaStreamHandle) -> CudaRustError {
    if stream.is_null() {
        return status::error(c"sp1-gpu (Metal): cuda_stream_create: null output pointer");
    }
    let handle = into_handle(Stream::new(StreamConfig::default()));
    // SAFETY: the caller passes a writable handle slot.
    unsafe { stream.write(handle) };
    status::SUCCESS
}

/// Destroys a stream; its submitted work and callbacks still run.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_stream_destroy(stream: CudaStreamHandle) -> CudaRustError {
    if stream.0.is_null() {
        // The default stream lives as long as the process (cudart never destroys it).
        return status::SUCCESS;
    }
    // SAFETY: the handle came from `cuda_stream_create`; destroying it releases its count.
    let stream = unsafe { Arc::from_raw(stream.0 as *const Stream) };
    status::from_result(stream.destroy())
}

/// Waits for all work and host callbacks submitted to a stream.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_stream_synchronize(stream: CudaStreamHandle) -> CudaRustError {
    // SAFETY: the caller passes a live stream handle.
    status::from_result(unsafe { stream_from_handle(stream) }.synchronize())
}

/// `CUDA_SUCCESS_CSL` when a stream is idle, `CUDA_ERROR_NOT_READY_SLOP` while it is not.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_stream_query(stream: CudaStreamHandle) -> CudaRustError {
    // SAFETY: the caller passes a live stream handle.
    unsafe { stream_from_handle(stream) }.query()
}

/// Runs `host_fn(data)` on the stream's callback thread once prior work is done.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_launch_host_function(
    stream: CudaStreamHandle,
    host_fn: Option<unsafe extern "C" fn(*mut c_void)>,
    data: *const c_void,
) -> CudaRustError {
    let Some(func) = host_fn else {
        return status::error(c"sp1-gpu (Metal): cuda_launch_host_function: null function");
    };
    // SAFETY: the caller passes a live stream handle.
    let stream = unsafe { stream_from_handle(stream) };
    status::from_result(stream.launch_host_function(func, data as *mut c_void))
}
