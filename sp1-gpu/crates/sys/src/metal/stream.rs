//! Streams and host callbacks on Metal (H1b; PLAN section 3.1 "Streams" and "Host callbacks",
//! section 3.5).
//!
//! A CUDA stream becomes a [`Stream`]: a command queue, one open command buffer with at most one
//! open encoder, and a **timeline** `MTLSharedEvent`. The k-th command buffer the stream commits
//! signals value k on its timeline as its last command, so "all work submitted so far is done"
//! is `timeline >= committed`, which is what `query`, `synchronize`, events and host callbacks
//! test.
//!
//! - **Order inside a stream.** Each new command buffer starts by waiting for the timeline value
//!   of the one before it (`StreamConfig::order_command_buffers`), and each encoder after the
//!   first in a command buffer waits for a fence the previous one updated
//!   (`StreamConfig::fence_encoders`). Kernels reach memory through `gpuAddress` only, which
//!   Metal's hazard tracking does not see, so this order is stated explicitly instead of being
//!   left to the queue. The H1b note has the measurements.
//! - **Cross-stream waits** (`cuda_stream_wait_event`, needed from day one: every task joins a
//!   main and an auxiliary H2D stream with events, `cuda/src/task.rs:544-614`) encode a wait for
//!   the recording stream's timeline in the waiter's open command buffer. Recording always
//!   commits, so every value a command buffer waits for belongs to a command buffer that is
//!   already committed: no wait can deadlock, with one queue per stream or one shared queue.
//! - **Host callbacks** (`cuda_launch_host_function`) commit the open work and hand the callback
//!   to the stream's callback thread. The thread waits for the timeline, runs the callback, then
//!   signals the stream's **host gate** event. The next command buffer of the stream waits for
//!   the gate, so later work starts only after the callback has returned, as on CUDA. Callbacks
//!   run in launch order, one at a time per stream.
//! - **Errors.** A command buffer that ends in `MTLCommandBufferStatusError` makes the stream's
//!   error sticky (every later call on the stream returns it) and sets the timeline from the CPU
//!   to the last committed value, so that other streams and callbacks waiting for it do not hang.
//!
//! [`Stream::encode_compute`] and [`Stream::encode_blit`] are the entry points for launches and
//! copies (H1c); [`add_queue_hook`] and [`add_commit_hook`] let the residency layer (H1e) attach
//! its set to every queue and commit it before a command buffer is committed.

use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, OnceLock, RwLock, Weak};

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
    /// Each command buffer waits for the timeline value of the one committed before it.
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

/// Registers `hook` for every command queue: the live ones now, and every later one when it is
/// created.
pub fn add_queue_hook(hook: QueueHook) {
    QUEUE_HOOKS.write().unwrap_or_else(|e| e.into_inner()).push(hook);
    let mut seen: Vec<*mut metal::MTLCommandQueue> = Vec::new();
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

fn shared_queue() -> &'static CommandQueue {
    static QUEUE: OnceLock<CommandQueue> = OnceLock::new();
    QUEUE.get_or_init(|| {
        let queue = autoreleasepool(|| device().new_command_queue());
        queue.set_label("sp1-gpu shared");
        run_queue_hooks(&queue);
        queue
    })
}

fn run_queue_hooks(queue: &CommandQueueRef) {
    for hook in QUEUE_HOOKS.read().unwrap_or_else(|e| e.into_inner()).iter() {
        hook(queue);
    }
}

/// How long a host wait sleeps in `waitUntilSignaledValue:timeoutMS:` before it looks for a
/// failed command buffer.
const WAIT_SLICE_MS: u64 = 20;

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
    /// Committed by [`Stream::fail_next_command_buffer`]: without its timeline signal, and
    /// treated as failed once it completes.
    injected: bool,
}

/// A sticky error. Its message is a `'static` C string (see `status`), so it may cross threads.
#[derive(Clone, Copy)]
struct Sticky(CudaRustError);
// SAFETY: the message pointer of a sticky error is a leaked or static C string, never freed.
unsafe impl Send for Sticky {}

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
}

/// A host callback waiting for its stream.
struct HostJob {
    /// The timeline value the callback waits for.
    value: u64,
    /// The host gate value it signals once it has run.
    gate: u64,
    func: unsafe extern "C" fn(*mut c_void),
    data: *mut c_void,
}
// SAFETY: CUDA hands `data` to the callback on a driver thread too; the caller owns its safety.
unsafe impl Send for HostJob {}

/// One CUDA stream. See the module documentation.
pub struct Stream {
    id: u64,
    config: StreamConfig,
    queue: CommandQueue,
    timeline: SharedEvent,
    host_gate: SharedEvent,
    fence: Fence,
    state: Mutex<State>,
    callbacks: Mutex<Option<mpsc::Sender<HostJob>>>,
    fail_next: AtomicBool,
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
        let (queue, timeline, host_gate, fence) = autoreleasepool(|| {
            let queue = match config.queue {
                QueueMode::PerStream => {
                    let queue = device().new_command_queue();
                    queue.set_label(&format!("sp1-gpu stream {id}"));
                    run_queue_hooks(&queue);
                    queue
                }
                QueueMode::Shared => shared_queue().clone(),
            };
            let timeline = device().new_shared_event();
            let host_gate = device().new_shared_event();
            let fence = device().new_fence();
            (queue, timeline, host_gate, fence)
        });
        let stream = Arc::new(Self {
            id,
            config,
            queue,
            timeline,
            host_gate,
            fence,
            state: Mutex::new(State {
                open: None,
                committed: 0,
                in_flight: VecDeque::new(),
                callbacks: 0,
                gate_pending: false,
                error: None,
            }),
            callbacks: Mutex::new(None),
            fail_next: AtomicBool::new(false),
        });
        let mut streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
        streams.retain(|s| s.strong_count() > 0);
        streams.push(Arc::downgrade(&stream));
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
    /// is done.
    pub fn timeline(&self) -> &SharedEventRef {
        &self.timeline
    }

    /// The timeline value that the open command buffer will signal once committed, or the last
    /// committed one when nothing is open. Work freed "on the stream" now (H1a's
    /// `cuda_free_async`) is safe to reuse once [`Stream::completed_value`] reaches it.
    pub fn pending_value(&self) -> u64 {
        let st = self.lock();
        st.committed + u64::from(st.open.is_some())
    }

    /// The highest timeline value the GPU has signaled.
    pub fn completed_value(&self) -> u64 {
        self.timeline.signaled_value()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn sticky(&self) -> Result<(), CudaRustError> {
        match self.lock().error {
            Some(Sticky(e)) => Err(e),
            None => Ok(()),
        }
    }

    /// Opens a command buffer if none is open.
    fn open_locked<'a>(&self, st: &'a mut State) -> &'a mut Open {
        if st.open.is_none() {
            let cb = autoreleasepool(|| self.queue.new_command_buffer().to_owned());
            if self.config.order_command_buffers
                && st.committed > 0
                && self.timeline.signaled_value() < st.committed
            {
                cb.encode_wait_for_event(&self.timeline, st.committed);
            }
            if st.gate_pending {
                cb.encode_wait_for_event(&self.host_gate, st.callbacks);
                st.gate_pending = false;
            }
            st.open = Some(Open { cb, encoder: Encoder::None, encoders: 0, dispatches: 0 });
        }
        st.open.as_mut().unwrap()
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

    /// Runs `f` with the stream's open compute encoder (a serial one, PLAN section 3.5), opening
    /// a command buffer and an encoder as needed. `f` runs under the stream's lock, so it must
    /// not call back into this stream.
    pub fn encode_compute<R>(
        &self,
        f: impl FnOnce(ComputePass<'_>) -> R,
    ) -> Result<R, CudaRustError> {
        let mut st = self.lock();
        if let Some(Sticky(e)) = st.error {
            return Err(e);
        }
        let open = self.open_locked(&mut st);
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
        let mut st = self.lock();
        if let Some(Sticky(e)) = st.error {
            return Err(e);
        }
        let open = self.open_locked(&mut st);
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
    /// submitted so far. With `force`, an (possibly empty) command buffer is committed even when
    /// none is open, and it is returned.
    fn flush_locked(&self, st: &mut State, force: bool) -> (u64, Option<CommandBuffer>) {
        if force {
            self.open_locked(st);
        }
        let mut committed = None;
        if let Some(mut open) = st.open.take() {
            autoreleasepool(|| {
                self.end_encoder(&mut open);
                let value = st.committed + 1;
                let injected = self.fail_next.swap(false, Ordering::AcqRel);
                if !injected {
                    open.cb.encode_signal_event(&self.timeline, value);
                }
                for hook in COMMIT_HOOKS.read().unwrap_or_else(|e| e.into_inner()).iter() {
                    hook(&open.cb);
                }
                open.cb.commit();
                st.committed = value;
                if force {
                    committed = Some(open.cb.clone());
                }
                st.in_flight.push_back(InFlight { value, cb: open.cb, injected });
            });
        }
        self.retire_locked(st);
        (st.committed, committed)
    }

    /// Commits the open command buffer (PLAN section 3.5 flush); returns the timeline value that
    /// covers all work submitted so far.
    pub fn flush(&self) -> Result<u64, CudaRustError> {
        let mut st = self.lock();
        if let Some(Sticky(e)) = st.error {
            return Err(e);
        }
        Ok(self.flush_locked(&mut st, false).0)
    }

    /// Drops completed command buffers from the in-flight list and makes a failed one's error
    /// sticky.
    fn retire_locked(&self, st: &mut State) {
        while let Some(front) = st.in_flight.front() {
            match front.cb.status() {
                MTLCommandBufferStatus::Completed if !front.injected => {
                    st.in_flight.pop_front();
                }
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error => {
                    let front = st.in_flight.pop_front().unwrap();
                    self.fail_locked(st, &front);
                }
                _ => break,
            }
        }
    }

    fn fail_locked(&self, st: &mut State, failed: &InFlight) {
        if st.error.is_none() {
            let message = format!(
                "sp1-gpu (Metal): stream {} command buffer {} failed: {}",
                self.id,
                failed.value,
                if failed.injected {
                    "injected failure (fail_next_command_buffer)".into()
                } else {
                    command_buffer_error(&failed.cb)
                }
            );
            st.error = Some(Sticky(status::error_owned(message)));
        }
        // Waiters on other streams and the callback thread must not hang on a value that will
        // never be signaled. The timeline only grows.
        if self.timeline.signaled_value() < st.committed {
            self.timeline.set_signaled_value(st.committed);
        }
    }

    /// Looks for failed command buffers without waiting.
    pub fn poll(&self) -> Result<(), CudaRustError> {
        let mut st = self.lock();
        self.retire_locked(&mut st);
        match st.error {
            Some(Sticky(e)) => Err(e),
            None => Ok(()),
        }
    }

    /// Makes the next command buffer this stream commits behave like one the GPU failed: it is
    /// committed without its timeline signal (as a command buffer aborted before its last
    /// command would be) and reported as failed once it completes. For tests of the error path,
    /// since a real GPU fault cannot be provoked reliably (the H1b note).
    #[doc(hidden)]
    pub fn fail_next_command_buffer(&self) {
        self.fail_next.store(true, Ordering::Release);
    }

    /// Blocks until the timeline reaches `value`, or a command buffer of this stream fails.
    pub fn wait_value(&self, value: u64) -> Result<(), CudaRustError> {
        loop {
            self.sticky()?;
            if self.timeline.signaled_value() >= value
                || wait_until_signaled(&self.timeline, value, WAIT_SLICE_MS)
            {
                break;
            }
            // Still waiting after a slice: look for a failed command buffer on any stream, since
            // this stream may be waiting for another stream's timeline, which is unblocked only
            // once its failure is seen.
            for stream in live_streams() {
                let _ = stream.poll();
            }
            self.poll()?;
        }
        self.poll()
    }

    /// `cuda_stream_query`: commits the open work; `NOT_READY` until it and every host callback
    /// launched so far are done.
    pub fn query(&self) -> CudaRustError {
        let mut st = self.lock();
        if let Some(Sticky(e)) = st.error {
            return e;
        }
        let (value, _) = self.flush_locked(&mut st, false);
        if let Some(Sticky(e)) = st.error {
            return e;
        }
        if self.timeline.signaled_value() >= value
            && self.host_gate.signaled_value() >= st.callbacks
        {
            status::SUCCESS
        } else {
            status::NOT_READY
        }
    }

    /// `cuda_stream_synchronize`: commits the open work and waits for it and for every host
    /// callback launched so far.
    pub fn synchronize(&self) -> Result<(), CudaRustError> {
        let (value, callbacks) = {
            let mut st = self.lock();
            if let Some(Sticky(e)) = st.error {
                return Err(e);
            }
            (self.flush_locked(&mut st, false).0, st.callbacks)
        };
        self.wait_value(value)?;
        while self.host_gate.signaled_value() < callbacks {
            // The callback thread always signals the gate, also after a failure.
            wait_until_signaled(&self.host_gate, callbacks, WAIT_SLICE_MS);
        }
        self.sticky()
    }

    /// Records the position of the stream for an event (`cuda_event_record`): commits the open
    /// work and returns the timeline value that covers it. With `need_command_buffer` (timing
    /// events), the mark always has its own command buffer. A host callback launched since the
    /// last command buffer is covered too: a command buffer that waits for it is committed.
    pub fn record(&self, need_command_buffer: bool) -> Result<Mark, CudaRustError> {
        let mut st = self.lock();
        if let Some(Sticky(e)) = st.error {
            return Err(e);
        }
        let force = need_command_buffer || st.gate_pending;
        let (value, command_buffer) = self.flush_locked(&mut st, force);
        Ok(Mark { value, command_buffer: command_buffer.filter(|_| need_command_buffer) })
    }

    /// `cuda_stream_wait_event`: work submitted to this stream from now on waits until `event`
    /// reaches `value`. The value must belong to a command buffer that is already committed
    /// (events commit when recorded).
    pub fn wait_for_event(&self, event: &SharedEventRef, value: u64) -> Result<(), CudaRustError> {
        let mut st = self.lock();
        if let Some(Sticky(e)) = st.error {
            return Err(e);
        }
        let open = self.open_locked(&mut st);
        // Metal encodes event waits between encoders; the fence keeps the encoders after it in
        // order with the ones before.
        self.end_encoder(open);
        open.cb.encode_wait_for_event(event, value);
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
        if let Some(Sticky(e)) = st.error {
            return Err(e);
        }
        let (value, _) = self.flush_locked(&mut st, false);
        st.callbacks += 1;
        let job = HostJob { value, gate: st.callbacks, func, data };
        // Sent under the state lock, so callbacks queue in launch order.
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

    fn spawn_callback_thread(self: &Arc<Self>) -> mpsc::Sender<HostJob> {
        let (sender, receiver) = mpsc::channel::<HostJob>();
        let stream = Arc::clone(self);
        std::thread::Builder::new()
            .name(format!("sp1-metal-callbacks-{}", self.id))
            .spawn(move || {
                for job in receiver {
                    // After a failure the callback still runs (the stream's error is sticky, and
                    // cudart's futures read it through `cuda_stream_query`), so nothing waits
                    // for a callback forever.
                    let _ = stream.wait_value(job.value);
                    // SAFETY: the caller of `cuda_launch_host_function` vouches for the pair.
                    unsafe { (job.func)(job.data) };
                    stream.host_gate.set_signaled_value(job.gate);
                }
            })
            .expect("sp1-gpu (Metal): cannot spawn a callback thread");
        sender
    }

    /// `cuda_stream_destroy`: commits the open work and releases the stream. As on CUDA, work
    /// and callbacks already submitted still run; the callback thread exits after the last one.
    pub fn destroy(self: Arc<Self>) -> Result<(), CudaRustError> {
        let result = self.flush().map(|_| ());
        self.callbacks.lock().unwrap_or_else(|e| e.into_inner()).take();
        result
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
    first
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
    // SAFETY: plain messages on live objects; nil results are checked.
    unsafe {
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
    }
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
