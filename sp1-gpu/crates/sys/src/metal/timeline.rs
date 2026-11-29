//! O1 (docs/metal-port/PLAN.md Wave 6, O1): the measurement tooling for the optimisation wave.
//!
//! Two opt-in recorders, both off unless their variable is set, and both costing one cached
//! flag test per launch, commit or host wait when off (measured in `notes/O1.md`):
//!
//! - **`SP1_GPU_KERNEL_PROFILE=<file>`: per-kernel GPU time** (PLAN 3.1 "Profiling"; the CUDA
//!   and SYCL runtimes' `runtime/kernel_profile.hpp`, same file format plus a `threads` column).
//!   Apple GPUs sample counters only at stage boundaries
//!   (`MTLCounterSamplingPointAtStageBoundary`), not between dispatches, so with the profile on
//!   **every dispatch gets a compute encoder of its own** whose pass descriptor samples the GPU
//!   timestamp at the encoder's start and end into a counter sample buffer held by the command
//!   buffer's fault page (`launch.rs`). The page's samples are read when the fault words are
//!   (after the command buffer completed), so no wait is added. The encoder per dispatch costs
//!   GPU and host time of its own: the profile is for **where the GPU time goes**, never for
//!   end-to-end timings (`notes/O1.md` gives its overhead). The file is written at every
//!   [`flush`] (the server calls it after each proof) as `<file>.<n>` (cumulative since process
//!   start; `n` counts the flushes) and at exit as `<file>`.
//! - **`SP1_METAL_TIMELINE=<file>`: the CPU/GPU overlap timeline.** On one host clock
//!   (`mach_absolute_time` in ns), plus a `SystemTime` anchor to line it up with the server log:
//!   every committed command buffer's GPU start and end (`GPUStartTime`/`GPUEndTime`, read once
//!   it completed) with the shard task of the thread that committed it; every counted host wait
//!   (`SP1_METAL_PROFILE`'s, with its kind, thread, stage and shard task) and the waits the
//!   counters leave out (E-W1b-6: the in-flight back-pressure wait of `Stream::lock_open`, the
//!   wait of `Stream::destroy`, and `Stream::settle`'s command buffer waits outside a counted
//!   wait); every stage change ([`super::launch::profile::set_stage`], with its task); the marks
//!   the prover sets (shard and proof boundaries, [`mark`]); and the allocator's buffer creations
//!   and releases. With the kernel profile on as well, every dispatch's GPU interval is written
//!   too, with the first bytes of its `Params` struct (hex) for the analysis's bytes-moved
//!   models. Events are appended to `<file>` at every [`flush`] and at exit.
//!   `sp1-gpu/tools/metal/o1/timeline.py` turns it into GPU busy and idle time per proof, per
//!   shard kind and per stage, attributes each GPU idle gap to the host wait that drained the
//!   GPU (or to host work when no wait did), and splits the time two shards were in flight by
//!   shard task.
//!
//! **Shard tasks (E-W2-4).** `profile::set_stage` is process-wide; the shard prover enters a
//! per-shard [`super::launch::profile::Task`] on every thread that runs a piece of the shard,
//! so with two shards in flight each wait, stage change and command buffer carries its own
//! shard's stage and id (task 0: a thread outside any shard, which keeps the process-wide
//! stage). With `SP1_METAL_PROFILE=1` the per-stage counters use the task's stage the same way.
//!
//! When both are off, no task is created and the `SP1_METAL_PROFILE` counters are unchanged.

use std::cell::Cell;
use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use metal::foreign_types::ForeignTypeRef;
use metal::objc::runtime::{Object, Sel};
use metal::objc::Message;
use metal::{
    CommandBuffer, CommandBufferRef, ComputePassDescriptor, ComputePassDescriptorRef,
    CounterSampleBuffer, CounterSampleBufferDescriptor, MTLCommandBufferStatus,
    MTLCounterSamplingPoint, MTLDispatchType, MTLStorageMode, NSRange,
};

/// Turns the per-kernel GPU time profile on: the output file.
pub const KERNEL_PROFILE_ENV: &str = "SP1_GPU_KERNEL_PROFILE";

/// Turns the CPU/GPU timeline on: the output file.
pub const TIMELINE_ENV: &str = "SP1_METAL_TIMELINE";

// ---------------------------------------------------------------------------------------------
// The host clock
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Default)]
struct MachTimebase {
    numer: u32,
    denom: u32,
}

extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut MachTimebase) -> i32;
}

fn timebase() -> (u64, u64) {
    static TB: OnceLock<(u64, u64)> = OnceLock::new();
    *TB.get_or_init(|| {
        let mut tb = MachTimebase::default();
        // SAFETY: libSystem's mach_timebase_info with a valid out pointer.
        let rc = unsafe { mach_timebase_info(&mut tb) };
        if rc != 0 || tb.denom == 0 {
            (1, 1)
        } else {
            (u64::from(tb.numer), u64::from(tb.denom))
        }
    })
}

/// The host clock of the timeline: `mach_absolute_time` in nanoseconds (the clock of
/// `GPUStartTime`/`GPUEndTime`, which are in seconds).
pub fn now_ns() -> u64 {
    let (n, d) = timebase();
    // SAFETY: libSystem's mach_absolute_time.
    let t = unsafe { mach_absolute_time() };
    (u128::from(t) * u128::from(n) / u128::from(d)) as u64
}

fn unix_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

// ---------------------------------------------------------------------------------------------
// Switches
// ---------------------------------------------------------------------------------------------

fn path_from_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

/// The kernel profile's output file, when `SP1_GPU_KERNEL_PROFILE` is set. Read once.
pub fn kernel_profile_path() -> Option<&'static str> {
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    PATH.get_or_init(|| {
        let p = path_from_env(KERNEL_PROFILE_ENV);
        if p.is_some() {
            register_writers();
        }
        p
    })
    .as_deref()
}

/// True when the per-kernel profile is on (one cached test).
#[inline]
pub fn kernel_profile_enabled() -> bool {
    kernel_profile_path().is_some()
}

/// The timeline's output file, when `SP1_METAL_TIMELINE` is set. Read once.
pub fn timeline_path() -> Option<&'static str> {
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    PATH.get_or_init(|| {
        let p = path_from_env(TIMELINE_ENV);
        if p.is_some() {
            register_writers();
            let mut ev = events();
            ev.anchor();
        }
        p
    })
    .as_deref()
}

/// True when the timeline is on (one cached test).
#[inline]
pub fn timeline_enabled() -> bool {
    timeline_path().is_some()
}

extern "C" fn write_at_exit() {
    flush_final();
}

extern "C" {
    fn atexit(f: extern "C" fn()) -> i32;
}

fn register_writers() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        super::info::add_profile_flush_hook(flush);
        // SAFETY: libSystem's atexit with a plain function.
        unsafe { atexit(write_at_exit) };
    });
}

// ---------------------------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------------------------

static NEXT_THREAD: AtomicU32 = AtomicU32::new(1);

thread_local! {
    static THREAD: Cell<u32> = const { Cell::new(0) };
}

/// A small id for the calling thread (its name is written once with the first event).
fn thread_id() -> u32 {
    THREAD.with(|t| {
        let id = t.get();
        if id != 0 {
            return id;
        }
        let id = NEXT_THREAD.fetch_add(1, Ordering::Relaxed);
        t.set(id);
        let name = std::thread::current().name().unwrap_or("").replace(['\t', '\n'], " ");
        events().push(format_args!("T\t{id}\t{name}"));
        id
    })
}

// ---------------------------------------------------------------------------------------------
// Timeline events
// ---------------------------------------------------------------------------------------------

struct Events {
    /// Lines not written yet.
    text: String,
    lines: u64,
}

static EVENTS: Mutex<Events> = Mutex::new(Events { text: String::new(), lines: 0 });

fn events() -> std::sync::MutexGuard<'static, Events> {
    EVENTS.lock().unwrap_or_else(|e| e.into_inner())
}

impl Events {
    fn push(&mut self, line: std::fmt::Arguments<'_>) {
        let _ = self.text.write_fmt(line);
        self.text.push('\n');
        self.lines += 1;
    }

    /// The clock anchor: `SystemTime` (Unix ns) and the host clock, taken together.
    fn anchor(&mut self) {
        let host = now_ns();
        let unix = unix_ns();
        self.push(format_args!("A\t{unix}\t{host}"));
    }
}

fn clean(s: &str) -> String {
    s.replace(['\t', '\n'], " ")
}

/// A stage change (called by `profile::set_stage` when the timeline is on) on a thread inside
/// shard task `task` (0: none, the process-wide stage).
pub fn stage(name: &str, task: u64) {
    let tid = thread_id();
    let t = now_ns();
    let name = clean(name);
    events().push(format_args!("S\t{tid}\t{t}\t{name}\t{task}"));
}

/// A mark set by the prover (shard and proof boundaries); a no-op when the timeline is off.
pub fn mark(text: &str) {
    if !timeline_enabled() {
        return;
    }
    let tid = thread_id();
    let t = now_ns();
    let text = clean(text);
    events().push(format_args!("M\t{tid}\t{t}\t{text}"));
}

/// A host wait from `start_ns` to now (called by `profile::HostWait` for every counted wait), with
/// the calling thread's stage and shard task (`profile::current_stage`).
pub fn wait(kind: &str, start_ns: u64) {
    let tid = thread_id();
    let end = now_ns();
    let (stage, task) = super::launch::profile::current_stage();
    events().push(format_args!("W\t{tid}\t{kind}\t{start_ns}\t{end}\t{}\t{task}", clean(&stage)));
}

/// A host wait the `SP1_METAL_PROFILE` counters leave out (E-W1b-6: the in-flight back-pressure
/// wait of `Stream::lock_open`, the wait of `Stream::destroy`, the command buffer waits of
/// `Stream::settle`), from `start_ns` to now. Recorded only outside a counted wait, which
/// already covers it; a no-op for `start_ns` 0 (the timeline off).
pub fn uncounted_wait(kind: &str, start_ns: u64) {
    if start_ns != 0 && !super::launch::profile::in_host_wait() {
        wait(kind, start_ns);
    }
}

/// The start of a possible uncounted wait: now, or 0 when the timeline is off.
#[inline]
pub fn wait_start() -> u64 {
    if timeline_enabled() {
        now_ns()
    } else {
        0
    }
}

/// A buffer creation (`kind` "N": one `newBufferWithLength`), release ("R": `count` buffers
/// dropped after the allocator's drain) of `bytes` bytes, or residency set commit ("Z"), from
/// `start_ns` to now (called by the allocator and the residency layer when the timeline is on).
pub fn buffer_event(kind: &str, bytes: u64, count: u64, start_ns: u64) {
    let tid = thread_id();
    let end = now_ns();
    events().push(format_args!("{kind}\t{tid}\t{start_ns}\t{end}\t{bytes}\t{count}"));
}

// ---------------------------------------------------------------------------------------------
// Command buffers (the GPU side of the timeline)
// ---------------------------------------------------------------------------------------------

struct Committed {
    cb: CommandBuffer,
    stream: u64,
    commit_ns: u64,
    /// The shard task of the committing thread (0: none).
    task: u64,
}

// SAFETY: Metal command buffers may be used from any thread; only their status and times are
// read here.
unsafe impl Send for Committed {}

static COMMITTED: Mutex<Vec<Committed>> = Mutex::new(Vec::new());

fn cf_time(cb: &CommandBufferRef, name: &str) -> f64 {
    let sel = Sel::register(name);
    // SAFETY: a live MTLCommandBuffer; GPUStartTime/GPUEndTime return a CFTimeInterval.
    unsafe {
        let obj = &*(cb.as_ptr() as *const Object);
        obj.send_message::<(), f64>(sel, ()).unwrap_or(0.0)
    }
}

/// Stream `stream` is about to commit `cb` (called by `Stream::flush_locked` when the timeline is
/// on). Completed command buffers seen so far are written out.
pub fn committed(cb: &CommandBufferRef, stream: u64) {
    let commit_ns = now_ns();
    let task = super::launch::profile::current_task();
    let mut list = COMMITTED.lock().unwrap_or_else(|e| e.into_inner());
    harvest(&mut list);
    list.push(Committed { cb: cb.to_owned(), stream, commit_ns, task });
}

/// Writes the completed command buffers of `list` as `C` events and drops them.
fn harvest(list: &mut Vec<Committed>) {
    let mut done = Vec::new();
    list.retain(|c| {
        let finished = matches!(
            c.cb.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        );
        if finished {
            let start = (cf_time(&c.cb, "GPUStartTime") * 1e9) as u64;
            let end = (cf_time(&c.cb, "GPUEndTime") * 1e9) as u64;
            done.push((c.stream, c.commit_ns, start, end, c.task));
        }
        !finished
    });
    if done.is_empty() {
        return;
    }
    let mut ev = events();
    for (stream, commit, start, end, task) in done {
        ev.push(format_args!("C\t{stream}\t{commit}\t{start}\t{end}\t{task}"));
    }
}

// ---------------------------------------------------------------------------------------------
// The kernel profile
// ---------------------------------------------------------------------------------------------

/// Per kernel name: total GPU ns, launches, min and max ns, threads launched.
#[derive(Clone, Copy, Default)]
struct Row {
    ns: u64,
    count: u64,
    min_ns: u64,
    max_ns: u64,
    threads: u64,
}

struct Totals {
    rows: Vec<(&'static str, Row)>,
    /// Calibration of the GPU timestamp clock: the first and the latest (cpu ns, gpu ticks).
    first: Option<(u64, u64)>,
    latest: Option<(u64, u64)>,
    latest_at: u64,
    /// Dispatches whose samples were missing or out of order (not counted).
    dropped: u64,
    /// Of those, the dispatches of command buffers that got no sample buffer at all (Metal
    /// refused one), and how many such command buffers.
    unsampled: u64,
    unsampled_pages: u64,
    /// Flushes written so far.
    flushes: u64,
}

static TOTALS: Mutex<Totals> = Mutex::new(Totals {
    rows: Vec::new(),
    first: None,
    latest: None,
    latest_at: 0,
    dropped: 0,
    unsampled: 0,
    unsampled_pages: 0,
    flushes: 0,
});

fn totals() -> std::sync::MutexGuard<'static, Totals> {
    TOTALS.lock().unwrap_or_else(|e| e.into_inner())
}

/// `MTLCounterErrorValue`: a sample the GPU did not write.
const COUNTER_ERROR: u64 = u64::MAX;

impl Totals {
    /// Samples (cpu, gpu) timestamps at most every 50 ms, for the GPU-to-host clock conversion.
    fn calibrate(&mut self) {
        let now = now_ns();
        if self.latest.is_some() && now.saturating_sub(self.latest_at) < 50_000_000 {
            return;
        }
        let (mut cpu, mut gpu) = (0u64, 0u64);
        super::stream::device().sample_timestamps(&mut cpu, &mut gpu);
        if self.first.is_none() {
            self.first = Some((cpu, gpu));
        }
        self.latest = Some((cpu, gpu));
        self.latest_at = now;
    }

    /// GPU ticks per ns (1.0 until two calibration points far enough apart exist).
    fn ticks_per_ns(&self) -> f64 {
        match (self.first, self.latest) {
            (Some((c0, g0)), Some((c1, g1))) if c1 > c0 + 10_000_000 && g1 > g0 => {
                (g1 - g0) as f64 / (c1 - c0) as f64
            }
            _ => 1.0,
        }
    }

    /// A GPU timestamp on the host clock (ns).
    fn host_ns(&self, gpu: u64, ticks_per_ns: f64) -> u64 {
        match self.latest {
            Some((c, g)) => (c as f64 + (gpu as f64 - g as f64) / ticks_per_ns) as u64,
            None => gpu,
        }
    }

    fn add(&mut self, name: &'static str, ns: u64, threads: u64) {
        let row = match self.rows.iter_mut().find(|(n, _)| std::ptr::eq(*n, name) || *n == name) {
            Some((_, r)) => r,
            None => {
                self.rows.push((name, Row::default()));
                &mut self.rows.last_mut().unwrap().1
            }
        };
        if row.count == 0 || ns < row.min_ns {
            row.min_ns = ns;
        }
        row.max_ns = row.max_ns.max(ns);
        row.count += 1;
        row.ns += ns;
        row.threads += threads;
    }
}

/// The most dispatches one command buffer's sample buffer holds: Metal accepts a counter sample
/// buffer of at most 32768 bytes, 4096 timestamps (`SP1_METAL_DISPATCHES_PER_CB`'s default,
/// 2048, is exactly this). With a larger cap the dispatches past it are not timed, and counted
/// as dispatches without valid samples.
pub(crate) const MAX_SAMPLED_DISPATCHES: usize = 2048;

/// The counter sample buffer of one command buffer: two timestamps for each of its first
/// `min(dispatches, MAX_SAMPLED_DISPATCHES)` dispatches, with that count. `None` when the device
/// cannot sample at stage boundaries, has no timestamp counter set, or Metal refuses the buffer
/// (too many alive at once: "Cannot allocate sample buffer"): the command buffer's dispatches
/// are then counted in the report as dispatches without valid samples, and the first such
/// failure is written to stderr.
pub(crate) fn new_sample_buffer(dispatches: usize) -> Option<(CounterSampleBuffer, usize)> {
    let slots = dispatches.min(MAX_SAMPLED_DISPATCHES);
    let device = super::stream::device();
    let made = if !device.supports_counter_sampling(MTLCounterSamplingPoint::AtStageBoundary) {
        Err("the device cannot sample counters at stage boundaries".to_string())
    } else {
        let sets = device.counter_sets();
        match sets.iter().find(|s| s.name() == "timestamp") {
            None => Err("the device has no timestamp counter set".to_string()),
            Some(set) => {
                let desc = CounterSampleBufferDescriptor::new();
                desc.set_counter_set(set);
                desc.set_storage_mode(MTLStorageMode::Shared);
                desc.set_sample_count((2 * slots) as u64);
                device.new_counter_sample_buffer_with_descriptor(&desc)
            }
        }
    };
    match made {
        Ok(b) => Some((b, slots)),
        Err(e) => {
            let mut t = totals();
            t.unsampled_pages += 1;
            if t.unsampled_pages == 1 {
                eprintln!(
                    "sp1-gpu (Metal): {KERNEL_PROFILE_ENV}: no counter sample buffer ({e}); the \
                     dispatches of such command buffers are not timed (counted in the report)"
                );
            }
            None
        }
    }
}

/// `count` dispatches of a command buffer that got no sample buffer ([`new_sample_buffer`]
/// returned `None`): counted as dispatches without valid samples.
pub(crate) fn add_unsampled(count: usize) {
    if count > 0 {
        let mut t = totals();
        t.dropped += count as u64;
        t.unsampled += count as u64;
    }
}

/// A serial compute pass that samples the GPU timestamp into `samples` at indices `2 * slot` (its
/// start) and `2 * slot + 1` (its end).
pub(crate) fn sampled_pass(samples: &CounterSampleBuffer, slot: usize) -> ComputePassDescriptor {
    let desc = ComputePassDescriptor::new().to_owned();
    set_serial(&desc);
    let att = desc.sample_buffer_attachments().object_at(0).expect("attachment 0");
    att.set_sample_buffer(samples);
    att.set_start_of_encoder_sample_index((2 * slot) as u64);
    att.set_end_of_encoder_sample_index((2 * slot + 1) as u64);
    desc
}

fn set_serial(desc: &ComputePassDescriptorRef) {
    let sel = Sel::register("setDispatchType:");
    // SAFETY: a live MTLComputePassDescriptor; `dispatchType` is an NSUInteger enum.
    unsafe {
        let obj = &*(desc.as_ptr() as *const Object);
        let _: () = obj.send_message(sel, (MTLDispatchType::Serial,)).expect("setDispatchType:");
    }
}

/// The first `count` samples of `samples` (`resolveCounterRange:`, which metal-rs 0.29 does not
/// wrap); empty when Metal returns nil.
fn resolve(samples: &CounterSampleBuffer, count: usize) -> Vec<u64> {
    metal::objc::rc::autoreleasepool(|| {
        // SAFETY: a live MTLCounterSampleBuffer; `resolveCounterRange:` returns an autoreleased
        // NSData (or nil) whose `bytes` hold `length` bytes of u64 timestamps.
        unsafe {
            let obj = &*(samples.as_ptr() as *const Object);
            let range = NSRange::new(0, count as u64);
            let data: *mut Object = obj
                .send_message(Sel::register("resolveCounterRange:"), (range,))
                .unwrap_or(std::ptr::null_mut());
            if data.is_null() {
                return Vec::new();
            }
            let bytes: *const u64 =
                (*data).send_message(Sel::register("bytes"), ()).unwrap_or(std::ptr::null());
            let len: u64 = (*data).send_message(Sel::register("length"), ()).unwrap_or(0);
            if bytes.is_null() {
                return Vec::new();
            }
            std::slice::from_raw_parts(bytes, (len as usize / 8).min(count)).to_vec()
        }
    })
}

/// What the kernel profile keeps of one launch: its thread count and the first
/// [`Launch::PARAM_BYTES`] bytes of its `Params` struct (written with its `D` event, so the
/// analysis can derive the bytes a launch moved from its sizes).
pub(crate) struct Launch {
    threads: u64,
    params: Vec<u8>,
}

impl Launch {
    pub(crate) const PARAM_BYTES: usize = 96;

    pub(crate) fn new(threads: u64, params: &[u8]) -> Self {
        Self { threads, params: params[..params.len().min(Self::PARAM_BYTES)].to_vec() }
    }
}

/// The dispatches of one completed command buffer: `names[i]` ran as `launches[i]` and was
/// sampled at `2 i`, `2 i + 1` in `samples`. Adds them to the totals and, with the timeline on,
/// writes each dispatch's interval (and its parameter bytes, in hex) as a `D` event.
pub(crate) fn add_dispatches(
    samples: &CounterSampleBuffer,
    slots: usize,
    names: &[&'static str],
    launches: &[Launch],
) {
    if names.is_empty() {
        return;
    }
    // Dispatches past the sample buffer's slots were not sampled (and are counted dropped).
    let n = names.len().min(slots);
    let data = resolve(samples, 2 * n);
    let mut t = totals();
    t.calibrate();
    let tpn = t.ticks_per_ns();
    let timeline = timeline_enabled();
    let mut lines = Vec::new();
    for (i, &name) in names.iter().enumerate() {
        let (Some(&a), Some(&b)) = (data.get(2 * i), data.get(2 * i + 1)) else {
            t.dropped += 1;
            continue;
        };
        if a == COUNTER_ERROR || b == COUNTER_ERROR || a == 0 || b < a {
            t.dropped += 1;
            continue;
        }
        let ns = ((b - a) as f64 / tpn) as u64;
        let launch = launches.get(i);
        t.add(name, ns, launch.map_or(0, |l| l.threads));
        if timeline {
            let mut hex = String::new();
            for byte in launch.map_or(&[][..], |l| &l.params[..]) {
                let _ = write!(hex, "{byte:02x}");
            }
            lines.push((t.host_ns(a, tpn), t.host_ns(b, tpn), name, hex));
        }
    }
    drop(t);
    if !lines.is_empty() {
        let mut ev = events();
        for (a, b, name, hex) in lines {
            ev.push(format_args!("D\t{a}\t{b}\t{name}\t{hex}"));
        }
    }
}

fn kernel_report() -> String {
    let t = totals();
    let mut rows = t.rows.clone();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1.ns));
    let all: u64 = rows.iter().map(|r| r.1.ns).sum();
    let mut out = String::new();
    let _ = writeln!(out, "# total GPU ms {:.1} (summed over streams)", all as f64 / 1e6);
    let _ = writeln!(
        out,
        "# Metal: one compute encoder per dispatch, sampled at its start and end \
         (MTLCounterSamplingPointAtStageBoundary); {} dispatches without valid samples \
         ({} of them in {} command buffers that got no sample buffer); GPU ticks per ns {:.6}",
        t.dropped,
        t.unsampled,
        t.unsampled_pages,
        t.ticks_per_ns()
    );
    let _ = writeln!(
        out,
        "# {:>12} {:>10} {:>10} {:>6} {:>10} {:>10} {:>14}  name",
        "total_ms", "count", "mean_us", "pct", "min_us", "max_us", "threads"
    );
    for (name, r) in rows {
        let _ = writeln!(
            out,
            "{:14.2} {:10} {:10.1} {:5.1}% {:10.1} {:10.1} {:14}  {name}",
            r.ns as f64 / 1e6,
            r.count,
            r.ns as f64 / r.count.max(1) as f64 / 1e3,
            if all > 0 { 100.0 * r.ns as f64 / all as f64 } else { 0.0 },
            r.min_ns as f64 / 1e3,
            r.max_ns as f64 / 1e3,
            r.threads
        );
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------------------------

/// Writes what is on: the kernel profile as `<file>.<n>` (cumulative) and the timeline's new
/// events appended to its file. The flush hook of `sp1_profile_flush` (the server calls it after
/// every proof).
pub fn flush() {
    write_out(false);
}

fn flush_final() {
    write_out(true);
}

fn write_out(last: bool) {
    if kernel_profile_enabled() || timeline_enabled() {
        // The fault pages of completed command buffers hold the kernel samples.
        super::launch::check_faults();
    }
    if let Some(path) = kernel_profile_path() {
        let report = kernel_report();
        let n = {
            let mut t = totals();
            t.flushes += 1;
            t.flushes
        };
        let target = if last { path.to_string() } else { format!("{path}.{n}") };
        if let Err(e) = std::fs::write(&target, report) {
            eprintln!("sp1-gpu (Metal): {KERNEL_PROFILE_ENV}: cannot write {target}: {e}");
        }
    }
    if let Some(path) = timeline_path() {
        harvest(&mut COMMITTED.lock().unwrap_or_else(|e| e.into_inner()));
        let text = {
            let mut ev = events();
            ev.anchor();
            std::mem::take(&mut ev.text)
        };
        let res = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(text.as_bytes()));
        if let Err(e) = res {
            eprintln!("sp1-gpu (Metal): {TIMELINE_ENV}: cannot write {path}: {e}");
        }
    }
}

/// The kernel profile's rows (name, total ns, launches, threads), for tests.
#[doc(hidden)]
pub fn kernel_rows() -> Vec<(&'static str, u64, u64, u64)> {
    super::launch::check_faults();
    totals().rows.iter().map(|(n, r)| (*n, r.ns, r.count, r.threads)).collect()
}

/// The kernel profile's dispatches without valid samples, and those of them in command buffers
/// that got no sample buffer, for tests.
#[doc(hidden)]
pub fn kernel_dropped() -> (u64, u64) {
    super::launch::check_faults();
    let t = totals();
    (t.dropped, t.unsampled)
}

/// Timeline lines not yet written, for tests (does not consume them).
#[doc(hidden)]
pub fn pending_timeline_text() -> String {
    harvest(&mut COMMITTED.lock().unwrap_or_else(|e| e.into_inner()));
    events().text.clone()
}

/// Counts events, for tests.
#[doc(hidden)]
pub fn timeline_lines() -> u64 {
    events().lines
}
