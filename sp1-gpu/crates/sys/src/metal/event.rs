//! Events on Metal (H1b; PLAN section 3.1 "Events").
//!
//! An event records a position on a stream: the stream and the value its timeline
//! `MTLSharedEvent` reaches once the work submitted before the record is done (see
//! `stream.rs`). Recording commits the stream's open command buffer, so a later
//! `cuda_stream_wait_event` on any stream waits only for a command buffer that is already
//! committed.
//!
//! As on CUDA:
//! - an event that was never recorded is complete: query succeeds, synchronize returns at once
//!   and a stream waiting for it does not wait;
//! - a wait uses the most recent record at the time of the wait call;
//! - destroying an event whose work is still running is allowed;
//! - a failure on the recording stream is the device's error, so the waiting stream reports it
//!   too (`stream.rs`, "Errors").
//!
//! Timing events (`cuda_event_create_timing`) record into a command buffer of their own, and the
//! elapsed time is the difference of the two command buffers' `GPUEndTime`. That is the time at
//! which the GPU reached each record (profiling only; CUDA's `cudaEventElapsedTime` has a
//! resolution of about half a microsecond, this one that of the GPU timestamps).

use std::sync::{Arc, Mutex, MutexGuard};

use metal::CommandBuffer;

use super::stream::{gpu_end_time, poll_all_now_and_then, stream_from_handle, Stream};
use super::{launch, status};
use crate::runtime::{CudaEventHandle, CudaRustError, CudaStreamHandle};

/// Where an event was last recorded.
#[derive(Clone)]
struct Recorded {
    stream: Arc<Stream>,
    value: u64,
    /// The command buffer that signals `value` (timing events only).
    command_buffer: Option<CommandBuffer>,
}

/// One CUDA event.
pub struct Event {
    timing: bool,
    recorded: Mutex<Option<Recorded>>,
}

impl Event {
    pub fn new(timing: bool) -> Self {
        Self { timing, recorded: Mutex::new(None) }
    }

    pub fn is_timing(&self) -> bool {
        self.timing
    }

    fn lock(&self) -> MutexGuard<'_, Option<Recorded>> {
        self.recorded.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn last(&self) -> Option<Recorded> {
        self.lock().clone()
    }

    /// `cuda_event_record`.
    pub fn record(&self, stream: &Arc<Stream>) -> Result<(), CudaRustError> {
        let mark = stream.record(self.timing)?;
        *self.lock() = Some(Recorded {
            stream: Arc::clone(stream),
            value: mark.value,
            command_buffer: mark.command_buffer,
        });
        Ok(())
    }

    /// `cuda_event_query`: `NOT_READY` until the recorded work is done.
    pub fn query(&self) -> CudaRustError {
        let Some(r) = self.last() else { return status::SUCCESS };
        if let Err(e) = r.stream.poll() {
            return e;
        }
        if r.stream.completed_value() < r.value {
            // As for a stream query: a failure the recording stream waits for is reported.
            poll_all_now_and_then();
            return match r.stream.poll() {
                Ok(()) => status::NOT_READY,
                Err(e) => e,
            };
        }
        r.stream.settle(r.value);
        // H1c: the fault words of the kernels that completed become the device error.
        launch::check_faults();
        status::from_result(r.stream.poll())
    }

    /// `cuda_event_synchronize`.
    pub fn synchronize(&self) -> Result<(), CudaRustError> {
        let Some(r) = self.last() else { return Ok(()) };
        // H1c: a host wait for the `SP1_METAL_PROFILE` counters, and the fault words checked
        // once it is over.
        let _wait = launch::profile::HostWait::start(launch::profile::WaitKind::EventSync);
        r.stream.wait_value(r.value)?;
        launch::check_faults();
        r.stream.poll()
    }

    /// `cuda_stream_wait_event`: later work on `stream` waits for this event's last record.
    /// A failure of the recording stream (or any other) is returned here, and makes the waiter
    /// fail too: the error is the device's.
    pub fn make_wait(&self, stream: &Stream) -> Result<(), CudaRustError> {
        let Some(r) = self.last() else { return Ok(()) };
        r.stream.poll()?;
        stream.wait_for_event(&r.stream, r.value)
    }

    /// `cuda_event_elapsed_time`, in milliseconds.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32, CudaRustError> {
        if !start.timing || !end.timing {
            return Err(status::error(
                "sp1-gpu (Metal): cuda_event_elapsed_time: an event was created without timing",
            ));
        }
        let (Some(s), Some(e)) = (start.last(), end.last()) else {
            return Err(status::error(
                "sp1-gpu (Metal): cuda_event_elapsed_time: an event has not been recorded",
            ));
        };
        for r in [&s, &e] {
            r.stream.poll()?;
            if r.stream.completed_value() < r.value {
                return Err(status::NOT_READY);
            }
        }
        let (Some(cs), Some(ce)) = (&s.command_buffer, &e.command_buffer) else {
            unreachable!("timing events always record into their own command buffer")
        };
        // The timeline is signaled as a command buffer's last command, a moment before Metal
        // fills in its timestamps.
        cs.wait_until_completed();
        ce.wait_until_completed();
        Ok(((gpu_end_time(ce) - gpu_end_time(cs)) * 1e3) as f32)
    }
}

// ---- C ABI (sys/src/runtime.rs) -------------------------------------------------------------

fn create(event: *mut CudaEventHandle, timing: bool) -> CudaRustError {
    if event.is_null() {
        return status::error("sp1-gpu (Metal): cuda_event_create: null output pointer");
    }
    let handle = CudaEventHandle(Box::into_raw(Box::new(Event::new(timing))).cast());
    // SAFETY: the caller passes a writable handle slot.
    unsafe { event.write(handle) };
    status::SUCCESS
}

/// The event behind a handle.
///
/// # Safety
/// `handle` came from `cuda_event_create(_timing)` and has not been destroyed.
pub unsafe fn event_from_handle<'a>(handle: CudaEventHandle) -> Option<&'a Event> {
    // SAFETY: see the contract above.
    unsafe { (handle.0 as *const Event).as_ref() }
}

fn null_event() -> CudaRustError {
    status::error("sp1-gpu (Metal): null event handle")
}

/// Creates an event without timing.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_event_create(event: *mut CudaEventHandle) -> CudaRustError {
    create(event, false)
}

/// Creates an event with timing.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_event_create_timing(event: *mut CudaEventHandle) -> CudaRustError {
    create(event, true)
}

/// Destroys an event (allowed while its work is pending).
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_event_destroy(event: CudaEventHandle) -> CudaRustError {
    if event.0.is_null() {
        return null_event();
    }
    // SAFETY: the handle came from `cuda_event_create(_timing)` and is destroyed once.
    drop(unsafe { Box::from_raw(event.0 as *mut Event) });
    status::SUCCESS
}

/// Records an event at the current position of a stream.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_event_record(
    event: CudaEventHandle,
    stream: CudaStreamHandle,
) -> CudaRustError {
    // SAFETY: the caller passes live handles.
    let Some(event) = (unsafe { event_from_handle(event) }) else { return null_event() };
    let stream = unsafe { stream_from_handle(stream) };
    status::from_result(event.record(&stream))
}

/// Waits for an event's recorded work.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_event_synchronize(event: CudaEventHandle) -> CudaRustError {
    // SAFETY: the caller passes a live handle.
    let Some(event) = (unsafe { event_from_handle(event) }) else { return null_event() };
    status::from_result(event.synchronize())
}

/// `CUDA_SUCCESS_CSL` when an event's recorded work is done, else not ready.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_event_query(event: CudaEventHandle) -> CudaRustError {
    // SAFETY: the caller passes a live handle.
    let Some(event) = (unsafe { event_from_handle(event) }) else { return null_event() };
    event.query()
}

/// Milliseconds between two recorded timing events.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_event_elapsed_time(
    ms: *mut f32,
    start: CudaEventHandle,
    end: CudaEventHandle,
) -> CudaRustError {
    if ms.is_null() {
        return status::error("sp1-gpu (Metal): cuda_event_elapsed_time: null output pointer");
    }
    // SAFETY: the caller passes live handles.
    let (Some(start), Some(end)) =
        (unsafe { event_from_handle(start) }, unsafe { event_from_handle(end) })
    else {
        return null_event();
    };
    match Event::elapsed_ms(start, end) {
        Ok(value) => {
            // SAFETY: checked non-null; the caller passes a writable float.
            unsafe { ms.write(value) };
            status::SUCCESS
        }
        Err(e) => e,
    }
}

/// Makes later work on a stream wait for an event's last record.
///
/// # Safety
/// Pointer arguments are null or valid for the access; stream and event handles are null
/// (where allowed) or live handles from the matching create call.
#[no_mangle]
pub unsafe extern "C" fn cuda_stream_wait_event(
    stream: CudaStreamHandle,
    event: CudaEventHandle,
) -> CudaRustError {
    // SAFETY: the caller passes live handles.
    let Some(event) = (unsafe { event_from_handle(event) }) else { return null_event() };
    let stream = unsafe { stream_from_handle(stream) };
    status::from_result(event.make_wait(&stream))
}
