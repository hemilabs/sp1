//! Metal (docs/metal-port/PLAN.md E-W6b-16, W7 item IT1): an idle server trims its memory.
//!
//! An idle Metal server kept 11.2-11.3 GiB of `phys_footprint` after every key was destroyed
//! (BASELINES-SP1.md "Wave 6b gate"): the allocator's cached blocks and arena chunks and the
//! provers' pinned trace buffers, kept so that the next proof does not allocate them again. Once
//! no request has been in flight for [`IDLE_TRIM_ENV`] seconds (default
//! [`DEFAULT_IDLE_TRIM`]), or for [`KEYLESS_GRACE`] after the last proving key is gone (destroyed,
//! or its connection closed), the server releases them (`sp1_gpu_prover::metal_idle::trim`). The
//! prover, its keys and its device caches stay. Before the next proof the server creates the
//! released blocks and chunks again, the same sizes (`metal_idle::refill`), so that the proof
//! starts from a warm proof's pool and reaches the same peak: a proof that refilled the empty cache
//! itself kept another mix of size classes and held about 0.5 GiB more at the 16 GiB budget with
//! the arena off (notes/IT1.md, review round 1).
//!
//! Never while a request is in flight: a request that arrives during a trim waits for it to end
//! before it runs ([`IdleTrim::begin`]). A busy worker never trims between back-to-back proofs:
//! each request restarts the idle clock, and the worker's scoring loop leaves well under a second
//! between them (V8), far below the default; a value under [`MIN_IDLE_TRIM`] is raised to it, so
//! that a small setting cannot trim between the proofs of a busy worker (each trim costs the next
//! proof about 0.1-0.2 s). `SP1_METAL_IDLE_TRIM_SECS=0` (or `off`) turns the trim off. Compiled
//! for macOS; the server starts it on the Metal backend only.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The idle time, in seconds, after which the server trims (`0` or `off`: never).
pub(crate) const IDLE_TRIM_ENV: &str = "SP1_METAL_IDLE_TRIM_SECS";

/// The idle time after which a server that still holds proving keys trims. Long against the gaps
/// of a busy worker (under 1 s between the proofs of a scoring run, V8), short against the time a
/// worker waits for its next job, so that an idle worker that shares the Mac (RISC Zero proofs,
/// the user's apps) holds less.
pub(crate) const DEFAULT_IDLE_TRIM: Duration = Duration::from_secs(30);

/// The smallest idle time [`IDLE_TRIM_ENV`] can set (a smaller value is raised to it).
pub(crate) const MIN_IDLE_TRIM: Duration = Duration::from_secs(5);

/// The idle time after which a server with no proving key left trims (at most the configured idle
/// time): a client that destroys its key and sets up the next at once does not see a trim between.
pub(crate) const KEYLESS_GRACE: Duration = Duration::from_secs(1);

/// How often the trimmer looks at the server's activity.
const POLL: Duration = Duration::from_millis(250);

/// For its log line, the trimmer reads `phys_footprint` again every [`FOOTPRINT_POLL`] and
/// reports the reading [`FOOTPRINT_SETTLE`] after the trim; it stops early when a request arrives
/// (a later figure would include that request's memory) and says so. Released pages leave the
/// footprint in steps, with plateaus of up to about 1 s between them (notes/IT1.md), so it does not
/// stop at the first steady pair of readings. The line is a diagnostic: the 10 Hz sampler
/// (`SP1_METAL_MEM_SAMPLE_MS`) is the measurement.
const FOOTPRINT_POLL: Duration = Duration::from_millis(250);
const FOOTPRINT_SETTLE: Duration = Duration::from_secs(3);

/// The idle time [`IDLE_TRIM_ENV`] asks for: [`DEFAULT_IDLE_TRIM`] when unset or empty, `None`
/// (no trim) for `0`, `off` or a value that is not a number of seconds, at least
/// [`MIN_IDLE_TRIM`] otherwise.
pub(crate) fn idle_trim_after(value: Option<&str>) -> Option<Duration> {
    let value = value.map(str::trim).filter(|v| !v.is_empty());
    let Some(value) = value else { return Some(DEFAULT_IDLE_TRIM) };
    let secs: f64 = value.parse().ok()?;
    (secs.is_finite() && secs > 0.0).then(|| Duration::from_secs_f64(secs).max(MIN_IDLE_TRIM))
}

/// The server's activity, as the trimmer sees it.
#[derive(Clone, Copy, Debug)]
struct Activity {
    /// Requests being handled now, on every connection.
    in_flight: usize,
    /// Proving keys held, on every connection.
    keys: usize,
    /// When the last request ended, or the last key went away.
    last: Instant,
    /// Whether the server has trimmed since then (or has served no request yet).
    trimmed: bool,
    /// Whether a trim released memory that no proof has refilled yet.
    refill: bool,
}

impl Activity {
    /// Whether the trim is due at `now`, with the idle time `after`.
    fn trim_due(&self, now: Instant, after: Duration) -> bool {
        let wait = if self.keys == 0 { after.min(KEYLESS_GRACE) } else { after };
        self.in_flight == 0 && !self.trimmed && now.saturating_duration_since(self.last) >= wait
    }
}

/// The server's activity and the trimmer's lock (see the module).
pub(crate) struct IdleTrim {
    after: Duration,
    activity: Mutex<Activity>,
    /// Held by the trimmer while it trims; every request takes it once before it runs.
    trimming: tokio::sync::Mutex<()>,
}

/// A request in flight, from [`IdleTrim::begin`] until dropped.
pub(crate) struct InFlight(Arc<IdleTrim>);

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut a = self.0.activity();
        a.in_flight -= 1;
        a.last = Instant::now();
        a.trimmed = false;
    }
}

impl IdleTrim {
    /// The trim after `after` idle, or `None` when [`IDLE_TRIM_ENV`] turns it off.
    pub(crate) fn from_env() -> Option<Arc<IdleTrim>> {
        let after = idle_trim_after(std::env::var(IDLE_TRIM_ENV).ok().as_deref())?;
        Some(Arc::new(IdleTrim::new(after)))
    }

    fn new(after: Duration) -> IdleTrim {
        IdleTrim {
            after,
            activity: Mutex::new(Activity {
                in_flight: 0,
                keys: 0,
                last: Instant::now(),
                trimmed: true,
                refill: false,
            }),
            trimming: tokio::sync::Mutex::new(()),
        }
    }

    fn activity(&self) -> MutexGuard<'_, Activity> {
        self.activity.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Marks a request in flight, then waits for a trim under way to end. Counted first, so the
    /// trimmer, which checks the count with its lock held, either sees it and skips, or holds the
    /// lock already and this waits. A proof (`prove`) that follows a trim first refills what the
    /// trim released (see the module).
    pub(crate) async fn begin(self: &Arc<Self>, prove: bool) -> InFlight {
        self.activity().in_flight += 1;
        let guard = InFlight(self.clone());
        drop(self.trimming.lock().await);
        if prove && std::mem::take(&mut self.activity().refill) {
            let refill = tokio::task::spawn_blocking(sp1_gpu_prover::metal_idle::refill).await;
            if let Ok(Some(r)) = refill {
                let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                eprintln!(
                    "metal-idle-trim: refill before the proof: {} buffers, {:.2} GiB in {:.1} ms; \
                     {:.2} GiB not created (already cached, or no room under the cache cap or \
                     the budget)",
                    r.buffers,
                    gib(r.bytes),
                    r.elapsed.as_secs_f64() * 1e3,
                    gib(r.skipped_bytes)
                );
            }
        }
        guard
    }

    /// The proving keys held changed by `added` minus `removed`.
    pub(crate) fn keys_changed(&self, added: usize, removed: usize) {
        let mut a = self.activity();
        a.keys = (a.keys + added).saturating_sub(removed);
        if removed > 0 {
            a.last = Instant::now();
            a.trimmed = false;
        }
    }

    /// Takes the trim if it is due now (marking it done): the idle time and the keys held.
    fn take_due(&self) -> Option<(Duration, usize)> {
        let now = Instant::now();
        let mut a = self.activity();
        if !a.trim_due(now, self.after) {
            return None;
        }
        a.trimmed = true;
        Some((now.saturating_duration_since(a.last), a.keys))
    }

    /// `phys_footprint` once released pages have left it (see [`FOOTPRINT_SETTLE`]), and how the
    /// reading ended, for the log line.
    async fn settled_footprint(&self) -> (u64, String) {
        let started = Instant::now();
        let mut last = crate::server::phys_footprint().0;
        loop {
            tokio::time::sleep(FOOTPRINT_POLL).await;
            let waited = started.elapsed().as_secs_f64();
            if self.activity().in_flight > 0 {
                return (
                    last,
                    format!("read {waited:.2} s after the trim: a request arrived, not settled"),
                );
            }
            last = crate::server::phys_footprint().0;
            if started.elapsed() >= FOOTPRINT_SETTLE {
                return (last, format!("read {waited:.2} s after the trim"));
            }
        }
    }

    /// The trimmer: runs for the life of the server.
    pub(crate) async fn run(self: Arc<Self>) {
        eprintln!(
            "metal-idle-trim: on, after {:.1} s idle ({:.1} s with no proving key; {IDLE_TRIM_ENV})",
            self.after.as_secs_f64(),
            self.after.min(KEYLESS_GRACE).as_secs_f64()
        );
        loop {
            tokio::time::sleep(POLL).await;
            let trimming = self.trimming.lock().await;
            let Some((idle, keys)) = self.take_due() else { continue };
            let (footprint_before, _) = crate::server::phys_footprint();
            let trimmed = tokio::task::spawn_blocking(sp1_gpu_prover::metal_idle::trim).await;
            if matches!(&trimmed, Ok(Some(_))) {
                self.activity().refill = true;
            }
            // Requests waiting for the trim go on now, before the log line below.
            drop(trimming);
            let Ok(Some(t)) = trimmed else { continue };
            // The pages of released buffers leave `phys_footprint` a little later, in steps (up to
            // about 1.3 s after the trim in the measured runs, notes/IT1.md).
            let (footprint_after, settled) = self.settled_footprint().await;
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            eprintln!(
                "metal-idle-trim: after {:.1} s idle, {keys} key(s) held; released {:.2} GiB \
                 (idle trace buffers {:.2} GiB) in {:.1} ms; GPU-resident {:.2} -> {:.2} GiB; \
                 phys_footprint {:.2} -> {:.2} GiB ({settled}); {}",
                idle.as_secs_f64(),
                gib(t.released()),
                gib(t.trace_buffer_bytes),
                t.elapsed.as_secs_f64() * 1e3,
                gib(t.resident_before),
                gib(t.resident_after),
                gib(footprint_before),
                gib(footprint_after),
                sp1_gpu_cudart::sys::metal_alloc_breakdown().unwrap_or_default()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_idle_time_knob() {
        assert_eq!(idle_trim_after(None), Some(DEFAULT_IDLE_TRIM));
        assert_eq!(idle_trim_after(Some("")), Some(DEFAULT_IDLE_TRIM));
        assert_eq!(idle_trim_after(Some(" 5 ")), Some(Duration::from_secs(5)));
        assert_eq!(idle_trim_after(Some("12.5")), Some(Duration::from_millis(12_500)));
        // Raised to the floor, so that it cannot trim between back-to-back proofs.
        assert_eq!(idle_trim_after(Some("0.3")), Some(MIN_IDLE_TRIM));
        assert_eq!(idle_trim_after(Some("1")), Some(MIN_IDLE_TRIM));
        assert_eq!(idle_trim_after(Some("0")), None);
        assert_eq!(idle_trim_after(Some("off")), None);
        assert_eq!(idle_trim_after(Some("-3")), None);
        assert_eq!(idle_trim_after(Some("inf")), None);
    }

    #[test]
    fn the_trim_is_due_only_when_idle_long_enough() {
        let t0 = Instant::now();
        let after = Duration::from_secs(30);
        let a = Activity { in_flight: 0, keys: 2, last: t0, trimmed: false, refill: false };
        assert!(!a.trim_due(t0 + Duration::from_secs(29), after));
        assert!(a.trim_due(t0 + after, after));
        // Never with a request in flight, and once per idle period.
        assert!(!Activity { in_flight: 1, ..a }.trim_due(t0 + after * 10, after));
        assert!(!Activity { trimmed: true, ..a }.trim_due(t0 + after * 10, after));
        // With no key left, after the short grace (at most the idle time).
        let keyless = Activity { keys: 0, ..a };
        assert!(!keyless.trim_due(t0 + Duration::from_millis(900), after));
        assert!(keyless.trim_due(t0 + KEYLESS_GRACE, after));
        assert!(keyless.trim_due(t0 + Duration::from_millis(500), Duration::from_millis(500)));
    }

    #[tokio::test]
    async fn requests_and_keys_drive_the_trim() {
        let idle = Arc::new(IdleTrim::new(Duration::from_secs(3600)));
        // Nothing to trim before the first request.
        assert!(idle.take_due().is_none());
        let req = idle.begin(false).await;
        idle.keys_changed(1, 0);
        assert!(idle.take_due().is_none(), "in flight");
        drop(req);
        assert!(idle.take_due().is_none(), "a key is held: the long idle time");
        // The last key goes: due after the grace.
        let req = idle.begin(false).await;
        idle.keys_changed(0, 1);
        drop(req);
        idle.activity().last -= KEYLESS_GRACE;
        let (_, keys) = idle.take_due().expect("due");
        assert_eq!(keys, 0);
        assert!(idle.take_due().is_none(), "once");
        // Keys never go below zero.
        idle.keys_changed(0, 5);
        assert_eq!(idle.activity().keys, 0);
    }

    #[tokio::test]
    async fn only_a_proof_after_a_trim_refills() {
        let idle = Arc::new(IdleTrim::new(Duration::from_secs(3600)));
        idle.activity().refill = true;
        drop(idle.begin(false).await);
        assert!(idle.activity().refill, "a setup or destroy leaves the refill to the proof");
        drop(idle.begin(true).await);
        assert!(!idle.activity().refill, "the proof refilled");
    }

    #[tokio::test]
    async fn a_request_waits_for_a_trim_under_way() {
        let idle = Arc::new(IdleTrim::new(Duration::from_secs(1)));
        let lock = idle.trimming.lock().await;
        let waiter = {
            let idle = idle.clone();
            tokio::spawn(async move { idle.begin(false).await })
        };
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Counted, but not running.
        assert_eq!(idle.activity().in_flight, 1);
        assert!(!waiter.is_finished());
        drop(lock);
        let req = waiter.await.unwrap();
        drop(req);
        assert_eq!(idle.activity().in_flight, 0);
    }
}
