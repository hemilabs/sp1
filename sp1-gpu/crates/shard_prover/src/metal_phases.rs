//! Metal (docs/metal-port/PLAN.md I6, section 7 G-MEM/G-PERF): the phases of one shard proof,
//! each with its wall time and its peak GPU-resident bytes.
//!
//! The shard prover marks its phases (`setup`, only where a shard is set up and proved in one go
//! (`setup_and_prove_shard`: the preprocessed commit, V5), then `tracegen`, `commit`, `logup_gkr`,
//! `zerocheck`, `evaluation_claims`, `jagged_sumcheck`, `jagged_eval`, `basefold`). Each mark:
//! - ends the previous phase and records it;
//! - begins a Metal allocator phase (`metal_alloc_begin_phase`), whose peak GPU-resident bytes
//!   (live, cached, pinned and registered: the binding G-MEM metric) the next mark reads;
//! - names the `SP1_METAL_PROFILE` stage (E-W1b-6), so that host waits are counted per phase
//!   also where a stage sets no name of its own (commit, the jagged sumcheck); the stages that
//!   name sub-stages (`logup_gkr_circuit`, `basefold_query`, ...) override it. The `tracegen`
//!   phase's stage is overridden in the same way by `sp1-gpu-jagged-tracegen` (V5): its host
//!   waits appear under `tracegen_host`, `tracegen_device` and `tracegen_jagged`, never under
//!   `tracegen`, in `SP1_METAL_PROFILE` output (the phase record keeps the name `tracegen`);
//! - resets `sp1-gpu-cudart`'s VRAM peak, whose phase peak (its own device allocations) is
//!   recorded too.
//!
//! [`last_shard_phases`] returns the phases of the last finished shard. The record is
//! process-wide: with several shards proving at once their phases interleave, so the numbers are
//! meant for one shard at a time (the T2′ harness), as the CUDA `sp1_gpu_vram` phase peaks are.
//! Compiled for macOS only; a macOS build without the Metal backend records times and no
//! GPU-resident bytes.

use std::sync::Mutex;
use std::time::Instant;

/// One phase of a shard proof.
#[derive(Clone, Debug, PartialEq)]
pub struct ShardPhase {
    /// The phase's name.
    pub name: &'static str,
    /// Wall time from its mark to the next one, in seconds.
    pub secs: f64,
    /// Peak GPU-resident bytes of the Metal allocator during the phase (`None` without the Metal
    /// backend).
    pub peak_resident_bytes: Option<u64>,
    /// `sp1-gpu-cudart`'s live device bytes at the phase's end and their peak during it, in MiB.
    pub cudart_live_mib: u64,
    pub cudart_peak_mib: u64,
}

/// At most this many phases are kept for a shard that never finishes (for example a stage test
/// that calls `prove_trusted_evaluations` in a loop), so the record stays bounded.
const MAX_PHASES: usize = 64;

struct State {
    current: Option<(&'static str, Instant)>,
    shard: Vec<ShardPhase>,
    last: Vec<ShardPhase>,
}

static STATE: Mutex<State> =
    Mutex::new(State { current: None, shard: Vec::new(), last: Vec::new() });

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn end_current(s: &mut State) {
    if let Some((name, start)) = s.current.take() {
        let (cudart_live_mib, cudart_peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        if s.shard.len() == MAX_PHASES {
            s.shard.clear();
        }
        s.shard.push(ShardPhase {
            name,
            secs: start.elapsed().as_secs_f64(),
            peak_resident_bytes: sp1_gpu_cudart::sys::metal_alloc_phase_peak_resident_bytes(),
            cudart_live_mib,
            cudart_peak_mib,
        });
    }
}

/// Ends the current phase and begins `name`.
pub(crate) fn begin(name: &'static str) {
    let mut s = state();
    end_current(&mut s);
    sp1_gpu_cudart::vram_reset_peak();
    sp1_gpu_cudart::sys::metal_alloc_begin_phase(name);
    sp1_gpu_cudart::sys::metal_profile_stage(name);
    s.current = Some((name, Instant::now()));
}

/// O1: marks the start of a shard proof on the `SP1_METAL_TIMELINE` timeline, with a shard id,
/// the path (`prove_with_pk`: a key kept between shards; `setup_and_prove`: set up and proved in
/// one go) and the machine's air type (core `RiscvAir` or a recursion air); returns the id for
/// [`mark_shard_end`]. Nothing (and id 0) when the timeline is off.
pub(crate) fn mark_shard(path: &str, air: &str) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    if !sp1_gpu_cudart::sys::metal_timeline_enabled() {
        return 0;
    }
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let base = air.split('<').next().unwrap_or(air);
    let air = base.rsplit("::").next().unwrap_or(base);
    sp1_gpu_cudart::sys::metal_timeline_mark(&format!("shard_begin {id} {path} {air}"));
    id
}

/// O1: marks the end of shard `id` ([`mark_shard`]); nothing for id 0.
pub(crate) fn mark_shard_end(id: u64) {
    if id != 0 {
        sp1_gpu_cudart::sys::metal_timeline_mark(&format!("shard_end {id}"));
    }
}

/// Ends the shard: its phases become [`last_shard_phases`]. Later host waits are counted in the
/// profile stage `after_shard`, not in the shard's last phase.
pub(crate) fn finish() {
    let mut s = state();
    end_current(&mut s);
    s.last = std::mem::take(&mut s.shard);
    sp1_gpu_cudart::sys::metal_alloc_begin_phase("after_shard");
    sp1_gpu_cudart::sys::metal_profile_stage("after_shard");
}

/// The phases of the last shard proof that finished, in order (empty before the first).
pub fn last_shard_phases() -> Vec<ShardPhase> {
    state().last.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_are_recorded_in_order_and_bounded() {
        begin("a");
        begin("b");
        finish();
        let p = last_shard_phases();
        assert_eq!(p.iter().map(|p| p.name).collect::<Vec<_>>(), ["a", "b"]);
        assert!(p.iter().all(|p| p.secs >= 0.0));
        // A shard that never finishes stays bounded.
        for _ in 0..3 * MAX_PHASES {
            begin("x");
        }
        assert!(state().shard.len() <= MAX_PHASES);
        finish();
        assert!(last_shard_phases().len() <= MAX_PHASES);
    }
}
