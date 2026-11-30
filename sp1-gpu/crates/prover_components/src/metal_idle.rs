//! Metal (docs/metal-port/PLAN.md E-W6b-16, W7 item IT1): the idle trim of a server that has
//! stopped proving.
//!
//! Between proofs the Metal allocator keeps the blocks a proof freed (up to the tier's pool cap),
//! the arena chunks the next proof carves its large blocks from, and each shard prover keeps its
//! pinned trace buffer. That makes back-to-back proofs fast, but an idle server held 11.2-11.3 GiB
//! of `phys_footprint` after every key was destroyed (BASELINES-SP1.md "Wave 6b gate"). [`trim`]
//! hands that memory back: the provers' idle trace buffers (as the release before shrink-wrap
//! does, `idle_trace_buffers::release`) and every cached block and empty arena chunk
//! (`alloc::release_cached_for_idle`, which waits for every stream first and commits the residency
//! set's removals before the buffers are dropped). The prover itself, its keys and its device
//! caches stay. Before the next proof, [`refill`] creates the released blocks and chunks again,
//! the same sizes, so that the proof starts from a warm proof's pool and reaches the same peak: a
//! proof that refilled an empty cache itself kept another mix of size classes and held about
//! 0.5 GiB more at the 16 GiB budget with the arena off (notes/IT1.md, review round 1).
//!
//! The server decides when (`sp1-gpu-server`, `SP1_METAL_IDLE_TRIM_SECS`). macOS only; nothing on
//! the macOS builds of the other backends.

use std::time::{Duration, Instant};

/// What one [`trim`] released.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalIdleTrim {
    /// The Metal allocator's GPU-resident bytes before and after.
    pub resident_before: u64,
    pub resident_after: u64,
    /// The bytes of the idle pinned trace buffers freed (part of the difference above).
    pub trace_buffer_bytes: u64,
    /// The time the trim took (the wait for the streams included).
    pub elapsed: Duration,
}

impl MetalIdleTrim {
    /// The GPU-resident bytes released.
    pub fn released(&self) -> u64 {
        self.resident_before.saturating_sub(self.resident_after)
    }
}

/// Releases the idle trace buffers and the Metal allocator's cached blocks and empty arena
/// chunks; `None` on macOS builds of the other backends (nothing is done there). The caller makes
/// sure that no proof is in flight: a proof that runs meanwhile stays correct (a buffer a shard
/// holds is never idle, a block it holds is never cached), but allocates afresh what was released.
pub fn trim() -> Option<MetalIdleTrim> {
    if sp1_gpu_cudart::sys::BACKEND != "metal" {
        return None;
    }
    let resident = || sp1_gpu_cudart::sys::metal_alloc_resident_bytes().map(|(r, _)| r);
    let resident_before = resident()?;
    let started = Instant::now();
    let freed = sp1_gpu_shard_prover::idle_trace_buffers::release();
    // Waits for every stream and frees blocks no one holds; remembers them for `refill`.
    sp1_gpu_cudart::sys::metal_release_cached_for_idle();
    let elapsed = started.elapsed();
    let trace_buffer_bytes =
        freed.iter().map(|n| (n * std::mem::size_of::<u32>()) as u64).sum::<u64>();
    Some(MetalIdleTrim {
        resident_before,
        resident_after: resident().unwrap_or(resident_before),
        trace_buffer_bytes,
        elapsed,
    })
}

/// What one [`refill`] created.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalIdleRefill {
    /// Cached blocks and empty arena chunks created, and their bytes.
    pub buffers: u64,
    pub bytes: u64,
    /// Bytes of the released pool not created: already cached again, or no room under the cache
    /// cap or the budget (nothing is evicted for it).
    pub skipped_bytes: u64,
    /// The time it took.
    pub elapsed: Duration,
}

/// Before a proof: creates again the cached blocks and empty arena chunks the trims since the
/// last refill released (`alloc::refill_idle_pool`). `None` when no trim released any, and on
/// macOS builds of the other backends. The caller makes sure that no proof is in flight.
pub fn refill() -> Option<MetalIdleRefill> {
    let started = Instant::now();
    let (buffers, bytes, skipped_bytes) = sp1_gpu_cudart::sys::metal_refill_idle_pool()?;
    Some(MetalIdleRefill { buffers, bytes, skipped_bytes, elapsed: started.elapsed() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_is_the_resident_difference() {
        let t = MetalIdleTrim {
            resident_before: 10 << 30,
            resident_after: 7 << 30,
            trace_buffer_bytes: 1 << 30,
            elapsed: Duration::from_millis(5),
        };
        assert_eq!(t.released(), 3 << 30);
        // A proof that allocated meanwhile never makes it negative.
        let t = MetalIdleTrim { resident_after: 11 << 30, ..t };
        assert_eq!(t.released(), 0);
    }
}
