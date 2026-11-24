//! Metal (docs/metal-port/PLAN.md V5, section 2.2 item 5): frees the pinned trace buffers no shard
//! holds, before gnark's Groth16 prover runs.
//!
//! On a Mac the pinned host trace buffers are shared `MTLBuffer`s of the one unified memory pool,
//! so the provers' idle buffers sit beside gnark's ~13 GiB peak. In the 24 GB tier they are one
//! buffer per prover (core, recursion, shrink and wrap: 1.46 GiB together at a 16 GiB budget).
//! Each Metal shard prover registers its buffer pool here when it is built; [`release`] replaces
//! every buffer that is in its pool (not taken by a shard) with an empty one, which the shard
//! prover allocates again at full size when it next takes it (`CudaShardProverInner::get_buffer`,
//! as the lazy shrink and wrap pools of V1′/X4). Pools of other backends are never registered.
//! Compiled for macOS only.

use std::sync::{Mutex, Weak};

use slop_futures::queue::WorkerQueue;
use sp1_gpu_cudart::PinnedBuffer;

/// Empties the idle buffers of one registered pool; returns the elements of the buffers it freed,
/// or `None` once the pool is gone.
type Releaser = Box<dyn Fn() -> Option<Vec<usize>> + Send + Sync>;

static POOLS: Mutex<Vec<Releaser>> = Mutex::new(Vec::new());

/// Registers a shard prover's trace buffer pool.
pub(crate) fn register<F: Send + Sync + 'static>(pool: Weak<WorkerQueue<PinnedBuffer<F>>>) {
    let releaser: Releaser = Box::new(move || {
        let pool = pool.upgrade()?;
        // Take every idle buffer before giving any back, so that none is taken twice.
        let mut taken = Vec::new();
        while let Ok(buffer) = pool.clone().try_pop() {
            taken.push(buffer);
        }
        let mut freed = Vec::new();
        for buffer in &mut taken {
            if buffer.capacity() > 0 {
                freed.push(buffer.capacity());
                **buffer = PinnedBuffer::with_capacity(0);
            }
        }
        Some(freed)
    });
    POOLS.lock().unwrap_or_else(|e| e.into_inner()).push(releaser);
}

/// Frees the pinned trace buffers of the registered pools that no shard holds; returns the
/// elements (4-byte field elements) of each buffer freed, in registration order (core, recursion,
/// shrink, wrap in the server). The next shard of each prover allocates its buffer again. A
/// buffer of the wrap prover's size (`WRAP_TRACE_ALLOCATION`) is there only if that prover took
/// it, that is proved a wrap shard on Metal (its pool starts empty, V1′).
pub fn release() -> Vec<usize> {
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    let mut freed = Vec::new();
    pools.retain(|release| match release() {
        Some(buffers) => {
            freed.extend(buffers);
            true
        }
        None => false,
    });
    freed
}
