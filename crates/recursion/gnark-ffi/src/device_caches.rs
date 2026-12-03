//! The device caches of the prover in this process (the GPU prover's preprocessed-data cache),
//! which a final-wrap GPU helper would otherwise not get the memory of: they are live
//! allocations, so a memory pool trim cannot return them. The GPU prover registers what empties
//! them; the wrap paths call it before measuring or resetting the GPU (see `gpu_device`).

use std::sync::OnceLock;

static RELEASER: OnceLock<fn()> = OnceLock::new();

/// Registers what empties this process's device caches. Only the first registration counts.
pub fn set_releaser(release: fn()) {
    let _ = RELEASER.set(release);
}

/// Empties this process's device caches, if a releaser is registered.
pub fn release() {
    if let Some(release) = RELEASER.get() {
        release();
    }
}

static RELEASE_AFTER_GROTH16: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Sets whether the caches are emptied after each Groth16 proof gnark makes in this process (see
/// [`release_after_groth16`]).
pub fn set_release_after_groth16(release: bool) {
    RELEASE_AFTER_GROTH16.store(release, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the GPU prover asked for the caches to be emptied after each Groth16 proof gnark makes
/// in this process, for the next proof's buffers to find the device's memory free.
pub fn release_after_groth16() -> bool {
    RELEASE_AFTER_GROTH16.load(std::sync::atomic::Ordering::Relaxed)
}

static ARENA_BYTES: OnceLock<fn() -> u64> = OnceLock::new();

/// Registers what tells how much device memory this process holds in an arena (HIP's), which a
/// wrap helper cannot have however much of it is free. Only the first registration counts.
pub fn set_arena_bytes(arena_bytes: fn() -> u64) {
    let _ = ARENA_BYTES.set(arena_bytes);
}

/// The device memory this process holds in an arena, if a GPU prover registered it; 0 otherwise.
pub fn arena_bytes() -> u64 {
    ARENA_BYTES.get().map_or(0, |arena_bytes| arena_bytes())
}

static LIVE_BLOCKS_FREER: OnceLock<fn() -> u64> = OnceLock::new();

/// Registers what frees every device block the GPU prover still holds, for [`free_live_blocks`].
/// Only the first registration counts.
pub fn set_live_blocks_freer(free: fn() -> u64) {
    let _ = LIVE_BLOCKS_FREER.set(free);
}

/// Frees every device block the GPU prover still holds (its proving keys, its buffers), for a
/// process about to reset its GPU: `cudaDeviceReset` leaves stream-ordered allocations
/// (`cudaMallocAsync`'s) allocated, owned by no context, until the process exits. Returns the
/// bytes freed; 0 if no GPU prover registered it.
pub fn free_live_blocks() -> u64 {
    LIVE_BLOCKS_FREER.get().map_or(0, |free| free())
}

/// What the GPU prover registers so that the wrap paths can measure and trim this process's GPU
/// memory where `gpu_device` cannot find the runtime library itself: on Windows it is linked
/// statically.
#[derive(Clone, Copy)]
pub struct Runtime {
    /// `(free, total)` memory of this process's GPU, in bytes.
    pub mem_get_info: fn() -> Option<(u64, u64)>,
    /// Waits for the GPU and gives its memory pool's unused reserve back to the driver; whether
    /// that succeeded.
    pub trim_memory_pool: fn() -> bool,
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();

/// Registers this process's GPU runtime calls. Only the first registration counts.
pub fn set_runtime(runtime: Runtime) {
    let _ = RUNTIME.set(runtime);
}

/// The registered GPU runtime calls, if any. Only read off Linux, by `gpu_device` (with the
/// `native` feature): on Linux it finds the runtime library itself.
#[cfg(all(feature = "native", not(target_os = "linux")))]
pub(crate) fn runtime() -> Option<Runtime> {
    RUNTIME.get().copied()
}

/// Whether the GPU prover asked for its device caches to be emptied before each Groth16 proof
/// gnark's CPU prover makes for it (Metal only: docs/metal-port/PLAN.md V6).
#[cfg(target_os = "macos")]
static RELEASE_BEFORE_GROTH16: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// What turns [`release_before_groth16`] off where the GPU prover turned it on: `0` or `false`.
#[cfg(target_os = "macos")]
pub const RELEASE_BEFORE_GROTH16_ENV: &str = "SP1_METAL_RELEASE_BEFORE_GROTH16";

/// Sets whether the caches are emptied before each Groth16 proof gnark's CPU prover makes (see
/// [`release_before_groth16`]). The Metal prover sets it: on a Mac the GPU's memory is the host's,
/// so the allocator's cached blocks and the device caches would otherwise sit beside gnark's
/// ~13 GiB peak, in the CPU helper or in this process.
#[cfg(target_os = "macos")]
pub fn set_release_before_groth16(release: bool) {
    RELEASE_BEFORE_GROTH16.store(release, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the caches are emptied before each Groth16 proof gnark's CPU prover makes: when the GPU
/// prover asked for it, unless [`RELEASE_BEFORE_GROTH16_ENV`] is `0` or `false`.
#[cfg(target_os = "macos")]
pub fn release_before_groth16() -> bool {
    RELEASE_BEFORE_GROTH16.load(std::sync::atomic::Ordering::Relaxed)
        && !matches!(
            std::env::var(RELEASE_BEFORE_GROTH16_ENV).ok().as_deref(),
            Some("0") | Some("false")
        )
}

/// What the Metal GPU prover gives back before a shrink-wrap task (docs/metal-port/PLAN.md V5,
/// section 2.2 item 5: compress pools released before wrap).
#[cfg(target_os = "macos")]
static BEFORE_SHRINK_WRAP: OnceLock<fn()> = OnceLock::new();

/// Registers what the GPU prover gives back before each shrink-wrap task (Metal only). Only the
/// first registration counts.
#[cfg(target_os = "macos")]
pub fn set_before_shrink_wrap(release: fn()) {
    let _ = BEFORE_SHRINK_WRAP.set(release);
}

/// Whether a GPU prover registered a release for the start of each shrink-wrap task (only the
/// Metal builder does; a CPU prover on a Mac never does).
#[cfg(target_os = "macos")]
pub fn has_before_shrink_wrap() -> bool {
    BEFORE_SHRINK_WRAP.get().is_some()
}

/// Gives back what the GPU prover registered for the start of a shrink-wrap task, if it did: on
/// Metal, the core and compress provers' idle trace buffers and the allocator's cached blocks,
/// which the shrink and wrap shards would otherwise sit beside in the one unified pool.
#[cfg(target_os = "macos")]
pub fn release_before_shrink_wrap() {
    if let Some(release) = BEFORE_SHRINK_WRAP.get() {
        release();
    }
}

/// What tells the GPU prover's resident bytes (on Metal, the allocator's buffers: live, cached,
/// pinned and registered), for the log of [`release_before_groth16_if_asked`].
#[cfg(target_os = "macos")]
static GPU_RESIDENT_BYTES: OnceLock<fn() -> Option<u64>> = OnceLock::new();

/// Registers what tells the GPU prover's resident bytes. Only the first registration counts.
#[cfg(target_os = "macos")]
pub fn set_gpu_resident_bytes(resident: fn() -> Option<u64>) {
    let _ = GPU_RESIDENT_BYTES.set(resident);
}

/// Empties the caches before a Groth16 proof by gnark's CPU prover where
/// [`release_before_groth16`] says so, and logs what that gave back: the GPU prover's resident
/// bytes (if registered), this process's `phys_footprint` (which counts the Metal prover's shared
/// buffers) and
/// [`crate::host_memory::available`] (on Metal, the working-set budget less that footprint)
/// before and after. Returns whether it released.
#[cfg(all(target_os = "macos", feature = "native"))]
pub(crate) fn release_before_groth16_if_asked() -> bool {
    if !release_before_groth16() {
        return false;
    }
    let gib = |bytes: Option<u64>| {
        bytes.map_or("?".to_string(), |b| format!("{:.2}", b as f64 / (1u64 << 30) as f64))
    };
    let resident = || GPU_RESIDENT_BYTES.get().and_then(|resident| resident());
    let resident_before = resident();
    let footprint_before = crate::macos_host::phys_footprint();
    let available_before = crate::host_memory::available();
    let started = std::time::Instant::now();
    release();
    tracing::info!(
        "Groth16: released the GPU prover's cached memory before gnark in {:.0?}: GPU-resident \
         {} -> {} GiB, phys_footprint {} -> {} GiB, unified memory available {} -> {} GiB",
        started.elapsed(),
        gib(resident_before),
        gib(resident()),
        gib(footprint_before),
        gib(crate::macos_host::phys_footprint()),
        gib(available_before),
        gib(crate::host_memory::available()),
    );
    true
}
