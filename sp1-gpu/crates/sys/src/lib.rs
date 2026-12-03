/// True when this crate was compiled against the HIP/ROCm backend (AMD GPUs).
/// Downstream crates (e.g. sp1-gpu-groth16) check this to dispatch between
/// HIP-optimal paths (sequential G2, DMA preupload) and CUDA-optimal paths
/// (thread::scope overlap via sppark's multi-stream gpu_t).
///
/// Implemented as a function rather than a `pub const` because cbindgen
/// emits both `#[cfg]` branches of a const into the generated C++ header,
/// causing a duplicate-definition error at HIP compile time. Functions
/// without `extern "C"` / `#[no_mangle]` are not exported by cbindgen.
///
/// Metal arm (docs/metal-port/PLAN.md H3): false on Metal, which takes no HIP path.
#[inline(always)]
pub const fn is_hip_backend() -> bool {
    cfg!(hip_backend)
}

// The Metal backend (docs/metal-port/PLAN.md section 3.0) exists only on macOS, and alone.
#[cfg(all(metal_backend, not(target_os = "macos")))]
compile_error!("cfg(metal_backend) is for macOS targets only (SP1_GPU_BACKEND=metal)");
#[cfg(all(metal_backend, any(hip_backend, sycl_backend)))]
compile_error!("cfg(metal_backend) cannot be combined with hip_backend or sycl_backend");

/// The GPU backend this crate was built for: "cuda", "hip" (AMD), "sycl" (Intel) or "metal"
/// (Apple). Metal arm (docs/metal-port/PLAN.md H3): every comparison with it outside `sys` has an
/// explicit Metal arm, checked by `tests/metal_policy_arms.rs`.
pub const BACKEND: &str = if cfg!(hip_backend) {
    "hip"
} else if cfg!(sycl_backend) {
    "sycl"
} else if cfg!(metal_backend) {
    "metal"
} else {
    "cuda"
};

pub mod algebra;
pub mod basefold;
pub mod challenger;
pub mod dft;
pub mod dft_bn254;
// Metal arm (docs/metal-port/PLAN.md H3, W5): the Metal Groth16 entry points live in `metal`.
#[cfg(any(hip_backend, sycl_backend))]
pub mod groth16;

/// The Groth16 prover's GPU entry points (see [`groth16`]) as function pointers for gnark's prover:
/// computeH, the G1 MSM and the G2 MSM. None where this build has none (CUDA).
///
/// Metal arm (docs/metal-port/PLAN.md H3, W5 B5): B3's computeH and B2's MSMs
/// ([`metal_groth16_entry_points`]). Where gnark-ffi uses them on Metal (in the Groth16 helper by
/// default, or in the server) is `sp1-gpu-prover`'s choice (`metal_groth16`), not this.
pub fn groth16_entry_points() -> Option<(usize, usize, usize)> {
    #[cfg(any(hip_backend, sycl_backend))]
    {
        Some((
            groth16::sp1_groth16_compute_h as *const () as usize,
            groth16::sp1_groth16_msm_g1 as *const () as usize,
            groth16::sp1_groth16_msm_g2 as *const () as usize,
        ))
    }
    #[cfg(metal_backend)]
    {
        metal_groth16_entry_points().map(|e| (e.compute_h, e.msm_g1, e.msm_g2))
    }
    #[cfg(not(any(hip_backend, sycl_backend, metal_backend)))]
    {
        None
    }
}

/// Frees the device tables gnark's Groth16 prover keeps between proofs through
/// [`groth16_entry_points`] (the quotient's domain twiddles and coset powers); the next proof
/// computes them again. Metal arm (docs/metal-port/PLAN.md H3, W5 B5): B3's computeH tables.
pub fn release_groth16_tables() {
    #[cfg(any(hip_backend, sycl_backend))]
    // SAFETY: takes nothing; serialized with the Groth16 entry points by their own lock.
    unsafe {
        groth16::sp1_groth16_release()
    };
    #[cfg(metal_backend)]
    metal::groth16_h::sp1_groth16_release();
}

/// The GPU R1CS solver's entry points (see [`r1cs`]) as function pointers for gnark's Groth16
/// prover, which solves the circuit with them: create, solve and destroy. None where gnark's prover
/// has no GPU entry points ([`groth16_entry_points`]) or this build has no solver (SYCL).
/// Metal arm (docs/metal-port/PLAN.md H3, W5 B5): B1's solver ([`metal_groth16_entry_points`]).
pub fn r1cs_solver_entry_points() -> Option<(usize, usize, usize)> {
    #[cfg(hip_backend)]
    {
        Some((
            r1cs::sp1_r1cs_solver_create as *const () as usize,
            r1cs::sp1_r1cs_solver_solve as *const () as usize,
            r1cs::sp1_r1cs_solver_destroy as *const () as usize,
        ))
    }
    #[cfg(metal_backend)]
    {
        metal_groth16_entry_points().map(|e| (e.r1cs_create, e.r1cs_solve, e.r1cs_destroy))
    }
    #[cfg(not(any(hip_backend, metal_backend)))]
    {
        None
    }
}

/// The Metal backend's entry points for gnark's GPU Groth16 prover (docs/metal-port/PLAN.md W5),
/// as C function pointers in the shapes of [`groth16_entry_points`] and
/// [`r1cs_solver_entry_points`]: B3's computeH, B2's G1/G2 MSMs, B1's R1CS solver.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
pub struct MetalGroth16EntryPoints {
    pub compute_h: usize,
    pub msm_g1: usize,
    pub msm_g2: usize,
    pub r1cs_create: usize,
    pub r1cs_solve: usize,
    pub r1cs_destroy: usize,
    /// Frees computeH's cached domain tables.
    pub release_tables: extern "C" fn(),
    /// The Metal allocator's peak GPU-resident bytes since process start (G-MEM).
    pub peak_gpu_resident_bytes: fn() -> u64,
    /// Builds the MSM and computeH pipelines ahead of their first call (W6 G16).
    pub prepare_pipelines: fn() -> Result<(), String>,
}

/// [`MetalGroth16EntryPoints`] of this build, which [`groth16_entry_points`] and
/// [`r1cs_solver_entry_points`] return on Metal (B5); B4's test
/// (`sp1-recursion-gnark-ffi/tests/metal_groth16.rs`) registers these itself.
#[cfg(metal_backend)]
pub fn metal_groth16_entry_points() -> Option<MetalGroth16EntryPoints> {
    Some(MetalGroth16EntryPoints {
        compute_h: metal::groth16_h::sp1_groth16_compute_h as *const () as usize,
        msm_g1: metal::msm::groth16_msm_g1 as *const () as usize,
        msm_g2: metal::msm::groth16_msm_g2 as *const () as usize,
        r1cs_create: metal::r1cs::sp1_r1cs_solver_create as *const () as usize,
        r1cs_solve: metal::r1cs::sp1_r1cs_solver_solve as *const () as usize,
        r1cs_destroy: metal::r1cs::sp1_r1cs_solver_destroy as *const () as usize,
        release_tables: metal::groth16_h::sp1_groth16_release,
        peak_gpu_resident_bytes: || metal::alloc::stats().peak_resident_bytes,
        prepare_pipelines: || {
            metal::msm::prepare_pipelines()?;
            metal::groth16_h::prepare_pipelines()
        },
    })
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_groth16_entry_points() -> Option<MetalGroth16EntryPoints> {
    None
}

/// The most threads one threadgroup of kernel `ptr` (a getter's pointer) may have on this device,
/// for callers that size their blocks to it (docs/metal-port/PLAN.md X4).
///
/// On Metal this is the pipeline's `maxTotalThreadsPerThreadgroup`, which can be below the
/// kernel's declared `[[max_total_threads_per_threadgroup]]` for register-heavy kernels and
/// differs between Apple GPU families. The first call builds the pipeline (or takes it from the
/// PSO cache), as the kernel's first launch would.
///
/// `None` on CUDA, HIP and SYCL, whose callers keep their fixed block sizes. Also `None` on Metal
/// for a pointer that no getter returned, an unported kernel, or a pipeline that cannot be built;
/// the launch then reports the error and names the kernel.
pub fn max_threads_per_block(ptr: &runtime::KernelPtr) -> Option<u32> {
    #[cfg(metal_backend)]
    {
        let id = metal::kernels::kernel_id(ptr)?;
        let desc = &metal::kernels::KERNELS[id];
        if desc.status == metal::kernels::KernelStatus::Unported {
            return None;
        }
        metal::launch::pipeline_for(id, desc).ok().map(|p| p.max_total_threads_per_threadgroup)
    }
    #[cfg(not(metal_backend))]
    {
        let _ = ptr;
        None
    }
}

/// Names the current stage of the Metal backend's `SP1_METAL_PROFILE` per-stage counters (host
/// waits, readbacks, launches; docs/metal-port/PLAN.md section 3.1 "Profiling", E-W1b-6), for stage
/// code in the crates above `sys`, which cannot see the `metal` module's cfg. A no-op on macOS
/// builds of the other backends; not compiled for other targets (added by I2a).
#[cfg(target_os = "macos")]
pub fn metal_profile_stage(name: &str) {
    #[cfg(metal_backend)]
    metal::launch::profile::set_stage(name);
    #[cfg(not(metal_backend))]
    let _ = name;
}

/// Begins a Metal allocator phase named `name` (`metal::alloc::begin_phase`), whose peak
/// GPU-resident bytes [`metal_alloc_phase_peak_resident_bytes`] reads: the binding G-MEM figure
/// of docs/metal-port/PLAN.md section 7 (E-W1b-8), for stage tests in the crates above `sys`. A
/// no-op on macOS builds of the other backends (added by I4b).
#[cfg(target_os = "macos")]
pub fn metal_alloc_begin_phase(name: &str) {
    #[cfg(metal_backend)]
    metal::alloc::begin_phase(name);
    #[cfg(not(metal_backend))]
    let _ = name;
}

/// The current Metal allocator phase's peak GPU-resident bytes (live, cached, pinned and
/// registered), or `None` on macOS builds of the other backends (added by I4b).
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_alloc_phase_peak_resident_bytes() -> Option<u64> {
    metal::alloc::phase_report().last().map(|p| p.peak_resident_bytes)
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_alloc_phase_peak_resident_bytes() -> Option<u64> {
    None
}

/// The Metal device's name (`MTLDevice.name`, e.g. `Apple M5 Max`), or `None` without a device,
/// for per-GPU defaults in the crates above `sys` (the zerocheck bivariate kernel, O3G). `None` on
/// macOS builds of the other backends.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_device_name() -> Option<&'static str> {
    metal::info::device_name()
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_device_name() -> Option<&'static str> {
    None
}

/// Whether `SP1_METAL_DEBUG=1` (`metal::residency::debug_enabled`, PLAN 3.7), under which the
/// per-GPU default choices are reported on stderr. `false` on macOS builds of the other backends.
#[cfg(target_os = "macos")]
pub fn metal_debug_enabled() -> bool {
    #[cfg(metal_backend)]
    return metal::residency::debug_enabled();
    #[cfg(not(metal_backend))]
    false
}

/// The Metal allocator's GPU-resident bytes now and their peak since process start (live, cached,
/// pinned and registered: `metal::alloc::stats()`), or `None` on macOS builds of the other
/// backends. For the server's per-proof G-MEM line (docs/metal-port/PLAN.md V0; added by V0).
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_alloc_resident_bytes() -> Option<(u64, u64)> {
    let stats = metal::alloc::stats();
    Some((stats.resident_bytes, stats.peak_resident_bytes))
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_alloc_resident_bytes() -> Option<(u64, u64)> {
    None
}

/// The `SP1_METAL_PROFILE` counters since process start, as one line of host waits (count and
/// blocked time), readbacks, host callbacks and launches (`metal::launch::profile::snapshot`,
/// always kept), and the raw `(host_waits, host_wait_nanos)` pair; `None` on macOS builds of the
/// other backends. The server diffs two of them for its per-proof G-PERF line
/// (docs/metal-port/PLAN.md V8: host-wait counts per proof; added by V8).
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_profile_totals() -> Option<MetalProfileTotals> {
    let c = metal::launch::profile::snapshot();
    Some(MetalProfileTotals {
        host_waits: c.host_waits,
        host_wait_nanos: c.host_wait_nanos,
        readbacks: c.readbacks,
        host_callbacks: c.host_callbacks,
        launches: c.launches,
    })
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_profile_totals() -> Option<MetalProfileTotals> {
    None
}

/// What [`metal_profile_totals`] returns (V8).
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalProfileTotals {
    /// Host waits for the GPU or a host callback (the unit of cost on Metal, PLAN 3.5).
    pub host_waits: u64,
    /// Time blocked in those waits.
    pub host_wait_nanos: u64,
    /// Readbacks into pageable host memory.
    pub readbacks: u64,
    /// Host callbacks run.
    pub host_callbacks: u64,
    /// Kernel launches.
    pub launches: u64,
}

#[cfg(target_os = "macos")]
impl MetalProfileTotals {
    /// `self - earlier`, field by field.
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            host_waits: self.host_waits.wrapping_sub(earlier.host_waits),
            host_wait_nanos: self.host_wait_nanos.wrapping_sub(earlier.host_wait_nanos),
            readbacks: self.readbacks.wrapping_sub(earlier.readbacks),
            host_callbacks: self.host_callbacks.wrapping_sub(earlier.host_callbacks),
            launches: self.launches.wrapping_sub(earlier.launches),
        }
    }
}

/// O1 (docs/metal-port/PLAN.md Wave 6): a mark on the `SP1_METAL_TIMELINE` timeline (shard and
/// proof boundaries), for the crates above `sys`. A no-op when the timeline is off and on macOS
/// builds of the other backends.
#[cfg(target_os = "macos")]
pub fn metal_timeline_mark(text: &str) {
    #[cfg(metal_backend)]
    metal::timeline::mark(text);
    #[cfg(not(metal_backend))]
    let _ = text;
}

/// O1: true when the `SP1_METAL_TIMELINE` timeline is on (callers skip building mark text
/// otherwise); false on macOS builds of the other backends.
#[cfg(target_os = "macos")]
pub fn metal_timeline_enabled() -> bool {
    #[cfg(metal_backend)]
    return metal::timeline::timeline_enabled();
    #[cfg(not(metal_backend))]
    false
}

/// O1 (E-W2-4): one shard proof's own `SP1_METAL_PROFILE` / `SP1_METAL_TIMELINE` stage
/// (`metal::launch::profile::Task`). [`MetalTask::enter`] makes it the calling thread's task
/// until the guard drops; while a thread is inside it, [`metal_profile_stage`] names the task's
/// stage too, and that thread's host waits, per-stage counters and timeline events carry the
/// task's stage and id instead of the process-wide stage. Empty (entering it is free) when
/// neither recorder is on, and on macOS builds of the other backends.
#[cfg(target_os = "macos")]
#[derive(Clone, Default)]
pub struct MetalTask {
    #[cfg(metal_backend)]
    task: Option<std::sync::Arc<metal::launch::profile::Task>>,
}

#[cfg(target_os = "macos")]
impl MetalTask {
    /// A task with id `id` (the shard id of the timeline's marks), empty when neither
    /// `SP1_METAL_PROFILE` nor `SP1_METAL_TIMELINE` is on.
    pub fn new(id: u64) -> Self {
        #[cfg(metal_backend)]
        return Self { task: metal::launch::profile::new_task(id) };
        #[cfg(not(metal_backend))]
        {
            let _ = id;
            Self {}
        }
    }

    /// Makes this the calling thread's task until the guard drops (the previous one is restored
    /// then). Never hold the guard across an `.await`: wrap the future's polls instead.
    pub fn enter(&self) -> MetalTaskGuard {
        #[cfg(metal_backend)]
        return MetalTaskGuard {
            prev: self
                .task
                .as_ref()
                .map(|t| metal::launch::profile::enter_task(Some(std::sync::Arc::clone(t)))),
            _thread: std::marker::PhantomData,
        };
        #[cfg(not(metal_backend))]
        MetalTaskGuard { _thread: std::marker::PhantomData }
    }
}

/// Restores the thread's previous task when dropped ([`MetalTask::enter`]); not `Send`.
#[cfg(target_os = "macos")]
pub struct MetalTaskGuard {
    #[cfg(metal_backend)]
    prev: Option<Option<std::sync::Arc<metal::launch::profile::Task>>>,
    _thread: std::marker::PhantomData<*const ()>,
}

#[cfg(target_os = "macos")]
impl Drop for MetalTaskGuard {
    fn drop(&mut self) {
        #[cfg(metal_backend)]
        if let Some(prev) = self.prev.take() {
            metal::launch::profile::enter_task(prev);
        }
    }
}

/// O1: writes the `SP1_GPU_KERNEL_PROFILE` profile and the `SP1_METAL_TIMELINE` events now, when
/// they are on (the server calls it after each proof, since a server stopped by its client never
/// reaches the atexit writers). A no-op on macOS builds of the other backends.
#[cfg(target_os = "macos")]
pub fn metal_profile_flush() {
    #[cfg(metal_backend)]
    metal::timeline::flush();
}

/// Z0: the Metal allocator's cache cap when `SP1_METAL_POOL_CACHE_BYTES` is unset, for the rest of
/// the process (`metal::budget::set_pool_cap_default`; `None` restores half the budget). The
/// prover's Metal tier sets it; a no-op on macOS builds of the other backends.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_set_pool_cache_default(cap: Option<u64>) {
    metal::budget::set_pool_cap_default(cap);
}

/// See the Metal build's function: nothing to set here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_set_pool_cache_default(cap: Option<u64>) {
    let _ = cap;
}

/// Z0: the Metal allocator's cache cap in effect (`metal::budget::Budget::pool_cap`), or `None`
/// without a Metal device and on macOS builds of the other backends.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_pool_cache_cap() -> Option<u64> {
    metal::budget::budget().map(|b| b.pool_cap)
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_pool_cache_cap() -> Option<u64> {
    None
}

/// R1: with `SP1_METAL_POOL_ARENA=auto` (or unset on a Mac with 32 GiB or more), turns the Metal
/// allocator's arena on (or off) for this process (`metal::alloc::set_arena_auto`);
/// nothing on macOS builds of the other backends. The shard prover's worker builder calls it
/// with `true`.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_set_pool_arena_auto(on: bool) {
    metal::alloc::set_arena_auto(on);
}

/// See the Metal build's function: nothing to set here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_set_pool_arena_auto(on: bool) {
    let _ = on;
}

/// R1: releases the Metal allocator's empty arena chunks (`metal::alloc::trim_pool`) and returns
/// one line of the allocator's and the residency set's counters since process start (fresh and
/// reused blocks, arena chunks, over-cap releases, residency commits and their time), or `None` on
/// macOS builds of the other backends. The server calls it after each proof.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_trim_pool() -> Option<String> {
    let trimmed = metal::alloc::trim_pool();
    let m = metal::alloc::stats();
    let c = m.counters;
    let r = metal::residency::stats();
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Some(format!(
        "arena {}; trimmed {:.2} GiB; now {} chunks {:.2} GiB ({:.2} GiB in use, {:.2} GiB in \
         empty chunks), GPU-resident {:.2} GiB; since start: \
         fresh {} ({:.2} GiB), reused {} ({:.2} GiB), arena blocks {} ({:.2} GiB), chunks \
         created {} ({:.2} GiB) released {} ({:.2} GiB), over-cap releases {} ({:.2} GiB, \
         {:.3} s), residency commits {} ({:.3} s)",
        if metal::alloc::arena_enabled() { "on" } else { "off" },
        gib(trimmed),
        m.arena_chunks,
        gib(m.arena_bytes),
        gib(m.arena_live_bytes),
        gib(m.arena_releasable_bytes),
        gib(m.resident_bytes),
        c.fresh_allocs,
        gib(c.fresh_bytes),
        c.reused_allocs,
        gib(c.reused_bytes),
        c.arena_allocs,
        gib(c.arena_alloc_bytes),
        c.arena_chunks_created,
        gib(c.arena_chunk_bytes),
        c.arena_chunks_released,
        gib(c.arena_released_bytes),
        c.over_cap_releases,
        gib(c.over_cap_bytes),
        c.over_cap_wait_ns as f64 / 1e9,
        r.commits,
        r.commit_ns as f64 / 1e9,
    ))
}

/// See the Metal build's function: nothing to trim here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_trim_pool() -> Option<String> {
    None
}

/// IT1 (docs/metal-port/PLAN.md E-W6b-16): the idle trim's release of the Metal allocator's
/// cached blocks and empty arena chunks, which remembers them for [`metal_refill_idle_pool`]
/// (`metal::alloc::release_cached_for_idle`); the bytes released, or `None` on macOS builds of
/// the other backends.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_release_cached_for_idle() -> Option<u64> {
    Some(metal::alloc::release_cached_for_idle())
}

/// See the Metal build's function: nothing to release here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_release_cached_for_idle() -> Option<u64> {
    None
}

/// IT1: creates again what the idle trims released (`metal::alloc::refill_idle_pool`), before the
/// next proof: `(buffers created, bytes created, bytes skipped)`, or `None` when no trim released
/// anything since the last refill, and on macOS builds of the other backends.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_refill_idle_pool() -> Option<(u64, u64, u64)> {
    metal::alloc::refill_idle_pool().map(|r| (r.buffers, r.bytes, r.skipped_bytes))
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_refill_idle_pool() -> Option<(u64, u64, u64)> {
    None
}

/// The `SP1_METAL_PROFILE` per-stage report (cumulative since process start) when
/// `SP1_METAL_PROFILE=1`, else `None`; `None` on macOS builds of the other backends. The server
/// prints it after each proof (V8), since a server stopped by its client never runs the atexit
/// report.
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_profile_report() -> Option<String> {
    metal::launch::profile::enabled().then(metal::launch::profile::report)
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_profile_report() -> Option<String> {
    None
}

/// What the Metal allocator's GPU-resident bytes are made of, as one line: live device bytes (and
/// their largest size classes), cached, pinned host, registered host and releasing bytes; `None`
/// on macOS builds of the other backends. For the G-MEM breakdown of what stays resident while
/// gnark proves (docs/metal-port/PLAN.md V5).
#[cfg(all(target_os = "macos", metal_backend))]
pub fn metal_alloc_breakdown() -> Option<String> {
    let s = metal::alloc::stats();
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let sizes = metal::alloc::live_block_sizes();
    let largest = sizes
        .iter()
        .take(8)
        .map(|(size, n)| format!("{n} x {:.1}", mib(*size)))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "live device {:.0} MiB in {} blocks (largest MiB: {largest}), cached {:.0} MiB, pinned host \
         {:.0} MiB, registered {:.0} MiB, releasing {:.0} MiB",
        mib(s.live_device_bytes),
        s.live_device_blocks,
        mib(s.cached_bytes),
        mib(s.host_bytes),
        mib(s.registered_bytes),
        mib(s.releasing_bytes),
    ))
}

/// See the Metal build's function: `None` here.
#[cfg(all(target_os = "macos", not(metal_backend)))]
pub fn metal_alloc_breakdown() -> Option<String> {
    None
}

pub mod jagged;
pub mod kernels;
pub mod logup_gkr;
pub mod merkle_tree;
/// The Apple Metal backend (macOS only). Kept out of the cbindgen header that the CUDA, HIP and
/// SYCL builds compile: its Rust stand-ins for the C ABI (e.g. `cuda_mem_copy_device_to_device_async`)
/// and its constants would collide with the C++ declarations.
///
/// cbindgen:ignore
#[cfg(metal_backend)]
pub mod metal;
pub mod mle;
pub mod msm;
pub mod plonk;
pub mod plonk_scs_solver;
pub mod r1cs;
pub mod reduce;
pub mod runtime;
pub mod scan;
pub mod sumcheck;
pub mod tracegen;
pub mod transpose;
