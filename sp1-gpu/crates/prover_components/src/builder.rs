use std::sync::Arc;

use sp1_core_machine::riscv::RiscvAir;
use sp1_gpu_cudart::{cuda_memory_info, TaskScope};

use sp1_core_executor::{SP1CoreOpts, ELEMENT_THRESHOLD};
use sp1_gpu_shard_prover::CudaShardProver;
use sp1_hypercube::{prover::ProverSemaphore, InnerSC, Machine, MachineVerifier};
use sp1_primitives::{SP1Field, SP1GlobalContext};
use sp1_prover::{
    worker::SP1WorkerBuilder, CompressAir, ReadyWrapProverBuilder, SP1ProverComponents,
    CORE_LOG_STACKING_HEIGHT,
};

use crate::metal_tier::{
    metal_core_trace_buffer_len, metal_tier_for_env, MetalSizingError, MetalTier, TraceBufferSizes,
    METAL_TIERS, METAL_TIER_SETTINGS,
};

/// Default core worker count for the GPU prover (see `cuda_worker_builder_with_machine`).
pub const GPU_NUM_CORE_WORKERS: usize = 8;

/// Host memory the process must have available for [`GPU_NUM_CORE_WORKERS`]: each extra worker
/// holds a shard's records in host RAM (about +9 GB for the four extra on an RTX 5090 host).
pub const GPU_NUM_CORE_WORKERS_MIN_AVAILABLE_RAM: u64 = 48 << 30;

/// Normalize (lift) programs the GPU prover keeps compiled, on hosts with
/// [`GPU_NORMALIZE_PROGRAM_CACHE_MIN_AVAILABLE_RAM`]. A program is compiled for each new core shard
/// shape (0.4-1 s of CPU) and takes 50-70 MB; an rsp proof has 18 shapes, so the upstream default
/// of 5 recompiles every one of them in every proof (~8-10 s of CPU per proof). 32 keeps a proof's
/// programs for the next proof of a similar program, for up to ~2.3 GB.
pub const GPU_NORMALIZE_PROGRAM_CACHE_SIZE: usize = 32;

/// Host memory the process must have available for [`GPU_NORMALIZE_PROGRAM_CACHE_SIZE`].
pub const GPU_NORMALIZE_PROGRAM_CACHE_MIN_AVAILABLE_RAM: u64 = 64 << 30;

/// Whether the compress prover gets its own CUDA stream and permit (see
/// `cuda_worker_builder_with_machine`). On by default above the 30 GB tier, where a core shard and
/// a compress proof fit on the card together, except with SYCL; `SP1_GPU_RECURSION_STREAM=0|1`
/// overrides.
///
/// On Windows two streams do not fit an Arc Pro B70 either: the video memory budget (31.8 GB) is
/// below the card's 32 GB, and past it WDDM moves memory to shared system memory. Groth16 proofs
/// of `local-fibonacci --param 20000000` (1.44B cycles) took 58-225 s, erratically, with two
/// streams, and 44.4-44.8 s with one, without spilling (peak 30.7 GB).
///
/// On an Arc Pro B70 under Linux (xe driver, compute runtime 26.09, Level Zero's legacy adapter),
/// two streams first crashed about one proof in nine inside the driver; with pageable copies
/// staged and evictions draining every queue (lib/sycl/runtime.cpp) they no longer crash, but they
/// do not fit: a 20M-cycle fibonacci Groth16 proof then reaches the card's 32 GB as compression
/// starts (the kernels' scratch memory comes on top of the allocator's), and two of four such
/// runs died out of device memory. One stream peaks at 30.7 GB and is under 1% slower (rsp
/// compressed 77.0 s against 76.4 s, keccak 43.6 s against 43.3 s).
///
/// Metal: off on every tier (X4, single stream until PAR7 measures two); the variable still
/// overrides, for PAR7's A/B.
fn separate_recursion_stream() -> bool {
    match std::env::var("SP1_GPU_RECURSION_STREAM").as_deref() {
        Ok("0") | Ok("false") => false,
        Ok("1") | Ok("true") => true,
        _ if is_metal() => metal_tier_or_panic().separate_recursion_stream,
        // Metal arm (docs/metal-port/PLAN.md H3, V1′): taken above, from the Metal tier table;
        // `gpu_memory_gb()` (CUDA's `ceil(total) + 4`) is never read on Metal.
        _ => gpu_memory_gb() > 30 && sp1_gpu_cudart::sys::BACKEND != "sycl",
    }
}

/// Whether the GPU prover should run [`GPU_NUM_CORE_WORKERS`] core workers. They pay off when
/// the compress prover has its own stream (rsp-compressed -2.4 s on top of it on an RTX 5090);
/// without it, more workers made no measurable difference.
///
/// Never on Metal (E-W0-10): the Metal tier sets the core worker count itself
/// (`MetalTier::num_core_workers`), whatever `host_memory::available()` says (on Metal, the
/// working-set budget's figure, [`metal_host_memory_available`]).
fn more_core_workers(separate_recursion_stream: bool) -> bool {
    !is_metal()
        && separate_recursion_stream
        && sp1_recursion_gnark_ffi::host_memory::available()
            .is_some_and(|bytes| bytes >= GPU_NUM_CORE_WORKERS_MIN_AVAILABLE_RAM)
}

pub const RECURSION_TRACE_ALLOCATION: usize = 1 << 27;
pub const SHRINK_TRACE_ALLOCATION: usize = 1 << 25;

/// Taken from "Total number of Cells" when generating traces for wrap. Plus an extra 5%.
pub const WRAP_TRACE_ALLOCATION: usize = 85_376_340;

use crate::{
    new_cuda_prover, new_cuda_prover_with_buffers, CudaProverCoreComponents,
    CudaProverRecursionComponents, SP1CudaProverComponents,
};

/// Least video memory budget (DXGI) at which a 16 GB AMD card on Windows takes the 16 GB tier
/// rather than the one below it (see `local_gpu_opts`). An RX 9060 XT driving no display has 15.1
/// GiB, and at the 16 GB tier proved in 8 shards instead of 15: bench-fib core 7.04 -> 5.83 s,
/// compressed 14.67 -> 10.35 s, a 1.44B-cycle Groth16 proof 164 -> 115 s, an RSP block (21000000)
/// compressed 317 -> 186 s, with shared memory no higher than at the tier below (its allocator
/// fills the budget either way: 14.2 and 14.6 GiB at peak). An RX 9070 XT that Windows granted
/// ~12.5 GB spilled at the 16 GB tier.
const HIP_WINDOWS_16GB_TIER_MIN_BUDGET: u64 = 14 << 30;

/// Whether this build runs on Apple GPUs (`SP1_GPU_BACKEND=metal`, macOS only).
///
/// Metal arm (docs/metal-port/PLAN.md H3, V1′): every sizing decision in this file asks this
/// first and takes its value from the Metal tier table (`metal_tier.rs`), keyed by the working-set
/// budget, instead of CUDA's `gpu_memory_gb()` tiers.
fn is_metal() -> bool {
    sp1_gpu_cudart::sys::BACKEND == "metal"
}

/// The Metal tier of this process's working-set budget (the `total` of `cuda_mem_get_info`, see
/// `metal_tier.rs`), or the refusal for budgets below the 24 GB tier. An unknown budget counts as
/// 0 and is refused.
///
/// Z0: `SP1_METAL_TIER_SETTINGS` (`2^27`, `2^28` or `auto`, [`METAL_TIER_SETTINGS`]) forces
/// the 24 GB tier's or the 32-48 GB tier's settings whatever the budget (still refused below the
/// 24 GB tier); any other value is refused.
pub fn metal_sizing() -> Result<MetalTier, MetalSizingError> {
    let budget = cuda_memory_info().map_or(0, |(_, total)| total as u64);
    let settings = std::env::var(METAL_TIER_SETTINGS).ok();
    metal_tier_for_env(budget, settings.as_deref())
}

/// Checks that this GPU can run the prover before anything is allocated for it: on Metal, that
/// the working-set budget reaches the 24 GB tier (PLAN 2.1: 16 GB Macs are refused cleanly, never
/// with a panic). Always `Ok` on CUDA, HIP and SYCL, whose checks are unchanged (`local_gpu_opts`
/// still panics below an 11 GB card there).
pub fn check_gpu_sizing() -> Result<(), MetalSizingError> {
    if is_metal() {
        metal_sizing()?;
    }
    Ok(())
}

/// Metal: the memory this process can still use, as gnark-ffi's `host_memory::available()` reports
/// it once [`register_metal_host_memory`] has run (E-W0-10; before that, and in macOS processes
/// without the Metal prover, it is the host's Mach VM figure, docs/metal-port/PLAN.md V2 S10). A
/// Mac's GPU and host share one pool, so it is taken from the working-set budget: the smaller of
/// - the budget's free bytes (`cuda_mem_get_info`: the budget less the GPU allocator's bytes in use
///   and the host reserve), and
/// - the budget less this process's `phys_footprint` (the pages it has touched: its heap, the
///   executor's records and the shared buffers it has written),
///
/// since the allocator counts buffers it has not touched yet and the footprint counts the heap.
/// `None` without a Metal device. The final wrap's choices read it: they give back the core
/// shards' recycled event buffers below 64 GiB (so always on a Mac below 96 GB), limit the CPU
/// Groth16 helper's Go heap below 18 GiB, and check the host memory of a forced GPU wrap and of
/// prestarting its helper (never chosen on Metal: there is no `groth16_gpu_helper`).
pub fn metal_host_memory_available() -> Option<u64> {
    let (free, total) = cuda_memory_info().ok()?;
    let by_budget = free as u64;
    Some(match phys_footprint() {
        Some(footprint) => by_budget.min((total as u64).saturating_sub(footprint)),
        None => by_budget,
    })
}

/// This process's `phys_footprint` (what Activity Monitor and memguard count), from
/// `proc_pid_rusage`.
#[cfg(target_os = "macos")]
fn phys_footprint() -> Option<u64> {
    /// `struct rusage_info_v0` (`<sys/resource.h>`).
    #[repr(C)]
    struct RusageInfoV0 {
        uuid: [u8; 16],
        user_time: u64,
        system_time: u64,
        pkg_idle_wkups: u64,
        interrupt_wkups: u64,
        pageins: u64,
        wired_size: u64,
        resident_size: u64,
        phys_footprint: u64,
        proc_start_abstime: u64,
        proc_exit_abstime: u64,
    }
    const RUSAGE_INFO_V0: i32 = 0;
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    // SAFETY: plain data, filled in by the call below.
    let mut info: RusageInfoV0 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a `rusage_info_v0`, the struct the flavor asks for, valid for writes.
    let rc = unsafe {
        proc_pid_rusage(
            std::process::id() as i32,
            RUSAGE_INFO_V0,
            (&mut info as *mut RusageInfoV0).cast(),
        )
    };
    (rc == 0).then_some(info.phys_footprint)
}

/// The Metal allocator's cache cap in effect (Z0), for the settings log line.
#[cfg(target_os = "macos")]
fn metal_pool_cache_cap() -> Option<u64> {
    sp1_gpu_cudart::sys::metal_pool_cache_cap()
}

#[cfg(not(target_os = "macos"))]
fn metal_pool_cache_cap() -> Option<u64> {
    None
}

/// Elsewhere unused: the query is registered on Metal only.
#[cfg(not(target_os = "macos"))]
fn phys_footprint() -> Option<u64> {
    None
}

/// On Metal, makes gnark-ffi's `host_memory::available()` answer with
/// [`metal_host_memory_available`] for the rest of the process (E-W0-10), so that the final wrap's
/// host-memory choices (see there) are made from the working-set budget, not from "unknown". Called
/// by [`try_cuda_worker_builder_with_machine`]; does nothing on CUDA, HIP and SYCL.
pub fn register_metal_host_memory() {
    #[cfg(target_os = "macos")]
    if is_metal() {
        sp1_recursion_gnark_ffi::host_memory::set_unified_memory_query(metal_host_memory_available);
    }
}

/// On Metal, sets sp1-prover's record gate default (how many core shard records are traced at
/// once) from `tier.max_record_turns` and the core count, in place of the gate's memory term: the
/// host-memory figure registered by [`register_metal_host_memory`] falls with the prover's own
/// start-up buffers, so that term would depend on what is allocated when the first core shard
/// builds the gate (E-W0-10). `SP1_WORKER_RECORD_TURNS` still overrides it. Called by
/// [`try_cuda_worker_builder_with_machine`]; does nothing on CUDA, HIP and SYCL.
pub fn register_metal_record_turns(tier: &MetalTier) {
    #[cfg(target_os = "macos")]
    if is_metal() {
        sp1_prover::worker::set_unified_memory_record_turns_cap(tier.max_record_turns);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = tier;
}

/// On Metal, sets the allocator's cache cap from `tier.pool_cache_bytes` (Z0) unless
/// `SP1_METAL_POOL_CACHE_BYTES` is set (that variable then decides, as before); `None` keeps the
/// allocator's default of half the budget. Called by [`try_cuda_worker_builder_with_machine`] and
/// the hybrid's builder before their provers allocate; does nothing on CUDA, HIP and SYCL.
pub fn register_metal_pool_cache(tier: &MetalTier) {
    #[cfg(target_os = "macos")]
    if is_metal() {
        sp1_gpu_cudart::sys::metal_set_pool_cache_default(tier.pool_cache_bytes);
        // R1 (docs/metal-port/notes/R1.md): with `SP1_METAL_POOL_ARENA=auto`, or unset on a Mac
        // with 32 GiB or more (owner decision after W6b), the allocator's arena for blocks of
        // 64 MiB and up in the prover's process, not in the Groth16 helper.
        sp1_gpu_cudart::sys::metal_set_pool_arena_auto(true);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = tier;
}

/// The Metal core/lift overlap switch (docs/metal-port/PLAN.md O7, notes/O7.md).
pub const METAL_CORE_OVERLAP: &str = "SP1_METAL_CORE_OVERLAP";

/// Whether the Metal core/lift overlap is on, from [`METAL_CORE_OVERLAP`]'s value: `1`/`true`/`on`
/// turn it on, `0`/`false`/`off` off; unset, empty or anything else gives `default`.
pub fn metal_core_overlap_setting(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on") => true,
        Some("0" | "false" | "off") => false,
        _ => default,
    }
}

/// The Metal core/lift overlap's default for `tier` (O7, notes/O7.md): on with the 32-48 GB
/// tier's settings (2^28, 4 GiB cache cap), where it measured -5.1 % `stark_secs` with no rise of
/// the GPU-resident peak or `phys_footprint` (rule P4). Off with the 24 GB tier's settings (2^27,
/// whether the budget or `SP1_METAL_TIER_SETTINGS=2^27` chose them): there it is faster too
/// (-7.1 % at the 16 GiB budget, -5.9 % at 2^27 on 28 GiB), but the allocator's cache (half the
/// budget) ends up holding 0.05 GiB (16 GiB) to 0.3 GiB (28 GiB) more, an owner decision. Off on
/// the 64 GB+ tier (not measured). `SP1_METAL_CORE_OVERLAP` overrides it either way.
pub fn metal_core_overlap_default(tier: &MetalTier) -> bool {
    tier.name == METAL_TIERS[1].name
}

/// With the Metal core/lift overlap on (O7), the core worker count, one more than the tier's,
/// or `None` (overlap off, or `SP1_WORKER_NUM_CORE_WORKERS` set: that count stands, without the
/// gate). The extra worker starts the next shard (download, record, dependencies, host tracegen)
/// while the previous shard's normalize (lift) proof holds the GPU; sp1-prover's core-stage gate
/// ([`register_metal_core_overlap`]) keeps the tier's count of shards in their core stage at
/// once, so no more records or core traces are alive together than without it.
pub fn metal_core_overlap_workers(
    tier: &MetalTier,
    is_set: impl Fn(&str) -> bool,
) -> Option<usize> {
    let on = metal_core_overlap_setting(
        std::env::var(METAL_CORE_OVERLAP).ok().as_deref(),
        metal_core_overlap_default(tier),
    );
    core_overlap_workers(tier, on, is_set("SP1_WORKER_NUM_CORE_WORKERS"))
}

/// [`metal_core_overlap_workers`] for an overlap setting `on` and whether the worker count is
/// `explicit` (`SP1_WORKER_NUM_CORE_WORKERS` set).
fn core_overlap_workers(tier: &MetalTier, on: bool, explicit: bool) -> Option<usize> {
    (on && !explicit).then_some(tier.num_core_workers + 1)
}

/// On Metal with the core/lift overlap on ([`metal_core_overlap_workers`]), sets sp1-prover's
/// core-stage gate to the tier's core worker count. Called by
/// [`try_cuda_worker_builder_with_machine`] (not the hybrid's); does nothing on CUDA, HIP and
/// SYCL.
pub fn register_metal_core_overlap(tier: &MetalTier) {
    #[cfg(target_os = "macos")]
    if is_metal() {
        if let Some(workers) = metal_core_overlap_workers(tier, |n| std::env::var_os(n).is_some()) {
            sp1_prover::worker::set_unified_memory_core_stage_gate(tier.num_core_workers);
            tracing::info!(
                target: "sp1_gpu_prover",
                "Metal core/lift overlap ({METAL_CORE_OVERLAP}): {workers} core workers, {} in \
                 the core stage at once",
                tier.num_core_workers
            );
        } else {
            tracing::info!(
                target: "sp1_gpu_prover",
                "Metal core/lift overlap ({METAL_CORE_OVERLAP}) off (or the core worker count set): \
                 the tier's {} core worker(s) unless SP1_WORKER_NUM_CORE_WORKERS says otherwise",
                tier.num_core_workers
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = tier;
}

/// [`metal_sizing`] for the helpers that run after [`check_gpu_sizing`]: a caller that skipped the
/// check gets the refusal's message as a panic.
fn metal_tier_or_panic() -> MetalTier {
    metal_sizing().unwrap_or_else(|e| panic!("{e}"))
}

/// The card's memory as the tiers below see it: `ceil(total GiB) + 4`, so a 16 GB card reports 20
/// and a 24 GB card 28. Not used for Metal sizing (see [`is_metal`]).
fn gpu_memory_gb() -> usize {
    let gb = 1024.0 * 1024.0 * 1024.0;
    (((cuda_memory_info().unwrap().1 as f64) / gb).ceil() as usize) + 4
}

/// Pinned host trace buffers per prover. One shard proves at a time (`ProverSemaphore(1)`), so
/// two still double-buffer tracegen of shard N+1 against proving of shard N. Cards of 30 GB or
/// less use two, as `max/optimizations_and_amd` did before it was rebased onto upstream: four
/// pin ~6 GB of host memory across the four provers, which leaves too little beside the Groth16
/// prover on a 28 GB host.
///
/// Metal: the tier's 1 or 2 (X4), or `SP1_METAL_TRACE_BUFFERS` (1 to 4; V3's backpressure
/// measurements, see [`metal_trace_buffers_override`]). As on CUDA this one count sizes the pools
/// of all four provers (core, recursion, shrink, wrap). A worker holds its buffer from before
/// host tracegen until its proof is done, so on the 32-48 GB tier (1 buffer, 2 recursion
/// workers) the two recursion workers take turns on one buffer once compress runs on Metal: V4
/// measures that and, if it costs time, counts the recursion pool by its worker count.
pub fn trace_buffer_count() -> usize {
    if is_metal() {
        return metal_trace_buffers_override(std::env::var(METAL_TRACE_BUFFERS).ok())
            .unwrap_or_else(|| metal_tier_or_panic().trace_buffers);
    }
    if gpu_memory_gb() <= 30 {
        2
    } else {
        4
    }
}

/// Metal only (docs/metal-port/PLAN.md V3): the trace buffers per prover, instead of the tier's.
pub const METAL_TRACE_BUFFERS: &str = "SP1_METAL_TRACE_BUFFERS";

/// The trace buffer count `SP1_METAL_TRACE_BUFFERS` asks for: 1 to 4 (CUDA's largest), else
/// `None` (the tier's). Read on Metal only.
pub fn metal_trace_buffers_override(value: Option<String>) -> Option<usize> {
    let n: usize = value?.trim().parse().ok()?;
    (1..=4).contains(&n).then_some(n)
}

/// Elements of one trace buffer of each of the four provers, for the core options `opts`.
///
/// Metal (docs/metal-port/PLAN.md E-W2-8, V3): the core buffers have room for the worst padded
/// shard at the threshold (`metal_core_trace_buffer_len`), 2^21 elements more than CUDA's rule at
/// the tier thresholds.
pub fn trace_buffer_sizes(opts: &SP1CoreOpts) -> TraceBufferSizes {
    let threshold = opts.sharding_threshold.element_threshold;
    TraceBufferSizes {
        core: if is_metal() {
            metal_core_trace_buffer_len(threshold, CORE_LOG_STACKING_HEIGHT)
        } else {
            threshold as usize + (1 << CORE_LOG_STACKING_HEIGHT)
        },
        recursion: RECURSION_TRACE_ALLOCATION,
        shrink: SHRINK_TRACE_ALLOCATION,
        wrap: WRAP_TRACE_ALLOCATION,
    }
}

/// Whether the shrink and wrap provers allocate their trace buffers on first use (Metal, X4)
/// rather than when the worker is built.
pub fn lazy_shrink_wrap_buffers() -> bool {
    is_metal() && metal_tier_or_panic().lazy_shrink_wrap_buffers
}

/// The core options of the GPU prover. Panics where [`try_local_gpu_opts`] refuses.
pub fn local_gpu_opts() -> SP1CoreOpts {
    try_local_gpu_opts().unwrap_or_else(|e| panic!("{e}"))
}

/// The core options of the GPU prover, sized for this GPU. On Metal from the tier table
/// (`metal_tier.rs`), with the refusal for budgets below the 24 GB tier as an error. On CUDA,
/// HIP and SYCL never an error (below an 11 GB card they panic, as before).
pub fn try_local_gpu_opts() -> Result<SP1CoreOpts, MetalSizingError> {
    let mut opts = SP1CoreOpts::default();

    let log2_shard_size = 24;
    opts.shard_size = 1 << log2_shard_size;

    let metal = if is_metal() { Some(metal_sizing()?) } else { None };

    let gpu_memory_gb = gpu_memory_gb();

    if metal.is_none() && gpu_memory_gb < 15 {
        panic!("Unsupported GPU memory: {gpu_memory_gb}, must be at least 15 (an 11 GB card)");
    }

    // Shard threshold tiers based on GPU memory. `gpu_memory_gb` = ceil(actual GiB) + 4, so an 11 GB
    // card reports 15, a 16 GB card 20 and a 24 GB card 28.
    //
    // Metal arm (docs/metal-port/PLAN.md H3, V1′): the Metal tier's threshold, keyed by the
    // working-set budget; none of the CUDA, HIP and SYCL branches below is taken (E8: on this
    // Mac they chose the full 402,653,184).
    let tier_threshold = if let Some(tier) = metal {
        tier.element_threshold
    } else if gpu_memory_gb <= 15 {
        // 11 GB cards (RTX 2080 Ti): ~134M elements a shard, with the 16 GB tier's memory
        // savers below. 2^28 peaked at ~11.1 GiB on a 12 GB RTX 4070, more than such a card has.
        ELEMENT_THRESHOLD - (1 << 28)
    } else if gpu_memory_gb <= 20 && cfg!(windows) && sp1_gpu_cudart::sys::BACKEND == "hip" && {
        // SAFETY: takes nothing and queries DXGI for the current device.
        let budget = unsafe { sp1_gpu_cudart::sys::runtime::sp1_video_memory_budget() };
        tracing::debug!("video memory budget: {:.1} GiB", budget as f64 / (1u64 << 30) as f64);
        budget < HIP_WINDOWS_16GB_TIER_MIN_BUDGET
    } {
        // 16GB AMD GPUs on Windows with a tight video memory budget: Windows granted a process
        // ~12.5 GB of an RX 9070 XT's 16, and past it WDDM moves allocations into shared system
        // memory rather than failing them, which slowed every kernel touching them (it proved a
        // 144M-cycle program in 15-17 s at the tier below and 12.7-13.5 s at this one).
        1 << 26
    } else if gpu_memory_gb <= 20
        && (sp1_gpu_cudart::sys::BACKEND == "cuda"
                // SAFETY: takes nothing and creates nothing; reads settings and device attributes.
                // Metal arm (docs/metal-port/PLAN.md H3, V1′, E-W0-7): not reached on Metal (its
                // tier is taken above), where `sp1_hip_arena_scatters` returns 0.
                || unsafe { sp1_gpu_cudart::sys::runtime::sp1_hip_arena_scatters() } != 0)
    {
        // 16 GB CUDA cards: 2^28 elements a shard, below the 24 GB tier's. An RTX 5060 Ti
        // driving the desktop peaked at 12.3 GB (Windows), and proved in fewer shards than at
        // 2^27: an RSP block (21000000) compressed in 65.0 s instead of 91.0, keccak over 20 MB
        // in 74.3 s instead of 99.7, bench-fib compressed in 4.12 s instead of 5.05 (2^28 +
        // 2^26 was faster still, 60.1 s for the block, but peaked at 13.9 GB).
        //
        // And 16 GB HIP cards whose arena assembles blocks from scattered pages: at 2^28 a
        // shard's largest blocks (~4 GiB) found no free range that long in the single-range
        // arena with half the card free. An RX 9070 XT proved the block in 50.0 s instead of
        // 72.8 s. (2^28 + 2^25 and 2^28 + 2^26 proved the block in 41.4 and 39.7 s instead of
        // 42.7, but fibonacci 20M's first shard ran out of memory at both: its codeword found
        // too few whole free pages.)
        1 << 28
    } else if gpu_memory_gb <= 20 {
        // 16 GB cards (e.g. RX 9070 XT) whose arena can't take scattered blocks: ~134M
        // elements per shard to fit in VRAM.
        ELEMENT_THRESHOLD - (1 << 28)
    } else if !opts.full_size_shards && gpu_memory_gb <= 30 {
        ELEMENT_THRESHOLD - (1 << 26) - (1 << 25) - (1 << 24)
    } else {
        ELEMENT_THRESHOLD
    };

    // `SP1_GPU_ELEMENT_THRESHOLD` caps the tier's choice; it never replaces it.
    //
    // `SP1CoreOpts::default()` already reads `ELEMENT_THRESHOLD` from the environment, but the tier
    // above overwrites it, so without this there is no supported way to tune the core trace budget.
    // It is the main host-RAM dial: the threshold sizes each worker's PINNED host trace buffer, so
    // lowering it saves non-swappable host memory at the cost of more shards.
    //
    // A cap, because the caller usually derives it from HOST memory, which says nothing about the
    // card: as a replacement it raised a 16 GB card's 134,217,728 to 268,435,456 and ran the card out
    // of VRAM mid-proof. Raising it above `ELEMENT_THRESHOLD` would also produce recursion shapes the
    // circuit does not accept. Taking the minimum respects both the tier and the caller.
    let shard_threshold = match std::env::var("SP1_GPU_ELEMENT_THRESHOLD")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        Some(requested) => {
            let capped = requested.min(tier_threshold);
            if capped != requested {
                tracing::info!(
                    "SP1_GPU_ELEMENT_THRESHOLD={requested} is above what this card's VRAM tier \
                     allows ({tier_threshold}); using the tier's value."
                );
            } else if capped != tier_threshold {
                tracing::info!(
                    "element threshold capped to {capped} by SP1_GPU_ELEMENT_THRESHOLD (tier would \
                     have used {tier_threshold})"
                );
            }
            capped
        }
        None => tier_threshold,
    };

    tracing::debug!("Shard threshold: {shard_threshold}");
    opts.sharding_threshold.element_threshold = shard_threshold;

    opts.global_dependencies_opt = true;
    // Dropping the LDEs after the trace commit and re-encoding them in basefold trades time for
    // ~6 GiB at a 100K shard. Upstream drops them only for full-size shards on 24 GB-class cards;
    // the 16 GB tier always drops them, as the v6.0.0 fork did, except on SYCL, where they fit:
    // on a 16 GB Arc A770, fibonacci 2M core 8.5 -> 7.3 s and compressed 16.2 -> 14.0 s keeping
    // them, with the same ~14 GB peak (the caching allocator holds the card either way); 12 GB
    // cards (Arc B580) still drop them. Override with `SP1_GPU_DROP_LDES={0,1}`.
    //
    // Metal arm (docs/metal-port/PLAN.md H3, V1′): both flags come from the Metal tier (on for
    // every tier, X4), not `small_card`; the variables still override.
    let small_card = if sp1_gpu_cudart::sys::BACKEND == "sycl" {
        gpu_memory_gb <= 16
    } else {
        gpu_memory_gb <= 20
    };
    opts.drop_ldes = std::env::var("SP1_GPU_DROP_LDES")
        .ok()
        .and_then(|s| match s.as_str() {
            "0" | "false" => Some(false),
            "1" | "true" => Some(true),
            _ => None,
        })
        .unwrap_or(match metal {
            Some(tier) => tier.drop_ldes,
            None => small_card || (opts.full_size_shards && gpu_memory_gb <= 30),
        });

    // Recomputing the first GKR layer instead of keeping it resident saves ~2.8 GiB at a 100K
    // shard. Upstream turned it off once look-ahead sumchecks and truncated Merkle trees (#2917,
    // #2925) cut the footprint, but upstream supports only 24 GB and larger cards. Keep it on for
    // the 16 GB tier, where the margin is thinnest. Override with
    // `SP1_GPU_RECOMPUTE_FIRST_LAYER={0,1}`.
    opts.recompute_gkr_trace = std::env::var("SP1_GPU_RECOMPUTE_FIRST_LAYER")
        .ok()
        .and_then(|s| match s.as_str() {
            "0" | "false" => Some(false),
            "1" | "true" => Some(true),
            _ => None,
        })
        .unwrap_or(match metal {
            Some(tier) => tier.recompute_gkr,
            None => gpu_memory_gb <= 20,
        });

    // Metal: the executor's SHM ring keeps 2 trace chunks instead of 5 (X4), unless
    // `TRACE_CHUNK_SLOTS` is set (then `SP1CoreOpts::default()` has read it).
    if let Some(tier) = metal {
        if std::env::var_os("TRACE_CHUNK_SLOTS").is_none() {
            opts.trace_chunk_slots = tier.trace_chunk_slots;
        }
    }

    Ok(opts)
}

/// Create a [SP1CudaProverWorkerBuilder] with a default machine.
pub async fn cuda_worker_builder(scope: TaskScope) -> SP1WorkerBuilder<SP1CudaProverComponents> {
    cuda_worker_builder_with_machine(scope, RiscvAir::machine()).await
}

pub async fn core_prover_and_verifier(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> (
    CudaShardProver<SP1GlobalContext, CudaProverCoreComponents>,
    MachineVerifier<SP1GlobalContext, InnerSC<RiscvAir<SP1Field>>>,
) {
    try_core_prover_and_verifier(scope, machine).await.unwrap_or_else(|e| panic!("{e}"))
}

/// [`core_prover_and_verifier`], with the Metal refusal of budgets below the 24 GB tier as an
/// error (PLAN 2.1, G-BUD; I6), before anything is allocated for the prover. Never an error on
/// CUDA, HIP and SYCL ([`try_local_gpu_opts`]).
pub async fn try_core_prover_and_verifier(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> Result<
    (
        CudaShardProver<SP1GlobalContext, CudaProverCoreComponents>,
        MachineVerifier<SP1GlobalContext, InnerSC<RiscvAir<SP1Field>>>,
    ),
    MetalSizingError,
> {
    let opts = try_local_gpu_opts()?;
    let num_elts = trace_buffer_sizes(&opts).core;
    let core_verifier = SP1CudaProverComponents::core_verifier(machine);
    Ok((
        new_cuda_prover(
            &core_verifier,
            num_elts,
            trace_buffer_count(),
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope,
        )
        .await,
        core_verifier,
    ))
}

pub async fn recursion_prover_and_verifier(
    scope: TaskScope,
) -> (
    CudaShardProver<SP1GlobalContext, CudaProverRecursionComponents>,
    MachineVerifier<SP1GlobalContext, InnerSC<CompressAir<SP1Field>>>,
) {
    let opts = local_gpu_opts();
    let recursion_verifier = SP1CudaProverComponents::compress_verifier();
    (
        new_cuda_prover(
            &recursion_verifier,
            RECURSION_TRACE_ALLOCATION,
            trace_buffer_count(),
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope,
        )
        .await,
        recursion_verifier,
    )
}

/// Same as [`cuda_worker_builder`] but with a custom machine. Panics where
/// [`try_cuda_worker_builder_with_machine`] refuses.
pub async fn cuda_worker_builder_with_machine(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> SP1WorkerBuilder<SP1CudaProverComponents> {
    try_cuda_worker_builder_with_machine(scope, machine).await.unwrap_or_else(|e| panic!("{e}"))
}

/// [`cuda_worker_builder_with_machine`], or the refusal of [`check_gpu_sizing`] before anything is
/// allocated: on Metal, a working-set budget below the 24 GB tier (16 GB Macs).
pub async fn try_cuda_worker_builder_with_machine(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> Result<SP1WorkerBuilder<SP1CudaProverComponents>, MetalSizingError> {
    check_gpu_sizing()?;
    let metal = if is_metal() { Some(metal_sizing()?) } else { None };
    // Before anything reads `host_memory::available()` (the worker config below, the final wrap)
    // or builds the record gate (the first core shard).
    register_metal_host_memory();
    if let Some(tier) = &metal {
        register_metal_record_turns(tier);
        register_metal_pool_cache(tier);
        register_metal_core_overlap(tier);
        // Z0: the settings this server runs with, for the client that chose them.
        let budget = cuda_memory_info().map_or(0, |(_, total)| total as u64);
        tracing::info!(
            target: "sp1_gpu_prover",
            "Metal tier settings: {}={} -> \"{}\" (element threshold {}), budget {:.2} GiB, \
             pool cache cap {:.2} GiB",
            METAL_TIER_SETTINGS,
            std::env::var(METAL_TIER_SETTINGS).as_deref().unwrap_or("auto"),
            tier.name,
            tier.element_threshold,
            budget as f64 / (1u64 << 30) as f64,
            metal_pool_cache_cap().unwrap_or(0) as f64 / (1u64 << 30) as f64
        );
    }

    // Metal (docs/metal-port/PLAN.md W5 B5): gnark's GPU prover on the Metal entry points, in the
    // Groth16 helper by default, in this process with `SP1_METAL_GROTH16=in-process`, or gnark's
    // CPU prover with `SP1_METAL_GROTH16=cpu` (`metal_groth16`), not HIP's in-process registration
    // below.
    #[cfg(target_os = "macos")]
    let metal_groth16_armed = match &metal {
        Some(tier) => {
            crate::metal_groth16::arm_for_server(tier.groth16_gpu);
            true
        }
        None => false,
    };
    #[cfg(not(target_os = "macos"))]
    let metal_groth16_armed = false;
    // gnark's Groth16 prover runs its quotient polynomial and MSMs on this GPU where the build has
    // them (HIP and SYCL; SP1_GROTH16_GPU=0 keeps them on the CPU).
    if let Some((compute_h, msm_g1, msm_g2)) =
        sp1_gpu_cudart::sys::groth16_entry_points().filter(|_| !metal_groth16_armed)
    {
        let total = cuda_memory_info().map_or(0, |(_, total)| total as u64);
        sp1_recursion_gnark_ffi::ffi::set_groth16_gpu_hooks(compute_h, msm_g1, msm_g2, total);
        // On an RX 9070 XT the GPU's G2 MSM, after the G1 MSMs, beats the CPU's alongside them: a
        // Groth16 wrap of an RSP block took 7.2 s instead of 8.1.
        //
        // Metal arm (docs/metal-port/PLAN.md H3, W5 B5): not reached; Metal registers its
        // entry points in `metal_groth16` above.
        if sp1_gpu_cudart::sys::BACKEND == "hip" {
            sp1_recursion_gnark_ffi::ffi::set_groth16_g2_msm_on_gpu(true);
        }
        // And solves the circuit on it where the build has the solver (HIP) and its circuit data
        // can be had (see `Groth16Bn254Prover::prove_isolated`; SP1_GPU_R1CS_SOLVER=cpu does not).
        if let Some((create, solve, destroy)) = sp1_gpu_cudart::sys::r1cs_solver_entry_points() {
            sp1_recursion_gnark_ffi::ffi::set_groth16_gpu_r1cs_solver(create, solve, destroy);
        }
    }

    // A final-wrap GPU helper needs the memory of the shard prover's device caches too, which a
    // pool trim or a device reset does not return: rsp's PLONK helper otherwise ran out of memory.
    // (Their release also gives back the small blocks the streams keep for reuse.) With HIP and
    // SYCL, also the allocator's cached blocks, which the pool trim does not see (on HIP they go
    // back to the arena when there is one, which a helper cannot have either).
    sp1_recursion_gnark_ffi::device_caches::set_releaser(|| {
        sp1_gpu_cudart::release_device_caches(true);
        // The Groth16 prover's GPU R1CS solver, which it keeps between proofs.
        sp1_recursion_gnark_ffi::ffi::release_groth16_gpu_r1cs_solver();
        // And the tables its quotient keeps on this GPU.
        sp1_gpu_cudart::sys::release_groth16_tables();
        // SAFETY: takes nothing; waits for the device and frees blocks no one holds.
        unsafe { sp1_gpu_cudart::sys::runtime::cuda_release_cached_memory() };
        // Metal (docs/metal-port/PLAN.md V5, section 2.2 item 5): also the provers' idle pinned
        // trace buffers (1.46 GiB in the 24 GB tier), which the next shard of each prover
        // allocates again; then what stays GPU-resident, which gnark's peak sits beside in the
        // one unified pool (the recursion compose and deferred keys, G-MEM).
        #[cfg(target_os = "macos")]
        if let Some(breakdown) = sp1_gpu_cudart::sys::metal_alloc_breakdown() {
            let freed = sp1_gpu_shard_prover::idle_trace_buffers::release();
            let breakdown = sp1_gpu_cudart::sys::metal_alloc_breakdown().unwrap_or(breakdown);
            let bytes: usize = freed.iter().map(|n| n * std::mem::size_of::<u32>()).sum();
            tracing::info!(
                "Metal memory after the device-cache release: idle trace buffers freed {:.0} MiB \
                 (elements {freed:?}); {breakdown}",
                bytes as f64 / (1u64 << 20) as f64
            );
        }
    });
    // With SYCL, also after each Groth16 proof gnark makes in this process with this GPU's hooks:
    // what the wrap and Groth16 stages left cached otherwise pushed the next proof's buffers into
    // shared system memory on Windows. On a 12 GB Arc B580, fib 2M Groth16 proofs back to back
    // took 39, 92-146 s (the compressed STARK 9 s, then 70-146 s); with this, 39 then 30.5-30.7 s.
    // And with HIP where gnark makes the Groth16 proofs in this process (16 GB cards; see
    // `groth16_gpu` below): the quotient's tables (2 x 272 MiB) were then the only memory the
    // next proof found held that the first did not, and in the arena of an RX 9060 XT (13.25 GiB,
    // 448 MiB less than an RX 9070 XT's) the next fib 20M proof's first 2^28-element shard often
    // found no 2304 MiB block without them: 4 of 9 processes of three Groth16 proofs each failed
    // (one of them crashed). With this, 8 of 8 passed, and the later proofs of general-compute and
    // rsp took as long as without it.
    //
    // Metal arm (docs/metal-port/PLAN.md H3, V1′): on, on every tier. gnark's CPU prover (S11)
    // runs in this process and its ~14 GiB peak draws on the same unified pool as the allocator's
    // cached blocks and the device caches, so the next proof should find them returned. Assumed,
    // not measured (V3/V5).
    sp1_recursion_gnark_ffi::device_caches::set_release_after_groth16(
        is_metal()
            || sp1_gpu_cudart::sys::BACKEND == "sycl"
            || (sp1_gpu_cudart::sys::BACKEND == "hip" && gpu_memory_gb() <= 20),
    );
    // Metal only (docs/metal-port/PLAN.md V6): also before each, for gnark's peak (in the CPU
    // helper or in this process) not to sit beside the allocator's cached blocks in the one
    // unified pool. `SP1_METAL_RELEASE_BEFORE_GROTH16=0` turns it off.
    #[cfg(target_os = "macos")]
    {
        sp1_recursion_gnark_ffi::device_caches::set_release_before_groth16(is_metal());
        sp1_recursion_gnark_ffi::device_caches::set_gpu_resident_bytes(|| {
            sp1_gpu_cudart::sys::metal_alloc_resident_bytes().map(|(resident, _)| resident)
        });
        // And before each shrink-wrap task (PLAN.md section 2.2 item 5, V5): the core and compress
        // provers' idle trace buffers and the allocator's cached blocks, which the shrink and wrap
        // shards would otherwise sit beside. The device caches (preprocessed data) stay: the
        // release before gnark empties them. The next proof's shards allocate all of it again, as
        // after the release before gnark, which already frees the same buffers and blocks.
        // On every tier (4-6 ms measured; notes/V5.md). In a server proving several requests at
        // once (one shared node), it also frees the idle buffers and cached blocks of the other
        // proofs in flight, which re-allocate them: correct (a buffer a shard holds is never idle),
        // but that cost is not measured (PAR8).
        if is_metal() {
            sp1_recursion_gnark_ffi::device_caches::set_before_shrink_wrap(|| {
                let resident = || {
                    sp1_gpu_cudart::sys::metal_alloc_resident_bytes()
                        .map_or(0.0, |(resident, _)| resident as f64 / (1u64 << 30) as f64)
                };
                let before = resident();
                let started = std::time::Instant::now();
                let freed = sp1_gpu_shard_prover::idle_trace_buffers::release();
                // SAFETY: takes nothing; waits for the device and frees blocks no one holds.
                unsafe { sp1_gpu_cudart::sys::runtime::cuda_release_cached_memory() };
                let bytes: usize = freed.iter().map(|n| n * std::mem::size_of::<u32>()).sum();
                tracing::info!(
                    "Metal: released the compress pools before shrink-wrap in {:.0?}: idle trace \
                     buffers freed {:.0} MiB (elements {freed:?}); GPU-resident {before:.2} -> \
                     {:.2} GiB",
                    started.elapsed(),
                    bytes as f64 / (1u64 << 20) as f64,
                    resident()
                );
            });
        }
    }
    // HIP's arena holds the card's memory, out of a helper's reach: it gives an allocation back
    // only when that is wholly free, and only to make room for one of this process's blocks.
    // Metal has no arena (E-W0-7): 0 explicitly, without the call.
    if is_metal() {
        sp1_recursion_gnark_ffi::device_caches::set_arena_bytes(|| 0);
    } else {
        // SAFETY: takes nothing and reads the arena's size under its lock.
        sp1_recursion_gnark_ffi::device_caches::set_arena_bytes(|| unsafe {
            sp1_gpu_cudart::sys::runtime::sp1_hip_arena_bytes() as u64
        });
    }
    // A device reset before a wrap helper (SP1_GPU_RESET_BEFORE_WRAP) does not free the blocks the
    // prover took from the stream-ordered allocator, its keys among them; this does, first.
    // SAFETY: takes nothing; called only by a process about to reset its device, which uses the
    // blocks no more (their later frees do nothing).
    sp1_recursion_gnark_ffi::device_caches::set_live_blocks_freer(|| unsafe {
        sp1_gpu_cudart::sys::runtime::cuda_free_live_blocks() as u64
    });
    // Measuring and trimming GPU memory for that helper. On Linux the wrap paths find the CUDA or
    // HIP runtime library themselves; on Windows it is linked statically, and without these the
    // GPU Groth16 prover was never chosen ("free GPU memory is unknown"), while the GPU PLONK
    // prover's helper was started on any HIP or SYCL card, 16 GB ones too, where it ran the host
    // out of memory. HIP and SYCL allocate through their own caching allocator rather than the
    // memory pool, so their trim gives its cached blocks back instead, the pool's idle reserve on
    // CUDA: on an RX 9060 XT the pool trim alone freed nothing, and only the device caches'
    // release, which the next shards then upload again, made room.
    #[cfg(not(target_os = "linux"))]
    {
        sp1_recursion_gnark_ffi::device_caches::set_runtime(
            sp1_recursion_gnark_ffi::device_caches::Runtime {
                mem_get_info: || {
                    let (free, total) = sp1_gpu_cudart::cuda_memory_info().ok()?;
                    Some((free as u64, total as u64))
                },
                trim_memory_pool: || {
                    // Metal arm (docs/metal-port/PLAN.md H3, V1′): Metal takes this branch, as
                    // HIP and SYCL do: its caching allocator (H1a) gives its cached blocks back,
                    // and the mem-pool trim below is a no-op there.
                    if sp1_gpu_cudart::sys::BACKEND != "cuda" {
                        // SAFETY: takes nothing; waits for the device and frees blocks no one
                        // holds.
                        unsafe { sp1_gpu_cudart::sys::runtime::cuda_release_cached_memory() };
                    }
                    sp1_gpu_cudart::trim_default_mem_pool().is_ok()
                },
            },
        );
    }

    // The wrap prover keeps its proving key between Groth16/PLONK proofs (sp1-prover's WrapProver)
    // where the card has the memory for it: on a 32 GB Arc Pro B70 that saves ~3 s a proof, while
    // on a 16 GB Radeon RX 9070 XT the key's memory slowed the rest of each proof by more (19 s ->
    // 25 s). SP1_WRAP_PERSISTENT_PK set by the user decides either way.
    // On Metal the tier decides (the same rule on the working-set budget: off on the 24 GB tier).
    if std::env::var_os("SP1_WRAP_PERSISTENT_PK").is_none() {
        if let Some(tier) = metal {
            if !tier.wrap_persistent_pk {
                std::env::set_var("SP1_WRAP_PERSISTENT_PK", "0");
            }
        } else if let Ok((_, total)) = sp1_gpu_cudart::cuda_memory_info() {
            if total < 24 << 30 {
                std::env::set_var("SP1_WRAP_PERSISTENT_PK", "0");
            }
        }
    }

    // #3: permit count = max in-flight shards. Default 1 = single-shard
    // (today's behaviour); env `SP1_PROVE_OVERLAP_TRACEGEN` ≥ 1 raises it
    // in lockstep with the per-PK trace-buffer pool size (see
    // shard_prover::setup) so shard N+1's tracegen can start while shard N
    // still holds its buffer + permit.
    //
    // WARNING: empirically N=2 OOMs on a 32 GiB RTX 5090 (per-shard prove
    // allocates ~3-6 GiB single allocations; two concurrent shards exceed
    // VRAM). N>1 currently requires either a bigger GPU (e.g. 80 GiB H100)
    // or prove-side VRAM reduction work first — see #3 in
    // sp1-gpu/docs/5090_optimization_plan.md. Default 1 is always safe.
    let pool_size = std::env::var("SP1_PROVE_OVERLAP_TRACEGEN")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    if pool_size > 1 {
        tracing::warn!(
            target: "sp1_gpu_prover",
            pool_size,
            "SP1_PROVE_OVERLAP_TRACEGEN > 1 — N concurrent shards each hold \
             a ~2 GiB trace buffer plus 5-10 GiB of prove-side allocations; \
             empirically OOMs on a 32 GiB RTX 5090 at N=2. Use only on \
             GPUs with substantial VRAM headroom."
        );
    }
    let prover_permits = ProverSemaphore::new(pool_size);

    // Get the core options.
    let opts = local_gpu_opts();

    let core_prover = Arc::new(core_prover_and_verifier(scope.clone(), machine.clone()).await.0);

    // The memory-saving flags apply to all four provers, not just core.
    //
    // Upstream passes them to core and a literal `false` to recursion, shrink and wrap, so those
    // phases keep their LDE codewords and their materialized LogUp-GKR first layer. The tier only
    // shrinks the core threshold; the retained codewords in recursion (~2 GiB), shrink (~1 GiB) and
    // wrap (~2.5 GiB) are tier-blind, and the wrap's peak is what blocks a 16 GB card from finishing a
    // Groth16 proof. On larger cards both flags default off, so nothing changes there. (An RX 9070
    // XT proved an RSP block compressed 0.3 s faster with recursion's kept, but a general-compute
    // Groth16 run then ran out of memory in its second proof's core shard.)
    //
    // Correctness: `drop_ldes` only decides whether a codeword is kept or recomputed. The commitment
    // is taken before the drop (`FriCudaProver::encode_and_commit`), the recompute re-runs the same
    // `encode_batch`, and openings are checked against the committed tree, so a divergence would give
    // an invalid proof, not a different valid one. Setup is unaffected: `commit_multilinears` never
    // drops preprocessed traces.
    // TODO: tune this more precisely and make it a constant.
    //
    // The compress prover proves the ~70 small normalize/reduce proofs of a proof. Sharing the core
    // prover's stream and permit queues them behind core shards; with their own stream and permit
    // they run in the core prover's GPU gaps (host round trips, waits for host tracegen, H2D
    // copies): rsp-compressed -3.1 s on an RTX 5090, -5.8 s together with 8 core workers. Each
    // prover's buffers live on its own stream; the provers share only host data and the driver's
    // memory pool.
    let separate_recursion_stream = separate_recursion_stream();
    let (recursion_scope, recursion_permits) = if separate_recursion_stream {
        // A task kept alive for the life of the process, so the scope's stream stays valid.
        let (tx, rx) = tokio::sync::oneshot::channel::<TaskScope>();
        let _detached = scope.owner().spawn(move |t| async move {
            tx.send(t.clone()).ok();
            std::future::pending::<()>().await;
        });
        tracing::info!("compress prover on its own CUDA stream and permit");
        (rx.await.expect("recursion task scope"), ProverSemaphore::new(1))
    } else {
        (scope.clone(), prover_permits.clone())
    };
    let recursion_prover = Arc::new(recursion_prover_and_verifier(recursion_scope).await.0);

    // Metal: the shrink and wrap provers' trace buffers are allocated when they are first taken
    // (X4), so a compressed-mode server never holds the wrap prover's; the shrink program's setup
    // when the engine starts (`ShrinkProver::new` in sp1-prover) takes one shrink buffer.
    let lazy_shrink_wrap = lazy_shrink_wrap_buffers();

    let shrink_verifier = SP1CudaProverComponents::shrink_verifier();
    let shrink_prover = Arc::new(
        new_cuda_prover_with_buffers(
            &shrink_verifier,
            SHRINK_TRACE_ALLOCATION,
            trace_buffer_count(),
            lazy_shrink_wrap,
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope.clone(),
        )
        .await,
    );

    let wrap_verifier = SP1CudaProverComponents::wrap_verifier();
    let wrap_prover = Arc::new(
        new_cuda_prover_with_buffers(
            &wrap_verifier,
            WRAP_TRACE_ALLOCATION,
            trace_buffer_count(),
            lazy_shrink_wrap,
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope.clone(),
        )
        .await,
    );

    // The GPU Groth16 prover is for cards above the 16 GB tier, and for 16 GB CUDA cards, where its
    // helper streams its G1 point sets (`SP1_GROTH16_STREAM_SRS`) to fit beside this prover: on an
    // RTX 5060 Ti a Groth16 proof took 13.8 s with it against 18.5 s with gnark's CPU prover.
    // Other 16 GB cards use gnark's prover, as the v6.0.0 fork always did; on HIP it runs in
    // process with GPU hooks, which is faster there than the helper (RX 9060 XT: 19.5 s against
    // 36.9 s). Before each proof the recursion prover also checks that the card has the GPU
    // memory free for the GPU prover's helper (beside this prover's own state, once its memory
    // pool's idle reserve is given back) and the host has the memory, and uses the CPU prover if
    // not.
    // `gpu_memory_gb() > 20` is a total above 16 GiB on any backend (20 GB cards included, which
    // stream too); this adds the CUDA cards of 15-16 GiB.
    //
    // Metal arm (docs/metal-port/PLAN.md H3, W5 B5): false. This setting picks CUDA's
    // `groth16_gpu_helper` (sp1-gpu-groth16's sppark prover, a `compile_error!` on macOS), which
    // has no Metal build; the Metal tier's `groth16_gpu` instead places gnark's GPU prover on the
    // Metal entry points (`metal_groth16`, armed above), which `prove_isolated` uses.
    let cuda_16gb_card = sp1_gpu_cudart::sys::BACKEND == "cuda"
        && cuda_memory_info().is_ok_and(|(_, total)| total >= 15 << 30);
    let groth16_gpu = match metal {
        Some(_) => false,
        None => gpu_memory_gb() > 20 || cuda_16gb_card,
    };
    // The shrink prover keeps its proving key between proofs only where the card has the memory
    // for it, like the wrap prover above: on a 16 GB Radeon RX 9070 XT the key, held from
    // start-up, left HIP's arena without a 2 GiB range for the next proof's traces, and every
    // second compressed proof of a process failed out of device memory.
    let shrink_persistent_pk = match metal {
        Some(tier) => tier.shrink_persistent_pk,
        None => !cuda_memory_info().is_ok_and(|(_, total)| total < 24 << 30),
    };

    let base_builder = SP1WorkerBuilder::new_with_machine(machine)
        .with_core_opts(opts)
        .with_config(|config| {
            config.prover_config.recursion_prover_config.groth16_gpu = groth16_gpu;
            config.prover_config.recursion_prover_config.shrink_persistent_pk =
                shrink_persistent_pk;
            config.controller_config.groth16_gpu = groth16_gpu;
            // A core worker runs tracing, host tracegen, the core proof, its CPU verification and
            // then the shard's normalize (lift) proof before it takes the next shard. With the
            // upstream default of 4 workers all four are often in those CPU phases together and
            // the GPU permit sits idle (or is held while host tracegen finishes) between batches
            // of four core proofs. More workers keep a core shard's host tracegen running while
            // the normalize proofs of the previous batch hold the GPU. Pinned trace buffers are
            // still bounded by `trace_buffer_count()`; extra workers only add host-RAM records.
            // `SP1_WORKER_NUM_CORE_WORKERS` still overrides. Only with the compress prover on its
            // own stream, and only when the process has the host memory for the extra records.
            if std::env::var("SP1_WORKER_NUM_CORE_WORKERS").is_err()
                && more_core_workers(separate_recursion_stream)
            {
                config.prover_config.core_prover_config.num_core_workers = GPU_NUM_CORE_WORKERS;
            }
            // `SP1_WORKER_NORMALIZE_PROGRAM_CACHE_SIZE` still overrides.
            // Not on Metal, where the tier sets the cache (below).
            if std::env::var("SP1_WORKER_NORMALIZE_PROGRAM_CACHE_SIZE").is_err()
                && !is_metal()
                && sp1_recursion_gnark_ffi::host_memory::available()
                    .is_some_and(|bytes| bytes >= GPU_NORMALIZE_PROGRAM_CACHE_MIN_AVAILABLE_RAM)
            {
                config.prover_config.core_prover_config.normalize_program_cache_size =
                    GPU_NORMALIZE_PROGRAM_CACHE_SIZE;
            }
            // Metal: the tier's worker counts, buffers and normalize cache (X4, E-W0-10), each
            // only where its variable is unset. Upstream's 4 core workers, 8 recursion provers and
            // buffers of 4 and 8 have no backpressure on one unified memory pool.
            if let Some(tier) = metal {
                let is_set = |name: &str| std::env::var_os(name).is_some();
                apply_metal_worker_config(config, &tier, is_set);
                // O7: one more core worker than the tier's, behind the core-stage gate.
                if let Some(workers) = metal_core_overlap_workers(&tier, is_set) {
                    config.prover_config.core_prover_config.num_core_workers = workers;
                }
            }
        })
        .with_core_air_prover(core_prover, prover_permits.clone())
        .with_compress_air_prover(recursion_prover, recursion_permits)
        .with_shrink_air_prover(shrink_prover, prover_permits.clone())
        .with_wrap_air_prover(ReadyWrapProverBuilder::new(wrap_prover), prover_permits);

    #[cfg(feature = "experimental")]
    {
        if cfg!(feature = "mprotect") {
            return Ok(base_builder.without_vk_verification());
        }
        if let Ok(setting) = std::env::var("WITHOUT_VK_VERIFICATION") {
            if setting == "1" || setting == "true" {
                return Ok(base_builder.without_vk_verification());
            }
        }
    }
    Ok(base_builder)
}

/// Writes the Metal tier's worker settings into `config`, each only where `is_set` says its
/// `SP1_WORKER_*` variable is unset (`SP1WorkerConfig::new` has read the set ones).
pub fn apply_metal_worker_config(
    config: &mut sp1_prover::worker::SP1WorkerConfig,
    tier: &MetalTier,
    is_set: impl Fn(&str) -> bool,
) {
    let core = &mut config.prover_config.core_prover_config;
    if !is_set("SP1_WORKER_NUM_CORE_WORKERS") {
        core.num_core_workers = tier.num_core_workers;
    }
    if !is_set("SP1_WORKER_CORE_BUFFER_SIZE") {
        core.core_buffer_size = tier.core_buffer_size;
    }
    if !is_set("SP1_WORKER_NORMALIZE_PROGRAM_CACHE_SIZE") {
        core.normalize_program_cache_size = tier.normalize_program_cache_size;
    }
    let recursion = &mut config.prover_config.recursion_prover_config;
    if !is_set("SP1_WORKER_NUM_RECURSION_PROVER_WORKERS") {
        recursion.num_recursion_prover_workers = tier.num_recursion_prover_workers;
    }
    if !is_set("SP1_WORKER_RECURSION_PROVER_BUFFER_SIZE") {
        recursion.recursion_prover_buffer_size = tier.recursion_prover_buffer_size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_metal_trace_buffer_override_takes_1_to_4() {
        let n = |v: &str| metal_trace_buffers_override(Some(v.into()));
        assert_eq!(metal_trace_buffers_override(None), None);
        assert_eq!(n(""), None);
        assert_eq!(n("0"), None);
        assert_eq!(n("5"), None);
        assert_eq!(n("two"), None);
        assert_eq!(n("1"), Some(1));
        assert_eq!(n(" 2 "), Some(2));
        assert_eq!(n("4"), Some(4));
    }

    #[test]
    fn the_metal_core_overlap_setting_reads_on_and_off() {
        for default in [false, true] {
            let s = |v: Option<&str>| metal_core_overlap_setting(v, default);
            assert_eq!(s(None), default);
            assert_eq!(s(Some("")), default);
            assert_eq!(s(Some("2")), default);
            assert!(s(Some("1")) && s(Some("true")) && s(Some(" ON ")));
            assert!(!s(Some("0")) && !s(Some("false")) && !s(Some("Off")));
        }
    }

    #[test]
    fn the_metal_core_overlap_is_on_by_default_only_with_the_2p28_settings() {
        // O7 (notes/O7.md): measured within the memory figures only there (rule P4).
        let [small, mid, high] = crate::metal_tier::METAL_TIERS;
        assert_eq!(mid.element_threshold, 1 << 28);
        assert!(metal_core_overlap_default(&mid));
        assert!(!metal_core_overlap_default(&small));
        assert!(!metal_core_overlap_default(&high));
    }

    #[test]
    fn the_metal_core_overlap_adds_one_worker_behind_the_gate() {
        for tier in crate::metal_tier::METAL_TIERS {
            assert_eq!(core_overlap_workers(&tier, true, false), Some(tier.num_core_workers + 1));
            // Off, or an explicit SP1_WORKER_NUM_CORE_WORKERS: the tier's (or the user's) count.
            assert_eq!(core_overlap_workers(&tier, false, false), None);
            assert_eq!(core_overlap_workers(&tier, true, true), None);
        }
    }
}
