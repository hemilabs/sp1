//! V1′ (docs/metal-port/PLAN.md section 6 W1, gate "Setup on this Mac stays under the trace-buffer
//! cap; 16 GB budget refuses cleanly"): Metal sizing through the real runtime budget.
//!
//! The Metal working-set budget is read once per process, so every case runs this binary again
//! with `SP1_METAL_MAX_WORKING_SET_BYTES` (and the sizing variables) set. Only on Metal builds:
//! the tests return at once on other backends.
#![cfg(target_os = "macos")]

use std::process::Command;

use sp1_gpu_prover::{
    check_gpu_sizing, lazy_shrink_wrap_buffers, local_gpu_opts, metal_sizing,
    metal_tier::{startup_trace_buffer_bytes, METAL_MIN_BUDGET, METAL_TIERS},
    trace_buffer_count, trace_buffer_sizes, trace_buffers, try_local_gpu_opts,
};

const GIB: u64 = 1 << 30;
const CHILD: &str = "SP1_METAL_V1P_SIZING_CHILD";

/// Every variable the sizing reads; children start without any of them.
const SIZING_ENV: &[&str] = &[
    "SP1_METAL_MAX_WORKING_SET_BYTES",
    // T4's alias, read when the variable above is unset; gpu-run exports it (2 GiB under --light).
    "RISC0_METAL_MAX_WORKING_SET_BYTES",
    "SP1_METAL_HOST_RESERVE_BYTES",
    "SP1_METAL_BUDGET_SCOPE",
    "SP1_METAL_POOL_CACHE_BYTES",
    "SP1_GPU_ELEMENT_THRESHOLD",
    "ELEMENT_THRESHOLD",
    "TRACE_CHUNK_SLOTS",
    "SP1_GPU_DROP_LDES",
    "SP1_GPU_RECOMPUTE_FIRST_LAYER",
    "SP1_GPU_RECURSION_STREAM",
    "SP1_WORKER_RECORD_TURNS",
    // Z0's selector.
    "SP1_METAL_TIER_SETTINGS",
];

fn metal() -> bool {
    sp1_gpu_cudart::sys::BACKEND == "metal"
}

fn is_child() -> bool {
    std::env::var_os(CHILD).is_some()
}

fn run_child(test: &str, env: &[(&str, &str)]) -> String {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([test, "--exact", "--nocapture", "--test-threads=1"]).env(CHILD, "1");
    for var in SIZING_ENV {
        cmd.env_remove(var);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && text.contains("1 passed"), "{test} with {env:?}:\n{text}");
    eprint!("{text}");
    text
}

fn env_u64(name: &str) -> u64 {
    std::env::var(name).unwrap().parse().unwrap()
}

/// The parent: each case in a child process of its own.
#[test]
fn metal_sizing_cases() {
    if !metal() || is_child() {
        return;
    }
    // A 16 GB Mac: 10.7 GiB of working set (PLAN 2.1), and one byte under the floor.
    let sixteen_gb = (10.7 * GIB as f64) as u64;
    for budget in [sixteen_gb, METAL_MIN_BUDGET - 1] {
        run_child("child_refuses", &[("SP1_METAL_MAX_WORKING_SET_BYTES", &budget.to_string())]);
    }
    // This Mac with no budget set, and the simulated 24 GB (16 GiB) and 32-48 GB tiers.
    run_child("child_tier", &[("V1P_EXPECT_TIER", "1")]);
    run_child(
        "child_tier",
        &[("SP1_METAL_MAX_WORKING_SET_BYTES", "16G"), ("V1P_EXPECT_TIER", "0")],
    );
    run_child(
        "child_tier",
        &[("SP1_METAL_MAX_WORKING_SET_BYTES", "14G"), ("V1P_EXPECT_TIER", "0")],
    );
    run_child(
        "child_tier",
        &[("SP1_METAL_MAX_WORKING_SET_BYTES", "24G"), ("V1P_EXPECT_TIER", "1")],
    );
    // E-W0-1: which variable takes effect on the GPU path.
    // `SP1_GPU_ELEMENT_THRESHOLD` below the tier caps it.
    run_child(
        "child_threshold",
        &[("SP1_GPU_ELEMENT_THRESHOLD", "100000000"), ("V1P_EXPECT_THRESHOLD", "100000000")],
    );
    // Above the tier it is capped to the tier.
    run_child(
        "child_threshold",
        &[("SP1_GPU_ELEMENT_THRESHOLD", "402653184"), ("V1P_EXPECT_THRESHOLD", "268435456")],
    );
    // The CPU-path `ELEMENT_THRESHOLD` has no effect on the GPU path.
    run_child(
        "child_threshold",
        &[("ELEMENT_THRESHOLD", "50000000"), ("V1P_EXPECT_THRESHOLD", "268435456")],
    );
    // And on the 24 GB tier.
    run_child(
        "child_threshold",
        &[("SP1_METAL_MAX_WORKING_SET_BYTES", "16G"), ("V1P_EXPECT_THRESHOLD", "134217728")],
    );
    // The overrides still work on Metal.
    run_child(
        "child_overrides",
        &[
            ("TRACE_CHUNK_SLOTS", "3"),
            ("SP1_GPU_DROP_LDES", "0"),
            ("SP1_GPU_RECOMPUTE_FIRST_LAYER", "false"),
        ],
    );
}

/// Z0: `SP1_METAL_TIER_SETTINGS` forces either setting through the real runtime budget, whatever
/// the budget's own tier, and is refused when invalid or below the 24 GB tier's floor.
#[test]
fn metal_tier_settings_selector() {
    if !metal() || is_child() {
        return;
    }
    const SEL: &str = "SP1_METAL_TIER_SETTINGS";
    // This Mac's own budget (28.08 GiB, the 2^28 tier by budget) forced to 2^27, and the 24 GB
    // tier's budget forced to 2^28; auto and empty keep the budget's tier.
    run_child("child_tier", &[(SEL, "2^27"), ("V1P_EXPECT_TIER", "0")]);
    run_child("child_tier", &[(SEL, "2^28"), ("V1P_EXPECT_TIER", "1")]);
    run_child("child_tier", &[(SEL, "auto"), ("V1P_EXPECT_TIER", "1")]);
    run_child(
        "child_tier",
        &[(SEL, "2^28"), ("SP1_METAL_MAX_WORKING_SET_BYTES", "16G"), ("V1P_EXPECT_TIER", "1")],
    );
    run_child(
        "child_tier",
        &[(SEL, ""), ("SP1_METAL_MAX_WORKING_SET_BYTES", "16G"), ("V1P_EXPECT_TIER", "0")],
    );
    // The forced row's threshold and record gate reach the prover's options.
    run_child("child_threshold", &[(SEL, "2^27"), ("V1P_EXPECT_THRESHOLD", "134217728")]);
    run_child(
        "child_threshold",
        &[
            (SEL, "2^28"),
            ("SP1_METAL_MAX_WORKING_SET_BYTES", "16G"),
            ("V1P_EXPECT_THRESHOLD", "268435456"),
        ],
    );
    run_child("child_record_turns", &[(SEL, "2^27"), ("V1P_EXPECT_CAP", "2")]);
    // D2: a 16 GB Mac is refused whatever the selector says.
    let sixteen_gb = ((10.7 * GIB as f64) as u64).to_string();
    for sel in ["2^27", "2^28"] {
        run_child("child_refuses", &[(SEL, sel), ("SP1_METAL_MAX_WORKING_SET_BYTES", &sixteen_gb)]);
    }
    // The 2^28 row's allocator cache cap gives way to a set SP1_METAL_POOL_CACHE_BYTES.
    run_child("child_pool_cache_env_wins", &[(SEL, "2^28"), ("SP1_METAL_POOL_CACHE_BYTES", "1G")]);
    // Any other value is refused, never taken as auto.
    for sel in ["2^29", "27", "fast"] {
        run_child("child_refuses_tier_settings", &[(SEL, sel)]);
    }
}

#[test]
fn child_pool_cache_env_wins() {
    if !is_child() {
        return;
    }
    let tier = metal_sizing().unwrap();
    assert!(tier.pool_cache_bytes.is_some());
    sp1_gpu_prover::register_metal_pool_cache(&tier);
    assert_eq!(sp1_gpu_cudart::sys::metal_pool_cache_cap(), Some(GIB));
}

#[test]
fn child_refuses_tier_settings() {
    if !is_child() {
        return;
    }
    let err = check_gpu_sizing().unwrap_err();
    assert!(err.invalid_tier_settings);
    assert_eq!(metal_sizing().unwrap_err(), err);
    assert_eq!(try_local_gpu_opts().unwrap_err(), err);
    let msg = err.to_string();
    assert!(msg.contains("SP1_METAL_TIER_SETTINGS must be one of 2^27, 2^28 or auto"), "{msg}");
    eprintln!("refusal: {msg}");
}

/// E-W0-10: the final wrap's host-memory choices are made from the working-set budget on Metal.
#[test]
fn metal_host_memory_query() {
    if !metal() || is_child() {
        return;
    }
    run_child("child_host_memory", &[]);
    run_child("child_host_memory", &[("SP1_METAL_MAX_WORKING_SET_BYTES", "16G")]);
    // The phys_footprint term: with no reserve and the allocator's bytes only, the budget's free
    // bytes are the whole budget, so the footprint term is the smaller one.
    run_child(
        "child_host_memory_footprint",
        &[("SP1_METAL_BUDGET_SCOPE", "allocator"), ("SP1_METAL_HOST_RESERVE_BYTES", "0")],
    );
}

/// E-W0-10: the record gate (sp1-prover's core shard records traced at once) takes its default
/// from the tier on Metal, not from the falling host-memory figure.
#[test]
fn metal_record_turns() {
    if !metal() || is_child() {
        return;
    }
    // This Mac's tier, then the 24 GB tier.
    run_child("child_record_turns", &[("V1P_EXPECT_CAP", "3")]);
    // With the figure below 24 GiB, as after the worker's start-up buffers (a 6 GiB host reserve
    // stands in for them here, allocating nothing): the memory term would give 2, the tier keeps 3.
    run_child(
        "child_record_turns",
        &[
            ("SP1_METAL_HOST_RESERVE_BYTES", "6G"),
            ("V1P_EXPECT_CAP", "3"),
            ("V1P_EXPECT_MEMORY_TERM", "2"),
        ],
    );
    run_child(
        "child_record_turns",
        &[("SP1_METAL_MAX_WORKING_SET_BYTES", "16G"), ("V1P_EXPECT_CAP", "2")],
    );
}

/// The parent of the allocation test, separate so that it can run under an exclusive gpu-run: it
/// allocates the start-up trace buffers of this Mac's tier (about 3 GiB of shared buffers).
#[test]
#[ignore = "allocates ~3 GiB of shared buffers: run alone, under an exclusive gpu-run"]
fn metal_startup_trace_buffers() {
    if !metal() || is_child() {
        return;
    }
    // This Mac's own budget, then the 24 GB tier. Allocator scope: the in-use bytes are exactly
    // the allocator's.
    run_child("child_startup_buffers", &[("SP1_METAL_BUDGET_SCOPE", "allocator")]);
    run_child(
        "child_startup_buffers",
        &[("SP1_METAL_BUDGET_SCOPE", "allocator"), ("SP1_METAL_MAX_WORKING_SET_BYTES", "16G")],
    );
}

#[test]
fn child_refuses() {
    if !is_child() {
        return;
    }
    let budget = env_u64("SP1_METAL_MAX_WORKING_SET_BYTES");
    let err = check_gpu_sizing().unwrap_err();
    assert_eq!(err.budget, budget);
    assert_eq!(err.min_budget, METAL_MIN_BUDGET);
    assert_eq!(metal_sizing().unwrap_err(), err);
    let opts_err = try_local_gpu_opts().unwrap_err();
    assert_eq!(opts_err, err);
    let msg = err.to_string();
    assert!(msg.contains("16 GB of memory are not supported"), "{msg}");
    eprintln!("refusal at {budget} bytes: {msg}");
}

#[test]
fn child_tier() {
    if !is_child() {
        return;
    }
    let expect: usize = env_u64("V1P_EXPECT_TIER") as usize;
    let tier = METAL_TIERS[expect];
    check_gpu_sizing().unwrap();
    assert_eq!(metal_sizing().unwrap(), tier);
    // Z0: the tier's allocator cache cap, once registered (half the budget when it has none).
    let (_, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    let half = total as u64 / 2;
    assert_eq!(sp1_gpu_cudart::sys::metal_pool_cache_cap(), Some(half));
    sp1_gpu_prover::register_metal_pool_cache(&tier);
    let want = tier.pool_cache_bytes.map_or(half, |c| c.min(half));
    assert_eq!(sp1_gpu_cudart::sys::metal_pool_cache_cap(), Some(want));
    let opts = try_local_gpu_opts().unwrap();
    assert_eq!(opts.sharding_threshold.element_threshold, tier.element_threshold);
    assert!(opts.drop_ldes && opts.recompute_gkr_trace);
    assert_eq!(opts.trace_chunk_slots, 2);
    assert_eq!(trace_buffer_count(), tier.trace_buffers);
    assert!(lazy_shrink_wrap_buffers());
    let (_, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    eprintln!(
        "budget {total} bytes ({:.2} GiB) -> tier {:?}: threshold {}, {} trace buffers",
        total as f64 / GIB as f64,
        tier.name,
        tier.element_threshold,
        tier.trace_buffers
    );
}

#[test]
fn child_threshold() {
    if !is_child() {
        return;
    }
    let opts = local_gpu_opts();
    assert_eq!(opts.sharding_threshold.element_threshold, env_u64("V1P_EXPECT_THRESHOLD"));
}

#[test]
fn child_overrides() {
    if !is_child() {
        return;
    }
    let opts = local_gpu_opts();
    assert_eq!(opts.trace_chunk_slots, 3);
    assert!(!opts.drop_ldes);
    assert!(!opts.recompute_gkr_trace);
}

/// Allocates what the worker builder allocates for trace buffers before any proof (the four
/// provers' pools, through the same `trace_buffers` helper and sizes), and measures it through the
/// runtime's `cuda_mem_get_info`.
#[test]
fn child_startup_buffers() {
    if !is_child() {
        return;
    }
    let in_use = || {
        let (free, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
        (total - free) as u64
    };
    let opts = local_gpu_opts();
    let sizes = trace_buffer_sizes(&opts);
    let count = trace_buffer_count();
    let lazy = lazy_shrink_wrap_buffers();
    let before = in_use();
    let core = trace_buffers::<u32>(sizes.core, count, false);
    let recursion = trace_buffers::<u32>(sizes.recursion, count, false);
    let shrink = trace_buffers::<u32>(sizes.shrink, count, lazy);
    let wrap = trace_buffers::<u32>(sizes.wrap, count, lazy);
    let bytes = in_use() - before;
    let expected = startup_trace_buffer_bytes(sizes, count, lazy);
    assert!(lazy);
    assert!(shrink.iter().chain(&wrap).all(|b| b.capacity() == 0));
    assert!(core.iter().all(|b| b.capacity() == sizes.core));
    // Pinned blocks are whole pages.
    assert!(
        bytes >= expected && bytes <= expected + 4 * count as u64 * 16384,
        "{bytes} {expected}"
    );
    assert!(bytes <= 4 * GIB, "start-up trace buffers {bytes} bytes");
    // The shrink program's setup at engine start (`ShrinkProver::new`) takes one shrink buffer from
    // the lazy pool, which then grows it: what Setup holds once the engine has started. This is a
    // model of the builder's pools (the real builder needs H1b's TaskScope); T3/V2 re-measure on
    // the real Setup.
    let shrink_setup = trace_buffers::<u32>(sizes.shrink, 1, false);
    let with_setup = in_use() - before;
    assert!(
        with_setup >= bytes + sizes.shrink as u64 * 4
            && with_setup <= bytes + sizes.shrink as u64 * 4 + 16384,
        "{with_setup} {bytes}"
    );
    assert!(with_setup <= 4 * GIB, "start-up trace buffers with the shrink setup {with_setup}");
    // CUDA's sizing on this Mac: 402,653,184 elements and 4 eager buffers per prover.
    let cuda_sizes =
        sp1_gpu_prover::metal_tier::TraceBufferSizes { core: 402_653_184 + (1 << 21), ..sizes };
    let cuda = startup_trace_buffer_bytes(cuda_sizes, 4, false);
    eprintln!(
        "start-up trace buffers: {bytes} bytes ({:.2} GiB) measured, {expected} predicted; \
         {with_setup} bytes ({:.2} GiB) with the shrink setup's buffer; CUDA sizing on this Mac \
         would allocate {cuda} bytes ({:.2} GiB)",
        bytes as f64 / GIB as f64,
        with_setup as f64 / GIB as f64,
        cuda as f64 / GIB as f64
    );
    drop((core, recursion, shrink, wrap, shrink_setup));
}

/// gnark-ffi's `host_memory::available()` is the host's Mach VM figure on macOS until the Metal
/// prover registers its query (V2, S10: free and inactive pages, below the host's RAM), then the
/// working-set budget's figure: the budget's free bytes, less what this process allocates or
/// touches.
#[test]
fn child_host_memory() {
    if !is_child() {
        return;
    }
    use sp1_recursion_gnark_ffi::host_memory;
    let memsize: u64 = String::from_utf8(
        std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .expect("sysctl")
            .stdout,
    )
    .unwrap()
    .trim()
    .parse()
    .unwrap();
    let mach = host_memory::available().expect("the Mach figure before the registration");
    assert!(mach > 0 && mach < memsize, "{mach} of {memsize}");
    sp1_gpu_prover::register_metal_host_memory();
    let (free, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    let a0 = host_memory::available().expect("registered");
    assert_eq!(host_memory::available_on_any_host().map(|a| a <= a0 + GIB), Some(true));
    assert!(a0 <= free as u64, "{a0} {free}");
    // What the final wrap decides from it (sp1-prover's `release_recycled_event_buffers_if_short`
    // below 64 GiB; gnark-ffi's CPU helper heap limit below 18 GiB).
    assert!(a0 < 64 * GIB);
    // A shared buffer the allocator holds counts, touched or not (512 MiB: a --light run).
    let held = trace_buffers::<u32>(1 << 27, 1, false);
    let a1 = host_memory::available().unwrap();
    assert!(a1 + GIB / 2 <= a0 + 16384, "{a0} -> {a1} after a 512 MiB buffer");
    // So does heap memory this process touches (its phys_footprint).
    let heap = vec![1u8; 1 << 29];
    let a2 = host_memory::available().unwrap();
    assert!(a2 <= (total as u64).saturating_sub(GIB / 2), "{a2} {total}");
    eprintln!(
        "host memory available: Mach figure {mach} bytes before the registration; {a0} bytes ({:.2} GiB) of a {total}-byte budget; {a1} with a \
         512 MiB buffer; {a2} with 512 MiB of heap touched besides; CPU helper heap limit below 18 \
         GiB: {}",
        a0 as f64 / GIB as f64,
        if a0 < 18 * GIB { "yes" } else { "no" }
    );
    drop((held, heap));
}

/// The footprint half of the host-memory figure: heap this process touches lowers it, by what it
/// touched, when the budget's free bytes do not already count it.
#[test]
fn child_host_memory_footprint() {
    if !is_child() {
        return;
    }
    use sp1_recursion_gnark_ffi::host_memory;
    sp1_gpu_prover::register_metal_host_memory();
    let (free, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    assert_eq!(free, total, "allocator scope, no reserve, nothing allocated");
    let a1 = host_memory::available().unwrap();
    assert!(a1 < total as u64, "the footprint term applies: {a1} {total}");
    let heap = vec![1u8; 1 << 29];
    let a2 = host_memory::available().unwrap();
    // 512 MiB touched lowers the figure by at least that, less a 16 MiB slack for what the
    // allocator may give back meanwhile, and by no more than 64 MiB on top.
    let fall = a1.saturating_sub(a2);
    assert!(fall + (16 << 20) >= GIB / 2 && fall <= GIB / 2 + (64 << 20), "{a1} -> {a2}");
    let (free_after, _) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    assert_eq!(free_after, total, "the heap is not in the budget's free bytes");
    eprintln!(
        "footprint term: {a1} bytes, {a2} with 512 MiB of heap touched (a drop of {fall} \
         bytes); the budget's free bytes stayed {free_after}"
    );
    drop(std::hint::black_box(heap));
}

/// The record gate's default on Metal: the tier's cap and the core-count rule, whatever the
/// host-memory figure says (it falls with the start-up buffers; 512 MiB held here).
#[test]
fn child_record_turns() {
    if !is_child() {
        return;
    }
    let cap = env_u64("V1P_EXPECT_CAP") as usize;
    let tier = metal_sizing().unwrap();
    assert_eq!(tier.max_record_turns, cap);
    let cores = std::thread::available_parallelism().unwrap().get();
    // Before anything registers: macOS's memory is unknown, the core-count rule alone.
    let by_cores = (cores / 8).max((cores / 4).min(3)).max(2);
    assert_eq!(sp1_prover::worker::default_worker_record_turns(), by_cores);
    sp1_gpu_prover::register_metal_host_memory();
    sp1_gpu_prover::register_metal_record_turns(&tier);
    let held = trace_buffers::<u32>(1 << 27, 1, false);
    let available = sp1_recursion_gnark_ffi::host_memory::available().unwrap();
    let turns = sp1_prover::worker::default_worker_record_turns();
    assert_eq!(turns, by_cores.min(cap).max(2));
    let memory_term = by_cores.min((available / (8 * GIB)) as usize).max(2);
    if let Ok(expect) = std::env::var("V1P_EXPECT_MEMORY_TERM") {
        assert_eq!(memory_term, expect.parse::<usize>().unwrap(), "{available}");
        assert_ne!(turns, memory_term, "the tier decides, not the figure");
    }
    eprintln!(
        "record turns: {turns} ({cores} cores, tier cap {cap}); host-memory figure {available} \
         bytes ({:.2} GiB) with 512 MiB held, which by 8 GiB a turn would give {memory_term}",
        available as f64 / GIB as f64
    );
    drop(held);
}
