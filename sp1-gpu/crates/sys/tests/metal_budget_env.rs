//! H1a: the working-set budget from the environment (`SP1_METAL_MAX_WORKING_SET_BYTES`,
//! `SP1_METAL_HOST_RESERVE_BYTES`, `SP1_METAL_POOL_CACHE_BYTES`, `SP1_METAL_BUDGET_SCOPE`), which
//! is read once per process: the test runs this binary again with the variables set.
//! T4: the `RISC0_METAL_MAX_WORKING_SET_BYTES` alias that `~/zkminer/bin/gpu-run` exports.
#![cfg(all(target_os = "macos", metal_backend))]

use std::{ffi::c_void, process::Command, ptr};

use sp1_gpu_sys::{
    metal::{
        alloc::{self, AllocError, OUT_OF_MEMORY, SUCCESS},
        budget::{self, BudgetScope, LimitSource},
    },
    runtime::{cuda_malloc_async, cuda_mem_get_info, CudaStreamHandle},
};

const MIB: u64 = 1 << 20;
const CHILD: &str = "SP1_METAL_H1A_BUDGET_CHILD";

#[test]
fn byte_counts_parse_with_binary_suffixes() {
    use budget::parse_bytes;
    assert_eq!(parse_bytes("4096"), Some(4096));
    assert_eq!(parse_bytes(" 4K "), Some(4096));
    assert_eq!(parse_bytes("512M"), Some(512 << 20));
    assert_eq!(parse_bytes("16G"), Some(16 << 30));
    assert_eq!(parse_bytes("16GiB"), Some(16 << 30));
    assert_eq!(parse_bytes("16gb"), Some(16 << 30));
    assert_eq!(parse_bytes("1T"), Some(1 << 40));
    for bad in ["", "0", "G", "-1", "1.5G", "12X", "16 GB GB", "99999999999T"] {
        assert_eq!(parse_bytes(bad), None, "{bad:?}");
    }
}

fn run_child(test: &str, env: &[(&str, &str)]) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([test, "--exact", "--nocapture", "--test-threads=1"]).env(CHILD, "1");
    for var in [
        budget::MAX_WORKING_SET_ENV,
        budget::MAX_WORKING_SET_ALIAS_ENV,
        budget::HOST_RESERVE_ENV,
        budget::POOL_CAP_ENV,
        budget::BUDGET_SCOPE_ENV,
    ] {
        cmd.env_remove(var);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && text.contains("1 passed"), "{test} with {env:?}:\n{text}");
}

#[test]
fn environment_sets_the_budget() {
    if std::env::var(CHILD).is_ok() {
        return;
    }
    run_child(
        "child_env_budget",
        &[
            (budget::MAX_WORKING_SET_ENV, "64M"),
            (budget::HOST_RESERVE_ENV, "8MiB"),
            (budget::POOL_CAP_ENV, "0"),
            (budget::BUDGET_SCOPE_ENV, "allocator"),
        ],
    );
    run_child("child_defaults", &[]);
    run_child(
        "child_malformed_is_ignored",
        &[(budget::MAX_WORKING_SET_ENV, "lots"), (budget::BUDGET_SCOPE_ENV, "hal")],
    );
    run_child("child_above_device_is_capped", &[(budget::MAX_WORKING_SET_ENV, "1T")]);
}

/// Z0: the prover's tier sets the cache cap when `SP1_METAL_POOL_CACHE_BYTES` is unset; the
/// variable still decides, and the default never goes above half the budget.
#[test]
fn the_tier_sets_the_pool_cap_default() {
    if std::env::var(CHILD).is_ok() {
        return;
    }
    let scope = (budget::BUDGET_SCOPE_ENV, "allocator");
    run_child("child_pool_cap_default", &[(budget::MAX_WORKING_SET_ENV, "64M"), scope]);
    run_child(
        "child_pool_cap_env_beats_the_default",
        &[(budget::MAX_WORKING_SET_ENV, "64M"), (budget::POOL_CAP_ENV, "24M"), scope],
    );
}

#[test]
fn child_pool_cap_default() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let cap = || budget::budget().unwrap().pool_cap;
    assert_eq!(cap(), 32 * MIB);
    budget::set_pool_cap_default(Some(4 * MIB));
    assert_eq!(cap(), 4 * MIB);
    budget::set_pool_cap_default(Some(0));
    assert_eq!(cap(), 0);
    // Never above half the budget.
    budget::set_pool_cap_default(Some(48 * MIB));
    assert_eq!(cap(), 32 * MIB);
    sp1_gpu_sys::metal_set_pool_cache_default(Some(8 * MIB));
    assert_eq!(cap(), 8 * MIB);
    // A freed block past the cap is released, not cached: with an 8 MiB cap a 16 MiB block
    // leaves the cache empty.
    let s = CudaStreamHandle(ptr::without_provenance_mut(1));
    unsafe {
        let mut p: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut p, 16 * MIB as usize, s) == SUCCESS);
        assert!(sp1_gpu_sys::runtime::cuda_free_async(p, s) == SUCCESS);
    }
    assert_eq!(alloc::stats().cached_bytes, 0);
    budget::set_pool_cap_default(None);
    assert_eq!(cap(), 32 * MIB);
}

#[test]
fn child_pool_cap_env_beats_the_default() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    budget::set_pool_cap_default(Some(4 * MIB));
    assert_eq!(budget::budget().unwrap().pool_cap, 24 * MIB);
}

/// T4: gpu-run's variable sets the budget when the SP1 one is unset or malformed, and never
/// beats a valid SP1 value.
#[test]
fn the_gpu_run_alias_sets_the_budget() {
    if std::env::var(CHILD).is_ok() {
        return;
    }
    let (sp1, alias) = (budget::MAX_WORKING_SET_ENV, budget::MAX_WORKING_SET_ALIAS_ENV);
    let scope = (budget::BUDGET_SCOPE_ENV, "allocator");
    run_child("child_alias_budget", &[(alias, "64M"), scope]);
    run_child("child_sp1_beats_the_alias", &[(sp1, "64M"), (alias, "96MiB"), scope]);
    run_child("child_alias_budget", &[(sp1, "lots"), (alias, "64M"), scope]);
    run_child("child_alias_above_device_is_capped", &[(alias, "1T")]);
    run_child("child_malformed_is_ignored", &[(sp1, "lots"), (alias, "0")]);
    run_child("child_malformed_is_ignored", &[(alias, "2 GiB please")]);
}

#[test]
fn child_alias_budget() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let b = budget::budget().unwrap();
    assert_eq!((b.limit, b.source, b.pool_cap), (64 * MIB, LimitSource::AliasEnv, 32 * MIB));
    // The alias is enforced, not only reported: 48 MiB fits, 32 MiB more does not.
    let s = CudaStreamHandle(ptr::without_provenance_mut(1));
    unsafe {
        let (mut free, mut total) = (0usize, 0usize);
        assert!(cuda_mem_get_info(&mut free, &mut total) == SUCCESS);
        assert_eq!(total as u64, 64 * MIB);
        let mut p: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut p, 48 * MIB as usize, s) == SUCCESS);
        let mut q: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut q, 32 * MIB as usize, s) == OUT_OF_MEMORY);
        let err = alloc::last_error();
        assert!(matches!(err, Some(AllocError::OverBudget { limit, .. }) if limit == 64 * MIB));
        // The refusal names both variables.
        let text = err.unwrap().to_string();
        assert!(text.contains(budget::MAX_WORKING_SET_ENV), "{text}");
        assert!(text.contains(budget::MAX_WORKING_SET_ALIAS_ENV), "{text}");
        assert!(sp1_gpu_sys::runtime::cuda_free_async(p, s) == SUCCESS);
    }
}

#[test]
fn child_sp1_beats_the_alias() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let b = budget::budget().unwrap();
    assert_eq!((b.limit, b.source), (64 * MIB, LimitSource::Env));
}

#[test]
fn child_alias_above_device_is_capped() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let b = budget::budget().unwrap();
    assert_eq!((b.limit, b.source), (b.device_working_set, LimitSource::AliasEnv));
}

/// T4: whatever this process inherits (from `gpu-run`'s class, `--budget`, `--no-budget`'s SP1
/// ceiling or the caller), the budget is the SP1 variable, else the alias, else the device's.
/// `scratch/sp1/W1/T4/tests/real_classes.sh` runs it under each gpu-run configuration.
#[test]
fn gpu_run_class_budget_applies() {
    if std::env::var(CHILD).is_ok() {
        return;
    }
    let b = budget::budget().unwrap();
    let sp1 = std::env::var(budget::MAX_WORKING_SET_ENV).ok().and_then(|v| budget::parse_bytes(&v));
    let alias =
        std::env::var(budget::MAX_WORKING_SET_ALIAS_ENV).ok().and_then(|v| budget::parse_bytes(&v));
    let mode = std::env::var("GPU_RUN_MODE").unwrap_or_default();
    let expected = match (sp1, alias) {
        (Some(v), _) => (v.min(b.device_working_set), LimitSource::Env),
        (None, Some(v)) => (v.min(b.device_working_set), LimitSource::AliasEnv),
        (None, None) => (b.device_working_set, LimitSource::Device),
    };
    println!(
        "GPU_RUN_MODE={mode:?}: budget {} B ({:.2} GiB) from {:?}",
        b.limit,
        b.limit as f64 / (1u64 << 30) as f64,
        b.source
    );
    assert_eq!((b.limit, b.source), expected);
}

#[test]
fn child_env_budget() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let b = budget::budget().unwrap();
    assert_eq!((b.limit, b.source), (64 * MIB, LimitSource::Env));
    assert_eq!((b.host_reserve, b.pool_cap, b.scope), (8 * MIB, 0, BudgetScope::Allocator));
    let s = CudaStreamHandle(ptr::without_provenance_mut(1));
    unsafe {
        let (mut free, mut total) = (0usize, 0usize);
        assert!(cuda_mem_get_info(&mut free, &mut total) == SUCCESS);
        assert_eq!((free as u64, total as u64), (56 * MIB, 64 * MIB));
        let mut p: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut p, 48 * MIB as usize, s) == SUCCESS);
        let mut q: *mut c_void = ptr::null_mut();
        assert!(cuda_malloc_async(&mut q, 32 * MIB as usize, s) == OUT_OF_MEMORY);
        assert!(matches!(alloc::last_error(), Some(AllocError::OverBudget { .. })));
        // A zero cache cap: freed blocks are released at once.
        assert!(sp1_gpu_sys::runtime::cuda_free_async(p, s) == SUCCESS);
        assert_eq!(alloc::stats().cached_bytes, 0);
    }
}

#[test]
fn child_defaults() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let b = budget::budget().unwrap();
    let device = alloc::device().unwrap();
    assert_eq!(
        (b.limit, b.source),
        (device.recommended_max_working_set_size(), LimitSource::Device)
    );
    assert_eq!(b.max_buffer_length, device.max_buffer_length());
    assert_eq!(b.host_reserve, budget::DEFAULT_HOST_RESERVE);
    assert_eq!((b.pool_cap, b.scope), (b.limit / 2, BudgetScope::Device));
    println!(
        "recommendedMaxWorkingSetSize {} ({:.2} GiB), maxBufferLength {}",
        b.limit,
        b.limit as f64 / (1u64 << 30) as f64,
        b.max_buffer_length
    );
}

#[test]
fn child_malformed_is_ignored() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let b = budget::budget().unwrap();
    assert_eq!((b.source, b.scope), (LimitSource::Device, BudgetScope::Device));
}

#[test]
fn child_above_device_is_capped() {
    if std::env::var(CHILD).is_err() {
        return;
    }
    let b = budget::budget().unwrap();
    assert_eq!((b.limit, b.source), (b.device_working_set, LimitSource::Env));
}
