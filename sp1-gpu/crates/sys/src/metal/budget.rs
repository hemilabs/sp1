//! The Metal working-set budget (`docs/metal-port/PLAN.md` sections 2.2 and 3.7; item H1a).
//!
//! On a Mac the GPU and the host share one memory pool, so the allocator works against a single
//! budget: `SP1_METAL_MAX_WORKING_SET_BYTES` when it is set (capped at the device's
//! `recommendedMaxWorkingSetSize`), else its alias `RISC0_METAL_MAX_WORKING_SET_BYTES` (the name
//! `~/zkminer/bin/gpu-run` exports for every run class; item T4), else
//! `recommendedMaxWorkingSetSize` itself. An allocation
//! that would take the process past it fails with an out-of-memory error, after the allocator has
//! evicted its cached blocks, instead of running into the OS memory-pressure path.
//! `cuda_mem_get_info` reports `(budget - in use - host reserve, budget)`.

use std::sync::{
    atomic::{AtomicU64, AtomicU8, Ordering},
    OnceLock,
};

/// An artificial working-set budget in bytes, e.g. `11489037516`, `16G`, `16GiB`, `512M` (binary
/// suffixes: K = 1024). It simulates a smaller Mac: 10.7 GiB for 16 GB, 16-18 GiB for 24 GB,
/// 28 GiB for 36 GB (PLAN section 3.7). A value above `recommendedMaxWorkingSetSize` is capped at
/// it; a malformed or zero value is reported on stderr and ignored.
pub const MAX_WORKING_SET_ENV: &str = "SP1_METAL_MAX_WORKING_SET_BYTES";

/// An alias of [`MAX_WORKING_SET_ENV`], read only when that is unset or malformed (item T4,
/// PLAN section 3.7). `~/zkminer/bin/gpu-run` exports this name (2 GiB for `--light`, 16 GiB
/// for heavy and `--huge` runs, or `--budget SIZE`), so an SP1 process started under gpu-run
/// gets its class's budget without a second variable, and a command that sets it inside a gpu-run
/// (a per-arm budget, as risc0's `wrun.sh` does) is honoured too. Same syntax.
pub const MAX_WORKING_SET_ALIAS_ENV: &str = "RISC0_METAL_MAX_WORKING_SET_BYTES";

/// What `cuda_mem_get_info` keeps back from the free memory it reports, for the host side of the
/// prover that shares the pool (CPU tracegen, the executor, bincode buffers). Bytes with the same
/// suffixes as [`MAX_WORKING_SET_ENV`]; default [`DEFAULT_HOST_RESERVE`]. It only shapes the
/// report: allocations are refused at the budget itself.
pub const HOST_RESERVE_ENV: &str = "SP1_METAL_HOST_RESERVE_BYTES";

/// The most the allocator keeps in its cache of freed device blocks, in bytes (same suffixes);
/// default half the budget, or the prover's Metal tier's cap ([`set_pool_cap_default`], Z0). A
/// freed block past it is released (after the GPU is idle). The cache never stops an allocation:
/// blocks are evicted when one would not fit.
pub const POOL_CAP_ENV: &str = "SP1_METAL_POOL_CACHE_BYTES";

/// What the budget is checked against: `device` (default), the device's `currentAllocatedSize`
/// (every Metal allocation of this process: pipelines, libraries and buffers allocated outside
/// this allocator too) or this allocator's own bytes, whichever is larger; `allocator`, only the
/// bytes this allocator holds (deterministic, for tests that run beside other Metal users).
pub const BUDGET_SCOPE_ENV: &str = "SP1_METAL_BUDGET_SCOPE";

/// The default of [`HOST_RESERVE_ENV`]: 2 GiB, the fit margin the SYCL allocator keeps
/// (`SP1_GPU_ALLOC_MARGIN_MB`, `lib/sycl/runtime.cpp`). Not measured on a Mac; V1' calibrates it
/// with the Metal tier table.
pub const DEFAULT_HOST_RESERVE: u64 = 2 << 30;

/// What the budget is checked against (see [`BUDGET_SCOPE_ENV`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetScope {
    /// The larger of the device's `currentAllocatedSize` and the allocator's own bytes.
    Device,
    /// The allocator's own bytes.
    Allocator,
}

/// Where the budget's limit came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitSource {
    /// `recommendedMaxWorkingSetSize`.
    Device,
    /// [`MAX_WORKING_SET_ENV`] (possibly capped at the device's limit).
    Env,
    /// [`MAX_WORKING_SET_ALIAS_ENV`], with [`MAX_WORKING_SET_ENV`] unset or malformed (possibly
    /// capped at the device's limit).
    AliasEnv,
    /// [`set_limit_override`].
    Override,
}

/// The budget in effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// The working-set limit, in bytes.
    pub limit: u64,
    /// Where `limit` came from.
    pub source: LimitSource,
    /// The device's `recommendedMaxWorkingSetSize`.
    pub device_working_set: u64,
    /// The device's `maxBufferLength`: no single buffer can be larger.
    pub max_buffer_length: u64,
    /// See [`HOST_RESERVE_ENV`].
    pub host_reserve: u64,
    /// See [`POOL_CAP_ENV`].
    pub pool_cap: u64,
    /// See [`BUDGET_SCOPE_ENV`].
    pub scope: BudgetScope,
}

/// Parses a byte count with an optional binary suffix (`K`, `M`, `G`, `T`, optionally followed
/// by `iB` or `B`), as risc0's Metal HAL does. `None` if malformed or zero.
pub fn parse_bytes(text: &str) -> Option<u64> {
    let t = text.trim();
    let t = t
        .strip_suffix("iB")
        .or_else(|| t.strip_suffix("ib"))
        .or_else(|| t.strip_suffix('B'))
        .or_else(|| t.strip_suffix('b'))
        .unwrap_or(t);
    let (digits, shift) = match t.chars().last()? {
        'k' | 'K' => (&t[..t.len() - 1], 10),
        'm' | 'M' => (&t[..t.len() - 1], 20),
        'g' | 'G' => (&t[..t.len() - 1], 30),
        't' | 'T' => (&t[..t.len() - 1], 40),
        _ => (t, 0),
    };
    let n: u64 = digits.trim().parse().ok()?;
    n.checked_mul(1u64 << shift).filter(|&b| b > 0)
}

/// A byte count from the environment: `None` if unset; a malformed value is reported once and
/// ignored.
fn env_bytes(name: &str) -> Option<u64> {
    let text = std::env::var(name).ok()?;
    let parsed = parse_bytes(&text);
    if parsed.is_none() {
        eprintln!("sp1-gpu-sys (Metal): {name}={text:?} is not a byte count; ignored");
    }
    parsed
}

/// The device's limits, read once.
#[derive(Clone, Copy)]
struct DeviceLimits {
    working_set: u64,
    max_buffer_length: u64,
}

fn device_limits() -> Option<DeviceLimits> {
    static LIMITS: OnceLock<Option<DeviceLimits>> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        let device = super::alloc::device()?;
        Some(DeviceLimits {
            working_set: device.recommended_max_working_set_size(),
            max_buffer_length: device.max_buffer_length(),
        })
    })
}

/// The environment's settings, read once.
struct EnvSettings {
    limit: Option<(u64, LimitSource)>,
    host_reserve: Option<u64>,
    pool_cap: Option<u64>,
    scope: BudgetScope,
}

fn env_settings() -> &'static EnvSettings {
    static ENV: OnceLock<EnvSettings> = OnceLock::new();
    ENV.get_or_init(|| EnvSettings {
        limit: env_bytes(MAX_WORKING_SET_ENV)
            .map(|b| (b, LimitSource::Env))
            .or_else(|| env_bytes(MAX_WORKING_SET_ALIAS_ENV).map(|b| (b, LimitSource::AliasEnv))),
        host_reserve: match std::env::var(HOST_RESERVE_ENV) {
            // Zero is a valid reserve, which `parse_bytes` rejects.
            Ok(v) if v.trim() == "0" => Some(0),
            _ => env_bytes(HOST_RESERVE_ENV),
        },
        pool_cap: match std::env::var(POOL_CAP_ENV) {
            Ok(v) if v.trim() == "0" => Some(0),
            _ => env_bytes(POOL_CAP_ENV),
        },
        scope: match std::env::var(BUDGET_SCOPE_ENV) {
            Ok(v) if v.trim().eq_ignore_ascii_case("allocator") => BudgetScope::Allocator,
            Ok(v) if v.trim().is_empty() || v.trim().eq_ignore_ascii_case("device") => {
                BudgetScope::Device
            }
            Ok(v) => {
                eprintln!(
                    "sp1-gpu-sys (Metal): {BUDGET_SCOPE_ENV}={v:?} is not `device` or \
                     `allocator`; using `device`"
                );
                BudgetScope::Device
            }
            Err(_) => BudgetScope::Device,
        },
    })
}

/// [`set_limit_override`]'s value; 0 when there is none.
static LIMIT_OVERRIDE: AtomicU64 = AtomicU64::new(0);
/// [`set_scope_override`]'s value: 0 none, 1 device, 2 allocator.
static SCOPE_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Replaces the working-set limit for the rest of the process (`None` restores the environment's
/// or the device's), capped at `recommendedMaxWorkingSetSize`. For tests and tools that simulate
/// a smaller Mac without restarting; the server sets [`MAX_WORKING_SET_ENV`] instead.
pub fn set_limit_override(limit: Option<u64>) {
    LIMIT_OVERRIDE.store(limit.unwrap_or(0), Ordering::SeqCst);
}

/// [`set_pool_cap_default`]'s value; `u64::MAX` when there is none.
static POOL_CAP_DEFAULT: AtomicU64 = AtomicU64::new(u64::MAX);

/// Sets the cache cap the allocator uses when [`POOL_CAP_ENV`] is unset, for the rest of the
/// process (`None` restores the default of half the budget); it is never above half the budget.
/// Z0: the prover's Metal tier sets it when the worker is built (`MetalTier::pool_cache_bytes`
/// in sp1-gpu-prover), so the 32-48 GB tier at 2^28 keeps its freed blocks within the cap
/// instead of up to 14 GiB of a 28 GiB budget. A set [`POOL_CAP_ENV`] still decides.
pub fn set_pool_cap_default(cap: Option<u64>) {
    POOL_CAP_DEFAULT.store(cap.unwrap_or(u64::MAX), Ordering::SeqCst);
}

/// Replaces [`BUDGET_SCOPE_ENV`] for the rest of the process (`None` restores it).
pub fn set_scope_override(scope: Option<BudgetScope>) {
    let v = match scope {
        None => 0,
        Some(BudgetScope::Device) => 1,
        Some(BudgetScope::Allocator) => 2,
    };
    SCOPE_OVERRIDE.store(v, Ordering::SeqCst);
}

/// The budget in effect, or `None` without a Metal device.
pub fn budget() -> Option<Budget> {
    let device = device_limits()?;
    let env = env_settings();
    let over = LIMIT_OVERRIDE.load(Ordering::SeqCst);
    let (limit, source) = if over > 0 {
        (over.min(device.working_set), LimitSource::Override)
    } else if let Some((limit, source)) = env.limit {
        (limit.min(device.working_set), source)
    } else {
        (device.working_set, LimitSource::Device)
    };
    let scope = match SCOPE_OVERRIDE.load(Ordering::SeqCst) {
        1 => BudgetScope::Device,
        2 => BudgetScope::Allocator,
        _ => env.scope,
    };
    Some(Budget {
        limit,
        source,
        device_working_set: device.working_set,
        max_buffer_length: device.max_buffer_length,
        host_reserve: env.host_reserve.unwrap_or(DEFAULT_HOST_RESERVE),
        pool_cap: env
            .pool_cap
            .unwrap_or_else(|| POOL_CAP_DEFAULT.load(Ordering::SeqCst).min(limit / 2)),
        scope,
    })
}
