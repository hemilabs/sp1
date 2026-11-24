//! Metal sizing: the tier table the GPU prover uses on Apple GPUs (docs/metal-port/PLAN.md item
//! V1′, sections 2.1 and 2.2, owner decision X4, errata E8, E-W0-1 and E-W0-10).
//!
//! On a Mac the GPU and the host share one memory pool. The CUDA sizing in `builder.rs` keys its
//! tiers on `ceil(total GiB) + 4`, which on this Mac's 28.08 GiB working set gives 33, so it takes
//! the largest tier: 402,653,184 elements a shard, four trace buffers in each of the four provers
//! (about 9.8 GiB of shared buffers at start-up), two streams and the GPU Groth16 prover. On a
//! 16 GB Mac (about 10.7 GiB of working set) it panics. The table here replaces that on Metal.
//!
//! It is keyed by the **working-set budget**: the `total` of `cuda_mem_get_info`, which the Metal
//! runtime reports as `SP1_METAL_MAX_WORKING_SET_BYTES` if set (capped at the device's
//! `recommendedMaxWorkingSetSize`), else `recommendedMaxWorkingSetSize` (`sys/src/metal/budget.rs`).
//! Budgets below [`METAL_MIN_BUDGET`] are refused with [`MetalSizingError`], never a panic.
//!
//! What each field sets, and on which path (E-W0-1):
//! - `element_threshold` is written to `SP1CoreOpts::sharding_threshold.element_threshold` by
//!   `local_gpu_opts`, which is the GPU (core) path. `SP1_GPU_ELEMENT_THRESHOLD` caps it, as on
//!   CUDA. The CPU-path variable `ELEMENT_THRESHOLD` is read by `SP1CoreOpts::default()` and then
//!   overwritten here, as on CUDA: it has no effect on the GPU path.
//! - `trace_chunk_slots` is written to `SP1CoreOpts::trace_chunk_slots` unless `TRACE_CHUNK_SLOTS`
//!   is set (then the executor's own reading of it stands).
//! - `trace_buffers` is the count of each prover's pool (`SP1_METAL_TRACE_BUFFERS`, 1 to 4,
//!   overrides it on Metal; V3).
//! - The worker counts, buffer sizes, persistent keys and the normalize cache go to the worker
//!   config in `cuda_worker_builder_with_machine`, each only when its `SP1_WORKER_*` /
//!   `SP1_*_PERSISTENT_PK` variable is unset.
//!
//! Every value is a **starting value** (X4): the 24 GB tier is validated on owner hardware (ZS12),
//! and V3 measures GPU-resident peaks per tier and refines the table. Each deviation from CUDA is
//! a PARITY.md row (see `docs/metal-port/notes/V1p.md`).

use std::fmt;

use sp1_core_executor::ELEMENT_THRESHOLD;

const GIB: u64 = 1 << 30;

/// The least working-set budget the Metal prover runs with: the floor of the 24 GB tier.
///
/// A 16 GB Mac has about 10.7 GiB (`recommendedMaxWorkingSetSize`, PLAN 2.1) and is refused. A
/// 24 GB Mac's working set is **not measured** here; Apple's ratio (two thirds to three quarters
/// of RAM) puts it at 16-18 GiB, above this floor with room to spare. ZS12 confirms it on owner
/// hardware.
pub const METAL_MIN_BUDGET: u64 = 14 * GIB;

/// Budgets from here up take the "32-48 GB" tier (this Mac: 28.08 GiB).
pub const METAL_MID_TIER_MIN_BUDGET: u64 = 24 * GIB;

/// Budgets from here up take the "64 GB+" tier (a 64 GB Mac has about 48 GiB).
pub const METAL_HIGH_TIER_MIN_BUDGET: u64 = 40 * GIB;

/// The trace chunk slots of the executor's SHM ring on Metal (X4; the default is 5).
pub const METAL_TRACE_CHUNK_SLOTS: usize = 2;

/// Upstream's normalize program cache size (`DEFAULT_NORMALIZE_PROGRAM_CACHE_SIZE`, private to
/// sp1-prover), set explicitly on Metal (E-W0-10).
pub const METAL_NORMALIZE_PROGRAM_CACHE_SIZE: usize = 5;

/// One row of the Metal tier table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalTier {
    /// The Macs this tier is for.
    pub name: &'static str,
    /// The least budget of the tier.
    pub min_budget: u64,
    /// Core shard element threshold (before the `SP1_GPU_ELEMENT_THRESHOLD` cap).
    pub element_threshold: u64,
    /// Trace buffers per prover (CUDA: 2 at 30 GB or less, else 4).
    pub trace_buffers: usize,
    /// Whether the shrink and wrap provers allocate their trace buffers on first use instead of
    /// at start-up. In compressed mode they are then never allocated (the shrink setup at
    /// start-up takes one).
    pub lazy_shrink_wrap_buffers: bool,
    /// `SP1CoreOpts::drop_ldes` default (`SP1_GPU_DROP_LDES` overrides).
    pub drop_ldes: bool,
    /// `SP1CoreOpts::recompute_gkr_trace` default (`SP1_GPU_RECOMPUTE_FIRST_LAYER` overrides).
    pub recompute_gkr: bool,
    /// Whether the compress prover gets its own stream (`SP1_GPU_RECURSION_STREAM` overrides).
    pub separate_recursion_stream: bool,
    /// Whether the GPU Groth16 prover may be used (none exists on Metal before W5).
    pub groth16_gpu: bool,
    /// Core workers (upstream 4, CUDA up to 8).
    pub num_core_workers: usize,
    /// The core engine's input buffer (upstream 4).
    pub core_buffer_size: usize,
    /// Recursion prover workers (upstream 8).
    pub num_recursion_prover_workers: usize,
    /// The recursion prove engine's input buffer (upstream 8).
    pub recursion_prover_buffer_size: usize,
    /// The executor's trace chunk slots (upstream 5).
    pub trace_chunk_slots: usize,
    /// Normalize programs kept compiled (upstream 5; CUDA 32 with 64 GiB of available host RAM).
    pub normalize_program_cache_size: usize,
    /// Whether the shrink prover keeps its proving key (CUDA: total of 24 GiB or more).
    pub shrink_persistent_pk: bool,
    /// Whether the wrap prover keeps its proving key (CUDA: total of 24 GiB or more).
    pub wrap_persistent_pk: bool,
    /// The most core shard records traced at once (sp1-prover's record gate, at least 2 there):
    /// replaces the gate's memory term (8 GiB of available memory a turn) on Metal, whose
    /// host-memory figure falls with the prover's own start-up buffers. The core-count rule still
    /// applies (3 from 12 cores). `SP1_WORKER_RECORD_TURNS` overrides it.
    pub max_record_turns: usize,
}

/// The Metal tier table, smallest first. Every tier has `trace_buffers <= 2`, single stream, no
/// GPU Groth16 and the memory-saving flags on: the X4 starting defaults.
pub const METAL_TIERS: [MetalTier; 3] = [
    MetalTier {
        name: "24 GB (minimum target)",
        min_budget: METAL_MIN_BUDGET,
        // 2^27, CUDA's tier for 16 GB cards without a scattering arena (`ELEMENT_THRESHOLD -
        // 2^28`): the GPU and the host share 16-18 GiB.
        element_threshold: ELEMENT_THRESHOLD - (1 << 28),
        trace_buffers: 1,
        lazy_shrink_wrap_buffers: true,
        drop_ldes: true,
        recompute_gkr: true,
        separate_recursion_stream: false,
        groth16_gpu: false,
        num_core_workers: 1,
        core_buffer_size: 1,
        num_recursion_prover_workers: 1,
        recursion_prover_buffer_size: 1,
        trace_chunk_slots: METAL_TRACE_CHUNK_SLOTS,
        normalize_program_cache_size: METAL_NORMALIZE_PROGRAM_CACHE_SIZE,
        // CUDA's rule (`total < 24 GiB`), on the budget.
        shrink_persistent_pk: false,
        wrap_persistent_pk: false,
        // CUDA's memory term on a 16-18 GiB budget (16 / 8 GiB a turn).
        max_record_turns: 2,
    },
    MetalTier {
        name: "32-48 GB (first tuned tier)",
        min_budget: METAL_MID_TIER_MIN_BUDGET,
        // 2^28, CUDA's tier for 16 GB CUDA cards. E8 (estimated, not measured on Metal): a
        // 402M-element shard needs about 17.7 GiB on top of CUDA's ~10 GiB of start-up buffers,
        // which reaches memguard's 28 GiB kill line on a 36 GB Mac. 2^28 is the next power of
        // two down. V3 measured it in the server (36 GB M5 Max, 24 GiB budget): a 2^28 shard of
        // zkop-mix fills the dense buffer to 99.2 % and holds the GPU for 0.90-0.92 s; the
        // server's GPU-resident peak is 18.2-18.8 GiB with one trace buffer (notes/V3.md).
        element_threshold: 1 << 28,
        // V3: one, not two, for every prover's pool (the count sizes core, recursion, shrink and
        // wrap alike). Core: with one core worker the second buffer is never used while the
        // first is in flight: zkop-mix(1000) (5 shards at 2^28) proved in 3.60-3.66 s with one
        // and 3.62-4.97 s with two (warm proofs of 2 interleaved runs each, loaded machine), and
        // two cost 1.4-1.6 GiB more GPU-resident and phys_footprint: the second core pinned
        // buffer (1.02 GiB) and the second, idle recursion pinned buffer (0.5 GiB); the device
        // dense pool's size is SP1_PROVE_OVERLAP_TRACEGEN's, not this count. Two core workers
        // with two buffers were slower still (4.91-5.03 s, 27.0 GiB footprint). Recursion: not
        // measured (compress is the CPU hybrid's); its 2 workers share the one buffer once
        // compress is on Metal, V4's to measure. Overlap is O7's; PAR8 restores CUDA's.
        trace_buffers: 1,
        lazy_shrink_wrap_buffers: true,
        drop_ldes: true,
        recompute_gkr: true,
        separate_recursion_stream: false,
        groth16_gpu: false,
        num_core_workers: 1,
        core_buffer_size: 2,
        num_recursion_prover_workers: 2,
        recursion_prover_buffer_size: 2,
        trace_chunk_slots: METAL_TRACE_CHUNK_SLOTS,
        normalize_program_cache_size: METAL_NORMALIZE_PROGRAM_CACHE_SIZE,
        shrink_persistent_pk: true,
        wrap_persistent_pk: true,
        // What this Mac (18 cores) took before the host-memory figure existed, and what P1-EXEC
        // measured (K=3: 70.5 M cycles/s CPU tracegen vs 41.4 at K=1). K=2 is not measured.
        max_record_turns: 3,
    },
    MetalTier {
        name: "64 GB+ (high end)",
        min_budget: METAL_HIGH_TIER_MIN_BUDGET,
        // CUDA's 24 GB-card tier (`ELEMENT_THRESHOLD - 2^26 - 2^25 - 2^24`). CUDA's full 402M
        // threshold and its multi-worker configuration are PAR8's.
        element_threshold: ELEMENT_THRESHOLD - (1 << 26) - (1 << 25) - (1 << 24),
        trace_buffers: 2,
        lazy_shrink_wrap_buffers: true,
        drop_ldes: true,
        recompute_gkr: true,
        separate_recursion_stream: false,
        groth16_gpu: false,
        num_core_workers: 1,
        core_buffer_size: 2,
        num_recursion_prover_workers: 2,
        recursion_prover_buffer_size: 2,
        trace_chunk_slots: METAL_TRACE_CHUNK_SLOTS,
        normalize_program_cache_size: METAL_NORMALIZE_PROGRAM_CACHE_SIZE,
        shrink_persistent_pk: true,
        wrap_persistent_pk: true,
        // The core-count rule's most below 32 cores; budgets of 40 GiB or more would allow 5 by
        // CUDA's memory term. More turns are PAR8's.
        max_record_turns: 3,
    },
];

/// The working-set budget is below the Metal prover's minimum: the clean refusal for 16 GB Macs
/// (PLAN 2.1) in place of CUDA's "Unsupported GPU memory" panic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalSizingError {
    /// The budget the runtime reported, in bytes.
    pub budget: u64,
    /// The least budget accepted, in bytes.
    pub min_budget: u64,
}

impl fmt::Display for MetalSizingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Rounded down to hundredths, so that a budget just under the minimum never prints as
        // equal to it (14 GiB - 1 byte reads 13.99).
        let gib = |b: u64| (b as f64 / GIB as f64 * 100.0).floor() / 100.0;
        write!(
            f,
            "Metal GPU working-set budget {:.2} GiB ({} bytes) is below the SP1 Metal prover's \
             minimum of {:.2} GiB: Macs with 16 GB of memory are not supported (24 GB or more is \
             required). The budget is the GPU's recommendedMaxWorkingSetSize, or \
             SP1_METAL_MAX_WORKING_SET_BYTES if set.",
            gib(self.budget),
            self.budget,
            gib(self.min_budget)
        )
    }
}

impl std::error::Error for MetalSizingError {}

/// The tier for a working-set budget of `budget` bytes, or the refusal below
/// [`METAL_MIN_BUDGET`].
pub fn metal_tier(budget: u64) -> Result<MetalTier, MetalSizingError> {
    METAL_TIERS
        .iter()
        .rev()
        .find(|tier| budget >= tier.min_budget)
        .copied()
        .ok_or(MetalSizingError { budget, min_budget: METAL_MIN_BUDGET })
}

/// Defensive slack on the executor's trace-area estimate for core shards (E-W2-8, V3): one core
/// stacking unit (2^21 felts).
///
/// The executor cuts a core shard when its estimate of the trace area (preprocessed plus main
/// felts, from `rv64im_costs.json`, whose cost of a chip is its preprocessed plus main width)
/// reaches the element threshold. The estimate counts the rows the events need plus
/// `MAXIMUM_PADDING_AREA` and `MAXIMUM_CYCLE_AREA` (2^18 each), and compares with the threshold
/// lowered by `HALT_AREA` (2^18) for the halt (`crates/core/executor/src/vm/shapes.rs`). A shard
/// holds the chips of one cluster only, and upstream `test_maximum_padding`
/// (`crates/core/machine/src/riscv/mod.rs`) asserts that 32 x (preprocessed + main columns) of
/// every cluster is at most `MAXIMUM_PADDING_AREA`, so the estimate already covers the row
/// padding (rows to a multiple of 32): a shard's traces stay within the threshold. What CUDA's
/// `threshold + unit` does not cover is the two separate stacking-unit paddings (next function).
/// This margin is not needed for that; it is kept as a defence against an estimate that is off
/// (costs file out of date, a cluster added without the upstream test), at 8 MiB per pinned and
/// per device dense buffer.
pub const METAL_CORE_TRACE_MARGIN: usize = 1 << 21;

/// Felts of one core trace buffer on Metal (the pinned host buffer and the device dense buffer
/// have this length; the column index has half): room for the worst core shard the executor cuts
/// at `element_threshold` (E-W2-8, V3).
///
/// The dense buffer holds the preprocessed traces padded to a multiple of the stacking unit
/// (`1 << log_stacking_height`, 2^21 for the core machine), then the main traces padded the same
/// way. With `traces = prep + main <= S`, where `S = element_threshold + METAL_CORE_TRACE_MARGIN`,
/// the padded total is a multiple of the unit below `S + 2 units`, so at most
/// `round_up(S, unit) + unit`, for any unit and any margin. At the core unit (2^21, the margin)
/// this is `round_up(threshold, 2^21) + 2^22`. Without the margin it would be
/// `round_up(threshold, 2^21) + 2^21`, which is CUDA's `threshold + 2^21` at thresholds that are a
/// multiple of 2^21: CUDA is exact there, with no room to spare (at 2^27 zkop shard 0 filled the
/// device buffer to 100.0 %, E-W2-8), and a `SP1_GPU_ELEMENT_THRESHOLD` that is not a multiple of
/// 2^21 can overrun it by up to one unit.
pub fn metal_core_trace_buffer_len(element_threshold: u64, log_stacking_height: u32) -> usize {
    let unit = 1usize << log_stacking_height;
    (element_threshold as usize + METAL_CORE_TRACE_MARGIN).next_multiple_of(unit) + unit
}

/// Elements of one trace buffer of each prover, as `builder.rs` allocates them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceBufferSizes {
    pub core: usize,
    pub recursion: usize,
    pub shrink: usize,
    pub wrap: usize,
}

/// Trace-buffer bytes the provers allocate when the worker is built, before any proof: the
/// eager pools only (`lazy` pools allocate on first use). Field elements are 4 bytes.
pub fn startup_trace_buffer_bytes(
    sizes: TraceBufferSizes,
    trace_buffers: usize,
    lazy_shrink_wrap: bool,
) -> u64 {
    let eager = sizes.core + sizes.recursion;
    let lazy = sizes.shrink + sizes.wrap;
    let elements = eager + if lazy_shrink_wrap { 0 } else { lazy };
    (elements * trace_buffers * std::mem::size_of::<u32>()) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: TraceBufferSizes = TraceBufferSizes {
        core: ELEMENT_THRESHOLD as usize + (1 << 21),
        recursion: 1 << 27,
        shrink: 1 << 25,
        wrap: 85_376_340,
    };

    #[test]
    fn budgets_below_the_24gb_tier_are_refused() {
        // A 16 GB Mac (about 10.7 GiB), zero (unknown) and one byte under the floor.
        for budget in [10_700_000_000u64, 0, METAL_MIN_BUDGET - 1, 11 * GIB] {
            let err = metal_tier(budget).unwrap_err();
            assert_eq!(err, MetalSizingError { budget, min_budget: METAL_MIN_BUDGET });
            let msg = err.to_string();
            assert!(msg.contains("below the SP1 Metal prover's minimum"), "{msg}");
            assert!(msg.contains("SP1_METAL_MAX_WORKING_SET_BYTES"), "{msg}");
        }
        // One byte under the floor never reads as the floor itself.
        let msg = metal_tier(METAL_MIN_BUDGET - 1).unwrap_err().to_string();
        assert!(msg.starts_with("Metal GPU working-set budget 13.99 GiB"), "{msg}");
        assert!(msg.contains("minimum of 14.00 GiB"), "{msg}");
    }

    #[test]
    fn budgets_pick_their_tier() {
        let name = |b: u64| metal_tier(b).unwrap().name;
        assert_eq!(name(METAL_MIN_BUDGET), METAL_TIERS[0].name);
        assert_eq!(name(16 * GIB), METAL_TIERS[0].name);
        assert_eq!(name(18 * GIB), METAL_TIERS[0].name);
        assert_eq!(name(METAL_MID_TIER_MIN_BUDGET - 1), METAL_TIERS[0].name);
        assert_eq!(name(METAL_MID_TIER_MIN_BUDGET), METAL_TIERS[1].name);
        // This Mac (M5 Max, 36 GB): recommendedMaxWorkingSetSize 30,150,672,384 bytes.
        assert_eq!(name(30_150_672_384), METAL_TIERS[1].name);
        assert_eq!(name(METAL_HIGH_TIER_MIN_BUDGET - 1), METAL_TIERS[1].name);
        assert_eq!(name(METAL_HIGH_TIER_MIN_BUDGET), METAL_TIERS[2].name);
        assert_eq!(name(u64::MAX), METAL_TIERS[2].name);
    }

    #[test]
    fn every_tier_keeps_the_x4_starting_defaults() {
        let mut last_threshold = 0;
        for tier in METAL_TIERS {
            assert!(tier.trace_buffers >= 1 && tier.trace_buffers <= 2, "{tier:?}");
            assert!(tier.lazy_shrink_wrap_buffers, "{tier:?}");
            assert!(tier.drop_ldes && tier.recompute_gkr, "{tier:?}");
            assert!(!tier.separate_recursion_stream && !tier.groth16_gpu, "{tier:?}");
            assert_eq!(tier.num_core_workers, 1, "{tier:?}");
            assert!((1..=2).contains(&tier.num_recursion_prover_workers), "{tier:?}");
            assert_eq!(tier.trace_chunk_slots, 2, "{tier:?}");
            // Never CUDA's >30 GB branch (the full threshold), and growing with the budget.
            assert!(tier.element_threshold < ELEMENT_THRESHOLD, "{tier:?}");
            assert!(tier.element_threshold > last_threshold, "{tier:?}");
            last_threshold = tier.element_threshold;
        }
        assert_eq!(METAL_TIERS[0].element_threshold, 1 << 27);
        // The record gate: 2 on 24 GB Macs, 3 from the 32-48 GB tier up (this Mac's K=3).
        let turns: Vec<_> = METAL_TIERS.iter().map(|t| t.max_record_turns).collect();
        assert_eq!(turns, [2, 3, 3]);
        assert_eq!(METAL_TIERS[2].element_threshold, 285_212_672);
        // V3: one trace buffer per prover up to the 32-48 GB tier (measured, see the tier).
        let buffers: Vec<_> = METAL_TIERS.iter().map(|t| t.trace_buffers).collect();
        assert_eq!(buffers, [1, 1, 2]);
    }

    #[test]
    fn core_trace_buffers_hold_the_worst_padded_shard() {
        // Every unit from 2^1 to 2^24 (the core machine's is 2^21; above it the unit exceeds the
        // margin, which a bound of `round_up(threshold) + unit + margin` would miss).
        for log in 1..=24u32 {
            let unit = 1usize << log;
            for threshold in [
                0u64,
                1,
                (1 << 21) - 1,
                1 << 21,
                (1 << 21) + 1,
                (1 << 27) - 1,
                1 << 27,
                (1 << 27) + 1,
                (1 << 28) - 1,
                1 << 28,
                (1 << 28) + 1,
                285_212_672,
                100_000_000,
                123_456_789,
            ] {
                let len = metal_core_trace_buffer_len(threshold, log);
                assert_eq!(len % unit, 0, "log {log}: {threshold}");
                // The worst split of the largest trace area into preprocessed and main traces,
                // each padded to the unit: both parts one past a multiple of the unit.
                let traces = threshold as usize + METAL_CORE_TRACE_MARGIN;
                let mut splits = vec![0, 1, unit - 1, unit, unit + 1, traces / 2, traces];
                for k in [0, 1, traces / unit / 2, traces / unit] {
                    splits.extend([k * unit + 1, (k * unit + 1).saturating_sub(2)]);
                }
                // Small units: every residue of the preprocessed part.
                if log <= 10 {
                    splits.extend((0..unit).map(|r| (traces / unit / 2) * unit + r));
                }
                for prep in splits.into_iter().filter(|&p| p <= traces) {
                    let main = traces - prep;
                    let padded = prep.next_multiple_of(unit) + main.next_multiple_of(unit);
                    assert!(padded <= len, "log {log}: {threshold}: prep {prep}: {padded} > {len}");
                }
            }
        }
        let unit = 1usize << 21;
        // At a unit above the margin: threshold 0 still fits two one-felt sections (2 units).
        assert_eq!(metal_core_trace_buffer_len(0, 22), 2 << 22);
        assert_eq!(metal_core_trace_buffer_len(100_000_000, 22), 109_051_904);
        // This Mac's tier: 2^28 + 2^22 (CUDA's rule: 2^28 + 2^21).
        assert_eq!(metal_core_trace_buffer_len(1 << 28, 21), 272_629_760);
        assert_eq!(metal_core_trace_buffer_len(1 << 27, 21), 138_412_032);
        // An override that is not a multiple of 2^21 is rounded up first.
        assert_eq!(metal_core_trace_buffer_len(100_000_000, 21), 48 * unit + 2 * unit);
    }

    #[test]
    fn startup_trace_buffers_stay_under_4_gib() {
        // CUDA's choice on this Mac (33 "GB"): 4 eager buffers in every prover.
        let cuda = startup_trace_buffer_bytes(SIZES, 4, false);
        assert_eq!(cuda, 10_526_381_376);
        for tier in METAL_TIERS {
            let sizes = TraceBufferSizes {
                core: metal_core_trace_buffer_len(tier.element_threshold, 21),
                ..SIZES
            };
            let bytes = startup_trace_buffer_bytes(
                sizes,
                tier.trace_buffers,
                tier.lazy_shrink_wrap_buffers,
            );
            assert!(bytes <= 4 * GIB, "{}: {bytes}", tier.name);
        }
        // The tier of this Mac: 2 x (2^28 + 2^22) + 2 x 2^27 elements (V3: 2^21 more per core
        // buffer than CUDA's rule, which gave 3,238,002,688 bytes).
        let mid = TraceBufferSizes { core: metal_core_trace_buffer_len(1 << 28, 21), ..SIZES };
        assert_eq!(startup_trace_buffer_bytes(mid, 2, true), 3_254_779_904);
        // With the tier's one buffer (V3): 1,627,389,952 bytes (1.52 GiB).
        assert_eq!(
            startup_trace_buffer_bytes(mid, METAL_TIERS[1].trace_buffers, true),
            1_627_389_952
        );
    }
}
