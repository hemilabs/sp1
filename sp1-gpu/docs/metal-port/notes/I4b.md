# I4b: jagged evaluation (branching program, cached-BP assist sumcheck), fold metadata with the look-back fallback, chip layouts

Date 2026-11-23. Branch `sp1metal/I4b` (worktree `/Users/user/zkminer/deps/sp1-wt-I4b`), from `zkminer/metal` @ `7b5bc230a` (W1, W1b gate, G0, I2a and I4a merged). Machine M5 Max, 36 GB, macOS 27.2, Apple metal 32023.922. Paths are relative to `sp1-gpu/` unless absolute. Logs: `/Users/user/zkminer/scratch/sp1/W2/I4b/`.

## What I4b delivers

PLAN §6 W2 row I4b: "Jagged eval: branching program plus layout/fold metadata (6) plus assist sumcheck with cached BP (4) ...; `fold_metadata.cu:104` ticketed look-back with the multi-pass fallback behind `SP1_METAL_LOOKBACK`; `jagged_fold_metadata_*` entry points; GPU challenger observe." The "6 + 4" are the CUDA templates of `lib/jagged_assist/` and `include/jagged_assist/bp_cached.cuh`; they have **12 getters (11 live, `transition_kernel` test-only), all ported**. The table now reads 273 declared, 177 live (unchanged), **97 ported** (85 + 12), 99 live unported on this branch. E-W1b-7's challenger item is done: `observe_exts_sample_ext(c0, c1, c2)` is instantiated on MultiField32 by two live kernels and tested against the CPU challenger (below).

| CUDA source (ported from) | MSL | Getter(s) | Caller |
|---|---|---|---|
| `lib/jagged_assist/branching_program.cu:270-475` branchingProgram | `kernels/jagged_assist.metal` `branching_program_kernel` | `branching_program_kernel` | `jagged_assist/src/branching_program.rs` (round-by-round path, `SP1_GPU_JAGGED_ASSIST_CACHED=0`) |
| `:477-484` transition | `transition_kernel` | `transition_kernel` (test only) | in-crate `test_transition` |
| `:145-196` interpolateAndObserve + `:198-268` interpolateQuadratic | `interpolateAndObserve_kernel_duplex` (`jagged_assist.metal`), `..._multi_field_32` (`jagged_assist_mf32.metal`) | 2 | round-by-round path |
| `:239-268` fixLastVariable | `fixLastVariable_kernel` | 1 | round-by-round path |
| `include/jagged_assist/bp_cached.cuh` bpCachedPrecompute / Round / Round2 / InterpolateAndObserve (duplex warp path, MultiField32 one-thread path) | `bp_cached_{precompute,round,round2}_kernel`, `bp_cached_interpolate_kernel_duplex` (`jagged_assist.metal`), `..._multi_field_32` (`jagged_assist_mf32.metal`) | 5 | `prove_all_rounds_cached` (default; v2 round unless `SP1_GPU_BP_ROUND2=0`) |
| `lib/jagged_assist/fold_metadata.cu:33-131` jaggedFoldMetadata | `kernels/jagged_fold_metadata.metal` `jagged_fold_metadata_kernel` + 3 multi-pass library kernels | 1 | `utils/src/jagged.rs` (`fold_jagged_metadata_dev*`), `zerocheck/src/primitives.rs` |
| `lib/jagged_assist/chip_layouts.cu:11-52` jaggedChipLayouts | `jagged_chip_layouts_kernel` | 1 | `zerocheck/src/prover.rs` |
| `include/jagged_assist/branching_program.cuh` (states, TRANSITIONS) | `include/jagged_assist/jagged_assist.h` (new header, I4b) | helpers | — |

The `jagged_fold_metadata_{block_dim,section_size}` entry points keep CUDA's 256 / 512 (`sys/src/metal/entry.rs`, H1d/H3, unchanged); the Metal kernels use the same geometry. `jagged_eval_kernel_chunked_*` (zerocheck/jagged_mle.cu) is I3a's, `jagged_koala_bear_*` have no source and no caller (unreferenced): not I4b's.

### Translation decisions

- **Branching program without private arrays** (R17/R18, PLAN 4.4). A layer's 4×4 transition matrix (FAIL dropped: never reachable) is `A[i][o] = Σ pl[b]` over `{b : TRANSITIONS[b][i] == o}`. CUDA builds it with loops over `EF pl[16]`, `A[4][4]` and the 5-state `state_by_state_results`. Here `pl` is CUDA's memoised chain in 30 named values and A's 14 non-zero entries are written out (`BpMat`; the bit masks per entry are listed in the header, derived from the table by script and checked by the tests: any wrong mask changes every round message). Vectors over the 4 live states are `BpVec`. Field arithmetic is exact, so the values equal CUDA's whatever the order of the sums (A12 = A21 = 0 contribute 0 on CUDA too).
- **`bp_cached_round2`'s matrices**: CUDA's `mats[3][2][4][4]` shared array is a flat `threadgroup ext_t[6 * 14]` (`store_mat`/`load_mat`): `metal_audit` cannot size a threadgroup array of structs (first O2 gate run, `gates/O2/audit-O2.log`).
- **`bp_cached_round`** keeps CUDA's `for li < 2` loop (one inlined layer matrix); with both lambdas written out, the kernel's -O0 IR (165k lines) did not scan within 10 minutes.
- **Challengers** (X5's `challenger/challenger.h`): every round observes the three coefficients and samples alpha with one `observe_exts_sample_ext(c0, c1, c2)` call (one duplexing site per kernel, X5's rule). Duplex: `interpolateAndObserve` on the device buffers (thread 0, as CUDA), `bpCachedInterpolateAndObserve` on the warp challenger (`WarpDuplex`, 32 lanes, CUDA's non-SYCL path, closed-form coefficients, `warp_sum_ext`). MultiField32: one thread on the device buffers (CUDA's path), with X5's `valid()` shape check raising `FAULT_SHAPE`. The two MultiField32 kernels are a TU of their own (`jagged_assist_mf32.metal`): each inlines a BN254 permutation, and in one TU with the rest the -O0 IR (83 MB) did not scan within 10 minutes.
- **Block sums** (round kernels): I4a's xor-butterfly + CUDA tree helper (copied into the header, internal linkage; no compat.h `cg::reduce` on ext values, E-W1b-7). The helper always ends with a barrier.
- **Parameters**: one `constant P&` struct per kernel in CUDA's order. `int8_t round_num` is `char` (annotation `u8`); `bool` flags are `bool`; `BpDims` (5 × int + uint) is `bytes:24:4`; the raw challengers `bytes:32:8:ptrs`.
- **Faults**: CUDA's `assert(false)` in getPrefixSumValue / getEqVal (unreachable: the layer ranges cover every layer) raises FAULT_TRAP and yields zero.
- **Fold metadata, ticketed** (default on M5): CUDA's algorithm; the memory ordering is exactly the P1-M14 probe's LB-TICKET pattern (relaxed spin on `flags[ticket]`, device-scope seq_cst fence, relaxed atomic load of `scan_values[ticket]`; relaxed store, fence, relaxed flag store). CUDA's `atomicAdd(&flags[bid+1], 1)` is a store of 1 (flags start at 0). The ticket and previous sum live in one-element threadgroup arrays (the pipeline reports 2064 B of static threadgroup memory; the annotation says so).
- **Fold metadata, multi-pass fallback**: three library kernels without getters (`jagged_fold_metadata_mp_{tiles,scan,apply}`), launched with the getter's argument array: per-tile sums into `scan_values[t + 1]` and `new_column_heights`; one threadgroup scans the tile sums 512 at a time with a running carry in a register (any tile count, no recursion; PLAN 4.9 says "recursive above 1,024 tiles": a chunk loop in one threadgroup gives the same result without recursion, 4 steps at 2^20 columns); per-tile rescan plus prefix. No threadgroup waits for another. `block_counter` and `flags` are not written; `scan_values` ends with the same inclusive prefix as the ticketed kernel. Outputs are word-identical (u32 addition is associative mod 2^32).
- **Mode selection** (`sys/src/metal/lookback.rs`, new, I4b): `SP1_METAL_LOOKBACK` = unset/`auto` → ticketed on `VERIFIED_CHIPS` (`"Apple M5"` prefix, the chips with P1-M14 results; E-W0-14/E-W1b-13), multi-pass everywhere else; `ticketed`; `multipass` (the PLAN 3.7 kill switch); anything else panics naming the accepted values (as `SP1_METAL_RESIDENCY`). Chosen once per process. `cuda_launch_kernel` asks `lookback::route` before taking the pipeline: for the fold-metadata getter in multi-pass mode it dispatches the three passes on the same stream (consecutive dispatches of the serial encoder with H1c's buffer barrier between them); every other launch is unchanged (one id comparison). P1-M14 extends `VERIFIED_CHIPS` (here and in `residency.rs`) when the owner's M1–M4 results arrive.

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Why |
|---|---|---|
| `crates/sys/src/metal/mod.rs` (H0/H1) | `pub mod lookback;` (3 lines) | the new module |
| `crates/sys/src/metal/launch.rs` (H1c) | `cuda_launch_kernel` takes the stream handle before the pipeline and calls `lookback::route` first (the stream is now resolved once, before `pipeline_for`; same calls otherwise) | the `SP1_METAL_LOOKBACK` multi-pass route |
| `crates/sys/src/metal/kernels/table.rs` (H2, generated) | regenerated: 12 entries Ported, library-kernel list gains the 3 `jagged_fold_metadata_mp_*` | **On a conflict regenerate (`python3 sp1-gpu/tools/metal/gen_kernel_table.py`); never merge by hand** (E-W1b-3) |
| `crates/sys/metal/include/README.md` (F-items) | one owner line for `jagged_assist/jagged_assist.h` | new header |

No change to `build.rs`, `entry.rs`, any `Cargo.toml`, `Cargo.lock`, `PARITY.md`, `loops_reviewed.txt` or `EXPECTED` (no getter added or removed: 273 declared, 177 live). No new crate. New files: `crates/sys/metal/kernels/{jagged_assist,jagged_assist_mf32,jagged_fold_metadata}.metal`, `crates/sys/metal/include/jagged_assist/jagged_assist.h`, `crates/sys/src/metal/lookback.rs`, `crates/sys/tests/metal_jagged_fold_metadata.rs`, `crates/jagged_assist/tests/metal_jagged_assist.rs`. Every Rust change outside tests is in `sys/src/metal/` (`cfg(metal_backend)`); the MSL is compiled only by the Metal build; the sys test is `#![cfg(all(target_os = "macos", metal_backend))]`, the crate test `#![cfg(target_os = "macos")]` plus a runtime `BACKEND == "metal"` check (I4a's pattern). CUDA/HIP/SYCL/Windows behaviour is unchanged (G-REG).

## Tests

**`crates/sys/tests/metal_jagged_fold_metadata.rs`** (6 + 3 child tests): through the getter → `cuda_launch_kernel` (route) → table → PSO → packer, the callers' launch shape and zeroed scratch.
- CPU model: `ceil(h/4)*2`, exclusive prefix (n + 1 words, u32 wrap-around), inclusive tile-sum prefix in `scan_values`. Column counts 0, 1, 2, 3, 255–257, 511–513, 1023–1025, 4097, 100000, 512·512 (one multi-pass chunk), 512·512+1 (two chunks), 512·1024+7 (1025 tiles), 2^20+3, 2^22 (8192 threadgroups chained by the look-back); heights include 0..5 and values near u32::MAX (wrap). 20 repeated launches at 2^20 are identical.
- `fold_metadata_default_mode` (auto: asserts ticketed on an M5), `ticketed_mode` and `multipass_mode` (child processes with `SP1_METAL_LOOKBACK=ticketed` / `multipass`): each checks that its route ran (ticketed: `block_counter` = one ticket per tile; multi-pass: `block_counter` untouched) and the outputs. `invalid_mode_is_refused_naming_the_values` (child panics on `fastest`). `chip_layouts_match_the_model` (1–1000 chips, every width combination, blocks 128 and 32; also in the multi-pass child). `zz_memory_report`.
- `lookback::tests` (lib): `auto` is ticketed only on the M5 family; explicit values win; unknown values are errors.

**`crates/jagged_assist/tests/metal_jagged_assist.rs`** (4 + child + 1 ignored): the stage oracle. `prove_jagged_evaluation_sync` (what the shard prover's `basefold_jagged_eval` phase runs) against the CPU prover's `JaggedAssistProver<GC>` (`JaggedEvalSumcheckProver` over `JaggedAssistSumAsPolyCPUImpl`), for **both** `KoalaBearDegree4Duplex` (core/compress) and `Poseidon2Bn254GlobalConfig` (MultiField32, wrap). 8 cases: slop's own test shape `[12, 1, 0, 0, 17, 0]`, 1 column, an empty column, powers of two, 40 / 300 / 1500 shard-like chips (columns per chip, empty chips, repeated prefix sums the prover condenses, heights to 2^20), and 70000 columns (more than 1024 round threadgroups, the grid clamp). Required equal: every round message, claimed sum, point, final evaluation, and the host challenger's next sample after the stage; the proof also passes `partially_verify_sumcheck_proof` and the evaluation equals the verifier's formula (`BranchingProgram::eval` × eq terms). The three device paths run in child processes: `cached_round2_matches_cpu` (default), `cached_round1_matches_cpu` (`SP1_GPU_BP_ROUND2=0`), `round_by_round_matches_cpu` (`SP1_GPU_JAGGED_ASSIST_CACHED=0`: `branching_program_kernel`, `interpolateAndObserve_*`, `fixLastVariable_kernel`). `repeated_runs_are_identical`: 20 runs of the 1500-chip case per challenger, each equal to the CPU. `stage_at_fixture_scale` (ignored, plain `gpu-run`).

**In-crate CUDA tests now run on Metal** (`cargo test -p sp1-gpu-jagged-assist --lib`): `test_transition` (table vs slop's `transition_function`), `test_branching_program` (all 58 rounds of `branching_program_and_sample` vs slop's `BranchingProgram::eval`, duplex challenger and `sum_values`), `test_fix_last_variable`: 3/3 (T3 rows 153–155 were `unported`).

**Mutations** (positive controls; `scratch/sp1/W2/I4b/mut/run.sh` applies one source change, rebuilds, runs the named suite, restores the file and `cmp`s it; logs `mut/M*.log`; run at `9979a6d07`, before the TU split, which moved code but did not change it):

| Mutation | Killed by |
|---|---|
| M1 `a31 = l14` → `l15` (layer matrix) | `test_branching_program`; every stage child |
| M2 round2 uses `mats[2 + bit]` (lambda 0's matrix for lambda 1) | `cached_round2_matches_cpu`, `repeated_runs_are_identical` only |
| M3 round v1 builds lambda 1's matrix with lambda 0 | `cached_round1_matches_cpu` only |
| M4 MultiField32 cached interpolate observes (c0, c2, c1) | both cached children at `multi_field_32` round 1, repeats |
| M5 multi-pass scan drops the carry | `multipass_mode` only (n = 262145, the second chunk) |
| M6 ticketed kernel ignores the previous sum for i0 | `fold_metadata_default_mode`, `ticketed_mode` only |
| M7 fixLastVariable multiplies by an extra alpha | `round_by_round_matches_cpu` |
| M8 interpolateAndObserve observes (c0, c2, c1) | `round_by_round_matches_cpu` |

## T2′ (transcript comparison)

`T2P_DET=1 T2P_LOG_DIR=…/W2/I4b/t2p t2p.sh metal fib` (`t2p/metal-fib-det-20261123T153802.log`): **the Metal run stops in setup at `generate_col_index`** (I1's kernel, not merged on this base), as at the W1b gate and in I4a. The jagged evaluation proof comes after LogUp-GKR, zerocheck and the jagged sumcheck, so the whole-shard comparison of this stage needs I1, I2b and I3a/b merged; it is a hand-off to the W2 gate / I6. In its place the stage oracle above compares this stage's whole transcript and the challenger state after it with the CPU prover's code on the same inputs, for both challengers and all three device paths. The stage has no grind; deterministic-grind mode does not change it.

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| G-BX (kernels) | `gpu-run --light` `cargo test --release -p sp1-gpu-sys --test metal_jagged_fold_metadata -- --test-threads=1`; `--lib lookback` | 6/6 (3 child tests ignored by design), 2/2 (`fold-run2.log`) |
| G-BX (stage) | `gpu-run --light` `cargo test --release -p sp1-gpu-jagged-assist --lib --test metal_jagged_assist -- --test-threads=1` | lib 3/3, stage 4/4 (`assist-run5.log`); fixture scale 1/1 under plain `gpu-run` (`stage-fixture-scale.log`) |
| G-DET | fold suite 20 processes (`det-fold.log`: 20/20); `repeated_runs_are_identical` in 6 processes (`det-assist.log`: 6/6, 120 runs + 20 in-process fold launches per suite run); both suites with `SP1_METAL_RESIDENCY=heap` (`heap-*.log`, pass) | pass |
| G-DET stress | not run: no R17 shape (no lambda, no private array, no interpreter); ir_scan A = S = P = 0 at all six settings | n/a |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, both suites, `--test-threads=1` (`gval-fold.log`, `gval-assist-stage.log`) | fold 6/6; stage: default cached path (round2), round v1 and the repeats pass with no validation message, fault or pointer report. **The round-by-round path fails the debug pointer check** (`branching_program_kernel argument 7: pointer 0x4 is not in any allocated region`): the caller passes an empty `Point` (`Buffer::with_capacity_in(0)`, Rust's dangling pointer 0x4) as the phase-1 current rho, which the kernel never reads; same for the in-crate `test_branching_program`. With the validation layers but without `SP1_METAL_DEBUG` that path and the 3 in-crate tests pass (`gval-assist-rbr-nodebug.log`). Hand-off below |
| G-IR | full `metal_gates.sh` at O2 (selftest, table, ir, audit, lib, loops, **prod** with `SP1_METALLIB` = the cargo-built library), Oz, auto-O2, auto-Oz (`gates-final/`, `gates-final2/O2`: all PASS); O0 and auto-O0 targeted on the three I4b TUs (`scratch/.../gir_tu.sh`: emit, `ir_scan --tiers ASPI --fail-tiers ASPI`, `metal_audit`, `--scan-loops`; `gates-final/tu-*`) plus `build_variant.sh` of the whole library at O0 and auto-O0 with `metal_audit` (`gates-final/libaudit-*.log`) | all pass. ir_scan A = S = P = I = 0 at every setting (Z = 2 at O2 (other TUs), Z = 4 at O0, B = 18 and C = 401 at auto-O0: informational tiers, as I4a's C = 353); metal_audit: 15 I4b kernels, max static tg 2064, 0 tg/lane/simd32/i128 findings; libraries 115 kernels, 0 findings; prod: `--scan-metallib` 115 modules / 14 TUs / 0 findings, **identical** to the O2 library. The full O0 step over all TUs exceeds the 10-minute command limit (the I4b TUs alone take about 3.5 + 3 min to scan at O0); the merge gate must split it |
| G-MEM | `zz_memory_report`, `stage_at_fixture_scale` | see "Numbers" |
| Table / ABI | `gen_kernel_table.py --check` (current, 273), `--coverage` (OK), generator self-tests OK, `SP1_METAL_ABI_STRICT=1 … --test metal_kernel_table` 11/11 (`h2-strict.log`) | pass |
| G-REG (Metal) | `gpu-run --light` `cargo test --release -p sp1-gpu-sys --no-fail-fast` (`sys-tests.log`) | 275 passed, 1 failed, 31 ignored over 29 binaries; the failure is `free_live_blocks` (2 GiB, over `--light`'s budget, known), which passes under plain `gpu-run` (`free-live-blocks.log`) |
| T3 rows | `sp1-gpu-logup-gkr` lib tests that stopped at `jagged_fold_metadata_kernel` (`SP1_SKIP_PROGRAM_BUILD=true`, `prepare_elfs.sh`) | `test_logup_gkr_circuit_transition` now passes; `test_logup_round_polynomial_fix_last_variable` and `test_logup_gkr_round_prover` now stop at I2b's kernels (`t3-*.log`) |
| Clippy | `cargo +1.97.1 clippy --release -p sp1-gpu-sys -p sp1-gpu-jagged-assist --no-deps --all-targets -- -D warnings -A incomplete-features`, Metal (default) and `SP1_GPU_BACKEND=none` | pass, pass; no allow attribute added |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -p sp1-gpu-jagged-assist -- --check` | clean |
| G-REG Linux | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu`, `-p sp1-gpu-jagged-assist --lib` (same target) | pass, pass (`greg-linux-*.log`) |
| C1 (Docker Linux/Windows) | not run (owner-blocked, E-W1b-1) | open |
| T2′ | above | Metal run stops at `generate_col_index` (I1); stage oracle passes |

## Numbers (measured on this M5 Max; other W2 agents were running, so timings are recorded, not benchmarks)

| What | Value |
|---|---|
| Fold-metadata suite, parent process (`zz_memory_report`) | peak allocator GPU-resident 78,286,848 B, peak device allocated 78,921,728 B, `phys_footprint` 311,755,568 B |
| Jagged eval stage at about the fixtures' scale (1160 columns, 185,889,952 total rows, 58 rounds, duplex, default cached path, warm pipelines) | 7.461 ms wall (all rounds, including the final readback of `sum_values` and the point); `sp1-gpu-cudart` live-byte peak 2 MiB over the stage; `phys_footprint` 135,758,520 B before, 135,824,056 B after |
| Stage suite wall (8 cases × 2 challengers × 3 paths + repeats, CPU reference included) | about 55 s |
| CUDA reference (PLAN) | "jagged ~9 GiB" per shard covers the whole jagged PCS phase at CUDA tiers; the jagged eval part is the 2 MiB above |

## Verified vs assumed

- **Verified (M5 Max only)**: the jagged evaluation proof equals the CPU prover's (every message, point, evaluation, challenger state after the stage) for both challengers on 8 cases and all three device paths, and verifies; the in-crate CUDA tests pass on Metal; the fold metadata equals the model in both look-back modes up to 8192 chained threadgroups, and each mode's route is checked to have run; chip layouts equal the model; determinism over 20 + 6 process runs and in-process repeats; residency heap and set modes; shader/API validation and the pointer/residency debug checks on the default path; G-IR at all six settings on the I4b TUs and on the shipped library.
- **Assumed**: M1–M4 and macOS 26 (P1-M14 pending, E-W1b-13): `auto` selects the multi-pass fallback there, which is tested here on M5 but not on those chips; that the 32 lanes of the warp interpolate kernel's single SIMD-group are threads 0..31 (F3/X5 tested `rank % 32 == lane` on M5); performance (not a benchmark; W6).

## Findings and hand-offs

- **W2 gate / I6**: the whole-shard T2′ of the PCS stage needs I1, I2b and I3a/b merged; run `T2P_DET=1 t2p.sh metal fib` (then `zkop`) then.
- **H1e / H1c (owner of the `SP1_METAL_DEBUG` pointer check)**: empty Rust buffers pass their dangling pointer (`NonNull::dangling()`, the alignment: 0x4 for ext) as kernel arguments; the round-by-round jagged-assist path does it for the phase-1 current rho, which the kernel never reads. The debug check reports it as unresolved, so `SP1_METAL_DEBUG=1` fails that (non-default) path. Options: treat a pointer equal to a power of two below 64 as an empty allocation in `check_pointer`, or pass null for empty points in the caller. Not changed here (another item's file; release mode is unaffected).
- **Merge gate**: `metal_gates.sh`'s O0 step now includes `jagged_assist.metal` (about 205 s to scan alone at O0) and `jagged_assist_mf32.metal` (about 160 s); run the O0 setting in its own command or split it.
- **P1-M14**: when owner results arrive, extend `VERIFIED_CHIPS` in `sys/src/metal/lookback.rs` together with `residency.rs`.
- **F3 / a later item**: the block-sum helper is now copied in `reduce.metal` (K1), `jagged_sumcheck.metal` (I4a) and `include/jagged_assist/jagged_assist.h` (I4b); a shared header would remove the copies.
- **`loops_reviewed.txt`**: `--scan-loops` reports stale entries (compat.h, F1 test TUs; E-W1b-7). Not touched here (I4b adds only inline `@sp1-loop` markers).

## PARITY.md rows to add (I4b table)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Fold-metadata scan (`jagged_fold_metadata_kernel`) | ticketed decoupled look-back, one launch | the same ticketed kernel by default on chips with P1-M14 results (M5); elsewhere a three-pass fallback (`jagged_fold_metadata_mp_*`); `SP1_METAL_LOOKBACK=auto\|ticketed\|multipass`; same output words | P1-M14 (owner runs on M1–M4 decide the default there) |
| `scan_values` / `block_counter` / `flags` after the fold-metadata launch | counter = tiles, flags set, scan = inclusive tile prefix | ticketed: the same; multi-pass: scan the same, counter and flags untouched (no caller reads them) | none |
| Round-finalize challengers of the jagged eval (`interpolateAndObserve_*`, `bp_cached_interpolate_*`) | three `observe_ext` and one `sample_ext` call sites | one `observe_exts_sample_ext(c0, c1, c2)` call (X5's one-site rule; E-W1b-7's MultiField32 instantiation); same transcript | none |
| `bp_cached_interpolate` duplex on SYCL-style one-thread staging | not used on CUDA/HIP (warp path) | warp path, as CUDA | none |
| Jagged-eval stage transcript check | CUDA CI checks the proof verifies | stage-level CPU-vs-Metal transcript test for both challengers and all three device paths (`jagged_assist/tests/metal_jagged_assist.rs`); whole-shard T2′ once earlier stages are ported | I6 |
| `SP1_METAL_DEBUG` and empty-buffer kernel arguments | n/a | the debug pointer check refuses Rust's dangling pointer of an empty buffer (round-by-round jagged-assist path only) | H1e follow-up (hand-off above) |
| Remaining unported live getters | — | 99 on this branch (110 on its base, less the 11 live getters here); other W2 items change it in parallel | K/X/I items, PAR13 |
