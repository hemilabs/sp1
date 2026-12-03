# I3a: zerocheck auxiliary kernels (pad/adj, geq corrections, GKR sweeps, aggregation, jagged MLE)

Date 2026-11-23. Branch `sp1metal/I3a` (worktree `/Users/user/zkminer/deps/sp1-wt-I3a`), from `zkminer/metal` @ `f300eedf8` (W1b gate). Machine M5 Max, 36 GB, macOS 27.2, Apple metal 32023.922. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs: `/Users/user/zkminer/scratch/sp1/W2/I3a/`.

## What I3a delivers

PLAN §6 W2 row I3a: "Zerocheck aux: pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE (14 live)". The "14" is the six `pad_adj` tiers plus the eight geq, GKR-sweep and aggregation getters. The row also names "jagged MLE" (3 more live getters), and two live getters belonged to no item: the ColumnTile kernels, which `zerocheck/src/prover.rs` launches in the same per-round pass, and `zerocheck_pad_adj_coop_kernel`, which E-W1-12 offered to I3b and which is launched by default. I3a ports all of them, plus the unreferenced and test-only getters of the same CUDA files, which cost one instantiation each.

**24 getters ported, 20 of them live.** The table now reads 273 declared, 177 live (unchanged), 89 ported (was 65), 108 live unported (was 128).

| File | CUDA source (ported from) | Getters |
|---|---|---|
| `sys/metal/include/zerocheck/zerocheck.h` (new) | `include/zerocheck/sequential.cuh:12-161` (DagInstr, LeafRef, BcOp, ChunkStatic, ChipLayout, BlockDispatch, interp_load_pair), `bivariate.cuh` (nodes, mul_small_pow2, interp helpers), `geq_corrections.cuh` (VirtualGeqState), `gkr_sweep.cuh` (ChipGkrInfo, block constants), `column_tile.cuh` (ColumnTermEntry), `include/sum_and_reduce/reduce.cuh:19-65` (partialBlockReduce) | shared header for I3a and I3b |
| `sys/metal/kernels/zerocheck_aux.metal` (new) | `lib/zerocheck/aggregate.cu:12-73` | `zerocheck_aggregate_partials_kernel`, `zerocheck_aggregate_partials_strided_kernel` |
| | `lib/zerocheck/geq_corrections.cu:28-224` | `zerocheck_fix_geq_state_kernel`, `zerocheck_geq_corrections_kernel`, `zerocheck_geq_corrections_bivariate_kernel` |
| | `lib/zerocheck/gkr_sweep.cu:17-270` | `zerocheck_gkr_sweep_{kb,ext}_kernel`, `zerocheck_gkr_corner_sweep_kb_kernel` |
| | `lib/zerocheck/pad_adj.cu:15-159` | `zerocheck_pad_adj_{32,64,128,256,512,1024}_kernel`, `zerocheck_pad_adj_coop_kernel` (the CUDA/HIP warp reduce, not SYCL's two-sub-group block reduce) |
| | `lib/zerocheck/column_tile.cu:24-133` | `zerocheck_column_tile_{kb,ext}_kernel` |
| | `lib/zerocheck/layout_check.cu` | library kernel `zerocheck_layout_probe` (no getter) |
| `sys/metal/kernels/jagged_mle.metal` (new) | `lib/zerocheck/jagged_mle.cu:6-81`, `include/zerocheck/jagged_mle.cuh:6-79`, `include/tracegen/jagged_tracegen/jagged.cuh:8-347` (upper_bound_u32, fixLastVariableTwoPadding, fixLastTwoVariablesTwoPadding, fixLastVariableTwoPaddingInfo, evaluate) | `fix_last_variable_jagged_{felt,ext}`, `fix_last_two_variables_jagged_felt` (live); `jagged_eval_kernel_chunked_felt` (test-only); `jagged_eval_kernel_chunked_ext`, `initialize_jagged_info`, `fix_last_variable_jagged_info` (unreferenced) |
| `sys/src/metal/layout_probes.rs` (T3's file) | `lib/zerocheck/layout_check.cu` | the 7 `zerocheck_layout_*` FFI probes now report the MSL layouts (they panicked "not ported" before) |
| `zerocheck/src/prover.rs` | — | Metal arm: `pad_adj_coop` only when its value slots fit in 32 KiB (below) |

Not ported: none of the zerocheck aux kernels is left. The interpreter kernels (`zerocheck_fused_sequential_*`, bivariate, uniform, vec, cooperative) are I3b's.

### Translation decisions

- **Parameters**: one `constant P& p [[buffer(0)]]` struct per kernel in CUDA's argument order. The packer's C alignment matches these structs: `ext` arguments are 4-byte aligned, and a by-value `JaggedMle` is `bytes:24:8:ptrs`, the Rust `JaggedMleRaw`. Device structs (`ChunkStatic`, `ChipLayout`, ...) hold `device T*` members, read through `const device T*`. `ChipLayout::{main,preprocessed}_ptr` are element offsets, not pointers, as on CUDA. Integer widths follow CUDA: 64-bit where CUDA has `size_t`, 32-bit where it has `uint32_t`. CUDA's 32-bit shifts are kept as they are (`row_idx << 1`, the jagged evaluation's `i << 1`).
- **Reductions**: CUDA's `cg::reduce` over the 32-wide warp becomes `zc_simd_sum`, K1's five constant-mask xor shuffles into fresh locals. compat.h's `cg::reduce` is not used (E-W1b-7: it fails G-IR with the extension field). CUDA's `partialBlockReduce` becomes `zc_block_reduce`, CUDA's tree including the non-power-of-two tail fold. Every reduced value is a field sum, which is exact and order-independent, so the results are bit-identical to CUDA's whatever the tree (PLAN 4.13). There are no atomics except the fault word.
- **AssertCursor lambda**: the walk is written out in `pad_adj` as an inline `while (i == next)` loop. The kernels contain no lambdas.
- **Private register file** (`pad_adj<MAX_REGS>`): `felt_t regs[MAX_REGS]` up to 1,024 words (4 KiB per thread). This is the R17 shape, so it runs in the stress gate below. Every register operand is checked against the tier. An out-of-range register raises `FAULT_INDEX` and the thread stops; CUDA would read or write out of bounds instead.
- **Faults** (PLAN 4.11, E-W1-11):
  - CUDA's `__trap()` sites raise `FAULT_TRAP` and the thread stops. They are `fix_geq_state` on `num_vars == 0`, an unknown `pad_adj` opcode, and `fix_last_two_variables` on an odd pair height.
  - `pad_adj_coop` raises `FAULT_TRAP` on an unknown opcode and keeps walking, because every lane must reach the level barriers. The request fails either way.
  - Launch-shape preconditions that CUDA only assumes raise `FAULT_SHAPE`. The GKR sweeps need a block of 256: their wide paths count 8 warps per block. `pad_adj_coop` needs one 32-lane SIMD-group.
- **`Corners`**: CUDA's `ext_t acc[4]` corner arrays became four locals passed by reference. A first version used a struct returned by value from a helper (`corners_zero()`), and the auto-O0 G-IR scan rated it tier S (PLAN 4.4: no out-of-line by-value aggregates). The fix is in the commit.
- **Index arguments**: kernels without SIMD-group logic take `SP1_GRID_INDEX_ARGS` (E-W1b-7). They are `fix_geq_state`, the `pad_adj` tiers and the jagged folds. The 13 SIMD-group kernels take `SP1_KERNEL_INDEX_ARGS` and are `simd32`.
- **Layout probes**: on Metal the "C side" of the 7 `#[repr(C)]` structs is the MSL header, so `layout_probes.rs` runs the library kernel `zerocheck_layout_probe` once. The kernel writes `sizeof` and `__builtin_offsetof` of each MSL struct (MSL has no `offsetof` macro) into an allocator buffer, read back once. The result is kept for the process. `zerocheck/tests/ffi_layout.rs` then passes unchanged. The header also `static_assert`s the CUDA sizes.

### The Metal arm in `zerocheck/src/prover.rs` (shared crate, additive)

`compute_padded_row_adjustment` launches `zerocheck_pad_adj_coop` with `max(coop_n_phys) * 4` bytes of dynamic threadgroup memory, and does not check that against 32 KiB (E-W1-12). On Metal, a tier whose slots need more than 32 KiB now takes the tiered `zerocheck_pad_adj_*` kernel instead. CUDA's comment in `pad_adj.cu` states that it is bit-identical, and `pad_adj_coop_matches_the_sequential_kernel` checks it. CUDA, HIP and SYCL behaviour is unchanged (`BACKEND != "metal"` keeps `coop_fits = true`). The site carries the H3 citation, and `metal_policy_arms` passes 2/2.

**Not exercised:** the >32 KiB fallback itself; no test builds a tier that large. Real chips' `coop_n_phys` was not measured.

## Tests

**`sys/tests/metal_i3a.rs`**: 18 tests, plus 2 ignored (the fault child and the largest tier). Every kernel runs through its getter, `cuda_launch_kernel`, the table, the PSO and the packer, with `cuda_malloc` memory and device structs holding `cuda_malloc` addresses, as the prover builds them. The references are CPU models of each CUDA kernel in Plonky3 KoalaBear and its extension. Outputs are poisoned (0xa5) before each launch, so every element is checked as written, and the first difference is reported.

- **aggregate / strided**: 0 to 4,097 triples; strides 1, 3, 4, 12; blocks 32, 96, 160, 256, 288 (non-power-of-two SIMD-group counts).
- **fix_geq_state**: 1 to 1,000 chips, even and odd thresholds, non-unit `geq_coefficient`.
- **geq corrections** (univariate and bivariate): thresholds at 0, at both ends of the summed range and beyond; heights 2, larger than the row limit, and random; a reversed subset of chip indices; `rest_point_dim` 0 to 12; blocks 96, 224, 256.
- **gkr_sweep** (kb and ext) and **corner sweep**: chips that are narrow, exactly 32, just wide, 300 and 2,100 columns, main-only and preprocessed-only. Corner chips cross the 256-column narrow/wide line, and heights are and are not multiples of four. Rows run past the row limit, and dispatch tiles split chips. A guard region after the last chip catches unguarded reads.
- **column_tile** (kb and ext): const and public coefficients, the negate bit, main and preprocessed leaves, a `row_start` offset, and grids smaller than the work (the grid-stride loop).
- **pad_adj**: all 6 tiers on random bytecode whose registers span the whole tier. It includes 0, 1 or 2 asserts per instruction, empty chunks, random forwarding flags (which must be ignored), and 1 to 130 chunks across a 64-thread block.
- **pad_adj_coop**: SSA chunks with a level schedule (up to 1,024 values). The result equals the model and `pad_adj<1024>` on the same chunk.
- **fault child**: an out-of-tier register (index fault), an unknown opcode (trap), an exhausted geq state (trap, state unchanged) and a GKR sweep at block 128 (launch shape). Each one fails the sync naming its kernel and writes nothing.
- **jagged folds**: 1 to 300 columns; pair heights 2, 4, 6 and random; felt and ext input; the caller's grid and a single 32-thread block. `fix_last_two_variables_jagged_felt` equals two chained single folds on data and column index (CUDA's claim). The info kernels are tested too.
- **jagged eval** (felt and ext): one column, three columns over 3 chunks, 3,000 tiny columns (more than 16 columns per chunk, the global path), and 40 random columns.
- **`layout_probes_report_the_msl_structs`**: the 7 probes return CUDA's sizes and offsets.
- **`largest_tier`** (ignored; plain `gpu-run`):
  - folds and chunked evaluation at 2^26 pairs (2^27-element trace);
  - a GKR sweep over a 2^24-row chip.

**Mutations** (positive controls; `mut/run.sh` applies one source mutation, rebuilds, runs, then restores the file byte for byte; `mut/mutations.log`): **10/10 killed**.

| Mutation | Killed by |
|---|---|
| M1 aggregate writes total 1 into slot 2 | `aggregate_partials` |
| M2 geq weight `>` → `>=` | `geq_corrections`, `geq_corrections_bivariate` |
| M3 no SIMD-group sum in the wide GKR path | `gkr_sweep` |
| M4 corner guard removed | `gkr_corner_sweep` (re-killed after the Corners rewrite) |
| M5 one assert per instruction (`while` → `if`) | `pad_adj_tiers` |
| M6 second padding zero not written | `fix_last_variable_jagged` |
| M7 wrong shared column coefficient | `jagged_eval_chunked` |
| M8 negate bit ignored | `column_tile` |
| M9 bivariate corner a01 from t10 | `geq_corrections_bivariate` |
| M10 coop assert slot ignored | `pad_adj_coop_matches_the_sequential_kernel` |

**Stress family `zerocheck`** (`sys/tests/metal_stress.rs`, T1's file, additive; default in `run_stress.sh`):
- Every `pad_adj` tier runs on 4,096 chunks of 256 instructions.
- It dispatches as the runtime does: parameters by `set_bytes`, the fault word at buffer 30, `use_resource` for buffers reached through pointers.
- Each output is compared with rep 0 and with a CPU model, and the fault word must be 0.
- `stress_zerocheck_quick` (3 reps, 256 chunks) runs in the normal suite.

**Existing GPU-crate tests now green on Metal (T3 rows to flip):**
- `zerocheck/tests/ffi_layout.rs` 7/7;
- `zerocheck/tests/column_tile_oracle.rs` 1/1;
- `primitives::tests::test_jagged_mle_eval_{core,keccak,secp}` 3/3 (heavy, plain `gpu-run`, one at a time; real traces against the host evaluation).

`test_jagged_mle_eval_individual_core` now stops at I4b's `jagged_fold_metadata_kernel`.

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| G-BX | `gpu-run --light cargo test --release -p sp1-gpu-sys --test metal_i3a` | 18/18 (2 ignored by design) |
| G-BX largest tier | plain `gpu-run`, `largest_tier --ignored` (`largest-tier.log`) | pass, 9.8 s |
| G-BX crate level | zerocheck `ffi_layout`, `column_tile_oracle`, `test_jagged_mle_eval_{core,keccak,secp}` (`zerocheck-primitives.log`) | 11/11 |
| G-DET | test binary 20× (`--test-threads=4`), then `SP1_METAL_RESIDENCY=heap` and `=set` (`det.log`, again after the Corners change `det2.log`); every run compares exactly with the CPU model | 20/20, heap 18/18, set 18/18 |
| G-DET stress (R17) | `STRESS_ONLY="control zerocheck" run_stress.sh … 1000` at O2, O0, Oz (`stress-a/`) and auto-O2, auto-O0, auto-Oz (`stress-b/`), plain `gpu-run` | all 6 tiers 0/1000 differ from rep 0, 0/1000 differ from CPU at all 6 settings. The race control saw 999/1000 differences, `r17-index-init` 0/0, and the R17 defect reproducer was **present** at O2 and auto-O2 (wrong 1,000/1,000), so the gate was sensitive. Variant-library `metal_audit` passes at every level. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1 … --test-threads=1` (`gval.log`, `det2.log`) | 18/18; validation banners only; no validation messages, fault or pointer reports |
| G-IR (full tree) | `metal_gates.sh` with `GATES_SETTINGS` = O2, Oz, auto-O2, auto-Oz, one per run, `SP1_METALLIB` = the cargo-built library (`gates2-*`) | all PASS: selftest, table-check, table-selftest, ir, audit, lib, loops; **prod PASS** (byte-identical to the O2 kernels library) |
| G-IR (O0, auto-O0) | the full-tree O0 scan did not finish in 10 minutes (another agent's O0 scans were running) (`gates-O0/`). So `emit_ir.sh` ran on all TUs and `ir_scan --fail-tiers ASPI` plus `metal_audit` ran on I3a's two TUs, at all 6 settings, with `--scan-loops` (`gir-mine/`). | A=S=P=I=0 at every setting after the Corners fix; auto-O0 B=8 C=732, auto-Oz B=2 C=6 (informational, as K1); audit 25 kernels, 0 tg/lane/simd32/i128 findings; loops clean (only stale-registry notes from TUs outside the subset) |
| GPU gate tests | `metal_audit` 2/2, `metal_stress` 3/3, `metal_kernel_table` 11/11, `metal_launch` 26/26 | pass |
| All sys binaries | `gpu-run --light cargo test --release -p sp1-gpu-sys --lib --tests --no-fail-fast` (`sys-tests.log`) | all pass except the 2 known ones: `free_live_blocks` (2 GiB, over `--light`; passes 1/1 under plain `gpu-run`) and `metal_residency_heap::the_device_budget_evicts_whole_heaps_only` (E-W1b-8 flake; 8/8 with `--test-threads=1`) |
| G-MEM | `zz_memory_report`, whole suite `--test-threads=1` (`gmem.log`) | peak allocator GPU-resident 18,776,064 B, device allocated 19,709,952 B; `phys_footprint` 562,791,120 B (lifetime peak 562,807,504 B) |
| G-MEM largest tier | `largest_tier` | peak allocator GPU-resident 4,236,349,440 B (3.95 GiB), device 4,237,197,312 B; lifetime peak `phys_footprint` 13,346,482,088 B (12.4 GiB, mostly the host model's vectors) |
| T2′ | `T2P_DET=1 t2p.sh metal fib` (`t2p/`) | **does not reach zerocheck**: aborts at `generate_col_index` (I1's) in jagged tracegen setup, exactly as at the W1b gate. The zerocheck stage comparison needs I1, I3b and I4b (fold metadata) first. |
| H3 grep | `metal_policy_arms` | 2/2 |
| Zerocheck policy | `prover::tests::*` and `test_zerocheck_high_max_reg` | 4/4 |
| Clippy | `-p sp1-gpu-sys -p sp1-gpu-zerocheck --no-deps --all-targets --all-features -D warnings -A incomplete-features`, `SP1_GPU_BACKEND=metal` and `none` | pass, pass; no allow attributes |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -p sp1-gpu-zerocheck` | applied, clean |
| G-REG Linux | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu`, backend unset (`greg-linux-sys.log`) | pass. With `-p sp1-gpu-zerocheck` the cross check stops in `ring`'s build script (no `x86_64-linux-gnu-gcc` on this Mac), before any fork code. The zerocheck change compiled on the non-Metal backend through the `SP1_GPU_BACKEND=none` clippy run. |
| C1 (Docker Linux/Windows) | not run: owner-blocked (E-W1b-1) | open |
| G-PERF | not required for a kernel item; no timings taken | — |

## Verified vs assumed

- **Verified (M5 Max only):**
  - bit-exactness against the CPU models on the shapes above, including 2^26 pairs;
  - the real-trace jagged evaluations;
  - MSL struct layouts equal to Rust's;
  - determinism over 20 process runs and 1,000-rep stress at 6 codegen settings;
  - shader validation and residency in heap and set modes;
  - every fault path named above.
- **Assumed:**
  - M1–M4 and macOS 26 (P1-M14 is still pending).
  - That real chip bytecode behaves like the random bytecode. `pad_adj` has not yet run on a real shard's chunks. That happens in I3b's zerocheck tests and in T2′ once I1, I3b and I4b land.
  - The `pad_adj_coop` >32 KiB fallback (not exercised).
  - Performance: not measured. Indices are 64-bit where CUDA's are `size_t`.

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Merge note |
|---|---|---|
| `sys/src/metal/kernels/table.rs` (H2, generated) | regenerated: 24 entries Ported, and some usages now TestOnly because the new tests reference them | **On a conflict, regenerate; never merge by hand** (E-W1b-3). Counts unchanged at 273 declared / 177 live, so `EXPECTED` is untouched. |
| `sys/src/metal/layout_probes.rs` (T3) | the probes run the MSL layout kernel instead of panicking | — |
| `sys/tests/metal_stress.rs` (T1) | `zerocheck` family plus its quick test, appended; module doc lists the family | additive |
| `tools/metal/run_stress.sh` (T1) | `zerocheck` added to the default families (and its comment) | one-word change |
| `sys/metal/include/README.md` (F1/F3 list) | owner line for `zerocheck/zerocheck.h` | one line |
| `zerocheck/src/prover.rs` (shared with I3b) | `coop_fits` Metal arm in `compute_padded_row_adjustment` | 7 lines; I3b may also edit this file (E-W1-12) |

No change to `build.rs`, `sys/src/metal/mod.rs`, any `Cargo.toml` or `PARITY.md`. No new crate. The MSL is compiled only by the Metal build. The new Rust test is gated `#![cfg(all(target_os = "macos", metal_backend))]`, and the stress additions sit in a file with the same gate.

## PARITY.md rows to add (I3a table)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| `zerocheck_pad_adj_coop` dynamic threadgroup memory over 32 KiB | launched (fails at launch above the device's shared-memory limit) | the tier falls back to the tiered `zerocheck_pad_adj_*` kernel (bit-identical result) | PAR4 (with the cooperative interpreter) |
| `zerocheck_pad_adj_*` register operand above the tier | out-of-bounds private-array access | `FAULT_INDEX`, nothing written, the request fails naming the kernel | none |
| `zerocheck_gkr_{,corner_}sweep` with a block other than 256; `pad_adj_coop` with a block other than 32 | wrong rows or wrong reduction (assumed shape) | `FAULT_SHAPE`, nothing written | none |
| `pad_adj_coop` unknown opcode | `__trap()` aborts the kernel | `FAULT_TRAP`, the walk finishes with a zero value, the request fails | none |
| `pad_adj_coop` on SYCL (two 16-wide sub-groups) | SYCL block reduce in the slots' memory | CUDA/HIP form: one 32-lane SIMD-group sum | none |
| `zerocheck_layout_*` FFI layout probes (test-only) | static C arrays of `sizeof`/`offsetof` | measured once on the GPU by `zerocheck_layout_probe` (replaces the T3 row "exported, panic not ported") | closed |
| Remaining unported live getters | — | 108 (from 128) | I-items, PAR13 |

## Hand-offs

- **I3b**:
  - include `zerocheck/zerocheck.h` for `ChunkStatic`, `ChipLayout`, `BlockDispatch`, `interp_load_pair`, the bivariate helpers and `zc_simd_sum`/`zc_block_reduce`;
  - `GKR_SWEEP_BLOCK_SIZE` and the DAG flags are there too;
  - the cooperative kernels' `uint2` code layout is `ChunkStatic::coop_code`;
  - E-W1-12's first bullet (`pad_adj_coop` 32 KiB) is done here; the `BIV_G` filter is still I3b's.
- **I4b**: the zerocheck jagged evaluation is ported. `test_jagged_mle_eval_individual_core` and most zerocheck lib tests now stop at `jagged_fold_metadata_kernel`.
- **T3**:
  - flip the 11 rows above to pass (ffi_layout 7, column_tile_oracle 1, jagged_mle_eval 3);
  - move `test_jagged_mle_eval_individual_core` to "unported: jagged_fold_metadata_kernel";
  - E-W1b-2's "jagged_eval_kernel_chunked_felt (3)" is closed.
- **T1**: `make metal-gates` at O0 and auto-O0 over the whole tree took more than 10 minutes on a loaded machine. A unit or TU filter in `metal_gates.sh` would let items gate their own TUs; I3a did that by hand (above).
- **I6 / T2′**: the first T2′ run that reaches zerocheck must confirm these kernels in the real transcript (deterministic-grind mode).
