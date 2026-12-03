# I4a: jagged sumcheck and hadamard sumcheck kernels

Date 2026-11-23. Branch `sp1metal/I4a` (worktree `/Users/user/zkminer/deps/sp1-wt-I4a`), from `zkminer/metal` @ `f300eedf8` (Wave 1 and the W1b gate merged, so K1 and X5, I4a's dependencies, are in). Machine M5 Max, 36 GB, macOS 27.2, Apple metal 32023.922. Paths are relative to `sp1-gpu/` unless absolute. Logs: `/Users/user/zkminer/scratch/sp1/W2/I4a/`.

## What I4a delivers

PLAN §6 W2 row I4a: "Jagged sumcheck / hadamard sumcheck (6). T2′ equal. Peak memory recorded (CUDA ~9 GiB)." The "6" are the six CUDA templates of `lib/jagged_sumcheck/`; they have **11 getters, all live**, and all 11 are ported. The table now reads 273 declared, 177 live (unchanged), **76 ported** (65 + 11).

| CUDA source (ported from) | MSL (`crates/sys/metal/kernels/jagged_sumcheck.metal`) | Getters | Caller |
|---|---|---|---|
| `lib/jagged_sumcheck/hadamard.cu:12-56` `hadamardSumAsPoly<F, EF>` | `hadamard_sum_as_poly<F>` | `hadamard_sum_as_poly_{base_ext,ext_ext}_kernel` | `jagged_sumcheck/src/hadamard.rs` (`simple_hadamard_sumcheck`, the "playground"; bench only on the prover path) |
| `hadamard.cu:58-140` `hadamardFixLastVariableAndSumAsPoly<F, EF>` | `hadamard_fix_last_variable_and_sum_as_poly<F>` | `hadamard_fix_last_variable_and_sum_as_poly_{base_ext,ext_ext}_kernel` | same |
| `lib/jagged_sumcheck/jagged_sumcheck.cu:9-84` `jaggedTwoRoundSumAsPoly` | `jagged_two_round_sum_as_poly` | `jagged_two_round_sum_as_poly` | `jagged_sumcheck/src/sumcheck.rs` (`jagged_sumcheck`, shard prover phase `basefold_jagged_sumcheck`) |
| `jagged_sumcheck.cu:86-149` `jaggedTwoRoundFixAndSum` | `jagged_two_round_fix_and_sum` | `jagged_two_round_fix_and_sum` | same |
| `jagged_sumcheck.cu:151-237` `paddedHadamardFixAndSum` (with CUDA's guarded `secondIdx` stores) | `padded_hadamard_fix_and_sum` | `padded_hadamard_fix_and_sum` | same (`SP1_GPU_HADAMARD_2R=0` tail) and the playground |
| `jagged_sumcheck.cu:245-335` `hadamardFoldOne`, `hadamardFoldAndGrid<FOLDS, ROUNDS>` | `fold_one<FOLDS>`, `hadamard_fold_grid1<FOLDS>`, `hadamard_fold_grid2<FOLDS>` | `hadamard_fold{1,2}_grid{1,2}` | same (default multi-round tail) |
| `include/jagged_sumcheck/jagged_sumcheck.cuh` (`fixLastVariableInner`, `JaggedSumcheckData::fixLastVariableValue`), `include/tracegen/jagged_tracegen/jagged.cuh` (`JaggedMle` layout) | `padded_fold_pair`, `jagged_fix_value`, `jagged_q`, `struct JaggedSumcheckMle` | helpers | — |

There is no PTX path in these sources; HIP compiles the same `.cu`, SYCL the same templates. `include/jagged_sumcheck/hadamard.cuh` declares `hadamard_sum_as_poly_base_kernel`, which has no definition and no Rust declaration (nothing to port).

### Translation decisions

- **Parameters**: one `constant P& p [[buffer(0)]]` struct per kernel in CUDA's argument order; `size_t` → `ulong`, every index 64-bit; grid strides `ulong(blockDim) * gridDim`. CUDA's `1 << numVariablesMinusOne` (an `int` shift) is `ulong(1) << n`.
- **`JaggedMle<JaggedSumcheckData>` by value**: `struct JaggedSumcheckMle { colIndex, startIndices, base, eqZCol, eqZRow, height }`, 48 bytes, 8-aligned, the Rust `JaggedFirstRoundPolyRaw` (`jagged_sumcheck/src/sumcheck.rs`), nested as a field of the parameter struct (PLAN 3.3). See "Shared-file changes" for its new argument kind.
- **Block sums**: CUDA's `partialBlockReduce(block, tiled_partition<32>, v, shared)` is K1's pattern: five `simd_shuffle_xor` with constant masks into fresh locals (E-W1b-7: no compat.h `cg::reduce` on extension values), then CUDA's tail fold and power-of-two tree in threadgroup memory. The helper ends with a barrier, so back-to-back reductions (2 or 8 per kernel) are ordered; CUDA leaves that `block.sync()` to callers and omits it in `jaggedTwoRoundSumAsPoly` (reduce.cuh's own comment calls that a race). The helpers are a local copy of K1's `reduce.metal` ones (internal linkage, R17b); a shared header is a hand-off (below).
- **`tile.shfl(v, 0)` on a tile of 2** (`hadamardFixLastVariableAndSumAsPoly`): `simd_shuffle(v, lane & ~1)`. As in CUDA, it is inside the divergent grid-stride loop; the source (even) lane holds the smaller index, so it is active whenever the odd lane is. It assumes an even block and grid stride (the callers' 256), as CUDA does.
- **Private arrays removed** (R17/R18, PLAN 4.4): CUDA's `acc[8]`, `q[2][2]`, `once[2]`, `folded[2]` and `p[G]`/`q[G]` are named scalars; the `FOLDS`/`ROUNDS` branches of `hadamardFoldAndGrid` (with CUDA's `3 % G` index guards) are two kernel templates (`grid1`, `grid2`) with explicit `fold_one<1>`/`fold_one<2>` specialisations. ir_scan reports A = S = P = 0 at every setting, so no `run_stress.sh` family was needed (as for K1).
- **Field expressions**: `alpha * one + (F::one() - alpha) * zero` with `F` the base field is written `(EF::one() - alpha)` (the same field element); `interpolateLinear` is F1's. Field arithmetic is exact, so every output and every partial equals CUDA's and the CPU's bit for bit whatever the grouping.
- **Thread-0 stores**: CUDA's `threadIdx.x == 0` is `sp1_thread_rank == 0` (equal for the callers' `blockDim.y == 1`; CUDA's would store the same value from several threads otherwise).
- **No faults**: the jagged kernels have no bounds checks, as in CUDA (column lengths are padded to multiples of 16; the host asserts pair counts that are multiples of 2 and 4).
- **Determinism**: no atomics; per-block partials are reduced on the host side by `sum_dim` (K1 kernels).

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Why |
|---|---|---|
| `crates/sys/src/metal/kernels.rs` (H2/H1c) | new `ArgKind::BytesPtrPrefix { size, align, ptr_words }` variant plus its `size()`/`align()` arms; `Bytes` unchanged | With `bytes:48:8:ptrs`, the `SP1_METAL_DEBUG` check treats every 8-byte word as a pointer and refused the struct's `height` field ("argument 1: pointer 0x8 is not in any allocated region", first G-VAL run, `gval.log` history). PARITY row "`bytes:…:ptrs` debug check" (§2) named "H2 (finer annotation if a kernel needs it)": this is that annotation. I4b (`JaggedMle` with other dense data) and the zerocheck items will need it too. |
| `crates/sys/src/metal/launch.rs` (H1c) | one match arm in `pack_into`: collect the first `ptr_words` words of a `BytesPtrPrefix` argument | as above |
| `tools/metal/gen_kernel_table.py` (H2) | `BYTES_RE` accepts `bytes:<size>:<align>:ptrs<k>` (k >= 1, align 8, 8k <= size), `rust_arg` emits `BytesPtrPrefix`; docstring | as above |
| `tools/metal/test_gen_kernel_table.py` (H2) | `test_pointer_prefix_kind` plus three annotation-error cases | generator self-tests 18/18 |
| `crates/sys/src/metal/kernels/table.rs` (H2, generated) | regenerated | 11 entries Ported, two use `BytesPtrPrefix`. **On a conflict, regenerate (`python3 sp1-gpu/tools/metal/gen_kernel_table.py`); never merge it by hand** (E-W1b-3). |

No change to `build.rs`, `sys/src/metal/mod.rs`, any `Cargo.toml`, `Cargo.lock`, `PARITY.md`, `loops_reviewed.txt` or `EXPECTED` (no getter added or removed; declared 273 and live 177 unchanged). No new crate. Every Rust change outside tests is in `sys/src/metal/` (compiled only under `cfg(metal_backend)`) or in tools; the MSL is compiled only by the Metal build; the new tests are `#![cfg(all(target_os = "macos", metal_backend))]` (sys) and `#![cfg(target_os = "macos")]` plus a runtime `BACKEND == "metal"` check (jagged_sumcheck crate, the X5 pattern). CUDA/HIP/SYCL/Windows behaviour is unchanged (G-REG below).

## Tests

**`crates/sys/tests/metal_jagged_sumcheck.rs`** (11 tests + 2 ignored; through each getter → `cuda_launch_kernel` → table → PSO → packer, `cuda_malloc` memory):
- CPU models (Plonky3 KoalaBear / ext4) of every kernel that reproduce its outputs **and its per-block partial slots** (thread `t` of block `b` takes the grid-stride indices `b*B + t + k*B*grid`), first difference reported.
- Heights 1, 2, 3, 4, 5, 7, 31/32/33, 63/64/65, 255/256/257, 511/512/513, 1023-1025, 4095-4097, 2^16±1, 2^16, 2^20-1, 2^20 (odd heights reach every zero-padding branch); launch shapes: the callers' (block 256, their grids), a 3-block grid (grid-stride loops), blocks of 32, 96, 160 (1, 3, 5 SIMD-groups: the tail fold); `hadamard_sum_as_poly` also with `grid.y` below the polynomial count.
- Sentinel words after the outputs of `padded_hadamard_fix_and_sum` and the four fold kernels (CUDA's guarded store must not write past the end); the fold-1 kernels get a random `a2` they must ignore.
- Jagged layouts: 1 to 300 columns of 8 to 2^17 pairs (multiples of 8 pairs, the 16-element padding).
- `the_jagged_struct_packs_five_pointer_words` (packer) and `the_debug_check_covers_the_jagged_struct` (child process with `SP1_METAL_DEBUG=1`: the valid struct launches and matches the model; a bad value in each of the five pointer words is refused naming the kernel and argument 1).
- `outputs_are_identical_across_runs` (20 launches of the jagged kernels and `fold2_grid2`, byte-identical, run 0 equal to the model); `zz_memory_report`; `large_shapes` (ignored, plain `gpu-run`: 2^26 dense pairs through both jagged kernels, full model comparison).

**`crates/jagged_sumcheck/tests/metal_jagged_sumcheck.rs`** (3 tests + 1 ignored): the stage-level transcript oracle (see "T2′" below).
- `jagged_sumcheck_matches_cpu`: 18 cases (tiny nv = 5..6 with lsh 3..6, a 4-chip layout with lsh 3..12, 24 uneven chips with lsh 5..16, about 2^21 elements with lsh 16 and 19). Host `JaggedTraceMle::from_chip_layout`, host eq tables (`Mle::blocking_partial_lagrange`), a CPU challenger with a random prefix. The reference is slop's `reduce_sumcheck_to_evaluation` over a `HadamardProduct` (what `JaggedProver::prove_trusted_evaluations` runs on the CPU) on the same dense p and q, zero-padded to the hypercube. Required equal: every round message, claimed sum, point and evaluation, both component evaluations, the `stacked_evals` snapshot (p folded `lsh` times, checked against a host fold) and the challenger state after the stage (next sampled extension element).
- `one_round_tail_matches_cpu`: the same cases in a child process with `SP1_GPU_HADAMARD_2R=0` (the `padded_hadamard_fix_and_sum` tail; the flag is a per-process `OnceLock`).
- `simple_hadamard_sumcheck_matches_cpu`: the playground path, base-ext and ext-ext, nv 2..18 (power-of-two heights: CUDA's own comment says those kernels do not handle padding).
- `stage_at_fixture_scale` (ignored, plain `gpu-run`): 2^27 dense elements (the T2′ fixtures' pinned threshold), 128 columns of 2^20 rows, lsh 21, 22 row variables; the proof passes `partially_verify_sumcheck_proof` from the same challenger state, the final evaluation equals `p_eval * q_eval`, `p_eval` equals the host evaluation of the trace, and the challenger states agree.

**Mutations** (positive controls; `scratch/sp1/W2/I4a/mut/run.sh` applies one source change, rebuilds, runs both suites, restores the file byte for byte, `cmp` checked; logs `mut/M*.log`):

| Mutation | Killed by |
|---|---|
| M1 `a5` of the two-round grid uses `q11` for `q10` | sys `jagged_two_round_sum_as_poly_kernel`, `outputs_are_identical_across_runs`; crate `jagged_sumcheck_matches_cpu` (round 1 message), `one_round_tail_matches_cpu` |
| M2 padded kernel stores at `secondIdx` unguarded | sys `padded_hadamard_fix_and_sum_kernel` (sentinel); crate `one_round_tail_matches_cpu` (round 3 message) |
| M3 `fold_one<2>` folds the second pair with `a2` | sys `hadamard_fold_and_grid_kernels`; crate `jagged_sumcheck_matches_cpu` (round 5 message) |
| M4 no non-power-of-two tail fold in the block sum | sys: all 6 reducing test groups (blocks of 96/160). The crate suite passes (its 256-thread blocks have 8 SIMD-groups, no tail): expected |
| M5 pair lane `lane` instead of `lane & ~1` | sys `hadamard_fix_last_variable_and_sum_kernels`; crate `simple_hadamard_sumcheck_matches_cpu`. (A first variant `lane ^ 1` survived: it is equivalent, since only odd lanes use the value.) |
| M6 jagged q interpolated with swapped endpoints | sys `jagged_two_round_fix_and_sum_kernel`; crate both jagged tests (round 2 message) |
| M7 odd-height padding of the playground fold ignored | sys `hadamard_fix_last_variable_and_sum_kernels`. The crate suite passes (power-of-two heights only): expected |

## T2′ (transcript comparison)

`T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh metal fib` at the committed tree (`t2p/metal-fib-det-20261123T124056.log`, thresholds 134217728 on both paths, `SP1_METAL_DETERMINISTIC_GRIND=1`): **the Metal run stops in setup at `generate_col_index`** (I1's kernel, "not ported to MSL yet"), as at the W1b gate. The PCS stage, which contains the jagged sumcheck, comes after LogUp-GKR and zerocheck, so the whole-shard T2′ comparison of this stage needs I1, I2a/b and I3a/b merged first; it is a hand-off to the W2 gate / I6. In its place the stage-level oracle above compares this stage's full transcript (every message, the point, the evaluations and the challenger state after it) with the CPU sumcheck code the CPU prover uses, on the same inputs. The stage has no grind, so deterministic-grind mode does not change it.

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| G-BX (kernels) | `gpu-run --light` `cargo test --release -p sp1-gpu-sys --test metal_jagged_sumcheck` | 11/11 (2 ignored by design) (`final-run.log`, `sys-run2.log`) |
| G-BX (large) | plain `gpu-run`, `large_shapes --ignored` | pass, 2^26 pairs (`large.log`) |
| G-BX (stage) | `gpu-run --light` `cargo test --release -p sp1-gpu-jagged-sumcheck --test metal_jagged_sumcheck -- --test-threads=1` | 3/3; fixture scale (plain `gpu-run`) 1/1 (`stage-fixture-scale.log`) |
| G-DET | both binaries 20× in a row (`det.log`: 20/20), the crate suite another 20× after the final changes (`final-run.log`: 20/20), plus `SP1_METAL_RESIDENCY=heap` and `=set` (all pass); 20 in-process repeats in `outputs_are_identical_across_runs` | pass |
| G-DET stress | not run: no R17 shape (no lambda, no private array, no interpreter), ir_scan A = S = P = 0 at all six settings | n/a |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, both suites, `--test-threads=1` (`gval.log`) | 11/11 and 3/3; validation banners printed, no validation message, no fault, no pointer or residency report. The first G-VAL run failed on the `height` word (fixed by `BytesPtrPrefix`) |
| G-IR | `scratch/sp1/W2/I4a/gir.sh` per setting O2, O0, Oz, auto-O2, auto-O0, auto-Oz: `emit_ir.sh` of every TU, then `ir_scan --fail-tiers ASPI` and `metal_audit` on the `jagged_sumcheck` TU, `build_variant.sh` of the whole library plus `metal_audit` on it (`gir/`); `ir_scan --scan-loops` on the TU; `prod`: the cargo-built `sp1_gpu.metallib` (`SP1_METALLIB`) `--scan-metallib` against the O2 IR, `metal_audit`, byte comparison (`gir/prod.log`) | all pass. ir_scan A=B=S=P=I=0 at every setting (Z=4 at O0, C=353 at auto-O0: informational, as K1); metal_audit 11 kernels, 0 tg/lane/simd32/i128 findings, no static threadgroup memory; libraries 91 kernels, 0 findings; loops: 28 sites, 0 unreviewed (19 `@sp1-loop` markers, 9 registry); prod 91 kernels, 0 findings, **identical** to the O2 library built here. A full `metal_gates.sh` run was attempted twice and stopped by the 590 s command limit while the machine was loaded by other W2 agents (its completed steps: selftest 10/10, table-check, table-selftest 18/18, ir/audit/lib at O2 over all 13 TUs all clean, `gates1.out`); the merge gate reruns the full script |
| G-MEM | `zz_memory_report` (`--test-threads=1`), `large_shapes`, `stage_at_fixture_scale` | see "Numbers" |
| Table | `gen_kernel_table.py --check` (current, 273), `--coverage` (OK), `metal_kernel_table` 11/11, `metal_launch` 26/26 | pass |
| G-REG (Metal) | `gpu-run --light` `cargo test --release -p sp1-gpu-sys --no-fail-fast` (`sys-tests.log`) | 253 passed, 1 failed, 27 ignored over 26 binaries; the failure is `free_live_blocks` (2 GiB, over the `--light` budget, known since W1), which passes under plain `gpu-run` (`free-live-blocks.log`) |
| Clippy | `cargo +1.97.1 clippy --release -p sp1-gpu-sys -p sp1-gpu-jagged-sumcheck --no-deps --all-targets -- -D warnings -A incomplete-features`, backend Metal (default) and `SP1_GPU_BACKEND=none` | pass, pass; no allow attribute added |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -p sp1-gpu-jagged-sumcheck` | clean |
| G-REG Linux | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu` and `-p sp1-gpu-jagged-sumcheck --lib` (backend unset) | pass, pass (`greg-linux*.log`) |
| C1 (Docker Linux/Windows) | not run (owner-blocked, E-W1b-1) | open |
| T2′ | above | Metal run stops at `generate_col_index` (I1); stage oracle passes |

## Numbers (measured on this M5 Max; other W2 agents were running, so timings are recorded, not benchmarks)

| What | Value |
|---|---|
| Kernel suite, whole binary, `--test-threads=1` (`zz_memory_report`) | peak allocator GPU-resident 91,287,552 B (87 MiB), peak device allocated 93,224,960 B, `phys_footprint` 330,171,208 B |
| `large_shapes`, 2^26 dense pairs (base 512 MiB, outputs 2 × 512 MiB) | two-round sum 29.2 ms (including the readback of the partials), two-round fix 32.8 ms; peak allocator GPU-resident 1,913,200,640 B (1.78 GiB), device allocated 1,914,044,416 B, `phys_footprint` 4,678,160,272 B (includes the host model's vectors) |
| Stage at the fixture scale (2^27 + 2^21 dense elements, 128 columns, lsh 21) | `jagged_sumcheck` wall 77.4 ms (all rounds, host round trips included); `sp1-gpu-cudart` live-byte peak over the stage **2,342 MiB** (780 MiB live after it: the trace, metadata and eq tables, so the stage's own peak is about 1.56 GiB above its inputs); `phys_footprint` 2,855,553,544 B before, 4,769,073,696 B after |
| CUDA reference (PLAN) | "jagged ~9 GiB" per shard; that figure covers the whole jagged PCS phase (sumcheck, jagged eval, stacked evals) at the CUDA tiers, not measured here; the sumcheck alone at 2^27 measured above |

## Verified vs assumed

- **Verified (M5 Max only)**: bit-exactness of all 11 kernels against CPU models, including their per-block partials, on the shapes above; the jagged sumcheck and the playground hadamard sumcheck give the CPU sumcheck's exact transcript, evaluations, `stacked_evals` and final challenger state on 18 + 14 cases, with both hadamard tails; the 2^27 stage verifies; determinism over 40 process runs and 20 in-process repeats; shader and API validation, pointer and residency debug checks; residency heap and set modes; G-IR on this TU at all six settings and on the shipped library.
- **Assumed**: M1–M4 and macOS 26 (P1-M14 still pending, E-W1b-13); that SIMD-groups are filled in thread order so that the pair lane `lane & ~1` holds index `i - 1` (F3 tested `rank % 32 == lane` on M5); that a full `metal_gates.sh` run passes on the merged tree (its other TUs are unchanged from the W1b pass); performance (not measured as a benchmark; W6).

## Findings and hand-offs

- **W2 gate / I6**: the whole-shard T2′ comparison of the PCS stage (the jagged sumcheck is its first part) needs I1–I3 merged; run `T2P_DET=1 t2p.sh metal fib` (then `zkop`) then.
- **I4b, I3a/b (and any kernel taking a by-value struct with scalars after pointers)**: use `bytes:<size>:<align>:ptrs<k>` (first k words pointers). A plain `:ptrs` struct with a scalar word fails `SP1_METAL_DEBUG` launches.
- **F3 / a later item**: the SIMD xor-butterfly sum and the block tree are now copied in `reduce.metal` (K1) and `jagged_sumcheck.metal` (I4a); other W2 items will copy them again. A shared header (internal linkage, extension and base) would remove the copies; it touches `metal/include/` (F3).
- **CUDA**: `jaggedTwoRoundSumAsPoly` calls `partialBlockReduce` 8 times with no `block.sync()` between, which `reduce.cuh`'s own comment says races; Metal's helper always syncs. Not a Metal issue; worth reporting upstream.
- `hadamard.cuh` declares `hadamard_sum_as_poly_base_kernel()`, which nothing defines (C or Rust); harmless.

## PARITY.md rows to add (I4a table)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Block reductions of the jagged / hadamard sumcheck kernels | `partialBlockReduce` (`cg::reduce` + shared tree), no sync between back-to-back calls in `jaggedTwoRoundSumAsPoly` | SIMD xor butterfly + the same tree, a barrier after each reduction; same field values | none |
| Struct arguments with scalars after pointers (`JaggedMle<JaggedSumcheckData>`) under `SP1_METAL_DEBUG` | n/a | `bytes:<size>:<align>:ptrs<k>` / `ArgKind::BytesPtrPrefix`: only the first k words are checked as pointers | none (closes the "finer annotation" note of the §2 row "`bytes:…:ptrs` debug check") |
| Jagged-sumcheck stage transcript check | CUDA CI checks the proof verifies | stage-level CPU-vs-Metal transcript test (`jagged_sumcheck/tests/metal_jagged_sumcheck.rs`); whole-shard T2′ once the earlier stages are ported | I6 (whole-shard T2′) |
| Remaining unported live getters | — | 117 on this branch (128 at the W1b gate, less the 11 here); other W2 items change it in parallel | K/X/I items, PAR13 |
