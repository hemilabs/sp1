# I2a: LogUp-GKR circuit generation (first layers, interaction evaluation)

Date 2026-11-23. Branch `sp1metal/I2a` (worktree `/Users/user/zkminer/deps/sp1-wt-I2a`), from `zkminer/metal` @ `f300eedf8` (W1/W1b fully merged: K1, X5, T2′ and the HAL are in). Machine M5 Max, 36 GB, macOS 27.2.1, Apple metal 32023.922. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs: `/Users/user/zkminer/scratch/sp1/W2/I2a/`.

## What I2a delivers

PLAN §6 W2 row I2a: "LogUp-GKR circuit generation (first layers, interaction evaluation); 32 KB re-tiling. ~9 of 18 kernels." The 18 are the `__global__` kernels of `sys/lib/logup_gkr/` (P0 kernel table rows 227-244). I2a takes the 9 that build and evaluate the circuit's first layers and the interactions layer; I2b keeps the 9 sumcheck-round kernels of `round.cu` (circuit layers, with the device-round finalize) and `lookahead.cu` (the 4 two-round getters). This split is my reading of the row ("~9 of 18"); it puts every kernel of `execution.cu`, `first_layer.cu` and `tracegen.cu` here, plus the two interactions-layer kernels of `round.cu` that have no device-round path.

**9 getters ported** (7 live, 2 unreferenced by production code and now test-only). The table reads 273 declared, 177 live, 74 ported, 121 live unported (was 65 / 128). No getter was added, so `EXPECTED` is unchanged.

| Getter (sys/src/kernels.rs) | Usage | CUDA source | Rust caller |
|---|---|---|---|
| `logup_gkr_populate_last_circuit_layer` | Live | `lib/logup_gkr/tracegen.cu:1-226` (populateLastCircuitLayer, interactionValue, PopStaged), `include/logup_gkr/tracegen.cuh` | `logup_gkr/src/tracegen.rs` generate_first_layer |
| `logup_gkr_first_layer_transition` | Live | `first_layer.cu:157-168`, `include/logup_gkr/execution.cuh:11-44`, `first_layer.cuh:139-175` | `execution.rs` first_layer_transition |
| `logup_gkr_circuit_transition` | Live | `execution.cu:10-20`, `round.cuh:152-168` | `execution.rs` layer_transition |
| `logup_gkr_extract_output` | Live | `execution.cu:22-67` | `execution.rs` extract_outputs |
| `logup_gkr_sum_as_poly_first_layer` | Live | `first_layer.cu:85-155` | `sumcheck.rs` sum_as_poly_first_layer |
| `logup_gkr_fix_and_sum_first_layer` | Live | `first_layer.cu:21-83`, `jagged.cuh:37-130`, `round.cuh:246-291` | `sumcheck.rs` fix_and_sum_first_layer |
| `logup_gkr_fix_last_variable_interactions_layer` | Live | `round.cu:232-245` (fixLastVariableInteractionsLayer), `round.cuh:330-369` | `sumcheck.rs` fix_last_variable_materialized_round |
| `logup_gkr_fix_last_variable_first_layer` | TestOnly | `first_layer.cu:9-19` | none (unreferenced in CUDA's Rust too) |
| `logup_gkr_sum_as_poly_interactions_layer` | TestOnly | `round.cu:195-230`, `round.cuh:372-421` | none |

The 9 `*_koala_bear*` getters of `sys/src/logup_gkr.rs` are unreferenced old names with no CUDA definition and stay `Unported`.

Files:
- `sys/metal/kernels/logup_gkr.metal` (new): the 9 kernels, one `Params` struct per kernel in CUDA's argument order.
- `sys/metal/include/logup_gkr/gkr.h` (new): the layer structs (`GkrLayer`, `GkrFirstLayer`, `GkrJaggedLayer`, `GkrJaggedFirstLayer` = the Rust `JaggedGkrLayerRaw` / `JaggedFirstGkrLayerRaw` / `JaggedMleRaw`), `CircuitValues` / `FirstLayerCircuitValues` and their load/store/padding/fix/sum-as-poly, the jagged two-padding steps, the interactions-layer inner steps, and the block reduction. I2b's round kernels are meant to include it.
- `sys/tests/metal_logup_gkr.rs` (new): the tests below.

There is one portable path: HIP compiles the same `.cu`; SYCL compiles it with `gpu_backend.cuh`. The only `SP1_PORTABLE` differences on this path (`cg::reduce`, `interpolateLinear`) are replaced as below.

### Translation decisions

- **Parameters.** By-value structs are `bytes:<size>:8` fields of the kernel's `Params` struct: JaggedMle of a GKR layer 32 B, of a first layer 40 B, `InteractionsRaw` 80 B (static_asserts in the MSL, `layouts_match_the_kernels` on the Rust side). `size_t` is `ulong`, and every element index is 64-bit. Elements are read with `p[i]` on a `ulong` index: the field headers' `load(p, uint i)` would truncate, as CUDA's `int` does, but the result is the same below 2^31. Grid strides are computed in 64 bits.
- **Debug pointer check: not `:ptrs`.** `ArgKind::Bytes { ptrs: true }` checks every 8-byte word of the struct as a device pointer (`launch.rs:433-440`). JaggedMle has a `height` word and Interactions a `num_interactions` word, which would fail `SP1_METAL_DEBUG=1` as unresolved pointers. So these structs are annotated without `:ptrs`, and **the debug check does not cover the pointers inside them** (G-VAL still passes; every buffer is allocator memory and resident). Hand-off below: a per-word pointer mask on `Bytes` would fix it for every jagged kernel (I1, I3a, I4a will meet the same structs).
- **`PairColDevice`.** `{ size_t column_idx; bool is_preprocessed; F weight; }` is 16 bytes with the bool at byte 8 and 3 uninitialised padding bytes. The kernel reads only the byte (`uchar`). The test fills the padding bytes with 0xab to check this.
- **populateLastCircuitLayer staged path.** The metadata of one interaction (at most 16 values and 48 weights) is staged in 1,008 B of static threadgroup memory, as on CUDA (`tg=1008`, checked against the PSO by `metal_kernel_table`). CUDA reads the two rows of a pair with one `uint2` load. Metal does two 32-bit loads: the same words, without CUDA's 8-byte alignment requirement on the trace column. Larger interactions, and odd trace heights, take the global-memory path (`interactionValue`), as on CUDA.
- **Block reductions** (`partialBlockReduce`, three per sum-as-poly kernel): the SIMD-group step is the 5-shuffle xor butterfly written out with constant masks (K1's form). compat.h's `cg::reduce` is not used on extension values (E-W1b-7). Then CUDA's fixed tree with its non-power-of-two tail fold. The kernels are `simd32`. One deviation: `block_reduce_add` ends with an extra threadgroup barrier, so back-to-back calls on the same `shared` are ordered for every thread. CUDA's callers rely on rank 0 alone, and the result is unchanged. Field addition is exact, so the block sums do not depend on the tree shape at all.
- **fixAndSumFirstCircuitLayer** reads back the output pair it just wrote (device memory, same thread, so program order covers it). That pair belongs to the same thread only if every input column has an even number of entries. Every first layer the prover builds has this, and CUDA has the same requirement; the test uses such layers. It is assumed, not checked in the kernel (as CUDA).
- **"32 KB re-tiling"**: nothing to re-tile. The largest threadgroup use is 1,008 B static (populate) or 16 B per SIMD-group dynamic (128 B at the callers' 256-thread blocks). The launch check enforces 32 KB on every launch anyway.
- **No fault word, no clamping.** The kernels have no assert/trap. The indices that come from data (colIndex, startIndices) are prover-built metadata, not untrusted input, and CUDA does not check them either.
- **`SP1_METAL_PROFILE` stage** (E-W1b-6): `generate_gkr_circuit` now names the stage `logup_gkr_circuit`, through a new backend-neutral `sp1_gpu_sys::metal_profile_stage` (a no-op on macOS builds of the other backends; not compiled elsewhere). The call is `#[cfg(target_os = "macos")]`. I2b names the sumcheck stage after it.

## Tests (`sys/tests/metal_logup_gkr.rs`, 14 tests plus 1 ignored)

Every kernel runs through the production path: getter, `cuda_launch_kernel`, table, PSO, packer, `cuda_malloc` memory. The references are CPU models of each CUDA kernel, element by element, in Plonky3 KoalaBear / ext4. Every output buffer is compared whole, and the first difference is reported. Outputs are pre-filled with a sentinel on both sides, so a missing or stray write shows. Inputs are deterministic SplitMix64 values plus the edge values (0, 1, 2, P-1, P-2, (P∓1)/2) in every coefficient position.

- Column-height sets (even, as the prover's layers are): `[2]`, `[4]`, `[6,2]`, the crate test's `[1056, 1022, 64, 256, 1026]`, 33 columns of 2, 40 short columns, `[99064, 4, 25112, 56360, 2, 188896]` (from `test_logup_gkr_round_prover`).
- Launch shapes: the callers' grid (`div_ceil(256*32)`, fill_grid off), grids 1 and 3, one thread per element. Blocks: 256 everywhere; also 64 and 1000 for the transitions, and 32/96/288/1024 for the reductions (non-power-of-two SIMD-group counts).
- `extract_outputs`: 1-4097 columns. Interactions layer: heights 1, 2, 3, 7, 31-33, 63-65, 255-257, 1023-1025, 4097, 2^16, 2^16+1, with the device alpha null and non-null (with a decoy host alpha).
- `populate_first_layer`: 11 chips, including padding chips (height 0), heights 2/6/33 (short and odd), and interactions on both sides of the staging bounds (the test asserts both paths occur). Grid y is capped at 65535 (the caller), 1 and 3.
- **`circuit_preserves_the_fraction_sum`** does not depend on the index model. It builds a circuit as `generate_gkr_circuit` does (populate per chip, first-layer transition, transitions, extract). After every layer it checks that Σ n/d over the layer equals the LogUp sum Σ ±mult/(α + β·values) computed straight from the traces (the test requires at least 4 transitions). It also compares each layer with the model.
- `outputs_are_identical_across_runs`: 50 in-process runs of fix-and-sum (160 blocks) are byte-identical.
- `profile_stage_hook`: with `SP1_METAL_PROFILE=1` the stage named through `metal_profile_stage` records the launch (`profile-hook.log`).
- `large_layers` (ignored): 4.2 M entries through the first-layer transition and one circuit transition.

**Mutations** (positive controls; `scratch/sp1/W2/I2a/mut/run.sh` applies one, rebuilds, runs the suite, and restores the source, checked with `cmp`): every one is killed.

| Mutation | Killed by |
|---|---|
| M1 two-padding pads dropped | `fix_and_sum_first_layer`, `fix_last_variable_first_layer` |
| M2 no non-power-of-two tail fold | `sum_as_poly_first_layer`, `fix_and_sum_first_layer`, `sum_as_poly_interactions_layer` |
| M3 staged path: receive sign lost | `populate_first_layer`, `circuit_preserves_the_fraction_sum` |
| M4 interactions-layer padding ignored | `sum_as_poly_interactions_layer` |
| M5 device alpha ignored | `fix_last_variable_interactions_layer` |
| M6 staged path: odd row reads the even row | `populate_first_layer`, `circuit_preserves_the_fraction_sum` |
| M7 extract bound `i < height` | `extract_outputs`, `circuit_preserves_the_fraction_sum` |

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| G-BX | `gpu-run --light cargo test -p sp1-gpu-sys --test metal_logup_gkr -- --test-threads=1` (debug `test1.log`/`test2.log`, release in the runs below) | 14/14, 1 ignored by design |
| G-BX large | `large_layers --ignored`, release, `--light` (`large.log`) | pass |
| G-DET | release binary 20× in a row, then `SP1_METAL_RESIDENCY=heap` and `=set` (`det.log`); each run compares exactly with the CPU models and includes the 50-repeat test | 22/22 runs, 14/14 each |
| G-DET stress (`run_stress.sh`) | not run: no I2a kernel has an R17 shape (no lambda, no private array, no interpreter); `ir_scan` A/B/S/P/I = 0 at every setting | n/a |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, release, `--test-threads=1` (`gval.log`) | 14/14; "Metal API/GPU Validation Enabled"; no validation message, no fault, no pointer report (the struct-embedded pointers are not checked; see above) |
| G-IR | `make metal-gates` itself does not fit the 10-minute command limit on a loaded machine (O0 `ir_scan` over every TU alone took more than 9:50 and was stopped). So the gate was split. (1) `metal_gates.sh` with `GATES_SETTINGS=O2`: selftest, table-check, table-selftest, ir-O2, audit-O2, lib-O2 PASS (`gates/`). (2) For I2a's translation unit (the only one that includes `gkr.h`; every other TU is unchanged since the W1b gate), `gates_tu.sh <S>` at O2, O0, Oz, auto-O2, auto-O0 and auto-Oz: emit_ir, `ir_scan --fail-tiers ASPI`, `metal_audit`, `--scan-loops` (`gates-tu/`). (3) `prod`: `--scan-metallib` of the cargo-built `sp1_gpu.metallib` against the full O2 kernels IR, `metal_audit`, byte comparison (`gates-tu/prod.log`) | all PASS. `ir_scan` A=S=P=I=0 at every setting (auto-O0 C=237, auto-Oz C=3: informational, as K1). `metal_audit` 9 kernels, max tg 1,008, 0 tg/lane/simd32/i128 findings. Loops: 38 sites, 29 marked `@sp1-loop`, 9 in the registry, 0 unreviewed. Prod: scan rc 0, audit 89 kernels 0 findings, **byte-identical** to the O2 kernels library. The full 6-setting `make metal-gates` over every TU is for the W2 gate. |
| All sys tests | `gpu-run --light cargo test --release -p sp1-gpu-sys --tests --no-fail-fast` (`sys-tests.log`) | All 26 binaries pass except three. (1) `free_live_blocks` fails under `--light` (it allocates 2 GiB) and passes 1/1 under plain `gpu-run`. (2) `metal_residency_heap::the_device_budget_evicts_whole_heaps_only` is the known parallel flake (E-W1b-8) and passes 8/8 with `--test-threads=1` (`sys-tests-rerun.log`). (3) `metal_logup_gkr::zz_memory_report` asserted that lifetime-max ≥ current footprint. The kernel updates the lifetime maximum lazily, so the assertion was wrong and was removed; the suite then passed 14/14. `metal_kernel_table` 11/11 (table/PSO consistency incl. `tg=1008`), `metal_audit` 2/2, `metal_stress` 2/2, `metal_k1` 21/21. |
| Clippy | `-D warnings -A incomplete-features`: sp1-gpu-sys `--tests --all-features` on Metal; sp1-gpu-logup-gkr lib and `--tests` on Metal (`SP1_SKIP_PROGRAM_BUILD=true` + `t3/prepare_elfs.sh`); both crates `--tests` with `SP1_GPU_BACKEND=none` | all pass; no allow attributes |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -p sp1-gpu-logup-gkr -- --check` | clean |
| G-REG Linux | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu` (`greg-linux.log`) | pass. sp1-gpu-logup-gkr cannot be cross-checked here: `ring`'s C build needs a Linux C cross compiler. Its only change is `#[cfg(target_os = "macos")]`. |
| C1 (Docker Linux/Windows) | not run (owner-blocked, E-W1b-1) | open |
| T2′ | not applicable to I2a. The row does not ask for it. A Metal transcript needs a whole Metal shard proof, which needs I1's stacking kernels (setup stops at `generate_col_index`), I4b's `jagged_fold_metadata_kernel` (called by every GKR layer transition through `next_metadata_tracked`), I2b's round kernels and the zerocheck/PCS items. The GKR-stage comparison in deterministic-grind mode is I2b's gate. `circuit_preserves_the_fraction_sum` is I2a's stage-level oracle meanwhile. | — |
| G-PERF | not required for a kernel item; no timings were taken | — |

### G-MEM (release, `gmem-suite.log`, `large.log`)

| Run | Peak allocator GPU-resident | Peak device allocated | phys_footprint at the end (lifetime max as read) |
|---|---|---|---|
| suite (14 tests, `--test-threads=1`) | 96,841,728 B (92.4 MiB) | 97,828,864 B | 439,157,720 B (439,174,104 B) |
| `large_layers` (4.2 M first-layer entries) | 793,522,176 B (757 MiB) | 794,361,856 B | 2,573,224,384 B (2.40 GiB; includes the host models and copies) |

`phys_footprint` is `proc_pid_rusage(RUSAGE_INFO_V4)` `ri_phys_footprint` / `ri_lifetime_max_phys_footprint`, read in the test (no new crate). These are per-kernel test numbers. The shard-level GKR peak (CUDA about 13 GiB) is I2b's measurement.

## Verified vs assumed

- **Verified (M5 Max only)**: the 9 kernels against the CPU models on the shapes above, including both populate paths, padding chips, odd interactions-layer heights and the device alpha. The LogUp sum is preserved through a whole circuit built the prover's way. Outputs are identical over 22 process runs (default, heap and set residency) and 50 in-process repeats. Shader validation is clean. The PSO's static threadgroup size equals `tg=1008`. All 7 mutations are killed.
- **Assumed**:
  - M1-M4 and macOS 26 (P1-M14 still pending).
  - `fix_and_sum_first_layer`'s even-entries-per-column input (above), which holds for the prover's layers.
  - That the Rust `#[repr(C)]` layouts equal the test mirrors. The sizes are checked in the test, and the field order was read in `layer.rs`, `jagged.rs` and `interactions.rs`; the crate tests that would exercise the real structs on Metal are blocked by I4b/I1 (below).
- **Observed, unchanged from CUDA**: for chips shorter than 8 rows, `populateLastCircuitLayer` writes h/2 of the 2·ceil(max(h, 8)/4) elements of each column, and the rest of the (uninitialised) tensor is read by the next transition. This happens on CUDA too. Real chip heights are expected to be multiples of 8, but I did not check that. The test reproduces it with sentinel-filled buffers on both sides.

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Why |
|---|---|---|
| `sys/src/metal/kernels/table.rs` (H2, generated) | regenerated | 9 entries Ported; 2 unreferenced → TestOnly. **On a conflict, regenerate; never merge by hand.** |
| `sys/src/lib.rs` (sys) | new `#[cfg(target_os = "macos")] pub fn metal_profile_stage(name)` (calls `metal::launch::profile::set_stage` under `metal_backend`, else a no-op) | crates above `sys` cannot see the `metal` module's cfg, so E-W1b-6's `profile::set_stage` was unreachable from stage code. Other W2 items should call the same function (no second shim). |
| `logup_gkr/src/tracegen.rs` | one `#[cfg(target_os = "macos")]` call naming the stage `logup_gkr_circuit` | E-W1b-6 |
| `sys/metal/include/README.md` (F-items) | one owner line for `logup_gkr/gkr.h` | header ownership |

No change to `build.rs`, `sys/src/metal/mod.rs`, any `Cargo.toml`, `PARITY.md`, `loops_reviewed.txt` or the generator's `EXPECTED`. No new crate. The MSL compiles only into the Metal library. The tests are `#![cfg(all(target_os = "macos", metal_backend))]`.

## Hand-offs

- **H1c/H2 (launch packer):** `Bytes { ptrs: true }` treats every word as a pointer, so no struct that mixes pointers with sizes (JaggedMle, Interactions, `ChipLayout`, …) can use it. A pointer-word mask (`bytes:32:8:ptrs=0b0111` or similar) would bring these structs back under the `SP1_METAL_DEBUG` check. I1, I3a and I4a will pass the same JaggedMle structs.
- **I2b:** include `logup_gkr/gkr.h` (CircuitValues, `sum_as_poly_circuit_layer_inner`, `fix_last_variable_*`, `gkr::block_reduce_add` / `store_block_sums`); put the round kernels in a separate `.metal` (or append to `logup_gkr.metal`). Param struct names must be unique across `sys/metal` (the generator rejects differing duplicate definitions); I2a's start with `Gkr`. Call `sp1_gpu_sys::metal_profile_stage` for the sumcheck stage.
- **T3:** the logup-gkr crate tests still stop before I2a's kernels: `test_logup_gkr_circuit_transition` / `round_prover` at `jagged_fold_metadata_kernel` (I4b; every layer transition calls it through `next_metadata_tracked`), and `e2e` / `recomputed_first_layer_identical` at `generate_col_index` (I1). Once those merge, they exercise I2a's kernels against the crate's own checks.
- **W2 gate:** run the full `make metal-gates` (all 6 settings over every TU) once on a quiet machine. It does not fit one 10-minute command while other chains run.

## PARITY.md rows to add (I2a table)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| LogUp-GKR circuit generation (populate, first-layer and circuit transitions, extract) and first-layer / interactions-layer sumcheck kernels | `logup_gkr/{execution,first_layer,tracegen}.cu`, `round.cu` interactions kernels | ported (`logup_gkr.metal`), bit-exact vs CPU models | none |
| populate staged-path pair load | one 64-bit `uint2` load (needs an 8-byte-aligned trace column) | two 32-bit loads (same words, no alignment requirement) | none |
| `partialBlockReduce` back-to-back calls | no barrier between calls (rank 0's value only) | extra barrier at the end of each call (same result) | none |
| Debug pointer check of struct-embedded pointers (JaggedMle, Interactions) | n/a | not checked (structs annotated without `:ptrs`); needs a pointer-word mask | H1c/H2 follow-up |
| `logup_gkr_fix_last_variable_first_layer`, `logup_gkr_sum_as_poly_interactions_layer` | defined, no Rust caller | ported, test-only | none |
| Remaining unported live getters | — | 121 (from 128) | I-items, PAR13 |

## Review checklist (TRANSLATION.md §8)

- [x] Ported from the portable path; CUDA line ranges cited.
- [x] One `Params` struct per kernel, `args=` and `tg=` correct, generator rerun, table committed.
- [x] Threadgroup memory ≤ 32 KB; shuffles uniform and in range (constant xor masks); `simd32` on the 3 reduction kernels.
- [x] No grid sync, no static-index spin, no 64-bit atomic, no `__int128`, no printf.
- [x] No asserts or traps to translate; data-derived indices are prover metadata (not clamped, as CUDA).
- [x] Reductions fixed-order; nothing order-dependent.
- [x] R17/R18 defences hold (no private arrays, no noinline, every header helper SP1_FN).
- [x] G-BX, G-DET, G-IR, G-VAL, G-MEM results above.
