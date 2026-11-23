# I2b: LogUp-GKR sumcheck rounds on host rounds

Date 2026-11-23. Branch `sp1metal/I2b` (worktree `/Users/user/zkminer/deps/sp1-wt-I2b`), from `zkminer/metal` @ `d02d638a2` (W1/W1b, G0 and I2a merged). Machine M5 Max, 36 GB, macOS 27.2, Apple metal 32023.922. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs: `/Users/user/zkminer/scratch/sp1/W2/I2b/`.

## What I2b delivers

PLAN §6 W2 row I2b: "LogUp-GKR sumcheck rounds on **host rounds** (`logup_gkr_device_rounds() = 0`, the SYCL path, `round.cu:636-642`, `sumcheck.rs:1152`); readback count per round recorded via `SP1_METAL_PROFILE`. T2′: GKR transcript equal. Peak GPU-resident memory recorded (CUDA ~13 GiB)." Errata that bind it: E-W1b-4 (readback count per round), E-W1b-6 (set the stage; say which waits the counter misses), E-W1b-5 (`cuda_free_async`, same-stream reuse), E-W1b-7 (`SP1_GRID_INDEX_ARGS`, no `cg::reduce` on ext values, `SP1_METALLIB` for `prod`), E-W1b-8 (G-MEM with `phys_footprint`), E-W1b-9 (`T2P_DET=1`), E-W1b-3 (getter counts, regenerate `table.rs`).

**10 live getters ported** (all of the round kernels the Rust callers launch). The table now reads 273 declared, 177 live, **84 ported, 111 live unported** (was 74 / 121). No getter was added, so `EXPECTED` is unchanged (177).

| Getter (sys/src/kernels.rs) | CUDA source | Rust caller (logup_gkr/src/sumcheck.rs) |
|---|---|---|
| `logup_gkr_sum_as_poly_circuit_layer` | `lib/logup_gkr/round.cu:47-95`, `round.cuh:244-291` | `sum_as_poly_materialized_round` |
| `logup_gkr_first_sum_as_poly_circuit_layer` | `round.cu:97-172` | same, when the eq row has 2 entries |
| `logup_gkr_fix_last_variable_last_circuit_layer` | `round.cu:174-193` | `fix_last_variable_materialized_round` (see "CUDA bug" below) |
| `logup_gkr_fix_and_sum_circuit_layer` | `round.cu:373-441`, `round.cuh:130-144, 295-327`, `jagged.cuh:54-98` | `fix_and_sum_materialized_round_partials` |
| `logup_gkr_fix_and_sum_last_circuit_layer` | `round.cu:443-535` | same, last circuit layer (one row variable) |
| `logup_gkr_fix_and_sum_interactions_layer` | `round.cu:537-604`, `round.cuh:423-497` | same, interactions layers |
| `logup_gkr_two_round_sum_circuit_layer` / `_first_layer` | `lookahead.cu:58-128` (template) | `two_round_sum_as_poly` |
| `logup_gkr_two_round_fix_and_sum_circuit_layer` / `_first_layer` | `lookahead.cu:130-264` (template) | `two_round_fix_and_sum` |

Not ported: `logup_gkr_fix_last_variable_circuit_layer` (`round.cu:13-45`, "Currently not used", no Rust caller; stays Unported/Unreferenced). The 9 `*_koala_bear*` names in `sys/src/logup_gkr.rs` have no CUDA definition (I2a).

Files:
- `sys/metal/kernels/logup_gkr_round.metal` (new): the 10 kernels; `Params` structs prefixed `GkrRound` (unique across `sys/metal`); includes I2a's `logup_gkr/gkr.h` unchanged and adds its round helpers (the "WithValues" variants, `add_values`, `two_round_fold_quad`) in its own `gkr_round` namespace.
- `sys/tests/metal_logup_gkr_round.rs` (new): the tests below.
- `logup_gkr/src/lib.rs`: one `#[cfg(target_os = "macos")]` call naming the `SP1_METAL_PROFILE` stage `logup_gkr_sumcheck` at the start of `prove_gkr_circuit` (E-W1b-6; I2a's `metal_profile_stage`, a no-op on macOS builds of other backends, not compiled elsewhere).
- `sys/src/metal/kernels/table.rs`: regenerated (shared, generated).

### Translation decisions

- **Host rounds (the SYCL path).** `logup_gkr_device_rounds()` is already 0 on Metal (H3/H1d, `sys/src/metal/entry.rs`), so `remaining_rounds` never calls `materialized_rounds_on_device` and every round finalizes on the host (`finalize_univariate`, `process_univariate_polynomial`), as on SYCL where `gkrRoundFinalizeIfLast` is empty. The three fix-and-sum kernels still take CUDA's by-value `GkrRoundFinalize` (64 bytes, 8 pointers: `bytes:64:8:ptrs`; the debug pointer check accepts the nulls) so that the Rust argument lists pack unchanged. **A non-null `counter` raises kernel fault `0x100` (FAULT_DEVICE_ROUNDS)** instead of returning a silently unfinalized round; nothing in the Rust code can send one while device rounds are 0. The last-block finalize (`round.cu:357-359`, device-scope fences, the warp duplex challenger) is I2c's.
- **alphaDev**: honoured as on CUDA (`p.alphaDev != nullptr ? p.alphaDev[0] : p.alpha`), although host rounds always pass null.
- **Register-held values**: CUDA's fused kernels sum from the folded values in registers (`fixLastVariable*WithValues`, `sumAs*FromValues`); ported the same way. `fixAndSumLastCircuitLayer` reads its own output entries back (CUDA does too; same thread, program order).
- **Two-round sum**: CUDA's `ext_t acc[10]` with `#pragma unroll` loops is ten named accumulators and ten written-out block reductions (no private array; R17 shape avoided). Launch bounds 256 as CUDA (`__launch_bounds__(256)`; `SP1_RDNA_WAVES_PER_EU` is RDNA-only). The table's `max_tg` for the two `two_round_sum` getters is 256; the caller launches 256-thread blocks.
- **`__trap()`** in the two-round fix-and-sum (an odd column pair height, which would mix columns) is `SP1_TRAP` (fault word bit 1) plus skipping the quad; the request then fails at the next sync with the kernel's name.
- **Block reductions**: I2a's `gkr::block_reduce_add` / `store_block_sums` (xor butterfly with constant masks, CUDA's fixed tree with its tail fold); `cg::reduce` is not used on extension values (E-W1b-7). Kernels with reductions are `simd32`; `fixLastVariableLastCircuitLayer` uses `SP1_GRID_INDEX_ARGS`.
- **Threadgroup memory**: no static memory; one extension element per SIMD-group dynamic (128 B at 256 threads). Nothing to re-tile.
- **Indices** are 64-bit (`ulong`), elements read with `p[i]` (I2a's convention).
- **Struct annotations without `:ptrs`** for JaggedMle / JaggedGkrLayer (they hold a height word), as I2a: the `SP1_METAL_DEBUG` pointer check does not cover the pointers inside them (I2a's H1c/H2 hand-off, a pointer-word mask, still applies).

### CUDA bug noticed (not changed; all backends)

`fix_last_variable_materialized_round` (`sumcheck.rs`, the `CircuitLayer` arm with `num_row_variables == 1`) launches `fix_last_row_last_circuit_layer_kernel` with **2 arguments** (`dense_data.as_ptr(), output.as_mut_ptr()`) for a kernel of 4 (`layer, alpha, output, height`): the launch reads two pointers past the `args!` array, on CUDA as on Metal. The arm is reached only when a layer's sumcheck ends on a circuit layer, i.e. a circuit with **one interaction in total** (no interaction variables); every real shard has many, and the driver below never reaches it. Hand-off to the owner of `sumcheck.rs` (upstream fix: pass `alpha_value` and `height`). The Metal kernel itself takes CUDA's 4 parameters and is tested through the `logup_gkr_fix_and_sum_last_circuit_layer` path's twin.

## Tests (`sys/tests/metal_logup_gkr_round.rs`, 9 tests plus 2 child processes)

The oracle does not depend on the CUDA index model. **`HostRounds`** drives the kernels as `sumcheck.rs` does on host rounds, through the C ABI on a stream of its own: the same kernels, grids (`fill_grid`; Metal's `fill_grid_one_wave` has no cap, H3), argument structs, eq folds (`mle_fix_last_variable_koala_bear_ext_ext_constant_padding`), partial-sum reduction (`reduce_partials_to_host`: one `koala_bear_extension_sum_block_reduce_kernel` launch when the grid has more than one block, then one readback into pageable memory), padding/eq adjustments, `finalize_univariate` and `two_round_univariates` (re-implemented in the test with Plonky3 KoalaBear/ext4; `sys` cannot depend on the logup-gkr crate), `cuda_malloc_async`/`cuda_free_async` on the same stream (E-W1b-5). Uninitialised outputs are not filled (as the prover's `assume_init`), so the counters are the prover's. The jagged metadata of each fold is computed on the host and uploaded, as `fold_jagged_metadata_dev_tracked` computes the output height with the host mirror that the prover's first layer carries (`tracegen.rs:158`); the `jagged_fold_metadata_kernel` launch itself is I4b's and is not made (it reads nothing back in that mode).

**`dense_sumcheck`** runs the same sumcheck on the CPU over the padded dense polynomials (numerators padded with 0, denominators with 1, interaction bits high: `utils.rs` `get_polys_from_layer`), with the same challenges (derived from each message, a stand-in for the challenger, so a wrong message changes every later round). `check_sumcheck` requires **every round message (all four coefficients), every challenge and the four component evaluations to be equal**, each message to sum to its claim, and the last claim to equal eq(point, r)·(λ(n0·d1 + n1·d0) + d0·d1) at the final point (the checks of `partially_verify_sumcheck_proof` and `bench_materialized_sumcheck`).

| Test | What |
|---|---|
| `circuit_layer_sumcheck_matches_the_dense_oracle` | 7 shapes (column pair heights `[2,2]`, `[4,2]`, `[4,6,2]`, `[2;5]` rv 4, the crate's `[92,100,278,220,82,82]` and `[258,1026,256,64,1024,256,66]`, `[6,1024,2,38]` rv 12) × grids production / 1 / 3: lookahead (rv > 2) and plain first rounds, circuit, last-circuit and interactions-layer rounds, odd interactions-layer heights |
| `first_layer_sumcheck_matches_the_dense_oracle` | the same shapes as first (base-field numerator) layers: two-round first-layer kernels and I2a's first-layer kernels |
| `one_row_variable_circuit_layer_matches_the_dense_oracle` | 2, 3, 4, 5, 8, 33 columns of one row variable (second pair padding): `first_sum_as_poly_circuit_layer`, then `fix_and_sum_last_circuit_layer` |
| `large_layer_sumcheck_matches_the_dense_oracle` | heights `[65538, 3000, 30002, 2, 40000]` (138,542 pairs, 18 row variables), circuit and first layer: many blocks, the 512 cap, the two-step reduction |
| `two_round_fold_equals_two_single_folds` | the two-round fold's next layer and colIndex equal two `fix_and_sum_circuit_layer` folds element by element (sentinel-filled; CUDA's equivalence claim), all 7 shapes |
| `sumcheck_is_identical_across_runs` | 21 whole sumchecks in one process, identical |
| `readbacks_per_round` (child process) | the counters per round (below); asserts exactly one readback per round and per message except the shared lookahead pair, at most one host wait per round (debug waits excepted) |
| `device_round_requests_fail_loudly` (child process) | `logup_gkr_device_rounds() == 0`; a non-null finalize counter fails the request naming `logup_gkr_fix_and_sum_interactions_layer` and fault `0x100` |
| `zz_memory_report` | G-MEM |

**Mutations** (positive controls; `scratch/sp1/W2/I2b/mut/run.sh` applies one to `logup_gkr_round.metal`, rebuilds, runs the suite, restores the source and checks it with `cmp`): **8/8 killed** (`mut/M*.log`).

| Mutation | Killed by |
|---|---|
| M1 two-round sum: slot h(½,½) dropped | 5 tests (all sumcheck tests with lookahead) |
| M2 two-padding fold: second pad dropped | 6 tests incl. `two_round_fold_equals_two_single_folds` |
| M3 last circuit layer: second pair stored at 2i | 6 tests incl. `one_row_variable_…` |
| M4 interactions layer: missing second pair = first instead of padding | 5 tests |
| M5 two-round fold: tail starts one late | 6 tests incl. the fold equivalence |
| M6 first_sum_as_poly: eq row at 1 reads row 0 | `one_row_variable_…` |
| M7 device-round fault not raised | `device_round_requests_fail_loudly` |
| M8 two-round fold: odd-quad threads not skipped | 5 tests |

## Readbacks per round (E-W1b-4) — measured

`SP1_METAL_PROFILE=1 … --exact readbacks_per_round --nocapture` (`readbacks.log`), release, `gpu-run --light`, counters diffed per round (`profile::snapshot`). Every host-round round reads its sums back **once** (a copy into pageable memory: `copy_waits` 1, `stream_sync` 0, `alloc` 0), the two lookahead rounds share one, and the openings are one more:

| Layer (row + interaction variables) | Rounds | Readbacks | Host waits | Launches/round |
|---|---|---|---|---|
| circuit, lookahead (10 + 3) | 13 | 13 | 13 | 2 (4 in round 3) |
| first, lookahead (10 + 3) | 13 | 13 | 13 | 2 (4 in round 3) |
| circuit, no lookahead (2 + 1) | 3 | 4 | 4 | 1-2 |
| first, no lookahead (2 + 1) | 3 | 4 | 4 | 1-2 |
| large circuit (18 + 3) | 21 | 21 | 21 | 2-3 (3 while the grid has > 1 block: the `blockSum`) |

So a GKR layer with n variables costs **n readbacks with the lookahead (n + 1 without)**, each one host wait. Steady-state counted wait per round 226-306 µs (the wait covers the round's GPU work plus the round trip), round wall time 245-340 µs; the first round of each case is 3-4.7 ms (cold pipelines: PSO creation on first use). Stage total over the 5 cases: `logup_gkr_sumcheck: host_waits=55 (33.0 ms) readbacks=55 (55 small, 3056 B) launches=116`. These are kernel-test layers, not a shard: the shard-level count is the sum over the circuit's layers of their variable counts (+1 per non-lookahead layer); with ~145 µs per readback (E-W1b-4) a few hundred rounds cost tens of ms, which I2c/O2 reduce.

### Waits the counter misses (E-W1b-6)

Read in `sys/src/metal/{stream,copy,event}.rs`. `SP1_METAL_PROFILE` counts a host wait only inside a `HostWait` scope whose thread called `mark_waited()`. Not counted:

1. **`cuda_stream_destroy`** (`Stream::destroy`, `stream.rs:1126-1137`): `wait_value` marks, but no `HostWait` is open. Once per stream (task end), not per round.
2. **The 48-command-buffer back-pressure wait** (`Stream::lock_open`, `stream.rs:596-614`, `wait_without_lock`): no `HostWait`. Only when 48 command buffers of one stream are in flight; on host rounds every round's readback waits for the stream, so at most 1-2 are in flight and it cannot occur in the round loop.
3. **Settle waits** (`Stream::settle`, `cb.wait_until_completed()` on command buffers already signaled, `stream.rs:855-866`, reached from `quiesce` when the stream is idle, from `query` and `poll_dependencies`): inside the copy's `HostWait`, but they do not mark, so a readback that finds its stream idle counts no wait (the status lag is short).
4. **`cuda_event_elapsed_time`** (`event.rs:136-137`, `wait_until_completed` on the timing command buffers): timing events only (profiling).
5. The orphan wait in `wait_for_orphans` marks, but is counted only inside the allocator's `HostWait` (it is).

Measured bound for the round loop: per round, wall time minus counted wait is 8-40 µs (median about 20 µs; `readbacks.log`), which covers the host work (finalize, interpolation, launches, allocation) and any uncounted wait. **I2b uses the counter as the readback/host-wait metric as is; items 1 and 4 do not occur per round, 2 cannot occur on host rounds, 3 can only under-count a wait whose GPU work had already finished.** Fixing them (open a `HostWait` in `destroy` and `lock_open`) is H1c's/H1b's (shared runtime files; not changed here).

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| G-BX | `gpu-run --light <metal_logup_gkr_round> --test-threads=1` (`test2.log`) and with the default parallel threads (`test-parallel.log`) | 9/9, 2 ignored (child processes) |
| G-DET | the release binary 20× in a row, then `SP1_METAL_RESIDENCY=heap` and `=set` (`det.sh`, `det.log`); each run compares every message exactly with the CPU oracle and includes 21 in-process repeats | 22/22 runs, 9/9 each |
| G-DET stress (`run_stress.sh`) | not run: no I2b kernel has an R17 shape (no private array: the ten accumulators are named locals; no lambda; no interpreter; no noinline); `ir_scan` A=S=P=I=0 at every setting | n/a |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, release, `--test-threads=1` (`gval.log`) | 9/9; "Metal API/GPU Validation Enabled"; no validation message, no unexpected fault (only the child's deliberate `0x100`), no pointer report |
| G-IR | (1) `metal_gates.sh` with `GATES_SETTINGS=O2` and `SP1_METALLIB=<cargo-built sp1_gpu.metallib>` (`gates.log`, `gates/`): selftest, table-check, table-selftest, ir-O2, audit-O2, lib-O2, loops, **prod** PASS. (2) For I2b's TU, `gates_tu.sh <S>` at O2, O0, Oz, auto-O2, auto-O0, auto-Oz (`gates-tu/`): emit_ir, `ir_scan --fail-tiers ASPI`, `metal_audit`, `--scan-loops` | all PASS. `ir_scan` A=S=P=I=0 at every setting (auto-O0 C=384, informational as K1/I2a). `metal_audit` 10 kernels, max tg 0, 0 tg/lane/simd32/i128 findings. Loops: 29 sites in the TU, 20 marked `@sp1-loop`, 9 in the registry, 0 unreviewed. Prod: 99 kernels, 0 findings, **byte-identical** to the O2 kernels library. The stale-registry notes (compat.h, f1 conformance) are pre-existing (E-W1b-7); I2b does not touch `loops_reviewed.txt`. |
| All sys tests (G-REG, Metal) | `gpu-run --light cargo test --release -p sp1-gpu-sys --tests --no-fail-fast` (`sys-tests.log`) | 24 binaries pass; `free_live_blocks` (needs plain `gpu-run`, 2 GiB) and `metal_residency_heap::the_device_budget_evicts_whole_heaps_only` (known parallel flake, E-W1b-8) fail as at the base; `metal_logup_gkr_round::readbacks_per_round` failed there under parallel threads (process-wide counters) and was then moved to a child process; `metal_kernel_table` (table/PSO consistency) passes |
| Clippy | `cargo clippy --release --no-deps -- -D warnings -A incomplete-features`: sp1-gpu-sys `--tests --all-features` (Metal); sp1-gpu-logup-gkr lib and `--tests` (Metal, `SP1_SKIP_PROGRAM_BUILD=true` + `t3/prepare_elfs.sh`); both `--tests` with `SP1_GPU_BACKEND=none` (`clippy-*.log`) | all pass; no allow attributes. `--no-deps` because the workspace's slop crates fail today's stable clippy (`slop-whir` needless_range_loop) and 1.97.1's (`slop-basefold` unknown lint) — pre-existing, not touched |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -p sp1-gpu-logup-gkr -- --check` | clean |
| G-REG Linux | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu` (`greg-linux.log`) | pass. logup-gkr cannot be cross-checked here (`ring` needs a Linux C cross compiler, as I2a); its change is one `#[cfg(target_os = "macos")]` line |
| C1 (Docker Linux/Windows) | not run (owner-blocked, E-W1b-1) | open |
| **T2′ (GKR transcript, `T2P_DET=1 t2p.sh metal fib/zkop`)** | **not runnable yet**: a Metal transcript needs a whole Metal shard proof, and the Metal prover stops before the GKR stage: setup at `generate_col_index` (I1, not merged), every GKR layer fold at `jagged_fold_metadata_kernel` (I4b, not started), then zerocheck (I3b) and PCS (I5). The stage-level substitute here is the dense-oracle transcript equality above (every GKR sumcheck message, challenge and opening equal to the CPU's, for circuit and first layers, all round kinds). | open: **I6 (or the first item after I1 + I4b) runs `T2P_DET=1 t2p.sh metal fib` then `zkop` and checks stage `logup_gkr`** |
| G-PERF | not required for a kernel item; the per-round times above are recorded with the profile on (E-W1b-6: profile timings are not comparable with profile-off timings) | — |

### G-MEM (release; `gmem-suite.log`, `gmem-large.log`)

| Run | Peak allocator GPU-resident | Peak device allocated | phys_footprint at the end (lifetime max) |
|---|---|---|---|
| suite (9 tests, `--test-threads=1`) | 31,453,184 B (30.0 MiB) | 33,472,512 B | 511,181,808 B (536,167,408 B) |
| `large_layer…` alone (138,542-pair layer, 18 + 3 variables) | 31,055,872 B (29.6 MiB) | 32,079,872 B | 536,216,536 B (536,282,072 B) |

`phys_footprint` is `proc_pid_rusage(RUSAGE_INFO_V4)` (no new crate) and includes the CPU oracle's dense tables. **The shard-level GKR peak (CUDA ~13 GiB) is not measured**: it needs the Metal GKR stage on a real shard, blocked as T2′ is. Hand-off to I6 (per-phase GPU-resident peak). What the rounds add on top of the circuit is bounded by the code: each round allocates the next layer (a quarter of the input with the lookahead, half without) plus `[3, grid ≤ 512]` partials and the folded eq, and frees the input in stream order, so the sumcheck's own peak is about 1.25-1.5× the layer it starts from.

## Verified vs assumed

- **Verified (M5 Max only)**: the 10 kernels, driven in the prover's order with the prover's launch shapes, give the CPU dense sumcheck's messages, challenges and openings exactly, for circuit and first layers, with and without the lookahead, through last-circuit and interactions layers (odd heights), at production grids and grids 1 and 3, up to 138,542 pairs; the two-round fold equals two single folds element by element; identical over 22 process runs (default, heap and set residency) and 21 in-process repeats; shader validation clean; the device-round request faults; 8/8 mutations killed; readbacks per round as tabled.
- **Assumed**:
  - That the test's re-implementation of the host round logic (`finalize_univariate`, `two_round_univariates`, the adjustments) equals `sumcheck.rs` (read line by line; the crate's own tests that would run the real code on Metal stop at `jagged_fold_metadata_kernel`, I4b, and `generate_col_index`, I1). Any difference would show as a message mismatch against the oracle, which the real code must also match, but the real code itself is not yet run on Metal.
  - That the per-round readback count of the prover equals the driver's: the driver issues the same D2H calls (`reduce_partials_to_host`, `get_component_poly_evals`); the prover's fold metadata reads nothing back with the host mirror (`SP1_GPU_FOLD_HOST` unset). With `SP1_GPU_FOLD_HOST=0` every fold adds one readback of the start indices (not measured).
  - M1-M4 and macOS 26 (P1-M14 still pending).

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Why |
|---|---|---|
| `sys/src/metal/kernels/table.rs` (H2, generated) | regenerated: 10 entries Ported | **On a conflict, regenerate (`python3 sp1-gpu/tools/metal/gen_kernel_table.py`); never merge by hand.** |
| `logup_gkr/src/lib.rs` | one `#[cfg(target_os = "macos")]` `metal_profile_stage("logup_gkr_sumcheck")` | E-W1b-6 |

No change to `build.rs` (new `.metal` files are discovered), `sys/src/metal/mod.rs`, `gkr.h`, any `Cargo.toml`, `PARITY.md`, `loops_reviewed.txt` or `EXPECTED`. No new crate. The tests are `#![cfg(all(target_os = "macos", metal_backend))]`.

## PARITY.md rows to add (I2b table)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| LogUp-GKR sumcheck round kernels (sum-as-poly, fused fix-and-sum for circuit / last circuit / interactions layers, two-round lookahead) | `logup_gkr/round.cu`, `lookahead.cu` | ported (`logup_gkr_round.metal`), sumcheck transcript equal to the CPU dense oracle | none |
| LogUp-GKR device rounds (`logup_gkr_device_rounds`, `SP1_GPU_GKR_DEVICE_ROUNDS=1`) | 1 (opt-in by env) | 0: host rounds (SYCL path); a device-round request faults (`0x100`) | I2c |
| Two-round fold, odd pair height | `__trap()` | fault word `FAULT_TRAP`, quad skipped, request fails | none |
| `logup_gkr_fix_last_variable_circuit_layer` | defined, no caller | Unported (Unreferenced) | PAR13 |
| `fix_last_variable_materialized_round` 2-argument launch of a 4-parameter kernel (one-interaction circuits only) | bug on every backend | same (not reached by any real shard) | upstream fix |
| Remaining unported live getters | — | 111 (from 121) | I-items, PAR13 |

## Hand-offs

- **I6 / the first item with a Metal shard proof**: run `T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh metal fib`, then `zkop`, and check that stage `logup_gkr` is equal; record the shard's GKR readbacks from the `logup_gkr_sumcheck` stage line of `SP1_METAL_PROFILE=1` (the stage table is process-wide: with several tasks proving at once their rounds add up) and the GKR-phase GPU-resident peak (CUDA ~13 GiB).
- **I4b**: once `jagged_fold_metadata_kernel` is ported, the crate tests `test_logup_round_sumcheck_polynomial`, `test_logup_round_polynomial_fix_last_variable` and `test_logup_gkr_round_prover` run the real `sumcheck.rs` on Metal over I2a's and I2b's kernels (T3 list).
- **I2c**: the device finalize goes into the three fix-and-sum kernels in place of `finalize_on_host` (same `GkrRoundFinalize` layout, already packed); the readback table above is the baseline it reduces (n readbacks per n-variable layer → 1).
- **H1b/H1c**: the uncounted waits listed above (`destroy`, `lock_open`) if a later item needs them counted.
- **`sumcheck.rs` owner**: the 2-argument launch above.

## Review checklist (TRANSLATION.md §8)

- [x] Ported from the portable path; CUDA line ranges cited.
- [x] One `Params` struct per kernel (template `Params<J>` for the two-round pairs), `args=` correct, generator rerun, table committed.
- [x] Threadgroup memory ≤ 32 KB; shuffles uniform with constant masks (I2a's helper); `simd32` on the 9 reduction kernels.
- [x] No grid sync, no static-index spin, no 64-bit atomic, no `__int128`, no printf.
- [x] `__trap` → `SP1_TRAP`; the device-round request → kernel fault; data-derived indices are prover metadata (not clamped, as CUDA).
- [x] Reductions fixed-order; nothing order-dependent.
- [x] R17/R18 defences hold (no private arrays, no noinline, every helper SP1_FN).
- [x] G-BX, G-DET, G-IR, G-VAL, G-MEM results above; T2′ open (blocked by I1/I4b).
