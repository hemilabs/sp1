# I2c: LogUp-GKR device rounds (opt-in on Metal)

Date 2026-11-23. Branch `sp1metal/I2c` (worktree `/Users/user/zkminer/deps/sp1-wt-I2c`), from `zkminer/metal` @ `96c7cf4d9` (W1/W1b, G0, I1, I2a, I2b, I3a, I4a merged). Machine M5 Max, 36 GB, macOS 27.2, Apple metal 32023.922. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs and scripts: `/Users/user/zkminer/scratch/sp1/W2/I2c/`.

## What I2c delivers

PLAN §6 W2 row I2c: "LogUp-GKR **device rounds** (parity with CUDA, and the first host-wait reduction, E11): port the `round.cu:357-359` last-block finalize with device-scope fences (no spin); flip `logup_gkr_device_rounds()` for Metal only after G-BX/G-DET pass on both fixtures and P1-M14 shows the fence pattern on M1–M4." Task constraint (E-W1b-13: P1-M14 still pending): implement and test the device rounds on this M5 behind an opt-in, **keep `logup_gkr_device_rounds() = 0` as the Metal default**, record the measured win and what is needed to flip it. E-W1b-7: instantiate and test the challenger's 4-argument `observe_exts_sample_ext(c0, c1, c2, c3)`.

- **Ported**: `GkrRoundFinalize`, `gkrRoundFinalizeWarp`, `gkrRoundFinalizeIfLast` (`sys/lib/logup_gkr/round.cu:247-364`) into the three fused fix-and-sum kernels of `sys/metal/kernels/logup_gkr_round.metal` (`logup_gkr_fix_and_sum_{circuit,last_circuit,interactions}_layer`, I2b's), replacing I2b's `finalize_on_host` (which faulted `0x100` on a non-null counter).
- **Opt-in**: `logup_gkr_device_rounds()` (`sys/src/metal/entry.rs`) returns `LOGUP_GKR_DEVICE_ROUNDS` = **0** unless `SP1_METAL_GKR_DEVICE_ROUNDS=1` (exactly `1`; read once per process), then 1. The prover (`logup_gkr/src/sumcheck.rs` `remaining_rounds`, unchanged) takes the device path only when that entry point is non-zero **and** CUDA's own opt-in `SP1_GPU_GKR_DEVICE_ROUNDS=1` is set and at least 3 rounds remain — so on Metal both variables must be set. CUDA returns 1 from the entry point and relies on `SP1_GPU_GKR_DEVICE_ROUNDS` alone.
- **E-W1b-7**: the finalize observes the 4 round coefficients and samples the challenge with **one** `WarpDuplex::observe_exts_sample_ext(c0, c1, c2, c3)` call (the 4-argument overload, `api::observe_then_sample(…, 16, 4)`), the first TU that instantiates it. It is tested on the device against Plonky3's `DuplexChallenger` (every device challenge of every device round is compared with the host challenger's, below), and mutation M2 (3-argument overload) is caught.
- No getter added (`EXPECTED` unchanged: 273 declared, 177 live; the table now reads 124 ported). `table.rs` regenerated for the `tg=224` annotations.

### Translation decisions

- **Last-threadgroup counter** (PLAN 4.9, E7 probe `k_lastblock`): every thread `__threadfence()` (compat.h: `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)`), `threadgroup_barrier(mem_device | mem_threadgroup)`, rank 0 `atomicAdd(counter, 1) == gridDim.x - 1` into a threadgroup flag, barrier, non-last threadgroups return, the last one fences again, its first SIMD-group finalizes, rank 0 resets the counter with `atomicExch(counter, 0)` (CUDA: plain store). No threadgroup waits for another (no spin), so forward progress across threadgroups is not needed.
- **Finalize** (`finalize_round_warp`): lane-strided sum of the `3 × gridDim.x` partials, `sp1chal::warp_sum_ext` (X5; no `cg::reduce` on ext values, E-W1b-7), then CUDA's arithmetic (padding/eq adjustment, transition flag `consts[2]`, correction, ×1/8 = `1864368129`, interpolation through (0, 1, ½, b) as (X − b)·q). Written as new constants and selects (`transition ? one : folded`) instead of CUDA's re-assigned locals: the re-assigned aggregate was ir_scan **tier S at auto-O0** in the first version; the select form is clean at all six settings.
- **Challenger**: `sp1chal::duplex_challenger(f.challenger)` on the device buffers, `WarpDuplex::stage` into 48 words + 2 sizes of threadgroup memory, one `observe_exts_sample_ext(c0..c3)`, `unstage`; lane 0 stores the coefficients, `alpha[1]`, and the new state (claim, padding, eq adjustment).
- **`GkrRoundFinalize`** layout: `RoundFinalize { consts, state, coefficients, sp1chal::DuplexChallengerRaw challenger, counter }` (64 B, unchanged `bytes:64:8:ptrs`). `alphaDev` in the three `Params` structs is now `device ext*` (the finalize writes `alphaDev[1]`; the kernel reads `alphaDev[0]` at entry; same layout).
- **Static threadgroup memory**: `GKR_FINALIZE_SHARED` (uint[48], ulong[2], uint[1] = 212 B) at kernel scope; the pipelines report **224 B** (metal_audit and `metal_kernel_table` caught 212), so the annotation is `tg=224`. With the 128 B dynamic reduction memory: 352 B, far under 32 KB.
- **Faults**: a device round without a device challenge (`alphaDev` null, which the prover never sends) raises `FAULT_TRAP` (0x2) and skips the finalize; a SIMD-group that is not 32 wide raises `FAULT_SIMD` via `require_simd32`. `FAULT_DEVICE_ROUNDS` (0x100) is gone.
- **Determinism**: the counter's order decides only which threadgroup finalizes; the finalize's sum is exact field addition (order-independent), so the values do not depend on scheduling.
- Host-round launches are unchanged except for the null-counter test at kernel end (uniform branch).

## Tests (`sys/tests/metal_logup_gkr_round.rs`, extended; 16 tests + 5 ignored: 4 child processes, 1 measurement)

I2b's driver (`HostRounds`) gained a `Transcript` (I2b's stand-in, or Plonky3's KoalaBear `DuplexChallenger<_, SP1Perm, 16, 8>`, the prover's, started after a prefix of `seed % 23` observations and `seed % 5` samples so the device challenger starts with pending inputs or ready outputs) and a `Rounds::{Host, Device}` mode. Device mode mirrors `materialized_rounds_on_device` (same `DeviceRoundsLayout`, round constants, device-challenge eq folds `mle_fix_last_variable_*` with `alphaDev`, fix-and-sum with the finalize, last fix at the device challenge, D2D copy of the evaluations, **one** readback, then host replay of the messages through its own challenger with the claim check and the device-challenge equality check, counter back to 0). The dense CPU oracle uses the same transcript. `slop-challenger` (workspace crate) is a new macOS dev-dependency of sys.

| Test | What |
|---|---|
| `device_rounds_circuit_layers_match_host_rounds` | 7 shapes × grids Production / 1 / 2 / 3 / 512: device rounds = host rounds = dense oracle, every message, challenge and opening; 25 of 35 cases take the device path (the rest have < 3 remaining rounds, as in the prover) |
| `device_rounds_first_layers_match_host_rounds` | the same for first (base-field numerator) layers |
| `device_rounds_one_row_variable_transition_matches_host_rounds` | 5, 8, 33, 64 columns, one row variable: the first device round is the circuit→interactions transition |
| `device_rounds_large_layer_matches_host_rounds` | 138,542 pairs (18 + 3 variables), circuit and first layer: 512-threadgroup device rounds |
| `device_rounds_are_identical_across_runs` | G-DET in process: 20 (default) × 2 grids identical and equal to the oracle; `SP1_I2C_DET_REPEATS` |
| `readbacks_per_device_round` (child) | device block: exactly 1 readback and ≤ 1 host wait per layer (table below) |
| `device_rounds_entry_point_is_opt_in` (child ×4) | unset / `0` / `true` → 0, `1` → 1, stable within a process |
| `device_round_without_a_device_challenge_traps` (child) | positive control of the fault path: fails naming `logup_gkr_fix_and_sum_interactions_layer`, fault word 0x2 |
| `device_rounds_win` (ignored) | measurement below |
| I2b's 9 tests | unchanged in substance (host rounds, stand-in transcript); `device_round_requests_fail_loudly` replaced by the trap test above |

**Mutations** (positive controls; `scratch/sp1/W2/I2c/mut/run.sh` applies one to the `.metal`, rebuilds, runs the `device_round*` tests, restores and `cmp`s; run on the final source, logs `mut/M*.log`):

| Mutation | Result |
|---|---|
| M1 counter not reset | killed (6 tests) |
| M2 3-argument `observe_exts_sample_ext` (c3 not observed) | killed (6) |
| M3 transition flag ignored | killed (6) |
| M4 eq mass not warp-summed | killed (5) |
| M5 first threadgroup (ticket 0) finalizes instead of the last | killed (6) |
| M6 challenge stored over `alpha[0]` | killed (6) |
| **M7a** release-side fence removed (and the barrier's `mem_device`) | **killed** (3: wrong message at the first device round of the 7-column layer, `M7a.log`) — the fence is observable on M5 |
| **M7b** acquire-side fence (second `__threadfence`) removed | **survives** (all pass). Kept, as CUDA has it and as the probed pattern; the tests cannot show it is needed on M5. |

## Measured (M5 Max; machine **not quiet**: load average 11–15 from other agents throughout; numbers are measured, not estimated, but noisy)

### Readbacks / host waits per layer (`readbacks.log`, child process, cold pipelines)

| Layer | Rounds | Host rounds: readbacks / waits | Device rounds: readbacks / waits | Device block (rounds after the first ones + openings) |
|---|---|---|---|---|
| circuit, lookahead (10+3) | 13 | 13 / 13 | 3 / 3 | 1 readback, 1 wait, 21 launches |
| first, lookahead (10+3) | 13 | 13 / 13 | 3 / 3 | 1 / 1, 21 launches |
| circuit, no lookahead `[4,6,2]` | 6 | 6 / 6 | 3 / 3 | 1 / 1, 7 launches |
| large circuit (18+3) | 21 | 21 / 21 | 3 / 3 | 1 / 1, 37 launches |

So a layer costs 3 readbacks with device rounds (the two lookahead rounds' shared one, round 3's, and the device block's) against one per round with host rounds (I2b's n-readback formula → 3).

### The win (`device_rounds_win`, `win-final.log`; whole sumcheck of a circuit layer with 8 columns, production grids, duplex transcript, host and device interleaved, 31 timed runs each after a warm-up, 3 process runs)

| Pairs (rounds) | Host median ms (3 runs) | Device median ms | Host min ms | Device min ms | Waits host → device |
|---|---|---|---|---|---|
| 2^8 (9) | 3.509 / 1.627 / 2.402 | 2.901 / 1.094 / 2.773 | 1.440 / 1.545 / 1.802 | 1.049 / 1.055 / 1.513 | 9 → 3 |
| 2^12 (13) | 2.437 / 6.573 / 2.771 | 1.524 / 5.106 / 2.126 | 2.174 / 2.356 / 2.694 | 1.406 / 1.414 / 2.073 | 13 → 3 |
| 2^16 (17) | 4.334 / 11.756 / 3.996 | 2.443 / 6.815 / 2.980 | 3.497 / 3.488 / 3.770 | 2.182 / 2.176 / 2.689 | 17 → 3 |
| 2^18 (19) | 16.891 / 5.620 / 5.762 | 12.761 / 4.049 / 4.050 | 5.645 / 5.476 / 5.519 | 4.085 / 4.013 / 4.004 | 19 → 3 |
| 2^20 (21) | 23.981 / 15.975 / 17.423 | 20.088 / 14.700 / 16.363 | 12.420 / 13.052 / 15.608 | 11.017 / 11.564 / 14.417 | 21 → 3 |

Reading of the minima (least disturbed by load): device rounds save **about 0.4–1.5 ms per GKR layer**, i.e. roughly 65–95 µs per removed host wait (consistent with the ~106–154 µs round trip of E11 minus the on-GPU finalize), **25–40 % of the layer's sumcheck time at 2^12–2^18 pairs and 7–11 % at 2^20** (GPU-bound). Run 3's 2^8 medians are inverted (device slower), the noise of the loaded machine. A shard has on the order of a few hundred GKR rounds (I2b), so the expected win is of the order of tens of ms per shard; **the shard-level number is not measured** (no Metal shard proof yet: I4b/I3b/I5/I6).

### Host-round cost of the added finalize code (A/B, `ab/hostab.log`)

Same test binary, kernel source of the base (`A.bin`, I2b's `.metal`) vs I2c (`B.bin`), host rounds only (`SP1_I2C_WIN_MODES=host`), interleaved A B A B A B, 21 runs each. Run-to-run spread on the loaded machine (A vs A: up to 2× at 2^18) is far larger than any A/B difference; per pair the medians are within noise (e.g. 2^16: A 5.705 / 6.415 / 6.568, B 5.704 / 6.373 / 5.703 ms). **No regression measurable on this machine state; a quiet-machine A/B is still owed (W6 or the flip).** The test binary (which embeds the metallib) grew by 82,560 B. Cold PSO compile time of the three kernels was not measured (they now inline a Poseidon2 quad permutation loop; X5 measured ~0.2 s for a duplex `observe_exts_sample_ext` kernel) — O8/H1d hand-off.

### G-MEM (`gmem-suite.log`, `gmem-large.log`)

| Run | Peak allocator GPU-resident | Peak device allocated | phys_footprint (lifetime max) |
|---|---|---|---|
| whole suite, `--test-threads=1` | 31,469,568 B | 33,488,896 B | 525,960,176 B (566,969,328 B) |
| `device_rounds_large_layer…` alone | 31,059,968 B | 32,423,936 B | 542,508,016 B (542,606,320 B) |

(The line is printed by I2b's `zz_memory_report`, still labelled "I2b"; phys_footprint includes the CPU oracle's dense tables.) The device rounds add one buffer of `64 + 4·(3 + (r+1) + 4r + 7r + 4)` words per layer (r rounds: 3.6 KiB at r = 18) and drop nothing the host rounds keep; the GKR-phase shard peak is I6's to measure.

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| G-BX | `gpu-run --light final.bin --test-threads=1` (`test2.log`); also in the parallel all-sys run | 16/16 pass (5 ignored by design) |
| G-DET | `det.sh`: the binary 20× in separate processes, then `SP1_METAL_RESIDENCY=heap` and `=set` (`det.log`); in-process `SP1_I2C_DET_REPEATS=1000` (2,000 device-round sumchecks incl. 512-threadgroup grids, `stress-1000.log`) | 22/22 runs 15/15; 1000/1000 identical and equal to the oracle. Positive controls: M1–M7a. (`run_stress.sh` families are T1's `metal_stress.rs`; the 1000× in-process replay is the equivalent here, as X5 did. R17 shapes in the finalize: X5's challenger loop around one inlined `step()` and the quad permutation's `uint x[4]`, both reviewed `@sp1-loop` in X5.) |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, `--test-threads=1` (`gval.log`) | 15/15; "Metal API/GPU Validation Enabled"; no validation message, no pointer report; only the trap child's deliberate fault |
| G-IR (TU) | `gates_tu.sh <S>` for S in O2, O0, Oz, auto-O2, auto-O0, auto-Oz (`gates-tu-final.log`, `gates-tu/`) | all rc 0: A=S=P=I=0 everywhere (Z 3 at O0, B/C only in auto-*, informational as I2b/X5); metal_audit 10 kernels, max tg 212 (IR) / 224 (PSO), 0 tg/lane/simd32/i128 findings; loops: 63 sites, 54 `@sp1-loop`, 9 registry, 0 unreviewed |
| G-IR (full O2 + prod) | `GATES_SETTINGS=O2 SP1_METALLIB=<cargo-built sp1_gpu.metallib> tools/metal/metal_gates.sh` (`gates.log`) | selftest, table-check, table-selftest, ir-O2, audit-O2, lib-O2, loops, **prod** PASS; prod: 140 kernels, 0 findings, **identical** to the O2 library. Stale-registry notes for compat.h / f1 conformance are pre-existing (E-W1b-7); `loops_reviewed.txt` not touched |
| All sys tests (G-REG, Metal) | `gpu-run --light cargo test --release -p sp1-gpu-sys --tests --no-fail-fast` (`sys-tests.log`) | 29 of 30 binaries pass incl. `metal_kernel_table` 11/11, `metal_audit`, `metal_h1d` (asserts the default 0), `metal_policy_arms`; `free_live_blocks` fails under `--light` as at the base and passes under plain `gpu-run` (`free-live-blocks.log`) |
| Clippy | `cargo clippy --release --no-deps -p sp1-gpu-sys --tests --all-features -- -D warnings -A incomplete-features` (Metal) and `SP1_GPU_BACKEND=none … --tests` (`clippy-*.log`) | both rc 0; no allow attributes |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| G-REG non-Metal | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu` (`greg-linux.log`); `SP1_GPU_BACKEND=none cargo check --locked --tests -p sp1-gpu-sys` (`check-none-locked.log`) | rc 0 / rc 0 (the lockfile change is consistent) |
| C1 (Docker Linux/Windows) | owner-blocked (E-W1b-1) | open |
| **T2′ (`T2P_DET=1 t2p.sh metal fib/zkop`, stage `logup_gkr`)** | **not runnable**: a Metal transcript needs a whole Metal shard proof, which stops at `jagged_fold_metadata_kernel` (I4b, not merged), then zerocheck (I3b) and PCS (I5). Stage-level substitute: device-round transcripts equal to the host rounds and the CPU dense oracle with Plonky3's duplex challenger, above. | open → I6 (below) |
| G-PERF | not required for a kernel item; recorded above (loaded machine) | — |

## Verified vs assumed

- **Verified (M5 Max only)**: the device finalize gives, round for round, the messages, challenges and openings of the host rounds and of the CPU dense sumcheck with Plonky3's `DuplexChallenger`, for circuit and first layers, lookahead and not, the circuit→interactions transition, at 1, 2, 3, 512 and production threadgroups, up to 138,542 pairs; the device challenger equals the host challenger after every round; one readback per layer's device block; identical over 22 processes (default, heap, set residency) and 2,000 in-process sumchecks; shader validation clean; the opt-in reads as specified; the trap path faults; 7 of 8 mutations killed, including the release-fence removal.
- **Assumed**:
  - That the test driver's device path equals `sumcheck.rs`'s `materialized_rounds_on_device` (read line by line, same layout and constants). The real prover code is not run on Metal yet: the crate tests stop at `jagged_fold_metadata_kernel` (I4b).
  - The acquire-side fence is needed (M7b survives on M5).
  - **M1–M4 and macOS 26** (P1-M14 pending): the last-threadgroup pattern is probed only on this M5.
  - No host-round regression (A/B within noise on a loaded machine only).

## What is needed to flip `logup_gkr_device_rounds()` to 1 on Metal

1. **P1-M14 owner results** (E-W1b-13): `check_this_mac.sh` (its last-threadgroup probe, E7) passing on M1–M4 and on macOS 26, and this test binary's `device_rounds*` tests passing there (they test the kernels whatever the entry point says: `cargo test --release -p sp1-gpu-sys --test metal_logup_gkr_round device_round`).
2. **G-BX/G-DET on both fixtures** (PLAN row): `SP1_METAL_GKR_DEVICE_ROUNDS=1 SP1_GPU_GKR_DEVICE_ROUNDS=1 T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh metal fib`, then `zkop`, stage `logup_gkr` equal to the CPU, and 20 runs identical — needs a Metal shard proof (I6).
3. A quiet-machine A/B of the host-round kernels (no regression) and of the shard-level GKR time with and without device rounds.
4. Then set `LOGUP_GKR_DEVICE_ROUNDS = 1` in `sys/src/metal/entry.rs` (and update `metal_h1d.rs`'s assertion and `device_rounds_entry_point_is_opt_in`). **Note:** that alone gives CUDA parity but does not change default proving, because `sumcheck.rs` still requires `SP1_GPU_GKR_DEVICE_ROUNDS=1` on every backend (CUDA's default is host rounds too: "On an RX 9070 XT the device finalize costs what the host's round trip does"). Making device rounds the Metal *default* is a separate policy change in `sumcheck.rs` `device_rounds_enabled()` (an H3-style Metal arm), justified by the win above (Metal's round trip is ~145 µs, E-W1b-4).

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Why |
|---|---|---|
| `sys/src/metal/kernels/table.rs` (H2, generated) | regenerated: `static_tg_bytes` 0 → 224 for the 3 fix-and-sum kernels | **On a conflict, regenerate (`python3 sp1-gpu/tools/metal/gen_kernel_table.py`); never merge by hand.** No getter added; `EXPECTED` unchanged |
| `sys/Cargo.toml` | one macOS dev-dependency line, `slop-challenger = { workspace = true }` (workspace path crate; no new external crate) | the test's Plonky3 duplex challenger |
| `Cargo.lock` | `slop-challenger 6.8.1` added to `sp1-gpu-sys`'s dependency list (no new package) | follows from the above |
| `sys/src/metal/entry.rs` (H1d/H3) | `logup_gkr_device_rounds()` reads `SP1_METAL_GKR_DEVICE_ROUNDS` once; new `pub const LOGUP_GKR_DEVICE_ROUNDS_ENV`; default constant still 0 | the opt-in |
| `sys/tests/metal_logup_gkr_round.rs` (I2b's) | extended (transcript, device mode, 8 new tests); `device_round_requests_fail_loudly` replaced by the trap test | I2c's tests reuse I2b's driver |

Not changed: `build.rs`, `sys/src/metal/mod.rs`, `gkr.h`, `challenger.h`, `compat.h`, `PARITY.md`, `loops_reviewed.txt`, `EXPECTED`, any non-macOS code path (the `.metal` is compiled only by the Metal build; `entry.rs` is `metal_backend`-only; the test is `cfg(all(target_os = "macos", metal_backend))`). I2b's mutation M7 (`device_round_requests_fail_loudly`) no longer applies.

## PARITY.md rows to add (I2c table)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| LogUp-GKR device rounds (`GkrRoundFinalize`, last-block finalize, warp duplex challenger) | `round.cu:247-364`, `logup_gkr_device_rounds() = 1`, used with `SP1_GPU_GKR_DEVICE_ROUNDS=1` | ported (`logup_gkr_round.metal`); `logup_gkr_device_rounds()` = **0 by default**, 1 with `SP1_METAL_GKR_DEVICE_ROUNDS=1`; with both variables set the prover runs device rounds, transcript-equal to host rounds and the CPU on M5 | deviation until the flip (conditions above: P1-M14, T2′ via I6); replaces I2b's "device rounds: 0, request faults 0x100" row |
| Device round without a device challenge | not checked (null dereference) | `FAULT_TRAP` (0x2), request fails | none |
| Counter reset | plain store | `atomicExch` | none (same effect) |

## Hand-offs

- **I6 / first item with a Metal shard proof**: run T2′ for stage `logup_gkr` twice: default (host rounds) and with `SP1_METAL_GKR_DEVICE_ROUNDS=1 SP1_GPU_GKR_DEVICE_ROUNDS=1`; record the shard's GKR host waits (`SP1_METAL_PROFILE=1`, stage `logup_gkr_sumcheck`) and GKR-phase time both ways — that is the shard-level win this note could not measure.
- **I4b**: once `jagged_fold_metadata_kernel` is ported, also run `cargo test -p sp1-gpu-logup-gkr` with both variables set: it exercises the real `materialized_rounds_on_device` on Metal.
- **Owner (P1-M14)**: the flip checklist above; the test command in item 1.
- **O8 / H1d**: cold PSO cost of the three fix-and-sum kernels (now with an inlined quad Poseidon2 and the observe/sample loop) not measured; include them in the prewarm/archive measurement.
- **W6**: quiet-machine A/B of host-round kernel time (finalize code present but not taken); if it shows a cost, a function-constant variant is the fix.
- **`sumcheck.rs` owner / H3**: whether Metal should default `SP1_GPU_GKR_DEVICE_ROUNDS` on after the flip (policy, not a kernel change).

## Review checklist (TRANSLATION.md §8)

- [x] Ported from the portable path (SYCL leaves the finalize empty; ported from the CUDA/HIP body); CUDA line ranges cited.
- [x] `Params` layout unchanged (64 B finalize, `alphaDev` now writable); generator rerun; table committed.
- [x] Threadgroup memory 224 + 128 B ≤ 32 KB; shuffles via X5's `warp_sum_ext`/`WarpDuplex`; `simd32` on all three kernels; `require_simd32` in the finalize.
- [x] No grid sync, no spin, no static-index wait, no 64-bit atomic, no `__int128`, no printf.
- [x] Fixed-order exact reductions; the counter decides only who finalizes.
- [x] R17/R18: no re-assigned aggregates (tier S fixed), every helper SP1_FN, loops reviewed.
- [x] G-BX, G-DET, G-IR, G-VAL, G-MEM above; T2′ open (blocked by I4b/I3b/I5/I6).
