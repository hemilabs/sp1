# I2c: LogUp-GKR device rounds (opt-in on Metal)

Date 2026-11-23. Branch `sp1metal/I2c` (worktree `/Users/user/zkminer/deps/sp1-wt-I2c`), from `zkminer/metal` @ `96c7cf4d9` (W1/W1b, G0, I1, I2a, I2b, I3a, I4a merged). Machine M5 Max, 36 GB, macOS 27.2, Apple metal 32023.922. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs and scripts: `/Users/user/zkminer/scratch/sp1/W2/I2c/`.

## Fix round 1 (review of `cf089f7f1`)

Logs: `/Users/user/zkminer/scratch/sp1/W2/I2c/fix1/` (and `mut/fix1/`, `review-perf-r1/` for the reviewers' binaries A = I2b base `96c7cf4d9`, B = round 0 `cf089f7f1`).

| Review finding | Fix |
|---|---|
| **major**: the finalize compiled into the fix-and-sum kernels made the default host-round launch 7–10 % slower at 2^20 pairs and 3–5 % at 2^18 (reviewer's GPU-timed A/B); the round-0 note claimed no regression | **Fixed.** Each kernel is now one body (`template <bool kDeviceRound>` device function) and **two kernels**: the getter's name is the host-round variant, I2b's kernel with no finalize code and no static threadgroup memory; `<name>_device_round` (not a getter) declares `GKR_FINALIZE_SHARED` and finalizes. The launch path picks the variant: `cuda_launch_kernel` asks `sys/src/metal/gkr_device_rounds.rs` `device_round_variant(id, args)`, which for those three kernel ids reads `GkrRoundFinalize::counter` (word 7 of the last argument) and returns the device-round variant's descriptor and pipeline when it is non-null. Rust callers (`sumcheck.rs`) keep CUDA's one getter per kernel. Measured below: host-round launches back to A's time (round 0's claim of "no regression" is withdrawn; it was based on whole-sumcheck wall time, which host waits dominate). |
| minor: second barrier ordered only threadgroup memory | both barriers in `finalize_round_if_last` are now `threadgroup_barrier(mem_device \| mem_threadgroup)` (CUDA's `__syncthreads` is a full block fence, PLAN 4.8) |
| minor: trap / `require_simd32` returned before the counter reset | the last threadgroup resets the counter (`atomicExch`) right after its acquire fence, before the trap and SIMD-width checks (safe: every threadgroup has counted; the next round's launch runs after this one) |
| minor: first SIMD-group chosen by `rank < 32` | kept (CUDA's `threadIdx.x < 32`), with a comment: SIMD-groups are consecutive linear thread indices, so after `require_simd32` ranks 0..31 are SIMD-group 0 and lane == rank. `SP1_KERNEL_INDEX_ARGS` has no `simdgroup_index_in_threadgroup` and changing compat.h is out of scope for a nit |
| minor: M7b (acquire fence) not covered | still not observable on M5 (not re-run; reviewer's `review-tests-r1/m7b.log`); added to the flip checklist |
| minor: production `materialized_rounds_on_device` never run on Metal | unchanged (blocked by I4b/I6); still under "Assumed" and in the I4b/I6 hand-offs |
| minor: `SP1_METAL_GKR_DEVICE_ROUNDS` not in PLAN 3.7 | recorded below under "Knob / errata for the wave gate"; PLAN body not edited (owner decision) |
| minor: finalize cost per round not reported; WarpDuplex latency | measured and recorded below ("Device-round tail"); WarpDuplex latency handed to X5 |
| minor: win range at the high end; 2^8 inverted | win re-measured 3× (below), the claim restated as a range with the inversions; a 2^8 (and small-layer) quiet-machine measurement is on the flip checklist |

New tests: `device_round_variants_are_separate_pipelines` (host PSO static tg 0, device PSO 224 — 212 under shader validation — same args/limits, the selection reads only the counter word, other kernels are never redirected), `host_round_variant_with_a_counter_faults` (child: the host pipeline dispatched directly with a non-null counter raises I2b's `FAULT_DEVICE_ROUNDS` 0x100, the guard kept in the host variant), and the ignored measurement `kernel_times::fix_and_sum_kernel_times` (the reviewer's GPU-timed kernel test, adopted).

## What I2c delivers

PLAN §6 W2 row I2c: "LogUp-GKR **device rounds** (parity with CUDA, and the first host-wait reduction, E11): port the `round.cu:357-359` last-block finalize with device-scope fences (no spin); flip `logup_gkr_device_rounds()` for Metal only after G-BX/G-DET pass on both fixtures and P1-M14 shows the fence pattern on M1–M4." Task constraint (E-W1b-13: P1-M14 still pending): implement and test the device rounds on this M5 behind an opt-in, **keep `logup_gkr_device_rounds() = 0` as the Metal default**, record the measured win and what is needed to flip it. E-W1b-7: instantiate and test the challenger's 4-argument `observe_exts_sample_ext(c0, c1, c2, c3)`.

- **Ported**: `GkrRoundFinalize`, `gkrRoundFinalizeWarp`, `gkrRoundFinalizeIfLast` (`sys/lib/logup_gkr/round.cu:247-364`) into device-round variants `logup_gkr_fix_and_sum_{circuit,last_circuit,interactions}_layer_device_round` of I2b's three fused fix-and-sum kernels (`sys/metal/kernels/logup_gkr_round.metal`); the getters' kernels stay I2b's host-round kernels (with I2b's `finalize_on_host` guard, `0x100` on a non-null counter, now reachable only by a dispatch that bypasses the launch path). The launch path sends every launch with a non-null counter to the device-round variant (fix round 1).
- **Opt-in**: `logup_gkr_device_rounds()` (`sys/src/metal/entry.rs`) returns `LOGUP_GKR_DEVICE_ROUNDS` = **0** unless `SP1_METAL_GKR_DEVICE_ROUNDS=1` (exactly `1`; read once per process), then 1. The prover (`logup_gkr/src/sumcheck.rs` `remaining_rounds`, unchanged) takes the device path only when that entry point is non-zero **and** CUDA's own opt-in `SP1_GPU_GKR_DEVICE_ROUNDS=1` is set and at least 3 rounds remain — so on Metal both variables must be set. CUDA returns 1 from the entry point and relies on `SP1_GPU_GKR_DEVICE_ROUNDS` alone.
- **E-W1b-7**: the finalize observes the 4 round coefficients and samples the challenge with **one** `WarpDuplex::observe_exts_sample_ext(c0, c1, c2, c3)` call (the 4-argument overload, `api::observe_then_sample(…, 16, 4)`), the first TU that instantiates it. It is tested on the device against Plonky3's `DuplexChallenger` (every device challenge of every device round is compared with the host challenger's, below), and mutation M2 (3-argument overload) is caught.
- No getter added (`EXPECTED` unchanged: 273 declared, 177 live; 124 ported). `table.rs` regenerated: against the base only the "Library kernels that are not getters" comment line changes (the three `_device_round` kernels); the getters keep `static_tg_bytes: 0`.

### Translation decisions

- **Last-threadgroup counter** (PLAN 4.9, E7 probe `k_lastblock`): every thread `__threadfence()` (compat.h: `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)`), `threadgroup_barrier(mem_device | mem_threadgroup)`, rank 0 `atomicAdd(counter, 1) == gridDim.x - 1` into a threadgroup flag, `threadgroup_barrier(mem_device | mem_threadgroup)` again (fix round 1), non-last threadgroups return, the last one fences again, rank 0 resets the counter with `atomicExch(counter, 0)` (CUDA: plain store at the end; here first, so a trap leaves it at 0), its first SIMD-group finalizes. No threadgroup waits for another (no spin), so forward progress across threadgroups is not needed.
- **Finalize** (`finalize_round_warp`): lane-strided sum of the `3 × gridDim.x` partials, `sp1chal::warp_sum_ext` (X5; no `cg::reduce` on ext values, E-W1b-7), then CUDA's arithmetic (padding/eq adjustment, transition flag `consts[2]`, correction, ×1/8 = `1864368129`, interpolation through (0, 1, ½, b) as (X − b)·q). Written as new constants and selects (`transition ? one : folded`) instead of CUDA's re-assigned locals: the re-assigned aggregate was ir_scan **tier S at auto-O0** in the first version; the select form is clean at all six settings.
- **Challenger**: `sp1chal::duplex_challenger(f.challenger)` on the device buffers, `WarpDuplex::stage` into 48 words + 2 sizes of threadgroup memory, one `observe_exts_sample_ext(c0..c3)`, `unstage`; lane 0 stores the coefficients, `alpha[1]`, and the new state (claim, padding, eq adjustment).
- **`GkrRoundFinalize`** layout: `RoundFinalize { consts, state, coefficients, sp1chal::DuplexChallengerRaw challenger, counter }` (64 B, unchanged `bytes:64:8:ptrs`). `alphaDev` in the three `Params` structs is now `device ext*` (the finalize writes `alphaDev[1]`; the kernel reads `alphaDev[0]` at entry; same layout).
- **Static threadgroup memory**: `GKR_FINALIZE_SHARED` (uint[48], ulong[2], uint[1] = 212 B) at kernel scope of the device-round kernels only (a declaration the host variant does not use stays in its IR at -O0, which metal_audit flagged when both variants shared one templated kernel); their pipelines report **224 B** (212 under `MTL_SHADER_VALIDATION=1`), `DEVICE_ROUND_STATIC_TG_BYTES`. The host-round kernels: 0, as I2b. With the 128 B dynamic reduction memory: 352 B, far under 32 KB.
- **Faults**: a device round without a device challenge (`alphaDev` null, which the prover never sends) raises `FAULT_TRAP` (0x2) and skips the finalize; a SIMD-group that is not 32 wide raises `FAULT_SIMD` via `require_simd32`. `FAULT_DEVICE_ROUNDS` (0x100) is gone.
- **Determinism**: the counter's order decides only which threadgroup finalizes; the finalize's sum is exact field addition (order-independent), so the values do not depend on scheduling.
- **Variant selection** (`sys/src/metal/gkr_device_rounds.rs`): `variants()` builds, once, the three device-round `KernelDesc`s from the getters' (same args, `max_tg`, `simd32`; name `<getter>_device_round`, static tg 224) and checks the last argument is `bytes:64:8:ptrs`; `device_round_variant(id, args)` costs every other launch one id comparison against three ids. The variant's PSO is created on first use through H1d's cache (`pso::global().get`), so prewarm (all library functions) covers it.

## Tests (`sys/tests/metal_logup_gkr_round.rs`, extended; 18 tests + 7 ignored: 5 child processes, 2 measurements)

I2b's driver (`HostRounds`) gained a `Transcript` (I2b's stand-in, or Plonky3's KoalaBear `DuplexChallenger<_, SP1Perm, 16, 8>`, the prover's, started after a prefix of `seed % 23` observations and `seed % 5` samples so the device challenger starts with pending inputs or ready outputs) and a `Rounds::{Host, Device}` mode. Device mode mirrors `materialized_rounds_on_device` (same `DeviceRoundsLayout`, round constants, device-challenge eq folds `mle_fix_last_variable_*` with `alphaDev`, fix-and-sum with the finalize, last fix at the device challenge, D2D copy of the evaluations, **one** readback, then host replay of the messages through its own challenger with the claim check and the device-challenge equality check, counter back to 0). The dense CPU oracle uses the same transcript. `slop-challenger` (workspace crate) is a new macOS dev-dependency of sys.

| Test | What |
|---|---|
| `device_rounds_circuit_layers_match_host_rounds` | 7 shapes × grids Production / 1 / 2 / 3 / 512: device rounds = host rounds = dense oracle, every message, challenge and opening; 25 of 35 cases take the device path (the rest have < 3 remaining rounds, as in the prover) |
| `device_rounds_first_layers_match_host_rounds` | the same for first (base-field numerator) layers |
| `device_rounds_one_row_variable_transition_matches_host_rounds` | 5, 8, 33, 64 columns, one row variable: the first device round is the circuit→interactions transition |
| `device_rounds_large_layer_matches_host_rounds` | 138,542 pairs (18 + 3 variables), circuit and first layer: 512-threadgroup device rounds |
| `device_rounds_are_identical_across_runs` | G-DET in process: 20 (default) × 2 grids identical and equal to the oracle; `SP1_I2C_DET_REPEATS` |
| `device_round_variants_are_separate_pipelines` (fix round 1) | per kernel: host PSO static tg 0 and table 0; device-round PSO 212–224 B; both `maxTotalThreadsPerThreadgroup` 1024; same args; `device_round_variant` returns `None` for counter 0, the variant for a non-null counter, `None` for another kernel |
| `host_round_variant_with_a_counter_faults` (child, fix round 1) | the getter's pipeline dispatched with `launch_pipeline` directly and a non-null counter fails naming the host kernel (not `_device_round`) with 0x100 |
| `kernel_times::fix_and_sum_kernel_times` (ignored, fix round 1) | GPU time per launch, timing events around 50 back-to-back launches, 7 groups, production grids; `SP1_I2C_KERNEL_DEVICE=1` also times device-round launches (from the reviewer's `review-perf-r1/review_perf_test.rs`) |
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

Fix round 1, re-run on the final source (`mut/fix1/M*.log`; `run.sh` now takes `MUT_LOG_DIR`): **M1** counter reset removed — killed (6 tests); **M7a** release-side fence and the first barrier's `mem_device` removed — killed (3); **M8** (new) the device-round kernel of the interactions layer instantiated with the host body (`<false>`) — killed (aborts: the 0x100 guard faults, and the variant test sees static tg 0). M2–M6 touch `finalize_round_warp`, which fix round 1 did not change; they and M7b were not re-run.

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

Round 0's reading of those minima: device rounds save about 0.4–1.5 ms per GKR layer (~65–95 µs per removed host wait), 25–40 % at 2^12–2^18 pairs and 7–11 % at 2^20 — **the high end**: the reviewer measured 22–28 % (minima) at load average 19 (`review-perf-r1/win.log`), with the 2^8 median inverted.

**Fix round 1 re-measurement** (`fix1/win.log` run 1, `fix1/win23.log` runs 2–3; final source; 15 timed runs each; load average 10–11):

| Pairs (rounds) | Host median ms (runs 1/2/3) | Device median ms | Host min ms | Device min ms |
|---|---|---|---|---|
| 2^8 (9) | 2.486 / 2.532 / 1.627 | 2.814 / 2.860 / 1.156 | 2.419 / 2.437 / 1.605 | 2.754 / 2.771 / 1.057 |
| 2^12 (13) | 3.746 / 3.050 / 2.356 | 4.064 / 2.223 / 1.373 | 3.645 / 2.771 / 2.284 | 3.972 / 1.961 / 1.340 |
| 2^16 (17) | 4.183 / 3.493 / 3.500 | 3.189 / 2.119 / 2.115 | 4.091 / 3.407 / 3.425 | 3.155 / 2.083 / 2.054 |
| 2^18 (19) | 6.744 / 5.548 / 5.487 | 5.718 / 3.935 / 3.970 | 5.816 / 5.444 / 5.385 | 4.152 / 3.848 / 3.901 |
| 2^20 (21) | 15.434 / 13.130 / 13.193 | 14.337 / 11.453 / 11.482 | 14.733 / 12.631 / 12.840 | 13.592 / 11.297 / 10.570 |

So the win is real but its size depends on the machine state: at 2^16–2^20 device rounds win in every run (2^16: 24–40 %, 2^18: 15–29 %, 2^20: 7–13 % of the layer's sumcheck time, medians); **at 2^8 the device path was slower in 2 of 3 runs** (by ~0.3 ms, the whole min-to-max range of each run) and at 2^12 in 1 of 3. In those runs the host-round time itself is higher (2.4–3.7 ms instead of 1.6–2.4), so something in the machine state (GPU clock, other agents' load) changes the balance at small layers, where the device-round tail (~40 µs per round, below) is a larger share of the GPU time and each round trip saved is cheaper. **Device rounds are therefore not shown to win at every layer size**; the prover takes them for every layer with ≥ 3 remaining rounds. Before a flip, measure small layers on a quiet machine and, if the inversion persists, add a minimum layer size to the device path (a `sumcheck.rs` policy change, flip checklist below). A shard has on the order of a few hundred GKR rounds (I2b), so the expected win is of the order of tens of ms per shard; **the shard-level number is not measured** (no Metal shard proof yet: I4b/I3b/I5/I6).

### Host-round cost of the device-round code (fix round 1, `fix1/ab.log`)

Round 0 measured whole-sumcheck wall time (`ab/hostab.log`), which host waits dominate, and called the A/B "within noise"; the reviewer's GPU-timed kernel A/B showed the single-kernel form (B) **7–10 % slower at 2^20 pairs and 3–5 % at 2^18** for the circuit kernel on host rounds. That claim is withdrawn. After the split, `fix1/ab.sh` runs A (`review-perf-r1/A.bin`, I2b's kernels), B (`review-perf-r1/B.bin`, round 0) and N (this branch, `fix1/new.bin`) interleaved A B N × 3 under `gpu-run --light` (load average 11–15), the same timing code (the reviewer's), 50 launches per timing pair, 7 groups. ms per launch, min over the 7 groups (medians in the log; one A and one B median at 2^20 and one N median at 2^18 are disturbed by load):

| Kernel, pairs | A (I2b) runs 1/2/3 | B (round 0) | N (fix round 1) |
|---|---|---|---|
| circuit 2^12 | 0.0185 / 0.0183 / 0.0175 | 0.0183 / 0.0191 / 0.0181 | 0.0190 / 0.0189 / 0.0182 |
| circuit 2^16 | 0.0516 / 0.0512 / 0.0491 | 0.0512 / 0.0516 / 0.0498 | 0.0509 / 0.0506 / 0.0518 |
| circuit 2^18 | 0.1822 / 0.1815 / 0.1843 | 0.1896 / 0.1864 / 0.1853 | 0.1838 / 0.1828 / 0.1784 |
| circuit 2^20 | 0.6841 / 0.6800 / 0.6391 | 0.7221 / 0.7320 / 0.6788 | 0.6826 / 0.6363 / 0.6363 |
| interactions 2^20 | 0.3693 / 0.3769 / 0.3513 | 0.3543 / 0.3576 / 0.3360 | 0.3687 / 0.3506 / 0.3471 |

So the host-round kernels are back to I2b's time (N ≈ A; B's regression reproduces, 5–8 % at 2^20 in this run). B's interactions kernel was ~3–4 % *faster* than A's at 2^20 (reviewer saw the same); N is A's speed there, i.e. that incidental gain is gone with the split. The host-round kernels' code is I2b's body (the template's `false` instantiation has no finalize code and no threadgroup declaration; metal_audit: tg 0 at all six settings), and the production library's kernels are byte-identical to the O2 library built by the gates (prod step). A quiet-machine repeat is still worth doing at W6, but there is no longer a known cost to the default path.

The test binary grew by the three device-round kernels. Cold PSO compile time of the device-round kernels was not measured (they inline a Poseidon2 quad permutation loop; X5 measured ~0.2 s for a duplex `observe_exts_sample_ext` kernel); they are created on first device-round launch or by prewarm — O8/H1d hand-off.

### Device-round tail (finalize cost per round, fix round 1, `fix1/ab.log` N run 3, medians)

The extra GPU time of a device-round launch over the host-round launch of the same kernel (the finalize: fences, counter, the last threadgroup's partial sum and the challenger):

| Pairs | circuit device − host (ms) | interactions device − host (ms) |
|---|---|---|
| 2^12 | 0.0588 − 0.0187 = 0.040 | 0.0564 − 0.0167 = 0.040 |
| 2^16 | 0.1179 − 0.0525 = 0.065 | 0.0622 − 0.0183 = 0.044 |
| 2^18 | 0.2771 − 0.1793 = 0.098 | 0.1582 − 0.0838 = 0.074 |
| 2^20 | 0.7338 − 0.6388 = 0.095 | 0.4335 − 0.3513 = 0.082 |

The reviewer's breakdown (`review-perf-r1/run2.log`, `run3.log`; variants C = challenger replaced by a constant, D = C without the fences, on round 0's kernels): with the challenger stubbed the tail is ~10–20 µs (circuit 2^12 device 0.0274 vs host ~0.018 ms), so **the one `WarpDuplex::observe_exts_sample_ext(c0..c3)` call costs ~30–45 µs**, and the device-scope fences cost nothing measurable (D ≈ C). That is a third to a half of the ~106–154 µs host round trip each device round removes (E11). The challenger call (2–3 width-16 Poseidon2 permutations on one SIMD-group) looks slow for its work: hand-off to X5 below; closing it would roughly double the per-round win.

### G-MEM (`gmem-suite.log`, `gmem-large.log`)

| Run | Peak allocator GPU-resident | Peak device allocated | phys_footprint (lifetime max) |
|---|---|---|---|
| whole suite, `--test-threads=1` | 31,469,568 B | 33,488,896 B | 525,960,176 B (566,969,328 B) |
| `device_rounds_large_layer…` alone | 31,059,968 B | 32,423,936 B | 542,508,016 B (542,606,320 B) |

(The line is printed by I2b's `zz_memory_report`, still labelled "I2b"; phys_footprint includes the CPU oracle's dense tables.) The device rounds add one buffer of `64 + 4·(3 + (r+1) + 4r + 7r + 4)` words per layer (r rounds: 3.6 KiB at r = 18) and drop nothing the host rounds keep; the GKR-phase shard peak is I6's to measure.

## Gates run (fix round 1; after merging `zkminer/metal` @ `1dd7bdc93` (I3b) at `fcf688142`; logs `fix1/post-merge/`, pre-merge `fix1/`)

| Gate | Command / setting | Result |
|---|---|---|
| G-BX | `gpu-run --light merged.bin --test-threads=1`; also in the parallel all-sys run | 18/18 pass (7 ignored by design) |
| G-DET | `det.sh`: 20 processes + `SP1_METAL_RESIDENCY=heap` / `set` (`det.log`); `SP1_I2C_DET_REPEATS=1000` in process (`stress-1000.log`) | 22/22 runs 18/18; 1000× identical and equal to the oracle. Positive controls M1, M7a, M8 (pre-merge source, `mut/fix1/`) |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, `--test-threads=1` (`gval.log`) | 18/18; no validation message (first pre-merge run failed my own new assertion: the device-round PSO reports 212, not 224, under shader validation; the test accepts 212–224) |
| G-IR (TU) | `gates_tu.sh <S>`, six settings, pre-merge (`fix1/gates-tu.log`; the script now takes `GATES_TU_DIR`) | all rc 0: A=S=P=I=0 (Z 3 at O0; B/C only in auto-*); metal_audit 13 kernels (3 new `_device_round`), host kernels tg 0 at every setting, max tg 212 (IR); loops 63 sites, 0 unreviewed. The first split (one templated kernel, both instantiations) failed `tg` at O0 and auto-O0 (the unused threadgroup declaration stays in the host IR at -O0): fixed by the body/two-kernel form |
| G-IR (full O2 + prod) | `GATES_SETTINGS=O2 SP1_METALLIB=<cargo-built sp1_gpu.metallib> tools/metal/metal_gates.sh` (`post-merge/gates.log`) | all 8 steps PASS; prod: 152 kernels, 0 findings, identical to the O2 library. (A pre-merge prod run failed because the cargo metallib was stale from a mutation build; rebuilt, PASS, `fix1/gates.log`) |
| All sys tests | `gpu-run --light cargo test --release -p sp1-gpu-sys --tests --no-fail-fast` (`post-merge/sys-tests.log`) | 30 of 31 binaries pass; `free_live_blocks` fails under `--light` as at the base and passes under plain `gpu-run` (`free-live-blocks.log`) |
| Clippy | Metal `--tests --all-features -D warnings`, and `SP1_GPU_BACKEND=none … --tests` | both rc 0; no allow attributes |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean |
| G-REG non-Metal | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu`; `SP1_GPU_BACKEND=none cargo check --locked --tests -p sp1-gpu-sys` | rc 0 / rc 0 |
| Table | `gen_kernel_table.py` regenerated after the merge conflict (never hand-merged), `--check` current: 273 getters, 133 ported | — |
| T2′, C1 | as round 0 (below): not runnable (I4b/I5/I6), owner-blocked | open |

## Gates run (round 0, `cf089f7f1`)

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

- **Verified (M5 Max only)**: the device finalize gives, round for round, the messages, challenges and openings of the host rounds and of the CPU dense sumcheck with Plonky3's `DuplexChallenger`, for circuit and first layers, lookahead and not, the circuit→interactions transition, at 1, 2, 3, 512 and production threadgroups, up to 138,542 pairs; the device challenger equals the host challenger after every round; one readback per layer's device block; identical over 22 processes (default, heap, set residency) and 2,000 in-process sumchecks; shader validation clean; the opt-in reads as specified; the trap path faults; 7 of 8 mutations killed, including the release-fence removal; fix round 1: host-round kernels split from the device-round ones and timed equal to I2b's, the launch path's variant selection and the host variant's guard tested, M1/M7a/M8 killed.
- **Assumed**:
  - That the test driver's device path equals `sumcheck.rs`'s `materialized_rounds_on_device` (read line by line, same layout and constants). The real prover code is not run on Metal yet: the crate tests stop at `jagged_fold_metadata_kernel` (I4b).
  - The acquire-side fence is needed (M7b survives on M5).
  - **M1–M4 and macOS 26** (P1-M14 pending): the last-threadgroup pattern is probed only on this M5.
  - (Round 0's "no host-round regression" was wrong for the single-kernel form; fix round 1 splits the kernels and measures host-round kernel time equal to I2b's, above — measured, on a loaded machine.)

## What is needed to flip `logup_gkr_device_rounds()` to 1 on Metal

1. **P1-M14 owner results** (E-W1b-13): `check_this_mac.sh` (its last-threadgroup probe, E7) passing on M1–M4 and on macOS 26, and this test binary's `device_rounds*` tests passing there (they test the kernels whatever the entry point says: `cargo test --release -p sp1-gpu-sys --test metal_logup_gkr_round device_round`).
2. **G-BX/G-DET on both fixtures** (PLAN row): `SP1_METAL_GKR_DEVICE_ROUNDS=1 SP1_GPU_GKR_DEVICE_ROUNDS=1 T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh metal fib`, then `zkop`, stage `logup_gkr` equal to the CPU, and 20 runs identical — needs a Metal shard proof (I6).
3. A quiet-machine measurement of the shard-level GKR time with and without device rounds, and of `device_rounds_win` at small layers (2^8, 2^12 pairs: inverted in 2 of 3 / 1 of 3 runs on the loaded machine, above); if small layers lose, a minimum layer size for the device path in `sumcheck.rs`. Repeat `kernel_times::fix_and_sum_kernel_times` there to confirm the host-round kernels equal I2b's.
3b. The acquire-side fence (M7b) is not observable on M5: P1-M14's M1–M4 runs of the `device_round*` tests are the only further evidence; keep the fence regardless (CUDA has it).
3c. The knob `SP1_METAL_GKR_DEVICE_ROUNDS` recorded in the wave-gate errata (PLAN 3.7 lists the runtime knobs; the PLAN body changes only by owner decision), and the PARITY row below merged, replacing I2b's "request faults 0x100" row.
4. Then set `LOGUP_GKR_DEVICE_ROUNDS = 1` in `sys/src/metal/entry.rs` (and update `metal_h1d.rs`'s assertion and `device_rounds_entry_point_is_opt_in`). **Note:** that alone gives CUDA parity but does not change default proving, because `sumcheck.rs` still requires `SP1_GPU_GKR_DEVICE_ROUNDS=1` on every backend (CUDA's default is host rounds too: "On an RX 9070 XT the device finalize costs what the host's round trip does"). Making device rounds the Metal *default* is a separate policy change in `sumcheck.rs` `device_rounds_enabled()` (an H3-style Metal arm), justified by the win above (Metal's round trip is ~145 µs, E-W1b-4).

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Why |
|---|---|---|
| `sys/src/metal/kernels/table.rs` (H2, generated) | regenerated: against the base only the comment line listing library kernels that are not getters (+3 `_device_round`); `static_tg_bytes` stays 0 | **On a conflict, regenerate (`python3 sp1-gpu/tools/metal/gen_kernel_table.py`); never merge by hand.** No getter added; `EXPECTED` unchanged |
| `sys/src/metal/mod.rs` (H1d) | one line, `pub mod gkr_device_rounds;` (with a comment), after `launch` | the variant selection module (fix round 1) |
| `sys/src/metal/launch.rs` (H1c) | `cuda_launch_kernel`: one `match` on `gkr_device_rounds::device_round_variant(id, args)` before `pipeline_for` (+8 lines); nothing else | picks the device-round variant for a non-null counter (fix round 1) |
| `sys/src/metal/gkr_device_rounds.rs` (new, I2c) | the three variants' descriptors and pipelines, `device_round_variant` | fix round 1 |
| `sys/Cargo.toml` | one macOS dev-dependency line, `slop-challenger = { workspace = true }` (workspace path crate; no new external crate) | the test's Plonky3 duplex challenger |
| `Cargo.lock` | `slop-challenger 6.8.1` added to `sp1-gpu-sys`'s dependency list (no new package) | follows from the above |
| `sys/src/metal/entry.rs` (H1d/H3) | `logup_gkr_device_rounds()` reads `SP1_METAL_GKR_DEVICE_ROUNDS` once; new `pub const LOGUP_GKR_DEVICE_ROUNDS_ENV`; default constant still 0 | the opt-in |
| `sys/tests/metal_logup_gkr_round.rs` (I2b's) | extended (transcript, device mode, 8 new tests); `device_round_requests_fail_loudly` replaced by the trap test | I2c's tests reuse I2b's driver |

Not changed: `build.rs`, `gkr.h`, `challenger.h`, `compat.h`, `PARITY.md`, `loops_reviewed.txt`, `EXPECTED`, any non-macOS code path (the `.metal` is compiled only by the Metal build; `entry.rs` is `metal_backend`-only; the test is `cfg(all(target_os = "macos", metal_backend))`). I2b's mutation M7 (`device_round_requests_fail_loudly`) no longer applies.

## PARITY.md rows to add (I2c table)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| LogUp-GKR device rounds (`GkrRoundFinalize`, last-block finalize, warp duplex challenger) | `round.cu:247-364`, `logup_gkr_device_rounds() = 1`, used with `SP1_GPU_GKR_DEVICE_ROUNDS=1` | ported (`logup_gkr_round.metal`); `logup_gkr_device_rounds()` = **0 by default**, 1 with `SP1_METAL_GKR_DEVICE_ROUNDS=1`; with both variables set the prover runs device rounds, transcript-equal to host rounds and the CPU on M5 | deviation until the flip (conditions above: P1-M14, T2′ via I6); replaces I2b's "device rounds: 0, request faults 0x100" row |
| Device round without a device challenge | not checked (null dereference) | `FAULT_TRAP` (0x2), request fails | none |
| Counter reset | plain store at the end | `atomicExch`, right after the last threadgroup's acquire fence (before the trap / SIMD checks) | none (same effect) |
| Host and device rounds of a fix-and-sum kernel | one kernel, run-time branch on `finalize.counter` | two library functions per getter (`<name>`, `<name>_device_round`); `cuda_launch_kernel` picks by the counter | none (same getters and arguments; avoids a 5–10 % host-round cost of the compiled-in finalize on Metal) |

## Hand-offs

- **I6 / first item with a Metal shard proof**: run T2′ for stage `logup_gkr` twice: default (host rounds) and with `SP1_METAL_GKR_DEVICE_ROUNDS=1 SP1_GPU_GKR_DEVICE_ROUNDS=1`; record the shard's GKR host waits (`SP1_METAL_PROFILE=1`, stage `logup_gkr_sumcheck`) and GKR-phase time both ways — that is the shard-level win this note could not measure.
- **I4b**: once `jagged_fold_metadata_kernel` is ported, also run `cargo test -p sp1-gpu-logup-gkr` with both variables set: it exercises the real `materialized_rounds_on_device` on Metal.
- **Owner (P1-M14)**: the flip checklist above; the test command in item 1.
- **O8 / H1d**: cold PSO cost of the three fix-and-sum kernels (now with an inlined quad Poseidon2 and the observe/sample loop) not measured; include them in the prewarm/archive measurement.
- **W6**: quiet-machine repeat of `kernel_times::fix_and_sum_kernel_times` (`SP1_I2C_KERNEL_DEVICE=1`) and `device_rounds_win`, including small layers.
- **X5 / challenger owner**: one `WarpDuplex::observe_exts_sample_ext(c0, c1, c2, c3)` on one SIMD-group costs ~30–45 µs of GPU time in the device finalize (reviewer's C/D variants, above), a third to a half of the host round trip a device round saves; worth profiling (2–3 width-16 permutations).
- **Wave-gate errata / PARITY merge**: record `SP1_METAL_GKR_DEVICE_ROUNDS` (PLAN 3.7 knob list) and replace I2b's PARITY row as above.
- **`sumcheck.rs` owner / H3**: whether Metal should default `SP1_GPU_GKR_DEVICE_ROUNDS` on after the flip (policy, not a kernel change).

## Review checklist (TRANSLATION.md §8)

- [x] Ported from the portable path (SYCL leaves the finalize empty; ported from the CUDA/HIP body); CUDA line ranges cited.
- [x] `Params` layout unchanged (64 B finalize, `alphaDev` now writable); generator rerun; table committed.
- [x] Threadgroup memory 224 + 128 B ≤ 32 KB; shuffles via X5's `warp_sum_ext`/`WarpDuplex`; `simd32` on all three kernels; `require_simd32` in the finalize.
- [x] No grid sync, no spin, no static-index wait, no 64-bit atomic, no `__int128`, no printf.
- [x] Fixed-order exact reductions; the counter decides only who finalizes.
- [x] R17/R18: no re-assigned aggregates (tier S fixed), every helper SP1_FN, loops reviewed.
- [x] G-BX, G-DET, G-IR, G-VAL, G-MEM above; T2′ open (blocked by I4b/I3b/I5/I6).
