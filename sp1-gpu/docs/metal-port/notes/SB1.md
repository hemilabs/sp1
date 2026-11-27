# SB1: no SIMD-group barriers on Metal (M2 correctness hardening)

Wave 5, correctness item from the M2 (applegpu_g14) investigation; not a PLAN §6 row (this note
proposes its errata line, below). Branch `sp1metal/SB1` from `zkminer/metal` `c371a7e04`; worktree
`deps/sp1-wt-SB1`; scratch `~/zkminer/scratch/sp1/W5/SB1/`.

**Why.** On an M2, risc0's Metal NTT exchanged values between the lanes of one SIMD-group through
threadgroup memory ordered only by `simdgroup_barrier(mem_threadgroup)` (the MSL analogue of CUDA's
`__syncwarp`). Every multi-pass NTT came out wrong at random elements; threadgroup barriers on both
sides fixed it (risc0 `f402661b0`, evidence in `scratch/m2diag/`, zk-miner `RELEASE-DEPS.md`). The M5
never showed it. SP1's Metal port had the same pattern in its GPU Fiat-Shamir challenger, where a
wrong challenge is a failed proof.

## 1. Audit (every Metal kernel and header)

Method: `grep` for `simdgroup_barrier`, `__syncwarp`, `tile.sync` / `.sync()` and the cg wrappers over
`sys/metal/{include,kernels,tests}`, `sys/tests/metal*`, `tools/metal/controls`; then a read of every
kernel that declares threadgroup memory (`SP1_SHARED_*`, `SP1_EXTERN_SHARED`, `SP1_SMEM_ARG`,
`threadgroup` locals) for lane-to-lane exchanges with no barrier, and of every kernel where one lane
writes device memory that other lanes of the same SIMD-group read in that kernel. Then the new
`metal_audit.py` `sbar` check over the shipped library confirmed the result: on the base library
(`c371a7e04`, byte-identical to the W4b server's) exactly 6 kernels call `air.simdgroup.barrier`;
on this branch 0 (`logs/sbar-old-base.log`, gate logs).

### SIMD-group barrier sites (all fixed)

| Site | Users (kernels) | Pattern | Fix |
|---|---|---|---|
| `compat.h:194` `#define __syncwarp(...) simdgroup_barrier(mem_threadgroup)` | `challenger.h` only | the mapping itself | poisoned: the name now expands to `SP1_no_SIMD_group_barrier_use___syncthreads_or_simd_shuffle_not___syncwarp`, so a port that writes it does not compile |
| `compat.h:197` `__syncwarp_device()` (`simdgroup_barrier(mem_device \| mem_threadgroup)`) | none | the mapping | poisoned the same way |
| `compat.h:579` `cg::thread_block_tile<Size>::sync()` = `simdgroup_barrier` | none (only comments mention `block.sync()`) | the mapping | `sync()` is a template whose body `static_assert`s: a call does not compile; `block.sync()` (threadgroup barrier) unchanged |
| `challenger.h` `WarpDuplex::stage` (`__syncwarp` after the 16-lane copy into threadgroup memory; CUDA `warp_duplex.cuh:26`) | `challenger_replay_duplex`, `challenger_replay_duplex_batch` (test-only replay, mode 3), `bp_cached_interpolate_kernel_duplex` (live: jagged eval, every core/compress shard), `logup_gkr_fix_and_sum_{circuit,last_circuit,interactions}_layer_device_round` (GKR device rounds, opt-in `SP1_METAL_GKR_DEVICE_ROUNDS=1`) | lanes 0..15 write, all 32 read after a SIMD barrier | state moved to registers (below) |
| `WarpDuplex::unstage` (`warp_duplex.cuh:33`) | same | barrier, then lanes 0..15 read threadgroup words other lanes wrote | same |
| `WarpDuplex::duplexing` ×3 (`warp_duplex.cuh:42,56,66`) | same | quads gather 4 words each written by other lanes; lanes 0..3 store the permuted state; lane 0 the sizes | gather and scatter by `simd_shuffle` |
| `WarpDuplex::step` ×4 (`warp_duplex.cuh:69,71,79,82,84`) | same | lane 0 writes `in[sz0]`/sizes, all lanes read them; all read `out[sz1-1]`, lane 0 decrements | the observing lane is `lane % 16 == n_in`; sizes are held (identically) by every lane; the sample is one `simd_shuffle` |

The GKR finalize could not take threadgroup barriers instead: only the first SIMD-group of the last
threadgroup runs it (`rank < 32`), so a threadgroup barrier there would be reached by part of the
threadgroup. Registers plus shuffles need no barrier at all and keep CUDA's launch shapes.

### Exchanges with no barrier that rely on lockstep (fixed)

All in the same warp-challenger paths: one lane overwrites device words that every lane of its
SIMD-group read earlier in the kernel, with no barrier between (write-after-read across lanes; CUDA
does the same and relies on warp lockstep):

| Site | Before | After |
|---|---|---|
| `bp_cached_interpolate_kernel_duplex`: `claim[0]` (CUDA `bp_cached.cuh:435,472`) | all 32 lanes read it; lane 0 writes it at the end | lane 0 reads it (conditional load, checked in the IR) and broadcasts it (`sp1chal::lane0_ext`, 4 shuffles) |
| GKR `finalize_round_warp`: `state[0..2]` (CUDA `round.cu:296-308,337-339`) | all lanes read; lane 0 writes | the same: lane 0 reads, broadcast |
| `WarpDuplex::stage` / `unstage`: the challenger's device buffers | every lane read word `lane % 16` and the sizes; lanes 0..15 / lane 0 write them back | lane l < 16 reads word l and lane 0 the sizes (the lanes that write them back), then shuffles fill the other lanes |

Other device reads in these kernels are read-only in the kernel (`consts`, `alpha[0]` vs the written
`alpha[1]`, `partials`, ops/values) or written by earlier launches.

### Reviewed and correct (no change)

Every other kernel with threadgroup memory orders it with `threadgroup_barrier` in uniform control
flow, uses it from one thread only, or uses atomics; lane exchanges inside a SIMD-group are
`simd_shuffle*`/`simd_sum`/`simd_min` (in converged control flow). Read in full:
- `ntt.metal` `kb_ntt_dif_tile` (barrier before each stage pair, after the tile, uniform loop);
- `reduce.metal` `block_reduce_add` / `reduce_columns`; `zerocheck.h` `zc_block_reduce` and its users in
  `zerocheck_aux.metal` (barriers between back-to-back reductions), `zerocheck_seq.metal`,
  `jagged_mle.metal`; `gkr.h` `block_reduce_add` / `store_block_sums` (ends with a barrier); the
  `jagged_sumcheck.metal` and `jagged_assist.h` `block_sum` (ends with a barrier);
- `zerocheck_pad_adj_coop_kernel` (one SIMD-group, `__syncthreads` between levels: a threadgroup
  barrier, the form that is correct on the M2);
- `basic.metal` `transpose_tiled`, `mle.metal` `partial_lagrange_tiled`, `jagged_stacking.metal`
  `count_and_add_kernel` (threadgroup atomics), `jagged_fold_metadata.metal` (ticket and look-back value
  broadcast by thread 0 then a barrier; Brent-Kung scan with barriers), `jagged_assist.metal`
  `bp_cached_round2_kernel` (matrices built by threads 0..5, then a barrier), `logup_gkr.metal`
  `PopStaged` (thread 0 stages, barrier, then the beta copy, barrier), `logup_gkr_round.metal`'s
  last-threadgroup flag (barriers with device fences);
- `pow.metal` (`base` by thread 0 then `__syncthreads`; SIMD minima to slots then `__syncthreads`);
- `poseidon2_kb.metal` / `poseidon2_bn254.metal` (round-constant tables then a barrier; layers with
  `__syncthreads_device`; `recompute_bottom_paths` with barriers; quads exchange by `simd_shuffle_xor`);
- `challenger.metal` staged modes 1 (threadgroup, one thread) and 2 (thread), `jagged_assist_mf32.metal`
  (one thread);
- test TUs: `tests/metal/compat_kernels.metal` (`block.sync()`), F2 conformance, H1e residency.

## 2. What changed

| File | Change | Gating |
|---|---|---|
| `sys/metal/include/challenger/challenger.h` | `WarpDuplex` rewritten: registers `sp`, `in`, `out` (word `lane % 16`), `n_in`, `n_out`; `stage(g, lane)` (lane-owned reads + shuffles), `unstage`, `duplexing` (shuffle gather into the quad, `p2kb::quad::permute`, shuffle scatter from quad 0), `step`; API members non-const; `lane0_ext` | Metal sources only |
| `sys/metal/kernels/jagged_assist.metal` | `bp_cached_interpolate_kernel_duplex`: no threadgroup arrays (annotation `tg=208` dropped), lane-0 `claim` | Metal |
| `sys/metal/kernels/logup_gkr_round.metal` | `GKR_FINALIZE_SHARED` is the 4-byte flag only; `words`/`sizes` parameters removed through `finish_round`/`finalize_round_if_last`/`finalize_round_warp` and the 3 fix-and-sum bodies; lane-0 `state[0..2]` | Metal |
| `sys/metal/kernels/challenger.metal` | warp mode uses the register challenger; `challenger_replay_duplex` declares no threadgroup memory (passes `nullptr` like the GKR host variants); `_batch` keeps 208 B as one `ulong[26]` array (with two arrays, -O2 kept the one-thread-only sizes in registers, 192 B, and -O0 did not: the PSO-vs-annotation test and the -O0 audit cannot both hold) | Metal |
| `sys/metal/include/compat.h` | `__syncwarp`, `__syncwarp_device`, `tile.sync()` do not compile | Metal |
| `sys/src/metal/gkr_device_rounds.rs` | `DEVICE_ROUND_STATIC_TG_BYTES` 224 → 16 | `metal_backend` module |
| `sys/src/metal/kernels/table.rs` | **regenerated** (`gen_kernel_table.py`): `bp_cached_interpolate_kernel_duplex` and `challenger_replay_duplex` `static_tg_bytes` 208 → 0. 273 getters, 149 ported; no getter added, `EXPECTED` unchanged | generated |
| `sys/tests/metal_logup_gkr_round.rs` | device-round PSO range `4..=16` (validation reports the unrounded 4) | `cfg(target_os = "macos")` test |
| `challenger/tests/metal_transcript.rs` | new ignored `duplex_batch_kernel_times` (the measurement below) | macOS test file |
| `tools/metal/metal_audit.py`, `controls/ctl_audit.metal` (`t1_audit_sbar`), `test_tools.py`, `controls/README.md` | `sbar` check: any `air.simdgroup.barrier` in a kernel's call graph fails; the control must be flagged | tooling |
| `tools/metal/ir_scan.py`, `test_tools.py` | `--scan-metallib`: a function that still differs is compared once more with repeated `freeze` instructions of one operand folded into the first and later values renumbered. The metallib linker CSEs a duplicate `freeze` in `challenger_replay_duplex` (10,654 → 10,653 instructions; reproduced with that one TU alone, so not R17b). Self-test with a positive and a negative case | tooling |
| `docs/metal-port/TRANSLATION.md` | the `__syncwarp` row | docs |
| `docs/metal-port/PARITY.md` | new §1b "SB1" table (**additive**) | docs |

**Shared files** (merge notes): `kernels/table.rs` is generated — on a conflict regenerate it, never
merge by hand; `PARITY.md` gets one additive section after V8's; `compat.h` (F3/X1) and `tools/metal`
(T1) edits are local to the lines above. No `build.rs`, `metal/mod.rs`, `Cargo.toml` or `Cargo.lock`
change; no crate added.

**Reuse/attribution.** The fault and the fix direction are risc0's (`f402661b0`, `ntt_x.metal`
`transpose`: threadgroup barriers; `scratch/m2diag/zkminer-m2-gpu-exp2`). No risc0 code was copied:
SP1's exchange is a challenger, not an NTT transpose, and it moved to shuffles. The CUDA reference is
`include/challenger/warp_duplex.cuh` (the `__syncwarp` lines above), `lib/logup_gkr/round.cu:273-363`,
`include/jagged_assist/bp_cached.cuh:369-472`. The M2 pack copies the structure of
`scratch/m2diag/zkminer-m2-gpu-exp2/run.sh` (system info, steps, summary, a must-fail control).

## 3. Verified vs assumed

Verified (on this M5 Max, macOS 27.2.1):
- byte-equal outputs everywhere tested (below), the old and the new form alike;
- the `sbar` rule flags exactly the 6 old kernels and nothing in the new library;
- the claim/state loads are in a lane-0 conditional block in the -O2 IR (not speculated);
- the old metallib in the pack is byte-identical to the W4b server's embedded library
  (`58de5d5e…`), the new one to this branch's cargo-built library (`d08b6b4f…`).

Assumed, not verified: that the new form is correct on an M2 / M1. The M5 never showed the fault,
in the old form either (every "old" step of the pack passes here), so this Mac cannot tell the two
forms apart; the owner's M2 run of the pack decides it. The fix relies on `simd_shuffle` in converged
control flow being correct on every Apple GPU, which the quad Poseidon2 (`p2kb::quad`, X1) and every
SIMD reduction already rely on.

## 4. Gates

Logs under `~/zkminer/scratch/sp1/W5/SB1/` (`logs/`, `gates-final/`, `t2p-logs/`, `perf/`, `e2e/`).

| Gate | Result |
|---|---|
| G-BX | `sp1-gpu-challenger` `metal_transcript` 5/5: 10^4 programs per duplex mode (0-3) and MultiField32, the whole API on the live argument shape (modes 0, 3), equal to Plonky3's challengers (`logs/r2-sys-chal.log`). `sp1-gpu-sys` `metal_logup_gkr_round` 18 pass / 7 ignored by design, among them the 6 `device_rounds_*` tests (device finalize = host rounds with the CPU challenger, every layer kind, a large layer, the one-row transition). `sp1-gpu-jagged-assist` `metal_jagged_assist` 4/4 with `--test-threads=1` (cached v1/v2 rounds and round-by-round vs the CPU prover, both challengers) (`logs/r2-jagged.log`). `metal_kernel_table` 11/11, `metal_audit` 2/2 |
| T2′ (det, `T2P_DET=1`, fixtures copied to `scratch/sp1/W5/SB1/t2p-fixtures`) | core shard **fib 2/2** and **zkop 2/2**: transcripts equal (43,037 / 42,791 events), proof bytes equal `cpu-det/proof.bin`; **compressed fib 1/1** and **zkop 1/1**: byte-equal `compress-cpu-det/proof.bin`, verify ok (`t2p-logs/`) |
| G-DET | `repeated_replays_are_identical` at `SP1_X5_DET_REPEATS=1000 SP1_X5_DET_MODES=3`: 1000 replays of 1000 programs identical and equal to the CPU (`logs/gdet-warp-1000.log`); the default 20× for every mode; `device_rounds_are_identical_across_runs`; jagged `repeated_runs_are_identical` (20); T2′ det repeats identical. Not run: a `run_stress.sh` family for the warp challenger at the -O0/-Oz/auto settings (the challenger is not in `metal_stress.rs`; the pack's loader patch could run the transcript tests on those variant libraries, not done) |
| G-IR | `make metal-gates` split per setting, `SP1_METALLIB` = the cargo-built library, one sequence at `cbeea9aab`: **verdict PASS**, every step of O2 O0 Oz auto-O2 auto-O0 auto-Oz, loops, prod ("identical to the O2 kernels library"); `sbar=0`, `lane=0` (every new shuffle lane is provably in range) (`gates-final/summary.txt`). Self-tests include the new `t1_audit_sbar` control and the freeze fold |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`: challenger duplex tests, all GKR `device_rounds_*`, `device_round_variants_are_separate_pipelines`, warp replays, jagged cached round 2 + repeated runs: all pass, "Metal API/GPU Validation Enabled", no validation message, fault or pointer report (`logs/gval-*.log`) |
| G-MEM | unchanged: zkop-mix(3202) GPU-resident 12.84-12.86 GiB and `phys_footprint` 14.47-14.50 GiB per proof (lifetime max 14.97-15.25 GiB) for both servers (`e2e/runs/`). Static threadgroup memory: −208 B per affected kernel, device-round variants 224 → 16 B. Pack tests: peak footprint 0.54 GB (GKR), 0.27 GB (challenger), 0.17 GB (jagged in-process) |
| G-PERF | below |
| G-REG | full `cargo test --release -p sp1-gpu-sys` under `gpu-run --light`: 343 passed, 2 failed, 50 ignored, 37 binaries. The 2 are pre-existing and not SB1's: `free_live_blocks` (over the light budget, E-W2-7; passes exclusive, `logs/free-live-blocks-excl.log`) and `metal_residency_heap::the_device_budget_evicts_whole_heaps_only` (the known flake of E-W1b-8; 5/5 alone, `logs/heap-flake.log`). `cargo +1.97.1 clippy --release --no-deps -p sp1-gpu-sys -p sp1-gpu-challenger --all-targets -- -D warnings -A incomplete-features` clean. `SP1_GPU_BACKEND=none cargo check -p sp1-gpu-sys -p sp1-gpu-challenger --tests` and `cargo check --target x86_64-unknown-linux-gnu` of both: pass. `cargo +1.97.1 fmt --check` clean. Table `--check` current |
| G-REV | this note; reviewers pending |

## 5. Numbers (G-PERF, this M5 Max; load 2.7-10, not a quiet machine; other agents' jobs ran between)

Per kernel, old vs new library, same test binary (the pack's, `SP1_SB1_DIAG_METALLIB`), interleaved:

| Kernel / stage | Old | New | Δ |
|---|---|---|---|
| `challenger_replay_duplex_batch` mode 3 (warp), 1000 programs, 20,223 ops, per launch (200 back to back; 2 processes × 3 rounds) | 388.3-390.3 µs (median 389.5) | 391.4-394.0 µs (median 392.1) | **+0.7 %** (consistent in every round) |
| same kernel, modes 0-2 (one thread; code unchanged) | 842-942 µs | 844-887 µs | noise |
| GKR device-round variants (whole fix-and-sum launch incl. finalize), `fix_and_sum_kernel_times` `SP1_I2C_KERNEL_DEVICE=1`, medians ms/launch, 2 rounds | circuit 2^12 0.0590/0.0583, 2^20 0.7415/0.7417; interactions 2^12 0.0555/0.0559 | 0.0581/0.0575, 0.7427/0.7415; 0.0549/0.0553 | within ±1.5 % (`perf/gkr-kernel-*.log`) |
| jagged eval stage at fixture scale (`stage_at_fixture_scale`, 1160 columns, contains `bp_cached_interpolate_kernel_duplex` every round), wall of the second run, 4 runs each | 7.325, 7.268, 7.283, 6.304 ms (median 7.276) | 7.337, 7.298, 7.276, 7.220 ms (median 7.287) | +0.15 %, noise |

E2E, the worker's `stark_secs` protocol (V8's `metal_worker_zkop_mix_benchmark`, built here), 24 GB
tier (`gpu-run --huge`, 16 GiB, 2^27), A = the W4b server (`zk-miner-wt-sp1/.../sp1-gpu-server`,
`commit=1d1baac0b`, the kit build), B = this branch (`commit=cbeea9aab`, built here with
`cargo +1.97.1 build --release -p sp1-gpu-server`), order A B A B, 2 measurements per process:

| | measurement medians (s) | median of the 4 |
|---|---|---|
| A (old) | 23.558, 23.522, 23.550, 23.574 | 23.554 s = 2.123 M c/s |
| B (SB1) | 23.586, 23.574, 23.561, 23.536 | 23.568 s = 2.122 M c/s |

Δ +0.06 %, inside A's own spread (0.22 %): no measurable E2E cost. Caveats: the two servers are not
built identically (A by the kit with the 26.0 deployment target, B without `metal-env.sh`), and the
2^28 tier was not measured.

## 6. M2 diagnostic pack (for the owner; not run anywhere external)

`~/zkminer/scratch/sp1/W5/SB1/m2pack/sp1-sb1-m2pack.tar.gz`, sha256
`2c8c53a01b8bbe164e5ad4da40c17919d7afb2bdaea90124c00b8a8059c08f3c` (12.8 MB; per-file hashes in
`sp1-sb1-m2pack.contents.sha256`). Contents: `bin/{challenger,gkr-round,jagged-assist}-tests` (this
branch's release test binaries plus a test-only loader patch, `SP1_SB1_DIAG_METALLIB`, kept in
`src/diag-metallib-override.patch` and **never committed**), `lib/{old,new,neg}.metallib`,
`src/` (kernel diff, negative-control diff, revisions), `run.sh`, `README.txt`.

`bash run.sh` (about 15-30 min; `--quick` = steps 1-3): system info (`sw_vers`, `sysctl`,
`system_profiler` GPU, hashes); 01 the challenger transcript tests with new and old; 02 the warp
challenger, 2000 replays × `SB1_REPS` (10) runs per library; 03 the broken library, must fail; 04 GKR
device rounds new/old ×3; 05 broken, must fail; 06 jagged cached rounds new/old; 07 broken, must fail;
08 round-by-round (no warp challenger) with the broken library, must pass. `SUMMARY.txt` gives
PASS/FAIL per step, whether it was expected, and that the named library was loaded. Every test stays
under about 0.6 GB. Binaries need only system frameworks (minos 11.0; the metallibs need macOS 26).

Local run on the M5 (from the extracted tarball and from the tree): every new and old step passes,
the three must-fail controls fail (wrong round message / output words), the round-by-round control
passes, `unexpected: 0` (`m2pack-localrun/`, `m2pack-extract/`).

## 7. PARITY rows

Added to `PARITY.md` §1b "SB1": the warp challenger's form, the poisoned `__syncwarp`/`tile.sync()`,
the static threadgroup sizes, and the pending M2/M1 validation.

## 8. Proposed errata line (for the W5 gate)

> **E-W5-SB1.** No SIMD-group barrier orders threadgroup memory on Metal. compat.h's `__syncwarp`,
> `__syncwarp_device` and `tile.sync()` do not compile; `metal_audit.py`'s `sbar` check fails any
> `simdgroup_barrier`. Exchanges between lanes go through `simd_shuffle*` (or a threadgroup barrier in
> uniform control flow), and a device word that one lane overwrites is read only by that lane. The
> warp challenger (`WarpDuplex`) follows this since SB1. Applies to every later kernel item (W5 B*,
> PAR*, O*).

## 9. Hand-offs

- **Owner:** run the M2 pack (`m2pack/`, README) and send back `results-sb1-*.tar.gz`; also on an
  M1-class Mac if one is available. An "old" FAIL there confirms the fault for SP1; any "new" FAIL
  reopens SB1.
- **W5 B-items** (Groth16 MSM/NTT reuse from risc0): the risc0 `f402661b0` NTT already uses
  threadgroup barriers; anything copied must pass `sbar`, and the `__syncwarp`/`tile.sync()`
  spellings no longer compile.
- G-DET at the non-production settings for the warp challenger (a `metal_stress.rs` family, or the
  transcript tests on `build_variant.sh` libraries through a loader like the pack's) was not run.
- Disk: 37 → 31 GiB free during the builds (other agents); this item's only target dir is
  `deps/sp1-wt-SB1/target` (about 10 GB, in use, not stale), to be deleted at merge.
