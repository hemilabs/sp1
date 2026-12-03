# P1-PROF — CPU phase profile: one 134M-tier core shard and one compress step

Date: 2026-11-22 (runs 03:16–03:22 UTC 2026-11-23). Machine: Apple M5 Max, 18 CPU cores, 36 GiB, macOS 27.2.1.
Fork: `deps/sp1-metal` `c92de66` plus a timing-only patch (below), SDK 6.8.1 CPU prover. Every number here is
measured. The only derived values are means and percentages of measured values, and they are labelled as such.

Status: **pass.** Both profiles completed and verified inside the bound. All 8 requested phases have measured
seconds. Shard and compress spans never overlapped, so the numbers are not affected by contention.

## Method

- **Bench:** a copy of the P1-ZKOP/P0 bench at `~/zkminer/scratch/sp1/W0/P1-PROF/bench/`, with one change: a
  `core|compressed` mode argument. It is built `--offline --locked`, and the lockfile is unchanged apart from the
  package name, so no crate was added. ELF `~/zkminer/fixtures/sp1/elf/zkop-mix-sp1-guest` (sha256
  `6d9fda28…32bf91`). Input is 440 iterations, which is **7,024,485 cycles** and gives 4 core shards.
- **Settings** (echoed at the top of each log): `ELEMENT_THRESHOLD=134217728` (the CPU name of the 134M tier, see
  P1-ZKOP F1), `SP1_GPU_ELEMENT_THRESHOLD=134217728`, `TRACE_CHUNK_SLOTS=2`, `SP1_WORKER_NUM_CORE_WORKERS=1`,
  `SP1_WORKER_NUM_RECURSION_PROVER_WORKERS=1`, `RUST_LOG=info,sp1_prover=debug,sp1_hypercube=debug,slop_jagged=debug`.
- **Guard:** P1-ZKOP `fpguard.py` (process-group `phys_footprint` at 10 Hz, SIGKILL at 30 GiB), inside
  `gpu-run --huge --no-budget`, with memguard running. Measured peaks: 22.52 / 22.44 / 22.69 GiB (runs a, a2, b).
  Nothing was killed.
- **Spans.** SP1's own debug spans cover the top-level phases (`commit traces`, `logup gkr proof` with
  `generate`/`prove GKR circuit`, `zerocheck`, `prove evaluation claims` with `create jagged sumcheck poly`,
  `jagged evaluation proof`, `Dense PCS evaluation proof`). The sub-phases had no spans, so I added timing-only
  instrumentation in worktree `deps/sp1-wt-P1-PROF` (branch `sp1metal/P1-PROF`, **uncommitted**; diff saved as
  `~/zkminer/scratch/sp1/W0/P1-PROF/instrumentation.patch`, 4 files, +95/−18, no logic change, no Cargo.toml change, no `allow` attributes; `cargo check` of the two std-guard crates is clean, and rustfmt is not installed for the stable toolchain here, so the patch is not fmt-checked):
  - `slop-jagged`: a tracing span around `reduce_sumcheck_to_evaluation`, which is the jagged sumcheck.
  - `hypercube/prover/trace.rs`: tracing spans inside the rayon closures that generate the chip traces.
  - `slop-basefold-prover` and `slop-stacked` do not depend on `tracing`, and the rules forbid adding a dependency.
    Here a std-only drop guard prints `PROFSPAN <name> dur= end_unix=` when `SP1_PROF_PHASES` is set. It covers
    RS encode (DFT), Merkle commit, stacked interleave, stacked batch evaluations, basefold batch grind, basefold
    batch, the FRI commit phase, the FRI PoW grind and the FRI query openings.
- **Attribution:** `phases.py` assigns every phase interval to the `prove shard with data` interval (one shard
  STARK) that contains it, and labels each shard core, normalize or reduce from the parent span that contains it.
  `outside.py` lists the work inside a parent but outside the STARK. The tracing crate prints durations to 3
  significant digits (for example 13.5s), so containment uses a 0.1 s tolerance. The PROFSPAN values are exact.
- **Runs:** `a-core` and `a-core2` prove core only (`.core()`; a2 is the rebuild with the tracegen spans).
  `b-compress` proves compressed (`.compressed()`): 4 core shards, 4 normalize (lift) proofs and 1 reduce.
  Proof times: 40.020 s, 41.277 s and 66.802 s. All verified. Core shards and recursion proofs ran strictly in turn
  (overlap between shard STARKs: 0.000 s in all three runs).

## (a) One 134M-tier core shard (RISC-V, 133.45M / 133.44M cells, 2^27 variables)

Four samples of a full shard: shards 0 and 1 of run a2 and shards 0 and 2 of run b. Seconds measured per sample; the
mean and percentage columns are derived.

| Phase | a2 s0 | a2 s1 | b s0 | b s2 | mean | % of shard |
|---|---|---|---|---|---|---|
| **Shard STARK total** (`prove shard with data`) | 13.5 | 12.7 | 13.4 | 12.9 | 13.13 | 100 |
| Tracegen: `into_record` + `generate dependencies` + chip traces (rayon) | 0.055+0.016+0.029 | 0.049+0.014+0.024 | 0.051+0.018+0.033 | 0.051+0.017+0.023 | ≈0.10 | (outside STARK) |
| **Commit traces** | 2.15 | 2.05 | 2.16 | 2.11 | 2.12 | 16.1 |
| · stacked interleave | 0.138 | 0.109 | 0.146 | 0.109 | 0.126 | 1.0 |
| · RS encode (DFT/NTT, `Radix2DitParallel`) | 0.481 | 0.421 | 0.479 | 0.478 | 0.465 | 3.5 |
| · Merkle commit (Poseidon2 KB16) | 1.532 | 1.515 | 1.532 | 1.526 | 1.526 | 11.6 |
| **LogUp-GKR** | 6.93 | 6.38 | 6.81 | 6.48 | 6.65 | **50.7** |
| · generate GKR circuit | 0.827 | 0.779 | 0.865 | 0.753 | 0.806 | 6.1 |
| · prove GKR circuit (sumcheck rounds) | 6.03 | 5.53 | 5.87 | 5.66 | 5.77 | 44.0 |
| **Zerocheck** | 1.99 | 1.84 | 1.97 | 1.84 | 1.91 | 14.6 |
| **Evaluation claims** (`prove evaluation claims`) | 2.47 | 2.45 | 2.48 | 2.43 | 2.46 | 18.7 |
| · create jagged sumcheck poly | 0.516 | 0.513 | 0.516 | 0.514 | 0.515 | 3.9 |
| · **jagged sumcheck** | 0.808 | 0.808 | 0.810 | 0.792 | 0.804 | 6.1 |
| · **jagged eval** (`jagged evaluation proof`) | 0.198 | 0.166 | 0.198 | 0.165 | 0.182 | 1.4 |
| · **basefold/FRI** (`Dense PCS evaluation proof`) | 0.945 | 0.959 | 0.951 | 0.955 | 0.953 | 7.3 |
| ·· stacked batch evaluations | 0.072 | 0.080 | 0.071 | 0.072 | | |
| ·· basefold batch (RLC of MLEs and codewords) | 0.290 | 0.291 | 0.292 | 0.293 | | |
| ·· FRI commit phase (fold + Merkle per round) | 0.571 | 0.575 | 0.579 | 0.577 | 0.575 | 4.4 |
| ·· FRI query openings | 0.009 | 0.009 | 0.009 | 0.009 | | |
| **PoW** (batch grind + FRI grind) | 0.0026 | 0.0032 | 0.0004 | 0.0037 | ≤0.004 | <0.1 |

The parts add up: 2.15 + 6.93 + 1.99 + 2.47 = 13.54 s against a measured 13.5 s (a2 s0). The 110.4M-cell third
shard took 11.7 s and 11.6 s. The 9.05M-cell tail shard took 2.47 s and 2.48 s; its FRI commit phase is still
0.57 s, a fixed cost per shard. Per-shard tables for every shard: `logs/a-core2-phases.txt`,
`logs/b-compress-phases.txt` (and `a-core-phases.txt`, the first run, which agrees within 0.6 s per shard).

## (b) One compress step (recursion machine, 89,451,728 cells)

Run b, 4 normalize (lift) proofs and 1 reduce. Seconds measured; the mean and percentage columns are derived.

| Phase | norm 1 | norm 2 | norm 3 | norm 4 | mean | % of STARK | reduce |
|---|---|---|---|---|---|---|---|
| **Step wall** (parent span) | 5.262 | 5.296 | 5.348 | 5.216 | 5.28 | — | 4.517 |
| Recursion execute runtime | 0.020 | 0.020 | 0.019 | 0.012 | | | 0.019 |
| Tracegen (full, rayon) | 0.027 | 0.024 | 0.024 | 0.024 | | | 0.011 (main) |
| Preprocessed setup (`setup_from_preprocessed_data_and_traces`: interleave 0.025 + DFT 0.135 + Merkle 0.51) | 0.674 | 0.668 | 0.670 | 0.676 | 0.672 | — | none (fixed pk) |
| **Shard STARK total** | 4.54 | 4.58 | 4.62 | 4.49 | 4.56 | 100 | 4.48 |
| Commit traces | 0.894 | 0.895 | 0.892 | 0.919 | 0.900 | 19.7 | 0.887 |
| · DFT / Merkle | 0.174 / 0.681 | 0.181 / 0.675 | 0.181 / 0.675 | 0.204 / 0.677 | 0.185 / 0.677 | 4.1 / 14.9 | 0.172 / 0.676 |
| LogUp-GKR (gen + prove) | 1.57 (0.20+1.33) | 1.61 | 1.66 | 1.50 | 1.59 | 34.8 | 1.54 (0.21+1.30) |
| Zerocheck | 0.783 | 0.782 | 0.787 | 0.783 | 0.784 | 17.2 | 0.780 |
| Evaluation claims | 1.29 | 1.28 | 1.28 | 1.28 | 1.28 | 28.1 | 1.28 |
| · jagged poly / jagged sumcheck / jagged eval | 0.293 / 0.396 / 0.053 | 0.287 / 0.398 / 0.053 | 0.286 / 0.394 / 0.052 | 0.288 / 0.400 / 0.052 | | 6.3 / 8.7 / 1.2 | 0.290 / 0.396 / 0.052 |
| · basefold/FRI (dense PCS) | 0.545 | 0.542 | 0.542 | 0.542 | 0.543 | 11.9 | 0.536 |
| ·· FRI commit phase / basefold batch | 0.301 / 0.178 | 0.303 / 0.178 | 0.304 / 0.178 | 0.299 / 0.178 | | | 0.300 / 0.178 |
| PoW (both grinds) | 0.0089 | 0.0036 | 0.0027 | 0.0103 | | <0.3 | 0.0025 |

In normalize, about 0.67 s of each 5.3 s step is outside the STARK. It recommits the preprocessed trace of the
normalize program every time, through the `setup_and_prove_shard` path (DFT + Merkle 0.65 s). Reduce uses a fixed
pk and does not pay it. Details: `logs/b-compress-outside.txt`.

## Ranking for W2 risk and W6 (from the measured CPU shares above)

1. **LogUp-GKR: 50.7 % of a core shard, 34.8 % of a compress STARK.** It is the largest CPU phase in both. The
   CUDA 5090 profile puts zerocheck first on the GPU, so the CPU and GPU rankings differ. Do not carry CPU shares
   over as GPU estimates. For W2, the I-item for logup-GKR (device rounds, `round.cu` last-block reduction) carries
   the most CPU time to beat. It is also the first W6 target if Metal follows the CPU's proportions.
2. **Evaluation claims: 18.7 % / 28.1 %.** This is the jagged sumcheck (6.1 %), jagged poly build (3.9 %), basefold
   batch plus the FRI commit phase (6.6 %) and jagged eval (1.4 %). The FRI commit phase costs about 0.57 s per core
   shard even for a 9M-cell shard, so it does not scale with shard size. It favours fewer, fuller shards and a fused
   fold+hash kernel.
3. **Commit: 16.1 % / 19.7 %.** Merkle (Poseidon2) is 72 % of commit (1.53 of 2.12 s), and the DFT is only 22 %
   (0.47 s). For W1/W6, the Poseidon2 Merkle kernel matters about 3× more than the NTT. Counting the normalize
   preprocessed recommit and FRI-round hashing, Poseidon2 hashing appears in three places.
4. **Zerocheck: 14.6 % / 17.2 %.** It is smaller on the CPU than on CUDA. It is still the hard kernel family (the
   37-entry interpreter), so its W2 risk is about correctness and shape, not CPU time.
5. **Normalize preprocessed recommit: 0.67 s per normalize step** (13 % of a 5.3 s step). With
   `SP1_WORKER_USE_FIXED_PK` or a cached normalize pk this cost could go away. It is an O-item candidate, and only a
   config probe, not a kernel.
6. **Tracegen (CPU): about 0.10 s per 134M shard** (`into_record` 0.05, dependencies 0.015, chip traces 0.02–0.03 s)
   and 0.024 s per recursion step. On the CPU prover it is under 1 % of the shard. P1-EXEC owns throughput under GPU
   load. This profile does not show that CPU tracegen limits anything at CPU-STARK speeds.
7. **PoW: at most 3.7 ms per 134M core shard and 10.3 ms per recursion shard** (both grinds). It is negligible, and not a W6 target.

## Notes for later items

- One `.core()` proof of 7.02M cycles takes 40–41 s, and the same proof compressed takes 66.8 s. Compress (4
  normalize + 1 reduce, serialized) is about 25.6 s of wall. With one recursion worker nothing overlaps.
- The instrumentation patch is profiling-only and must **not** be merged. To reproduce, apply
  `instrumentation.patch` on `c92de66`, point the bench at the worktree, set `SP1_PROF_PHASES=1`, and run
  `run.sh <tag> 440 core|compressed`. The worktree `deps/sp1-wt-P1-PROF` holds only those uncommitted edits and no
  target dir. The gate agent may remove it (`git worktree remove --force`) and the branch `sp1metal/P1-PROF`.
- `CARGO_TARGET_DIR` (`~/zkminer/scratch/sp1/W0/P1-PROF/target`, 2.4 GB) was deleted. The logs, scripts (`run.sh`,
  `fpguard.py`, `phases.py`, `outside.py`) and phase tables are kept in `~/zkminer/scratch/sp1/W0/P1-PROF/`.
- Caveats: each profile is a single run per configuration, with 4 full-shard samples and 4+1 compress samples, not
  an interleaved A/B. The tracing-span values have 3 significant digits.

## Independent review (Wave 0 reviewer, 2026-11-22)

Every number above was checked against `logs/*.log` and the regenerated phase tables. Settings, cycles (7,024,485),
cell counts, prove times (40.020 / 41.277 / 66.802 s), verification, fpguard peaks and `time -l` peaks match the
logs. The patch in the worktree matches `instrumentation.patch` exactly (4 files, +95/−18, timing only), and the
target dir is gone.

**One correction.** The first `phases.py` attributed a phase to a shard when the phase lay within ±0.1 s of the
shard's interval. This pulled boundary PROFSPANs from the neighbouring shard into the wrong shard: the next
normalize's preprocessed interleave, the previous normalize's FRI PoW grind and FRI queries, and the reduce's
interleave. A phase's end timestamp is exact, so `phases.py` now requires a phase to end after the previous shard
STARK closed and no later than this shard closes. The v1 output is kept as `logs/*-phases.v1.txt`, and v1 of the
script as `phases_v1.py`. Corrected values, already applied in the tables above:
- b s0 interleave: 0.171 → 0.146.
- b s2: interleave 0.134 → 0.109, PoW 0.0124 → 0.0037, FRI queries 0.017 → 0.009.
- Mean interleave: 0.138 → 0.126.
- Core PoW: ≤0.013 → ≤0.004 s.
- Reduce PoW: 0.0126 → 0.0025.
- Not in the tables: normalize 3 and 4 interleave 0.044 / 0.077 → 0.036 / 0.039, tail shard PoW 0.0106 → 0.0080.

With the fix, interleave + DFT + Merkle no longer exceeds `commit traces` (b s0: 0.146 + 0.479 + 1.532 = 2.157 vs
2.16). The top-level phases, their shares and the ranking do not change.

**Scope notes.**
- "Tracegen" here is CPU tracegen (`into_record`, `generate dependencies`, and the rayon chip-trace closures). Its
  ~0.10 s per core shard is a sum of three measured spans.
- "One compress step" is reported as a normalize (lift) step and as the reduce step. Both are measured.
- The CUDA comparison in the ranking ("zerocheck first on GPU") cites the P0 survey `p0/arch.md` (from the 5090
  bench README). It was not measured here.
