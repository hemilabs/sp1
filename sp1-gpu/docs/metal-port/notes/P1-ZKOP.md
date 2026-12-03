# P1-ZKOP — bounded `zkop-mix` compressed CPU-prover run

Date: 2026-11-22 (runs 03:00–03:09 UTC 2026-11-23). Machine: Apple M5 Max, 18 CPU cores, 36 GiB
(hw.memsize 38,654,705,664), macOS 27.2.1. Fork: `deps/sp1-metal` at `c92de66` (zkminer/metal, clean
apart from untracked `notes/`). All numbers below are measured. The only derived values are ratios of
measured numbers, and each one is labelled as a ratio.

Status: **pass, with one settings deviation (finding F1).** The run with the exact settings in the item
text exceeded the 30 GiB bound and was killed (run 1). The run within the bound (run 2) adds
`ELEMENT_THRESHOLD=134217728`, which is the CPU prover's own name for the 134M tier.

## Inputs and provenance

- **ELF:** `zkop-mix-sp1-guest` from the zk-miner CI artifact `sp1-guests` (artifact id 14751200811, run
  45012929735, zk-miner commit `8fd3a88db746`, branch `max/usability`, built by CI with sp1up 6.0.1;
  `build-windows.yml` job `sp1-guests`). P1-ELF had not yet populated `~/zkminer/fixtures/sp1/elf`.
  sha256 `6d9fda283e91f4f16f8de3abad02298e971fd8d64ac5bf41c1a132316b32bf91`, 122,288 bytes. It is
  the real zkop-mix: at the scoring input of 3202 iterations it executes **50,007,139 cycles**, exactly
  `ZKOP_MIX_SP1_CYCLES` (`crates/zkminer-prover-protocol/src/types.rs:158`). It runs on the fork's SDK 6.8.1 CPU
  prover, and the compressed proof verifies. Kept at
  `~/zkminer/scratch/sp1/W0/P1-ZKOP/elf-dl/unz/` for P1-ELF to compare against.
- **Bench:** a copy of the P0 integration crate at `~/zkminer/scratch/sp1/W0/P1-ZKOP/bench/`. Changes:
  it loads the ELF at runtime, writes a `u32` input, and drops the `native-gnark` feature, so it adds
  no dependency. It times `client.prove(&pk, stdin).compressed().run()`, the call E9 times as
  `stark_secs`. Execution is inside the timer; client build (5.62 s) and key setup (0.79 s) are outside
  it, as in the worker. There was no 200-iteration warm-up proof: a CPU prover has no JIT or GPU warm
  state, and the run had to fit one 600 s foreground call.
- **Guard:** `fpguard.py`, which is P0 `guard.sh` upgraded to the PLAN §2.2 metric. The bench runs in its
  own process group, and the summed `phys_footprint` (`proc_pid_rusage`) of every process in the group
  is sampled at 10 Hz (measured cadence: mean 0.110 s, max 0.188 s, 4,069 samples). The guard
  SIGKILLs the group at ≥ 30 GiB. A ppid walk every 1 s checks for descendants outside the group
  (none were found). Everything ran inside `gpu-run --huge --no-budget` (exclusive lock), with
  memguard running. The kill path was self-tested (0.25 GiB limit → SIGKILL).

## Runs

| Run | Env (plus `SP1_WORKER_NUM_CORE_WORKERS=1 RUST_LOG=info,sp1_prover=debug`) | Result |
|---|---|---|
| 1 | `SP1_GPU_ELEMENT_THRESHOLD=134217728 TRACE_CHUNK_SLOTS=2` (as specified) | **Killed by the guard** at 32,252,535,672 B (30.04 GiB) group footprint, t+31.3 s (about 25 s into the proof). Already 29.25 GiB at t+16.6 s, before the first shard proof closed. |
| 2 | run 1 + `ELEMENT_THRESHOLD=134217728` | **Completed and verified** within the bound. All numbers below. |

Logs: `~/zkminer/scratch/sp1/W0/P1-ZKOP/logs/run{1,2}.log`, footprint series `run{1,2}-fp.csv`, span
tables `run2-spans.txt` and `run2-overlap.txt`. Scripts: `fpguard.py`, `spans.py`, `overlap.py`.

### F1 (finding): `SP1_GPU_ELEMENT_THRESHOLD` is a no-op on the CPU prover
Only `sp1-gpu/crates/prover_components/src/builder.rs:171` reads `SP1_GPU_ELEMENT_THRESHOLD`. Nothing
under `crates/` does. The CPU executor's shard threshold is `ELEMENT_THRESHOLD`
(`crates/core/executor/src/opts.rs:146`), which defaults to `(1<<28)+(1<<27)` = 402,653,184. Run 1 therefore
proved at the 402M default and passed 30 GiB. This also means the P0 "31.5M cycles … with
`SP1_GPU_ELEMENT_THRESHOLD=134217728 TRACE_CHUNK_SLOTS=2`: 148.5 s, 24.9 GB" row (PLAN §1, status
table) actually ran at the **402M** threshold: the variable had no effect, and `TRACE_CHUNK_SLOTS=2` plus
one worker did the limiting. Any later CPU-path reference at "the 134M tier" must set `ELEMENT_THRESHOLD`.

## BASELINES-SP1.md §0 — CPU reference: `zkop-mix` compressed (for the gate agent)

> **§0 CPU reference, `zkop-mix` compressed (P1-ZKOP, 2026-11-22, M5 Max 18C/36 GiB, macOS 27.2.1, fork
> `c92de66`, SDK 6.8.1 CPU prover).** ELF sha256 `6d9fda28…32bf91` (CI `sp1-guests` artifact, run
> 45012929735), input 3202 iterations = **50,007,139 cycles**. Settings: `ELEMENT_THRESHOLD=134217728`
> (CPU name of the 134M tier; `SP1_GPU_ELEMENT_THRESHOLD=134217728` also set but inert on CPU),
> `TRACE_CHUNK_SLOTS=2`, `SP1_WORKER_NUM_CORE_WORKERS=1`, other worker settings default (8 recursion
> prover workers). One run, not a median.
>
> | Quantity | Measured |
> |---|---|
> | `stark_secs` (`prove(..).compressed().run()`: execute + core + compress) | **441.398 s** (verify 0.01 s) |
> | Throughput = 50,007,139 / stark_secs | **113,293 c/s (0.113 M c/s)** |
> | Process wall / user / sys (`time -l`, includes client build 5.62 s, setup 0.79 s) | 448.66 s / 3,856.10 s / 1,287.04 s |
> | Peak group `phys_footprint`, 10 Hz sampled | **24,672,587,360 B (22.98 GiB)** at t+118.8 s |
> | Peak `phys_footprint`, kernel high-water mark of the bench process (`time -l`) | 24,731,159,992 B (23.03 GiB); max RSS 24,933,957,632 B |
> | Per-minute footprint max (GiB), min 0–7 | 21.74, 22.98, 22.89, 22.76, 22.28, 22.90, 22.95, 17.24 |
> | Shards (ProveShard tasks) | 22 |
> | Core shard STARK (`ProveShard:core prove with pk`) | 22 spans, sum 306.35 s, mean 13.93 s; serialized (union = sum) |
> | Normalize/lift (`ProveShard:normalize prove shard`) | 22 spans, sum 128.39 s, mean 5.84 s |
> | Compress reduce (`RecursionReduce`) | 7 spans, sum 42.79 s, mean 6.11 s |
> | Compress = normalize + reduce | sum 171.18 s; wall with ≥ 1 recursion span open 171.17 s |
> | Wall timeline (10 ms grid over 441.40 s) | core-only 268.46 s, recursion-only 133.27 s, both 37.89 s, neither 1.78 s |
> | Compress tail after the last core shard closes | 9.82 s (last core close at 431.58 s) |
> | Execution | standalone untraced execute of the same input 0.726 s. Inside the proof, the minimal-executor span (300.00 s) is back-pressured by proving, so it is not compute time, and execution is not a separable wall phase. |
>
> **Compress share of `stark_secs`** (ratios of the measured values above):
> - wall with any compress proving open: 171.17 / 441.40 = **38.8 %**;
> - compress not overlapped with core proving: 133.27 / 441.40 = 30.2 %;
> - serial tail only: 9.82 / 441.40 = 2.2 %.
>
> For comparison, core-STARK-open wall is 306.35 / 441.40 = 69.4 %. Of summed prover span time, compress
> is 171.18 / (306.35 + 171.18) = 35.8 %. The pipeline is close to serial: each roughly 14 s core
> shard is followed by its roughly 5.8 s normalize, with little overlap, because they share the CPU.
>
> Relative to the PLAN goal (about 18.5 s `stark_secs`, about 2.7 M c/s): this CPU reference is
> 441.398 / 18.5 = 23.9× slower (ratio, not a measurement). At the as-specified settings (402M CPU
> threshold) the CPU prover exceeds 30 GiB within 31 s and is killed (run 1).

## Notes for later items

- Footprint (about 23 GiB) is CPU-path memory and does not predict GPU-resident Metal memory (E8). It is
  recorded only as the CPU reference.
- Compress is about 39 % of `stark_secs` on CPU even for a 22-shard proof, which confirms that V4 (Metal
  compress) is on the scoring path (E9, R2). Normalize (lift) is 75 % of the compress time (128.39 of 171.18 s).
- `CARGO_TARGET_DIR` (`~/zkminer/scratch/sp1/W0/P1-ZKOP/target`) was deleted after the run. The ELF, logs and
  scripts are kept in the scratch folder (about 0.4 MB plus logs).

## Independent review (2026-11-22)

Checked against the logs in `~/zkminer/scratch/sp1/W0/P1-ZKOP/logs/`; no new proving run.

- Every number in the §0 block traces to a log: cycles, build/setup/execute and `prove_compressed=441.398s`,
  `scored_verify_ok` and the `time -l` block are in `run2.log`. The guard peak, sample count and stray list are
  on the `FPGUARD` line. Recomputing from `run2-fp.csv` gives the same peak (24,672,587,360 B at t+118.8 s,
  4,069 samples) and the same per-minute maxima. The span and overlap figures match `run2-spans.txt` and
  `run2-overlap.txt`. Run 1: the kill at 32,252,535,672 B at t+31.3 s and 29.25 GiB at t+16.6 s match
  `run1.log` and `run1-fp.csv`. `ZKOP_MIX_SP1_CYCLES = 50_007_139` is at `types.rs:158` (beta worktree).
- F1 confirmed in source. `ELEMENT_THRESHOLD` is read at `crates/core/executor/src/opts.rs:146`, and its default
  `(1<<28)+(1<<27)` is at `opts.rs:12`. `SP1_GPU_ELEMENT_THRESHOLD` is read only at
  `sp1-gpu/crates/prover_components/src/builder.rs:171`. The P0 REPORT row sets only `SP1_GPU_ELEMENT_THRESHOLD`.
- ELF blocker resolved. P1-ELF has since filled `~/zkminer/fixtures/sp1/elf`, and its `SHA256SUMS` lists
  `zkop-mix-sp1-guest` as `6d9fda28…32bf91`, the same hash as the ELF used here (same CI artifact 14751200811).
- Caveat: the environment of each run was not echoed into the logs. The settings in the Runs table come from the
  implementer's report. They are consistent with the logs: run 1 submitted 8 ProveShard tasks before the kill and
  went over 29 GiB within 17 s, while run 2 made 22 shards and peaked at 22.98 GiB. Later runs should print
  `env | grep -E 'THRESHOLD|SLOTS|WORKER'` into the log.
- Caveat: `SP1_WORKER_NUM_CORE_WORKERS=1` means one *core* worker, with the 8 recursion workers left at their
  default. That is the reading of "one worker" used here and it is stated above. This is one run, not a median.
