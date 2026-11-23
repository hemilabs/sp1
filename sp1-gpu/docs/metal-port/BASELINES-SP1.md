# SP1 Metal port: baselines

Assembled at the Wave 0 gate on 2026-11-22 from the item notes in `notes/`. Every figure below was measured
and is backed by a log named in its item note. Ratios, means and shares are derived from measured values and
are labelled as derived. When a note's independent review corrected a number, this file uses the corrected one.

Common setup for every section 0 run:
- Machine: Apple M5 Max, 18 CPU cores (6 Super + 12 Performance), 32 GPU cores, 36 GiB (hw.memsize
  38,654,705,664), macOS 27.2.1 (26B131).
- Fork: `deps/sp1-metal` `zkminer/metal` at `c92de66f7` (= `d20bbb645` plus the plan docs), using the SDK
  6.8.1 CPU prover.
- Runs took place 2026-11-23 03:00 to 03:45 UTC, which is the evening of 2026-11-22 local time.
- Memory guard: process-group `phys_footprint` sampled at 10 Hz by `fpguard.py`, with SIGKILL at 30 GiB.
  Heavy runs used `gpu-run --huge --no-budget`, and memguard was running.
- The machine was not quiet: other agents gave 1-minute load averages of 2.9 to 10.1 (P1-EXEC). Each case is
  a single run unless n is given.

**Important (P1-ZKOP finding F1).** The CPU prover ignores `SP1_GPU_ELEMENT_THRESHOLD`. Its shard threshold
is `ELEMENT_THRESHOLD`, which defaults to 402,653,184 (`crates/core/executor/src/opts.rs:12,146`). Every CPU
run here at "the 134M tier" sets `ELEMENT_THRESHOLD=134217728`.

---

## 0. CPU reference (Wave 0)

### 0.1 `zkop-mix` compressed, CPU prover (P1-ZKOP)

- ELF: `~/zkminer/fixtures/sp1/elf/zkop-mix-sp1-guest`, sha256 `6d9fda283e91f4f16f8de3abad02298e971fd8d64ac5bf41c1a132316b32bf91`.
- Input: 3202 iterations = **50,007,139 cycles** (= `ZKOP_MIX_SP1_CYCLES`).
- Settings: `ELEMENT_THRESHOLD=134217728`, `SP1_GPU_ELEMENT_THRESHOLD=134217728` (inert on the CPU prover),
  `TRACE_CHUNK_SLOTS=2`, `SP1_WORKER_NUM_CORE_WORKERS=1`, 8 recursion workers (the default).
- Timer: the bench times `prove(&pk, stdin).compressed().run()`, which is what `stark_secs` measures (E9).
  Setup is outside the timer. There was no warm-up proof, and this is one run, not a median.

| Quantity | Measured |
|---|---|
| `stark_secs` (execute + core + compress) | **441.398 s** (verify 0.01 s) |
| Throughput, derived as 50,007,139 / `stark_secs` | **113,293 c/s (0.113 M c/s)** |
| Process wall / user / sys (`time -l`) | 448.66 / 3,856.10 / 1,287.04 s (client build 5.62 s and setup 0.79 s are outside the timer) |
| Peak group `phys_footprint` (10 Hz, 4,069 samples) | **24,672,587,360 B (22.98 GiB)** at t+118.8 s |
| `time -l` peak footprint / max RSS | 24,731,159,992 B / 24,933,957,632 B |
| Shards (ProveShard tasks) | 22 |
| Core shard STARK | 22 spans, sum 306.35 s, mean 13.93 s; serialized |
| Normalize (lift) | 22 spans, sum 128.39 s, mean 5.84 s |
| RecursionReduce | 7 spans, sum 42.79 s, mean 6.11 s |
| Wall timeline | core only 268.46 s; compress only 133.27 s; both 37.89 s; neither 1.78 s; compress tail 9.82 s |
| Standalone untraced execute | 0.726 s |
| **Compress share of `stark_secs`** (derived) | 38.8 % (any compress open), 30.2 % (not overlapped with core), 2.2 % (tail only) |

Run with the item's settings as written (CPU threshold at its 402M default): the guard killed it at
32,252,535,672 B (30.04 GiB), t+31.3 s. It had already reached 29.25 GiB at t+16.6 s.

This footprint is CPU-path memory. It does not predict GPU-resident Metal memory (E8) and is recorded only as
the CPU reference.

### 0.2 Phase profile, CPU prover (P1-PROF)

- Settings: as in 0.1, plus `SP1_WORKER_NUM_RECURSION_PROVER_WORKERS=1`.
- Input: `zkop-mix` at 440 iterations = 7,024,485 cycles, which makes 4 core shards.
- Instrumentation: SP1 debug spans plus a timing-only patch, which is not merged
  (`scratch/sp1/W0/P1-PROF/instrumentation.patch`).
- Prove times: 40.020 s and 41.277 s (`.core()`), 66.802 s (`.compressed()`). All proofs verified.
- Peak group footprint: 22.52 / 22.44 / 22.69 GiB.
- Shard STARKs never overlapped (0.000 s overlap).

**Full 134M-tier core shard** (133.45M / 133.44M cells; 4 samples; seconds; mean and % derived):

| Phase | samples | mean | % of shard |
|---|---|---|---|
| Shard STARK total | 13.5, 12.7, 13.4, 12.9 | 13.13 | 100 |
| LogUp-GKR | 6.93, 6.38, 6.81, 6.48 | 6.65 | **50.7** |
| · generate GKR circuit / prove GKR circuit | | 0.806 / 5.77 | 6.1 / 44.0 |
| Evaluation claims | 2.47, 2.45, 2.48, 2.43 | 2.46 | 18.7 |
| · jagged poly / jagged sumcheck / jagged eval / dense PCS (basefold+FRI) | | 0.515 / 0.804 / 0.182 / 0.953 | 3.9 / 6.1 / 1.4 / 7.3 |
| ·· FRI commit phase | 0.571, 0.575, 0.579, 0.577 | 0.575 | 4.4 |
| Commit traces | 2.15, 2.05, 2.16, 2.11 | 2.12 | 16.1 |
| · Merkle (Poseidon2 KB16) / RS encode (DFT) / stacked interleave | | 1.526 / 0.465 / 0.126 | 11.6 / 3.5 / 1.0 |
| Zerocheck | 1.99, 1.84, 1.97, 1.84 | 1.91 | 14.6 |
| PoW (both grinds) | 0.0026, 0.0032, 0.0004, 0.0037 | ≤ 0.004 | < 0.1 |
| CPU tracegen (into_record + deps + chip traces; outside the STARK) | | ≈ 0.10 | — |

Other shards: the 110.4M-cell shard took 11.7 / 11.6 s, and the 9.05M-cell tail shard took 2.47 / 2.48 s.
The tail shard's FRI commit phase was still 0.57 s, so that phase is a fixed cost per shard.

**Compress step** (recursion machine, 89,451,728 cells; 4 normalize samples + 1 reduce):

| Phase | normalize mean | % of STARK | reduce |
|---|---|---|---|
| Step wall | 5.28 | — | 4.517 |
| Preprocessed recommit, outside the STARK (normalize only) | 0.672 | — | none |
| Shard STARK total | 4.56 | 100 | 4.48 |
| LogUp-GKR | 1.59 | 34.8 | 1.54 |
| Evaluation claims | 1.28 | 28.1 | 1.28 |
| Commit traces | 0.900 | 19.7 | 0.887 |
| Zerocheck | 0.784 | 17.2 | 0.780 |
| PoW | 0.0027–0.0103 | < 0.3 | 0.0025 |

Ranking from CPU shares: LogUp-GKR > evaluation claims > commit (Merkle is 72 % of commit) > zerocheck.
CPU shares are not GPU estimates. The CUDA 5090 profile ranks zerocheck first, but that comes from the P0
survey and was not measured here.

### 0.3 Executor and CPU tracegen throughput (P1-EXEC)

- Bench: a replay of the fork's CPU half of the GPU core-shard path. It is not the sp1-gpu server.
- Input: `zkop-mix`, 50,007,139 cycles. Shard size 2^24, with `global_dependencies_opt` on.
- T = rayon threads; K = record workers (K=3 is the server default on 18 cores).
- "Global on host" (`m134g`) is the Metal case until G0/PAR1.
- Load stand-in: N threads of a pure-ALU spin loop. It creates no memory-bandwidth contention.

**Executor** (single-threaded; M c/s, 3 reps):

| Load | untraced | traced, cycle cut |
|---|---|---|
| none | 234.1 / 280.1 / 278.5 | 270.5 / 270.5 / 271.5 |
| 4 busy cores | 246.8 / 257.9 / 258.1 | 245.5–248.8 |
| 8 busy cores | 239.4–247.2 | 213.8–226.7 |
| 14 busy cores | 229.9–231.5 | 201.4–209.3 |

Serial splicing: 0.288–0.300 s unloaded (167–174 M c/s). With 8 busy cores it took 0.333–0.343 s
(146–150 M c/s). Executor peak footprint was 0.09 GiB.

**CPU tracegen, 134M tier, Global on host** (median M c/s; n=3 except the 4-busy column, n=1):

| T | K=1 none | K=1 4 busy | K=1 8 busy | K=3 none | K=3 8 busy |
|---|---|---|---|---|---|
| 1 | 12.4 | 11.4 | **10.3** (min 10.2) | 13.9 | 11.8 |
| 4 | 28.0 | 25.9 | 24.3 | 38.8 | 33.6 |
| 8 | 35.6 | 32.9 | 30.9 | 55.1 | 49.2 |
| 18 | 41.4 | 37.5 | 33.8 | 70.5 | 57.0 |

- Global excluded (the CUDA case): K=1 T=1 26.2 M c/s and K=3 T=18 112.5 M c/s unloaded. With 8 busy cores,
  21.4 and 95.5 M c/s.
- 402M tier, Global on host: K=1 T=1 17.8 and K=3 T=18 70.1 M c/s unloaded. With 8 busy cores, 14.6 and
  60.3 M c/s.
- Rep-to-rep spread was ≤ 3.1 %.
- Per full 134M shard (132.5M cells, 2.49M events), Global on host, K=1: trace_chunk 0.0297 s and host
  tracegen 0.1570 s at T=1 (total 0.188 s), or 0.0249 s at T=18 (total 0.056 s).
- Per full 402M shard: total 0.379 s (T=1) / 0.132 s (T=18).
- Peak footprint: 1.16–1.26 GiB (134M, K=1), 3.23–3.41 GiB (134M, K=3), 9.48–9.85 GiB (402M, K=3).
- Other guests at T=18, K=1 / K=3 (M c/s): ecdsa-verify 37.1 / 48.7, bigint-mul 52.3 / 75.1, memory-merkle
  38.9 / 50.8, chacha-mix 56.3 / 101.5, sha256-chain 58.6 / 133.9.

**Verdict:** CPU tracegen can feed 2.7 M c/s. The slowest measured case still ran at 3.8× the target. PAR3's
condition for a Metal-default GPU ALU tracegen is not met. O1 must confirm this inside the real server.

### 0.4 Guest ELFs (P1-ELF)

- Source: CI artifact `sp1-guests` (id 14751200811, run 45012929735, zk-miner `8fd3a88`, sp1up 6.0.1, guest
  lib `sp1-zkvm` 6.8.1). The artifact expires 2026-11-29; `restore.sh` then needs a new run id.
- Fixtures: `~/zkminer/fixtures/sp1/elf/` with `SHA256SUMS`, `PROVENANCE.md` and `restore.sh`.
  `shasum -c` passed for all 7 at the gate.
- Instruction counts from the pinned SDK's CPU executor:

| Guest (input) | instructions |
|---|---|
| zkop-mix (3202) | 50,007,139 |
| zkop-mix (200) | 3,289,451 |
| fibonacci (1000) | 9,966 |
| sha256-chain (50000) | 212,554,963 |
| ecdsa-verify (10) | 16,121,603 |
| bigint-mul (100) | 16,641,881 |
| memory-merkle (1024) | 13,562,437 |
| chacha-mix (20000) | 32,484,958 |

### 0.5 Build spike (P1-BUILD)

- Setup: aarch64-apple-darwin, rustc 1.97.1, with the stub `metal_backend`. The stub is not merged; it is in
  `deps/sp1-wt-P1-BUILD`.
- `cargo check -p sp1-gpu-server`:
  - fails without Go (53.3 s, fresh target);
  - passes with Go 1.26.11, with 0 errors (18.9 s incremental).
- `cargo build` (debug): link fails after 58.1 s on 193 undefined symbols: 32 runtime functions, 4 extern
  statics, 7 entry points and 150 getters.
- 36 `ld` deployment-target warnings.
- Peak cargo RSS: 1.48 GB.

## 1. Probe pack per chip (P1-M14)

Pack: `~/zkminer/fixtures/sp1/probe-pack.tgz` (68,874 B, sha256 `85ddc155…5d068`). The binaries are minos
26.0 and the metallibs are `air64_v28-apple-macosx26.0.0`. The table fills in from the owner's results files.

| Chip | macOS | RS-SET | PTR-RES | PTR-HEAP | LB-TICKET (×3) | LB-LAST | INTERP/IEXT | ORD | Residency default | Look-back default |
|---|---|---|---|---|---|---|---|---|---|---|
| M5 Max (32c) | 27.2.1 | ACCEPT | ACCEPT | ACCEPT | ACCEPT | ACCEPT | ACCEPT | ACCEPT | residency set | ticketed |
| M1 / M2 / M3 / M4 (owner) | 26.x / 27.x | pending | pending | pending | pending | pending | pending | pending | pending | pending |

M5 Max reference (run3.log): 17 of 17 required checks ACCEPT, with OVERALL ACCEPT. The key values:
- LB-TICKET average GPU time 418.3 / 6560.2 / 26402.3 µs at 1K / 16K / 64K threadgroups;
- LB-LAST: 0 wrong sums in 2000 reps;
- all 4 controls failed as intended.

## 2. RISC Zero kit deployment target (P1-R0MIN)

PASS. The kit's `zkminer-prove-risc0-metal` embeds 531 AIR triples, all `air64_v28-apple-macosx26.0.0`. Its
`LC_BUILD_VERSION` is minos 26.0 / sdk 27.2 (`notes/P1-R0MIN.md`).
