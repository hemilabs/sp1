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

---

## Wave 1 (2026-11-22 to 2026-11-23)

These figures were assembled at the Wave 1 gate on 2026-11-23. Each comes from a merged W1 item note, from
a W1 reviewer log (the path is given), or from a run at this gate (`scratch/sp1/W1/GATE/`).

Setup:
- Machine: the M5 Max listed in §0.
- Tree: `zkminer/metal` at `a38e4d295`, built in release unless a row says otherwise.
- Process rules: every run was under `gpu-run` with memguard running.
- Load: the machine was **not quiet**. Other agents' light GPU jobs ran alongside most item and review runs.
  None of these numbers is A/B-grade (PLAN §7 G-PERF). Each is a range over the runs given, not a median of
  a controlled set.

**What is not measured yet.** H1c (the launch path) did not merge, so no SP1 kernel runs through the
production launcher. The kernel items K1 and X1–X5 also did not merge. There are therefore **no** figures
yet for:
- Poseidon2 KB16 perms/s (X1);
- Poseidon2 BN254 or PoW (X2);
- NTT GB/s (X3);
- Merkle commit (X4);
- challenger throughput (X5);
- dispatch cost through `cuda_launch_kernel` (H1c).

The dispatch figures in W1.1 come from harnesses that drive metal-rs directly.

**Update at the W1b gate (2026-11-23).** H1b, H1c, K1, X1–X5, T3 and T2′ merged in the W1b continuation.
Their figures are in W1.8–W1.14 below; the list above records the state at the first gate.

### W1.1 Dispatch and command-buffer cost (raw metal-rs harnesses)

| Quantity | Measured | Source, date |
|---|---|---|
| Encode one dispatch (set PSO + 1 buffer + 2 `setBytes` + dispatch), 10,000 in one encoder | 213 ns each | H1d review, `scratch/sp1/W1/H1d/review-perf-r1/run1.log`, 2026-11-22 |
| 1 dispatch per command buffer, commit + `waitUntilCompleted`, 200 times | 165.8 µs each | same log |
| Encode one tiny dispatch (`setBytes` + 1×256 dispatch), 2,000 per encoder, residency set or heap mode, `use_resident` none or once per encoder | 0.106–0.138 µs | H1e review, `scratch/sp1/W1/H1e/review-perf-r2/run-r1harness.log`, 2026-11-23 |
| Same, with `use_resident` before every dispatch (heap mode) | 0.296–0.306 µs | same log |
| Encode + GPU run per tiny dispatch, 2,000 in one command buffer, once per encoder (steady runs) | 1.01–1.09 µs | same log |
| `PsoCache::get` cache hit / `cached()` (1 thread) | 18 ns / 12 ns | H1d review, `review-perf-r1/run1.log` |
| `PsoCache::get` with 8 threads contending | 96 ns of wall time per call overall (about 0.77 µs per call per thread) | same log |

Derived: one sync round trip (about 166 µs) costs as much as encoding about 780 dispatches. This is the
case for H1c's batching. Do not use flush-per-launch.

### W1.2 PSO creation and archives

| Quantity | Measured | Source |
|---|---|---|
| Smoke PSO (`sp1_h0_smoke`), first run / warm OS shader cache | 1.42 ms / 0.56 ms | `notes/H1d.md` G-PERF, 2026-11-22 |
| Pipeline create, median of 15: no archive / archive hit / archive miss (fail-on-miss try, then compile) | 16.3 / 16.6 / 34.1 µs | H1d review, `review-perf-r1/run1.log` |
| `PsoCache::new` with / without an archive | 170 µs / 2 µs | same |
| Prewarm, 1 kernel | 49 µs | same |
| Archive build (`metal_aot/build_archive.py`, 1 kernel, 7,536 B) / PSO from the archive | 1.4 s / 225 µs | `notes/T1.md`, 2026-11-22 |
| Static threadgroup memory of 33,792 B | Metal refuses the pipeline at creation | `notes/T1.md` (the dynamic + static case stays H1c's launch check) |

The archive's benefit cannot be seen with one 3.8 KB kernel and a warm OS cache. O8 and ZS9 must measure it
again with the real kernel count.

### W1.3 Allocator and pool (H1a, release)

| Quantity | Measured | Source |
|---|---|---|
| Cached 64 KiB alloc + free cycle, 1 thread (mean of 10,000) | 90–152 ns | `notes/H1a.md`, 2026-11-22 |
| Same, 8 threads on the global mutex | 2.08–3.70 µs per cycle per thread. Overall throughput was 2.16–3.84 M cycles/s, against 6.7–7.6 M with 1 thread | H1a review r2, `scratch/sp1/W1/H1a/review-perf-r2/run.log`, `run2.log` |
| Fresh 4 KiB / 1 MiB / 8 MiB buffer, steady state (median) | 1.4–3.0 / 3.5–8.2 / 2.5–4.3 µs | `notes/H1a.md` |
| First fresh 4 KiB buffer of a process | 27–206 µs (runs 2–5: 27–44 µs) | same |
| Fresh 256 MiB: allocation call, first of the process (includes device creation and the budget query) | 8.3–23.1 ms | same |
| Fresh 256 MiB: first CPU touch | 10.4–26.2 ms, about 42–50 ms/GiB in runs 2–5 | same |
| Reused 256 MiB block: allocation call / same touch | 1.4–6.2 µs / 112–304 µs | same |
| `currentAllocatedSize` query | about 2 ns | H1a review |
| Default budget with no environment variable | `recommendedMaxWorkingSetSize` = 30,150,672,384 B (28.08 GiB) | V1′ gate run (`scratch/sp1/W1/GATE/v1p-metal_sizing-*.log`) |

Pool behaviour, from the tests that passed at this gate (`sys-tests.log`):
- freed blocks are reused in stream order;
- a new block reuses a larger cached block before anything is evicted;
- pressure reuse is bounded to 4× the request, for requests of 16 MiB or more;
- Metal refusals drain the cache and retry once;
- the budget refuses early without allocating.

There is no cross-stream pool-reuse test yet, because it needs H1b.

### W1.4 Residency (H1e, release)

| Quantity | Measured | Source |
|---|---|---|
| Set commit of 2,000 adds, live attached queue (the production case) | 3,488–4,651 µs (item, 15 commits); 4,411–6,229 µs (reviewer, 5 processes, 15 commits) | `notes/H1e.md`; `scratch/sp1/W1/H1e/review-tests-r2/det-metal_residency-*.log`, 2026-11-23 |
| Set commit of 2,000 adds, no queue has run work | 66–106 µs (item); 72–128 µs (reviewer) | same |
| Set commit of 1 add, live queue | 20–53 µs (item and reviewer together) | same |
| Fresh 64 KiB block including `addAllocation:` | 2.33–4.63 µs, of which 0.06–0.11 µs is the add | `notes/H1e.md` |
| `release_cached` of 2,000 blocks | 2.4–4.3 ms | same |
| `commit_if_changed` with nothing changed | 32 ns mean idle; 45–46 ns mean contended (worst outliers up to 70 µs, probably preemption) | same; review r2 |
| `use_resident` with 100 heaps | 0.40–0.46 µs per call | same |
| Heap mode, device scope: refused allocation with 6,000 cached blocks | median 148.6 µs, against 23.2 µs in set mode | H1e review r2, R7 |

### W1.5 Field arithmetic (F1, F2)

| Quantity | Measured | Source |
|---|---|---|
| KoalaBear multiply, 32-bit Montgomery (the shipped form), 2^20 threads with chained multiplies, best of 5 | 581.8 G mul/s (run 2); 511.2 (run 1) | `notes/F1.md` G-PERF, 2026-11-22 |
| KoalaBear multiply, 64-bit Montgomery (the p3/CUDA-portable form) | 428.5 G mul/s (run 2); 431.6 (run 1) | same |
| Ext4 multiply | 49.7 G mul/s (run 2); 42.3 (run 1) | same |
| Conformance suite `metal_fields`, at this gate (about 10^6 elements per op, includes the throughput test) | 22/22 passed in 4.77 s | `scratch/sp1/W1/GATE/sys-tests.log` |
| Septic / BN254 stress kernels, n = 2^20 | GPU time is indicative only (not G-PERF), see `notes/F2.md`; X2 and PAR2 measure the real kernels | `notes/F2.md` |

The F1 merge run reported 601.3 G mul/s while another GPU job was running. Do not use that figure.

### W1.6 Sizing (V1′), measured at this gate

| Quantity | Measured | Source |
|---|---|---|
| Tier chosen for the default budget (28.08 GiB) | "32-48 GB": core threshold 268,435,456, 2 trace buffers, 3 record turns (18 cores, tier cap 3) | `scratch/sp1/W1/GATE/v1p-metal_sizing-*.log` (`gpu-run --light`) |
| Start-up trace buffers, 32-48 GB tier | **3,238,002,688 B (3.02 GiB)** measured, equal to the prediction; 3,372,220,416 B (3.14 GiB) including the shrink setup's buffer | `scratch/sp1/W1/GATE/v1p-startup.log` (exclusive `gpu-run`) |
| Start-up trace buffers, 24 GB tier | 1,082,130,432 B (1.01 GiB); 1,216,348,160 B (1.13 GiB) including the shrink buffer | same |
| CUDA sizing on this Mac | 10,526,381,376 B (9.80 GiB). This was computed by the test from CUDA's rule, not allocated | same |
| 16 GB simulated budget (11,489,037,516 B = 10.69 GiB) | clean refusal: "below the SP1 Metal prover's minimum of 14.00 GiB" | `v1p-metal_sizing-*.log` |
| `host_memory::available()` at the default budget | 28,003,123,200 B (26.08 GiB) | same |

### W1.7 Determinism and IR gates (T1)

| Quantity | Measured | Source |
|---|---|---|
| `run_stress.sh` 1,000 reps at O2: smoke plus 4 F1 field kernels | 0/1000 diffs; positive control 999/1000 differ | `notes/T1.md`, 2026-11-22 |
| 100 reps at all six settings | 0 diffs; wall time 3 min 37 s | same |
| R17 defect (`control r17-repro`) | present at O2 and auto-O2 (1000/1000 wrong), not seen at O0, Oz, auto-O0 or auto-Oz | same |
| `make metal-gates` (static) at this gate | 23/23 PASS, 18 TUs, 14 loop sites (all reviewed) | `scratch/sp1/W1/GATE/metal-gates.log` |

### W1b gate: setup of W1.8–W1.14

Assembled at the W1b gate on 2026-11-23 on `zkminer/metal` at `726d0fe9e` (docs-only commits after it), release
builds, `CARGO_TARGET_DIR=target-merge`. A row marked **gate** was run at this gate (logs in
`scratch/sp1/W1/GATE-W1b/`), under exclusive `gpu-run` with memguard running, load average 3.2–3.5 (other
agents idle, but the machine was not checked as quiet, so none of these is A/B-grade either). Other rows are
copied from the item note or review log named.

### W1.8 Launch, copy and sync through the production path (H1c)

| Quantity | Measured | Source |
|---|---|---|
| Host cost to encode one `cuda_launch_kernel` (10,000 launches of `h1c_add` n=64, median of 7) | **0.263 µs** (min 0.237, max 0.298) | **gate**, `perf-launch.log` |
| Same, including GPU execution and the final sync, per launch | 0.865 µs | **gate** |
| Staged H2D from pageable memory, host cost: 64 B / 4 KiB / 64 KiB / 1 MiB | 5.50 / 5.04 / 13.42 / 59.71 µs | **gate** |
| Readback (D2H into pageable memory) right after one launch: 64 B / 4 KiB / 64 KiB / 1 MiB | 147.7 / 150.6 / 130.1 / 143.2 µs | **gate** |
| `cuda_stream_synchronize` of an idle stream | 0.04 µs | **gate** |
| Same, before H1c's fix round (load average about 4) | encode 0.303–0.317 µs; with GPU 0.871–0.875 µs | `notes/H1c.md` |
| `SP1_METAL_PROFILE=1`, 8 threads × 40,000 launches, one stream each | 408–457 ns per launch, against 150–152 ns with the profile off (global `STAGES` mutex) | H1c review, `scratch/sp1/W1/H1c/review-perf-r2/ab2.log`, `ab4.log` |
| Pageable H2D staging held on a blocked stream | peak 3,072 MiB (48 in-flight × 64 MiB), outside the allocator budget | H1c review, `review-perf-r2/ab3.log` |
| `Event::query` / `Stream::query` on a completed event while 8 streams have work in flight | 0.183–0.208 µs (0.026–0.034 µs before `check_faults` was added) | H1c review, `ab2.log` |

Derived: one readback (about 145 µs) costs as much as encoding about 550 launches. This confirms E-W1-6 on the
production path.

### W1.9 Streams, events, callbacks and pool reuse (H1b)

| Quantity | Measured | Source |
|---|---|---|
| Tiny command buffer, one dispatch each, with the `MTLEvent` order wait / without | 15.32–15.46 µs / 15.35–15.52 µs per command buffer | `notes/H1b.md` (fix round 1) |
| Same with the cross-stream wait on the shared timeline event (round 0, rejected) | 142.6–143.8 µs | `notes/H1b.md` |
| H2D aux pattern (2 command buffers per iteration) | 38.9–39.1 µs per iteration | same |
| `TaskScope` shape (8 tiny dispatches, main→aux event, blit, aux→main event, consumer; a callback future every 10th), 1,000 iterations | 49.4–49.7 ms (per-stream queues) | same |
| Two streams × 40 independent slow dispatches / the same 80 on one stream | 41.9 ms / 83.5–83.7 ms (two streams overlap fully with per-stream queues) | same |
| Tiny dispatch + host callback round trip | 136.6–137.0 µs | same |
| `cuda_stream_destroy` with 1 tiny dispatch open / idle / never used | 1,714 µs / 197.5 µs / 17 µs (first command buffer on a new queue dominates: first sync 1,925 µs) | H1b review, `scratch/sp1/W1/H1b/review-perf-r2/fr5/logs/review1.log` |
| Host memory per live stream with open work | about 81 KiB (128 streams), about 160 KiB (512–1,024 streams) | `notes/H1b.md` PARITY "Many streams" (round-4 perf review) |
| Synchronous `cuda_free` vs number of live idle streams: 0 / 64 / 256 / 1,024 | 0.09 / 2.32 / 6.91 / 27.56 µs per free | H1b review, `review1.log` |

Pool behaviour (tests green at this gate, `sys-tests.log`): freed blocks are reused in stream order;
`pool_reuse_across_streams_is_ordered` and `reuse_on_the_default_stream_is_ordered` pass;
`free_live_blocks` (CUDA's test, 2 × 1 GiB) passes under exclusive `gpu-run` (`free-live-blocks.log`).
Measured cost of cross-stream reuse (H1b review, `review1.log`, `review2.log`, 7 reps, medians):

| Case (freer queues k unrelated 1 ms dispatches after the free; taker writes the block and syncs) | k = 0 | k = 5 | k = 20 |
|---|---|---|---|
| Merged tree (order taken at take time) | about 1.7 ms | 8.91 ms | 28.44 ms |
| Fresh block | about 1.7 ms | 3.48 ms | 3.48 ms |
| Order taken at free time (reviewer's variant) | about 1.7 ms | 3.42 ms | 3.51 ms |

Host cost of `cuda_malloc_async` reusing a block freed on the same stream / another stream with open work:
0.08–0.12 µs / 16.9–17.1 µs (each cross-stream take commits the freer's open command buffer). PARITY §2 row.

### W1.10 Poseidon2 and Merkle (X1, X2, X4)

| Quantity | Measured | Source |
|---|---|---|
| Poseidon2 KB16 permutation alone (2^20 threads × 64 perms in registers, best of 10) | 67,108,864 perms in 95.111 ms = **0.706 G perms/s** (X1: 94.389 ms, 0.711 G perms/s) | **gate**, `perf-x1.log`; `notes/X1.md` |
| KoalaBear commit 64 × 2^22 through the getters (best of the last 10 of 20, wall incl. sync) | **55.08 ms**, 0.685 G perms/s, 19.5 GB/s of trace | **gate**, `perf-x1.log` |
| Upstream `bench_commit_koala_bear_16` (real prover, 64 × 2^22) | 55.07–55.10 ms | `notes/X1.md`, `notes/X4.md` |
| Device `currentAllocatedSize` after the 64 × 2^22 commits | 1,410,514,944 B (1 GiB trace + 256 MiB tree + pool) | **gate**, `perf-x1.log` |
| Merkle top layers (`compress_batched_small`, serial in one threadgroup): latency floor per commit | about 0.23 ms (h = 8), 0.34 ms (h = 14) | X1 review, `scratch/sp1/W1/X1/review-perf-r1/review1.log` |
| KoalaBear 64 × 2^22: 124 query paths (bottom levels rehashed) plus openings | 1.10 ms | `notes/X4.md` |
| Upstream `bench_commit_bn254` (64 × 2^20) | 301.2–301.5 ms (about 17 M BN254 perms/s) | `notes/X2.md`, `notes/X4.md` |
| BN254 64 × 2^20 split: leaf hash / compression | 229.5 ms (18.3 M perms/s) / 71.6 ms (14.6 M perms/s) | X2 review, `scratch/sp1/W1/X2/review-perf-r1/merkle-split.log` |
| BN254 64 × 2^20: 124 query paths plus openings | 16.73 ms | `notes/X4.md` |
| First BN254 `CudaTcsProver::new()` on a cold OS shader cache (builds all Merkle PSOs) / warm | 17,013.6 ms / 0.9 ms | X4 review, `scratch/sp1/W1/X4/review-perf-r1/run1.log`, `run2.log` |

### W1.11 Proof-of-work grinding (X2)

| Quantity | Measured | Source |
|---|---|---|
| Duplex KB grind kernel throughput, first wins, 2^20 threads | 688–698 M perms/s | X2 review, `scratch/sp1/W1/X2/review-perf-r1/grind-throughput.log` |
| MultiField32 (BN254) grind kernel throughput, first wins | 16.4–18.5 M perms/s | same |
| Grind latency over 40 seeds, min / median / mean / max: duplex KB bits 20 | 0.28 / 1.98 / 1.90 / 7.09 ms | X2 review, `grind-dist.log` |
| Same, MultiField32 bits 16 / bits 20 | 3.32 / 6.06 / 6.76 / 28.1 ms; 3.71 / 62.2 / 71.7 / 304 ms | same |
| Deterministic mode, MultiField32 bits 16 / bits 20 | 6.82 / 11.7 / 12.5 / 37.1 ms; 7.21 / 96.0 / 107 / 314 ms | same |

Use the medians, not the note's best-of-20 figures (grind cost is geometric). E-W0-13: PoW is at most 10 ms per
shard on the CPU; not a W6 target.

### W1.12 NTT / coset DFT (X3)

`bench_coset_dft` at this gate (**gate**, `perf-x3.log`), best of the run; GB/s of output (in + out in brackets):

| Columns × lg n → lg N | Bit-reversed (the prover's order) | Natural order |
|---|---|---|
| 64 × 21 → 22 (the encoder's shape) | **22.61 ms, 47.5 GB/s** (71.2) | 94.32 ms, 11.4 GB/s |
| 16 × 22 → 23 | 12.98 ms, 41.4 GB/s (62.1) | 49.16 ms, 10.9 GB/s |
| 256 × 16 → 17 | 1.667 ms, 80.5 GB/s (120.7) | 2.590 ms, 51.8 GB/s |
| 512 × 12 → 13 | 0.277 ms, 60.5 GB/s (90.8) | 0.382 ms, 44.0 GB/s |
| 32 × 20 → 22 (blowup 4) | 11.12 ms, 48.3 GB/s (60.4) | 46.43 ms, 11.6 GB/s |
| 1 × 23 → 24 | 1.732 ms, 38.7 GB/s (58.1) | 5.701 ms, 11.8 GB/s |

Also: the basefold encoder's own `bench_batch_coset_dft` (64 × 2^21 → 2^22 through `TaskScope`) 22.61 ms
(`notes/X3.md`). One-time init on a cold shader cache: 14 NTT PSOs 206 ms plus CPU tables 32–34 ms (about
616 ms for the first `sppark_init` of a fresh binary); 1.5 ms PSO work once the OS cache is warm (X3 review,
`rp_init_cost`, `rp_init_breakdown`).

### W1.13 Basic kernels (K1) and the challenger (X5)

K1 kernels, release, exclusive `gpu-run` (K1 review, `scratch/sp1/W1/K1/review-perf-r1/run1.log`; the
256 MiB blit copy on the same run: 1.591 ms):

| Kernel and shape | Time | GB/s |
|---|---|---|
| `add_koala_bear_kernel` 2^26 / `add_assign_koala_bear_kernel` 2^26 | 2.179 / 1.452 ms | 369.6 / 369.7 |
| Tiled transposes (u32, KB, ext; 8192² or 4096²) | 1.460–1.474 ms | 364–368 |
| Digest transpose 4096 × 2048 rows | 2.190 ms | 245.2 |
| `koala_bear_sum_partial_block_reduce` 2^26 / ext 2^24 | 0.726 / 0.713 ms | 369.9 / 376.6 |
| `koala_bear_sum_block_reduce` 2^26 with 65,536 blocks (CAS on one word; off the prover's path) | 140.1 ms | 1.9 |
| `partial_lagrange_tiled` ext dim 24 / naive | 0.877 / 9.762 ms | 306.2 / 27.5 |
| `mle_fold` base 2^26 → 2^25 / ext 2^24 → 2^23 | 1.095 / 1.098 ms | 367.6 / 366.8 |
| `fix_last_variable` felt-ext h 2^25−1 | 1.248 ms | 322.7 |

K1 memory: `largest_tier` peak 3,222,286,336 B (3.00 GiB) GPU-resident (`notes/K1.md`).

X5 challenger, one threadgroup, median of 9 (X5 review, `scratch/sp1/W1/X5/review-perf-r2/rt-1.log`,
`rt-2.log`): steady state per round warp 27.7–27.8 µs, duplex 55.2–55.4 µs, MultiField32 989–992 µs; one round
per launch (the live pattern): warp 183.5–186.1 µs, duplex 363.4–363.6 µs. Cold PSO of the live MultiField32
round with one call site 2.89–2.94 s, against 34.0–34.3 s for CUDA's four-call shape (`notes/X5.md`).

### W1.14 CPU reference of the T2′ fixtures (gate run)

`t2p.sh cpu fib|zkop` with `T2P_DET=1`, `gpu-run --huge`, threshold 2^27 on both paths (**gate**,
`scratch/sp1/W1/GATE-W1b/t2p/`):

| Fixture | Setup | Prove (2 runs) | Replay | Events | Peak RSS |
|---|---|---|---|---|---|
| fib (2^20 cycles) | 0.41–0.43 s | 9.02–9.04 s | 0.25 s | 43,037 | 6.63 GiB |
| zkop-mix shard 0 | 0.41–0.42 s | 13.50 s | 0.25 s | 42,791 | 16.53 GiB |

These are the CPU numbers the first Metal proof (I6) compares with.

### W2 I4b: jagged evaluation and fold metadata (item measurements, not a gate run)

M5 Max, `gpu-run --light` unless stated; other W2 agents were running, so these are recorded figures, not
benchmarks (`notes/I4b.md`, logs `scratch/sp1/W2/I4b/r1/`).

| Quantity | Measured |
|---|---|
| Jagged eval stage, 1160 columns, 185,889,952 rows, 58 rounds, duplex, default cached path, warm (plain `gpu-run`, 3 runs) | 7.61–7.87 ms wall; allocator peak GPU-resident 4,210,688 B; per run 120 launches, 1 host wait, 2 small readbacks (3,712 B) |
| Same, round-by-round path (`SP1_GPU_JAGGED_ASSIST_CACHED=0`, `SP1_METAL_PROFILE=1`) | 34.1 ms wall (profiling on); 292 launches, 1 host wait per run |
| Fold metadata per launch, ticketed / multi-pass (`SP1_METAL_LOOKBACK`), 200 back-to-back launches, best of 5 | 3 tiles 7.58 / 13.41 µs; 6 tiles 5.71 / 11.95; 16 tiles 9.52 / 9.84; 40 tiles 19.60 / 10.86; 82 tiles 38.63 / 11.13; 2048 tiles 945.61 / 53.72 µs |
| Ticketed look-back chain | about 0.46 µs per tile (serial); crossover with multi-pass about 16 tiles (~8,000 columns). Default stays ticketed on M5 (PLAN/errata); threshold or default is an owner decision |

### W2 I6: Metal core shard proof end to end (item measurements, not a gate run)

M5 Max 36 GB, macOS 27.2, `zkminer/metal` + `sp1metal/I6` at `698d2760e` (det runs and the budget
runs from `119b4608d`..`698d2760e`, same prover code), T2′ fixtures at threshold 2^27 on both paths, plain
(exclusive) `gpu-run` with its default 16 GiB budget (the 24 GB tier: 1 trace buffer of 136,314,880
felts) unless stated. Load average 6–13 (other agents' builds): recorded figures, not quiet-machine
benchmarks. `prove_shard` is the wall time of `SimpleProver::prove_shard` (main tracegen through the
last FRI query; setup excluded). Logs: `scratch/sp1/W2/I6/{t2p,t2p-final,gbud,profile,gval}/`.

**Core shard prove time, first-wins (race) grind, vs the CPU prover** (10 Metal runs per fixture; the
first pays cold PSOs and pool fills, so min / median / max are over runs 1–9; CPU: 2 runs, `t2p.sh cpu`,
`gpu-run --huge`, measured at this item for zkop, W1.14 for fib):

| Fixture | Metal run 0 | Metal runs 1–9 | CPU prover | Speed-up (median) |
|---|---|---|---|---|
| fib (2^20 cycles) | 0.37 s | 0.324 / 0.330 / 0.331 s | 9.02–9.04 s (W1.14) | 27× |
| zkop-mix shard 0 | 0.67 s | 0.557 / 0.575 / 0.576 s | 13.09–13.45 s (this item, loaded machine; 13.50 s at W1.14) | 23× (vs 13.5 s) |

Deterministic-grind mode gives the same times within noise (20 runs: fib 0.321 / 0.325 / 0.332 s,
zkop 0.556 / 0.557 / 0.579 s over runs 1–19). Setup (vk) 0.04 s warm, 0.08 s first.

**Per-phase wall time and GPU-resident peak** (`sp1_gpu_shard_prover::metal_phases`, det mode, 20 runs
at `698d2760e`, min / median / max over runs 1–19 in ms; the peak is the Metal allocator's GPU-resident
bytes, live + cached + pinned + registered, the binding G-MEM metric; it includes the pool the
previous phases left cached):

| Phase | fib ms | zkop shard 0 ms | zkop run 0 phase peak GPU-resident |
|---|---|---|---|
| tracegen (main, host; incl. permit) | 16.9 / 18.8 / 20.4 | 24.4 / 25.0 / 25.8 | 2.43 GiB |
| commit (stacking, DFT, Merkle) | 67.7 / 67.8 / 67.9 | 160.4 / 160.5 / 160.7 | 4.43 GiB |
| logup_gkr | 112.1 / 113.0 / 113.4 | 163.6 / 164.5 / 165.0 | 6.54 GiB |
| zerocheck | 29.0 / 30.1 / 31.7 | 58.0 / 58.6 / 59.2 | 6.56 GiB |
| evaluation_claims | 0.20 / 0.21 / 0.21 | 0.20 / 0.21 / 0.21 | 6.56 GiB |
| jagged_sumcheck | 11.4 / 11.5 / 11.8 | 27.3 / 27.4 / 27.7 | 6.83 GiB |
| jagged_eval | 4.65 / 4.70 / 4.72 | 4.93 / 4.98 / 4.99 | 6.83 GiB |
| basefold (batch, FRI commit, PoW, queries) | 73.1 / 73.6 / 74.2 | 105.4 / 105.9 / 106.2 | 6.86 GiB |
| **shard peak GPU-resident** | **3,666,702,336 B (3.41 GiB)** | **7,367,380,992 B (6.86 GiB)** | |

`sp1-gpu-cudart` live device bytes per phase peak (its own allocations): fib commit 2,002 MiB, logup 1,587,
basefold 1,750; zkop commit 3,410, logup 3,068, basefold 3,158 MiB. `phys_footprint` of the test
process (it also holds the CPU record and the golden): fib 4.21 GiB after run 0, growing about 0.2 GiB
per run to a plateau of 5.87 GiB from run 10; zkop 8.46 GiB after run 0, about +0.55 GiB per run to a
plateau of 12.81–12.83 GiB from run 9; GPU-resident and "budget − free" (2.60 GiB) stay flat, so the
growth is host memory (not investigated; O12/V3 sustained-run item). Peak RSS 2.44 / 6.29 GiB.

**Pinned trace buffer use (E-W1b-10)**: host main traces end at 40,838,480 of 136,314,880 felts (30.0 %)
for fib and **132,543,968 of 136,314,880 felts (97.2 %)** for zkop shard 0; nothing is staged past them
on Metal (no device tracegen chips by default). Margin on zkop: 3,770,912 felts (2.8 %).

**Host waits per shard** (`SP1_METAL_PROFILE=1`, det, 1 run, counts only; profile-on timings are not
comparable, E-W1b-6; the counter omits the waits E-W1b-6 lists; wait time includes the GPU work waited
for). Totals: fib 588 host waits (388 ms), zkop 589 (654 ms); 2,439 launches each; 1 host callback;
0 full flushes.

| Stage | fib waits (ms) | zkop waits (ms) | Readbacks fib / zkop |
|---|---|---|---|
| prover build + setup (stage "") | 1 (73.3) | 1 (71.1) | 1 / 1 |
| tracegen | 1 (0.9) | 1 (0.2) | 1 / 1 |
| commit | 1 (78.6) | 1 (193.3) | 1 / 1 |
| logup_gkr + logup_gkr_circuit | 1 + 4 (13.3) | 1 + 4 (54.1) | 5 / 5 |
| logup_gkr_sumcheck (host rounds) | 444 (97.2) | 444 (135.3) | 444 / 444 |
| zerocheck | 23 (32.3) | 23 (57.9) | 25 / 25 |
| evaluation_claims | 1 (0.2) | 1 (0.2) | 1 / 1 |
| jagged_sumcheck | 15 (15.6) | 16 (32.3) | 16 / 17 |
| jagged_eval | 1 (4.1) | 1 (4.3) | 3 / 3 |
| basefold_batch | 1 (16.0) | 1 (46.7) | 1 / 1 |
| basefold_commit_phase | 46 (46.2) | 46 (47.1) | 46 / 46 |
| basefold_query | 48 (10.5) | 48 (11.3) | 48 / 48 |
| after_shard | 1 (0.2) | 1 (0.2) | 0 / 0 |

**G-BUD** (`t2p.sh metal` with `T2P_BUDGET`, det, 3 runs each; `t2p.sh refuse`):

| Budget | Result |
|---|---|
| 17,179,869,184 B (16 GiB, the 24 GB tier) | fib and zkop 3/3 accepted, proof bytes equal to the CPU golden; peaks 3.41 / 6.86 GiB |
| 15,032,385,536 B (14 GiB, the tier's floor) | fib and zkop 3/3 accepted, byte-equal; same peaks |
| 15,032,385,535 B (14 GiB − 1) | refused: "Metal GPU working-set budget 13.99 GiB … below … 14.00 GiB", no panic, 0 bytes allocated by the attempt |
| 11,489,037,516 B (10.7 GiB, a 16 GB Mac) | refused with the same error ("10.69 GiB"), no panic, 0 bytes allocated by the attempt |
| positive control: `refuse` at 16 GiB | fails ("the Metal prover was built under a 16.00 GiB budget") |

memguard: no stop or kill during the item's runs.

## Wave 2 (2026-11-23 to 2026-11-24)

Assembled at the W2→W3 gate. Rows marked **gate** were measured at the gate on `zkminer/metal` at
`92e6b0c70` (all 12 W2 items merged; logs `scratch/sp1/W2/GATE/`), between 2026-11-24 02:04 and 03:07 UTC
(2026-11-23 evening local time). Rows marked with an item ID come from that item's note or its reviewer logs
(`scratch/sp1/W2/<ID>/`). Setup: the M5 Max of §0, release builds, `CARGO_TARGET_DIR=target-merge`, T2′
fixtures at threshold 2^27 on both paths (the 134M tier), memguard running, every Metal run under exclusive
`gpu-run` (default 16 GiB budget = the 24 GB tier) and every CPU run under `gpu-run --huge`. One-minute load
average at the gate runs: 1.8–12.4 (the gate was the main job; other agents' builds were not excluded).
**Not quiet-machine figures** (PLAN §7 G-PERF): ranges over the runs given.

`prove_shard` is the wall time of `SimpleProver::prove_shard`: main tracegen through the last FRI query,
setup (vk) excluded. It is the core shard STARK only, not `stark_secs` (no executor, no compress).

### W2.1 Core shard prove time, Metal vs CPU (gate)

| Fixture | CPU prover, 2 runs (race grind) | Metal race grind, run 0 | Metal race, runs 1–9 min / median / max | Speed-up (derived, medians) |
|---|---|---|---|---|
| fib (2^20 cycles) | 8.99, 8.89 s; peak RSS 6.63 GiB | 0.37 s | 0.323 / **0.330** / 0.332 s | **27×** |
| zkop-mix shard 0 | 13.47, 13.33 s; peak RSS 16.61 GiB | 0.68 s | 0.555 / **0.575** / 0.577 s | **23×** |

- Deterministic-grind mode, 20 runs, runs 1–19 (gate): fib 0.322 / 0.325 / 0.333 s, zkop 0.555 / 0.558 /
  0.577 s; run 0 0.37 / 0.66 s. Setup 0.08 s (run 0), 0.04 s warm.
- Race mode first diverges from the CPU golden at the first grind (fib event 569, zkop event 529,
  `GrindWitness`, `logup_gkr`) in all 10 runs, and every proof verifies.
- CPU references were rerun at the gate on a copy of the fixtures (`scratch/sp1/W2/GATE/fixtures`, so the
  stored goldens are unchanged); they agree with W1.14 (9.02–9.04 s, 13.50 s).
- **Derived projection, not measured:** zkop-mix at this tier has 22 core shards (§0.1). At 0.575 s per
  shard the Metal core STARK would be about 12.7 s serialized, against 306 s summed on the CPU. The CPU
  compress work in §0.1 (normalize 128 s + reduce 43 s summed) is then the dominant cost until V4.

### W2.2 Per-stage time, host waits, readbacks and memory per shard (gate)

Phase wall times from `metal_phases` (I6), det mode, 20 runs, min / median / max over runs 1–19 in ms. The
"run 0 GPU-resident" column is the allocator's cumulative GPU-resident peak (live + cached + pinned +
registered; the binding G-MEM metric) at the end of each phase of the first run, so its growth per phase
shows which phase took memory first. From run 1 on every phase reports the shard peak (the cached pool),
so per-phase working sets after run 0 are not available. Host waits and readbacks come from one
`SP1_METAL_PROFILE=1` det run per fixture. The wait time includes the GPU work waited for. The counter
omits the waits E-W1b-6 lists (stream destroy, back-pressure, settle).

| Phase (profile stages) | fib ms | zkop ms | fib waits (ms) / readbacks | zkop waits (ms) / readbacks | zkop run 0 GPU-resident |
|---|---|---|---|---|---|
| tracegen | 17.5 / 19.1 / 20.3 | 23.2 / 25.2 / 26.9 | 1 (0.9) / 1 | 1 (0.6) / 1 | 2.43 GiB |
| commit | 67.7 / 67.8 / 68.2 | 160.4 / 160.5 / 160.7 | 1 (79.9) / 1 | 1 (192.8) / 1 | 4.43 GiB |
| logup_gkr (`logup_gkr`, `_circuit`, `_sumcheck`) | 112.3 / 112.9 / 113.4 | 163.8 / 164.5 / 165.0 | 449 (111.3) / 449 | 449 (189.9) / 449 | 6.54 GiB |
| zerocheck | 29.5 / 30.4 / 31.6 | 58.0 / 58.6 / 59.0 | 23 (32.5) / 25 | 23 (58.3) / 25 | 6.56 GiB |
| evaluation_claims | 0.20 / 0.21 / 0.21 | 0.20 / 0.21 / 0.22 | 1 (0.2) / 1 | 1 (0.2) / 1 | 6.56 GiB |
| jagged_sumcheck | 11.4 / 11.6 / 11.8 | 27.3 / 27.5 / 27.7 | 15 (15.2) / 16 | 16 (32.5) / 17 | 6.83 GiB |
| jagged_eval | 4.67 / 4.72 / 4.74 | 4.93 / 4.98 / 4.99 | 1 (4.1) / 3 | 1 (4.3) / 3 | 6.83 GiB |
| basefold (`_batch`, `_commit_phase`, `_query`) | 73.2 / 73.7 / 74.0 | 105.5 / 105.8 / 106.3 | 95 (72.8) / 95 | 95 (105.3) / 95 | 6.86 GiB |
| **shard** | **prove 0.325 s** | **prove 0.558 s** | **588 (390.7) / 592** | **589 (657.1) / 593** | **7,367,380,992 B (6.86 GiB)** |

- fib shard peak GPU-resident: 3,666,702,336 B (3.41 GiB). Run 0 per phase: 2.08, 2.71, 2.97, 3.13, 3.13,
  3.38, 3.38 and 3.41 GiB.
- Launches per shard: 2,439 (both fixtures); 0 full flushes; 1 host callback; 96 pageable staged uploads
  (452,496 B fib, 538,260 B zkop); 0 faults. Prover build and setup (stage ""): 1 wait, 73 ms.
- Of the 444 LogUp-GKR host rounds, 1 readback each (I2b's measured 1 per round).
- **Per-stage GPU-only time is not measurable yet.** There is no per-kernel GPU timer on the shard path
  (O1's `SP1_GPU_KERNEL_PROFILE`). The phase wall time bounds it from above, and the wait ms are GPU time
  plus round trips. Kernel-level GPU figures for each stage are in W2.6.
- **`phys_footprint` per shard** (test process; it also holds the CPU record and golden; gate det runs):
  fib 4.24 GiB after run 0, 4.45 after run 1, 5.27 after run 5, plateau 5.88–5.91 GiB from run 9; zkop
  8.43, 8.97, 11.16, plateau 12.80–12.82 GiB from run 9. GPU-resident and "budget − free" (2.60 GiB) stay
  flat, so the growth is host memory (I6: not caused by the phase marks; cause not established).
  `phys_footprint` **per phase is not recorded** (I6 records it once per run; E-W2-9). Peak RSS of the
  20-run processes: 2.65 GiB (fib), 6.75 GiB (zkop).
- `sp1-gpu-cudart` live-device peaks per phase (run 0, zkop, I6): commit 3,410 MiB, logup 3,068 MiB,
  basefold 3,158 MiB.
- Pinned trace buffer (E-W1b-10, gate): host traces 40,838,480 of 136,314,880 felts (30.0 %) for fib and
  132,543,968 (97.2 %) for zkop. The device dense buffer is 100 % full on zkop (I6 review; E-W2-8).

### W2.3 LogUp-GKR device rounds, opt-in (gate)

`SP1_METAL_GKR_DEVICE_ROUNDS=1 SP1_GPU_GKR_DEVICE_ROUNDS=1`, det mode, 10 runs per fixture. Every run was
accepted with proof bytes equal to the CPU golden. Not the default (I2c; the flip waits on P1-M14).

| | fib | zkop shard 0 |
|---|---|---|
| prove_shard, runs 1–9, min / median / max | 0.284 / 0.291 / 0.293 s (host rounds 0.325 s) | 0.517 / 0.536 / 0.538 s (host rounds 0.558 s) |
| logup_gkr phase median | 72.6 ms (host rounds 112.9) | 124.8 ms (host rounds 164.5) |
| host waits per shard (profile run) | 206, 351.5 ms (host rounds 588) | 207, 622.3 ms (host rounds 589) |
| `logup_gkr_sumcheck` waits | 62, 59.3 ms (host rounds 444, 97.1 ms) | 62, 98.0 ms (host rounds 444, 135.7 ms) |

Derived: device rounds save 34 ms (−10 %) on fib and 22 ms (−4 %) on zkop per shard. They remove 382 of
588 host waits.

### W2.4 G-BUD and G-VAL (gate)

- `T2P_BUDGET=17179869184` (16 GiB, the 24 GB tier), det, 3 runs: fib and zkop 3/3 accepted, byte-equal.
  phys_footprint after run 1: 4.42 / 8.89 GiB.
- `t2p.sh refuse` (11,489,037,516 B, 10.7 GiB): refused with the budget error ("10.69 GiB … below … 14.00
  GiB"), no panic; allocator free 9,341,095,116 B before and after.
- G-VAL (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, det, 1 run): fib prove 2.139 s,
  zkop 2.722 s, both accepted and byte-equal, no validation message, fault word or pointer report.

### W2.5 I3d: per-chip AOT zerocheck specialisation, NO-GO (I3d)

GO needed ≥ 1.5× on zerocheck time **and** cold PSO ≤ 30 s with archives. Interleaving and load averages
are less documented than the note says (I3d review). The verdict does not depend on it.

| Quantity | Measured |
|---|---|
| zkop shard 0 zerocheck, interpreter (I3b), warm median | 59.5 ms; with interpreter launches skipped 15.7 ms (interpreter 74 %; ceiling 3.8×) |
| fib zerocheck, interpreter | 31.4 ms; skipped 9.4 ms (70 %; ceiling 3.3×) |
| One-kernel specialisation (all chips) | zkop 77.1 ms (**0.77×**), fib 34.0 ms (0.91×); bivariate pass 31.7 vs 25.0 ms; extension rounds about 1.8× slower |
| Per-chip kernels | zkop 122.8 ms (0.48×); bivariate-only per-chip 70–90 ms (≤ 0.85×); synced per chip: bivariate 36.8 → 34.5 ms (1.07×, best chip Global 1.82×), extension 131.8 → 162.6 ms (0.81×) |
| Hot-chip ceiling (derived; corrected by the reviewers) | top 7 chips are 47 % of interpreter time, so free kernels for them give at most 1/(1 − 0.74 × 0.47) ≈ **1.53×**, not the note's "about 1.3×". The measured per-chip ext kernels are slower than the interpreter even for the hot chips (ShiftRight 0.57×, ShiftLeft 0.60×, Global 0.79×) |
| Cold PSO without archive | 117.5 s (zkop, 2 kernels), 113.8 s (fib), 50.7 s (per-chip, 68 kernels) |
| With an offline archive | PSO 1.3 ms + library/archive load 19.7 ms; archive build 118.8–150.8 s (20.4 MB), per-chip 36.1 s (21.6 MB) |
| Max RSS | 2.00 GB (interpreter) vs 2.10 GB (specialised) |

### W2.6 Stage and kernel figures from the items (item runs, loaded machine)

| Stage | Figure | Source |
|---|---|---|
| Commit (I1) | T2′ commit stage (setup + main tracegen + commit): 3 host waits, 153 launches, 41 blits of 196 MB (fib); KB16 commit 64 × 2^22 55.2–55.4 ms warm; BN254 64 × 2^20 302–320 ms; `generate_col_index` 2^26 1.18–2.31 ms (154 GB/s) vs `fill_buffer` 0.73 ms (368 GB/s); `count_and_add` 2^22 0.50 ms (0.25 ms at block 256) | I1 note, I1 review-perf |
| LogUp-GKR circuit (I2a) | 5,633,450-entry first layer: first_layer_transition 2.10–2.33 ms (363–400 GB/s), circuit_transition 2.8 M entries 1.43–1.62 ms, sum_as_poly_first_layer 1.35–1.40 ms, fix_and_sum_first_layer 2.35–2.48 ms; populate 2^20 × 48 interactions 6.60–17.0 ms; blit ceiling 364.8 GB/s | I2a review-perf |
| LogUp-GKR rounds (I2b, I2c) | warm wait per host round 226–306 µs (one run; the reviewer saw up to 507 µs wall under load); device-round tail 0.04–0.10 ms per round; GPU idle gaps slow the next launch (2.14 ms after 1 ms idle vs 9.43 ms after 100 ms) | I2b, I2c notes and reviews |
| Zerocheck aux (I3a) | gkr_sweep_kb 100 cols × 2^21 7.21 ms; corner_sweep 2.48 ms (338 GB/s); fix_last_variable_jagged_felt 2^26 pairs 5.65–5.84 ms; jagged_eval_chunked 2^26 4.36 ms; column_tile kb 64 × 2^20 8.93 ms (7.92 ms with a 32-bit index path) | I3a review-perf |
| Zerocheck interpreter (I3b) | kernel-only medians, 32 registers used: kb 2.55–2.60 ms, ext 5.62–5.65 ms, bivariate 6.03–6.09 ms at every tier; full tier-128 registers: kb 2.74–2.77, ext 6.29–6.31, bivariate 6.90–6.92 ms; first zerocheck after a bytecode upload 32.0–32.8 ms (122 chips) vs 83.2–84.5 ms (5,000 chips), warm 18.1–18.3 ms for both | I3b note |
| Jagged sumcheck (I4a) | 2^27 + 2^21 elements, lsh 21: 77.4 ms cold, **27.8–28.1 ms warm**; 2^26 pairs two_round_sum 5.48 ms, fix_and_sum 8.54 ms (warm kernels) | I4a note, review-perf |
| Jagged eval (I4b) | 1160 columns, 58 rounds: 7.61–7.87 ms, 120 launches, 1 host wait; fold metadata ticketed vs multi-pass crossover about 16 tiles (2048 tiles: 945.6 vs 53.7 µs) | I4b note (BASELINES "W2 I4b") |
| Basefold (I5) | PCS opening stand-in (2^21 stacking) 58.1 / 58.6 / 69.0 ms over 20 runs; FRI commit rounds 0–3 take about 34 of the ~46 ms of commit-phase waits (round 0, codeword 2^23: 13.6–13.7 ms); `basefold_batch` wait is mostly the re-encode of the dropped main codeword (fib 15.6 ms, zkop 48.1–50.3 ms) | I5 note, review-perf |

### W2.7 Gate test status (gate)

- `cargo test --release -p sp1-gpu-sys` under `gpu-run --light`: **336 passed, 1 failed, 47 ignored** (33
  binaries). The one failure is `free_live_blocks` (1 GiB allocation over the 2 GiB light budget). It
  passes under exclusive `gpu-run` (W1b gate: 242 passed).
- `T3-status.md` rewritten from a full run at `92e6b0c70`: 580 rows, **485 pass, 1 fail, 22 unported, 72
  ignored** (W1b: 442 rows, 339 pass, 62 unported). The fail is `test_zerocheck_real_traces` (2.37×
  pay-per-use assertion; E-W2-6). The 22 unported tests are PAR1/PAR2/PAR3 tracegen.
- `run_stress.sh`, 30 reps, all 6 settings, families control, smoke, fields, zerocheck, zerocheck_seq and
  x1: every case 0/30 differs from rep 0 and from the CPU. `control race` is 29/30 at every setting, as
  required. The R17 reproducer is present at O2 and auto-O2 (informational).
- Kernel table: 273 declared, 177 live, **149 ported, 51 live unported**; strict ABI 333/333; H3 scan 67
  sites, 67 armed.

### W3 V3: P1-MEM-GPU, server memory per tier (item measurements, not a gate run)

`notes/V3.md`; logs in `~/zkminer/scratch/sp1/W3/V3/runs/`. M5 Max 36 GB, `sp1metal/V3`, release
server through `sp1_cuda::CudaProver`, memguard running, **loaded machine** (load average 10-44, other
agents' builds and proofs). GPU-resident = Metal allocator bytes (live + cached + pinned), the binding
metric; `phys_footprint` of the server (and the gnark helper for Groth16). 24 GB tier = gpu-run's
16 GiB budget; 32-48 GB tier = `--budget 24G` (above gpu-run's 22 GiB SP1 ceiling: memguard SIGSTOPs
the server once for ~5 s at its first shard, marked; this Mac's own budget is 28.08 GiB). zkop-mix
inputs: 200 (3 shards at 2^27, 2 at 2^28), 300 (2 shards at 2^28, the first 93.8 % of the dense
buffer), 1000 (5 shards at 2^28, the fullest 99.2 %). Hybrid = V2's `SP1_METAL_HYBRID=1` (CPU
compress/shrink/wrap, gnark CPU): Metal compress/wrap (V4/V5) will change those rows.

| Tier / budget | Mode, input | Proof (warm) | GPU-resident peak | Server `phys_footprint` max | Group max |
|---|---|---|---|---|---|
| 24 GB / 16 GiB | core, zkop-mix(200) x10 | 1.23-1.51 s (no vmmap) | 12.19 GiB | 16.12 GiB (plateau from proof 8) | — |
| 24 GB / 16 GiB | compressed (hybrid), zkop-mix(200) | 25.2 / 29.4 s | 7.36 GiB | 24.49 / 24.56 GiB | same |
| 24 GB / 16 GiB | Groth16 (hybrid), zkop-mix(200) | 133.3 s (warm circuit) | 7.36 GiB; 0.59 after | 27.71 GiB (shrink/wrap) | **30.23 GiB** (helper 13.00) |
| 32-48 GB / 24 GiB, 1 buffer | core, zkop-mix(300) x4 | 1.27-1.29 s | 17.69 GiB | 22.54 GiB | — |
| 32-48 GB / 24 GiB, 2 buffers | core, zkop-mix(300) x4 | 1.28-1.34 s | 19.20 GiB | 24.07 GiB | — |
| 32-48 GB / 24 GiB, 1 buffer | core, zkop-mix(1000) x3, 2 runs | 3.60-3.66 s | 18.70 / 18.81 GiB | 23.49 / 23.57 GiB (before the plateau) | — |
| 32-48 GB / 24 GiB, 1 buffer | core, zkop-mix(1000) x12 (fix round 1) | 3.64-3.78 s (proofs 2-6; later ones under a memguard pause) | 18.81 GiB | **24.40 GiB** (plateau from proof 8) | 24.40 GiB |
| 32-48 GB / 24 GiB, 2 buffers | core, zkop-mix(1000) x3, 2 runs | 3.62-4.97 s | 20.27 / 20.22 GiB | 25.07 / 25.02 GiB | — |
| 32-48 GB / 24 GiB, 2 buffers, 2 core workers | core, zkop-mix(1000) x3 | 4.91-5.03 s | 20.27 GiB | 27.03 GiB | — |
| 32-48 GB / 24 GiB, 1 buffer | compressed (hybrid), zkop-mix(200) | 16.3 s | 9.52 GiB | 26.99 GiB | same |

- **One 2^28 shard (E-W2-1):** the 99.2 % shard of zkop-mix(1000) holds the GPU permit (main tracegen +
  shard proof) for 0.905-0.917 s warm (12 shards over 4 runs; 0.88-0.92 s for zkop-mix(300)'s 93.8 %
  shard), against 0.575 s for zkop shard 0 at 2^27 in W2.1. Both buffers at 2^28 (272,629,760 felts
  after V3): host traces 266,764,864 (97.8 %), device dense 270,532,608 (99.2 %); at 2^27
  (138,412,032): zkop host 95.8 %, dense 98.5 % (100.0 % of the pre-V3 length).
- **Setup in the Metal server** (24 GB tier): worker build 3.8 s to 5.3 GiB GPU-resident (the Metal
  compress keys and shrink setup on the GPU), proving-key setup to 7.58 GiB, first proof to 12.17 GiB;
  the hybrid server's setup stays at 0.59 GiB GPU-resident (its recursion keys are CPU-side). Start-up
  trace buffers (`metal_startup_trace_buffers`): 1.52 GiB on the 32-48 GB tier (one buffer, V3), 1.64
  with the shrink setup's; 1.02 / 1.14 GiB on the 24 GB tier.
- **Host footprint growth at 2^28 (fix round 1):** 12 zkop-mix(1000) proofs, end-of-proof footprint
  21.82 → 23.87 GiB by proof 8, then 23.81-23.85; lifetime max 24.40 GiB from proof 8 (a reviewer's
  10-proof run: 24.27 GiB). Use **24.4 GiB** for the 2^28 tier's admission (ZS3), not the 3-proof 23.6.
- **Host footprint growth (E-W2-9):** with the system allocator the server's footprint grows 15.05 →
  16.12 GiB over 10 zkop-mix(200) core proofs while GPU-resident stays 12.17-12.19 GiB; `vmmap`
  puts the growth in libmalloc's large blocks (dirty in-use plus freed-but-retained "Malloc Large
  (empty)": 2.26 → 2.76 GiB), not in Metal or small allocations. With `SP1_HOST_ALLOCATOR=mimalloc`:
  15.15-15.26 → 15.25-15.37 GiB (+0.10-0.12 GiB), same core time (1.235-1.243 vs 1.217-1.239 s, the
  quieter pair), but the hybrid's CPU compress took 63.8 s against 25.2-29.4 s with the system
  allocator (one run), so the default stays the system allocator.
- T2′ (det) after V3's buffer change: zkop and fib 20/20 byte-equal to `cpu-det`, zkop under G-VAL
  1/1.

### W3 V4: compress (recursion machine) on Metal (item measurements, not a gate run)

Item runs on 2026-11-23/24 at branch `sp1metal/V4`, loaded machine (load average 5–24 from other
agents), memguard running, gpu-run's default 16 GiB budget (24 GB tier) unless stated; fixtures at
2^27 (`t2p.sh`). Logs: `scratch/sp1/W3/V4/logs/`. Recorded, not benchmarks.

| What | CPU | Metal | Notes |
|---|---|---|---|
| Lift (normalize) shard of fib / zkop shard 0, setup + prove (`setup_and_prove_shard`) | 5.1–7.9 s / 5.3–6.6 s | **0.383 s** median (0.381–0.385, runs 1–19; run 0 0.49 s), both | trace area 89,451,728 (reduce shape, the same for both); 13,921 transcript events |
| Lift shard, Metal phases (median, 19 runs) | — | tracegen 83 ms, commit 68, logup_gkr 90, zerocheck 58, jagged_sumcheck 19, jagged_eval 4.6, basefold 58 | peak GPU-resident 4.65 GiB; pinned recursion buffer 66.6 % (89,451,728 of 2^27 felts) |
| Compressed proof, in-process local node, fib (2 core shards + compose) | 26.5–26.8 s | **1.69–1.70 s** (runs 1–19) | CPU peak RSS 17.5 GiB (1 core worker, 1 recursion worker) |
| Compressed proof, in-process, zkop-mix(200) (3 shards + compose) | 45.5 s (80.4 s first run) | **2.73–2.75 s** (runs 1–19) | CPU peak RSS 23.4 GiB; Metal process `phys_footprint` ≤ 16.5 GiB |
| Compressed through `sp1-gpu-server-metal` (client time), zkop-mix(200) | hybrid (V2) 21.6 s | **2.75–2.92 s** | server `metal-mem`: GPU-resident peak **12.80 GiB**, `phys_footprint` 16.4–16.6 GiB |
| Compressed through the server, zkop-mix(3202) (the scoring program's input) | CPU reference 441 s `stark_secs` (E-W0-2, other settings) | **23.37–23.52 s** (2 runs) | same `metal-mem` peaks; includes execution; not V8's `stark_secs` protocol |

### W3 V5: shrink and wrap on Metal (item measurements, not a gate run)

Item runs on 2026-11-24 at branch `sp1metal/V5`, loaded machine (load average 10–13 from other
agents), memguard running, gpu-run's default 16 GiB budget (24 GB tier) unless stated; fixtures at
2^27 (`t2p.sh`). Logs: `scratch/sp1/W3/V5/logs/`. Recorded, not benchmarks. Shard figures are the
same for fib and zkop (both shrink and wrap shards have the same shape for both).

| What | CPU | Metal | Notes |
|---|---|---|---|
| Shrink shard, setup + prove (`setup_and_prove_shard`) | 2.4–2.7 s race; 7.1–8.3 s det (sequential smallest-witness grind) | **0.233 s** median (0.231–0.235, runs 1–19, zkop; fib 0.229) | trace area 21,469,200; 12,627 transcript events; peak GPU-resident 1.48 GiB; pinned shrink buffer 64.0 % (of 2^25) |
| Shrink shard, Metal phases (median, 19 runs, zkop) | — | tracegen 53 ms, commit 32, logup_gkr 62, zerocheck 23, jagged_sumcheck 7.5, jagged_eval 4.2, basefold 51 | `phys_footprint` 2.18 GiB (test process) |
| Wrap shard (BN254, MultiField32), setup + prove | 60.4–65.3 s race; 81.6–86.5 s det | **7.426 s** median (7.421–7.443, runs 1–19, zkop; fib 7.432) | trace area 81,331,856; 11,992 events; CPU peak RSS 13.6 GiB |
| Wrap shard, Metal phases (median, 19 runs, zkop) | — | tracegen **2016 ms** (host, G0), commit **2768 ms**, logup_gkr 113, zerocheck 31, jagged_sumcheck 19, jagged_eval 59, basefold **2409 ms** | peak GPU-resident **5.71 GiB**; `phys_footprint` 7.0–7.4 GiB; pinned wrap buffer **95.3 %** (81,331,856 of 85,376,340), device dense 95.8 % |
| Shrink + wrap through `SP1LocalNode::shrink_wrap` (in-process, from the compressed golden) | 89.3–93.5 s det | **7.72–7.74 s** det, 7.53–8.06 s race (runs 1–19 / 1–9) | Metal process (whole worker) `phys_footprint` ≤ 14.3 GiB; CPU peak RSS 20.2 GiB |
| Groth16 through `sp1-gpu-server-metal`, zkop-mix(200), client time (non-hybrid: Metal core, compress, shrink, wrap; gnark CPU) | hybrid (V2) 113.1 s cold / STARK part 84.7 s | **26.7–27.8 s** (wrap time = Groth16 − compressed = 23.3–24.9 s, derived); gnark "Generating proof" 14.2–14.5 s | server `metal-mem`: GPU-resident peak **15.70 GiB** at the 16 GiB budget, **13.61 GiB** at 14 GiB (the pool adapts); `phys_footprint` lifetime max 20.0 / 19.0 GiB |

#### W3 V5 fix round 1 (2026-11-24, same machine, load average 8–16; logs `scratch/sp1/W3/V5/r1/logs/`)

The wrap shard's former "tracegen 2016 ms" was tracegen plus the setup (the wrap program's
preprocessed BN254 commit), which fix round 1 marks as its own phase. Host waits from
`SP1_METAL_PROFILE=1 T2P_DET=1 T2P_REPEAT=3 t2p.sh wrap-metal fib`, divided by 3.

| What | Metal | Notes |
|---|---|---|
| Wrap shard phases (median, 3–5 runs, fib and zkop) | tracegen **158 ms**, setup **1858 ms**, commit 2769, logup_gkr 113, zerocheck 31, jagged_sumcheck 19, jagged_eval 59, basefold 2415; prove_shard 7.43 s | setup and commit each wait once for the GPU (1870 / 2776 ms a shard: BN254 Poseidon2 Merkle trees); tracegen waits once (`tracegen_jagged`, 8 ms) |
| Wrap shard host waits / launches / blits (per shard) | **475** waits (7.28 s blocked, all copy readbacks), 1953 launches, 121 blits (405 MB) | by stage: logup_gkr_sumcheck 333 waits / 86 ms (host rounds, E-W2-10a), basefold_query 48 / 291 ms, basefold_commit_phase 46 / 2085 ms, zerocheck 22 / 31 ms, jagged_sumcheck 15 / 19 ms, setup 1 / 1870 ms, commit 1 / 2776 ms |
| Groth16 through the server, zkop-mix(200), 16 GiB budget, 6 proofs (3 processes × 2) | **26.4–27.5 s** client; compressed 2.92–2.95 s | the server now also frees the provers' idle pinned trace buffers before gnark (1494 MiB) |
| Server GPU-resident after the release before gnark | **4.21–4.32 GiB** (was 5.78) | live device 4306–4426 MiB, of which 5 × (544 + 256 + 68) MiB are the five recursion compose/deferred keys; pinned 0 |
| Gnark phase, process group `phys_footprint` (server + gnark CPU helper, sampled each second) | **20.66–21.83 GiB** (was 22.18 here, 22.96 in the review) | server 7.7–7.9 GiB during gnark (was 9.1–9.2), helper 13.0–13.95 GiB; a 24 GB Mac has 22.35 GiB |

#### W3 V5 fix round 2 (2026-11-24, same machine, load average 6–10; logs `scratch/sp1/W3/V5/r2/logs/`)

All rows: Groth16 through `sp1-gpu-server-metal`, zkop-mix(200), compressed then Groth16 per run, 9 runs
in **one** server process unless stated (`tools/g16.sh`: `phys_footprint` of the server and the gnark
helper each second, `vmmap -summary` of the server in a 10 s idle gap after each Groth16). Every
Groth16 proof verifies, its seal is accepted, and the test now asserts the Metal wrap ran
(`SP1_V5_SERVER_LOG`). Superseded figures are kept above.

| What | Before (round 1 code, `base9` / `idle9b`) | Fix round 2 (`final16-9`) | Notes |
|---|---|---|---|
| Server `phys_footprint` after each Groth16 (9 proofs) | 7.65 → 8.15 (plateau from proof 4) / 7.65 → 8.29 GiB; review: 7.65 → 9.38 GiB | **5.21, then 5.09–5.10 GiB** (flat) | growth was `Malloc Large (empty)`: the system allocator's cache of freed large blocks, 1.70 → 2.60 GiB, malloc-allocated flat at 1.6 GiB; now `MallocLargeCache=0` |
| Server during gnark | 7.65–8.39 GiB | **5.09–5.21 GiB** | GPU-resident 4.21 GiB of it (keys) |
| Gnark-phase group peak per proof | 20.65–22.10 GiB (`idle9`), 20.88–22.02 (`base9`) | **18.09–19.05 GiB** | helper 12.98–13.96 GiB in these runs (12.97–14.47 over all round-2 runs; review: up to 14.66 under load 19) |
| STARK-phase GPU-resident peak (`metal-mem` peak) | 15.70 (proofs 1–2), **15.97–15.99 GiB** from proof 3 | **13.16 GiB** (compressed proof's own peak; was the wrap beside the compress cache) | compress pools released before shrink-wrap: 12.78–13.16 → 4.22–4.34 GiB in 4–6 ms |
| Server `phys_footprint` lifetime max | 20.29 / 20.34 GiB (review 21.45) | **15.07 GiB** | |
| Compressed / Groth16 client time | 2.92–2.94 s / 26.3–27.7 s | **2.94–2.98 s / 26.42–27.65 s** | **corrected (V5 fix round 5):** the large-cache change does cost the compressed proof about 50 ms (+1.8–1.9 %), see "W3 V5 fix round 5"; these 9-proof ranges were too coarse to show it. The release before shrink-wrap: 4–6 ms per shrink-wrap |
| 14 GiB budget, 3 proofs (`final14-3`) | — | Groth16 26.67–27.43 s, compressed 2.93–2.95 s; GPU-resident peak 12.91 GiB; server after Groth16 5.09–5.10 GiB; group peak 18.09–18.22 GiB | |
| **32–48 GB tier, 24 GiB budget**, 2 proofs (`final24-2`) | not run before (V3: "not run") | Groth16 **24.18 / 26.41 s**; compressed 7.67 / 8.08 s (**each includes a ~5 s memguard SIGSTOP**: the 24 GiB budget is above gpu-run's 22 GiB ceiling; not a Metal figure); GPU-resident peak 16.74 / 17.47 GiB; after the release before gnark 6.01 GiB (persistent shrink/wrap keys); server during gnark 6.84 GiB; helper 13.79–13.83 GiB; **group peak 20.63–20.67 GiB**; server lifetime max 19.43 GiB | 2 proofs only |


#### W3 V5 fix round 5 (2026-11-24; logs `scratch/sp1/W3/V5/r5/logs/`, review A/B `scratch/sp1/W3/V5/review-perf-r1/logs/`)

`MallocLargeCache=0` is now set only on the 24 GB tier (budget below 24 GiB); the 32–48 GB and 64 GB+ tiers keep the allocator's large-block cache (`sp1-gpu-server` `wants_restart_without_malloc_large_cache`).

**Superseded by "W3 V5 fix round 6":** the tier narrowing was withdrawn; `MallocLargeCache=0` is set on every Metal tier.

| What | Figure | Notes |
|---|---|---|
| Cost of `MallocLargeCache=0` on a compressed proof (review A/B, zkop-mix(200), 16 GiB budget, `SP1_V4_REPEAT=10`, 3 alternating rounds, runs 1–9 of each server) | median **2.796–2.797 s** without the cache vs **2.745–2.747 s** with it: **+50 ms, +1.8–1.9 %**; ranges do not overlap apart from one 3.388 s outlier (cache on) | measured by the performance review (`cmp-lc{0,1}-{1,2,3}.log`); `phys_footprint` during compressed-only work 14.35 (cache off) vs 16.70 GiB (on). Kept on the 24 GB tier as the price of the flat Groth16 footprint (fix round 2) |
| Server start-up, which value it runs with (`lc-start-{16G,24G}.log`) | 16 GiB budget: `MallocLargeCache=0`; 24 GiB budget: `MallocLargeCache=(unset)` | |
| 16 GiB budget, 2 Groth16 proofs, one server (`g16-r5-16-2`) | Groth16 27.52 / 26.73 s, compressed 2.94 / 2.95 s; server after each Groth16 5.21 / 5.09 GiB; group peak 18.21 / 18.10 GiB; GPU-resident peak 13.16 GiB | unchanged from fix round 2 (same tier behaviour); all verify, seals accepted, Metal wrap asserted |
| **24 GiB budget (32–48 GB tier, cache kept)**, 2 proofs (`g16-r5-24-2`) | Groth16 **25.98 / 24.10 s**, compressed **2.37 / 2.38 s** (no memguard stop this time); server during gnark **9.51 / 9.91 GiB** (fix round 2 with the cache off: 6.84); helper 13.00 GiB; **group peak 22.51 / 22.91 GiB** (fix round 2: 20.63–20.67); server lifetime max 21.65 GiB | the cache's growth is back on this tier (+0.40 GiB from proof 1 to 2; longer runs not measured). Below memguard's 28 GiB line on this 36 GB Mac; the trade-off is the owner's to confirm (PAR8) |
| Shrink-wrap det, persistent shrink and wrap keys (`T2P_BUDGET=24 GiB T2P_DET=1 T2P_REPEAT=3 t2p.sh shrinkwrap-metal fib`) | 3/3 byte-equal to `shrinkwrap-cpu-det`; **7.78 s (run 0, sets the keys up), then 5.76 / 5.76 s**; cudart live after a run 5313 MiB, phase peak 7604 MiB | `prove_shard_with_pk` path, now checked byte-equal |
| Same at 16 GiB (24 GB tier, keys not kept) | 3/3 byte-equal; **7.85 / 7.82 / 7.82 s**; cudart live 3779 MiB, phase peak 7290 MiB | keeping both keys: **+1534 MiB resident, +314 MiB phase peak, −2.06 s a shrink-wrap** (shrink and wrap keys together; not split) |


#### W3 V5 fix round 6 (2026-11-24; logs `scratch/sp1/W3/V5/r6/logs/`, review `scratch/sp1/W3/V5/review-perf-r2/r5/logs/`)

`MallocLargeCache=0` on every Metal tier again (the server's decision reads no budget). zkop-mix(200), exclusive `gpu-run --huge --budget 24G`, load average 9.3–10.2.

| What | Figure | Notes |
|---|---|---|
| Review: 24 GiB, **cache kept**, `SP1_V5_REPEAT=6` (`g16-rv24-6`, fix-round-5 binary) | server after each Groth16 9.52, 9.93, 10.07, 10.31 GiB; group peak 24.02 GiB; **memguard SIGKILLed the server in proof 5** (0/1 test passed) | the reason round 5's narrowing was withdrawn |
| Review: 24 GiB, `MallocLargeCache=0` by hand (`g16-rv24-6-lc0`) | server after each Groth16 6.84–6.85 GiB; group peak 19.90 GiB; 6/6 verify; 2 SIGSTOP, 0 SIGKILL | |
| **24 GiB, fix-round-6 server, variable unset** (`g16-r6-24-6`) | logs `MallocLargeCache=0`; **6/6 verify**; server after each Groth16 **6.85, 6.84, 6.85, 6.85, 6.85, 6.85 GiB**; compressed-phase footprint 19.31 GiB; **group peak 20.68 GiB**; server lifetime max 19.44 GiB; 1 SIGSTOP (5.1 s, proof 0), 0 SIGKILL | Groth16 client 23.83–24.13 s (runs 1–5), 26.06 s (run 0). Compressed 2.38–2.39 s (runs 1, 2, 4, 5), 2.92 s (run 3), 7.64 s (run 0: SIGSTOP and warm-up; not a Metal figure) |
| Start-up (`lc-start.log`) | 16 GiB and 40 GiB budgets: `MallocLargeCache=0` | |

---

## Wave 3 (2026-11-24)

Assembled at the W3→W4 gate. Rows marked **gate** were measured at the gate on `zkminer/metal` at
`90504778c` (H1f, T1b, V0, V2, V6, V3 and V4 merged; V5, V7, SEC1 and V8 not merged, PLAN "Errata after
Wave 3"; logs `scratch/sp1/W3/GATE/`), between 2026-11-24 13:04 and 13:45 UTC (06:04-06:45 local). The item
sections "W3 V3" and "W3 V4" above are item measurements. Setup: the M5 Max of §0, release builds,
`CARGO_TARGET_DIR=target-merge`, memguard running, the server through `sp1_cuda::CudaProver`
(`crates/cuda/tests/metal_compress.rs`) under `gpu-run --huge`, T2′ runs under exclusive `gpu-run` on a
copy of the fixtures (`scratch/sp1/W3/GATE/fixtures`, E-W2-13). One-minute load average 3.2-8.2 for the
server runs, up to 15 for the Groth16 run (other agents' work was not stopped). **Not quiet-machine figures**
(PLAN §8 asks for load under 1): ranges over the runs given.

### W3.1 T2′ regression on the merged tree (gate)

| Run | Result | Time (runs after the first) |
|---|---|---|
| core shard, det, zkop / fib, 5 runs each | 5/5 accepted, proof bytes equal to `cpu-det` | `prove_shard` 0.577-0.579 s / 0.331-0.334 s (W2.1: 0.555-0.577 / 0.322-0.333) |
| lift shard, det, zkop, 3 runs | 3/3 byte-equal to `lift-cpu-det` | 0.383-0.384 s |
| whole compressed proof, det, zkop-mix(200) / fib, 3 runs each | 3/3 byte-equal to `compress-cpu-det`, repeats identical | 2.74 s / 1.69-1.70 s |
| compressed, race, zkop, 2 runs | 2/2 verify | 2.74 s |
| compressed, det, zkop, `T2P_BUDGET` 16 GiB, 2 runs | 2/2 byte-equal | 2.73 s; `phys_footprint` 16.43 GiB |
| refusal at 10.7 GiB, core (`refuse`) and worker builder (`compress-refuse`) | both refused with the budget error, no panic | — |
| G-VAL (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, det, 1 run): core fib, core zkop, compressed fib | all accepted byte-equal; validation banner in each log; no validation message, fault word or pointer report | — |

### W3.2 Gate test status (gate)

- `cargo test --release -p sp1-gpu-sys` under `gpu-run --light`: **337 passed, 1 failed, 50 ignored** (35
  binaries). The failure is again `free_live_blocks` (1 GiB over the 2 GiB light budget); it passes under
  exclusive `gpu-run`. Strict ABI 333/333 symbols, `metal_kernel_table` 11/11; H3 scan **74 sites, 74
  armed**.
- `T3-status.md` rewritten from a full run at `90504778c`: **600 rows, 498 pass, 0 fail, 22 unported, 80
  ignored** (W2: 580 rows, 485 pass, 1 fail). `test_zerocheck_real_traces` now passes (H1f, heavy class,
  5.2 s). The 22 unported are still PAR1/PAR2/PAR3 tracegen.
- `make metal-gates` split per setting (`tools/metal/README.md`, `SP1_METALLIB` = the cargo-built library,
  `IR_SCAN_JOBS=8`), all steps at `90504778c` in one sequence: **verdict PASS**, every step of the six
  settings plus loops and prod. `ir-O0` 307 s, `audit-O0` 63 s, `lib-O0` 53 s (E-W2-5's false positive is
  gone after T1b), the other settings 1-19 s per step.
- C1 preflight (`c1-preflight.sh --allow-dirty`, only the gate's doc edits uncommitted, `target-merge/`
  excluded): lockfile pass, audit pass (279 files), `cargo check` cuda / hip / sycl pass. The Linux and
  Windows builds are still OWNER-BLOCKED (E-W1b-1).

### W3.3 Hybrid Groth16 through the server (gate)

V2's `metal_hybrid_groth16_proof_verifies_and_its_seal_is_accepted` (Metal core, CPU compress, shrink and
wrap, gnark CPU helper), zkop-mix(200), 16 GiB budget, `gpu-run --huge`, 1 run, load average about 15:
Setup 7.217 s; **Groth16 108.756 s client**; node verifier 0.267 s; 356-byte seal accepted, altered seal and
public values rejected. Server GPU-resident peak 7.36 GiB (0.59 GiB after the proof), `phys_footprint`
lifetime max 27.79 GiB. The Metal-wrap Groth16 (V5, 26.4-27.7 s client in V5's own runs) is not merged
and was not run at this gate.

---

## E2E: `zkop-mix` compressed proof through `sp1-gpu-server-metal` (W3 gate; V8 extends this section)

Measured at the W3 gate (setup above). The guest is `zkop-mix-sp1-guest` at input 3202 (50,007,139 cycles,
§0.1). Each server process gets one Setup, then 4 compressed proofs (`SP1_V4_REPEAT=4`), each verified with
the CPU verifier. **Protocol difference from PLAN §8:** the worker's benchmark warms up with one input-200
proof and takes the median of up to 3 runs within 60 s. Here, run 0 (a full input-3202 proof, the first in
the process) is the warm-up, and the median is over runs 1-3. The time is the client's
`prove_with_mode(.., Compressed)` wall time: execution + core + compress tree, key setup excluded, plus
the client-server round trip. That is the same span as `stark_secs` (E9), but it was not measured by the
zk-miner worker. Logs: `scratch/sp1/W3/GATE/e2e/`.

### Headline (24 GB tier = 16 GiB budget, 2^27 element threshold)

| Quantity | Measured or derived |
|---|---|
| Compressed proof, runs 1-3 | 23.368, 23.268, 23.340 s; **median 23.340 s** |
| Run 0 (first proof in the process) | 23.448 s; a second process: 23.464 s (run 1: 23.296 s) |
| Throughput, derived as 50,007,139 / median | **2.143 M c/s** (range over the 6 measured proofs: 2.131-2.149) |
| Against the CPU prover (§0.1, 441.398 s, one run, other settings) | **18.9×** (derived); against the CPU floor 0.21-0.22 M c/s, about 10× |
| Against the targets (PLAN §8) | M-1 met; M-2 (1.0 M c/s) exceeded; **M-3 (2.7 M c/s, 18.5 s) not met: 79 % of it, 4.84 s short** (derived) |
| Server start + Setup (client side) | 4.676, 4.402, 4.443 s in three processes (OS shader and file caches warm; a cold-PSO start was not measured) |
| GPU-resident peak | **12.82 GiB** (budget − 3 GiB = 13 GiB) |
| Server `phys_footprint` | 16.38, 16.70, 16.79, 16.90 GiB after proofs 0-3; lifetime max **16.90 GiB** (still creeping, O12) |
| memguard | no action in either 24 GB-tier server run |

### 32-48 GB tier (this Mac's own tier: `--budget 24G`, 2^28 element threshold)

| Quantity | Measured |
|---|---|
| Compressed proof run 0 | 26.885 s, **including a 5.1 s memguard SIGSTOP** (fast wired growth, wired 20.62 GiB); no unpaused figure was measured |
| Run 1 | **killed by memguard** (second SIGSTOP at a footprint of 25,097 MiB, SIGKILL at 25,748 MiB, "STOP tier, would be stop #3"); the test failed |
| GPU-resident peak | **20.50 GiB** (V3's core-only figure: 18.81 GiB) |
| Server `phys_footprint` | 24.51 GiB lifetime max after run 0; 25.14 GiB at the kill |
| Trace buffers | host traces 266,764,864 / 272,629,760 (97.8 %), device dense 270,532,608 (99.2 %) |

24 GiB is above gpu-run's 22 GiB SP1 ceiling (gpu-run warned). The kill is memguard's (the system still had
6.7 GiB available), not the OS's, but ZS3's admission rule (footprint + 3 GiB) would be at least 28.1 GiB,
above memguard's 28 GiB line. On this evidence the 2^27 settings are the only ones measured to complete the
scoring input on a 36 GB Mac (PLAN "Errata after Wave 3").

### Per-phase timeline (24 GB tier, `RUST_LOG=debug`, 2 proofs, separate server process)

Task spans from the server's debug log (`e2e/z3202-24gb-prof.phases.txt`, parser `GATE/tools/phases.py`);
times from the `Proving with mode` line. Client times 23.464 / 23.296 s, the same as without debug logging.

| Phase | Proof 0 | Proof 1 |
|---|---|---|
| Execution (`CoreExecute`, runs beside proving) | +0.00 to +20.62 s | +0.00 to +21.07 s |
| First `ProveShard` starts | +0.07 s | +0.05 s |
| `ProveShard` tasks (core shard STARK + its lift/normalize proof; 1 core worker, serialized) | 22 tasks, **sum 23.05 s**, mean 1.048 s (0.960-1.542) | 22 tasks, **sum 22.89 s**, mean 1.041 s (0.936-1.280) |
| Idle gaps between `ProveShard` tasks | 0.01 s in all | 0.01 s in all |
| `RecursionReduce` (compose), overlapped with core | 7 tasks, done at +12.45 … +23.46 s | 7 tasks, done at +8.37 … +23.29 s |
| Compress tail after the last `ProveShard` | **0.34 s** | **0.34 s** |

Derived: the proof is the chain of 22 back-to-back `ProveShard` tasks. Execution and composition are hidden
behind it except for the 0.34 s tail. V4's review split one task into about 0.58 s core shard and 0.38 s
lift (`BASELINES` "W3 V4"; W3.1 above: 0.578 / 0.384 s). M-3 needs the chain at about 0.82 s per task (18.5 s less the 0.4 s start and tail, over 22
tasks), or the core and lift work overlapped (O7, O11).

### Not measured at the gate (V8)

`stark_secs` from the zk-miner worker itself; host-wait counts per proof (V4's review: about 472 waits per
lift shard, 588 per core shard in W2.2); a cold start with an empty shader cache; the idle gap before each
cold/warm-start figure (H1f hand-off); a quiet-machine run.

### V8: the worker's scoring benchmark (`stark_secs`), item measurements, 2026-11-24

V8 ran the zk-miner worker's own measurement against the Metal server. The measurement is
`sp1_sdk::blocking::CudaProver`, `measure_zkop_mix` and `benchmark_program` (zk-miner `4d61d56`,
`types.rs:198-226`, `zkminer-prove-sp1/src/main.rs:3206-3445`), copied into
`crates/sdk/tests/metal_worker_bench.rs`. For each proof the client executes the guest and runs `setup`,
both untimed. The key is kept, as the worker's `keys.push` does. Then it times
`prove(..).compressed().run()`, which is `stark_secs`, and verifies the proof. The order is one discarded
zkop-mix(200) warm-up, then up to 3 zkop-mix(3202) proofs, with no new one started after 60 s of proving.
The reported figure is their median, and zkOP/s = 50,007,139 / median. Every proof verified on the CPU,
and every proof had 50,007,139 cycles.

Setup:
- `zkminer/metal` at `05dee0086` (V5 merged), plus V8's measurement-only additions.
- Release server, memguard running, exclusive `gpu-run --huge`, one server process per row instance.
- The worker's own Metal env tuning (W4 ZS items) does not exist yet. The server sizes itself from the
  Metal tier table.

**Not a quiet machine.** Other agents' builds and tests ran throughout. The one-minute load average at the
start of each process was 1.9-44.9. The table gives every measured median with its load. The headline
uses the four 24 GB-tier processes that started at load ≤ 16 and showed no outlier proof.

Logs: `scratch/sp1/W3/V8/runs/<label>.log`. Runner: `scratch/sp1/W3/V8/tools/bench.sh`. Table:
`tools/summary.py`.

**Settings** (budget = `SP1_METAL_MAX_WORKING_SET_BYTES` as gpu-run exports it):
- **24 GB tier:** gpu-run's 16 GiB default; 2^27, 1 core worker, 1 recursion worker, 1/1 buffers, no
  persistent shrink/wrap keys, 2 record turns.
- **36 GB, 2^28 (tier default):** this Mac's own budget, `GPU_RUN_SP1_CEILING=0 --no-budget`, which is
  `recommendedMaxWorkingSetSize` = 28.08 GiB. This selects the 32-48 GB tier: 2^28, 2 recursion workers,
  core buffer size 2, persistent keys, 3 record turns.
- **36 GB, 2^27 threshold only:** the same, with `SP1_GPU_ELEMENT_THRESHOLD=134217728` (the server logs
  "capped to 134217728 … tier would have used 268435456").
- **36 GB, 2^27 full 24 GB-tier settings:** additionally `SP1_WORKER_CORE_BUFFER_SIZE=1
  SP1_WORKER_NUM_RECURSION_PROVER_WORKERS=1 SP1_WORKER_RECURSION_PROVER_BUFFER_SIZE=1
  SP1_SHRINK_PERSISTENT_PK=0 SP1_WRAP_PERSISTENT_PK=0 SP1_WORKER_RECORD_TURNS=2`. This is E-W3-9(a)
  option 2.
- **24 GiB, 2^28:** `--budget 24G`, the W3 gate's stand-in for this tier.

#### Scoring figure per setting

| Setting | Processes | Median `stark_secs` per process (scored runs) [load at start] | Result |
|---|---|---|---|
| 24 GB tier | 11 measurements in 10 processes | **23.576** (23.58, 23.54, 23.67; cold shader cache) [15.4]; **23.583** (23.55, 23.66, 23.58) [15.1]; **23.652** (23.65, 23.60, 23.67) [2.7]; **23.660** (23.66, 23.65, 23.71; debug log) [6.7]; loaded: 24.534, 25.928 [23.0]; 26.298 [5.3, rising]; 30.028 (cold) [6.2 → 30.8]; 30.349 [28.7]; 30.581 [15.7 → 38]; 31.472 [31.2] | **headline median 23.62 s = 2.117 M c/s** (derived; median of the four low-load medians, range 2.114-2.121) |
| 36 GB, 2^27, full 24 GB-tier settings | 5 | **22.511** [4.6]; **22.548** [3.7]; 22.637 [44.9]; 25.271 [1.9 → 17]; 30.877 (2 runs) [15.2] | **22.51-22.55 s = 2.218-2.221 M c/s** in the two quiet processes |
| 36 GB, 2^27 threshold only (rest of the 32-48 GB tier) | 5 | **22.776** [5.0]; **22.910** [2.3]; 23.470 [9.1]; 25.787 [12.8]; 30.207 (2 runs) [42.2] | 22.78-22.91 s = 2.183-2.196 M c/s in the two quiet processes. memguard SIGSTOPped the server once (5.1 s, "fast wired growth") during the warm-up in 4 of 5 processes. Scored runs were not paused |
| **36 GB, 2^28 (tier default)** | 2, plus 1 with 1 recursion worker | — | **all 3 SIGKILLed by memguard in the first scored proof**: 2 SIGSTOPs, then "STOP tier, would be stop #3, wired ≥ stop threshold (wired 24.6 GiB)", at a footprint of 25,192-26,549 MiB. Option (c) of E-W3-9(a), `SP1_WORKER_NUM_RECURSION_PROVER_WORKERS=1` and buffer 1 at 2^28, was killed the same way |
| 24 GiB, 2^28 | 3 | **17.727** (23.878 with a 5.1 s pause, 17.727, 17.600) [11.5] | **1 of 3 completed**; the other 2 were SIGKILLed in the first scored proof. The completed one: runs 2-3 unpaused, **17.60-17.73 s = 2.82-2.84 M c/s**, above M-3. Two SIGSTOPs (warm-up, scored run 1) |

Against the references (derived from the medians above; CPU 441.398 s is one run with other settings, §0.1):

| Setting | zkOP/s | × CPU (0.113 M c/s) | vs M-3 (2.7 M c/s, 18.5 s) | Blended with RISC Zero 2.72 (PLAN §8 rule) |
|---|---|---|---|---|
| 24 GB tier, 23.62 s | 2.117 M | 18.7× | 78.4 %, 5.12 s short | 2.40 M |
| 36 GB, 2^27 full settings, 22.53 s | 2.22 M | 19.6× | 82.2 %, about 4.0 s short | 2.46 M |
| 24 GiB, 2^28, 17.73 s (1 of 3 processes completed) | 2.821 M | 24.9× | 104.5 %, 0.77 s under | 2.77 M |

The worker protocol gives the same figure as the W3 gate's server test, which measured 23.340 s. The
differences are V5's merge and the load.

#### Cold and warm start (24 GB tier)

| Quantity | Warm OS shader cache | `MTL_SHADER_CACHE_SIZE=0` (cold PSOs, 2 processes) |
|---|---|---|
| `ProverClient::builder().cuda().build()` | 0.62-0.66 s (0.92 s for the first process of the session) | 0.63 s |
| First `setup` (server Setup, keys on the GPU) | 3.95-4.70 s | **28.5 / 31.5 s** |
| Warm-up proof zkop-mix(200) `stark_secs` | 2.94-3.01 s (quiet) | **5.98 s** / 19.1 s (load 6 → 31) |
| First scored proof after the warm-up | 23.55-23.66 s (quiet) | 23.58 s (cold-b). The warm-up absorbs the remaining PSO builds |
| Idle gap before the timed call (H1f) | warm-up: 4.0-4.7 s (the setup; above H1f's 2.5 s, paid in the warm-up); scored proofs: 0.60-0.69 s (execute + setup) | warm-up 28.5 s |

A cold start costs about 25 s of setup plus 3 s of warm-up, the PSO builds without an archive (O8). The
worker's warm-up proof leaves no cold cost in the scored runs. On this evidence the worker's protocol does
not need a separate PSO prewarm for scoring, but a job-deadline path would (PLAN §2.1).

#### Per-phase table (24 GB tier, `RUST_LOG=debug SP1_METAL_PROFILE=1`, load 6.7, `t24-prof-b`)

Scored proofs 1-3 took 23.66 / 23.65 / 23.71 s, the same as without logging. The figures come from
`tools/phases.py` (the W3 gate's) and `tools/phases_v8.py`.

| Phase | Per scored proof |
|---|---|
| `ProveShard` tasks (core shard, then its lift), 1 core worker, serialized | 22 tasks, sum 23.23-23.29 s, mean 1.056-1.059 s; gaps between them 0.01 s in all |
| Core part (task start → first `normalize` log line: main tracegen + core shard STARK) | sum **15.22-15.28 s**, median 0.641 s per shard |
| Lift part (normalize setup + prove) | sum **8.00-8.01 s**, median 0.364 s per shard |
| Execution (`CoreExecute`, alongside) | until +20.8-21.4 s |
| `RecursionReduce` (7 compose tasks, alongside) | the last ends 0.35 s after the last `ProveShard` (the compress tail) |

Derived: 64 % of the chain is the core shards and 34 % the lifts. Neither execution nor compose is on the
critical path (as in E-W3-3).

#### Host waits per proof (`metal-waits` line, new in V8; every process)

| Setting | Waits per scored proof | Blocked (summed over threads) | Readbacks | Launches |
|---|---|---|---|---|
| 24 GB tier | 26,504-26,508 | 20.3-22.0 s | 26,916 | 106,513 |
| 36 GB, 2^27 (either variant) | 26,471-26,487 | 19.6-21.8 s | 26,894-26,895 | 105,611-105,652 |
| 24 GiB, 2^28 | 13,450-13,457 | 15.5-21.7 s | 13,656 | 54,080 |
| warm-up zkop-mix(200), 2^27 / 2^28 | 3,569 / 2,511 | | | |

Per stage, 24 GB tier, one scored proof (`t24-prof-b` proof 2). The figures are waits / blocked time /
launches. Stages are process-wide labels (E-W2-4), so the attribution is approximate:

| Stage | Waits | Blocked | Launches |
|---|---|---|---|
| `logup_gkr_sumcheck` (host rounds) | **19,341** | 5.15 s | 62,204 |
| `commit` | 50 | **5.26 s** | 1,064 |
| `zerocheck` | 1,144 | 2.83 s | 8,642 |
| `basefold_commit_phase` | 2,288 | 1.86 s | 16,353 |
| `basefold_batch` | 51 | 1.46 s | 605 |
| `setup` (lift) | 22 | 1.14 s | 440 |
| `jagged_sumcheck` | 812 | 1.11 s | 1,587 |
| `logup_gkr_circuit` | 204 | 0.61 s | 3,393 |
| `basefold_query` | 2,390 | 0.54 s | 2,820 |
| others | under 100 each | under 0.25 s each | |

LogUp-GKR host rounds are 73 % of all host waits. Each wait is a copy wait: a blocking readback. I2c's
device rounds (opt-in, E-W2-10 a) are the measured lever for that count. 2^28 halves the per-proof count
because it has fewer and larger shards.

#### Memory (G-MEM; `metal-mem` after each proof, plus the 1 s `metal-mem-sample` curve)

| Setting | GPU-resident peak | Server `phys_footprint` lifetime max | memguard |
|---|---|---|---|
| 24 GB tier | **12.85-12.89 GiB** | **14.96-15.25 GiB** (the W3 gate measured 16.90 before V5's `MallocLargeCache=0`) | no action in 10 processes |
| 36 GB, 2^27 full settings | 13.73-13.78 GiB | 15.80-16.08 GiB | no action in 5 processes |
| 36 GB, 2^27 threshold only | 14.52-14.55 GiB | 16.48-16.68 GiB | 1 SIGSTOP in the warm-up, 4 of 5 processes |
| 24 GiB, 2^28 | 23.25-23.89 GiB | 25.49-26.24 GiB (killed at 25.0-26.8 GiB) | 2 SIGSTOPs in all 3, then SIGKILL in 2 |
| 36 GB, 2^28 | 20.6 GiB at the last sample before the kill | 22.6 GiB sampled; 25.2-26.5 GiB at the kill | 2 SIGSTOPs, then SIGKILL in all 3 |

#### What this means for E-W3-9(a) (information; the tier table is unchanged)

- At this Mac's own budget, the 2^28 default did not complete the scoring input in any of 3 processes
  under memguard.
- At 24 GiB, 2^28 completed once in 3. Unpaused, it is the fastest measured setting: 17.6-17.7 s, above
  M-3.
- Its footprint, 25.5-26.2 GiB, is above memguard's stop line. ZS3's footprint + 3 GiB rule gives
  28.5-29.2 GiB, which does not fit a 36 GB Mac's 28 GiB line.
- The 2^27 settings completed in 10 of 10 processes at 28.08 GiB, at 22.5-22.9 s. The full 24 GB-tier
  settings were about 0.3 s faster than the threshold-only variant, with 0.8 GiB less GPU-resident.
- Both were about 1 s faster than the same 2^27 settings at the 16 GiB budget (23.6 s). That gap was seen
  in 2 of 3 interleaved rounds. It is not established, but it is consistent with less pool eviction at
  the larger budget.

---

## W3b gate (2026-11-24): the merged tree with V5, V7, SEC1 and V8

Re-run of the W3→W4 gate after the W3b continuation. Everything below was measured at the gate on
`zkminer/metal` at `c268e0b45` (all 11 W3 items merged; PLAN "Errata after Wave 3b"), between 16:56 and
17:38 UTC (09:56-10:38 local). Logs: `scratch/sp1/W3/GATE-3b/` (`GATE.log` is the index, `env.sh` the
setup). Setup: the M5 Max of §0, release builds in `target-merge`, memguard running, exclusive
`gpu-run --huge` for the server runs, T2′ on a copy of the fixtures (`GATE-3b/fixtures`, E-W2-13).
**Not a quiet machine:** the one-minute load average was 3-14 (Spotlight's `mds_stores` was at about 100 % CPU when
sampled at 10:36 local; other load not identified). Each figure is from one process unless stated, so treat them as ranges, not as
quiet-machine baselines (PLAN §8).

### W3b.1 Worker scoring benchmark (`stark_secs`, V8's `metal_worker_bench.rs`)

One server process per setting, `SP1_V8_REPEAT` measurements of the worker protocol (one zkop-mix(200)
warm-up, then 3 zkop-mix(3202) proofs; the first measurement's warm-up is the process's first proof).
Every proof verified; every scored proof had 50,007,139 cycles. Derived figures use 50,007,139 / median and
the CPU's 441.398 s (§0.1, one run, other settings).

| Setting | Scored runs | Median `stark_secs` | M c/s (derived) | × CPU | vs M-3 (18.5 s) | Blended with RISC Zero 2.72 |
|---|---|---|---|---|---|---|
| 24 GB tier (16 GiB, 2^27), 3 measurements in 1 process, load 7.9 → 3.2 (`e2e/bench24-a.log`) | 23.488, 23.554, 23.547 / 23.546, 23.491, 23.522 / 23.646, 23.590, 23.562 s | **23.547 s** (medians 23.547, 23.522, 23.590) | **2.124** | **18.7×** | 78.6 %, 5.05 s short | 2.40 M |
| 36 GB budget (28.08 GiB), 2^27 full 24 GB-tier settings (E-W3-9(a) option 2), 1 measurement, load 6.7 → 5.8 (`e2e/bench36-2p27full.log`) | 22.579, 22.402, 22.425 s | **22.425 s** | **2.230** | **19.7×** | 82.5 %, 3.93 s short | 2.46 M |

V8's figures stand (24 GB tier 23.62 s headline from four processes, 36 GB 2^27 22.51-22.55 s). The gate's
24 GB-tier figure lies within V8's range of low-load medians. The 2^28 default at 36 GB was not rerun: V8
had it SIGKILLed by memguard in 3 of 3 processes.

| Quantity | 24 GB tier | 36 GB, 2^27 full settings |
|---|---|---|
| `ProverClient::builder().cuda().build()` | 1.029 s | 1.007 s |
| First `setup` (warm OS shader cache) | 3.902 s | 3.917 s |
| Warm-up zkop-mix(200) `stark_secs` | 2.928 s (first); 2.787 / 2.793 s (later warm-ups) | 2.960 s |
| Idle gap before scored calls | 0.598-0.605 s | — |
| GPU-resident peak | **12.86 GiB** | **13.74 GiB** |
| Server `phys_footprint` | 14.49 GiB after every scored proof; lifetime max **15.23 GiB** | 15.31-15.37 GiB after the scored proofs; lifetime max **16.03 GiB** |
| Host waits per scored proof | 26,508 (20.27-20.33 s blocked), readbacks 26,916, launches 106,513 | 26,486 (19.58 s blocked), launches 105,611 |
| memguard | no action | no action |

Cold start, the per-phase table and the 2^28 runs were not rerun; V8's sections above stand.

### W3b.2 Groth16 through the server with the Metal shrink and wrap (V5's `metal_wrap.rs`)

zkop-mix(200), 16 GiB budget (24 GB tier), 2 Groth16 proofs in one server, `gpu-run --huge`, load about 3
(`e2e/g16-srv16-2.log`, samples `.mem`). Both verified with the node verifier; the 356-byte on-chain seal was
accepted and an altered seal and altered public values were rejected; the test asserted after each proof
that the server freed the Metal wrap prover's trace buffer.

| Quantity | Run 0 | Run 1 |
|---|---|---|
| Server start + Setup | 4.590 s | — |
| Compressed (client) | 2.944 s | 2.958 s |
| Groth16 (client) | **27.266 s** | **26.570 s** |
| Wrap time = Groth16 − compressed (derived) | 24.32 s | 23.61 s |
| gnark helper phase (`gnark_all.py`) | 16.8 s | 17.0 s |
| Release before gnark | GPU-resident 10.56 → 4.32 GiB in 852 µs | 10.45 → 4.21 GiB in 825 µs |
| Server `phys_footprint` after the Groth16 | 5.20 GiB | 5.09 GiB |
| Group peak (server + helper, sampled each second) | 18.20 GiB | 18.09 GiB |

GPU-resident peak over the process 13.16 GiB; helper peak 13.00 GiB; memguard no action. These match V5's
fix-round-4 runs at the same budget (26.46-28.50 s, 5.09-5.21 GiB, group peak 18.15-18.36 GiB).

### W3b.3 T2′ on the merged tree (det = `T2P_DET=1`)

| Run | Result | Time |
|---|---|---|
| core shard, det, fib / zkop, 2 runs each | 2/2 accepted, bytes equal to `cpu-det` | `prove` 0.33 s / 0.58 s (run 1) |
| whole compressed proof, det, fib / zkop-mix(200), 2 runs each | 2/2 byte-equal to `compress-cpu-det`, repeat identical | 1.69 s / 2.73 s (run 1) |
| chained shrink-wrap, det, fib / zkop, 2 runs each | **2/2 byte-equal to `shrinkwrap-cpu-det`**, repeat identical | 7.83 s / 7.83 s (run 1) |
| wrap shard, det, zkop, 2 runs | 2/2 accepted, repeat identical | 7.43 s setup + prove |
| chained shrink-wrap, race, zkop, 1 run | verifies | 7.76 s |
| worker builder at 10.7 GiB (`compress-refuse`, zkop) | refused with the budget error, nothing allocated, no panic | — |
| G-VAL (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`), chained shrink-wrap, det, fib, 1 run | accepted byte-equal; validation banner present; no validation message, fault word or pointer report | 11.76 s |

### W3b.4 Gate test status

- `cargo test --release -p sp1-gpu-sys --no-fail-fast` under `gpu-run --light`: **341 passed, 1 failed, 50
  ignored** (37 binaries). The failure is `free_live_blocks` again (a 1 GiB allocation over the 2 GiB light
  budget); it passes under exclusive `gpu-run`. Strict ABI (`SP1_METAL_ABI_STRICT=1`): 333/333 symbols,
  `metal_kernel_table` 11/11 (273 getters declared, 177 live, 149 ported). H3 scan **78 sites, 78 armed**.
- `T3-status.md` rewritten from a full run at `c268e0b45` (3 `--only` groups, 6.0 + 2.6 + 2.6 min):
  **614 rows, 506 pass, 0 fail, 22 unported, 86 ignored** (W3 gate: 600 / 498 / 0 / 22 / 80).
- `make metal-gates` split per setting, `SP1_METALLIB` = the cargo-built library (`sp1-gpu-sys-a84473be45411a47`),
  `IR_SCAN_JOBS=8`, all at `c268e0b45`: **verdict PASS**. `ir-O0` 310 s, `audit-O0` 63 s, `lib-O0` 53 s,
  the other steps 1-20 s. The first `S=O0 STEPS="audit lib"` call ran before `STEPS=ir` and failed with
  "no such file: …/ir/O0"; it passed when rerun after `ir` (PLAN "Errata after Wave 3b").
- C1 preflight (`--allow-dirty`, only the gate's doc edits, `target-merge/` excluded): lockfile pass, audit
  pass (291 files), `cargo check` cuda / hip / sycl pass (21-22 s each; sp1-sdk now in the check set). Linux
  cross check of sp1-gpu-sys and sp1-recursion-gnark-ffi pass; `cargo +1.97.1 fmt --check` clean on the
  touched crates. The Linux and Windows builds are still OWNER-BLOCKED (E-W1b-1).

---

## Groth16 (W5 B6, 2026-11-28): Metal Groth16 vs CPU gnark, cold and warm, memory, determinism

Item measurements of B6 (`notes/B6.md`), not a gate run. Tree: `zkminer/metal` at `6c3278c1f` (W5 B0-B5 and
SB1 merged; B5's shipped defaults: gnark's GPU prover on the Metal entry points **in the server's Groth16
helper** on the 32 GB+ tiers, gnark's CPU prover on the 24 GB tier unless `SP1_METAL_GROTH16=helper`).
Release server built in `deps/sp1-wt-B6` with Rust 1.100.0 and Go 1.26.11 (sha256 `e14975b9c7bbf161…`,
minimum macOS 26.0). Machine of §0, macOS 27.2.1, memguard running (no action in any run below), every run
under exclusive `gpu-run --huge`, one heavy process at a time. **Not a quiet machine:** one-minute load
average 2.3-7.9 at the start of the runs. Logs `scratch/sp1/W5/B6/logs/` (`g16-*`, `wb-*`, `det20-*`),
`scratch/sp1/W5/B6/kitlogs/` (the real `zkminer benchmark`); per-proof tables by `tools/b6sum.py`.

Terms:
- **gnark phase** = the server's "Proving Groth16 with ... helper" line to the helper's exit line
  (`Groth16 helper: lifetime peak ...`): helper start, pk + stripped-R1CS reads, solve, prove, the proof's
  check against the vk, exit. This is what PLAN §6 W5 calls "Groth16"; the client figures below add the
  STARK part of the request (core + compress, shrink + wrap STARK).
- **Generating proof** = gnark-ffi's own line: solve + computeH + MSMs + assembly + vk check, without the
  reads and the process start.
- **wrap (by difference)** = client Groth16 − client compressed, the zk-miner worker's wrap figure
  (shrink + wrap STARK + gnark phase).
- **Group bound** = helper `ri_lifetime_max_phys_footprint` + the server's `phys_footprint` at that time
  (B5's method, PLAN E-W5-B5-3 as proposed); peaks in GiB.

### Groth16 time, warm (shader cache warm; every proof is a new helper process)

| Setting | Prover | n | gnark phase s | Generating proof s | solve / computeH / G1 MSMs / all MSMs s | reads (R1CS + pk) s | client Groth16 s, zkop-mix(200) | wrap by difference s, zkop-mix(3202) |
|---|---|---|---|---|---|---|---|---|
| 2^28 tier (28.08 GiB budget) | **Metal helper** (default) | 7 | **7.43-7.56** (first proof of a newly built binary: 8.54) | 5.70-5.82 (6.21) | 3.35-3.41 / 0.39 / 1.10-1.28 / 1.89-2.03 | 1.64-1.69 (2.26) | **17.67-17.70** (first in a new server: 19.52) | **14.86-15.79** (4 proofs) |
| 2^28 tier | CPU gnark (`SP1_METAL_GROTH16=cpu`) | 3 | 13.76-13.80 | 12.01-12.09 | — | 1.65-1.68 | 23.85-23.91 | — |
| 24 GB tier (16 GiB budget) | Metal helper (opt-in, `SP1_METAL_GROTH16=helper`) | 5 | **7.44-7.82** | 5.75-6.09 | 3.34-3.42 / 0.38-0.43 / 1.18-1.54 / 1.98-2.29 | 1.63-1.83 | **18.27-18.47** | 15.15-16.25 (2 proofs) |
| 24 GB tier | CPU gnark (the tier's default) | 3 | 15.75-15.85 | 14.08-14.13 | — | 1.61-1.65 | 26.35-26.45 | — |

Derived: the Metal gnark phase is **1.84×** faster than CPU gnark in the same server at 2^28 (7.50 vs 13.78 s,
mid-range) and **2.07×** at the 16 GiB budget; against PLAN §1's CPU figure of **22.7 s per proof** (standalone
gnark with the full R1CS read, 9.3 s of it) it is **3.0×**, and against the 21-23 s gnark figure of earlier
waves 2.8-3.1×. Client Groth16 per proof: **−6.2 s** at 2^28, **−8.0 s** at 16 GiB.

The rest of the 17.7 s request at 2^28: core + compress of zkop-mix(200) 2.25-2.31 s, shrink + wrap STARK
7.63-7.89 s (8.40 s in a server's first Groth16), the release before gnark 2-14 ms.

### Groth16 time, cold

| Case | gnark phase s | G1 MSMs s | client Groth16 s (zkop-mix(200)) | note |
|---|---|---|---|---|
| Cold PSOs (`MTL_SHADER_CACHE_SIZE=0`, every helper compiles its MSM/NTT pipelines), 2 proofs | **17.07 / 17.24** | 10.63 / 10.70 | 33.45 (first, incl. the server's own cold STARK PSOs) / 28.09 | Setup 20.83 s instead of 4.54 s. In a real install only the first helper after a new metallib or a cleared shader cache pays this (B5: later helpers 0.92-1.08 s of G1 MSMs); the worker's warm-up does not run a Groth16 |
| First Groth16 in a new server, warm shader cache | 7.51-7.82 (8.54 for the first helper of a newly built binary) | 1.20-1.54 | 19.52 (shrink/wrap provers built lazily on the first Groth16: +0.7 s of STARK) | |
| Warm (later Groth16s in the server) | 7.43-7.65 | 1.10-1.28 | 17.67-17.70 | |

### Against PLAN §6 W5's goal (not met)

Goal: "solve + prove 13.3 s → under 3 s; total Groth16 under 5 s with a warm persistent server". Measured:
solve + prove ("Generating proof") **5.70-6.09 s**, gnark phase **7.43-7.82 s**: the "under 5 s" target is
**not met**. Where the 7.5 s go (warm, 2^28): process start and arming ~0.05 s, reads 1.65 s, gnark's solve
3.4 s (GC-throttled under the helper's 12 GiB heap cap; B5: 1.76 s without the cap at +2.6 GiB group
peak), computeH 0.39 s, G1 then G2 MSMs 1.9-2.0 s serially, assembly and vk check ~0.3 s. B4's warm
in-process prover (4.2 s, not re-measured) is the only placement under 5 s and holds 32 GiB after the proof
(B5), so it is not shipped. W6 leads are in B5's note (overlap G1/G2, solve without the GC throttle where
memory allows, a warm or prestarted helper).

### Memory (G-MEM; GPU-resident is the binding metric)

| Setting | Prover | Helper GPU-resident peak | Helper lifetime peak `phys_footprint` | Group bound | Server during gnark | Server GPU-resident peak in the request (zkop-mix 200 / 3202) | Server `phys_footprint` lifetime max (200 / 3202) |
|---|---|---|---|---|---|---|---|
| 2^28 (28.08 GiB) | Metal helper | **4.29 GiB in all 15 Metal proofs** (all settings) | 15.25-15.62 GiB | **20.28-20.65 GiB** (10 proofs) | 5.02-5.06 GiB; GPU-resident 4.10-4.21 GiB after the release (9.2-9.8 → 4.1-4.2 GiB in 5-14 ms) | 14.82 / 16.52 GiB | 16.68-16.77 / 19.98-20.01 GiB |
| 2^28 | CPU gnark | — | 14.44-14.67 GiB | 19.47-19.70 GiB | 5.03-5.04 GiB | 14.80 GiB | 16.66 GiB |
| 16 GiB | Metal helper (opt-in) | 4.29 GiB | 15.30-15.62 GiB | **20.41-20.83 GiB** (5 proofs) | 5.10-5.27 GiB (10.4-10.6 → 4.2-4.3 GiB in <1 ms) | 13.16 / 13.38 GiB | 15.07 / 15.54 GiB |
| 16 GiB | CPU gnark (default) | — | 13.04-14.21 GiB | 18.24-19.30 GiB | 5.08-5.20 GiB | 13.16 GiB | 15.06 GiB |

Against zk-miner's admission figures (ZS3): 2^28 server + helper 21.75 GiB, highest measured Metal bound
20.65 GiB (**1.10 GiB** margin; B5's worst case 21.19 GiB stands). 2^27 20.25 GiB: the Metal helper at the
16 GiB budget measures **20.41-20.83 GiB, above it**, so the 24 GB tier's CPU default (18.24-19.30 GiB)
stays right (PLAN E-W5-B5-2 as proposed). A real 24 GB Mac is not simulated (host 36 GB; only the GPU
budget is).

### G-BUD

- 24 GB-tier budget (`--budget 16G`): Metal opt-in 3 + 2 proofs and CPU default 3 proofs pass, all verified;
  memguard no action.
- 16 GB budget (10.7 GiB, `--budget 11489037516`): **clean refusal at Setup**, no panic in the server,
  nothing allocated: "Metal GPU working-set budget 10.69 GiB (11489037516 bytes) is below the SP1 Metal
  prover's minimum of 14.00 GiB: Macs with 16 GB of memory are not supported (24 GB or more is required)".

### Determinism (fixed-randomness mode, 20×)

B4's byte oracle (`gnark-ffi` test `metal_proofs_with_fixed_blinding_equal_cpu_gnark`, feature
`groth16-fixed-blinding`) on the **helper's entry** (`ProveGroth16Bn254WithR1cs` + stripped circuit + the Metal
hooks, gnark's solver, `GOMEMLIMIT=12GiB`, as the helper proves): 2 witnesses (the circuit's shipped witness
and a real zkop-mix wrap witness) × 4 fixed blindings × **20 repeats = 160/160 proofs byte-equal** (`raw_proof`,
`encoded_proof`, public inputs) to CPU gnark's references, so the 20 runs of each case are byte-identical
(4 processes × `SP1_B4_REPEAT=5`, 276-278 s each, peak footprint 17.91-17.99 GB). Positive control
(`SP1_B4_CONTROL=swap-blinding`): fails with "raw_proof differs". With real randomness the proofs differ by
design and every one of the 15 product-path Metal proofs above verified (node verifier; on-chain seal
accepted, altered seal rejected).

### Through the zk-miner worker

- **Worker path, zkop-mix(3202)** (`sp1-sdk` test `metal_worker_zkop_mix_compressed_and_groth16`, new in B6:
  `benchmark_program`'s compressed + Groth16 wrap measurement plus the job path's Groth16 checks). 2^28:
  `stark_secs` 18.34 / 18.94 / 18.42 / 18.94 s, Groth16 34.13 / 33.88 / 34.09 / 33.80 s, **wrap 14.86-15.79 s**;
  16 GiB, Metal opt-in: `stark_secs` 23.56 / 24.14 s, Groth16 39.81 / 39.29 s, wrap 15.15 / 16.25 s. Every proof
  verified, Groth16 public values equal the execution's, 356-byte seal accepted, Metal prover asserted from
  the server log per proof. Group bound 20.33-20.65 GiB (2^28), 20.56-20.77 GiB (16 GiB).
- **Real `zkminer benchmark`** (dispatcher → worker → server; W4b gate's worker `eb3a0e7e…` and dispatcher
  in a scratch kit HOME, SP1 only, this item's server as the bundled `sp1-gpu-server-metal`, the gate's
  `clean.sh` environment, `ZKMINER_SP1_METAL=1` for the run): rc 0, 210.9 s, the worker chose 2^28. zkop-mix
  `stark_secs` 18.58 / 18.58 / 18.66 s, **median 18.58 s = 2.69 MzkOP/s** (W4b gate 18.52 s). **Groth16 wrap
  15.61 s** (chacha-mix, by difference; the W4b gate measured **22.15 s** with CPU gnark: **−6.54 s, −30 %**);
  its gnark phase about 7.9 s, Generating proof 6.18 s, helper GPU-resident 4.29 GiB, lifetime 15.51 GiB, the
  Metal prover armed once, one GPU proof checked, no CPU fallback. Sampled peaks: SP1 group 20.50 GiB,
  server 20.43 GiB (its lifetime max 21.16 GiB, in the STARK programs), wired 20.71 GiB, no swap growth.

### SB1's cost (W5, `notes/SB1.md` §5; the SIMD-group-barrier removal in the warp challenger)

Item measurements of SB1 (M5 Max, load 2.7-10, not a quiet machine), old (`c371a7e04`) against new library,
interleaved:
- `challenger_replay_duplex_batch`, warp mode, 1000 programs: 389.5 → 392.1 µs per launch (median), **+0.7 %**,
  the same sign in every round; the one-thread modes are unchanged (noise).
- GKR device-round fix-and-sum launches (finalize included): within ±1.5 %.
- Jagged eval stage at fixture scale (contains `bp_cached_interpolate_kernel_duplex` every round): 7.276 →
  7.287 ms median, +0.15 % (noise).
- **E2E** `stark_secs`, zkop-mix(3202), 24 GB tier (16 GiB budget, 2^27), V8's protocol, A B A B: W4b server
  23.554 s, SB1 server **23.568 s** (median of 4 each), **+0.06 %**, inside A's own spread (0.22 %): no
  measurable cost. The 2^28 tier was not A/B'd for SB1; the W5 gate's 2^28 `stark_secs` (below, all of W5
  merged) is 18.69 / 18.95 s against the W4b gate's 18.52 s median and B6's 18.34-18.94 s.

### W5 gate re-run (2026-11-28, `zkminer/metal` at `59a470175`)

Gate runs on the merged tree (all of W5: B0-B6 and SB1), not item measurements. Release server built in
`target-merge` at `59a470175` with Rust 1.100.0 and Go 1.26.11 (sha256 `211d74de2ab7bf5b…`, minimum macOS 26.0).
Every run under exclusive `gpu-run --huge`, memguard running (no action), one heavy process at a time, load
3.9-7.2 at the ends of the runs. Logs `scratch/sp1/W5/GATE/e2e/` (`wb-*`) and `scratch/sp1/W5/GATE/det/`.

| Run | Prover | Proofs | `stark_secs` s | Groth16 job s (client, compressed + Groth16 from execution) | wrap by difference s | gnark phase s | helper lifetime peak GiB | helper GPU-resident GiB | group bound GiB |
|---|---|---|---|---|---|---|---|---|---|
| Worker path zkop-mix(3202), 2^28 (no budget: 28.08 GiB) | Metal helper (default) | 2 | 18.692 / 18.946 | **34.210 / 34.599** | 15.52 / 15.65 | 7.43 / 7.19 | 15.61 / 15.29 | 4.29 / 4.29 | **20.65 / 20.33** |
| same, `SP1_METAL_GROTH16=cpu` (revert knob) | CPU gnark | 1 | 18.471 | 39.989 | 21.52 | 13.76 | 13.20 | — | 18.25 |
| same, 24 GB tier (`--budget 16G`, 2^27), shipped default | CPU gnark (tier default) | 2 | 23.607 / 23.865 | 47.442 / 47.413 | 23.84 / 23.55 | 15.75 / 15.72 | 13.05 / 14.00 | — | 18.32 / **19.16** |

Every proof verified, public values equal the execution's, 356-byte seal accepted, and the server log named
the prover the test expected (`gnark with the Metal GPU hooks, in its helper (the Metal tier's default
(groth16_gpu = true))`; `gnark CPU (SP1_METAL_GROTH16=cpu)`; `gnark CPU (the Metal tier's default
(groth16_gpu = false))`). The 24 GB tier's highest bound, 19.16 GiB, is under zk-miner's 20.25 GiB 2^27 figure
(1.09 GiB margin); the 2^28 Metal bound 20.65 GiB is under 21.75 GiB (1.10 GiB margin; B5's worst case
21.19 GiB stands).

B4's byte oracle at the gate (`GOMEMLIMIT=12GiB`, the circuit's shipped witness and the real wrap witness ×
4 fixed blindings): **8/8 byte-equal on the helper's entry** (6.87-7.16 s wall per proof, peak footprint
17.92 GB) and **8/8 on B4's entry** (gnark's solve with the full circuit, 12.8-12.9 s wall, 20.09 GB). Real
randomness on the helper's entry: 2/2 verify with gnark and sp1-verifier, the 356-byte on-chain seal is
accepted by `Groth16Verifier::verify` and the altered seal and public values are rejected. Not re-run at the
gate: cold PSOs (B6's 17.07 / 17.24 s gnark phase stands), the 20× determinism (B6's 160/160), the 16 GiB Metal
opt-in and the real `zkminer benchmark` (B6: Groth16 wrap 15.61 s).

## Groth16 after W6 G16 (2026-11-28; item measurements, `notes/G16.md`)

Item measurements of G16, not a gate run. A = `4e7fcea19` (W5 merged), B = `sp1metal/G16` `d303cdfec`; both release
servers built in `deps/sp1-wt-G16` (Rust 1.100.0, Go 1.26.11). Interleaved A/B under exclusive `gpu-run --huge`,
memguard running (no action), one heavy process at a time; **not an idle machine** (another W6 agent's server
between lock holds; 1-minute load 2.5-7.3). Logs `scratch/sp1/W6/G16/logs/`.

| Setting (worker path, zkop-mix(3202); 6 rounds per variant from 3+3 processes) | `stark_secs` A → B | E2E Groth16 job A → B | gnark phase A → B | helper lifetime peak A → B (GiB) | group bound A → B (GiB) |
|---|---|---|---|---|---|
| 2^28 (`--no-budget`, `GPU_RUN_SP1_CEILING=0`: 28.08 GiB), Metal helper (default) | 18.787 → 18.663 (−0.7 %, noise) | **33.889 → 31.712** (−6.4 %) | **7.460 → 5.245** (−29.7 %) | 15.27 → 14.41 | 20.32 → **19.46** |
| 16 GiB budget (24 GB tier), CPU gnark (default) | 23.752 → 23.775 (+0.1 %, noise) | 47.790 → 47.581 | 15.91 → 15.96 | 13.95 → 13.87 | 19.16 → 19.08 |
| 16 GiB budget, Metal helper opted in (1+1 processes) | 23.715 → 23.768 | 39.32 → 37.02 | 7.56 → 5.22 | 15.50 → 14.16 | 20.49 → **19.37** |

Medians; ranges in the note. Peak GPU-resident of the helper 4.29 GiB in every Metal proof, A and B. Standalone
helper (B5's protocol, 6+6 interleaved): wall 7.271 → **5.201 s**, solve 3.361 → 1.702 s, "Generating proof" 5.506 →
3.986 s. Cold PSOs (`MTL_SHADER_CACHE_SIZE=0`): standalone helper 17.29 s → **12.09-12.13 s**. The PLAN W5 goal
"under 5 s" is still not met (5.25 s warm gnark phase).

## O2: fewer host waits (W6, 2026-11-29; `notes/O2.md`)

Interleaved A/B, zkop-mix(3202) compressed `stark_secs` through V8's worker benchmark, one process per run
under exclusive `gpu-run --huge`, 3 processes x 3 scored proofs per arm after a discarded warm-up process.
A = `zkminer/metal` `8fe528111`, B = `sp1metal/O2` (device GKR rounds by default on M5, batched FRI
commit-phase and query readbacks). Load average 2-10 (other W6 agents), not a quiet machine.

| setting | A median (range) | B median (range) | B vs A | host waits/proof A -> B | GPU-resident peak A / B | `phys_footprint` max A / B |
|---|---|---|---|---|---|---|
| 2^28 (32-48 GB tier) | 18.651 s (18.473-18.772) | **17.347 s** (17.220-17.492) | -6.99 % | 13,470 -> 3,572 | 16.86 / 16.86 GiB | 20.21 / 20.19 GiB |
| 16 GiB (24 GB tier) | 23.628 s (23.567-32.117) | **21.328 s** (21.299-22.652) | -9.73 % | 26,508 -> 6,963 | 12.86 / 12.86 GiB | 15.22 / 14.99 GiB |

GPU idle per proof (timeline, proofs 2-3): 2^28 7.31 -> 5.95 s, 16 GiB 6.74 -> 3.99 s; GPU busy +0.28 /
+0.48 s (the device finalize). The FRI part alone (B with `SP1_METAL_GKR_DEVICE_ROUNDS=0`): 18.338 s
(-1.68 %) and 23.153 s (-2.01 %).

O2 fix round 1, re-measured on the new tip (A = `zkminer/metal` `baac0f4d0`, with O4; B = `sp1metal/O2`
`1fa647e4a`, the merge of that tip; both servers built in the O2 worktree, same flags), same method. Load
average 2-21 (other W6 agents); processes whose 3 scored proofs spread by more than 5 % (a load surge
mid-run: two A and one B at 2^28, one A at 16 GiB) are set aside (all-runs medians in `notes/O2.md`:
-7.41 % / -10.45 %); the kept ones are:

| setting | A median (range) | B median (range) | B vs A | host waits/proof A -> B | GPU-resident peak A / B | `phys_footprint` max A / B |
|---|---|---|---|---|---|---|
| 2^28 (32-48 GB tier) | 17.725 s (17.565-17.955, n = 9) | **16.535 s** (16.314-16.664, n = 12) | -6.71 % | 13,470 -> 3,572 | 16.89 / 16.94 GiB | 20.51 / 20.34 GiB |
| 16 GiB (24 GB tier) | 22.143 s (22.100-22.260, n = 9) | **19.858 s** (19.821-19.908, n = 12) | -10.32 % | 26,508 -> 6,963 | 12.87 / 12.89 GiB | 15.21 / 15.06 GiB |

Memory peaks are maxima over every process of the arm (5-6 at 2^28, 4-5 at 16 GiB); A and B overlap
(run-to-run spread ~0.1-0.3 GiB), no P4 change.

Against the current tip `8cf587e60` (O11 merged; B = `1cd2a607d`), same method and rule, load 2.0-14.6:

| setting | A median (range) | B median (range) | B vs A | host waits/proof A -> B | GPU-resident peak A / B | `phys_footprint` max A / B |
|---|---|---|---|---|---|---|
| 2^28 (32-48 GB tier) | 17.805 s (17.703-18.268, n = 9) | **16.627 s** (16.360-16.750, n = 12) | -6.62 % | 13,470 -> 3,572 | 16.96 / 16.84 GiB | 20.32 / 20.25 GiB |
| 16 GiB (24 GB tier) | 22.135 s (22.088-22.227, n = 9) | **19.865 s** (19.828-19.943, n = 15) | -10.26 % | 26,508 -> 6,963 | 12.89 / 12.86 GiB | 15.24 / 15.23 GiB |


## O7: core/lift overlap (W6, 2026-11-29)

Interleaved A/B, zkop-mix(3202) compressed `stark_secs` through V8's worker benchmark, one process per run
under exclusive `gpu-run --huge`, a discarded warm-up process per setting, A and B alternating (ABBAAB...).
A = `zkminer/metal` `7d2ea5976` (O2 merged), B = `sp1metal/O7` `c662a6ffe` (overlap on in every tier; the
shipped head turns it on only with the 2^28 settings, so B is the shipped binary at 2^28 and the opt-in
`SP1_METAL_CORE_OVERLAP=1` elsewhere). Load average 2-15 (other W6 agents); processes whose 3 scored proofs
spread by more than 5 % are set aside (`notes/O7.md` has every process).

| setting | A median (range) | B median (range) | B vs A | GPU-resident peak A / B | `phys_footprint` max A / B | default |
|---|---|---|---|---|---|---|
| 2^28 (32-48 GB tier) | 16.478 s (16.259-16.798, n = 9) | **15.637 s** (15.454-16.065, n = 9) | **-5.10 %** | 16.98 / 16.90 GiB | 20.44 / 20.36 GiB | **on** |
| 16 GiB (24 GB tier) | 19.982 s (19.916-20.152, n = 6) | 18.570 s (18.331-18.979, n = 9) | -7.07 % | 12.86 / **12.91** GiB | 15.23 / **15.32** GiB | off (owner) |
| 2^27 on 28 GiB (`SP1_METAL_TIER_SETTINGS=2^27`) | 18.849 s (18.740-22.018, n = 12) | 17.731 s (17.319-18.063, n = 9) | -5.93 % | 13.77 / **14.06** GiB | 16.14 / **16.20** GiB | off (owner) |

The 16 GiB and 2^27 peaks are the allocator's cache after the proof (peak = resident at the proof's
end), 0.05 / 0.3 GiB more blocks kept with the overlap. Shipped head with its defaults (`218fa3816`),
one process each: 2^28 15.951 s (overlap on), 16 GiB 19.899 s (off, as A). Worker-path compressed +
Groth16 at 2^28 with the overlap: verified, Groth16 job 33.69 s (one run).

## Wave 6 gate (2026-11-29, `zkminer/metal` at `d67ec92bc`): net A/B against the W6 start `4e7fcea19`

Gate runs, M5 Max 36 GB, macOS 27.2.1. **Quiet machine**: no other agent or build ran during the timed runs;
1-minute load 1.7-3.6 at run starts, the floor being two system daemons (`audiomxd`, `configd`, about 1.1
cores together, present all session, no sudo to stop them). Every timed run under exclusive `gpu-run --huge`,
memguard running (no action in any gate run). Old = a release server built from `4e7fcea19` in a separate
scratch target (`scratch/sp1/W6/GATE/target`, deleted after the runs); new = the merged tree's server
(`target-merge`, = merge-O7's `server-post`). The client (V8's `metal_worker_bench`) is the same binary for
both. Logs and scripts: `scratch/sp1/W6/GATE/` (`GATE.log` is the index).

### W6.1 Worker scoring benchmark (`stark_secs`, zkop-mix(3202) compressed, 50,007,139 cycles)

One warm-up process (old) per setting discarded, then old new / new old / old new, 3
processes per arm, 3 scored proofs each.

| setting | old `4e7fcea19` median (range, n) | new `d67ec92bc` median (range, n) | new vs old | M c/s old → new | GPU-resident peak old / new | `phys_footprint` lifetime max old / new |
|---|---|---|---|---|---|---|
| 2^28 (`--no-budget`, `GPU_RUN_SP1_CEILING=0`: 32-48 GB tier, 28.08 GiB) | 18.525 s (18.342-18.684, 9) | **14.696 s** (14.502-14.806, 9) | **-20.67 %** | 2.699 → **3.403** | 16.25-16.85 / **14.98-15.77** GiB | 19.27-20.26 / 19.41-20.16 GiB |
| 16 GiB budget (24 GB tier, 2^27) | 23.617 s (23.576-23.661, 9) | **19.706 s** (19.658-19.734, 9) | **-16.56 %** | 2.117 → **2.538** | 12.85-12.86 / **12.71-12.76** GiB | 14.73-14.97 / 14.58-15.13 GiB |

Per-process medians: old 2^28 18.421 / 18.525 / 18.385, new 14.696 / 14.618 / 14.730; old 16 GiB 23.638 /
23.617 / 23.615, new 19.681 / 19.719 / 19.702. Every new proof is faster than every old proof at both settings.
Peaks are within the 36 GB and 24 GB tier figures above (W5 gate / O2 / O7 rows); the GPU-resident peak at 2^28
fell by about 1 GiB (O6 drops the re-encode buffers). The new 16 GiB `phys_footprint` max (15.13 GiB, one
process) is inside the 24 GB tier's 14.96-15.25 GiB.

### W6.2 Per-item gains (each item's merge-gate A/B against the tip before it; `scratch/sp1/W6/merge-<ID>.log`)

| item (merge) | what | 2^28 at its merge | 16 GiB (item's own A/B) | default |
|---|---|---|---|---|
| G16 (`b4039facb`) | Groth16 helper latency (key read after solve, setup beside the R1CS read) | +0.07 % (noise) | +0.1 % (noise) | on |
| O1 (`8fe528111`) | profiling: per-kernel profile, timeline, per-task stages, LEADS.md | +0.55 % (noise; off by default) | -0.13 % | tooling off |
| O4 (`baac0f4d0`) | NTT tile 256 threads + register rounds, twiddles, lazy Poseidon2 KB16 internal layer | **-4.8 %** | -6.1 % | on |
| O11 (`8cf587e60`) | commit-only preprocessed cache | +0.44 % (noise; knob off) | knob on: -3.49 % | off (owner) |
| O2 (`7d2ea5976`) | fewer host waits: LogUp-GKR device rounds on M5 (P5), FRI deferred readbacks | **-7.33 %** | -10.26 % | on (M5 family only) |
| O6 (`b78ad89c2`) | FRI fold-window openings (no per-round re-encode), node fold | **-5.93 %** | -0.89 % | on |
| O7 (`d67ec92bc`) | core/lift overlap (2 core workers behind a core-stage gate) | **-5.24 %** | opt-in: -7.07 % | on at 2^28 only |

The product of the 2^28 gate deltas (-21.4 %) and of the 16 GiB item deltas with their shipped defaults
(-16.5 %) agree with the net A/B above (-20.7 % / -16.6 %).

### W6.3 Groth16 through the worker path (B6's `metal_worker_zkop_mix_compressed_and_groth16`, 2^28)

2 processes per arm with `SP1_B6_REPEAT=3` (6 rounds each; old-1 with 1 round discarded as warm-up), order
new old old new; every round verified, public values equal, 356-byte seal accepted. Medians (ranges).

| | old `4e7fcea19` | new `d67ec92bc` | new vs old |
|---|---|---|---|
| **E2E Groth16 job** (client: execute, compressed, Groth16 wrap) | 34.034 s (33.84-34.35) | **27.651 s** (27.58-28.19) | **-18.8 %** |
| server core + compress | 18.575 (18.41-18.70) | 14.625 (14.52-14.71) | -21.3 % |
| shrink + wrap STARK | 7.800 (7.64-8.03) | 7.680 (7.57-8.04) | -1.5 % |
| **gnark phase (warm, helper)** | 7.545 (7.44-7.56) | **5.245** (5.16-5.40) | **-30.5 %** |
| R1CS + pk reads / solve / MSMs | 1.69 / 3.36 / 2.01 | 1.48 / 1.71 / 1.84 | |
| "Generating proof" | 5.765 | 4.090 | -29.1 % |
| helper lifetime peak / GPU-resident | 15.43 / 4.29 GiB | 14.40 / 4.29 GiB | |
| group bound (helper + server) | 20.34 GiB (20.30-20.67) | **19.45 GiB** (19.43-19.46) | -0.89 GiB |

One new round's client compressed proof (the second of new-3) took 20.43 s against 14.73-15.18 s for the other
five; its server core + compress stayed at 14.66 s and its job time was normal (27.90 s), so it is client-side
and not in the medians' outcome. The PLAN W5 goal "under 5 s" is still missed by 0.25 s (E-W5-3, E-W6-3).

### W6.4 Host waits per proof (`metal-waits`, `SP1_METAL_PROFILE=1`, one process per arm, scored proofs)

| setting | old waits (blocked s) | new waits (blocked s) |
|---|---|---|
| 2^28 | 13,468-13,471 (16.39-16.68) | **3,467-3,471** (13.71-13.80) |
| 16 GiB | 26,508 (20.34-20.37) | **6,759** (16.57-16.60) |

New-tree timeline at 2^28 (`SP1_METAL_TIMELINE`, O1's `timeline.py`, proofs 1-3): wall 14.56-14.75 s, GPU busy
10.68-10.76 s, **GPU idle 3.88-3.99 s (26.7 %)**, of which residency-set commits **2.48-2.53 s**, waits on
copies (readbacks) 0.95 s, allocator drains 0.32-0.35 s, host 0.11-0.15 s. Per kind: core 7.19 s, lift 1.28 s,
compose 0.59 s, two shards in flight (O7) 5.28 s.

### W6.5 O12: sustained run (10+ back-to-back proofs in one server, 2^28)

One server (new), `SP1_V8_REPEAT=4`: 4 × [zkop-mix(200) warm-up + 3 scored zkop-mix(3202)], 16 compressed proofs
back to back, all verified, load 2.6-3.6. Footprint sampled at 10 Hz, thermal state every 5 s
(`NSProcessInfo.thermalState`, `pmset -g therm`; `scratch/sp1/W6/GATE/o12/`).

| | value |
|---|---|
| `stark_secs`, 12 scored proofs in order | 14.789 14.637 14.457 / 14.569 14.770 14.565 / 14.543 14.595 14.786 / 14.668 14.607 14.764 |
| drift | first 3 median 14.637 s, last 3 median 14.668 s (+0.2 %); range 14.457-14.789 s (2.3 %): **none** |
| `phys_footprint` at proof end | 12.44-13.59 GiB (13.13 after proof 1, 13.59 after the last); no trend |
| `phys_footprint` lifetime max | 19.56 GiB after proof 1, 20.44 GiB after proof 2, then flat through proof 15 |
| GPU-resident peak | 16.02 GiB (reached in proof 2, flat after) |
| thermal state | **nominal** in all 39 samples and before/after; `pmset`: no thermal or performance warning |
| idle after `Destroy` | not settled: the test drops its keys and the server ends 0.5 s later; the sampler saw 12.46 → 11.65 GiB in the last 0.45 s (hand-off: a pause after `Destroy` in the test) |

The 20.44 GiB lifetime max is the top of the O7 row's 2^28 range (20.36-20.44 GiB) and is reached by the second
proof, not by accumulation.

### W6.6 Opt-in knobs at the 16 GiB budget, re-measured on the merged tree (owner decisions, P4)

Interleaved (base ovl co both / both co ovl base), 2 processes per arm, n = 6, load 2.1-4.3.

| arm | `stark_secs` median (range) | vs base | GPU-resident peak | `phys_footprint` max |
|---|---|---|---|---|
| base (shipped defaults) | 19.694 s (19.633-19.764) | | 12.74 GiB | 15.10 GiB |
| `SP1_METAL_CORE_OVERLAP=1` (O7) | 18.343 s (18.182-18.434) | **-6.86 %** | 12.91 GiB | 15.08 GiB |
| `SP1_METAL_PREP_CACHE_COMMIT_ONLY=1` (O11) | 19.015 s (18.930-19.094) | **-3.45 %** | 12.74 GiB | 15.11 GiB |
| both | 17.736 s (17.635-17.823) | **-9.94 %** | 12.92 GiB | 15.32 GiB |

With both on, the 24 GB setting would score 2.82 M c/s (vs 2.54 shipped). The overlap's +0.17 GiB GPU-resident
(cached blocks) and the combined 15.32 GiB footprint are above the 24 GB tier's current 12.85-12.89 / 14.96-15.25
GiB figures, which is why they stay off (P4).

### W6.7 Correctness at the gate

- Deterministic grind (`T2P_DET=1`, one fixture copy, CPU golden `compress-cpu-det/proof.bin` sha256 `cddc8cbb...`):
  compressed zkop proof **accepted (bytes equal to the golden) on both `4e7fcea19` and `d67ec92bc`**, so the two
  trees' compressed proofs are byte-equal; Metal transcripts identical (sha256 `69e9fb47...`, 13,921 events);
  core shard (`t2p.sh metal zkop`) accepted on both.
- Groth16 fixed randomness (B4's oracle, helper entry, shipped + real witness × 4 blindings): **8/8 byte-equal to
  CPU gnark** on the merged tree.
- `make metal-gates` split per setting with `SP1_METALLIB` set: PASS (six settings, loops, prod); `metal_audit`
  267 kernels, `sbar=0`, tg 0, lane 0, i128 0.
- T3 full run: 695 tests, 569 pass, 0 fail, 22 unported, 104 ignored; `sp1-gpu-sys` 390 pass, 0 fail, 66 ignored.

## Wave 6b gate (2026-11-29, `zkminer/metal` at `dee7bd8b4`): net A/B against the W6b start `6d8d34606`

W6b merged one item, R1 (allocator arena for large blocks, `SP1_METAL_POOL_ARENA`, **default off**, owner
decision P4). Gate runs on the M5 Max 36 GB, macOS 27.2.1, 2026-11-29 17:43-18:40 local (2026-11-30 00:43-01:40
UTC). Every timed run was under exclusive `gpu-run --huge` with memguard running, and memguard took no action.
The 1-minute load at the scored run starts was 2.5-5.4. The floor is the two system daemons of the W6 gate
(`audiomxd`, `configd`, about 1.1 cores), and no other agent ran during the A/B. The discarded 2^28 warm-up
started at 10.3, right after this gate's build, and the first sustained run at 13.9 (see W6b.4). Old = a release
server built from `6d8d34606` in a separate scratch target (`scratch/sp1/W6b/GATE/target`, deleted after the
runs). New = the merged tree's server (`target-merge`, sha256 `968cdb14a165`, the same binary as merge-R1's
`server-post`). Both arms use the same client (V8's `metal_worker_bench`). Logs and scripts are in
`scratch/sp1/W6b/GATE/`, and `GATE.log` is the index.

### W6b.1 Worker scoring benchmark (`stark_secs`, zkop-mix(3202) compressed, 50,007,139 cycles)

Per setting: one old warm-up process (discarded), then old new / new old / old new. That is 3 processes per
arm with 3 scored proofs each.

| setting | old `6d8d34606` median (range, n) | new `dee7bd8b4` median (range, n) | new vs old | M c/s old → new | GPU-resident peak old / new | `phys_footprint` lifetime max old / new |
|---|---|---|---|---|---|---|
| 2^28 (`--no-budget`, `GPU_RUN_SP1_CEILING=0`: 32-48 GB tier, 28.08 GiB) | 14.726 s (14.601-14.783, 9) | **14.713 s** (14.654-14.823, 9) | **-0.09 %** | 3.396 → 3.399 | 15.03-15.91 / 15.06-15.94 GiB | 19.45-20.35 / 19.49-20.36 GiB |
| 16 GiB budget (24 GB tier, 2^27) | 19.743 s (19.677-19.772, 9) | **19.728 s** (19.678-19.808, 9) | **-0.08 %** | 2.533 → 2.535 | 12.71-12.74 / 12.74 GiB | 14.59-15.11 / 14.61-15.12 GiB |

Per-process medians: 2^28 old 14.735 / 14.726 / 14.689, new 14.709 / 14.713 / 14.722. 16 GiB old 19.715 /
19.744 / 19.709, new 19.728 / 19.728 / 19.700. The merged default is the W6 allocator (arena off), so the result
is neutral, as expected. Both arms reproduce the W6 gate's figures (14.696 / 19.706 s).

The 2^28 peaks of **both** arms reach slightly above the W6 gate's 14.98-15.77 / 19.41-20.16 GiB, and the old
arm runs the W6 gate's code. This is run-to-run variance of the W6 path, also seen by the R1 reviewer, and stays
inside the O7 row's 2^28 range (20.36-20.44 GiB). The 16 GiB peaks are inside the 24 GB tier's figures
(12.71-12.76 / 14.58-15.13 GiB at the W6 gate, 14.96-15.25 GiB tier).

The opt-in `SP1_METAL_POOL_ARENA=auto` was not re-timed at this gate. R1's figures, from its note and review, are
below. They are an owner decision.

| | default (off) | `auto` |
|---|---|---|
| `stark_secs` 2^28 | 14.686 s | **12.006 s (-18.1 %)** |
| `stark_secs` 16 GiB | 19.710 s | 19.655 s (-0.2 %) |
| GPU-resident peak, 2^28 | 15.06-16.01 GiB | 13.56-13.57 GiB |
| GPU-resident peak, 16 GiB | 12.71-12.74 GiB | 9.37-9.38 GiB |
| `phys_footprint` max, 2^28 | 19.52-20.34 GiB | 16.02-16.05 GiB |
| `phys_footprint` max, 16 GiB | 14.59-15.11 GiB | 11.26-11.74 GiB |
| Groth16 job, 2^28 | 27.88 s | 25.61 s (-7.8 %); reviewer 25.35 s (-9.1 %) |
| **Groth16 group bound, 2^28** | 19.47 GiB | **19.605 GiB** |

### W6b.2 Host waits and residency-set commits per proof

| | old `6d8d34606` | new `dee7bd8b4` |
|---|---|---|
| host waits, 2^28 (`metal-waits`, 9 scored proofs) | 3,467-3,480 (13.70-13.85 s blocked) | 3,467-3,477 (13.73-13.85 s) |
| host waits, 16 GiB | 6,759 (16.56-16.63 s) | 6,759 (16.57-16.60 s) |
| residency-set commits, 2^28, timeline (`SP1_METAL_TIMELINE` Z events, 1 process, proofs 1-3) | 215 / 244 / 236 (2.56 / 2.58 / 2.51 s) | 231 / 232 / 190 (2.59 / 2.60 / 2.45 s) |
| residency-set commits, 2^28, server counter (`metal-pool` line, new in R1; 9 scored proofs) | n/a (old binary) | **210-256 per proof, 2.55-2.62 s** |
| residency-set commits, 16 GiB, server counter | n/a | 10 in the first scored proof, then **0** per proof (8 GiB pool cap) |
| GPU idle, 2^28 (timeline, proofs 1-3) | 3.95-4.06 s (27.0-27.6 %) | 3.87-4.05 s (26.7-27.5 %) |

The residency churn (E-W6-7 #1) is still the largest single cost at 2^28 in the default configuration. R1's
arena removes it, but only when the owner turns it on.

### W6b.3 Correctness at the gate

- **Deterministic grind.** Setup: `T2P_DET=1`, one fixture copy, and the CPU golden
  `compress-cpu-det/proof.bin` (sha256 `cddc8cbb...`). The compressed zkop proof is **accepted (bytes equal to the
  golden) on both `6d8d34606` and `dee7bd8b4`**, so the two trees' proofs are byte-equal. The Metal transcripts
  are identical (sha256 `69e9fb47...`, the W6 gate's). The core shard (`t2p.sh metal zkop`) is accepted on both.
  R1's own merge gate also showed `SP1_METAL_POOL_ARENA=auto` accepted and byte-equal.
- **`sp1-gpu-sys` suite** (`t3_status.sh --only`, two groups): **403 pass, 0 fail, 68 ignored**. The W6 gate
  had 390 / 0 / 66; R1 adds 13 tests plus 2 ignored measurements.
- **`make metal-gates`**, split per setting with `SP1_METALLIB` set (metallib sha256 `19725c42...`, unchanged
  since W6 because R1 touches no kernel): **PASS** for the six settings, loops and prod. `metal_audit`: 267
  kernels, **`sbar=0`**, tg 0, lane 0, simd32 0, i128 0.
- Not re-run at this gate, covered at R1's merge: Groth16 fixed-randomness bytes (R1 changes no Groth16 code,
  and the helper process does not use the arena), the cross-target and `SP1_GPU_BACKEND=none` checks, and full T3.

### W6b.4 Sustained run (16 back-to-back compressed proofs in one server, 2^28) and idle after `Destroy`

Run: one server (new), `SP1_V8_REPEAT=4`, i.e. 4 × [zkop-mix(200) warm-up + 3 scored zkop-mix(3202)]. All 16
proofs were verified. Afterwards the new opt-in test knob `SP1_V8_IDLE_SECS` awaits after dropping the keys, so
that their `Destroy` requests reach the server. Without the knob they never ran, and the W6 gate's figure was not
an idle figure. The footprint was sampled at 10 Hz and the thermal state every 5 s
(`scratch/sp1/W6b/GATE/o12/`). The headline run is `o12b` (load 2.2 at start and end). The first run, `o12`,
started at load 13.9 and had two 15.07 / 15.10 s proofs; its other figures match.

| | value (`o12b`) |
|---|---|
| `stark_secs`, 12 scored proofs in order | 14.763 14.727 14.618 / 14.649 14.662 14.536 / 14.621 14.628 14.693 / 14.609 14.698 14.774 |
| drift | first-3 median 14.727 s, last-3 median 14.698 s (-0.2 %); range 14.536-14.774 s (1.6 %): **none** |
| `phys_footprint` at proof end (scored) | 12.68-13.53 GiB, no trend |
| `phys_footprint` lifetime max | 19.51 GiB (proof 1), 20.28 (proof 2), 20.37 (proof 11), 20.42 (proof 14); `o12`: 20.22 (proof 2), 20.43 (proof 6), then flat |
| GPU-resident peak | 15.05 → 15.90 GiB (proof 15); `o12` 15.91 from proof 6 |
| thermal state | nominal in 41 / 41 samples; `pmset`: no thermal or performance warning |
| **idle after `Destroy`** | 16 keys destroyed: 13.53 → 11.58 GiB within 0.1 s, **settled at 11.29 GiB** after 1.4 s and flat until exit (`o12`: 11.23 GiB, flat for 18 s). GPU-resident at the last proof's end was 10.43 GiB. |

The lifetime max creeps up by at most 0.14 GiB between proof 2 and proof 14, which is inside the W6 gate's and
O7's 2^28 range (20.36-20.44 GiB). An idle worker server holds **11.2-11.3 GiB** after every key is destroyed.
The holders (pool cache up to the tier's 4 GiB cap, pinned trace buffers and the per-process caches) are not
broken down here. This is a lead for small Macs: E-W6b-5 in PLAN.

## WH1: eager commit, waits and hand-off (W7, 2026-11-30, fix round 1 2026-12-01; `notes/WH1.md`)

Interleaved A/B, zkop-mix(3202) compressed `stark_secs` through V8's worker benchmark, one process per run (3 scored
proofs) under exclusive `gpu-run --huge`, warm-up process discarded, 4+4 processes per setting. A = `zkminer/metal`
`96d2f582a`, B = `sp1metal/WH1` `9c142ee6a` (eager commit on by default on the M5 Max). 2^28 =
`GPU_RUN_SP1_CEILING=0 --no-budget` (arena on by `hw.memsize`); 16 GiB = `--budget 16G`, `SP1_METAL_POOL_ARENA=0`.
Quiet machine: no build process before each lock attempt; other processes' %CPU median 114-121 (idle) during every
kept lock hold; 1-minute load 1.6-5.1 (three 16 GiB holds 4-19 while decaying from a build that ended before the
lock); one process invalidated by a build during its hold and re-run.

| setting | A median (range, n) | B median (range, n) | B vs A | host waits/proof | GPU-resident peak A / B | `phys_footprint` max A / B |
|---|---|---|---|---|---|---|
| 2^28 | 11.933 s (11.907-12.076, 12) | **11.880 s** (11.853-11.989, 12) | -0.44 % | 3,435 / 3,435 | 13.58 / 13.56-13.58 GiB | 16.05-16.10 / 16.05-16.07 GiB |
| 16 GiB | 19.572 s (19.502-19.616, 12) | **19.405 s** (19.378-19.509, 12) | -0.85 % | 6,759 / 6,759 | 12.73-12.74 / 12.72-12.75 GiB | 14.84-15.07 / 14.86-15.11 GiB |

The base's 2^28 `phys_footprint` lifetime max reaches 16.10 GiB (16.09-16.11 in other sessions), above the
16.01-16.07 figure: base drift, recorded for the owner; the tier figures are unchanged.

GPU idle per proof (timeline, 3 profiled processes per arm): 2^28 1.444 -> 1.358 s; 2^28 overlap off 2.358 ->
2.310 s; 16 GiB 4.038 -> 3.853 s. Per readback round ~250 us of idle: ~65-70 us completion latency, ~75-90 us
host, ~85 us launch latency on an idle GPU. Hand-off per core shard: recursion executor 23-24 ms (both settings),
lift host tracegen 10 ms (2^28) / 16-18 ms plus 10-25 ms device-stage gaps (16 GiB), lift CPU verify 9-30 ms and the
next record 33-40 ms (16 GiB, overlap off).

## Wave 7 gate (2026-12-01, `zkminer/metal` at `f76993bf8`): net A/B against the W7 start `acde45312`

W7 merged four items: LH1 (leaf hash, `96d2f582a`), O5 (fused LogUp-GKR device sumcheck, `cab5c6a41`), WH1 (eager
commit, `5bdaa9541`) and O3 (vec4 bivariate zerocheck, `f76993bf8`). IT1 (idle trim) was **not merged** (its merge
gate failed the strict `metal_policy_arms` test on one comment). Gate runs on the M5 Max 36 GB, macOS 27.2.1,
2026-12-01 04:17-05:26 local (11:17-12:26 UTC). Every timed run was under exclusive `gpu-run --huge` with memguard
running (no action). **Quiet machine**: no other agent or build during the timed runs; the top CPU users at each lock
were the two system daemons (`audiomxd` ~0.7, `configd` ~0.4 cores). The 1-minute load at the scored lock starts was
2.3-5.9 (2^28 old-1 7.5, decaying from this gate's 70 s build; its proofs match the other old processes). Old = a
release server built from `acde45312` in a separate scratch target (`scratch/sp1/W7/GATE/target`, deleted after the
runs), sha1 `ade72f95a186`. New = the merged tree's server (`target-merge`, sha1 `5d33ca20c745`, the same binary as
merge-O3's `server-post`). Both arms use the same client (V8's `metal_worker_bench`, sha1 `f7d38840f5d6`). 2^28 =
`--no-budget`, `GPU_RUN_SP1_CEILING=0` (28.08 GiB budget, arena on by `hw.memsize`); 16 GiB = `--budget 16G` with
`SP1_METAL_POOL_ARENA=0` (a 24 GB Mac's defaults). Logs and scripts: `scratch/sp1/W7/GATE/` (`GATE.log` is the index).

### W7.1 Worker scoring benchmark (`stark_secs`, zkop-mix(3202) compressed, 50,007,139 cycles)

Per setting: one old warm-up process (discarded), then old new / new old / old new, 3 processes per arm with 3 scored
proofs each.

| setting | old `acde45312` median (range, n) | new `f76993bf8` median (range, n) | new vs old | M c/s old → new | GPU-resident peak old / new | `phys_footprint` lifetime max old / new |
|---|---|---|---|---|---|---|
| 2^28 (36 GB tier) | 11.998 s (11.967-12.111, 9) | **11.300 s** (11.278-11.459, 9) | **-5.82 %** | 4.168 → **4.425** | 13.56-13.58 / 13.56-13.58 GiB | 16.04-16.10 / 16.05-16.08 GiB |
| 16 GiB budget, arena off (24 GB tier) | 19.730 s (19.684-19.813, 9) | **18.551 s** (18.519-18.627, 9) | **-5.98 %** | 2.535 → **2.696** | 12.73 / 12.73-12.74 GiB | 14.85-15.10 / 14.87-15.11 GiB |

Per-process medians: 2^28 old 11.997 / 12.001 / 11.983, new 11.301 / 11.278 / 11.293; 16 GiB old 19.739 / 19.703 /
19.725, new 18.525 / 18.608 / 18.536. Every new proof is faster than every old proof at both settings. The product of
the items' merge-gate deltas (LH1 -0.79 %, O5 -1.69 %, WH1 -0.06 %, O3 -3.17 % at 2^28) is -5.6 %, in line with the
net -5.82 %. The 16 GiB tier now scores 2.70 M c/s, at PLAN §8's M-3 target (~18.5 s, 2.7 M c/s).

Peaks against the tier figures (P4): GPU-resident is inside both tiers. The 2^28 `phys_footprint` lifetime max
reaches 16.08 (new) and 16.10 (old) GiB, 0.01-0.03 GiB above the 16.01-16.07 band, in **both** arms: base drift
already seen at every W7 merge, not a W7 change (no W7 item allocates more). One profiled 16 GiB new process reached
15.12 GiB (unprofiled max 15.11). The tier figures are unchanged (owner decision, PLAN E-W7-6). Since E-W7-9 (b) these values are inside the documented bands (W7.6).

### W7.2 Host waits and GPU idle by cause (one profiled process per arm, `SP1_METAL_PROFILE=1`, `SP1_METAL_TIMELINE`, scored proofs 1-3)

| | 2^28 old | 2^28 new | 16 GiB old | 16 GiB new |
|---|---|---|---|---|
| host waits per proof (blocked s) | 3,435-3,437 (11.14-11.25) | 3,435-3,437 (10.45-10.51) | 6,759 (16.58-16.61) | 6,759 (15.34-15.35) |
| GPU busy per proof | 10.53-10.61 s | **9.97-10.02 s** | 15.69-15.70 s | **14.73-14.74 s** |
| GPU idle per proof | 1.441-1.475 s (12.0-12.2 %) | **1.343-1.385 s** (11.9-12.1 %) | 3.988-4.036 s (20.2-20.5 %) | **3.796-3.870 s** (20.5-20.8 %) |
| idle: host waits (readbacks) | 1.194-1.212 s | **1.066-1.074 s** | 3.374-3.406 s | **3.075-3.124 s** |
| idle: host busy (tracegen, setup, glue) | 0.152-0.162 s | 0.181-0.208 s | 0.604-0.656 s | 0.714-0.741 s |
| idle: residency-set commits | 0.070-0.095 s | 0.067-0.087 s | 0 | 0 |

The largest single idle gaps per proof at 2^28 (new, proof 2): core `basefold_query` readbacks 0.18 s (55 gaps), the
between-shard hand-off (`after_shard`, one gap) 0.14 s, LogUp-GKR per-round readbacks 0.26 s (lift + core, ~2,600
gaps of ~100 us), lift `tracegen_device` host 0.10 s, one residency commit 0.075 s. Host-busy idle grows slightly in
the new tree (+0.03-0.05 s at 2^28, +0.11 s at 16 GiB): eager commit (WH1) moves some of the former wait time to the
host side; the total idle still falls.

Kernel GPU time per proof at 2^28 (new, `SP1_GPU_KERNEL_PROFILE`, proofs 2-4): **9.88 s** (10.41 s at the LH1 tip, O5's note).
Top: `leaf_hash_merkle_tree_koala_bear_16` 2.386 s (24.1 %), `fri_window_partial` 0.834, zerocheck `ext_128` 0.575,
`bivariate_vec4` 0.521, `logup_gkr_fix_and_sum_circuit_layer_device_round` 0.412, `compress_merkle_tree` 0.405,
`logup_gkr_two_round_sum_circuit_layer` 0.356, `logup_gkr_populate_last_circuit_layer` 0.340, `kb_ntt_dif_tile` 0.327,
`jagged_two_round_fix_and_sum` 0.275 s (`prof/kp28-new.txt`).

### W7.3 Groth16 through the worker path (B6's `metal_worker_zkop_mix_compressed_and_groth16`, 2^28)

`SP1_B6_REPEAT=3` per process, round 0 discarded as the in-process warm-up; processes in the order new old new old new old new, then
`SP1_METAL_EAGER_COMMIT=0` new, new, `SP1_METAL_EAGER_COMMIT=0` new (5 default new, 3 old), every round verified, public values equal, 356-byte seal accepted. gnark phase = from the server's
"released the GPU prover's cached memory" line to the helper's "lifetime peak" line. Group bound = helper lifetime
peak + the server's `phys_footprint` at the Groth16 proof's end. Medians (ranges).

| | old `acde45312` (n = 6) | new `f76993bf8` (n = 10) | new vs old |
|---|---|---|---|
| **E2E Groth16 job** (client) | 25.348 s (25.10-25.91) | **24.655 s** (24.32-25.45) | **-2.7 %** |
| compressed `stark_secs` in the same rounds | 12.183 (12.15-12.23) | 11.486 (11.47-11.60) | -5.7 % |
| wrap by difference | 13.162 (12.88-13.76) | 13.175 (12.84-13.86) | +0.1 % |
| gnark phase | 5.338 (5.31-5.42) | 5.366 (5.23-5.83) | +0.5 % (median; see below) |
| "Generating proof" | 4.138 (4.12-4.23) | 4.145 (4.08-4.64) | +0.2 % |
| helper lifetime peak | 14.455 (14.37-14.62) | 14.410 (13.91-14.64) GiB | |
| server `phys_footprint` at the Groth16 end | 5.195 GiB | 5.190 GiB | |
| **group bound** | 19.645 (19.57-19.82) | **19.605** (19.10-19.83) GiB | -0.04 GiB |

The new tree's gnark phase is bimodal: 6 of 10 rounds at 5.23-5.39 s, 4 at 5.56-5.83 s, against 5.31-5.42 s for all 6
old rounds. With `SP1_METAL_EAGER_COMMIT=0` on the new server (2 processes, 4 rounds) it was 5.30 / 5.36 / 5.72 /
5.31 s, so the slow rounds are not shown to come from eager commit (WH1's only change on the helper's path). The
median is +0.5 %, inside P3's 3 % stage limit, and the job is faster; recorded as a lead. Single rounds of both arms
reach a 19.82-19.83 GiB group bound (helper peak 14.62-14.64 GiB) against the accepted ~19.6 GiB (E-W6b-9): the
same helper variance on both trees. E-W7-9 (b) documents these single rounds in the band (W7.6).

### W7.4 Correctness at the gate

- **Deterministic grind** (`T2P_DET=1 t2p.sh compress-metal zkop`, the CPU golden `compress-cpu-det/proof.bin`
  sha256 `cddc8cbb...`): the compressed zkop proof is **accepted (bytes equal to the golden) on both `acde45312` and
  `f76993bf8`**, so the two trees' compressed proofs are byte-equal. 13,921 events, transcripts and verdicts equal;
  the Metal transcript sha256 is `69e9fb47...` on both (unchanged since W6).
- **`sp1-gpu-sys` suite** (`t3_status.sh --only`, two groups): **410 pass, 0 fail, 73 ignored** (W6b gate 403 / 0 /
  68; W7's LH1, O5 and O3 tests). One test (`free_live_blocks`) went over the `--light` budget and passed under the
  exclusive re-run.
- **`make metal-gates`**, split per setting, `SP1_METALLIB` = the merged build's
  `target-merge/release/build/sp1-gpu-sys/91697eb10163b138/out/sp1_gpu.metallib` (sha256 `f5b7e9fceb9a3981...`):
  **PASS** (six settings, loops, prod; prod "identical to the O2 kernels library built here"). `metal_audit`: 270
  kernels, **`sbar=0`**, tg 0, lane 0, simd32 0, i128 0.
- Not re-run at this gate, covered at the item merges: the `SP1_GPU_BACKEND=none` and Linux-cross checks, Groth16
  fixed-randomness bytes (no W7 item touches Groth16 code), race-mode T2′, full T3.

### W7.5 Sustained run (16 back-to-back compressed proofs in one server, 2^28) and idle after `Destroy`

One server (new), `SP1_V8_REPEAT=4` (4 × [zkop-mix(200) warm-up + 3 scored zkop-mix(3202)]), all 16 verified,
`SP1_V8_IDLE_SECS=15`, `SP1_METAL_MEM_SAMPLE_MS=200`, `pmset -g therm` every 5 s; load 2.1 at start, 1.9 at end
(`o12/o12-new.log`).

| | value |
|---|---|
| `stark_secs`, 12 scored proofs in order | 11.409 11.288 11.291 / 11.310 11.309 11.300 / 11.295 11.303 11.349 / 11.313 11.317 11.308 |
| drift | first-3 median 11.291 s, last-3 median 11.313 s (+0.2 %); range 11.288-11.409 s (1.1 %): **none** |
| `phys_footprint` at proof end (scored) | 15.78-15.79 GiB, no trend |
| `phys_footprint` lifetime max | 16.03 GiB (proof 1) → 16.05 (proof 2) → 16.06 (proof 5) → 16.07 (proof 14) |
| GPU-resident peak | 13.56 GiB from proof 1, flat |
| thermal | `pmset`: no thermal or performance warning in 34 / 34 samples |
| **idle after `Destroy`** | 16 keys destroyed: 15.79 → 10.65 GiB within 0.2 s, **settled at 10.35 GiB** after 1.9 s (GPU-resident 9.56 GiB), flat for 13 s (W6b gate, arena off: 11.29 GiB) |

**After IT1's idle trim (informational; IT1 is not merged).** IT1's branch server (`scratch/sp1/W7/IT1/bin/server-r1c`,
sha1 `169d24c77f65`, IT1 at `8ed10ec0e` on base `96d2f582a`), one process, `SP1_V8_IDLE_SECS=12`, default trim
(30 s, 1 s with no key): the trim fired 1.2 s after the last `Destroy`, released 3.76 GiB in 13.3 ms; **GPU-resident
9.58 → 5.82 GiB, `phys_footprint` 10.37 → 6.60 GiB** (`o12/it1trim-28.log`). This matches IT1's own figures.

**IT1 merged (`c579b88e8`, PLAN E-W7-10): idle server after the last `Destroy`.** Merged tree's server, V8 with
`SP1_V8_IDLE_SECS=8`, `SP1_METAL_MEM_SAMPLE_MS=200`, one process per row, quiet machine (load 1.8-2.9), 2026-12-01
(`scratch/sp1/W7/merge-IT1b/runs/ab-idle*.log`). "No trim" is the same server with `SP1_METAL_IDLE_TRIM_SECS=0`.
The keyless trim follows 1 s after the last key goes, with any knob value (default 30 s).

| setting | idle, no trim: GPU-resident / `phys_footprint` | idle after the trim | trim | first proof after a 10 s idle vs warm (trim / no trim) |
|---|---|---|---|---|
| 2^28 (arena on) | 9.56 / 10.35 GiB | **5.82 / 6.62 GiB** | 1.2 s after `Destroy`, released 3.62 GiB | 11.384 vs 11.303 s **+0.081 s** / +0.049 s |
| 16 GiB, arena off | 12.73 / 13.52 GiB | **4.34 / 5.12 GiB** | 1.2 s after `Destroy`, released 8.27 GiB | 18.774 vs 18.607 s **+0.167 s** / +0.107 s |

### W7.6 Documented memory bands, widened to the measured base (owner decision 2026-12-01, PLAN E-W7-9 (b))

Documentation only: no tier, cap, budget or charge changes. The bands below replace the earlier figures
(2^28 lifetime max 16.01-16.07 GiB; 16 GiB tier up to 15.11 GiB; Groth16 group bound ~19.6 GiB, E-W6b-9) as the
reference later gates compare against. Every value was measured at this gate (W7.1, W7.3, W7.5; logs in
`scratch/sp1/W7/GATE/`, index `GATE.log`) on both the W7 start `acde45312` and the merged `f76993bf8`.

| figure | band | measured at the W7 gate |
|---|---|---|
| 2^28 (36 GB tier) server `phys_footprint` lifetime max | **16.01-16.10 GiB** | old 16.04-16.10, new 16.05-16.08 (W7.1); sustained 16.03 → 16.07 over 16 proofs (W7.5) |
| 16 GiB budget, arena off (24 GB tier), `phys_footprint` lifetime max | **up to 15.12 GiB** | old 14.85-15.10, new 14.87-15.11 (W7.1); one profiled new process 15.12 |
| Groth16 group bound (helper lifetime peak + server `phys_footprint` at the Groth16 end), 2^28 | **median ~19.6 GiB; single rounds up to 19.83 GiB** | old median 19.645 (19.57-19.82, n = 6), new 19.605 (19.10-19.83, n = 10) (W7.3) |
