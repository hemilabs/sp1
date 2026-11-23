# P1-EXEC: portable executor and CPU tracegen throughput

Date: 2026-11-22 (runs 03:32–03:45 UTC 2026-11-23). Machine: Apple M5 Max, 18 CPU cores (6 "Super" + 12
"Performance"), 36 GiB, macOS 27.2.1. Fork: `deps/sp1-metal` at `c92de66` (zkminer/metal), with no changes.
Every number below is measured. Ratios and the "cores needed" figures are derived from measured values and are labelled as derived.

**Verdict: yes.** On this Mac, the CPU executor plus CPU tracegen can feed 2.7 M c/s with a wide margin, including
while 4 or 8 cores are busy. The slowest configuration measured was 1 rayon thread, 1 record worker, Global
chip traced on the host and 8 busy cores. It still ran at **10.3 M c/s median of 3 (min 10.2; 3.8× the target)**. The serial stages
(executor 201–280 M c/s with up to 14 busy cores, splicing 146–174 M c/s with up to 8) are 54× the target or more. CPU tracegen does not bound the
c/s ceiling before PAR3. On this evidence PAR3's condition for a Metal-default GPU ALU tracegen
("only if P1-EXEC/O1 show CPU tracegen is the bottleneck") is not met. O1 should still check this inside the real server.

Status: **pass.** The acceptance (executor cycles/s, tracegen per shard, verdict) is met for `zkop-mix`
at 1/2/4/8/12/18 threads, with and without a 4- and 8-core CPU load. The caveats are in "Scope and limits" below.

## Method

- **ELF:** `~/zkminer/fixtures/sp1/elf/zkop-mix-sp1-guest` (sha256 `6d9fda28…32bf91`, P1-ELF), input 3202 iterations
  = **50,007,139 cycles** (every run printed this count). Five other zk-miner guests were also run (table D).
- **Bench:** `~/zkminer/scratch/sp1/W0/P1-EXEC/bench/` (`sp1-p1exec`). It depends only on fork path crates
  (`sp1-core-executor`, `-runner`, `sp1-core-machine`, `sp1-hypercube`, `sp1-jit`, `sp1-primitives`, `slop-air`,
  `slop-maybe-rayon`). It was built `--offline` from the P1-ZKOP lockfile, and the resolved package set is a
  strict subset of that lockfile plus the bench itself, so no new external crate was added. The bench replays the **CPU half of the GPU
  core-shard path** with the fork's own functions, because the sp1-gpu crates cannot build on the Mac yet
  (P1-BUILD):
  1. `MinimalExecutorRunner` (portable; `sp1_use_native_executor` is off on macOS). **Untraced** means
     `max_trace_size = None`. **Traced** means `Some(minimal_trace_chunk_threshold)`, with and without the proving
     path's cycle cut (`set_max_chunk_cycles(2^23)`, `controller/core.rs:272-283`).
  2. **Splicing.** The `SplicingVMEnum` loop of `utils/prove.rs::splice_chunk_sequential` (copied, because it is private),
     serial over chunks, as the controller's carry makes it.
  3. Per shard: `trace_chunk` (TracingVM → `ExecutionRecord::new_preallocated(.., shard_size >> 3)`), then
     `defer` + `split` under a lock, then `generate_dependencies` with the GPU-components filter (chips with
     `dependencies_in_trace` skipped, `record.dependencies_in_trace = true`; `worker/prover/core.rs:657-673`),
     then **host main tracegen** as `jagged_tracegen::host_main_tracegen` does it: every included chip
     except Global (the device chip on CUDA) in parallel through rayon, using `generate_trace_into_with_dependencies` when
     `host_trace_generates_dependencies`, with Byte/Range last, writing into one reused, pre-touched per-worker
     buffer (the pinned-buffer stand-in). Then `record.recycle()`.
  4. Gates as the server sets them on 18 cores: **K** record workers (K=1, and K=3 = `default_record_turns(18, …)`),
     dependency turns D=2 (`max(18/16, 2)`), one shard's host tracegen at a time (`SP1_GPU_HOST_TRACEGEN_TURNS`
     default 1). **T** = `RAYON_NUM_THREADS` (rayon pool used by deps and tracegen). With T=1 and K=1 only one thread
     works at a time.
  5. At the end, the final deferred split (precompile/global-memory shards) and their deps + tracegen.
  6. `P1_INCLUDE_GLOBAL=1` also traces **Global on the host**. This is the Metal case until G0/PAR1, because E4/G0 force
     `supports_device_main_tracegen → false` on Metal, so Global's septic-curve trace is CPU work there.
- **Opts:** `local_gpu_opts()`-like: `shard_size = 2^24`, `global_dependencies_opt = true`, `ELEMENT_THRESHOLD`
  set to **134,217,728** (134M tier) or **402,653,184** (the tier the unchanged CUDA sizing picks on this Mac, E8).
- **"tracegen M c/s"** = 50,007,139 / (wall of steps 3+5). The executor and splicing are reported separately. In the
  server they run concurrently with step 3, so each one bounds throughput separately and they do not add up.
- **CPU-load stand-in:** `sp1-p1exec spin N`, N threads of a pure integer xorshift loop (no memory traffic). It was checked
  to keep 8 cores busy. That check was not logged by the implementer; the reviewer re-ran the same loop standalone
  (`review/spin.rs`, `review/spin-check.log`): 8 threads user 23.95 s over 3.17 s real, 4 threads user 11.99 s over 3.00 s real.
  It runs for the whole of each case.
- **Guard:** P1-ZKOP `fpguard.py` (process-group `phys_footprint` at 10 Hz, SIGKILL at 30 GiB). memguard was
  running. No run came near the bound: the peak was 9.85 GiB (402M, K=3).
- **Machine was not quiet:** other agents' work gave 1-minute load averages of 2.9–10.1 at matrix start (recorded in each
  `RUN` line). The m134g configs were repeated 3 times, unloaded and with 8 busy cores, and the spread ((max−min)/min) was ≤ 3.1 % (worst: m134g 8 busy, T=12 K=3, 55.5–57.2; table B).

## A. Executor (single-threaded by construction; no thread count is configurable)

`exec` mode, 3 reps each, cycles = 50,007,139 every time. M c/s:

| Load | untraced | traced, cycle cut (6 chunks) | traced, no cut (1 chunk) |
|---|---|---|---|
| none | 234.1, 280.1, 278.5 | 270.5, 270.5, 271.5 | 273.2, 273.0, 271.7 |
| 4 busy cores | 246.8, 257.9, 258.1 | 246.4, 248.8, 245.5 | 249.3, 248.9, 244.6 |
| 8 busy cores | 247.2, 239.4, 241.0 | 226.7, 213.8, 225.5 | 229.1, 225.9, 221.9 |
| 14 busy cores | 229.9, 230.2, 231.5 | 201.4, 209.3, 205.5 | 207.8, 214.2, 205.6 |

Tracing records 4,338,399 memory reads for the whole program (about 69 MB at 16 B each). Peak footprint 0.09 GiB.
Splicing (serial) took 0.288–0.300 s unloaded (**167–174 M c/s**), 0.310–0.315 s with 4 busy cores, and 0.333–0.343 s with 8
(**146–150 M c/s**). For comparison, P1-ZKOP's standalone untraced execute through the SDK took 0.726 s.

## B. CPU tracegen throughput, zkop-mix, 134M tier (21 core shards + 1 deferred)

`m134g` = Global on the host (Metal case), `m134` = Global excluded (CUDA case). M c/s; n = reps (min / median / max).

| T | K | m134g, no load (n=3) | m134g, 4 busy (n=1) | m134g, 8 busy (n=3) | m134, no load | m134, 4 busy | m134, 8 busy |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 12.4 / 12.4 / 12.4 | 11.4 | 10.2 / 10.3 / 10.3 | 26.2 | 24.5 | 21.4 |
| 1 | 3 | 13.9 / 13.9 / 13.9 | 12.9 | 11.8 / 11.8 / 11.9 | 34.3 | 32.3 | 28.2 |
| 2 | 1 | 19.7 / 19.7 / 19.7 | 18.7 | 16.7 / 16.8 / 16.8 | 37.5 | 35.4 | 31.2 |
| 2 | 3 | 24.0 / 24.0 / 24.3 | 22.9 | 20.7 / 20.7 / 20.8 | 58.7 | 53.6 | 46.3 |
| 4 | 1 | 27.9 / 28.0 / 28.3 | 25.9 | 24.2 / 24.3 / 24.4 | 48.9 | 44.3 | 40.4 |
| 4 | 3 | 38.6 / 38.8 / 38.9 | 35.6 | 33.5 / 33.6 / 33.6 | 92.2 | 79.0 | 74.0 |
| 8 | 1 | 35.5 / 35.6 / 35.7 | 32.9 | 30.7 / 30.9 / 31.0 | 55.0 | 50.1 | 46.3 |
| 8 | 3 | 54.7 / 55.1 / 55.4 | 51.1 | 49.0 / 49.2 / 49.5 | 108.8 | 101.6 | 98.1 |
| 12 | 1 | 38.9 / 39.0 / 39.0 | 36.3 | 33.7 / 33.8 / 34.0 | 57.2 | 52.4 | 49.1 |
| 12 | 3 | 63.5 / 63.5 / 63.5 | 60.6 | 55.5 / 56.7 / 57.2 | 114.5 | 107.1 | 99.1 |
| 18 | 1 | 41.3 / 41.4 / 41.4 | 37.5 | 33.7 / 33.8 / 34.2 | 58.0 | 52.6 | 47.9 |
| 18 | 3 | 69.7 / 70.5 / 70.6 | 64.0 | 56.8 / 57.0 / 57.3 | 112.5 | 105.8 | 95.5 |

Peak group footprint: 1.16–1.26 GiB (K=1), 3.23–3.41 GiB (K=3).

### 402M tier (7 core shards + 1 deferred), n=1

| T | K | 402M+Global, no load | 4 busy | 8 busy | 402M no Global, no load |
|---|---|---|---|---|---|
| 1 | 1 | 17.8 | 16.3 | 14.6 | 25.5 |
| 1 | 3 | 19.7 | 17.8 | 15.9 | 28.6 |
| 2 | 1 | 27.1 | 25.7 | 23.0 | 35.9 |
| 2 | 3 | 31.8 | 30.7 | 27.6 | 43.6 |
| 4 | 1 | 36.7 | 33.4 | 30.8 | 46.3 |
| 4 | 3 | 47.6 | 43.0 | 39.5 | 60.9 |
| 8 | 1 | 43.8 | 40.1 | 37.4 | 51.9 |
| 8 | 3 | 59.9 | 55.8 | 53.0 | 74.1 |
| 12 | 1 | 46.8 | 42.9 | 40.0 | 54.4 |
| 12 | 3 | 64.8 | 62.0 | 57.5 | 78.8 |
| 18 | 1 | 48.9 | 43.9 | 40.8 | 55.4 |
| 18 | 3 | 70.1 | 63.3 | 60.3 | 78.8 |

Peak group footprint: 3.31–3.41 GiB (K=1), 9.48–9.85 GiB (K=3).

## C. Tracegen time per shard (median over full shards, K=1; seconds)

| Tier / case | T | n | cells | cpu events | trace_chunk (record) | deps | host tracegen | total |
|---|---|---|---|---|---|---|---|---|
| 134M + Global | 1 | 20 | 132.5M | 2,490,227 | 0.0297 | 0.0012 | 0.1570 | 0.1879 |
| 134M + Global | 4 | 20 | | | 0.0297 | 0.0008 | 0.0518 | 0.0823 |
| 134M + Global | 8 | 20 | | | 0.0297 | 0.0009 | 0.0347 | 0.0653 |
| 134M + Global | 18 | 20 | | | 0.0298 | 0.0011 | 0.0249 | 0.0558 |
| 134M + Global, 8 busy | 1 / 18 | 20 | | | 0.0362 / 0.0350 | 0.0016 / 0.0012 | 0.1925 / 0.0333 | 0.2303 / 0.0694 |
| 134M no Global | 1 / 18 | 20 | 128.6M | 2,490,227 | 0.0297 / 0.0297 | 0.0012 / 0.0012 | 0.0616 / 0.0097 | 0.0925 / 0.0406 |
| 402M + Global | 1 | 6 | 401.0M | 7,718,176 | 0.0912 | 0.0012 | 0.2862 | 0.3786 |
| 402M + Global | 18 | 6 | | | 0.0912 | 0.0011 | 0.0398 | 0.1322 |
| 402M + Global, 8 busy | 1 / 18 | 6 | | | 0.1163 / 0.1072 | 0.0018 / 0.0012 | 0.3493 / 0.0520 | 0.4674 / 0.1604 |
| 402M no Global | 1 / 18 | 6 | 397.0M | 7,718,176 | 0.0914 / 0.0915 | 0.0012 / 0.0013 | 0.1883 / 0.0272 | 0.2808 / 0.1200 |

`trace_chunk` is serial per shard, at about 84 M CPU events/s per worker (derived: 2.49 M events / 0.0297 s; summed over the run, 50.0 M cycles / 0.618 s ≈ 81 M c/s). The first shard's host tracegen is slower (it touches the buffer
for the first time). These agree with P1-PROF's spans inside the CPU prover (`into_record` 0.05 s, chip traces 0.02–0.03 s per
134M shard at full threads).

Derived (not measured): at T=1, K=1 with Global on the host, one core handles 50.0 M cycles in 4.04 s of tracegen
wall (8.1 s per 100 M cycles), so 2.7 M c/s needs about 0.22 core of tracegen. With 8 busy cores it is 4.87 s, about 0.26 core.

## D. Other zk-miner guests (134M, Global on host, T=18, no load)

| Guest (input) | cycles | shards (core + deferred) | exec traced s | splice s | tracegen M c/s K=1 / K=3 | peak GiB K=1 / K=3 |
|---|---|---|---|---|---|---|
| ecdsa-verify (10) | 16,121,603 | 7 + 1 | 0.081–0.089 | 0.116 | 37.1 / 48.7 | 1.28 / 3.15 |
| bigint-mul (100) | 16,641,881 | 6 + 1 | 0.077–0.080 | 0.106 | 52.3 / 75.1 | 1.28 / 3.00 |
| memory-merkle (1024) | 13,562,437 | 6 + 1 | 0.058–0.059 | 0.084–0.085 | 38.9 / 50.8 | 1.20 / 3.36 |
| chacha-mix (20000) | 32,484,958 | 14 + 1 | 0.108 | 0.174–0.175 | 56.3 / 101.5 | 1.15 / 3.28 |
| sha256-chain (50000) | 212,554,963 | 84 + 1 | 0.877–0.909 | 1.315–1.319 | 58.6 / 133.9 | 1.56 / 3.72 |

The cycle counts match the P1-ELF provenance table. The precompile-heavy guests (ecdsa) are slowest per cycle and still above 37 M c/s.

## Scope and limits (what this does not measure)

- It is a **replay of the fork's CPU-stage functions**, not the sp1-gpu server. Not included:
  - bincode encode/decode of spliced traces and the artifact-store hops;
  - `DeferredEvents::defer_record` and its upload;
  - the controller's global-memory shard task;
  - device input staging/packing;
  - the H2D copy of host traces into device tensors (on Metal, a memcpy within unified memory; §2.2.3);
  - normalize-program lookup in compressed mode.

  O1 (or the first in-process Metal E2E) should check the verdict with `SP1_METAL_PROFILE` and real spans.
- The stand-in load is pure ALU. The real GPU path also takes unified-memory bandwidth (GPU kernels plus copies), which
  this does not simulate. The margin (≥ 3.8× at 1 thread, ≥ 21× at 18 threads with K=3 and 8 busy cores) is the cushion for that.
- Splicing ends a shard at each chunk end (the sequential test helper). The pipeline runs therefore traced without the cycle
  cut (1 chunk for zkop-mix), giving 21 core + 1 deferred shards, against P1-ZKOP's 22 ProveShard tasks. The executor with the
  cycle cut is measured in table A.
- With K=3, the deferred split order depends on which shards finish first. That changes only how precompile events are grouped
  (1 deferred shard in every zkop-mix run), not the work.
- zkop-mix has 1 deferred shard: 1.38M cells with Global excluded, 8.14M cells with Global on the host (Global's rows land there; its host tracegen is 0.168 s at T=1, 0.03 s at T=18). Precompile-shard tracegen is a small part of zkop-mix. Table D covers heavier guests.

## Files

- Note: this file. Scratch (kept): `~/zkminer/scratch/sp1/W0/P1-EXEC/`:
  - `bench/` (sources, Cargo.toml, Cargo.lock);
  - `run.sh` (matrix: `run.sh <tag> <spin> <threshold> <reps>`; `P1_INCLUDE_GLOBAL=1` for Global on host);
  - `guests.sh`, `summarize.py` (tables B), `pershard.py` (table C), `fpguard.py`;
  - `logs/` (one log + footprint CSV per case, `summary-tables.md`, `pershard.txt`, `guests-summary.txt`, `exec1.log`,
    `exec-spin{4,8,14}.run.log`).
- `CARGO_TARGET_DIR` `~/zkminer/scratch/sp1/W0/P1-EXEC/target` (1.7 GB) deleted after the runs. Rebuild with
  `cd bench && CARGO_TARGET_DIR=../target cargo build --release --offline`.
- No fork code changed; no PARITY.md rows.

## Review (independent reviewer, 2026-11-22)

Every number in tables A–D and the summary was checked against `logs/` (`summarize.py` regenerated `summary-tables.md` byte-identically; `pershard.txt`, `guests-summary.txt`, `exec*.log` match). The bench lockfile's package set is the P1-ZKOP lockfile's plus `sp1-p1exec` only. fpguard kill bound is 30 GiB; no run was killed. Corrections made: rep spread ≤ 3.1 % (was ≤ 2.2 %), unloaded splice 0.288–0.300 s / 167–174 M c/s (was 0.295 s / 170), load average up to 10.1 (was 8.9), the slowest case's min rep (10.2) added, the deferred-shard cell counts corrected (the 1.38M figure is Global-excluded; with Global it is 8.14M), the trace_chunk rate labelled as derived events/s, and the unlogged spin-load check replaced with a logged reviewer re-run (`review/`). The `g-<guest> <input>-K*.log` files with a space in the name are from an earlier, failed guests.sh invocation (ELF path not found, exit 101, no data); table D uses `guests-summary.txt` (the `g-<guest>-K*.log` set). None of the corrections changes the verdict.
