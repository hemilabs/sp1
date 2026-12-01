# WH1: readback waits and shard hand-off (W7)

Date 2026-11-30. Branch `sp1metal/WH1` (worktree `/Users/user/zkminer/deps/sp1-wt-WH1`), from `zkminer/metal`
`acde45312`. Machine: M5 Max (32 GPU cores), 36 GB (`hw.memsize` 36 GiB), macOS 27.2.1. Paths are relative to
`sp1-gpu/crates/` unless absolute. Scratch, logs, tools and binaries: `/Users/user/zkminer/scratch/sp1/W7/WH1/`
(`runs/` every benchmark and timeline, `tools/` the scripts, `t2p/` and `t3a/`, `t3b/` the gate logs, `bin/` the
servers: `A-server` = base `acde45312` sha256 `56dc2d54e8a8...`, `B1-server` = this branch's code sha `b5e6b50286ac...`; a
rebuild at the final commit differs from it only in the embedded git hash, 190 bytes, same size).

**Fix round 1 (2026-11-30/12-01):** `zkminer/metal` moved to `96d2f582a` (LH1 merged); merged into this branch as
`9c142ee6a` (no conflict; LH1 touches only the Poseidon2 kernels and its note). Every A/B, peak and stage figure
in sections 1.3, 4.1-4.3 was re-measured against the new tip on a quiet machine: `bin/A3-server` = `96d2f582a`
(shasum `762aadf42a25`), `bin/B3-server` = this branch at `9c142ee6a` (shasum `0d5be91466da`), same
client `bin/client` (`f7d38840f5d6`). The round-0 figures measured on a loaded machine against `acde45312` are
replaced; their logs stay in `runs/ab28-*`, `ab16-*`, `pf*` for reference. Section 10 answers the review.

Item: LEADS.md section 6 and PLAN E-W6b-5 lead #2 ("remaining host waits and the between-shard hand-off").
Asked: profile first at the 2^28 setting and at 16 GiB (arena off), list the top wait sites, remove waits where
the transcript allows (O2's deferred-readback pattern), and shrink the hand-off without new memory (P4), O7's
overlap defaults unchanged.

## Result (short)

1. **Profile (section 1).** With the shipped defaults (arena on, O7 overlap on at 2^28) the GPU idles **1.43-1.48 s
   per proof at 2^28** (12 %), not R1's 2.31 s: R1's figure was measured with the overlap off. At 16 GiB (arena
   off, overlap off) it idles **4.15-4.33 s** (21 %); with the overlap off at 2^28, 2.36 s (R1's setting).
   Re-profiled at tip `96d2f582a` in fix round 1: 1.444 s at 2^28, 4.038 s at 16 GiB (section 1.3). Per readback round the idle is ~250 us: ~65-70 us from the
   GPU's end to the host wait returning (completion latency), ~75-90 us of host work before the next commit, and
   ~85 us from that commit to the GPU starting (launch latency on an idle GPU).
2. **No readback could be deferred** under the transcript (section 2): every remaining round readback is the round
   message whose challenge the next GPU step needs; the per-shard ones (commit root, claims, GKR, jagged eval,
   batch) are each observed before the next sample. Removing them needs device-side finalize/challenger kernels
   (O2's hand-off), not a reordering.
3. **Hand-off (section 3)** is CPU latency on the critical path, measured per step with a temporary
   instrumentation build: the recursion executor of the lift (23-24 ms per core shard, inherent: its input is the
   core proof), the lift's host tracegen (10 ms at 2^28; 16-18 ms plus 10-25 ms of device-stage gaps at 16 GiB,
   where the O11 cache is off by owner decision), the lift's CPU verification before the task ends (9-30 ms, at
   16 GiB only on the path), the next core shard's `into_record` (33 ms at 16 GiB; 70 ms at 2^28, hidden by O7),
   and at each proof start the first shard's record (98-112 ms) plus a 69 ms residency commit of the 4 GiB arena
   chunk the previous proof's trim released. **Every lever left there needs memory (P4), an owner-gated knob
   (O7 at 24 GB, O11 commit-only at 24 GB), a semantics change (verify after task completion), or upstream CPU
   code (recursion executor).** None is implemented; they are listed as owner decisions/hand-offs.
4. **Implemented: eager commit** (section 4). A launch encoded while its stream has no committed work running
   commits its command buffer at once, so the GPU starts while the host encodes the rest of the round. Same
   dispatches, same order, same stream ordering events; no memory; no transcript change. Default on for
   `"Apple M5 Max"` only (measured there), `SP1_METAL_EAGER_COMMIT=0/1` overrides.
   **A/B on a quiet machine against tip `96d2f582a` (4+4 processes per setting, 12+12 proofs): -0.44 % at 2^28
   (11.933 -> 11.880 s), -0.85 % at 16 GiB (19.572 -> 19.405 s)**; per-process medians do not overlap at either
   setting; host waits per proof unchanged (3,435 / 6,759); peaks unchanged; no stage slower by more than 3 %
   (per-task split, 3+3 profiled processes per setting). GPU idle -0.09 s per proof at 2^28, -0.19 s at 16 GiB.

**Recommendation: merge** (small, measured gain on both settings, ~80 lines of Metal-only code plus tests, no memory,
no ordering assumptions). If the owner prefers not to carry a scheduling knob for ~0.6 %, it can be dropped without
loss elsewhere; the profiling in sections 1-3 is the larger output of this item.

## 1. Profile (current tip `acde45312`, shipped defaults)

Tools: O1's `tools/metal/o1/timeline.py` (stages, causes), plus WH1 scratch tools `tools/split.py` (each idle gap
split into wake / host encode / launch latency), `tools/waitsites.py` (wait sites per stage family),
`tools/gaps.py` (gaps >= 2 ms with marks), `tools/wh1trace.py` (merges the temporary instrumentation below with the
timeline). Every figure per scored zkop-mix(3202) proof; V8's worker benchmark under exclusive `gpu-run --huge`;
2^28 = `GPU_RUN_SP1_CEILING=0 --no-budget` (arena on by `hw.memsize`), 16 GiB = `--budget 16G` with
`SP1_METAL_POOL_ARENA=0` (a real 24 GB Mac's allocator).

### 1.1 Wait sites (host waits per proof by the waiting thread's stage, summed over shard kinds)

2^28, A arm, 9 proofs (`runs/pf28-A.waitsites.txt`): wall 12.066 s, GPU busy 10.589 s, **GPU idle 1.477 s**
(wait-drained 1.227, host 0.160, residency commit 0.079).

| wait site (stage) | waits | blocked s | GPU idle drained s | wake s | host s | what |
|---|---|---|---|---|---|---|
| logup_gkr_sumcheck | 1,567 | 2.357 | 0.387 | 0.128 | 0.259 | per layer: lookahead readback, round 3, device block (device rounds on) |
| basefold_query | 78 | 1.033 | 0.290 | 0.005 | 0.286 | the shard's last readback; its "host" part is the hand-off (section 3) |
| after_shard | 2 | 0.040 | 0.141 | 0 | 0.141 | proof start: wait in the per-proof core setup, then the first shard's record |
| zerocheck | 583 | 1.854 | 0.133 | 0.037 | 0.096 | one round message per round |
| basefold_commit_phase | 531 | 0.765 | 0.103 | 0.034 | 0.069 | one per FRI round (O2 already merged the root) |
| jagged_sumcheck | 414 | 0.787 | 0.083 | 0.027 | 0.056 | one per round |
| logup_gkr_circuit | 104 | 0.527 | 0.035 | 0.011 | 0.024 | |
| tracegen_jagged, logup_gkr, commit, jagged_eval, basefold_batch, evaluation_claims, setup | 26 each (setup 1) | | 0.054 together | | | one per shard each |
| **total** | **3,436** | | | | | |

16 GiB, base, proofs 2-3 (`runs/p0-A-16.tl.txt`): wall 19.904 s, GPU busy 15.758 s, **GPU idle 4.146 s**
(wait-drained 3.438, host 0.704).

| wait site (stage) | waits | blocked s | GPU idle drained s | wake s | host s |
|---|---|---|---|---|---|
| basefold_query | 153 | 1.267 | **1.902** | 0.009 | 1.893 (hand-off) |
| logup_gkr_sumcheck | 3,075 | 3.477 | 0.689 | 0.203 | 0.487 |
| zerocheck | 1,144 | 2.841 | 0.251 | 0.074 | 0.178 |
| basefold_commit_phase | 1,042 | 1.479 | 0.197 | 0.068 | 0.130 |
| jagged_sumcheck | 812 | 1.110 | 0.159 | 0.053 | 0.106 |
| after_shard | 1 | 0.032 | 0.077 | 0 | 0.077 |
| logup_gkr_circuit | 204 | 0.616 | 0.060 | 0.014 | 0.047 |
| others (per shard) | 51 each, setup 22 | | 0.103 together | | |
| **total** | **6,759** | | | | |
| no wait (host tracegen gaps) | | | 0.704 | | |

### 1.2 One readback round, split (`tools/split.py`, 2^28 proof 3, short gaps)

| part | per gap | per proof (3,300 round gaps) |
|---|---|---|
| GPU end -> host wait returns ("wake") | 65-70 us | 0.26 s |
| wait return -> next command buffer committed ("encode": challenger, launches, glue) | 75-90 us | 0.25 s (short gaps) |
| commit -> GPU start on an idle GPU ("launch") | 83-93 us | 0.30 s |

Experiments (not kept): a host spin of up to 300 us on the shared event and on the command buffer status before
blocking changed the wake part by nothing (0.267 vs 0.272 s), so it is Metal's completion latency, not the host's
sleep. Commit itself costs ~2 us; the command buffer and encoder ~1.5 and ~3 us; per-dispatch encoding ~0.5 us (the
mean of the commit hook is dominated by the rare residency commits). So of the ~250 us per round only the host
encode can move, and only by letting the GPU start earlier (section 4).

### 1.3 Idle per cause, before and after (per proof)

Fix round 1, against tip `96d2f582a`, quiet machine, 3 profiled processes per arm (A B B A A B; 2^28 proofs 2-3,
16 GiB proofs 1-3; `runs/p28-stagecmp.txt`, `runs/o28-stagecmp.txt`, `runs/g16-stagecmp.txt`):

| | 2^28 A | 2^28 B | 2^28 overlap off A | 2^28 overlap off B | 16 GiB A | 16 GiB B |
|---|---|---|---|---|---|---|
| wall (timeline) | 11.943 s | **11.876 s** | 12.912 s | 12.886 s | 19.591 s | **19.444 s** |
| GPU busy | 10.500 | 10.518 | 10.554 | 10.576 | 15.553 | 15.592 |
| GPU idle | 1.444 | **1.358** | 2.358 | 2.310 | 4.038 | **3.853** |
| wait-drained (`wait:copy`) | 1.209 | 1.071 | 1.894 | 1.785 | 3.398 | 3.107 |
| host (no wait) | 0.154 | 0.197 | 0.376 | 0.423 | 0.637 | 0.737 |
| residency commit | 0.070 | 0.068 | 0.077 | 0.078 | 0 | 0 |
| command buffers | 4,183-4,184 | 7,652-7,661 | 4,185-4,220 | 7,638-7,701 | 8,615 | 15,436-15,464 |
| host waits | 3,435 | 3,435 | 3,435-3,437 | 3,435-3,437 | 6,759 | 6,759 |
| `eager_flushes` per proof | 0 | 1,863-1,865 | 0 | 1,864-1,870 | 0 | 3,591-3,594 |

(`eager_flushes`: the last proof's `SP1_METAL_PROFILE` line.) "Overlap off" is
`SP1_METAL_CORE_OVERLAP=0` at 2^28, run only for the P3 check (section 4.3); the GPU idle charged to `after_shard` (the hand-off) there is
1.08-1.11 s per proof, the figure R1 measured.

Round 0, against `acde45312` (loaded machine, kept for reference):

| | 2^28 A (9 proofs) | 2^28 B (9) | 16 GiB A | 16 GiB B |
|---|---|---|---|---|
| GPU idle | 1.477 s | **1.411 s** | 4.060 s | **3.840 s** |
| wait-drained | 1.227 | 1.104 | 3.415 | 3.118 |
| host (no wait) | 0.160 | 0.208 | 0.641 | 0.713 |
| residency commit | 0.079 | 0.076 | 0 | 0 |
| command buffers | 4,184-4,218 | 7,644-7,720 | 8,615 | ~15,500 |
| host waits | 3,435 | 3,435 | 6,759 | 6,759 |

## 2. Waits the transcript allows to remove

Checked per site against the code and the O2 analysis:
- zerocheck, jagged sumcheck, FRI fold: one readback per round, the round message; the next fold needs the
  challenge sampled after observing it. Already one wait per round (O2 merged the FRI root into it).
- LogUp-GKR with device rounds: the remaining per-layer readbacks (lookahead, round 3, device block) are inputs of
  the next challenge; O2 lists the kernel work (device-round variant of the two-round kernels) that would remove
  round 3's.
- Per-shard sites (commit root, `logup_gkr`, `evaluation_claims`, `jagged_eval`, `basefold_batch`): each value is
  observed before the next sample, with GPU work depending on that sample in between. 0.05 s per proof together.
- `basefold_query`: the 3 per shard are already O2's batched openings.

So no deferral in O2's pattern is left; the next step is device-side finalize kernels (an O3/O5/O6 or O2 follow-up,
with P5 gating if they use last-threadgroup fences). Ceiling at 2^28: zerocheck 0.13, jagged 0.08, FRI 0.10, GKR
0.39 s per proof; at 16 GiB 0.25, 0.16, 0.20, 0.69 s.

## 3. Shard hand-off, measured

A temporary build (`tools/exploratory-instrumentation.diff`, never committed) printed host timestamps at each step
of `CoreWorker::call`, the recursion executor and prover workers, aligned to the timeline's clock.

Per core shard, 16 GiB (overlap off; `runs/x1-16.trace.txt`, proof 3):

| step | ms | on the GPU's critical path |
|---|---|---|
| core proof's last readback -> `shard_end` | 0.3 | yes |
| normalize witness | 0.3-0.5 | yes |
| recursion executor `run()` (normalize program) | **22.6-23.6** | yes; parallel (rayon) inside; same with `SP1_WORKER_VERIFY_INTERMEDIATES=false` (23.1-25.6), so not contention with the core verify |
| lift tracegen host stage (preprocessed traces of the normalize program, not cached at 24 GB) | **16-18** | yes |
| lift device-tracegen gaps | 10-25 | yes |
| lift GPU IOP | ~300 | |
| lift CPU verify (`verify_intermediates`), before the task ends | **9-30** | yes (one core worker) |
| next task: download, `into_record` | 0.5 + **33-40** | yes |
| next core tracegen gaps | 15-20 | yes |

About 110-150 ms of GPU idle per core shard, x 22 shards: this is the 1.9 s `basefold_query` row plus most of the
0.7 s no-wait row of 1.1.

At 2^28 (overlap on; `runs/x2-28.trace.txt`): after each core shard the GPU idles **24-27 ms** (the executor,
22.6-24.5 ms; the next core shard's `into_record`, 69-76 ms, runs beside it and the lift and is hidden), then
~10 ms inside the lift's device tracegen. Proof start: 141-148 ms before the first core shard's GPU work (the
controller's first chunk, then `into_record` of the first shard 98-112 ms, slower than later ones), and a 68-70 ms
residency-set commit when the first shard re-creates the 4 GiB arena chunk the previous proof's `trim_pool`
released. Compose tail: 25-35 ms per compose shard (compose verify, reduce download, compose executor).

Levers and why none is implemented here:

| lever | ceiling per proof | why not here |
|---|---|---|
| Next core record during the lift at 16 GiB | ~0.7-0.9 s (33-40 ms x 22) | that is O7's overlap; off on the 24 GB tier by owner decision E-W6b-10 |
| Cache the normalize program's preprocessed traces at 16 GiB | ~0.35 s (16 ms x 22) + part of the device gaps | O11's commit-only cache; off at 24 GB by owner decision |
| Lift CPU verify after the task reports | 0.2-0.6 s at 16 GiB | changes when a failed verification fails the task (it would reach the compose first): owner decision |
| Keep or pre-create the trimmed 4 GiB chunk | 0.07 s at 2^28 | keeping it is +4 GiB between proofs (P4); pre-creating it at `proof_begin` changes chunk placement, and after a proof of another size it would hold an unused chunk through the next proof's first shard (+2.6-4 GiB GPU-resident): not without an owner decision and a measurement of that case |
| Faster recursion executor | up to 0.27 s (2^28) / 0.52 s (16 GiB) | upstream CPU code (`sp1-recursion-executor`), not Metal |

## 4. What changed: eager commit

| What | Where |
|---|---|
| `Stream::flush_if_idle`: commits the open command buffer when `timeline >= committed` (no committed work of the stream left on the GPU); never waits | `sys/src/metal/stream.rs` |
| `eager_commit()`: `SP1_METAL_EAGER_COMMIT` (`1` on, `0` off, unset/`auto` per GPU), `EAGER_COMMIT_VERIFIED_CHIPS = ["Apple M5 Max"]`, pure `select_eager_commit(value, device_name)`; an invalid value panics with the accepted ones (as `SP1_METAL_LOOKBACK`); `SP1_METAL_DEBUG` prints the choice | `sys/src/metal/stream.rs` |
| After each launch that did not fill its command buffer: `if eager_commit() && stream.flush_if_idle()` -> count it | `sys/src/metal/launch.rs` |
| `SP1_METAL_PROFILE` counter `eager_flushes` (appended to the report line, after `faults=`) | `sys/src/metal/launch.rs` |

Why it is safe: command buffers of a stream are already ordered by the stream's order event and encoder fences
(H1b); committing earlier is the same as a smaller dispatch cap at that moment, a path the 2,048 cap and every
synchronize already take. No GPU-side ordering, no SIMD assumption (P5 does not apply); the M5 Max-only default is a
performance gate. `SP1_METAL_DEBUG` (wait after every launch) returns before it, unchanged. Per launch it costs one
lock and one `signaledValue` read; per proof ~3,450 extra command buffers at 2^28 (`eager_flushes`
11,881 over the 4 proofs of one process).

Why the gain is small: the GPU now starts the first kernel of a round ~75 us earlier, but the rest of the round
goes into a second command buffer committed at the readback, which pays the launch latency again when the first one
is already done (new "host" idle gaps, 0.160 -> 0.208 s at 2^28). Net -0.07 s per proof.

Tests (`sys/tests/metal_launch.rs`, `metal_o1_profile.rs`):
- new `eager_commit_commits_on_an_idle_stream_only` (child processes with `1` and `0`: with `1` the first launch on
  an idle stream completes with no flush or sync, the counter moves, results equal; with `0` nothing is committed
  before the sync, counter 0); fails if `flush_if_idle` never commits (the 10 s completion wait);
- new `eager_commit_selection` (unset/`auto` per name, `1`/`0` overrides, bad values refused);
- `dispatch_cap_from_the_environment`, `fault_word_fails_the_request` and `dispatches_past_the_sample_buffer_are_counted`
  run in both modes (`b65076cf8`): each runs its child process with `SP1_METAL_EAGER_COMMIT=0` and with `=1`
  (the M5 Max default), so the default path is tested.
- Fault index (`22ad827c6`): with eager commit the stream carries `eager_launches`, the launches of the command
  buffers `flush_if_idle` committed since its last other (batched) commit, and each new command buffer's fault page
  starts at that `launch_base`. A fault's "launch N" is therefore the same N as with one batched command buffer;
  when the faulting launch is in an eagerly started command buffer the message reads "launch N since the stream's
  last batched commit; i of its eagerly started command buffer". `fault_word_fails_the_request` asserts the exact
  index in both modes. The test reviewer's adversarial test (60 random trials with eager commits forced at random
  points) found the exact index in every trial and identical index sequences with eager 0 and 1.

### 4.1 Interleaved A/B (rule P2)

Fix round 1, against the new tip. A = `bin/A3-server` (`zkminer/metal` `96d2f582a`), B = `bin/B3-server` (this
branch, `9c142ee6a`), same client; `tools/qseq.sh` -> `tools/qloop.sh` -> `tools/run2.sh` (`run.sh` plus a 5 s
load sampler), one process per run, each process = warm-up zkop-mix(200) + 3 scored zkop-mix(3202) compressed
proofs, exclusive `gpu-run --huge`, a discarded warm-up process (`W0`) before each series. Order 2^28: W0 A1 B1 B2
A2 A3 B3 B4 A4; 16 GiB: W0 A1 B2 A2 A3 B3 B4 A4 B1 (B1 re-run at the end, see below).

**Quiet machine.** Before each attempt `tools/waitnobuild.sh` waited until no compiler, linker or cargo process had
run for 15 s; during the lock hold `run2.sh` sampled the 1-minute load and the summed %CPU of every process outside
WH1's own (`tools/quiet.py c28|c16`). This Mac's idle background is ~110-120 %CPU. **Every kept run: other
processes' %CPU median 114-121 during the hold (max 118-234), i.e. nothing else ran.** The 1-minute load during
the holds was 1.6-5.1 (this run's own server threads included) except where it was still decaying from a build that
ended before the lock: c16-A1 7.3-19.2, c16-A2 4.3-8.3, c16-B4 4.3-8.5 (other %CPU median 116-117 in all three).
One process, c16-B1's first attempt, was invalidated: a build started during its hold (other %CPU median 1,307,
proofs 26.2 and 37.5 s); its log is kept as `runs/c16-X1-B1-invalid.log` and B1 was re-run at the end of the
series. No other run was dropped. Logs `runs/c28-*.log`, `runs/c16-*.log`, summary `runs/c-absum.txt`.

| setting | A median (range, n) | B median (range, n) | B vs A |
|---|---|---|---|
| 2^28, all scored proofs | 11.933 s (11.907-12.076, 12) | **11.880 s** (11.853-11.989, 12) | **-0.44 %** |
| 2^28, proofs 2-3 | 11.916 s (11.907-11.958, 8) | 11.872 s (11.853-11.888, 8) | -0.37 % |
| 16 GiB, all scored proofs | 19.572 s (19.502-19.616, 12) | **19.405 s** (19.378-19.509, 12) | **-0.85 %** |
| 16 GiB, proofs 2-3 | 19.572 s (19.509-19.616, 8) | 19.402 s (19.388-19.509, 8) | -0.87 % |
| 16 GiB, without the three decaying-load processes (A1, A2, B4) | 19.548 s (19.502-19.616, 6) | 19.405 s (19.378-19.509, 9) | -0.73 % |

Per-process medians (all scored proofs) do not overlap: 2^28 A 11.918 / 11.922 / 11.944 / 11.958, B 11.875 /
11.878 / 11.883 / 11.888; 16 GiB A 19.509 / 19.560 / 19.586 / 19.594, B 19.388 / 19.405 / 19.410 / 19.462. 4.21 M
c/s at 2^28 (50,007,139 / 11.880 s), 2.58 M c/s at 16 GiB. This agrees with the perf reviewer's independent A/B
of `22ad827c6` vs `acde45312` (-0.46 % at 2^28, -0.81 % at 16 GiB); round 0's -0.6 % at 2^28 was high by the load
noise the review pointed out. The 2^28 gain is the smaller one because O7's overlap already keeps the GPU busy
across most readback gaps there; with the overlap off (`SP1_METAL_CORE_OVERLAP=0`, profiled processes only, 4.3)
B vs A is -0.2 % (12.912 -> 12.886 s timeline wall).

### 4.2 Peaks (P4, G-MEM: max over every A/B process of fix round 1)

| setting | GPU-resident peak A / B | `phys_footprint` lifetime max A / B | BASELINES tier figure |
|---|---|---|---|
| 2^28 | 13.58 / 13.56-13.58 GiB | 16.05-**16.10** / 16.05-16.07 GiB | 13.56-13.58 / 16.01-16.07 |
| 16 GiB | 12.73-12.74 / 12.72-**12.75** GiB | 14.84-15.07 / 14.86-15.11 GiB | 12.71-12.74 (12.71-12.76 for the tier) / 14.59-15.11 |

B is inside the tier figures at 2^28. Two maxima touch the edge and are recorded as **baseline drift, not this
change**:
- 2^28 `phys_footprint` 16.10 GiB is the **A arm** (base `96d2f582a`, process c28-A1); round 0 saw 16.09 GiB in both
  arms against `acde45312`, and the perf reviewer 16.11 GiB in A. The base's lifetime max now reaches 0.02-0.04
  GiB above the 16.01-16.07 GiB figure; B's maximum this round is 16.07.
- 16 GiB GPU-resident 12.75 GiB is one B process (c16-B2); the same figure for the base was 12.73-12.76 GiB in round
  0 and in the perf review, the tier's BASELINES range is 12.71-12.76 GiB, and the GPU-resident peak is set by the
  pool, which eager commit does not touch (same allocations, same order). B's `phys_footprint` max 15.11 GiB equals
  the top of the range.
Owner: the BASELINES 2^28 `phys_footprint` range may want widening to the base's observed 16.01-16.11 GiB; I have
not changed the BASELINES tier figures (P4).

### 4.3 Per stage (rule P3)

Fix round 1, 3 profiled processes per arm (A B B A A B), quiet machine, `runs/*-stagecmp.txt` (R1's
`stagecmp.py`, process-wide stage) and `runs/*.taskstage.txt` (`tools/taskstage.py`, O1's per-task split: each
shard task's own stage until its next change, so overlapping tasks are not charged to each other's stages).

**16 GiB (arena off, overlap off; E-W6-6 makes the process-wide table valid here), proofs 1-3: no stage is slower
by more than 3 %.** Process-wide: `tracegen_host` 0.525 -> 0.530 s (+0.9 %), `tracegen_jagged` 0.101 -> 0.099 s
(-2.4 %), `jagged_eval` +1.1 %, every larger stage -0.1 to -2.4 %; the only rows above 3 % are not slower
(`evaluation_claims` -3.1 %). Per task: `tracegen_host` 1.646 -> 1.569 s (-4.7 %), `tracegen_jagged` 0.106 ->
0.104 s, every stage between -2.4 % and +1.1 %. So round 0's +13.9 % `tracegen_host` and +6.2 % `tracegen_jagged`
(2 processes per arm, loaded machine) do not reproduce; they were load noise in host-side stages. Per kind
(`runs/g16-kindcmp.txt`): `lift/tracegen_host` (the real host tracegen) 0.357 -> 0.357 s; the per-kind rows above
3 % are millisecond rows (`core/tracegen_host` 0.032 -> 0.033, `core/tracegen_jagged` 0.019 -> 0.020,
`compose/tracegen_host` 0.007 -> 0.011 s), their stage sums are within the figures above.

**2^28 with the overlap off** (`SP1_METAL_CORE_OVERLAP=0`, as the test reviewer suggested; processes o28-*,
proofs 1-3): process-wide every stage within +-2.2 % except `tracegen_host` 0.077 -> 0.081 s (+4.5 %, +3 ms, of
which +4 ms is GPU-idle time) and three sub-10 ms rows (`basefold_batch` +3.3 %, 0.2 ms; `evaluation_claims`
-10.4 %); per task `tracegen_host` 0.454 -> 0.452 s (-0.4 %) and every stage within -2.0 to +0.8 %. The +3 ms is
idle time charged to the process-wide stage, not slower host work.

**2^28 shipped default** (overlap on; p28-*, proofs 2-3; the process-wide table interleaves shards here, E-W6-6):
process-wide `tracegen_device` +3.5 % (0.171 -> 0.177 s, +6 ms) and two sub-5 ms rows above 3 %; everything else
within +2.0 % or faster, `tracegen_host` -9.5 %. Per task every stage is within -4.6 to +2.3 % (`tracegen_device`
0.174 -> 0.178 s, +2.3 %). Per kind the core rows are +3-4 % and the overlap rows -2 to -9 %: with eager commit
more core work runs while the lift holds the GPU (the overlap window), which moves wall between those two columns.

Where a figure above is above 3 %, it is shown with its absolute size; I judge none of them slower work, and the
per-task split (the reviewer's requested check) is within 3 % at all three settings.

## 5. Gates

Fix round 1 re-runs at the merged head `9c142ee6a` (logs `logs/r3-*`, `t2p/*-20261130T20*`, `t2p/*-20261201T*`):

| Gate | What | Result at `9c142ee6a` |
|---|---|---|
| P1 / G-DET | `T2P_DET=1 T2P_REPEAT=2 t2p.sh metal zkop` | 2/2 accepted, proof bytes equal to `cpu-det/proof.bin` (asserted), transcripts equal (`logs/r3-t2p-metal-zkop.log`) |
| | `T2P_DET=1 t2p.sh compress-metal zkop` | accepted, bytes equal, transcripts equal (`logs/r3-t2p-compress-zkop.log`) |
| | `T2P_DET=1 t2p.sh shrinkwrap-metal zkop` | accepted, bytes equal (`logs/r3-t2p-shrinkwrap.log`) |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 T2P_DET=1 t2p.sh metal zkop` (eager on) | accepted byte-equal, validation enabled, no validation message (`logs/r3-t2p-gval.log`) |
| G-BX (touched tests) | `metal_launch`, `metal_o1_profile` (light) | 28/0/9 and 3/0/5 (`logs/r3-t-launch-o1.log`); the three batched-commit tests run in both eager modes |
| G-REG | fmt check; clippy `-D warnings` on `sp1-gpu-sys` all targets; `SP1_GPU_BACKEND=none` check, native and `x86_64-unknown-linux-gnu` | clean / clean / rc 0 / rc 0 (`logs/r3-clippy.log`, `r3-check-none.log`, `r3-check-linux.log`) |
| G-PERF / G-MEM | 4.1 / 4.2 | -0.44 % at 2^28, -0.85 % at 16 GiB / B inside the tier figures (base drift noted) |

At `22ad827c6` (before the merge; `logs/r2-*`): `metal_launch` 28/0, `metal_o1_profile` 3/0, `t2p metal zkop` and
`compress-metal zkop` det accepted with equal transcripts, `SP1_GPU_BACKEND=none` checks rc 0.

Round 0 (at `aeb27ab4d`/`a46541bd1`, kept for reference; race mode and G-BUD were not re-run in round 1, as the fix
commits change only the fault message's index and the tests):

| Gate | What | Result |
|---|---|---|
| P1 / G-DET | `T2P_DET=1 T2P_REPEAT=2 t2p.sh metal zkop` (fixture copy `fixtures/`) | 2/2 accepted, **proof bytes == `cpu-det/proof.bin`** (the harness asserts it), transcripts equal |
| | `T2P_DET=1 t2p.sh compress-metal zkop` | accepted, **bytes == `compress-cpu-det/proof.bin`**, transcripts equal |
| | `T2P_DET=1 t2p.sh shrinkwrap-metal zkop` | accepted, bytes equal |
| | race mode `T2P_REPEAT=2 t2p.sh metal zkop` | 2/2 accepted |
| | Groth16 fixed randomness | not re-run: no Groth16 code touched, and the wrap proof it consumes is byte-equal in det mode |
| G-BX | `sp1-gpu-sys` suite in two `t3_status.sh --only` groups (`t3a/`, `t3b/`; light, over-budget rerun exclusive) | first run 401 pass, 3 fail, 68 ignored. The 3 failures were the batched-commit tests listed in section 4 (`dispatch_cap_from_the_environment`, `fault_word_fails_the_request`, `dispatches_past_the_sample_buffer_are_counted`); after pinning them to `SP1_METAL_EAGER_COMMIT=0`, `metal_launch` 28/0/9 (with the 2 new tests) and `metal_o1_profile` 3/0/5 pass (`logs/t-launch.log`, `logs/t-o1.log`) |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 T2P_DET=1 t2p.sh metal zkop` (eager on; without `SP1_METAL_DEBUG`, which bypasses eager commit) | accepted byte-equal, "Metal API/GPU Validation Enabled", no validation message |
| G-IR | no kernel source change | unchanged (not re-run) |
| G-MEM | 4.2 | unchanged |
| G-PERF | round 0, loaded machine | -0.6 % / -0.6 to -0.7 % (superseded by 4.1) |
| G-BUD | `T2P_BUDGET=11489037516 t2p.sh refuse zkop` and `compress-refuse zkop` | both refuse cleanly, nothing allocated (`phys_footprint` 0.03 GiB) |
| G-REG | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check`; `cargo +1.97.1 clippy --release --no-deps -p sp1-gpu-sys --all-targets -- -D warnings -A incomplete-features` | clean (no allow attribute added) |
| | `SP1_GPU_BACKEND=none cargo +1.97.1 check --release -p sp1-gpu-sys --tests`; same with `--target x86_64-unknown-linux-gnu` | rc 0 / rc 0 (the change is in `sys/src/metal/`, compiled only for the Metal backend) |
| C1 | Linux/Windows Docker builds | OWNER-BLOCKED (E-W1b-1), as before |
| G-PERF | O12 sustained run | not run (one-family scheduling change; the gate's sustained run covers it) |

## 6. Verified vs assumed

- **Verified (M5 Max, 36 GB):** the profile and the per-step hand-off timings above; det byte equality of the core
  shard (2/2), the compressed proof and the chained shrink-wrap with eager commit on; race-mode acceptance; API and
  shader validation with eager commit on; the A/B and peaks above (fix round 1: quiet machine, other processes'
  %CPU sampled during every lock hold); the per-task stage split at 16 GiB, 2^28 and 2^28 overlap off; the
  selection function; that `flush_if_idle` is what commits (the child test); the fault index in both modes.
- **Assumed / not measured:** that other GPUs gain or at least do not lose (hence the M5 Max-only default: an M1-M4,
  plain M5 or M5 Pro run of the A/B with `SP1_METAL_EAGER_COMMIT=1` vs `0` decides it); a real 24 GB Mac (emulated
  with `--budget 16G` and `SP1_METAL_POOL_ARENA=0`). Round 0's loaded-machine A/B is superseded by the quiet one.

## 7. PARITY rows (appended to `PARITY.md` § 1b, subsection "WH1")

| Feature | CUDA / HIP / SYCL | Metal (WH1) | Parity item |
|---|---|---|---|
| When a launch is submitted | CUDA/HIP: at launch (the driver's queue); SYCL: at submit | default (non-M5 Max): with its command buffer at the next sync/readback or the 2,048-dispatch cap; `SP1_METAL_EAGER_COMMIT` (default on for "Apple M5 Max"): a launch on a stream with no work running commits at once, closer to CUDA's | none (Metal scheduling; same work and order) |
| Kernel fault message "launch N" | n/a | N counts the stream's launches since its last batched commit, the same N as without eager commit (the stream carries the launches of its eagerly committed command buffers); when the faulting launch is in an eagerly started command buffer the message reads "launch N since the stream's last batched commit; i of its eagerly started command buffer" | none (diagnostic text) |
| `SP1_METAL_PROFILE` report | n/a | gains `eager_flushes=` at the end of each line | none |

## 8. Owner decisions

1. **Eager commit default** on the M5 Max only (`EAGER_COMMIT_VERIFIED_CHIPS`); other chips keep the batched commit
   until an owner A/B there. Not a P5 correctness gate (no GPU ordering), only a "measured here" gate. Exact owner
   step on another Mac: build this branch's server, then alternate `SP1_METAL_EAGER_COMMIT=1` and `=0` processes of
   V8's `metal_worker_zkop_mix_benchmark` (3+3, warm-up discarded) at that Mac's default tier; add the name prefix if
   `1` is not slower by more than 1 %.
2. The hand-off levers of section 3 all need an owner decision: (a) O7's overlap on the 24 GB tier (~0.7-0.9 s per
   proof at 16 GiB, the largest); (b) O11 commit-only cache at 24 GB (~0.35 s); (c) lift CPU verification after the
   task reports (0.2-0.6 s at 16 GiB, changes failure semantics); (d) keeping or pre-creating the trimmed 4 GiB arena
   chunk (0.07 s at 2^28; memory). None changed here.

## 9. Hand-offs

- **Device-side finalize for zerocheck, jagged sumcheck and the FRI fold** (O3/O6 or an O2 follow-up): the only way
  left to remove round readbacks; ceilings in section 2. Each round costs ~250 us of Metal completion + launch
  latency that no host-side change removed here.
- **Recursion executor** (upstream CPU): 23-24 ms per lift on the GPU's critical path at both settings
  (0.27 / 0.52 s per proof).
- **First shard's record at proof start** (98-112 ms against 33-75 ms later; the controller's first chunk runs
  beside it): a CPU item for the zk-miner worker's single-proof latency.
- **E-W6b-16 idle trim** (W7): interacts with (d) above; a pre-created chunk at `proof_begin` would undo part of an
  idle trim's saving during the proof's first shard.
- The temporary instrumentation (`scratch/sp1/W7/WH1/tools/exploratory-instrumentation.diff`) and `tools/*.py`
  can be reused for the next hand-off measurement.

## 10. Fix round 1: review findings and what was done

| finding | done |
|---|---|
| P2 not met (loaded machine; 2 kept B processes at 16 GiB) | Re-measured against the new tip `96d2f582a` with 4+4 processes per setting, quiet gate before each lock attempt and %CPU sampling during each hold (4.1). One invalidated process (a build started during it) was re-run, so each arm has 4 processes, 12 proofs. Result -0.44 % / -0.85 %, per-process medians not overlapping. |
| P3 at 16 GiB: `tracegen_host` +13.9 %, `tracegen_jagged` +6.2 % on 2 processes | Re-measured with 3+3 profiled processes on a quiet machine plus O1's per-task split (4.3): +0.9 % and -2.4 % process-wide, -4.7 % and -1.9 % per task. Round 0's figures were load noise. |
| P3 at 2^28: `tracegen_host` +9.3 %; check with the overlap off | 2^28 with `SP1_METAL_CORE_OVERLAP=0`, 3+3: per task every stage within 3 % (`tracegen_host` -0.4 %); process-wide `tracegen_host` +3 ms (+4.5 %), idle time. Shipped default: per task within 3 %, the process-wide `tracegen_device` +6 ms (+3.5 %) is recorded in 4.3. |
| Note and PARITY stale vs `b65076cf8`/`22ad827c6` (tests pin eager 0; N smaller) | Section 4 test text, section 7 and `PARITY.md`'s WH1 row now describe both-mode tests and the `launch_base` index; the gates were re-run at the merged head (5). |
| Fault index at `a46541bd1` with eager on | Fixed in `22ad827c6` (before this round; verified by the test reviewer); `fault_word_fails_the_request` asserts the exact index in both modes, re-run here. |
| `phys_footprint` 16.09 GiB above the BASELINES range | Recorded as base drift (4.2): this round the base reaches 16.10 GiB and B 16.07 GiB. Tier figures unchanged (P4); widening the documented range is listed for the owner. |
| Hand-off not shrunk | Unchanged: every remaining lever on the hand-off path needs memory (P4), an owner-gated knob that is off at 24 GB by decision (O7 overlap, O11 commit-only cache), a change of when a failed lift verification fails the task, or upstream CPU code (section 3 table, with ceilings). The item delivers the measured breakdown and the owner options (8.2); with the overlap off at 2^28 the GPU idle charged to `after_shard` (1.08-1.11 s per proof) is what R1's 1.07 s referred to. |

## Shared files

`PARITY.md` (one appended § 1b subsection "WH1") and `BASELINES-SP1.md` (one appended section "WH1") only,
additive. No `sys/build.rs`, `sys/src/metal/mod.rs`, kernel table, `Cargo.toml` or `Cargo.lock` change; no new
crate. `launch.rs` and `stream.rs` gain code (additive; the `Counters` struct gains one public field).
Fix round 1: the WH1 rows of `PARITY.md` (the fault-index row reworded) and the WH1 section of `BASELINES-SP1.md`
(figures replaced by the round-1 A/B) are edited only inside WH1's own appended parts; no other shared file.
