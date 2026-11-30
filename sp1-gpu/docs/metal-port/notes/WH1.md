# WH1: readback waits and shard hand-off (W7)

Date 2026-11-30. Branch `sp1metal/WH1` (worktree `/Users/user/zkminer/deps/sp1-wt-WH1`), from `zkminer/metal`
`acde45312`. Machine: M5 Max (32 GPU cores), 36 GB (`hw.memsize` 36 GiB), macOS 27.2.1. Paths are relative to
`sp1-gpu/crates/` unless absolute. Scratch, logs, tools and binaries: `/Users/user/zkminer/scratch/sp1/W7/WH1/`
(`runs/` every benchmark and timeline, `tools/` the scripts, `t2p/` and `t3a/`, `t3b/` the gate logs, `bin/` the
servers: `A-server` = base `acde45312` sha256 `56dc2d54e8a8...`, `B1-server` = this branch's code sha `b5e6b50286ac...`; a
rebuild at the final commit differs from it only in the embedded git hash, 190 bytes, same size).

Item: LEADS.md section 6 and PLAN E-W6b-5 lead #2 ("remaining host waits and the between-shard hand-off").
Asked: profile first at the 2^28 setting and at 16 GiB (arena off), list the top wait sites, remove waits where
the transcript allows (O2's deferred-readback pattern), and shrink the hand-off without new memory (P4), O7's
overlap defaults unchanged.

## Result (short)

1. **Profile (section 1).** With the shipped defaults (arena on, O7 overlap on at 2^28) the GPU idles **1.43-1.48 s
   per proof at 2^28** (12 %), not R1's 2.31 s: R1's figure was measured with the overlap off. At 16 GiB (arena
   off, overlap off) it idles **4.15-4.33 s** (21 %). Per readback round the idle is ~250 us: ~65-70 us from the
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
   **A/B: -0.6 % at 2^28 (12.020 -> 11.949 s), -0.6 to -0.7 % at 16 GiB (19.701 -> 19.576 s)**; host waits per
   proof unchanged (3,435 / 6,759); peaks unchanged. Small but outside the A-arm spread at 16 GiB, and consistent
   with the timeline (GPU idle -0.07 s per proof at 2^28, -0.08 to -0.13 s at 16 GiB).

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
  pin `SP1_METAL_EAGER_COMMIT=0`: they test one command buffer's cap, fault index and sample buffer, which an eager
  first commit splits. With eager on, a fault's "launch N" index counts from its own (smaller) command buffer.

### 4.1 Interleaved A/B (rule P2)

A = `bin/A-server` (`acde45312`), B = `bin/B1-server` (this branch), same client binary (`bin/client`, the merged
tree's `metal_worker_bench`, sha `f7d38840f5d6`), `tools/run.sh` + `tools/ab.sh`, one process per run, exclusive
`gpu-run --huge`, warm-up process discarded. Order 2^28: A0 A1 B1 B2 A2 A3 B3 A4 B4 B5 A5; 16 GiB: A0 A1 B1 B2 A2
A3 B3 A4 B4. **Not a fully quiet machine**: ZS13 and IT1 held the GPU lock between my runs and built in between; the
1-minute load at my process starts and ends was 1.8-9.4. "Kept" sets aside processes with a load above 6 at start
or end (2^28: A4, B4; 16 GiB: A1, B1, B2). Summaries: `tools/absum.py ab28|ab16`.

| setting | A median (range, n) | B median (range, n) | B vs A |
|---|---|---|---|
| 2^28, all runs | 12.021 s (11.972-12.265, 15) | **11.949 s** (11.924-12.091, 15) | **-0.60 %** |
| 2^28, kept | 12.020 s (11.972-12.144, 12) | 11.949 s (11.924-12.091, 9) | -0.59 % |
| 16 GiB, all runs | 19.707 s (19.666-21.653, 12) | **19.576 s** (19.514-21.646, 12) | **-0.67 %** |
| 16 GiB, kept | 19.701 s (19.666-19.762, 9) | 19.576 s (19.514-19.618, 6) | -0.63 % |

At 16 GiB the kept ranges do not overlap. At 2^28 they overlap at the top (each arm's first scored proof is
12.03-12.14 s in both); per-process medians A 12.021 / 11.988 / 11.994 / 12.028, B 11.943 / 12.016 / 11.949 /
11.937 (A4/B4 set aside). 4.18 M c/s at 2^28 (50,007,139 / 11.949 s), 2.55 M c/s at 16 GiB.

### 4.2 Peaks (P4, G-MEM: max over every A/B process)

| setting | GPU-resident peak A / B | `phys_footprint` lifetime max A / B | BASELINES tier figure |
|---|---|---|---|
| 2^28 | 13.56-13.59 / 13.56-13.58 GiB | 16.05-16.09 / 16.05-16.09 GiB | 13.56-13.58 / 16.01-16.07 |
| 16 GiB | 12.73-12.76 / 12.73-12.74 GiB | 14.70-15.09 / 14.71-15.10 GiB | 12.71-12.74 / 14.59-15.11 |

Equal between the arms. At 2^28 both arms reach 16.09 GiB `phys_footprint` (0.02 GiB above the BASELINES range,
in A as well: the base's variance this session, not this change), and A reached 13.59 GiB GPU-resident once.

### 4.3 Per stage (rule P3)

2^28, 3 profiled processes per arm (A B B A A B), proofs 1-3 (`runs/pf28-stagecmp.txt`, R1's `stagecmp.py`):
every stage is faster or within noise except `tracegen_host` +9.3 % (0.647 -> 0.707 s) and `tracegen_device`
+3.0 % (+6 ms). Both are attribution, not work: at 2^28 the stage table charges overlap-window time to the latest
stage change of any thread, and a core shard's `tracegen_host` stage includes its wait for the prover permit while
the lift holds the GPU; the per-kind table (`runs/pf28-kindcmp.txt`) shows every core-kind stage 3-6 % faster and
the overlap window longer by the same work (core GPU busy in the overlap 2.22 -> 2.42 s). GPU busy per proof
10.589 -> 10.616 s (+0.25 %).

16 GiB, 2 profiled processes per arm (A2/A3 and B1/B2; the first A process was a lock-wait timeout and was
re-run as A3), proofs 1-3 (`runs/pf16-stagecmp.txt`): wall 19.760 -> 19.573 s, GPU idle 4.060 -> 3.840 s; every
stage within ±3 % or faster except `tracegen_host` +13.9 % (0.469 -> 0.534 s) and `tracegen_jagged` +6.2 % (+6 ms).
`tracegen_host`'s GPU-idle is unchanged (0.437 -> 0.432 s): its wall grows by GPU work now running inside its window
(busy 0.032 -> 0.101 s). By kind: lift 0.359 -> 0.359 s, compose 0.013 -> 0.013, core 0.031 -> 0.036 (+5 ms over
22 shards), and the compose+core overlap window 0.066 -> 0.125 s (a core shard that waits there for the permit while
the compose shard holds the GPU). So no host work got slower; the moved time is attribution. I state the two stage
figures as measured; the reviewer may judge them against P3.

## 5. Gates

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
| G-PERF | 4.1 | -0.6 % / -0.6 to -0.7 % |
| G-BUD | `T2P_BUDGET=11489037516 t2p.sh refuse zkop` and `compress-refuse zkop` | both refuse cleanly, nothing allocated (`phys_footprint` 0.03 GiB) |
| G-REG | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check`; `cargo +1.97.1 clippy --release --no-deps -p sp1-gpu-sys --all-targets -- -D warnings -A incomplete-features` | clean (no allow attribute added) |
| | `SP1_GPU_BACKEND=none cargo +1.97.1 check --release -p sp1-gpu-sys --tests`; same with `--target x86_64-unknown-linux-gnu` | rc 0 / rc 0 (the change is in `sys/src/metal/`, compiled only for the Metal backend) |
| C1 | Linux/Windows Docker builds | OWNER-BLOCKED (E-W1b-1), as before |
| G-PERF | O12 sustained run | not run (one-family scheduling change; the gate's sustained run covers it) |

## 6. Verified vs assumed

- **Verified (M5 Max, 36 GB):** the profile and the per-step hand-off timings above; det byte equality of the core
  shard (2/2), the compressed proof and the chained shrink-wrap with eager commit on; race-mode acceptance; API and
  shader validation with eager commit on; the A/B and peaks above; the selection function; that `flush_if_idle` is
  what commits (the child test).
- **Assumed / not measured:** that other GPUs gain or at least do not lose (hence the M5 Max-only default: an M1-M4,
  plain M5 or M5 Pro run of the A/B with `SP1_METAL_EAGER_COMMIT=1` vs `0` decides it); a real 24 GB Mac (emulated
  with `--budget 16G` and `SP1_METAL_POOL_ARENA=0`); a quiet machine (load 1.8-9.4 with ZS13 and IT1 running between
  my runs; processes above load 6 are shown and set aside).

## 7. PARITY rows (appended to `PARITY.md` § 1b, subsection "WH1")

| Feature | CUDA / HIP / SYCL | Metal (WH1) | Parity item |
|---|---|---|---|
| When a launch is submitted | CUDA/HIP: at launch (the driver's queue); SYCL: at submit | default (non-M5 Max): with its command buffer at the next sync/readback or the 2,048-dispatch cap; `SP1_METAL_EAGER_COMMIT` (default on for "Apple M5 Max"): a launch on a stream with no work running commits at once, closer to CUDA's | none (Metal scheduling; same work and order) |
| Kernel fault message "launch N" | n/a | N counts from the launch's command buffer; with eager commit the first launch after an idle stream starts a new one, so N can be smaller than the caller's launch count | none (diagnostic text) |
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

## Shared files

`PARITY.md` (one appended § 1b subsection "WH1") and `BASELINES-SP1.md` (one appended section "WH1") only,
additive. No `sys/build.rs`, `sys/src/metal/mod.rs`, kernel table, `Cargo.toml` or `Cargo.lock` change; no new
crate. `launch.rs` and `stream.rs` gain code (additive; the `Counters` struct gains one public field).
