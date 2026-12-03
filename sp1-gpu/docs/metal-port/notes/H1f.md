# H1f: first-use cost after CPU-written buffers, and `test_zerocheck_real_traces` (Wave 3)

Item from E-W2-6 (allocator/residency owner; not on the W3 critical path). Acceptance:
`test_zerocheck_real_traces` passes 3/3 in a warm process, and a check of whether large trace uploads pay the
same first-touch cost (fix or record).

Branch `sp1metal/H1f`, worktree `deps/sp1-wt-H1f`, from `zkminer/metal` at `b0956ea78`. Scratch and logs:
`/Users/user/zkminer/scratch/sp1/W3/H1f/`. All runs on the M5 Max (36 GB, macOS 27.2), release, exclusive
`gpu-run` (16 GiB budget) unless stated, memguard running. The machine was **loaded** (other agents; load
average 5 at the start, 20-24 during the final runs), so every time below is informational (G-PERF: recorded,
not asserted).

## Result in one paragraph

The cause named in E-W2-6 ("the GPU's first read of freshly CPU-written shared buffers") is **not** what
fails the test. Measured here, a CPU-written buffer costs the GPU nothing measurable to read once its block
has been used before (pooled), and the zerocheck after an in-place CPU rewrite of the whole 31 MB bytecode is
as fast as the steady state. The failure is the **GPU's power state** before the timed zerocheck:
- **(A) wake-up after about 2-2.5 s without GPU work**: the first command buffer pays a cost that grows with
  the bytes resident in the process, about 8 ms per GiB (12 ms with 1 GiB resident, 46-49 ms with 6 GiB).
  The 5000-chip bytecode takes about 2.7 s of CPU work to compile and flatten, so the timed zerocheck after it
  paid 33-48 ms more. The 122-chip upload takes 67 ms, so it paid none of this.
- **(B) a slower first stage after a short idle**: after as little as 70 ms without GPU work, the next
  zerocheck takes about 28 ms instead of 18 ms, whatever the machine size and whether or not anything was
  uploaded (most likely the GPU clock ramping up again; not established).

The I3b reviewer's device-to-device "touch" helped because it woke the GPU, not because it touched the
pages. Neither effect is per-shard work, which is what the test compares, so the fix is in the test (Metal
arm only): one untimed zerocheck against each machine, then the best of three timed ones. **3/3, then 5/5,
pass** (ratios 0.83-1.10). A positive control (GPU work proportional to the machine size added inside
`zerocheck`) still fails the assertion (1.91x). No runtime code changed: there is no allocator or residency
defect to fix. Large trace uploads pay (A) after an idle gap and a **fresh-block** cost on first use, which
the pool already amortizes; the CPU-written pinned source itself adds about 10 % to a blit (recorded, not
fixed).

## What changed

| File | Change | Shared? |
|---|---|---|
| `crates/zerocheck/src/lib.rs` (`tests::test_zerocheck_real_traces`) | The prove call becomes a closure. On Metal (`sp1_gpu_cudart::sys::BACKEND == "metal"`, with an H3 `Metal arm` citation): one untimed zerocheck, then the best of three timed. Other backends: unchanged (one timed call, no warm-up). The proof that is verified is the one timed. | no (test module of the zerocheck crate) |
| `crates/sys/tests/metal_first_touch.rs` (new) | `cpu_written_buffers_read_back_on_the_gpu` (data check, `--light`, about 130 MiB) and three `#[ignore]`d measurements: `measure_first_use_after_cpu_write`, `measure_first_submit_after_idle` (`H1F_RESIDENT_GIB`, default 6), `measure_trace_upload`. `#![cfg(all(target_os = "macos", metal_backend))]`. | no (new file; auto-discovered, no `Cargo.toml` entry) |
| `docs/metal-port/notes/H1f.md` | this note | no |

**No shared file was edited** (`sys/build.rs`, `sys/src/metal/mod.rs`, the kernel table, `Cargo.toml`s,
`PARITY.md`, `T3-status.md`): nothing to resolve at the merge. The PARITY and T3 rows below are for the gate.

Not ported from CUDA/HIP/SYCL: there is nothing to port. The upstream test (CUDA) times the first zerocheck
after `upload_compiled_bytecode`. On CUDA the pageable `from_host_slice` is a copy-engine transfer, so the
GPU is busy (awake) during the upload; on Metal a large pageable upload is a CPU `memcpy` into the shared
buffer (`sys/src/metal/copy.rs`, H1c), and the GPU stays idle through the whole compile and upload. This is
an inference from the two copy paths, not measured on CUDA.

## Measurements

### 1. The failing test, reproduced (before the fix)
`SP1_GPU_TEST_FIB_STDIN_N=10 cargo test --release -p sp1-gpu-zerocheck --lib -- tests::test_zerocheck_real_traces --exact`,
3 processes: **FAIL 3/3**, 36.4 vs 77.6 ms (2.13x), 33.2 vs 80.0 (2.41x), 33.5 vs 78.4 (2.34x)
(`baseline-real.log`).

### 2. Where the extra time goes (scratch instrumentation, not committed)
The I3b reviewer's `exp-firstuse.diff` plus pings (a 4-byte device copy and a synchronize) placed inside and
after `upload_compiled_bytecode`, and extra zerocheck repetitions (`exp-ping.log`, `exp-stage-ping*.log`,
`exp-B.log`):

| Point | 122 chips | 5000 chips |
|---|---|---|
| First ping after the CPU flatten, **before any flat buffer is uploaded** | 0.6-0.9 ms | **33.6-42.1 ms**, all of it in the synchronize (host side under 0.1 ms) |
| Ping after the uploads (the CPU writes of 31 MB / 1.29 GB) | 0.2-0.7 ms | 0.2-4.3 ms |
| First zerocheck after upload (after a ping) | 26.8-31.5 ms | 29.8-30.8 ms |
| Next zerocheck (steady state) | 17.9-18.2 ms | 18.0-18.5 ms |
| Zerocheck after 70 ms of CPU spin (no GPU work, no upload) | 19.3-27.8 ms | 27.9-28.0 ms |
| Zerocheck after an in-place CPU rewrite of all nine flat buffers (122: 1.1-1.8 ms; 5000: 66-77 ms) | **17.9-18.0 ms** | 23.6-28.0 ms (the rewrite itself is a 70 ms idle) |

So the large cost appears before the CPU-written buffers exist (A), and the remaining first-call cost follows
an idle gap, not a CPU write (B). Residency commits are not involved (0 commits in the second upload of each
size, as the I3b reviewer found).

### 3. `measure_first_submit_after_idle` (committed; `measure.log`)
First submission (4-byte blit) after the CPU spun for the given time with no GPU work; "next" is the
submission right after.

| GPU idle | 1 GiB resident | 6 GiB resident |
|---|---|---|
| 0 ms | 0.13 ms | 0.15 ms |
| 70 ms | 0.57 ms | 0.72 ms |
| 300 ms / 1 s | 0.17 / 0.23 ms | 0.63 / 0.64 ms |
| 2 s | 1.49 ms | 1.66 ms |
| 2.5 s | **11.1 ms** | **49.0 ms** |
| 3 s (twice) | 12.5, 12.8 ms | 47.6, 48.1 ms |
| 4 s | 11.6 ms | 45.5 ms |
| next submission | 0.13-0.23 ms | 0.13-0.82 ms |

The threshold is between 2 and 2.5 s on this Mac; the cost scales with resident bytes (about 8 ms per GiB at
6 GiB). A blit is not enough to show (B); (B) was measured with the real zerocheck (table 2). An earlier
scratch probe with about 0.5 GiB resident showed 4.6-5.0 ms after 3 s (`probe3-idle.log`).

### 4. `measure_first_use_after_cpu_write` (committed; `measure.log`)
"first submission" is a 4-byte blit elsewhere, right after the CPU upload; "full read" is a blit of the
whole buffer into a warm buffer.

| Size | Fresh block, CPU-written: first submission / full read / again | Same block CPU-rewritten: first submission / full read | Pooled block CPU-written | Fresh block, GPU fill first: fill / again |
|---|---|---|---|---|
| 64 MiB | 0.97 / 0.75 / 0.50 ms | 0.55 / 1.23 ms | 0.15 / 0.76 ms | 1.65 / 0.41 ms |
| 256 MiB | 2.39 / 2.26 / 1.48 ms | 0.57 / 1.69 ms | 0.54 / 1.73 ms | 7.74 / 0.88 ms |
| 1 GiB | **7.93** / 5.62 / 5.42 ms | 0.64 / 5.41 ms | 0.70 / 5.38 ms | **23.2** / 3.60 ms |

A **fresh** block costs its first GPU use about 8 ms per GiB when the CPU wrote it first, and about 20 ms per
GiB when the GPU touches it first (the fill). That is the known fresh-buffer cost (CRITIQUE E17; H1a's
reason for pooling), paid once per block. A pooled or reused block that the CPU rewrites costs nothing
measurable on its first submission, and its first full read is within noise of later ones (1 GiB: 5.41 vs
5.42 ms).

### 5. Large trace uploads: `measure_trace_upload` (committed; `measure.log`)
The jagged-tracegen shape: the CPU writes a pinned host buffer (`cuda_malloc_host_huge`, 1 GiB), a blit
copies it into a device block.

| Case | CPU write | Blit | Same blit again |
|---|---|---|---|
| First use (fresh pinned buffer, fresh device block) | 55.0 ms | **40.0 ms** | 5.47 ms |
| Steady, 3 reps (CPU rewrite, pooled device block) | 7.7-8.4 ms | 5.84-5.93 ms | 5.32-5.94 ms |
| Steady after 3 s of GPU idle (about 2 GiB resident) | | **26.3 ms** | 5.42 ms |

Answer to the acceptance question: large trace uploads **do not** pay a per-upload first-touch cost for
CPU-written data (about +0.5 ms per GiB, 10 %, on a blit of a just-rewritten pinned buffer; recorded, not
fixed). They pay (i) the fresh-block cost on first use (about +35 ms per GiB, once per pooled block, i.e. the
first shard of a process) and (ii) the wake-up (A) when the GPU was idle for about 2.5 s or more before the
upload. Both are recorded; neither is fixed here (hand-offs).

### 6. After the fix
- `test_zerocheck_real_traces`, separate processes: 3/3 pass (122 vs 5000 chips: 19.9 vs 19.1 ms, 19.0 vs
  20.1, 20.5 vs 19.7) and two more (19.2 vs 21.1, 23.3 vs 19.3); ratios 0.83-1.10 at load 20-24
  (`fixed-real-5x.log`). A first version with the warm-up but a single timed call also passed 3/3, but one
  ratio was 1.43 under that load (`fixed-real-3x.log`), hence the best of three.
- Whole zerocheck lib suite in one process (`gpu-run`, exclusive): **26 passed, 0 failed**, including this
  test (`zc-lib.log`).
- Positive control (scratch, `control.diff` / `control3x.diff`): inside `zerocheck`, a device copy of all nine
  flat buffers (work proportional to the machine) adds about 8 ms (one copy: 19.3 vs 27.1 ms, 1.40x,
  still passes the upstream 1.5x threshold) and three copies fail the test, **1.91x** ("per-shard work
  scaled with machine size"; `control3x.log`). The test therefore still detects machine-size work; its 1.5x
  threshold is upstream's and unchanged.

## Gates

| Gate | Result |
|---|---|
| G-BX / G-DET / G-IR / G-VAL | n/a: no kernel, no runtime and no prover code changed. The test still verifies the proof of the timed call it reports (on Metal, the fastest of the three; the warm-up and the other two are not verified separately: same inputs, same challenger, deterministic). No T2′ run: the PLAN has no H1f row and E-W2-6 does not ask for one, and no production path changed. |
| G-BUD | n/a (no E2E change). |
| G-MEM | `metal_first_touch` holds at most 6 GiB + 8 KiB GPU-resident (`measure_first_submit_after_idle`, default) and 2 GiB in the other measurements (from the sizes it allocates; not sampled). The data check holds about 130 MiB. The zerocheck change adds no allocation that outlives a call (zerocheck's scratch returns to the pool). `phys_footprint` was not sampled. |
| G-PERF | Sections 1-6 (loaded machine, informational). |
| G-REG | `cargo clippy -p sp1-gpu-sys -p sp1-gpu-zerocheck --no-deps --all-targets --all-features -- -D warnings -A incomplete-features`, Metal and `SP1_GPU_BACKEND=none`: both rc 0, no allow attributes (`clippy-{metal,none}.log`). `cargo +1.97.1 check --target x86_64-unknown-linux-gnu`: `-p sp1-gpu-sys --tests` rc 0, `-p sp1-gpu-zerocheck` rc 0 (`linux-{sys,zc}.log`). `-p sp1-gpu-zerocheck --tests` for Linux stops in `ring`'s build script (no `x86_64-linux-gnu-gcc` here; `linux-zc-tests-ring.log`); the test's non-Metal arm is compiled by the `SP1_GPU_BACKEND=none` clippy run. `metal_policy_arms` 2/2 (the new `BACKEND` site is armed; `policy-arms.log`). `cargo +1.97.1 fmt` on both crates. |
| G-REV | not run by this agent (one agent, no reviewer rounds); the note lists what is verified and assumed. |

## Verified vs assumed
- **Verified (this M5 Max, macOS 27.2 only):** the reproduction; the location of the cost (before the
  uploads; in the synchronize); the idle threshold (2-2.5 s) and its growth with resident bytes; the 70 ms
  idle effect on the next zerocheck; that an in-place CPU rewrite of the bytecode adds nothing; the fresh-block
  costs; the trace-upload numbers; the fixed test 5/5 and the positive control.
- **Assumed / not established:** what (A) and (B) are inside macOS (GPU power gating with re-validation of
  resident memory for A; clock ramp for B are the likely explanations, not measured with any counter). Whether
  M1-M4, other core counts and macOS 26 have the same thresholds (P1-M14 is still pending). That CUDA's
  pageable upload keeps the GPU awake (inferred from the copy path). All times were taken on a loaded machine.

## PARITY rows to add (at the gate)
- §2 (deviation, test only): `zerocheck tests::test_zerocheck_real_traces` on Metal times the best of three
  zerochecks after one untimed warm-up per machine; CUDA times the first one. Reason: GPU idle wake-up (A) and
  first-stage slowdown (B) after the CPU-only compile and upload on Metal. Parity item: none (test-only); close
  if a CUDA run shows the same first-call cost.
- §1b (information, no deviation): no Metal first-touch cost for CPU-written pooled buffers; fresh blocks cost
  about 8 ms/GiB (CPU-first) or 20 ms/GiB (GPU-first) on first use; GPU wake after about 2.5 s idle costs about
  8 ms per resident GiB.

## T3 row to flip
`sp1-gpu-zerocheck tests::test_zerocheck_real_traces`: **fail → pass** (heavy class per E-W2-7: exclusive
`gpu-run`, `SP1_GPU_TEST_FIB_STDIN_N=10`). E-W2-6's classification (P1 timing defect, not P0) holds, but its
cause changes: a GPU power-state effect, not a first-touch defect.

## Hand-offs
- **V3 / V8 (server, E2E measurement):** a job that starts after the GPU has been idle for 2.5 s or more pays
  the wake-up once, about 8 ms per resident GiB (about 55 ms at the 6.86 GiB zkop shard peak). Cold/warm-start
  numbers in V8 should say how long the GPU was idle before the job. The first shard of a process also pays
  the fresh-block cost of its trace and scratch blocks (about 35 ms per GiB for a 1 GiB device block in
  `measure_trace_upload`); a pool prewarm at server start (V-wave or W6 allocator item) would move it out of
  the first job.
- **O-items (W6, tracegen overlap / host rounds):** (B) means that any GPU gap of 70 ms or more, for example
  CPU tracegen between shards that is not overlapped with GPU work, makes the next stage about 10 ms slower
  (18 → 28 ms for this zerocheck). Measure it on a real shard sequence before ranking overlap work; a
  keep-warm is not proposed here.
- **Benchmarks and tests that time a first call on Metal** should warm up first or say what idle gap preceded
  the call; the remaining first-call cost after a warm-up is the steady state.
- **E-W2-6 owner question (E-W2-10 e):** the classification stays P1 (timing, not correctness); the cause is
  re-attributed as above. The owner should confirm that the test-side fix (Metal arm) is acceptable instead of
  a runtime change.
