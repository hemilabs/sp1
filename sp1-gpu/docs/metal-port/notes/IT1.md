# IT1 (Wave 7): an idle server trims its memory

Branch `sp1metal/IT1` (worktree `deps/sp1-wt-IT1`), from `zkminer/metal` `acde45312`, merged up to the tip `96d2f582a` (LH1) before fix round 1; every fix-round-1 measurement is against that tip.
Owner decision: PLAN E-W6b-16 (lead E-W6b-5 #7, "idle footprint"; BASELINES "Wave 6b gate", W6b.4 idle-after-`Destroy` row).
Scratch: `~/zkminer/scratch/sp1/W7/IT1/` (`run.sh`, `try.sh`, `quiet.sh`, `idle.py`, `logs/`, `bin/`).

**Result.** When a Metal server has had no request in flight for `SP1_METAL_IDLE_TRIM_SECS` (default 30 s, at least 5 s), or 1 s after its last proving key goes away, it releases two things: the provers' idle pinned trace buffers, and the allocator's cached blocks and empty arena chunks. The prover, its keys and its device caches stay. Before the next proof, the server creates the released blocks and chunks again, the same sizes (the "refill", fix round 1), so that proof starts from a warm proof's pool and reaches the same peak.

| idle server (zkop-mix, after `Destroy`, settled) | before (`acde45312`) | after the trim | released |
|---|---|---|---|
| 2^28 (arena on, shipped default) `phys_footprint` | 10.37 GiB | **6.60 GiB** | -3.75 GiB |
| 2^28 GPU-resident | 9.58 GiB | **5.82 GiB** | |
| 16 GiB, arena off (a real 24 GB Mac) `phys_footprint` | 13.52 GiB | **5.11 GiB** | -8.41 GiB |
| 16 GiB GPU-resident | 12.73 GiB | **4.34 GiB** | |

**Peaks after a trim (P4, fix round 1).** Round 0 let the next proof refill the empty cache itself. At 16 GiB with the arena off that proof kept another mix of block sizes and went over the tier: GPU-resident 13.23-13.27 GiB and `phys_footprint` up to 15.41-15.61 GiB, against BASELINES 12.71-12.74 / 14.59-15.11 (both reviewers' logs and mine). The refill fixes this. With it, every proof after a trim reaches the warm figures: **12.73-12.76 / 14.97-15.09 GiB at 16 GiB** and **13.56-13.58 / 16.05-16.08 GiB at 2^28**. The idle controls of the same session reach 12.73-12.74 / 14.94-15.12 and 13.56-13.59 / 16.05-16.11 (§4).

**First proof after a trim** (fix round 1, with the refill), against a warm proof: **+0.080 s at 2^28 (+0.67 %)** and **+0.158 s at 16 GiB (+0.81 %)**. A control that idles as long without a trim costs +0.027 s and +0.088 s. So the trim's own share is about 0.05 s and 0.07 s. **At 16 GiB the total is over the "under 0.1 s on the next proof" that E-W6b-16 expects. This is reported to the owner, not called met (§9).** The cost is the first touch of 7.3 GiB of re-created memory, so the refill cannot remove it.

The trim never fires in V8's back-to-back scoring loop, and a setting under 5 s is raised to 5 s. The interleaved A/B shows no regression: 2^28 is -0.67 % and 16 GiB is +0.26 % (pooled medians, §5). Proofs made after a trim and its refill are byte-equal in det mode, with the arena on and with it off. No tier, shard size, pool cap or budget changed.

E-W6b-16 expected "about 11.3 → 7-8 GiB". The 11.3 GiB figure was measured at 2^28 with the arena **off**, the W6b-gate default. Since E-W6b-9 the arena is on by default at 2^28, and the idle figure there is 10.37 GiB, which drops to 6.60 GiB.

## 1. What changed

| File | Change |
|---|---|
| `crates/prover_components/src/metal_idle.rs` (new, macOS only) | `metal_idle::trim()`: frees the idle trace buffers (`idle_trace_buffers::release`, as the release before shrink-wrap does), then calls `metal_release_cached_for_idle` (`alloc::release_cached_for_idle`). That call waits for every stream, drains the cache and every empty arena chunk, and the residency observer commits the set's removals before the buffers drop (`residency.rs` `release_done`). It returns GPU-resident bytes before and after, the trace-buffer bytes and the time taken, and does nothing when `BACKEND != "metal"`. Fix round 1: `metal_idle::refill()` (see the sys rows). |
| `crates/sys/src/metal/alloc.rs` (fix round 1, additive) | `release_cached_for_idle()`: `release_cached` that first records the pool's shape, the count of cached blocks per size and the empty arena chunks per size (`PoolShape`). A second trim before any refill keeps the larger count per size. `refill_idle_pool()`: creates the recorded blocks and chunks again, largest first, minus what the cache already holds. Each one is created only while the cache stays within its cap and the budget has room. Nothing is evicted, and no block waits on a stream. It runs once per trim. `State::insert_chunk` is a move of `alloc_from_arena`'s existing six lines, so that the refill shares them; the arena path does the same work. `release_cached` and every other path are unchanged. |
| `crates/sys/src/lib.rs` (fix round 1, additive) | `metal_release_cached_for_idle()` and `metal_refill_idle_pool()`, each with a `not(metal_backend)` twin that returns `None`. Both are `#[cfg(target_os = "macos")]`. |
| `crates/prover_components/src/lib.rs` | +3 lines: `#[cfg(target_os = "macos")] pub mod metal_idle;` (additive). |
| `crates/server/src/idle_trim.rs` (new, macOS only) | `IdleTrim`: counts in-flight requests and keys held across every connection, and runs a trimmer task that polls every 250 ms. Knob parser (fix round 1: a floor of 5 s, `MIN_IDLE_TRIM`) and unit tests. Fix round 1: `begin(prove)` runs the refill before a proof that follows a trim, while that proof is already counted in flight. The log line's footprint is read 3 s after the trim, or earlier if a request arrives, and the line says which. |
| `crates/server/src/server.rs` | The trimmer is started only on macOS with `BACKEND == "metal"` and the knob not off. Each request is counted in flight (`IdleTrim::begin`) until its response is sent. Fix round 1: after a proof it stays in flight until the host memory release that follows ends (the guard moves into that `spawn_blocking`). Setup and Destroy update the key count, and so does a connection's `Drop` (its keys go with it). `phys_footprint` is now `pub(crate)`. Every addition is `#[cfg(target_os = "macos")]`. The only lines shared with CUDA bind `insert`/`remove`'s return value to `_replaced`/`_removed`, which changes nothing. |
| `crates/server/src/main.rs` | `#[cfg(target_os = "macos")] mod idle_trim;` |
| `crates/sdk/tests/metal_worker_bench.rs` | V8 bench: `SP1_V8_TRIM_ROUNDS=<n>` with `SP1_V8_TRIM_WAIT_SECS=<s>` runs n rounds of [idle s, then zkop-mix(3202) proved with the held key, then a warm proof at once], and prints the medians. `SP1_V8_IDLE_SECS` (W6b) still measures idle after `Destroy`. |
| `crates/shard_prover/tests/metal_transcript.rs` | T2′ harness: `T2P_TRIM_BETWEEN=1` runs `metal_idle::trim()` before every compressed repeat after the first, so the det check covers proofs made after a trim. |

None of the listed shared files was touched: `sys/build.rs`, `sys/src/metal/mod.rs`, the kernel table, any `Cargo.toml`, `PARITY.md` and `BASELINES-SP1.md`. Fix round 1 adds to `sys/src/lib.rs` and `sys/src/metal/alloc.rs`. Both changes are additive (new functions, one new `State` field, and the six-line move above). No kernel change and no new crate. The PARITY and BASELINES rows are in §8, for the gate to merge.

### Behaviour (the rules)

- **When it trims.** No request has been in flight for `SP1_METAL_IDLE_TRIM_SECS` seconds (unset or empty: 30 s; `0`, `off`, a negative or non-numeric value: never; a value under 5 s is raised to 5 s, fix round 1). With no proving key held on any connection, the wait is `min(1 s, that)`: when the last key is destroyed, or its connection closes, the trim follows about 1 s later. It trims once per idle period; the next request re-arms it. A fresh server never trims before its first request.
- **Never during a proof.** A request is counted in flight before it takes the trimmer's lock, and the trimmer checks the count while it holds that lock. So either the trimmer sees the request and skips, or the request waits for the trim, which took 0.4-141 ms in every measured trim. The refill runs after that, inside the request's in-flight span. Unit test `a_request_waits_for_a_trim_under_way`.
- **Not between back-to-back proofs.** Each request restarts the clock. In V8's loop the gap between proofs is 0.60-0.71 s, and the `execute` call is client-side. In zk-miner, a scoring run's gaps are the same. No trim happened in any A/B "new" run: 0 `metal-idle-trim: after` lines in the 7 kept fix-round-1 logs. The reviewer's run with `SP1_METAL_IDLE_TRIM_SECS=0.3` trimmed before every back-to-back proof and cost each one 0.17-0.24 s. Fix round 1 raises any value under `MIN_IDLE_TRIM` (5 s) to 5 s, which is 7× V8's largest gap (unit test `the_idle_time_knob`). The host release after a proof now runs inside the request's in-flight span, so the 1 s keyless trim cannot start while it runs.
- **The refill (fix round 1).** The first proof request after a trim creates the released blocks and chunks again before the proof starts: 42 buffers, 7.26-7.28 GiB in 0.5-1.5 ms at 16 GiB; 29-32 buffers, 2.10-2.12 GiB in 0.8-0.9 ms at 2^28. Setup and destroy requests do not refill (unit test `only_a_proof_after_a_trim_refills`). The refill only creates buffers. Their pages are touched by the proof, as the proof's own fresh allocations would have been. So the refill does not hold memory during the idle period.
- **Even if a proof did overlap a trim, it would stay correct.** A buffer a shard holds is never idle, and a block a proof holds is never cached. `release_buffers` waits for every stream, and the sticky-failure quarantine (SEC1) still applies.
- **Log.** At start: `metal-idle-trim: on, after 30.0 s idle (1.0 s with no proving key; SP1_METAL_IDLE_TRIM_SECS)`. After each trim: `metal-idle-trim: after X s idle, N key(s) held; released … GiB (idle trace buffers … GiB) in … ms; GPU-resident a -> b GiB; phys_footprint c -> d GiB (read 3.03 s after the trim); <alloc breakdown>`. Before the next proof: `metal-idle-trim: refill before the proof: N buffers, … GiB in … ms; … GiB not created (…)`.
  - Released pages leave `phys_footprint` in steps. In `run-idle16-r1` the sampler shows 13.79 → 5.40 GiB within 0.2 s, a plateau, then 5.11 GiB 1.3 s after the trim. Round 0 read the footprint 1 s after the trim, and the first version of round 1 stopped at the first steady pair of readings. Both could report the plateau (5.40), or worse, a stale 12.06 (the reviewer's log). The trimmer now reads at 3 s. In every fix-round-1 run that matches the sampler: 5.11-5.12 GiB at 16 GiB, 6.61 GiB at 2^28.
  - If a request arrives in those 3 s, the trimmer reports the last reading taken before it, marked `a request arrived, not settled`. The reviewer saw an "after" figure of 13.38 GiB that already included a starting proof's memory, and this prevents that. The line is a diagnostic; the sampler (`SP1_METAL_MEM_SAMPLE_MS`) is the measurement.

### Verified vs assumed

- **Verified (measured):** every number in this note. The memory really returns: the residency removals are committed by `release_done` before the drop, and `phys_footprint` falls within 1.3 s (sampler, §3). After the trim nothing is cached (`cached 0 MiB`, `pinned host 0 MiB`). Each refill created everything it had recorded (`0.00 GiB not created`), and the proofs after it allocated nothing fresh (§4).
- **Assumed:**
  - That 30 s is a good default for zk-miner's job cadence. I did not measure gaps between real mining jobs (§6).
  - That 24 GB Macs behave like this Mac at `--budget 16G` with `SP1_METAL_POOL_ARENA=0`. This is the emulation the task asked for; no real 24 GB Mac was measured.
  - That the refill can be short only when memory is tight. Then it creates fewer blocks, never more, and the proof allocates the rest itself as in round 0. Every measured refill created all it had recorded.
  - That the host-memory release overlapping a keyless trim would have been harmless, as the reviewer suspected. It is not tested, and since fix round 1 it cannot happen.

## 2. Gates (re-run in fix round 1 on `ac9957494` + the log-line change)

| Gate | Result |
|---|---|
| Unit tests | Run under `gpu-run --light` (`logs/ut-r1b-*.log`, `ut-r1c-server.log`). `sp1-gpu-server` bin tests: 10/10 pass. 5 of them are new: knob parsing with the 5 s floor, the due rule, request/key/connection accounting, a request waits for a trim under way, and only a proof after a trim refills. `sp1-gpu-sys` `metal_alloc`: 21/21 pass, 1 new (`the_idle_trim_remembers_the_pool_and_the_refill_creates_it_again`: shape kept across two trims, already-cached sizes counted, no stream wait, cache cap respected, once). `sp1-gpu-sys` lib: 12/12. `sp1-gpu-prover` lib: 19/19. |
| G-BX / G-DET (P1) | **Det byte-equality after a trim and its refill.** Setup: `T2P_DET=1 T2P_REPEAT=2 T2P_TRIM_BETWEEN=1 t2p.sh compress-metal zkop` on a cloned fixture root (`scratch/sp1/W7/IT1/fixtures`). `T2P_TRIM_BETWEEN=1` now runs the trim, then the refill, before run 1, as the server does; `=2` runs the trim alone. <br>- Arena on: the trim released 5.07 GiB (GPU-resident) and the refill created 29 buffers (3.92 GiB). <br>- `SP1_METAL_POOL_ARENA=0`: 8.33 GiB released, 37 buffers (7.19 GiB) created. <br>In both, every event of both runs' transcripts equals the CPU det golden ("transcripts and verdicts are equal", both accepted), and "repeat 1 vs 0: transcripts equal; proof bytes equal" (`logs/t2p/compress-metal-zkop-det-20261130T184812.log`, `…T185011.log`). Round 0 (trim alone): `…T062720.log`, `…T062821.log`. Every V8 proof after a trim verified: 9 at each setting in the kept fix-round-1 runs, plus the functional runs. There is no Groth16 change, so the fixed-randomness bytes are not touched. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, `t2p.sh compress-metal fib`, det, 2 runs, with the trim (4.5 GiB released) and the refill (33 buffers, 3.32 GiB) between them. API and GPU validation were on. There was no validation error, no fault and no residency report, and both runs were byte-equal to the golden (`logs/t2p/compress-metal-fib-det-20261130T185200.log`). |
| G-IR | Not applicable: no kernel, metallib or kernel-table change. |
| G-MEM | §3, §4 (peaks after a trim) and §5. |
| G-BUD | Not re-run. The budget and refuse paths are unchanged. The refill checks the budget (`fits_charge`) and the cache cap for every buffer and never evicts, and the `metal_alloc` test covers the cap. Under `--budget 16G` every run passed and every refill created all it recorded (`0.00 GiB not created`). |
| G-PERF / P2 / P3 | §4 and §5. |
| G-REG | `SP1_GPU_BACKEND=none cargo +1.97.1 check --release -p sp1-gpu-server -p sp1-gpu-prover -p sp1-gpu-sys --tests`: pass (`logs/g-r1c-none.log`). The `x86_64-unknown-linux-gnu` cross-check of `sp1-gpu-server` stops in `ring`'s C build (`failed to find tool "x86_64-linux-gnu-gcc"`, `logs/g-linux.log`). This predates IT1 (E-W3-7). Every new path is `#[cfg(target_os = "macos")]`; the sys functions are `cfg(all(target_os = "macos", metal_backend))` with `None` twins. `cargo +1.97.1 clippy --release --no-deps -p sp1-gpu-server -p sp1-gpu-prover -p sp1-gpu-sys -p sp1-gpu-shard-prover --tests -- -D warnings`: clean (`g-r1b-clippy.log`, `g-r1c-clippy.log`). The only warnings are in `sp1-gpu-plonk`, from rustc and already there before IT1. No allow attribute was added. `cargo +1.97.1 fmt --check` is clean on the four touched crates, and `rustfmt --check` on the two test files. |

## 3. Idle memory (G-MEM; `SP1_V8_IDLE_SECS=8`, 5 Hz sampler, same client; old: `logs/run-idle{28,16}-old.log`, new: `logs/run-idle{28,16}-r1.log` and `run-idle16-r1c.log`)

| | 2^28 old | 2^28 new | 16 GiB arena off, old | 16 GiB arena off, new |
|---|---|---|---|---|
| at the last proof's end: GPU-resident / `phys_footprint` | 13.58 / 15.80 | 13.56 / 15.76 | 12.73 / 14.37 | 12.73-12.74 / 14.35-14.36 |
| right after `Destroy` (first sample) | 9.58 / 14.66 | 9.56 / 10.63 | 12.73 / 13.80 | 12.73-12.74 / 13.79-13.80 |
| **settled idle** | **9.58 / 10.37** | **5.82 / 6.60** | **12.73 / 13.52** | **4.34 / 5.11** |
| trim log | — | released 3.74 GiB (trace buffers 1.64) in 7.6 ms | — | released 8.39-8.40 GiB (trace buffers 1.14) in 5.1 ms |

The trims with a key still held, in the fix-round-1 T runs of §4, give the same "after" figures:
- 2^28: GPU-resident 9.43-9.58 → 5.82 GiB, `phys_footprint` 10.23-10.37 → 6.61 GiB, in 21-48 ms.
- 16 GiB: GPU-resident 12.60-12.76 → 4.34 GiB, `phys_footprint` 13.38-13.55 → 5.12 GiB at 3 s (sampler), in 79-141 ms.

The released memory leaves `phys_footprint` in steps, finishing within 1.3 s (§1, Log).

**What still sits there after the trim.** At 2^28 that is 4,659 MiB of live device blocks: 5 × 544, 9 × 136 and 9 × 68 MiB, plus about 1,580 small blocks. These are the recursion programs' keys and the device caches of the prover, which the owner decision keeps. There are also about 1.2 GiB of free ranges in arena chunks those blocks pin, and about 0.8 GiB that is not allocator memory (heap, executor). At 16 GiB it is 4,441 MiB live and nothing cached.

## 4. First proof after a trim, and its peak (fix round 1: with the refill)

Setup: server `bin/server-r1` (`bdd790345`) with `SP1_METAL_IDLE_TRIM_SECS=5` ("T") or `=0` ("C", the control: it idles as long but does not trim). Client `SP1_V8_TRIM_ROUNDS=3 SP1_V8_TRIM_WAIT_SECS=10`: each round is 10 s idle with the key held, then a proof, then a warm proof at once. Every run was under exclusive `gpu-run --huge`. The order was 16 GiB T1 T2 T3 C1 C2 interleaved with other agents' lock holds, then 2^28 T1 C1 C2 T2 C3 T3 C4. The table gives the 1-minute load when the lock was taken and at the end (`locked/end`). A run is kept when both are at most 5 and no proof is plainly disturbed. Discarded runs are listed under the tables.

| 2^28 (arena on) | run (load) | after 10 s idle | warm |
|---|---|---|---|
| T | T1 (2.6/2.0) | 11.982 11.989 12.009 | 11.937 11.932 11.920 |
| C | C3 (2.9/2.1) | 11.942 11.954 11.976 | 11.958 11.918 11.937 |
| T | T3 (2.6/2.4) | 12.011 12.003 12.008 | 11.917 11.910 11.944 |
| C | C4 (3.5/3.1) | 11.961 11.969 11.938 | 11.902 11.937 11.925 |
| **median** | trim | **12.006 s** | 11.926 s (**+0.080 s, +0.67 %**) |
| | control | 11.958 s | 11.931 s (+0.027 s) |

| 16 GiB, arena off | run (load) | after 10 s idle | warm |
|---|---|---|---|
| T | T2 rounds 0-1 (1.9/7.0) | 19.726 19.755 | 19.588 19.608 |
| T | T3 (1.5/3.5) | 19.702 19.747 19.764 | 19.580 19.672 19.589 |
| C | C1 (2.1/3.6) | 19.609 19.660 19.685 | 19.533 19.551 19.546 |
| C | C2 (3.8/4.0) | 19.591 19.657 19.581 | 19.533 19.544 19.559 |
| **median** | trim | **19.747 s** | 19.589 s (**+0.158 s, +0.81 %**) |
| | control | 19.633 s | 19.545 s (+0.088 s) |

- **The trim's own share** is the trim's first-proof cost minus the control's: about **0.053 s at 2^28** and **0.070 s at 16 GiB**. The perf reviewer measured +0.055 s at 2^28 on the round-0 build. Round 0 gave +0.103 s total at 16 GiB, with a +0.013 s control. This session's control is higher (+0.088 s), and the totals of the two rounds overlap within their spread. So the refill neither adds nor removes measurable cost. **At 16 GiB the total, +0.16 s, is over E-W6b-16's "under 0.1 s on the next proof". The trim's share above the control, 0.07 s, is under it. This goes to the owner (§9).**
- **Where the cost goes.** The refill creates the buffers in 0.5-1.5 ms. The first proof then commits them to the residency set. Cumulative `metal-pool` counters: 5 extra commits (0.02 s) at 16 GiB, where a warm proof makes 0; 8 commits (0.08 s) at 2^28, where a warm proof makes 2 (0.07 s). The proof also first-touches 7.3 GiB (16 GiB) or 2.1 GiB (2^28) of new pages. At R1 §1's measured 19 ms/GiB that is about 0.14 s and 0.04 s, but this is an estimate and partly overlaps GPU work. No refill can avoid it: it is the price of giving the pages back.
- **Discarded:**
  - `r1-16-T1`: built from a pre-commit state of the fix (binary `910ee730`, not the committed one). For reference: after-trim 19.701 / 19.712 / 19.747 s, warm 19.576 / 19.556 / 19.561 s.
  - `r1-16-T2` round 2: 20.896 / 21.216 s, with end load 7.0.
  - `r1-28-C1`: rounds 0-1 took 12.82 / 12.91 s after idle, with end load 5.1.
  - `r1-28-C2`: end load 7.6, and 15.54 s in round 1.
  - `r1-28-T2`: end load 9.5, and 12.13 / 12.18 s in round 1.
  - `r1c-16-T4` and `r1c-28-T4`: the log-line build, run at load 10-23. Used only for peaks and the log line.

**Peaks of the proofs after a trim (P4).** Lifetime figures from each server's `metal-mem` lines. They cover the after-trim and warm proofs of all three rounds:

| | GPU-resident peak | `phys_footprint` lifetime max | fresh allocations in the server's life |
|---|---|---|---|
| 16 GiB T, fix round 1 (`r1-16-T1`, `T2`, `T3`, `r1c-16-T4`) | 12.73-12.76 GiB (12.76 in `T2` was reached in its scored proofs, before any trim) | 14.97-15.09 GiB | 33.37 GiB = 11.6 + 3 × 7.26 refilled; the proofs themselves allocated nothing fresh; 0 over-cap releases |
| 16 GiB C (`r1-16-C1`, `C2`) | 12.73-12.74 GiB | 14.94-15.12 GiB | 11.60 GiB |
| 16 GiB T, round 0, no refill (`run-it16-T2-t1`, `T3`) | 13.26-13.27 GiB | 15.22-15.41 GiB (reviewer: up to 15.61) | 35.08 GiB; 2 over-cap releases |
| 2^28 T, fix round 1 (`r1-28-T1`-`T3`, `r1c-28-T4`) | 13.56-13.58 GiB | 16.05-16.08 GiB | |
| 2^28 C (`r1-28-C1`-`C4`) | 13.56-13.59 GiB | 16.05-16.11 GiB | |
| 2^28 T, round 0 (`run-it28-T2-t1`) | 13.56-13.58 GiB | 16.10 GiB | |
| BASELINES tier | 16 GiB: 12.71-12.74; 2^28: 13.56-13.58 | 16 GiB: 14.59-15.11; 2^28: 16.01-16.07 | |

**Cause of the round-0 overshoot.** After a trim the cache is empty. The next proof allocated its blocks fresh, in the order it requests them. The cache's best-fit reuse then kept a different set of size classes than a warm proof's settled pool, and about 0.5 GiB more of them. The cache cap later released some of that ('over-cap releases 2'), but the level stayed at 12.98-13.23 GiB. The refill re-creates the exact released shape before the proof, so the proof finds the same blocks a warm proof finds. With it, the proofs after a trim allocate nothing fresh, and their peaks are the controls' peaks.

The 2^28 `phys_footprint` maxima of 16.08-16.11 GiB are 0.01-0.04 above the BASELINES range. The trim arm, the control and the old binary in §5 all show them (16.05-16.09), so this is session variance of the unchanged path.

## 5. No regression (P3): interleaved A/B, old `96d2f582a` (the `zkminer/metal` tip) against new `bdd790345` (fix round 1; shipped default: trim on, 30 s)

Each process runs V8's `metal_worker_zkop_mix_benchmark`: a warm-up proof, discarded, then 3 scored zkop-mix(3202) compressed proofs. Both arms use the same client binary. Old was built from `96d2f582a` in a detached worktree (`scratch/sp1/W7/IT1/base-src`, binary `bin/server-base2`). New is `bin/server-r1`. The final head differs from it in two ways: the unit tests, and when the trim's log line reads the footprint. The trim never runs in these runs, so neither difference reaches them. Order: 2^28 A B B A A B; 16 GiB A B B A A B, then one more B.

| setting | old per-run medians (load) | new per-run medians (load) | pooled median | Δ |
|---|---|---|---|---|
| 2^28, `--no-budget`, arena on | 11.950 (4.9/3.4), 12.114 (2.8/3.8), 11.937 (2.2/1.9) | 11.953 (3.1/2.3), 11.945 (4.3/3.2), 11.921 (3.1/5.3) | 12.026 → **11.945 s** (n = 9 / 9) | **-0.67 %** |
| 16 GiB, `--budget 16G`, `SP1_METAL_POOL_ARENA=0` | 19.565 (2.4/6.1), 19.551 (3.1/3.1), 19.537 (3.1/4.1) | 19.697 (2.7/4.5), 19.543 (3.8/3.0), 19.609 (3.5/3.4), 19.546 (3.3/4.6) | 19.551 → **19.598 s** (n = 9 / 12) | **+0.24 %** |

Notes on this A/B:
- **Load.** Other W7 agents (WH1, ZS13b) ran GPU jobs and builds throughout. Exclusive `gpu-run` kept every run alone on the GPU, and `quiet.sh` waited for no `rustc` and a 1-minute load under 4-5 before each run. Kept runs: load at lock 2.2-4.9, at end 1.9-6.1.
  - Two kept runs ended over 5: `ab16-r1-A1` at 6.1, with proofs 19.540-19.570; `ab28-r1-B3c` at 5.3, with proofs 11.903-12.028. Their proofs show no disturbance. Without A1, the 16 GiB old median is 19.544 s and the Δ is +0.28 %.
  - Discarded: `ab28-r1-B3-t1`/`B3b-t1` (lock not acquired); `ab16-r1-B1`/`B1b` (lock not acquired); `ab16-r1-B1c` (end load 8.7, a 24.68 s proof); `ab16-r1-B2` (6.6/8.1); `ab16-r1-B2b` (end load 8.8, 21.88 s); `ab16-r1-A4` (end load 7.7, a 20.87 s proof).
- **The 16 GiB +0.24 %** comes from two B runs whose first scored proof took 19.905 / 19.913 s; their other proofs took 19.526-19.609 s. The A arm's first scored proofs took 19.570-19.610 s. On these proofs the new code differs from the old in three places. Each request takes one uncontended mutex. `begin(true)` checks one flag, which stays false, since no trim fires. And the in-flight guard is dropped inside the host-release task instead of before it. None of these touches the GPU path. The +0.24 % is within P3's 1 %.
- **Per stage.** Per-stage timings were not recorded separately. No stage can move by 3 %, because the proving path gained nothing but the work above.
- **Peaks (P4), scored proofs.** The arms are equal:
  - 2^28: old 13.56 / 16.05-16.09, new 13.56-13.59 / 16.07-16.08.
  - 16 GiB: old 12.72-12.73 / 14.84-15.10, new 12.73-12.74 / 14.70-14.87.
  - No tier, shard size, pool cap, budget or 2^27/2^28 selection changed.
- **Round 0**, for reference: against `acde45312`, -0.13 % at 2^28 and +0.04 % at 16 GiB.

## 6. zk-miner: how it switches backends (read-only, `zk-miner-wt-sp1` at `f5258d1b`)

Round 0 read `ecf86537` (and its header cited it). The reviewer saw `5f5c19d0`. The worktree has since merged ZS13b (`f5258d1b`). I re-checked every identifier below at `f5258d1b` with `git grep`. ZS13b changes what an SP1 proof is charged (it adds the guest's measured memory) and ends a warm 2^28 server for a proof admitted at 2^27. It does not change the points below. SP1 on Metal is still off by default in zk-miner (`SP1_METAL_DEFAULT_ENABLED = false`, KS1).

- **One proof at a time on the GPU.** The dispatcher shares the per-GPU lock `metal:0` between `risc0:metal:0` and `sp1:metal:0`, so RISC Zero and SP1 never prove at once (`zkminer-prover/src/sp1_metal_coexist.rs`, module docs).
- **The SP1 worker, and through it `sp1-gpu-server`, stays alive while RISC Zero mines.**
  - The SDK makes one connection and starts the server `kill_on_drop`.
  - The worker keeps an LRU `PkCache` of up to 4 proving keys (`ZKMINER_SP1_PK_CACHE_MAX`; `zkminer-prove-sp1/src/main.rs` `pk_cache_capacity`, `ServerHolders`). It destroys a key only on LRU eviction (`evict_key`) or in its probe (`probe_server`: setup and destroy of the Fibonacci key).
  - So in normal mining the server holds 1-4 keys and **never reaches "last key destroyed"**. For zk-miner, the 30 s idle rule is what does the work.
- **Recycling.** The dispatcher recycles (kills) the idle SP1 worker only when a RISC Zero proof cannot otherwise get the host memory it needs. `make_host_room` plans with `idle_host_holdings_except`, which uses the worker's measured memory (`current_host_bytes_for_slot` → `anon_memory_of_pid`), then calls `evict_idle_siblings`, which shuts the worker down and waits up to `HOST_ROOM_RECLAIM_WAIT` (10 s). The SP1 worker respawns on its next job.
  - A restart costs a server start of 0.6-0.8 s plus the first setup, which builds the prover: 3.97 s in V8 here. ZS9/ZS11 give 4-5 s warm and 20-31.5 s with a cold shader cache.
  - The worker also defers background server starts while RISC Zero holds the GPU (ZS11 busy marker).
- **What the trim changes for zk-miner** (no zk-miner change made):
  - 30 s after its last job, an idle SP1 server holds 6.6 GiB instead of 10.4 GiB at 2^28, and 5.1 GiB instead of 13.5 GiB on a 24 GB Mac.
  - Because the dispatcher reads the live footprint, a RISC Zero proof that would have recycled the SP1 worker for 3.8-8.4 GiB now often fits beside it. That saves a 4.6-5 s (warm) to 20-31 s (cold) restart on the next SP1 job.
  - The refill happens at the next SP1 proof. That proof would have allocated the same memory itself, and the dispatcher already charges the proof's full peak. So the refill needs no zk-miner change.
  - The ZS9/ZS11 constants `PREWARM_IDLE_BYTES` (8.5 GiB, 24 GB tier) and `PREWARM_IDLE_BYTES_2P28` (9.5 GiB) are the footprint a *starting* server grows to. A prewarm ends with the probe's Fibonacci key destroyed, so the keyless trim now follows about 1 s after a prewarm and the steady idle figure is lower. These constants bound a start that is still under way, so they stay correct. Re-measuring them is a zk-miner hand-off (§9).

## 7. Full release (dropping the prover) as an opt-in: costed recommendation (not built)

**What it would free beyond this trim.**
- At 2^28: GPU-resident 5.82 GiB, the 4.66 GiB of live keys and device caches plus about 1.2 GiB of arena chunks they pin. Measured: what the trim leaves.
- At 16 GiB: 4.34 GiB. The remaining `phys_footprint` would be about 0.8 GiB, estimated as footprint minus GPU-resident after the trim.
- In total, about 5-6 GiB.

**What it would cost the next job.**
- A prover rebuild and key setup. The first setup in a fresh server took 3.97 s in every V8 run here: the prover build plus setup.
- First-touch allocations, as in a fresh process's first proof.
- Every key the client holds would have to be set up again. Today the server's `pk_cache` keeps only the ELF and vk, and the node owns the proving keys. The server would need a new "released" state that rebuilds the node and re-runs `setup` for each cached ELF before the next `ProveWithMode`.
- Estimate: about 4-5 s per job after a release, plus new server state and tests.

**Against zk-miner's existing recycle.** Recycling the worker already is a full release: it frees everything, including the about 0.8 GiB host part. Its cost is the same 4-5 s plus a 0.6-0.8 s server start, and the dispatcher pays it only when RISC Zero actually needs the memory.

**Recommendation: do not add a full-release opt-in.** It would save at most the 0.6-0.8 s process start over the recycle zk-miner already does on demand, and it would add a rebuild path with key re-setup to the server. If more idle memory is wanted, a cheaper lever is to also release the prover's device caches in the trim (`release_device_caches(true)`, the release before gnark): they are rebuilt on the next proof without rebuilding the prover. That is not measured here and would be an owner decision (§9).

## 8. PARITY and BASELINES rows (for the gate to merge)

PARITY (Metal-only behaviour):

| Area | CUDA | Metal | Parity item / note |
|---|---|---|---|
| Idle trim of the server (`SP1_METAL_IDLE_TRIM_SECS`, IT1) | The server keeps its memory pool until exit (`cuda_free_live_blocks` only for a wrap helper) | After 30 s (default) with no request in flight, or 1 s after the last proving key is gone, the server releases the idle pinned trace buffers and the allocator's cached blocks and empty arena chunks; prover, keys and device caches stay; requests wait for a trim under way; the next proof first re-creates the released blocks and chunks (same sizes, within cap and budget) so its peak equals a warm proof's; at least 5 s; `0`/`off` disables | none (Metal-only; unified memory shared with the rest of the Mac). Close if CUDA ever wants the same for shared hosts |
| `T2P_TRIM_BETWEEN` (T2′ harness) | n/a | test knob: `1` the idle trim and its refill between compressed repeats, `2` the trim alone | none (test-only) |
| V8 `SP1_V8_TRIM_ROUNDS` / `SP1_V8_TRIM_WAIT_SECS` | n/a | test knobs: first proof after an idle period against a warm one | none (test-only) |

BASELINES (proposed rows for the next wave section):
- Idle after `Destroy`, settled:
  - 2^28 (arena on): `phys_footprint` 10.37 → **6.60 GiB**; GPU-resident 9.58 → **5.82 GiB**.
  - 16 GiB arena off: 13.52 → **5.11 GiB**; 12.73 → **4.34 GiB**.
- Idle with a key held, 30 s after the last proof: the same after-trim figures (6.61 / 5.82 and 5.12 / 4.34).
- First proof after a trim, with the refill: 2^28 **+0.080 s** (control idle +0.027 s); 16 GiB **+0.158 s** (control +0.088 s).
- Peaks of proofs after a trim, with the refill: 16 GiB arena off **12.73-12.76 / 14.97-15.09 GiB**; 2^28 **13.56-13.58 / 16.05-16.08 GiB**. These are the tier figures. Round 0, without the refill, reached 13.27 / 15.61 at 16 GiB.
- The trim itself takes 21-141 ms with a key held, and 5-13 ms after the last `Destroy`. The refill takes 0.5-1.5 ms.

## 9. Owner decisions and hand-offs

**Owner decisions:**
1. **Default idle time `SP1_METAL_IDLE_TRIM_SECS=30`** (floor 5 s) and the fixed 1 s keyless grace, or another value. The trim is on on every tier. The memory freed is 3.75 GiB at 2^28 and 8.4 GiB on a 24 GB Mac.
   - Peaks: since fix round 1, a proof after a trim reaches the tier's peaks (§4), so P4 holds on the trim path too. Round 0 broke P4 at 16 GiB with the arena off. The refill fixed it, so the trim did not need to move behind a default-off knob at 16 GiB.
   - **First-proof cost, flagged.** The next proof pays once: +0.080 s at 2^28 (+0.67 %), which meets E-W6b-16's "under 0.1 s on the next proof". At the 24 GB tier (16 GiB, arena off) it pays **+0.158 s (+0.81 %), which does not meet it.** Of that, about 0.09 s is what the same idle costs without a trim (the control), and about 0.07 s is the trim's own share. The cost is the first touch of the 7.3 GiB the trim gave back, so no refill can remove it.
   - Options: (a) accept 0.16 s once per idle period of 30 s or more on 24 GB Macs, for 8.4 GiB returned to the Mac; (b) a longer default at the 16 GiB tier (for example 120 s), which pays the same cost less often; (c) the trim off by default on that tier (`SP1_METAL_IDLE_TRIM_SECS=0`), which keeps 13.5 GiB idle. My recommendation is (a). A mining worker with gaps of 30 s or more between jobs is not throughput-bound, and the 8.4 GiB is the main reason for the item.
2. **Full-release opt-in: recommended against** (§7).
3. **Optional:** also release the device caches on the idle trim, for up to a few more GiB, at a rebuild cost on the next proof. Not measured.

**Hand-offs:**
- zk-miner (ZS line):
  - Re-measure the prewarmed server's settled idle footprint with this server. The keyless trim follows a prewarm about 1 s later, and `PREWARM_IDLE_BYTES` / `PREWARM_IDLE_BYTES_2P28` were measured before it.
  - Check whether the dispatcher's host-room plan now avoids SP1 recycles in a RISC Zero-then-SP1 sequence.
  - The kit could document `SP1_METAL_IDLE_TRIM_SECS`.
- **Owner hardware:** the 16 GiB figures are this Mac at `--budget 16G` with `SP1_METAL_POOL_ARENA=0`. A real 24 GB Mac should repeat `SP1_V8_IDLE_SECS=8` and `SP1_V8_TRIM_ROUNDS=3 SP1_V8_TRIM_WAIT_SECS=10` with `SP1_METAL_IDLE_TRIM_SECS=5`, and with `=0` as the control. Use `run.sh` in `scratch/sp1/W7/IT1` with `bin/server-r1c` (the final head's server) and `bin/bench`, and drop `--budget` there. Check the post-trim `metal-mem` peaks against the tier, as §4 does.
- PLAN § 3.7 should list `SP1_METAL_IDLE_TRIM_SECS`. That is a plan-body edit, so it is left for the owner or the gate.
- Cleanup at merge: delete `deps/sp1-wt-IT1/target` (including `target/base` and `target/none`), the detached worktree `scratch/sp1/W7/IT1/base-src` (`git worktree remove`), and `scratch/sp1/W7/IT1/{bin,fixtures,home-wb}`.

## 10. Fix round 1: review findings and what was done

`zkminer/metal` did not move after the first merge (`96d2f582a`), so the branch is up to date with it. Logs: `scratch/sp1/W7/IT1/logs/run-r1-*`, `run-ab{28,16}-r1-*`, `run-idle{28,16}-r1*`, `run-r1c-*`, `t2p/*20261130T18*`. The reviewers' logs are in `review-perf-r1/` and `review-tests-r1/`.

| Finding | Severity | Done |
|---|---|---|
| P4 broken on the trim path at 16 GiB, arena off: GPU-resident 13.23-13.27 GiB and `phys_footprint` up to 15.41-15.61 GiB after a trim; the note claimed unchanged peaks from runs with no trim (two reviewers) | major | Cause found: an empty cache refilled by the proof keeps another set of size classes (§4). Fixed with the refill before the next proof. Post-trim peaks are now measured and reported at both settings (§4): 12.73-12.76 / 14.97-15.09 GiB at 16 GiB, 13.56-13.58 / 16.05-16.08 GiB at 2^28. The 2^28 round-0 maximum of 16.10 GiB (`run-it28-T2`) is stated. |
| First-proof cost at 16 GiB +0.103 s, over "under 0.1 s", called met | minor | Re-measured with the refill: +0.158 s total (control +0.088 s). Reported as not met and handed to the owner with options (§9.1). |
| 2^28 trim share larger than claimed (0.055 vs 0.03 s) | minor | Re-measured: share about 0.053 s, total +0.080 s (§4). |
| Trim log's "after" footprint stale (12.06 GiB) or including a new proof's memory (13.38 GiB) | minor ×2 | The footprint is read 3 s after the trim, and early with "a request arrived, not settled" if one does. It now matches the sampler in every run (§1, Log). |
| zk-miner commit cited wrong | minor | Re-checked at the current head `f5258d1b` (§6). |
| No lower limit on `SP1_METAL_IDLE_TRIM_SECS` | minor | Floor of 5 s (`MIN_IDLE_TRIM`), unit-tested and documented in the module and §1. |
| Host release after a proof runs outside the in-flight span, so a keyless trim could overlap it | minor | The in-flight guard now moves into the `spawn_blocking` and drops when the release ends. |
| Linux cross-check stops in `ring` | minor | Unchanged, as before IT1 (E-W3-7). `SP1_GPU_BACKEND=none` check passes (§2). |
