# IT1 (Wave 7): an idle server trims its memory

Branch `sp1metal/IT1` (worktree `deps/sp1-wt-IT1`), from `zkminer/metal` `acde45312`.
Owner decision: PLAN E-W6b-16 (lead E-W6b-5 #7, "idle footprint"; BASELINES "Wave 6b gate", W6b.4 idle-after-`Destroy` row).
Scratch: `~/zkminer/scratch/sp1/W7/IT1/` (`run.sh`, `try.sh`, `quiet.sh`, `idle.py`, `logs/`, `bin/`).

**Result.** When a Metal server has had no request in flight for `SP1_METAL_IDLE_TRIM_SECS` (default 30 s), or 1 s after its last proving key goes away, it releases two things: the provers' idle pinned trace buffers, and the allocator's cached blocks and empty arena chunks. The prover, its keys and its device caches stay.

| idle server (zkop-mix, after `Destroy`, settled) | before (`acde45312`) | after the trim | released |
|---|---|---|---|
| 2^28 (arena on, shipped default) `phys_footprint` | 10.37 GiB | **6.62 GiB** | -3.75 GiB |
| 2^28 GPU-resident | 9.58 GiB | **5.82 GiB** | |
| 16 GiB, arena off (a real 24 GB Mac) `phys_footprint` | 13.52 GiB | **5.12 GiB** | -8.40 GiB |
| 16 GiB GPU-resident | 12.73 GiB | **4.34 GiB** | |

The first proof after a trim costs **+0.07 s at 2^28 (+0.6 %)** and **+0.10 s at 16 GiB (+0.5 %)**, both against a warm proof. Most of that is the GPU idling, not the trim: a control that idles just as long without trimming costs +0.04 s and +0.01 s. So the trim's own share is about 0.03 s and 0.09 s, which is under the owner's 0.1 s. The trim never fires in V8's back-to-back scoring loop. The interleaved A/B shows no regression: 2^28 is -0.13 % and 16 GiB is +0.04 %. Proofs made after a trim are byte-equal in det mode, with the arena on and with it off. No tier, shard size, pool cap or budget changed, and the peaks match BASELINES.

E-W6b-16 expected "about 11.3 → 7-8 GiB". The 11.3 GiB figure was measured at 2^28 with the arena **off**, the W6b-gate default. Since E-W6b-9 the arena is on by default at 2^28, and the idle figure there is 10.37 GiB, which drops to 6.62 GiB.

## 1. What changed

| File | Change |
|---|---|
| `crates/prover_components/src/metal_idle.rs` (new, macOS only) | `metal_idle::trim()`: frees the idle trace buffers (`idle_trace_buffers::release`, as the release before shrink-wrap does), then calls `cuda_release_cached_memory` (`alloc::release_cached`). That call waits for every stream, drains the cache and every empty arena chunk, and the residency observer commits the set's removals before the buffers drop (`residency.rs` `release_done`). It returns GPU-resident bytes before and after, the trace-buffer bytes and the time taken, and does nothing when `BACKEND != "metal"`. |
| `crates/prover_components/src/lib.rs` | +3 lines: `#[cfg(target_os = "macos")] pub mod metal_idle;` (additive). |
| `crates/server/src/idle_trim.rs` (new, macOS only) | `IdleTrim`: counts in-flight requests and keys held across every connection, and runs a trimmer task that polls every 250 ms. Knob parser and unit tests. |
| `crates/server/src/server.rs` | The trimmer is started only on macOS with `BACKEND == "metal"` and the knob not off. Each request is counted in flight (`IdleTrim::begin`) until its response is sent. Setup and Destroy update the key count, and so does a connection's `Drop` (its keys go with it). `phys_footprint` is now `pub(crate)`. Every addition is `#[cfg(target_os = "macos")]`. The only lines shared with CUDA bind `insert`/`remove`'s return value to `_replaced`/`_removed`, which changes nothing. |
| `crates/server/src/main.rs` | `#[cfg(target_os = "macos")] mod idle_trim;` |
| `crates/sdk/tests/metal_worker_bench.rs` | V8 bench: `SP1_V8_TRIM_ROUNDS=<n>` with `SP1_V8_TRIM_WAIT_SECS=<s>` runs n rounds of [idle s, then zkop-mix(3202) proved with the held key, then a warm proof at once], and prints the medians. `SP1_V8_IDLE_SECS` (W6b) still measures idle after `Destroy`. |
| `crates/shard_prover/tests/metal_transcript.rs` | T2′ harness: `T2P_TRIM_BETWEEN=1` runs `metal_idle::trim()` before every compressed repeat after the first, so the det check covers proofs made after a trim. |

None of the listed shared files was touched: `sys/build.rs`, `sys/src/metal/mod.rs`, the kernel table, any `Cargo.toml`, `PARITY.md` and `BASELINES-SP1.md`. No sys or kernel change, and no new crate. The PARITY and BASELINES rows are in §8, for the gate to merge.

### Behaviour (the rules)

- **When it trims.** No request has been in flight for `SP1_METAL_IDLE_TRIM_SECS` seconds (unset or empty: 30 s; `0`, `off`, a negative or non-numeric value: never). With no proving key held on any connection, the wait is `min(1 s, that)`: when the last key is destroyed, or its connection closes, the trim follows about 1 s later. It trims once per idle period; the next request re-arms it. A fresh server never trims before its first request.
- **Never during a proof.** A request is counted in flight before it takes the trimmer's lock, and the trimmer checks the count while it holds that lock. So either the trimmer sees the request and skips, or the request waits for the trim, which took 0.4-123 ms in every measured trim. Unit test `a_request_waits_for_a_trim_under_way`.
- **Not between back-to-back proofs.** Each request restarts the clock. In V8's loop the gap between proofs is 0.60-0.62 s, and the `execute` call is client-side. In zk-miner, a scoring run's gaps are the same. No trim happened in any A/B "new" run: 0 `metal-idle-trim: after` lines in 9 logs.
- **Even if a proof did overlap a trim, it would stay correct.** A buffer a shard holds is never idle, and a block a proof holds is never cached. `release_buffers` waits for every stream, and the sticky-failure quarantine (SEC1) still applies.
- **Log.** At start: `metal-idle-trim: on, after 30.0 s idle (1.0 s with no proving key; SP1_METAL_IDLE_TRIM_SECS)`. After each trim: `metal-idle-trim: after X s idle, N key(s) held; released … GiB (idle trace buffers … GiB) in … ms; GPU-resident a -> b GiB; phys_footprint c -> d GiB; <alloc breakdown>`. The footprint is re-read 1 s later, because released pages leave `phys_footprint` within about 0.5 s; the 10 Hz sampler shows that.

### Verified vs assumed

- **Verified (measured):** every number in this note. The memory really returns: the residency removals are committed by `release_done` before the drop, and `phys_footprint` falls within 0.5 s (sampler, §3). After the trim nothing is cached (`cached 0 MiB`, `pinned host 0 MiB`), and the residency commits of the next proof show the arena and cache being refilled (§4).
- **Assumed:**
  - That 30 s is a good default for zk-miner's job cadence. I did not measure gaps between real mining jobs (§6).
  - That 24 GB Macs behave like this Mac at `--budget 16G` with `SP1_METAL_POOL_ARENA=0`. This is the emulation the task asked for; no real 24 GB Mac was measured.

## 2. Gates

| Gate | Result |
|---|---|
| Unit tests | `sp1-gpu-server` bin tests: 9/9 pass, 4 of them new (`idle_trim`: knob parsing, due rule, requests/keys/connection accounting, a request waits for a trim under way), under `gpu-run --light`. `sp1-gpu-prover` lib: 19/19 pass, including the new `metal_idle` test. |
| G-BX / G-DET (P1) | **Det byte-equality after a trim.** Setup: `T2P_DET=1 T2P_REPEAT=2 T2P_TRIM_BETWEEN=1 t2p.sh compress-metal zkop` on a cloned fixture root (`scratch/sp1/W7/IT1/fixtures`). Run 1 follows a trim that released 5.4 GiB (arena on) or 8.9 GiB (`SP1_METAL_POOL_ARENA=0`). Both runs are **accepted, with bytes equal to `compress-cpu-det/proof.bin`**, and "repeat 1 vs 0: transcripts equal; proof bytes equal", in both arena settings. The same holds for `fib` under G-VAL. Logs: `logs/t2p/compress-metal-zkop-det-20261130T062720.log` and `…T062821.log`. Every V8 proof after a trim (12 at the two settings, plus the functional runs) verified. There is no Groth16 change, so the fixed-randomness bytes are not touched. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`, `t2p.sh compress-metal fib` (det, 2 runs, trim between, 4.75 GiB released): API and GPU validation on, no validation error, no fault, no residency report, both runs byte-equal to the golden (`logs/t2p/compress-metal-fib-det-20261130T101629.log`). |
| G-IR | Not applicable: no kernel, metallib or kernel-table change. |
| G-MEM | §3 and §5. |
| G-BUD | Not re-run: the budget and refuse paths are unchanged, and the trim only runs after a served request. Under `--budget 16G` every run passed. |
| G-PERF / P2 / P3 | §4 and §5. |
| G-REG | `SP1_GPU_BACKEND=none cargo +1.97.1 check --release -p sp1-gpu-server -p sp1-gpu-prover --tests`: pass. `--target x86_64-unknown-linux-gnu -p sp1-gpu-server`: stops in `ring`'s C build (no cross compiler; E-W3-7, as in every item). Every new path is `#[cfg(target_os = "macos")]` and gated at runtime on `BACKEND == "metal"`. `cargo +1.97.1 clippy --release --no-deps -p sp1-gpu-server -p sp1-gpu-prover --tests -D warnings`: clean. The same for `-p sp1-sdk --features blocking,cuda --test metal_worker_bench`: clean. No allow attribute was added. `cargo +1.97.1 fmt --check` is clean on the touched crates, and `rustfmt --check` on the two test files. The `sp1-gpu-sys` suite was not re-run (no sys change). |

## 3. Idle memory (G-MEM; `SP1_V8_IDLE_SECS=8`, 10 Hz sampler, same client, `logs/run-idle{28,16}-{old,new}.log`)

| | 2^28 old | 2^28 new | 16 GiB arena off, old | 16 GiB arena off, new |
|---|---|---|---|---|
| at the last proof's end: GPU-resident / `phys_footprint` | 13.58 / 15.80 | 13.56 / 15.78 | 12.73 / 14.37 | 12.74 / 14.37 |
| right after `Destroy` (first sample) | 9.58 / 14.66 | 9.56 / 14.64 | 12.73 / 13.80 | 12.74 / 13.81 |
| **settled idle** | **9.58 / 10.37** | **5.82 / 6.62** | **12.73 / 13.52** | **4.34 / 5.12** |
| trim log | — | released 3.74 GiB (trace buffers 1.64) | — | released 8.40 GiB (trace buffers 1.14) |

The trims with a key still held, from the T runs of §4, give the same "after" figures:
- 2^28: GPU-resident 9.29-9.58 → 5.82 GiB, `phys_footprint` 10.08-10.37 → 6.61-6.62 GiB, in 43-47 ms.
- 16 GiB: GPU-resident 12.75-13.23 → 4.22-4.34 GiB, `phys_footprint` → 5.00-5.23 GiB (sampler), in 45-123 ms.

The sampler shows the footprint at its final value within 0.4-0.5 s.

**What still sits there after the trim.** At 2^28 that is 4,659 MiB of live device blocks: 5 × 544, 9 × 136 and 9 × 68 MiB, plus about 1,580 small blocks. These are the recursion programs' keys and the device caches of the prover, which the owner decision keeps. There are also about 1.2 GiB of free ranges in arena chunks those blocks pin, and about 0.8 GiB that is not allocator memory (heap, executor). At 16 GiB it is 4,441 MiB live and nothing cached.

## 4. First proof after a trim (interleaved: trim, control, control, trim per setting; one server per run)

Setup: server with `SP1_METAL_IDLE_TRIM_SECS=5` ("T") or `=0` ("C", control: idles, no trim). Client `SP1_V8_TRIM_ROUNDS=3 SP1_V8_TRIM_WAIT_SECS=10`: each round is 10 s idle with the key held, then a proof, then a warm proof. Every run was under exclusive `gpu-run --huge`. The 1-minute load when the lock was taken and at the end (`locked/end`) is in the table. Runs where load rose above 6, or a proof was clearly disturbed, were discarded and repeated (listed under the table).

| 2^28 (arena on) | run (load) | after 10 s idle | warm |
|---|---|---|---|
| T | T1d (4.5/2.6) | 12.073 12.070 12.088 | 12.012 12.009 11.978 |
| C | C1 (1.6/1.4) | 12.042 12.035 12.026 | 11.988 12.009 12.020 |
| C | C2b (3.4/2.9) | 12.013 12.017 12.034 | 11.984 11.996 11.967 |
| T | T2 (3.1/2.4) | 12.072 12.081 12.059 | 11.999 11.996 12.011 |
| **median** | trim | **12.073 s** | 12.004 s (**+0.069 s, +0.57 %**) |
| | control | 12.030 s | 11.992 s (+0.038 s) |

| 16 GiB, arena off | run (load) | after 10 s idle | warm |
|---|---|---|---|
| T | T2 (3.0/4.1) | 19.885 19.884 19.853 | 19.749 20.077 19.790 |
| C | C1 (2.1/1.6) | 19.821 19.759 19.776 | 19.814 19.736 19.695 |
| C | C2b (4.8/4.1) | 19.740 19.858 19.754 | 19.774 19.676 19.795 |
| T | T3 (3.9/3.1) | 19.824 19.872 19.893 | 19.731 19.828 19.760 |
| **median** | trim | **19.878 s** | 19.775 s (**+0.103 s, +0.52 %**) |
| | control | 19.768 s | 19.755 s (+0.013 s) |

Discarded runs:
- `it28-T1` (load 38).
- `it16-T1`. Its load filter passed (end 5.2), but its warm proofs took 22.25 / 22.23 s, so it was disturbed. Its after-trim proofs were 20.35 / 21.59 / 19.92 s.
- `it16-C2` (end load 7.7).
- The functional runs `f1`, `f2` and `f3`, taken at load 13-29. `f2`'s +1.57 s and `f3`'s +5.4 s were contention, not the trim. Both look large; neither reproduced on a quiet machine.

**Where the cost goes** (server `metal-pool` counters, per proof):
- At 2^28, the first proof after a trim makes 23-24 residency commits, taking 0.18 s. A warm proof makes 2, taking 0.07 s. These are the arena chunks being created and first-touched again, about 19 ms/GiB (R1 §1).
- At 16 GiB, the first proof after a trim makes 39 commits, taking 0.18-0.20 s. A warm proof makes 0, because the 8 GiB cache keeps every block.
- Part of this overlaps GPU work, so the wall-clock cost is the 0.07 / 0.10 s above.
- The trim itself took 43-47 ms at 2^28 and 45-123 ms at 16 GiB, with no request waiting.

## 5. No regression (P3): interleaved A/B, old `acde45312` against new `f74d43eb0` (shipped default: trim on, 30 s)

Run in each process: V8 `metal_worker_zkop_mix_benchmark` (warm-up discarded, 3 scored zkop-mix(3202) compressed proofs). Order A B B A A B, the same client binary for both arms. Old was built from `acde45312` in a detached worktree (`scratch/sp1/W7/IT1/base-src`, target `target/base`). New differs from the final head `098e3ed54` only in when the trim's log line reads the footprint.

| setting | old per-run medians (load) | new per-run medians (load) | pooled median, n = 9 | Δ |
|---|---|---|---|---|
| 2^28, `--no-budget`, arena on | 11.993 (4.4/4.4), 12.011 (3.1/2.6), 12.017 (1.8/2.8) | 11.984 (2.5/2.2), 12.004 (2.8/3.4), 11.995 (4.8/3.2) | 12.011 → **11.995 s** | **-0.13 %** |
| 16 GiB, `--budget 16G`, `SP1_METAL_POOL_ARENA=0` | 19.686 (4.2/2.7), 19.740 (3.4/5.6), 19.757 (2.3/3.0) | 19.713 (1.9/2.6), 19.930 (2.7/4.7), 19.737 (2.2/3.0) | 19.729 → **19.737 s** | **+0.04 %** (means +0.21 %) |

Notes on this A/B:
- Discarded: `ab28-A2`, `ab28-A2b` and `ab28-A2c` (another agent's build ran during each: 13.3 / 16.9 / 14.9 s); `ab16-B2-t1` (lock load 9.4); `ab16-A2-t1` (load 5.6/6.9, 20.68 s); `ab16-B3-t1` (end load 12.9, a 29.5 s proof).
- Machine state: other W7 agents (WH1, ZS13) were running GPU A/B runs and builds between my runs. Exclusive `gpu-run` kept every run alone on the GPU, and `try.sh` waited for no `rustc` and a load under 5 before each run. The 1-minute load at lock and at end was 1.6-5.6 for every kept run. A-vs-A spread: 2^28 11.993-12.017 (0.2 %), 16 GiB 19.686-19.757 (0.4 %).
- Host waits per proof are unchanged: 3,435-3,437 at 2^28 and 6,759 at 16 GiB.
- Per-stage timings were not separately recorded. The only code on the proving path is one uncontended mutex and one tokio mutex per request, so no stage can move by 3 %.
- **Peaks (P4)**, scored proofs, both arms equal:
  - 2^28: GPU-resident 13.56-13.58 GiB, `phys_footprint` lifetime max 16.04-16.08 GiB. The old arm has the same 16.08 GiB in this session, 0.01 above the BASELINES range; this is session variance of the unchanged path, not this item.
  - 16 GiB: 12.65-12.74 / 14.39-15.12 GiB (BASELINES 12.71-12.74 / 14.59-15.11).
  - No tier, shard size, pool cap, budget or 2^27/2^28 selection changed.

## 6. zk-miner: how it switches backends (read-only, `zk-miner-wt-sp1` `ecf86537`)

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
| Idle trim of the server (`SP1_METAL_IDLE_TRIM_SECS`, IT1) | The server keeps its memory pool until exit (`cuda_free_live_blocks` only for a wrap helper) | After 30 s (default) with no request in flight, or 1 s after the last proving key is gone, the server releases the idle pinned trace buffers and the allocator's cached blocks and empty arena chunks; prover, keys and device caches stay; requests wait for a trim under way; `0`/`off` disables | none (Metal-only; unified memory shared with the rest of the Mac). Close if CUDA ever wants the same for shared hosts |
| `T2P_TRIM_BETWEEN` (T2′ harness) | n/a | test knob: the idle trim between compressed repeats | none (test-only) |
| V8 `SP1_V8_TRIM_ROUNDS` / `SP1_V8_TRIM_WAIT_SECS` | n/a | test knobs: first proof after an idle period against a warm one | none (test-only) |

BASELINES (proposed rows for the next wave section):
- Idle after `Destroy`, settled:
  - 2^28 (arena on): `phys_footprint` 10.37 → **6.62 GiB**; GPU-resident 9.58 → **5.82 GiB**.
  - 16 GiB arena off: 13.52 → **5.12 GiB**; 12.73 → **4.34 GiB**.
- Idle with a key held, 30 s after the last proof: the same after-trim figures.
- First proof after a trim: 2^28 **+0.069 s** (control idle +0.038 s); 16 GiB **+0.103 s** (control +0.013 s).
- The trim itself takes 43-123 ms with a key held, 0.4-13 ms after the last `Destroy`.

## 9. Owner decisions and hand-offs

**Owner decisions:**
1. **Default idle time `SP1_METAL_IDLE_TRIM_SECS=30`** and the fixed 1 s keyless grace, or another value. The cost per trim, paid once on the next proof, is about 0.07-0.10 s, of which 0.01-0.04 s is the GPU idle that happens anyway. The memory freed is 3.75 GiB at 2^28 and 8.4 GiB on a 24 GB Mac. The trim is on on every tier. It holds no memory beyond today's, so rule P4 is not touched.
2. **Full-release opt-in: recommended against** (§7).
3. **Optional:** also release the device caches on the idle trim, for up to a few more GiB, at a rebuild cost on the next proof. Not measured.

**Hand-offs:**
- zk-miner (ZS line):
  - Re-measure the prewarmed server's settled idle footprint with this server. The keyless trim follows a prewarm about 1 s later, and `PREWARM_IDLE_BYTES` / `PREWARM_IDLE_BYTES_2P28` were measured before it.
  - Check whether the dispatcher's host-room plan now avoids SP1 recycles in a RISC Zero-then-SP1 sequence.
  - The kit could document `SP1_METAL_IDLE_TRIM_SECS`.
- **Owner hardware:** the 16 GiB figures are this Mac at `--budget 16G` with `SP1_METAL_POOL_ARENA=0`. A real 24 GB Mac should repeat `SP1_V8_IDLE_SECS=8` and `SP1_V8_TRIM_ROUNDS=3 SP1_V8_TRIM_WAIT_SECS=10` with `SP1_METAL_IDLE_TRIM_SECS=5`, and with `=0` as the control. Use `run.sh` in `scratch/sp1/W7/IT1` with `bin/server-new2` and `bin/bench`, and drop `--budget` there.
- PLAN § 3.7 should list `SP1_METAL_IDLE_TRIM_SECS`. That is a plan-body edit, so it is left for the owner or the gate.
- Cleanup at merge: delete `deps/sp1-wt-IT1/target` (including `target/base` and `target/none`), the detached worktree `scratch/sp1/W7/IT1/base-src` (`git worktree remove`), and `scratch/sp1/W7/IT1/{bin,fixtures,home-wb}`.
