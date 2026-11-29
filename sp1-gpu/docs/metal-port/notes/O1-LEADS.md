# SP1 Metal: ranked optimisation leads (O1, Wave 6)

Written by O1 on 2026-11-28 from the branch `sp1metal/O1` (tooling on top of `zkminer/metal` `4e7fcea19`;
fix round 1 re-merged `zkminer/metal` `b4039facb` (G16) and added the per-shard stage of E-W2-4, whose
measured split of the two-shards-in-flight time is in §1 and lead #3).
Copy of record in the fork: `sp1-gpu/docs/metal-port/notes/O1-LEADS.md`. Later W6 items read this file.

Workload: zkop-mix(3202) compressed, 50,007,139 cycles, through `sp1-gpu-server-metal`, V8's worker
benchmark (`crates/sdk/tests/metal_worker_bench.rs`: warm-up zkop-mix(200), then up to 3 scored proofs
within 60 s). Two settings, each under exclusive `gpu-run --huge`:
- **2^28**: `GPU_RUN_SP1_CEILING=0 --no-budget` → "32-48 GB" tier, 28.08 GiB budget, threshold 2^28, pool
  cache cap 4 GiB (the W5 gate's setting).
- **16 GiB**: `--budget 16G` → "24 GB" tier, threshold 2^27, cache cap 8 GiB.

Raw data: `~/zkminer/scratch/sp1/W6/O1/runs/` (`tl-*` timeline runs, `kp-*` kernel-profile runs, `ab-*`
the tooling's A/B, `dr-*` the device-rounds A/B; `sum-*.txt` the roll-ups). Tools:
`sp1-gpu/tools/metal/o1/{timeline,summarize,kprofile}.py`.

**Measured** means read from a timeline or kernel profile of a real proof, or an interleaved A/B.
**Ceiling** means the GPU-idle (or kernel) time a lever could remove at most, measured, not a promised
gain. Every figure is per proof (one scored zkop-mix(3202) proof), median of proofs 2 and 3 of one
server process unless stated. Machine: M5 Max, 36 GB; other W6 agents were running, load average
2–30 (stated per run in the note; the A/B uses only low-load processes). The machine was never quiet:
figures that rest on n ≤ 9 at load 2.5–6 (device GKR rounds, lead #2) are provisional until a
quiet-machine re-check.

## 1. Where the time goes (measured)

| | 2^28 | 16 GiB |
|---|---|---|
| Proof wall (timeline, proofs 2–3) | 18.32 s | 23.62 s |
| GPU busy (union of command-buffer intervals) | 11.52 s | 16.85 s |
| **GPU idle** | **6.80 s (37.1 %)** | **6.78 s (28.7 %)** |
| Kernel GPU time (kernel profile run) | 11.37 s | 16.67 s |
| Command buffers / host waits / idle gaps | 14.2 k / 13.5 k / 13.8 k | 28.4 k / 26.5 k / 27.4 k |

Per shard kind (wall / GPU busy / GPU idle, s): core 11.70 / 7.50 / 4.20 (11 shards) at 2^28 and
11.04 / 8.77 / 2.27 (22) at 16 GiB; lift 3.65 / 2.66 / 0.99 (11) and 8.48 / 6.19 / 2.29 (22); compose
0.86 / 0.63 / 0.23 (4) and 1.14 / 0.82 / 0.32 (7); two shards in flight at once (a compose shard's
tracegen beside a core shard) 1.00 / 0.69 / 0.31 and 1.53 / 1.03 / 0.50; **between shards** (no shard
open: task hand-off) 1.11 / 0.04 / 1.08 and 1.44 / 0.04 / 1.40.

**Two shards in flight, split by shard task (fix round 1, E-W2-4; `tl-r1b-28`, `tl-r1b-16`, proofs 2
and 3, low load 2.3–4.5).** Every overlap window is a compose shard beside a core shard. At 2^28 it is
0.553–0.555 s per proof; in it the **compose shard owns all of the GPU work** (0.40 s busy, 938 host
waits, 0.44 s blocked, 0.15 s of GPU idle caused by its waits) and the core shard none: the core shard
is in host tracegen or waiting for its permit, so the overlap is the compose IOP hiding the next core
shard's host tracegen, not two IOPs sharing the GPU. At 16 GiB it is 1.67–1.75 s: compose 0.91–1.15 s
busy (1,878–2,348 waits, 0.96–1.26 s blocked, 0.30–0.39 s idle caused), core 0.12–0.23 s busy
(583–1,084 waits, 0.18–0.37 s blocked, 0.09–0.18 s idle caused). (In the per-kind table above this time
is the "overlap" row; the stage table still segments wall time by the latest stage change of any thread,
so in the overlap window read the task split, not the stage rows.)

Kernels are ≈ all of the GPU busy time (11.37 of 11.52 s, 16.67 of 16.85 s): blits and fills are small.
The proof is GPU-idle 29–37 % of the time; that idle time is the ceiling of every host-side lever
together (O2, O7, O11's host part, the residency lead), and the GPU busy time (11.5 / 16.8 s) is the
floor without faster kernels.

### GPU idle fraction per stage (measured; stage = the SP1_METAL_PROFILE stage, all shard kinds)

| stage family | 2^28 wall s | busy s | idle s | idle % | 16 GiB wall s | busy s | idle s | idle % |
|---|---|---|---|---|---|---|---|---|
| commit | 4.56 | 3.90 | 0.66 | 15 | 5.20 | 5.18 | 0.02 | 0 |
| logup_gkr_sumcheck | 3.68 | 1.88 | 1.80 | 49 | 5.50 | 2.58 | 2.92 | 53 |
| zerocheck | 2.04 | 1.76 | 0.28 | 14 | 2.90 | 2.66 | 0.25 | 9 |
| basefold_batch | 1.99 | 1.29 | 0.70 | 35 | 1.47 | 1.46 | 0.01 | 1 |
| basefold_commit_phase | 1.00 | 0.79 | 0.21 | 21 | 1.92 | 1.53 | 0.38 | 20 |
| logup_gkr_circuit | 1.49 | 0.57 | 0.92 | 62 | 0.65 | 0.58 | 0.07 | 11 |
| jagged_sumcheck | 1.15 | 0.74 | 0.41 | 36 | 1.13 | 0.99 | 0.14 | 12 |
| tracegen (host, device, jagged) | 0.79 | 0.33 | 0.46 | 58 | 1.45 | 0.29 | 1.17 | 80 |
| between shards (`after_shard`) | 1.11 | 0.04 | 1.08 | 97 | 1.44 | 0.04 | 1.40 | 98 |
| basefold_query | 0.36 | 0.11 | 0.25 | 69 | 0.56 | 0.20 | 0.36 | 64 |
| setup (lift preprocessed commit) | 0 | 0 | 0 | – | 1.14 | 1.13 | 0.01 | 1 |
| jagged_eval | 0.13 | 0.11 | 0.02 | 18 | 0.24 | 0.21 | 0.04 | 15 |

### GPU idle by cause (measured; `timeline.py` attribution)

| cause | 2^28 s | 16 GiB s | what it is |
|---|---|---|---|
| **residency set commits** | **3.04** (198 commits) | 0 | host inside `MTLResidencySet commit` (new buffers joining the set) while the GPU has nothing |
| wait-drained, LogUp-GKR sumcheck rounds | 1.49 (9,795 gaps; wake 0.52, host 0.97) | 2.92 (19,341; wake 1.04, host 1.88) | ~150 µs per host round: GPU drains, host reads the round, sends the next |
| wait-drained, last basefold query of a shard → next shard | 0.96 (host 0.89) | 2.18 (host 2.04) | the shard's final readback, then end-of-shard host work, the task hand-off and the next shard's host tracegen (≈ "between shards" + tracegen idle) |
| allocator drains (`wait:alloc`, `synchronize_all` before releasing buffers) | 0.42 (34) | 0 | |
| host tracegen at shard start, no wait | 0.33 | 0.64 | |
| wait-drained, basefold commit phase | 0.21 (1,166) | 0.38 (2,288) | FRI fold rounds |
| wait-drained, zerocheck | 0.13 (583) | 0.25 (1,144) | |
| wait-drained, jagged sumcheck | 0.11 (414) | 0.16 (812) | |
| everything else | < 0.1 | < 0.1 | |

## 2. Ranked leads

Ranked by the measured ceiling on the critical path at the 2^28 setting (the scoring default on this Mac);
the 16 GiB figure is next to it.

| # | Lead | W6 item | Ceiling 2^28 | Ceiling 16 GiB | Evidence | Notes / owner decisions |
|---|---|---|---|---|---|---|
| 1 | **Residency-set churn at 2^28**: every core shard creates ~16 GiB of new buffers (178 GiB created and 178 GiB released per proof, 129 buffers) because the 4 GiB pool cache cap cannot hold them; each new buffer joins the residency set and the next `commit` costs ~66–69 ms at three points per core shard (tracegen_jagged→commit, logup_gkr→circuit, jagged_eval→basefold_batch) plus smaller ones. Plus 0.42 s of allocator drains before the releases. | **outside the listed items** (allocator/residency: H1a/H1e owners; nearest W6 row O9) | **3.04 s + 0.42 s = 3.46 s (19 %)** | 0 (8 GiB cap holds the working set; no churn) | timeline `Z`/`N`/`R` events, `tl-28-c` (GPU idle during commits 3.01 s of 3.01 s host time) | A larger cache does not fix it within budget: `SP1_METAL_POOL_CACHE_BYTES=8 GiB` left the churn and the commits as they were (buffers are ~3.4 GiB each), raised the GPU-resident peak 16.7 → 20.9 GiB and `phys_footprint` 20.2 → 23.3 GiB, and memguard SIGSTOPped it once: **not viable without an owner memory decision (P4)**. Levers that keep memory: move the residency commit off the critical path (commit the set when the buffer is allocated, from a helper thread, before the GPU needs it), or reuse big blocks across shards by size (sub-allocation/arena). Unverified: that the commit cost is page wiring (it scales with buffer size, 66 ms per ~3.4 GiB, not with count). |
| 2 | **Host waits (O2)**: wait-drained idle inside the IOP stages, dominated by LogUp-GKR host rounds. **Measured lever:** I2c's device rounds (`SP1_METAL_GKR_DEVICE_ROUNDS=1 SP1_GPU_GKR_DEVICE_ROUNDS=1`, byte-equal per I2c/W2 gate), interleaved A/B: **16 GiB 23.63 → 21.84 s (−7.6 %)**, 2^28 18.46 → 17.53 s (−5.0 %); host waits per proof 13.5 k → 5.2 k (2^28), 26.5 k → 10.2 k (16 GiB). **Provisional** (P2): n = 6 / 9, load 2.5–5.9 while other agents compiled; the 2^28 device range is wide (17.38–19.11 s); a quiet-machine re-check is owed before the owner decides. | O2 (+ the I2c default flip, E-W2-10a) | 2.2 s (GKR 1.49, commit phase 0.21, zerocheck 0.13, jagged 0.11, query rounds ~0.25) | 4.2 s (GKR 2.92, commit phase 0.38, zerocheck 0.25, jagged 0.16, query rounds ~0.36) | `sum-28.txt`, `sum-16.txt`; device rounds `tl-*-dr`, `dr-*` | Device rounds remove 1.13 s (2^28) / 2.24 s (16 GiB) of GKR-round idle and add 0.22 / 0.46 s of GPU time. **Owner/P5:** the flip relies on last-threadgroup device fences: M5-validated only; must fall back to host rounds on other families until P1-M14 runs on M1–M4. What is left after it: ~1.1 / 2.0 s of FRI, zerocheck, jagged and remaining GKR waits. |
| 3 | **Shard hand-off and host tracegen (O7)**: the GPU is idle between shards (end-of-shard host work, task hand-off) and while the next shard's traces are made on the host. | O7 | 1.54 s (between shards 1.08 + tracegen idle 0.46) | 2.57 s (1.40 + 1.17) | stage table; kinds "outside"; task split (§1) | Absolute ceiling of perfect CPU/GPU overlap = all GPU idle: 6.80 / 6.78 s (the floor is GPU busy 11.5 / 16.8 s). The task split (§1) shows today's only overlap is compose IOP ∥ core host tracegen (0.55 / 1.7 s per proof); core IOP ∥ next core tracegen does not happen (one core worker, E-W3-3), so O7's lever is to start the next core shard's tracegen during the current core IOP. E-W0-12 (CPU tracegen at ≥ 10 M c/s in replay) is confirmed in the server: tracegen's GPU idle is 0.46 / 1.17 s per proof, not a CPU bound. |
| 4 | **Lift (O11)**: 22 (16 GiB) or 11 (2^28) normalize shards. At 16 GiB the lift also recommits the normalize program's preprocessed trace every shard (`setup` 1.14 s, GPU-busy); at 2^28 there is no `setup` phase. | O11 | lift wall 3.65 s (20 %), GPU idle 0.99 (0.56 of it GKR rounds, in #2) | lift wall 8.48 s (36 %), idle 2.29 (1.12 GKR, in #2); **setup 1.14 s** | kind table; stage `setup` | The 16 GiB `setup` cost is E-W0-3's fixed/cached normalize pk; the 24 GB tier's choice not to cache it is a memory setting (**owner decision, P4**); measure its memory before proposing it. The rest of the lift is GPU work (2.66 / 6.19 s busy) in the same kernels as core. |
| 5 | **Commit kernels (O4)**: Poseidon2 leaf hashing is the largest kernel: 2.83 s (2^28) / 4.43 s (16 GiB), 25–27 % of all GPU time, at 0.67–0.68 G perms/s = X1's microbenchmark rate (0.685), so it is compute-bound at today's Poseidon2, not starved. The NTT kernels run at 140–418 GB/s. | O4 | NTT at the best measured rate (416 GB/s): −0.58 s; residency idle inside commit (0.66 s) is lead #1 | NTT: −0.92 s; commit idle 0.02 s | kernel table §3 | `kb_ntt_dif_first_5` is the weakest (140 GB/s, 0.31 / 0.61 s); `kb_ntt_dif_tile` ~300 GB/s (0.80 / 1.07 s). Leaf hash gains need a faster permutation (or fusion that removes a trace pass, which does not help a compute-bound kernel); merkle `compress` 0.47 / 1.06 s at 0.66 G perms/s. |
| 6 | **Basefold (O6)**: batch, commit phase (FRI folds) and queries. | O6 | idle 1.16 s (batch 0.70 — of which residency 0.59 in #1 — commit phase 0.21, query 0.25); kernel time: hadamard folds 0.28 s | idle 0.75 s (commit phase 0.38, query 0.36); hadamard folds 0.39 s | stage table, kernel table | Query waits are ~1.2 k host readbacks per proof (2^28): batching them is O2/O6's shared lever. |
| 7 | Zerocheck kernels | O3 | `bivariate_kb_128` 0.87 s + `ext_128` 0.57 s; stage idle 0.28 | 1.31 + 0.91 s; idle 0.25 | kernel table | Interpreter kernels (compute-bound, no bandwidth model). I3d per-chip specialisation was NO-GO. |
| 8 | LogUp-GKR kernels | O5 | ~2.3 s of GKR kernels (populate 0.40, two_round_sum 0.36, fix_and_sum 0.34, …) | ~2.6 s | kernel table | Many tiny dispatches (`fix_and_sum_circuit_layer` 4,202 / 8,250 per proof at 60–80 µs). |

### Leads outside the W6 rows (flagged)
- **#1 residency churn at 2^28** (3.46 s/proof, the largest single lead at the scoring setting). No W6 row
  owns the allocator's residency path; it needs an owner (proposal: an O9 sub-item or a new O-row) and,
  for any variant that holds more memory, an owner decision.
- **First scored proof of a process slower (not established)**: in 3 of 38 processes at 2^28 the first
  zkop-mix(3202) proof was 2.7–5.3 s slower than the next two (23.34 vs 18.64 s, 21.70 vs 18.74 s,
  23.49 vs 18.18 s); each of those processes saw the load average rise to 8–15 during it, so it is not
  separable from the other agents' load here. The worker takes the median of 3, but a single-proof job
  would pay it. Worth one quiet-machine check (candidate cause: H1f's first-touch after the small warm-up).
- Profiling cost itself: none when off (interleaved A/B in `notes/O1.md`, re-measured in fix round 1
  against `b4039facb`: +0.27 % / −0.13 %, noise). With `SP1_METAL_TIMELINE` and `SP1_METAL_PROFILE` on,
  the proof wall stayed within the run-to-run spread; with `SP1_GPU_KERNEL_PROFILE` on (one encoder per
  dispatch) GPU busy was +0.1–0.6 %; the wall was +2–3 % in O1's single runs but ~0 % in the reviewer's
  single run (18.664 s median): single runs, not A/B'd; treat the kernel profile as attribution only.

## 3. Top 20 kernels by GPU time (measured, per proof; `kp-28-b`, `kp-16-a`, proof 2)

Bandwidth = bytes moved (read + write, from each dispatch's own parameters: `timeline.py`'s models for the
NTT and Merkle kernels; "–" where no model exists, mostly compute-bound sumcheck/zerocheck kernels) ÷ GPU
time. **Peak:** the best rate measured on this M5 Max is 416–418 GB/s (the NTT radix passes here); K1's
blit/fill ceiling is 365–377 GB/s (BASELINES W1). Apple's nominal M5 Max figure was not verified here, so
"% of peak" uses 418 GB/s.

2^28:

| # | kernel | ms | % GPU | dispatches | GB/s | % of 418 | G perm/s |
|---|---|---|---|---|---|---|---|
| 1 | leaf_hash_merkle_tree_koala_bear_16 | 2827 | 24.9 | 558 | 25 | 6 (compute-bound) | 0.682 |
| 2 | zerocheck_fused_sequential_bivariate_kb_128 | 875 | 7.7 | 26 | – | | |
| 3 | kb_ntt_dif_tile | 801 | 7.0 | 517 | 304 | 73 | |
| 4 | zerocheck_fused_sequential_ext_128 | 574 | 5.0 | 505 | – | | |
| 5 | compress_merkle_tree_koala_bear_16 | 474 | 4.2 | 824 | 63 | 15 (compute-bound) | 0.655 |
| 6 | kb_ntt_dif_pass_4 | 421 | 3.7 | 86 | 414 | 99 | |
| 7 | kb_ntt_dif_first_4 | 417 | 3.7 | 112 | 259 | 62 | |
| 8 | kb_ntt_dif_pass_3 | 415 | 3.6 | 86 | 416 | 100 | |
| 9 | logup_gkr_populate_last_circuit_layer | 403 | 3.5 | 932 | – | | |
| 10 | logup_gkr_two_round_sum_circuit_layer | 356 | 3.1 | 453 | – | | |
| 11 | logup_gkr_fix_and_sum_circuit_layer | 340 | 3.0 | 4,202 | – | | |
| 12 | kb_ntt_dif_first_5 | 315 | 2.8 | 119 | 140 | 33 | |
| 13 | jagged_two_round_fix_and_sum | 279 | 2.5 | 26 | – | | |
| 14 | logup_gkr_two_round_fix_and_sum_circuit_layer | 264 | 2.3 | 453 | – | | |
| 15 | logup_gkr_two_round_sum_first_layer | 217 | 1.9 | 26 | – | | |
| 16 | logup_gkr_circuit_transition | 193 | 1.7 | 479 | – | | |
| 17 | logup_gkr_two_round_fix_and_sum_first_layer | 179 | 1.6 | 26 | – | | |
| 18 | kb_ntt_dif_pass_5 | 166 | 1.5 | 67 | 412 | 99 | |
| 19 | jagged_two_round_sum_as_poly | 166 | 1.5 | 26 | – | | |
| 20 | hadamard_fold1_grid2 | 163 | 1.4 | 41 | – | | |

16 GiB:

| # | kernel | ms | % GPU | dispatches | GB/s | % of 418 | G perm/s |
|---|---|---|---|---|---|---|---|
| 1 | leaf_hash_merkle_tree_koala_bear_16 | 4428 | 26.6 | 1,116 | 26 | 6 (compute-bound) | 0.674 |
| 2 | zerocheck_fused_sequential_bivariate_kb_128 | 1314 | 7.9 | 51 | – | | |
| 3 | kb_ntt_dif_tile | 1074 | 6.4 | 1,014 | 297 | 71 | |
| 4 | compress_merkle_tree_koala_bear_16 | 1061 | 6.4 | 1,766 | 63 | 15 (compute-bound) | 0.656 |
| 5 | zerocheck_fused_sequential_ext_128 | 915 | 5.5 | 991 | – | | |
| 6 | kb_ntt_dif_first_5 | 610 | 3.7 | 233 | 140 | 33 | |
| 7 | logup_gkr_fix_and_sum_circuit_layer | 500 | 3.0 | 8,250 | – | | |
| 8 | kb_ntt_dif_first_4 | 478 | 2.9 | 220 | 238 | 57 | |
| 9 | logup_gkr_two_round_sum_circuit_layer | 469 | 2.8 | 889 | – | | |
| 10 | kb_ntt_dif_pass_4 | 444 | 2.7 | 169 | 415 | 99 | |
| 11 | kb_ntt_dif_pass_3 | 432 | 2.6 | 169 | 418 | 100 | |
| 12 | jagged_two_round_fix_and_sum | 367 | 2.2 | 51 | – | | |
| 13 | logup_gkr_populate_last_circuit_layer | 365 | 2.2 | 1,904 | – | | |
| 14 | logup_gkr_two_round_fix_and_sum_circuit_layer | 333 | 2.0 | 889 | – | | |
| 15 | kb_ntt_dif_pass_5 | 324 | 1.9 | 131 | 411 | 98 | |
| 16 | logup_gkr_two_round_sum_first_layer | 266 | 1.6 | 51 | – | | |
| 17 | logup_gkr_circuit_transition | 225 | 1.4 | 940 | – | | |
| 18 | jagged_two_round_sum_as_poly | 223 | 1.3 | 51 | – | | |
| 19 | hadamard_fold1_grid2 | 219 | 1.3 | 80 | – | | |
| 20 | logup_gkr_two_round_fix_and_sum_first_layer | 215 | 1.3 | 51 | – | | |

Kernel times come from the kernel-profile run, which gives every dispatch its own encoder; its GPU busy
time was within 0.6 % of the timeline-only run, so the per-kernel split is representative.

## 4. Measured ceiling per W6 item (summary)

| Item | 2^28 ceiling (s/proof) | 16 GiB ceiling | Measured lever so far |
|---|---|---|---|
| O2 host waits | 2.2 | 4.2 | device GKR rounds: −0.93 s (−5.0 %) / −1.79 s (−7.6 %), interleaved A/B, owner/P5 gate |
| O11 lift | 0.99 idle (3.65 wall) | 2.29 idle + 1.14 setup (8.48 wall) | – |
| O4 commit | 0.58 (NTT to 418 GB/s); leaf hash compute-bound 2.83 | 0.92; leaf hash 4.43 | – |
| O6 basefold | 0.57 idle (+0.59 residency, in #1) + 0.28 folds | 0.75 idle + 0.39 folds | – |
| O7 overlap | 1.54 (hand-off + tracegen); 6.80 all idle; today's overlap 0.55 s is compose ∥ core tracegen only | 2.57; 6.78 all idle; overlap 1.7 s (compose 0.9–1.15 s GPU, core 0.1–0.2 s) | – |
| outside: residency churn | **3.46** | 0 | `SP1_METAL_POOL_CACHE_BYTES=8 GiB`: no gain, +4.2 GiB peak (not viable) |

The ceilings overlap (O7's "all idle" contains every other host-side ceiling); do not add them.
