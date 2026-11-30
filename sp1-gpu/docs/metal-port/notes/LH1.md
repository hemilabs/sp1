# LH1: leaf hash (Poseidon2 KB16 permutation and leaf-hash kernel)

Wave 7. Branch `sp1metal/LH1` from `zkminer/metal` `acde45312`. Lead: LEADS.md #5 and the E-W6b ranked
list. The leaf hash is the largest single kernel, about 24 % of GPU time, and is compute-bound at the
Poseidon2 permutation rate.

**Result.**
- The change is bit-exact.
- Microbenchmark, permutation: 0.832 → 0.848 G perms/s (+1.9 %).
- Microbenchmark, leaf hash at the proof widths: +3.8 to +4.4 %.
- Leaf-hash kernel time in a 2^28 proof: −3.0 %.
- zkop-mix(3202) compressed `stark_secs`, interleaved A/B (mean of the per-run medians):
  - 2^28: 12.014 → 11.937 s (−0.65 %);
  - 16 GiB, arena off: 19.753 → 19.612 s (−0.71 %).
  - At both settings the A and B ranges do not overlap.
- Memory unchanged: no allocation was touched.

The E2E gain is small but outside run-to-run noise. The change is about 60 lines in two kernel files,
with no new knob, buffer or table entry. Recommendation: **merge** (a modest gain).

## Re-measurement on the tip (attribution only)

`SP1_GPU_KERNEL_PROFILE`, 2^28 setting, one profiled process per head. The 1-minute load was 16.9 and
22.4 (other agents), so these numbers are attribution, not timing. Per-proof times are the differences
of the profile's cumulative snapshots: `runs/kp-28-{A,B}.prof.{1..4}`.

| kernel (zkop-mix(3202), per proof) | base `acde45312` | LH1 | Δ |
|---|---|---|---|
| `leaf_hash_merkle_tree_koala_bear_16_kernel`, proofs 1/2/3 | 2496 / 2448 / 2442 ms | 2420 / 2374 / 2367 ms | −3.1 % |
| all four proofs (warm-up included), leaf hash | 7893.8 ms | 7655.8 ms | −3.0 % |
| all four proofs, `compress_merkle_tree_koala_bear_16_kernel` | 1371.9 ms | 1349.5 ms | −1.6 % |
| all four proofs, `recompute_bottom_paths_…` | 246.8 ms | 242.5 ms | −1.8 % |
| all four proofs, total GPU ms | 33708.6 | 33240.6 | −1.4 % |

At this tip the leaf hash is 24 % of GPU ms, down from W6's 2.83 s after O4. It is still the top kernel.

## What changed and why

The permutation is ALU-bound. A dependent-op microbenchmark (`bench/ops`) on M5 Max gave these costs:
- `mulhi` and the 64-bit multiply cost about twice a 32-bit add or `mul`;
- `min` costs about 1.5 adds;
- a 64-bit add costs about two adds.

So the gains come from removing instructions, not from the memory system. Every value below is the same
field element as before, and the outputs are the canonical words.

1. **`poseidon2_kb31_16.h`, the one-thread permutation.** It is used by the leaf hash, layer compress,
   bottom-path recompute, PoW grind and challenger.
   - **Internal layer.** REDC(2^k s_i) was computed as `redc_lazy(s_i << k, s_i >> (32−k))`. Its
     Montgomery quotient is now `s_i · (MU << k)`, a compile-time constant multiply, instead of a shift
     and then `· MU`. Also, `a + p` (from REDC(S) + p) is formed once per round and not once per
     element. s_0's −2 coefficient uses the same identity, with `MU << 1`.
   - **S-box.** The last reduction is `min(r, r + p)` on the signed quotient r, not `kb31_t::redc`'s
     compare-and-select. In the partial rounds, the S-box output stays lazy at r + p ∈ (0, 2p). This is
     valid because `int_layer` now accepts s_0 ∈ (0, 2p); the bound is in the header.
   - **Before the partial rounds.** The last external layer leaves s_1..s_15 unreduced, in [0, 2p).
     `int_layer` takes any 32-bit word there.
   - **After the partial rounds.** One `fsub` instead of two. The state leaves in
     [0, p + 2^15 + 16), which the next `ext_round`'s `add` and S-box input bound (x < p + 2^16)
     cover.
   - Microbenchmark, permutation: **0.832 → 0.848 G perms/s**. In the variants: base 0.832; var/varB
     ≈ 0.833–0.836; varC 0.842; varD 0.844; varE (kept) 0.847–0.848.
2. **`poseidon2_kb.metal`, `leaf_hash_merkle_tree_koala_bear_16_kernel`.**
   - When (widths + 8) · 2^tree_height ≤ 2^32 − 1 and the grid stride is below 2^31, the kernel takes
     the 32-bit path. That covers every commit of a proof. In that path, the row index and the element
     offsets `(j + k) · height` are `uint`, and `hash_row` is a template on the index type. Otherwise
     the unchanged 64-bit path runs.
   - The test is uniform, on kernel parameters only.
   - The bound argument is written at the test: every offset is below widths · height, and
     idx + stride < 2^32.
   - `recompute_bottom_paths` keeps the 64-bit `hash_row<ulong>`.
   - Microbenchmark, leaf w = 128: 0.810 → 0.831 G perms/s (+2.6 % over the permutation change alone).

Tried and rejected:
- **32-bit indices in the layer-compress kernel (varG).** No gain at 2^21: 2.594 vs 2.590 ms. Smaller
  layers were noisy.

Not tried, with the reason:
- **Threads per leaf, vectorised loads.** The kernel is compute-bound: about 26 GB/s of trace against
  the 400+ GB/s the NTT passes reach, so loads are not the limit.
- **Constant address space vs registers for the round constants.** `EXT_RC`/`INT_RC` are already
  `constant` arrays indexed only by unrolled loop counters, so the compiler can fold them to
  immediates. No separate variant was measured (assumed, not verified).
- **Fusing the first compression level.** That level is about half of `compress_merkle_tree`'s
  perms (≈ 0.35 s/proof), and fusion would only save the digest round trip (8 words per leaf). The
  compress kernel is also compute-bound, so the expected gain is below this item's noise. It is left
  as a hand-off.
- **Rows per thread, occupancy tuning.** There is no register pressure signal: the permutation's
  state is 16 registers, and `SP1_LAUNCH_BOUNDS(256)` is unchanged.

There are no SIMD-group operations, no threadgroup memory, and no cross-threadgroup ordering, so P5
and SB1 do not apply (sbar = 0).

## Microbenchmark (perms/s before/after)

Swift harness `scratch/sp1/W7/LH1/bench/harness.swift`. It times with GPU command-buffer timestamps,
takes the best and median of 10 timed runs after 2 warm-ups, and runs under exclusive `gpu-run`. The
1-minute load was 13.2 (other agents' CPU work; the GPU was exclusive). Three interleaved rounds
(`bench/abF.log`); best-of-10 per round:

| shape | base G perms/s | LH1 G perms/s | Δ |
|---|---|---|---|
| permutation (2^20 states × 32 in registers) | 0.8324 / 0.8336 / – | 0.8480 / 0.8397 / 0.8478 | +1.9 % |
| leaf w = 128, h = 2^20 | 0.7959 / 0.7961 | 0.8311 / 0.8240 / 0.8307 | +4.2 % |
| leaf w = 64 | 0.7879 / 0.7888 | 0.8215 / 0.8216 / 0.8223 | +4.2 % |
| leaf w = 52 | 0.7693 / 0.7685 | 0.8028 / 0.8025 / 0.8033 | +4.4 % |
| leaf w = 34 | 0.7695 / 0.7578 | 0.7922 / 0.7933 / 0.7928 | +3.8 % |
| leaf w = 8 | 0.7611 / 0.7597 | 0.7901 / 0.7871 / 0.7893 | +3.8 % |

Output checksums (fnv of the digests or states) are identical between base and LH1 for every shape.

## E2E A/B (rule P2)

Setup:
- Bench: V8's `metal_worker_zkop_mix_benchmark` with `SP1_V8_REPEAT=1`. Each run is one process, with
  a zkop-mix(200) warm-up (discarded) and then three scored zkop-mix(3202) compressed proofs; the
  reported figure is their median.
- Locking: exclusive `gpu-run --huge`.
- Servers:
  - A = base `acde45312`, `bin/server-A` (sha 214a36f6ecd6);
  - B = LH1 `921fe8f1d`, `bin/server-B0` (sha 130572eb8bae).
- Script: `scratch/sp1/W7/LH1/ab.sh`. Logs: `runs/ab-{28,16}-{A,B}{n}.log`.
- Settings:
  - 2^28: `GPU_RUN_SP1_CEILING=0 --no-budget`, arena default (on);
  - 16 GiB: `--budget 16G`, `SP1_METAL_POOL_ARENA=0`.
- Order: interleaved A1 B1 B2 A2 A3 B3 (2^28) and A1 B1 B2 A2 A3 B3 B4 A4 (16 GiB).
- Load: the 1-minute load average at start was 4.1–14.5 for the 2^28 runs, and 2.2–6.1 at lock time
  for the 16 GiB runs (1.7–12.8 at start). Other agents were active on the CPU; the GPU was
  exclusive.

| setting | A medians (scored proofs) | B medians (scored proofs) | mean A → B |
|---|---|---|---|
| 2^28 | 12.033 (12.091 12.033 11.991), 12.020 (12.106 11.973 12.020), 11.990 (12.096 11.985 11.990) | 11.956 (12.022 11.940 11.956), 11.919 (12.040 11.919 11.916), 11.936 (12.023 11.917 11.936) | **12.014 → 11.937 s (−0.65 %)**; all 9 proofs: 12.032 → 11.963 (−0.57 %) |
| 16 GiB, arena off | A1 disturbed\*, 19.755 (19.755 19.690 19.788), 19.761 (19.761 19.804 19.714), 19.743 (19.714 19.745 19.743) | 19.566 (19.566 19.703 19.556), 19.631 (19.690 19.624 19.631), 19.594 (19.594 19.595 19.574), 19.655 (19.655 19.678 19.543) | **19.753 → 19.612 s (−0.71 %)** |

\* A1 at 16 GiB scored 19.891, 24.968 and 23.942 s. Its second and third proofs were disturbed: the
first-proof time matches the other runs, and the slowdown has the shape of outside interference. It is
excluded from the mean. Including it would only widen the gap in B's favour.

- **Spread.** A-vs-A spread: 0.36 % (2^28), 0.09 % (16 GiB). B-vs-B: 0.31 % and 0.45 %. Both are
  within ±1 %.
- **Rule P3.** No stage regresses: the kernel profile above shows no kernel slower beyond profile
  noise, and the total is −1.4 %.
- **Warm-up proof.** zkop-mix(200): 2^28 1.850–1.856 → 1.838–1.848 s; 16 GiB 2.456–2.465 →
  2.441–2.449 s.

## Peaks (G-MEM)

| setting | A GPU-resident peak / phys_footprint lifetime max | B | BASELINES tier figure |
|---|---|---|---|
| 2^28 | 13.56–13.58 / 16.02–16.08 GiB | 13.56–13.58 / 16.02–16.07 GiB | 13.56–13.58 / 16.01–16.07 GiB |
| 16 GiB, arena off | 12.73–12.75 / 14.61–15.11 GiB | 12.72–12.77 / 14.66–15.14 GiB | 12.71–12.74 / 14.59–15.11 GiB |

LH1 allocates nothing new. It changes no buffer, pool, budget, shard size or tier.
- In this session the base (A) also ran 0.01 GiB above the BASELINES band: 12.75 GiB, and 16.08 GiB
  at 2^28.
- B's 12.77 / 15.14 GiB maxima are in the same run-to-run band. They are not an effect of the change.
- The baseline band in BASELINES-SP1.md is not edited. This is flagged for the owner (see Open).

## Gates

| Gate | Result |
|---|---|
| P1 / G-BX (det mode) | `T2P_DET=1`, logs in `scratch/sp1/W7/LH1/t2p/`. `t2p.sh metal zkop` ×2: transcripts (42,791 events) and verdicts equal to CPU. `compress-metal zkop`: **accepted**, 13,921 events equal. `shrink-metal zkop`: shrink shard equal to the manifest, transcripts equal. `wrap-metal zkop`: shrink and wrap shards equal to the manifests, wrap vk equals the node's. No Groth16 kernel is touched and the wrap input is byte-equal, so the fixed-randomness Groth16 bytes are unchanged. This is inferred; no Groth16 run was made. |
| G-BX (kernels) | `metal_poseidon2_kb` 8/8 (permutation vs Plonky3 on 2^20 random plus edge states, quad permutation, leaf hash at widths 1–100 and heights 2^0–2^10, trees, paths). `sp1-gpu-merkle-tree` 15/15 (KB16 and BN254, against CPU and the p3 MMCS). The 32-bit path covers every test shape; the 64-bit path stays in `recompute_bottom_paths` and for oversize shapes. |
| G-DET | `run_stress.sh`, families `control x1`, 1,000 reps at all six settings (O2, O0, Oz, auto-O2, auto-O0, auto-Oz), `scratch/sp1/W7/LH1/stress/`. `x1_permute`, `x1_permute_quad`, leaf hash and compress: 0/1000 differ from rep 0 and from CPU at every setting. Controls: `race` 999/1000 (must fail: it does), `r17-index-init` 0/1000, R17 defect present. |
| G-IR | `make metal-gates` split per setting, `SP1_METALLIB` = this branch's library: **PASS** at all six settings (ir, audit, lib, loops, prod), `gates/summary.txt`. sbar = 0, no i128, no threadgroup memory over 32 KB. |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` over `metal_poseidon2_kb` and `sp1-gpu-merkle-tree`: all pass, with no validation, fault-word or pointer reports (`logs/gval.log`). |
| G-BUD | Both budgets ran end to end in the A/B: 2^28 at the 28.08 GiB budget, 16 GiB with the arena off. No sizing or memory change, so the 10.7 GiB refusal was not re-run. |
| G-PERF | The A/B above. |
| G-REG | T3 via `t3_status.sh --only`, `--light` with over-budget re-runs exclusive. `sp1-gpu-(merkle-tree\|challenger\|commit\|basefold)`: 34 pass, 0 fail, 11 ignored (`t3b`). `sp1-gpu-sys`: 404 pass, 0 fail, 68 ignored (`t3c`: 147 + 1 heavy re-run; `t3d`: 256). `SP1_GPU_BACKEND=none cargo +1.97.1 check --release -p sp1-gpu-sys --tests`, and the same with `--target x86_64-unknown-linux-gnu`: pass. Only `.metal`/`.h` sources under `crates/sys/metal/` changed, and they are compiled only on the Metal backend, so CUDA/HIP/SYCL/Windows are unchanged. No Rust touched (fmt/clippy unaffected), no crate added, no clippy allow. |

## Verified vs assumed

- **Verified on this M5 Max:**
  - bit-exactness at every level (above);
  - the microbenchmark, kernel and E2E gains;
  - unchanged peaks (within the run-to-run band that the base shows too);
  - no reliance on cross-threadgroup ordering or SIMD lockstep.
- **Assumed:**
  - The instruction savings help on M1–M4 and on plain M5/M5 Pro too. The code is correct there by
    construction (pure per-thread integer arithmetic; P5 does not apply), but its speed there is not
    measured.
  - Leaf-hash kernel time at the 16 GiB budget was not profiled; only the E2E A/B covers it.

## Shared files

None of the listed shared files were edited: `sys/build.rs`, `sys/src/metal/mod.rs`,
`kernels/table.rs`, the Cargo.toml files, PARITY.md, BASELINES-SP1.md. No kernel name or argument list
changed, so there is no table regeneration. `poseidon2_kb31_16.h` and `poseidon2_kb.metal` are X1's
(and O4's) files.

## PARITY rows to add (Metal-only, bit-identical outputs)

| row | CUDA | Metal |
|---|---|---|
| KB16 one-thread permutation | `poseidon2_kb31_16` reduced Montgomery | adds lazy partial-round S-box outputs and a lazy external layer before the partial rounds; the internal layer's REDC quotient uses `MU << k` constants; same words |
| leaf hash offsets | 64-bit | 32-bit when (widths + 8) · 2^h < 2^32 and stride < 2^31, else 64-bit; same words |

## Owner decisions

None needed: the change is on by default, with no memory change and no ordering or lockstep reliance.
- **For the owner's records:** the 16 GiB arena-off peaks in this session (base and LH1 alike) reach
  12.75–12.77 GiB GPU-resident and 15.11–15.14 GiB phys_footprint, 0.01–0.03 GiB above the BASELINES
  band. The cause is not LH1.

## Hand-offs

- Fusing the first compression level into the leaf hash (≈ 0.35 s of compress per 2^28 proof is the
  ceiling, likely much less): a separate item if the owner wants it.
- Measuring the permutation rate on M1–M4 and plain M5 (owner hardware). Owner steps:
  1. build the bench with `scratch/sp1/W7/LH1/bench/build.sh`;
  2. run `bench/ab.sh base final 3` under exclusive `gpu-run`;
  3. compare the `perm` and `leaf` lines.
