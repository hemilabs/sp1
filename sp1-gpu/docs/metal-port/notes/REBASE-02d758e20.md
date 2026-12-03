# REBASE-02d758e20: the Metal port rebased onto hemilabs/sp1 `02d758e20`

Date 2026-12-02. Branch **`zkminer/metal-rebase`** (worktree `deps/sp1-metal-rebase`). `zkminer/metal` is
unchanged at `a9564320b`: every sha cited in PLAN.md and the notes before PLAN **E-W8-1** refers to
`zkminer/metal` (map below). Nothing was pushed.

## Shape

- **Base:** `origin/main` = `02d758e20` (hemilabs/sp1 #29, windows-groth16-queue). Old base `d20bbb645`. The
  content delta `d20bbb645..02d758e20` is 53 files (37 under `sp1-gpu/`); 16 of them our side changes too.
- **All 314 commits and all 84 merges kept**, same parents (mapped), same authors, author dates and
  messages; committer Max Sanchez. The rewritten history `02d758e20..63bd23b41` is the old
  `d20bbb645..a9564320b` one for one.
- **How.** `git rebase --rebase-merges --onto origin/main d20bbb645` (rerere on) ran to the end, with 5
  commits resolved by hand (below) and 36 conflicts in files upstream never touched
  taken from the original commit (23 recreated merges and one commit). Its result was **not** kept as is: a recreated merge is a fresh `git
  merge` and drops what the original merge commit changed beyond the automatic merge, and the
  rebased tip differed from `zkminer/metal` in 5 files upstream never touched (`sys/src/metal/event.rs`,
  `stream.rs` and the `metal_stream*` tests: first lost at the merge `9a32625a7`, "Merge zkminer/metal into
  sp1metal/H1b"). So every commit was rebuilt with `git commit-tree` on the same parent map, with the tree
  - of the original commit for every file upstream did not change;
  - `02d758e20`'s for a file upstream changed and the commit did not (its blob = `d20bbb645`'s);
  - else the 3-way merge (ours = the commit, base `d20bbb645`, theirs `02d758e20`) when it is clean, and the
    hand resolution of the `git rebase` pass when it is not (the files below; never a conflict marker).
  The tool is `scratch/sp1/W8pre/FORK-REBASE/tools/transplant.py`, its log `rebase/transplant.log`.
- **Check:** the tip's tree equals "our change set applied on `02d758e20`": every file outside the upstream
  delta equals `zkminer/metal`'s, every upstream-only file equals `02d758e20`'s, the 16 shared files are the
  merges below.
- **Follow-up commits on top** (the rebase is textually clean but semantically not; section "Metal
  follow-up"): `1ac2547e5`, `5ea857dd9`, `eca4c4b86`, then this note and PLAN E-W8-1.

## Conflicts resolved by hand (`git rebase` pass)

| Commit (old) | File | Upstream change | Our change | Resolution |
|---|---|---|---|---|
| `71c0e5fcb` H3 | `sp1-gpu/crates/plonk/src/prover.rs` | #28: `.unwrap_or_else(sp1_gpu_sys::is_hip_backend)` (clippy) | the Metal-arm comment on the closure form | upstream's form, our comment |
| `71c0e5fcb` H3 | `sp1-gpu/crates/shard_prover/src/prep_cache.rs` | #22: 1024 MiB cache on 32 GB SYCL cards | the Metal arm (2048 MiB above a 24 GiB budget) | both arms |
| `f51ab037e` V1′ | `sp1-gpu/crates/prover_components/src/builder.rs` | #26: floor 15 (11 GB cards), 11 GB tier `ELEMENT_THRESHOLD - 2^28` first | Metal tier table first, floor check exempt on Metal | Metal tier first, then upstream's 11 GB tier and the rest; floor `metal.is_none() && gpu_memory_gb < 15` with upstream's message |
| `0a74cb35c` V2 | `crates/recursion/gnark-ffi/src/groth16_queue.rs` | #29: `mem_total()` reads Windows' physical memory | `mem_total()` split: macOS `hw.memsize`, `/proc/meminfo` elsewhere | macOS fn kept; the non-macOS fn carries upstream's Windows branch and doc |
| `a35268bee` V2 fix 1 | same file, module doc | #29: slot lock is `flock` or `LockFileEx`, helpers inherit on Unix only | the macOS default directory | both |
| `de6511014` SEC1 | `crates/cuda/src/transport.rs` | #20: `server_process_id` and a Windows test module at the end | the macOS `same_user` module at the end | both modules (ours first) |

Every later commit that touches these files carries the resolution (292 commits re-merged them; the
other shared files merged cleanly at every commit).

Semantic review of the 10 shared files that merged cleanly: `gnark-ffi` `host_lock.rs`, `host_memory.rs`,
`groth16_bn254.rs`, `ffi/native.rs`, `go/main.go` (upstream: Windows locks and memory, stripped R1CS for the
in-process prover; ours: macOS arms, Metal helper), `sp1-gpu` `groth16/src/prover.rs`, `plonk/src/g1.rs`
(CUDA-only crates), `shard_prover/src/prover.rs` (upstream's `EqZRow`; ours untouched there), `sys/build.rs`
(SYCL targets; Metal build untouched), `sys/src/kernels.rs` (4 new getters, see below),
`zerocheck/src/prover.rs` (upstream's point-at-infinity mode; Metal arms below). No other change needed.

## Metal follow-up (what the textual merge missed)

1. **Jagged sumcheck struct and kernels (#22).** `JaggedFirstRoundPolyRaw` gained `eq_z_row_quad`
   (56 bytes, 6 pointer words, was 48/5) and the shard prover factors eq(z_row, ·) when every column is a
   multiple of 8 rows (core chips always are). On the old Metal struct the kernels would have read
   `height` from the new pointer word. The MSL struct takes the word; the two factored kernels are
   **ported** (`jagged_two_round_sum_as_poly_factored`, `jagged_two_round_fix_and_sum_factored`). New sys
   tests check them against the full-table model at every launch shape; upstream's
   `factored_eq_z_row_gives_the_same_proof` passes on Metal.
2. **Zerocheck `ChunkStatic` (#22)** gained the `inf` pointer: 112 bytes, was 104. The descriptors are an
   array, so the old MSL struct read every chunk after the first at the wrong stride. The MSL struct,
   probe and test mirrors take the word (an `ulong`: a pointer to ChunkStatic made the G-LIB same-body
   check fail on 11 zerocheck kernels, `eca4c4b86`). `metal_stress` packs 14 words (`5ea857dd9`; T3 c2
   found it).
3. **Point-at-infinity mode (`SP1_GPU_ZC_INF`, #22): off on Metal**, variables ignored with a warning
   (`zc_inf_supported`). Its kernels (top-degree bytecode at eval slot 2, bivariate `inf_mode`) are not
   ported; upstream turns it on by default only on SYCL. PARITY row, PAR4.
4. **Kernel table** regenerated: 282 getters (+2 factored, ported; +2 wave-uniform `v8`, unported and
   unreachable since the wave-uniform kernels are off on Metal), 186 live; generator and test counts.
5. **H3 Metal arms** at upstream's new backend comparisons (`sycl_allocation_overruns_budget`, the SYCL
   VRF defaults); `metal_policy_arms` 2/2 (also with `SP1_METAL_ABI_STRICT=1`).
6. Tests the merge broke at compile time: `EqZRow::Full` in the Metal jagged sumcheck test, `inf` in a
   zerocheck test. `builder.rs` docs name upstream's 11 GB floor.

## Upstream features and the Metal path

| Upstream | Metal |
|---|---|
| #25 `SP1_PROGRESS_FILE` (sp1-prover's local worker client writes `proof=<id> KIND=done/submitted ...`) | **works unchanged**: the Metal server builds the same `SP1LocalNode`. Seen on the gate's server: 79 distinct lines over one benchmark process (its small first proof, then zkop-mix three times) (`PROVE_SHARD=0/11 ... 11/11`, `RECURSION_REDUCE`), timing unchanged (`FORK-REBASE/runs/progress-lines.txt`) |
| #24 out-of-GPU-memory proof failure | **applies unchanged**: an allocation over the Metal budget returns `CUDA_OUT_OF_MEMORY`, which reaches the proof as slop's `AllocError { .. }` panic text #24 matches. Not exercised on a Mac here |
| #22 factored jagged sumcheck | **ported** (above), on by default as upstream |
| #22 zerocheck `SP1_GPU_ZC_INF`, `v8` register files, SYCL tuning | not ported (off on Metal; PARITY) |
| #29 Groth16 queue on Windows (`LockFileEx`), #20 pipe owner check, #18/#19/#27 Windows/HIP, #26 11 GB/Turing tier, #23/#21 pins, NTT/Poseidon2/KoalaBear CUDA and SYCL kernels | not applicable on macOS; the macOS arms beside them kept |
| `c4cd48360` stripped R1CS for the in-process gnark prover | not used on Metal (the Metal Groth16 runs in the helper, B5); merged, untouched |

## Gate (same as PLAN E-W7-11; `scratch/sp1/W8pre/FORK-REBASE/`)

Tip `eca4c4b86` (code), M5 Max 36 GiB, macOS 27.2.1, target `deps/sp1-metal/target-merge`, memguard
running, heavy runs one at a time under exclusive gpu-run.

| Check | E-W7-11 (`b42eb2533`) | rebase (`eca4c4b86`) |
|---|---|---|
| T3 sp1-gpu-sys (c1 + c2) | 411 pass, 0 fail, 73 ignored | **413 pass, 0 fail, 73 ignored**: +2 new factored-kernel tests (one packing test renamed five→six words). The first c2 run failed `stress_zerocheck_quick` (the 13-word table), fixed in `5ea857dd9`, c2 rerun clean |
| make metal-gates (split per setting) | PASS, metal_audit kernels=270, sbar=0, prod 203 | **PASS**, kernels=**272** (+2 factored), tg/lane/simd32/i128/**sbar=0**, prod 205 (`gates/summary.txt`; metallib sha256 `63d53e35c53590c5`) |
| det compressed zkop | accepted, transcript `69e9fb477625784a` | **accepted** (proof bytes = CPU golden), 13921 events, transcript **`69e9fb477625784a`**: no golden regenerated, upstream changed no transcript |
| det core shard zkop | accepted, `7844abe2b3f18a43` | **accepted**, 42791 events, **`7844abe2b3f18a43`** |
| Groth16 fixed randomness (B4 oracle) | 8/8 byte-equal | **8/8 byte-equal** |
| zerocheck lib | 26/26 | **28/28** (+2 upstream host tests of the infinity math) |
| logup-gkr lib | 6/6 (3 ignored) | **6/6** (3 ignored) |
| IT1 | server idle_trim 5/5, prover metal_idle 1/1 | **5/5, 1/1** |
| zkop-mix stark_secs, 2^28 (n=9) | 11.304 s (target ~11.30) | **11.124 s** (11.085-11.198), **-1.6 %**; GPU-resident peak 13.58 GiB, lifetime max 16.05-16.09 GiB (band 16.01-16.10) |
| zkop-mix stark_secs, 16 GiB arena off (n=9) | 18.577 s (target ~18.58) | **18.291 s** (18.210-18.393), **-1.6 %**; peak 12.64 GiB, lifetime max 14.82-15.05 GiB (band ≤ 15.12) |
| `SP1_GPU_BACKEND=none` check (sys, zerocheck, logup-gkr, prover, server, shard-prover, jagged-sumcheck `--tests`; sdk `metal_worker_bench`) | pass | **pass** |
| `x86_64-unknown-linux-gnu` check | sys pass; zerocheck not runnable (ring) | **the same** |
| clippy `--no-deps --tests -D warnings` (sys, zerocheck, prover, jagged-sumcheck, shard-prover, server), metal and none | — | **clean**. Plain workspace clippy fails on upstream code (`plonk/src/proof.rs` `needless_range_loop`, `slop-whir`, sp1-cuda `items_after_test_module`, gnark-ffi without `native`); not touched |
| `cargo +1.97.1 fmt --check` | — | clean but for upstream's `crates/core/executor/src/minimal/arch/portable/mod.rs` (as on `02d758e20`) |

Perf: no change over 3 %. Both settings are 1.6 % faster, consistently over 9 proofs each (load at lock
2.2-7.1); the likely cause is the factored jagged sumcheck (4 bytes of eq table per element instead of 16).
Not attributed further.

## Old → new sha map

`scratch/sp1/W8pre/FORK-REBASE/rebase/sha-map.tsv` has the full shas. Merges keep their position.

| # | old (`zkminer/metal`) | new (`zkminer/metal-rebase`) | kind | subject |
|---:|---|---|---|---|
| 1 | `c92de66f75c9` | `17552b969d9a` | commit | docs: SP1 Metal port plan, critique and Phase 0 surveys |
| 2 | `540046ce3aa2` | `f426b5b9e843` | commit | docs(metal-port): Wave 0 notes, BASELINES-SP1 section 0, PLAN errata |
| 3 | `dc7fb4f4e113` | `1bb3a00ce219` | commit | sp1-gpu-sys: Metal build plumbing (H0) |
| 4 | `44dd83971033` | `dab53ae12f28` | commit | sp1-gpu-sys: Metal build cache is never reused after a failed build (H0 fix round 1) |
| 5 | `a01ef7b0ed3d` | `0547746b6392` | merge | Merge H0: Metal build plumbing for sp1-gpu-sys (metallib build, cache, backend cfg, env... |
| 6 | `21bb996a1247` | `5d3ec1f5bcbd` | commit | sp1-gpu-sys: Metal streams, events and host callbacks (H1b) |
| 7 | `e52e81aeef39` | `f71bdaa5e7b9` | commit | sp1-gpu-sys: Metal streams fix round 1 (H1b) |
| 8 | `16da5010e123` | `aba80b92746e` | commit | sp1-gpu-sys: Metal streams fix round 2 (H1b) |
| 9 | `914190a9862c` | `e1ec2a3db894` | commit | sp1-gpu-sys: Metal streams fix round 4 (H1b) |
| 10 | `b6af250bdbe6` | `95bf971a0d5d` | commit | sp1-gpu-sys: Metal PSO cache, prewarm, offline archive loader, device info and entry-po... |
| 11 | `2579fee6c4db` | `b2879504596f` | merge | Merge H1d: Metal PSO cache, prewarm, offline archive loader, device info, status static... |
| 12 | `b4a39b6a1df9` | `a82abdb97a1e` | commit | sp1-gpu-sys: Metal caching allocator, address map and working-set budget (H1a) |
| 13 | `55a3a709a797` | `e99ddb8122f1` | commit | sp1-gpu-sys: Metal allocator review fixes (H1a fix round 1) |
| 14 | `703840c806f9` | `6b8b1d15bfb9` | merge | Merge H1a: Metal caching allocator, address map and working-set budget for sp1-gpu-sys |
| 15 | `510b5ef578f7` | `9536c6892ae6` | commit | sp1-gpu-sys: one Metal device singleton after the H1a merge |
| 16 | `7862dc2dd885` | `5db29d49b7c5` | commit | sp1-gpu-sys: Metal getter table, generator and ABI coverage audit (H2) |
| 17 | `d28e99043b64` | `e5729f95009f` | commit | sp1-gpu-sys: H2 fix round 1 - Cargo-resolved server path, annotation checked against th... |
| 18 | `dba709bdc889` | `b5a33cc01427` | merge | Merge H2: Metal kernel getter table, generator and ABI coverage audit for sp1-gpu-sys |
| 19 | `71c0e5fcbd4a` | `e696a7284fe6` | commit | sp1-gpu: explicit Metal arm at every backend comparison (H3) |
| 20 | `03ebae8833a0` | `b39dde9b5854` | merge | Merge H3: explicit Metal arm at every backend comparison, with policy-arms grep gate |
| 21 | `865a612e8e34` | `ece997d26362` | commit | sp1-gpu-sys: Metal KoalaBear and degree-4 extension headers with p3 conformance (F1) |
| 22 | `85ab1a2cca52` | `702a9509774d` | commit | docs/metal-port: F1 item note (KoalaBear headers, gates, PARITY rows) |
| 23 | `6f8950ecef34` | `fa52a4b52935` | merge | Merge F1: Metal KoalaBear and degree-4 extension headers with p3 conformance tests |
| 24 | `dc0ad43192d3` | `ca651e99b408` | commit | sp1-gpu: Metal CUDA-to-MSL compat header and translation checklist (F3) |
| 25 | `54aa93796d42` | `dfa807ad1be9` | merge | Merge F3: Metal CUDA-to-MSL compat header and translation checklist |
| 26 | `c15cae37e3da` | `0ec627a8cb67` | commit | sp1-gpu: Metal gate tooling (metal_audit, emit_ir, ir_scan, run_stress, metal_aot skele... |
| 27 | `3b8d5db75a51` | `8ec0b97b2183` | merge | Merge T1: Metal gate tooling (metal_audit, emit_ir, ir_scan, run_stress, metal_aot skel... |
| 28 | `619f09b47737` | `2efcdf9b03ee` | commit | sp1-gpu: C1 fork build checks for Linux and Windows (runbook, Mac preflight) |
| 29 | `56cc05170fc8` | `8795483e6037` | commit | sp1-gpu: C1 preflight audit fails closed (review r1) |
| 30 | `9e5c33cf894b` | `1464878b0bb7` | commit | docs/metal-port: C1 note, review round 1 |
| 31 | `1e9c68dde22d` | `f2ff456bccef` | merge | Merge C1: fork build checks for Linux and Windows (runbook, Mac preflight audit) |
| 32 | `4f215d016d39` | `fd4399db4e48` | commit | sp1-gpu-sys: Metal septic extension/curve and BN254 Fr headers with conformance tests (F2) |
| 33 | `d43fa0929ada` | `abcea4e79677` | commit | sp1-gpu-sys: F2 fix round 1 - no private arrays in the field headers' AIR |
| 34 | `2bbe6880c694` | `f11a00d1b576` | merge | Merge F2: BN254 Fr and septic extension Metal field headers with conformance tests |
| 35 | `d72632868364` | `7cc53fb91d76` | commit | sp1-gpu-sys: Metal residency layer: residency set, heap fallback, debug pointer check (... |
| 36 | `ceac01c34e79` | `dbab4ac355b6` | commit | sp1-gpu-sys: H1e fix round 1: heap-mode budget, encoder declarations, lock-free commit ... |
| 37 | `3846969f33ba` | `812976cb0b8f` | merge | Merge H1e: Metal residency layer (residency set, heap fallback, debug pointer check) |
| 38 | `fb91c426cdb8` | `a950657e13d5` | commit | sp1-gpu: T4 RISC0_METAL_MAX_WORKING_SET_BYTES alias for the Metal budget; SP1 gpu-run c... |
| 39 | `66de63cb8bf7` | `01025315ef23` | commit | docs/metal-port: T4 note, C1 preflight audit result |
| 40 | `32c75b77a380` | `4a6c326d34c6` | merge | Merge T4: RISC0_METAL_MAX_WORKING_SET_BYTES budget alias, SP1 gpu-run classes and memgu... |
| 41 | `f51ab037efee` | `253f0eac2bbc` | commit | sp1-gpu: Metal sizing tier table, clean 16 GB refusal and lazy shrink/wrap trace buffer... |
| 42 | `6bb8ecf6adbd` | `b5e90a88f078` | commit | docs/metal-port: V1′ note, C1 preflight result |
| 43 | `1848b3d5e61b` | `b20d940262d5` | commit | sp1-gpu: Metal host-memory figure for the final wrap's choices, review round 1 (V1′) |
| 44 | `16fd6b3ddc1f` | `f838b492aff7` | commit | docs/metal-port: V1′ note, review round 1 |
| 45 | `5a12f99e0fba` | `1f342f01a514` | commit | sp1-gpu: Metal tier sets the core record gate; footprint-term test, review round 2 (V1′) |
| 46 | `76b7659ab3b3` | `a8ac1a8ea2fa` | commit | docs/metal-port: V1′ note, review round 2 preflight |
| 47 | `0ffb9e3feabf` | `52e168b9b7de` | merge | Merge V1′: Metal sizing tier table, clean 16 GB refusal, lazy shrink/wrap trace buffers... |
| 48 | `a38e4d295cb9` | `749c72a015aa` | commit | sp1-gpu: metal_sizing children also clear RISC0_METAL_MAX_WORKING_SET_BYTES (V1′ merge ... |
| 49 | `ecb87baa27dd` | `fc06670176c1` | commit | docs/metal-port: Wave 1 gate (verdict FAIL), PARITY.md, W1 baselines, PLAN errata after... |
| 50 | `fdd1655c3c21` | `4f712c185a9f` | commit | sp1-gpu: Metal tracegen gate for the Global and recursion chips (G0) |
| 51 | `197210d3b9e9` | `711bed2be539` | merge | Merge G0: Metal tracegen gate keeps Global and recursion chips on host tracegen unless ... |
| 52 | `9a32625a7170` | `a684f4d57ee3` | merge | Merge zkminer/metal into sp1metal/H1b (H1b integration with H1a, H1d, H1e) |
| 53 | `2a9b468072e2` | `73784768406e` | commit | sp1-gpu-sys: Metal streams wired into the allocator and residency layer (H1b fix round 5) |
| 54 | `b336d57a89ef` | `ed3549975c86` | merge | Merge H1b: Metal streams, events and host callbacks wired into the allocator and reside... |
| 55 | `27a2ea9e5ec3` | `2478013b428a` | commit | sp1-gpu-sys: Metal kernel launches, copies, fills and device synchronize (H1c) |
| 56 | `c5ae65d595da` | `9e4fd726a207` | commit | sp1-gpu-sys: Metal H1c fix round 1: exact host-wait counts, idle-readback faults, launc... |
| 57 | `d8278cf65888` | `97e80557d940` | merge | Merge H1c: Metal kernel launches, copies, fills and device synchronize |
| 58 | `7c0b69b2378c` | `e0aa20f4abe4` | commit | sp1-gpu-sys: Metal NTT and the DFT entry points (X3) |
| 59 | `c35b7ac7237e` | `9082878eb3d2` | merge | Merge X3: Metal NTT (coset DFT/LDE) kernels, twiddle tables and DFT entry points in sp1... |
| 60 | `c833402234f3` | `12c3c7727a61` | commit | sp1-gpu-sys: Metal Poseidon2 KoalaBear-16 permutation and Merkle kernels (X1) |
| 61 | `23058199799f` | `8a1fe68c82f9` | commit | sp1-gpu-sys: X1 kernels pass the static Metal gates |
| 62 | `941cd7e75e95` | `0423d8701a3e` | commit | X1: KoalaBear Merkle prover test against the CPU tree, item note |
| 63 | `9e6c75c347bf` | `f4b4bd09ea91` | merge | Merge X1: Metal Poseidon2 KoalaBear-16 permutation and Merkle kernels in sp1-gpu-sys |
| 64 | `82ca6de1b877` | `401a07daa0bd` | commit | sp1-gpu-sys: Metal basic kernels: add, transpose, sum/dot/reduce, MLE fold/eq/fix-last-... |
| 65 | `fd581ca59b7e` | `661a351f8e1a` | merge | Merge K1: Metal basic kernels (add, transpose, sum/dot/reduce, MLE fold/eq/fix-last-var... |
| 66 | `da3d80af4092` | `312e5cbf33f7` | commit | sp1-gpu: T3 status runner for the sp1-gpu crate tests on Metal |
| 67 | `e9aa26433581` | `338f9059f048` | commit | sp1-gpu: T3 declares the Metal layout probes in sys; H2 test_cut keeps files with a cfg... |
| 68 | `c8e5d6288102` | `2165dcdc80f9` | commit | docs/metal-port: T3-status.md, the first per-test status of the sp1-gpu crate tests on ... |
| 69 | `a88db74e205e` | `d010eb2c41f1` | commit | docs/metal-port: T3 note |
| 70 | `27e8a5437354` | `c4687b86cb26` | merge | Merge T3: sp1-gpu crate tests build and run on Metal with a per-test status list (layou... |
| 71 | `91499a93c4f8` | `a6299b00b67e` | commit | sp1-gpu-sys: regenerate the Metal kernel table after the T3 merge |
| 72 | `43a52b30f753` | `f02af913b9bd` | commit | X2: Metal Poseidon2 BN254-3 Merkle kernels, PoW grind kernels, deterministic-grind test... |
| 73 | `3ca3663a5f44` | `cb85f8a074a6` | commit | X2: item note, clippy fixes in the grind test |
| 74 | `86bb56d44241` | `e61df71f833b` | merge | Merge X2: Metal Poseidon2 BN254-3 Merkle kernels, PoW grind kernels and deterministic-g... |
| 75 | `9a4663586792` | `33c55999f408` | commit | sp1-gpu-sys: live getter count is 177 after the X2 merge |
| 76 | `e7684ded35b3` | `a7aef2571db6` | commit | X4: Merkle tree host orchestration on Metal, query openings checked against the CPU and... |
| 77 | `0385ab409614` | `653b55b07b11` | merge | Merge X4: Metal Merkle tree host orchestration (fitted launch shapes, height-0 and end_... |
| 78 | `6160b5e9cb4e` | `dff24f5e4171` | commit | X5: Metal device challengers (KoalaBear duplex, MultiField32 BN254, warp duplex) and tr... |
| 79 | `ffecbf352086` | `b137fafdafcb` | commit | X5: fix round 1 - shared challenger API, single-site live round helper, backend-neutral... |
| 80 | `b5c4267823be` | `4ad413365cfa` | merge | Merge X5: Metal device challengers (KoalaBear duplex, MultiField32 BN254, warp duplex) ... |
| 81 | `342a54e65135` | `28df5899d718` | commit | T2′: recording-challenger transcript harness, fib and zkop-mix shard fixtures, CPU-vs-C... |
| 82 | `13cde2abbddd` | `913da88c3dc0` | commit | T2′: enable the deterministic-grind feature from t2p.sh, not from a manifest (C1 featur... |
| 83 | `74a5e4bd368a` | `b8625be3d371` | commit | docs/metal-port: T2′ note, C1 preflight result |
| 84 | `8c9f6297133b` | `a94fbd6780d2` | commit | T2′: fix round 1 - full verify_shard first, shape-rejected proofs get a report, shape c... |
| 85 | `73f9a3a2cd59` | `c97ade27c16c` | commit | docs/metal-port: T2′ note, fix round 1 |
| 86 | `1c4dd96bf8ee` | `e958fee03c35` | commit | T2′: fix round 2 - Metal runs must verify, Verdict and FRI controls, dirty marker |
| 87 | `b0428afa4076` | `30bee48571d8` | commit | docs/metal-port: T2′ note, fix round 2 |
| 88 | `726d0fe9ed33` | `74ea1c19108f` | merge | Merge T2′: recording-challenger transcript harness (CPU vs Metal first-divergence repor... |
| 89 | `fd342fbf3c66` | `5cc4804876ce` | commit | docs/metal-port: W1b gate - PARITY rows of the W1b items, T3 status rerun |
| 90 | `f300eedf81de` | `a51938d8d344` | commit | docs/metal-port: W1b gate - errata after Wave 1b, Wave 1 baselines |
| 91 | `fa5bb53b6b9c` | `f7a1068ab8bf` | commit | I2a: Metal LogUp-GKR circuit generation kernels (populate, transitions, extract, first-... |
| 92 | `d02d638a2462` | `0a85b5dbfccd` | merge | Merge I2a: Metal LogUp-GKR circuit generation kernels (populate, transitions, extract, ... |
| 93 | `6ad3f7d0f223` | `bd07ef65a63c` | commit | sp1-gpu metal: I4a jagged sumcheck and hadamard sumcheck kernels (11 getters) |
| 94 | `8cd36f25c80c` | `795c643ca80b` | commit | sp1-gpu metal: I4a fixture-scale stage test and item note |
| 95 | `7b5bc230a259` | `9d9e99d8a570` | merge | Merge I4a: Metal jagged sumcheck and hadamard sumcheck kernels (11 getters), BytesPtrPr... |
| 96 | `d2b681e4049f` | `fb743be2a2b9` | commit | metal: I3a zerocheck aux kernels (pad/adj, geq, GKR sweeps, aggregate, column tile, jag... |
| 97 | `267aa802f9c9` | `d0db03e94f5c` | merge | Merge I3a: Metal zerocheck aux kernels (pad/adj, geq corrections, GKR sweeps, aggregate... |
| 98 | `6c46d22ea5fb` | `ad8454f6b5f4` | commit | I1: jagged stacking kernels on Metal, X1 stress family, T2' commit-stage acceptance |
| 99 | `d4f1cd9b40da` | `d187d6a21b4e` | commit | I1: count_and_add histogram as a u32 array with compat atomics (metal_audit sizes it) |
| 100 | `717841f1319b` | `bb8ce82aa755` | commit | I1: clippy fixes in the new tests (eprintln in merkle_tree, no identity into) |
| 101 | `e5ebf95f6d46` | `23b4bdc928bd` | commit | docs/metal-port: I1 note (commit stage, gates, numbers, PARITY rows, hand-offs) |
| 102 | `22a4cd95b7df` | `1dee0500eeab` | merge | Merge I1: Metal commit stage (5 jagged stacking kernels, x1 stress family, T2' commit-s... |
| 103 | `3ca2577c86aa` | `128802347db3` | commit | I2b: Metal LogUp-GKR sumcheck round kernels on host rounds (fix-and-sum, sum-as-poly, t... |
| 104 | `96c7cf4d98a3` | `b7c5a0640789` | merge | Merge I2b: Metal LogUp-GKR sumcheck round kernels on host rounds (fix-and-sum, sum-as-p... |
| 105 | `cf089f7f19fd` | `c4ac11971167` | commit | I2c: Metal LogUp-GKR device rounds (last-threadgroup finalize, warp duplex challenger),... |
| 106 | `a961f1331453` | `9cb41862d4da` | commit | I2c fix round 1: split host/device-round fix-and-sum kernels; finalize hardening |
| 107 | `0ec58abc94c1` | `2aca74018c27` | commit | I3b: Metal zerocheck DAG-bytecode interpreter (sequential and bivariate, tiers 32/64/128) |
| 108 | `f0262cae23c3` | `6da43069e0f5` | commit | I3b: zerocheck SP1_METAL_PROFILE stage, per-tier timing test |
| 109 | `6377c7a419c8` | `d5428557881f` | commit | docs/metal-port: I3b note (interpreter port, gates, numbers, PARITY rows, hand-offs) |
| 110 | `992d205a61a4` | `8746a03bc27c` | merge | Merge zkminer/metal (I1, I2b) into sp1metal/I3b |
| 111 | `07cce81fe45e` | `6a25f69cc185` | commit | I3b fix round 1: kernel-only tier timings, BIV_G warn once, note corrections |
| 112 | `1dd7bdc930b3` | `10b1b4fb8bd2` | merge | Merge I3b: Metal zerocheck DAG-bytecode interpreter (sequential and bivariate, tiers 32... |
| 113 | `fcf688142d7d` | `72d1c2b0309d` | merge | Merge zkminer/metal (I3b) into sp1metal/I2c; kernel table regenerated |
| 114 | `c673d71e75d1` | `1de5fd192574` | commit | I2c fix round 1: note gates after the I3b merge |
| 115 | `6050d9b1778b` | `c4ba01aab553` | merge | Merge I2c: Metal LogUp-GKR device rounds (last-threadgroup finalize, warp duplex challe... |
| 116 | `9979a6d07f0c` | `259c05b77f67` | commit | sp1-gpu metal: I4b jagged eval kernels (branching program, cached BP sumcheck, fold met... |
| 117 | `91836dbd03d9` | `83c30c82b7f4` | commit | sp1-gpu metal: I4b G-IR fixes: flat threadgroup matrices, MultiField32 kernels in their... |
| 118 | `dd1a3ec19720` | `113d3c585674` | commit | sp1-gpu metal: I4b layer-matrix helpers build their results after every sum (auto-O0 ti... |
| 119 | `20d190c8c4bd` | `1bc052a64845` | commit | sp1-gpu metal: I4b fold-metadata tg annotation is the pipeline's 2064 bytes; eprintln i... |
| 120 | `12efe1bd24fb` | `4e2d34f26d7b` | commit | docs/metal-port: I4b item note (ported sources, gates, numbers, PARITY rows, hand-offs) |
| 121 | `6a728410393a` | `faf087d7fc80` | merge | Merge zkminer/metal (I1, I2b, I3a, I3b) into sp1metal/I4b |
| 122 | `ea85603feaa0` | `f771bc4dece7` | commit | I4b fix round 1: null for empty rho points on Metal (G-VAL on all paths), jagged_eval p... |
| 123 | `1026180417db` | `00ed3364b997` | merge | Merge I4b: Metal jagged assist sumcheck and fold-metadata kernels with decoupled look-b... |
| 124 | `f21918610da2` | `1c800e4478fc` | commit | docs/metal-port: I3d note (zerocheck per-chip AOT specialisation experiment: NO-GO by m... |
| 125 | `eed4d928c527` | `bc7553969b9f` | merge | Merge I3d: zerocheck per-chip AOT specialisation experiment note (NO-GO by measurement;... |
| 126 | `a0e6274cb67b` | `601d4972200a` | commit | I5: Metal basefold batching and folding kernels (batch, batch_flattened, transpose_even... |
| 127 | `79ab47357220` | `f3a47892af79` | commit | I5: basefold PCS stage oracle on Metal (CPU vs Metal, deterministic-grind byte-equal), ... |
| 128 | `8c386d853271` | `4b97e6cac9f7` | commit | I5: null point pointer for dimension-0 partial_lagrange on Metal (G-VAL of the whole sh... |
| 129 | `bf2adce7082b` | `eda7758bfb8f` | commit | I5: fmt of the stage test; eprintln in the encoder bench test (workspace clippy disallo... |
| 130 | `eccd4fdd9943` | `391dc063da55` | commit | docs/metal-port: I5 item note (basefold kernels, PCS stage oracle, T2' byte-equal shard... |
| 131 | `91e9703426eb` | `3cf6a2d16256` | merge | Merge I5: Metal basefold batching/folding kernels, PCS stage oracle, T2' byte-equal sha... |
| 132 | `119b4608df79` | `b7176e5b55ac` | commit | I6: Metal shard prover phases (time, GPU-resident peak, profile stage), E-W1b-10 pinned... |
| 133 | `2e143f8a0598` | `70f555b6316b` | commit | I6: pinned trace buffer high water split into host traces and staged inputs |
| 134 | `698d2760e7ce` | `3a239feda800` | commit | I6: T2' refusal test reads the allocator inside the task scope |
| 135 | `f4cdf70126c7` | `bb3ffde7b20d` | commit | docs/metal-port: I6 item note and BASELINES-SP1 W2 I6 section (byte-equal 20/20 both fi... |
| 136 | `92e6b0c70651` | `2818cf75cc17` | merge | Merge I6: Metal core shard prover end to end (phase record, E-W1b-10 pinned buffer boun... |
| 137 | `b0956ea78e98` | `9636d4541cee` | commit | docs/metal-port: W2->W3 gate (PASS): Errata after Wave 2, BASELINES Wave 2, PARITY W2 r... |
| 138 | `5c5f3cf8d157` | `df257aa0a712` | commit | H1f: re-attribute the zerocheck first-use cost to GPU idle power state; Metal warm-up i... |
| 139 | `566710c9a930` | `09c0268f776c` | merge | Merge H1f: zerocheck first-use cost re-attributed to GPU idle power state; Metal warm-u... |
| 140 | `70141d9bd754` | `e43a73da7506` | commit | tools/metal: T1b - fold scalarised one-element arrays in scan-metallib, prune stale com... |
| 141 | `750fcd1542f1` | `d0b04261eaea` | merge | Merge T1b: G-IR tooling follow-ups (scalarised one-element array fold in scan-metallib,... |
| 142 | `2193ee0b339a` | `d21484731459` | commit | V0: macOS server build and protocol (S1 S2 S3 S5 S6, sp1-gpu-server-metal) |
| 143 | `926de2a0e66c` | `bd58573e0901` | commit | V0 fix round 1: trace buffer high water in the server, memguard attribution |
| 144 | `e59da461fa76` | `7ca48ed872a4` | merge | Merge V0: Metal sp1-gpu-server (named per backend, capabilities, CUDA_VISIBLE_DEVICES h... |
| 145 | `0a74cb35c0d2` | `d9c2f1f1a1dc` | commit | V2: Metal bring-up hybrid (Metal core, CPU compress/shrink/wrap, gnark CPU Groth16), S9... |
| 146 | `a35268bee1ba` | `9753d9392808` | commit | V2 fix round 1: Mach available figure, metal_sizing test, native gating, hybrid parity |
| 147 | `6ab801f97602` | `9c79762f4150` | merge | Merge V2: Metal bring-up hybrid (Metal core, CPU compress/shrink/wrap, gnark CPU Groth1... |
| 148 | `28b6cc4def11` | `a313ec5f33d9` | commit | V3: Metal core trace buffers sized for the worst padded shard, device dense bound check... |
| 149 | `0098dd313738` | `e36f6f343c51` | commit | V3: one trace buffer on the 32-48 GB Metal tier (measured: no speedup from a second wit... |
| 150 | `ba43a9dbbfdd` | `89ee1efc61f4` | commit | V3: item note, PARITY V3 rows, BASELINES W3 V3 (memory per tier, 2^28 shard, trace buff... |
| 151 | `1c41d0b3e242` | `aa99ea64e679` | commit | V6: Groth16 warm-up on Mac, Metal pools released before gnark, CPU helper vs in-process... |
| 152 | `7e41192e516e` | `8014f5b27b4b` | merge | Merge V6: Groth16 warm-up on Mac, Metal pools released before gnark, CPU helper vs in-p... |
| 153 | `e085311da668` | `302adcbe2dae` | merge | Merge zkminer/metal (V6) into sp1metal/V3 |
| 154 | `ccc848f0fd90` | `922afad7a60f` | commit | V3 fix round 1: trace buffer length bound for any stacking unit, margin derivation corr... |
| 155 | `6de41a101044` | `95464614d126` | merge | Merge V3: per-tier Metal memory, trace buffer length bound for any stacking unit, 2^28 ... |
| 156 | `c820a0726106` | `f577f25ebd28` | commit | V4: compress on Metal - T2' on the recursion machine, det byte-equal lift and compresse... |
| 157 | `a800577f76c5` | `267ba0c98a1b` | commit | V4 note: C1 preflight result |
| 158 | `90504778cb53` | `d5b916064c13` | merge | Merge V4: compress (recursion machine) on Metal, lift/compress T2' conformance tests an... |
| 159 | `d1345877342e` | `d43e6fed21b0` | commit | V5: shrink and wrap on Metal: T2' shrink, wrap (MultiField32 recording challenger) and ... |
| 160 | `dc00b0b14e0e` | `7cb8686856f7` | commit | V5: item note and BASELINES W3 V5 section |
| 161 | `94793cf796e6` | `0819b9073bc4` | commit | V5 fix round 1: free the provers' idle pinned trace buffers before gnark, G-MEM breakdo... |
| 162 | `03786f479eba` | `5c21f2de568e` | commit | V5 fix round 2: flat server memory across Groth16 proofs, compress pools released befor... |
| 163 | `9da4c4f7961c` | `6bc9e8342f24` | commit | V5 fix round 2: c1-preflight result in the item note |
| 164 | `d142ea68b39a` | `af6ee639519c` | commit | W3 gate: errata after Wave 3, PARITY W3 rows, BASELINES Wave 3 and E2E, T3 status from ... |
| 165 | `1ada9b51ba58` | `e108ec60857d` | merge | Merge zkminer/metal (W3 gate docs) into sp1metal/V5 |
| 166 | `b392e0b713c2` | `7b8519024b5d` | commit | V5 fix round 4: H3 citations on the two V5 backend comparisons, restore.sh order checke... |
| 167 | `b171a1c77ee0` | `ab6db2c79050` | commit | V5 fix round 5: MallocLargeCache=0 only on the 24 GB tier, kept-key wrap det-checked, r... |
| 168 | `dadba5a92989` | `c93aabb51d12` | commit | V5 fix round 6: MallocLargeCache=0 on every Metal tier again, no budget read before main |
| 169 | `05dee0086196` | `762f3ec08b20` | merge | Merge V5: shrink-wrap and Groth16 on Metal, idle trace buffers freed before gnark, flat... |
| 170 | `de6511014c7a` | `a2679f0c860a` | commit | SEC1: security review of the Metal port, four fixes with tests |
| 171 | `651af424b0ec` | `bbfa506a0485` | merge | Merge SEC1: security review of the Metal port, four fixes with tests |
| 172 | `771004f6fe9d` | `771a439f3cbf` | commit | V7: unit test for the idle trace buffer release (only idle buffers of live pools, each ... |
| 173 | `6e769c5bbaa8` | `411e65e77ae4` | commit | V7: review note (V0-V6 correctness review, C1 preflight rerun, Linux cross checks incl.... |
| 174 | `47d2051a43b6` | `683f640bff45` | merge | Merge V7: V0-V6 correctness review note and unit test for idle trace buffer release |
| 175 | `5066bc42d036` | `427adca58f68` | commit | V8: worker-style zkop-mix benchmark on Metal, per-proof host waits, E2E baselines at 24... |
| 176 | `c268e0b452b5` | `d5ac40630955` | merge | Merge V8: worker-style zkop-mix benchmark on Metal, per-proof host waits, E2E baselines... |
| 177 | `6da29d44a7ed` | `5a7daeb6d8bf` | commit | W3b gate: errata after Wave 3b, PARITY rows for V5/V7/SEC1/V8, BASELINES W3b gate, T3 s... |
| 178 | `a2a2fab67c06` | `c69b40cfcaad` | commit | Z0: 2^28 tier fits this Mac's budget (4 GiB allocator cache cap, no persistent shrink/w... |
| 179 | `bf7fa259aa64` | `03fadf20b4b3` | merge | Merge Z0: 2^28 tier settings within this Mac's budget (4 GiB allocator cache cap) and S... |
| 180 | `1d1baac0b5d9` | `db163ca95be6` | commit | W4 gate: errata after Wave 4 (not passed: ZS3 unmerged, so tier choice, adaptation and ... |
| 181 | `c371a7e04abc` | `9ab64a16d3fa` | commit | W4b gate: errata after Wave 4, re-run (passed with open majors F1, G1; KS1 stays off) |
| 182 | `366b1e9aab65` | `fa6cb38b126b` | commit | SB1: warp challenger in registers + simd_shuffle, no SIMD-group barriers on Metal |
| 183 | `9e57e69c99b7` | `b2c5094b5cf5` | commit | SB1: lane-owned device reads in the warp challenger paths; R17b scan folds duplicate fr... |
| 184 | `cbeea9aab8a4` | `1031dcd5565e` | commit | SB1: ignored measurement test of the duplex batch replay kernel per mode |
| 185 | `849180bb97b8` | `4f279dbda102` | commit | SB1: item note and PARITY rows |
| 186 | `b9f67b43e899` | `4412db860372` | merge | Merge SB1: replace simdgroup_barrier threadgroup-memory ordering with threadgroup_barri... |
| 187 | `3ca3d7fa2e30` | `d5b42c4f5415` | commit | B0 WIP: BN254 headers from risc0, conformance tests, gnark reference tool |
| 188 | `45e881dc25da` | `29fb6ac6831d` | commit | B0 WIP: per-op pipelines (function constant), PSO timing |
| 189 | `e242ba2903f8` | `1d070560e6eb` | commit | B0 WIP: gated coverage TUs split per family; conformance TU outside the gate units |
| 190 | `83478dda84a1` | `9dd4f89cd48a` | commit | B0 WIP: BN254 headers free of ir_scan tier S at auto-O0 |
| 191 | `cd7d0fa8f492` | `a58921add787` | commit | B0 WIP: compile-time variant selection by specialisation (scan-metallib clean at auto-O0) |
| 192 | `aa804aec3028` | `cbd651c91336` | commit | B0: BN254 Fq/Fq2 and G1/G2 MSL headers from risc0 (gnark layout), Fr bridged to F2 |
| 193 | `623c11f76b68` | `338d8a984295` | merge | Merge B0: BN254 Fq/Fq2 and G1/G2 MSL headers from risc0 (gnark layout), Fr bridged to F2 |
| 194 | `9dac7cf56358` | `16250abd20ad` | commit | B3 WIP: Metal computeH (gnark's H over risc0's Metal NTT) with gnark reference cases |
| 195 | `110f9da9b18c` | `5a3032dbf8be` | commit | B3 WIP: g16h stress family, SP1 wrap-circuit reference tool |
| 196 | `9efe4cdb485c` | `3995e12f20b4` | commit | B3: gnark's Groth16 computeH on Metal over risc0's Metal NTT |
| 197 | `766bc437267b` | `2174c00055a4` | merge | Merge B3: gnark's Groth16 computeH on Metal over risc0's Metal NTT |
| 198 | `ebb6a1090b5e` | `f13779043e8f` | commit | B1: R1CS witness solve on Metal (sp1_r1cs_solver_*), equal to gnark's Solve |
| 199 | `b607a9038b51` | `1b739966f76d` | merge | Merge B1: R1CS witness solve on Metal (sp1_r1cs_solver_*), equal to gnark's Solve |
| 200 | `b8ae7f07e7d4` | `55f36ddb4d90` | commit | B2 WIP: Metal BN254 G1/G2 MSM from risc0's tuned kernels, host driver, gnark tests |
| 201 | `3212aa404686` | `ab45d05eaae8` | commit | B2 WIP: split MSM TUs for G-IR, one add site in mul_var/segment reduce, stress test |
| 202 | `f0f7ba64a9b4` | `3c70493d17f6` | commit | B2 WIP: MSM point TUs always_inline in every setting (auto-Oz stress found the R17 defe... |
| 203 | `eda9f9c1d748` | `dc44f5518d8d` | commit | B2 WIP: one point-addition site in segment and window reductions (cold PSO, -O0 IR size) |
| 204 | `02c75edc94d5` | `06c70c679661` | commit | B2 WIP: MSM kernels outside the always_inline region (lib-O0), gnark timing |
| 205 | `337b924def25` | `d8a280265816` | commit | B2: Metal BN254 G1/G2 MSM (risc0 tuned kernels), gnark-equal on real pk slices; item note |
| 206 | `b2e7fadc12ed` | `8dbe7ce8a994` | merge | Merge B2: Metal BN254 G1/G2 MSM (risc0 tuned kernels), gnark-equal on real pk slices |
| 207 | `9a1a8f77cab2` | `676620b48ddf` | commit | B4: Groth16 proof assembly on the Metal entry points, byte-equal to CPU gnark with fixe... |
| 208 | `8e6a4d1ac10f` | `cda26ff34abd` | merge | Merge B4: Groth16 proof assembly on the Metal entry points (gnark-ffi Go path), byte-eq... |
| 209 | `3832af39ccfe` | `f0363f860928` | commit | B5: Metal GPU Groth16 as the default (gnark GPU prover on the Metal hooks in the Groth1... |
| 210 | `e9f528053942` | `1f7a3cf2d15f` | commit | B5 fix round 1: lifetime-max memory figures, 24 GB tier stays on CPU Groth16, helper bu... |
| 211 | `27bdb4aa2d62` | `34d3e44107ed` | commit | B5 fix round 2: helper returns freed Go heap before the MSMs, peak GPU-resident logged,... |
| 212 | `6c3278c1f51f` | `9dca754972c7` | merge | Merge B5: Metal GPU Groth16 as the default on the 32 GB+ tiers (gnark GPU prover on the... |
| 213 | `6a044d7274e9` | `ccc578c0bda9` | commit | B6: Groth16 bench and memory (Metal vs CPU gnark, cold/warm, 2^28 and 16 GiB budgets, 2... |
| 214 | `59a4701753ff` | `f0d4592c5257` | merge | Merge B6: Groth16 bench and memory (Metal vs CPU gnark, determinism, G-BUD, worker-path... |
| 215 | `4e7fcea19728` | `e96455f4dc72` | commit | W5 gate: PLAN errata after Wave 5, PARITY W5 rows, BASELINES gate re-run and SB1 cost, ... |
| 216 | `d526aa0a09bf` | `4a2025a07d45` | commit | O1: Metal profiling tooling (SP1_GPU_KERNEL_PROFILE, SP1_METAL_TIMELINE) and ranked W6 ... |
| 217 | `d303cdfec22b` | `fc9c5c2d5751` | commit | G16: Metal Groth16 helper latency: proving key read after the solve, in parallel; GPU s... |
| 218 | `90238ca7c9a9` | `0f5cd4c4ccd6` | commit | G16: log the R1CS re-read of the GPU helper's CPU fallback |
| 219 | `bacc374911a9` | `48c934400fd3` | commit | G16: item note, PARITY G16 rows, BASELINES Groth16 after G16 |
| 220 | `b4039facbce2` | `0fc4ba1d29d4` | merge | Merge G16: Metal Groth16 helper latency (proving key read after the solve in parallel, ... |
| 221 | `be1757842c03` | `7693c5c5676e` | merge | Merge branch 'zkminer/metal' into sp1metal/O1 (G16) |
| 222 | `0b7d822d83ec` | `0069b9eb520e` | commit | O1 fix round 1: per-shard profile stage (E-W2-4), sample-buffer accounting, uncounted w... |
| 223 | `e0b4f5c3d21d` | `69996e35c022` | commit | O1 fix round 1: enter the shard task on the permit thread; timeline.py names the overla... |
| 224 | `5175edfe16c4` | `ec6afe826649` | commit | O1 fix round 1: note, LEADS (overlap split by shard task, provisional labels), PARITY rows |
| 225 | `8fe528111641` | `f168bda3163f` | merge | Merge O1: Metal profiling tooling (SP1_GPU_KERNEL_PROFILE per-kernel GPU time, SP1_META... |
| 226 | `4b48b473348d` | `61ee96f08bac` | commit | O4: faster commit kernels on Metal (Poseidon2 KB16 permutation, NTT first-pass twiddles... |
| 227 | `9686403d9383` | `39f9b41d7483` | commit | O4: item note (A/B -5.1 % at 2^28, -6.1 % at 16 GiB; gates; per-kernel bandwidth) |
| 228 | `baac0f4d018a` | `5e7415a074e5` | merge | Merge O4: faster Metal commit kernels (Poseidon2 KB16 permutation, NTT first-pass twidd... |
| 229 | `562a8fbc9f37` | `080e637919b5` | commit | O6: FRI codeword fold on the device on Metal (p3 fold_even_odd kernel) instead of re-en... |
| 230 | `becbe6cd5b06` | `057f4121b263` | commit | O6: item note (byte-equal; A/B +0.04 % at 2^28, -0.33 % at 16 GiB: below noise; drop_ld... |
| 231 | `9801cdbc6a40` | `5f74fdfbbeee` | commit | O11: commitment-only preprocessed cache entries on Metal (SP1_METAL_PREP_CACHE_COMMIT_O... |
| 232 | `bd85c58c37c0` | `777a98d59307` | commit | O11: item note (lift breakdown, A/B, gates, owner decisions) |
| 233 | `8cf587e605eb` | `1568cf427d7f` | merge | Merge O11: commitment-only preprocessed cache entries on Metal (SP1_METAL_PREP_CACHE_CO... |
| 234 | `65228c07e059` | `34936d3762e3` | merge | Merge zkminer/metal (O11) into sp1metal/O6 |
| 235 | `dce0e652f0ce` | `50ee8459d99d` | commit | O6 fix round 1 (wip): evaluate dropped codewords' query windows from the coefficients o... |
| 236 | `4393809218bc` | `1fc54d621cfb` | commit | O2: LogUp-GKR device rounds by default on the M5 family (host rounds elsewhere, SP1_MET... |
| 237 | `0d89daf0c462` | `8e2b1188fdf8` | commit | O2: test that the deferred Merkle calls match the immediate ones |
| 238 | `91ff86ab34ec` | `00d4399d9563` | commit | O2: factor the FRI commit-phase leaves type (clippy) |
| 239 | `a3e83fd6d4f5` | `8846c5038c1d` | commit | O2: item note, PARITY rows and BASELINES section (A/B -6.99 % at 2^28, -9.73 % at 16 GiB) |
| 240 | `676500c972d9` | `0b210c1b609e` | merge | Merge zkminer/metal (O4) into sp1metal/O2 |
| 241 | `1fa647e4a869` | `fd7cb44d825a` | commit | O2 fix round 1: drop the new clippy allow (QueryOpenings alias), keep Ultra (two-die) G... |
| 242 | `d5ac1a32b0c0` | `ee2bec09a17e` | commit | O2 fix round 1: note, BASELINES and PARITY rows re-measured on the new tip (A/B vs baac... |
| 243 | `1cd2a607dd6f` | `ea98cf9cc813` | merge | Merge zkminer/metal (O11) into sp1metal/O2 |
| 244 | `49f629fac81d` | `d5b1ac267e30` | commit | O2 fix round 1: A/B and det checks against the O11 tip 8cf587e60 (-6.62 % at 2^28, -10.... |
| 245 | `7d2ea597699e` | `3e92b3e7e4cb` | merge | Merge O2: fewer host waits on Metal (deferred Merkle/FRI commit readbacks, batched base... |
| 246 | `5040050f5cd3` | `b1e195c8baa3` | merge | Merge zkminer/metal (O2) into sp1metal/O6 |
| 247 | `1445449ef890` | `49e58e9d5898` | commit | O6 fix round 1: query windows of dropped codewords in O2's batched openings |
| 248 | `57661a56efe4` | `13b55bfc5a46` | commit | O6 fix round 1: fold the coefficients into the windows' nodes (F = 4) before the window... |
| 249 | `34406906b03b` | `c9efab6dbe56` | commit | O6 fix round 1: window kernels' wrapper returns a tuple (the kernel table counts them l... |
| 250 | `d17858042f4d` | `c0a8513c19ce` | commit | O6 fix round 1: clippy (opening scope from the traces), policy-arm citation in the wind... |
| 251 | `fa88aafaf4ff` | `692a07407d14` | commit | O6 fix round 1: item note (A/B vs 7d2ea5976: -5.9 % at 2^28, -0.9 % at 16 GiB; byte-equ... |
| 252 | `b78ad89c2273` | `1d15b9211a0f` | merge | Merge O6: FRI fold-window commits on Metal (fri_window_partial/eval kernels replace the... |
| 253 | `c662a6ffe762` | `df75f7e7e88e` | commit | O7: Metal core/lift overlap: one more core worker behind a core-stage gate |
| 254 | `218fa381668d` | `a243f7300ff9` | commit | O7: core/lift overlap on by default only with the 2^28 (32-48 GB) settings |
| 255 | `3609b85612ee` | `a1e2123b4a53` | commit | O7: item note, PARITY row and BASELINES section (core/lift overlap A/B) |
| 256 | `d67ec92bc6b7` | `aafb9fed3bb2` | merge | Merge O7: Metal core/lift overlap (a second core worker behind a core-stage gate), on b... |
| 257 | `6d8d3460610e` | `21e199039b3c` | commit | W6 gate: PLAN errata after Wave 6, PARITY W6 rows, BASELINES Wave 6 gate, T3 status |
| 258 | `7a43b2818440` | `86a5c671fdd1` | commit | R1: Metal allocator arena for large blocks (residency-set churn at 2^28) |
| 259 | `6d903f649fab` | `6c0de745e7f8` | commit | R1: 512 MiB arena chunks, cap-bounded trim, stream-aware best fit |
| 260 | `473b49947f77` | `77725ac783c1` | commit | R1: the arena is on where the prover's worker builder asks for it |
| 261 | `d8c7c55b8491` | `1878d46ec432` | commit | R1: item note, PARITY rows, trace-replay tools |
| 262 | `abb344402507` | `0e9244a95f9b` | commit | R1 fix round 1: arena default off (P4 owner decision, SP1_METAL_POOL_ARENA=auto opt-in)... |
| 263 | `dee7bd8b4b6d` | `93fa937ad473` | merge | Merge R1: Metal allocator arena for large blocks (opt-in SP1_METAL_POOL_ARENA=auto, def... |
| 264 | `77c6ae84cafb` | `7d8aba830837` | commit | W6b gate: PLAN errata after Wave 6b, BASELINES Wave 6b gate, PARITY W6b rows, V8 idle knob |
| 265 | `e4951f9b14ac` | `5b80703a59f8` | commit | Metal: allocator arena on by default on 32 GB+ Macs (owner decision after W6b) |
| 266 | `99835cb2c7f6` | `1d8a26e2b030` | commit | PLAN: owner decision, 24 GB tier keeps arena/overlap/commit-only cache off |
| 267 | `2f1a27588b0a` | `df9739822ae9` | commit | Metal: LogUp-GKR device rounds by default on the M5 Max only (owner decision) |
| 268 | `0cb8a9a6b036` | `8ccee30420d6` | commit | Metal: ticketed look-back by default on the M5 Max only (owner decision) |
| 269 | `49edaa647afc` | `58b04b0bb77c` | commit | PLAN: owner decision, accept Groth16 at 5.25 s; no R1CS prestart |
| 270 | `4971c215788d` | `8d0f3bd18c97` | commit | PLAN: owner decision, 24 GB tier keeps CPU gnark for Groth16 |
| 271 | `9bd5c93f6549` | `8fc7f1013c31` | commit | PLAN: owner decision, O2 single_layer.rs refactor stays ungated |
| 272 | `acde45312d52` | `07317b85934b` | commit | PLAN: owner decision, idle server trims allocator memory (W7 item) |
| 273 | `f74d43eb03c5` | `28d0b7f5ecc8` | commit | IT1: idle server trims the Metal allocator's cached memory |
| 274 | `49f1ee5fd7b5` | `d7f0e51b6dd5` | commit | IT1: T2P_TRIM_BETWEEN=1 runs the idle trim between compressed repeats |
| 275 | `098e3ed54a44` | `bb9a4dc7828e` | commit | IT1: read the trimmed phys_footprint 1 s after the trim |
| 276 | `32fa6de02bfe` | `b8e8f3b5fa1f` | commit | IT1: item note |
| 277 | `921fe8f1d43f` | `64f54b146a56` | commit | LH1: Poseidon2 KB16 permutation and leaf hash, less ALU work (same words) |
| 278 | `91a4d3e648aa` | `d3884e498ba3` | commit | LH1: item note; drop a duplicated header comment |
| 279 | `96d2f582a85e` | `f612f85b03dc` | merge | Merge LH1: Poseidon2 KB16 permutation and leaf hash with less ALU work (same words); zk... |
| 280 | `4994466cdaa2` | `849409dae7c5` | merge | Merge branch 'zkminer/metal' into sp1metal/IT1 |
| 281 | `bdd790345cf1` | `8fde08112c81` | commit | IT1: refill the trimmed pool before the next proof (same peaks as a warm proof); 5 s fl... |
| 282 | `ac9957494574` | `5a1515f03464` | commit | IT1: unit tests for the idle refill (allocator and server) |
| 283 | `8ed10ec0e1e7` | `8cc946fd36ed` | commit | IT1 fix round 1: trim log reads the footprint 3 s after the trim; note re-measured (pos... |
| 284 | `b1fa05dea921` | `cf82bffe1d2d` | commit | O3: port the node-vectorised bivariate zerocheck kernels (vec2/vec4/vec12) to Metal; Me... |
| 285 | `6bbd925bed6e` | `af13c57a8cab` | commit | O3: vec bivariate kernel keeps the previous values as raw words (no -O0 constructor loo... |
| 286 | `75daddd8f31a` | `f518734aaaf0` | commit | O3: put the @sp1-loop reviews of the vec kernel's unrolled loops on the line above each... |
| 287 | `c5f5ad2f5675` | `266fadc6a103` | commit | O3: do not port _bivariate_vec12 (G-VAL: blocks left unwritten under shader validation)... |
| 288 | `2de769fcbe61` | `90d416aa07cc` | commit | O3: ext-round block-size timing test (G-PERF, informational; uses the univariate half o... |
| 289 | `3abe67b91238` | `2b1d58a4426e` | commit | O5: GKR device-round finalize: latency-written round transcript on the warp challenger,... |
| 290 | `adcce044d6ac` | `94694bd84df5` | commit | O5: LogUp-GKR interactions-layer device rounds and the last fix in one threadgroup (Metal) |
| 291 | `8873cf49b047` | `bfc96e3e557b` | commit | O5: item note; kernel-table test counts for the new interactions-rounds getter (278/182) |
| 292 | `cab5c6a41fee` | `9a82fc13dfef` | merge | Merge O5: fused multi-round LogUp-GKR device sumcheck kernel with on-device challenger ... |
| 293 | `aeb27ab4d6e7` | `263dbb667c77` | commit | Metal: eager commit of a launch on an idle stream (WH1) |
| 294 | `a46541bd182a` | `e2ced2b98fc4` | commit | WH1 note: wait sites, hand-off profile, eager-commit A/B; PARITY and BASELINES rows |
| 295 | `b65076cf8869` | `e931f396af2e` | commit | Metal tests: fault word, dispatch cap and sample buffer also with eager commit on (WH1) |
| 296 | `22ad827c6f2b` | `a2a2a707f798` | commit | Metal: fault launch index counts across eagerly committed command buffers (WH1) |
| 297 | `9c142ee6aaca` | `61b129a81d2c` | merge | Merge zkminer/metal (LH1) into sp1metal/WH1 |
| 298 | `7dc9a295e6a0` | `13b58b472aea` | commit | WH1 fix round 1: quiet-machine A/B and per-task stage check against 96d2f582a; note, PA... |
| 299 | `5bdaa954170a` | `c72c59fecc3d` | merge | Merge WH1: eager commit of a launch on an idle stream (less GPU idle and readback wait)... |
| 300 | `4c4c404addf8` | `48239fa6f11d` | merge | Merge zkminer/metal (O5, WH1) into sp1metal/O3; kernels/table.rs regenerated |
| 301 | `daa9fcbd345b` | `4ca15c5b6894` | commit | O3: item note (vec4 bivariate default: kernel -41 %, zkop-mix compressed -2.85 % at 2^2... |
| 302 | `b2a098ee45d1` | `696673143a86` | commit | O3 note: PARITY row wording for vec12 |
| 303 | `f76993bf8da6` | `b9484e0793c9` | merge | Merge O3: node-vectorised (vec4) bivariate zerocheck kernel on Metal; zkop-mix compress... |
| 304 | `85e6316e9780` | `30d3bade8a37` | commit | W7 gate: BASELINES "Wave 7 gate", PLAN "Errata after Wave 7", PARITY rows (LH1, O5, O3,... |
| 305 | `e1ef39d09a8f` | `8c122c42f138` | commit | PLAN: owner decisions E-W7-9 on W7 items (a)-(d) |
| 306 | `fa54d496b5f6` | `e1c939847aa0` | merge | Merge zkminer/metal (e1ef39d09) into sp1metal/IT1 |
| 307 | `133f182aa636` | `f389393b69ef` | commit | IT1: cite PLAN H3 on the idle-trim backend comparison in server.rs (strict metal_policy... |
| 308 | `c579b88e8a01` | `fa5e949c1914` | merge | Merge IT1: idle server trims its Metal memory after the last Destroy (E-W6b-16, E-W7-9 a) |
| 309 | `235303d6ff4e` | `9774ae4f3144` | commit | PLAN E-W7-10 and BASELINES idle row: IT1 merged (idle 10.35 -> 6.62 GiB at 2^28, 13.52 ... |
| 310 | `02437d223f7a` | `467571335f5f` | commit | O3G: vec4 bivariate zerocheck default on Apple M5 Max only; BASELINES bands widened (E-... |
| 311 | `a0350e139e4d` | `8019b92fed77` | merge | Merge O3G: vec4 bivariate zerocheck default on Apple M5 Max only; BASELINES bands to th... |
| 312 | `b42eb25330db` | `54b36107e4cf` | commit | PLAN: owner decision E-W7-9 (e), hand-off levers stay off until more hardware is tested |
| 313 | `78880d565195` | `532321fc8155` | commit | PLAN E-W7-11: final pre-merge check on b42eb2533 PASS |
| 314 | `a9564320b183` | `63bd23b41093` | commit | PLAN E-W7-12: SB1 M2 pack on a 16 GB M2 (applegpu_g14): PASS, 0 unexpected |

