# I3d: per-chip AOT specialisation of the zerocheck interpreter (experiment). Verdict: **NO-GO**

Date 2026-11-23. Branch `sp1metal/I3d` (worktree `/Users/user/zkminer/deps/sp1-wt-I3d`), from `zkminer/metal` @ `1dd7bdc93` (the I3b merge). Machine M5 Max, 36 GB, macOS 27.2.1 (build 26B131 key `os26B131`), Apple metal 32023.922, GPU `applegpu_g17s`. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs and every artefact: `/Users/user/zkminer/scratch/sp1/W2/I3d/` (`stepA/`, `stepB/`, `gen/`, `bin/`).

**This item commits only this note.** The experiment code (generator, a launch override in the HAL, measurement hooks) is kept as a patch in scratch, `/Users/user/zkminer/scratch/sp1/W2/I3d/i3d-experiment.diff` (812 lines; the generator alone is `/Users/user/zkminer/scratch/sp1/W2/I3d/specialize.rs`). Nothing in the fork changes, so CUDA/HIP/SYCL/Windows and the Metal default path are untouched.

## The PLAN criteria and the verdict

PLAN §6 W2 row I3d: "AOT-specialise zerocheck per chip ... emit an MSL function per chip at build time (the risc0 eval_check precedent) ... specialise only the chips `zkop-mix` actually hits (by measured time share). **GO if ≥ 1.5× zerocheck time and PSO cold time ≤ 30 s total with archives.**"

| Criterion | Needed | Measured (best design) | Result |
|---|---|---|---|
| Zerocheck stage time | ≥ 1.5× faster | **0.77×** on zkop shard 0 (59.5 → 77.1 ms), **0.91×** on fib (31.4 → 34.0 ms): specialised code is *slower* | **fail** |
| PSO cold time with archives | ≤ 30 s | 1.3 ms of PSO creation plus 19.7 ms library and archive load (zkop chunk set, 2 kernels) | pass |

The speed criterion fails in every design I measured (table "Designs measured" below), so the verdict is **NO-GO**. The speedup measured is below 1, not just below 1.5. The PSO criterion passes only because offline archives move the cost to build time: building the archive takes 119–151 s of `metal-tt` per GPU architecture and OS key, and without an archive a cold PSO takes 114–118 s.

## Method

All runs are the T2′ Metal shard proof (`tools/metal/t2p/t2p.sh metal <fixture>`, `T2P_DET=1`, threshold 2^27 on both paths, plain exclusive `gpu-run`, memguard running). The scratch hooks were:
- **Repeat.** The real `zerocheck(...)` call of `prove_shard_with_data` runs `I3D_ZC_REPEAT` extra times first, each on a clone of the challenger. Each call is bracketed by `synchronize_blocking`. The digest of `(opened values, sumcheck proof)` is printed with buffer-pointer lines removed. Warm medians below leave out rep 0, which pays the first-use cost (I3b hand-off) and, on a spec run, PSO creation.
- **Interpreter timing modes** at the two interpreter launch sites (`evaluate_zerocheck` n_main and `evaluate_zerocheck_bivariate`):
  - 0: normal.
  - 1: interpreter launches skipped (the Amdahl ceiling).
  - 3: one launch per tier, synced before and after.
  - 2: one launch per chip (a slice of the dispatch table, same kernel), synced.
- **Generator** (`specialize.rs`). Input: the host copy of each uploaded Sequential chunk, keyed by its device `instrs` pointer. Output: one MSL kernel per (round kind, tier) with exactly the interpreter's parameter structs and grid.
  - The kernel switches on the dispatch entry's `chunk_id`. Each case is the chunk's bytecode as straight-line SSA code:
    - registers become `const` values;
    - forwarding becomes a direct use;
    - leaf column, source, constants (as raw Montgomery literals), public indices and alpha indices become literals;
    - asserts are inlined at their defining instruction;
    - the inline GKR sweep, the eq/lambda weighting, the block reduction and the output layout stay as in `zerocheck_seq.metal`.
  - The per-chip variant (`I3D_SPEC_SPLIT=chip`) emits one kernel per chip and launches each chip's dispatch slice separately.
- **Build and load.** Compiled offline with the production flags (`-std=metal3.2 -O2 -mmacosx-version-min=26.0 -I sys/metal/include`) and linked with `metallib`. A scratch hook in `cuda_launch_kernel` replaces the interpreter's pipeline with the specialised one. The PSOs come from H1d's `PsoCache::new_for`, with or without the archive directory.
- **Fixtures.** The zkop fixture is shard 0 of `zkop-mix`: 34 chips, 28 with rows, 64 chunks (3 are GKR pseudo-chunks with no instructions), **10,571 instructions**, 1,431 asserts, max_reg 76, all in tier index 0 (MAX_REGS 128). The fib fixture has 68 chunks and 10,811 instructions. Generated MSL: 643–682 KB per kernel.

**Correctness.** Every specialised run, in every design and on both fixtures, gave the interpreter's digest exactly on every rep: zkop `10df12ffedb5afc7` and fib `3d466c30d6453194` (`stepB/*/m*/*.log`). So the generator is bit-exact on the real chunks; speed is what fails.

**Load.** The machine was not quiet: load average 4–31 from other W2 agents, logged per run. The A/B runs were interleaved, and A-vs-A on the interpreter was 59.48 vs 59.65 ms (zkop medians of 8, two processes 10 minutes apart, 0.3%). The differences below are 10–100%, far above the noise.

## Numbers (measured)

### Step A: where zerocheck time goes, and the ceiling (interpreter, `stepA/`)

| Fixture | zerocheck, normal (median of warm reps) | interpreter launches skipped | interpreter share | ceiling if specialised kernels took 0 time |
|---|---|---|---|---|
| zkop shard 0 | 59.5 ms (59.0–60.4, 16 reps, 2 processes) | 15.7 ms (15.3–16.4) | 74% | 3.8× |
| fib | 31.4 ms (30.3–32.2) | 9.4 ms (9.3–9.8) | 70% | 3.3× |

So a 1.5× stage speedup needs the specialised kernels to be at least about 1.85× (zkop) or 1.9× (fib) faster than the interpreter.

Per round (mode 3; each figure includes about 0.29 ms of synchronize overhead, measured as the mode-3 minus mode-0 difference over 21 launches):
- zkop: the bivariate first pass takes 25.0 ms (1,257,448 quads). The ext rounds then take 6.48, 3.40, 1.97, 1.14, 0.80 ms. After that come 15 rounds at 0.51–0.58 ms each: a latency floor set by the longest serial bytecode walk, about 0.22 ms of kernel time.
- fib: 9.71 ms, then 2.40, 1.65, 0.99, ... and the same 0.51 ms floor.

Time share by chip (mode 2, zkop, synced per-chip launches; the launch overhead inflates small chips):
- Global 9.7%, ShiftRight 8.8%, ShiftLeft 7.8%, then Mul, Branch, Bitwise and SyscallInstrs at about 5% each.
- 21 chips hold 2–3.5% each.
- No small subset dominates: the top 7 chips are 47% (`stepA/zkop-perchip/by-chip.txt`). "Specialise only the hot chips" therefore cannot exceed about 1.3× even with free kernels for them.

### Step B: specialised kernels (`stepB/`)

| Design (zkop shard 0 unless stated) | zerocheck warm median | vs interpreter | Cold PSO, no archive | Notes |
|---|---|---|---|---|
| Interpreter (baseline) | 59.5 ms | 1.00× | (embedded metallib) | |
| **Megakernel**: one kernel per round kind, switch over the 64 chunks | 77.1 ms (76.4–77.4) | **0.77×** | 117.5 s (biv 77.4 s, ext 40.2 s) | per round: biv 31.7 vs 25.0 ms; ext rounds about 1.8× slower (11.9 vs 6.5 ms); floor 0.68 vs 0.51 ms |
| Megakernel, fib | 34.0 ms (33.7–34.9) | **0.91×** | 113.8 s (biv 74.7 s, ext 39.1 s) | biv 9.51 vs 9.71 ms (equal); ext rounds and floor slower (0.67 vs 0.51 ms) |
| Megakernel with offline archive (fresh salted library, so no OS-cache hit) | 77.9 ms (2 reps) | 0.76× | **PSO 1.3 ms + load 19.7 ms** (source `Archive`) | archive build 118.8 s of `metal-tt` (20.4 MB) |
| **Per-chip kernels** (68: 34 chips × biv/ext), one launch per chip | 122.8 ms (122.3–123.0) | **0.48×** | 50.7 s | the per-chip launches run one after another (H1c puts a barrier between dispatches), so the small rounds pay 34 latency floors in series |
| Per-chip, biv only (ext stays on the fused interpreter) | 70.1–90.5 ms (5 reps, noisy) | ≤ 0.85× | (warm) | the 34 serial biv launches take 34.5 ms synced in total, against 25.0 ms fused |

Per-chip kernel against per-chip interpreter, both synced per chip (`stepA/zkop-perchip/m2` vs `stepB/chip1/m2`):
- Biv kernels are 1.0–1.8× faster on most chips. Global gains 1.82×, Add 1.59×, Bitwise 1.41× and SyscallInstrs 1.40×. The biv total is only 1.07× (36.8 → 34.5 ms).
- Ext kernels are 0.57–1.10×, mostly slower: ShiftRight 0.57×, ShiftLeft 0.60×, SyscallInstrs 0.67×, Global 0.79×. The ext total is 0.81× (131.8 → 162.6 ms).
- So straight-line code helps the base-field, throughput-bound first pass a little. It hurts the extension-field rounds, which carry most of the interpreter's time after the first pass.

Build-side costs (offline compiler, loaded machine):
- Megakernel front end: 19.6 s (ext) + 11.0 s (biv) on the first build, 35.2 + 16.7 s on the salted rebuild under higher load. Linking with `metallib` takes 1.8–2.8 s. Library size 7.5 MB.
- Per-chip: 14.2 + 7.8 s, library 8.2 MB, archive build 36.1 s (21.6 MB, 68 kernels).
- The generator itself takes 1.6–2.9 ms per kernel.
- Max RSS of the run (`/usr/bin/time -l` in each t2p log): zkop 2.00 GB (interpreter) vs 2.10 GB (megakernel); fib 0.86 vs 0.95 GB.

### Why specialisation loses here (assumed, not measured)

Metal on this machine exposes no per-PSO register or spill counts, and there is no GPU profiler without Xcode, so the causes below are hypotheses:
1. **Instruction footprint.** The megakernel is about 5 MB of AIR for the ext kernel, against the interpreter's small loop, which stays in the instruction cache across all chunks. The megakernel's floor round (0.68 vs 0.51 ms) and its ext rounds being slower for *every* chip point this way.
2. **Register pressure in extension arithmetic.** Each SSA ext value takes 4 words. Straight-line scheduling raises live ranges, and the compiler sizes the whole kernel for its worst case (the Global chunk: 1,565 instructions, max_reg 76). The interpreter's `regs[]` lives in private memory at a fixed cost.
3. **Lost concurrency.** Per-chip kernels give up the fused launch's mixing of all chips in one dispatch. With serial dispatches, every small round pays each chip's latency in turn.

The bivariate kb kernels gain where (1) and (2) bite less. This is consistent with the hypotheses above but does not prove them.

## Scope notes and what was not measured

- **Chip set.** "The chips zkop-mix actually hits" was measured on shard 0 only, the T2′ fixture. Its 64 chunks hold 10,571 of the machine's 1.67 M instructions (CRITIQUE E6). Other zkop-mix shards that use precompile chips would add much larger chunks. Their compile, PSO and archive costs were **not measured**; given the 10.6 K-instruction set already takes 114–118 s cold without an archive, they could only be higher. This does not change the verdict, which is decided by speed.
- **Stable keys.** The experiment keys cases by the tier's `chunk_id`, which is valid only for one shard's tier composition. A production AOT path would need a stable chunk id in `ChunkStatic` and a build-time chunk list. This was not built, because the speed result makes it moot.
- **vec4.** The node-vectorised bivariate kernel was handed by I3b to "I3d/W6". I3d's row is the per-chip AOT experiment only, so **vec4 was not ported or measured here**. It stays with W6/O3, along with I3b's reviewer finding that CUDA's quad-outer bivariate order (`thread_acc[12]`) measured about 5% faster but needs the R17 gates.
- **No variant beyond those listed** was tried: no `noinline` per-chunk functions, no function constants, no partial unrolling of the interpreter.

## Gates

No code is committed, so the kernel gates (G-BX, G-DET, G-IR, G-VAL, G-MEM, G-REG) have nothing to apply to. What was run for the experiment:

| Gate | What was done | Result |
|---|---|---|
| G-BX (experiment) | Specialised vs interpreter zerocheck output on real chunks of both fixtures: digest of opened values plus sumcheck proof, `T2P_DET=1` | equal on every rep of every design (zkop: megakernel 12, megakernel with archive 3, per-chip 12, biv-only per-chip 12; fib megakernel 12) |
| T2′ (stage, det mode) | The zerocheck stage ran inside the T2′ Metal shard proof in deterministic-grind mode, with I4b `12efe1bd2` merged **temporarily and uncommitted** (without it the proof stops in `jagged_fold_metadata_kernel` before zerocheck). The run ends at I5's `batch_koala_bear_base_ext_kernel`, as in I3b. Interpreter digests were identical across reps and processes | measured; no Metal transcript stored |
| G-PERF | Interleaved A/B, A-vs-A 0.3%, all numbers above; machine loaded (load average logged per run) | recorded, informational |
| G-MEM | Not applicable (nothing ships). Run-level max RSS recorded above; GPU-resident peak not measured | — |
| G-REG / cross-target / clippy / fmt | Not applicable: the branch changes only this note | — |
| Disk | 86 GiB free at the start, 80 GiB before cleanup. The worktree's own `target/` (3.3 GB) is deleted after this note | — |

## PARITY.md rows to add (for the merge; PARITY.md not edited by this item)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Zerocheck per-chip AOT specialisation (I3d) | not present (CUDA interprets bytecode) | **not adopted: NO-GO by measurement** (0.77× zkop, 0.91× fib; cold PSO 114–118 s without archive). The interpreter (I3b) stays the only path | none (O3 may revisit) |

## Hand-offs

- **O3 (W6 zerocheck optimisation).** Per-chip AOT specialisation is measured NO-GO; do not re-run it unless the interpreter changes shape. Leads in the data:
  - The interpreter is 70–74% of the zerocheck stage.
  - About 7–8 ms of the zkop stage (15 rounds × ~0.5 ms synced, ~0.22 ms of kernel each) is a latency floor of the longest serial chunk walk (Global/SyscallInstrs/DivRem chunks of 400–1,565 instructions). Ideas: split long chunks, or run the small rounds' work cooperatively.
  - The bivariate kb pass benefits from straight-line code on some chips (up to 1.8×). A *bivariate-only* megakernel was not tried separately from the ext one, but the megakernel's biv pass measured 31.7 vs 25.0 ms on zkop, so it would need a different code shape.
  - vec4 and the CUDA bivariate order remain open (I3b hand-off).
- **Experiment reuse.** `/Users/user/zkminer/scratch/sp1/W2/I3d/i3d-experiment.diff` applies on `1dd7bdc93` + I4b. It contains `zerocheck/src/specialize.rs`, the `i3d_override` module in `sys/src/metal/launch.rs`, and the `I3D_*` hooks in `zerocheck/src/prover.rs` and `shard_prover/src/prover.rs`. Scripts: `bin/stepA.sh` (modes), `bin/stepB.sh` (spec library runs), `bin/salted.sh` (cold PSO/archive rebuilds).
- **BASELINES-SP1.md (W2 section, for the merge):** zerocheck stage on the T2′ fixtures: zkop shard 0 59.5 ms, fib 31.4 ms (warm, interpreter, det mode); interpreter share 74% / 70%; the I3d verdict.
- **H1c (minor, observed).** Every dispatch on an encoder gets a buffer barrier, so independent per-chip launches cannot overlap. A design that launches per chip, per chunk or per stage pays this.
