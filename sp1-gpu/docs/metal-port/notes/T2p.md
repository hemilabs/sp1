# T2′: recording-challenger transcript harness

Date 2026-11-23. Branch `sp1metal/T2p` (worktree `/Users/user/zkminer/deps/sp1-wt-T2p`), from `zkminer/metal` @ `b5c426782` (H1c and X5 merged, so both T2′ dependencies are in, plus X2's deterministic-grind mode). Machine M5 Max, 36 GB, macOS 27.2. Paths are relative to `sp1-gpu/` unless absolute. Logs are in `/Users/user/zkminer/scratch/sp1/W1/T2p/logs/`; fixtures in `/Users/user/zkminer/fixtures/sp1/t2p/`.

## What T2′ delivers

PLAN §6 W1 row T2′: "log every observe/sample of the CPU and Metal provers on the same shard and report the first divergence with stage and round; fixture capture of a 2^20-ish shard (fibonacci) and a `zkop-mix` shard; repeat mode N for determinism; deterministic-grind mode (X2) on both provers". W1 gate bullet: "T2′ captures fixtures and passes a CPU-vs-CPU self-check in deterministic-grind mode". E-W0-1 / E-W1-5: one pinned element threshold for both paths.

| File | What |
|---|---|
| `crates/shard_prover/tests/metal_transcript.rs` (new, `#![cfg(target_os = "macos")]`) | recording challenger, recording `IopCtx`, staged verifier replay, transcript text format, first-divergence report, fixture capture, CPU and Metal prover runs, positive controls, unit tests |
| `tools/metal/t2p/t2p.sh` (new) | builds the test binary and runs `capture`, `cpu`, `metal`, `compare`, `unit` under `gpu-run` (capture/metal heavy exclusive, cpu `--huge`, unit/compare `--light`), logs with the env echoed (E-W0-17) |
| `crates/shard_prover/Cargo.toml` | a `[target.'cfg(target_os = "macos")'.dev-dependencies]` table: `sp1-core-executor`, `serde` (see "Shared files"). X2's `deterministic-grind` feature is **not** enabled in any manifest: `t2p.sh` builds with `--features sp1-gpu-challenger/deterministic-grind`, and the harness refuses `SP1_METAL_DETERMINISTIC_GRIND=1` in a build without it (`logs/nofeature-refusal.log`) |
| `~/zkminer/fixtures/sp1/t2p/` (outside git) | `README.md`, `restore.sh`, `fib/` and `zkop/` manifests and CPU goldens |

### How a transcript is recorded (design decision)

The plan's draft idea, a recording challenger inside each prover, does not work as stated:
- the CPU prover is built for `SP1GlobalContext` only (`crates/hypercube/src/prover/cpu.rs:50-55`, `SP1MerkleTreeProver`), so its challenger type cannot be swapped;
- the Metal prover moves parts of the transcript to the device (LogUp-GKR rounds via `device_duplex_state`, jagged-assist `interpolateAndObserve`), which a host wrapper never sees, so a Metal prover-side log would not line up with a CPU one.

A Fiat-Shamir transcript is a function of the proof, though: the verifier observes exactly the prover's messages in the prover's order and samples the same challenges. So T2′ records each prover's transcript by replaying its proof through the **unchanged CPU verifier**, which is generic over `IopCtx`:
- `RecordingGC`: `SP1GlobalContext` with `Challenger = RecordingChallenger` (same F, EF, digest, hasher, compressor). Proof and vk are re-typed through their serialized form (the context types are unit structs).
- `RecordingChallenger`: wraps the prover's `DuplexChallenger<KoalaBear, Poseidon2, 16, 8>`; every API is built from the inner base-field `observe`/`sample` as Plonky3 composes them, and logs `observe v`, `sample v` (an extension sample is 4 of them), `sample_bits bits element value`, a `grind bits` marker before each witness check, and `fork child` on clone.
- Stages: the replay drives `verify_shard`'s public steps one at a time: `vk` (`observe_into`), `header` (public values, main commitment, chip heights and names), `logup_gkr` (`LogUpGkrVerifier::verify_logup_gkr`), `zerocheck` (`ShardVerifier::verify_zerocheck`), `pcs` (`JaggedPcsVerifier::verify_trusted_evaluations`: jagged sumcheck, jagged eval, stacked basefold, FRI, PoW, queries). A *transcript run* is a run of observes followed by its run of samples inside a stage. It is close to a protocol round but counted differently (the GKR stage's PoW, per-layer messages and openings are runs too: the control on GKR `round_proofs[0]` lands in transcript run 13, the verifier's "round 0"), so reports say "transcript run", never "round" (fix round 1).
- Guards on every replay. The full `verify_shard` call runs **first** and is the reference (fix round 1). (1) `merge_replays`: on an accepted proof the staged replay (~60 lines mirroring `verify_shard`) records exactly the full call's operations and accepts too; on a rejected proof only the operations both recorded must agree, because the staged replay leaves out `verify_shard`'s shape checks (public-values length and zero tail, degree length per chip, two opening rounds, chip set and order, GKR opening shapes, the row/column-count check after the PCS step) and may observe more or panic in verifier code that assumes a valid shape (the panic is caught with `catch_unwind`; the release profile unwinds). The transcript is then the full call's operations, labelled with the staged stages (operations only the full call recorded are labelled `unstaged-after-<last staged stage>` and compare equal to the same operation in any stage, so a divergence there is reported in the golden's stage; fix round 2), and the verdict reads `shape: <verify_shard error> (verify_shard recorded N events, the last one in stage S; the staged replay recorded M events and <accepted / rejected it: ... / panicked: ...>)`. A drift on the common operations still fails. (2) The plain verifier with the plain challenger gives the same verdict and ends in the same sponge/input/output state as the recording one.
- Divergence kinds: `Mismatch`, `Length` (one verifier stopped there), `GrindWitness` (the observed witness right after equal `grind` markers differs: allowed outside the deterministic-grind mode, everything after it differs), `Verdict` (every operation equal, verdicts differ: a check after the last challenger operation, such as the FRI query openings checked after the query indices are sampled; added in fix round 1, reached by a real control since fix round 2). For `Length` the stage is that of the first event only the longer transcript has, for `Verdict` that of the last event; reports say so next to the stage (fix round 2), because the shape verdict names the stage of the last event `verify_shard` recorded, which for a `Length` divergence is the stage before.
- Acceptance of a Metal run (G-BX, fix round 2): the proof must verify (`metal_run_problem`), and its transcript must equal the CPU golden (deterministic-grind mode, plus equal proof bytes) or equal it up to a `GrindWitness` first divergence (race mode). The verdict is checked on its own because in race mode the first grind is the LogUp-GKR PoW at event 569 of ~43,000, so the transcript comparison says nothing about the rest. `compare_repeats` also requires every repeat to verify.

Consequence: a Metal run that does not produce a proof gives no transcript. Today it stops at the first unported kernel (an abort, see below); once W2 produces proofs, wrong ones (wrong values or wrong shapes) are localised by stage and transcript run. If a W2 item needs the transcript of a Metal prover that crashes mid-shard, a prover-side recorder for the Metal prover only (the GPU prover is generic over `GC`; it needs `DeviceGrindingChallenger`, `FromChallenger`, `FromHostChallengerSync` impls for the wrapper and a state-based realignment after device segments) is the follow-up; it was not needed for this gate.

### Fixtures (E-W0-1, E-W1-5)

| Fixture | Guest, input | Run | Shard 0 | Trace area (main + prep.) |
|---|---|---|---|---|
| `fib` | `fibonacci-sp1-guest`, 208000 | 1,044,966 cycles, 1 record | the whole run | 42,234,176 |
| `zkop` | `zkop-mix-sp1-guest`, 200 (the worker's warm-up input) | 3,289,451 cycles, 2 records | 2,492,826 CPU events, Global 16,672 rows | 133,906,320 |

- Both pin `sharding_threshold.element_threshold = 134217728` (2^27) and `shard_size = 2^24` in the `SP1CoreOpts` the record is executed with (the GPU worker's `try_local_gpu_opts` shape, with the fixture's threshold instead of the tier's 2^28: the CPU path at 2^28 would need more host memory than one heavy slot allows). The provers then prove that one record. Since fix round 1 `t2p.sh` also exports `ELEMENT_THRESHOLD` and `SP1_GPU_ELEMENT_THRESHOLD` at the fixture value (both echoed in every log, E-W1-5); the harness asserts both are unset or equal to it, `t2p_metal` requires `SP1_GPU_ELEMENT_THRESHOLD`, and it asserts that `sp1_gpu_prover::local_gpu_opts()` (the Metal prover's trace-buffer sizing) returns 134217728, so the Metal prover's buffers are sized for the fixture instead of its 2^28 tier default (the assert passed in `metal-fib-det-20261123T103544.log`: the run got past it to setup).
- **Two records of one shard.** The CPU prover needs `global_dependencies_opt = false` (the Global chip's byte lookups are counted in `generate_dependencies`, `crates/core/machine/src/global/mod.rs:101`); the GPU prover needs `true` (its tracegen counts them, `jagged_tracegen::update_global_dependencies`, G0 note). A record proven by the wrong prover would have wrong Byte multiplicities. Capture executes both and checks they are the same shard. Since fix round 1 the summary hashes **every** `ExecutionRecord` field (all 26 per-opcode event lists, memory and page-protection init/finalize and local events, syscall, global-interaction, instruction fetch/decode, trap, bump events, precompile events by syscall code, shape, global cumulative sum, public values, counters and timestamps; 54 entries) except `byte_lookups`/`byte_lookup_counts` (differ by construction), `program` (covered by the ELF sha256) and `global_dependencies_opt`. The destructuring is exhaustive, so a new record field fails to compile until it is placed. Hash maps are hashed in sorted order (the old summary hashed `precompile_events` in `HashMap` order; empty in both fixtures, so it never mattered). Both fixtures were re-captured with it (`capture-fib-race-20261123T102908.log`, `capture-zkop-race-20261123T102933.log`): CPU and GPU records agree on all 54, and the 9 hashes the old summary had are unchanged (old manifests kept in `scratch/sp1/W1/T2p/fix-r1/old-manifests/`).
- **The record is not stored.** `ExecutionRecord::byte_lookups` is a `HashMap` with struct keys, which JSON cannot hold, and bincode is not a dependency here. Every run re-executes the guest (0.2-0.3 s) and asserts the manifest's ELF sha256, input, threshold, shard and record summary. Capture runs the execution twice more and checks it is deterministic.
- `restore.sh <worktree>` rebuilds the manifests and the CPU goldens.

## Results

| Run | Result |
|---|---|
| unit tests (`t2p.sh unit`), fix round 2: 9/9 (`unit-fib-race-20261123T105156.log`; adds `metal_run_acceptance_checks_the_verdict`, `compare_repeats_checks_every_verdict`, and unstaged-tail cases in `merge_replays_reports_shape_rejections`). Round 1: `recording_challenger_is_transparent` (200 random programs over observe, digest observe, ext observe, sample, ext sample, sample_bits, check_witness, variable-length slices: same outputs and final state as the plain challenger), `recording_grind_matches_plain_grind_check`, `recording_clones_are_forks`, `divergence_reports_stage_run_and_kind` (stage, transcript run, kind incl. `Verdict`, report, text round trip), and since fix round 1 `merge_replays_reports_shape_rejections` (shape stop inside the header with a staged panic, staged replay stopping first, equal ops with a post-PCS rejection, same stop), `merge_replays_catches_drift_on_rejected_proofs`, `merge_replays_catches_a_staged_panic_on_accepted_proofs` | 7/7 pass (`unit-fib-race-20261123T103338.log`) |
| `capture fib`, `capture zkop` | pass; CPU and GPU records agree; re-execution deterministic |
| **CPU-vs-CPU, deterministic-grind mode, fib** (`T2P_DET=1 t2p.sh cpu fib`) | 2 runs: transcripts equal, proof bytes equal; replay guards pass; 7/7 positive controls; golden written. Then `T2P_REPEAT=3`: equal to each other and to the stored golden |
| **G-DET, fib, 20 runs** (`T2P_DET=1 T2P_REPEAT=20`) | 20/20 transcripts and proof bytes identical, equal to the stored golden (`cpu-fib-det-20261123T095256.log`, 193.7 s) |
| **CPU-vs-CPU, deterministic-grind mode, zkop** | 2 runs equal (transcripts and bytes); 7/7 positive controls; a later run equals the stored golden |
| CPU, first-wins grind (race) mode, fib | 2 runs: first divergence at event 569, `GrindWitness`, stage `logup_gkr` (the GKR PoW, 12 bits); proof bytes differ. As expected (E1) |
| `compare` race golden vs det golden | first divergence at event 569 (`GrindWitness`): race witness 72826921, deterministic witness 77 (the smallest) |
| Metal, fib, deterministic mode (`t2p.sh metal fib`) | stops in setup (preprocessed jagged tracegen) at the first unported kernel: "Metal kernel `generate_col_index` ... is not ported to MSL yet" (abort, exit 134). Expected until the W2 items port it; the harness is ready for the comparison |
| Metal under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` | same stop, no validation message, no pointer/residency report before it. The first log did not show the `MTL_*` variables (the echo filter missed them); rerun in fix round 1 with `MTL_` and `GPU_RUN` in both filters: `metal-fib-det-20261123T103544.log` echoes `MTL_DEBUG_LAYER=1`, `MTL_SHADER_VALIDATION=1`, both thresholds, and shows "Metal API Validation Enabled" / "Metal GPU Validation Enabled", then the same `generate_col_index` stop |

Transcript shapes (both deterministic goldens; 3 grind checks each: LogUp-GKR, basefold batch, FRI):

| Fixture | vk | header | logup_gkr | zerocheck | pcs | total events |
|---|---|---|---|---|---|---|
| fib | 32 | 536 | 32,845 | 7,633 | 1,991 | 43,037 |
| zkop | 32 | 496 | 32,603 | 7,389 | 2,271 | 42,791 |

Positive controls (proof mutated in one field or one shape; the harness must name that stage (and, where pinned, the kind), the mutated proof must fail, and the later zerocheck round must diverge later). Fix round 2: 14 controls (7 value, 1 verdict-only, 6 shape), fib 14/14 (`cpu-fib-det-20261123T105226.log`, commit `1c4dd96bf`, clean tree) and zkop 14/14 (`cpu-zkop-det-20261123T105314.log`, same commit) with the same stages and kinds; event numbers below are fib's:

| Mutation | First divergence (event, stage, transcript run, kind) | Verdict of the mutated proof |
|---|---|---|
| `main_commitment[3] += 1` | 222, `header`, run 0, Mismatch | logup_gkr: invalid proof of work witness |
| GKR `round_proofs[0].numerator_1` | 17253, `logup_gkr`, run 13, Length | inconsistent evaluation at round 0 |
| GKR `round_proofs[mid].numerator_1` | 20793, `logup_gkr`, run 188, Length | inconsistent evaluation at round 10 |
| zerocheck `univariate_polys[0]` | 33425, `zerocheck`, run 1, Length | inconsistency with claimed sum |
| zerocheck `univariate_polys[3]` | 33497, `zerocheck`, run 4, Length | sumcheck round inconsistency |
| jagged sumcheck `univariate_polys[2]` | 41122, `pcs`, run 3, Length | sumcheck round inconsistency |
| basefold `fri_commitments[0]` (fix round 2) | 42494, `pcs`, run 82, Mismatch (kind pinned) | dense pcs verification failed: Sumcheck error |
| basefold `query_phase_openings_and_proofs[0].values[0]` (fix round 2) | 43037 (the end), `pcs`, run 103, **Verdict** (pinned) | dense pcs verification failed: Query failed to verify: root mismatch |
| shape: `public_values[last] += 1` (past `num_pv_elts`) | 32, `header`, run 0, Length | shape: public values verification failed (verify_shard stopped after event 32 in stage vk; staged replay went on to 571 events) |
| shape: first chip's `degree` one coordinate longer (leading zero) | 228, `header`, run 0, Length | shape: invalid shape (stopped after event 228 in stage header; staged replay went on to 26487) |
| shape: `row_counts_and_column_counts` one round short | 568, `logup_gkr`, run 0, Length | shape: invalid shape (stopped after the header; staged replay went on to 41046) |
| shape: main row count of the first table + 1 | 41090, `pcs`, run 1, Length (pinned since fix round 2) | pcs: incorrect table sizes (the jagged PCS verifier's own check; both stop together) |
| shape: jagged `merkle_tree_commitments[1]` (round 1 listed it as a value control) | 41090, `pcs`, run 1, Length (pinned) | pcs: incorrect table sizes: the original commitment is never observed; it is bound to the observed main commitment and the table sizes by a hash, so it stops at the same check as the row count |
| shape: GKR `chip_openings` one chip short | 568, `logup_gkr`, run 0, Length | shape: invalid shape (stopped after the header; staged replay went on to 26353) |
| shape: `opened_values` one chip short | 227, `header`, run 0, Mismatch (chip count) | shape: invalid shape (stopped after event 561 in the header) |

Before fix round 1 the shape cases made the harness panic with "the staged replay drifted from verify_shard" and no report (review experiment `scratch/sp1/W1/T2p/review-tests-r1/logs/exp-shape.log`). In none of the six real shape controls did the staged replay panic (it rejected the proof each time); the caught-panic path and the `unstaged-after-*` tail (the staged replay stopping before `verify_shard`) are covered by the `merge_replays_*` unit tests only. The `Verdict` kind is reached by the FRI query-opening control (fix round 2); the post-PCS row/column-count check of `verify_shard` is still not reachable alone (row counts are hash-bound to the observed main commitment, so changing them fails `incorrect table sizes` first).

Harness mutation: removing the main-commitment observe from the staged replay is caught by guard 1 ("the staged replay drifted from verify_shard", `scratch/sp1/W1/T2p/mutation/`). Reverted.

### Numbers (measured here, CPU path, single process under `gpu-run --huge`)

| Fixture | CPU setup | CPU prove (shard) | replay + guards | peak RSS |
|---|---|---|---|---|
| fib (2^20 cycles) | 0.41-0.43 s | 8.66-9.20 s | 0.24-0.28 s | 6.63-6.68 GiB |
| zkop shard 0 | 0.41-0.43 s | 13.30-13.55 s | 0.25-0.29 s | 16.61-16.65 GiB (`ru_maxrss`; `/usr/bin/time` 17.88 GB) |

(Fix-round-1 runs fall in these ranges: fib 9.02-9.20 s prove, zkop 13.34-13.49 s, peaks 6.63 and 16.61 GiB.)

No GPU-resident numbers: no Metal run gets past setup yet (G-MEM for the Metal path belongs to the first run that does).

## Gates

| Gate | Result |
|---|---|
| W1 gate bullet "T2′ captures fixtures and passes a CPU-vs-CPU self-check in deterministic-grind mode" | **pass** (fib and zkop) |
| G-DET | 20 deterministic-mode CPU runs byte-identical (fib); first-wins runs equal up to the grind |
| G-BX | the harness is the IOP-stage G-BX tool (I1, I2*, I3*, I4*, I5, I6 use it); T2′ itself ports no kernel. Positive controls show it localises a one-field change to the right stage |
| G-VAL | Metal run under the validation layers: clean up to the unported kernel |
| G-IR, G-BUD, G-PERF | not applicable (no kernel, no E2E); numbers above are recorded, not asserted |
| G-MEM | CPU peaks recorded; Metal path not reachable yet |
| G-REG | fix round 1: same commands rerun on the new tree, clean, and `c1-preflight.sh` pass (`scratch/sp1/W1/T2p/c1-preflight3/`: lockfile, audit 205 files, check cuda/hip/sycl). Round 0: `cargo +1.97.1 fmt -p sp1-gpu-shard-prover`; `cargo clippy --release -p sp1-gpu-shard-prover --no-deps --all-targets -- -D warnings -A incomplete-features` clean (without `--no-deps` the run stops on the pre-existing `slop-whir` lint, as in X2/X5); no clippy allow attribute added (round 0 had a rustc `#[allow(non_camel_case_types)]` on the hand-written `getrusage` FFI; fix round 1 renamed the structs to `Rusage`/`Timeval` and removed it). The test file is macOS-only, the new dev-dependencies are in a macOS target table and no manifest enables a feature; `sp1-gpu/scripts/c1-preflight.sh` on the committed tree: see "C1 preflight" below. Docker CUDA/HIP/SYCL/Windows: C1 at the gate |

### C1 preflight

`sp1-gpu/scripts/c1-preflight.sh` (`scratch/sp1/W1/T2p/c1-preflight2/`): lockfile pass, audit pass (205 files), `cargo check` cuda/hip/sycl pass. The first run (`c1-preflight/`, manifest-enabled feature) failed the audit as described under "Shared files"; the check stage passed there too (64/62/63 s). Docker Linux and Windows builds: not run (C1's open item).

## Shared files touched (for the merge)

- `crates/shard_prover/Cargo.toml` (no owner in the PLAN table; T2′'s row names `shard_prover/tests/metal_transcript.rs`): one new `[target.'cfg(target_os = "macos")'.dev-dependencies]` table with `sp1-core-executor` (workspace crate) and **`serde`, a crates.io crate that was already in the graph** (the lockfile only gains the two edges, no new package). A first version also enabled `sp1-gpu-challenger/deterministic-grind` there; C1's audit failed it (the Linux/Windows feature graph of `slop-challenger` and `sp1-gpu-challenger` changed, even from a macOS-only table), so the feature moved to the command line. It is needed because `IopCtx` requires `Serialize + Deserialize` and no dependency re-exports serde. Owner please confirm this is acceptable under the "no new crate" rule; the alternative is a re-export from a workspace crate.
- `Cargo.lock`: the two edges above.
- No change to `sys/build.rs`, `sys/src/metal/mod.rs`, the kernel table or `PARITY.md`. No fork code outside tests and tools.

## PARITY.md rows to add (at the merge)

| Feature | CUDA | Metal | Item |
|---|---|---|---|
| Transcript conformance harness (`shard_prover/tests/metal_transcript.rs`) | none (CUDA CI compares proofs by verification only) | CPU-vs-Metal transcript diff via verifier replay, macOS only | T2′ (test tooling; a Linux arm comparing CPU and CUDA is possible later, D6) |
| T2′ fixture shard threshold | tier threshold | fixtures pin 2^27 (the Metal tier default is 2^28, E-W1-5) to keep the CPU reference under one heavy slot | none (test harness only) |

## Hand-offs

- **Every W2 IOP item (I1, I2a-c, I3a-b, I4a-b, I5) and I6/V4/V5**: after porting, run `T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh metal fib` (then `zkop`). The run passes only if every Metal proof verifies and matches the golden (race mode: up to a grind witness). The report names the first divergence by stage and transcript run (an observe-then-sample run inside the stage; map it to the protocol round from the event context the report prints) against `cpu-det`, also for wrongly shaped proofs (`shape: ...` verdict); in deterministic mode the proof bytes must equal `cpu-det/proof.bin`. The Metal run currently stops at `generate_col_index` (jagged tracegen in setup; the T3 list has it under `generate_col_index (kernels)`).
- **V5 / recursion**: the harness covers the core `RiscvAir` shard; compress/shrink/wrap need their own `CoreSC` equivalent (the `RecordingGC` pattern carries over for the KoalaBear contexts; wrap needs a MultiField32 recording challenger).
- **I2c** (device GKR rounds) and **I4b** (device jagged assist): their device-side observes are invisible to the prover but fully visible to this harness through the proof.
- **P1-ELF/ZS5**: the fixtures depend on the CI ELFs in `~/zkminer/fixtures/sp1/elf` (sha256 checked at every run; artifact expiry E-W0-16).

Verified vs assumed:
- Verified: recording challenger transparency (unit test and, on every replay, final-state equality with the plain verifier); staged replay equals `verify_shard` on accepted proofs and agrees on the common prefix on rejected ones (14 controls per fixture exercise the rejected path: 7 value, 1 verdict-only, 6 through a shape check the staged replay lacks; fix round 2); the Metal acceptance rejects a race-mode proof that diverges only at a grind witness but does not verify (unit test only: no Metal run produces a proof yet); determinism of the CPU prover in the deterministic-grind mode (20 runs in round 0, `cpu-fib-det-20261123T095256.log`; 2-run repeats since); CPU and GPU records of each fixture describe the same shard (hashes of every record field except the byte lookups, program and `global_dependencies_opt`).
- Assumed: that every divergence of the Metal prover's internal transcript shows in its proof (true for Fiat-Shamir: the verifier recomputes every challenge from the proof); that the excluded fields (byte lookups, dependency counts) are the only ones the two records may legitimately differ in (they are filled by dependency generation, which differs by construction); that the staged replay's caught panics (if a future shape triggers one) leave no state behind that matters (the replay's log is per call; the verifier holds no global state).

## How to rerun

```bash
cd /Users/user/zkminer/deps/sp1-wt-T2p          # or the merged tree
sp1-gpu/tools/metal/t2p/t2p.sh unit
sp1-gpu/tools/metal/t2p/t2p.sh capture fib       # and zkop
T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh cpu fib # CPU-vs-CPU self-check, golden
T2P_DET=1 T2P_REPEAT=20 sp1-gpu/tools/metal/t2p/t2p.sh cpu fib   # G-DET
T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh metal fib
T2P_A=.../cpu-det/transcript.txt T2P_B=.../metal-det/transcript-0.txt sp1-gpu/tools/metal/t2p/t2p.sh compare fib
```

## Fix round 1 (review findings)

| Finding | Fix |
|---|---|
| major (x2): a shape-invalid proof panicked the harness ("the staged replay drifted from verify_shard" / "staged Ok vs full Err") with no report | full `verify_shard` first; `merge_replays` (prefix rule on rejected proofs, caught staged panic, `shape: ...` verdict naming where it stopped); six shape controls; `Verdict` divergence kind |
| minor: no `MTL_*` in the log env echo | `MTL_` and `GPU_RUN` in the `t2p.sh` and `env_echo` filters; validation rerun logged |
| minor: thresholds not exported (E-W1-5) | `t2p.sh` exports both at the fixture value; harness asserts them and the Metal prover's `local_gpu_opts()` |
| minor: `record_summary` comment overstated coverage | it now hashes every field (exhaustive destructuring); fixtures re-captured |
| minor: `#[allow(non_camel_case_types)]` | CamelCase structs, attribute removed (`libc` not added) |
| minor: `bytes[0]` compared for every Metal run | `bytes[i]` |
| minor: "round" meant transcript run | renamed throughout (`transcript_runs`, `Divergence::run`, report text says "transcript run ... not a protocol round"); deriving the protocol round per stage was not done |

Gates rerun: unit 7/7; capture fib and zkop; CPU-vs-CPU deterministic-grind fib and zkop (2 runs each equal, equal to the stored goldens, 13/13 controls); Metal fib under the validation layers (same unported-kernel stop, env now echoed); fmt, clippy (`-D warnings`, with and without the deterministic-grind feature), C1 preflight. G-DET 20-run not repeated (prover unchanged; the two-run and golden comparisons passed).

## Fix round 2 (review findings)

All runs below are on commit `1c4dd96bf` with a clean tree; since this round the `t2p.sh` log header says `commit <sha>-dirty` and lists the uncommitted files when the tree differs from HEAD (the round-1 logs name `74a5e4bd3` but ran on the uncommitted tree later committed as `8c9f62971`; they do not say so).

| Finding | Fix |
|---|---|
| major: race-mode `t2p_metal` accepted a Metal proof the verifier rejects when the first divergence was the GKR grind witness (event 569); `compare_repeats`' race branch had the same gap | `metal_run_problem`: every Metal run must verify, in both modes, then equal the golden (det) or equal it up to a `GrindWitness` (race); the panic carries the divergence report. `compare_repeats` requires every run to verify. Unit tests `metal_run_acceptance_checks_the_verdict` (a GrindWitness-only divergence with a rejected verdict fails in race mode) and `compare_repeats_checks_every_verdict` |
| minor: log header named the parent commit of a dirty tree | `-dirty` marker and list of uncommitted files in the header |
| minor: `merkle_tree_commitments[1]` was not a value control | relabelled as a shape control (hash-bound to the table sizes, kind `Length` pinned); new value control on basefold `fri_commitments[0]` (Mismatch in `pcs`, observed) |
| minor: note summary stale (11 controls, 20-run claim) | "Verified vs assumed" rewritten: 14 controls, the 20-run result dated to round 0 |
| minor: tail of a rejected proof labelled `shard` | labelled `unstaged-after-<stage>`; such events match the same operation in any stage, and a divergence is reported in the staged side's stage; unit-tested (no real control reaches it) |
| minor: no control reached `Verdict` | FRI query-opening control (`query_phase_openings_and_proofs[0].values[0]`): every operation equal, rejected with "Query failed to verify: root mismatch", kind `Verdict` pinned, fib and zkop |
| minor: stage of a `Length` divergence vs the verdict's stage read as inconsistent | reports add "(of the first event only the longer transcript has)" / "(of the last event, after which only the verdicts differ)"; the shape verdict now says "verify_shard recorded N events, the last one in stage S" |

Gates rerun: unit 9/9 (`unit-fib-race-20261123T105156.log`); CPU-vs-CPU deterministic-grind fib (`cpu-fib-det-20261123T105226.log`: 2 runs equal, equal to the stored golden, 14/14 controls, peak 6.63 GiB, prove 8.55-9.02 s) and zkop (`cpu-zkop-det-20261123T105314.log`: same, 14/14, peak 16.65 GiB, prove 13.43-13.47 s); CPU race fib (`cpu-fib-race-20261123T105413.log`: both runs verify; repeat 1 vs 0 first diverges at event 42463, `GrindWitness` in `pcs` (both runs found the same GKR witness this time), golden vs run 0 at event 569, `GrindWitness` in `logup_gkr`); Metal fib det (`metal-fib-det-20261123T105500.log`: same `generate_col_index` stop, so the new Metal acceptance is exercised by unit tests only); `cargo +1.97.1 fmt --check`; clippy `-D warnings` with and without the deterministic-grind feature; C1 preflight (`scratch/sp1/W1/T2p/c1-preflight4/`: lockfile, audit 205 files, check cuda/hip/sycl pass). Not rerun: capture (unchanged), G-DET 20-run (prover unchanged).
