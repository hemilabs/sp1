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
- Stages: the replay drives `verify_shard`'s public steps one at a time: `vk` (`observe_into`), `header` (public values, main commitment, chip heights and names), `logup_gkr` (`LogUpGkrVerifier::verify_logup_gkr`), `zerocheck` (`ShardVerifier::verify_zerocheck`), `pcs` (`JaggedPcsVerifier::verify_trusted_evaluations`: jagged sumcheck, jagged eval, stacked basefold, FRI, PoW, queries). A round is a run of observes followed by its run of samples inside a stage (one sumcheck/GKR/FRI round).
- Guards on every replay: (1) the staged replay records the same operations as one full `verify_shard` call with the same verdict (it is ~60 lines that mirror `verify_shard`; a drift fails); (2) the plain verifier with the plain challenger gives the same verdict and ends in the same sponge/input/output state as the recording one.
- Divergence kinds: `Mismatch`, `Length` (one verifier stopped there), `GrindWitness` (the observed witness right after equal `grind` markers differs: allowed outside the deterministic-grind mode, everything after it differs).

Consequence: a Metal run that does not produce a proof gives no transcript. Today it stops at the first unported kernel (an abort, see below); once W2 produces proofs, wrong ones are localised by stage and round. If a W2 item needs the transcript of a Metal prover that crashes mid-shard, a prover-side recorder for the Metal prover only (the GPU prover is generic over `GC`; it needs `DeviceGrindingChallenger`, `FromChallenger`, `FromHostChallengerSync` impls for the wrapper and a state-based realignment after device segments) is the follow-up; it was not needed for this gate.

### Fixtures (E-W0-1, E-W1-5)

| Fixture | Guest, input | Run | Shard 0 | Trace area (main + prep.) |
|---|---|---|---|---|
| `fib` | `fibonacci-sp1-guest`, 208000 | 1,044,966 cycles, 1 record | the whole run | 42,234,176 |
| `zkop` | `zkop-mix-sp1-guest`, 200 (the worker's warm-up input) | 3,289,451 cycles, 2 records | 2,492,826 CPU events, Global 16,672 rows | 133,906,320 |

- Both pin `sharding_threshold.element_threshold = 134217728` (2^27) and `shard_size = 2^24` in the `SP1CoreOpts` the record is executed with (the GPU worker's `try_local_gpu_opts` shape, with the fixture's threshold instead of the tier's 2^28: the CPU path at 2^28 would need more host memory than one heavy slot allows). The provers then prove that one record, so `ELEMENT_THRESHOLD`/`SP1_GPU_ELEMENT_THRESHOLD` cannot differ between them. The Metal prover's trace buffers come from its tier (2^28 elements), larger than the shard.
- **Two records of one shard.** The CPU prover needs `global_dependencies_opt = false` (the Global chip's byte lookups are counted in `generate_dependencies`, `crates/core/machine/src/global/mod.rs:101`); the GPU prover needs `true` (its tracegen counts them, `jagged_tracegen::update_global_dependencies`, G0 note). A record proven by the wrong prover would have wrong Byte multiplicities. Capture executes both and checks they are the same shard (cycle count, public values, and hashes of the global-interaction, add, memory init/finalize, local memory, instruction fetch and precompile events).
- **The record is not stored.** `ExecutionRecord::byte_lookups` is a `HashMap` with struct keys, which JSON cannot hold, and bincode is not a dependency here. Every run re-executes the guest (0.2-0.3 s) and asserts the manifest's ELF sha256, input, threshold, shard and record summary. Capture runs the execution twice more and checks it is deterministic.
- `restore.sh <worktree>` rebuilds the manifests and the CPU goldens.

## Results

| Run | Result |
|---|---|
| unit tests (`t2p.sh unit`): `recording_challenger_is_transparent` (200 random programs over observe, digest observe, ext observe, sample, ext sample, sample_bits, check_witness, variable-length slices: same outputs and final state as the plain challenger), `recording_grind_matches_plain_grind_check`, `recording_clones_are_forks`, `divergence_reports_stage_round_and_kind` (stage, round, kind, report, text round trip) | 4/4 pass |
| `capture fib`, `capture zkop` | pass; CPU and GPU records agree; re-execution deterministic |
| **CPU-vs-CPU, deterministic-grind mode, fib** (`T2P_DET=1 t2p.sh cpu fib`) | 2 runs: transcripts equal, proof bytes equal; replay guards pass; 7/7 positive controls; golden written. Then `T2P_REPEAT=3`: equal to each other and to the stored golden |
| **G-DET, fib, 20 runs** (`T2P_DET=1 T2P_REPEAT=20`) | 20/20 transcripts and proof bytes identical, equal to the stored golden (`cpu-fib-det-20261123T095256.log`, 193.7 s) |
| **CPU-vs-CPU, deterministic-grind mode, zkop** | 2 runs equal (transcripts and bytes); 7/7 positive controls; a later run equals the stored golden |
| CPU, first-wins grind (race) mode, fib | 2 runs: first divergence at event 569, `GrindWitness`, stage `logup_gkr` (the GKR PoW, 12 bits); proof bytes differ. As expected (E1) |
| `compare` race golden vs det golden | first divergence at event 569 (`GrindWitness`): race witness 72826921, deterministic witness 77 (the smallest) |
| Metal, fib, deterministic mode (`t2p.sh metal fib`) | stops in setup (preprocessed jagged tracegen) at the first unported kernel: "Metal kernel `generate_col_index` ... is not ported to MSL yet" (abort, exit 134). Expected until the W2 items port it; the harness is ready for the comparison |
| Metal under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` | same stop, no validation message, no pointer/residency report before it |

Transcript shapes (both deterministic goldens; 3 grind checks each: LogUp-GKR, basefold batch, FRI):

| Fixture | vk | header | logup_gkr | zerocheck | pcs | total events |
|---|---|---|---|---|---|---|
| fib | 32 | 536 | 32,845 | 7,633 | 1,991 | 43,037 |
| zkop | 32 | 496 | 32,603 | 7,389 | 2,271 | 42,791 |

Positive controls (proof mutated in one field; the harness must name that stage, the mutated proof must fail, and the later zerocheck round must diverge later). fib, all pass:

| Mutation | First divergence | Verdict of the mutated proof |
|---|---|---|
| `main_commitment[3] += 1` | event 222, `header`, round 0 (Mismatch) | logup_gkr: invalid proof of work witness |
| GKR `round_proofs[0].numerator_1` | event 17253, `logup_gkr`, round 13 (Length) | inconsistent evaluation at round 0 |
| GKR `round_proofs[mid].numerator_1` | event 20793, `logup_gkr`, round 188 | inconsistent evaluation at round 10 |
| zerocheck `univariate_polys[0]` | event 33425, `zerocheck`, round 1 | inconsistency with claimed sum |
| zerocheck `univariate_polys[3]` | event 33497, `zerocheck`, round 4 | sumcheck round inconsistency |
| jagged sumcheck `univariate_polys[2]` | event 41122, `pcs`, round 3 | sumcheck round inconsistency |
| jagged `merkle_tree_commitments[1]` | event 41090, `pcs`, round 1 | incorrect table sizes |

Harness mutation: removing the main-commitment observe from the staged replay is caught by guard 1 ("the staged replay drifted from verify_shard", `scratch/sp1/W1/T2p/mutation/`). Reverted.

### Numbers (measured here, CPU path, single process under `gpu-run --huge`)

| Fixture | CPU setup | CPU prove (shard) | replay + guards | peak RSS |
|---|---|---|---|---|
| fib (2^20 cycles) | 0.41-0.43 s | 8.66-9.01 s | 0.24-0.28 s | 6.63-6.68 GiB |
| zkop shard 0 | 0.41-0.42 s | 13.30-13.55 s | 0.25 s | 16.65 GiB (`ru_maxrss`; `/usr/bin/time` 17.88 GB) |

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
| G-REG | `cargo +1.97.1 fmt -p sp1-gpu-shard-prover`; `cargo clippy --release -p sp1-gpu-shard-prover --no-deps --all-targets -- -D warnings -A incomplete-features` clean (without `--no-deps` the run stops on the pre-existing `slop-whir` lint, as in X2/X5); no allow attribute added. The test file is macOS-only, the new dev-dependencies are in a macOS target table and no manifest enables a feature; `sp1-gpu/scripts/c1-preflight.sh` on the committed tree: see "C1 preflight" below. Docker CUDA/HIP/SYCL/Windows: C1 at the gate |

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

- **Every W2 IOP item (I1, I2a-c, I3a-b, I4a-b, I5) and I6/V4/V5**: after porting, run `T2P_DET=1 sp1-gpu/tools/metal/t2p/t2p.sh metal fib` (then `zkop`). The report names the first divergence by stage and round against `cpu-det`; in deterministic mode the proof bytes must equal `cpu-det/proof.bin`. The Metal run currently stops at `generate_col_index` (jagged tracegen in setup; the T3 list has it under `generate_col_index (kernels)`).
- **V5 / recursion**: the harness covers the core `RiscvAir` shard; compress/shrink/wrap need their own `CoreSC` equivalent (the `RecordingGC` pattern carries over for the KoalaBear contexts; wrap needs a MultiField32 recording challenger).
- **I2c** (device GKR rounds) and **I4b** (device jagged assist): their device-side observes are invisible to the prover but fully visible to this harness through the proof.
- **P1-ELF/ZS5**: the fixtures depend on the CI ELFs in `~/zkminer/fixtures/sp1/elf` (sha256 checked at every run; artifact expiry E-W0-16).

Verified vs assumed:
- Verified: recording challenger transparency (unit test and, on every replay, final-state equality with the plain verifier); staged replay equals `verify_shard`; determinism of the CPU prover in the deterministic-grind mode (20 runs); CPU and GPU records of each fixture describe the same shard (summary hashes).
- Assumed: that every divergence of the Metal prover's internal transcript shows in its proof (true for Fiat-Shamir: the verifier recomputes every challenge from the proof); that the summary fields cover every event list the two records could disagree on (they differ only in the Global byte lookups by construction).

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
