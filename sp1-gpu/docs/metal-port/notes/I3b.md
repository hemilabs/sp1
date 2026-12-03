# I3b: zerocheck DAG-bytecode interpreter (sequential and bivariate, tiers 32/64/128)

Date 2026-11-23. Branch `sp1metal/I3b` (worktree `/Users/user/zkminer/deps/sp1-wt-I3b`), from `zkminer/metal` @ `267aa802f` (W1b gate plus the I2a, I4a and I3a merges). Machine M5 Max, 36 GB, macOS 27.2.1, Apple metal 32023.922. Paths are relative to `sp1-gpu/crates/` unless absolute. Logs: `/Users/user/zkminer/scratch/sp1/W2/I3b/` (`logs/`, `gates-*`, `gir-mine*`, `stress*`, `mut/`, `t2p/`).

Commits: `0ec58abc9` (kernels, policy filter, tests, stress family), `f0262cae2` (profile stage, timing test), `6377c7a41` (this note), then fix round 1: `992d205a6` (merge of `zkminer/metal` `96c7cf4d9`, I1 and I2b) and the fix commit.

## Fix round 1 (2026-11-23)

Logs: `/Users/user/zkminer/scratch/sp1/W2/I3b/fix-r1/`.

| Review finding | Resolution |
|---|---|
| **(major)** `test_zerocheck_real_traces` was reported as passing and handed to T3 to flip; in a warm process it fails the pay-per-use timing assertion | **Corrected.** Re-run on this branch at `992d205a6` plus a temporary, uncommitted merge of `sp1metal/I4b` `91836dbd0` (table regenerated), plain exclusive `gpu-run`, `SP1_GPU_TEST_FIB_STDIN_N=10`: **3/3 runs FAIL** with "per-shard work scaled with machine size": 32.8 vs 83.2 ms (2.54x), 32.0 vs 83.7 (2.61x), 32.1 vs 84.5 (2.63x) (`integ-real-{1,2,3}.log`). Every proof verifies, so the kernels are correct; the round-0 "pass" (145.6 vs 140.7 ms) was a run whose small-machine zerocheck paid cold pipeline creation. Scratch-only experiments on the test (not committed; `exp-warmup.diff`): the upload is synchronous (`upload_compiled_bytecode` 67 ms for 122 chips, 2.75 s for 5,000, and a `synchronize_blocking` afterwards adds under 0.01 ms, `exp-sync.log`), so it is not pending GPU work. With one untimed zerocheck per machine first, the warm-up costs 32.6-32.8 ms (122 chips) and 82.8-84.4 ms (5,000 chips) and the timed zerocheck is **18.16-18.34 vs 18.13-18.27 ms**, test passes 2/2 (`exp-warmup-{1,2}.log`). So the steady state is pay-per-use, and the first zerocheck after an upload pays a one-time cost of about 14 ms (122 chips) and about 65 ms (5,000 chips) that grows with the flat bytecode buffers. The test row stays failing in T3; the cost is handed off (Hand-offs, "first-use cost"). In production `upload_machine_bytecode` runs once at prover construction, so this is once per process, not per shard. |
| (minor) vec4 deferred but the code comment still said I3b decides | `bivariate_nodes_per_pass_default`'s comment now says the vec4 port and measurement are I3d/W6's; the note says so too (What I3b delivers, Hand-offs) |
| (minor) `--scan-loops` never ran at O0 / auto-O0 | Ran on I3b's TU at O0 and auto-O0 (`gir-mine.sh` re-run after the merge, then `ir_scan.py --scan-loops` over both settings' `.i`): 29 loop sites, 20 `@sp1-loop`, 9 registered, **0 unreviewed** (`scan-loops-O0.log`; the stale-entry notes are other TUs' registry lines, absent because only this TU was scanned). Tiers unchanged: O0 A=S=P=I=0 Z=9, auto-O0 A=S=P=I=0 B=21 C=1073 (`gir-mine-{O0,auto-O0}.log`) |
| (minor) real-chip checks only in an integration tree with unmerged branches | I1 and I2b are now merged into this branch (`992d205a6`). Re-run with only I4b added temporarily (above): zerocheck lib proofs 5/5 (`integ-zc-lib.log`), `test_zerocheck_uniform_kernel_bit_identical` 1/1 (`integ-bit-identical.log`), real traces 0/3 (above). Only I4b remains unmerged; re-run after it lands (Hand-offs) |
| (minor) Linux cross check of the zerocheck crate said to be impossible | It runs: `cargo +1.97.1 check -p sp1-gpu-zerocheck --target x86_64-unknown-linux-gnu` rc=0 (`linux-zc.log`); `-p sp1-gpu-sys --tests` rc=0 (`linux-sys.log`). Round 0's ring build-script failure did not reproduce |
| (minor) `eprintln!` for the ignored `SP1_GPU_ZEROCHECK_BIV_G` | Now `tracing::warn!` behind a `std::sync::Once`, as the sibling `SP1_GPU_ZEROCHECK_UNIFORM` arm |
| (minor) merge notes out of date | Merged `zkminer/metal` `96c7cf4d9`: conflicts in `run_stress.sh` (both lines: `control smoke fields zerocheck zerocheck_seq x1`), the `metal_stress.rs` doc paragraph (both families described), `kernels/table.rs` regenerated (`gen_kernel_table.py`: 273 getters, 177 live, **133 ported, 66 live unported**; `--check` current; `test_gen_kernel_table.py` 18/18). With I4b also merged the table has 145 ported. No MSL header or kernel source changed in the merge, so the R17 stress and IR results below still apply to these bytes |
| (minor) the bivariate node-outer order costs about 5% vs CUDA's order | Recorded (Translation decisions, PARITY row, Hand-offs to I3d/W6 with the vec4 decision). The order stays for the R17 reason (no private accumulator array in a non-unrolled loop); the cost is the reviewer's measurement (`review-perf-r1/biv-order.log`), I did not re-measure it |
| (minor) G-PERF per-tier numbers could not show "stack size predicts speed" | `tier_timings` rewritten: inputs uploaded once, one untimed launch, then launch + sync timed (median and min of 21), and each tier above 32 also runs bytecode that fills the tier; `upload_case` timed separately. New numbers in Numbers below |

Re-run after the fixes: `metal_i3b` 7/7 (`i3b.log`), `tier_timings` twice (`i3b-timings.log`, `tier-timings-2.log`), `metal_stress` quick, `metal_kernel_table` 11/11, `metal_policy_arms` 2/2, `metal_audit` 2/2 (`sys-gate-tests.log`), zerocheck `prover::tests` 3/3 + `test_zerocheck_high_max_reg` + `core_machine_chunks_fit_the_metal_register_tiers` (`zc-prover-tests.log`), clippy metal and `SP1_GPU_BACKEND=none` (`clippy-{metal,none}.log`, `-D warnings`, no allow attributes), `cargo +1.97.1 fmt` on both crates, both Linux cross checks.

## What I3b delivers

PLAN §6 W2 row I3b: port the generic sequential and bivariate interpreter templates for register tiers 32/64/128; `vec4` only if measured faster; the H3 policy selects among them; host assert max_reg ≤ 128; register file a private `K regs[MAX_REGS]`; `zerocheck_coop_smem_cap` = 32 KB with the cooperative kernel off (PAR4); R17 shape needs 10³-run stress at -O2/-O0/-Oz plus IR gates; T2′/T3 zerocheck transcript equal on both fixtures; stack size per tier recorded. Plus E-W1-12's second bullet (filter `SP1_GPU_ZEROCHECK_BIV_G`).

**9 getters ported, all live.** Table: 273 declared, 177 live (unchanged, so `EXPECTED` is untouched), 118 ported (109 at the branch point, which includes I2a and I4a, + 9); live unported 81 (was 90). After the fix-round-1 merge of I1 and I2b: 133 ported, 66 live unported.

| File | Ported from | Getters |
|---|---|---|
| `sys/metal/kernels/zerocheck_seq.metal` (new) | `sys/lib/zerocheck/sequential.cu:50-121` (run_chunk_bytecode), `:123-224` (zerocheck_fused_sequential), `:542-616` (zerocheck_fused_sequential_bivariate), `:1123-1186` (instantiations) | `zerocheck_fused_sequential_{kb,ext}_{32,64,128}_kernel` (6), `zerocheck_fused_sequential_bivariate_kb_{32,64,128}_kernel` (3) |
| `zerocheck/src/prover.rs` (shared) | — | Metal arm: `SP1_GPU_ZEROCHECK_BIV_G` filtered to 1 (`bivariate_nodes_per_pass_for`, with a per-backend test); `metal_profile_stage("zerocheck")` at the entry of `zerocheck()` |

Already in place from H3 and I3a, verified here, not changed: the host assert max_reg ≤ 128 on Metal (`compile_chips`; `test_zerocheck_high_max_reg` and `core_machine_chunks_fit_the_metal_register_tiers` pass), `zerocheck_coop_smem_cap() == 32 KiB` with `coop_max_phys() == 0` (both cooperative kernels never chosen; `zerocheck_policy_on_this_backend`), the wave-uniform kernels off, and `pad_adj_coop`'s 32 KiB fallback (I3a).

**Not ported (PARITY, PAR4):** tiers 256/512/1024 (host refuses), the wave-uniform kernels (`_uniform_*`), the node-vectorised bivariate kernels (`_bivariate_vec{2,4,12}`, `vec4_uniform`), the cooperative kernels. **`vec4` was not ported, so not measured**: the row says "vec4 only if measured faster", and measuring needs a port. The scalar G = 1 path is the Metal default (H3), the override is now filtered (`bivariate_nodes_per_pass_for`), and **the decision is deferred, not taken**: porting and measuring `vec4`, and then raising the Metal default to 4 if it is faster, is handed to I3d/W6 (below; the code comment in `bivariate_nodes_per_pass_default` says the same).

### Translation decisions

- **Interpreter written out per kernel.** CUDA shares `run_chunk_bytecode(stc, ..., K (&regs)[MAX_REGS], lambda)` between the two kernels. Here the loop is written out in each kernel, so no function ever receives the private register file and no inlining decision can produce an out-of-line call that stores into it (PLAN 4.4 R17 defences). The only calls are field operations and the scalar header helpers `interp_load_pair`, `interp_load_quad`, `bivariate_node` (I3a's `zerocheck.h`). No lambdas.
- **Register file**: private `K regs[MAX_REGS]`, runtime indexed (E17 shape). Every register operand is masked to the tier (`& (MAX_REGS - 1)`, tiers are powers of two) and an operand at or above the tier sets a flag that raises `FAULT_INDEX` once per thread. Operand fields replaced by a forwarding flag (`A_PREV`/`B_PREV`) and the `out` of a `NO_STORE` instruction are not read or checked, as on CUDA.
- **Unknown opcode**: CUDA `__trap()`; here `FAULT_TRAP`, value zero, the walk continues (every thread must reach the block reduction's barriers). The request fails naming the kernel; the partials of that launch are unspecified (CUDA aborts the kernel).
- **Launch shape**: 1-D blocks only (CUDA's `threadIdx.x` stride and whole-block `partialBlockReduce`); otherwise `FAULT_SHAPE`, nothing written. Kernels are `simd32` (block reduction), so the launch check enforces a multiple of 32. Dynamic threadgroup memory: one extension element per SIMD-group, as the Rust launcher passes.
- **Bivariate node loop**: CUDA runs the 12 nodes inside the quadruple loop with `ext_t thread_acc[12]` (a private array in a non-unrolled loop) and reduces them afterwards. Here the node loop is outermost and each node is reduced right after its sum, so a thread keeps one accumulator. Each node's per-thread sum adds the same terms in the same quadruple order, the reductions are CUDA's tree, and field sums are exact (PLAN 4.13), so the partials equal CUDA's. With the launcher's tiles (one quadruple per thread, `ROWS_PER_THREAD = 1`), each quadruple is read once per node by the same thread in both orders. Tiles larger than the block (several quads per thread) are tested and correct. **Cost (review measurement, not mine):** a scratch variant in CUDA's order (quad loop outside, private `thread_acc[12]`, 12 reductions after; `review-perf-r1/cudaorder-variant.diff`, passes `bivariate_tiers_match_the_model`) was about 5% faster on the 86,016-quad × 12-node × 270-instruction case: minimum 6.02-6.12 vs 5.73-5.93 ms, and at tier 128 with all 128 registers used 6.78-6.83 vs 6.39 ms (`review-perf-r1/biv-order.log`, under load 12-14). The node-outer order stays because it keeps the R17 shape out (no private array in a non-unrolled loop); whether CUDA's order is safe on Metal (it would need the R17 stress and IR gates on that variant) is handed to I3d/W6.
- **Reductions**: `zc_block_reduce` (I3a; CUDA's `partialBlockReduce`), no compat.h `cg::reduce` on extension values (E-W1b-7). A barrier separates consecutive node reductions (CUDA's `block.sync()`); see mutation M8.
- **Index arguments**: `SP1_KERNEL_INDEX_ARGS` (SIMD-group kernels).
- **Parameters**: `constant FusedSeqParams<K>&` / `FusedBivParams&` in CUDA's argument order (9 pointers, u32, pointer / 8 pointers, u32, pointer). Instantiations are written out with literal `[[host_name("...")]]` (the table generator does not see macro-generated names).

## Tests

**`sys/tests/metal_i3b.rs`** (7 tests + 1 fault child + 1 ignored timing). Production path: getter, `cuda_launch_kernel` (table, embedded metallib PSO, packer, launch check), `cuda_malloc` memory, device structs holding `cuda_malloc` addresses. The CPU model is **`sys/tests/support/zc_seq.rs`** (shared with the stress family): CUDA's `run_chunk_bytecode` with forwarding, skipped stores, the assert walk, then the univariate (nodes {0,2,4}, inline GKR, eq weight, lambda) and bivariate (12 nodes of {0,1,2,4}², missing rows of a partial quadruple zero) reductions, in Plonky3 KoalaBear. Outputs are poisoned (0xa5); the first difference is reported.
- Random chunks: registers reused across the whole tier (the top register always stored), `A_PREV`/`B_PREV` with garbage (often out-of-tier) operand fields, `NO_STORE` with garbage `out`, 0-2 asserts per instruction, leaves on main and preprocessed columns, empty chunks, inline GKR widths on carrier chunks.
- Chips (main, prep, height): (7,3,64), (1,0,2) (one pair, a partial quadruple), (0,5,6) (partial last quadruple), (24,0,1000), (3,9,4100), (12,1,36), with a guard region after the last chip.
- `univariate_tiers_match_the_model`: 3 tiers × kb/ext × blocks/tiles (256/1024 = launcher, 96/384 three SIMD-groups, 32/1, 32/33, 64/256) × row limits below and above the chips' rows.
- `univariate_tiers_agree`: one 32-register case on all three tiers.
- `bivariate_tiers_match_the_model`: 3 tiers × (256/256 launcher, 96/300 several quads per thread, 32/32, 64/64 with a low row limit).
- `long_chunks_at_the_top_tier`: 1,500 and 3,000-instruction chunks at tier 128, kb, ext and bivariate.
- `every_tier_launches_with_the_launchers_block`: block 256 accepted by every PSO.
- `interpreter_faults_on_bad_bytecode` (child): stored register above the tier → "index", unknown opcode → "trap", 2-D block → "shape", for both kernel families, each naming the kernel; forwarded garbage operands raise nothing.
- `tier_timings` (ignored): G-PERF below; kernel-only (inputs uploaded once, untimed first launch, launch + sync per rep), with bytecode using 32 registers and, on tiers 64 and 128, bytecode filling the tier.

**Mutations** (`mut/run.sh`, `mut/mutations.log`): **11/12 killed**, 1 equivalent.

| Mutation | Result |
|---|---|
| M1 univariate `A_PREV` ignored | killed |
| M2 univariate `NO_STORE` ignored | killed |
| M3 bivariate one assert per instruction (`while` → `if`) | killed |
| M3b univariate one assert per instruction | killed |
| M4 univariate row limit ignored | killed |
| M5 univariate inline GKR preprocessed offset dropped | killed |
| M6 bivariate `full_quad` always true | killed |
| M7 bivariate `B_PREV` ignored | killed |
| M8 bivariate barrier between node reductions removed | survived: **equivalent** (only rank 0 uses its read of `shared[0]`, and only rank 0 writes `shared[0]` in the next reduction); the barrier stays so the other ranks' unused read is not a data race |
| M9 univariate unknown opcode not trapped | killed (fault child) |
| M10 bivariate stored register above tier not checked | killed (fault child) |
| M11 univariate eval point fixed to 0 | killed |

**Stress family `zerocheck_seq`** (`sys/tests/metal_stress.rs`, T1's file, additive; added to `run_stress.sh`'s default): all 9 kernels on five chips (tallest 1,024 × `SP1_STRESS_N/2^20` rows) with 2 chunks of 256 instructions each, raw dispatch as the runtime does (`set_bytes` params, fault word at 30, `use_resource`, block 256, PSO max threads ≥ 256 asserted), every rep compared with rep 0 and the CPU model. `stress_zerocheck_seq_quick` (3 reps) runs in the normal suite.

**Crate-level and real-trace checks.** In this branch alone the zerocheck lib tests that prove and verify stop at I4b's `jagged_fold_metadata_kernel` (as at I3a). To exercise the interpreter on real chips, a **scratch integration tree** (detached, never committed; removed afterwards) merged this branch with the committed `sp1metal/I4b` `9979a6d07`, `sp1metal/I1` `e5ebf95f6` and `sp1metal/I2b` `3ca2577c8` (table regenerated on each conflict; run_stress.sh/metal_stress.rs doc conflicts with I1 taken from both). Results there:
- `test_zerocheck_function_verify`, `..._tiny_chip`, `test_zerocheck_linear_sub`, `test_zerocheck_public_coeff`, `test_zerocheck_extra_wide`: **5/5 pass** (proof verified by the CPU verifier), also with `SP1_GPU_ZEROCHECK_LEGACY_FIRST_ROUNDS=1` (the kb univariate kernels instead of the bivariate first rounds) 3/3 (`logs/integ-zerocheck-lib.log`). Those chips compile to Sequential chunks (max_reg 8-9, `SP1_GPU_DEBUG_MAXREG`), so the tier-32 kernels run.
- `test_zerocheck_real_traces` (real RISC-V core traces of the T3 fibonacci stand-in, 36-chip cluster against the 122-chip and a 5,000-chip machine): reported as a pass in round 0 (`logs/integ-real-traces.log`, 145.6 vs 140.7 ms: a cold first run). **Wrong: it fails in a warm process** (proofs verify, the pay-per-use timing assertion fails, 2.5-2.6x); see Fix round 1.
- `test_zerocheck_uniform_kernel_bit_identical`: **pass**; on Metal the uniform/coop settings are ignored, so it is 10 proofs of the same shard compared byte for byte (bivariate and legacy first rounds) plus verification (`logs/integ-bit-identical.log`).
- **T2′ zerocheck stage in deterministic-grind mode, both fixtures** (`T2P_DET=1 t2p.sh metal fib|zkop` in the integration tree, `t2p/`). The Metal shard proof now runs commit, LogUp-GKR, zerocheck and jagged eval, then stops at basefold (`batch_koala_bear_base_ext_kernel`, I5), so the harness's own transcript comparison (it re-verifies a whole proof) cannot run yet. A scratch-only hook (`t2p/integ-dump-patch.diff`, env `I3B_DUMP_ZC`) wrote `main_commitment`, `logup_gkr_proof`, `opened_values` and `zerocheck_proof` as JSON right after `zerocheck()`, compared field by field with the CPU golden `cpu-det/proof.bin`:

  | Fixture | main_commitment | logup_gkr_proof | opened_values | zerocheck_proof | Repeats |
  |---|---|---|---|---|---|
  | fib (36 chips, 22 rounds) | equal | equal | **equal** | **equal** | 4/4 identical (sha1 `6d50547e`) plus 4 timing runs identical |
  | zkop shard 0 (34 chips, 22 rounds) | equal | equal | **equal** | **equal** | 2/2 identical (sha1 `9f49757a`) plus 4 timing runs identical |

  Positive control: with the bivariate accumulation mutated (`acc * w + w`), fib's `opened_values` and `zerocheck_proof` differ and the earlier stages stay equal. This is the stage equality the row asks for, measured on the real fixtures; the harness's own event-by-event acceptance (`t2p_metal`) needs I5.

**T3 rows to flip** (from `unported: jagged_fold_metadata_kernel` to pass once I4b merges; I1 is merged, as measured with I4b added temporarily in fix round 1): `tests::test_zerocheck_extra_wide`, `test_zerocheck_function_verify`, `test_zerocheck_function_verify_tiny_chip`, `test_zerocheck_linear_sub`, `test_zerocheck_public_coeff`, `test_zerocheck_uniform_kernel_bit_identical` (6 rows). **`test_zerocheck_real_traces` goes to fail, not pass**: its proofs verify but its pay-per-use timing assertion fails (2.5-2.6x, the first-use cost in Hand-offs). On this branch alone all 7 still stop at I4b's kernel.

## Gates run

| Gate | Command / setting | Result |
|---|---|---|
| G-BX | `gpu-run --light cargo test --release -p sp1-gpu-sys --test metal_i3b` (`logs/i3b-1.log`) | 7/7 (fault child and timing ignored by design) |
| G-BX crate / real traces / T2′ stage | integration tree (above); fix round 1: this branch + I4b temporarily | zerocheck lib 5/5 (+3/3 legacy), bit-identical 1/1; zerocheck stage equal to the CPU golden on fib and zkop in deterministic-grind mode (round 0 tree). **Real traces 0/3** in fix round 1 (pay-per-use timing; proofs verify) |
| G-DET | test binary 20× (`--test-threads=4`), then `SP1_METAL_RESIDENCY=heap` and `=set` (`logs/det.log`) | 20/20, heap 1/1, set 1/1 runs all green |
| G-DET stress (R17) | `STRESS_ONLY="control zerocheck_seq" run_stress.sh … 1000`, one level per run: O2, O0, Oz, auto-O2, auto-O0, auto-Oz, plain `gpu-run` (`stress-*.out`, `stress/<level>/`) | **all 9 kernels 0/1000 differ from rep 0 and 0/1000 from the CPU at all 6 levels.** Race control 999/1000 at every level; `r17-index-init` 0/0; the R17 defect reproducer **present** at O2 and auto-O2 (wrong 1000/1000), not seen at the others (as I3a); pipeline audit of each level's variant library ok |
| G-IR (full tree) | `metal_gates.sh`, `GATES_SETTINGS` = O2, Oz, auto-O2, auto-Oz one per run, `SP1_METALLIB` = the cargo-built library (`gates-*`) | all PASS: selftest, table-check, table-selftest, ir, audit, lib, loops; **prod PASS** at O2 (134 kernels, byte-identical to the O2 library built by the gate) |
| G-IR (I3b's TU, all 6 settings) | the full-tree O0 run hit the 10-minute limit on a loaded machine (load 9-14; `gates-O0.out`), so `gir-mine.sh` emits I3b's TU with the gate's flags and runs `ir_scan --fail-tiers ASPI`, `metal_audit` on IR and on a linked metallib, `--scan-metallib`, and an i128 grep (`gir-mine-*.log`); `--scan-loops` ran in the full-tree runs and, in fix round 1, on this TU at O0 and auto-O0 (0 unreviewed of 29 sites) | A=S=P=I=0 at every setting. Informational: O0 Z=9; auto-O2 C=54; auto-Oz C=60; auto-O0 B=21 C=1073 (the compiler-inlining variant outlines the field ops inside the interpreter; I3a had B=8 at auto-O0). Audit: 9 kernels, tg 0 static, 0 lane/simd32/i128 findings; `--scan-metallib` 0 findings at every setting |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1 … --test metal_i3b -- --test-threads=1` (`logs/gval.log`) | 7/7; validation banners only, no validation message, fault or pointer report |
| G-MEM | `zz_memory_report`, suite `--test-threads=1` (`logs/gmem.log`) | peak allocator GPU-resident 3,653,632 B, peak device allocated 4,472,832 B; `phys_footprint` 334,267,040 B (lifetime peak 334,283,424 B) |
| GPU gate tests | `metal_audit` 2/2, `metal_stress` quick 3/3, `metal_kernel_table` 11/11, `metal_policy_arms` 2/2 (65 sites, 65 armed: the new `BACKEND` site is armed) | pass |
| All sys binaries | `gpu-run --light cargo test --release -p sp1-gpu-sys --lib --tests --no-fail-fast` (`logs/sys-tests.log`) | all pass except `free_live_blocks` (2 GiB, over `--light`); it passes 1/1 under plain `gpu-run` (`logs/free-live-blocks.log`) |
| Zerocheck policy | `prover::tests::*`, `test_zerocheck_high_max_reg`, `core_machine_chunks_fit_the_metal_register_tiers`; `ffi_layout` 7/7, `column_tile_oracle` 1/1 | pass |
| Clippy | `-p sp1-gpu-sys -p sp1-gpu-zerocheck --no-deps --all-targets --all-features -D warnings -A incomplete-features`, `SP1_GPU_BACKEND` metal and `none` (`logs/clippy-*`) | pass, pass; no allow attributes |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -p sp1-gpu-zerocheck` | applied, clean |
| G-REG Linux | `cargo +1.97.1 check -p sp1-gpu-sys --tests --target x86_64-unknown-linux-gnu` and `cargo +1.97.1 check -p sp1-gpu-zerocheck --target x86_64-unknown-linux-gnu` (fix round 1: `fix-r1/linux-{sys,zc}.log`) | both pass. (Round 0 said the zerocheck cross check stops in `ring`'s build script; it did not reproduce.) |
| C1 (Docker Linux/Windows) | not run: owner-blocked (E-W1b-1) | open |

## Numbers (measured; machine not quiet: load average 9-14 from other agents)

- **PSO limits**: every one of the 9 pipelines has `maxTotalThreadsPerThreadgroup` 1024, execution width 32, static threadgroup memory 0 (`logs/metal-audit.log`). The launcher's block of 256 fits.
- **Private register file per thread** ("stack size", from the IR allocas; Metal exposes no per-PSO spill size): kb tiers 128 / 256 / 512 B, ext tiers 512 / 1,024 / 2,048 B, bivariate 128 / 256 / 512 B. No other private array.
- **Per-tier kernel time** (fix round 1 `tier_timings`: kernel only, launch + sync, median (min) of 21, block 256, 270 instructions, 4 chunks per chip; two runs, load 10-15, `fix-r1/i3b-timings.log`, `fix-r1/tier-timings-2.log`; run 1 / run 2 medians). kb and ext: 172,032 rows × 3 nodes; bivariate: 86,016 quads × 12 nodes.

  | Kernel | tier | regs used | kernel ms (run 1 / run 2) |
  |---|---|---|---|
  | kb | 32 | 32 | 2.58 / 2.60 |
  | kb | 64 | 32 / 64 | 2.55 / 2.59, 2.60 / 2.63 |
  | kb | 128 | 32 / 128 | 2.56 / 2.60, **2.74 / 2.77** |
  | ext | 32 | 32 | 5.62 / 5.65 |
  | ext | 64 | 32 / 64 | 5.62 / 5.63, **6.25 / 6.19** |
  | ext | 128 | 32 / 128 | 5.65 / 5.64, **6.31 / 6.29** |
  | bivariate | 32 | 32 | 6.03 / 6.05 |
  | bivariate | 64 | 32 / 64 | 6.04 / 6.07, 6.26 / 6.23 |
  | bivariate | 128 | 32 / 128 | 6.05 / 6.09, **6.92 / 6.90** |

  `upload_case` alone: 0.55-0.87 ms (kb, bivariate; one 1.34 ms outlier), 2.31-2.40 ms (ext). Reading: the **size of the private register file alone does not change the time** (same 32-register bytecode on tiers 32/64/128 within 0.05 ms), but **bytecode that fills the tier is slower**: +7% (kb 128), +10-12% (ext 64/128), +14% (bivariate 128) over the 32-register bytecode on the same PSO. Which part is the larger register working set and which the bytecode itself (different random chunks per register count) is not separated here. Real core chips reach max_reg 94 and run at tier 128. Round 0's figures (3.19 / 8.2 / 6.6 ms) included the case upload and download on every rep and are superseded.
- **Zerocheck stage on the fixtures** (integration tree, `t2p/perf/`, wall time of `zerocheck()` including its final sync): fib 38.3-39.0 ms (3 runs), zkop shard 0 66.2-67.5 ms (3 runs). With `SP1_METAL_PROFILE=1` (slower launches, E-W1b-6; counts only): stage "zerocheck" has 23 host waits, 25 readbacks, 174 launches, 49 staged uploads, 0 faults on both fixtures. The counter omits the waits E-W1b-6 lists (stream destroy, back-pressure, settle).

## Verified vs assumed

- **Verified (M5 Max, macOS 27.2.1 only):** bit-exactness against the CPU model on the shapes above; determinism over 20 process runs and 1,000-rep stress at 6 codegen settings with a sensitive gate; residency in heap and set modes; shader validation; every fault path; real-chip bytecode through the full zerocheck (proofs verify; fib and zkop stage outputs equal the CPU golden, repeat-identical) in the round-0 integration tree with the then-unmerged I1, I2b and I4b; in fix round 1 on this branch (I1 and I2b merged) with only I4b added temporarily: zerocheck lib proofs 5/5 and bit-identical 1/1. **Not verified / failing:** `test_zerocheck_real_traces` fails its timing assertion (proofs verify); the cause is a one-time first-use cost after the bytecode upload (measured as above), not per-shard work.
- **Assumed:** M1-M4 and macOS 26 (P1-M14 still pending). That I4b merges as tested (the integration verdicts must be re-run on `zkminer/metal` after it merges; the commands are in Hand-offs). What the first-use cost is made of (GPU first touch of freshly written pages, residency commit, or something else) is not established; only its size and that a warm-up removes it are measured. The `vec4` question (not measured). Performance on a quiet machine (the numbers above were taken under load and are informational).

## Shared-file changes (minimal, additive; for the merge)

| File (owner) | Change | Merge note |
|---|---|---|
| `sys/src/metal/kernels/table.rs` (H2, generated) | regenerated: 9 entries Ported | **On a conflict, regenerate; never merge by hand** (E-W1b-3). 273 declared / 177 live unchanged, so `EXPECTED` (both places) is untouched |
| `sys/tests/metal_stress.rs` (T1) | module doc line; `zerocheck_seq` family plus quick test appended (includes `support/zc_seq.rs` by `#[path]`) | additive. I1 also appends a family and edits the same doc paragraph: keep both |
| `tools/metal/run_stress.sh` (T1) | `zerocheck_seq` added to the default families (two lines) | I1 adds `x1` on the same two lines: keep both (`control smoke fields zerocheck zerocheck_seq x1`) |
| `zerocheck/src/prover.rs` (shared with I3a) | `bivariate_nodes_per_pass_for` (BIV_G filter, Metal arm, H3 citation, `tracing::warn!` once) and its test lines; the default's comment (vec4 → I3d/W6); `metal_profile_stage("zerocheck")` | small, additive |

New files: `sys/metal/kernels/zerocheck_seq.metal`, `sys/tests/metal_i3b.rs`, `sys/tests/support/zc_seq.rs` (a subdirectory, so not a test target). No change to `build.rs`, `sys/src/metal/mod.rs`, any `Cargo.toml` or `PARITY.md`. No new crate. Gating: the MSL is compiled only by the Metal build; the new test and the stress additions sit in files gated `#![cfg(all(target_os = "macos", metal_backend))]`; the BIV_G filter is behind `backend == "metal"` (CUDA, HIP, SYCL keep 1/2/4/12, default 4; the per-backend test checks it); the profile-stage call is `cfg(target_os = "macos")` and a no-op unless `metal_backend` (I2a's pattern). CUDA/HIP/SYCL/Windows behaviour is unchanged.

## PARITY.md rows to add / change (I3b)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Zerocheck interpreter `zerocheck_fused_sequential_{kb,ext}_{32,64,128}`, `_bivariate_kb_{32,64,128}` | ported | ported (closes their "Unported" rows) | closed |
| §1 row "Zerocheck bivariate G default (`SP1_GPU_ZEROCHECK_BIV_G`)": change Metal to "1 (generic tiered); other values ignored with a warning", item "PAR4 (vec kernels); vec4 measurement I3d/W6" | 4 (vec4) | 1 | PAR4 |
| §2 row "`SP1_GPU_ZEROCHECK_BIV_G=2/4/12` still honoured on Metal" (H3 review) | — | **closed by I3b**: filtered to 1 on Metal | closed |
| Interpreter register operand above the tier | out-of-bounds private-array access | masked to the tier, `FAULT_INDEX`, the request fails naming the kernel | none |
| Interpreter unknown opcode | `__trap()` aborts the kernel | `FAULT_TRAP`, value zero, the walk finishes (barriers), the request fails | none |
| Interpreter with a 2-D/3-D block | assumed 1-D | `FAULT_SHAPE`, nothing written | none |
| Bivariate interpreter accumulation order | 12 private accumulators, reduced after the row loop | node loop outside, one accumulator reduced per node (same partials); about 5% slower than CUDA's order in a review measurement, kept for R17 | I3d/W6 |
| First zerocheck after a machine-bytecode upload | (not measured on CUDA) | one-time ~14 ms (122 chips) / ~65 ms (5,000 chips) extra, steady state pay-per-use; `test_zerocheck_real_traces` fails its 1.5x assertion | H1e / I3d (hand-off) |
| Remaining unported live getters | — | 66 on this branch after the I1/I2b merge (81 before it) | I-items, PAR13 |

## Hand-offs

- **Merge order / re-check**: I1 and I2b are merged into this branch (fix round 1). After I4b merges, re-run on `zkminer/metal`: `cargo test --release -p sp1-gpu-zerocheck --lib -- test_zerocheck_function_verify test_zerocheck_linear_sub test_zerocheck_public_coeff test_zerocheck_extra_wide` (light), `SP1_GPU_TEST_FIB_STDIN_N=10 … test_zerocheck_real_traces test_zerocheck_uniform_kernel_bit_identical` (plain `gpu-run`), after `SP1_SKIP_PROGRAM_BUILD=true` and `tools/metal/t3/prepare_elfs.sh <target>`.
- **I5 / I6 (T2′)**: the Metal fib and zkop shard proofs now get through zerocheck and jagged eval and stop at `batch_koala_bear_base_ext_kernel`. Once I5 lands, `T2P_DET=1 t2p.sh metal fib|zkop` gives the harness's own event-by-event acceptance; I3b's stage equality (above) should show as no divergence in stages `logup_gkr` and `zerocheck`. The scratch hook `t2p/integ-dump-patch.diff` is a quick stage check until then; it is not for merging.
- **I3d / W6**: `vec4` (and the per-chip AOT specialisation) are the measured-decision items; I3b deferred the vec4 decision (G = 1 forced on Metal by the BIV_G filter; raise `bivariate_nodes_per_pass_default("metal")` to 4 only if vec4 is ported and measures faster). Also the bivariate loop order: CUDA's quad-outer order with `thread_acc[12]` measured about 5% faster in review (`/Users/user/zkminer/scratch/sp1/W2/I3b/review-perf-r1/cudaorder-variant.diff`, `biv-order.log`) but reintroduces a private array in a non-unrolled loop, so it needs the R17 stress (10³ reps at all 6 settings) and IR gates before it can replace the current order. Baseline numbers: the kernel-only per-tier times and fixture stage times above; 23 host waits per zerocheck stage.
- **First-use cost after the bytecode upload (H1e residency/allocation, with H3/I3d for the zerocheck side)**: the first `zerocheck()` after `upload_compiled_bytecode` pays about 14 ms (122-chip machine) and about 65 ms (5,000-chip machine) more than the steady state (18.1-18.3 ms for both), so `test_zerocheck_real_traces` fails its pay-per-use assertion (32-33 vs 83-85 ms). The upload itself is synchronous (a sync after it adds nothing). Measured with a scratch warm-up (`/Users/user/zkminer/scratch/sp1/W2/I3b/fix-r1/exp-warmup.diff`, `exp-warmup-*.log`). Options: pre-touch or make the flat buffers resident at upload on Metal (for example one small kernel or blit reading every buffer page, or committing the residency change at upload time), or a warm-up in `upload_machine_bytecode`; then re-run the test 3× in a warm process. Not a correctness issue (proofs verify) and in production paid once per process.
- **T1**: `make metal-gates` at O0 over the whole tree exceeds 10 minutes under load (I3a saw the same). A TU filter in `metal_gates.sh` would replace `gir-mine.sh` (`/Users/user/zkminer/scratch/sp1/W2/I3b/gir-mine.sh`). The 3 stale `compat.h` entries in `loops_reviewed.txt` (E-W1b-7) are still there; I3b did not touch the registry.
- **T3**: once I4b is merged, flip the 6 zerocheck lib rows above to pass and `test_zerocheck_real_traces` to **fail** (timing assertion, first-use cost above), not pass.
