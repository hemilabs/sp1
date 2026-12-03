# T1b: G-IR tooling follow-ups (scalarised one-element arrays, stale registry entries, split gate runs)

Date 2026-11-24 (local 2026-11-23). Branch `sp1metal/T1b` (worktree `/Users/user/zkminer/deps/sp1-wt-T1b`), from
`zkminer/metal` @ `b0956ea78` (the W2->W3 gate). Machine M5 Max, 36 GB, macOS 27.2.1 (26B131), Apple `metal`
32023.922, python3 3.9.6 (CLT). Paths are relative to `sp1-gpu/` unless absolute. Logs:
`/Users/user/zkminer/scratch/sp1/W3/T1b/` (`gates/` is the split gate run, `exp/` the linker experiment,
`w2-lib-O0-recheck.log` the rescan of the W2 gate libraries).

Source of the work: PLAN "Errata after Wave 2" E-W2-5 (the tooling owner normalises the scalarised form in
`norm_inst`, with a control; the O0 steps run within the 10-minute limit with `IR_SCAN_JOBS` and a per-setting
split) and E-W1b-7 (prune the 3 stale `compat.h` registry entries). This is tooling only: no CUDA/HIP/SYCL
source is ported, no Rust, kernel source, build script, kernel table, Cargo file or PARITY.md is touched.

## What changed

| Requirement | Where | Status |
|---|---|---|
| Fold the linker's scalarised one-element array in `norm_inst` | `tools/metal/ir_scan.py` (`ONE_ELEM_GEP_RE`, `fold_scalarised`, `norm_inst(t, fold=True)`, `ir_bodies(.., fold)`, `scan_metallib(.., fold)`) | done. `getelementptr [inbounds] ([1 x T], [1 x T] [addrspace(N)]* @X, i32/i64 0, i32/i64 0)` is rewritten to `@X.0` on both sides before comparing. Only that form: array length 1, both indices constant 0, the same element type in both type operands. `[N x T]` with N > 1, any non-zero index, `@X.1`, the unscalarised name `@X`, or another global's name still differ. `fold=False` restores the old comparison (used by the controls). |
| Positive and negative control | `tools/metal/controls/ctl_tg_scalar.metal`, `tools/metal/test_tools.py` | done, see below |
| `make metal-gates` lib passes at O0 / auto-O0 | split gate run below | **PASS**: `lib-O0` and `lib-auto-O0` 0 findings (kernels 171 modules, tests 47 modules) |
| Prune the 3 stale `compat.h` entries (E-W1b-7) | `tools/metal/loops_reviewed.txt` | done. The word-shuffle (x4), `cg::reduce` and atomicCAS (x4) entries are removed; X1's inline `@sp1-loop` markers in `include/compat.h` cover all 9 sites. A comment in the registry keeps K1's warning (`cg::reduce` with `kb31_extension_t` is tier S at auto-O0 and lane-unproven at -O2; the marker does not make that instantiation safe). `--scan-loops` now prints no stale-entry note: 257 sites, 243 marked, 14 registry, 0 unreviewed. |
| O0 steps within 10 minutes | `tools/metal/metal_gates.sh`, `tools/metal/Makefile`, `tools/metal/README.md` | done. `GATES_STEPS` selects steps (`selftest table ir audit lib loops prod`, default all, unknown names rejected). `IR_SCAN_JOBS` defaults to min(8, CPUs) inside the script (exported for `ir_scan.py`). Each step's result and time go to `LOG/status/<step>`. Every invocation rebuilds `LOG/summary.txt` from all status files of that log dir: one line per step with its time, `MISSING` for a step of the six settings that has not run, and a `verdict:` line (PASS only when every step passed; a skipped `prod` is not a pass). The exit status covers this invocation's steps. Make targets: `metal-gates-common`, `metal-gates-setting S=<s> [STEPS=..]`, `metal-gates-final`. An unsplit `make metal-gates` behaves as before, with the new summary format. |

### Why the fold is exact

At -O0 the TU keeps a static `threadgroup uint x[1]` as a `[1 x i32]` global and reads element 0 through a
constant GEP. The metallib link step runs the global optimiser, which replaces the array with a scalar global
`@x.0` (`internal unnamed_addr addrspace(3) global i32`) and every `gep(@x, 0, 0)` with `@x.0`. Both name the
same 4 bytes. Reproduced on this toolchain in `exp/tg1.{ll,dis}` (the production kernel's case:
`jagged_fold_metadata_kernel`'s `bid_s` and `previous_sum`, E-W2-5). The linker also scalarises a constant-indexed
`[2 x i32]` (`exp/tg2.dis`: `@slot.0`, `@slot.1`). That case is **not** folded: E-W2-5 asks for the one-element
form and no production kernel shows the wider form. A kernel that does would get a `--scan-metallib`
finding and extend the fold (hand-off below).

Assumed, not verified: the TU never defines its own global `@X.0` next to a `[1 x T]` global `@X` used at
element 0. If it did, the fold would make the two names compare equal. Mangled static-local names make this
practically impossible, and R17b's binding concerns functions, not globals.

## Controls (`test_tools.py`, 12 tests, all pass)

| Test | What it checks |
|---|---|
| `Synthetic.test_scan_metallib_scalarised_tg_array` | positive: TU `gep([1 x i32], @_ZZ1kE5bid_s, 0, 0)` vs linked `@_ZZ1kE5bid_s.0`, no finding; the same pair with `fold=False` gives 1 finding; i32 indices and a non-`inbounds` GEP fold too. Negative (each must still give exactly 1 finding): another global (`previous_sum.0`), `[2 x i32]`, index `0, 1`, outer index `1, 0`, linked `@X.1`, linked unscalarised `@X`. A GEP whose two type operands disagree is left alone. |
| `Controls.test_scan_metallib_scalarised_tg_o0` | compiled control, at -O0 (the controls built with `emit_ir.sh --setting O0` and `build_variant.sh --setting O0`): `ctl_tg_scalar.metal`'s `t1_tg_one` (one-element array) is **not** reported; `t1_tg_two` (two-element array, outside the fold) and `ctl_xtu_b`'s cross-TU helper **are** reported. With `fold=False` all three are reported, and the disassembly contains `slot.0`: the control really produces the linker's form. |
| existing tests | `files=7` -> `files=8` in `test_ir_scan_tiers` (the new control TU). At O2 neither tg kernel is reported (`test_scan_metallib_cross_tu` still sees only `t1_xtu_b`). The loop and audit control counts are unchanged (the new control has no loop and 4/8 bytes of threadgroup memory). |

Mutation check: with the fold's default turned off (`fold=False` in `norm_inst`, `ir_bodies`, `scan_metallib`),
both new tests fail and the other 10 pass (`ir_scan.py` was then restored from a copy).

## Gates run

All with `source ~/zkminer/env.sh`, `CARGO_TARGET_DIR=<worktree>/target`, memguard running. Other W3 items (V0,
H1f) were running at the same time: load average 14-33 during these runs, so the times are for a loaded machine.

| Gate | Command | Result |
|---|---|---|
| G-IR, split `make metal-gates` | `metal-gates-common`; `metal-gates-setting S=<s>` for the six settings; `metal-gates-final` with `SP1_METALLIB=<worktree>/target/release/build/sp1-gpu-sys/2adcaec3fea0717e/out/sp1_gpu.metallib` (from `cargo build --release -p sp1-gpu-sys`, SP1_GPU_BACKEND=metal) | **verdict: PASS**, every step of all six settings (`scratch/sp1/W3/T1b/gates/summary.txt`, copy `gates-summary-final.txt`). ir_scan A=S=P=I=0 at every setting. `prod`: 171 modules, 0 findings, byte-identical to the O2 kernels library built here. |
| O0 step times (measured, `LOG/status`) | `S=O0` in one invocation | ir 367 s, audit 81 s, lib 64 s: 513 s for the whole setting (8 min 33 s), inside the limit but with little margin under load. The per-step split (`STEPS=ir`, then `STEPS="audit lib"`: 103 + 63 s, 166 s wall) is the documented way. Every other setting takes 9-48 s. |
| Rescan of the W2 gate's O0 libraries | `ir_scan.py --scan-metallib` on `scratch/sp1/W2/GATE/gates/lib/{O0,auto-O0}/{kernels,tests}.metallib` | 0 findings in each (the R17b false positive of E-W2-5 is gone): `scratch/sp1/W3/T1b/w2-lib-O0-recheck.log` |
| Tool self-tests | `python3 -I tools/metal/test_tools.py` | 12/12 |
| Controls compile at all six settings | `build_variant.sh --units controls --setting <s>` | 8 TU each, all six settings |
| GPU halves (`make metal-gates-gpu` equivalent) | `gpu-run --light -- cargo test --release -p sp1-gpu-sys --test metal_audit --test metal_stress` | metal_audit 2 passed, 1 ignored (the controls library with the new file builds; `t1_audit_tg` still the only flagged pipeline); metal_stress 4 passed, 6 ignored |
| Non-Metal behaviour | `SP1_GPU_BACKEND=none cargo check -p sp1-gpu-sys`; `SP1_GPU_BACKEND=none cargo +1.97.1 check --target x86_64-unknown-linux-gnu -p sp1-gpu-sys` | both pass. No Rust or build file is changed, and `controls/` is never part of the production library (`build_metal.rs` compiles `sys/metal/kernels`), so CUDA/HIP/SYCL/Windows are unaffected. |

Not applicable: G-BX, G-DET, G-VAL, G-BUD, G-MEM, G-PERF and the T2' comparison. This item changes no kernel,
host code or proof path; the PLAN row (E-W2-5) asks for no T2' run.

## Ported from

Nothing new from CUDA/HIP/SYCL. `ir_scan.py` is still risc0's file (`risc0-3.1-rebased` `81ee699e3`) plus T1's
additions; the fold is new for SP1 (risc0's count-only witgen check never compared instruction text).

## Numbers

- O0 gate setting, loaded machine (load average 20): ir 367 s (emit plus scan with `IR_SCAN_JOBS=8`), audit 81 s,
  lib 64 s. A second run of audit + lib at load average 27-33: 103 s + 63 s.
- Single-file ir_scan cost at O0 (8 parallel processes, loaded machine; `scratch/sp1/W3/T1b/time_scan.py`):
  `poseidon2_bn254.ll` (97 MB) 360 s and 1.2 GB peak RSS, `challenger.ll` 258 s / 1.07 GB, `logup_gkr_round.ll`
  253 s, `jagged_assist.ll` 230 s. The largest file bounds the step, so more jobs do not help. cProfile on
  `logup_gkr.ll` (10.4 s): 69 % in `guarded_update` (tier Z, informational).

## Shared files

None of the listed shared files (sys/build.rs, sys/src/metal/mod.rs, the kernel table, Cargo.toml files,
PARITY.md) is edited. All changes are under `tools/metal/` plus this note. `test_tools.py` and
`loops_reviewed.txt` are T1-owned files that kernel items also touch: on a merge conflict keep both sides'
entries.

## PARITY rows

None (tooling only, no CUDA feature involved).

## Hand-offs

- **Gate runners (W3 gate, every kernel item):** use the split sequence in `tools/metal/README.md` (common, O0 as
  `STEPS=ir` then `STEPS="audit lib"`, the other five settings, final) and set `SP1_METALLIB` to an absolute path:
  the make targets run with `-C`, so a relative path does not resolve. The `verdict:` line of
  `LOG/summary.txt` is the gate result.
- **If a kernel needs the wider form:** a constant-indexed `[N x T]` threadgroup array at -O0 is scalarised to
  `@X.0 .. @X.(N-1)` by the linker (`exp/tg2.dis`) and is still reported. Extending `ONE_ELEM_GEP_RE` to
  `gep([N x T], @X, 0, k) -> @X.k` is the same transformation; change `ctl_tg_scalar.metal`'s `t1_tg_two`
  expectation with it.
- **ir_scan speed (O1 / tooling):** tier Z (`guarded_update`, informational, never gated) is about two thirds
  of the scan time at O0. It is O(blocks^2) per conditional branch (region by dominance, then `reach_blocks`
  per region block). Memoising `reach_blocks`, or skipping tier Z when `--tiers` excludes it, would cut the O0
  step to well under the limit. Neither was done here: the first needs a review of tier-Z equivalence, the
  second changes the totals line (Z=78 at O0 today).
- `--scan-loops` stale entries stay informational (a note, not a failure). The registry has none now.
