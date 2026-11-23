# SP1 Metal tools (`sp1-gpu/tools/metal`)

Gate tooling for the Metal port (`docs/metal-port/PLAN.md` sections 4.4-4.6 and 7). Item H2 owns
`gen_kernel_table.py`; item T1 owns the rest. Pattern source: risc0's `tools/metal_audit` and
`tools/metal_aot` (risc0-3.1-rebased `81ee699e3`). Everything is bash plus stdlib Python 3.9 (Command
Line Tools), run after `source ~/zkminer/env.sh`.

| Tool | What it does | Gate |
|---|---|---|
| `common.sh` | production flags (`-std=metal3.2 -O2 -mmacosx-version-min=$ZKMINER_MACOS_MIN`, default 26.0, as `sys/build_metal.rs`), the six settings `O2 O0 Oz auto-O2 auto-O0 auto-Oz` (`auto-*`: every `X_FN` always_inline macro of `sys/metal/include` redefined without always_inline), units `kernels` / `tests` / `controls` | - |
| `emit_ir.sh OUT [--setting S] [--units U]` | every TU to `.ll` (+`-gline-tables-only`) and preprocessed `.i` | G-IR |
| `build_variant.sh OUT [--setting S] [--units U]` | each unit's `.metallib` at a setting (O2 kernels = the embedded library's flags) | G-IR, G-DET |
| `ir_scan.py [--fail-tiers ASPI] DIR` | risc0's R17/R17b/R18 tiers A/B/C/S/Z/P unchanged, plus tier **I** (`i128`). Empty input is an error. | G-IR |
| `ir_scan.py --scan-loops DIR` | every loop of our own sources must be reviewed: `// @sp1-loop: <reason>` on its line or the line above, or a `loops_reviewed.txt` entry | G-IR |
| `ir_scan.py --scan-metallib LIB IRDIR` | every function in each linked kernel module equals (normalised) the function of the TU that defines the kernel: no linkonce_odr helper bound to another `.air` (R17b) | G-IR |
| `metal_audit.py [--sources DIR] PATH...` | per kernel, on IR or a linked metallib: static threadgroup bytes <= 32 KB, and not above the `@sp1-kernel tg=` annotation; shuffle/broadcast lanes provably < 32 (quad < 4; interprocedural, `@sp1-lane: <reason>` waives an unprovable one); `simd32` on annotated kernels that use simdgroup functions; no `i128` | G-IR |
| `metal_gates.sh LOG` / `make metal-gates` | all static gates at all six settings, the table `--check`, the tools' self-tests, and the cargo-built `sp1_gpu.metallib` | G-IR |
| `run_stress.sh LOG [REPS]` / `make metal-stress` | `sys/tests/metal_stress.rs` families at every setting; 0 diffs, positive control must differ | G-DET |
| `test_tools.py` / `make tools-test` | the tools against `controls/` (each control must be flagged) and synthetic inputs | self-test |
| `metal_aot/build_archive.py` | offline `MTLBinaryArchive` for `sp1_gpu.metallib`, named as H1d's loader expects (O8 finishes it) | - |

Runtime halves (GPU, `gpu-run --light`): `sys/tests/metal_audit.rs` (each pipeline's
`staticThreadgroupMemoryLength`, execution width and limit against the table; control
`t1_audit_tg` must be refused) and `sys/tests/metal_stress.rs` (stress driver, controls).

## For kernel items

1. Annotate getter kernels (`// @sp1-kernel ... tg=<static bytes> [simd32]`, H2). `metal_audit.py`
   fails a `tg=` below the IR's bytes and a missing `simd32` on a kernel that uses simdgroup
   functions.
2. Mark every new loop `// @sp1-loop: <why the R17 lost-store shape cannot occur>`.
3. Run `make -C sp1-gpu/tools/metal metal-gates` (about 15 s today) and `make metal-gates-gpu`.
4. R17-shaped kernels (lambda in a loop, large private arrays, I3b): add a `stress_<family>` test to
   `sys/tests/metal_stress.rs` (use `compare` / `must_be_exact`), add the family to
   `run_stress.sh`'s default, and run `make metal-stress REPS=1000`.

## Positive controls

`controls/README.md` lists them. They are compiled only by the self-tests and by the stress and
pipeline-audit tests (never into `sp1_gpu.metallib`), and never get a pipeline for `t1_i128`.
