# T1 positive controls

Kernels that the gate tools **must flag** (and one normalisation control that must not be, `t1_tg_one`). They are never part of a shipped or test library
(`common.sh` unit `controls`); `test_tools.py` compiles them with the production flags and checks
that each tool reports exactly the expected shape, so a tool that silently stops finding anything
fails the gates.

| File | Must be flagged by | Shape |
|---|---|---|
| `ctl_r17_repro.metal` | `ir_scan.py` tier A; also run on the GPU by `tests/metal_stress.rs` | risc0's R17 reproducer: constructor-initialised private array, `#pragma nounroll` loop calling a `noinline` function, then a store into the array; the last element reads back its initial value on the Apple GPU. `t1_r17_index_init` is the index-init control (correct on the GPU). |
| `ctl_tier_s.metal` | `ir_scan.py` tier S | out-of-line function writes its by-value 4-leaf aggregate parameter after a call (F1's first-round `pow` shape) |
| `ctl_tier_p.metal` | `ir_scan.py` tier P | outlined helper builds a private 4x4 matrix from two 32-byte (`ulong4`) table-row loads (R18) |
| `ctl_i128.metal` | `ir_scan.py` tier I, `metal_audit.py` i128 | `unsigned __int128` product |
| `ctl_xtu_a.metal`, `ctl_xtu_b.metal` | `ir_scan.py --scan-metallib` | the same `linkonce_odr` helper with two bodies: the linker binds `xtu_b`'s kernel to `xtu_a`'s copy (R17b) |
| `ctl_tg_scalar.metal` | `ir_scan.py --scan-metallib` at -O0: `t1_tg_two` only (T1b) | a one-element and a two-element static threadgroup array indexed by constants; the metallib linker scalarises both (`@slot.0`, E-W2-5). `t1_tg_one` must **not** be flagged (norm_inst folds the one-element form) but is flagged with the fold off; `t1_tg_two` stays flagged (outside the fold). Neither is flagged at -O2 |
| `ctl_audit.metal` | `metal_audit.py` tg, lane, lane-unproven, simd32, sbar | 33 KB of static threadgroup memory, a constant shuffle lane of 33, an unbounded lane, an `@sp1-kernel` annotation without `simd32` (and with a `tg=` below the IR's) on a kernel that uses `simd_sum`, and a threadgroup-memory exchange ordered by `simdgroup_barrier` (SB1) |
| every file | `ir_scan.py --scan-loops` (empty registry) | unreviewed loops |
