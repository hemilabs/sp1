| # | file:line | kernel | phase | path | field | body lines | tmpl | features | live (server) | diff | Metal note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `include/jagged_assist/bp_cached.cuh:71` | `bpCachedPrecompute` | Jagged eval (assist sumcheck, cached BP) | STARK | kb31 | 29 | T | privarr | yes | S | private arrays (spill risk) |
| 2 | `include/jagged_assist/bp_cached.cuh:116` | `bpCachedRound` | Jagged eval (assist sumcheck, cached BP) | STARK | kb31 | 102 | T | cg,privarr,smem | yes | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); private arrays (spill risk) |
| 3 | `include/jagged_assist/bp_cached.cuh:241` | `bpCachedRound2` | Jagged eval (assist sumcheck, cached BP) | STARK | kb31 | 107 | T | cg,privarr,smem,sync | yes | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); private arrays (spill risk) |
| 4 | `include/jagged_assist/bp_cached.cuh:372` | `bpCachedInterpolateAndObserve` | Jagged eval (assist sumcheck, cached BP) | STARK | kb31ext | 93 | T | smem | yes | M | threadgroup mem (<=32KB) |
| 5 | `include/ntt/lde_fused.cuh:89` | `lde_pass1` | KB LDE/NTT (CUDA only fast path) | CUDA-only | kb31 | 62 | T | lambda,privarr,smem,sync |  | L | threadgroup mem (<=32KB); rewrite lambdas; private arrays (spill risk) |
| 6 | `include/ntt/lde_fused.cuh:159` | `lde_pass2` | KB LDE/NTT (CUDA only fast path) | CUDA-only | kb31 | 47 | T | privarr,smem |  | M | threadgroup mem (<=32KB); private arrays (spill risk) |
| 7 | `include/ntt/lde_fused.cuh:223` | `lde_copy_pad_batched` | KB LDE/NTT (CUDA only fast path) | CUDA-only | kb31 | 5 |  |  |  | S | elementwise |
| 8 | `include/ntt/nvidia.cuh:48` | `make_twiddles` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | u32/idx | 2 | T |  |  | S | elementwise |
| 9 | `include/ntt/nvidia.cuh:53` | `twiddles_to_montgomery` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | u32/idx | 2 | T |  |  | S | elementwise |
| 10 | `include/ntt/nvidia.cuh:124` | `standard_ntt` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | u32/idx | 13 | T | smem,sync |  | M | threadgroup mem (<=32KB) |
| 11 | `include/ntt/nvidia.cuh:144` | `staged_ntt_first` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | u32/idx | 9 | T | smem,sync |  | M | threadgroup mem (<=32KB) |
| 12 | `include/ntt/nvidia.cuh:180` | `staged_ntt_first_coset` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | bn254 | 24 | T | smem,sync |  | M | threadgroup mem (<=32KB) |
| 13 | `include/ntt/nvidia.cuh:214` | `staged_ntt_second` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | u32/idx | 13 | T | smem,sync |  | M | threadgroup mem (<=32KB) |
| 14 | `include/ntt/nvidia.cuh:265` | `prepare_size_512` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | u32/idx | 9 |  |  |  | S | elementwise |
| 15 | `include/ntt/nvidia.cuh:280` | `finish_size_512` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | u32/idx | 9 |  |  |  | S | elementwise |
| 16 | `include/ntt/nvidia.cuh:419` | `size_two_ntt` | KB NTT via cuPQC (nvidia-ntt feature) | CUDA-only | bn254 | 11 |  |  |  | S | elementwise |
| 17 | `include/ntt/rdna_ntt.cuh:56` | `rdna_stockham_lds_kernel` | KB NTT RDNA variant | HIP-only | u32/idx | 68 | T | smem,sync |  | M | threadgroup mem (<=32KB) |
| 18 | `include/ntt/rdna_ntt.cuh:138` | `rdna_global_butterfly_kernel` | KB NTT RDNA variant | HIP-only | u32/idx | 26 |  |  |  | S | elementwise |
| 19 | `include/ntt_bn254/twiddle_gen.cuh:15` | `bn254_compute_powers_kernel` | BN254 NTT twiddles | PLONK/G16 crate | bn254 | 20 |  |  |  | S | elementwise |
| 20 | `include/ec/test_bn254_g1.cuh:8` | `test_bn254_fq_add` | BN254 EC tests | test | bn254 | 5 |  |  |  | S | elementwise |
| 21 | `include/ec/test_bn254_g1.cuh:15` | `test_bn254_fq_mul` | BN254 EC tests | test | bn254 | 5 |  |  |  | S | elementwise |
| 22 | `include/ec/test_bn254_g1.cuh:22` | `test_bn254_g1_add_affine` | BN254 EC tests | test | bn254 | 5 |  |  |  | S | elementwise |
| 23 | `include/ec/test_bn254_g1.cuh:29` | `test_bn254_g1_double` | BN254 EC tests | test | bn254 | 5 |  |  |  | S | elementwise |
| 24 | `include/scan/scan.cuh:54` | `SingleBlockScan` | septic-curve prefix scan (Global chip tracegen) | STARK(tracegen) | u32/idx | 12 | T | smem | yes | M | threadgroup mem (<=32KB) |
| 25 | `include/scan/scan.cuh:69` | `Scan` | septic-curve prefix scan (Global chip tracegen) | STARK(tracegen) | u32/idx | 48 | T | atom,smem,sync | yes | M | threadgroup mem (<=32KB); u32 atomics ok |
| 26 | `include/sumcheck/observe_and_sample.cuh:95` | `sumcheckObserveAndSampleQuadratic` | device observe-and-sample | unused | kb31 | 52 | T |  |  | S | elementwise |
| 27 | `include/sumcheck/observe_and_sample.cuh:261` | `sumcheckObserveAndSampleCubic` | device observe-and-sample | unused | kb31 | 76 | T |  |  | S | elementwise |
| 28 | `include/sumcheck/observe_and_sample.cuh:428` | `sumcheckObserveAndSampleQuartic` | device observe-and-sample | unused | kb31 | 53 | T |  |  | S | elementwise |
| 29 | `include/sum_and_reduce/reduction.cuh:85` | `partialBlockReduceKernel` | reductions | STARK | kb31 | 0 | T |  |  | S | elementwise |
| 30 | `include/sum_and_reduce/reduction.cuh:88` | `blockReduce` | reductions | STARK | kb31 | 0 | T |  |  | S | elementwise |
| 31 | `include/msm/bn254_msm.cuh:60` | `scalar_decompose_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | u32/idx | 48 |  |  |  | S | elementwise |
| 32 | `include/msm/bn254_msm.cuh:132` | `scalar_decompose_packed_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | u32/idx | 54 |  |  |  | S | elementwise |
| 33 | `include/msm/bn254_msm.cuh:207` | `bucket_accumulate_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 38 |  |  |  | L | elementwise |
| 34 | `include/msm/bn254_msm.cuh:272` | `bucket_accumulate_parallel_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 45 |  |  |  | L | elementwise |
| 35 | `include/msm/bn254_msm.cuh:336` | `detect_boundaries_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 14 |  |  |  | S | elementwise |
| 36 | `include/msm/bn254_msm.cuh:362` | `detect_boundaries_and_counts_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 25 |  |  |  | S | elementwise |
| 37 | `include/msm/bn254_msm.cuh:396` | `finalize_counts_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 11 |  |  |  | S | elementwise |
| 38 | `include/msm/bn254_msm.cuh:420` | `bucket_accumulate_parallel_packed_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 90 |  |  |  | L | elementwise |
| 39 | `include/msm/bn254_msm.cuh:524` | `bucket_merge_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 19 |  |  |  | S | elementwise |
| 40 | `include/msm/bn254_msm.cuh:555` | `bucket_merge_Nway_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 43 | T | smem,sync |  | L | threadgroup mem (<=32KB) |
| 41 | `include/msm/bn254_msm.cuh:619` | `bucket_reduce_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 16 |  |  |  | S | elementwise |
| 42 | `include/msm/bn254_msm.cuh:655` | `bucket_reduce_phase1_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 28 |  |  |  | S | elementwise |
| 43 | `include/msm/bn254_msm.cuh:718` | `bucket_reduce_phase2_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 102 |  | smem,sync |  | L | threadgroup mem (<=32KB) |
| 44 | `include/msm/bn254_msm.cuh:841` | `window_combine_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 15 |  |  |  | S | elementwise |
| 45 | `include/msm/bn254_msm.cuh:869` | `zero_hot_scalars_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | u32/idx | 18 |  |  |  | S | elementwise |
| 46 | `include/msm/bn254_msm.cuh:914` | `endo_expand_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 13 |  |  |  | S | elementwise |
| 47 | `include/msm/bn254_msm.cuh:945` | `glv_decompose_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 19 |  |  |  | S | elementwise |
| 48 | `include/msm/bn254_msm.cuh:976` | `glv_scalar_decompose_packed_kernel` | BN254 G1 MSM (Pippenger, GLV) | PLONK/G16 crate | bn254 | 59 |  |  |  | L | elementwise |
| 49 | `include/fields/bn254_vec_ops.cuh:29` | `vec_add_kernel` | BN254 vector ops | PLONK/G16 crate | bn254 | 4 |  |  |  | S | elementwise |
| 50 | `include/fields/bn254_vec_ops.cuh:41` | `vec_sub_kernel` | BN254 vector ops | PLONK/G16 crate | bn254 | 4 |  |  |  | S | elementwise |
| 51 | `include/fields/bn254_vec_ops.cuh:53` | `vec_mul_kernel` | BN254 vector ops | PLONK/G16 crate | bn254 | 4 |  |  |  | S | elementwise |
| 52 | `include/fields/bn254_vec_ops.cuh:65` | `vec_scale_kernel` | BN254 vector ops | PLONK/G16 crate | bn254 | 4 |  |  |  | S | elementwise |
| 53 | `include/fields/bn254_vec_ops.cuh:77` | `vec_neg_kernel` | BN254 vector ops | PLONK/G16 crate | bn254 | 4 |  |  |  | S | elementwise |
| 54 | `lib/jagged_assist/branching_program.cu:146` | `interpolateAndObserve` | Jagged eval (branching program) + layout/fold metadata | STARK | kb31 | 39 | T |  | yes | S | elementwise |
| 55 | `lib/jagged_assist/branching_program.cu:263` | `fixLastVariable` | Jagged eval (branching program) + layout/fold metadata | STARK | kb31 | 23 | T |  | yes | S | elementwise |
| 56 | `lib/jagged_assist/branching_program.cu:299` | `branchingProgram` | Jagged eval (branching program) + layout/fold metadata | STARK | kb31 | 142 | T | privarr | yes | L | private arrays (spill risk) |
| 57 | `lib/jagged_assist/branching_program.cu:482` | `transition` | Jagged eval (branching program) + layout/fold metadata | STARK | u32/idx | 6 |  |  | yes | S | elementwise |
| 58 | `lib/jagged_assist/chip_layouts.cu:11` | `jaggedChipLayouts` | Jagged eval (branching program) + layout/fold metadata | STARK | u32/idx | 35 |  |  | yes | S | elementwise |
| 59 | `lib/jagged_assist/fold_metadata.cu:38` | `jaggedFoldMetadata` | Jagged eval (branching program) + layout/fold metadata | STARK | u32/idx | 85 |  | atom,smem,sync | yes | M | threadgroup mem (<=32KB); u32 atomics ok |
| 60 | `lib/tracegen/recursion/alu_base.cu:7` | `recursion_base_alu_generate_preprocessed_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 36 | T |  | yes | S | elementwise |
| 61 | `lib/tracegen/recursion/alu_base.cu:50` | `recursion_base_alu_generate_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 15 | T |  | yes | S | elementwise |
| 62 | `lib/tracegen/recursion/alu_ext.cu:7` | `recursion_ext_alu_generate_preprocessed_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 35 | T |  | yes | S | elementwise |
| 63 | `lib/tracegen/recursion/alu_ext.cu:49` | `recursion_ext_alu_generate_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 14 | T |  | yes | S | elementwise |
| 64 | `lib/tracegen/recursion/convert.cu:17` | `recursion_convert_generate_preprocessed_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 33 | T |  | yes | S | elementwise |
| 65 | `lib/tracegen/recursion/convert.cu:57` | `recursion_convert_generate_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 14 | T |  | yes | S | elementwise |
| 66 | `lib/tracegen/recursion/linear_layer.cu:17` | `recursion_linear_layer_generate_preprocessed_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 23 | T |  | yes | S | elementwise |
| 67 | `lib/tracegen/recursion/linear_layer.cu:47` | `recursion_linear_layer_generate_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 17 | T |  | yes | S | elementwise |
| 68 | `lib/tracegen/recursion/poseidon2_wide.cu:13` | `recursion_poseidon2_wide_generate_preprocessed_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 21 | T |  | yes | S | elementwise |
| 69 | `lib/tracegen/recursion/poseidon2_wide.cu:40` | `recursion_poseidon2_wide_generate_trace_koala_bear_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | kb31 | 14 |  |  | yes | S | elementwise |
| 70 | `lib/tracegen/recursion/prefix_sum_checks.cu:7` | `recursion_prefix_sum_checks_generate_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 19 | T |  | yes | S | elementwise |
| 71 | `lib/tracegen/recursion/sbox.cu:7` | `recursion_sbox_generate_preprocessed_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 23 | T |  | yes | S | elementwise |
| 72 | `lib/tracegen/recursion/sbox.cu:37` | `recursion_sbox_generate_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 21 | T |  | yes | S | elementwise |
| 73 | `lib/tracegen/recursion/select.cu:7` | `recursion_select_generate_preprocessed_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 17 | T |  | yes | S | elementwise |
| 74 | `lib/tracegen/recursion/select.cu:31` | `recursion_select_generate_trace_kernel` | Recursion chip tracegen | STARK(tracegen, optional) | u32/idx | 13 | T |  | yes | S | elementwise |
| 75 | `lib/tracegen/jagged_tracegen/tracegen.cu:5` | `generateColIndex` | Jagged trace stacking / counts | STARK(commit prep) | u32/idx | 10 |  |  | yes | S | elementwise |
| 76 | `lib/tracegen/jagged_tracegen/tracegen.cu:21` | `generateStartIndices` | Jagged trace stacking / counts | STARK(commit prep) | u32/idx | 5 |  |  | yes | S | elementwise |
| 77 | `lib/tracegen/jagged_tracegen/tracegen.cu:32` | `fillBuffer` | Jagged trace stacking / counts | STARK(commit prep) | u32/idx | 5 |  |  | yes | S | elementwise |
| 78 | `lib/tracegen/jagged_tracegen/tracegen.cu:39` | `countAndAddKernel` | Jagged trace stacking / counts | STARK(commit prep) | kb31 | 51 |  | atom,smem,sync | yes | M | threadgroup mem (<=32KB); u32 atomics ok |
| 79 | `lib/tracegen/jagged_tracegen/tracegen.cu:96` | `sumToTraceKernel` | Jagged trace stacking / counts | STARK(commit prep) | kb31 | 10 |  |  | yes | S | elementwise |
| 80 | `lib/tracegen/riscv/branch.cu:38` | `riscv_branch_generate_trace_kernel` | RISC-V chip tracegen (Mul/ShiftRight/Branch/ALU) | STARK(tracegen, off by default on CUDA) | kb31 | 116 |  | smem | yes | M | threadgroup mem (<=32KB) |
| 81 | `lib/tracegen/riscv/global.cu:189` | `riscv_global_search_offsets_kernel` | Global chip tracegen (septic curve) | STARK(tracegen, default on) | septic | 83 |  |  | yes | S | elementwise |
| 82 | `lib/tracegen/riscv/global.cu:330` | `riscv_global_generate_trace_decompress_kernel` | Global chip tracegen (septic curve) | STARK(tracegen, default on) | septic | 56 |  |  | yes | S | elementwise |
| 83 | `lib/tracegen/riscv/global.cu:395` | `riscv_global_generate_trace_finalize_kernel` | Global chip tracegen (septic curve) | STARK(tracegen, default on) | septic | 49 |  | privarr | yes | S | private arrays (spill risk) |
| 84 | `lib/tracegen/riscv/mul.cu:79` | `riscv_mul_generate_trace_kernel` | RISC-V chip tracegen (Mul/ShiftRight/Branch/ALU) | STARK(tracegen, off by default on CUDA) | kb31 | 172 |  | lambda,privarr,smem | yes | L | threadgroup mem (<=32KB); rewrite lambdas; private arrays (spill risk) |
| 85 | `lib/tracegen/riscv/mul.cu:262` | `riscv_add_lookup_counts_kernel` | RISC-V chip tracegen (Mul/ShiftRight/Branch/ALU) | STARK(tracegen, off by default on CUDA) | kb31 | 18 |  |  | yes | S | elementwise |
| 86 | `lib/tracegen/riscv/shift_right.cu:39` | `riscv_shift_right_generate_trace_kernel` | RISC-V chip tracegen (Mul/ShiftRight/Branch/ALU) | STARK(tracegen, off by default on CUDA) | kb31 | 121 |  | smem | yes | M | threadgroup mem (<=32KB) |
| 87 | `lib/tracegen/riscv/simple_alu.cu:47` | `riscv_simple_alu_generate_trace_kernel` | RISC-V chip tracegen (Mul/ShiftRight/Branch/ALU) | STARK(tracegen, off by default on CUDA) | kb31 | 81 |  | smem | yes | M | threadgroup mem (<=32KB) |
| 88 | `lib/r1cs/r1cs_solver.cu:408` | `persistent_solve_kernel` | Groth16 R1CS solver (CUDA) | G16 hook | u32/idx | 39 |  | cg,gsync |  | XL | warp reduce->simd_shuffle_down/simd_sum (32 lanes); grid.sync: no Metal equiv, split dispatches |
| 89 | `lib/r1cs/r1cs_solver.hip.cu:457` | `pl_hint_kernel` | Groth16 R1CS solver (HIP) | G16 hook (HIP only) | u32/idx | 8 |  |  |  | S | elementwise |
| 90 | `lib/r1cs/r1cs_solver.hip.cu:474` | `pl_warp_kernel` | Groth16 R1CS solver (HIP) | G16 hook (HIP only) | u32/idx | 11 |  |  |  | S | elementwise |
| 91 | `lib/r1cs/r1cs_solver.hip.cu:494` | `pl_emit_kernel` | Groth16 R1CS solver (HIP) | G16 hook (HIP only) | u32/idx | 11 |  |  |  | S | elementwise |
| 92 | `lib/r1cs/r1cs_solver.hip.cu:520` | `persistent_solve_kernel` | Groth16 R1CS solver (HIP) | G16 hook (HIP only) | u32/idx | 39 |  | cg,gsync |  | XL | warp reduce->simd_shuffle_down/simd_sum (32 lanes); grid.sync: no Metal equiv, split dispatches |
| 93 | `lib/ntt/kb_ntt.cu:73` | `kbNttPowers` | KB coset DFT (portable path, HIP) | STARK(commit) on HIP; Metal target | kb31 | 4 |  |  |  | S | elementwise |
| 94 | `lib/ntt/kb_ntt.cu:87` | `kbNttSpread` | KB coset DFT (portable path, HIP) | STARK(commit) on HIP; Metal target | kb31 | 15 |  |  |  | S | elementwise |
| 95 | `lib/ntt/kb_ntt.cu:114` | `kbNttDifPass` | KB coset DFT (portable path, HIP) | STARK(commit) on HIP; Metal target | kb31 | 33 | T |  |  | S | elementwise |
| 96 | `lib/ntt/kb_ntt.cu:160` | `kbNttDifPassFirst` | KB coset DFT (portable path, HIP) | STARK(commit) on HIP; Metal target | kb31 | 44 | T |  |  | S | elementwise |
| 97 | `lib/ntt/kb_ntt.cu:216` | `kbNttDifTile` | KB coset DFT (portable path, HIP) | STARK(commit) on HIP; Metal target | kb31 | 50 |  | smem,sync |  | M | threadgroup mem (<=32KB) |
| 98 | `lib/ntt/kb_ntt.cu:277` | `kbNttBitReverse` | KB coset DFT (portable path, HIP) | STARK(commit) on HIP; Metal target | kb31 | 13 |  |  |  | S | elementwise |
| 99 | `lib/experimental/look_ahead.cu:99` | `roundKernel` | look-ahead round kernels | unused | kb31ext | 138 | T | cg,smem |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 100 | `lib/merkle_tree/merkle_tree.cu:11` | `leafHash` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 10 | T |  | yes | S | elementwise |
| 101 | `lib/merkle_tree/merkle_tree.cu:31` | `leafHashPacked` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | u32/idx | 38 | T | privarr |  | S | private arrays (spill risk) |
| 102 | `lib/merkle_tree/merkle_tree.cu:99` | `leafHashKbFast` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 27 | T | privarr | yes | S | private arrays (spill risk) |
| 103 | `lib/merkle_tree/merkle_tree.cu:147` | `compressKbFast` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 7 | T |  | yes | S | elementwise |
| 104 | `lib/merkle_tree/merkle_tree.cu:175` | `compressKbQuad` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 8 |  |  | yes | S | elementwise |
| 105 | `lib/merkle_tree/merkle_tree.cu:186` | `compressBatchedKbQuad` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 17 |  | sync | yes | S | elementwise |
| 106 | `lib/merkle_tree/merkle_tree.cu:211` | `recomputeBottomPathsKbFast` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 59 | T | privarr,smem,sync | yes | M | threadgroup mem (<=32KB); private arrays (spill risk) |
| 107 | `lib/merkle_tree/merkle_tree.cu:466` | `leafHashBn254Fast` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | bn254 | 7 |  |  | yes | S | elementwise |
| 108 | `lib/merkle_tree/merkle_tree.cu:481` | `compressBn254Fast` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | bn254 | 8 |  |  | yes | S | elementwise |
| 109 | `lib/merkle_tree/merkle_tree.cu:495` | `compressBatchedBn254Fast` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | bn254 | 11 |  | sync | yes | S | elementwise |
| 110 | `lib/merkle_tree/merkle_tree.cu:514` | `recomputeBottomPathsBn254Fast` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | bn254 | 36 |  | smem,sync | yes | L | threadgroup mem (<=32KB) |
| 111 | `lib/merkle_tree/merkle_tree.cu:595` | `compress` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | u32/idx | 9 | T |  | yes | S | elementwise |
| 112 | `lib/merkle_tree/merkle_tree.cu:597` | `compress` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | u32/idx | 9 | T |  | yes | S | elementwise |
| 113 | `lib/merkle_tree/merkle_tree.cu:638` | `compressBatched` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | u32/idx | 11 | T | sync | yes | S | elementwise |
| 114 | `lib/merkle_tree/merkle_tree.cu:692` | `computePaths` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | u32/idx | 16 | T |  | yes | S | elementwise |
| 115 | `lib/merkle_tree/merkle_tree.cu:724` | `recomputeBottomPaths` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 52 | T | smem,sync | yes | M | threadgroup mem (<=32KB) |
| 116 | `lib/merkle_tree/merkle_tree.cu:827` | `computeOpenings` | Poseidon2 Merkle (KB16 and BN254-3) leaves/compress/paths/openings | STARK(commit, FRI) | kb31 | 15 | T |  | yes | S | elementwise |
| 117 | `lib/jagged_sumcheck/hadamard.cu:14` | `hadamardSumAsPoly` | Jagged sumcheck / hadamard sumcheck | STARK(eval claims) | kb31 | 37 | T | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 118 | `lib/jagged_sumcheck/hadamard.cu:60` | `hadamardFixLastVariableAndSumAsPoly` | Jagged sumcheck / hadamard sumcheck | STARK(eval claims) | kb31 | 67 | T | cg,shfl,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 119 | `lib/jagged_sumcheck/jagged_sumcheck.cu:19` | `jaggedTwoRoundSumAsPoly` | Jagged sumcheck / hadamard sumcheck | STARK(eval claims) | kb31ext | 60 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 120 | `lib/jagged_sumcheck/jagged_sumcheck.cu:86` | `jaggedTwoRoundFixAndSum` | Jagged sumcheck / hadamard sumcheck | STARK(eval claims) | kb31ext | 57 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 121 | `lib/jagged_sumcheck/jagged_sumcheck.cu:151` | `paddedHadamardFixAndSum` | Jagged sumcheck / hadamard sumcheck | STARK(eval claims) | kb31ext | 70 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 122 | `lib/jagged_sumcheck/jagged_sumcheck.cu:272` | `hadamardFoldAndGrid` | Jagged sumcheck / hadamard sumcheck | STARK(eval claims) | kb31ext | 52 | T | cg,privarr,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); private arrays (spill risk) |
| 123 | `lib/ntt_bn254_rdna3/lds_ntt.cu:36` | `bn254_dit_ntt_1024_kernel` | BN254 NTT (RDNA3) | PLONK/G16 crate (HIP) | bn254 | 70 |  | smem,sync |  | L | threadgroup mem (<=32KB) |
| 124 | `lib/ntt_bn254_rdna3/ntt_rdna3.cu:78` | `bn254_small_ntt_kernel` | BN254 NTT (RDNA3) | PLONK/G16 crate (HIP) | bn254 | 76 |  | smem,sync |  | L | threadgroup mem (<=32KB) |
| 125 | `lib/ntt_bn254_rdna3/ntt_rdna3.cu:389` | `bn254_batch_column_transpose_twiddle_kernel` | BN254 NTT (RDNA3) | PLONK/G16 crate (HIP) | bn254 | 20 |  |  |  | S | elementwise |
| 126 | `lib/ntt_bn254_rdna3/ntt_rdna3.cu:426` | `bn254_scale_kernel` | BN254 NTT (RDNA3) | PLONK/G16 crate (HIP) | bn254 | 3 |  |  |  | S | elementwise |
| 127 | `lib/ntt_bn254_rdna3/ntt_rdna3.cu:432` | `bn254_coset_mul_kernel` | BN254 NTT (RDNA3) | PLONK/G16 crate (HIP) | bn254 | 5 |  |  |  | S | elementwise |
| 128 | `lib/ntt_bn254_rdna3/ntt_rdna3.cu:443` | `bn254_scale_coset_mul_kernel` | BN254 NTT (RDNA3) | PLONK/G16 crate (HIP) | bn254 | 5 |  |  |  | S | elementwise |
| 129 | `lib/ntt_bn254_rdna3/transpose.cu:21` | `bn254_transpose_twiddle_kernel` | BN254 NTT (RDNA3) | PLONK/G16 crate (HIP) | bn254 | 60 |  | smem,sync |  | L | threadgroup mem (<=32KB) |
| 130 | `lib/basefold/basefold.cu:8` | `batchKernel` | Basefold/FRI batching & folding helpers | STARK(basefold) | kb31 | 9 | T |  | yes | S | elementwise |
| 131 | `lib/basefold/basefold.cu:24` | `batchKernelFlattened` | Basefold/FRI batching & folding helpers | STARK(basefold) | kb31 | 11 | T |  | yes | S | elementwise |
| 132 | `lib/basefold/basefold.cu:47` | `transposeEvenOdd` | Basefold/FRI batching & folding helpers | STARK(basefold) | kb31 | 10 | T |  | yes | S | elementwise |
| 133 | `lib/basefold/basefold.cu:65` | `flattenToBase` | Basefold/FRI batching & folding helpers | STARK(basefold) | kb31 | 9 | T |  | yes | S | elementwise |
| 134 | `lib/challenger/challenger.cu:12` | `grindKernel` | PoW grinding (Duplex KB / MultiField32 BN254) | STARK(FRI grind) | kb31 | 5 |  |  | yes | S | elementwise |
| 135 | `lib/challenger/challenger.cu:28` | `grindMultiFieldKernel` | PoW grinding (Duplex KB / MultiField32 BN254) | STARK(FRI grind) | kb31 | 6 |  |  | yes | S | elementwise |
| 136 | `lib/transpose/transpose.cu:8` | `transpose_kernel` | transpose | STARK(util) | u32/idx | 16 | T |  |  | S | elementwise |
| 137 | `lib/transpose/transpose.cu:35` | `transpose_kernel_tiled` | transpose | STARK(util) | u32/idx | 18 | T | smem,sync | yes | M | threadgroup mem (<=32KB) |
| 138 | `lib/transpose/transpose.cu:61` | `transpose_array_kernel` | transpose | STARK(util) | u32/idx | 20 | T |  | yes | S | elementwise |
| 139 | `lib/runtime/stream.cu:1361` | `memsetWordsKernel` | runtime memset/arg upload | runtime | u32/idx | 5 |  |  | yes | S | elementwise |
| 140 | `lib/runtime/stream.cu:1368` | `memsetBytesKernel` | runtime memset/arg upload | runtime | u32/idx | 5 |  |  | yes | S | elementwise |
| 141 | `lib/runtime/stream.cu:1438` | `argUploadKernel` | runtime memset/arg upload | runtime | u32/idx | 2 |  |  | yes | S | elementwise |
| 142 | `lib/zerocheck/aggregate.cu:13` | `zerocheck_aggregate_partials` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 29 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 143 | `lib/zerocheck/aggregate.cu:52` | `zerocheck_aggregate_partials_strided` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 17 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 144 | `lib/zerocheck/column_tile.cu:25` | `zerocheck_column_tile` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 93 | T | cg,smem,sync | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 145 | `lib/zerocheck/geq_corrections.cu:27` | `zerocheck_fix_geq_state` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 26 |  | trap | yes | S | __trap->error flag |
| 146 | `lib/zerocheck/geq_corrections.cu:62` | `zerocheck_geq_corrections` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 66 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 147 | `lib/zerocheck/geq_corrections.cu:155` | `zerocheck_geq_corrections_bivariate` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 67 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 148 | `lib/zerocheck/gkr_sweep.cu:18` | `zerocheck_gkr_sweep` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 83 | T | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 149 | `lib/zerocheck/gkr_sweep.cu:176` | `zerocheck_gkr_corner_sweep` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 84 | T | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 150 | `lib/zerocheck/jagged_mle.cu:7` | `fixLastVariableJagged` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 6 | T |  | yes | S | elementwise |
| 151 | `lib/zerocheck/jagged_mle.cu:24` | `fixLastTwoVariablesJagged` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 6 | T |  | yes | S | elementwise |
| 152 | `lib/zerocheck/jagged_mle.cu:37` | `initializeJaggedInfo` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | u32/idx | 8 |  |  |  | S | elementwise |
| 153 | `lib/zerocheck/jagged_mle.cu:51` | `fixLastVariableJaggedInfo` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | u32/idx | 5 |  |  | yes | S | elementwise |
| 154 | `lib/zerocheck/jagged_mle.cu:62` | `jaggedEvalChunked` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 3 | T |  | yes | S | elementwise |
| 155 | `lib/zerocheck/pad_adj.cu:15` | `zerocheck_pad_adj` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 64 | T | lambda,privarr,trap | yes | L | rewrite lambdas; private arrays (spill risk); __trap->error flag |
| 156 | `lib/zerocheck/pad_adj.cu:94` | `zerocheck_pad_adj_coop` | Zerocheck aux (pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE) | STARK(zerocheck) | kb31ext | 50 |  | cg,smem,sync,trap | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); __trap->error flag |
| 157 | `lib/zerocheck/sequential.cu:127` | `zerocheck_fused_sequential` | Zerocheck DAG-bytecode interpreter (fused, tiers by MAX_REGS) | STARK(zerocheck) | kb31ext | 71 | T | cg,lambda,privarr,smem | yes | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); rewrite lambdas; private arrays (spill risk) |
| 158 | `lib/zerocheck/sequential.cu:440` | `zerocheck_fused_sequential_uniform` | Zerocheck DAG-bytecode interpreter (fused, tiers by MAX_REGS) | STARK(zerocheck) | kb31ext | 62 | T | cg,lambda,smem | yes | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); rewrite lambdas |
| 159 | `lib/zerocheck/sequential.cu:543` | `zerocheck_fused_sequential_bivariate` | Zerocheck DAG-bytecode interpreter (fused, tiers by MAX_REGS) | STARK(zerocheck) | kb31ext | 62 | T | cg,lambda,privarr,smem | yes | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); rewrite lambdas; private arrays (spill risk) |
| 160 | `lib/zerocheck/sequential.cu:645` | `zerocheck_fused_sequential_bivariate_vec` | Zerocheck DAG-bytecode interpreter (fused, tiers by MAX_REGS) | STARK(zerocheck) | kb31ext | 123 | T | cg,lambda,privarr,smem,trap | yes | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); rewrite lambdas; private arrays (spill risk); __trap->error flag |
| 161 | `lib/zerocheck/sequential.cu:786` | `zerocheck_fused_sequential_bivariate_vec_uniform` | Zerocheck DAG-bytecode interpreter (fused, tiers by MAX_REGS) | STARK(zerocheck) | kb31ext | 127 | T | cg,lambda,smem,trap | yes | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); rewrite lambdas; __trap->error flag |
| 162 | `lib/zerocheck/sequential.cu:943` | `zerocheck_fused_sequential_coop` | Zerocheck DAG-bytecode interpreter (fused, tiers by MAX_REGS) | STARK(zerocheck) | kb31ext | 105 | T | cg,smem,sync,trap | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); __trap->error flag |
| 163 | `lib/scan/scan.cu:19` | `curveScanLocal` | septic-curve scan (Global chip) | STARK(tracegen) | septic | 32 |  | smem,sync | yes | M | threadgroup mem (<=32KB) |
| 164 | `lib/scan/scan.cu:54` | `curveScanOffsets` | septic-curve scan (Global chip) | STARK(tracegen) | septic | 6 |  |  | yes | S | elementwise |
| 165 | `lib/plonk/bn254_blinding_fixup.cu:49` | `plonk_blinding_fixup_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 30 |  |  |  | S | elementwise |
| 166 | `lib/plonk/fr_lincomb.cu:36` | `bn254_fr_lincomb_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 10 |  |  |  | S | elementwise |
| 167 | `lib/plonk/grand_product.cu:59` | `bn254_grand_product_numden_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 26 |  |  |  | S | elementwise |
| 168 | `lib/plonk/grand_product.cu:116` | `batch_inv_forward_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 16 |  |  |  | S | elementwise |
| 169 | `lib/plonk/grand_product.cu:145` | `batch_inv_cross_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 21 |  |  |  | S | elementwise |
| 170 | `lib/plonk/grand_product.cu:190` | `batch_inv_backward_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 17 |  |  |  | S | elementwise |
| 171 | `lib/plonk/grand_product.cu:224` | `compute_ratio_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 4 |  |  |  | S | elementwise |
| 172 | `lib/plonk/grand_product.cu:236` | `prefix_product_fwd_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 16 |  |  |  | S | elementwise |
| 173 | `lib/plonk/grand_product.cu:260` | `prefix_product_cross_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 9 |  |  |  | S | elementwise |
| 174 | `lib/plonk/grand_product.cu:282` | `prefix_product_finalize_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 15 |  |  |  | S | elementwise |
| 175 | `lib/plonk/quotient.cu:82` | `plonk_quotient_fused_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 112 |  |  |  | L | elementwise |
| 176 | `lib/plonk/quotient.cu:474` | `plonk_quotient_streamed_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 88 |  |  |  | L | elementwise |
| 177 | `lib/plonk/quotient.cu:777` | `plonk_quotient_streamed_blinded_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 112 |  |  |  | L | elementwise |
| 178 | `lib/plonk/quotient.cu:1111` | `bn254_add_assign_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 3 |  |  |  | S | elementwise |
| 179 | `lib/plonk/quotient.cu:1116` | `bn254_fma_assign_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 3 |  |  |  | S | elementwise |
| 180 | `lib/plonk/quotient.cu:1131` | `bn254_h_poly_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 3 |  |  |  | S | elementwise |
| 181 | `lib/plonk/quotient.cu:1173` | `bn254_horner_chunk_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 17 |  |  |  | S | elementwise |
| 182 | `lib/plonk/quotient.cu:1201` | `bn254_horner_combine_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 19 |  |  |  | S | elementwise |
| 183 | `lib/plonk/quotient.cu:1273` | `bn254_canonical_to_mont_kernel` | GPU PLONK (sp1-gpu-plonk crate) | PLONK crate | bn254 | 6 |  |  |  | S | elementwise |
| 184 | `lib/sum_and_reduce/dot.cu:6` | `partialBlockInnerProductKernel` | dot/reduce/sum | STARK(util) | kb31 | 30 | T | cg,smem |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 185 | `lib/sum_and_reduce/dot.cu:56` | `partialBlockDotKernel` | dot/reduce/sum | STARK(util) | kb31 | 33 | T | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 186 | `lib/sum_and_reduce/dot.cu:109` | `dotAlongShortDimensionKernel` | dot/reduce/sum | STARK(util) | kb31 | 11 | T |  | yes | S | elementwise |
| 187 | `lib/sum_and_reduce/reduce.cu:15` | `reduceKernel` | dot/reduce/sum | STARK(util) | kb31 | 29 | T | cg,smem |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 188 | `lib/sum_and_reduce/reduce.cu:56` | `partialBlockReduceTestKernel` | dot/reduce/sum | STARK(util) | kb31 | 13 |  | cg,smem |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 189 | `lib/sum_and_reduce/reduction.cu:9` | `partialBlockReduceKernel` | dot/reduce/sum | STARK(util) | kb31 | 28 | T | cg,smem |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 190 | `lib/sum_and_reduce/reduction.cu:40` | `blockReduce` | dot/reduce/sum | STARK(util) | kb31 | 18 | T | cg |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes) |
| 191 | `lib/sum_and_reduce/reduction.cu:63` | `partialBlockSumKernel` | dot/reduce/sum | STARK(util) | kb31 | 30 | T | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 192 | `lib/sum_and_reduce/reduction.cu:96` | `blockSum` | dot/reduce/sum | STARK(util) | kb31 | 20 | T | cg | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes) |
| 193 | `lib/sum_and_reduce/sum.cu:8` | `sumKernel` | dot/reduce/sum | STARK(util) | kb31 | 10 | T |  |  | S | elementwise |
| 194 | `lib/msm/bn254_g2_msm_hip.cu:22` | `g2_mont_to_canonical_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 5 |  |  |  | S | elementwise |
| 195 | `lib/msm/bn254_g2_msm_hip.cu:49` | `g2_scalar_decompose_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | u32/idx | 37 |  |  |  | S | elementwise |
| 196 | `lib/msm/bn254_g2_msm_hip.cu:97` | `g2_bucket_boundaries_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | u32/idx | 9 |  | atom |  | M | u32 atomics ok |
| 197 | `lib/msm/bn254_g2_msm_hip.cu:126` | `g2_bucket_accumulate_parallel_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 53 |  |  |  | L | elementwise |
| 198 | `lib/msm/bn254_g2_msm_hip.cu:204` | `g2_bucket_accum_merge_fused_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 62 |  | smem,sync |  | L | threadgroup mem (<=32KB) |
| 199 | `lib/msm/bn254_g2_msm_hip.cu:282` | `g2_merge_partial_sums_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 12 |  |  |  | S | elementwise |
| 200 | `lib/msm/bn254_g2_msm_hip.cu:305` | `g2_merge_partial_sums_Nway_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 46 | T | smem,sync |  | L | threadgroup mem (<=32KB) |
| 201 | `lib/msm/bn254_g2_msm_hip.cu:368` | `g2_reduce_phase1_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 25 |  |  |  | S | elementwise |
| 202 | `lib/msm/bn254_g2_msm_hip.cu:410` | `g2_reduce_phase2_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 92 |  | smem,sync |  | L | threadgroup mem (<=32KB) |
| 203 | `lib/msm/bn254_g2_msm_hip.cu:512` | `g2_combine_windows_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 11 |  |  |  | S | elementwise |
| 204 | `lib/msm/bn254_g2_msm_hip.cu:820` | `g2_endo_expand_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 10 |  |  |  | S | elementwise |
| 205 | `lib/msm/bn254_g2_msm_hip.cu:840` | `g2_glv_decompose_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 18 |  |  |  | S | elementwise |
| 206 | `lib/msm/bn254_g2_msm_hip.cu:869` | `g2_glv_scalar_decompose_packed_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 53 |  |  |  | L | elementwise |
| 207 | `lib/msm/bn254_msm_hip.cu:27` | `gpu_memcpy_u4_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | u32/idx | 3 |  |  |  | S | elementwise |
| 208 | `lib/msm/bn254_msm_hip.cu:35` | `init_indices_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | u32/idx | 3 |  |  |  | S | elementwise |
| 209 | `lib/msm/bn254_msm_hip.cu:41` | `rearrange_signs_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | u32/idx | 3 |  |  |  | S | elementwise |
| 210 | `lib/msm/bn254_msm_hip.cu:50` | `mont_to_canonical_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 5 |  |  |  | S | elementwise |
| 211 | `lib/msm/bn254_msm_hip.cu:59` | `compute_bucket_starts_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 9 |  | atom |  | M | u32 atomics ok |
| 212 | `lib/msm/bn254_msm_hip.cu:77` | `compute_bucket_counts_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | bn254 | 12 |  |  |  | S | elementwise |
| 213 | `lib/msm/bn254_msm_hip.cu:883` | `gpu_warmup_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | u32/idx | 10 |  |  |  | S | elementwise |
| 214 | `lib/msm/bn254_msm_sppark.cu:182` | `bn254_depad_kernel` | BN254 G1/G2 MSM (sppark CUDA, hipcub on HIP) | PLONK/G16 crate | u32/idx | 17 |  |  |  | S | elementwise |
| 215 | `lib/groth16/groth16.cu:45` | `g16FromMont` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 2 |  |  |  | S | elementwise |
| 216 | `lib/groth16/groth16.cu:51` | `g16Powers` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 19 |  |  |  | S | elementwise |
| 217 | `lib/groth16/groth16.cu:81` | `g16NttPass` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | u32/idx | 39 | T | smem,sync |  | M | threadgroup mem (<=32KB) |
| 218 | `lib/groth16/groth16.cu:124` | `g16ScalePowers` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 6 |  |  |  | S | elementwise |
| 219 | `lib/groth16/groth16.cu:140` | `g16Quotient` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 2 |  |  |  | S | elementwise |
| 220 | `lib/groth16/groth16.cu:160` | `g16MsmCount` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 8 |  | atom |  | M | u32 atomics ok |
| 221 | `lib/groth16/groth16.cu:176` | `g16MsmPrefix` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | u32/idx | 23 |  | smem,sync |  | M | threadgroup mem (<=32KB) |
| 222 | `lib/groth16/groth16.cu:203` | `g16MsmScatter` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 13 |  | atom |  | M | u32 atomics ok |
| 223 | `lib/groth16/groth16.cu:243` | `g16MsmChunks` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 34 | T |  |  | L | elementwise |
| 224 | `lib/groth16/groth16.cu:299` | `g16MsmGroupSums` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 14 | T |  |  | S | elementwise |
| 225 | `lib/groth16/groth16.cu:328` | `g16MsmBucketFixup` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 43 | T |  |  | L | elementwise |
| 226 | `lib/groth16/groth16.cu:387` | `g16MsmReduce` | Groth16 computeH NTT + G1/G2 MSM hooks for gnark | G16 hook (HIP/SYCL only; None on CUDA) | bn254 | 16 | T |  |  | S | elementwise |
| 227 | `lib/logup_gkr/execution.cu:10` | `logUpCircuitTransition` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | u32/idx | 8 |  |  | yes | S | elementwise |
| 228 | `lib/logup_gkr/execution.cu:22` | `extractOutput` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 42 |  |  | yes | S | elementwise |
| 229 | `lib/logup_gkr/first_layer.cu:9` | `logupGkrFixLastVariableFirstCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 7 |  |  | yes | S | elementwise |
| 230 | `lib/logup_gkr/first_layer.cu:21` | `fixAndSumFirstCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 55 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 231 | `lib/logup_gkr/first_layer.cu:85` | `logupGkrSumAsPolyFirstCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 65 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 232 | `lib/logup_gkr/first_layer.cu:157` | `LogUpFirstLayerTransitionKernel` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | u32/idx | 9 |  |  | yes | S | elementwise |
| 233 | `lib/logup_gkr/lookahead.cu:71` | `logupGkrTwoRoundSumLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 54 | T | cg,privarr,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); private arrays (spill risk) |
| 234 | `lib/logup_gkr/lookahead.cu:144` | `logupGkrTwoRoundFixAndSumLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 97 | T | cg,smem,trap | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); __trap->error flag |
| 235 | `lib/logup_gkr/round.cu:14` | `fixLastVariableCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 22 |  |  | yes | S | elementwise |
| 236 | `lib/logup_gkr/round.cu:47` | `sumAsPolyCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 43 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 237 | `lib/logup_gkr/round.cu:97` | `firstSumAsPolyCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 70 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 238 | `lib/logup_gkr/round.cu:174` | `fixLastVariableLastCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 15 |  |  | yes | S | elementwise |
| 239 | `lib/logup_gkr/round.cu:195` | `sumAsPolyInteractionsLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 29 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 240 | `lib/logup_gkr/round.cu:232` | `fixLastVariableInteractionsLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 6 |  |  | yes | S | elementwise |
| 241 | `lib/logup_gkr/round.cu:373` | `fixAndSumCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 58 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 242 | `lib/logup_gkr/round.cu:443` | `fixAndSumLastCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 83 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 243 | `lib/logup_gkr/round.cu:537` | `fixAndSumInteractionsLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 51 |  | cg,smem | yes | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 244 | `lib/logup_gkr/tracegen.cu:91` | `populateLastCircuitLayer` | LogUp-GKR circuit gen + sumcheck rounds | STARK(logup-GKR) | kb31ext | 118 |  | smem,sync | yes | M | threadgroup mem (<=32KB) |
| 245 | `lib/mle/fixlastvariable.cu:7` | `fixLastVariable` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | kb31 | 22 | T |  | yes | S | elementwise |
| 246 | `lib/mle/fixlastvariable.cu:48` | `fixLastVariableConstantPadding` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | kb31 | 23 | T |  | yes | S | elementwise |
| 247 | `lib/mle/fixlastvariable.cu:82` | `fixLastVariableZeroPadding` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | kb31 | 22 | T |  | yes | S | elementwise |
| 248 | `lib/mle/mle.cu:40` | `partial_lagrange_eval_step` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | kb31 | 56 | T | cg,smem |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 249 | `lib/mle/mle.cu:104` | `partial_lagrange_naive` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | u32/idx | 11 | T |  | yes | S | elementwise |
| 250 | `lib/mle/mle.cu:128` | `partial_geq_naive` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | kb31 | 12 | T |  | yes | S | elementwise |
| 251 | `lib/mle/mle.cu:150` | `fixLastVariableInPlace` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | kb31 | 13 | T |  |  | S | elementwise |
| 252 | `lib/mle/mle.cu:174` | `foldMle` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | kb31 | 11 | T |  | yes | S | elementwise |
| 253 | `lib/mle/mle.cu:209` | `partial_lagrange_tiled` | MLE fold / partial Lagrange (eq) / fix-last-variable | STARK(all sumchecks) | u32/idx | 34 | T | smem,sync | yes | M | threadgroup mem (<=32KB) |
| 254 | `lib/algebra/algebra.cu:9` | `addKernel` | add/add-assign | STARK(util) | u32/idx | 4 | T |  | yes | S | elementwise |
| 255 | `lib/algebra/algebra.cu:16` | `addAssignKernel` | add/add-assign | STARK(util) | u32/idx | 4 | T |  | yes | S | elementwise |
| 256 | `sppark/ntt/kernels.cu:26` | `bit_rev_permutation` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 23 |  | sync |  | S | elementwise |
| 257 | `sppark/ntt/kernels.cu:58` | `bit_rev_permutation_z` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 55 | T | privarr,smem,sync |  | M | threadgroup mem (<=32KB); private arrays (spill risk) |
| 258 | `sppark/ntt/kernels.cu:154` | `LDE_distribute_powers` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 17 |  |  |  | S | elementwise |
| 259 | `sppark/ntt/kernels.cu:177` | `LDE_copy_distribute_powers` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 12 |  |  |  | S | elementwise |
| 260 | `sppark/ntt/kernels.cu:196` | `LDE_spread_distribute_powers` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 63 |  | cg,gsync,smem,sync |  | XL | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); grid.sync: no Metal equiv, split dispatches |
| 261 | `sppark/ntt/parameters.cuh:81` | `generate_partial_twiddles` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 14 | T |  |  | S | elementwise |
| 262 | `sppark/ntt/parameters.cuh:100` | `generate_all_twiddles` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 25 | T |  |  | S | elementwise |
| 263 | `sppark/ntt/parameters.cuh:133` | `generate_radixX_twiddles_X` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 34 | T |  |  | S | elementwise |
| 264 | `sppark/ntt/kernels/ct_mixed_radix_narrow.cu:11` | `_CT_NTT` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 172 | T | shfl,smem,sync |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 265 | `sppark/ntt/kernels/ct_mixed_radix_wide.cu:7` | `_CT_NTT` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 120 | T | shfl,smem,sync |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 266 | `sppark/ntt/kernels/ct_mixed_radix_wide.cu:9` | `_CT_NTT` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 120 | T | shfl,smem,sync |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 267 | `sppark/ntt/kernels/gs_mixed_radix_narrow.cu:11` | `_GS_NTT` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 179 | T | shfl,smem,sync |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 268 | `sppark/ntt/kernels/gs_mixed_radix_wide.cu:7` | `_GS_NTT` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 116 | T | shfl,smem,sync |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 269 | `sppark/ntt/kernels/gs_mixed_radix_wide.cu:9` | `_GS_NTT` | sppark NTT (KB on CUDA main path; BN254 for PLONK/G16 crate) | CUDA STARK NTT / PLONK | kb31 (or bn254 TU) | 116 | T | shfl,smem,sync |  | M | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB) |
| 270 | `sppark/msm/batch_addition.cuh:129` | `batch_addition` | sppark Pippenger MSM | PLONK/G16 crate | bn254 | 5 | T |  |  | S | elementwise |
| 271 | `sppark/msm/batch_addition.cuh:143` | `batch_diff` | sppark Pippenger MSM | PLONK/G16 crate | bn254 | 5 | T |  |  | S | elementwise |
| 272 | `sppark/msm/batch_addition.cuh:157` | `batch_addition` | sppark Pippenger MSM | PLONK/G16 crate | bn254 | 31 | T | shfl |  | L | warp reduce->simd_shuffle_down/simd_sum (32 lanes) |
| 273 | `sppark/msm/pippenger.cuh:79` | `breakdown` | sppark Pippenger MSM | PLONK/G16 crate | u32/idx | 45 | T | smem |  | M | threadgroup mem (<=32KB) |
| 274 | `sppark/msm/pippenger.cuh:173` | `accumulate` | sppark Pippenger MSM | PLONK/G16 crate | bn254 | 91 | T | asm,atom,shfl,smem,sync |  | XL | warp reduce->simd_shuffle_down/simd_sum (32 lanes); threadgroup mem (<=32KB); u32 atomics ok; PTX asm: use portable path |
| 275 | `sppark/msm/pippenger.cuh:271` | `integrate` | sppark Pippenger MSM | PLONK/G16 crate | bn254 | 81 | T | smem,sync |  | L | threadgroup mem (<=32KB) |
| 276 | `sppark/msm/pippenger.cuh:363` | `reduce_rows` | sppark Pippenger MSM | PLONK/G16 crate | bn254 | 51 | T | asm |  | XL | PTX asm: use portable path |
| 277 | `sppark/msm/sort.cuh:21` | `sort` | sppark Pippenger MSM | PLONK/G16 crate | u32/idx | 0 |  |  |  | S | elementwise |
| 278 | `sppark/msm/sort.cuh:403` | `sort` | sppark Pippenger MSM | PLONK/G16 crate | u32/idx | 0 |  |  |  | S | elementwise |
| 279 | `sppark/msm/sort.cuh:409` | `sort` | sppark Pippenger MSM | PLONK/G16 crate | u32/idx | 9 |  |  |  | S | elementwise |
