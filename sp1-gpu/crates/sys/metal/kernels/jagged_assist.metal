// Jagged evaluation ("jagged assist") kernels of the Metal backend (docs/metal-port/PLAN.md
// section 6, W2 row I4b: "Jagged eval: branching program ... plus assist sumcheck with cached BP
// (4: bpCachedPrecompute/Round/Round2/InterpolateAndObserve) ... GPU challenger observe").
//
// Ported from the CUDA sources (no PTX path; HIP compiles the same code, SYCL the same templates):
// - `sys/lib/jagged_assist/branching_program.cu:270-475` branchingProgram<kb31_t, ext>, getter
//   `branching_program_kernel`; `:477-484` transition, getter `transition_kernel` (test only);
// - `:145-196` interpolateAndObserve<kb31_t, ext, Challenger> with `:198-268` interpolateQuadratic,
//   getters `interpolateAndObserve_kernel_{duplex,multi_field_32}`;
// - `:239-268` fixLastVariable<kb31_t, ext>, getter `fixLastVariable_kernel`;
// - `sys/include/jagged_assist/bp_cached.cuh` bpCachedPrecompute, bpCachedRound, bpCachedRound2,
//   bpCachedInterpolateAndObserve<kb31_t, ext, Challenger>, getters `bp_cached_precompute_kernel`,
//   `bp_cached_round_kernel`, `bp_cached_round2_kernel`,
//   `bp_cached_interpolate_kernel_{duplex,multi_field_32}`;
// - `sys/include/jagged_assist/branching_program.cuh` the BitState / MemoryState enums and the
//   TRANSITIONS table (slop `crates/jagged/src/poly.rs`).
//
// The branching program. A layer's point (z_row_l, z_index_l, curr_l, next_l) gives the 16-entry
// partial Lagrange basis pl[b], b = 8 row + 4 index + 2 curr + next (CUDA's computePartialLagrange:
// point 0 is the most significant bit), and the 4x4 transition matrix (FAIL dropped; it is never
// reachable from a live state) A[i][o] = sum of pl[b] over the bit states b with
// TRANSITIONS[b][i] == o. CUDA builds A (and the naive kernel's 5-state update) with loops over
// private arrays and the constant table; here A's 14 non-zero entries are written out as sums of
// named values (`BpMat`, from the table: the masks are listed at `bp_layer_matrix`, and
// `transition_kernel` returns the table itself, which the crate tests compare with slop's
// `transition_function`). Matrix-vector products are written out over the named entries
// (`BpVec`). No kernel keeps a private array (R17/R18, PLAN 4.4). Field arithmetic is exact, so
// every value equals CUDA's and the CPU's bit for bit whatever the grouping or order of the sums
// (a zero entry contributes 0 on CUDA too).
//
// The challengers (X5's `challenger/challenger.h`). Each round observes the three coefficients of
// the round polynomial and samples one extension element, with one `observe_exts_sample_ext(c0,
// c1, c2)` call (one duplexing site per kernel; X5's live-kernel rule, and E-W1b-7: this is the
// MultiField32 instantiation of the three-argument overload). CUDA calls observe_ext three times
// and sample_ext once; the transcript is the same. The duplex kernels run on the device buffers
// (interpolateAndObserve, as CUDA) or on the warp challenger (bpCachedInterpolateAndObserve's
// CUDA/HIP warp path; its state in registers, not in threadgroup memory, item SB1); MultiField32
// runs on the device buffers on one thread (CUDA's path). A MultiField32 challenger whose shape is
// not the BN254/KoalaBear one raises FAULT_SHAPE (CUDA asserts part of it).
//
// Block sums (bpCachedRound/Round2): an xor butterfly per 32-lane SIMD-group, then CUDA's
// partialBlockReduce tree over the SIMD-group partials in threadgroup memory (I4a's helper; no
// compat.h cg::reduce on extension values, E-W1b-7). The per-block partials are summed in a fixed
// order by bpCachedInterpolateAndObserve. Determinism: no atomics, every value one thread's.
//
// Faults (PLAN 4.11): CUDA's `assert(false)` in getPrefixSumValue / getEqVal (unreachable: the
// layer ranges cover every layer) raises FAULT_TRAP and yields zero.
//
// Layout: the helpers are in `include/jagged_assist/jagged_assist.h`; the two MultiField32
// kernels (interpolateAndObserve_kernel_multi_field_32, bp_cached_interpolate_kernel_multi_field_32)
// are in `jagged_assist_mf32.metal`, so that each TU's -O0 IR (each MultiField32 kernel inlines a
// BN254 permutation) stays small enough for the G-IR scans.
#include <metal_stdlib>

#include "challenger/challenger.h"
#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "jagged_assist/jagged_assist.h"

using namespace metal;
using namespace sp1chal;
using namespace i4b;

// =============================================================================================
// branchingProgram (naive, all layers per round)
// =============================================================================================

struct BranchingProgramParams {
    const device felt_t* current_prefix_sums;
    const device felt_t* next_prefix_sums;
    ulong prefix_sum_length;
    const device ext_t* z_row;
    ulong z_row_length;
    const device ext_t* z_index;
    ulong z_index_length;
    const device ext_t* current_prefix_sum_rho;
    ulong current_prefix_sum_rho_length;
    const device ext_t* next_prefix_sum_rho;
    ulong next_prefix_sum_rho_length;
    ulong num_columns;
    char round_num;
    const device ext_t* lambdas;
    const device ext_t* z_col_eq_vals;
    const device ext_t* intermediate_eq_full_evals;
    device ext_t* output;
};

// @sp1-kernel branching_program_kernel args=ptr,ptr,u64,ptr,u64,ptr,u64,ptr,u64,ptr,u64,u64,u8,ptr,ptr,ptr,ptr
kernel void branching_program_kernel(constant BranchingProgramParams& p [[buffer(0)]],
                                     SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS) {
    const sp1::fault f = SP1_FAULT;
    const int round_num = int(p.round_num);
    const int prefix_sum_length = int(p.prefix_sum_length);
    const int num_layers = int(metal::max(p.z_index_length, p.z_row_length)) + 1;

    int curr_eq_bit;
    int next_eq_bit;
    int curr_lambda_layer;
    int next_lambda_layer;
    Range curr_rho_range;
    Range next_rho_range;
    Range curr_ps_range;
    Range next_ps_range;
    if (round_num == -1) {
        curr_eq_bit = -1;
        next_eq_bit = -1;
        curr_lambda_layer = -1;
        next_lambda_layer = -1;
        curr_rho_range = Range{-1, -1};
        next_rho_range = Range{-1, -1};
        curr_ps_range = Range{0, num_layers};
        next_ps_range = Range{0, num_layers};
    } else if (round_num < prefix_sum_length) {
        curr_eq_bit = -1;
        next_eq_bit = round_num;
        curr_lambda_layer = -1;
        next_lambda_layer = round_num;
        curr_rho_range = Range{-1, -1};
        next_rho_range = Range{0, next_lambda_layer};
        curr_ps_range = Range{0, num_layers};
        next_ps_range = Range{next_lambda_layer + 1, num_layers};
    } else {
        curr_eq_bit = round_num - prefix_sum_length;
        next_eq_bit = -1;
        curr_lambda_layer = round_num - prefix_sum_length;
        next_lambda_layer = -1;
        curr_rho_range = Range{0, curr_lambda_layer};
        next_rho_range = Range{0, num_layers};
        curr_ps_range = Range{curr_lambda_layer + 1, num_layers};
        next_ps_range = Range{-1, -1};
    }

    const ulong stride_x = ulong(blockDim.x) * gridDim.x;
    const ulong stride_y = ulong(blockDim.y) * gridDim.y;
    // @sp1-loop: grid-stride over columns; by-value state, inlined helpers only, no private array
    for (ulong column_idx = ulong(blockDim.x) * blockIdx.x + threadIdx.x;
         column_idx < p.num_columns; column_idx += stride_x) {
        // @sp1-loop: grid-stride over the two lambdas; by-value state, inlined helpers only
        for (ulong lambda_idx = ulong(blockDim.y) * blockIdx.y + threadIdx.y; lambda_idx < 2;
             lambda_idx += stride_y) {
            const ext_t lambda = p.lambdas[lambda_idx];
            BpVec state = bp_unit(SUCCESS_STATE);
            // @sp1-loop: layers, top down; by-value BpVec state, inlined helpers only
            for (int layer_idx = num_layers - 1; layer_idx >= 0; layer_idx--) {
                const ext_t p0 = ith_lsv(p.z_row, p.z_row_length, layer_idx);
                const ext_t p1 = ith_lsv(p.z_index, p.z_index_length, layer_idx);
                const ext_t p2 = prefix_sum_value(
                    curr_lambda_layer, lambda, curr_ps_range, curr_rho_range, layer_idx,
                    column_idx, p.num_columns, p.current_prefix_sums, p.prefix_sum_length,
                    p.current_prefix_sum_rho, p.current_prefix_sum_rho_length, f);
                const ext_t p3 = prefix_sum_value(
                    next_lambda_layer, lambda, next_ps_range, next_rho_range, layer_idx,
                    column_idx, p.num_columns, p.next_prefix_sums, p.prefix_sum_length,
                    p.next_prefix_sum_rho, p.next_prefix_sum_rho_length, f);
                state = bp_mat_vec(bp_layer_matrix(p0, p1, p2, p3), state);
            }
            const ext_t value = bp_get(state, INITIAL_MEMORY_STATE);
            const ulong out_idx = lambda_idx * p.num_columns + column_idx;
            if (round_num != -1) {
                // getEqVal
                ext_t eq_val;
                if (lambda_idx == 1) {
                    eq_val = p.lambdas[1];
                } else if (curr_eq_bit != -1) {
                    eq_val = ext_t(felt_t::one() -
                                   ith_lsv_points(p.current_prefix_sums, p.prefix_sum_length,
                                                  column_idx, p.num_columns, curr_eq_bit));
                } else if (next_eq_bit != -1) {
                    eq_val = ext_t(felt_t::one() -
                                   ith_lsv_points(p.next_prefix_sums, p.prefix_sum_length,
                                                  column_idx, p.num_columns, next_eq_bit));
                } else {
                    SP1_TRAP(f);
                    eq_val = ext_t::zero();
                }
                const ext_t eq_eval = eq_val * p.intermediate_eq_full_evals[column_idx];
                const ext_t z_col_eq_val = p.z_col_eq_vals[column_idx];
                p.output[out_idx] = value * z_col_eq_val * eq_eval;
            } else {
                p.output[out_idx] = value;
            }
        }
    }
}

// transition(size_t* output): output[b * 5 + o] = TRANSITIONS[b][o] (one thread; test only).
struct TransitionParams {
    device ulong* output;
};

// @sp1-kernel transition_kernel args=ptr
kernel void transition_kernel(constant TransitionParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    if (sp1_thread_rank != 0 || blockIdx.x != 0) {
        return;
    }
    // @sp1-loop: copy of a constant table into device memory; no private array, no call
    for (uint k = 0; k < BIT_STATE_COUNT * MEMORY_STATE_COUNT; k++) {
        p.output[k] = ulong(TRANSITIONS[k]);
    }
}

// =============================================================================================
// interpolateAndObserve (one thread; the round claim from the device)
// =============================================================================================

// @sp1-kernel interpolateAndObserve_kernel_duplex args=ptr,bytes:32:8:ptrs,ptr,u8,ptr,ptr
kernel void interpolateAndObserve_kernel_duplex(
    constant InterpolateParams<DuplexChallengerRaw>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0 || threadIdx.y != 0) {
        return;
    }
    DuplexChallengerDevice c = duplex_challenger(p.challenger);
    interpolate_and_observe(p, c);
}

// =============================================================================================
// fixLastVariable
// =============================================================================================

// (F* merged_prefix_sums, EF* intermediate_eq_full_evals, EF* rho, size_t merged_prefix_sum_dim,
// size_t num_columns, size_t round_num, size_t randomness_point_length)
struct FixLastVariableParams {
    const device felt_t* merged_prefix_sums;
    device ext_t* intermediate_eq_full_evals;
    const device ext_t* rho;
    ulong merged_prefix_sum_dim;
    ulong num_columns;
    ulong round_num;
    ulong randomness_point_length;
};

// @sp1-kernel fixLastVariable_kernel args=ptr,ptr,ptr,u64,u64,u64,u64
kernel void fixLastVariable_kernel(constant FixLastVariableParams& p [[buffer(0)]],
                                   SP1_GRID_INDEX_ARGS) {
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over columns; scalars only, no call
    for (ulong column_idx = ulong(blockDim.x) * blockIdx.x + threadIdx.x;
         column_idx < p.num_columns; column_idx += stride) {
        const ext_t alpha = p.rho[0];
        const felt_t value = p.merged_prefix_sums[column_idx * p.merged_prefix_sum_dim +
                                                  p.merged_prefix_sum_dim - 1 - p.round_num];
        const ext_t ieq = p.intermediate_eq_full_evals[column_idx];
        p.intermediate_eq_full_evals[column_idx] = ieq * eq_factor(alpha, value);
    }
}

// =============================================================================================
// bp_cached.cuh: the cached branching-program sumcheck
// =============================================================================================

// (curr_ps, next_ps, z_row, z_index, rho, BpDims d, bool phase2, EF* right, EF* left)
struct BpPrecomputeParams {
    const device felt_t* curr_ps;
    const device felt_t* next_ps;
    const device ext_t* z_row;
    const device ext_t* z_index;
    const device ext_t* rho;
    BpDims d;
    bool phase2;
    device ext_t* right;
    device ext_t* left;
};

// Right[l] = A_{l+1} ... A_{L-1} e_S for every layer l, and Left = e_INIT.
// @sp1-kernel bp_cached_precompute_kernel args=ptr,ptr,ptr,ptr,ptr,bytes:24:4,bool,ptr,ptr
kernel void bp_cached_precompute_kernel(constant BpPrecomputeParams& p [[buffer(0)]],
                                        SP1_GRID_INDEX_ARGS) {
    const BpDims d = p.d;
    const ulong C = d.C;
    const uint stride = blockDim.x * gridDim.x;
    // @sp1-loop: grid-stride over columns; by-value BpVec state, inlined helpers only
    for (uint c = blockIdx.x * blockDim.x + threadIdx.x; c < d.C; c += stride) {
        BpVec v = bp_unit(SUCCESS_STATE);
        // @sp1-loop: layers, top down; by-value BpVec state, inlined helpers only
        for (int l = d.L - 1; l >= 0; l--) {
            const ulong base = ulong(l) * 4 * C + c;
            p.right[base] = v.s0;
            p.right[base + C] = v.s1;
            p.right[base + 2 * C] = v.s2;
            p.right[base + 3 * C] = v.s3;
            if (l == 0) {
                break;
            }
            const ext_t cv = ext_t(bp_bit(p.curr_ps, d, c, l));
            const ext_t nv = p.phase2 ? (l < d.P ? bp_alpha(p.rho, d, l) : ext_t::zero())
                                      : ext_t(bp_bit(p.next_ps, d, c, l));
            v = bp_mat_vec(bp_layer_matrix(bp_z(p.z_row, d.zr_len, l), bp_z(p.z_index, d.zi_len, l),
                                           cv, nv),
                           v);
        }
        store_left(p.left, d, c, bp_unit(INITIAL_MEMORY_STATE));
    }
}

// (curr_ps, next_ps, merged_prefix_sums, z_row, z_index, rho, BpDims d, int r, bool update_left,
// bool update_eq, lambdas, z_col_eq_vals, EF* intermediate_eq_full_evals, const EF* right,
// EF* left, EF* partials)
struct BpRoundParams {
    const device felt_t* curr_ps;
    const device felt_t* next_ps;
    const device felt_t* merged_prefix_sums;
    const device ext_t* z_row;
    const device ext_t* z_index;
    const device ext_t* rho;
    BpDims d;
    int r;
    bool update_left;
    bool update_eq;
    const device ext_t* lambdas;
    const device ext_t* z_col_eq_vals;
    device ext_t* intermediate_eq_full_evals;
    const device ext_t* right;
    device ext_t* left;
    device ext_t* partials;
};

// One round (v1, one thread per column): optionally apply alpha_{r-1} to Left and to the eq
// evaluations, then the per-block partial sums of the two lambda evaluations.
// @sp1-kernel bp_cached_round_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,bytes:24:4,i32,bool,bool,ptr,ptr,ptr,ptr,ptr,ptr tg=512 simd32
kernel void bp_cached_round_kernel(constant BpRoundParams& p [[buffer(0)]],
                                   SP1_KERNEL_INDEX_ARGS) {
    SP1_SHARED_ARRAY(ext_t, sh, [32]);
    const BpDims d = p.d;
    const int r = p.r;
    ext_t acc0 = ext_t::zero();
    ext_t acc1 = ext_t::zero();
    const bool phase2 = r >= d.P;
    const int s = phase2 ? r - d.P : r;
    const uint stride = blockDim.x * gridDim.x;
    // @sp1-loop: grid-stride over columns; by-value accumulators and BpVec, inlined helpers only
    for (uint c = blockIdx.x * blockDim.x + threadIdx.x; c < d.C; c += stride) {
        BpVec lv = load_left(p.left, d, c);
        ext_t ieq = p.intermediate_eq_full_evals[c];
        if (p.update_left || p.update_eq) {
            const int rp = r - 1;
            const ext_t a = bp_alpha(p.rho, d, rp);
            if (p.update_eq) {
                const felt_t value =
                    p.merged_prefix_sums[ulong(c) * ulong(d.N) + ulong(d.N - 1 - rp)];
                ieq = ieq * eq_factor(a, value);
                p.intermediate_eq_full_evals[c] = ieq;
            }
            if (p.update_left) {
                const bool pphase2 = rp >= d.P;
                const int sp = pphase2 ? rp - d.P : rp;
                if (sp < d.L) {
                    const ext_t cv = pphase2 ? a : ext_t(bp_bit(p.curr_ps, d, c, sp));
                    const ext_t nv =
                        pphase2 ? (sp < d.P ? bp_alpha(p.rho, d, sp) : ext_t::zero()) : a;
                    lv = bp_vec_mat(lv, bp_layer_matrix(bp_z(p.z_row, d.zr_len, sp),
                                                        bp_z(p.z_index, d.zi_len, sp), cv, nv));
                    store_left(p.left, d, c, lv);
                }
            }
        }
        const ext_t zc = p.z_col_eq_vals[c];
        const felt_t bit = phase2 ? bp_bit(p.curr_ps, d, c, s) : bp_bit(p.next_ps, d, c, s);
        // CUDA's loop over the two lambdas (one inlined layer matrix: the loop keeps the -O0 IR of
        // this kernel small enough for the G-IR scans).
        // @sp1-loop: two iterations over the lambdas; by-value accumulators, inlined helpers only
        for (uint li = 0; li < 2; li++) {
            const ext_t lambda = p.lambdas[li];
            ext_t val;
            if (s < d.L) {
                const ext_t cv = phase2 ? lambda : ext_t(bp_bit(p.curr_ps, d, c, s));
                const ext_t nv =
                    phase2 ? (s < d.P ? bp_alpha(p.rho, d, s) : ext_t::zero()) : lambda;
                const BpMat a = bp_layer_matrix(bp_z(p.z_row, d.zr_len, s),
                                                bp_z(p.z_index, d.zi_len, s), cv, nv);
                val = bp_dot(lv, bp_mat_vec(a, load_right(p.right, d, s, c)));
            } else {
                val = lv.s2;
            }
            const ext_t eqv = li == 1 ? p.lambdas[1] : ext_t(felt_t::one() - bit);
            const ext_t out = val * zc * (eqv * ieq);
            if (li == 0) {
                acc0 += out;
            } else {
                acc1 += out;
            }
        }
    }
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ext_t t0 = block_sum(sp1_thread_rank, block_size, acc0, sh);
    if (sp1_thread_rank == 0) {
        p.partials[blockIdx.x] = t0;
    }
    const ext_t t1 = block_sum(sp1_thread_rank, block_size, acc1, sh);
    if (sp1_thread_rank == 0) {
        p.partials[gridDim.x + blockIdx.x] = t1;
    }
}

// (curr_ps, next_ps, merged_prefix_sums, z_row, z_index, rho, BpDims d, int r, bool update_left,
// bool update_eq, lambdas, z_col_eq_vals, const EF* intermediate_eq_full_evals, const EF* right,
// const EF* left, EF* partials, EF* ieq_out, EF* left_out)
struct BpRound2Params {
    const device felt_t* curr_ps;
    const device felt_t* next_ps;
    const device felt_t* merged_prefix_sums;
    const device ext_t* z_row;
    const device ext_t* z_index;
    const device ext_t* rho;
    BpDims d;
    int r;
    bool update_left;
    bool update_eq;
    const device ext_t* lambdas;
    const device ext_t* z_col_eq_vals;
    const device ext_t* intermediate_eq_full_evals;
    const device ext_t* right;
    const device ext_t* left;
    device ext_t* partials;
    device ext_t* ieq_out;
    device ext_t* left_out;
};

// One round (v2, one thread per (column, lambda)): the at most 6 distinct layer matrices
// (update / lambda 0 / lambda 1, times the column's prefix-sum bit) are built once per
// threadgroup by threads 0..5; ping-pong state (reads left / ieq, writes left_out / ieq_out).
// The block must have at least 6 threads (the caller's 128).
// @sp1-kernel bp_cached_round2_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,bytes:24:4,i32,bool,bool,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr tg=1856 simd32
kernel void bp_cached_round2_kernel(constant BpRound2Params& p [[buffer(0)]],
                                    SP1_KERNEL_INDEX_ARGS) {
    // mats[v * 2 + bit]: v = 0 update (alpha_{r-1}), 1 lambda_0, 2 lambda_1.
    SP1_SHARED_ARRAY(ext_t, mats, [6 * BP_MAT_WORDS]);
    SP1_SHARED_ARRAY(ext_t, sh, [32]);
    const BpDims d = p.d;
    const int r = p.r;
    const bool phase2 = r >= d.P;
    const int s = phase2 ? r - d.P : r;
    const int rp = r - 1;
    const bool pphase2 = rp >= d.P;
    const int sp = pphase2 ? rp - d.P : rp;
    const bool do_upd_left = p.update_left && sp < d.L;
    if (threadIdx.x < 6) {
        const int v = int(threadIdx.x >> 1);
        const int bit = int(threadIdx.x & 1);
        const ext_t cb = bit ? ext_t::one() : ext_t::zero();
        const bool need = (v == 0) ? do_upd_left : (s < d.L);
        if (need) {
            int layer;
            ext_t cv;
            ext_t nv;
            if (v == 0) {
                const ext_t a = bp_alpha(p.rho, d, rp);
                layer = sp;
                cv = pphase2 ? a : cb;
                nv = pphase2 ? (sp < d.P ? bp_alpha(p.rho, d, sp) : ext_t::zero()) : a;
            } else {
                const ext_t lambda = p.lambdas[v - 1];
                layer = s;
                cv = phase2 ? lambda : cb;
                nv = phase2 ? (s < d.P ? bp_alpha(p.rho, d, s) : ext_t::zero()) : lambda;
            }
            const BpMat a = bp_layer_matrix(bp_z(p.z_row, d.zr_len, layer),
                                            bp_z(p.z_index, d.zi_len, layer), cv, nv);
            store_mat(mats + threadIdx.x * BP_MAT_WORDS, a);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ext_t acc0 = ext_t::zero();
    ext_t acc1 = ext_t::zero();
    const uint li = threadIdx.x & 1;
    const uint cpb = blockDim.x >> 1;
    const uint stride = gridDim.x * cpb;
    // @sp1-loop: grid-stride over columns; by-value accumulators and BpVec, inlined helpers only
    for (uint c = blockIdx.x * cpb + (threadIdx.x >> 1); c < d.C; c += stride) {
        BpVec lv = load_left(p.left, d, c);
        ext_t ieq = p.intermediate_eq_full_evals[c];
        if (p.update_eq) {
            const ext_t a = bp_alpha(p.rho, d, rp);
            const felt_t value = p.merged_prefix_sums[ulong(c) * ulong(d.N) + ulong(d.N - 1 - rp)];
            ieq = ieq * eq_factor(a, value);
        }
        if (do_upd_left) {
            const uint bit =
                pphase2 ? 0u : (bp_bit(p.curr_ps, d, c, sp) == felt_t::one() ? 1u : 0u);
            const BpMat m = load_mat(mats + bit * BP_MAT_WORDS);
            lv = bp_vec_mat(lv, m);
        }
        if (li == 0) {
            p.ieq_out[c] = ieq;
            store_left(p.left_out, d, c, lv);
        }
        ext_t val;
        if (s < d.L) {
            const uint bit = phase2 ? 0u : (bp_bit(p.curr_ps, d, c, s) == felt_t::one() ? 1u : 0u);
            const BpMat m = load_mat(mats + (2 + 2 * li + bit) * BP_MAT_WORDS);
            val = bp_dot(lv, bp_mat_vec(m, load_right(p.right, d, s, c)));
        } else {
            val = lv.s2;
        }
        const felt_t ebit = phase2 ? bp_bit(p.curr_ps, d, c, s) : bp_bit(p.next_ps, d, c, s);
        const ext_t eqv = li == 1 ? p.lambdas[1] : ext_t(felt_t::one() - ebit);
        const ext_t out = val * p.z_col_eq_vals[c] * (eqv * ieq);
        if (li == 0) {
            acc0 += out;
        } else {
            acc1 += out;
        }
    }

    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ext_t t0 = block_sum(sp1_thread_rank, block_size, acc0, sh);
    if (sp1_thread_rank == 0) {
        p.partials[blockIdx.x] = t0;
    }
    const ext_t t1 = block_sum(sp1_thread_rank, block_size, acc1, sh);
    if (sp1_thread_rank == 0) {
        p.partials[gridDim.x + blockIdx.x] = t1;
    }
}

// Duplex: CUDA's warp path (launched with 32 threads): lane-parallel partial sums, the closed-form
// coefficients on {0, 1/2, 1}, the warp challenger (CUDA stages it in shared memory; here its
// state is in registers, exchanged by simd_shuffle, item SB1).
// @sp1-kernel bp_cached_interpolate_kernel_duplex args=ptr,i32,bytes:32:8:ptrs,ptr,bytes:24:4,i32,ptr,ptr simd32
SP1_LAUNCH_BOUNDS(32)
kernel void bp_cached_interpolate_kernel_duplex(
    constant BpInterpolateParams<DuplexChallengerRaw>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    if (blockIdx.x != 0 || sp1_thread_rank >= 32) {
        return;
    }
    if (!sp1::require_simd32(SP1_FAULT, sp1_simd_width)) {
        return;
    }
    const uint lane = sp1_lane;
    ext_t y_0 = ext_t::zero();
    ext_t y_half = ext_t::zero();
    // @sp1-loop: lane-strided sum of the partials; by-value accumulators, no call
    for (int i = int(lane); i < p.num_partials; i += 32) {
        y_0 += p.partials[i];
        y_half += p.partials[p.num_partials + i];
    }
    y_0 = warp_sum_ext(y_0);
    y_half = warp_sum_ext(y_half);
    // Lane 0 overwrites the claim below, so only lane 0 reads it (SB1: no write-after-read across
    // lanes without a barrier).
    const ext_t claim = lane0_ext(lane == 0 ? p.claim[0] : ext_t::zero());
    const ext_t y_1 = claim - y_0;
    if (lane == 0) {
        p.sum_values[3 * p.round_num + 0] = y_0;
        p.sum_values[3 * p.round_num + 1] = y_half;
        p.sum_values[3 * p.round_num + 2] = y_1;
    }
    // c0 = y0, c1 = 4 yh - 3 y0 - y1, c2 = 2 y0 - 4 yh + 2 y1 (bp_cached.cuh's closed form).
    const ext_t y0x2 = y_0 + y_0;
    const ext_t yhx2 = y_half + y_half;
    const ext_t yhx4 = yhx2 + yhx2;
    const Quad q = Quad{y_0, yhx4 - y0x2 - y_0 - y_1, y0x2 - yhx4 + y_1 + y_1};
    const DuplexChallengerDevice g = duplex_challenger(p.challenger);
    WarpDuplex w = WarpDuplex::stage(g, lane);
    const ext_t alpha = w.observe_exts_sample_ext(q.c0, q.c1, q.c2);
    w.unstage(g);
    if (lane == 0) {
        p.rho[p.d.N - 1 - p.round_num] = alpha;
        p.claim[0] = eval_quad(q, alpha);
    }
}
