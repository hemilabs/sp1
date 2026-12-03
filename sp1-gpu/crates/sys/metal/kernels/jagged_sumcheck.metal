// Jagged sumcheck and hadamard sumcheck kernels of the Metal backend (docs/metal-port/PLAN.md
// section 6, W2 row I4a: "Jagged sumcheck / hadamard sumcheck (6)").
//
// Ported from the CUDA sources (no PTX path; HIP compiles the same code, SYCL the same templates):
// - `sys/lib/jagged_sumcheck/hadamard.cu:12-56`    hadamardSumAsPoly<F, EF>, 2 getters;
// - `sys/lib/jagged_sumcheck/hadamard.cu:58-140`   hadamardFixLastVariableAndSumAsPoly<F, EF>,
//   2 getters;
// - `sys/lib/jagged_sumcheck/jagged_sumcheck.cu:9-84`   jaggedTwoRoundSumAsPoly, 1 getter;
// - `sys/lib/jagged_sumcheck/jagged_sumcheck.cu:86-149` jaggedTwoRoundFixAndSum, 1 getter;
// - `sys/lib/jagged_sumcheck/jagged_sumcheck.cu:151-276` jaggedTwoRoundSumAsPolyFactored and
//   jaggedTwoRoundFixAndSumFactored (hemilabs/sp1 #22, eq(z_row, ·) factored), 2 getters;
// - `sys/lib/jagged_sumcheck/jagged_sumcheck.cu:151-237` paddedHadamardFixAndSum, 1 getter
//   (with CUDA's guarded stores at `secondIdx`);
// - `sys/lib/jagged_sumcheck/jagged_sumcheck.cu:245-335` hadamardFoldOne / hadamardFoldAndGrid
//   <FOLDS, ROUNDS>, 4 getters;
// - `sys/include/jagged_sumcheck/jagged_sumcheck.cuh` fixLastVariableInner and
//   JaggedSumcheckData::fixLastVariableValue; `sys/include/tracegen/jagged_tracegen/jagged.cuh`
//   the JaggedMle<JaggedSumcheckData> layout.
//
// Determinism (PLAN 4.13). Every per-element value is computed by one thread in a fixed order. The
// block sums are fixed trees (an xor butterfly over each 32-lane SIMD-group, then CUDA's
// partialBlockReduce tree over the SIMD-group partials in threadgroup memory); the per-block
// partials are summed by the host-side `sum_dim` (K1's kernels). Field addition and multiplication
// are exact, so the outputs equal CUDA's and the CPU's bit for bit, whatever the grouping.
//
// Launch shape. The Rust callers (`jagged_sumcheck/src/{hadamard,sumcheck}.rs`) launch 256-thread
// one-dimensional blocks (grid.y = number of polynomials for hadamardSumAsPoly) with dynamic
// threadgroup memory of one extension element per SIMD-group. The kernels are `simd32`: the launch
// check requires a block that is a whole number of 32-wide SIMD-groups. No kernel returns before
// its block reductions, so every thread reaches every barrier.
//
// R17/R18 (PLAN 4.4). CUDA's private arrays (`acc[8]`, `q[2][2]`, `once[2]`, `folded[2]`,
// `p[G]`/`q[G]`) are written as named scalars, and the FOLDS/ROUNDS template branches as separate
// straight-line functions, so no kernel keeps a private array or a loop over one.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

using namespace metal;

typedef kb31_t felt_t;
typedef kb31_extension_t ext_t;

namespace i4a {

// ---------------------------------------------------------------------------------------------
// Block reduction (sum_and_reduce/reduce.cuh:19-63 partialBlockReduce with cg::plus)
// ---------------------------------------------------------------------------------------------
//
// As K1's reduce.metal (whose helpers are local to that TU): CUDA's
// `cg::reduce(tiled_partition<32>, v, cg::plus)` written out as five xor shuffles with constant
// masks into fresh locals (compat.h's generic cg::reduce fails G-IR for extension values,
// E-W1b-7), then CUDA's tail fold and power-of-two tree over the SIMD-group partials.

SP1_FN ext_t simd_xor(ext_t v, ushort mask) {
    return ext_t(kb31_t(metal::simd_shuffle_xor(v.value[0].val, mask)),
                 kb31_t(metal::simd_shuffle_xor(v.value[1].val, mask)),
                 kb31_t(metal::simd_shuffle_xor(v.value[2].val, mask)),
                 kb31_t(metal::simd_shuffle_xor(v.value[3].val, mask)));
}

// The value of lane `src` (CUDA's `tile.shfl(v, 0)` on a tile of 2 is `src = lane & ~1`).
SP1_FN ext_t simd_read(ext_t v, ushort src) {
    return ext_t(kb31_t(metal::simd_shuffle(v.value[0].val, src)),
                 kb31_t(metal::simd_shuffle(v.value[1].val, src)),
                 kb31_t(metal::simd_shuffle(v.value[2].val, src)),
                 kb31_t(metal::simd_shuffle(v.value[3].val, src)));
}

SP1_FN ext_t simd_sum(ext_t v) {
    const ext_t s16 = v + simd_xor(v, 16);
    const ext_t s8 = s16 + simd_xor(s16, 8);
    const ext_t s4 = s8 + simd_xor(s8, 4);
    const ext_t s2 = s4 + simd_xor(s4, 2);
    return s2 + simd_xor(s2, 1);
}

// The block's sum of `val`, valid in rank 0 (CUDA's contract). `shared` holds block_size / 32
// elements. Ends with a barrier, so back-to-back calls are ordered (CUDA asks callers for the
// `block.sync()` between calls; this helper always does it).
SP1_FN ext_t block_sum(uint rank, uint block_size, ext_t val, threadgroup ext_t* shared) {
    const ext_t warp_sum = simd_sum(val);
    if ((rank & 31u) == 0) {
        shared[rank / 32u] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n = int(block_size / 32u);
    int pow2 = 1;
    // @sp1-loop: integer doubling, no private array, no call
    while ((pow2 << 1) <= n) {
        pow2 <<= 1;
    }
    const int r = int(rank);
    if (pow2 < n) {
        const int tail = n - pow2;
        if (r < tail) {
            const ext_t a = shared[r];
            const ext_t b = shared[r + pow2];
            shared[r] = a + b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // @sp1-loop: fixed tree in threadgroup memory; the trip count depends on the block size only
    for (int stride = pow2 / 2; stride > 0; stride /= 2) {
        if (r < stride) {
            const ext_t a = shared[r];
            const ext_t b = shared[r + stride];
            shared[r] = a + b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ext_t total = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// alpha * one + (1 - alpha) * zero, CUDA's `alpha * oneValue + (F::one() - alpha) * zeroValue`
// (F::one() - alpha equals EF::one() - alpha as a field element).
SP1_FN ext_t fold_value(ext_t alpha, felt_t one_v, felt_t zero_v) {
    return alpha * one_v + (ext_t::one() - alpha) * zero_v;
}
SP1_FN ext_t fold_value(ext_t alpha, ext_t one_v, ext_t zero_v) {
    return alpha * one_v + (ext_t::one() - alpha) * zero_v;
}

}  // namespace i4a

using namespace i4a;

// ---------------------------------------------------------------------------------------------
// hadamard.cu: the "playground" hadamard sumcheck (simple_hadamard_sumcheck)
// ---------------------------------------------------------------------------------------------

// hadamardSumAsPoly<F, EF>(EF* result, const F* base_mle, const EF* ext_mle,
// size_t numVariablesMinusOne, size_t numPolys): per block, the sums over its pairs (2i, 2i + 1)
// of every polynomial j of p(2i) q(2i) (evalZero) and (p(2i) + p(2i+1)) (q(2i) + q(2i+1))
// (evalHalf, 4 h(1/2)). result[gridDim.x * blockIdx.y + blockIdx.x] = evalZero,
// result[gridDim.x * gridDim.y + gridDim.x * blockIdx.y + blockIdx.x] = evalHalf.
template <typename F>
struct HadamardSumParams {
    device ext_t* result;
    const device F* base_mle;
    const device ext_t* ext_mle;
    ulong num_variables_minus_one;
    ulong num_polys;
};

template <typename F>
kernel void hadamard_sum_as_poly(constant HadamardSumParams<F>& p [[buffer(0)]], SP1_SMEM_ARG,
                                 SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ulong height = ulong(1) << p.num_variables_minus_one;
    const ulong input_height = height << 1;
    ext_t eval_zero = ext_t::zero();
    ext_t eval_half = ext_t::zero();
    const ulong stride_x = ulong(blockDim.x) * gridDim.x;
    const ulong stride_y = ulong(blockDim.y) * gridDim.y;
    // @sp1-loop: grid-stride over pairs; by-value accumulators, no call, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < height; i += stride_x) {
        // @sp1-loop: grid-stride over polynomials; by-value accumulators, no call
        for (ulong j = ulong(blockDim.y) * blockIdx.y + threadIdx.y; j < p.num_polys;
             j += stride_y) {
            const ulong even_idx = j * input_height + (i << 1);
            const ulong odd_idx = even_idx + 1;
            const F zero_base = p.base_mle[even_idx];
            const F one_base = p.base_mle[odd_idx];
            const ext_t zero_ext = p.ext_mle[even_idx];
            const ext_t one_ext = p.ext_mle[odd_idx];
            eval_zero += zero_ext * zero_base;
            eval_half += (zero_ext + one_ext) * (zero_base + one_base);
        }
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t zero_sum = block_sum(sp1_thread_rank, block_size, eval_zero, shared);
    const ext_t half_sum = block_sum(sp1_thread_rank, block_size, eval_half, shared);
    if (sp1_thread_rank == 0) {
        const ulong slot = ulong(gridDim.x) * blockIdx.y + blockIdx.x;
        p.result[slot] = zero_sum;
        p.result[ulong(gridDim.x) * gridDim.y + slot] = half_sum;
    }
}

// @sp1-kernel hadamard_sum_as_poly_base_ext_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("hadamard_sum_as_poly_base_ext_kernel")]] kernel void
hadamard_sum_as_poly<felt_t>(constant HadamardSumParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG,
                             SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel hadamard_sum_as_poly_ext_ext_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("hadamard_sum_as_poly_ext_ext_kernel")]] kernel void
hadamard_sum_as_poly<ext_t>(constant HadamardSumParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG,
                            SP1_KERNEL_INDEX_ARGS);

// hadamardFixLastVariableAndSumAsPoly<F, EF>(const F* base_input, const EF* ext_input,
// EF* base_output, EF* ext_output, EF alpha, EF* univariate_result, size_t inputHeight): folds
// both inputs at alpha (an odd height's last pair pads with zero) and sums the next round's
// evalZero (even outputs, p q) and evalHalf (output pairs, (p0 + p1)(q0 + q1)). As in CUDA, the
// odd thread of each lane pair reads its even neighbour's folded values (CUDA's tile of 2), so
// the pairing assumes an even block size and an even grid stride (the callers' 256). The
// partials land as in hadamardSumAsPoly. CUDA's note "this does not correctly handle padding"
// applies unchanged (the semantics are ported as they are).
template <typename F>
struct HadamardFixAndSumParams {
    const device F* base_input;
    const device ext_t* ext_input;
    device ext_t* base_output;
    device ext_t* ext_output;
    ext_t alpha;
    device ext_t* univariate_result;
    ulong input_height;
};

template <typename F>
kernel void hadamard_fix_last_variable_and_sum_as_poly(
    constant HadamardFixAndSumParams<F>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ulong input_height = p.input_height;
    const ulong output_height = (input_height + 1) >> 1;
    const bool padding = (input_height & 1) != 0;
    const ext_t alpha = p.alpha;
    ext_t eval_zero = ext_t::zero();
    ext_t eval_half = ext_t::zero();
    const ushort pair_lane = ushort(sp1_lane & ~1u);
    const bool am_even = (sp1_lane & 1u) == 0;

    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over outputs; by-value accumulators, no call, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < output_height; i += stride) {
        const ulong start = i << 1;
        const bool last_padded = padding && i >= output_height - 1;

        const F base_zero = p.base_input[start];
        const F base_one = last_padded ? F::zero() : p.base_input[start + 1];
        const ext_t base_value = fold_value(alpha, base_one, base_zero);
        p.base_output[i] = base_value;

        const ext_t ext_zero = p.ext_input[start];
        const ext_t ext_one = last_padded ? ext_t::zero() : p.ext_input[start + 1];
        const ext_t ext_value = fold_value(alpha, ext_one, ext_zero);
        p.ext_output[i] = ext_value;

        // The even lane of the pair is active whenever the odd one is (it holds the smaller i).
        const ext_t prev_base = simd_read(base_value, pair_lane);
        const ext_t prev_ext = simd_read(ext_value, pair_lane);
        if (am_even) {
            eval_zero += ext_value * base_value;
        } else {
            eval_half += (prev_ext + ext_value) * (prev_base + base_value);
        }
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t zero_sum = block_sum(sp1_thread_rank, block_size, eval_zero, shared);
    const ext_t half_sum = block_sum(sp1_thread_rank, block_size, eval_half, shared);
    if (sp1_thread_rank == 0) {
        const ulong slot = ulong(gridDim.x) * blockIdx.y + blockIdx.x;
        p.univariate_result[slot] = zero_sum;
        p.univariate_result[ulong(gridDim.x) * gridDim.y + slot] = half_sum;
    }
}

// @sp1-kernel hadamard_fix_last_variable_and_sum_as_poly_base_ext_kernel args=ptr,ptr,ptr,ptr,ext,ptr,u64 simd32
template [[host_name("hadamard_fix_last_variable_and_sum_as_poly_base_ext_kernel")]] kernel void
hadamard_fix_last_variable_and_sum_as_poly<felt_t>(
    constant HadamardFixAndSumParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel hadamard_fix_last_variable_and_sum_as_poly_ext_ext_kernel args=ptr,ptr,ptr,ptr,ext,ptr,u64 simd32
template [[host_name("hadamard_fix_last_variable_and_sum_as_poly_ext_ext_kernel")]] kernel void
hadamard_fix_last_variable_and_sum_as_poly<ext_t>(
    constant HadamardFixAndSumParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// jagged_sumcheck.cu: the jagged sumcheck of the shard prover
// ---------------------------------------------------------------------------------------------

// JaggedMle<JaggedSumcheckData> (jagged.cuh, jagged_sumcheck.cuh), passed by value: the Rust
// `JaggedFirstRoundPolyRaw` (`jagged_sumcheck/src/sumcheck.rs`), 56 bytes, 8-aligned.
// colIndex[j] is the column of dense pair j, startIndices[c] the first pair of column c; the
// first-round p is base[2j + y] and q is eqZCol[c] * eqZRow[2 (j - startIndices[c]) + y].
// With eq(z_row, ·) factored (hemilabs/sp1 #22, `EqZRow::Factored`), eqZRow is null and
// eqZRow[4m + l] = eqZRowQuad[m] * E[l], E the eq table of z_row's last two coordinates (applied
// by the host or passed in); else eqZRowQuad is null. `height` is half the number of base values
// (the number of dense pairs).
struct JaggedSumcheckMle {
    const device uint* col_index;
    const device uint* start_indices;
    const device felt_t* base;
    const device ext_t* eq_z_col;
    const device ext_t* eq_z_row;
    const device ext_t* eq_z_row_quad;
    ulong height;
};

// q at (pair j, element 0) and (pair j, element 1).
SP1_FN void jagged_q(constant JaggedSumcheckMle& m, ulong j, thread ext_t& q0, thread ext_t& q1) {
    const ulong col = m.col_index[j];
    const ulong start = m.start_indices[col];
    const ulong row = j - start;
    const ext_t eq_col = m.eq_z_col[col];
    q0 = eq_col * m.eq_z_row[row << 1];
    q1 = eq_col * m.eq_z_row[(row << 1) + 1];
}

// JaggedSumcheckData::fixLastVariableValue (jagged_sumcheck.cuh:76-98) for dense pair j: the
// first-round (p, q) folded at alpha.
SP1_FN void jagged_fix_value(constant JaggedSumcheckMle& m, ulong j, ext_t alpha,
                             thread ext_t& p_out, thread ext_t& q_out) {
    ext_t q0, q1;
    jagged_q(m, j, q0, q1);
    q_out = alpha.interpolateLinear(q1, q0);
    const felt_t b0 = m.base[j << 1];
    const felt_t b1 = m.base[(j << 1) + 1];
    p_out = alpha.interpolateLinear(b1, b0);
}

// jaggedTwoRoundSumAsPoly(ext_t* evaluations, JaggedMle<JaggedSumcheckData> inputJaggedMle):
// the two-round polynomial h(X, Y) = sum_i p(i, X, Y) q(i, X, Y) on {0, 1, 1/2}^2 (Y the
// round-1 variable within a dense pair, X the round-2 variable selecting the pair), 8 values in
// the order h(0,0), h(0,1), 4h(0,1/2), h(1,0), 4h(1,1/2), 4h(1/2,0), 4h(1/2,1), 16h(1/2,1/2);
// evaluations[k * gridDim.x * gridDim.y + gridDim.x * blockIdx.y + blockIdx.x] holds the block's
// partial of value k. Column lengths are padded to a multiple of 16, so there are no bounds checks
// (the host asserts an even pair count).
struct JaggedTwoRoundSumParams {
    device ext_t* evaluations;
    JaggedSumcheckMle mle;
};

// @sp1-kernel jagged_two_round_sum_as_poly args=ptr,bytes:56:8:ptrs6 simd32
kernel void jagged_two_round_sum_as_poly(constant JaggedTwoRoundSumParams& p [[buffer(0)]],
                                         SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    ext_t a0 = ext_t::zero(), a1 = ext_t::zero(), a2 = ext_t::zero(), a3 = ext_t::zero();
    ext_t a4 = ext_t::zero(), a5 = ext_t::zero(), a6 = ext_t::zero(), a7 = ext_t::zero();

    const ulong count = p.mle.height >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over pair couples; by-value accumulators, inline calls only
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        // q[x][y] for pair 2i + x, element y.
        ext_t q00, q01, q10, q11;
        jagged_q(p.mle, i << 1, q00, q01);
        jagged_q(p.mle, (i << 1) + 1, q10, q11);
        // p[x][y] = base[4i + 2x + y].
        const felt_t b00 = p.mle.base[i << 2];
        const felt_t b01 = p.mle.base[(i << 2) + 1];
        const felt_t b10 = p.mle.base[(i << 2) + 2];
        const felt_t b11 = p.mle.base[(i << 2) + 3];

        a0 += q00 * b00;
        a1 += q01 * b01;
        a2 += (q00 + q01) * (b00 + b01);
        a3 += q10 * b10;
        a4 += (q10 + q11) * (b10 + b11);
        a5 += (q00 + q10) * (b00 + b10);
        a6 += (q01 + q11) * (b01 + b11);
        a7 += (q00 + q01 + q10 + q11) * (b00 + b01 + b10 + b11);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const uint rank = sp1_thread_rank;
    const ulong plane = ulong(gridDim.x) * gridDim.y;
    const ulong slot = ulong(gridDim.x) * blockIdx.y + blockIdx.x;
    const ext_t s0 = block_sum(rank, block_size, a0, shared);
    const ext_t s1 = block_sum(rank, block_size, a1, shared);
    const ext_t s2 = block_sum(rank, block_size, a2, shared);
    const ext_t s3 = block_sum(rank, block_size, a3, shared);
    const ext_t s4 = block_sum(rank, block_size, a4, shared);
    const ext_t s5 = block_sum(rank, block_size, a5, shared);
    const ext_t s6 = block_sum(rank, block_size, a6, shared);
    const ext_t s7 = block_sum(rank, block_size, a7, shared);
    if (rank == 0) {
        p.evaluations[slot] = s0;
        p.evaluations[plane + slot] = s1;
        p.evaluations[2 * plane + slot] = s2;
        p.evaluations[3 * plane + slot] = s3;
        p.evaluations[4 * plane + slot] = s4;
        p.evaluations[5 * plane + slot] = s5;
        p.evaluations[6 * plane + slot] = s6;
        p.evaluations[7 * plane + slot] = s7;
    }
}

// jaggedTwoRoundFixAndSum(ext_t* evaluations, JaggedMle<JaggedSumcheckData> inputJaggedMle,
// ext_t* output_p, ext_t* output_q, ext_t alpha1, ext_t alpha2): folds the first two challenges
// (alpha1 within a pair, then alpha2 across pairs) into (p, q) at a quarter of the dense size and
// sums the third round's evalZero and evalHalf (partials as hadamardSumAsPoly's). No bounds checks
// (the host asserts a pair count that is a multiple of 4).
struct JaggedTwoRoundFixParams {
    device ext_t* evaluations;
    JaggedSumcheckMle mle;
    device ext_t* output_p;
    device ext_t* output_q;
    ext_t alpha1;
    ext_t alpha2;
};

// The doubly-folded (p, q) at output k (from dense pairs 2k and 2k + 1).
SP1_FN void jagged_fold_twice(constant JaggedSumcheckMle& m, ulong k, ext_t alpha1, ext_t alpha2,
                              thread ext_t& p_out, thread ext_t& q_out) {
    ext_t p0, q0, p1, q1;
    jagged_fix_value(m, k << 1, alpha1, p0, q0);
    jagged_fix_value(m, (k << 1) + 1, alpha1, p1, q1);
    p_out = alpha2.interpolateLinear(p1, p0);
    q_out = alpha2.interpolateLinear(q1, q0);
}

// @sp1-kernel jagged_two_round_fix_and_sum args=ptr,bytes:56:8:ptrs6,ptr,ptr,ext,ext simd32
kernel void jagged_two_round_fix_and_sum(constant JaggedTwoRoundFixParams& p [[buffer(0)]],
                                         SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ext_t alpha1 = p.alpha1;
    const ext_t alpha2 = p.alpha2;
    ext_t eval_zero = ext_t::zero();
    ext_t eval_half = ext_t::zero();

    const ulong count = p.mle.height >> 2;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over output pairs; by-value accumulators, inline calls only
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const ulong k0 = i << 1;
        const ulong k1 = k0 + 1;
        ext_t fp0, fq0, fp1, fq1;
        jagged_fold_twice(p.mle, k0, alpha1, alpha2, fp0, fq0);
        p.output_p[k0] = fp0;
        p.output_q[k0] = fq0;
        jagged_fold_twice(p.mle, k1, alpha1, alpha2, fp1, fq1);
        p.output_p[k1] = fp1;
        p.output_q[k1] = fq1;

        eval_zero += fq0 * fp0;
        eval_half += (fq0 + fq1) * (fp0 + fp1);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t zero_sum = block_sum(sp1_thread_rank, block_size, eval_zero, shared);
    const ext_t half_sum = block_sum(sp1_thread_rank, block_size, eval_half, shared);
    if (sp1_thread_rank == 0) {
        const ulong slot = ulong(gridDim.x) * blockIdx.y + blockIdx.x;
        p.evaluations[slot] = zero_sum;
        p.evaluations[ulong(gridDim.x) * gridDim.y + slot] = half_sum;
    }
}

// ---------------------------------------------------------------------------------------------
// The two kernels above with eq(z_row, ·) factored (jagged_sumcheck.cu:151-276, hemilabs/sp1 #22)
// ---------------------------------------------------------------------------------------------
//
// When every column's height is a multiple of 8 (the host checks it, `EqZRow::new`), the 4
// elements of a sum-as-poly iteration and the 8 of a fix-and-sum iteration lie in one column at
// rows 4m.. and 8m..; q is then eqZCol[c] * eqZRowQuad[m] times a constant of the element's
// position, which the host applies (sum-as-poly) or passes in (fix-and-sum's `q_scale`: E folded
// with both challenges). The field arithmetic is exact, so the outputs equal the full-table
// kernels' values. Same launch shape, reductions and partial layout as those kernels.

// acc[k] = sum of (base combination k) * eqZCol[c] * eqZRowQuad[m]: the host multiplies value k by
// the combination of E that `jagged_two_round_sum_as_poly` applies to q.
// @sp1-kernel jagged_two_round_sum_as_poly_factored args=ptr,bytes:56:8:ptrs6 simd32
kernel void jagged_two_round_sum_as_poly_factored(
    constant JaggedTwoRoundSumParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    ext_t a0 = ext_t::zero(), a1 = ext_t::zero(), a2 = ext_t::zero(), a3 = ext_t::zero();
    ext_t a4 = ext_t::zero(), a5 = ext_t::zero(), a6 = ext_t::zero(), a7 = ext_t::zero();

    const ulong count = p.mle.height >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over pair couples; by-value accumulators, no call, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        // Pairs 2i and 2i + 1: elements 4i..4i + 3, rows 4m..4m + 3 of one column.
        const ulong j = i << 1;
        const ulong col = p.mle.col_index[j];
        const ulong row = j - ulong(p.mle.start_indices[col]);
        const ext_t w = p.mle.eq_z_col[col] * p.mle.eq_z_row_quad[row >> 1];
        const felt_t b00 = p.mle.base[i << 2];
        const felt_t b01 = p.mle.base[(i << 2) + 1];
        const felt_t b10 = p.mle.base[(i << 2) + 2];
        const felt_t b11 = p.mle.base[(i << 2) + 3];

        a0 += w * b00;
        a1 += w * b01;
        a2 += w * (b00 + b01);
        a3 += w * b10;
        a4 += w * (b10 + b11);
        a5 += w * (b00 + b10);
        a6 += w * (b01 + b11);
        a7 += w * (b00 + b01 + b10 + b11);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const uint rank = sp1_thread_rank;
    const ulong plane = ulong(gridDim.x) * gridDim.y;
    const ulong slot = ulong(gridDim.x) * blockIdx.y + blockIdx.x;
    const ext_t s0 = block_sum(rank, block_size, a0, shared);
    const ext_t s1 = block_sum(rank, block_size, a1, shared);
    const ext_t s2 = block_sum(rank, block_size, a2, shared);
    const ext_t s3 = block_sum(rank, block_size, a3, shared);
    const ext_t s4 = block_sum(rank, block_size, a4, shared);
    const ext_t s5 = block_sum(rank, block_size, a5, shared);
    const ext_t s6 = block_sum(rank, block_size, a6, shared);
    const ext_t s7 = block_sum(rank, block_size, a7, shared);
    if (rank == 0) {
        p.evaluations[slot] = s0;
        p.evaluations[plane + slot] = s1;
        p.evaluations[2 * plane + slot] = s2;
        p.evaluations[3 * plane + slot] = s3;
        p.evaluations[4 * plane + slot] = s4;
        p.evaluations[5 * plane + slot] = s5;
        p.evaluations[6 * plane + slot] = s6;
        p.evaluations[7 * plane + slot] = s7;
    }
}

// jaggedTwoRoundFixAndSumFactored(..., ext_t alpha1, ext_t alpha2, ext_t qScale): the doubly
// folded q at rows 4m.. is eqZCol[c] * eqZRowQuad[m] * qScale, with
// qScale = sum_{u,y} L_{alpha2}(u) L_{alpha1}(y) E[2u + y]; p is folded as in the full kernel.
struct JaggedTwoRoundFixFactoredParams {
    device ext_t* evaluations;
    JaggedSumcheckMle mle;
    device ext_t* output_p;
    device ext_t* output_q;
    ext_t alpha1;
    ext_t alpha2;
    ext_t q_scale;
};

// The doubly-folded p at output k (dense pairs 2k and 2k + 1), as `jagged_fold_twice`'s.
SP1_FN ext_t jagged_fold_p_twice(constant JaggedSumcheckMle& m, ulong k, ext_t alpha1,
                                 ext_t alpha2) {
    const ulong j0 = k << 1;
    const ulong j1 = j0 + 1;
    const ext_t once0 = alpha1.interpolateLinear(m.base[(j0 << 1) + 1], m.base[j0 << 1]);
    const ext_t once1 = alpha1.interpolateLinear(m.base[(j1 << 1) + 1], m.base[j1 << 1]);
    return alpha2.interpolateLinear(once1, once0);
}

// @sp1-kernel jagged_two_round_fix_and_sum_factored args=ptr,bytes:56:8:ptrs6,ptr,ptr,ext,ext,ext simd32
kernel void jagged_two_round_fix_and_sum_factored(
    constant JaggedTwoRoundFixFactoredParams& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ext_t alpha1 = p.alpha1;
    const ext_t alpha2 = p.alpha2;
    const ext_t q_scale = p.q_scale;
    ext_t eval_zero = ext_t::zero();
    ext_t eval_half = ext_t::zero();

    const ulong count = p.mle.height >> 2;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over output pairs; by-value accumulators, inline calls only
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        // Pairs 4i..4i + 3: elements 8i..8i + 7, rows 8m..8m + 7 of one column.
        const ulong j0 = i << 2;
        const ulong col = p.mle.col_index[j0];
        const ulong row = j0 - ulong(p.mle.start_indices[col]);
        const ext_t w = p.mle.eq_z_col[col] * q_scale;
        const ulong k0 = i << 1;
        const ulong k1 = k0 + 1;
        const ext_t fp0 = jagged_fold_p_twice(p.mle, k0, alpha1, alpha2);
        const ext_t fq0 = w * p.mle.eq_z_row_quad[row >> 1];
        p.output_p[k0] = fp0;
        p.output_q[k0] = fq0;
        const ext_t fp1 = jagged_fold_p_twice(p.mle, k1, alpha1, alpha2);
        const ext_t fq1 = w * p.mle.eq_z_row_quad[(row >> 1) + 1];
        p.output_p[k1] = fp1;
        p.output_q[k1] = fq1;

        eval_zero += fq0 * fp0;
        eval_half += (fq0 + fq1) * (fp0 + fp1);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t zero_sum = block_sum(sp1_thread_rank, block_size, eval_zero, shared);
    const ext_t half_sum = block_sum(sp1_thread_rank, block_size, eval_half, shared);
    if (sp1_thread_rank == 0) {
        const ulong slot = ulong(gridDim.x) * blockIdx.y + blockIdx.x;
        p.evaluations[slot] = zero_sum;
        p.evaluations[ulong(gridDim.x) * gridDim.y + slot] = half_sum;
    }
}

// fixLastVariableInner (jagged_sumcheck.cuh:15-48): (p, q) at output i, folded at alpha, with an
// odd input height's missing last element read as zero.
SP1_FN void padded_fold_pair(const device ext_t* base_input, const device ext_t* ext_input,
                             ext_t alpha, ulong height, ulong i, thread ext_t& p_out,
                             thread ext_t& q_out) {
    const ulong zero_idx = i << 1;
    const ulong one_idx = zero_idx + 1;
    const ext_t one_minus_alpha = ext_t::one() - alpha;
    const ext_t base_zero = base_input[zero_idx];
    const ext_t base_one = one_idx >= height ? ext_t::zero() : base_input[one_idx];
    p_out = alpha * base_one + one_minus_alpha * base_zero;
    const ext_t ext_zero = ext_input[zero_idx];
    const ext_t ext_one = one_idx >= height ? ext_t::zero() : ext_input[one_idx];
    q_out = alpha * ext_one + one_minus_alpha * ext_zero;
}

// paddedHadamardFixAndSum(const ext_t* base_input, const ext_t* ext_input, ext_t* base_output,
// ext_t* ext_output, ext_t alpha, ext_t* univariate_result, size_t inputHeight): one thread per
// output pair (2i, 2i + 1): folds both, stores them (the store at 2i + 1 only when it is in range,
// CUDA's fix), and sums the next round's p q at 2i and (p0 + p1)(q0 + q1), a missing 2i + 1 being
// zero. Partials as hadamardSumAsPoly's.
struct PaddedFixAndSumParams {
    const device ext_t* base_input;
    const device ext_t* ext_input;
    device ext_t* base_output;
    device ext_t* ext_output;
    ext_t alpha;
    device ext_t* univariate_result;
    ulong input_height;
};

// @sp1-kernel padded_hadamard_fix_and_sum args=ptr,ptr,ptr,ptr,ext,ptr,u64 simd32
kernel void padded_hadamard_fix_and_sum(constant PaddedFixAndSumParams& p [[buffer(0)]],
                                        SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ulong input_height = p.input_height;
    const ulong output_height = (input_height + 1) >> 1;
    const ulong half_output_height = (output_height + 1) >> 1;
    const ext_t alpha = p.alpha;
    ext_t eval_zero = ext_t::zero();
    ext_t eval_half = ext_t::zero();

    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over output pairs; by-value accumulators, inline calls only
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < half_output_height;
         i += stride) {
        const ulong first = i << 1;
        const ulong second = first + 1;
        ext_t p1, q1;
        padded_fold_pair(p.base_input, p.ext_input, alpha, input_height, first, p1, q1);
        p.base_output[first] = p1;
        p.ext_output[first] = q1;
        ext_t p2 = ext_t::zero();
        ext_t q2 = ext_t::zero();
        if (second < output_height) {
            padded_fold_pair(p.base_input, p.ext_input, alpha, input_height, second, p2, q2);
            p.base_output[second] = p2;
            p.ext_output[second] = q2;
        }
        eval_zero += p1 * q1;
        eval_half += (p1 + p2) * (q1 + q2);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t zero_sum = block_sum(sp1_thread_rank, block_size, eval_zero, shared);
    const ext_t half_sum = block_sum(sp1_thread_rank, block_size, eval_half, shared);
    if (sp1_thread_rank == 0) {
        const ulong slot = ulong(gridDim.x) * blockIdx.y + blockIdx.x;
        p.univariate_result[slot] = zero_sum;
        p.univariate_result[ulong(gridDim.x) * gridDim.y + slot] = half_sum;
    }
}

// ---------------------------------------------------------------------------------------------
// The multi-round hadamard tail (jagged_sumcheck.cu:245-335)
// ---------------------------------------------------------------------------------------------
//
// hadamardFoldAndGrid<FOLDS, ROUNDS>(const ext_t* p_in, const ext_t* q_in, ext_t* p_out,
// ext_t* q_out, ext_t a1, ext_t a2, ext_t* result, size_t inHeight): folds FOLDS (1 or 2) pending
// challenges (a1 first) into (p, q) and accumulates the sums of the next ROUNDS (1 or 2) rounds.
// Out-of-range inputs and outputs are zeros. With ROUNDS = 1 the 2 sums are p q at even outputs and
// (p0 + p1)(q0 + q1) over output pairs; with ROUNDS = 2 the 8 grid values of
// jaggedTwoRoundSumAsPoly over output quadruples (element 2x + y). result[k * gridDim.x + blockIdx.x]
// holds the block's partial of sum k (one-dimensional grid).

struct FoldAndGridParams {
    const device ext_t* p_in;
    const device ext_t* q_in;
    device ext_t* p_out;
    device ext_t* q_out;
    ext_t a1;
    ext_t a2;
    device ext_t* result;
    ulong in_height;
};

// hadamardFoldOne<FOLDS>: the folded value at output o.
template <int FOLDS>
SP1_FN ext_t fold_one(const device ext_t* in, ulong in_height, ulong o, ext_t a1, ext_t a2);

template <>
SP1_FN ext_t fold_one<1>(const device ext_t* in, ulong in_height, ulong o, ext_t a1, ext_t a2) {
    const ulong z = o << 1;
    const ext_t x0 = in[z];
    const ext_t x1 = (z + 1 < in_height) ? in[z + 1] : ext_t::zero();
    return a1 * x1 + (ext_t::one() - a1) * x0;
}

template <>
SP1_FN ext_t fold_one<2>(const device ext_t* in, ulong in_height, ulong o, ext_t a1, ext_t a2) {
    const ulong z = o << 2;
    const ext_t x0 = in[z];
    const ext_t x1 = (z + 1 < in_height) ? in[z + 1] : ext_t::zero();
    const ext_t x2 = (z + 2 < in_height) ? in[z + 2] : ext_t::zero();
    const ext_t x3 = (z + 3 < in_height) ? in[z + 3] : ext_t::zero();
    const ext_t oma1 = ext_t::one() - a1;
    const ext_t y0 = a1 * x1 + oma1 * x0;
    const ext_t y1 = a1 * x3 + oma1 * x2;
    return a2 * y1 + (ext_t::one() - a2) * y0;
}

// Folds output o of both polynomials and stores it when o < out_height; zeros otherwise.
template <int FOLDS>
SP1_FN void fold_out(constant FoldAndGridParams& p, ulong out_height, ulong o, thread ext_t& po,
                     thread ext_t& qo) {
    if (o < out_height) {
        po = fold_one<FOLDS>(p.p_in, p.in_height, o, p.a1, p.a2);
        qo = fold_one<FOLDS>(p.q_in, p.in_height, o, p.a1, p.a2);
        p.p_out[o] = po;
        p.q_out[o] = qo;
    } else {
        po = ext_t::zero();
        qo = ext_t::zero();
    }
}

SP1_FN ulong folded_height(ulong in_height, int folds) {
    ulong h = (in_height + 1) >> 1;
    if (folds == 2) {
        h = (h + 1) >> 1;
    }
    return h;
}

// ROUNDS = 1.
template <int FOLDS>
kernel void hadamard_fold_grid1(constant FoldAndGridParams& p [[buffer(0)]], SP1_SMEM_ARG,
                                SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ulong out_height = folded_height(p.in_height, FOLDS);
    const ulong groups = (out_height + 1) / 2;
    ext_t acc0 = ext_t::zero();
    ext_t acc1 = ext_t::zero();
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over output pairs; by-value accumulators, inline calls only
    for (ulong g = ulong(blockIdx.x) * blockDim.x + threadIdx.x; g < groups; g += stride) {
        ext_t p0, q0, p1, q1;
        fold_out<FOLDS>(p, out_height, 2 * g, p0, q0);
        fold_out<FOLDS>(p, out_height, 2 * g + 1, p1, q1);
        acc0 += p0 * q0;
        acc1 += (p0 + p1) * (q0 + q1);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t s0 = block_sum(sp1_thread_rank, block_size, acc0, shared);
    const ext_t s1 = block_sum(sp1_thread_rank, block_size, acc1, shared);
    if (sp1_thread_rank == 0) {
        p.result[blockIdx.x] = s0;
        p.result[ulong(gridDim.x) + blockIdx.x] = s1;
    }
}

// ROUNDS = 2.
template <int FOLDS>
kernel void hadamard_fold_grid2(constant FoldAndGridParams& p [[buffer(0)]], SP1_SMEM_ARG,
                                SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ulong out_height = folded_height(p.in_height, FOLDS);
    const ulong groups = (out_height + 3) / 4;
    ext_t a0 = ext_t::zero(), a1 = ext_t::zero(), a2 = ext_t::zero(), a3 = ext_t::zero();
    ext_t a4 = ext_t::zero(), a5 = ext_t::zero(), a6 = ext_t::zero(), a7 = ext_t::zero();
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over output quadruples; by-value accumulators, inline calls only
    for (ulong g = ulong(blockIdx.x) * blockDim.x + threadIdx.x; g < groups; g += stride) {
        ext_t p0, q0, p1, q1, p2, q2, p3, q3;
        fold_out<FOLDS>(p, out_height, 4 * g, p0, q0);
        fold_out<FOLDS>(p, out_height, 4 * g + 1, p1, q1);
        fold_out<FOLDS>(p, out_height, 4 * g + 2, p2, q2);
        fold_out<FOLDS>(p, out_height, 4 * g + 3, p3, q3);
        // element 2x + y
        a0 += p0 * q0;
        a1 += p1 * q1;
        a2 += (p0 + p1) * (q0 + q1);
        a3 += p2 * q2;
        a4 += (p2 + p3) * (q2 + q3);
        a5 += (p0 + p2) * (q0 + q2);
        a6 += (p1 + p3) * (q1 + q3);
        a7 += (p0 + p1 + p2 + p3) * (q0 + q1 + q2 + q3);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const uint rank = sp1_thread_rank;
    const ulong gx = gridDim.x;
    const ext_t s0 = block_sum(rank, block_size, a0, shared);
    const ext_t s1 = block_sum(rank, block_size, a1, shared);
    const ext_t s2 = block_sum(rank, block_size, a2, shared);
    const ext_t s3 = block_sum(rank, block_size, a3, shared);
    const ext_t s4 = block_sum(rank, block_size, a4, shared);
    const ext_t s5 = block_sum(rank, block_size, a5, shared);
    const ext_t s6 = block_sum(rank, block_size, a6, shared);
    const ext_t s7 = block_sum(rank, block_size, a7, shared);
    if (rank == 0) {
        p.result[blockIdx.x] = s0;
        p.result[gx + blockIdx.x] = s1;
        p.result[2 * gx + blockIdx.x] = s2;
        p.result[3 * gx + blockIdx.x] = s3;
        p.result[4 * gx + blockIdx.x] = s4;
        p.result[5 * gx + blockIdx.x] = s5;
        p.result[6 * gx + blockIdx.x] = s6;
        p.result[7 * gx + blockIdx.x] = s7;
    }
}

// @sp1-kernel hadamard_fold1_grid1 args=ptr,ptr,ptr,ptr,ext,ext,ptr,u64 simd32
template [[host_name("hadamard_fold1_grid1")]] kernel void hadamard_fold_grid1<1>(
    constant FoldAndGridParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel hadamard_fold2_grid1 args=ptr,ptr,ptr,ptr,ext,ext,ptr,u64 simd32
template [[host_name("hadamard_fold2_grid1")]] kernel void hadamard_fold_grid1<2>(
    constant FoldAndGridParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel hadamard_fold1_grid2 args=ptr,ptr,ptr,ptr,ext,ext,ptr,u64 simd32
template [[host_name("hadamard_fold1_grid2")]] kernel void hadamard_fold_grid2<1>(
    constant FoldAndGridParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel hadamard_fold2_grid2 args=ptr,ptr,ptr,ptr,ext,ext,ptr,u64 simd32
template [[host_name("hadamard_fold2_grid2")]] kernel void hadamard_fold_grid2<2>(
    constant FoldAndGridParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
