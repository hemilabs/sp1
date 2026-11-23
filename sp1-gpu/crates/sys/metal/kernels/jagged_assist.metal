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
// (interpolateAndObserve, as CUDA) or on the warp challenger staged in threadgroup memory
// (bpCachedInterpolateAndObserve's CUDA/HIP warp path); MultiField32 runs on the device buffers on
// one thread (CUDA's path). A MultiField32 challenger whose shape is not the BN254/KoalaBear one
// raises FAULT_SHAPE (CUDA asserts part of it).
//
// Block sums (bpCachedRound/Round2): an xor butterfly per 32-lane SIMD-group, then CUDA's
// partialBlockReduce tree over the SIMD-group partials in threadgroup memory (I4a's helper; no
// compat.h cg::reduce on extension values, E-W1b-7). The per-block partials are summed in a fixed
// order by bpCachedInterpolateAndObserve. Determinism: no atomics, every value one thread's.
//
// Faults (PLAN 4.11): CUDA's `assert(false)` in getPrefixSumValue / getEqVal (unreachable: the
// layer ranges cover every layer) raises FAULT_TRAP and yields zero.
#include <metal_stdlib>

#include "challenger/challenger.h"
#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

using namespace metal;
using namespace sp1chal;

typedef kb31_t felt_t;
typedef kb31_extension_t ext_t;

namespace i4b {

// ---------------------------------------------------------------------------------------------
// The memory states and transitions (branching_program.cuh; FAIL = 4)
// ---------------------------------------------------------------------------------------------

constant constexpr uint BIT_STATE_COUNT = 16;
constant constexpr uint MEMORY_STATE_COUNT = 5;
constant constexpr uint SUCCESS_STATE = 2;        // COMP_SO_FAR_1__CARRY_0
constant constexpr uint INITIAL_MEMORY_STATE = 0;  // COMP_SO_FAR_0__CARRY_0

// TRANSITIONS[bit_state][input_memory_state] (branching_program.cuh:56-73).
constant uint TRANSITIONS[BIT_STATE_COUNT * MEMORY_STATE_COUNT] = {
    0, 4, 2, 4, 4,  //
    2, 4, 2, 4, 4,  //
    4, 1, 4, 3, 4,  //
    4, 3, 4, 3, 4,  //
    4, 0, 4, 0, 4,  //
    4, 0, 4, 2, 4,  //
    0, 4, 0, 4, 4,  //
    0, 4, 2, 4, 4,  //
    4, 1, 4, 3, 4,  //
    4, 3, 4, 3, 4,  //
    1, 4, 3, 4, 4,  //
    3, 4, 3, 4, 4,  //
    0, 4, 0, 4, 4,  //
    0, 4, 2, 4, 4,  //
    4, 1, 4, 1, 4,  //
    4, 1, 4, 3, 4,  //
};

// A vector over the four live memory states.
struct BpVec {
    ext_t s0, s1, s2, s3;
};

// The transition matrix of one layer; a12 = a21 = 0 (no bit state maps those states).
struct BpMat {
    ext_t a00, a01, a02, a03;
    ext_t a10, a11, a13;
    ext_t a20, a22, a23;
    ext_t a30, a31, a32, a33;
};

SP1_FN BpVec bp_unit(uint state) {
    const ext_t z = ext_t::zero();
    const ext_t o = ext_t::one();
    return BpVec{state == 0 ? o : z, state == 1 ? o : z, state == 2 ? o : z, state == 3 ? o : z};
}

SP1_FN ext_t bp_get(BpVec v, uint state) {
    return state == 0 ? v.s0 : state == 1 ? v.s1 : state == 2 ? v.s2 : v.s3;
}

// The layer matrix of the point (p0, p1, p2, p3) = (z_row_l, z_index_l, curr_l, next_l)
// (bp_cached.cuh bpLayerMatrix). pl[b] by CUDA's memoised chain (computePartialLagrange); the
// entries are the sums over {b : TRANSITIONS[b][i] == o} (bit masks over b):
//   a00 0x30c1 {0,6,7,12,13}  a01 0x0400 {10}       a02 0x0002 {1}         a03 0x0800 {11}
//   a10 0x0030 {4,5}          a11 0xc104 {2,8,14,15} a13 0x0208 {3,9}
//   a20 0x1040 {6,12}         a22 0x2083 {0,1,7,13}  a23 0x0c00 {10,11}
//   a30 0x0010 {4}            a31 0x4000 {14}       a32 0x0020 {5}          a33 0x830c {2,3,8,9,15}
SP1_FN BpMat bp_layer_matrix(ext_t p0, ext_t p1, ext_t p2, ext_t p3) {
    const ext_t r1 = p0;
    const ext_t r0 = ext_t::one() - p0;
    // two[2i + 1] = v0[i] p1, two[2i] = v0[i] - two[2i + 1]
    const ext_t t1 = r0 * p1;
    const ext_t t0 = r0 - t1;
    const ext_t t3 = r1 * p1;
    const ext_t t2 = r1 - t3;
    // three[2i + 1] = two[i] p2, three[2i] = two[i] - three[2i + 1]
    const ext_t h1 = t0 * p2;
    const ext_t h0 = t0 - h1;
    const ext_t h3 = t1 * p2;
    const ext_t h2 = t1 - h3;
    const ext_t h5 = t2 * p2;
    const ext_t h4 = t2 - h5;
    const ext_t h7 = t3 * p2;
    const ext_t h6 = t3 - h7;
    // pl[2i + 1] = three[i] p3, pl[2i] = three[i] - pl[2i + 1]
    const ext_t l1 = h0 * p3;
    const ext_t l0 = h0 - l1;
    const ext_t l3 = h1 * p3;
    const ext_t l2 = h1 - l3;
    const ext_t l5 = h2 * p3;
    const ext_t l4 = h2 - l5;
    const ext_t l7 = h3 * p3;
    const ext_t l6 = h3 - l7;
    const ext_t l9 = h4 * p3;
    const ext_t l8 = h4 - l9;
    const ext_t l11 = h5 * p3;
    const ext_t l10 = h5 - l11;
    const ext_t l13 = h6 * p3;
    const ext_t l12 = h6 - l13;
    const ext_t l15 = h7 * p3;
    const ext_t l14 = h7 - l15;
    BpMat a;
    a.a00 = l0 + l6 + l7 + l12 + l13;
    a.a01 = l10;
    a.a02 = l1;
    a.a03 = l11;
    a.a10 = l4 + l5;
    a.a11 = l2 + l8 + l14 + l15;
    a.a13 = l3 + l9;
    a.a20 = l6 + l12;
    a.a22 = l0 + l1 + l7 + l13;
    a.a23 = l10 + l11;
    a.a30 = l4;
    a.a31 = l14;
    a.a32 = l5;
    a.a33 = l2 + l3 + l8 + l9 + l15;
    return a;
}

// A v: (A v)[i] = sum_o A[i][o] v[o].
SP1_FN BpVec bp_mat_vec(BpMat a, BpVec v) {
    return BpVec{a.a00 * v.s0 + a.a01 * v.s1 + a.a02 * v.s2 + a.a03 * v.s3,
                 a.a10 * v.s0 + a.a11 * v.s1 + a.a13 * v.s3,
                 a.a20 * v.s0 + a.a22 * v.s2 + a.a23 * v.s3,
                 a.a30 * v.s0 + a.a31 * v.s1 + a.a32 * v.s2 + a.a33 * v.s3};
}

// v^T A: (v^T A)[o] = sum_i v[i] A[i][o].
SP1_FN BpVec bp_vec_mat(BpVec v, BpMat a) {
    return BpVec{v.s0 * a.a00 + v.s1 * a.a10 + v.s2 * a.a20 + v.s3 * a.a30,
                 v.s0 * a.a01 + v.s1 * a.a11 + v.s3 * a.a31,
                 v.s0 * a.a02 + v.s2 * a.a22 + v.s3 * a.a32,
                 v.s0 * a.a03 + v.s1 * a.a13 + v.s2 * a.a23 + v.s3 * a.a33};
}

SP1_FN ext_t bp_dot(BpVec u, BpVec v) {
    return u.s0 * v.s0 + u.s1 * v.s1 + u.s2 * v.s2 + u.s3 * v.s3;
}

// ---------------------------------------------------------------------------------------------
// Block reduction (I4a's helper: reduce.cuh partialBlockReduce with an xor butterfly)
// ---------------------------------------------------------------------------------------------

SP1_FN ext_t simd_xor(ext_t v, ushort mask) {
    return ext_t(kb31_t(metal::simd_shuffle_xor(v.value[0].val, mask)),
                 kb31_t(metal::simd_shuffle_xor(v.value[1].val, mask)),
                 kb31_t(metal::simd_shuffle_xor(v.value[2].val, mask)),
                 kb31_t(metal::simd_shuffle_xor(v.value[3].val, mask)));
}

SP1_FN ext_t simd_sum(ext_t v) {
    const ext_t s16 = v + simd_xor(v, 16);
    const ext_t s8 = s16 + simd_xor(s16, 8);
    const ext_t s4 = s8 + simd_xor(s8, 4);
    const ext_t s2 = s4 + simd_xor(s4, 2);
    return s2 + simd_xor(s2, 1);
}

// The block's sum of `val`, valid in rank 0. `shared` holds block_size / 32 elements. Ends with a
// barrier, so back-to-back calls are ordered (CUDA's callers put a block.sync() between them).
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

// ---------------------------------------------------------------------------------------------
// Round polynomial (branching_program.cu interpolateQuadratic and the round update)
// ---------------------------------------------------------------------------------------------

struct Quad {
    ext_t c0, c1, c2;
};

// The coefficients of the quadratic through (x_0, y_0), (x_1, y_1), (x_2, y_2), with CUDA's
// operation order (interpolateQuadratic, branching_program.cu:198-268).
SP1_FN Quad interpolate_quadratic(felt_t x_0, felt_t x_1, felt_t x_2, ext_t y_0, ext_t y_1,
                                  ext_t y_2) {
    const felt_t x0102 = (x_0 - x_1) * (x_0 - x_2);
    const felt_t x1012 = (x_1 - x_0) * (x_1 - x_2);
    const felt_t x2021 = (x_2 - x_0) * (x_2 - x_1);
    const felt_t x0102x1012 = x0102 * x1012;
    const felt_t denom = x0102x1012 * x2021;
    const felt_t inv = denom.reciprocal();
    const ext_t coeff_0 = y_0 * inv * x1012 * x2021;
    const ext_t coeff_1 = y_1 * inv * x0102 * x2021;
    const ext_t coeff_2 = y_2 * inv * x0102x1012;
    const ext_t c0c1 = coeff_0 + coeff_1;
    const ext_t c0x1 = coeff_0 * x_1;
    const ext_t c1x0 = coeff_1 * x_0;
    const ext_t c2x0 = coeff_2 * x_0;
    const ext_t c0c1x2 = c0c1 * x_2;
    const felt_t x0x1 = x_0 + x_1;
    const ext_t t2 = c0c1 + coeff_2;
    const ext_t t1 = coeff_2 * x0x1 + c0x1 + c1x0 + c0c1x2;
    const ext_t t0 = (c0x1 + c1x0) * x_2 + c2x0 * x_1;
    return Quad{t0, -t1, t2};
}

// The round polynomial through (0, y_0), (1/2, y_half), (1, y_1) (CUDA's nodes x_0, x_half, x_one).
SP1_FN Quad round_poly(ext_t y_0, ext_t y_half, ext_t y_1) {
    const felt_t x_half = felt_t::one() * felt_t::two().reciprocal();
    return interpolate_quadratic(felt_t::zero(), x_half, felt_t::one(), y_0, y_half, y_1);
}

// c0 + c1 alpha + c2 alpha^2, CUDA's Horner order.
SP1_FN ext_t eval_quad(Quad q, ext_t alpha) {
    return (q.c2 * alpha + q.c1) * alpha + q.c0;
}

// ---------------------------------------------------------------------------------------------
// branchingProgram helpers (branching_program.cu:10-143)
// ---------------------------------------------------------------------------------------------

// A range [start, end) of layer indices.
struct Range {
    int start;
    int end;
    SP1_FN bool in_range(int v) const thread { return v >= start && v < end; }
};

// getIthLeastSignificantVal: point[dim - i - 1], 0 when dim <= i.
SP1_FN ext_t ith_lsv(const device ext_t* point, ulong dim, int i) {
    return dim <= ulong(i) ? ext_t::zero() : point[dim - ulong(i) - 1];
}

// getIthLeastSignificantValFromPoints (column-major points).
SP1_FN felt_t ith_lsv_points(const device felt_t* points, ulong dim, ulong point_idx,
                             ulong num_points, int i) {
    return dim <= ulong(i) ? felt_t::zero() : points[(dim - ulong(i) - 1) * num_points + point_idx];
}

// getPrefixSumValue.
SP1_FN ext_t prefix_sum_value(int lambda_layer_idx, ext_t lambda, Range ps_range, Range rho_range,
                              int layer_idx, ulong column_idx, ulong num_columns,
                              const device felt_t* prefix_sum, ulong prefix_sum_length,
                              const device ext_t* rho, ulong rho_length, sp1::fault f) {
    if (layer_idx == lambda_layer_idx) {
        return lambda;
    }
    if (ps_range.in_range(layer_idx)) {
        return ext_t(
            ith_lsv_points(prefix_sum, prefix_sum_length, column_idx, num_columns, layer_idx));
    }
    if (rho_range.in_range(layer_idx)) {
        return ith_lsv(rho, rho_length, layer_idx);
    }
    SP1_TRAP(f);
    return ext_t::zero();
}

// ---------------------------------------------------------------------------------------------
// bp_cached.cuh helpers
// ---------------------------------------------------------------------------------------------

// `BpDims` (bp_cached.cuh:44-51; Rust `BpDims` in jagged_assist/src/sumcheck_sum_as_poly.rs).
struct BpDims {
    int P;  // prefix sum length
    int L;  // number of layers = max(|z_row|, |z_index|) + 1
    int N;  // 2P: rounds, length of rho
    int zr_len;
    int zi_len;
    uint C;  // columns
};

SP1_FN ext_t bp_z(const device ext_t* z, int len, int l) {
    return l < len ? z[len - 1 - l] : ext_t::zero();
}

SP1_FN felt_t bp_bit(const device felt_t* ps, BpDims d, uint c, int l) {
    return l < d.P ? ps[ulong(d.P - 1 - l) * d.C + c] : felt_t::zero();
}

SP1_FN ext_t bp_alpha(const device ext_t* rho, BpDims d, int k) {
    return rho[d.N - 1 - k];
}

// Left/Right layouts: [s * C + c] and [(l * 4 + s) * C + c].
SP1_FN BpVec load_left(const device ext_t* left, BpDims d, uint c) {
    const ulong C = d.C;
    return BpVec{left[c], left[C + c], left[2 * C + c], left[3 * C + c]};
}

SP1_FN void store_left(device ext_t* left, BpDims d, uint c, BpVec v) {
    const ulong C = d.C;
    left[c] = v.s0;
    left[C + c] = v.s1;
    left[2 * C + c] = v.s2;
    left[3 * C + c] = v.s3;
}

SP1_FN BpVec load_right(const device ext_t* right, BpDims d, int l, uint c) {
    const ulong C = d.C;
    const ulong base = ulong(l) * 4 * C + c;
    return BpVec{right[base], right[base + C], right[base + 2 * C], right[base + 3 * C]};
}

// fixLastVariable's eq factor: alpha v + (1 - alpha)(1 - v), CUDA's operation order.
SP1_FN ext_t eq_factor(ext_t alpha, felt_t value) {
    const ext_t v(value);
    const ext_t av = alpha * v;
    return av + av - alpha - v + ext_t::one();
}

}  // namespace i4b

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

// (EF* results, Challenger challenger, EF* sampled_value, int8_t round_num, EF* sum_values,
// const EF* claim_ptr)
template <typename Raw>
struct InterpolateParams {
    device ext_t* results;
    Raw challenger;
    device ext_t* sampled_value;
    char round_num;
    device ext_t* sum_values;
    const device ext_t* claim_ptr;
};

// The round: y_0 = results[0], y_half = results[1], y_1 = claim - y_0; sum_values[3r..3r+2];
// observe the coefficients, sample alpha, results[0] = p(alpha).
template <typename C, typename Raw>
SP1_FN void interpolate_and_observe(constant InterpolateParams<Raw>& p, thread C& challenger) {
    const ext_t claim = *p.claim_ptr;
    const ext_t y_0 = p.results[0];
    const ext_t y_half = p.results[1];
    const ext_t y_1 = claim - y_0;
    const long r = long(p.round_num);
    p.sum_values[3 * r + 0] = y_0;
    p.sum_values[3 * r + 1] = y_half;
    p.sum_values[3 * r + 2] = y_1;
    const Quad q = round_poly(y_0, y_half, y_1);
    const ext_t alpha = challenger.observe_exts_sample_ext(q.c0, q.c1, q.c2);
    p.sampled_value[0] = alpha;
    p.results[0] = eval_quad(q, alpha);
}

// @sp1-kernel interpolateAndObserve_kernel_duplex args=ptr,bytes:32:8:ptrs,ptr,u8,ptr,ptr
kernel void interpolateAndObserve_kernel_duplex(
    constant InterpolateParams<DuplexChallengerRaw>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0 || threadIdx.y != 0) {
        return;
    }
    DuplexChallengerDevice c = duplex_challenger(p.challenger);
    interpolate_and_observe(p, c);
}

// @sp1-kernel interpolateAndObserve_kernel_multi_field_32 args=ptr,bytes:32:8:ptrs,ptr,u8,ptr,ptr
kernel void interpolateAndObserve_kernel_multi_field_32(
    constant InterpolateParams<MultiField32ChallengerRaw>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0 || threadIdx.y != 0) {
        return;
    }
    const sp1::fault f = SP1_FAULT;
    MultiField32ChallengerDevice c = multi_field32_challenger(p.challenger);
    if (!f.check(c.valid(), sp1::FAULT_SHAPE)) {
        return;
    }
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
        ext_t val0;
        ext_t val1;
        if (s < d.L) {
            const BpVec rv = load_right(p.right, d, s, c);
            const ext_t zr = bp_z(p.z_row, d.zr_len, s);
            const ext_t zi = bp_z(p.z_index, d.zi_len, s);
            const ext_t nv_phase2 = s < d.P ? bp_alpha(p.rho, d, s) : ext_t::zero();
            const ext_t cbit = ext_t(bp_bit(p.curr_ps, d, c, s));
            const ext_t l0 = p.lambdas[0];
            const ext_t l1 = p.lambdas[1];
            val0 = bp_dot(lv, bp_mat_vec(bp_layer_matrix(zr, zi, phase2 ? l0 : cbit,
                                                         phase2 ? nv_phase2 : l0),
                                         rv));
            val1 = bp_dot(lv, bp_mat_vec(bp_layer_matrix(zr, zi, phase2 ? l1 : cbit,
                                                         phase2 ? nv_phase2 : l1),
                                         rv));
        } else {
            val0 = lv.s2;
            val1 = lv.s2;
        }
        const ext_t eq0 = ext_t(felt_t::one() - bit);
        const ext_t eq1 = p.lambdas[1];
        acc0 += val0 * zc * (eq0 * ieq);
        acc1 += val1 * zc * (eq1 * ieq);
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
    SP1_SHARED_ARRAY(BpMat, mats, [6]);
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
            mats[threadIdx.x] = bp_layer_matrix(bp_z(p.z_row, d.zr_len, layer),
                                                bp_z(p.z_index, d.zi_len, layer), cv, nv);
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
            const uint bit = pphase2 ? 0u : (bp_bit(p.curr_ps, d, c, sp) == felt_t::one() ? 1u : 0u);
            const BpMat m = mats[bit];
            lv = bp_vec_mat(lv, m);
        }
        if (li == 0) {
            p.ieq_out[c] = ieq;
            store_left(p.left_out, d, c, lv);
        }
        ext_t val;
        if (s < d.L) {
            const uint bit = phase2 ? 0u : (bp_bit(p.curr_ps, d, c, s) == felt_t::one() ? 1u : 0u);
            const BpMat m = mats[2 + 2 * li + bit];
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

// (const EF* partials, int num_partials, Challenger challenger, EF* rho, BpDims d, int round_num,
// EF* sum_values, EF* claim)
template <typename Raw>
struct BpInterpolateParams {
    const device ext_t* partials;
    int num_partials;
    Raw challenger;
    device ext_t* rho;
    BpDims d;
    int round_num;
    device ext_t* sum_values;
    device ext_t* claim;
};

// Duplex: CUDA's warp path (launched with 32 threads): lane-parallel partial sums, the closed-form
// coefficients on {0, 1/2, 1}, the warp challenger staged in threadgroup memory.
// @sp1-kernel bp_cached_interpolate_kernel_duplex args=ptr,i32,bytes:32:8:ptrs,ptr,bytes:24:4,i32,ptr,ptr tg=208 simd32
SP1_LAUNCH_BOUNDS(32)
kernel void bp_cached_interpolate_kernel_duplex(
    constant BpInterpolateParams<DuplexChallengerRaw>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, sh, [DUPLEX_STAGE_WORDS]);
    SP1_SHARED_ARRAY(ulong, shs, [2]);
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
    const ext_t y_1 = p.claim[0] - y_0;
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
    const WarpDuplex w = WarpDuplex::stage(g, sh, shs, lane);
    const ext_t alpha = w.observe_exts_sample_ext(q.c0, q.c1, q.c2);
    w.unstage(g);
    if (lane == 0) {
        p.rho[p.d.N - 1 - p.round_num] = alpha;
        p.claim[0] = eval_quad(q, alpha);
    }
}

// MultiField32: one thread on the device buffers (CUDA's path).
// @sp1-kernel bp_cached_interpolate_kernel_multi_field_32 args=ptr,i32,bytes:32:8:ptrs,ptr,bytes:24:4,i32,ptr,ptr
SP1_LAUNCH_BOUNDS(32)
kernel void bp_cached_interpolate_kernel_multi_field_32(
    constant BpInterpolateParams<MultiField32ChallengerRaw>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS) {
    if (blockIdx.x != 0 || sp1_thread_rank != 0) {
        return;
    }
    const sp1::fault f = SP1_FAULT;
    MultiField32ChallengerDevice c = multi_field32_challenger(p.challenger);
    if (!f.check(c.valid(), sp1::FAULT_SHAPE)) {
        return;
    }
    ext_t y_0 = ext_t::zero();
    ext_t y_half = ext_t::zero();
    // @sp1-loop: serial sum of the partials; by-value accumulators, no call
    for (int i = 0; i < p.num_partials; i++) {
        y_0 += p.partials[i];
        y_half += p.partials[p.num_partials + i];
    }
    const ext_t y_1 = p.claim[0] - y_0;
    p.sum_values[3 * p.round_num + 0] = y_0;
    p.sum_values[3 * p.round_num + 1] = y_half;
    p.sum_values[3 * p.round_num + 2] = y_1;
    const Quad q = round_poly(y_0, y_half, y_1);
    const ext_t alpha = c.observe_exts_sample_ext(q.c0, q.c1, q.c2);
    p.rho[p.d.N - 1 - p.round_num] = alpha;
    p.claim[0] = eval_quad(q, alpha);
}
