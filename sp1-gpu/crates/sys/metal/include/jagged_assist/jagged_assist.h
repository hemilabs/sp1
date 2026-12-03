// Shared helpers of the jagged-assist kernels (docs/metal-port/PLAN.md section 6, W2 row I4b):
// the branching-program layer matrices, the block reduction, the round polynomial and the
// parameter structs of the round-finalize kernels. Included by `kernels/jagged_assist.metal`
// (branching program, cached BP sumcheck, duplex challenger) and
// `kernels/jagged_assist_mf32.metal` (the MultiField32 challenger kernels, a TU of their own so
// that each TU's -O0 IR stays small enough for the G-IR scans). Every function is SP1_FN
// (always_inline, internal linkage; R17b). See `kernels/jagged_assist.metal` for the CUDA sources.
#pragma once

#include <metal_stdlib>

#include "challenger/challenger.h"
#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

typedef kb31_t felt_t;
typedef kb31_extension_t ext_t;

namespace i4b {

using namespace metal;
using namespace sp1chal;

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
    const ext_t a00 = l0 + l6 + l7 + l12 + l13;
    const ext_t a10 = l4 + l5;
    const ext_t a11 = l2 + l8 + l14 + l15;
    const ext_t a13 = l3 + l9;
    const ext_t a20 = l6 + l12;
    const ext_t a22 = l0 + l1 + l7 + l13;
    const ext_t a23 = l10 + l11;
    const ext_t a33 = l2 + l3 + l8 + l9 + l15;
    // Members in declaration order, after every sum (no aggregate written between calls).
    BpMat a;
    a.a00 = a00;
    a.a01 = l10;
    a.a02 = l1;
    a.a03 = l11;
    a.a10 = a10;
    a.a11 = a11;
    a.a13 = a13;
    a.a20 = a20;
    a.a22 = a22;
    a.a23 = a23;
    a.a30 = l4;
    a.a31 = l14;
    a.a32 = l5;
    a.a33 = a33;
    return a;
}

// A v: (A v)[i] = sum_o A[i][o] v[o]. Every entry is computed into a local before the result
// is built (no aggregate is written between calls at the auto-O0 G-IR setting, ir_scan tier S).
SP1_FN BpVec bp_mat_vec(BpMat a, BpVec v) {
    const ext_t r0 = a.a00 * v.s0 + a.a01 * v.s1 + a.a02 * v.s2 + a.a03 * v.s3;
    const ext_t r1 = a.a10 * v.s0 + a.a11 * v.s1 + a.a13 * v.s3;
    const ext_t r2 = a.a20 * v.s0 + a.a22 * v.s2 + a.a23 * v.s3;
    const ext_t r3 = a.a30 * v.s0 + a.a31 * v.s1 + a.a32 * v.s2 + a.a33 * v.s3;
    return BpVec{r0, r1, r2, r3};
}

// v^T A: (v^T A)[o] = sum_i v[i] A[i][o] (locals first, as bp_mat_vec).
SP1_FN BpVec bp_vec_mat(BpVec v, BpMat a) {
    const ext_t o0 = v.s0 * a.a00 + v.s1 * a.a10 + v.s2 * a.a20 + v.s3 * a.a30;
    const ext_t o1 = v.s0 * a.a01 + v.s1 * a.a11 + v.s3 * a.a31;
    const ext_t o2 = v.s0 * a.a02 + v.s2 * a.a22 + v.s3 * a.a32;
    const ext_t o3 = v.s0 * a.a03 + v.s1 * a.a13 + v.s2 * a.a23 + v.s3 * a.a33;
    return BpVec{o0, o1, o2, o3};
}

SP1_FN ext_t bp_dot(BpVec u, BpVec v) {
    return u.s0 * v.s0 + u.s1 * v.s1 + u.s2 * v.s2 + u.s3 * v.s3;
}

// A BpMat in threadgroup memory: BP_MAT_WORDS extension elements in member order (a flat ext_t
// array, so the static threadgroup size is a plain array size).
constant constexpr uint BP_MAT_WORDS = 14;

SP1_FN void store_mat(threadgroup ext_t* m, BpMat a) {
    m[0] = a.a00;
    m[1] = a.a01;
    m[2] = a.a02;
    m[3] = a.a03;
    m[4] = a.a10;
    m[5] = a.a11;
    m[6] = a.a13;
    m[7] = a.a20;
    m[8] = a.a22;
    m[9] = a.a23;
    m[10] = a.a30;
    m[11] = a.a31;
    m[12] = a.a32;
    m[13] = a.a33;
}

SP1_FN BpMat load_mat(threadgroup const ext_t* m) {
    BpMat a;
    a.a00 = m[0];
    a.a01 = m[1];
    a.a02 = m[2];
    a.a03 = m[3];
    a.a10 = m[4];
    a.a11 = m[5];
    a.a13 = m[6];
    a.a20 = m[7];
    a.a22 = m[8];
    a.a23 = m[9];
    a.a30 = m[10];
    a.a31 = m[11];
    a.a32 = m[12];
    a.a33 = m[13];
    return a;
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

namespace i4b {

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

}  // namespace i4b
