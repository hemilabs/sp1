// Basefold / FRI batching and folding kernels of the Metal backend (docs/metal-port/PLAN.md
// section 6, W2 row I5: "Basefold/FRI batching and folding (4)").
//
// Ported from the CUDA source `sys/lib/basefold/basefold.cu` (no PTX path; HIP and SYCL compile the
// same `.cu`):
// - `:7-17`  batchKernel<kb31_t, kb31_extension_t>          -> batch_koala_bear_base_ext_kernel;
// - `:23-41` batchKernelFlattened<kb31_t, kb31_extension_t> -> batch_koala_bear_base_ext_kernel_flattened;
// - `:47-59` transposeEvenOdd<kb31_t, kb31_extension_t>     -> transpose_even_odd_koala_bear_base_ext_kernel;
// - `:65-76` flattenToBase<kb31_t, kb31_extension_t>        -> flatten_to_base_koala_bear_base_ext_kernel.
// Rust callers: `basefold/src/fri.rs` (`FriCudaProver::batch`, `commit_phase_round`), block 256 with
// `div_ceil` grids.
//
// Every output element is computed by one thread in a fixed order (the batch accumulates columns
// 0, 1, ..., width-1 as CUDA does), so results are exact and independent of scheduling (PLAN 4.13).
// Indices are 64-bit (CUDA's `size_t`); grid strides are computed in 64 bits (K1's rule).
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

using namespace metal;

// batchKernel<F, EF>(F* input, EF* output, EF* betaPowers, size_t height, size_t width):
// output[row] = sum_{col < width} betaPowers[col] * input[col * height + row], for row < height.
template <typename F, typename EF>
struct BatchParams {
    const device F* input;
    device EF* output;
    const device EF* beta_powers;
    ulong height;
    ulong width;
};

template <typename F, typename EF>
kernel void batch_kernel(constant BatchParams<F, EF>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const ulong height = p.height;
    const ulong width = p.width;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over rows; one by-value accumulator, no call, no private array
    for (ulong row = ulong(blockDim.x) * blockIdx.x + threadIdx.x; row < height; row += stride) {
        EF acc = EF::zero();
        // @sp1-loop: sequential sum over the columns in CUDA's order, no call
        for (ulong col = 0; col < width; col++) {
            const EF beta = p.beta_powers[col];
            const F x = p.input[col * height + row];
            acc += beta * x;
        }
        p.output[row] = acc;
    }
}

// @sp1-kernel batch_koala_bear_base_ext_kernel args=ptr,ptr,ptr,u64,u64
template [[host_name("batch_koala_bear_base_ext_kernel")]] kernel void
batch_kernel<kb31_t, kb31_extension_t>(constant BatchParams<kb31_t, kb31_extension_t>& p
                                       [[buffer(0)]],
                                       SP1_GRID_INDEX_ARGS);

// batchKernelFlattened<F, EF>(F* input, F* output, EF* betaPowers, size_t height, size_t width):
// the same sum, added coefficient by coefficient into the flattened output:
// output[k * height + row] += acc.value[k] for k < EF::D.
template <typename F, typename EF>
struct BatchFlattenedParams {
    const device F* input;
    device F* output;
    const device EF* beta_powers;
    ulong height;
    ulong width;
};

template <typename F, typename EF>
kernel void batch_kernel_flattened(constant BatchFlattenedParams<F, EF>& p [[buffer(0)]],
                                   SP1_GRID_INDEX_ARGS) {
    const ulong height = p.height;
    const ulong width = p.width;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over rows; one by-value accumulator, no call, no private array
    for (ulong row = ulong(blockDim.x) * blockIdx.x + threadIdx.x; row < height; row += stride) {
        EF acc = EF::zero();
        // @sp1-loop: sequential sum over the columns in CUDA's order, no call
        for (ulong col = 0; col < width; col++) {
            const EF beta = p.beta_powers[col];
            const F x = p.input[col * height + row];
            acc += beta * x;
        }
        // Four named stores (EF::D == 4), no loop over the ext coefficients.
        const F o0 = p.output[row];
        const F o1 = p.output[height + row];
        const F o2 = p.output[2 * height + row];
        const F o3 = p.output[3 * height + row];
        p.output[row] = o0 + acc.value[0];
        p.output[height + row] = o1 + acc.value[1];
        p.output[2 * height + row] = o2 + acc.value[2];
        p.output[3 * height + row] = o3 + acc.value[3];
    }
}

// @sp1-kernel batch_koala_bear_base_ext_kernel_flattened args=ptr,ptr,ptr,u64,u64
template [[host_name("batch_koala_bear_base_ext_kernel_flattened")]] kernel void
batch_kernel_flattened<kb31_t, kb31_extension_t>(
    constant BatchFlattenedParams<kb31_t, kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);

// transposeEvenOdd<F, EF>(F* input, F* output, size_t outputHeight): the input is a [D, 2h]
// base-field matrix (row k = coefficient k of the ext codeword); the output is [2D, h]:
// output[k][i] = input[k][2i] and output[k + D][i] = input[k][2i + 1], for k < D and i < h.
template <typename F>
struct TransposeEvenOddParams {
    const device F* input;
    device F* output;
    ulong output_height;
};

template <typename F, typename EF>
kernel void transpose_even_odd(constant TransposeEvenOddParams<F>& p [[buffer(0)]],
                               SP1_GRID_INDEX_ARGS) {
    const ulong h = p.output_height;
    const ulong in_h = h << 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over output columns; copies only, no call, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < h; i += stride) {
        // CUDA's `#pragma unroll` loop over k < EF::D (4), written out.
        const ulong e = i << 1;
        const F e0 = p.input[e];
        const F o0 = p.input[e + 1];
        const F e1 = p.input[in_h + e];
        const F o1 = p.input[in_h + e + 1];
        const F e2 = p.input[2 * in_h + e];
        const F o2 = p.input[2 * in_h + e + 1];
        const F e3 = p.input[3 * in_h + e];
        const F o3 = p.input[3 * in_h + e + 1];
        p.output[i] = e0;
        p.output[h + i] = e1;
        p.output[2 * h + i] = e2;
        p.output[3 * h + i] = e3;
        p.output[4 * h + i] = o0;
        p.output[5 * h + i] = o1;
        p.output[6 * h + i] = o2;
        p.output[7 * h + i] = o3;
    }
}

// @sp1-kernel transpose_even_odd_koala_bear_base_ext_kernel args=ptr,ptr,u64
template [[host_name("transpose_even_odd_koala_bear_base_ext_kernel")]] kernel void
transpose_even_odd<kb31_t, kb31_extension_t>(constant TransposeEvenOddParams<kb31_t>& p
                                             [[buffer(0)]],
                                             SP1_GRID_INDEX_ARGS);

// flattenToBase<F, EF>(EF* input, F* output, size_t height): output[k * height + i] =
// input[i].value[k], for k < D and i < height.
template <typename F, typename EF>
struct FlattenToBaseParams {
    const device EF* input;
    device F* output;
    ulong height;
};

template <typename F, typename EF>
kernel void flatten_to_base(constant FlattenToBaseParams<F, EF>& p [[buffer(0)]],
                            SP1_GRID_INDEX_ARGS) {
    const ulong h = p.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over elements; copies only, no call, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < h; i += stride) {
        const EF v = p.input[i];
        p.output[i] = v.value[0];
        p.output[h + i] = v.value[1];
        p.output[2 * h + i] = v.value[2];
        p.output[3 * h + i] = v.value[3];
    }
}

// @sp1-kernel flatten_to_base_koala_bear_base_ext_kernel args=ptr,ptr,u64
template [[host_name("flatten_to_base_koala_bear_base_ext_kernel")]] kernel void
flatten_to_base<kb31_t, kb31_extension_t>(
    constant FlattenToBaseParams<kb31_t, kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// FRI codeword fold (Metal only; docs/metal-port/PLAN.md section 6, W6 row O6). No CUDA kernel:
// on CUDA, `FriCudaProver::commit_phase_round` re-encodes the folded multilinear (flatten plus a
// coset DFT of the folded MLE) to get the next round's codeword, and folds the codeword on the host
// once fewer than 4 variables are left. The CPU prover (slop `FriCpuProver::commit_phase_round`)
// folds the codeword itself with p3's `fold_even_odd`; this kernel computes that fold on the
// device. The two codewords are the same field elements (the encoding is linear and the fold of an
// encoding is the encoding of the fold; the CPU and Metal proofs are byte-equal in deterministic-
// grind mode either way), so the transcript does not change.
//
// Input: the round's committed leaves, the [2D, h] base matrix written by `transpose_even_odd`
// (rows 0..D-1: the coefficients of the codeword's even entries 2j, rows D..2D-1: of the odd entries
// 2j+1). Output: the folded codeword, a [D, h] base matrix (row k = coefficient k), the layout the
// next round's `transpose_even_odd` reads. p3's `fold_even_odd(poly, beta)` with
// g = two_adic_generator(log2(h) + 1):
//   out[j] = (1/2 + p_j) * poly[2j] + (1/2 - p_j) * poly[2j + 1]
//          = (poly[2j] + poly[2j + 1]) / 2 + p_j * (poly[2j] - poly[2j + 1]),
//   p_j    = (beta / 2) * g^(-bitrev(j)), bitrev over log2(h) bits.
// The host passes beta / 2, 1/2 and g^-1. Field arithmetic is exact, so the order of the operations
// does not change the result. One thread per output element, no threadgroup memory, no atomics, no
// SIMD-group operation.
template <typename F, typename EF>
struct FoldEvenOddParams {
    const device F* leaves;
    device F* output;
    EF half_beta;
    F one_half;
    F g_inv;
    uint log_height;
    ulong height;
};

template <typename F, typename EF>
kernel void fold_even_odd(constant FoldEvenOddParams<F, EF>& p [[buffer(0)]],
                          SP1_GRID_INDEX_ARGS) {
    const ulong h = p.height;
    const uint log_h = p.log_height;
    const EF half_beta = p.half_beta;
    const F one_half = p.one_half;
    const F g_inv = p.g_inv;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over output elements; by-value field values, no private array
    for (ulong j = ulong(blockDim.x) * blockIdx.x + threadIdx.x; j < h; j += stride) {
        // bitrev(j) over log_h bits (h <= 2^32 here: the codewords are at most 2^31 entries).
        const uint rev = log_h == 0 ? 0u : (reverse_bits(uint(j)) >> (32u - log_h));
        const EF power = half_beta * F::pow(g_inv, rev);
        // Four named loads per half (D == 4), no loop over the ext coefficients.
        const EF even = EF(p.leaves[j], p.leaves[h + j], p.leaves[2 * h + j], p.leaves[3 * h + j]);
        const EF odd = EF(p.leaves[4 * h + j], p.leaves[5 * h + j], p.leaves[6 * h + j],
                          p.leaves[7 * h + j]);
        const EF folded = (even + odd) * one_half + power * (even - odd);
        p.output[j] = folded.value[0];
        p.output[h + j] = folded.value[1];
        p.output[2 * h + j] = folded.value[2];
        p.output[3 * h + j] = folded.value[3];
    }
}

// @sp1-kernel fold_even_odd_koala_bear_base_ext_kernel args=ptr,ptr,ext,felt,felt,u32,u64
template [[host_name("fold_even_odd_koala_bear_base_ext_kernel")]] kernel void
fold_even_odd<kb31_t, kb31_extension_t>(constant FoldEvenOddParams<kb31_t, kb31_extension_t>& p
                                        [[buffer(0)]],
                                        SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Query windows of a dropped codeword, evaluated from the committed coefficients (Metal only; W6
// row O6, fix round 1). No CUDA kernel: with `drop_ldes`, `prove_trusted_evaluations_basefold`
// encodes every dropped round again (a coset DFT of all its columns, about 1.3 s of NTT per 2^28
// proof) only to read the queries' leaves and their truncated Merkle windows. On Metal the windows
// are computed directly instead; the values are the same field elements, so nothing in the proof
// changes.
//
// A column holds the coefficients a_0..a_{N-1} of p(X) = sum_i a_i X^i (N = 2^n); its codeword is
// p evaluated at w_M^bitrev_m(i) for i < M = 2^m, m = n + log_blowup (slop `coset_dft` with shift 1,
// bit-reversed output). The aligned window of W = 2^w leaves starting at s * W is the coset
// c * <w_W> with c = w_M^bitrev_{m-w}(s), in bit-reversed order: leaf s * W + t is
// x_t = c * w_W^bitrev_w(t). Writing i = j * W + r,
//   p(x_t) = sum_{r<W} w_W^(bitrev_w(t) r) * B_r,   B_r = c^r * sum_{j<N/W} a_{jW+r} * C^j,
// with C = c^W. Three kernels: the powers C^j of every window (fri_window_powers), the sums B
// (fri_window_partial, over the windows' nodes, split into at most a few chunks of j, summed by the
// last kernel), and the windows' leaves (fri_window_eval). The host passes the windows' c and C by
// slot (groups of 8 windows of one node, zero for an unused slot), the nodes' powers and the W
// powers of w_W.
//
// Products of two Montgomery words a R, b R are summed without reduction, their low and high 32-bit
// words in two 64-bit sums (no compare per product; exact for up to 2^31 products), then reduced
// once (fri_window_split_reduce) to (sum a b) R: the Montgomery word of the exact sum. Each thread
// sums in a fixed order, so every result is exact and independent of scheduling. No threadgroup memory, no atomics, no SIMD-group operation,
// no cross-threadgroup ordering, no private array.

// The Montgomery word of a split sum: the products' low words summed in lo, their high words in
// hi, so the sum is hi 2^32 + lo; its reduction is hi + lo 2^-32 (mod p). Both must be below
// p 2^32 (monty_reduce's precondition), true for at most 2^31 products.
static KB31_FN uint fri_window_split_reduce(ulong lo, ulong hi) {
    const uint hi_mod = kb31_t::mul_raw(kb31_t::monty_reduce(hi), kb31_t::RR);
    return kb31_t::add_raw(kb31_t::monty_reduce(lo), hi_mod);
}

// c_k^e times a split sum (Montgomery words).
static KB31_FN uint fri_window_twist(ulong lo, ulong hi, const device kb31_t* cosets, ulong k,
                                     uint e) {
    const kb31_t c = kb31_t(cosets[k].val);
    return kb31_t::mul_raw(fri_window_split_reduce(lo, hi), kb31_t::pow(c, e).val);
}

// powers[j * qpad + k] = bases[k]^j for j < num_powers, k < qpad (qpad: the slot count here).
struct FriWindowPowersParams {
    const device kb31_t* bases;
    device kb31_t* powers;
    uint qpad;
    ulong num_powers;
};

// @sp1-kernel fri_window_powers_koala_bear_kernel args=ptr,ptr,u32,u64
kernel void fri_window_powers_koala_bear_kernel(constant FriWindowPowersParams& p [[buffer(0)]],
                                                SP1_GRID_INDEX_ARGS) {
    const ulong qpad = p.qpad;
    const ulong total = p.num_powers * qpad;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over (j, k); by-value field values, no private array
    for (ulong idx = ulong(blockDim.x) * blockIdx.x + threadIdx.x; idx < total; idx += stride) {
        const ulong j = idx / qpad;
        const ulong k = idx - j * qpad;
        const kb31_t base = p.bases[k];
        p.powers[idx] = kb31_t::pow_u64(base, j);
    }
}

// The sums B of the windows, by slot (fri_window_partial). The windows are grouped by node: with
// F = 2^log_fold and L = N / F, a window's node is beta = c^L, and p(x) = q(x) for every x with
// x^L = beta, where q = p mod (X^L - beta) has the L coefficients q_i = sum_{f<F} a_{i + fL} beta^f.
// So B_r = c^r * sum_{j<L/W} q_{jW+r} * C^j: each thread computes its group's q once per j and
// uses it for the group's 8 slots (F + 8 products instead of 8 F). Slot s of group g = s / 8 holds
// window slots[s] (or ~0, an unused slot: its powers and coset are zero and nothing is written),
// with node betas[g * F + f] = beta^f; powers[j * nslots + s] = C_slot^j for j < L / W.
//   partial[((z * qpad + k) * cols + c) * W + r] = c_k^r * sum_{j in chunk z} q_c[j W + r] C_k^j
// for the window k of each used slot. Grid: x over (c, r) (r fastest, so a SIMD group reads 32
// consecutive coefficients and the same powers), y over groups, z over chunks of j.
struct FriWindowPartialParams {
    const device uint* coeffs;
    const device uint* powers;
    const device kb31_t* cosets;
    const device uint* slots;
    const device uint* betas;
    device uint* partial;
    ulong height;
    ulong chunk_len;
    uint log_window;
    uint log_fold;
    uint cols;
    uint nslots;
    uint qpad;
};

// One slot's output (skipped for an unused slot).
static KB31_FN void fri_window_store(device uint* partial, ulong row_base, ulong step,
                                     const device uint* slots, const device kb31_t* cosets,
                                     ulong s, ulong lo, ulong hi, uint e) {
    const uint k = slots[s];
    if (k != 0xffffffffu) {
        partial[row_base + ulong(k) * step] = fri_window_twist(lo, hi, cosets, s, e);
    }
}

// @sp1-kernel fri_window_partial_koala_bear_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,u64,u64,u32,u32,u32,u32,u32
kernel void fri_window_partial_koala_bear_kernel(constant FriWindowPartialParams& p [[buffer(0)]],
                                                 SP1_GRID_INDEX_ARGS) {
    const uint log_w = p.log_window;
    const uint fold = 1u << p.log_fold;
    const ulong window = 1ul << log_w;
    const ulong node_len = p.height >> p.log_fold;
    const ulong num_j = node_len >> log_w;
    const ulong nslots = p.nslots;
    const ulong cols = p.cols;
    const ulong lanes = cols << log_w;
    const ulong group = blockIdx.y;
    const ulong s0 = group * 8;
    const device uint* betas = p.betas + group * fold;
    const ulong z = blockIdx.z;
    const ulong j_begin = z * p.chunk_len;
    const ulong j_end = min(num_j, j_begin + p.chunk_len);
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over (c, r); eight named 64-bit sums, no private array
    for (ulong g = ulong(blockDim.x) * blockIdx.x + threadIdx.x; g < lanes; g += stride) {
        const ulong c = g >> log_w;
        const ulong r = g & (window - 1);
        const device uint* a_col = p.coeffs + c * p.height + r;
        // Split sums (see fri_window_split_reduce): no compare per product.
        ulong l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, l7 = 0;
        ulong h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0, h5 = 0, h6 = 0, h7 = 0;
        // @sp1-loop: over j in the chunk; scalar loads, no private array
        for (ulong j = j_begin; j < j_end; j++) {
            // q_{jW+r} = sum_f a_{jW+r+fL} beta^f, reduced (F products, at most 2^31).
            const device uint* a_j = a_col + (j << log_w);
            ulong ql = 0, qh = 0;
            // @sp1-loop: over the F blocks; scalar values, no private array
            for (uint f = 0; f < fold; f++) {
                const uint a = a_j[ulong(f) * node_len];
                const uint b = betas[f];
                ql += a * b;
                qh += mulhi(a, b);
            }
            const uint a = fri_window_split_reduce(ql, qh);
            // Two 16-byte loads (j * nslots + s0 is a multiple of 8 words).
            const device uint4* pw =
                reinterpret_cast<const device uint4*>(p.powers + j * nslots + s0);
            const uint4 lo4 = pw[0];
            const uint4 hi4 = pw[1];
            const uint b0 = lo4.x, b1 = lo4.y, b2 = lo4.z, b3 = lo4.w;
            const uint b4 = hi4.x, b5 = hi4.y, b6 = hi4.z, b7 = hi4.w;
            l0 += a * b0; h0 += mulhi(a, b0);
            l1 += a * b1; h1 += mulhi(a, b1);
            l2 += a * b2; h2 += mulhi(a, b2);
            l3 += a * b3; h3 += mulhi(a, b3);
            l4 += a * b4; h4 += mulhi(a, b4);
            l5 += a * b5; h5 += mulhi(a, b5);
            l6 += a * b6; h6 += mulhi(a, b6);
            l7 += a * b7; h7 += mulhi(a, b7);
        }
        const ulong step = cols * window;
        const ulong row_base = z * ulong(p.qpad) * step + c * window + r;
        // The twist c_k^r times the reduced sum (Montgomery words).
        const uint e = uint(r);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0, l0, h0, e);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0 + 1, l1, h1, e);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0 + 2, l2, h2, e);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0 + 3, l3, h3, e);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0 + 4, l4, h4, e);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0 + 5, l5, h5, e);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0 + 6, l6, h6, e);
        fri_window_store(p.partial, row_base, step, p.slots, p.cosets, s0 + 7, l7, h7, e);
    }
}

// leaves[c * rows + k * W + t] = sum_{r<W} w_W^(bitrev_w(t) r mod W) * B_r with
// B_r = sum_z partial[z][k][c][r], for k < num_windows, c < cols, t < W (rows = num_windows * W);
// twiddles[e] = w_W^e for e < W.
struct FriWindowEvalParams {
    const device uint* partial;
    const device uint* twiddles;
    device kb31_t* leaves;
    uint log_window;
    uint cols;
    uint qpad;
    uint num_windows;
    uint num_chunks;
};

// @sp1-kernel fri_window_eval_koala_bear_kernel args=ptr,ptr,ptr,u32,u32,u32,u32,u32
kernel void fri_window_eval_koala_bear_kernel(constant FriWindowEvalParams& p [[buffer(0)]],
                                              SP1_GRID_INDEX_ARGS) {
    const uint log_w = p.log_window;
    const ulong window = 1ul << log_w;
    const uint mask = uint(window) - 1u;
    const ulong cols = p.cols;
    const ulong qpad = p.qpad;
    const ulong rows = ulong(p.num_windows) << log_w;
    const ulong total = rows * cols;
    const ulong chunk_step = qpad * cols * window;
    const uint num_chunks = p.num_chunks;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over (k, c, t); scalar values, no private array
    for (ulong idx = ulong(blockDim.x) * blockIdx.x + threadIdx.x; idx < total; idx += stride) {
        const ulong t = idx & (window - 1);
        const ulong kc = idx >> log_w;
        const ulong k = kc / cols;
        const ulong c = kc - k * cols;
        const uint rev = log_w == 0 ? 0u : (reverse_bits(uint(t)) >> (32u - log_w));
        const device uint* b = p.partial + (k * cols + c) * window;
        ulong lo = 0, hi = 0;
        uint e = 0;
        // @sp1-loop: over r < W; scalar values, no private array
        for (ulong r = 0; r < window; r++) {
            uint b_r = b[r];
            // @sp1-loop: over the chunks of j (at most a few), in order
            for (uint z = 1; z < num_chunks; z++) {
                b_r = kb31_t::add_raw(b_r, b[z * chunk_step + r]);
            }
            const uint tw = p.twiddles[e];
            lo += b_r * tw;
            hi += mulhi(b_r, tw);
            e = (e + rev) & mask;
        }
        p.leaves[c * rows + (k << log_w) + t] = kb31_t(fri_window_split_reduce(lo, hi));
    }
}
