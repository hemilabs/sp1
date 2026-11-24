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
