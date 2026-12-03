// Multilinear-extension kernels of the Metal backend (docs/metal-port/PLAN.md section 6, W1 row
// K1: "MLE fold / partial Lagrange (eq) / fix-last-variable").
//
// Ported from the CUDA sources (no PTX path; HIP and SYCL compile the same code):
// - `sys/lib/mle/mle.cu:104-125`   partial_lagrange_naive (2 getters);
// - `sys/lib/mle/mle.cu:128-144`   partial_geq_naive (1 getter);
// - `sys/lib/mle/mle.cu:150-170`   fixLastVariableInPlace (2 getters, off the server path);
// - `sys/lib/mle/mle.cu:174-198`   foldMle (3 getters);
// - `sys/lib/mle/mle.cu:200-252`   partial_lagrange_tiled (1 getter);
// - `sys/lib/mle/fixlastvariable.cu:6-123` fixLastVariable, fixLastVariableConstantPadding,
//   fixLastVariableZeroPadding (5 getters).
// Not ported: `partial_lagrange_eval_step` (mle.cu:40-101; no getter, marked broken in CUDA) and the
// Rust declaration `mle_fix_last_variable_koala_bear_base_base_constant_padding` (kernels.rs:182),
// which has no CUDA definition at all; it stays `Unported`.
//
// Every output element is a product or affine combination of field elements computed by one thread
// in a fixed order, so results are exact and independent of scheduling (PLAN 4.13). Indices are
// 64-bit (CUDA's `size_t`; CUDA's ext `load`/`store` take an `int` index, which agrees below 2^31).
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

using namespace metal;

// ---------------------------------------------------------------------------------------------
// Partial Lagrange (eq) tables
// ---------------------------------------------------------------------------------------------

// partial_lagrange_naive<F, EF>(EF* output, EF* point, size_t total_num_variables):
// output[i] = prod_k (bit_k(i) ? z_k : 1 - z_k), bits MSB first (bit 0 of the point is the top bit
// of i), for i < 2^n.
template <typename EF>
struct PartialLagrangeParams {
    device EF* output;
    const device EF* point;
    ulong total_num_variables;
};

template <typename EF>
kernel void partial_lagrange_naive(constant PartialLagrangeParams<EF>& p [[buffer(0)]],
                                   SP1_GRID_INDEX_ARGS) {
    const ulong n = p.total_num_variables;
    const ulong count = ulong(1) << n;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over outputs; one by-value accumulator, no call, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < count; i += stride) {
        EF value = EF::one();
        // @sp1-loop: sequential product over the variables, no call
        for (ulong k = 0; k < n; k++) {
            const bool bit = ((i >> (n - 1 - k)) & 1) != 0;
            const EF z = p.point[k];
            value *= bit ? z : (EF::one() - z);
        }
        p.output[i] = value;
    }
}

// @sp1-kernel partial_lagrange_koala_bear args=ptr,ptr,u64
template [[host_name("partial_lagrange_koala_bear")]] kernel void partial_lagrange_naive<kb31_t>(
    constant PartialLagrangeParams<kb31_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel partial_lagrange_koala_bear_extension args=ptr,ptr,u64
template [[host_name("partial_lagrange_koala_bear_extension")]] kernel void
partial_lagrange_naive<kb31_extension_t>(
    constant PartialLagrangeParams<kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);

// partial_lagrange_tiled<F, EF>(EF* output, const EF* point, size_t n), for n >= PLAG_LB
// (mle.cu:200-252): i = (hi << PLAG_LB) | lo. Each block builds the 2^PLAG_LB low-variable table
// once and, per tile of PLAG_ROWS `hi` rows, the high-variable products (one thread per row); each
// output is then one product high[r] * low[lo]. Field multiplication is exact, so the output equals
// partial_lagrange_naive's bit for bit (the same terms, grouped differently).
//
// Launch shape (cuda/src/mle/eval.rs): block = 2^PLAG_LB = 256 threads, one per `lo`. A different
// block size or n < PLAG_LB would index outside the tables; the kernel then raises FAULT_SHAPE and
// writes nothing (CUDA reads out of bounds instead).
#define PLAG_LB 8
#define PLAG_T (1 << PLAG_LB)
#define PLAG_ROWS 32

template <typename EF>
SP1_LAUNCH_BOUNDS(256)
kernel void partial_lagrange_tiled(constant PartialLagrangeParams<EF>& p [[buffer(0)]],
                                   SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS) {
    SP1_SHARED_ARRAY(EF, low, [PLAG_T]);
    SP1_SHARED_ARRAY(EF, high, [PLAG_T]);
    const sp1::fault f = SP1_FAULT;
    const ulong n = p.total_num_variables;
    // Uniform per launch: either every thread returns or none does.
    if (!f.check(blockDim.x == PLAG_T && blockDim.y == 1 && blockDim.z == 1 && n >= PLAG_LB,
                 sp1::FAULT_SHAPE)) {
        return;
    }
    const ulong nh = n - PLAG_LB;
    {
        const ulong lo = threadIdx.x;
        EF v = EF::one();
        // @sp1-loop: sequential product over the low variables, no call
        for (ulong k = nh; k < n; k++) {
            const bool bit = ((lo >> (n - 1 - k)) & 1) != 0;
            const EF z = p.point[k];
            v *= bit ? z : (EF::one() - z);
        }
        low[threadIdx.x] = v;
    }
    const ulong num_hi = ulong(1) << nh;
    // The trip count depends on blockIdx only, so every thread of the block reaches both barriers.
    // @sp1-loop: grid-stride over tiles, no call, threadgroup tables only
    for (ulong tile = ulong(blockIdx.x) * PLAG_ROWS; tile < num_hi;
         tile += ulong(gridDim.x) * PLAG_ROWS) {
        __syncthreads();
        const ulong hi = tile + threadIdx.x;
        if (threadIdx.x < PLAG_ROWS && hi < num_hi) {
            EF v = EF::one();
            // @sp1-loop: sequential product over the high variables, no call
            for (ulong k = 0; k < nh; k++) {
                const bool bit = ((hi >> (nh - 1 - k)) & 1) != 0;
                const EF z = p.point[k];
                v *= bit ? z : (EF::one() - z);
            }
            high[threadIdx.x] = v;
        }
        __syncthreads();
        const ulong rows = num_hi - tile < PLAG_ROWS ? num_hi - tile : PLAG_ROWS;
        const EF lv = low[threadIdx.x];
        // @sp1-loop: up to PLAG_ROWS stores of high[r] * lv, no call, no private array
        for (ulong r = 0; r < rows; r++) {
            const EF hv = high[r];
            p.output[((tile + r) << PLAG_LB) + threadIdx.x] = hv * lv;
        }
    }
}

// @sp1-kernel partial_lagrange_tiled_koala_bear_extension args=ptr,ptr,u64 tg=8192
template [[host_name("partial_lagrange_tiled_koala_bear_extension")]] kernel void
partial_lagrange_tiled<kb31_extension_t>(
    constant PartialLagrangeParams<kb31_extension_t>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS);

// partial_geq_naive<F>(F* output, size_t threshold, size_t total_num_variables):
// output[i] = (i >= threshold) ? 1 : 0 for i < 2^n.
template <typename F>
struct PartialGeqParams {
    device F* output;
    ulong threshold;
    ulong total_num_variables;
};

template <typename F>
kernel void partial_geq_naive(constant PartialGeqParams<F>& p [[buffer(0)]],
                              SP1_GRID_INDEX_ARGS) {
    const ulong count = ulong(1) << p.total_num_variables;
    const ulong threshold = p.threshold;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride element stores, no call
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < count; i += stride) {
        p.output[i] = i >= threshold ? F::one() : F::zero();
    }
}

// @sp1-kernel partial_geq_koala_bear args=ptr,u64,u64
template [[host_name("partial_geq_koala_bear")]] kernel void partial_geq_naive<kb31_t>(
    constant PartialGeqParams<kb31_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Folds
// ---------------------------------------------------------------------------------------------

// fixLastVariableInPlace<F>(F* inout, F alpha, size_t outputHeight, size_t width):
// inout[j * outputHeight + i] = alpha * (inout[j * 2h + 2i + 1] - inout[j * 2h + 2i]) +
// inout[j * 2h + 2i].
//
// Kept as CUDA, race included: threads read and write the same buffer with no ordering between
// them, so a thread's output can overwrite an input another thread has not read yet (output i of
// column 0 is input i, which belongs to pair i / 2). The result is defined only when no such
// overlap is pending, e.g. one thread per launch; CUDA gives no more. No Rust code launches it
// (getter usage "unreferenced"); the K1 test runs it with a single thread.
template <typename F>
struct FixInPlaceParams {
    device F* inout;
    F alpha;
    ulong outputHeight;
    ulong width;
};

template <typename F>
kernel void fix_last_variable_in_place(constant FixInPlaceParams<F>& p [[buffer(0)]],
                                       SP1_GRID_INDEX_ARGS) {
    const F alpha = p.alpha;
    const ulong outputHeight = p.outputHeight;
    const ulong inputHeight = outputHeight << 1;
    const ulong stride_x = ulong(blockDim.x) * gridDim.x;
    const ulong stride_y = ulong(blockDim.y) * gridDim.y;
    // @sp1-loop: grid-stride over rows and columns, by-value field values, no call
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < outputHeight; i += stride_x) {
        // @sp1-loop: as above
        for (ulong j = ulong(blockDim.y) * blockIdx.y + threadIdx.y; j < p.width; j += stride_y) {
            const F zeroValue = p.inout[j * inputHeight + (i << 1)];
            const F oneValue = p.inout[j * inputHeight + (i << 1) + 1];
            p.inout[j * outputHeight + i] = alpha.interpolateLinear(oneValue, zeroValue);
        }
    }
}

// @sp1-kernel mle_fix_last_variable_in_place_koala_bear_base args=ptr,felt,u64,u64
template [[host_name("mle_fix_last_variable_in_place_koala_bear_base")]] kernel void
fix_last_variable_in_place<kb31_t>(constant FixInPlaceParams<kb31_t>& p [[buffer(0)]],
                                   SP1_GRID_INDEX_ARGS);
// @sp1-kernel mle_fix_last_variable_in_place_koala_bear_extension args=ptr,ext,u64,u64
template [[host_name("mle_fix_last_variable_in_place_koala_bear_extension")]] kernel void
fix_last_variable_in_place<kb31_extension_t>(
    constant FixInPlaceParams<kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);

// foldMle<F, EF>(const F* input, EF* output, EF beta, size_t outputHeight, size_t width):
// output[j * outputHeight + i] = beta * input[j * 2h + 2i + 1] + input[j * 2h + 2i].
template <typename F, typename EF>
struct FoldParams {
    const device F* input;
    device EF* output;
    EF beta;
    ulong outputHeight;
    ulong width;
};

template <typename F, typename EF>
kernel void fold_mle(constant FoldParams<F, EF>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const EF beta = p.beta;
    const ulong outputHeight = p.outputHeight;
    const ulong inputHeight = outputHeight << 1;
    const ulong stride_x = ulong(blockDim.x) * gridDim.x;
    const ulong stride_y = ulong(blockDim.y) * gridDim.y;
    // @sp1-loop: grid-stride over columns and rows, by-value field values, no call
    for (ulong j = ulong(blockDim.y) * blockIdx.y + threadIdx.y; j < p.width; j += stride_y) {
        // @sp1-loop: as above
        for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < outputHeight;
             i += stride_x) {
            const F evenValue = p.input[j * inputHeight + (i << 1)];
            const F oddValue = p.input[j * inputHeight + (i << 1) + 1];
            const EF value = beta * oddValue + EF(evenValue);
            p.output[j * outputHeight + i] = value;
        }
    }
}

// @sp1-kernel mle_fold_koala_bear_base_base args=ptr,ptr,felt,u64,u64
template [[host_name("mle_fold_koala_bear_base_base")]] kernel void fold_mle<kb31_t, kb31_t>(
    constant FoldParams<kb31_t, kb31_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel mle_fold_koala_bear_base_extension args=ptr,ptr,ext,u64,u64
template [[host_name("mle_fold_koala_bear_base_extension")]] kernel void
fold_mle<kb31_t, kb31_extension_t>(constant FoldParams<kb31_t, kb31_extension_t>& p [[buffer(0)]],
                                   SP1_GRID_INDEX_ARGS);
// @sp1-kernel mle_fold_koala_bear_ext_ext args=ptr,ptr,ext,u64,u64
template [[host_name("mle_fold_koala_bear_ext_ext")]] kernel void
fold_mle<kb31_extension_t, kb31_extension_t>(
    constant FoldParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]],
    SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Fix last variable with padding (fixlastvariable.cu)
// ---------------------------------------------------------------------------------------------

// The shared body of the three CUDA kernels: for column j and output row i < ceil(h / 2),
// output[j * outH + i] = alpha * (one - zero) + zero with zero = input[j * h + 2i] and
// one = input[j * h + 2i + 1], except that for odd h the last row's `one` is `pad` (the
// column's padding value).
template <typename F, typename EF>
SP1_FN void fix_last_variable_rows(const device F* input, device EF* output, EF alpha,
                                   ulong inputHeight, ulong width, ulong j0, ulong stride_y,
                                   ulong i0, ulong stride_x, const device F* padding_values,
                                   F padding_constant) {
    const ulong outputHeight = (inputHeight + 1) >> 1;
    const bool padding = (inputHeight & 1) != 0;
    // This helper is always_inline (SP1_FN), so no call survives in the loops.
    // @sp1-loop: grid-stride over columns, by-value field values, no private array
    for (ulong j = j0; j < width; j += stride_y) {
        const F pad = padding_values ? padding_values[j] : padding_constant;
        // @sp1-loop: as above
        for (ulong i = i0; i < outputHeight; i += stride_x) {
            const F zeroValue = input[j * inputHeight + (i << 1)];
            F oneValue;
            if (padding && i == outputHeight - 1) {
                oneValue = pad;
            } else {
                oneValue = input[j * inputHeight + (i << 1) + 1];
            }
            output[j * outputHeight + i] = alpha.interpolateLinear(oneValue, zeroValue);
        }
    }
}

// fixLastVariable<F, EF>(const F* input, EF* output, F* paddingValues, EF alpha,
// size_t inputHeight, size_t width): the padding value of column j is paddingValues[j].
template <typename F, typename EF>
struct FixLastParams {
    const device F* input;
    device EF* output;
    const device F* paddingValues;
    EF alpha;
    ulong inputHeight;
    ulong width;
};

template <typename F, typename EF>
kernel void fix_last_variable(constant FixLastParams<F, EF>& p [[buffer(0)]],
                              SP1_GRID_INDEX_ARGS) {
    // paddingValues is read only for odd heights (as CUDA); a null pointer is never dereferenced
    // for even ones. For odd heights it must be valid, as on CUDA.
    fix_last_variable_rows<F, EF>(p.input, p.output, p.alpha, p.inputHeight, p.width,
                                  ulong(blockDim.y) * blockIdx.y + threadIdx.y,
                                  ulong(blockDim.y) * gridDim.y,
                                  ulong(blockDim.x) * blockIdx.x + threadIdx.x,
                                  ulong(blockDim.x) * gridDim.x,
                                  (p.inputHeight & 1) != 0 ? p.paddingValues : nullptr, F::zero());
}

// @sp1-kernel fix_last_variable_felt_ext_kernel args=ptr,ptr,ptr,ext,u64,u64
template [[host_name("fix_last_variable_felt_ext_kernel")]] kernel void
fix_last_variable<kb31_t, kb31_extension_t>(
    constant FixLastParams<kb31_t, kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel fix_last_variable_ext_ext_kernel args=ptr,ptr,ptr,ext,u64,u64
template [[host_name("fix_last_variable_ext_ext_kernel")]] kernel void
fix_last_variable<kb31_extension_t, kb31_extension_t>(
    constant FixLastParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]],
    SP1_GRID_INDEX_ARGS);

// fixLastVariableConstantPadding<F, EF>(const F* input, EF* output, F paddingValue, EF alpha,
// const EF* alphaDev, size_t inputHeight, size_t width): one padding value for every column; when
// alphaDev is not null, alpha is read from it (a challenge the device sampled; logup_gkr/round.cu)
// and the `alpha` argument is unused.
template <typename F, typename EF>
struct FixLastConstParams {
    const device F* input;
    device EF* output;
    F paddingValue;
    EF alpha;
    const device EF* alphaDev;
    ulong inputHeight;
    ulong width;
};

template <typename F, typename EF>
kernel void fix_last_variable_constant_padding(constant FixLastConstParams<F, EF>& p [[buffer(0)]],
                                               SP1_GRID_INDEX_ARGS) {
    const EF alpha = p.alphaDev ? EF(p.alphaDev[0]) : EF(p.alpha);
    fix_last_variable_rows<F, EF>(p.input, p.output, alpha, p.inputHeight, p.width,
                                  ulong(blockDim.y) * blockIdx.y + threadIdx.y,
                                  ulong(blockDim.y) * gridDim.y,
                                  ulong(blockDim.x) * blockIdx.x + threadIdx.x,
                                  ulong(blockDim.x) * gridDim.x, nullptr, F(p.paddingValue));
}

// @sp1-kernel mle_fix_last_variable_koala_bear_base_extension_constant_padding args=ptr,ptr,felt,ext,ptr,u64,u64
template [[host_name("mle_fix_last_variable_koala_bear_base_extension_constant_padding")]] kernel void
fix_last_variable_constant_padding<kb31_t, kb31_extension_t>(
    constant FixLastConstParams<kb31_t, kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel mle_fix_last_variable_koala_bear_ext_ext_constant_padding args=ptr,ptr,ext,ext,ptr,u64,u64
template [[host_name("mle_fix_last_variable_koala_bear_ext_ext_constant_padding")]] kernel void
fix_last_variable_constant_padding<kb31_extension_t, kb31_extension_t>(
    constant FixLastConstParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]],
    SP1_GRID_INDEX_ARGS);

// fixLastVariableZeroPadding<F, EF>(const F* input, EF* output, EF alpha, size_t inputHeight,
// size_t width): the padding value is zero.
template <typename F, typename EF>
struct FixLastZeroParams {
    const device F* input;
    device EF* output;
    EF alpha;
    ulong inputHeight;
    ulong width;
};

template <typename F, typename EF>
kernel void fix_last_variable_zero_padding(constant FixLastZeroParams<F, EF>& p [[buffer(0)]],
                                           SP1_GRID_INDEX_ARGS) {
    fix_last_variable_rows<F, EF>(p.input, p.output, p.alpha, p.inputHeight, p.width,
                                  ulong(blockDim.y) * blockIdx.y + threadIdx.y,
                                  ulong(blockDim.y) * gridDim.y,
                                  ulong(blockDim.x) * blockIdx.x + threadIdx.x,
                                  ulong(blockDim.x) * gridDim.x, nullptr, F::zero());
}

// @sp1-kernel mle_fix_last_variable_koala_bear_ext_ext_zero_padding args=ptr,ptr,ext,u64,u64
template [[host_name("mle_fix_last_variable_koala_bear_ext_ext_zero_padding")]] kernel void
fix_last_variable_zero_padding<kb31_extension_t, kb31_extension_t>(
    constant FixLastZeroParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]],
    SP1_GRID_INDEX_ARGS);
