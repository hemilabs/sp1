// Jagged-MLE kernels of the zerocheck (docs/metal-port/PLAN.md section 6, W2 row I3a "jagged
// MLE").
//
// Ported from the CUDA sources (no PTX path; HIP and SYCL compile the same code):
// - `sys/lib/zerocheck/jagged_mle.cu:6-81`               the 7 kernels and getters;
// - `sys/include/zerocheck/jagged_mle.cuh:6-79`           DenseBuffer, InfoBuffer;
// - `sys/include/tracegen/jagged_tracegen/jagged.cuh:8-347` upper_bound_u32 and JaggedMle's
//   fixLastVariableTwoPadding, fixLastTwoVariablesTwoPadding, fixLastVariableTwoPaddingInfo and
//   evaluate (the chunked jagged evaluation).
//
// `JaggedMle<DenseBuffer<F>>` is passed by value, as CUDA does: three device pointers (column
// index, start indices, dense data), 24 bytes, the Rust `JaggedMleRaw` / `JaggedMleMutRaw`
// (`utils/src/jagged.rs`), annotated `bytes:24:8:ptrs`.
//
// Every output element is written by one thread from field operations in a fixed order; the
// chunked evaluation ends with the fixed-tree block reduction of field additions (exact). So the
// results do not depend on scheduling (PLAN 4.13). Indices are 64-bit where CUDA's are `size_t`
// and 32-bit where CUDA's are `uint32_t` (the shifts `i << 1` of the evaluation, as CUDA).
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "zerocheck/zerocheck.h"

using namespace metal;
using namespace zc;

// First j with a[j] > x, for a monotone `a` of n entries (jagged.cuh:8-20).
SP1_FN uint upper_bound_u32(const device uint* a, uint n, uint x) {
    uint lo = 0;
    uint hi = n;
    // @sp1-loop: binary search over a device array, scalars only, no call
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        const uint v = a[mid];
        if (v <= x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <typename F>
struct JaggedIn {
    const device uint* col_index;
    const device uint* start_indices;
    const device F* data;
};

template <typename F>
struct JaggedOut {
    device uint* col_index;
    device uint* start_indices;
    device F* data;
};

// ---------------------------------------------------------------------------------------------
// fixLastVariableJagged<F> (jagged_mle.cu:6-17; JaggedMle::fixLastVariableTwoPadding)
// ---------------------------------------------------------------------------------------------

template <typename F>
struct FixLastVariableJaggedParams {
    JaggedIn<F> input;
    JaggedOut<ext_t> output;
    uint length;
    ext_t alpha;
};

template <typename F>
kernel void fix_last_variable_jagged(constant FixLastVariableJaggedParams<F>& p [[buffer(0)]],
                                     SP1_GRID_INDEX_ARGS) {
    const ext_t alpha = p.alpha;
    const ulong stride = ulong(blockDim.x) * ulong(gridDim.x);
    // @sp1-loop: grid-stride over input pairs; by-value field elements, no call
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < p.length; i += stride) {
        const ulong col_idx = p.input.col_index[i];
        const ulong start_idx = p.input.start_indices[col_idx];
        const ulong interaction_height = ulong(p.input.start_indices[col_idx + 1]) - start_idx;
        const ulong row_idx = i - start_idx;
        const ulong zero_idx = i << 1;
        const ulong one_idx = (i << 1) + 1;
        const ulong restricted = (ulong(p.output.start_indices[col_idx]) << 1) + row_idx;

        // DenseBuffer::fixLastVariable: alpha (v1 - v0) + v0.
        const F v0 = p.input.data[zero_idx];
        const F v1 = p.input.data[one_idx];
        p.output.data[restricted] = alpha * (v1 - v0) + ext_t(v0);

        // A column whose height is not a multiple of four leaves the next fold an odd length:
        // pad two zeros after its last element and record the column of the padded pair.
        const ulong remainder_mod_four = interaction_height & 3;
        const bool is_last = (interaction_height - 1) == row_idx;
        if (remainder_mod_four != 0 && is_last) {
            p.output.data[restricted + 1] = ext_t::zero();
            p.output.data[restricted + 2] = ext_t::zero();
            p.output.col_index[(restricted >> 1) + 1] = uint(col_idx);
        }
        if ((row_idx & 1) != 0) {
            p.output.col_index[restricted >> 1] = uint(col_idx);
        }
    }
}

// @sp1-kernel fix_last_variable_jagged_felt args=bytes:24:8:ptrs,bytes:24:8:ptrs,u32,ext
template [[host_name("fix_last_variable_jagged_felt")]] kernel void
fix_last_variable_jagged<felt_t>(constant FixLastVariableJaggedParams<felt_t>& p [[buffer(0)]],
                                 SP1_GRID_INDEX_ARGS);
// @sp1-kernel fix_last_variable_jagged_ext args=bytes:24:8:ptrs,bytes:24:8:ptrs,u32,ext
template [[host_name("fix_last_variable_jagged_ext")]] kernel void
fix_last_variable_jagged<ext_t>(constant FixLastVariableJaggedParams<ext_t>& p [[buffer(0)]],
                                SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// fixLastTwoVariablesJagged<F> (jagged_mle.cu:23-35; JaggedMle::fixLastTwoVariablesTwoPadding)
// ---------------------------------------------------------------------------------------------

template <typename F>
struct FixLastTwoVariablesJaggedParams {
    JaggedIn<F> input;
    JaggedOut<ext_t> output;
    uint n_quads;
    ext_t alpha_1;
    ext_t alpha_2;
};

// Both folds of one input quadruple in one pass. Requires even pair heights (CUDA traps
// otherwise; here FAULT_TRAP and the thread stops).
template <typename F>
kernel void fix_last_two_variables_jagged(
    constant FixLastTwoVariablesJaggedParams<F>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS) {
    const ext_t alpha_1 = p.alpha_1;
    const ext_t alpha_2 = p.alpha_2;
    const ulong stride = ulong(blockDim.x) * ulong(gridDim.x);
    // @sp1-loop: grid-stride over input quadruples; by-value field elements, no call
    for (ulong q = ulong(blockIdx.x) * blockDim.x + threadIdx.x; q < p.n_quads; q += stride) {
        const ulong pair_idx = q << 1;
        const ulong col_idx = p.input.col_index[pair_idx];
        const ulong start_idx = p.input.start_indices[col_idx];
        const ulong interaction_height = ulong(p.input.start_indices[col_idx + 1]) - start_idx;
        if ((interaction_height & 1) != 0) {
            SP1_TRAP(SP1_FAULT);
            return;
        }
        const ulong pair_row = pair_idx - start_idx;
        const ulong quad_row = pair_row >> 1;
        const ulong out_start_elems = ulong(p.output.start_indices[col_idx]) << 1;
        const ulong restricted = out_start_elems + quad_row;

        // DenseBuffer::fixLastTwoVariables on elements 4q .. 4q + 3.
        const ulong base = pair_idx << 1;
        const F v0 = p.input.data[base];
        const F v1 = p.input.data[base + 1];
        const F v2 = p.input.data[base + 2];
        const F v3 = p.input.data[base + 3];
        const ext_t lo = alpha_1 * (v1 - v0) + ext_t(v0);
        const ext_t hi = alpha_1 * (v3 - v2) + ext_t(v2);
        p.output.data[restricted] = alpha_2 * (hi - lo) + lo;

        if ((quad_row & 1) != 0) {
            p.output.col_index[restricted >> 1] = uint(col_idx);
        }

        // The last quadruple writes the column's zero tail and its column indices.
        const ulong real_quads = interaction_height >> 1;
        if (quad_row == real_quads - 1) {
            const ulong hp1 = ((interaction_height + 3) >> 2) << 1;
            const ulong hp2 = ((hp1 + 3) >> 2) << 1;
            const ulong total_elems = hp2 << 1;
            // @sp1-loop: zero tail of one column, scalars only, no call
            for (ulong t = real_quads; t < total_elems; t++) {
                p.output.data[out_start_elems + t] = ext_t::zero();
                if (((out_start_elems + t) & 1) != 0) {
                    p.output.col_index[(out_start_elems + t) >> 1] = uint(col_idx);
                }
            }
        }
    }
}

// @sp1-kernel fix_last_two_variables_jagged_felt args=bytes:24:8:ptrs,bytes:24:8:ptrs,u32,ext,ext
template [[host_name("fix_last_two_variables_jagged_felt")]] kernel void
fix_last_two_variables_jagged<felt_t>(
    constant FixLastTwoVariablesJaggedParams<felt_t>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// initializeJaggedInfo and fixLastVariableJaggedInfo (jagged_mle.cu:37-58; InfoBuffer)
// ---------------------------------------------------------------------------------------------

struct InitializeJaggedInfoParams {
    JaggedOut<ulong> jagged;
    const device ulong* values;
    uint length;
    uint num_info;
};

// @sp1-kernel initialize_jagged_info args=bytes:24:8:ptrs,ptr,u32,u32
kernel void initialize_jagged_info(constant InitializeJaggedInfoParams& p [[buffer(0)]],
                                   SP1_GRID_INDEX_ARGS) {
    const ulong stride = ulong(blockDim.x) * ulong(gridDim.x);
    // @sp1-loop: grid-stride over pairs; inlined binary search, scalars only
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < p.length; i += stride) {
        const uint c = upper_bound_u32(p.jagged.start_indices, p.num_info + 1, uint(i)) - 1;
        p.jagged.data[i << 1] = p.values[c];
        p.jagged.data[(i << 1) | 1] = p.values[c];
        p.jagged.col_index[i] = c;
    }
}

struct FixLastVariableJaggedInfoParams {
    JaggedIn<ulong> input;
    JaggedOut<ulong> output;
    uint length;
};

// @sp1-kernel fix_last_variable_jagged_info args=bytes:24:8:ptrs,bytes:24:8:ptrs,u32
kernel void fix_last_variable_jagged_info(constant FixLastVariableJaggedInfoParams& p [[buffer(0)]],
                                          SP1_GRID_INDEX_ARGS) {
    const ulong stride = ulong(blockDim.x) * ulong(gridDim.x);
    // @sp1-loop: grid-stride over pairs; scalars only, no call
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < p.length; i += stride) {
        const ulong col_idx = p.input.col_index[i];
        const ulong start_idx = p.input.start_indices[col_idx];
        const ulong interaction_height = ulong(p.input.start_indices[col_idx + 1]) - start_idx;
        const ulong row_idx = i - start_idx;
        const ulong zero_idx = i << 1;
        const ulong restricted = (ulong(p.output.start_indices[col_idx]) << 1) + row_idx;
        const ulong info = p.input.data[zero_idx];
        p.output.data[restricted] = info;
        const ulong remainder_mod_four = interaction_height & 3;
        const bool is_last = (interaction_height - 1) == row_idx;
        if (remainder_mod_four != 0 && is_last) {
            p.output.data[restricted + 1] = info;
            p.output.data[restricted + 2] = info;
            p.output.col_index[(restricted >> 1) + 1] = uint(col_idx);
        }
        if ((row_idx & 1) != 0) {
            p.output.col_index[restricted >> 1] = uint(col_idx);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// jaggedEvalChunked<F> (jagged_mle.cu:60-71; JaggedMle::evaluate, jagged.cuh:236-346)
// ---------------------------------------------------------------------------------------------

template <typename F>
struct JaggedEvalParams {
    JaggedIn<F> input;
    const device ext_t* row_coefficient;
    const device ext_t* col_coefficient;
    uint L;
    uint num_cols;
    device ext_t* output_evals;
};

constant constexpr uint JAGGED_CHUNK_ELEMS = 1u << 15;
constant constexpr uint JAGGED_MAX_COLS_SH = 16;

// One block per chunk of JAGGED_CHUNK_ELEMS pairs: output_evals[block] = sum over its pairs i of
// col_coefficient[col(i)] (row_coefficient[2 row] data[2 i] + row_coefficient[2 row + 1]
// data[2 i + 1]). Dynamic threadgroup memory: block/32 ext (reduction), MAX_COLS_SH + 1 start
// indices, MAX_COLS_SH column coefficients (the Rust caller's layout).
template <typename F>
kernel void jagged_eval_chunked(constant JaggedEvalParams<F>& p [[buffer(0)]], SP1_SMEM_ARG,
                                SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const uint chunk_id = blockIdx.x;
    const uint g0 = chunk_id * JAGGED_CHUNK_ELEMS;
    if (g0 >= p.L) {
        return;  // uniform per block
    }
    const uint g1 = min(p.L, g0 + JAGGED_CHUNK_ELEMS);
    const device uint* starts = p.input.start_indices;
    const uint c0 = upper_bound_u32(starts, p.num_cols + 1, g0) - 1;
    const uint c1 = upper_bound_u32(starts, p.num_cols + 1, g1 - 1) - 1;
    const uint kcols = c1 - c0 + 1;

    const uint nwarps = block_size / uint(SP1_WARP_SIZE);
    threadgroup ext_t* sh_reduce = reinterpret_cast<threadgroup ext_t*>(sp1_smem);
    threadgroup uint* sh_start = reinterpret_cast<threadgroup uint*>(sh_reduce + nwarps);
    threadgroup ext_t* sh_zcol =
        reinterpret_cast<threadgroup ext_t*>(sh_start + (JAGGED_MAX_COLS_SH + 1));

    const bool use_shared = kcols <= JAGGED_MAX_COLS_SH;  // uniform per block
    if (use_shared) {
        // @sp1-loop: block-stride copy into threadgroup memory, no call
        for (uint t = threadIdx.x; t <= kcols; t += blockDim.x) {
            sh_start[t] = starts[c0 + t];
        }
        // @sp1-loop: block-stride copy into threadgroup memory, no call
        for (uint t = threadIdx.x; t < kcols; t += blockDim.x) {
            sh_zcol[t] = p.col_coefficient[c0 + t];
        }
        __syncthreads();
    }

    ext_t acc = ext_t::zero();
    uint i = g0 + threadIdx.x;
    uint c = 0;
    uint end_c = 0;
    uint start_c = 0;
    ext_t zcol = ext_t::zero();
    ext_t cur_acc = ext_t::zero();
    if (i < g1) {
        if (use_shared) {
            uint lo = 0;
            uint hi = kcols;
            // @sp1-loop: binary search in threadgroup memory, scalars only
            while (lo < hi) {
                const uint mid = (lo + hi + 1) >> 1;
                if (sh_start[mid] <= i) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            c = c0 + lo;
            start_c = sh_start[lo];
            end_c = sh_start[lo + 1];
            zcol = sh_zcol[lo];
        } else {
            c = upper_bound_u32(starts, p.num_cols + 1, i) - 1;
            start_c = starts[c];
            end_c = starts[c + 1];
            zcol = p.col_coefficient[c];
        }
    }
    // @sp1-loop: block-stride sweep with column advances; by-value accumulators, no call
    for (; i < g1; i += blockDim.x) {
        if (i >= end_c) {
            acc += cur_acc * zcol;
            cur_acc = ext_t::zero();
        }
        // @sp1-loop: advance across (possibly several tiny) columns, scalars only
        while (i >= end_c) {
            c += 1;
            start_c = end_c;
            if (use_shared) {
                const uint t = c - c0;
                end_c = sh_start[t + 1];
                zcol = sh_zcol[t];
            } else {
                end_c = starts[c + 1];
                zcol = p.col_coefficient[c];
            }
        }
        const uint row = i - start_c;
        const ext_t rc0 = p.row_coefficient[row << 1];
        const ext_t rc1 = p.row_coefficient[row << 1 | 1];
        cur_acc += rc0 * p.input.data[i << 1];
        cur_acc += rc1 * p.input.data[i << 1 | 1];
    }
    acc += cur_acc * zcol;

    const ext_t block_sum = zc_block_reduce(sp1_thread_rank, block_size, acc, sh_reduce);
    if (sp1_thread_rank == 0) {
        p.output_evals[blockIdx.x] = block_sum;
    }
}

// @sp1-kernel jagged_eval_kernel_chunked_felt args=bytes:24:8:ptrs,ptr,ptr,u32,u32,ptr simd32
template [[host_name("jagged_eval_kernel_chunked_felt")]] kernel void jagged_eval_chunked<felt_t>(
    constant JaggedEvalParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel jagged_eval_kernel_chunked_ext args=bytes:24:8:ptrs,ptr,ptr,u32,u32,ptr simd32
template [[host_name("jagged_eval_kernel_chunked_ext")]] kernel void jagged_eval_chunked<ext_t>(
    constant JaggedEvalParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
