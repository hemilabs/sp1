// Sum, dot and reduction kernels of the Metal backend (docs/metal-port/PLAN.md section 6, W1 row
// K1: "dot/reduce/sum ... Fixed-tree reductions").
//
// Ported from the portable (SP1_PORTABLE, HIP) paths of:
// - `sys/include/sum_and_reduce/reduction.cuh:45-80`  partialBlockReduce (with op), and
//   `:86-150` AddOpFinalReduce (the HIP atomic-CAS path, not cuda::atomic_ref);
// - `sys/include/sum_and_reduce/reduce.cuh:19-65`     partialBlockReduce (without op);
// - `sys/lib/sum_and_reduce/reduction.cu:63-128`      partialBlockSumKernel, blockSum, 4 getters
//   (partialBlockReduceKernel and blockReduce at :9-60 have no getter and are not ported);
// - `sys/lib/sum_and_reduce/dot.cu`                   partialBlockInnerProductKernel (:6-55),
//   partialBlockDotKernel (:56-108), dotAlongShortDimensionKernel (:109-136), 9 getters;
// - `sys/lib/sum_and_reduce/reduce.cu:6-47`           reduceKernel, 2 getters (the test-only
//   partialBlockReduceTestKernel has no Rust getter and is not ported).
//
// Determinism (PLAN 4.13). Inside a threadgroup every reduction is a fixed tree: an xor butterfly
// over each 32-lane SIMD-group (CUDA's cg::reduce), then CUDA's fixed tree over the SIMD-group
// partials in threadgroup memory. The one cross-threadgroup accumulation, blockSum's final add into
// `result`, is HIP's atomic compare-and-swap loop of KoalaBear additions: field addition is exact,
// commutative and associative, so the value is the same in every order (an order-independent
// atomic, which 4.13 allows). Every value is a field element; no result depends on scheduling.
//
// Launch shape. The kernels assume what the Rust callers launch (cuda/src/tensor/{reduce,dot}.rs):
// a one-dimensional block whose size is a multiple of 32 (`simd32`; the launch check enforces the
// multiple), blockDim.y == 1, and for the partial kernels dynamic threadgroup memory of one F per
// SIMD-group. As on CUDA, a block that returns early (`batchIdx >= width`) returns as a whole,
// because batchIdx depends on blockIdx.y only when blockDim.y == 1.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

using namespace metal;

// ---------------------------------------------------------------------------------------------
// Block reduction (reduction.cuh / reduce.cuh partialBlockReduce and AddOpFinalReduce, specialised
// to addition, the only op any getter uses)
// ---------------------------------------------------------------------------------------------
//
// The SIMD-group step is CUDA's `cg::reduce(tiled_partition<32>(block), v, cg::plus)` written out:
// five xor shuffles with constant lane masks (16, 8, 4, 2, 1), each into a fresh local. compat.h's
// generic cg::reduce is not used: its loop leaves the mask a loop variable in the AIR (the lane
// audit cannot prove it < 32 at -O2), and at the auto-O0 G-IR setting it writes its by-value
// extension-field parameter after a call (ir_scan tier S). A tile of 32 is one SIMD-group: the
// kernels are `simd32`, so the block is a whole number of 32-wide SIMD-groups and tile rank, tile
// index and SIMD lane are `rank % 32`, `rank / 32` and `sp1_lane`.

SP1_FN kb31_t simd_xor(kb31_t v, ushort mask) {
    return kb31_t(metal::simd_shuffle_xor(v.val, mask));
}

SP1_FN kb31_extension_t simd_xor(kb31_extension_t v, ushort mask) {
    return kb31_extension_t(kb31_t(metal::simd_shuffle_xor(v.value[0].val, mask)),
                            kb31_t(metal::simd_shuffle_xor(v.value[1].val, mask)),
                            kb31_t(metal::simd_shuffle_xor(v.value[2].val, mask)),
                            kb31_t(metal::simd_shuffle_xor(v.value[3].val, mask)));
}

// The sum over the 32 lanes of the SIMD-group, in every lane (CUDA's cg::reduce contract). Every
// lane must call it (no divergent shuffles).
template <typename F>
SP1_FN F simd_sum(F v) {
    const F s16 = v + simd_xor(v, 16);
    const F s8 = s16 + simd_xor(s16, 8);
    const F s4 = s8 + simd_xor(s8, 4);
    const F s2 = s4 + simd_xor(s4, 2);
    return s2 + simd_xor(s2, 1);
}

// Reduces one value per thread to the block's sum in shared[0]; returns shared[0]. `rank` is the
// thread's linear index in the block, `block_size` the block's thread count (a multiple of 32), and
// `shared` holds block_size / 32 elements. As CUDA's contract, only rank 0's return value is valid
// for a caller that writes `shared` again without a barrier.
template <typename F>
SP1_FN F block_reduce_add(uint rank, uint block_size, F val, threadgroup F* shared) {
    const F warp_sum = simd_sum(val);
    if ((rank & 31u) == 0) {
        shared[rank / 32u] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The non-power-of-two tail fold, then the power-of-two tree (reduce.cuh:29-60).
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
            const F a = shared[r];
            const F b = shared[r + pow2];
            shared[r] = a + b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // @sp1-loop: fixed tree in threadgroup memory; the trip count depends on the block size only
    for (int stride = pow2 / 2; stride > 0; stride /= 2) {
        if (r < stride) {
            const F a = shared[r];
            const F b = shared[r + stride];
            shared[r] = a + b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return shared[0];
}

// *dst += val with a compare-and-swap loop on the 32-bit word (the SP1_PORTABLE path of
// AddOpFinalReduce, reduction.cuh:93-108): exact field addition, so the final value does not
// depend on the order of the adds.
SP1_FN void atomic_field_add(device kb31_t* dst, kb31_t val) {
    device metal::atomic_uint* word = reinterpret_cast<device metal::atomic_uint*>(dst);
    uint expected = metal::atomic_load_explicit(word, metal::memory_order_relaxed);
    // @sp1-loop: compare-and-swap retry on one device word; scalars only, no call
    while (!metal::atomic_compare_exchange_weak_explicit(
        word, &expected, (kb31_t(expected) + val).val, metal::memory_order_relaxed,
        metal::memory_order_relaxed)) {
    }
}

// dst += the SIMD-group's values (AddOpFinalReduce::final_block_reduction_async): the SIMD-group
// sum, then lane 0 adds it into `dst`, an extension coefficient by coefficient (reduction.cuh:
// 120-136).
SP1_FN void final_block_reduction(uint lane, device kb31_t* dst, kb31_t val) {
    const kb31_t reduced = simd_sum(val);
    if (lane == 0) {
        atomic_field_add(dst, reduced);
    }
}

SP1_FN void final_block_reduction(uint lane, device kb31_extension_t* dst, kb31_extension_t val) {
    const kb31_extension_t reduced = simd_sum(val);
    if (lane == 0) {
        device kb31_t* coeffs = reinterpret_cast<device kb31_t*>(dst);
        atomic_field_add(coeffs + 0, reduced.value[0]);
        atomic_field_add(coeffs + 1, reduced.value[1]);
        atomic_field_add(coeffs + 2, reduced.value[2]);
        atomic_field_add(coeffs + 3, reduced.value[3]);
    }
}

// ---------------------------------------------------------------------------------------------
// Sums (reduction.cu:63-128)
// ---------------------------------------------------------------------------------------------

// partialBlockSumKernel<F>(F* partial, F* A, size_t width, size_t height):
// partial[batch * gridDim.x + blockIdx.x] = sum of A[batch * height + i] over this block's i.
template <typename F>
struct PartialSumParams {
    device F* partial;
    const device F* A;
    ulong width;
    ulong height;
};

template <typename F>
kernel void partial_block_sum(constant PartialSumParams<F>& p [[buffer(0)]], SP1_SMEM_ARG,
                              SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;

    F thread_val = F::zero();
    const ulong batchIdx = ulong(blockDim.y) * blockIdx.y + threadIdx.y;
    if (batchIdx >= p.width) {
        return;
    }
    const ulong height = p.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride accumulation into one by-value field element, no call
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        thread_val += p.A[batchIdx * height + i];
    }

    SP1_EXTERN_SHARED(F, shared);
    thread_val = block_reduce_add(sp1_thread_rank, block_size, thread_val, shared);
    if (sp1_thread_rank == 0) {
        p.partial[batchIdx * gridDim.x + blockIdx.x] = shared[0];
    }
}

// @sp1-kernel koala_bear_sum_partial_block_reduce_kernel args=ptr,ptr,u64,u64 simd32
template [[host_name("koala_bear_sum_partial_block_reduce_kernel")]] kernel void
partial_block_sum<kb31_t>(constant PartialSumParams<kb31_t>& p [[buffer(0)]], SP1_SMEM_ARG,
                          SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel koala_bear_extension_sum_partial_block_reduce_kernel args=ptr,ptr,u64,u64 simd32
template [[host_name("koala_bear_extension_sum_partial_block_reduce_kernel")]] kernel void
partial_block_sum<kb31_extension_t>(constant PartialSumParams<kb31_extension_t>& p [[buffer(0)]],
                                    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);

// blockSum<F>(F* A, F* result, size_t width, size_t height): result[batch] += the sum of row
// `batch` over every block of the grid's x dimension (result must hold the start value; callers
// zero it).
template <typename F>
struct BlockSumParams {
    const device F* A;
    device F* result;
    ulong width;
    ulong height;
};

template <typename F>
kernel void block_sum(constant BlockSumParams<F>& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;

    const ulong batchIdx = ulong(blockDim.y) * blockIdx.y + threadIdx.y;
    if (batchIdx >= p.width) {
        return;
    }
    F thread_val = F::zero();
    const ulong height = p.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride accumulation into one by-value field element, no call
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        thread_val += p.A[batchIdx * height + i];
    }
    final_block_reduction(sp1_lane, p.result + batchIdx, thread_val);
}

// @sp1-kernel koala_bear_sum_block_reduce_kernel args=ptr,ptr,u64,u64 simd32
template [[host_name("koala_bear_sum_block_reduce_kernel")]] kernel void block_sum<kb31_t>(
    constant BlockSumParams<kb31_t>& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel koala_bear_extension_sum_block_reduce_kernel args=ptr,ptr,u64,u64 simd32
template [[host_name("koala_bear_extension_sum_block_reduce_kernel")]] kernel void
block_sum<kb31_extension_t>(constant BlockSumParams<kb31_extension_t>& p [[buffer(0)]],
                            SP1_KERNEL_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Dot products (dot.cu)
// ---------------------------------------------------------------------------------------------

// partialBlockInnerProductKernel<F, BaseF>(F* partial, F* A, BaseF* B, size_t width,
// size_t height): partial[batch * gridDim.x + blockIdx.x] = sum over this block's i of
// A[batch * height + i] * B[batch * height + i].
template <typename F, typename BaseF>
struct InnerProductParams {
    device F* partial;
    const device F* A;
    const device BaseF* B;
    ulong width;
    ulong height;
};

template <typename F, typename BaseF>
kernel void partial_inner_product(constant InnerProductParams<F, BaseF>& p [[buffer(0)]],
                                  SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;

    F thread_val = F::zero();
    const ulong batchIdx = ulong(blockDim.y) * blockIdx.y + threadIdx.y;
    if (batchIdx >= p.width) {
        return;
    }
    const ulong height = p.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride multiply-accumulate into one by-value field element, no call
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        const F a = p.A[batchIdx * height + i];
        const BaseF b = p.B[batchIdx * height + i];
        thread_val += a * b;
    }

    SP1_EXTERN_SHARED(F, shared);
    thread_val = block_reduce_add(sp1_thread_rank, block_size, thread_val, shared);
    if (sp1_thread_rank == 0) {
        p.partial[batchIdx * gridDim.x + blockIdx.x] = shared[0];
    }
}

// @sp1-kernel partial_inner_product_koala_bear_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("partial_inner_product_koala_bear_kernel")]] kernel void
partial_inner_product<kb31_t, kb31_t>(constant InnerProductParams<kb31_t, kb31_t>& p [[buffer(0)]],
                                      SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel partial_inner_product_koala_bear_extension_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("partial_inner_product_koala_bear_extension_kernel")]] kernel void
partial_inner_product<kb31_extension_t, kb31_extension_t>(
    constant InnerProductParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]],
    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel partial_inner_product_koala_bear_base_extension_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("partial_inner_product_koala_bear_base_extension_kernel")]] kernel void
partial_inner_product<kb31_extension_t, kb31_t>(
    constant InnerProductParams<kb31_extension_t, kb31_t>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);

// partialBlockDotKernel<EF, F>(EF* partial, F* A, EF* B, size_t width, size_t height):
// partial[batch * gridDim.x + blockIdx.x] = sum over this block's i of B[i] * A[batch * height + i]
// (B is one vector shared by every row).
template <typename EF, typename F>
struct PartialDotParams {
    device EF* partial;
    const device F* A;
    const device EF* B;
    ulong width;
    ulong height;
};

template <typename EF, typename F>
kernel void partial_dot(constant PartialDotParams<EF, F>& p [[buffer(0)]], SP1_SMEM_ARG,
                        SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;

    EF thread_val = EF::zero();
    const ulong batchIdx = ulong(blockDim.y) * blockIdx.y + threadIdx.y;
    if (batchIdx >= p.width) {
        return;
    }
    const ulong height = p.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride multiply-accumulate into one by-value field element, no call
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        const F a = p.A[batchIdx * height + i];
        const EF b = p.B[i];
        thread_val += b * a;
    }

    SP1_EXTERN_SHARED(EF, shared);
    thread_val = block_reduce_add(sp1_thread_rank, block_size, thread_val, shared);
    if (sp1_thread_rank == 0) {
        p.partial[batchIdx * gridDim.x + blockIdx.x] = shared[0];
    }
}

// @sp1-kernel partial_dot_koala_bear_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("partial_dot_koala_bear_kernel")]] kernel void partial_dot<kb31_t, kb31_t>(
    constant PartialDotParams<kb31_t, kb31_t>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel partial_dot_koala_bear_extension_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("partial_dot_koala_bear_extension_kernel")]] kernel void
partial_dot<kb31_extension_t, kb31_extension_t>(
    constant PartialDotParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel partial_dot_koala_bear_base_extension_kernel args=ptr,ptr,ptr,u64,u64 simd32
template [[host_name("partial_dot_koala_bear_base_extension_kernel")]] kernel void
partial_dot<kb31_extension_t, kb31_t>(
    constant PartialDotParams<kb31_extension_t, kb31_t>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);

// dotAlongShortDimensionKernel<F, EF>(EF* result, F* A, EF* B, size_t width, size_t height):
// result[i] = sum over j < width of B[j] * A[j * height + i], in j order (one thread per i; no
// cross-thread reduction).
template <typename F, typename EF>
struct DotShortParams {
    device EF* result;
    const device F* A;
    const device EF* B;
    ulong width;
    ulong height;
};

template <typename F, typename EF>
kernel void dot_along_short_dimension(constant DotShortParams<F, EF>& p [[buffer(0)]],
                                      SP1_GRID_INDEX_ARGS) {
    const ulong height = p.height;
    const ulong width = p.width;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over outputs; one by-value accumulator, no call
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        EF acc = EF::zero();
        // @sp1-loop: sequential multiply-accumulate over the short dimension, no call
        for (ulong j = 0; j < width; j++) {
            const EF b = p.B[j];
            const F a = p.A[j * height + i];
            acc += b * a;
        }
        p.result[i] = acc;
    }
}

// @sp1-kernel dot_along_short_dimension_kernel_koala_bear_base_base args=ptr,ptr,ptr,u64,u64
template [[host_name("dot_along_short_dimension_kernel_koala_bear_base_base")]] kernel void
dot_along_short_dimension<kb31_t, kb31_t>(constant DotShortParams<kb31_t, kb31_t>& p [[buffer(0)]],
                                          SP1_GRID_INDEX_ARGS);
// @sp1-kernel dot_along_short_dimension_kernel_koala_bear_base_extension args=ptr,ptr,ptr,u64,u64
template [[host_name("dot_along_short_dimension_kernel_koala_bear_base_extension")]] kernel void
dot_along_short_dimension<kb31_t, kb31_extension_t>(
    constant DotShortParams<kb31_t, kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel dot_along_short_dimension_kernel_koala_bear_extension_extension args=ptr,ptr,ptr,u64,u64
template [[host_name("dot_along_short_dimension_kernel_koala_bear_extension_extension")]] kernel void
dot_along_short_dimension<kb31_extension_t, kb31_extension_t>(
    constant DotShortParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]],
    SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Column reduction (reduce.cu:15-44)
// ---------------------------------------------------------------------------------------------

// reduceKernel<F>(F* input, F* output, size_t width, size_t height):
// output[j * gridDim.x + blockIdx.x] = sum of input[j * height + i] over this block's i, for each
// column j of a grid-stride loop. Every thread of a block (blockDim.y == 1) takes the same j
// sequence, so every thread reaches every barrier.
template <typename F>
struct ReduceParams {
    const device F* input;
    device F* output;
    ulong width;
    ulong height;
};

template <typename F>
kernel void reduce_columns(constant ReduceParams<F>& p [[buffer(0)]], SP1_SMEM_ARG,
                           SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    SP1_EXTERN_SHARED(F, shared);

    const ulong height = p.height;
    const ulong stride_x = ulong(blockDim.x) * gridDim.x;
    const ulong stride_y = ulong(blockDim.y) * gridDim.y;
    // block_reduce_add is inline (SP1_FN); its partials live in threadgroup memory.
    // @sp1-loop: grid-stride over columns, no call survives, no private array
    for (ulong j = ulong(blockIdx.y) * blockDim.y + threadIdx.y; j < p.width; j += stride_y) {
        F threadVal = F::zero();
        // @sp1-loop: grid-stride accumulation into one by-value field element, no call
        for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride_x) {
            threadVal += p.input[j * height + i];
        }
        block_reduce_add(sp1_thread_rank, block_size, threadVal, shared);
        if (sp1_thread_rank == 0) {
            p.output[j * gridDim.x + blockIdx.x] = shared[0];
        }
    }
}

// @sp1-kernel reduce_kernel_felt args=ptr,ptr,u64,u64 simd32
template [[host_name("reduce_kernel_felt")]] kernel void reduce_columns<kb31_t>(
    constant ReduceParams<kb31_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel reduce_kernel_ext args=ptr,ptr,u64,u64 simd32
template [[host_name("reduce_kernel_ext")]] kernel void reduce_columns<kb31_extension_t>(
    constant ReduceParams<kb31_extension_t>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);
