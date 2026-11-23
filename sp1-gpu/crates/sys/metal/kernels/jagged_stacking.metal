// Jagged trace stacking kernels of the commit stage (docs/metal-port/PLAN.md section 6, W2 row
// I1): the column index and start indices of the stacked (jagged) trace, the padding fill, and the
// Global chip's byte-lookup counts added into the byte table's multiplicities.
//
// Ported from `sys/lib/tracegen/jagged_tracegen/tracegen.cu:5-116` (there is no PTX path; HIP and
// SYCL compile the same code):
// - generateColIndex      -> `generate_col_index`      (tracegen.cu:5-19)
// - generateStartIndices  -> `generate_start_indices`  (tracegen.cu:21-30)
// - fillBuffer            -> `fill_buffer`             (tracegen.cu:32-37)
// - countAndAddKernel     -> `count_and_add_kernel`    (tracegen.cu:39-94)
// - sumToTraceKernel      -> `sum_to_trace_kernel`     (tracegen.cu:96-109)
// Callers: `jagged_tracegen/src/lib.rs` (`generate_jagged_traces`, `fill_buf`, `count_and_add`,
// `sum_to_trace`).
//
// Every parameter keeps its CUDA type (size_t -> ulong) and every index is computed in 64 bits, as
// on CUDA. Grid strides are `blockDim * gridDim` in 64 bits (K1's rule). Stores of 64-bit values
// into the `uint32_t` outputs truncate, as CUDA's implicit conversion does.
//
// Deviations (each is a precondition CUDA leaves undefined; PLAN 4.11, untrusted indices):
// - generate_col_index with `trace_num_rows < 2` and a non-empty range divides by zero on CUDA:
//   here it raises FAULT_SHAPE and writes nothing.
// - fill_buffer with `max_log_row_count` outside 1..31 shifts by a negative or too large amount on
//   CUDA (`1 << (m - 1)` is an `int`): here FAULT_SHAPE, nothing written.
// - count_and_add_kernel: CUDA indexes its histogram with the trace values unchecked (a byte, and
//   a value below 64 for the fifth column). Out-of-range values raise FAULT_INDEX and are not
//   counted, instead of corrupting shared memory.
// - count_and_add_kernel's histogram: CUDA keeps one 320-bin histogram per thread
//   (`[16][320]` u32, 20,480 bytes of static shared memory), sums them with a tree and adds the
//   non-zero bins to `dst` with one `atomicAdd` each from thread 0. The Rust caller also passes
//   16,384 bytes of dynamic shared memory that CUDA never reads, so CUDA's layout would need 36,864
//   bytes, over Metal's 32 KiB (the launch check refuses it). Here the threadgroup keeps one
//   320-bin histogram of `atomic_uint` (1,280 bytes) that its threads increment, then adds the
//   non-zero bins to `dst` with one device atomic each, spread over the threads. The counts are
//   integer sums, so the result does not depend on the order of the atomics (PLAN 4.13: atomics
//   with order-independent results), and it equals CUDA's.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"

using namespace metal;

// ---------------------------------------------------------------------------------------------
// generateColIndex(uint32_t* col_index, uint32_t starting_cols, size_t trace_num_cols,
//                  size_t trace_num_rows)  (tracegen.cu:5-19)
// The stacked trace's column index per pair of rows: col_index[i] = i / (rows / 2) + starting_cols
// for i < cols * rows / 2.
// ---------------------------------------------------------------------------------------------

struct ColIndexParams {
    device uint* col_index;
    uint starting_cols;
    ulong trace_num_cols;
    ulong trace_num_rows;
};

// @sp1-kernel generate_col_index args=ptr,u32,u64,u64
kernel void generate_col_index(constant ColIndexParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS,
                               SP1_FAULT_ARG) {
    const ulong total = (p.trace_num_cols * p.trace_num_rows) >> 1;
    const ulong half_rows = p.trace_num_rows >> 1;
    if (total == 0) {
        return;
    }
    if (!SP1_FAULT.check(half_rows != 0, sp1::FAULT_SHAPE)) {
        return;
    }
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride element loop; scalar 32-bit stores, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < total; i += stride) {
        const ulong col = i / half_rows;
        p.col_index[i] = uint(col + p.starting_cols);
    }
}

// ---------------------------------------------------------------------------------------------
// generateStartIndices(uint32_t* col_index, size_t offset, size_t trace_num_cols,
//                      size_t trace_num_rows)  (tracegen.cu:21-30)
// The start of each column in the stacked trace, in pairs of elements:
// out[i] = (offset + i * rows) / 2 for i < cols.
// ---------------------------------------------------------------------------------------------

struct StartIndicesParams {
    device uint* col_index;
    ulong offset;
    ulong trace_num_cols;
    ulong trace_num_rows;
};

// @sp1-kernel generate_start_indices args=ptr,u64,u64,u64
kernel void generate_start_indices(constant StartIndicesParams& p [[buffer(0)]],
                                   SP1_GRID_INDEX_ARGS) {
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride element loop; scalar 32-bit stores, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < p.trace_num_cols;
         i += stride) {
        p.col_index[i] = uint((p.offset + i * p.trace_num_rows) >> 1);
    }
}

// ---------------------------------------------------------------------------------------------
// fillBuffer(uint32_t* dst, uint32_t val, uint32_t max_log_row_count, size_t len)
// (tracegen.cu:32-37): the start indices of padding columns, each 2^(max_log_row_count - 1) pairs
// long: dst[i] = val + i / 2^(max_log_row_count - 1).
// ---------------------------------------------------------------------------------------------

struct FillBufferParams {
    device uint* dst;
    uint val;
    uint max_log_row_count;
    ulong len;
};

// @sp1-kernel fill_buffer args=ptr,u32,u32,u64
kernel void fill_buffer(constant FillBufferParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS,
                        SP1_FAULT_ARG) {
    if (p.len == 0) {
        return;
    }
    if (!SP1_FAULT.check(p.max_log_row_count >= 1 && p.max_log_row_count <= 31,
                         sp1::FAULT_SHAPE)) {
        return;
    }
    const uint shift = p.max_log_row_count - 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride element loop; scalar 32-bit stores, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < p.len; i += stride) {
        p.dst[i] = uint(ulong(p.val) + (i >> shift));
    }
}

// ---------------------------------------------------------------------------------------------
// countAndAddKernel(uint32_t* dst, felt_t* src, size_t len)  (tracegen.cu:39-94)
// `src` is the Global chip's trace (column-major, `len` rows). For each real row (column 5 is 1)
// it counts the byte values of columns 0-3 into bins 0..255 and the value of column 4 (below 64)
// into bins 256..319; the 320 counts are added into `dst`.
// ---------------------------------------------------------------------------------------------

constant constexpr uint COUNT_NUM_BINS = 320;
constant constexpr uint COUNT_BYTE_BINS = 256;

struct CountAndAddParams {
    device atomic_uint* dst;
    const device kb31_t* src;
    ulong len;
};

/// The canonical value of `src[i]` (a thread copy first: the field's methods take thread
/// objects, F1's `constant`/`device` copy rule).
SP1_FN uint canonical_at(const device kb31_t* src, ulong i) {
    const kb31_t v = src[i];
    return v.as_canonical_u32();
}

SP1_FN void count_bin(threadgroup atomic_uint* hist, thread const sp1::fault& f, uint bin,
                      uint bound) {
    if (f.check(bin < bound, sp1::FAULT_INDEX)) {
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
    }
}

// @sp1-kernel count_and_add_kernel args=ptr,ptr,u64 tg=1280
kernel void count_and_add_kernel(constant CountAndAddParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS,
                                 SP1_FAULT_ARG) {
    SP1_SHARED_ARRAY(atomic_uint, s_hist, [COUNT_NUM_BINS]);
    const sp1::fault f = SP1_FAULT;
    const uint nthreads = blockDim.x;

    // @sp1-loop: threadgroup histogram clear, one atomic store per bin, no private array
    for (uint bin = sp1_thread_rank; bin < COUNT_NUM_BINS; bin += nthreads) {
        atomic_store_explicit(&s_hist[bin], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong len = p.len;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride row loop; scalar loads, threadgroup atomics, no private array
    for (ulong idx = ulong(blockDim.x) * blockIdx.x + threadIdx.x; idx < len; idx += stride) {
        const uint is_real = canonical_at(p.src, 5 * len + idx);
        if (is_real == 1) {
            count_bin(s_hist, f, canonical_at(p.src, idx), COUNT_BYTE_BINS);
            count_bin(s_hist, f, canonical_at(p.src, len + idx), COUNT_BYTE_BINS);
            count_bin(s_hist, f, canonical_at(p.src, 2 * len + idx), COUNT_BYTE_BINS);
            count_bin(s_hist, f, canonical_at(p.src, 3 * len + idx), COUNT_BYTE_BINS);
            const uint v = canonical_at(p.src, 4 * len + idx);
            if (f.check(v < COUNT_NUM_BINS - COUNT_BYTE_BINS, sp1::FAULT_INDEX)) {
                atomic_fetch_add_explicit(&s_hist[v + COUNT_BYTE_BINS], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // @sp1-loop: one device atomic per non-zero bin, bins spread over the threads, no private array
    for (uint bin = sp1_thread_rank; bin < COUNT_NUM_BINS; bin += nthreads) {
        const uint c = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
        if (c != 0) {
            atomic_fetch_add_explicit(&p.dst[bin], c, memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// sumToTraceKernel(felt_t* dst, uint32_t* src)  (tracegen.cu:96-109)
// Adds the 320 counts into the byte chip's multiplicity columns: bins 0..255 to column 3 (rows of
// 2^16), bins 256..319 to row 63 of the 64 columns of 2^8 rows that start at column 4.
// ---------------------------------------------------------------------------------------------

struct SumToTraceParams {
    device kb31_t* dst;
    const device uint* src;
};

// @sp1-kernel sum_to_trace_kernel args=ptr,ptr
kernel void sum_to_trace_kernel(constant SumToTraceParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride loop over the 320 bins; one scalar read-modify-write each
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < COUNT_NUM_BINS; i += stride) {
        const ulong at = i < COUNT_BYTE_BINS ? 3 * (1ul << 16) + i
                                             : 4 * (1ul << 16) + (i - COUNT_BYTE_BINS) * (1ul << 8) + 63;
        const kb31_t add = kb31_t::from_canonical_u32(p.src[i]);
        const kb31_t cur = p.dst[at];
        p.dst[at] = cur + add;
    }
}
