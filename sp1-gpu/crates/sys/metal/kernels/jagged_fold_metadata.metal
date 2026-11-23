// JaggedMle fold metadata and chip layouts of the Metal backend (docs/metal-port/PLAN.md section
// 6, W2 row I4b: "layout/fold metadata ... `fold_metadata.cu:104` ticketed look-back with the
// multi-pass fallback behind `SP1_METAL_LOOKBACK`; `jagged_fold_metadata_*` entry points").
//
// Ported from the CUDA sources (no PTX path; HIP compiles the same code):
// - `sys/lib/jagged_assist/fold_metadata.cu:33-131` jaggedFoldMetadata, getter
//   `jagged_fold_metadata_kernel`; geometry `SECTION_SIZE = 512`, `BLOCK_DIM = 256`
//   (`:29-30`, the entry points `jagged_fold_metadata_{section_size,block_dim}` of
//   `sys/src/metal/entry.rs` return the same values);
// - `sys/lib/jagged_assist/chip_layouts.cu:11-52` jaggedChipLayouts, getter
//   `jagged_chip_layouts_kernel`; `ChipColumnLayoutEntry`
//   (`include/jagged_assist/chip_layouts.cuh`)
//   and `ChipLayout` (`include/zerocheck/sequential.cuh:122-127`).
//
// jaggedFoldMetadata: new_column_heights[i] = ceil(h[i] / 4) * 2 and new_start_indices = the
// exclusive prefix sum of new_column_heights (n_columns + 1 values). u32 arithmetic wraps as on
// CUDA. Two implementations, chosen by the host (`sys/src/metal/lookback.rs`, SP1_METAL_LOOKBACK):
//
// - Ticketed look-back (the getter's kernel, CUDA's algorithm): each threadgroup takes a dynamic
//   ticket from `block_counter` (so it only waits on tickets that were handed out earlier, i.e. on
//   threadgroups that have started: PLAN 4.9 allows this, spinning on a static
//   threadgroup_position_in_grid is forbidden), scans its 512 values (Brent-Kung in threadgroup
//   memory), waits for flags[ticket] and adds scan_values[ticket], then publishes
//   scan_values[ticket + 1] and sets flags[ticket + 1]. The memory ordering is the P1-M14 probe's
//   LB-TICKET pattern (relaxed atomic spin, device-scope seq_cst fence, relaxed atomic load;
//   relaxed store, fence, relaxed flag store), verified on M5 (0 errors at 1K/16K/64K
//   threadgroups); CUDA's `atomicAdd(&flags[bid + 1], 1)` is a store of 1 here (flags start 0).
// - Multi-pass (`jagged_fold_metadata_mp_{tiles,scan,apply}`, library kernels without a getter):
//   pass 1 writes new_column_heights and the sum of each 512-value tile to scan_values[tile + 1];
//   pass 2 (one threadgroup) turns scan_values[0..=n_tiles] into the inclusive prefix of the tile
//   sums (scan_values[0] = 0), 512 at a time with a running carry, so any tile count works without
//   recursion; pass 3 rescans each tile and adds scan_values[tile]. No threadgroup waits for
//   another, so it does not rely on forward progress across threadgroups. block_counter and flags
//   are not touched. The three passes are consecutive dispatches of one serial compute encoder,
//   with a buffer barrier between them (H1c), so pass 2 sees pass 1's stores.
// Both give the same outputs as CUDA: u32 addition is associative and commutative mod 2^32.
//
// jaggedChipLayouts: one thread per chip; ChipLayout{main_ptr, preprocessed_ptr} are element
// offsets (start index in pair units * 2, 0 for an empty section) and height is the chip's pair
// height * 2 (main if the chip has main columns, else preprocessed, else 0).
//
// No kernel here reads an untrusted index without CUDA's own guard (chip entries index columns as
// on CUDA: the host builds them from the same layout), so there is no fault word.
#include <metal_stdlib>

#include "compat.h"

using namespace metal;

namespace i4b_fold {

constant constexpr uint SECTION_SIZE = 512;
constant constexpr uint BLOCK_DIM = SECTION_SIZE / 2;

// `h.div_ceil(4) * 2` (fold_metadata.cu:35-37).
SP1_FN uint fold_transform(uint h) {
    return ((h + 3u) / 4u) * 2u;
}

// CUDA's Brent-Kung inclusive scan of `aux` (SECTION_SIZE values, BLOCK_DIM threads), from the
// barrier before the first step to the barrier after the last (fold_metadata.cu:84-98).
SP1_FN void block_scan(threadgroup uint* aux, uint tid) {
    // @sp1-loop: up-sweep over threadgroup memory; integer strides, no private array, no call
    for (uint stride = 1; stride <= BLOCK_DIM; stride *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint idx = (tid + 1) * stride * 2 - 1;
        if (idx < SECTION_SIZE) {
            aux[idx] += aux[idx - stride];
        }
    }
    // @sp1-loop: down-sweep over threadgroup memory; integer strides, no private array, no call
    for (uint stride = BLOCK_DIM / 2; stride > 0; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint idx = (tid + 1) * stride * 2 - 1;
        if (idx + stride < SECTION_SIZE) {
            aux[idx + stride] += aux[idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

}  // namespace i4b_fold

using namespace i4b_fold;

// Static threadgroup memory: aux (2048 B) plus two one-word arrays; the pipeline reports 2064 B
// (each small array padded to 16 B), the annotation's tg.
// The getter's parameters, CUDA's order: (const uint32_t* column_heights, uint32_t n_columns,
// uint32_t* new_column_heights, uint32_t* new_start_indices, uint32_t* block_counter,
// uint32_t* flags, uint32_t* scan_values). The multi-pass kernels take the same struct (the host
// launches them with the getter's argument array).
struct FoldMetadataParams {
    const device uint* column_heights;
    uint n_columns;
    device uint* new_column_heights;
    device uint* new_start_indices;
    device atomic_uint* block_counter;
    device atomic_uint* flags;
    device atomic_uint* scan_values;
};

// @sp1-kernel jagged_fold_metadata_kernel args=ptr,u32,ptr,ptr,ptr,ptr,ptr max_tg=256 tg=2064
SP1_LAUNCH_BOUNDS(256)
kernel void jagged_fold_metadata_kernel(constant FoldMetadataParams& p [[buffer(0)]],
                                        SP1_GRID_INDEX_ARGS) {
    // One-element arrays: thread 0 writes them before the barrier that every reader passes.
    SP1_SHARED_ARRAY(uint, bid_s, [1]);
    SP1_SHARED_ARRAY(uint, previous_sum, [1]);
    SP1_SHARED_ARRAY(uint, aux, [SECTION_SIZE]);
    const uint tid = threadIdx.x;
    // The dynamic ticket: threadgroups take consecutive tickets in the order they start.
    if (tid == 0) {
        bid_s[0] = atomic_fetch_add_explicit(p.block_counter, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bid = bid_s[0];

    const uint base = bid * SECTION_SIZE;
    const uint i0 = base + tid;
    const uint i1 = base + tid + BLOCK_DIM;
    const uint h0 = i0 < p.n_columns ? fold_transform(p.column_heights[i0]) : 0u;
    const uint h1 = i1 < p.n_columns ? fold_transform(p.column_heights[i1]) : 0u;
    if (i0 < p.n_columns) {
        p.new_column_heights[i0] = h0;
    }
    if (i1 < p.n_columns) {
        p.new_column_heights[i1] = h1;
    }
    aux[tid] = h0;
    aux[tid + BLOCK_DIM] = h1;
    block_scan(aux, tid);

    if (tid == 0) {
        uint prev = 0u;
        if (bid > 0u) {
            // @sp1-loop: ticketed look-back wait on one atomic flag (PLAN 4.9); no array, no call
            while (atomic_load_explicit(&p.flags[bid], memory_order_relaxed) == 0u) {
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            prev = atomic_load_explicit(&p.scan_values[bid], memory_order_relaxed);
        }
        previous_sum[0] = prev;
        atomic_store_explicit(&p.scan_values[bid + 1u], aux[SECTION_SIZE - 1u] + prev,
                              memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&p.flags[bid + 1u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prev = previous_sum[0];

    if (bid == 0u && tid == 0u) {
        p.new_start_indices[0] = 0u;
    }
    if (i0 < p.n_columns) {
        p.new_start_indices[i0 + 1u] = aux[tid] + prev;
    }
    if (i1 < p.n_columns) {
        p.new_start_indices[i1 + 1u] = aux[tid + BLOCK_DIM] + prev;
    }
}

// ---- Multi-pass fallback (SP1_METAL_LOOKBACK=multipass; no getter, launched by lookback.rs) ----

// Pass 1, one threadgroup of BLOCK_DIM threads per tile (static position): new_column_heights and
// scan_values[tile + 1] = the tile's sum.
SP1_LAUNCH_BOUNDS(256)
kernel void jagged_fold_metadata_mp_tiles(constant FoldMetadataParams& p [[buffer(0)]],
                                          SP1_GRID_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, aux, [SECTION_SIZE]);
    const uint tid = threadIdx.x;
    const uint tile = blockIdx.x;
    const uint i0 = tile * SECTION_SIZE + tid;
    const uint i1 = i0 + BLOCK_DIM;
    const uint h0 = i0 < p.n_columns ? fold_transform(p.column_heights[i0]) : 0u;
    const uint h1 = i1 < p.n_columns ? fold_transform(p.column_heights[i1]) : 0u;
    if (i0 < p.n_columns) {
        p.new_column_heights[i0] = h0;
    }
    if (i1 < p.n_columns) {
        p.new_column_heights[i1] = h1;
    }
    aux[tid] = h0;
    aux[tid + BLOCK_DIM] = h1;
    block_scan(aux, tid);
    if (tid == 0) {
        atomic_store_explicit(&p.scan_values[tile + 1u], aux[SECTION_SIZE - 1u],
                              memory_order_relaxed);
    }
}

// Pass 2, one threadgroup of BLOCK_DIM threads: scan_values[0] = 0 and scan_values[1..=n_tiles]
// becomes the inclusive prefix of the tile sums, SECTION_SIZE values per step with a carry.
SP1_LAUNCH_BOUNDS(256)
kernel void jagged_fold_metadata_mp_scan(constant FoldMetadataParams& p [[buffer(0)]],
                                         SP1_GRID_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, aux, [SECTION_SIZE]);
    const uint tid = threadIdx.x;
    const uint n_tiles = metal::max((p.n_columns + SECTION_SIZE - 1u) / SECTION_SIZE, 1u);
    if (tid == 0) {
        atomic_store_explicit(&p.scan_values[0], 0u, memory_order_relaxed);
    }
    // Every thread keeps the running carry (the sum of the earlier chunks) in a register.
    uint carry = 0u;
    // @sp1-loop: chunks of the tile sums; threadgroup memory, atomics, one scalar; no array
    for (uint start = 0; start < n_tiles; start += SECTION_SIZE) {
        const uint j0 = start + tid;
        const uint j1 = j0 + BLOCK_DIM;
        aux[tid] = j0 < n_tiles
                       ? atomic_load_explicit(&p.scan_values[j0 + 1u], memory_order_relaxed)
                       : 0u;
        aux[tid + BLOCK_DIM] =
            j1 < n_tiles ? atomic_load_explicit(&p.scan_values[j1 + 1u], memory_order_relaxed)
                         : 0u;
        block_scan(aux, tid);
        if (j0 < n_tiles) {
            atomic_store_explicit(&p.scan_values[j0 + 1u], aux[tid] + carry,
                                  memory_order_relaxed);
        }
        if (j1 < n_tiles) {
            atomic_store_explicit(&p.scan_values[j1 + 1u], aux[tid + BLOCK_DIM] + carry,
                                  memory_order_relaxed);
        }
        carry += aux[SECTION_SIZE - 1u];
        // The next chunk overwrites aux only after every thread has read this chunk's total.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 3, one threadgroup per tile: the tile's exclusive prefix plus scan_values[tile].
SP1_LAUNCH_BOUNDS(256)
kernel void jagged_fold_metadata_mp_apply(constant FoldMetadataParams& p [[buffer(0)]],
                                          SP1_GRID_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, aux, [SECTION_SIZE]);
    const uint tid = threadIdx.x;
    const uint tile = blockIdx.x;
    const uint i0 = tile * SECTION_SIZE + tid;
    const uint i1 = i0 + BLOCK_DIM;
    aux[tid] = i0 < p.n_columns ? fold_transform(p.column_heights[i0]) : 0u;
    aux[tid + BLOCK_DIM] = i1 < p.n_columns ? fold_transform(p.column_heights[i1]) : 0u;
    block_scan(aux, tid);
    const uint prev = atomic_load_explicit(&p.scan_values[tile], memory_order_relaxed);
    if (tile == 0u && tid == 0u) {
        p.new_start_indices[0] = 0u;
    }
    if (i0 < p.n_columns) {
        p.new_start_indices[i0 + 1u] = aux[tid] + prev;
    }
    if (i1 < p.n_columns) {
        p.new_start_indices[i1 + 1u] = aux[tid + BLOCK_DIM] + prev;
    }
}

// ---- Chip layouts ----

// `ChipColumnLayoutEntry` (chip_layouts.cuh:24-29).
struct ChipColumnLayoutEntry {
    uint prep_col_idx;
    uint main_col_idx;
    uint prep_width;
    uint main_width;
};

// `ChipLayout` (zerocheck/sequential.cuh:122-127), 24 bytes.
struct ChipLayoutOut {
    ulong main_ptr;
    ulong preprocessed_ptr;
    uint height;
    uint pad;
};

// (const uint32_t* start_indices, const uint32_t* column_heights,
// const ChipColumnLayoutEntry* chip_entries, uint32_t n_chips, ChipLayout* chip_layouts)
struct ChipLayoutsParams {
    const device uint* start_indices;
    const device uint* column_heights;
    const device ChipColumnLayoutEntry* chip_entries;
    uint n_chips;
    device ChipLayoutOut* chip_layouts;
};

// @sp1-kernel jagged_chip_layouts_kernel args=ptr,ptr,ptr,u32,ptr
kernel void jagged_chip_layouts_kernel(constant ChipLayoutsParams& p [[buffer(0)]],
                                       SP1_GRID_INDEX_ARGS) {
    const uint chip_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (chip_idx >= p.n_chips) {
        return;
    }
    const ChipColumnLayoutEntry e = p.chip_entries[chip_idx];
    const ulong prep_ptr = e.prep_width > 0u ? ulong(p.start_indices[e.prep_col_idx]) * 2ul : 0ul;
    const ulong main_ptr = e.main_width > 0u ? ulong(p.start_indices[e.main_col_idx]) * 2ul : 0ul;
    uint height_pair = 0u;
    if (e.main_width > 0u) {
        height_pair = p.column_heights[e.main_col_idx];
    } else if (e.prep_width > 0u) {
        height_pair = p.column_heights[e.prep_col_idx];
    }
    ChipLayoutOut out;
    out.main_ptr = main_ptr;
    out.preprocessed_ptr = prep_ptr;
    out.height = height_pair * 2u;
    out.pad = 0u;
    p.chip_layouts[chip_idx] = out;
}
