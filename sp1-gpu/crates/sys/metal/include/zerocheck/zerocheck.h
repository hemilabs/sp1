// Shared MSL definitions of the DAG-native zerocheck (docs/metal-port/PLAN.md section 6, W2 rows
// I3a and I3b). Item I3a writes this header; I3b's interpreter kernels include it.
//
// Ported from the CUDA headers (no PTX path; HIP and SYCL compile the same `.cuh`):
// - `sys/include/zerocheck/sequential.cuh:12-136`  DagInstr, DAG_FLAG_*, LEAF_SOURCE_*, LeafRef,
//   BcOp, ChunkStatic, ChipLayout, BlockDispatch (the AssertCursor lambda walk is written out
//   inline by each interpreter; see pad_adj in zerocheck_aux.metal);
// - `sys/include/zerocheck/sequential.cuh:147-161` interp_load_pair;
// - `sys/include/zerocheck/bivariate.cuh`          BIVARIATE_*, BivariateNode, bivariate_node,
//   mul_small_pow2, bivariate_interp, interp_load_quad;
// - `sys/include/zerocheck/geq_corrections.cuh`    VirtualGeqState;
// - `sys/include/zerocheck/gkr_sweep.cuh`          ChipGkrInfo, GKR_SWEEP_BLOCK_SIZE,
//   GKR_CORNER_NARROW_MAX;
// - `sys/include/zerocheck/column_tile.cuh`        ColumnTermEntry, COEFF_*;
// - `sys/include/sum_and_reduce/reduce.cuh:19-65`  partialBlockReduce (as zc_block_reduce).
//
// Layouts. Every struct here is read from buffers the Rust side fills from `#[repr(C)]` structs
// (`zerocheck/src/prover.rs` *C structs, `air/src/ir/bytecode.rs`). Device pointers are 8-byte
// `gpuAddress` values (PLAN 3.3), and MSL gives each struct CUDA's size and offsets; the
// `zerocheck_layout_probe` kernel (zerocheck_aux.metal) reports them to Rust, where
// `zerocheck/tests/ffi_layout.rs` compares them against the Rust structs, and the static_asserts
// below pin the sizes at compile time.
//
// Reductions. Every reduction here adds field elements, which is exact, commutative and
// associative, so the result does not depend on the reduction tree (PLAN 4.13); the tree is still
// CUDA's (an xor butterfly over each 32-lane SIMD-group, then CUDA's fixed tree with the
// non-power-of-two tail fold). compat.h's generic `cg::reduce` is not used (E-W1b-7: it fails G-IR
// with the extension field); `zc_simd_sum` is K1's unrolled form (reduce.metal).
#pragma once

#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

namespace zc {

using felt_t = kb31_t;
using ext_t = kb31_extension_t;

// ---------------------------------------------------------------------------------------------
// Bytecode (sequential.cuh:12-56; must match sp1-gpu-air/src/ir/bytecode.rs)
// ---------------------------------------------------------------------------------------------

struct DagInstr {
    uchar opcode;
    uchar _pad;  // forwarding flags (DAG_FLAG_*); pad_adj ignores them
    ushort out;
    ushort a;
    ushort b;
};
static_assert(sizeof(DagInstr) == 8, "DagInstr is 8 bytes (sequential.cuh)");

constant constexpr uchar DAG_FLAG_A_PREV = 1;
constant constexpr uchar DAG_FLAG_B_PREV = 2;
constant constexpr uchar DAG_FLAG_NO_STORE = 4;

constant constexpr uchar LEAF_SOURCE_PREPROCESSED_LOCAL = 2;
constant constexpr uchar LEAF_SOURCE_MAIN_LOCAL = 4;

struct LeafRef {
    uchar source;  // LEAF_SOURCE_PREPROCESSED_LOCAL / LEAF_SOURCE_MAIN_LOCAL
    uchar _pad;
    uint col;
};
static_assert(sizeof(LeafRef) == 8, "LeafRef is 8 bytes (sequential.cuh)");

enum BcOp : uchar {
    BC_LOAD_LEAF = 0,
    BC_LOAD_CONST = 1,
    BC_LOAD_PUBLIC = 2,
    BC_ADD_F = 3,
    BC_SUB_F = 4,
    BC_MUL_F = 5,
    BC_NEG_F = 6,
    BC_MUL_CONST = 7,  // rhs is consts[instr.b], not a register
};

// Shard-static per-chunk descriptor (`ChunkStaticC` in zerocheck/src/prover.rs). The pointers
// are gpuAddresses of allocator buffers (resident through the queue's residency set, H1e).
struct ChunkStatic {
    const device DagInstr* instrs;           // 0
    const device LeafRef* leaves;            // 8
    const device felt_t* consts;             // 16 (CUDA: `const void*`, cast to felt_t*)
    const device uint* publics;              // 24
    const device ushort* assert_pos;         // 32: defining instr per assert, ascending
    const device uint* assert_alphas;        // 40
    uint n_instrs;                           // 48
    uint n_asserts;                          // 52
    uint chip_idx;                           // 56
    uint gkr_main_width;                     // 60
    uint gkr_prep_width;                     // 64
    uint chip_alpha_offset;                  // 68
    const device uint2* coop_code;           // 72
    const device ushort* coop_level_starts;  // 80: coop_n_levels + 1 entries
    const device ushort* coop_assert_slots;  // 88: n_asserts entries
    uint coop_n_levels;                      // 96
    uint coop_n_phys;                        // 100
    // CUDA's `const ChunkStatic* inf`: the top-degree ("point at infinity") variant of this chunk,
    // or null (hemilabs/sp1 #22, `SP1_GPU_ZC_INF`). Never read on Metal: the Rust side keeps that
    // mode off there (`zc_inf_mode`, PARITY), so every descriptor the Metal kernels see has it
    // null. Present for the layout only (the descriptors are an array: its stride is CUDA's 112
    // bytes). A plain word, not a pointer to ChunkStatic: a self-referential struct gets a named
    // LLVM type per translation unit, which the G-LIB same-body check would read as different
    // kernels.
    ulong inf;                               // 104
};
static_assert(sizeof(ChunkStatic) == 112, "ChunkStatic is 112 bytes (sequential.cuh)");

// Per-round per-chip trace offsets (element indices into the trace buffer, not pointers) and
// height (`ChipLayoutC`).
struct ChipLayout {
    ulong main_ptr;
    ulong preprocessed_ptr;
    uint height;
    uint _pad;
};
static_assert(sizeof(ChipLayout) == 24, "ChipLayout is 24 bytes (sequential.cuh)");

// Per-block dispatch entry (`BlockDispatchC`).
struct BlockDispatch {
    uint chunk_id;
    uint row_offset;
    uint n_rows;
};
static_assert(sizeof(BlockDispatch) == 12, "BlockDispatch is 12 bytes (sequential.cuh)");

// ---------------------------------------------------------------------------------------------
// Per-chip state of the aux kernels
// ---------------------------------------------------------------------------------------------

// VirtualGeq state per chip (geq_corrections.cuh; `VirtualGeqStateC`).
struct VirtualGeqState {
    uint threshold;         // 0
    uint num_vars;          // 4
    ext_t geq_coefficient;  // 8
    ext_t eq_coefficient;   // 24
};
static_assert(sizeof(VirtualGeqState) == 40, "VirtualGeqState is 40 bytes (geq_corrections.cuh)");

// Per-chip GKR widths (gkr_sweep.cuh; `ChipGkrInfoC`).
struct ChipGkrInfo {
    uint main_width;
    uint prep_width;
};

constant constexpr uint GKR_SWEEP_BLOCK_SIZE = 256;
constant constexpr uint GKR_SWEEP_WARPS_PER_BLOCK = GKR_SWEEP_BLOCK_SIZE / SP1_WARP_SIZE;
// Must match `GKR_CORNER_NARROW_MAX` in zerocheck/src/prover.rs.
constant constexpr uint GKR_CORNER_NARROW_MAX = 256;

// ColumnTile term (column_tile.cuh; `ColumnTermEntry` in air/src/ir/column_tile_bytecode.rs).
struct ColumnTermEntry {
    uint leaf_idx;
    uint coeff_kind;  // bits 30..0: kind; bit 31: negate flag
    uint coeff_idx;
    uint alpha_idx;
};
static_assert(sizeof(ColumnTermEntry) == 16, "ColumnTermEntry is 16 bytes (column_tile.cuh)");

constant constexpr uint COEFF_KIND_CONST = 0;
constant constexpr uint COEFF_KIND_PUBLIC = 1;
constant constexpr uint COEFF_KIND_MASK = 0x7FFFFFFFu;
constant constexpr uint COEFF_NEGATE_BIT = 0x80000000u;

// ---------------------------------------------------------------------------------------------
// Trace interpolation (sequential.cuh:147-161)
// ---------------------------------------------------------------------------------------------

// One column's row pair (2 row, 2 row + 1), interpolated at eval point e in {0, 1, 2} (nodes
// {0, 2, 4}) by diff doubling. `base` is the chip's element offset (ChipLayout::*_ptr). The column
// stride is 64-bit, as CUDA's; `row_idx << 1` is 32-bit, as CUDA's.
template <typename K>
SP1_FN K interp_load_pair(const device K* trace_data, ulong base, uint col, uint height,
                          uint row_idx, int e) {
    const ulong col_off = ulong(col) * ulong(height);
    const K z = trace_data[base + col_off + ulong(row_idx << 1)];
    if (e == 0) {
        return z;
    }
    const K o = trace_data[base + col_off + ulong(row_idx << 1 | 1)];
    const K diff = o - z;
    const K d2 = diff + diff;
    return (e == 1) ? (z + d2) : (z + d2 + d2);
}

// ---------------------------------------------------------------------------------------------
// Bivariate (fused first-two-rounds) helpers (bivariate.cuh)
// ---------------------------------------------------------------------------------------------

constant constexpr int BIVARIATE_NUM_NODES = 12;
constant constexpr int BIVARIATE_NUM_CORNERS = 4;

struct BivariateNode {
    uint cx;
    uint cy;
    uint cxy;
};

// Node table; must match `sp1_hypercube::prover::ZEROCHECK_CONSTRAINT_NODES`:
//   [(0,2),(0,4),(1,2),(1,4),(2,0),(2,1),(2,2),(2,4),(4,0),(4,1),(4,2),(4,4)]
SP1_FN BivariateNode bivariate_node(int e) {
    switch (e) {
    case 0:
        return {0u, 2u, 0u};
    case 1:
        return {0u, 4u, 0u};
    case 2:
        return {1u, 2u, 2u};
    case 3:
        return {1u, 4u, 4u};
    case 4:
        return {2u, 0u, 0u};
    case 5:
        return {2u, 1u, 2u};
    case 6:
        return {2u, 2u, 4u};
    case 7:
        return {2u, 4u, 8u};
    case 8:
        return {4u, 0u, 0u};
    case 9:
        return {4u, 1u, 4u};
    case 10:
        return {4u, 2u, 8u};
    default:
        return {4u, 4u, 16u};
    }
}

// v * c for c in {0, 1, 2, 4, 8, 16} by doublings (CUDA's default arm is 16).
template <typename K>
SP1_FN K mul_small_pow2(K v, uint c) {
    switch (c) {
    case 0:
        return K::zero();
    case 1:
        return v;
    case 2:
        return v + v;
    case 4: {
        const K d = v + v;
        return d + d;
    }
    case 8: {
        const K d = v + v;
        const K q = d + d;
        return q + q;
    }
    default: {  // 16
        const K d = v + v;
        const K q = d + d;
        const K o = q + q;
        return o + o;
    }
    }
}

// r00 + x (r10 - r00) + y (r01 - r00) + xy (r11 - r10 - r01 + r00).
template <typename K>
SP1_FN K bivariate_interp(K r00, K r01, K r10, K r11, BivariateNode nd) {
    const K dy = r01 - r00;
    const K dx = r10 - r00;
    const K dxy = (r11 - r10) - dy;
    return r00 + mul_small_pow2(dx, nd.cx) + mul_small_pow2(dy, nd.cy) +
           mul_small_pow2(dxy, nd.cxy);
}

// One column's row quadruple 4 quad .. 4 quad + 3 at node `nd`; rows 2 and 3 are zero unless
// `full_quad`.
template <typename K>
SP1_FN K interp_load_quad(const device K* trace_data, ulong base, uint col, uint height,
                          uint quad_idx, bool full_quad, BivariateNode nd) {
    const ulong col_off = ulong(col) * ulong(height);
    const ulong quad_base = base + col_off + (ulong(quad_idx) << 2);
    const K r00 = trace_data[quad_base];
    const K r01 = trace_data[quad_base + 1];
    K r10 = K::zero();
    K r11 = K::zero();
    if (full_quad) {
        r10 = trace_data[quad_base + 2];
        r11 = trace_data[quad_base + 3];
    }
    return bivariate_interp(r00, r01, r10, r11, nd);
}

// ---------------------------------------------------------------------------------------------
// SIMD-group and block reductions (reduce.cuh:19-65; K1's reduce.metal form)
// ---------------------------------------------------------------------------------------------

SP1_FN felt_t zc_simd_xor(felt_t v, ushort mask) {
    return felt_t(metal::simd_shuffle_xor(v.val, mask));
}

SP1_FN ext_t zc_simd_xor(ext_t v, ushort mask) {
    return ext_t(felt_t(metal::simd_shuffle_xor(v.value[0].val, mask)),
                 felt_t(metal::simd_shuffle_xor(v.value[1].val, mask)),
                 felt_t(metal::simd_shuffle_xor(v.value[2].val, mask)),
                 felt_t(metal::simd_shuffle_xor(v.value[3].val, mask)));
}

// The sum over the 32 lanes of the SIMD-group, in every lane (CUDA's `cg::reduce(tile32, v,
// plus)`). Every lane of the SIMD-group must call it.
template <typename F>
SP1_FN F zc_simd_sum(F v) {
    const F s16 = v + zc_simd_xor(v, 16);
    const F s8 = s16 + zc_simd_xor(s16, 8);
    const F s4 = s8 + zc_simd_xor(s8, 4);
    const F s2 = s4 + zc_simd_xor(s4, 2);
    return s2 + zc_simd_xor(s2, 1);
}

// CUDA's partialBlockReduce: the block's sum of `val`, valid in rank 0 (the value in other ranks
// is shared[0] read without a barrier, as on CUDA). `shared` holds block_size / 32 elements; the
// block is a whole number of SIMD-groups (`simd32` kernels). Back-to-back calls need a barrier in
// between, as on CUDA.
template <typename F>
SP1_FN F zc_block_reduce(uint rank, uint block_size, F val, threadgroup F* shared) {
    const F warp_sum = zc_simd_sum(val);
    if ((rank & 31u) == 0) {
        shared[rank / 32u] = warp_sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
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
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    // @sp1-loop: fixed tree in threadgroup memory; the trip count depends on the block size only
    for (int stride = pow2 / 2; stride > 0; stride /= 2) {
        if (r < stride) {
            const F a = shared[r];
            const F b = shared[r + stride];
            shared[r] = a + b;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    return shared[0];
}

}  // namespace zc
