// Zerocheck auxiliary kernels of the Metal backend (docs/metal-port/PLAN.md section 6, W2 row
// I3a: "pad/adj, geq corrections, gkr sweep, aggregate, jagged MLE"; jagged MLE is in
// jagged_mle.metal).
//
// Ported from the CUDA sources (no PTX path; HIP and SYCL compile the same code, and where SYCL
// differs the CUDA/HIP form is kept):
// - `sys/lib/zerocheck/aggregate.cu:12-73`        zerocheck_aggregate_partials{,_strided} (2);
// - `sys/lib/zerocheck/geq_corrections.cu:28-224` zerocheck_fix_geq_state,
//   zerocheck_geq_corrections{,_bivariate} (3);
// - `sys/lib/zerocheck/gkr_sweep.cu:17-270`       zerocheck_gkr_sweep<felt|ext>,
//   zerocheck_gkr_corner_sweep<felt> (3);
// - `sys/lib/zerocheck/pad_adj.cu:15-159`         zerocheck_pad_adj<32..1024> (6) and
//   zerocheck_pad_adj_coop (1; the CUDA/HIP warp reduce, not SYCL's two-sub-group block reduce);
// - `sys/lib/zerocheck/column_tile.cu:24-133`     zerocheck_column_tile<felt|ext> (2);
// - `sys/lib/zerocheck/layout_check.cu`           as the `zerocheck_layout_probe` kernel (no
//   getter; `sys/src/metal/layout_probes.rs` runs it once and serves the 7 FFI probes).
//
// Parameters: one `constant P& p [[buffer(0)]]` per kernel in CUDA's argument order (the H1c
// packer lays the arguments out with C alignment, which these structs reproduce).
//
// Determinism (PLAN 4.13): every output is a sum of field products formed by one thread in a
// fixed order plus a fixed-tree block reduction of field additions (exact and order-independent),
// so the results are bit-identical to CUDA's and do not depend on scheduling. No atomics except
// the fault word.
//
// Faults (PLAN 4.11, E-W1-11). CUDA's `__trap()` sites (fix_geq_state on an exhausted state,
// pad_adj on an unknown opcode) raise FAULT_TRAP and the thread stops; the request then fails
// naming the kernel. pad_adj also checks every register operand against its tier (FAULT_INDEX;
// CUDA reads its private array out of bounds instead). The SIMD-group kernels (`simd32`) assume
// 1-D blocks; gkr sweeps raise FAULT_SHAPE unless the block is GKR_SWEEP_BLOCK_SIZE (their wide
// paths count warps per block from it, as CUDA does), pad_adj_coop unless it is one SIMD-group.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "zerocheck/zerocheck.h"

using namespace metal;
using namespace zc;

// ---------------------------------------------------------------------------------------------
// Aggregation of per-block partials (aggregate.cu)
// ---------------------------------------------------------------------------------------------

struct AggregateParams {
    const device ext_t* partials;
    uint total_slots;
    device ext_t* totals;  // 3 outputs
};

// @sp1-kernel zerocheck_aggregate_partials_kernel args=ptr,u32,ptr simd32
kernel void zerocheck_aggregate_partials_kernel(constant AggregateParams& p [[buffer(0)]],
                                         SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const uint n_triples = p.total_slots / 3u;
    ext_t acc0 = ext_t::zero();
    ext_t acc1 = ext_t::zero();
    ext_t acc2 = ext_t::zero();
    // @sp1-loop: block-stride accumulation into three by-value field elements, no call
    for (uint b = threadIdx.x; b < n_triples; b += blockDim.x) {
        acc0 += p.partials[b * 3u + 0u];
        acc1 += p.partials[b * 3u + 1u];
        acc2 += p.partials[b * 3u + 2u];
    }
    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t t0 = zc_block_reduce(sp1_thread_rank, block_size, acc0, shared);
    __syncthreads();
    const ext_t t1 = zc_block_reduce(sp1_thread_rank, block_size, acc1, shared);
    __syncthreads();
    const ext_t t2 = zc_block_reduce(sp1_thread_rank, block_size, acc2, shared);
    if (sp1_thread_rank == 0) {
        p.totals[0] = t0;
        p.totals[1] = t1;
        p.totals[2] = t2;
    }
}


struct AggregateStridedParams {
    const device ext_t* partials;
    uint total_slots;
    uint stride;
    device ext_t* totals;  // `stride` outputs
};

// Block e sums slot e of every group of `stride` slots; launched with gridDim.x == stride.
// @sp1-kernel zerocheck_aggregate_partials_strided_kernel args=ptr,u32,u32,ptr simd32
kernel void zerocheck_aggregate_partials_strided_kernel(constant AggregateStridedParams& p [[buffer(0)]],
                                                 SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const uint e = blockIdx.x;
    const uint n_groups = p.total_slots / p.stride;
    ext_t acc = ext_t::zero();
    // @sp1-loop: block-stride accumulation into one by-value field element, no call
    for (uint b = threadIdx.x; b < n_groups; b += blockDim.x) {
        acc += p.partials[b * p.stride + e];
    }
    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t total = zc_block_reduce(sp1_thread_rank, block_size, acc, shared);
    if (sp1_thread_rank == 0) {
        p.totals[e] = total;
    }
}

// ---------------------------------------------------------------------------------------------
// VirtualGeq state and geq corrections (geq_corrections.cu)
// ---------------------------------------------------------------------------------------------

struct FixGeqStateParams {
    device VirtualGeqState* state;
    uint n_chips;
    ext_t alpha;
};

// `VirtualGeq::fix_last_variable(alpha)` per chip, in place; one thread per chip.
// @sp1-kernel zerocheck_fix_geq_state_kernel args=ptr,u32,ext
kernel void zerocheck_fix_geq_state_kernel(constant FixGeqStateParams& p [[buffer(0)]], SP1_FAULT_ARG,
                                    SP1_GRID_INDEX_ARGS) {
    const uint chip_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (chip_idx >= p.n_chips) {
        return;
    }
    const VirtualGeqState s = p.state[chip_idx];
    // CUDA traps on an exhausted state (the host `fix_last_variable` panics on num_vars == 0).
    if (s.num_vars == 0u) {
        SP1_TRAP(SP1_FAULT);
        return;
    }
    const ext_t alpha = p.alpha;
    const uint new_threshold = s.threshold >> 1;
    ext_t new_eq;
    if ((s.threshold & 1u) == 0u) {
        new_eq = (ext_t::one() - alpha) * s.eq_coefficient;
    } else {
        new_eq = alpha * (s.eq_coefficient + s.geq_coefficient) - s.geq_coefficient;
    }
    p.state[chip_idx].threshold = new_threshold;
    p.state[chip_idx].eq_coefficient = new_eq;
    p.state[chip_idx].num_vars = s.num_vars - 1;
}


struct GeqCorrectionsParams {
    const device uint* geq_chip_indices;
    uint n_geq_chips;
    const device VirtualGeqState* geq_state;
    const device ext_t* chip_pad_adj;
    const device ext_t* powers_of_lambda;
    const device ChipLayout* chip_layouts;
    const device ext_t* partial_lagrange;
    uint rest_point_dim;
    device ext_t* partials;
};

// The geq indicator's contribution at one index: 0 below the threshold, geq + eq at it, geq above.
SP1_FN ext_t geq_weight(uint idx, thread const VirtualGeqState& s, ext_t lagr) {
    if (idx > s.threshold) {
        return lagr * s.geq_coefficient;
    }
    if (idx == s.threshold) {
        return lagr * (s.geq_coefficient + s.eq_coefficient);
    }
    return ext_t::zero();
}

// One block per geq chip (grid == n_geq_chips, as the launcher sizes it): 3 partials per chip,
// `-lambda pad_adj S(e)` for the nodes {0, 2, 4}.
// @sp1-kernel zerocheck_geq_corrections_kernel args=ptr,u32,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
kernel void zerocheck_geq_corrections_kernel(constant GeqCorrectionsParams& p [[buffer(0)]], SP1_SMEM_ARG,
                                      SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const uint out_idx = blockIdx.x;
    const uint chip_idx = p.geq_chip_indices[out_idx];
    const VirtualGeqState s = p.geq_state[chip_idx];
    const ext_t pad_adj = p.chip_pad_adj[chip_idx];
    const ext_t lambda = p.powers_of_lambda[chip_idx];
    const ChipLayout lay = p.chip_layouts[chip_idx];

    const uint row_limit = 1u << p.rest_point_dim;
    const uint chip_row_count = lay.height / 2u;
    const uint in_limit = chip_row_count < row_limit ? chip_row_count : row_limit;

    ext_t thread_z = ext_t::zero();
    ext_t thread_o = ext_t::zero();
    // @sp1-loop: block-stride accumulation into two by-value field elements; inlined helper only
    for (uint row_idx = threadIdx.x; row_idx < in_limit; row_idx += blockDim.x) {
        const ext_t lagr = p.partial_lagrange[row_idx];
        const uint z_idx = row_idx << 1;
        const uint o_idx = z_idx | 1u;
        thread_z += geq_weight(z_idx, s, lagr);
        thread_o += geq_weight(o_idx, s, lagr);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t a_z = zc_block_reduce(sp1_thread_rank, block_size, thread_z, shared);
    __syncthreads();
    const ext_t a_o = zc_block_reduce(sp1_thread_rank, block_size, thread_o, shared);

    if (sp1_thread_rank == 0) {
        const ext_t diff = a_o - a_z;
        const ext_t d2 = diff + diff;
        const ext_t s0 = a_z;
        const ext_t s1 = a_z + d2;
        const ext_t s2 = a_z + d2 + d2;
        const ext_t coeff = lambda * pad_adj;
        const uint base = out_idx * 3u;
        p.partials[base + 0u] = ext_t::zero() - coeff * s0;
        p.partials[base + 1u] = ext_t::zero() - coeff * s1;
        p.partials[base + 2u] = ext_t::zero() - coeff * s2;
    }
}


// The bivariate (fused first-two-rounds) form: the four corner sums of the quadruples, extended
// bilinearly to the 12 non-boolean nodes; 12 partials per chip.
// @sp1-kernel zerocheck_geq_corrections_bivariate_kernel args=ptr,u32,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
kernel void zerocheck_geq_corrections_bivariate_kernel(constant GeqCorrectionsParams& p [[buffer(0)]],
                                                SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const uint out_idx = blockIdx.x;
    const uint chip_idx = p.geq_chip_indices[out_idx];
    const VirtualGeqState s = p.geq_state[chip_idx];
    const ext_t pad_adj = p.chip_pad_adj[chip_idx];
    const ext_t lambda = p.powers_of_lambda[chip_idx];
    const ChipLayout lay = p.chip_layouts[chip_idx];

    const uint quad_limit = 1u << p.rest_point_dim;
    const uint chip_quad_count = (lay.height + 3u) / 4u;
    const uint in_limit = chip_quad_count < quad_limit ? chip_quad_count : quad_limit;

    ext_t t00 = ext_t::zero();
    ext_t t01 = ext_t::zero();
    ext_t t10 = ext_t::zero();
    ext_t t11 = ext_t::zero();
    // @sp1-loop: block-stride accumulation into four by-value field elements; inlined helper only
    for (uint quad_idx = threadIdx.x; quad_idx < in_limit; quad_idx += blockDim.x) {
        const ext_t lagr = p.partial_lagrange[quad_idx];
        const uint base_idx = quad_idx << 2;
        t00 += geq_weight(base_idx | 0u, s, lagr);
        t01 += geq_weight(base_idx | 1u, s, lagr);
        t10 += geq_weight(base_idx | 2u, s, lagr);
        t11 += geq_weight(base_idx | 3u, s, lagr);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t a00 = zc_block_reduce(sp1_thread_rank, block_size, t00, shared);
    __syncthreads();
    const ext_t a01 = zc_block_reduce(sp1_thread_rank, block_size, t01, shared);
    __syncthreads();
    const ext_t a10 = zc_block_reduce(sp1_thread_rank, block_size, t10, shared);
    __syncthreads();
    const ext_t a11 = zc_block_reduce(sp1_thread_rank, block_size, t11, shared);

    if (sp1_thread_rank == 0) {
        const ext_t coeff = lambda * pad_adj;
        const ext_t ax = a10 - a00;
        const ext_t ay = a01 - a00;
        const ext_t axy = (a11 - a10) - ay;
        const uint base = out_idx * uint(BIVARIATE_NUM_NODES);
        // @sp1-loop: 12 node stores from by-value scalars; inlined helpers only, no private array
        for (int e = 0; e < BIVARIATE_NUM_NODES; e++) {
            const BivariateNode nd = bivariate_node(e);
            const ext_t sv = a00 + mul_small_pow2(ax, nd.cx) + mul_small_pow2(ay, nd.cy) +
                             mul_small_pow2(axy, nd.cxy);
            p.partials[base + uint(e)] = ext_t::zero() - coeff * sv;
        }
    }
}


// ---------------------------------------------------------------------------------------------
// GKR column sweeps (gkr_sweep.cu)
// ---------------------------------------------------------------------------------------------

template <typename K>
struct GkrSweepParams {
    const device BlockDispatch* dispatch;
    const device ChipLayout* chip_layouts;
    const device ChipGkrInfo* chip_gkr;
    const device K* trace_data;
    const device ext_t* gkr_powers;
    const device ext_t* partial_lagrange;
    const device ext_t* powers_of_lambda;
    uint rest_point_dim;
    device ext_t* partials;
};

// One block per (chip, row tile) and eval point e = blockIdx.z: partials[3 block + e] =
// lambda sum_row eq[row] sum_col gkr_powers[col] trace[col, row, e]. Narrow chips (total width at
// most 32) take thread-per-row, wider ones warp-per-row with lane-strided columns.
template <typename K>
kernel void zerocheck_gkr_sweep(constant GkrSweepParams<K>& p [[buffer(0)]], SP1_SMEM_ARG,
                                SP1_FAULT_ARG, SP1_KERNEL_INDEX_ARGS) {
    // Uniform per launch: every thread returns or none does.
    if (!SP1_FAULT.check(blockDim.x == GKR_SWEEP_BLOCK_SIZE && blockDim.y == 1 && blockDim.z == 1,
                         sp1::FAULT_SHAPE)) {
        return;
    }
    const BlockDispatch disp = p.dispatch[blockIdx.x];
    const uint chip_idx = disp.chunk_id;
    const ChipLayout lay = p.chip_layouts[chip_idx];
    const ChipGkrInfo gkr = p.chip_gkr[chip_idx];

    const int e = int(blockIdx.z);
    const uint row_limit = 1u << p.rest_point_dim;
    const uint row_end = disp.row_offset + disp.n_rows;
    const ext_t lambda = p.powers_of_lambda[chip_idx];

    const uint total_width = gkr.main_width + gkr.prep_width;
    ext_t thread_acc = ext_t::zero();
    if (total_width <= uint(SP1_WARP_SIZE)) {
        // Narrow path: thread-per-row, columns in the inner loop.
        // @sp1-loop: block-stride over rows; by-value accumulators, inlined helpers only
        for (uint row_idx = disp.row_offset + threadIdx.x; row_idx < row_end;
             row_idx += blockDim.x) {
            ext_t acc = ext_t::zero();
            // @sp1-loop: columns of the main trace, by-value accumulator, inlined helper only
            for (uint i = 0; i < gkr.main_width; i++) {
                const K v = interp_load_pair(p.trace_data, lay.main_ptr, i, lay.height, row_idx, e);
                acc += p.gkr_powers[i] * v;
            }
            // @sp1-loop: columns of the preprocessed trace, by-value accumulator, inlined helper
            for (uint i = 0; i < gkr.prep_width; i++) {
                const K v = interp_load_pair(p.trace_data, lay.preprocessed_ptr, i, lay.height,
                                             row_idx, e);
                acc += p.gkr_powers[gkr.main_width + i] * v;
            }
            if (row_idx < row_limit) {
                const ext_t eq = p.partial_lagrange[row_idx];
                thread_acc += acc * eq;
            }
        }
    } else {
        // Wide path: warp-per-row, lane-strided columns, a SIMD-group sum per row. The row loop
        // is uniform per SIMD-group, so every lane reaches each SIMD-group sum.
        const uint warp_id = threadIdx.x / uint(SP1_WARP_SIZE);
        const uint lane = threadIdx.x % uint(SP1_WARP_SIZE);
        // @sp1-loop: warp-stride over rows; by-value accumulators, inlined helpers only
        for (uint row_idx = disp.row_offset + warp_id; row_idx < row_end;
             row_idx += GKR_SWEEP_WARPS_PER_BLOCK) {
            ext_t lane_sum = ext_t::zero();
            // @sp1-loop: lane-strided main columns, by-value accumulator, inlined helper only
            for (uint col = lane; col < gkr.main_width; col += uint(SP1_WARP_SIZE)) {
                const K v =
                    interp_load_pair(p.trace_data, lay.main_ptr, col, lay.height, row_idx, e);
                lane_sum += p.gkr_powers[col] * v;
            }
            // @sp1-loop: lane-strided preprocessed columns, by-value accumulator, inlined helper
            for (uint col = lane; col < gkr.prep_width; col += uint(SP1_WARP_SIZE)) {
                const K v = interp_load_pair(p.trace_data, lay.preprocessed_ptr, col, lay.height,
                                             row_idx, e);
                lane_sum += p.gkr_powers[gkr.main_width + col] * v;
            }
            const ext_t row_total = zc_simd_sum(lane_sum);
            if (lane == 0 && row_idx < row_limit) {
                const ext_t eq = p.partial_lagrange[row_idx];
                thread_acc += row_total * eq;
            }
        }
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t block_sum = zc_block_reduce(sp1_thread_rank, GKR_SWEEP_BLOCK_SIZE, thread_acc,
                                            shared);
    if (sp1_thread_rank == 0) {
        p.partials[blockIdx.x * 3u + uint(e)] = block_sum * lambda;
    }
}

// @sp1-kernel zerocheck_gkr_sweep_kb_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_gkr_sweep_kb_kernel")]] kernel void zerocheck_gkr_sweep<felt_t>(
    constant GkrSweepParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_gkr_sweep_ext_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_gkr_sweep_ext_kernel")]] kernel void zerocheck_gkr_sweep<ext_t>(
    constant GkrSweepParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);

// The four per-corner sums of a quadruple's GKR batch are four separate ext_t locals passed by
// reference (no aggregate returned by value from a helper: PLAN 4.4, the auto-O0 G-IR tier S).
#define ZC_CORNERS thread ext_t &c0, thread ext_t &c1, thread ext_t &c2, thread ext_t &c3

// corner_accumulate (gkr_sweep.cu:126-139): power * element into the four corner sums of one
// (quad, column), each guarded against the column height.
template <typename K>
SP1_FN void corner_accumulate(const device K* trace_data, ulong base, uint col, uint height,
                              uint quad_idx, ext_t power, ZC_CORNERS) {
    const ulong col_off = ulong(col) * ulong(height);
    const ulong quad_base = base + col_off + (ulong(quad_idx) << 2);
    const uint elem0 = quad_idx << 2;
    if ((elem0 | 0u) < height) {
        c0 += power * trace_data[quad_base + 0];
    }
    if ((elem0 | 1u) < height) {
        c1 += power * trace_data[quad_base + 1];
    }
    if ((elem0 | 2u) < height) {
        c2 += power * trace_data[quad_base + 2];
    }
    if ((elem0 | 3u) < height) {
        c3 += power * trace_data[quad_base + 3];
    }
}

// corner_accumulate_columns (gkr_sweep.cu:144-160): thread-per-quad over `width` consecutive
// columns; only rows 2 and 3 of a chip's last quadruple can be missing (`full_quad`).
template <typename K>
SP1_FN void corner_accumulate_columns(const device K* trace_data, ulong base, uint width,
                                      uint height, uint quad_idx, bool full_quad,
                                      const device ext_t* gkr_powers, uint power_offset,
                                      ZC_CORNERS) {
    const ulong quad = base + (ulong(quad_idx) << 2);
    // @sp1-loop: columns of one quadruple; four by-reference field elements, no call
    for (uint i = 0; i < width; i++) {
        const ext_t power = gkr_powers[power_offset + i];
        const ulong col = quad + ulong(i) * ulong(height);
        c0 += power * trace_data[col + 0];
        c1 += power * trace_data[col + 1];
        if (full_quad) {
            c2 += power * trace_data[col + 2];
            c3 += power * trace_data[col + 3];
        }
    }
}

// The GKR batch at the four boolean grid corners of the fused first-two-rounds (round 0 only, so
// base-field trace): one block per (chip, quad tile), output stride 4.
template <typename K>
kernel void zerocheck_gkr_corner_sweep(constant GkrSweepParams<K>& p [[buffer(0)]], SP1_SMEM_ARG,
                                       SP1_FAULT_ARG, SP1_KERNEL_INDEX_ARGS) {
    if (!SP1_FAULT.check(blockDim.x == GKR_SWEEP_BLOCK_SIZE && blockDim.y == 1 && blockDim.z == 1,
                         sp1::FAULT_SHAPE)) {
        return;
    }
    const BlockDispatch disp = p.dispatch[blockIdx.x];
    const uint chip_idx = disp.chunk_id;
    const ChipLayout lay = p.chip_layouts[chip_idx];
    const ChipGkrInfo gkr = p.chip_gkr[chip_idx];

    const uint quad_limit = 1u << p.rest_point_dim;
    const uint quad_end = disp.row_offset + disp.n_rows;
    const ext_t lambda = p.powers_of_lambda[chip_idx];

    const uint total_width = gkr.main_width + gkr.prep_width;
    ext_t t0 = ext_t::zero();
    ext_t t1 = ext_t::zero();
    ext_t t2 = ext_t::zero();
    ext_t t3 = ext_t::zero();
    if (total_width <= GKR_CORNER_NARROW_MAX) {
        // @sp1-loop: block-stride over quadruples; by-value field elements, inlined helpers
        for (uint quad_idx = disp.row_offset + threadIdx.x; quad_idx < quad_end;
             quad_idx += blockDim.x) {
            if (quad_idx >= quad_limit) {
                continue;
            }
            const bool full_quad = ((quad_idx << 2) | 3u) < lay.height;
            ext_t a0 = ext_t::zero();
            ext_t a1 = ext_t::zero();
            ext_t a2 = ext_t::zero();
            ext_t a3 = ext_t::zero();
            corner_accumulate_columns(p.trace_data, lay.main_ptr, gkr.main_width, lay.height,
                                      quad_idx, full_quad, p.gkr_powers, 0, a0, a1, a2, a3);
            corner_accumulate_columns(p.trace_data, lay.preprocessed_ptr, gkr.prep_width,
                                      lay.height, quad_idx, full_quad, p.gkr_powers,
                                      gkr.main_width, a0, a1, a2, a3);
            const ext_t w = p.partial_lagrange[quad_idx] * lambda;
            t0 += a0 * w;
            t1 += a1 * w;
            t2 += a2 * w;
            t3 += a3 * w;
        }
    } else {
        // Warp-per-quad; the quad loop (and its `continue`) is uniform per SIMD-group.
        const uint warp_id = threadIdx.x / uint(SP1_WARP_SIZE);
        const uint lane = threadIdx.x % uint(SP1_WARP_SIZE);
        // @sp1-loop: warp-stride over quadruples; by-value field elements, inlined helpers
        for (uint quad_idx = disp.row_offset + warp_id; quad_idx < quad_end;
             quad_idx += GKR_SWEEP_WARPS_PER_BLOCK) {
            if (quad_idx >= quad_limit) {
                continue;
            }
            ext_t l0 = ext_t::zero();
            ext_t l1 = ext_t::zero();
            ext_t l2 = ext_t::zero();
            ext_t l3 = ext_t::zero();
            // @sp1-loop: lane-strided main columns; by-reference field elements, inlined helper
            for (uint col = lane; col < gkr.main_width; col += uint(SP1_WARP_SIZE)) {
                const ext_t power = p.gkr_powers[col];
                corner_accumulate(p.trace_data, lay.main_ptr, col, lay.height, quad_idx, power,
                                  l0, l1, l2, l3);
            }
            // @sp1-loop: lane-strided preprocessed columns; by-reference field elements, inlined helper
            for (uint col = lane; col < gkr.prep_width; col += uint(SP1_WARP_SIZE)) {
                const ext_t power = p.gkr_powers[gkr.main_width + col];
                corner_accumulate(p.trace_data, lay.preprocessed_ptr, col, lay.height, quad_idx,
                                  power, l0, l1, l2, l3);
            }
            const ext_t w = p.partial_lagrange[quad_idx] * lambda;
            const ext_t r0 = zc_simd_sum(l0);
            const ext_t r1 = zc_simd_sum(l1);
            const ext_t r2 = zc_simd_sum(l2);
            const ext_t r3 = zc_simd_sum(l3);
            if (lane == 0) {
                t0 += r0 * w;
                t1 += r1 * w;
                t2 += r2 * w;
                t3 += r3 * w;
            }
        }
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const uint out = blockIdx.x * uint(BIVARIATE_NUM_CORNERS);
    const ext_t s0 = zc_block_reduce(sp1_thread_rank, GKR_SWEEP_BLOCK_SIZE, t0, shared);
    if (sp1_thread_rank == 0) {
        p.partials[out + 0u] = s0;
    }
    __syncthreads();
    const ext_t s1 = zc_block_reduce(sp1_thread_rank, GKR_SWEEP_BLOCK_SIZE, t1, shared);
    if (sp1_thread_rank == 0) {
        p.partials[out + 1u] = s1;
    }
    __syncthreads();
    const ext_t s2 = zc_block_reduce(sp1_thread_rank, GKR_SWEEP_BLOCK_SIZE, t2, shared);
    if (sp1_thread_rank == 0) {
        p.partials[out + 2u] = s2;
    }
    __syncthreads();
    const ext_t s3 = zc_block_reduce(sp1_thread_rank, GKR_SWEEP_BLOCK_SIZE, t3, shared);
    if (sp1_thread_rank == 0) {
        p.partials[out + 3u] = s3;
    }
}

// @sp1-kernel zerocheck_gkr_corner_sweep_kb_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_gkr_corner_sweep_kb_kernel")]] kernel void
zerocheck_gkr_corner_sweep<felt_t>(constant GkrSweepParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG,
                                   SP1_FAULT_ARG, SP1_KERNEL_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// ColumnTile lowering (column_tile.cu)
// ---------------------------------------------------------------------------------------------

template <typename K>
struct ColumnTileParams {
    const device ColumnTermEntry* terms;
    uint n_terms;
    const device LeafRef* leaves;
    const device felt_t* consts;
    const device uint* publics;
    const device K* trace_data;
    const device ChipLayout* chip_layouts;
    const device felt_t* public_values;
    const device ext_t* powers_of_alpha;
    const device ext_t* partial_lagrange;
    const device ext_t* powers_of_lambda;
    uint chip_idx;
    uint rest_point_dim;
    uint row_start;
    uint row_count;
    device ext_t* partials;
};

// One lane per (term, row): alpha^term coeff interp(leaf, row, e) eq[row] lambda for e in
// {0, 2, 4}, block-reduced into 3 partials per block.
template <typename K>
kernel void zerocheck_column_tile(constant ColumnTileParams<K>& p [[buffer(0)]], SP1_SMEM_ARG,
                                  SP1_KERNEL_INDEX_ARGS) {
    const uint block_size = blockDim.x * blockDim.y * blockDim.z;
    const ChipLayout lay = p.chip_layouts[p.chip_idx];
    const ulong preprocessed_ptr = lay.preprocessed_ptr;
    const ulong main_ptr = lay.main_ptr;
    const uint height = lay.height;
    const ulong row_count = p.row_count;
    const ulong total = ulong(p.n_terms) * row_count;
    const ulong stride = ulong(blockDim.x) * ulong(gridDim.x);
    const ext_t lambda = p.powers_of_lambda[p.chip_idx];
    const uint row_limit = 1u << p.rest_point_dim;

    ext_t acc0 = ext_t::zero();
    ext_t acc1 = ext_t::zero();
    ext_t acc2 = ext_t::zero();
    // @sp1-loop: grid-stride over (term, row); by-value field elements, no call
    for (ulong lane = ulong(blockIdx.x) * blockDim.x + threadIdx.x; lane < total; lane += stride) {
        const uint term_idx = uint(lane / row_count);
        const uint local_row = uint(lane - ulong(term_idx) * row_count);
        const uint row = p.row_start + local_row;

        const ColumnTermEntry t = p.terms[term_idx];
        const LeafRef leaf = p.leaves[t.leaf_idx];
        const ulong base = (leaf.source == LEAF_SOURCE_MAIN_LOCAL) ? main_ptr : preprocessed_ptr;
        const ulong col_off = ulong(leaf.col) * ulong(height);
        const K z = p.trace_data[base + col_off + ulong(row << 1)];
        const K o = p.trace_data[base + col_off + ulong(row << 1 | 1)];
        const K diff = o - z;
        const K d2 = diff + diff;

        const ext_t alpha = p.powers_of_alpha[t.alpha_idx];
        const K v0 = z;
        const K v1 = z + d2;
        const K v2 = z + d2 + d2;

        const uint kind = t.coeff_kind & COEFF_KIND_MASK;
        const bool negate = (t.coeff_kind & COEFF_NEGATE_BIT) != 0u;
        felt_t coeff;
        if (kind == COEFF_KIND_CONST) {
            coeff = p.consts[t.coeff_idx];
        } else {
            const uint pv_idx = p.publics[t.coeff_idx];
            coeff = p.public_values[pv_idx];
        }
        if (negate) {
            coeff = felt_t::zero() - coeff;
        }
        const ext_t a0 = alpha * (coeff * v0);
        const ext_t a1 = alpha * (coeff * v1);
        const ext_t a2 = alpha * (coeff * v2);

        if (row < row_limit) {
            const ext_t eq = p.partial_lagrange[row];
            const ext_t w = eq * lambda;
            acc0 += a0 * w;
            acc1 += a1 * w;
            acc2 += a2 * w;
        }
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t s0 = zc_block_reduce(sp1_thread_rank, block_size, acc0, shared);
    if (sp1_thread_rank == 0) {
        p.partials[blockIdx.x * 3u + 0u] = s0;
    }
    __syncthreads();
    const ext_t s1 = zc_block_reduce(sp1_thread_rank, block_size, acc1, shared);
    if (sp1_thread_rank == 0) {
        p.partials[blockIdx.x * 3u + 1u] = s1;
    }
    __syncthreads();
    const ext_t s2 = zc_block_reduce(sp1_thread_rank, block_size, acc2, shared);
    if (sp1_thread_rank == 0) {
        p.partials[blockIdx.x * 3u + 2u] = s2;
    }
}

// @sp1-kernel zerocheck_column_tile_kb_kernel args=ptr,u32,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,u32,u32,u32,ptr simd32
template [[host_name("zerocheck_column_tile_kb_kernel")]] kernel void
zerocheck_column_tile<felt_t>(constant ColumnTileParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG,
                              SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_column_tile_ext_kernel args=ptr,u32,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,u32,u32,u32,ptr simd32
template [[host_name("zerocheck_column_tile_ext_kernel")]] kernel void
zerocheck_column_tile<ext_t>(constant ColumnTileParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG,
                             SP1_KERNEL_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// padded_row_adjustment at the zero trace (pad_adj.cu)
// ---------------------------------------------------------------------------------------------

struct PadAdjParams {
    const device ChunkStatic* chunk_static;
    uint n_chunks;
    const device felt_t* public_values;
    const device ext_t* powers_of_alpha;
    device ext_t* output;  // one per chunk
};

// One thread per chunk: runs the chunk's bytecode with every leaf at zero and sums
// `alpha[chip_alpha_offset + alpha_i] * root` over its asserts, each right after the instruction
// that defines its root (CUDA's AssertCursor walk, written out). Registers are a private
// `felt_t regs[MAX_REGS]` (R17 shape: runtime-indexed private array in a loop; covered by the
// `zerocheck` stress family and the IR gates).
template <uint MAX_REGS>
kernel void zerocheck_pad_adj(constant PadAdjParams& p [[buffer(0)]], SP1_FAULT_ARG,
                              SP1_GRID_INDEX_ARGS) {
    const uint chunk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk_idx >= p.n_chunks) {
        return;
    }
    const sp1::fault f = SP1_FAULT;
    const ChunkStatic stc = p.chunk_static[chunk_idx];
    const device felt_t* consts = stc.consts;

    felt_t regs[MAX_REGS];
    ext_t acc = ext_t::zero();
    uint k = 0;
    uint next = stc.n_asserts != 0 ? uint(stc.assert_pos[0]) : 0xffffffffu;
    // @sp1-loop: R17-shaped bytecode interpreter (runtime-indexed private regs), no call; stress-tested
    for (uint i = 0; i < stc.n_instrs; i++) {
        const DagInstr instr = stc.instrs[i];
        const uint out = instr.out;
        const uint a = instr.a;
        const uint b = instr.b;
        felt_t x;
        bool ok = out < MAX_REGS;
        switch (instr.opcode) {
        case BC_LOAD_LEAF:
            x = felt_t::zero();
            break;
        case BC_LOAD_CONST:
            x = consts[a];
            break;
        case BC_LOAD_PUBLIC:
            x = p.public_values[stc.publics[a]];
            break;
        case BC_ADD_F:
            ok = ok && a < MAX_REGS && b < MAX_REGS;
            x = ok ? regs[a] + regs[b] : felt_t::zero();
            break;
        case BC_SUB_F:
            ok = ok && a < MAX_REGS && b < MAX_REGS;
            x = ok ? regs[a] - regs[b] : felt_t::zero();
            break;
        case BC_MUL_F:
            ok = ok && a < MAX_REGS && b < MAX_REGS;
            x = ok ? regs[a] * regs[b] : felt_t::zero();
            break;
        case BC_MUL_CONST:
            ok = ok && a < MAX_REGS;
            x = ok ? regs[a] * consts[b] : felt_t::zero();
            break;
        case BC_NEG_F:
            ok = ok && a < MAX_REGS;
            x = ok ? felt_t::zero() - regs[a] : felt_t::zero();
            break;
        default:
            // An unknown opcode is Rust/MSL bytecode drift: fail loudly (CUDA traps).
            SP1_TRAP(f);
            return;
        }
        if (!ok) {
            f.raise(sp1::FAULT_INDEX);
            return;
        }
        regs[out] = x;
        // @sp1-loop: the asserts rooted at instruction i; scalars only, no call
        while (i == next) {
            acc += p.powers_of_alpha[stc.chip_alpha_offset + stc.assert_alphas[k]] * x;
            k++;
            next = k < stc.n_asserts ? uint(stc.assert_pos[k]) : 0xffffffffu;
        }
    }
    p.output[chunk_idx] = acc;
}

// @sp1-kernel zerocheck_pad_adj_32_kernel args=ptr,u32,ptr,ptr,ptr
template [[host_name("zerocheck_pad_adj_32_kernel")]] kernel void zerocheck_pad_adj<32>(
    constant PadAdjParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS);
// @sp1-kernel zerocheck_pad_adj_64_kernel args=ptr,u32,ptr,ptr,ptr
template [[host_name("zerocheck_pad_adj_64_kernel")]] kernel void zerocheck_pad_adj<64>(
    constant PadAdjParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS);
// @sp1-kernel zerocheck_pad_adj_128_kernel args=ptr,u32,ptr,ptr,ptr
template [[host_name("zerocheck_pad_adj_128_kernel")]] kernel void zerocheck_pad_adj<128>(
    constant PadAdjParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS);
// @sp1-kernel zerocheck_pad_adj_256_kernel args=ptr,u32,ptr,ptr,ptr
template [[host_name("zerocheck_pad_adj_256_kernel")]] kernel void zerocheck_pad_adj<256>(
    constant PadAdjParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS);
// @sp1-kernel zerocheck_pad_adj_512_kernel args=ptr,u32,ptr,ptr,ptr
template [[host_name("zerocheck_pad_adj_512_kernel")]] kernel void zerocheck_pad_adj<512>(
    constant PadAdjParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS);
// @sp1-kernel zerocheck_pad_adj_1024_kernel args=ptr,u32,ptr,ptr,ptr
template [[host_name("zerocheck_pad_adj_1024_kernel")]] kernel void zerocheck_pad_adj<1024>(
    constant PadAdjParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_GRID_INDEX_ARGS);

// Cooperative variant: one 32-lane threadgroup (one SIMD-group) per chunk walks the chunk's level
// schedule with the lanes splitting each level; value slots in dynamic threadgroup memory
// (max coop_n_phys felts; the Metal launcher keeps that within 32 KiB, PARITY). Same operations
// on the same operands, so the result is bit-identical to zerocheck_pad_adj. An unknown opcode
// raises FAULT_TRAP and the walk continues (every lane must reach the level barriers).
// @sp1-kernel zerocheck_pad_adj_coop_kernel args=ptr,u32,ptr,ptr,ptr simd32
kernel void zerocheck_pad_adj_coop_kernel(constant PadAdjParams& p [[buffer(0)]], SP1_SMEM_ARG,
                                   SP1_FAULT_ARG, SP1_KERNEL_INDEX_ARGS) {
    const sp1::fault f = SP1_FAULT;
    // Uniform per launch.
    if (!f.check(blockDim.x == uint(SP1_WARP_SIZE) && blockDim.y == 1 && blockDim.z == 1,
                 sp1::FAULT_SHAPE)) {
        return;
    }
    const uint chunk_idx = blockIdx.x;
    if (chunk_idx >= p.n_chunks) {
        return;
    }
    const ChunkStatic stc = p.chunk_static[chunk_idx];
    const device felt_t* consts = stc.consts;
    SP1_EXTERN_SHARED(felt_t, slots);
    const uint lane = threadIdx.x;
    // @sp1-loop: levels of the schedule; threadgroup slots only, no private array, no call
    for (uint l = 0; l < stc.coop_n_levels; l++) {
        const uint hi = stc.coop_level_starts[l + 1];
        // @sp1-loop: one level's instructions split across the lanes; threadgroup slots only
        for (uint s = uint(stc.coop_level_starts[l]) + lane; s < hi; s += blockDim.x) {
            const uint2 c = stc.coop_code[s];
            const uint op = c.x & 0xffu;
            const uint a = c.x >> 16;
            const uint b = c.y & 0xffffu;
            const uint out = c.y >> 16;
            felt_t x;
            switch (op) {
            case BC_LOAD_LEAF:
                x = felt_t::zero();
                break;
            case BC_LOAD_CONST:
                x = consts[a];
                break;
            case BC_LOAD_PUBLIC:
                x = p.public_values[stc.publics[a]];
                break;
            case BC_ADD_F:
                x = slots[a] + slots[b];
                break;
            case BC_SUB_F:
                x = slots[a] - slots[b];
                break;
            case BC_MUL_F:
                x = slots[a] * slots[b];
                break;
            case BC_MUL_CONST:
                x = slots[a] * consts[b];
                break;
            case BC_NEG_F:
                x = felt_t::zero() - slots[a];
                break;
            default:
                SP1_TRAP(f);
                x = felt_t::zero();
                break;
            }
            slots[out] = x;
        }
        __syncthreads();
    }
    ext_t acc = ext_t::zero();
    // @sp1-loop: lane-strided assert sum; by-value accumulator, no call
    for (uint i = lane; i < stc.n_asserts; i += blockDim.x) {
        const uint alpha_idx = stc.chip_alpha_offset + stc.assert_alphas[i];
        acc += p.powers_of_alpha[alpha_idx] * slots[stc.coop_assert_slots[i]];
    }
    acc = zc_simd_sum(acc);
    if (lane == 0) {
        p.output[chunk_idx] = acc;
    }
}


// ---------------------------------------------------------------------------------------------
// Struct-layout probe (layout_check.cu)
// ---------------------------------------------------------------------------------------------

// Row r of `out` (32 words each) is `[sizeof(T), offsetof(T, f0), ...]` of the r-th struct of
// layout_check.cu, in its order: DagInstr, LeafRef, ChunkStatic, ChipLayout, BlockDispatch,
// ColumnTermEntry, VirtualGeqState. One thread. No getter: `sys/src/metal/layout_probes.rs`
// launches it once and serves the `zerocheck_layout_*` FFI probes from the result.
struct LayoutProbeParams {
    device uint* out;
};

#define ZC_ROW_STRIDE 32u
#define ZC_SIZE(row, T) p.out[(row) * ZC_ROW_STRIDE] = uint(sizeof(T))
#define ZC_OFF(row, i, T, f) p.out[(row) * ZC_ROW_STRIDE + (i)] = uint(__builtin_offsetof(T, f))

kernel void zerocheck_layout_probe(constant LayoutProbeParams& p [[buffer(0)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid != 0) {
        return;
    }
    ZC_SIZE(0, DagInstr);
    ZC_OFF(0, 1, DagInstr, opcode);
    ZC_OFF(0, 2, DagInstr, _pad);
    ZC_OFF(0, 3, DagInstr, out);
    ZC_OFF(0, 4, DagInstr, a);
    ZC_OFF(0, 5, DagInstr, b);

    ZC_SIZE(1, LeafRef);
    ZC_OFF(1, 1, LeafRef, source);
    ZC_OFF(1, 2, LeafRef, _pad);
    ZC_OFF(1, 3, LeafRef, col);

    ZC_SIZE(2, ChunkStatic);
    ZC_OFF(2, 1, ChunkStatic, instrs);
    ZC_OFF(2, 2, ChunkStatic, leaves);
    ZC_OFF(2, 3, ChunkStatic, consts);
    ZC_OFF(2, 4, ChunkStatic, publics);
    ZC_OFF(2, 5, ChunkStatic, assert_pos);
    ZC_OFF(2, 6, ChunkStatic, assert_alphas);
    ZC_OFF(2, 7, ChunkStatic, n_instrs);
    ZC_OFF(2, 8, ChunkStatic, n_asserts);
    ZC_OFF(2, 9, ChunkStatic, chip_idx);
    ZC_OFF(2, 10, ChunkStatic, gkr_main_width);
    ZC_OFF(2, 11, ChunkStatic, gkr_prep_width);
    ZC_OFF(2, 12, ChunkStatic, chip_alpha_offset);
    ZC_OFF(2, 13, ChunkStatic, coop_code);
    ZC_OFF(2, 14, ChunkStatic, coop_level_starts);
    ZC_OFF(2, 15, ChunkStatic, coop_assert_slots);
    ZC_OFF(2, 16, ChunkStatic, coop_n_levels);
    ZC_OFF(2, 17, ChunkStatic, coop_n_phys);
    ZC_OFF(2, 18, ChunkStatic, inf);

    ZC_SIZE(3, ChipLayout);
    ZC_OFF(3, 1, ChipLayout, main_ptr);
    ZC_OFF(3, 2, ChipLayout, preprocessed_ptr);
    ZC_OFF(3, 3, ChipLayout, height);
    ZC_OFF(3, 4, ChipLayout, _pad);

    ZC_SIZE(4, BlockDispatch);
    ZC_OFF(4, 1, BlockDispatch, chunk_id);
    ZC_OFF(4, 2, BlockDispatch, row_offset);
    ZC_OFF(4, 3, BlockDispatch, n_rows);

    ZC_SIZE(5, ColumnTermEntry);
    ZC_OFF(5, 1, ColumnTermEntry, leaf_idx);
    ZC_OFF(5, 2, ColumnTermEntry, coeff_kind);
    ZC_OFF(5, 3, ColumnTermEntry, coeff_idx);
    ZC_OFF(5, 4, ColumnTermEntry, alpha_idx);

    ZC_SIZE(6, VirtualGeqState);
    ZC_OFF(6, 1, VirtualGeqState, threshold);
    ZC_OFF(6, 2, VirtualGeqState, num_vars);
    ZC_OFF(6, 3, VirtualGeqState, geq_coefficient);
    ZC_OFF(6, 4, VirtualGeqState, eq_coefficient);
}
