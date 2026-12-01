// Zerocheck DAG-bytecode interpreter kernels of the Metal backend (docs/metal-port/PLAN.md
// section 6, W2 row I3b: "the generic sequential and bivariate templates for register tiers
// 32/64/128 only").
//
// Ported from `sys/lib/zerocheck/sequential.cu` (no PTX path; HIP and SYCL compile the same code):
// - `:50-121`   run_chunk_bytecode (the interpreter: forwarding flags, AssertCursor walk);
// - `:123-224`  zerocheck_fused_sequential<K, MAX_REGS>          -> 6 getters (kb, ext x 32/64/128);
// - `:542-616`  zerocheck_fused_sequential_bivariate<felt, MAX_REGS> -> 3 getters (kb x 32/64/128);
// - `:1123-1186` the getter instantiations of those tiers.
// Not ported (PARITY.md, PAR4): the 256/512/1024 tiers (the host asserts max_reg <= 128 on Metal,
// `zerocheck/src/prover.rs`), the wave-uniform kernels (`_uniform_*`, AMD VGPR/readfirstlane
// designs; off on Metal), the node-vectorised bivariate kernels (`_bivariate_vec{2,4,12}`, and the
// uniform vec4; `SP1_GPU_ZEROCHECK_BIV_G` is filtered to 1 on Metal), and the cooperative kernels
// (`_coop*`; `zerocheck_coop_smem_cap()` is 32 KiB on Metal, which turns them off).
//
// Translation (PLAN section 4):
// - The interpreter is written out in each kernel, not shared through a helper taking the register
//   array and a lambda as CUDA does (`run_chunk_bytecode`): no function receives the private
//   register file, so no out-of-line call can store into it under any inlining decision (R17
//   defences, PLAN 4.4). The only calls are the always_inline field operations and the header's
//   `interp_load_pair` / `interp_load_quad` / `bivariate_node` (scalars in, scalar out).
// - Registers: a private `K regs[MAX_REGS]`, indexed at run time (E17 probed this shape correct;
//   it is the R17 shape, so the `zerocheck_seq` stress family and the IR gates cover it). Every
//   register operand is masked to the tier (MAX_REGS is a power of two), and an operand at or
//   above the tier raises FAULT_INDEX (CUDA reads or writes its private array out of bounds).
//   The host already refuses chunks above the tier (`build_seq_tiers` picks the tier from the
//   chunk's max_reg), so this is drift protection.
// - CUDA's `__trap()` on an unknown opcode raises FAULT_TRAP; the value is zero and the walk goes
//   on, because every thread must reach the block reduction's barriers. The request fails naming
//   the kernel either way.
// - AssertCursor: CUDA's `at(i, lambda)` is the inline `while (i == next)` walk (as pad_adj in
//   zerocheck_aux.metal).
// - Bivariate node loop: CUDA keeps 12 per-thread accumulators `ext_t thread_acc[12]` (a private
//   array indexed by a non-unrolled loop), runs the 12 nodes inside the row loop, and reduces the
//   12 accumulators afterwards. Here the node loop is outside the row loop and each node is
//   reduced as soon as it is summed, so a thread keeps one accumulator and no private array other
//   than the register file. Each node's per-thread sum adds the same terms in the same row order,
//   and the block reductions are CUDA's; field sums are exact either way (PLAN 4.13), so the
//   partials equal CUDA's. With the Rust launcher's tiles (one quadruple per thread,
//   `ROWS_PER_THREAD = 1` in `evaluate_zerocheck_bivariate`) both orders read each quadruple once
//   per node from the same thread.
// - Reductions: zerocheck.h's `zc_block_reduce` (CUDA's partialBlockReduce: SIMD-group xor
//   butterfly, then the fixed tree), no compat.h `cg::reduce` on extension values (E-W1b-7).
// - Launch shape: 1-D blocks (CUDA's `threadIdx.x` row stride and `partialBlockReduce` on the
//   whole block); anything else raises FAULT_SHAPE and writes nothing. Dynamic threadgroup memory
//   is one extension element per SIMD-group, as the Rust launcher passes.
//
// Determinism (PLAN 4.13): each thread forms its sums in a fixed order and the block reduction is
// a fixed tree of exact field additions, so results are bit-identical to CUDA's and independent
// of scheduling. No atomics except the fault word.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "zerocheck/zerocheck.h"

using namespace metal;
using namespace zc;

// ---------------------------------------------------------------------------------------------
// Univariate rounds: zerocheck_fused_sequential<K, MAX_REGS> (sequential.cu:123-224)
// ---------------------------------------------------------------------------------------------

// CUDA's argument order (zerocheck/src/prover.rs `evaluate_zerocheck_round`'s `args!`).
template <typename K>
struct FusedSeqParams {
    const device BlockDispatch* dispatch;
    const device ChunkStatic* chunk_static;
    const device ChipLayout* chip_layouts;
    const device K* trace_data;
    const device felt_t* public_values;
    const device ext_t* powers_of_alpha;
    const device ext_t* partial_lagrange;
    const device ext_t* powers_of_lambda;
    const device ext_t* gkr_powers;
    uint rest_point_dim;
    device ext_t* partials;
};

// Grid (3 n_tiles, 1, 1): block 3 tile + e evaluates eval point e (node {0, 2, 4}[e]) of dispatch
// tile `tile` and writes partials[3 tile + e] = lambda[chip] * sum over the tile's rows of
// eq(row) * (constraint accumulator + inline GKR sweep).
template <typename K, uint MAX_REGS>
kernel void zerocheck_fused_sequential(constant FusedSeqParams<K>& p [[buffer(0)]], SP1_SMEM_ARG,
                                       SP1_FAULT_ARG, SP1_KERNEL_INDEX_ARGS) {
    static_assert((MAX_REGS & (MAX_REGS - 1)) == 0, "register tiers are powers of two");
    const sp1::fault f = SP1_FAULT;
    // Uniform per launch.
    if (!f.check(blockDim.y == 1 && blockDim.z == 1, sp1::FAULT_SHAPE)) {
        return;
    }
    const uint block_size = blockDim.x;
    const uint tile = blockIdx.x / 3u;
    const int e = int(blockIdx.x - 3u * tile);
    const BlockDispatch disp = p.dispatch[tile];
    const ChunkStatic stc = p.chunk_static[disp.chunk_id];
    const ChipLayout lay = p.chip_layouts[stc.chip_idx];
    const device felt_t* consts = stc.consts;
    const device K* trace = p.trace_data;

    K regs[MAX_REGS];
    ext_t thread_acc = ext_t::zero();
    bool bad_reg = false;
    bool bad_op = false;

    const uint row_limit = 1u << p.rest_point_dim;
    const uint row_end = disp.row_offset + disp.n_rows;

    // @sp1-loop: block-stride over the tile's rows; by-value accumulators, inlined helpers only
    for (uint row_idx = disp.row_offset + threadIdx.x; row_idx < row_end; row_idx += blockDim.x) {
        // ---- run_chunk_bytecode (sequential.cu:50-121), written out ----
        K prev = K::zero();
        ext_t acc = ext_t::zero();
        uint k = 0;
        uint next = stc.n_asserts != 0 ? uint(stc.assert_pos[0]) : 0xffffffffu;
        // @sp1-loop: R17-shaped bytecode interpreter (runtime-indexed private regs), no call; stress-tested
        for (uint i = 0; i < stc.n_instrs; i++) {
            const DagInstr instr = stc.instrs[i];
            const uint fl = instr._pad;
            const uint a = instr.a;
            const uint b = instr.b;
            K x;
            switch (instr.opcode) {
            case BC_LOAD_LEAF: {
                const LeafRef leaf = stc.leaves[a];
                const ulong base =
                    (leaf.source == LEAF_SOURCE_MAIN_LOCAL) ? lay.main_ptr : lay.preprocessed_ptr;
                x = interp_load_pair(trace, base, leaf.col, lay.height, row_idx, e);
                break;
            }
            case BC_LOAD_CONST:
                x = K(consts[a]);
                break;
            case BC_LOAD_PUBLIC:
                x = K(p.public_values[stc.publics[a]]);
                break;
            case BC_ADD_F:
            case BC_SUB_F:
            case BC_MUL_F: {
                bad_reg = bad_reg || (!(fl & DAG_FLAG_A_PREV) && a >= MAX_REGS) ||
                          (!(fl & DAG_FLAG_B_PREV) && b >= MAX_REGS);
                const K va = (fl & DAG_FLAG_A_PREV) ? prev : regs[a & (MAX_REGS - 1u)];
                const K vb = (fl & DAG_FLAG_B_PREV) ? prev : regs[b & (MAX_REGS - 1u)];
                if (instr.opcode == BC_ADD_F) {
                    x = va + vb;
                } else if (instr.opcode == BC_SUB_F) {
                    x = va - vb;
                } else {
                    x = va * vb;
                }
                break;
            }
            case BC_MUL_CONST: {
                bad_reg = bad_reg || (!(fl & DAG_FLAG_A_PREV) && a >= MAX_REGS);
                const K va = (fl & DAG_FLAG_A_PREV) ? prev : regs[a & (MAX_REGS - 1u)];
                x = va * consts[b];
                break;
            }
            case BC_NEG_F: {
                bad_reg = bad_reg || (!(fl & DAG_FLAG_A_PREV) && a >= MAX_REGS);
                const K va = (fl & DAG_FLAG_A_PREV) ? prev : regs[a & (MAX_REGS - 1u)];
                x = K::zero() - va;
                break;
            }
            default:
                // Rust/MSL bytecode drift (CUDA traps).
                bad_op = true;
                x = K::zero();
                break;
            }
            if (!(fl & DAG_FLAG_NO_STORE)) {
                bad_reg = bad_reg || uint(instr.out) >= MAX_REGS;
                regs[uint(instr.out) & (MAX_REGS - 1u)] = x;
            }
            prev = x;
            // AssertCursor::at(i, ...): the asserts rooted at instruction i, with the chip's
            // alpha offset.
            // @sp1-loop: the asserts rooted at instruction i; by-value field elements, no call
            while (i == next) {
                acc += p.powers_of_alpha[stc.chip_alpha_offset + stc.assert_alphas[k]] * x;
                k++;
                next = k < stc.n_asserts ? uint(stc.assert_pos[k]) : 0xffffffffu;
            }
        }

        // Inline GKR column sweep of narrow chips' carrier chunk (zeroed for wide chips).
        if (stc.gkr_main_width != 0 || stc.gkr_prep_width != 0) {
            // @sp1-loop: main columns; by-value accumulator, inlined helper only
            for (uint c = 0; c < stc.gkr_main_width; c++) {
                const K v = interp_load_pair(trace, lay.main_ptr, c, lay.height, row_idx, e);
                acc += p.gkr_powers[c] * v;
            }
            // @sp1-loop: preprocessed columns; by-value accumulator, inlined helper only
            for (uint c = 0; c < stc.gkr_prep_width; c++) {
                const K v =
                    interp_load_pair(trace, lay.preprocessed_ptr, c, lay.height, row_idx, e);
                acc += p.gkr_powers[stc.gkr_main_width + c] * v;
            }
        }

        if (row_idx < row_limit) {
            thread_acc += acc * p.partial_lagrange[row_idx];
        }
    }
    if (bad_reg) {
        f.raise(sp1::FAULT_INDEX);
    }
    if (bad_op) {
        SP1_TRAP(f);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    const ext_t block_sum = zc_block_reduce(sp1_thread_rank, block_size, thread_acc, shared);
    if (sp1_thread_rank == 0) {
        p.partials[blockIdx.x] = block_sum * p.powers_of_lambda[stc.chip_idx];
    }
}

// @sp1-kernel zerocheck_fused_sequential_kb_32_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_kb_32_kernel")]] kernel void zerocheck_fused_sequential<felt_t, 32>(
    constant FusedSeqParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_kb_64_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_kb_64_kernel")]] kernel void zerocheck_fused_sequential<felt_t, 64>(
    constant FusedSeqParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_kb_128_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_kb_128_kernel")]] kernel void zerocheck_fused_sequential<felt_t, 128>(
    constant FusedSeqParams<felt_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_ext_32_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_ext_32_kernel")]] kernel void zerocheck_fused_sequential<ext_t, 32>(
    constant FusedSeqParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_ext_64_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_ext_64_kernel")]] kernel void zerocheck_fused_sequential<ext_t, 64>(
    constant FusedSeqParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_ext_128_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_ext_128_kernel")]] kernel void zerocheck_fused_sequential<ext_t, 128>(
    constant FusedSeqParams<ext_t>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Fused first two rounds: zerocheck_fused_sequential_bivariate<felt, MAX_REGS>
// (sequential.cu:542-616)
// ---------------------------------------------------------------------------------------------

// CUDA's argument order (zerocheck/src/prover.rs `evaluate_zerocheck_bivariate`'s `args!`).
struct FusedBivParams {
    const device BlockDispatch* dispatch;
    const device ChunkStatic* chunk_static;
    const device ChipLayout* chip_layouts;
    const device felt_t* trace_data;
    const device felt_t* public_values;
    const device ext_t* powers_of_alpha;
    const device ext_t* partial_lagrange;
    const device ext_t* powers_of_lambda;
    uint rest_point_dim;
    device ext_t* partials;
};

// Grid (n_tiles, 1, 1): block `tile` evaluates the 12 non-boolean nodes of {0, 1, 2, 4}^2 over the
// tile's row quadruples and writes partials[12 tile + e] = sum over quads of eq(quad) lambda[chip]
// * (constraint accumulator at node e). No inline GKR (the corner sweep covers it).
template <uint MAX_REGS>
kernel void zerocheck_fused_sequential_bivariate(constant FusedBivParams& p [[buffer(0)]],
                                                 SP1_SMEM_ARG, SP1_FAULT_ARG,
                                                 SP1_KERNEL_INDEX_ARGS) {
    static_assert((MAX_REGS & (MAX_REGS - 1)) == 0, "register tiers are powers of two");
    const sp1::fault f = SP1_FAULT;
    // Uniform per launch.
    if (!f.check(blockDim.y == 1 && blockDim.z == 1, sp1::FAULT_SHAPE)) {
        return;
    }
    const uint block_size = blockDim.x;
    const BlockDispatch disp = p.dispatch[blockIdx.x];
    const ChunkStatic stc = p.chunk_static[disp.chunk_id];
    const ChipLayout lay = p.chip_layouts[stc.chip_idx];
    const device felt_t* consts = stc.consts;
    const device felt_t* trace = p.trace_data;
    const ext_t lambda = p.powers_of_lambda[stc.chip_idx];

    felt_t regs[MAX_REGS];
    bool bad_reg = false;
    bool bad_op = false;

    const uint quad_limit = 1u << p.rest_point_dim;
    const uint quad_end = disp.row_offset + disp.n_rows;

    SP1_EXTERN_SHARED(ext_t, shared);

    // @sp1-loop: the 12 grid nodes; one by-value accumulator per node, reduced in the iteration
    for (int e = 0; e < BIVARIATE_NUM_NODES; e++) {
        const BivariateNode node = bivariate_node(e);
        ext_t thread_acc = ext_t::zero();
        // @sp1-loop: block-stride over the tile's quadruples; by-value accumulators, inlined helpers only
        for (uint quad_idx = disp.row_offset + threadIdx.x; quad_idx < quad_end;
             quad_idx += blockDim.x) {
            // Quadruples at or above the eq range contribute nothing; skip the bytecode.
            if (quad_idx >= quad_limit) {
                continue;
            }
            const ext_t w = p.partial_lagrange[quad_idx] * lambda;
            // Rows 2 and 3 of a chip's last quadruple can be missing (heights are even).
            const bool full_quad = ((quad_idx << 2) | 3u) < lay.height;

            // ---- run_chunk_bytecode (sequential.cu:50-121), written out ----
            felt_t prev = felt_t::zero();
            ext_t acc = ext_t::zero();
            uint k = 0;
            uint next = stc.n_asserts != 0 ? uint(stc.assert_pos[0]) : 0xffffffffu;
            // @sp1-loop: R17-shaped bytecode interpreter (runtime-indexed private regs), no call; stress-tested
            for (uint i = 0; i < stc.n_instrs; i++) {
                const DagInstr instr = stc.instrs[i];
                const uint fl = instr._pad;
                const uint a = instr.a;
                const uint b = instr.b;
                felt_t x;
                switch (instr.opcode) {
                case BC_LOAD_LEAF: {
                    const LeafRef leaf = stc.leaves[a];
                    const ulong base = (leaf.source == LEAF_SOURCE_MAIN_LOCAL)
                                           ? lay.main_ptr
                                           : lay.preprocessed_ptr;
                    x = interp_load_quad(trace, base, leaf.col, lay.height, quad_idx, full_quad,
                                         node);
                    break;
                }
                case BC_LOAD_CONST:
                    x = consts[a];
                    break;
                case BC_LOAD_PUBLIC:
                    x = p.public_values[stc.publics[a]];
                    break;
                case BC_ADD_F:
                case BC_SUB_F:
                case BC_MUL_F: {
                    bad_reg = bad_reg || (!(fl & DAG_FLAG_A_PREV) && a >= MAX_REGS) ||
                              (!(fl & DAG_FLAG_B_PREV) && b >= MAX_REGS);
                    const felt_t va = (fl & DAG_FLAG_A_PREV) ? prev : regs[a & (MAX_REGS - 1u)];
                    const felt_t vb = (fl & DAG_FLAG_B_PREV) ? prev : regs[b & (MAX_REGS - 1u)];
                    if (instr.opcode == BC_ADD_F) {
                        x = va + vb;
                    } else if (instr.opcode == BC_SUB_F) {
                        x = va - vb;
                    } else {
                        x = va * vb;
                    }
                    break;
                }
                case BC_MUL_CONST: {
                    bad_reg = bad_reg || (!(fl & DAG_FLAG_A_PREV) && a >= MAX_REGS);
                    const felt_t va = (fl & DAG_FLAG_A_PREV) ? prev : regs[a & (MAX_REGS - 1u)];
                    x = va * consts[b];
                    break;
                }
                case BC_NEG_F: {
                    bad_reg = bad_reg || (!(fl & DAG_FLAG_A_PREV) && a >= MAX_REGS);
                    const felt_t va = (fl & DAG_FLAG_A_PREV) ? prev : regs[a & (MAX_REGS - 1u)];
                    x = felt_t::zero() - va;
                    break;
                }
                default:
                    // Rust/MSL bytecode drift (CUDA traps).
                    bad_op = true;
                    x = felt_t::zero();
                    break;
                }
                if (!(fl & DAG_FLAG_NO_STORE)) {
                    bad_reg = bad_reg || uint(instr.out) >= MAX_REGS;
                    regs[uint(instr.out) & (MAX_REGS - 1u)] = x;
                }
                prev = x;
                // @sp1-loop: the asserts rooted at instruction i; by-value field elements, no call
                while (i == next) {
                    acc += p.powers_of_alpha[stc.chip_alpha_offset + stc.assert_alphas[k]] * x;
                    k++;
                    next = k < stc.n_asserts ? uint(stc.assert_pos[k]) : 0xffffffffu;
                }
            }
            thread_acc += acc * w;
        }

        const ext_t block_sum = zc_block_reduce(sp1_thread_rank, block_size, thread_acc, shared);
        if (sp1_thread_rank == 0) {
            p.partials[blockIdx.x * uint(BIVARIATE_NUM_NODES) + uint(e)] = block_sum;
        }
        // The next node's reduction reuses `shared` (CUDA's block.sync()).
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (bad_reg) {
        f.raise(sp1::FAULT_INDEX);
    }
    if (bad_op) {
        SP1_TRAP(f);
    }
}

// @sp1-kernel zerocheck_fused_sequential_bivariate_kb_32_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_bivariate_kb_32_kernel")]] kernel void zerocheck_fused_sequential_bivariate<32>(
    constant FusedBivParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_bivariate_kb_64_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_bivariate_kb_64_kernel")]] kernel void zerocheck_fused_sequential_bivariate<64>(
    constant FusedBivParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_bivariate_kb_128_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_bivariate_kb_128_kernel")]] kernel void zerocheck_fused_sequential_bivariate<128>(
    constant FusedBivParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Node-vectorised fused first two rounds: zerocheck_fused_sequential_bivariate_vec<G, MAX_REGS>
// (sequential.cu:617-781; O3, docs/metal-port/notes/O3.md)
// ---------------------------------------------------------------------------------------------

// The same sums as `zerocheck_fused_sequential_bivariate`, but each register carries G grid nodes,
// so a chunk's bytecode is decoded 12 / G times per quadruple instead of 12 times, and each leaf's
// four trace values are loaded once per pass and interpolated to all G nodes. The 12 / G passes of
// a tile run in 12 / G adjacent blocks (block NP tile + pass), as on CUDA. Every node value is
// formed by the same field operations as in the scalar kernel and the sums are exact field sums,
// so the partials are bit-identical to it.
//
// Translation:
// - CUDA's `NodeVec<G>` register file is `felt_t regs[MAX_REGS][G]`: the first index is the
//   run-time register (masked to the tier, FAULT_INDEX above it, as the scalar kernel), the second
//   a compile-time node index of a fully unrolled loop. The per-node accumulators (`acc`,
//   `thread_acc`), the previous value and the current value are G-element private arrays indexed
//   only by those unrolled loops, so they live in registers; no function receives any of them
//   (all helpers take and return scalars), which keeps the R17 shape out (PLAN 4.4).
// - The node coefficients are read once per block from `bivariate_node(e0 + g)`.
// - Reductions: one `zc_block_reduce` per node in node order, with CUDA's block.sync() between.
//
// Grid (NP n_tiles, 1, 1) with NP = 12 / G: writes partials[12 tile + e0 + g].
template <int G, uint MAX_REGS>
kernel void zerocheck_fused_sequential_bivariate_vec(constant FusedBivParams& p [[buffer(0)]],
                                                     SP1_SMEM_ARG, SP1_FAULT_ARG,
                                                     SP1_KERNEL_INDEX_ARGS) {
    static_assert((MAX_REGS & (MAX_REGS - 1)) == 0, "register tiers are powers of two");
    static_assert(BIVARIATE_NUM_NODES % G == 0, "G must divide the node count");
    constexpr uint NP = uint(BIVARIATE_NUM_NODES / G);
    const sp1::fault f = SP1_FAULT;
    // Uniform per launch.
    if (!f.check(blockDim.y == 1 && blockDim.z == 1, sp1::FAULT_SHAPE)) {
        return;
    }
    const uint block_size = blockDim.x;
    const uint tile = blockIdx.x / NP;
    const int e0 = int(blockIdx.x - NP * tile) * G;
    const BlockDispatch disp = p.dispatch[tile];
    const ChunkStatic stc = p.chunk_static[disp.chunk_id];
    const ChipLayout lay = p.chip_layouts[stc.chip_idx];
    const device felt_t* consts = stc.consts;
    const device felt_t* trace = p.trace_data;
    const ext_t lambda = p.powers_of_lambda[stc.chip_idx];

    BivariateNode nodes[G];
    ext_t thread_acc[G];
    // @sp1-loop: unrolled over the G nodes of this pass (compile-time trip count), no call
#pragma unroll
    for (int g = 0; g < G; g++) {
        nodes[g] = bivariate_node(e0 + g);
        thread_acc[g] = ext_t::zero();
    }
    felt_t regs[MAX_REGS][G];
    bool bad_reg = false;
    bool bad_op = false;

    const uint quad_limit = 1u << p.rest_point_dim;
    const uint quad_end = disp.row_offset + disp.n_rows;

    // @sp1-loop: block-stride over the tile's quadruples; by-value accumulators, inlined helpers only
    for (uint quad_idx = disp.row_offset + threadIdx.x; quad_idx < quad_end;
         quad_idx += blockDim.x) {
        // Quadruples at or above the eq range contribute nothing; skip the bytecode.
        if (quad_idx >= quad_limit) {
            continue;
        }
        const ext_t w = p.partial_lagrange[quad_idx] * lambda;
        // Rows 2 and 3 of a chip's last quadruple can be missing (heights are even).
        const bool full_quad = ((quad_idx << 2) | 3u) < lay.height;

        ext_t acc[G];
        // The previous instruction's values as raw Montgomery words: a `uint` array has no
        // constructor, so no -O0 constructor loop initialises it (the R17 tier-A shape, PLAN 4.4).
        uint prev[G];
        // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
        for (int g = 0; g < G; g++) {
            acc[g] = ext_t::zero();
            prev[g] = 0u;  // felt_t::zero()
        }
        uint k = 0;
        uint next = stc.n_asserts != 0 ? uint(stc.assert_pos[0]) : 0xffffffffu;
        // @sp1-loop: R17-shaped bytecode interpreter (runtime-indexed private regs), no call; stress-tested
        for (uint i = 0; i < stc.n_instrs; i++) {
            const DagInstr instr = stc.instrs[i];
            const uint fl = instr._pad;
            const uint a = instr.a;
            const uint b = instr.b;
            const uint ra = a & (MAX_REGS - 1u);
            const uint rb = b & (MAX_REGS - 1u);
            const bool a_prev = (fl & DAG_FLAG_A_PREV) != 0;
            const bool b_prev = (fl & DAG_FLAG_B_PREV) != 0;
            felt_t x[G];
            switch (instr.opcode) {
            case BC_LOAD_LEAF: {
                const LeafRef leaf = stc.leaves[a];
                const ulong base =
                    (leaf.source == LEAF_SOURCE_MAIN_LOCAL) ? lay.main_ptr : lay.preprocessed_ptr;
                const ulong qb = base + ulong(leaf.col) * ulong(lay.height) + (ulong(quad_idx) << 2);
                const felt_t r00 = trace[qb];
                const felt_t r01 = trace[qb + 1];
                felt_t r10 = felt_t::zero();
                felt_t r11 = felt_t::zero();
                if (full_quad) {
                    r10 = trace[qb + 2];
                    r11 = trace[qb + 3];
                }
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), scalar helper only
#pragma unroll
                for (int g = 0; g < G; g++) {
                    x[g] = bivariate_interp(r00, r01, r10, r11, nodes[g]);
                }
                break;
            }
            case BC_LOAD_CONST: {
                const felt_t c = consts[a];
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    x[g] = c;
                }
                break;
            }
            case BC_LOAD_PUBLIC: {
                const felt_t c = p.public_values[stc.publics[a]];
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    x[g] = c;
                }
                break;
            }
            case BC_ADD_F:
            case BC_SUB_F:
            case BC_MUL_F: {
                bad_reg = bad_reg || (!a_prev && a >= MAX_REGS) || (!b_prev && b >= MAX_REGS);
                const uint op = instr.opcode;
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const felt_t va = a_prev ? felt_t(prev[g]) : regs[ra][g];
                    const felt_t vb = b_prev ? felt_t(prev[g]) : regs[rb][g];
                    x[g] = (op == BC_ADD_F) ? (va + vb) : (op == BC_SUB_F) ? (va - vb) : (va * vb);
                }
                break;
            }
            case BC_MUL_CONST: {
                bad_reg = bad_reg || (!a_prev && a >= MAX_REGS);
                const felt_t c = consts[b];
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const felt_t va = a_prev ? felt_t(prev[g]) : regs[ra][g];
                    x[g] = va * c;
                }
                break;
            }
            case BC_NEG_F: {
                bad_reg = bad_reg || (!a_prev && a >= MAX_REGS);
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const felt_t va = a_prev ? felt_t(prev[g]) : regs[ra][g];
                    x[g] = felt_t::zero() - va;
                }
                break;
            }
            default: {
                // Rust/MSL bytecode drift (CUDA traps).
                bad_op = true;
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    x[g] = felt_t::zero();
                }
                break;
            }
            }
            if (!(fl & DAG_FLAG_NO_STORE)) {
                bad_reg = bad_reg || uint(instr.out) >= MAX_REGS;
                const uint ro = uint(instr.out) & (MAX_REGS - 1u);
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    regs[ro][g] = x[g];
                }
            }
            // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
            for (int g = 0; g < G; g++) {
                prev[g] = x[g].val;
            }
            // @sp1-loop: the asserts rooted at instruction i; by-value field elements, no call
            while (i == next) {
                const ext_t alpha = p.powers_of_alpha[stc.chip_alpha_offset + stc.assert_alphas[k]];
                // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
                for (int g = 0; g < G; g++) {
                    acc[g] += alpha * x[g];
                }
                k++;
                next = k < stc.n_asserts ? uint(stc.assert_pos[k]) : 0xffffffffu;
            }
        }
        // @sp1-loop: unrolled over the G nodes (compile-time trip count), no call
#pragma unroll
        for (int g = 0; g < G; g++) {
            thread_acc[g] += acc[g] * w;
        }
    }
    if (bad_reg) {
        f.raise(sp1::FAULT_INDEX);
    }
    if (bad_op) {
        SP1_TRAP(f);
    }

    SP1_EXTERN_SHARED(ext_t, shared);
    // @sp1-loop: unrolled over the G nodes (compile-time trip count); one block reduction per node
#pragma unroll
    for (int g = 0; g < G; g++) {
        const ext_t block_sum = zc_block_reduce(sp1_thread_rank, block_size, thread_acc[g], shared);
        if (sp1_thread_rank == 0) {
            p.partials[tile * uint(BIVARIATE_NUM_NODES) + uint(e0 + g)] = block_sum;
        }
        // The next node's reduction reuses `shared` (CUDA's block.sync()).
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// @sp1-kernel zerocheck_fused_sequential_bivariate_vec2_kb_128_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_bivariate_vec2_kb_128_kernel")]] kernel void zerocheck_fused_sequential_bivariate_vec<2, 128>(
    constant FusedBivParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_bivariate_vec4_kb_128_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_bivariate_vec4_kb_128_kernel")]] kernel void zerocheck_fused_sequential_bivariate_vec<4, 128>(
    constant FusedBivParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel zerocheck_fused_sequential_bivariate_vec12_kb_128_kernel args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,u32,ptr simd32
template [[host_name("zerocheck_fused_sequential_bivariate_vec12_kb_128_kernel")]] kernel void zerocheck_fused_sequential_bivariate_vec<12, 128>(
    constant FusedBivParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS);
