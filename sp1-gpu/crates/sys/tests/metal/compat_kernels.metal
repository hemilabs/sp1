// Test kernels of the compat layer (`metal/include/compat.h`, item F3). The test
// `tests/metal_compat.rs` compiles this file at -O2, -O0 and -Oz with the build's flags and runs
// it; it is not part of the production library. Every kernel takes its parameters as one
// `constant P& p [[buffer(0)]]` struct (PLAN 3.3), as production kernels do.
#include <metal_stdlib>

#include "compat.h"

using namespace metal;

// ---------------------------------------------------------------------------------------------
// Index parameters and the launch context
// ---------------------------------------------------------------------------------------------

struct IndexParams {
    device uint* out;  // 16 words per thread, at its global linear index
};

kernel void f3_index(constant IndexParams& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    const sp1::launch_ctx ctx = SP1_LAUNCH_CTX;
    uint block_linear = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
    uint g = block_linear * ctx.block_size() + sp1_thread_rank;
    device uint* o = p.out + 16 * g;
    o[0] = threadIdx.x;
    o[1] = threadIdx.y;
    o[2] = threadIdx.z;
    o[3] = blockIdx.x;
    o[4] = blockIdx.y;
    o[5] = blockIdx.z;
    o[6] = blockDim.x | (blockDim.y << 10) | (blockDim.z << 20);
    o[7] = gridDim.x | (gridDim.y << 10) | (gridDim.z << 20);
    o[8] = sp1_thread_rank;
    o[9] = sp1_lane;
    o[10] = sp1_simd_width;
    o[11] = ctx.global_x();
    o[12] = ctx.global_y();
    o[13] = ctx.grid_stride_x();
    o[14] = ctx.grid_stride_y();
    auto block = cg::this_thread_block(ctx);
    auto tile = cg::tiled_partition<32>(block);
    o[15] = block.thread_rank() | (block.size() << 12) | (tile.meta_group_rank() << 24);
}

// ---------------------------------------------------------------------------------------------
// Shuffles, votes and tile reductions
// ---------------------------------------------------------------------------------------------

// A 16-byte value, like a KoalaBear ext4 element.
struct Quad {
    uint w[4];
};

// Addition mod the KoalaBear prime, word by word: exact, associative and commutative.
constant uint KB_P = 0x7f000001u;

struct QuadAddMod {
    SP1_FN Quad operator()(Quad a, Quad b) const thread {
        Quad r;
        for (uint i = 0; i < 4; i++) {
            uint s = a.w[i] + b.w[i];
            r.w[i] = s >= KB_P ? s - KB_P : s;
        }
        return r;
    }
};

struct WrapAdd {
    SP1_FN uint operator()(uint a, uint b) const thread { return a + b; }
};

struct ShuffleParams {
    device const uint* in;  // 4 words per thread, each < KB_P
    device uint* out;  // SHUFFLE_WORDS per thread
};

// The shuffle arguments every width is tried with.
constant uint ARGS[6] = {0u, 1u, 3u, 5u, 17u, 31u};

constant uint ARG_COUNT = 6;
constant uint WIDTHS = 5;
// Per thread: per width: 4 ops x 6 args x 4 words, then 3 vote words, 4 reduce words, 1 uint
// reduce word, 1 rank word and 1 sub-tile word; then the full-width CUDA spellings: 8 ops x 6
// args x 2 words; then 4 vote words.
constant uint PER_WIDTH = 4 * ARG_COUNT * 4 + 3 + 4 + 1 + 1 + 1;
constant uint SHUFFLE_WORDS = WIDTHS * PER_WIDTH + 8 * ARG_COUNT * 2 + 4;

SP1_FN void put_quad(device uint* o, Quad q) {
    for (uint i = 0; i < 4; i++) {
        o[i] = q.w[i];
    }
}

template <uint W>
SP1_FN void shuffle_width(device uint* o, Quad v, bool pred, uint word0,
                          thread const cg::thread_block& block) {
    auto tile = cg::tiled_partition<W>(block);
    for (uint a = 0; a < ARG_COUNT; a++) {
        uint arg = ARGS[a];
        put_quad(o + (0 * ARG_COUNT + a) * 4, tile.shfl(v, arg));
        put_quad(o + (1 * ARG_COUNT + a) * 4, tile.shfl_down(v, arg));
        put_quad(o + (2 * ARG_COUNT + a) * 4, tile.shfl_up(v, arg));
        put_quad(o + (3 * ARG_COUNT + a) * 4, tile.shfl_xor(v, arg));
    }
    device uint* t = o + 4 * ARG_COUNT * 4;
    t[0] = tile.ballot(pred);
    t[1] = tile.any(pred) ? 1u : 0u;
    t[2] = tile.all(pred) ? 1u : 0u;
    put_quad(t + 3, cg::reduce(tile, v, QuadAddMod()));
    t[7] = cg::reduce(tile, word0, WrapAdd());
    t[8] = tile.thread_rank() | (tile.meta_group_rank() << 8) | (tile.meta_group_size() << 16) |
           (tile.size() << 24);
    // A sub-tile of 2 lanes of this tile (CUDA's tiled_partition<2>(tile)).
    auto sub = cg::tiled_partition<(W >= 2 ? 2 : 1)>(tile);
    t[9] = sub.thread_rank() | (sub.meta_group_rank() << 8) | (sub.meta_group_size() << 16) |
           (sub.shfl_xor(word0, 1u) == word0 ? 0u : (1u << 31));
}

kernel void f3_shuffle(constant ShuffleParams& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    const sp1::launch_ctx ctx = SP1_LAUNCH_CTX;
    uint g = blockIdx.x * ctx.block_size() + sp1_thread_rank;
    Quad v;
    for (uint i = 0; i < 4; i++) {
        v.w[i] = p.in[4 * g + i];
    }
    bool pred = (v.w[0] & 3u) != 0u;
    device uint* o = p.out + SHUFFLE_WORDS * g;
    auto block = cg::this_thread_block(ctx);
    shuffle_width<2>(o + 0 * PER_WIDTH, v, pred, v.w[0], block);
    shuffle_width<4>(o + 1 * PER_WIDTH, v, pred, v.w[0], block);
    shuffle_width<8>(o + 2 * PER_WIDTH, v, pred, v.w[0], block);
    shuffle_width<16>(o + 3 * PER_WIDTH, v, pred, v.w[0], block);
    shuffle_width<32>(o + 4 * PER_WIDTH, v, pred, v.w[0], block);

    // CUDA/HIP spellings over 32 lanes, on a 64-bit value (two words).
    ulong x = ulong(v.w[1]) << 32 | ulong(v.w[2]);
    device uint* c = o + WIDTHS * PER_WIDTH;
    for (uint a = 0; a < ARG_COUNT; a++) {
        uint arg = ARGS[a];
        ulong r[8] = {
            __shfl_sync(0xffffffffu, x, arg), __shfl_down_sync(0xffffffffu, x, arg),
            __shfl_up_sync(0xffffffffu, x, arg), __shfl_xor_sync(0xffffffffu, x, arg),
            __shfl(x, arg), __shfl_down(x, arg), __shfl_up(x, arg), __shfl_xor(x, arg),
        };
        for (uint k = 0; k < 8; k++) {
            c[(k * ARG_COUNT + a) * 2] = uint(r[k] >> 32);
            c[(k * ARG_COUNT + a) * 2 + 1] = uint(r[k]);
        }
    }
    device uint* vt = c + 8 * ARG_COUNT * 2;
    vt[0] = __ballot_sync(0xffffffffu, pred);
    vt[1] = (__any_sync(0xffffffffu, pred) ? 1u : 0u) | (__any(pred) ? 2u : 0u);
    vt[2] = (__all_sync(0xffffffffu, pred) ? 1u : 0u) | (__all(pred) ? 2u : 0u);
    vt[3] = __activemask() ^ __ballot(true);
}

// ---------------------------------------------------------------------------------------------
// Atomics
// ---------------------------------------------------------------------------------------------

struct AtomicParams {
    device uint* u;  // 16 device counters, uint
    device int* s;  // 4 device counters, int
    device uint* groups;  // 9 words per threadgroup, from threadgroup atomics
};

kernel void f3_atomics(constant AtomicParams& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    uint g = blockIdx.x * blockDim.x + threadIdx.x;
    atomicAdd(p.u + 0, 1u);
    atomicMax(p.u + 1, g * 7u);
    atomicMin(p.u + 2, g + 1000u);
    atomicOr(p.u + 3, 1u << (g % 32u));
    atomicXor(p.u + 4, g);
    atomicAnd(p.u + 5, ~(1u << (g % 31u)));
    atomicSub(p.u + 6, 2u);
    // A CAS increment loop (the pattern of reduction.cuh's portable path).
    uint old = p.u[7];
    uint assumed;
    do {
        assumed = old;
        old = atomicCAS(p.u + 7, assumed, assumed + 3u);
    } while (old != assumed);
    atomicExch(p.u + 8, g);
    // atomicCAS returns the value found when it differs from cmp.
    uint seen = atomicCAS(p.u + 9, 0xdeadbeefu, 5u);
    if (seen != 0u) {
        atomicOr(p.u + 10, 1u);  // u[9] stays 0, so this never happens
    }
    int sg = int(g) - 500;
    atomicMax(p.s + 0, sg);
    atomicMin(p.s + 1, sg);
    atomicAdd(p.s + 2, sg);
    atomicSub(p.s + 3, sg);

    SP1_SHARED_ARRAY(uint, tg, [9]);
    if (threadIdx.x < 9) {
        tg[threadIdx.x] = threadIdx.x == 2 ? 0xffffffffu : (threadIdx.x == 5 ? 0xffffffffu : 0u);
    }
    __syncthreads();
    atomicAdd(tg + 0, threadIdx.x);
    atomicMax(tg + 1, threadIdx.x);
    atomicMin(tg + 2, threadIdx.x + 9u);
    atomicOr(tg + 3, 1u << (threadIdx.x % 32u));
    atomicXor(tg + 4, threadIdx.x);
    atomicAnd(tg + 5, ~(1u << (threadIdx.x % 31u)));
    atomicSub(tg + 6, 1u);
    uint o2 = tg[7];
    uint a2;
    do {
        a2 = o2;
        o2 = atomicCAS(tg + 7, a2, a2 + 1u);
    } while (o2 != a2);
    atomicExch(tg + 8, 77u);
    __syncthreads();
    if (threadIdx.x < 9) {
        p.groups[blockIdx.x * 9 + threadIdx.x] = tg[threadIdx.x];
    }
}

// ---------------------------------------------------------------------------------------------
// Fault word
// ---------------------------------------------------------------------------------------------

struct FaultParams {
    device uint* out;  // 1 word per thread
    uint n;  // threads
    uint assert_thread;  // SP1_ASSERT fails here (n: never)
    uint trap_thread;  // SP1_TRAP here (n: never)
    uint index_limit;  // clamp_index(g, index_limit)
    uint custom_thread;  // raises FAULT_KERNEL_BASE << 1 here (n: never)
};

SP1_FN uint helper_that_traps(sp1::fault f, uint g, uint trap_thread) {
    switch (g == trap_thread ? 1u : 0u) {
        case 0:
            return g;
        default:
            SP1_TRAP(f);
            return 0;
    }
}

kernel void f3_fault(constant FaultParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_KERNEL_INDEX_ARGS) {
    const sp1::fault f = SP1_FAULT;
    uint g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= p.n) {
        return;
    }
    if (!sp1::require_simd32(f, sp1_simd_width)) {
        return;
    }
    uint r = helper_that_traps(f, g, p.trap_thread);
    if (!SP1_ASSERT(f, g != p.assert_thread)) {
        r = 0xffffffffu;
    }
    r += sp1::clamp_index(f, g, p.index_limit) << 16;
    f.check(g != p.custom_thread, sp1::FAULT_KERNEL_BASE << 1);
    p.out[g] = r;
}

// ---------------------------------------------------------------------------------------------
// Pointer tables
// ---------------------------------------------------------------------------------------------

struct PtrParams {
    const device PtrBox<const uint>* table;  // TABLE_LEN boxes
    const device ulong* addrs;  // the same pointers as raw gpuAddresses
    device PtrBox<uint>* out_box;  // one box: where to write
    uint n;  // elements per target
};

kernel void f3_ptrbox(constant PtrParams& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    uint g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= p.n) {
        return;
    }
    uint acc = 0;
    for (uint t = 0; t < 3; t++) {
        acc = acc * 31u + p.table[t].p[g];
        acc = acc * 7u + sp1::ptr_from_addr<const uint>(p.addrs[t])[g];
    }
    p.out_box[0].p[g] = acc;
}

// ---------------------------------------------------------------------------------------------
// Threadgroup memory and barriers: a block reduction in the shape of reduce.cuh
// ---------------------------------------------------------------------------------------------

struct SmemParams {
    device const uint* in;
    device uint* out;  // 2 words per block: dynamic-smem sum and static-smem sum
};

kernel void f3_smem(constant SmemParams& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const sp1::launch_ctx ctx = SP1_LAUNCH_CTX;
    SP1_EXTERN_SHARED(uint, partials);
    SP1_SHARED_ARRAY(uint, staged, [1024]);
    SP1_SHARED_VAR(uint, total);
    auto block = cg::this_thread_block(ctx);
    auto tile = cg::tiled_partition<32>(block);
    uint v = p.in[blockIdx.x * blockDim.x + threadIdx.x];
    // Reversed staging through static threadgroup memory, then a barrier.
    staged[block.size() - 1 - block.thread_rank()] = v;
    if (block.thread_rank() == 0) {
        total = 0;
    }
    __syncthreads();
    uint w = staged[block.thread_rank()];
    w = cg::reduce(tile, w, WrapAdd());
    if (tile.thread_rank() == 0) {
        partials[tile.meta_group_rank()] = w;
    }
    block.sync();
    for (uint stride = tile.meta_group_size() / 2; stride > 0; stride /= 2) {
        if (block.thread_rank() < stride) {
            partials[block.thread_rank()] += partials[block.thread_rank() + stride];
        }
        __syncthreads();
    }
    atomicAdd(&total, v);
    __syncthreads();
    if (block.thread_rank() == 0) {
        p.out[2 * blockIdx.x] = partials[0];
        p.out[2 * blockIdx.x + 1] = total;
    }
}

// ---------------------------------------------------------------------------------------------
// __threadfence: the last-threadgroup counter (PLAN 4.9; logup_gkr/round.cu's finalize shape)
// ---------------------------------------------------------------------------------------------

struct FenceParams {
    device const uint* in;
    device uint* partials;  // one per threadgroup
    device uint* counter;  // 1 word, 0 at start
    device uint* out;  // 1 word: the sum, written by the last threadgroup
};

kernel void f3_fence(constant FenceParams& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    const sp1::launch_ctx ctx = SP1_LAUNCH_CTX;
    auto block = cg::this_thread_block(ctx);
    auto tile = cg::tiled_partition<32>(block);
    SP1_SHARED_ARRAY(uint, warp_sums, [32]);
    uint v = p.in[blockIdx.x * blockDim.x + threadIdx.x];
    v = cg::reduce(tile, v, WrapAdd());
    if (tile.thread_rank() == 0) {
        warp_sums[tile.meta_group_rank()] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint s = 0;
        for (uint i = 0; i < tile.meta_group_size(); i++) {
            s += warp_sums[i];
        }
        p.partials[blockIdx.x] = s;
        __threadfence();
        uint ticket = atomicAdd(p.counter, 1u);
        if (ticket == gridDim.x - 1) {
            // The last threadgroup: every other one has published its partial.
            __threadfence();
            uint total = 0;
            for (uint b = 0; b < gridDim.x; b++) {
                total += reinterpret_cast<device volatile uint*>(p.partials)[b];
            }
            p.out[0] = total;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Integer intrinsics
// ---------------------------------------------------------------------------------------------

struct IntrinsicParams {
    device const ulong* in;  // 1 value per thread
    device uint* out;  // 13 words per thread
};

kernel void f3_intrinsics(constant IntrinsicParams& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    uint g = blockIdx.x * blockDim.x + threadIdx.x;
    ulong x = __ldg(p.in + g);
    ulong y = __ldcg(p.in + (g ^ 1u));
    uint a = uint(x);
    uint b = uint(y);
    device uint* o = p.out + 13 * g;
    o[0] = uint(__popc(a));
    o[1] = uint(__popcll(x));
    o[2] = uint(__clz(a));
    o[3] = uint(__clzll(x));
    o[4] = __brev(a);
    ulong br = __brevll(x);
    o[5] = uint(br >> 32);
    o[6] = uint(__ffs(a));
    o[7] = uint(__ffsll(x));
    o[8] = __umulhi(a, b);
    ulong h = __umul64hi(x, y);
    o[9] = uint(h);
    o[10] = uint(h >> 32);
    o[11] = uint(__mulhi(int(a), int(b)));
    o[12] = uint(br);
    printf("removed %u", a);  // printf compiles to nothing
}
