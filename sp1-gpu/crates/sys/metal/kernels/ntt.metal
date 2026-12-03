// The batched KoalaBear coset DFT of the Metal backend (docs/metal-port/PLAN.md, item X3).
//
// MSL port of `lib/ntt/kb_ntt.cu`, the portable coset DFT that HIP and SYCL run for
// `batch_coset_dft` in place of sppark's (`include/ntt/sppark.cuh:203-232`, `lib/sycl/ntt.cpp:302-
// 320`). The host side is `src/metal/dft.rs`, the twiddle tables `src/metal/ntt_tables.rs`.
//
// What it computes (sppark's `batch_coset_dft`): column c's n = 2^lg_n coefficients (natural
// order, column stride n) are multiplied by base^i, base = 3 * shift, zero-padded to
// N = n << lg_blowup, and the column's N evaluations land in the output (column stride N),
// bit-reversed (the DIF network's own order) or, after `kb_ntt_bit_reverse`, in natural order.
// The roots of unity are p3's (= sppark's) powers of the 2^24-th root 0x6ac49f88.
//
// The six kernels of `kb_ntt.cu`, in the same order of passes over memory:
// - `kb_ntt_powers`      (kbNttPowers):         the coset power tables pow_lo / pow_hi;
// - `kb_ntt_spread`      (kbNttSpread):         coefficients times coset powers, zero padding;
// - `kb_ntt_dif_first_K` (kbNttDifPassFirst<K>): the first global pass with the spread folded in;
// - `kb_ntt_dif_pass_K`  (kbNttDifPass<K>):      K DIF stages per pass, 2^K elements per thread;
// - `kb_ntt_dif_tile`    (kbNttDifTile):        the last LG_TILE stages in a 16 KiB threadgroup tile;
// - `kb_ntt_bit_reverse` (kbNttBitReverse):     natural-order output.
// K is 1..5 (KMAX = 5), one kernel each.
//
// Translation notes (PLAN section 4):
// - Every kernel takes one `constant P& p [[buffer(0)]]` (PLAN 3.3). CUDA's by-value `Twiddles`
//   struct (two device pointers) is passed as its two pointers `tw_top`, `tw_levels`.
// - Grid-stride loops keep CUDA's 64-bit element index (a batch can exceed 2^32 elements); the
//   thread index and the stride are 32-bit (the host caps the grid at 65,536 threadgroups).
// - `__shared__ kb31_t s[1 << LG_TILE]` is a 16 KiB threadgroup array (under the 32 KiB cap);
//   `__syncthreads` is `threadgroup_barrier(mem_threadgroup)`. The compat layer (compat.h) is not
//   included: these kernels need none of it, and its loops are not yet reviewed for --scan-loops.
// - The `#pragma unroll` loops over the 2^K-element register array become template recursion
//   (`Regs`, `Stages`, `Butterflies`, `Elems` below), so no loop touches a private array (R17,
//   PLAN 4.4).
// - No fault word: the kernels have no CUDA `assert`, and every index is in range by construction
//   (the host validates the shapes).
#include <metal_stdlib>

#include "fields/kb31.h"

using namespace metal;

namespace kbntt {

// Butterflies of half-size 2^m, m <= MAX_LEVEL: transforms of up to 2^(MAX_LEVEL + 1) elements.
constant constexpr uint MAX_LEVEL = 23;
// Levels up to CONTIGUOUS_LEVELS have a table of their own; the higher ones read the top level's
// table at a stride of at most 2^(MAX_LEVEL - CONTIGUOUS_LEVELS - 1) elements.
constant constexpr uint CONTIGUOUS_LEVELS = 20;
constant constexpr uint LG_TILE = 12;
constant constexpr uint LG_POW_LO = 11;

// Level m's twiddle w_{2^(m+1)}^j, j < 2^m, Montgomery form (`kb_ntt.cu` `twiddle`).
static inline __attribute__((always_inline)) kb31_t twiddle(device const kb31_t* top,
                                                            device const kb31_t* levels,
                                                            uint m,
                                                            uint j) {
    if (m <= CONTIGUOUS_LEVELS) return levels[((1u << m) - 1) + j];
    return top[j << (MAX_LEVEL - m)];
}

// base^e by square and multiply, starting from `one`.
static inline __attribute__((always_inline)) kb31_t mont_pow(kb31_t base, uint e, kb31_t one) {
    kb31_t r = one;
    while (e) {  // @sp1-loop: scalar square-and-multiply on two kb31_t values, no private array
        if (e & 1) r *= base;
        base *= base;
        e >>= 1;
    }
    return r;
}

}  // namespace kbntt

// ---------------------------------------------------------------------------------------------
// kb_ntt_powers: pow_lo[i] = base^i (i < 2^LG_POW_LO); pow_hi[i] = factor * step^i, i < hi_count,
// step = base^(2^LG_POW_LO).
// ---------------------------------------------------------------------------------------------

struct NttPowersParams {
    device kb31_t* pow_lo;
    device kb31_t* pow_hi;
    uint hi_count;
    kb31_t base;
    kb31_t step;
    kb31_t factor;
    kb31_t one;
};

kernel void kb_ntt_powers(constant NttPowersParams& p [[buffer(0)]],
                          uint t [[thread_position_in_grid]]) {
    if (t < (1u << kbntt::LG_POW_LO)) p.pow_lo[t] = kbntt::mont_pow(p.base, t, p.one);
    if (t < p.hi_count) p.pow_hi[t] = p.factor * kbntt::mont_pow(p.step, t, p.one);
}

// ---------------------------------------------------------------------------------------------
// kb_ntt_spread: out[c * N + i] = in[c * n + i] * base^i for i < n, zero for n <= i < N.
// ---------------------------------------------------------------------------------------------

struct NttSpreadParams {
    device kb31_t* out;
    device const kb31_t* in;
    uint lg_n;
    uint lg_ext;
    ulong total;
    device const kb31_t* pow_lo;
    device const kb31_t* pow_hi;
};

kernel void kb_ntt_spread(constant NttSpreadParams& p [[buffer(0)]],
                          uint gid [[thread_position_in_grid]],
                          uint gsize [[threads_per_grid]]) {
    const uint n = 1u << p.lg_n;
    const uint ext_mask = (1u << p.lg_ext) - 1;
    const uint lo_mask = (1u << kbntt::LG_POW_LO) - 1;
    // @sp1-loop: grid-stride loop over elements; scalar kb31_t values only, no private array
    for (ulong t = gid; t < p.total; t += gsize) {
        const uint i = uint(t) & ext_mask;
        kb31_t v = kb31_t(0u);
        if (i < n) {
            const ulong col = t >> p.lg_ext;
            v = p.in[(col << p.lg_n) + i];
            v *= p.pow_lo[i & lo_mask];
            v *= p.pow_hi[i >> kbntt::LG_POW_LO];
        }
        p.out[t] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// kb_ntt_dif_pass_K: K DIF stages, half-sizes 2^s down to 2^(s-K+1), over each column of 2^lg_n
// elements. Thread t owns the 2^K elements hi * 2^(s+1) + r * 2^(s-K+1) + lo, r < 2^K, of one
// column.
// ---------------------------------------------------------------------------------------------

struct NttDifPassParams {
    device kb31_t* data;
    uint lg_n;
    uint s;
    ulong total;
    device const kb31_t* tw_top;
    device const kb31_t* tw_levels;
};

// The thread's 2^K elements live in registers: `kb_ntt.cu` keeps them in `kb31_t v[R]` and walks
// it with `#pragma unroll` loops. Apple's front end unrolls those loops only after its scalar
// replacement pass, so the array stayed a private array in memory (stored and reloaded; the
// metallib link step then optimised it differently from the TU, which ir_scan --scan-metallib
// reports as a foreign body). Here every element is a separate template-indexed step, unrolled by
// template recursion before any optimisation, so no loop touches a private array at all (PLAN
// 4.4). `Regs<K>` is the 2^K Montgomery words.
template <int K>
struct Regs {
    uint w[1 << K];
};

struct Tw {
    device const kb31_t* top;
    device const kb31_t* levels;
};

// One butterfly of stage ST: elements r and r + hw, hw = 2^K >> (ST + 1), r the low element of
// butterfly Q (`kb_ntt.cu`'s r with `r & half == 0`); its twiddle index is
// j = ((r & (hw - 1)) << lg_lo) + lo, and r & (hw - 1) = Q % hw.
//
// Twiddles (O4, Wave 6): stage ST is level m = s - ST, and lg_lo = s - K + 1, so
// w_{2^(m+1)}^j = w_{2^(m+1)}^lo * w_{2^(K-ST)}^(Q % hw): the thread's `base` = w_{2^(m+1)}^lo
// (one table read for the first stage, then squared from stage to stage, since
// w_{2^m}^lo = (w_{2^(m+1)}^lo)^2) times a root of order 2^(K-ST) <= 32, read from level K-ST-1
// of the `levels` table (the same address in every thread). The product is the same field
// element as the table entry kb_ntt.cu reads (the tables are consecutive powers of one root,
// checked by tests/metal_ntt.rs), so the output is bit-identical; it replaces up to 2^(K-1)
// scattered table reads per stage (strided reads of `top` for m > CONTIGUOUS_LEVELS) by one.
template <int K, int ST, int Q, bool DONE = (Q >= (1 << K) / 2)>
struct Butterflies {
    static inline __attribute__((always_inline)) void run(thread Regs<K>& v, kb31_t base, Tw tw);
};

template <int K, int ST, bool DONE = (ST >= K)>
struct Stages {
    static inline __attribute__((always_inline)) void run(thread Regs<K>& v, kb31_t base, Tw tw) {
        Butterflies<K, ST, 0>::run(v, base, tw);
    }
};

template <int K, int ST>
struct Stages<K, ST, true> {
    static inline __attribute__((always_inline)) void run(thread Regs<K>&, kb31_t, Tw) {}
};

template <int K, int ST, int Q, bool DONE>
inline __attribute__((always_inline)) void Butterflies<K, ST, Q, DONE>::run(thread Regs<K>& v,
                                                                            kb31_t base, Tw tw) {
    constexpr int HW = (1 << K) >> (ST + 1);
    constexpr int R = (Q / HW) * (2 * HW) + (Q % HW);
    const kb31_t a = kb31_t(v.w[R]);
    const kb31_t b = kb31_t(v.w[R + HW]);
    v.w[R] = (a + b).val;
    kb31_t d = a - b;
    if (Q % HW == 0) {
        d *= base;
    } else {
        // w_{2^(K-ST)}^(Q % HW): level K - ST - 1 <= 4 of the contiguous table.
        d *= base * kbntt::twiddle(tw.top, tw.levels, uint(K - ST - 1), uint(Q % HW));
    }
    v.w[R + HW] = d.val;
    Butterflies<K, ST, Q + 1>::run(v, base, tw);
}

// After the last butterfly of stage ST: stage ST + 1, whose base is this one's square.
template <int K, int ST, int Q>
struct Butterflies<K, ST, Q, true> {
    static inline __attribute__((always_inline)) void run(thread Regs<K>& v, kb31_t base, Tw tw) {
        Stages<K, ST + 1>::run(v, base * base, tw);
    }
};

// Element-wise steps over r < 2^K: load from / store to x[r << lg_lo].
template <int K, int I = 0, bool DONE = (I >= (1 << K))>
struct Elems {
    static inline __attribute__((always_inline)) void load(thread Regs<K>& v,
                                                           device const kb31_t* x, uint lg_lo) {
        v.w[I] = x[ulong(I) << lg_lo].val;
        Elems<K, I + 1>::load(v, x, lg_lo);
    }
    static inline __attribute__((always_inline)) void store(thread const Regs<K>& v,
                                                            device kb31_t* x, uint lg_lo) {
        x[ulong(I) << lg_lo] = kb31_t(v.w[I]);
        Elems<K, I + 1>::store(v, x, lg_lo);
    }
    // Element I = coefficient (I << lg_lo) + lo of `src` times its coset power, for I < r_in;
    // zero padding above.
    static inline __attribute__((always_inline)) void load_coset(thread Regs<K>& v,
                                                                 device const kb31_t* src,
                                                                 uint lg_lo, uint lo, int r_in,
                                                                 device const kb31_t* pow_lo,
                                                                 device const kb31_t* pow_hi) {
        uint w = 0u;
        if (I < r_in) {
            const uint i = (uint(I) << lg_lo) + lo;
            kb31_t c = src[i];
            c *= pow_lo[i & ((1u << kbntt::LG_POW_LO) - 1)];
            c *= pow_hi[i >> kbntt::LG_POW_LO];
            w = c.val;
        }
        v.w[I] = w;
        Elems<K, I + 1>::load_coset(v, src, lg_lo, lo, r_in, pow_lo, pow_hi);
    }
};

template <int K, int I>
struct Elems<K, I, true> {
    static inline __attribute__((always_inline)) void load(thread Regs<K>&, device const kb31_t*,
                                                           uint) {}
    static inline __attribute__((always_inline)) void store(thread const Regs<K>&, device kb31_t*,
                                                            uint) {}
    static inline __attribute__((always_inline)) void load_coset(thread Regs<K>&,
                                                                 device const kb31_t*, uint, uint,
                                                                 int, device const kb31_t*,
                                                                 device const kb31_t*) {}
};

// Element-wise steps over r < 2^K on threadgroup memory (the tile kernel's register rounds).
template <int K, int I = 0, bool DONE = (I >= (1 << K))>
struct TgElems {
    static inline __attribute__((always_inline)) void load(thread Regs<K>& v,
                                                           threadgroup const kb31_t* x,
                                                           uint lg_lo) {
        v.w[I] = x[I << lg_lo].val;
        TgElems<K, I + 1>::load(v, x, lg_lo);
    }
    static inline __attribute__((always_inline)) void store(thread const Regs<K>& v,
                                                            threadgroup kb31_t* x, uint lg_lo) {
        x[I << lg_lo] = kb31_t(v.w[I]);
        TgElems<K, I + 1>::store(v, x, lg_lo);
    }
};

template <int K, int I>
struct TgElems<K, I, true> {
    static inline __attribute__((always_inline)) void load(thread Regs<K>&,
                                                           threadgroup const kb31_t*, uint) {}
    static inline __attribute__((always_inline)) void store(thread const Regs<K>&,
                                                            threadgroup kb31_t*, uint) {}
};

template <int K>
static inline __attribute__((always_inline)) void dif_pass(constant NttDifPassParams& p,
                                                           uint gid,
                                                           uint gsize) {
    const uint lg_lo = p.s - K + 1;
    const uint lo_mask = (1u << lg_lo) - 1;
    const uint hi_mask = (1u << (p.lg_n - 1 - p.s)) - 1;
    const Tw tw{p.tw_top, p.tw_levels};
    // @sp1-loop: grid-stride loop; the 2^K registers are loaded, transformed and stored by template recursion (no inner loop), inline field ops only
    for (ulong t = gid; t < p.total; t += gsize) {
        const uint lo = uint(t) & lo_mask;
        const uint hi = uint(t >> lg_lo) & hi_mask;
        const ulong col = t >> (p.lg_n - K);
        device kb31_t* x = p.data + (col << p.lg_n) + (ulong(hi) << (p.s + 1)) + lo;
        Regs<K> v;
        Elems<K>::load(v, x, lg_lo);
        Stages<K, 0>::run(v, kbntt::twiddle(tw.top, tw.levels, p.s, lo), tw);
        Elems<K>::store(v, x, lg_lo);
    }
}

// Plain (non-template) kernels around the inlined template body: an explicit template
// instantiation gets weak_odr linkage, which the metallib link step re-optimises (ir_scan
// --scan-metallib found the linked bodies differing from the TU's), so every kernel is a normal
// external definition.
#define KB_NTT_DIF_PASS(K)                                                                         \
    kernel void kb_ntt_dif_pass_##K(constant NttDifPassParams& p [[buffer(0)]],                    \
                                    uint gid [[thread_position_in_grid]],                          \
                                    uint gsize [[threads_per_grid]]) {                             \
        dif_pass<K>(p, gid, gsize);                                                                \
    }
KB_NTT_DIF_PASS(1)
KB_NTT_DIF_PASS(2)
KB_NTT_DIF_PASS(3)
KB_NTT_DIF_PASS(4)
KB_NTT_DIF_PASS(5)

// ---------------------------------------------------------------------------------------------
// kb_ntt_dif_first_K: the first global pass with the spread folded in: the K top stages
// (half-sizes 2^(lg_ext-1) down to 2^(lg_ext-K)) of each column of 2^lg_ext evaluations, reading
// the column's 2^lg_n coefficients from `in` times their coset powers, the zero padding implied
// (lg_ext - lg_n <= K: a thread's element r is coefficient r 2^(lg_ext-K) + lo, which is below n
// for r < R >> lg_blowup).
// ---------------------------------------------------------------------------------------------

struct NttDifFirstParams {
    device kb31_t* out;
    device const kb31_t* in;
    uint lg_n;
    uint lg_ext;
    ulong total;
    device const kb31_t* tw_top;
    device const kb31_t* tw_levels;
    device const kb31_t* pow_lo;
    device const kb31_t* pow_hi;
};

template <int K>
static inline __attribute__((always_inline)) void dif_first(constant NttDifFirstParams& p,
                                                            uint gid,
                                                            uint gsize) {
    constexpr int R = 1 << K;
    const uint lg_lo = p.lg_ext - K;
    const uint lo_mask = (1u << lg_lo) - 1;
    const int r_in = R >> (p.lg_ext - p.lg_n);
    const uint s = p.lg_ext - 1;
    const Tw tw{p.tw_top, p.tw_levels};
    // @sp1-loop: grid-stride loop; the 2^K registers are loaded, transformed and stored by template recursion (no inner loop), inline field ops only
    for (ulong t = gid; t < p.total; t += gsize) {
        const uint lo = uint(t) & lo_mask;
        const ulong col = t >> lg_lo;
        device const kb31_t* src = p.in + (col << p.lg_n);
        device kb31_t* x = p.out + (col << p.lg_ext) + lo;
        Regs<K> v;
        Elems<K>::load_coset(v, src, lg_lo, lo, r_in, p.pow_lo, p.pow_hi);
        Stages<K, 0>::run(v, kbntt::twiddle(tw.top, tw.levels, s, lo), tw);
        Elems<K>::store(v, x, lg_lo);
    }
}

#define KB_NTT_DIF_FIRST(K)                                                                        \
    kernel void kb_ntt_dif_first_##K(constant NttDifFirstParams& p [[buffer(0)]],                  \
                                     uint gid [[thread_position_in_grid]],                         \
                                     uint gsize [[threads_per_grid]]) {                            \
        dif_first<K>(p, gid, gsize);                                                               \
    }
KB_NTT_DIF_FIRST(1)
KB_NTT_DIF_FIRST(2)
KB_NTT_DIF_FIRST(3)
KB_NTT_DIF_FIRST(4)
KB_NTT_DIF_FIRST(5)

// ---------------------------------------------------------------------------------------------
// kb_ntt_dif_tile: the DIF stages with half-sizes 2^(lg_top-1) down to 1 within each tile of
// 2^lg_top contiguous elements, in threadgroup memory. Launched with `TILE_THREADS` (256, O4) or
// the pipeline's limit when that is lower; any thread count up to 512 works. A full tile with
// 256 threads takes `tile_rounds<4>` (O4: three rounds of four stages in registers), anything
// else the radix-4 loop of `kb_ntt.cu`.
// ---------------------------------------------------------------------------------------------

struct NttDifTileParams {
    device kb31_t* data;
    uint lg_top;
    ulong tiles;
    device const kb31_t* tw_top;
    device const kb31_t* tw_levels;
};

// O4 (Wave 6): a full tile (2^12 elements) with 2^(12 - K) threads runs the 12 stages as rounds of
// K stages in registers, 2^K elements per thread (the dif_pass layout inside the tile: the round
// with top level s has lg_lo = s - K + 1 and the thread's elements hi 2^(s+1) + r 2^lg_lo + lo),
// exchanging through threadgroup memory between rounds, with the twiddles of dif_pass (one table
// read per round, squared per stage, times roots of order <= 2^K). The last round has
// 12 mod K stages when K does not divide 12 (not instantiated). Same butterflies on the same
// elements as the radix-4 loop of kb_ntt_dif_tile, so the same output (tests/metal_ntt.rs checks
// it against p3).
template <int K>
static inline __attribute__((always_inline)) void tile_rounds(constant NttDifTileParams& p,
                                                              threadgroup kb31_t* s, uint tid,
                                                              uint group, uint groups) {
    static_assert(kbntt::LG_TILE % K == 0, "whole rounds");
    constexpr uint THREADS = 1u << (kbntt::LG_TILE - K);
    constexpr uint TILE = 1u << kbntt::LG_TILE;
    const Tw tw{p.tw_top, p.tw_levels};
    // @sp1-loop: one tile per iteration (uniform per threadgroup); registers by template recursion, threadgroup memory
    for (ulong b = group; b < p.tiles; b += groups) {
        device kb31_t* x = p.data + b * TILE;
        // @sp1-loop: tile load, no private array
        for (uint i = tid; i < TILE; i += THREADS) s[i] = x[i];
        // @sp1-loop: register rounds (uniform trip count, barriers inside); the 2^K registers by template recursion
        for (int st = int(kbntt::LG_TILE) - 1; st >= 0; st -= K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint top_level = uint(st);
            const uint lg_lo = top_level - uint(K - 1);
            const uint lo = tid & ((1u << lg_lo) - 1);
            const uint hi = tid >> lg_lo;
            threadgroup kb31_t* e = s + (hi << (top_level + 1)) + lo;
            Regs<K> v;
            TgElems<K>::load(v, e, lg_lo);
            Stages<K, 0>::run(v, kbntt::twiddle(p.tw_top, p.tw_levels, top_level, lo), tw);
            TgElems<K>::store(v, e, lg_lo);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // @sp1-loop: tile store, no private array
        for (uint i = tid; i < TILE; i += THREADS) x[i] = s[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[max_total_threads_per_threadgroup(512)]]
kernel void kb_ntt_dif_tile(constant NttDifTileParams& p [[buffer(0)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint group [[threadgroup_position_in_grid]],
                            uint groups [[threadgroups_per_grid]]) {
    threadgroup kb31_t s[1u << kbntt::LG_TILE];
    const uint tile = 1u << p.lg_top;
    device const kb31_t* top = p.tw_top;
    device const kb31_t* levels = p.tw_levels;
    // O4 (Wave 6): a full tile (2^12 elements) with the host's 512 threads runs the 12 stages as
    // four rounds of TILE_K = 3 stages in registers, eight elements per thread (the dif_pass
    // layout inside the tile: round with top level s has lg_lo = s - 2, the thread's elements
    // hi 2^(s+1) + r 2^lg_lo + lo), exchanging through threadgroup memory between rounds, with the
    // twiddles of dif_pass (one table read per round, squared per stage, times roots of order <= 8).
    // Same butterflies on the same elements as the radix-4 loop below, so the same output
    // (tests/metal_ntt.rs checks it against p3). Any other tile size or thread count takes the loop.
    if (p.lg_top == kbntt::LG_TILE && threads == (1u << (kbntt::LG_TILE - 4))) {
        tile_rounds<4>(p, s, tid, group, groups);
        return;
    }
    // @sp1-loop: one tile per iteration (uniform per threadgroup); threadgroup memory and scalar kb31_t values only
    for (ulong b = group; b < p.tiles; b += groups) {
        device kb31_t* x = p.data + b * tile;
        // @sp1-loop: tile load, no private array
        for (uint i = tid; i < tile; i += threads) s[i] = x[i];
        // Two stages at a time (radix 4): half the barriers and the threadgroup memory passes.
        // Stages m and m - 1 combine the four elements i0 + {0, h/2, h, 3h/2}, h = 2^m.
        int m = int(p.lg_top) - 1;
        // @sp1-loop: radix-4 stage pairs; scalar kb31_t values and threadgroup memory only
        for (; m >= 1; m -= 2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint h = 1u << m, q = h >> 1;
            // @sp1-loop: butterflies of one stage pair, scalar values only
            for (uint g = tid; g < tile / 4; g += threads) {
                const uint lo = g & (q - 1);
                const uint i0 = ((g >> (m - 1)) << (m + 1)) | lo;
                const kb31_t a0 = s[i0], a1 = s[i0 + q], a2 = s[i0 + h], a3 = s[i0 + h + q];
                // Stage m: (a0, a2) at j = lo, (a1, a3) at j = lo + q.
                const kb31_t b0 = a0 + a2, b1 = a1 + a3;
                kb31_t b2 = a0 - a2, b3 = a1 - a3;
                b2 *= kbntt::twiddle(top, levels, uint(m), lo);
                b3 *= kbntt::twiddle(top, levels, uint(m), lo + q);
                // Stage m - 1: (b0, b1) and (b2, b3), both at j = lo.
                const kb31_t w = kbntt::twiddle(top, levels, uint(m - 1), lo);
                kb31_t c1 = b0 - b1, c3 = b2 - b3;
                c1 *= w;
                c3 *= w;
                s[i0] = b0 + b1;
                s[i0 + q] = c1;
                s[i0 + h] = b2 + b3;
                s[i0 + h + q] = c3;
            }
        }
        if (m == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const kb31_t w0 = kbntt::twiddle(top, levels, 0u, 0u);
            // @sp1-loop: last radix-2 stage, scalar values only
            for (uint pi = tid; pi < tile / 2; pi += threads) {
                const uint i0 = pi << 1;
                const kb31_t a = s[i0];
                const kb31_t c = s[i0 + 1];
                s[i0] = a + c;
                kb31_t d = a - c;
                d *= w0;
                s[i0 + 1] = d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // @sp1-loop: tile store, no private array
        for (uint i = tid; i < tile; i += threads) x[i] = s[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// kb_ntt_bit_reverse: the bit-reversal permutation of every column of 2^lg_n elements, in place.
// ---------------------------------------------------------------------------------------------

struct NttBitReverseParams {
    device kb31_t* data;
    uint lg_n;
    ulong total;
};

kernel void kb_ntt_bit_reverse(constant NttBitReverseParams& p [[buffer(0)]],
                               uint gid [[thread_position_in_grid]],
                               uint gsize [[threads_per_grid]]) {
    const uint mask = (1u << p.lg_n) - 1;
    // @sp1-loop: grid-stride swap loop, scalar values only
    for (ulong t = gid; t < p.total; t += gsize) {
        const uint i = uint(t) & mask;
        const uint j = p.lg_n ? reverse_bits(i) >> (32 - p.lg_n) : 0u;
        if (i < j) {
            device kb31_t* x = p.data + ((t >> p.lg_n) << p.lg_n);
            const kb31_t tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;
        }
    }
}
