// Poseidon2 over KoalaBear, width 16 (x^3 S-box, 8 full and 20 partial rounds), for the Metal
// backend (docs/metal-port/PLAN.md section 6, item X1).
//
// MSL port of `include/poseidon2/poseidon2_kb31_16_fast.cuh` (its SP1_PORTABLE paths, the ones HIP
// compiles) with the constants of `include/poseidon2/poseidon2_kb31_16.cuh`. Both permutations below
// are bit-exact with `poseidon2::Hasher<poseidon2_kb31_16::KoalaBear>::permute` and with Plonky3's
// `Poseidon2<KoalaBear, Poseidon2ExternalMatrixGeneral, DiffusionMatrixKoalaBear, 16, 3>` (SP1's
// `my_kb_16_perm()`): the state in and out is 16 Montgomery words in [0, p), and every
// intermediate value is the same field element.
//
// - `permute(s)`: one thread per state (leaf hashing, large Merkle layers).
// - `quad::permute(x, ctx)`: four SIMD lanes per state; lane j of an aligned quad holds elements
//   4j..4j+3 (small, latency-bound Merkle layers; later the warp-cooperative challenger).
//   `quad::permute_rolled` is the same with its rounds in a loop (O5: the GKR round finalize).
//
// Differences from the CUDA fast path, none visible in the results (every state word between
// rounds is the same field element as Plonky3's; only its 32-bit representative may differ):
// - The one-thread permutation (O4, Wave 6) keeps the state lazily reduced between partial rounds,
//   in [0, 2p + 2^15 + 16) (below 2^32), and reduces it to [0, p) before the last external
//   rounds; the external rounds and the quad version keep every value reduced in [0, p).
// - Its internal layer uses that REDC is linear mod p: s_i' = REDC(S + d'_i s_i) =
//   REDC(S) + REDC(d'_i s_i), with S the 64-bit sum of the 16 words and
//   d' = (-2 as 2 (2p - s_0), 1, 2, 4, ..., 2^13, 2^15) (CUDA's form). REDC(S) is computed once per
//   round, and REDC(2^k s_i) needs no 64-bit add: its words are (s_i << k, s_i >> (32 - k)).
//   Both are the signed REDC without its final conditional add (`redc_lazy`: hi - u + p).
// - Its S-box squares lazily (`cube_lz`): x^2 lands in (0, 1.5p), x^3 is reduced.
// - Its products are one 64-bit multiply split into words (PLAN 4.3: measured faster for this
//   kernel, O4: 0.712 -> 0.833 G perms/s with the two changes above). The quad version and kb31.h
//   use the 32-bit `mul` + `mulhi`.
// - LH1 (Wave 7) removes ALU work, which bounds this kernel (the multiplies run beside it), without
//   changing any field element: REDC(2^k s_i) takes m = s_i (MU 2^k) directly and adds the shared
//   REDC(S) + p once per round; the S-box's last reduction is min(r, r + p); the partial rounds'
//   S-box outputs stay lazy in (0, 2p) (int_layer takes them); the external layer that feeds the
//   partial rounds leaves words 1..15 in [0, 2p); and the state leaves the partial rounds with one
//   subtraction, in [0, p + 2^15 + 16), which ext_round's input bound covers.
// - The quad version reads the external round constants from a table the caller provides
//   (threadgroup memory in the Merkle kernels, as CUDA's KBQUAD_SETUP does).
//
// Every function is SP1_FN (always_inline, internal linkage) and every loop over the state is
// unrolled (PLAN 4.4: no out-of-line helper, no private array stored in a non-unrolled loop).
#pragma once

#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"

namespace p2kb {

constant constexpr uint WIDTH = 16;
constant constexpr uint RATE = 8;
constant constexpr uint DIGEST_WIDTH = 8;
constant constexpr uint ROUNDS_F = 8;
constant constexpr uint ROUNDS_P = 20;
constant constexpr uint P = kb31_t::MOD;

// The round constants of poseidon2_kb31_16.cuh in Montgomery form (folded at compile time).
#define P2KB_RC(x) kb31_t::to_monty(x##u)
// External rounds, round r at [16 r, 16 r + 16).
constant uint EXT_RC[ROUNDS_F * WIDTH] = {
    P2KB_RC(2128964168), P2KB_RC(288780357), P2KB_RC(316938561), P2KB_RC(2126233899),
    P2KB_RC(426817493), P2KB_RC(1714118888), P2KB_RC(1045008582), P2KB_RC(1738510837),
    P2KB_RC(889721787), P2KB_RC(8866516), P2KB_RC(681576474), P2KB_RC(419059826),
    P2KB_RC(1596305521), P2KB_RC(1583176088), P2KB_RC(1584387047), P2KB_RC(1529751136),
    P2KB_RC(1863858111), P2KB_RC(1072044075), P2KB_RC(517831365), P2KB_RC(1464274176),
    P2KB_RC(1138001621), P2KB_RC(428001039), P2KB_RC(245709561), P2KB_RC(1641420379),
    P2KB_RC(1365482496), P2KB_RC(770454828), P2KB_RC(693167409), P2KB_RC(757905735),
    P2KB_RC(136670447), P2KB_RC(436275702), P2KB_RC(525466355), P2KB_RC(1559174242),
    P2KB_RC(1030087950), P2KB_RC(869864998), P2KB_RC(322787870), P2KB_RC(267688717),
    P2KB_RC(948964561), P2KB_RC(740478015), P2KB_RC(679816114), P2KB_RC(113662466),
    P2KB_RC(2066544572), P2KB_RC(1744924186), P2KB_RC(367094720), P2KB_RC(1380455578),
    P2KB_RC(1842483872), P2KB_RC(416711434), P2KB_RC(1342291586), P2KB_RC(1692058446),
    P2KB_RC(1493348999), P2KB_RC(1113949088), P2KB_RC(210900530), P2KB_RC(1071655077),
    P2KB_RC(610242121), P2KB_RC(1136339326), P2KB_RC(2020858841), P2KB_RC(1019840479),
    P2KB_RC(678147278), P2KB_RC(1678413261), P2KB_RC(1361743414), P2KB_RC(61132629),
    P2KB_RC(1209546658), P2KB_RC(64412292), P2KB_RC(1936878279), P2KB_RC(1980661727),
    P2KB_RC(1139268644), P2KB_RC(630873441), P2KB_RC(669538875), P2KB_RC(462500858),
    P2KB_RC(876500520), P2KB_RC(1214043330), P2KB_RC(383937013), P2KB_RC(375087302),
    P2KB_RC(636912601), P2KB_RC(307200505), P2KB_RC(390279673), P2KB_RC(1999916485),
    P2KB_RC(1518476730), P2KB_RC(1606686591), P2KB_RC(1410677749), P2KB_RC(1581191572),
    P2KB_RC(1004269969), P2KB_RC(143426723), P2KB_RC(1747283099), P2KB_RC(1016118214),
    P2KB_RC(1749423722), P2KB_RC(66331533), P2KB_RC(1177761275), P2KB_RC(1581069649),
    P2KB_RC(1851371119), P2KB_RC(852520128), P2KB_RC(1499632627), P2KB_RC(1820847538),
    P2KB_RC(150757557), P2KB_RC(884787840), P2KB_RC(619710451), P2KB_RC(1651711087),
    P2KB_RC(505263814), P2KB_RC(212076987), P2KB_RC(1482432120), P2KB_RC(1458130652),
    P2KB_RC(382871348), P2KB_RC(417404007), P2KB_RC(2066495280), P2KB_RC(1996518884),
    P2KB_RC(902934924), P2KB_RC(582892981), P2KB_RC(1337064375), P2KB_RC(1199354861),
    P2KB_RC(2102596038), P2KB_RC(1533193853), P2KB_RC(1436311464), P2KB_RC(2012303432),
    P2KB_RC(839997195), P2KB_RC(1225781098), P2KB_RC(2011967775), P2KB_RC(575084315),
    P2KB_RC(1309329169), P2KB_RC(786393545), P2KB_RC(995788880), P2KB_RC(1702925345),
    P2KB_RC(1444525226), P2KB_RC(908073383), P2KB_RC(1811535085), P2KB_RC(1531002367),
    P2KB_RC(1635653662), P2KB_RC(1585100155), P2KB_RC(867006515), P2KB_RC(879151050),
};
// Partial rounds.
constant uint INT_RC[ROUNDS_P] = {
    P2KB_RC(1423960925), P2KB_RC(2101391318), P2KB_RC(1915532054), P2KB_RC(275400051),
    P2KB_RC(1168624859), P2KB_RC(1141248885), P2KB_RC(356546469), P2KB_RC(1165250474),
    P2KB_RC(1320543726), P2KB_RC(932505663), P2KB_RC(1204226364), P2KB_RC(1452576828),
    P2KB_RC(1774936729), P2KB_RC(926808140), P2KB_RC(1184948056), P2KB_RC(1186493834),
    P2KB_RC(843181003), P2KB_RC(185193011), P2KB_RC(452207447), P2KB_RC(510054082),
};
#undef P2KB_RC

// ---- Field operations on reduced Montgomery words ----

// v in [0, 2p) -> v mod p (unsigned min(v, v - p): one subtract and one min).
SP1_FN uint fsub(uint v) { return metal::min(v, v - P); }

SP1_FN uint add(uint a, uint b) { return fsub(a + b); }

SP1_FN uint cube(uint x) {
    const uint x2 = kb31_t::mul_raw(x, x);
    return kb31_t::mul_raw(x2, x);
}

// x * 2^-32 mod p, reduced, for x < p 2^32.
SP1_FN uint reduce(ulong x) { return kb31_t::monty_reduce(x); }

// (hi 2^32 + lo) 2^-32 mod p for any 64-bit value, lazily: the signed REDC (kb31_t::redc) without
// its conditional add. u = mulhi(lo MOD^-1, p) < p and the exact quotient is hi - u, so the result
// hi - u + p lies in (hi, hi + p] (no wrap for hi < 2^32 - p).
SP1_FN uint redc_lazy(uint lo, uint hi) {
    const uint u = metal::mulhi(lo * kb31_t::MONTY_MU, P);
    return hi - u + P;
}

// x^3 for x < p + 2^16, reduced to [0, p): x^2 lazily in (0, p + x^2 / 2^32] (below 1.5 p), then
// the reduced product x^2 * x (its high word is below 0.75 p < p, kb31_t::redc's precondition).
// The products are 64-bit multiplies (see the header comment).
// With LAZY_OUT the result is left in (0, 2p): r + p for the signed quotient r in (-p, p).
// Otherwise min(r, r + p) (r wraps when negative, and then r + p is the smaller word).
template <bool LAZY_OUT = false>
SP1_FN uint cube_lz(uint x) {
    const ulong x2w = ulong(x) * ulong(x);
    const uint x2 = redc_lazy(uint(x2w), uint(x2w >> 32));
    const ulong x3w = ulong(x2) * ulong(x);
    const uint r = uint(x3w >> 32) - metal::mulhi(uint(x3w) * kb31_t::MONTY_MU, P);
    return LAZY_OUT ? r + P : metal::min(r, r + P);
}

// Plonky3's 4x4 MDS block (`mdsLightPermutation4x4`): [[2,3,1,1],[1,2,3,1],[1,1,2,3],[3,1,1,2]].
SP1_FN void mds4(thread uint& s0, thread uint& s1, thread uint& s2, thread uint& s3) {
    const uint t01 = add(s0, s1);
    const uint t23 = add(s2, s3);
    const uint t0123 = add(t01, t23);
    const uint t01123 = add(t0123, s1);
    const uint t01233 = add(t0123, s3);
    const uint n3 = add(t01233, add(s0, s0));
    const uint n1 = add(t01123, add(s2, s2));
    s0 = add(t01123, t01);
    s2 = add(t01233, t23);
    s1 = n1;
    s3 = n3;
}

// ---- One thread per state ----

// The external linear layer: the 4x4 block on each quarter, then each element plus the sum of the
// elements at its position in every quarter. In: [0, p). Out: [0, p), or with LAZY (only before
// the partial rounds, whose int_layer takes any word for s_1..s_15) s_1..s_15 in [0, 2p).
template <bool LAZY = false>
SP1_FN void ext_layer(thread uint (&s)[WIDTH]) {
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint i = 0; i < WIDTH; i += 4) {
        mds4(s[i], s[i + 1], s[i + 2], s[i + 3]);
    }
    uint sums[4];
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < 4; k++) {
        sums[k] = add(add(s[k], s[4 + k]), add(s[8 + k], s[12 + k]));
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint i = 0; i < WIDTH; i++) {
        s[i] = (LAZY && i != 0) ? s[i] + sums[i & 3] : add(s[i], sums[i & 3]);
    }
}

// The internal linear layer (DiffusionMatrixKoalaBear): s_i' = 2^-32 (d_i s_i + sum s) with
// d = (-2, 1, 2, 4, ..., 2^13, 2^15), on the Montgomery words, as REDC(S) + REDC(d'_i s_i) (see the
// header comment).
// In: s_0 in (0, 2p) (the lazy S-box output), s_1..s_15 in [0, 2^32). Out: s_0 in [0, p + 32),
// s_1..s_15 in [0, 2p + 2^15 + 16) (below 2^32), the same field elements as the reduced layer's.
SP1_FN void int_layer(thread uint (&s)[WIDTH]) {
    ulong sum = 0;
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint i = 0; i < WIDTH; i++) {
        sum += ulong(s[i]);
    }
    // S < 16 2^32, so its high word is below 16 and a = REDC(S) + p lies in (0, p + 16).
    const uint a = redc_lazy(uint(sum), uint(sum >> 32));
    // a + redc_lazy(lo, hi) = (a + p) + hi - mulhi(lo MU, p): a + p once per round.
    const uint ap = a + P;
    // -2 s_0 as 2 (2p - s_0) (d0 in (0, 2p), so 2 d0 is a 33-bit value with words (d0 << 1,
    // d0 >> 31), and (d0 << 1) MU = d0 (MU << 1) mod 2^32); s_0' < 2p + 17, reduced once.
    const uint d0 = 2 * P - s[0];
    s[0] = fsub(ap + (d0 >> 31) - metal::mulhi(d0 * (kb31_t::MONTY_MU << 1), P));
    s[1] = ap - metal::mulhi(s[1] * kb31_t::MONTY_MU, P);
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint i = 2; i < WIDTH; i++) {
        // k = i - 1, and 15 for the last word; s_i 2^k < 2^47 has the words (s_i << k,
        // s_i >> (32 - k)), and (s_i << k) MU = s_i (MU << k) mod 2^32 (a compile-time constant).
        const uint k = i == WIDTH - 1 ? 15u : i - 1;
        s[i] = ap + (s[i] >> (32 - k)) - metal::mulhi(s[i] * (kb31_t::MONTY_MU << k), P);
    }
}

// In: s_i < p + 2^15 + 16 (so s_i + c < 2^32 and the S-box input is below p + 2^15 + 16).
template <bool LAZY = false>
SP1_FN void ext_round(thread uint (&s)[WIDTH], uint r) {
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint i = 0; i < WIDTH; i++) {
        s[i] = cube_lz(add(s[i], EXT_RC[r * WIDTH + i]));
    }
    ext_layer<LAZY>(s);
}

// The permutation, in place. In and out: 16 words in [0, p).
SP1_FN void permute(thread uint (&s)[WIDTH]) {
    ext_layer(s);
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint r = 0; r < ROUNDS_F / 2 - 1; r++) {
        ext_round(s, r);
    }
    // s_0 in [0, p), s_1..s_15 in [0, 2p): int_layer's input.
    ext_round<true>(s, ROUNDS_F / 2 - 1);
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint r = 0; r < ROUNDS_P; r++) {
        // s_0 < p + 32 (reduced on entry, then int_layer's bound): s_0 + c < 2p + 32 and the
        // S-box input below p + 32; its output stays lazy in (0, 2p).
        s[0] = cube_lz<true>(add(s[0], INT_RC[r]));
        int_layer(s);
    }
    // s_0 < p + 32 -> [0, p); s_1..s_15 < 2p + 2^15 + 16 -> [0, p + 2^15 + 16) (ext_round's input).
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint i = 0; i < WIDTH; i++) {
        s[i] = fsub(s[i]);
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint r = ROUNDS_F / 2; r < ROUNDS_F; r++) {
        ext_round(s, r);
    }
}

// The leaf digest of row `row` of a column-major `widths x height` matrix: Plonky3's
// PaddingFreeSponge<16, 8, 8> (overwrite mode, rate 8; a short last block overwrites only its own
// elements), as CUDA's leafHashKbFast. Returns the state; the digest is its first 8 words.
// `Idx` is the type of the row and element offsets: `ulong`, or `uint` when the caller knows that
// (widths + RATE) * height fits in 32 bits (LH1: the 64-bit offset arithmetic costs the leaf
// kernel about 3 % in this ALU-bound loop).
template <typename Idx>
SP1_FN void hash_row(thread uint (&s)[WIDTH], const device uint* input, Idx row, Idx widths,
                     Idx height) {
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint i = 0; i < WIDTH; i++) {
        s[i] = 0;
    }
    const device uint* col = input + row;
    Idx j = 0;
    // @sp1-loop: stores precede the inlined permute; tiers A/S/P = 0 at every setting
    for (; j + RATE <= widths; j += RATE) {
#pragma unroll
        // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
        for (uint k = 0; k < RATE; k++) {
            s[k] = col[(j + k) * height];
        }
        permute(s);
    }
    const Idx rem = widths - j;
    if (rem != 0) {
#pragma unroll
        // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
        for (uint k = 0; k < RATE; k++) {
            if (Idx(k) < rem) {
                s[k] = col[(j + k) * height];
            }
        }
        permute(s);
    }
}

// ---- Four lanes per state ----

namespace quad {

// `rc` holds EXT_RC (128 words; any address space). `j` is the lane's position in its aligned quad
// of SIMD lanes and `lane` its SIMD lane. Every lane of a quad must take part in every call.
template <typename RcPtr>
struct ctx {
    RcPtr rc;
    uint j;
    uint lane;
};

// The value of `v` in the lane `lane ^ M` (M = 1 or 2: inside the quad; a compile-time constant,
// so the G-IR lane audit proves it in range).
template <ushort M>
SP1_FN uint xor_lane(uint v) {
    static_assert(M == 1 || M == 2, "inside the quad");
    return metal::simd_shuffle_xor(v, M);
}

// The 64-bit `v` plus its value in the lane `lane ^ M`.
template <ushort M>
SP1_FN ulong add_xor_lane(ulong v) {
    const uint lo = xor_lane<M>(uint(v));
    const uint hi = xor_lane<M>(uint(v >> 32));
    return v + ((ulong(hi) << 32) | ulong(lo));
}

// Quad lane 0's `v`, in every lane of the quad. `lane & 28` is `lane & ~3` for a SIMD lane (< 32),
// written so that the G-IR lane audit proves the source lane in range.
SP1_FN uint lane0(uint v, uint lane) { return metal::simd_shuffle(v, ushort(lane & 28u)); }

// The external linear layer on the quad's state.
SP1_FN void ext_layer(thread uint (&x)[4]) {
    mds4(x[0], x[1], x[2], x[3]);
    uint c[4];
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < 4; k++) {
        c[k] = add(x[k], xor_lane<1>(x[k]));
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < 4; k++) {
        c[k] = add(c[k], xor_lane<2>(c[k]));
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < 4; k++) {
        x[k] = add(x[k], c[k]);
    }
}

template <typename RcPtr>
SP1_FN void ext_round(thread uint (&x)[4], uint r, thread const ctx<RcPtr>& c) {
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < 4; k++) {
        x[k] = cube(add(x[k], c.rc[r * WIDTH + 4 * c.j + k]));
    }
    ext_layer(x);
}

// One partial round. Every lane computes element 0's S-box (only quad lane 0's is kept) while the
// quad sums its other elements.
template <typename RcPtr>
SP1_FN void int_round(thread uint (&x)[4], uint r, thread const ctx<RcPtr>& c) {
    const uint c0 = cube(add(x[0], INT_RC[r]));
    ulong part = ulong(c.j == 0 ? 0u : x[0]) + ulong(x[1]) + ulong(x[2]) + ulong(x[3]);
    part = add_xor_lane<2>(add_xor_lane<1>(part));
    const uint s0 = lane0(c0, c.lane);
    const ulong sum = part + ulong(s0);
    if (c.j == 0) {
        x[0] = s0;
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < 4; k++) {
        const uint i = 4 * c.j + k;
        ulong term;
        if (i == 0) {
            term = ulong(2 * P - x[0]) << 1;
        } else if (i == WIDTH - 1) {
            term = ulong(x[k]) << 15;
        } else {
            term = ulong(x[k]) << (i - 1);
        }
        x[k] = reduce(sum + term);
    }
}

// The permutation of the quad's state, in place: lane j holds elements 4j..4j+3.
template <typename RcPtr>
SP1_FN void permute(thread uint (&x)[4], thread const ctx<RcPtr>& c) {
    ext_layer(x);
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint r = 0; r < ROUNDS_F / 2; r++) {
        ext_round(x, r, c);
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint r = 0; r < ROUNDS_P; r++) {
        int_round(x, r, c);
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint r = ROUNDS_F / 2; r < ROUNDS_F; r++) {
        ext_round(x, r, c);
    }
}

// permute() with its 28 rounds in one loop (not unrolled): one copy of the external and one of
// the internal round instead of 28, for a caller that runs a few permutations once per dispatch
// in one SIMD-group (the LogUp-GKR round finalize, O5). There the unrolled code is fetched cold
// by whichever GPU core runs that SIMD-group, and the fetch costs more than the loop: a device
// round's finalize took 37 us with permute() and 22 us with this (M5 Max, O5). The same rounds in
// the same order, so the same state.
template <typename RcPtr>
SP1_FN void permute_rolled(thread uint (&x)[4], thread const ctx<RcPtr>& c) {
    ext_layer(x);
#pragma unroll(1)
    // @sp1-loop: rolled on purpose (code size, see above); a uniform branch per round between the inlined external and internal round; the quad's four words stay in registers
    for (uint r = 0; r < ROUNDS_F + ROUNDS_P; r++) {
        const bool external = r < ROUNDS_F / 2 || r >= ROUNDS_F / 2 + ROUNDS_P;
        if (external) {
            ext_round(x, r < ROUNDS_F / 2 ? r : r - ROUNDS_P, c);
        } else {
            int_round(x, r - ROUNDS_F / 2, c);
        }
    }
}

}  // namespace quad
}  // namespace p2kb
