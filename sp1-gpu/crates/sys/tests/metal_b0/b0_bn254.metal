// B0 test kernels: the BN254 headers bn254/{bn254,bn254_fast,bn254_g12}.h (copied from risc0
// groth16-sys, kernels/metal/bn254_test.metal is the pattern) on element arrays, for the
// conformance test against gnark-crypto and SP1's Rust references (`tests/metal_bn254.rs`;
// docs/metal-port/PLAN.md W5 item B0, notes/B0.md). Test library only, built by the test. It is
// outside metal/tests on purpose: every op of every variant makes 1.5 GB of -O0 IR, which the
// G-IR gates cannot scan; metal/tests/bn254/b0_gate_*.metal is the gated coverage. No production
// kernel includes these headers yet (B1-B3 will).
//
// Every kernel is elementwise: thread i reads element i of each input and writes element i of
// each output; `op` below is the function constant B0_OP (index 0), not a buffer. Buffers
// (mirrored by tests/metal_bn254.rs):
//
// b0_{fp,fr}_op            0 out F[n]  1 a F[n]  2 b F[n]  3 constant B0Params
//   op: 0 a+b  1 a-b  2 a*b  3 a.sqr()  4 a.neg()  5 a.dbl()  6 a.inv()  7 a.to_mont()
//       8 a.from_mont()  9 {a.is_canonical(), 0..}  10 a.pow(b as a plain integer)
//       11 {a == b, a != b, a.is_zero(), 0..}
// b0_{fpf,frf,fps,fpa,fpw,fph}_op   (bn254_fast.h MontF<.., V>, bn254_g12.h MontH): same buffers
//   op: 0..6 as above  7 mul_loose(add_loose(a, b), add_loose(b, a))
// b0_fr_f2_op              the same ops 0..8 through F2's bn254_t (fields/bn254_fr.h) and the
//                          fr_from_f2 / fr_to_f2 bridge: bits must equal b0_fr_op's
// b0_{fp2,fp2l,fp2f,fp2w,fp2rf,fp2rh,fp2lh}_op   0 out Fp2[n]  1 a  2 b  3 params; op 0..6
// b0_{g1,g2,g1w,g2w}_op    0 out Xyzz[n]  1 out Affine[n]  2 out Jacobian[n]  3 a Xyzz[n]
//                          4 b Affine[n]  5 c Xyzz[n]  6 d Jacobian[n]  7 k uint[n]  8 params
//   op: 0 a.add_affine(b)  1 a.add(c)  2 a.dbl()  3 Xyzz::dbl_affine(b)  4 a.neg()
//       5 Xyzz::from_affine(b)  6 Xyzz::from_jacobian(d)  7 a.to_affine() -> out Affine
//       8 a.to_jacobian() -> out Jacobian  9 a.mul_small(k[i])
//       10 from_jacobian(d).to_affine() -> out Affine
// b0_g2_pair_op            bn254_fast.h pair:: (one G2 value on two lanes); same buffers as
//                          b0_g2w_op, op 0 a.add_affine(b)  3 dbl_affine(b); n = values, the grid
//                          covers 2n lanes rounded up to whole SIMD groups
// b0_pk_{g1,g2}_check      0 out flags uint[n]  1 out canonical Affine[n]  2 out mont Affine[n]
//                          3 raw Affine[n] (gnark dump)  4 export Affine[n] (SP1's LE canonical,
//                          G2 words already in (c0, c1) order)  5 params
//   flags: bit 0 raw coordinates canonical, bit 1 raw is infinity, bit 2 raw on the curve
//   (y^2 = x^3 + b), bit 3 to_mont(export) == raw; out canonical = from_mont(raw),
//   out mont = to_mont(export)
// b0_omega                 0 out Fr[4]  1 omega Fr  2 params (k = log2 of the domain size):
//   out {omega^(2^k), omega^(2^(k-1)), omega from_mont, omega via F2 pow}
#include <metal_stdlib>

#include "bn254/bn254.h"
#include "bn254/bn254_fast.h"
#include "bn254/bn254_g12.h"

using namespace bn254;

// The op is a function constant, so each pipeline holds one op's code: cold pipeline creation
// of a kernel holding every op (a runtime switch) took minutes for G2 (notes/B0.md, "Cold PSO").
constant uint32_t B0_OP [[function_constant(0)]];

struct B0Params {
    uint32_t count;
    uint32_t op;
    uint32_t iters;
    uint32_t k;
};

template <class F> BN254_FN F field_common_op(uint32_t op, F a, F b) {
    switch (op) {
    case 0:
        return a + b;
    case 1:
        return a - b;
    case 2:
        return a * b;
    case 3:
        return a.sqr();
    case 4:
        return a.neg();
    case 5:
        return a.dbl();
    case 6:
        return a.inv();
    default:
        return F::zero();
    }
}

template <class F>
kernel void b0_mont_op(device F* out [[buffer(0)]], const device F* a [[buffer(1)]],
                       const device F* b [[buffer(2)]], constant B0Params& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count)
        return;
    F x = a[gid];
    F y = b[gid];
    F r = F::zero();
    switch (B0_OP) {
    case 7:
        r = x.to_mont();
        break;
    case 8:
        r = x.from_mont();
        break;
    case 9:
        r.l[0] = x.is_canonical() ? 1u : 0u;
        break;
    case 10:
        r = x.pow(y.l);
        break;
    case 11:
        r.l[0] = x == y ? 1u : 0u;
        r.l[1] = x != y ? 1u : 0u;
        r.l[2] = x.is_zero() ? 1u : 0u;
        break;
    default:
        r = field_common_op<F>(B0_OP, x, y);
        break;
    }
    out[gid] = r;
}

template [[host_name("b0_fp_op")]] kernel void
b0_mont_op<Fp>(device Fp*, const device Fp*, const device Fp*, constant B0Params&, uint);
template [[host_name("b0_fr_op")]] kernel void
b0_mont_op<Fr>(device Fr*, const device Fr*, const device Fr*, constant B0Params&, uint);

template <class F>
kernel void b0_fast_op(device F* out [[buffer(0)]], const device F* a [[buffer(1)]],
                       const device F* b [[buffer(2)]], constant B0Params& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count)
        return;
    F x = a[gid];
    F y = b[gid];
    if (B0_OP == 7)
        out[gid] = F::mul_loose(F::add_loose(x, y), F::add_loose(y, x));
    else
        out[gid] = field_common_op<F>(B0_OP, x, y);
}

template [[host_name("b0_fpf_op")]] kernel void
b0_fast_op<FpF>(device FpF*, const device FpF*, const device FpF*, constant B0Params&, uint);
template [[host_name("b0_frf_op")]] kernel void
b0_fast_op<FrF>(device FrF*, const device FrF*, const device FrF*, constant B0Params&, uint);
template [[host_name("b0_fps_op")]] kernel void
b0_fast_op<FpS>(device FpS*, const device FpS*, const device FpS*, constant B0Params&, uint);
template [[host_name("b0_fpa_op")]] kernel void
b0_fast_op<FpA>(device FpA*, const device FpA*, const device FpA*, constant B0Params&, uint);
template [[host_name("b0_fpw_op")]] kernel void
b0_fast_op<FpW>(device FpW*, const device FpW*, const device FpW*, constant B0Params&, uint);
template [[host_name("b0_fph_op")]] kernel void
b0_fast_op<FpH>(device FpH*, const device FpH*, const device FpH*, constant B0Params&, uint);

kernel void b0_fr_f2_op(device uint* out [[buffer(0)]], const device uint* a [[buffer(1)]],
                        const device uint* b [[buffer(2)]], constant B0Params& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count)
        return;
    bn254_t x = bn254_t::load(a + 8 * gid);
    bn254_t y = bn254_t::load(b + 8 * gid);
    bn254_t r;
    switch (B0_OP) {
    case 0:
        r = x + y;
        break;
    case 1:
        r = x - y;
        break;
    case 2:
        r = x * y;
        break;
    case 3:
        r = x.sqr();
        break;
    case 4:
        r = -x;
        break;
    case 5:
        r = x.dbl();
        break;
    case 6:
        r = x.inv();
        break;
    case 7:
        r = x;
        r.to_montgomery();
        break;
    case 8:
        r = x;
        r.from_montgomery();
        break;
    default:
        // The bridge both ways, then Fr's product: the bits must survive.
        r = fr_to_f2(fr_from_f2(x) * fr_from_f2(y));
        break;
    }
    r.store(out + 8 * gid);
}

template <class F2>
kernel void b0_fp2_op(device F2* out [[buffer(0)]], const device F2* a [[buffer(1)]],
                      const device F2* b [[buffer(2)]], constant B0Params& p [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count)
        return;
    out[gid] = field_common_op<F2>(B0_OP, a[gid], b[gid]);
}

template [[host_name("b0_fp2_op")]] kernel void
b0_fp2_op<Fp2>(device Fp2*, const device Fp2*, const device Fp2*, constant B0Params&, uint);
template [[host_name("b0_fp2l_op")]] kernel void
b0_fp2_op<Fp2L>(device Fp2L*, const device Fp2L*, const device Fp2L*, constant B0Params&, uint);
template [[host_name("b0_fp2f_op")]] kernel void
b0_fp2_op<Fp2F>(device Fp2F*, const device Fp2F*, const device Fp2F*, constant B0Params&, uint);
template [[host_name("b0_fp2w_op")]] kernel void
b0_fp2_op<Fp2W>(device Fp2W*, const device Fp2W*, const device Fp2W*, constant B0Params&, uint);
template [[host_name("b0_fp2rf_op")]] kernel void
b0_fp2_op<Fp2RF>(device Fp2RF*, const device Fp2RF*, const device Fp2RF*, constant B0Params&,
                 uint);
template [[host_name("b0_fp2rh_op")]] kernel void
b0_fp2_op<Fp2RH>(device Fp2RH*, const device Fp2RH*, const device Fp2RH*, constant B0Params&,
                 uint);
template [[host_name("b0_fp2lh_op")]] kernel void
b0_fp2_op<Fp2LH>(device Fp2LH*, const device Fp2LH*, const device Fp2LH*, constant B0Params&,
                 uint);

template <class F>
kernel void b0_curve_op(device Xyzz<F>* out [[buffer(0)]], device Affine<F>* out_aff [[buffer(1)]],
                        device Jacobian<F>* out_jac [[buffer(2)]],
                        const device Xyzz<F>* a [[buffer(3)]],
                        const device Affine<F>* b [[buffer(4)]],
                        const device Xyzz<F>* c [[buffer(5)]],
                        const device Jacobian<F>* d [[buffer(6)]],
                        const device uint32_t* k [[buffer(7)]], constant B0Params& p [[buffer(8)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count)
        return;
    using P = Xyzz<F>;
    switch (B0_OP) {
    case 0:
        out[gid] = P(a[gid]).add_affine(b[gid]);
        break;
    case 1:
        out[gid] = P(a[gid]).add(c[gid]);
        break;
    case 2:
        out[gid] = P(a[gid]).dbl();
        break;
    case 3:
        out[gid] = P::dbl_affine(b[gid]);
        break;
    case 4:
        out[gid] = P(a[gid]).neg();
        break;
    case 5:
        out[gid] = P::from_affine(b[gid]);
        break;
    case 6:
        out[gid] = P::from_jacobian(d[gid]);
        break;
    case 7:
        out_aff[gid] = P(a[gid]).to_affine();
        break;
    case 8:
        out_jac[gid] = P(a[gid]).to_jacobian();
        break;
    case 9:
        out[gid] = P(a[gid]).mul_small(k[gid]);
        break;
    case 10:
        out_aff[gid] = P::from_jacobian(d[gid]).to_affine();
        break;
    default:
        break;
    }
}

#define B0_CURVE(NAME, F)                                                                          \
    template [[host_name(NAME)]] kernel void b0_curve_op<F>(                                       \
        device Xyzz<F>*, device Affine<F>*, device Jacobian<F>*, const device Xyzz<F>*,            \
        const device Affine<F>*, const device Xyzz<F>*, const device Jacobian<F>*,                 \
        const device uint32_t*, constant B0Params&, uint);
B0_CURVE("b0_g1_op", Fp)
B0_CURVE("b0_g2_op", Fp2)
B0_CURVE("b0_g1w_op", FpF)
B0_CURVE("b0_g2w_op", Fp2L)

// pair:: holds one G2 value on lanes (2j, 2j + 1); value j = gid / 2. Lanes past the last value
// recompute the last one (all lanes of a pair must run the shuffles) and do not store.
kernel void b0_g2_pair_op(device FpF* out [[buffer(0)]], const device FpF* a [[buffer(3)]],
                          const device FpF* b [[buffer(4)]], constant B0Params& p [[buffer(8)]],
                          uint gid [[thread_position_in_grid]]) {
    const uint j = metal::min(gid / 2, p.count - 1);
    const bool odd = (gid & 1u) != 0;
    const uint c = odd ? 1u : 0u;
    // Xyzz<Fp2L> words: x.c0 x.c1 y.c0 y.c1 zz.c0 zz.c1 zzz.c0 zzz.c1; Affine: x.c0 x.c1 y.c0 y.c1.
    pair::Xyzz2 acc = {a[8 * j + c], a[8 * j + 2 + c], a[8 * j + 4 + c], a[8 * j + 6 + c]};
    pair::Aff q = {b[4 * j + c], b[4 * j + 2 + c]};
    pair::Xyzz2 r = B0_OP == 3 ? pair::dbl_affine(q, odd) : pair::add_affine(acc, q, odd);
    if (gid / 2 < p.count) {
        out[8 * j + c] = r.x;
        out[8 * j + 2 + c] = r.y;
        out[8 * j + 4 + c] = r.zz;
        out[8 * j + 6 + c] = r.zzz;
    }
}

BN254_FN Fp small_fp(uint32_t v) {
    Fp t = Fp::zero();
    t.l[0] = v;
    return t.to_mont();
}

BN254_FN Fp curve_b(Fp) { return small_fp(3); }
// b' = 3 / (9 + u), the twist's coefficient.
BN254_FN Fp2 curve_b(Fp2) {
    Fp2 twist = {small_fp(9), small_fp(1)};
    Fp2 three = {small_fp(3), Fp::zero()};
    return three * twist.inv();
}

BN254_FN Fp from_mont_of(Fp x) { return x.from_mont(); }
BN254_FN Fp2 from_mont_of(Fp2 x) { return {x.c0.from_mont(), x.c1.from_mont()}; }
BN254_FN Fp to_mont_of(Fp x) { return x.to_mont(); }
BN254_FN Fp2 to_mont_of(Fp2 x) { return {x.c0.to_mont(), x.c1.to_mont()}; }

template <class F>
kernel void b0_pk_check(device uint32_t* flags [[buffer(0)]],
                        device Affine<F>* out_canon [[buffer(1)]],
                        device Affine<F>* out_mont [[buffer(2)]],
                        const device Affine<F>* raw [[buffer(3)]],
                        const device Affine<F>* exported [[buffer(4)]],
                        constant B0Params& p [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count)
        return;
    Affine<F> q = raw[gid];
    Affine<F> e = exported[gid];
    uint32_t f = 0;
    if (q.x.is_canonical() && q.y.is_canonical())
        f |= 1u;
    if (q.is_inf())
        f |= 2u;
    F lhs = q.y.sqr();
    F rhs = q.x.sqr() * q.x + curve_b(q.x);
    if (lhs == rhs)
        f |= 4u;
    Affine<F> m = {to_mont_of(e.x), to_mont_of(e.y)};
    if (m.x == q.x && m.y == q.y)
        f |= 8u;
    flags[gid] = f;
    out_canon[gid] = {from_mont_of(q.x), from_mont_of(q.y)};
    out_mont[gid] = m;
}

template [[host_name("b0_pk_g1_check")]] kernel void
b0_pk_check<Fp>(device uint32_t*, device G1Affine*, device G1Affine*, const device G1Affine*,
                const device G1Affine*, constant B0Params&, uint);
template [[host_name("b0_pk_g2_check")]] kernel void
b0_pk_check<Fp2>(device uint32_t*, device G2Affine*, device G2Affine*, const device G2Affine*,
                 const device G2Affine*, constant B0Params&, uint);

kernel void b0_omega(device Fr* out [[buffer(0)]], const device Fr* omega [[buffer(1)]],
                     constant B0Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid != 0)
        return;
    Fr w = omega[0];
    Fr w_half = w;
    // @sp1-loop: k squarings of one by-value Fr, no private array, no call (always_inline)
    for (uint32_t i = 0; i + 1 < p.k; i++)
        w_half = w_half.sqr();
    out[0] = w_half.sqr();
    out[1] = w_half;
    out[2] = w.from_mont();
    // F2's bn254_t on the same bits: omega^5 by F2's pow5 equals Fr's.
    out[3] = fr_from_f2(fr_to_f2(w).pow5()) == w.sqr().sqr() * w ? Fr::one() : Fr::zero();
}
