// B0 gate kernels (metal/tests/bn254/b0_gate_{g1,g2}.metal): one curve op per kernel, over F
// (FpF / Fp2L, the MSM fields), out[i] as Xyzz:
// OP 0 p.add_affine(q)  1 p.add(from_affine(q))  2 p.dbl()  3 dbl_affine(q)  4 p.neg()
//    5 from_jacobian(p.to_jacobian())  6 p.mul_small(k[i])  7 {to_affine(p), 0, 0}
#pragma once

#include <metal_stdlib>

#include "bn254/bn254.h"
#include "bn254/bn254_fast.h"

template <class F, int OP>
kernel void b0_gate_curve(device bn254::Xyzz<F>* out [[buffer(0)]],
                          const device bn254::Xyzz<F>* a [[buffer(1)]],
                          const device bn254::Affine<F>* b [[buffer(2)]],
                          constant uint& n [[buffer(3)]], const device uint* k [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    using namespace bn254;
    if (i >= n)
        return;
    using P = Xyzz<F>;
    P p = a[i];
    Affine<F> q = b[i];
    P r = P::inf();
    if (OP == 0)
        r = p.add_affine(q);
    if (OP == 1)
        r = p.add(P::from_affine(q));
    if (OP == 2)
        r = p.dbl();
    if (OP == 3)
        r = P::dbl_affine(q);
    if (OP == 4)
        r = p.neg();
    if (OP == 5)
        r = P::from_jacobian(p.to_jacobian());
    if (OP == 6)
        r = p.mul_small(k[i]);
    if (OP == 7) {
        Affine<F> t = p.to_affine();
        r = {t.x, t.y, F::zero(), F::zero()};
    }
    out[i] = r;
}

#define B0_GATE_CURVE(NAME, F, OP)                                                                 \
    template [[host_name(NAME)]] kernel void b0_gate_curve<F, OP>(                                 \
        device bn254::Xyzz<F>*, const device bn254::Xyzz<F>*, const device bn254::Affine<F>*,      \
        constant uint&, const device uint*, uint);
