// B0 G-IR coverage of the BN254 headers bn254/{bn254,bn254_fast,bn254_g12}.h (docs/metal-port/
// PLAN.md W5 item B0, notes/B0.md), fields: Fp, Fr and the bn254_fast.h / bn254_g12.h variants. The conformance TU (tests/metal_b0/b0_bn254.metal)
// instantiates every op of every variant and is 1.5 GB of IR at -O0, which ir_scan.py does not
// finish; these TUs use each header operation once, one op per kernel (ir_scan's per-function
// analyses grow faster than linearly with function size), one family per file (the gates scan
// files in parallel). Built with the rest of metal/tests by the gates and by
// tests/metal_bn254.rs, which checks them against gnark and the conformance kernels
// (`gate_kernels_match`).
//
// Buffers: 0 out  1 a  2 b  3 constant uint& n. Thread i reads element i of a and b.
#include <metal_stdlib>

#include "bn254/bn254.h"
#include "bn254/bn254_fast.h"
#include "bn254/bn254_g12.h"

using namespace bn254;

// out: 18 Fp-size values per thread:
// Fp: a+b a-b a*b sqr neg dbl inv pow(b) from_mont to_mont {canonical,==}
// FpF a*b, FpS sqr, FpA a-b, FpW a*b, FpH a*b; then the inputs as Fr (they must be below r):
// a*b through F2's bn254_t plus a*b through FrF, and Fr inv.
kernel void b0_gate_fields(device Fp* out [[buffer(0)]], const device Fp* a [[buffer(1)]],
                           const device Fp* b [[buffer(2)]], constant uint& n [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n)
        return;
    Fp x = a[i], y = b[i];
    device Fp* o = out + 18 * i;
    o[0] = x + y;
    o[1] = x - y;
    o[2] = x * y;
    o[3] = x.sqr();
    o[4] = x.neg();
    o[5] = x.dbl();
    o[6] = x.inv();
    Fp e = y.from_mont();
    o[7] = x.pow(e.l);
    o[8] = x.from_mont();
    o[9] = x.to_mont();
    Fp f = Fp::zero();
    f.l[0] = x.is_canonical() ? 1u : 0u;
    f.l[1] = x == y ? 1u : 0u;
    o[10] = f;
    o[11] = (FpF::of(x) * FpF::of(y)).base();
    o[12] = FpS::of(x).sqr().base();
    o[13] = (FpA::of(x) - FpA::of(y)).base();
    o[14] = (FpW::of(x) * FpW::of(y)).base();
    o[15] = (FpH::of(x) * FpH::of(y)).base();
    // Fr on the same words (the inputs are below r for the gate test's values).
    Fr u = Fr::from_limbs(x.l), v = Fr::from_limbs(y.l);
    Fr w = fr_from_f2(fr_to_f2(u) * fr_to_f2(v)) + (FrF::of(u) * FrF::of(v)).base();
    o[16] = Fp::from_limbs(w.l);
    o[17] = Fp::from_limbs(u.inv().l);
}
