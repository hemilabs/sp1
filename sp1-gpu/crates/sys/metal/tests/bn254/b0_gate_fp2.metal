// B0 G-IR coverage of the BN254 headers bn254/{bn254,bn254_fast,bn254_g12}.h (docs/metal-port/
// PLAN.md W5 item B0, notes/B0.md), Fp2 and its bn254_fast.h / bn254_g12.h variants. The conformance TU (tests/metal_b0/b0_bn254.metal)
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

// out: 7 Fp2 per thread: Fp2 a*b, sqr, inv; then a*b over Fp2L, Fp2RF, Fp2RH, Fp2LH (same
// layout and values as Fp2).
kernel void b0_gate_fp2(device Fp2* out [[buffer(0)]], const device Fp2* a [[buffer(1)]],
                        const device Fp2* b [[buffer(2)]], constant uint& n [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n)
        return;
    Fp2 x = a[i], y = b[i];
    device Fp2* o = out + 7 * i;
    o[0] = x * y;
    o[1] = x.sqr();
    o[2] = x.inv();
    const device Fp2L* xl = reinterpret_cast<const device Fp2L*>(a) + i;
    const device Fp2L* yl = reinterpret_cast<const device Fp2L*>(b) + i;
    Fp2L l = *xl * *yl;
    o[3] = *reinterpret_cast<thread Fp2*>(&l);
    Fp2RF rf = *reinterpret_cast<const device Fp2RF*>(xl) * *reinterpret_cast<const device Fp2RF*>(yl);
    o[4] = *reinterpret_cast<thread Fp2*>(&rf);
    Fp2RH rh = *reinterpret_cast<const device Fp2RH*>(xl) * *reinterpret_cast<const device Fp2RH*>(yl);
    o[5] = *reinterpret_cast<thread Fp2*>(&rh);
    Fp2LH lh = *reinterpret_cast<const device Fp2LH*>(xl) * *reinterpret_cast<const device Fp2LH*>(yl);
    o[6] = *reinterpret_cast<thread Fp2*>(&lh);
}
