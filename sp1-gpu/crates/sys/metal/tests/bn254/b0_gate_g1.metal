// B0 G-IR coverage of the BN254 headers bn254/{bn254,bn254_fast,bn254_g12}.h (docs/metal-port/
// PLAN.md W5 item B0, notes/B0.md), G1 over FpF (b0_gate_curve.h) and over bn254.h's Fp. The conformance TU (tests/metal_b0/b0_bn254.metal)
// instantiates every op of every variant and is 1.5 GB of IR at -O0, which ir_scan.py does not
// finish; these TUs use each header operation once, one op per kernel (ir_scan's per-function
// analyses grow faster than linearly with function size), one family per file (the gates scan
// files in parallel). Built with the rest of metal/tests by the gates and by
// tests/metal_bn254.rs, which checks them against gnark and the conformance kernels
// (`gate_kernels_match`).
//
// Buffers: 0 out  1 a  2 b  3 constant uint& n, (curves) 4 k uint[n]. Thread i reads element i of a and b.
#include "b0_gate_curve.h"

using namespace bn254;

B0_GATE_CURVE("b0_gate_g1_0", FpF, 0)
B0_GATE_CURVE("b0_gate_g1_1", FpF, 1)
B0_GATE_CURVE("b0_gate_g1_2", FpF, 2)
B0_GATE_CURVE("b0_gate_g1_3", FpF, 3)
B0_GATE_CURVE("b0_gate_g1_4", FpF, 4)
B0_GATE_CURVE("b0_gate_g1_5", FpF, 5)
B0_GATE_CURVE("b0_gate_g1_6", FpF, 6)
B0_GATE_CURVE("b0_gate_g1_7", FpF, 7)

// bn254.h's Fp curve (the non-fast field), mixed add only: out = p.add_affine(q) as Xyzz.
kernel void b0_gate_g1_fp(device G1Xyzz* out [[buffer(0)]], const device G1Xyzz* a [[buffer(1)]],
                          const device G1Affine* b [[buffer(2)]], constant uint& n [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= n)
        return;
    out[i] = G1Xyzz(a[i]).add_affine(b[i]);
}
