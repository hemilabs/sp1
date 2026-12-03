// B0 G-IR coverage of the BN254 headers bn254/{bn254,bn254_fast,bn254_g12}.h (docs/metal-port/
// PLAN.md W5 item B0, notes/B0.md), G2 over Fp2L (b0_gate_curve.h) and bn254_fast.h's pair:: lane-pair G2. The conformance TU (tests/metal_b0/b0_bn254.metal)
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

B0_GATE_CURVE("b0_gate_g2_0", Fp2L, 0)
B0_GATE_CURVE("b0_gate_g2_1", Fp2L, 1)
B0_GATE_CURVE("b0_gate_g2_2", Fp2L, 2)
B0_GATE_CURVE("b0_gate_g2_3", Fp2L, 3)
B0_GATE_CURVE("b0_gate_g2_4", Fp2L, 4)
B0_GATE_CURVE("b0_gate_g2_5", Fp2L, 5)
B0_GATE_CURVE("b0_gate_g2_6", Fp2L, 6)
B0_GATE_CURVE("b0_gate_g2_7", Fp2L, 7)

// pair:: (one G2 value on lanes 2j, 2j + 1): out = add_affine(p, q) as Xyzz<Fp2L> words. The
// grid is whole SIMD groups; lanes past the last value redo it and do not store.
kernel void b0_gate_g2_pair(device FpF* out [[buffer(0)]], const device FpF* a [[buffer(1)]],
                            const device FpF* b [[buffer(2)]], constant uint& n [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint j = metal::min(gid / 2, n - 1);
    const bool odd = (gid & 1u) != 0;
    const uint c = odd ? 1u : 0u;
    pair::Xyzz2 acc = {a[8 * j + c], a[8 * j + 2 + c], a[8 * j + 4 + c], a[8 * j + 6 + c]};
    pair::Aff q = {b[4 * j + c], b[4 * j + 2 + c]};
    pair::Xyzz2 r = pair::add_affine(acc, q, odd);
    if (gid / 2 < n) {
        out[8 * j + c] = r.x;
        out[8 * j + 2 + c] = r.y;
        out[8 * j + 4 + c] = r.zz;
        out[8 * j + 6 + c] = r.zzz;
    }
}
