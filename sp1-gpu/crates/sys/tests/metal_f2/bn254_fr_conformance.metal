// F2 conformance kernels for fields/bn254_fr.h (tests/metal_fields_f2.rs drives them). They are
// not part of sp1_gpu.metallib: the test compiles this directory with the production flags.
//
// Each thread applies one operation F2_OP (a function constant) to element i: a, b and out are 8
// words per element, Montgomery form unless the op says otherwise.
#include <metal_stdlib>
#include "fields/bn254_fr.h"
#include "fields/septic.h" // both headers in every TU: checks they link side by side
using namespace metal;

// The operation, fixed per pipeline (a function constant), so each pipeline holds only that op's
// code, as a real kernel would. One kernel with a runtime switch over every op gave wrong results
// for some ops under MTL_SHADER_VALIDATION only (notes/F2.md, "Shader validation finding").
constant uint F2_OP [[function_constant(0)]];

kernel void f2_fr_op(device const uint* a [[buffer(0)]],
                     device const uint* b [[buffer(1)]],
                     device uint* out [[buffer(2)]],
                     constant uint& n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    bn254_t x = bn254_t::load(a + 8 * i);
    bn254_t y = bn254_t::load(b + 8 * i);
    bn254_t r = bn254_t::zero();
    switch (F2_OP) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = -x; break;
    case 4: r = x.sqr(); break;
    case 5: r = x.dbl(); break;
    case 6: r = x.inv(); break;
    case 7: r = x.pow5(); break;
    case 8: r = bn254_t::from_canonical_u32(a[8 * i]); break; // word 0 of a, canonical
    case 9: r = x.to_canonical(); break;
    case 10: r = bn254_t::from_canonical_limbs(x); break; // a holds any 256-bit integer
    case 11:
        r.data[0] = (x == y ? 1u : 0u) | (x != y ? 2u : 0u) | (x.is_zero() ? 4u : 0u) |
                    (x.gte_p() ? 8u : 0u);
        break;
    case 12: r = bn254_t::csel(x, y, (int)(i & 1u)); break;
    case 13: {
        r = x;
        r ^= 5;
        break;
    }
    case 14: r = bn254_t::one(); break;
    case 15: {
        r = x;
        r += y;
        r *= x;
        r -= y;
        break;
    }
    case 16: {
        r = x;
        r.to();
        r.from();
        break;
    }
    }
    r.store(out + 8 * i);
}
