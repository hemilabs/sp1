// F2 conformance kernels for fields/septic.h (tests/metal_fields_f2.rs drives them). They are not
// part of sp1_gpu.metallib: the test compiles this directory with the production flags.
//
// Each thread applies one operation F2_OP (a function constant) to element i of the inputs. All
// values are Montgomery words, as in device buffers shared with the host.
#include <metal_stdlib>
#include "fields/septic.h"
#include "fields/bn254_fr.h" // both headers in every TU: checks they link side by side
using namespace metal;

// The operation, fixed per pipeline (a function constant), so each pipeline holds only that op's
// code, as a real kernel would. (The wrong results under MTL_SHADER_VALIDATION seen in round 0
// came from loop-indexed private arrays in the headers, not from the switch: notes/F2.md,
// "Shader validation finding".)
constant uint F2_OP [[function_constant(0)]];

// Base field: a, b, out are n words.
kernel void f2_kb_op(device const uint* a [[buffer(0)]],
                     device const uint* b [[buffer(1)]],
                     device uint* out [[buffer(2)]],
                     constant uint& n [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    septic_kb31_t x = septic_kb31_t::from_raw(a[i]);
    septic_kb31_t y = septic_kb31_t::from_raw(b[i]);
    uint r = 0u;
    switch (F2_OP) {
    case 0: r = (x + y).val; break;
    case 1: r = (x - y).val; break;
    case 2: r = (x * y).val; break;
    case 3: r = (-x).val; break;
    case 4: r = x.reciprocal().val; break;
    case 5: r = (x ^ b[i]).val; break;                                 // b[i] is a raw exponent
    case 6: r = septic_kb31_t::from_canonical_u32(a[i]).val; break;    // a[i] is canonical
    case 7: r = x.as_canonical_u32(); break;
    case 8: r = x.square().val; break;
    }
    out[i] = r;
}

// Septic extension: a, b are 7 words per element; out is 8 words per element (7 + a flag word).
kernel void f2_septic_op(device const uint* a [[buffer(0)]],
                         device const uint* b [[buffer(1)]],
                         device uint* out [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    kb31_septic_extension_t x = kb31_septic_extension_t::load(a + 7 * i);
    kb31_septic_extension_t y = kb31_septic_extension_t::load(b + 7 * i);
    kb31_septic_extension_t r = kb31_septic_extension_t::zero();
    uint flag = 0u;
    switch (F2_OP) {
    case 0: r = x + y; break;
    case 1: r = x - y; break;
    case 2: r = x * y; break;
    case 3: r = -x; break;
    case 4: r = x.square(); break;
    case 5: r = x.reciprocal(); break;
    case 6: r = x / y; break;
    case 7: r = x.frobenius(); break;
    case 8: r = x.double_frobenius(); break;
    case 9: r = x.pow_r_1(); break;
    case 10: r = kb31_septic_extension_t::from_base(x.pow_r()); break;
    case 11: flag = x.sqrt_checked(r) ? 1u : 0u; break;
    case 12: {
        septic_kb31_t norm;
        flag = x.is_square(norm) ? 1u : 0u;
        r = kb31_septic_extension_t::from_base(norm);
        break;
    }
    case 13: {
        // global.cu's shape: the caller checks the norm, then sqrt(pow_r).
        septic_kb31_t norm = x.pow_r();
        if ((norm ^ ((septic_kb31_t::MOD - 1u) >> 1)) == septic_kb31_t::one()) {
            r = x.sqrt(norm);
            flag = 1u;
        }
        break;
    }
    case 14: r = x.curve_formula(); break;
    case 15: r = x.universal_hash(); break;
    case 16:
        flag = (x.is_receive() ? 1u : 0u) | (x.is_send() ? 2u : 0u) | (x.is_exception() ? 4u : 0u);
        break;
    case 17: r = x + y.value[0]; break;
    case 18: r = x - y.value[0]; break;
    case 19: r = x * y.value[0]; break;
    case 20: {
        r = x;
        r /= y;
        break;
    }
    case 21: flag = (x == y ? 1u : 0u) | (x != y ? 2u : 0u) | (x.is_zero() ? 4u : 0u); break;
    case 22: {
        r = x;
        r += y;
        r *= x;
        r -= y;
        break;
    }
    }
    r.store(out + 8 * i);
    out[8 * i + 7] = flag;
}

// Septic curve: a, b, c are 14 words per point; out is 15 words per point (14 + a flag word).
kernel void f2_curve_op(device const uint* a [[buffer(0)]],
                        device const uint* b [[buffer(1)]],
                        device const uint* c [[buffer(2)]],
                        device uint* out [[buffer(3)]],
                        constant uint& n [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    bb31_septic_curve_t p = bb31_septic_curve_t::load(a + 14 * i);
    bb31_septic_curve_t q = bb31_septic_curve_t::load(b + 14 * i);
    bb31_septic_curve_t s = bb31_septic_curve_t::load(c + 14 * i);
    bb31_septic_curve_t r = bb31_septic_curve_t::infinity();
    uint flag = 0u;
    switch (F2_OP) {
    case 0: r = p.add_incomplete(q); break;
    case 1: r = p.sub_incomplete(q); break;
    case 2: r = p.double_point(); break;
    case 3: r = p + q; break;
    case 4: r = p.neg(); break;
    case 5: flag = p.check_on_point() ? 1u : 0u; break;
    case 6: r.x = bb31_septic_curve_t::sum_checker_x(p, q, s); break;
    case 7: r.x = bb31_septic_curve_t::sum_checker_y(p, q, s); break;
    case 8: r = (bb31_septic_digest_t::make(p) + bb31_septic_digest_t::make(q)).point; break;
    case 9: r = bb31_septic_curve_t::dummy_point(); break;
    case 10: r = bb31_septic_curve_t::start_point(); break;
    case 11: r = bb31_septic_curve_t::digest_start_point(); break;
    case 12:
        flag = (p.is_infinity() ? 1u : 0u) | (bb31_septic_digest_t::make(p).is_zero() ? 2u : 0u) |
               (p == q ? 4u : 0u) | (p != q ? 8u : 0u);
        break;
    case 13: {
        r = p;
        r += q;
        break;
    }
    }
    r.store(out + 15 * i);
    out[15 * i + 14] = flag;
}

// Threadgroup round trip: every point goes through threadgroup memory (load/store overloads),
// then thread k adds the point of thread k ^ 1 (complete addition). n is a multiple of 64.
kernel void f2_curve_threadgroup(device const uint* a [[buffer(0)]],
                                 device uint* out [[buffer(1)]],
                                 constant uint& n [[buffer(2)]],
                                 uint i [[thread_position_in_grid]],
                                 uint t [[thread_position_in_threadgroup]]) {
    threadgroup uint tile[64 * 14];
    bb31_septic_curve_t p = bb31_septic_curve_t::load(a + 14 * i);
    p.store(tile + 14 * t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bb31_septic_curve_t q = bb31_septic_curve_t::load(tile + 14 * (t ^ 1u));
    if (i < n) {
        (p + q).store(out + 14 * i);
    }
}
