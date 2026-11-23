// F1 conformance kernels for `fields/kb31.h` and `fields/kb31_ext.h` (docs/metal-port/PLAN.md
// section 6, item F1). They are not part of `sp1_gpu.metallib`: `tests/metal_fields.rs` compiles
// `metal/tests/**` into a separate library with the build's own flags and include directory, runs
// every kernel on 10^6 random plus edge inputs and compares the words with Plonky3.
//
// Buffers: 0 = a, 1 = b, 2 = out, 3 = aux (a third operand or exponents), 4 = n. One thread per
// element; threads at or past n do nothing.
#include <metal_stdlib>

#include "fields/kb31_ext.h"

using namespace metal;

#define F1_ARGS(TA, TB, TO, TX)                                                                   \
    device const TA *a [[buffer(0)]], device const TB *b [[buffer(1)]],                          \
        device TO *out [[buffer(2)]], device const TX *aux [[buffer(3)]],                         \
        constant uint &n [[buffer(4)]], uint i [[thread_position_in_grid]]

// out[i] = EXPR with x = a[i], y = b[i], z = aux[i] (copied into thread values: the constant copy
// rule of kb31.h).
#define F1_KERNEL(NAME, TA, TB, TO, TX, EXPR)                                                     \
    kernel void NAME(F1_ARGS(TA, TB, TO, TX)) {                                                   \
        if (i >= n) {                                                                             \
            return;                                                                               \
        }                                                                                         \
        [[maybe_unused]] const TA x = a[i];                                                                        \
        [[maybe_unused]] const TB y = b[i];                                                                        \
        [[maybe_unused]] const TX z = aux[i];                                                                      \
        out[i] = (EXPR);                                                                          \
    }

// ---- Base field ----

F1_KERNEL(f1_kb_add, kb31_t, kb31_t, kb31_t, uint, x + y)
F1_KERNEL(f1_kb_sub, kb31_t, kb31_t, kb31_t, uint, x - y)
F1_KERNEL(f1_kb_mul, kb31_t, kb31_t, kb31_t, uint, x * y)
F1_KERNEL(f1_kb_div, kb31_t, kb31_t, kb31_t, uint, x / y)
F1_KERNEL(f1_kb_neg, kb31_t, kb31_t, kb31_t, uint, -x)
F1_KERNEL(f1_kb_inv, kb31_t, kb31_t, kb31_t, uint, x.reciprocal())
F1_KERNEL(f1_kb_square, kb31_t, kb31_t, kb31_t, uint, x.square())
F1_KERNEL(f1_kb_pow, kb31_t, kb31_t, kb31_t, uint, kb31_t::pow(x, z))
F1_KERNEL(f1_kb_xor_pow, kb31_t, kb31_t, kb31_t, uint, x ^ z)
F1_KERNEL(f1_kb_pow_u64, kb31_t, kb31_t, kb31_t, ulong, kb31_t::pow_u64(x, z))
F1_KERNEL(f1_kb_exp_pow2, kb31_t, kb31_t, kb31_t, uint, x.exp_power_of_two(z % 33u))
F1_KERNEL(f1_kb_shl, kb31_t, kb31_t, kb31_t, uint, x << (z % 40u))
F1_KERNEL(f1_kb_shr, kb31_t, kb31_t, kb31_t, uint, x >> (z % 40u))
F1_KERNEL(f1_kb_interp, kb31_t, kb31_t, kb31_t, kb31_t, x.interpolateLinear(y, z))
// Raw u32 in a -> x mod p in Montgomery form, and Montgomery word -> canonical value.
F1_KERNEL(f1_kb_from_canonical, uint, uint, kb31_t, uint, kb31_t::from_canonical_u32(x))
F1_KERNEL(f1_kb_as_canonical, kb31_t, uint, uint, uint, x.as_canonical_u32())

// Compound assignment on device, threadgroup and thread objects (3 outputs per element):
//   device:      ((x + y) * x - y) / y
//   threadgroup: ((y * x) + x - y) ^ 5
//   thread:      ((x << 3) >> 1) * y, then ^= 7 (the int overload)
kernel void f1_kb_compound(F1_ARGS(kb31_t, kb31_t, kb31_t, uint),
                           uint l [[thread_index_in_threadgroup]]) {
    threadgroup kb31_t sh[256];
    const bool live = i < n;
    const kb31_t x = live ? a[i] : kb31_t::zero();
    const kb31_t y = live ? b[i] : kb31_t::zero();
    sh[l] = y;
    sh[l] *= x;
    sh[l] += x;
    sh[l] -= y;
    sh[l] ^= 5u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) {
        return;
    }
    device kb31_t& d = out[3 * i];
    d = x;
    d += y;
    d *= x;
    d -= y;
    d /= y;
    out[3 * i + 1] = sh[l];
    kb31_t t = x;
    t <<= 3u;
    t >>= 1u;
    t *= y;
    t ^= 7;
    out[3 * i + 2] = t;
}

// Selection, negation and conversion helpers on one input (8 outputs per element).
kernel void f1_kb_misc(F1_ARGS(kb31_t, kb31_t, uint, uint)) {
    if (i >= n) {
        return;
    }
    const kb31_t x = a[i];
    const kb31_t y = b[i];
    const uint z = aux[i];
    kb31_t c = x;
    c.cneg((z & 1u) != 0);
    kb31_t t = x;
    t.to();
    kb31_t f = x;
    f.from();
    device uint* o = out + 8 * i;
    o[0] = kb31_t::csel(x, y, int(z & 2u)).val;
    o[1] = czero(x, int(z & 4u)).val;
    o[2] = c.val;
    o[3] = (uint(x.is_zero()) | (uint(x.is_one()) << 1) | (uint(x == y) << 2) |
            (uint(x != y) << 3));
    o[4] = kb31_t::from_bool((z & 8u) != 0).val;
    o[5] = t.val;
    o[6] = f.val;
    o[7] = sqr(x).val;
}

// Dot products of 5-element rows: a and b hold n rows of 5 elements.
kernel void f1_kb_dot5(F1_ARGS(kb31_t, kb31_t, kb31_t, uint)) {
    if (i >= n) {
        return;
    }
    kb31_t ra[5], rb[5];
    ra[0] = a[5 * i];
    ra[1] = a[5 * i + 1];
    ra[2] = a[5 * i + 2];
    ra[3] = a[5 * i + 3];
    ra[4] = a[5 * i + 4];
    rb[0] = b[5 * i];
    rb[1] = b[5 * i + 1];
    rb[2] = b[5 * i + 2];
    rb[3] = b[5 * i + 3];
    rb[4] = b[5 * i + 4];
    out[i] = kb31_t::dot_product(ra, rb, 5);
}

// Program-scope constants built by the constexpr int constructors (folded at compile time).
constant kb31_t F1_KB_TABLE[] = {
    kb31_t(0),          kb31_t(1),          kb31_t(2),         kb31_t(3),
    kb31_t(1423960925), kb31_t(2130706432), kb31_t(16777216),  kb31_t(-1),
    kb31_t(-5),         kb31_t(2147483647), kb31_t(0x1fffffeu), kb31_t(7u),
};
constant kb31_extension_t F1_EXT_TABLE[] = {
    kb31_extension_t(0),
    kb31_extension_t(1),
    kb31_extension_t(1, 2, 3, 4),
    kb31_extension_t(2130706432, 0, 16777216, -1),
    kb31_extension_t(kb31_t(5u), kb31_t(6u), kb31_t(7u), kb31_t(8u)),
    kb31_extension_t(kb31_t(9u)),
};

// out[0..12] = the base table, out[12..16] = one(), two(), zero(), w(),
// out[16..40] = the extension table, out[40..44] = ext one(), out[44..48] = ext two().
kernel void f1_constants(device uint* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) {
        return;
    }
    for (uint k = 0; k < 12; k++) {
        const kb31_t v = F1_KB_TABLE[k];
        out[k] = v.val;
    }
    out[12] = kb31_t::one().val;
    out[13] = kb31_t::two().val;
    out[14] = kb31_t::zero().val;
    out[15] = kb31_extension_t::w().val;
    for (uint k = 0; k < 6; k++) {
        const kb31_extension_t e = F1_EXT_TABLE[k];
        out[16 + 4 * k] = e.value[0].val;
        out[16 + 4 * k + 1] = e.value[1].val;
        out[16 + 4 * k + 2] = e.value[2].val;
        out[16 + 4 * k + 3] = e.value[3].val;
    }
    const kb31_extension_t o = kb31_extension_t::one(), t = kb31_extension_t::two();
    out[40] = o.value[0].val;
    out[41] = o.value[1].val;
    out[42] = o.value[2].val;
    out[43] = o.value[3].val;
    out[44] = t.value[0].val;
    out[45] = t.value[1].val;
    out[46] = t.value[2].val;
    out[47] = t.value[3].val;
}

// ---- Extension field ----

typedef kb31_extension_t ext;

F1_KERNEL(f1_ext_add, ext, ext, ext, uint, x + y)
F1_KERNEL(f1_ext_sub, ext, ext, ext, uint, x - y)
F1_KERNEL(f1_ext_neg, ext, ext, ext, uint, -x)
F1_KERNEL(f1_ext_mul, ext, ext, ext, uint, x * y)
F1_KERNEL(f1_ext_square, ext, ext, ext, uint, x.square())
F1_KERNEL(f1_ext_div, ext, ext, ext, uint, x / y)
F1_KERNEL(f1_ext_inv, ext, ext, ext, uint, x.reciprocal())
F1_KERNEL(f1_ext_frobenius, ext, ext, ext, uint, x.frobenius())
F1_KERNEL(f1_ext_pow, ext, ext, ext, uint, ext::pow(x, z))
F1_KERNEL(f1_ext_pow_u64, ext, ext, ext, ulong, ext::pow_u64(x, z))
F1_KERNEL(f1_ext_exp_pow2, ext, ext, ext, uint, x.exp_power_of_two(z % 33u))
F1_KERNEL(f1_ext_interp, ext, ext, ext, ext, x.interpolateLinear(y, z))
// Mixed base/extension operations: b and aux are base-field elements.
F1_KERNEL(f1_ext_mul_base, ext, kb31_t, ext, kb31_t, x * y)
F1_KERNEL(f1_ext_base_mul, ext, kb31_t, ext, kb31_t, y * x)
F1_KERNEL(f1_ext_add_base, ext, kb31_t, ext, kb31_t, x + y)
F1_KERNEL(f1_ext_div_base, ext, kb31_t, ext, kb31_t, x / y)
F1_KERNEL(f1_ext_interp_base, ext, kb31_t, ext, kb31_t, x.interpolateLinear(y, z))
F1_KERNEL(f1_ext_eq, ext, ext, uint, uint,
          uint(x == y) | (uint(x != y) << 1) | (uint(x.is_zero()) << 2))

// Compound assignment on device, threadgroup and thread objects (3 outputs per element):
//   device:      ((x + y) * x - y) * b0, then /= y   (b0 = y.value[0])
//   threadgroup: ((y * x) + x - y) / x
//   thread:      (x * x - y) * y
kernel void f1_ext_compound(F1_ARGS(ext, ext, ext, uint), uint l [[thread_index_in_threadgroup]]) {
    threadgroup ext sh[256];
    const bool live = i < n;
    const ext x = live ? a[i] : ext::zero();
    const ext y = live ? b[i] : ext::zero();
    sh[l] = y;
    sh[l] *= x;
    sh[l] += x;
    sh[l] -= y;
    sh[l] /= x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) {
        return;
    }
    device ext& d = out[3 * i];
    d = x;
    d += y;
    d *= x;
    d -= y;
    d *= y.value[0];
    d /= y;
    out[3 * i + 1] = sh[l];
    ext t = x;
    t *= x;
    t -= y;
    t *= y;
    out[3 * i + 2] = t;
}

// CUDA-style loads and stores through every pointer kind: out[i] = load(a, i) + load(sh, l) +
// load(t, 0), stored with ext::store; base-field values likewise into the low word of aux-free
// slots (out is n ext values; b is unused).
kernel void f1_ext_load_store(F1_ARGS(ext, kb31_t, ext, uint), uint l [[thread_index_in_threadgroup]]) {
    threadgroup ext sh[256];
    threadgroup kb31_t shb[256];
    const bool live = i < n;
    const ext x = live ? ext::load(a, i) : ext::zero();
    const kb31_t y = live ? kb31_t::load(b, i) : kb31_t::zero();
    ext::store(sh, l, x);
    kb31_t::store(shb, l, y);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) {
        return;
    }
    ext t[1];
    ext::store(t, 0, ext::load(sh, l));
    kb31_t u[1];
    kb31_t::store(u, 0, kb31_t::load(shb, l));
    ext::store(out, i, ext::load(t, 0) + kb31_t::load(u, 0));
}

// shfl_bfly: lane l takes lane l ^ m of its simdgroup, with m = (i / 32) % 32 (uniform per
// simdgroup). n is a multiple of 32, so every simdgroup is full.
kernel void f1_kb_shfl_bfly(F1_ARGS(kb31_t, kb31_t, kb31_t, uint)) {
    // Every lane takes part in the shuffle; lanes past n (the last threadgroup) shuffle zeros.
    kb31_t x = i < n ? a[i] : kb31_t::zero();
    x.shfl_bfly((i / 32u) % 32u);
    if (i < n) {
        out[i] = x;
    }
}
