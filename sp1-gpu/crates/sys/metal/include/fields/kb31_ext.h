// Degree-4 extension of KoalaBear for the Metal backend (docs/metal-port/PLAN.md section 4.3,
// item F1).
//
// MSL port of `include/fields/kb31_extension_t.cuh`: F_p[X] / (X^4 - W) with **W = 3**, the
// extension Plonky3 uses for KoalaBear (`BinomiallyExtendable<4>::w() = 3`). This is not risc0's
// BabyBear extension (X^4 = -11): never copy risc0's `fpext.h` formulas here (PLAN 3.0).
// An element is `value[0] + value[1] X + value[2] X^2 + value[3] X^3`, four Montgomery words, the
// layout of CUDA's class and of Plonky3's `BinomialExtensionField<KoalaBear, 4>` (`#[repr(C)]`
// over `[KoalaBear; 4]`). Every operation returns reduced coefficients, so results equal CUDA's
// and Plonky3's bit for bit.
//
// The rules of kb31.h apply (always_inline and internal linkage on every function, in-place
// constructors, trivial default constructors, by-value hidden-friend operators, compound
// assignment for thread/device/threadgroup objects, the `constant` copy rule for other members).
//
// Constructors follow CUDA: `kb31_extension_t(int a, int b = 0, int c = 0, int d = 0)` takes
// canonical integers (constexpr, so it can build program-scope `constant` tables), and the
// conversion from `kb31_t` is implicit, as on CUDA, so `ext + felt` works.
#pragma once

#include "fields/kb31.h"

struct kb31_extension_t {
    static constant uint D = 4;
    // W as a plain integer (CUDA's W_INT).
    static constant uint W_INT = 3;
    static constant uint MOD = kb31_t::MOD;
    static constant uint M = kb31_t::M;
    // 2^32 mod MOD (CUDA's MUL2_32).
    static constant uint MUL2_32 = 0x01fffffeu;

    kb31_t value[4];

    // ---- Constructors ----

    kb31_extension_t() = default;
    kb31_extension_t() threadgroup = default;
    kb31_extension_t() device = default;

    KB31_FN constexpr kb31_extension_t(int a, int b = 0, int c = 0, int d = 0)
        : value{kb31_t(a), kb31_t(b), kb31_t(c), kb31_t(d)} {}
    KB31_FN constexpr kb31_extension_t(int a, int b = 0, int c = 0, int d = 0) constant
        : value{kb31_t::to_monty_int(a), kb31_t::to_monty_int(b), kb31_t::to_monty_int(c),
                kb31_t::to_monty_int(d)} {}

    KB31_FN constexpr kb31_extension_t(kb31_t a) : value{a, kb31_t(0u), kb31_t(0u), kb31_t(0u)} {}
    KB31_FN constexpr kb31_extension_t(kb31_t a) constant
        : value{a.val, 0u, 0u, 0u} {}

    KB31_FN constexpr kb31_extension_t(kb31_t a, kb31_t b, kb31_t c, kb31_t d)
        : value{a, b, c, d} {}
    KB31_FN constexpr kb31_extension_t(kb31_t a, kb31_t b, kb31_t c, kb31_t d) constant
        : value{a.val, b.val, c.val, d.val} {}

    // From four coefficients in a thread array (CUDA's `kb31_extension_t(kb31_t value[4])`).
    KB31_FN explicit kb31_extension_t(thread const kb31_t* v) : value{v[0], v[1], v[2], v[3]} {}

    // ---- Named constructors ----

    static KB31_FN constexpr kb31_extension_t zero() {
        return kb31_extension_t(kb31_t(0u), kb31_t(0u), kb31_t(0u), kb31_t(0u));
    }
    static KB31_FN constexpr kb31_extension_t one() {
        return kb31_extension_t(kb31_t::one(), kb31_t(0u), kb31_t(0u), kb31_t(0u));
    }
    static KB31_FN constexpr kb31_extension_t two() {
        return kb31_extension_t(kb31_t::two(), kb31_t(0u), kb31_t(0u), kb31_t(0u));
    }
    static KB31_FN constexpr kb31_extension_t from_bool(bool x) {
        return kb31_extension_t(kb31_t::from_bool(x));
    }
    // W in Montgomery form (CUDA's `W`).
    static KB31_FN constexpr kb31_t w() { return kb31_t(int(W_INT)); }

    // ---- Accessors (thread objects) ----

    KB31_FN bool is_zero() const {
        return (value[0].val | value[1].val | value[2].val | value[3].val) == 0;
    }

    // ---- Operators (by-value hidden friends) ----

    friend KB31_FN kb31_extension_t operator+(kb31_extension_t a, kb31_extension_t b) {
        return kb31_extension_t(a.value[0] + b.value[0], a.value[1] + b.value[1],
                                a.value[2] + b.value[2], a.value[3] + b.value[3]);
    }
    friend KB31_FN kb31_extension_t operator-(kb31_extension_t a, kb31_extension_t b) {
        return kb31_extension_t(a.value[0] - b.value[0], a.value[1] - b.value[1],
                                a.value[2] - b.value[2], a.value[3] - b.value[3]);
    }
    friend KB31_FN kb31_extension_t operator-(kb31_extension_t a) {
        return kb31_extension_t(-a.value[0], -a.value[1], -a.value[2], -a.value[3]);
    }
    friend KB31_FN kb31_extension_t operator*(kb31_extension_t a, kb31_t b) {
        return kb31_extension_t(a.value[0] * b, a.value[1] * b, a.value[2] * b, a.value[3] * b);
    }
    friend KB31_FN kb31_extension_t operator*(kb31_t a, kb31_extension_t b) { return b * a; }
    friend KB31_FN kb31_extension_t operator*(kb31_extension_t a, kb31_extension_t b) {
        return mul(a, b);
    }
    friend KB31_FN bool operator==(kb31_extension_t a, kb31_extension_t b) {
        return ((a.value[0].val ^ b.value[0].val) | (a.value[1].val ^ b.value[1].val) |
                (a.value[2].val ^ b.value[2].val) | (a.value[3].val ^ b.value[3].val)) == 0;
    }
    friend KB31_FN bool operator!=(kb31_extension_t a, kb31_extension_t b) { return !(a == b); }

    // The product in F_p[X]/(X^4 - 3). W is folded into b's coefficients first (3 b_j mod p with
    // additions only), so each result column is a sum of four products below p^2. That sum is
    // below 4 p^2 < 2^64, and its high word is below 2 p, so one Montgomery reduction with two
    // conditional corrections gives the reduced coefficient (the same values as CUDA's
    // lazy-accumulation multiply and HIP's W-folded one).
    static KB31_FN kb31_extension_t mul(kb31_extension_t a, kb31_extension_t b) {
        const uint x0 = a.value[0].val, x1 = a.value[1].val, x2 = a.value[2].val,
                   x3 = a.value[3].val;
        const uint y0 = b.value[0].val, y1 = b.value[1].val, y2 = b.value[2].val,
                   y3 = b.value[3].val;
        const uint y1w = times_w(y1), y2w = times_w(y2), y3w = times_w(y3);
        const ulong c0 = wide(x0, y0) + wide(x1, y3w) + wide(x2, y2w) + wide(x3, y1w);
        const ulong c1 = wide(x0, y1) + wide(x1, y0) + wide(x2, y3w) + wide(x3, y2w);
        const ulong c2 = wide(x0, y2) + wide(x1, y1) + wide(x2, y0) + wide(x3, y3w);
        const ulong c3 = wide(x0, y3) + wide(x1, y2) + wide(x2, y1) + wide(x3, y0);
        return kb31_extension_t(kb31_t(reduce_column(c0)), kb31_t(reduce_column(c1)),
                                kb31_t(reduce_column(c2)), kb31_t(reduce_column(c3)));
    }

    KB31_FN kb31_extension_t square() const { return mul(*this, *this); }

    // a^e by square and multiply.
    static KB31_FN kb31_extension_t pow(kb31_extension_t a, uint e) {
        // A local copy, so the by-value parameter is never written after a call (R17 tier S when
        // the compiler outlines mul).
        kb31_extension_t base = a;
        kb31_extension_t r = one();
        while (e != 0) {
            if (e & 1u) {
                r = mul(r, base);
            }
            base = mul(base, base);
            e >>= 1;
        }
        return r;
    }
    static KB31_FN kb31_extension_t pow_u64(kb31_extension_t a, ulong e) {
        // A local copy, so the by-value parameter is never written after a call (R17 tier S when
        // the compiler outlines mul).
        kb31_extension_t base = a;
        kb31_extension_t r = one();
        while (e != 0) {
            if (e & 1ul) {
                r = mul(r, base);
            }
            base = mul(base, base);
            e >>= 1;
        }
        return r;
    }

    // a^(2^log_power).
    KB31_FN kb31_extension_t exp_power_of_two(uint log_power) const {
        kb31_extension_t r = *this;
        for (uint i = 0; i < log_power; i++) {
            r = mul(r, r);
        }
        return r;
    }

    // The Frobenius map a -> a^p: X^p = X * (X^4)^((p-1)/4) = z X with z = 3^((p-1)/4)
    // = 2113994754 (Plonky3's dth_root), so coefficient i is scaled by z^i (z^2 = -1, z^3 = -z).
    KB31_FN kb31_extension_t frobenius() const {
        const kb31_t z = kb31_t(2113994754);
        return kb31_extension_t(value[0], value[1] * z, -value[2], -(value[3] * z));
    }

    // 1/a for a != 0, and 0 for a = 0 (as on CUDA). With y = X^2 (y^2 = W), write
    // a = A + X B, A = a0 + a2 y, B = a1 + a3 y. Then a(X) a(-X) = A^2 - y B^2 = n0 + n1 y with
    //   n0 = a0^2 + W a2^2 - 2 W a1 a3,  n1 = 2 a0 a2 - a1^2 - W a3^2,
    // and (n0 + n1 y)(n0 - n1 y) = n0^2 - W n1^2 = c in F_p. So 1/a = a(-X) (n0 - n1 y) / c.
    // CUDA computes the same element through three Frobenius maps; the inverse is unique.
    KB31_FN kb31_extension_t reciprocal() const {
        const kb31_t a0 = value[0], a1 = value[1], a2 = value[2], a3 = value[3];
        const kb31_t W = w();
        const kb31_t a1a3 = a1 * a3;
        const kb31_t n0 = a0 * a0 + W * (a2 * a2 - (a1a3 + a1a3));
        const kb31_t a0a2 = a0 * a2;
        const kb31_t n1 = (a0a2 + a0a2) - a1 * a1 - W * (a3 * a3);
        const kb31_t c = n0 * n0 - W * (n1 * n1);
        const kb31_t ic = c.reciprocal();
        const kb31_t d0 = n0 * ic, d1 = n1 * ic;
        // a(-X) (d0 - d1 y) = (a0 + a2 y)(d0 - d1 y) - X (a1 + a3 y)(d0 - d1 y).
        return kb31_extension_t(a0 * d0 - W * (a2 * d1), W * (a3 * d1) - a1 * d0,
                                a2 * d0 - a0 * d1, a1 * d1 - a3 * d0);
    }
    KB31_FN kb31_extension_t inverse() const { return reciprocal(); }
    // CUDA's name for the inverse of a non-zero element.
    KB31_FN kb31_extension_t frobeniusInverse() const { return reciprocal(); }

    friend KB31_FN kb31_extension_t operator/(kb31_extension_t a, kb31_extension_t b) {
        return mul(a, b.reciprocal());
    }
    friend KB31_FN kb31_extension_t operator/(kb31_extension_t a, kb31_t b) {
        return a * b.reciprocal();
    }

    // zero + this * (one - zero), for extension and for base-field endpoints.
    KB31_FN kb31_extension_t interpolateLinear(kb31_extension_t one_value,
                                               kb31_extension_t zero_value) const {
        return mul(*this, one_value - zero_value) + zero_value;
    }
    KB31_FN kb31_extension_t interpolateLinear(kb31_t one_value, kb31_t zero_value) const {
        const kb31_extension_t m = *this * (one_value - zero_value);
        return kb31_extension_t(m.value[0] + zero_value, m.value[1], m.value[2], m.value[3]);
    }

    // ---- Compound assignment (in place; thread, device and threadgroup objects) ----

// Straight-line element updates (no loop over the private array; R17).
#define KB31_EXT_COMPOUND(AS)                                                                     \
    KB31_FN AS kb31_extension_t& operator+=(kb31_extension_t b) AS {                             \
        value[0].val = kb31_t::add_raw(value[0].val, b.value[0].val);                             \
        value[1].val = kb31_t::add_raw(value[1].val, b.value[1].val);                             \
        value[2].val = kb31_t::add_raw(value[2].val, b.value[2].val);                             \
        value[3].val = kb31_t::add_raw(value[3].val, b.value[3].val);                             \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_extension_t& operator-=(kb31_extension_t b) AS {                             \
        value[0].val = kb31_t::sub_raw(value[0].val, b.value[0].val);                             \
        value[1].val = kb31_t::sub_raw(value[1].val, b.value[1].val);                             \
        value[2].val = kb31_t::sub_raw(value[2].val, b.value[2].val);                             \
        value[3].val = kb31_t::sub_raw(value[3].val, b.value[3].val);                             \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_extension_t& operator*=(kb31_t b) AS {                                       \
        value[0].val = kb31_t::mul_raw(value[0].val, b.val);                                      \
        value[1].val = kb31_t::mul_raw(value[1].val, b.val);                                      \
        value[2].val = kb31_t::mul_raw(value[2].val, b.val);                                      \
        value[3].val = kb31_t::mul_raw(value[3].val, b.val);                                      \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_extension_t& operator*=(kb31_extension_t b) AS {                             \
        const kb31_extension_t r =                                                                \
            mul(kb31_extension_t(kb31_t(value[0].val), kb31_t(value[1].val),                      \
                                 kb31_t(value[2].val), kb31_t(value[3].val)),                     \
                b);                                                                               \
        value[0].val = r.value[0].val;                                                            \
        value[1].val = r.value[1].val;                                                            \
        value[2].val = r.value[2].val;                                                            \
        value[3].val = r.value[3].val;                                                            \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_extension_t& operator/=(kb31_extension_t b) AS {                             \
        return *this *= b.reciprocal();                                                           \
    }
    KB31_EXT_COMPOUND(thread)
    KB31_EXT_COMPOUND(device)
    KB31_EXT_COMPOUND(threadgroup)
#undef KB31_EXT_COMPOUND

    // ---- Loads and stores (CUDA's vectorised `load(ptr, i)` / `store(ptr, i, v)`) ----
    // Plain element copies: the compiler merges the four adjacent words, and a copy has no
    // alignment requirement beyond the struct's own 4 bytes.

    static KB31_FN kb31_extension_t load(device const kb31_extension_t* p, uint i) { return p[i]; }
    static KB31_FN kb31_extension_t load(constant const kb31_extension_t* p, uint i) {
        return p[i];
    }
    static KB31_FN kb31_extension_t load(threadgroup const kb31_extension_t* p, uint i) {
        return p[i];
    }
    static KB31_FN kb31_extension_t load(thread const kb31_extension_t* p, uint i) { return p[i]; }
    static KB31_FN void store(device kb31_extension_t* p, uint i, kb31_extension_t v) { p[i] = v; }
    static KB31_FN void store(threadgroup kb31_extension_t* p, uint i, kb31_extension_t v) {
        p[i] = v;
    }
    static KB31_FN void store(thread kb31_extension_t* p, uint i, kb31_extension_t v) { p[i] = v; }

  private:
    // 3 v mod p for v < p, with additions only.
    static KB31_FN uint times_w(uint v) {
        return kb31_t::add_raw(kb31_t::add_raw(v, v), v);
    }
    // The 64-bit product of two words from 32-bit multiplies.
    static KB31_FN ulong wide(uint a, uint b) {
        return as_type<ulong>(uint2(a * b, metal::mulhi(a, b)));
    }
    // A column below 4 p^2 (high word below 2 p) -> its reduced Montgomery word.
    static KB31_FN uint reduce_column(ulong c) { return kb31_t::redc2(uint(c), uint(c >> 32)); }
};

static_assert(sizeof(kb31_extension_t) == 16, "four Montgomery words (p3 layout)");
static_assert(alignof(kb31_extension_t) == 4, "the alignment of CUDA's class and of [KoalaBear; 4]");

// CUDA's `config.cuh` names.
using felt_t = kb31_t;
using ext_t = kb31_extension_t;
