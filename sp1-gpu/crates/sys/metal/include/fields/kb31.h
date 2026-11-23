// KoalaBear base field for the Metal backend (docs/metal-port/PLAN.md section 4.3, item F1).
//
// MSL port of the device class in `include/fields/kb31_t.cuh`. The field is F_p with
// p = 2^31 - 2^24 + 1 = 0x7f000001. Elements are stored in Montgomery form with R = 2^32, exactly
// as on CUDA/HIP/SYCL and in Plonky3's `KoalaBear` (`#[repr(transparent)]` over the Montgomery
// `u32`), so device buffers are bit-compatible with both. Every operation returns the unique
// reduced representative in [0, p), so the results equal CUDA's bit for bit whatever instruction
// sequence computes them.
//
// Rules this header follows (PLAN section 4.3 and 4.4, the risc0 R17/R17b lessons):
// - Every function is `always_inline` and has internal linkage (KB31_FN), so no out-of-line copy
//   exists for the metallib linker to bind to another `.air`'s version, and no by-value aggregate is
//   passed to an outlined call.
// - Constructors initialise `val` in their member initialiser; the default constructors are
//   trivial (no zeroing loop over arrays), as `= default` is on CUDA.
// - Binary, unary and comparison operators are by-value hidden friends, so either operand may live
//   in any address space: it is copied into a thread value first.
// - Compound assignments modify the object in place and exist for thread, device and threadgroup
//   objects.
// - Member functions other than compound assignment are for thread objects. The `constant` copy
//   rule: to call one on a `device`, `threadgroup` or `constant` element, copy it first
//   (`kb31_t x = table[i]; x.reciprocal()`), because MSL binds `this` to the thread address space.
// - Only 32-bit multiplies: `a * b` plus `mulhi(a, b)` and a signed Montgomery reduction.
//
// Constructor semantics are CUDA's, and they differ by argument type:
// - `kb31_t(uint raw)`: the raw Montgomery word, unchanged (`kb31_t(3u)` is 3 * 2^-32 mod p).
// - `kb31_t(int n)`: the canonical integer n, converted to Montgomery form (`kb31_t(3)` is 3).
//   It is constexpr, so a program-scope `constant kb31_t T[] = {kb31_t(1423960925), ...}` is folded
//   at compile time. Unlike CUDA, a negative n gives n mod p (CUDA's conversion is only meant for
//   n >= 0 and no kernel passes a negative value).
// - `kb31_t::from_canonical_u32(x)`: x mod p for any 32-bit x, at run time (one multiply).
//
// Not ported: CUDA's lazily reduced `kb31_t::accel_t` (no kernel uses it); `operator*` returns the
// reduced product, as on SYCL. CUDA's `operator()(p)` power shorthand is `x ^ p` here.
#pragma once

#include <metal_stdlib>

// always_inline plus internal linkage for every field function (see above). The IR audit (G-IR)
// also compiles with `-DKB31_FN='inline __attribute__((internal_linkage))'` to let the compiler
// decide the inlining; kernels never define it.
#ifndef KB31_FN
#define KB31_FN inline __attribute__((always_inline, internal_linkage))
#endif

struct kb31_t {
    using mem_t = kb31_t;

    // The Montgomery word, always in [0, MOD).
    uint val;

    static constant uint DEGREE = 1;
    static constant uint NBITS = 31;
    // The prime modulus.
    static constant uint MOD = 0x7f000001u;
    // -MOD^-1 mod 2^32 (CUDA's `M`).
    static constant uint M = 0x7effffffu;
    // MOD^-1 mod 2^32 (Plonky3's MONTY_MU), used by the signed reduction below.
    static constant uint MONTY_MU = 0x81000001u;
    // R^2 mod MOD = 2^64 mod MOD.
    static constant uint RR = 0x17f7efe4u;
    // R mod MOD: the Montgomery form of 1.
    static constant uint ONE = 0x01fffffeu;
    static constant uint MONTY_BITS = 32;

    // ---- Raw-word arithmetic (inputs and outputs in [0, MOD)) ----

    // x < 2 MOD -> x mod MOD.
    static KB31_FN constexpr uint reduce_once(uint x) { return x >= MOD ? x - MOD : x; }

    static KB31_FN constexpr uint add_raw(uint a, uint b) { return reduce_once(a + b); }

    static KB31_FN constexpr uint sub_raw(uint a, uint b) {
        uint d = a - b;
        return a < b ? d + MOD : d;
    }

    static KB31_FN constexpr uint neg_raw(uint a) { return a == 0 ? 0u : MOD - a; }

    // (hi * 2^32 + lo) * 2^-32 mod MOD for hi < MOD: the signed Montgomery reduction.
    // m = lo * MOD^-1 makes the low words of x and m * MOD equal, so (x - m MOD) / 2^32 is exactly
    // hi - mulhi(m, MOD), which lies in (-MOD, MOD).
    static KB31_FN uint redc(uint lo, uint hi) {
        const uint m = lo * MONTY_MU;
        const uint u = metal::mulhi(m, MOD);
        const uint r = hi - u;
        return hi < u ? r + MOD : r;
    }

    // As redc for hi < 2 MOD (sums of up to four products), with one more conditional subtract.
    static KB31_FN uint redc2(uint lo, uint hi) { return reduce_once(redc_wide(lo, hi)); }

    // a * b * 2^-32 mod MOD: the Montgomery product of two raw words.
    static KB31_FN uint mul_raw(uint a, uint b) { return redc(a * b, metal::mulhi(a, b)); }

    // x * 2^-32 mod MOD for x < MOD * 2^32 (CUDA's precondition for monty_reduce).
    static KB31_FN uint monty_reduce(ulong x) { return redc(uint(x), uint(x >> 32)); }

    // Montgomery form of x at compile time (64-bit modulo: use from_canonical_u32 at run time).
    static KB31_FN constexpr uint to_monty(uint x) { return uint((ulong(x) << 32) % MOD); }

    static KB31_FN constexpr uint to_monty_int(int n) {
        const long r = long(n) % long(MOD);
        return to_monty(uint(r < 0 ? r + long(MOD) : r));
    }

    // The canonical value of a Montgomery word.
    static KB31_FN uint from_monty(uint x) { return redc(x, 0u); }

    // ---- Constructors (trivial default; see the header comment for uint vs int) ----

    kb31_t() = default;
    kb31_t() threadgroup = default;
    kb31_t() device = default;

    KB31_FN constexpr kb31_t(uint raw) : val(raw) {}
    KB31_FN constexpr kb31_t(uint raw) constant : val(raw) {}
    KB31_FN constexpr kb31_t(uint raw) threadgroup : val(raw) {}
    KB31_FN constexpr kb31_t(uint raw) device : val(raw) {}

    KB31_FN constexpr kb31_t(int n) : val(to_monty_int(n)) {}
    KB31_FN constexpr kb31_t(int n) constant : val(to_monty_int(n)) {}
    KB31_FN constexpr kb31_t(int n) threadgroup : val(to_monty_int(n)) {}
    KB31_FN constexpr kb31_t(int n) device : val(to_monty_int(n)) {}

    // ---- Named constructors ----

    static KB31_FN constexpr kb31_t from_raw(uint raw) { return kb31_t(raw); }
    static KB31_FN constexpr kb31_t zero() { return kb31_t(0u); }
    static KB31_FN constexpr kb31_t one() { return kb31_t(ONE); }
    static KB31_FN constexpr kb31_t two() { return kb31_t(to_monty(2)); }
    // x mod p for any 32-bit x (x * R^2 * R^-1).
    static KB31_FN kb31_t from_canonical_u32(uint x) { return kb31_t(mul_raw(x, RR)); }
    static KB31_FN kb31_t from_canonical_u16(ushort x) { return from_canonical_u32(uint(x)); }
    static KB31_FN kb31_t from_canonical_u8(uchar x) { return from_canonical_u32(uint(x)); }
    static KB31_FN constexpr kb31_t from_bool(bool x) { return kb31_t(x ? ONE : 0u); }

    static KB31_FN constexpr uint bit_length() { return 31; }

    // ---- Accessors (thread objects; copy other address spaces first) ----

    KB31_FN uint as_canonical_u32() const { return from_monty(val); }
    KB31_FN constexpr uint len() const { return 1; }
    KB31_FN constexpr uint operator*() const { return val; }
    KB31_FN constexpr uint operator[](uint) const { return val; }
    KB31_FN constexpr bool is_zero() const { return val == 0; }
    KB31_FN constexpr bool is_one() const { return val == ONE; }
    KB31_FN void set_to_zero() { val = 0; }

    // Canonical value in val -> its Montgomery form (CUDA's `to()`), and back (`from()`).
    KB31_FN void to() { val = mul_raw(val, RR); }
    KB31_FN void from() { val = from_monty(val); }

    // ---- Operators (by-value hidden friends: any operand address space) ----

    friend KB31_FN kb31_t operator+(kb31_t a, kb31_t b) { return kb31_t(add_raw(a.val, b.val)); }
    friend KB31_FN kb31_t operator-(kb31_t a, kb31_t b) { return kb31_t(sub_raw(a.val, b.val)); }
    friend KB31_FN kb31_t operator-(kb31_t a) { return kb31_t(neg_raw(a.val)); }
    friend KB31_FN kb31_t operator*(kb31_t a, kb31_t b) { return kb31_t(mul_raw(a.val, b.val)); }
    friend KB31_FN constexpr bool operator==(kb31_t a, kb31_t b) { return a.val == b.val; }
    friend KB31_FN constexpr bool operator!=(kb31_t a, kb31_t b) { return a.val != b.val; }

    // a * 2^l and a / 2^r (CUDA's shift operators).
    friend KB31_FN kb31_t operator<<(kb31_t a, uint l) {
        for (uint i = 0; i < l; i++) {
            a.val = reduce_once(a.val << 1);
        }
        return a;
    }
    friend KB31_FN kb31_t operator>>(kb31_t a, uint r) {
        for (uint i = 0; i < r; i++) {
            a.val = (a.val & 1u) ? (a.val >> 1) + ((MOD + 1u) >> 1) : (a.val >> 1);
        }
        return a;
    }

    // a^e by square and multiply (CUDA's `^`; mind its precedence). `pow` is the same.
    static KB31_FN kb31_t pow(kb31_t a, uint e) {
        kb31_t r = one();
        while (e != 0) {
            if (e & 1u) {
                r.val = mul_raw(r.val, a.val);
            }
            a.val = mul_raw(a.val, a.val);
            e >>= 1;
        }
        return r;
    }
    static KB31_FN kb31_t pow_u64(kb31_t a, ulong e) {
        kb31_t r = one();
        while (e != 0) {
            if (e & 1ul) {
                r.val = mul_raw(r.val, a.val);
            }
            a.val = mul_raw(a.val, a.val);
            e >>= 1;
        }
        return r;
    }
    friend KB31_FN kb31_t operator^(kb31_t a, uint e) { return pow(a, e); }
    friend KB31_FN kb31_t operator^(kb31_t a, int e) { return pow(a, uint(e)); }

    // a^(2^log_power).
    KB31_FN kb31_t exp_power_of_two(uint log_power) const {
        kb31_t r = *this;
        for (uint i = 0; i < log_power; i++) {
            r.val = mul_raw(r.val, r.val);
        }
        return r;
    }
    KB31_FN kb31_t exp_power_of_2(uint log_power) const { return exp_power_of_two(log_power); }

    KB31_FN kb31_t square() const { return kb31_t(mul_raw(val, val)); }
    KB31_FN thread kb31_t& sqr() {
        val = mul_raw(val, val);
        return *this;
    }
    friend KB31_FN kb31_t sqr(kb31_t a) { return a.square(); }

    // s^(2^n).
    static KB31_FN kb31_t sqr_n(kb31_t s, uint n) { return s.exp_power_of_two(n); }

    // a^(p-2): 1/a for a != 0, and 0 for a = 0 (as on CUDA). CUDA's addition chain for
    // p - 2 = 0b1111110_111111111111111111111111 (30 squarings, 9 multiplies).
    KB31_FN kb31_t reciprocal() const {
        const kb31_t p1 = *this;
        const kb31_t p10 = sqr_n(p1, 1);
        const kb31_t p11 = p10 * p1;
        const kb31_t p1100 = sqr_n(p11, 2);
        const kb31_t p1111 = p1100 * p11;
        const kb31_t p110000 = sqr_n(p1100, 2);
        const kb31_t p111111 = p110000 * p1111;
        const kb31_t p1111110000 = sqr_n(p111111, 4);
        const kb31_t p1111111111 = p1111110000 * p1111;
        const kb31_t p11111101111 = p1111111111 * p1111110000;
        const kb31_t p111111011110000000000 = sqr_n(p11111101111, 10);
        const kb31_t p111111011111111111111 = p111111011110000000000 * p1111111111;
        const kb31_t p1111110111111111111110000000000 = sqr_n(p111111011111111111111, 10);
        return p1111110111111111111110000000000 * p1111111111;
    }
    KB31_FN kb31_t inverse() const { return reciprocal(); }

    friend KB31_FN kb31_t operator/(kb31_t a, kb31_t b) { return a * b.reciprocal(); }
    // n / a for a canonical integer n (CUDA only allows `1 / a`).
    friend KB31_FN kb31_t operator/(int n, kb31_t a) { return kb31_t(n) * a.reciprocal(); }

    // ---- Compound assignment (in place; thread, device and threadgroup objects) ----

#define KB31_COMPOUND(AS)                                                                         \
    KB31_FN AS kb31_t& operator+=(kb31_t b) AS {                                                 \
        val = add_raw(val, b.val);                                                                \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_t& operator-=(kb31_t b) AS {                                                 \
        val = sub_raw(val, b.val);                                                                \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_t& operator*=(kb31_t b) AS {                                                 \
        val = mul_raw(val, b.val);                                                                \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_t& operator/=(kb31_t b) AS {                                                 \
        val = mul_raw(val, b.reciprocal().val);                                                   \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_t& operator<<=(uint l) AS {                                                  \
        val = (kb31_t(val) << l).val;                                                             \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_t& operator>>=(uint r) AS {                                                  \
        val = (kb31_t(val) >> r).val;                                                             \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_t& operator^=(uint e) AS {                                                   \
        val = pow(kb31_t(val), e).val;                                                            \
        return *this;                                                                             \
    }                                                                                             \
    KB31_FN AS kb31_t& operator^=(int e) AS {                                                    \
        val = pow(kb31_t(val), uint(e)).val;                                                      \
        return *this;                                                                             \
    }
    KB31_COMPOUND(thread)
    KB31_COMPOUND(device)
    KB31_COMPOUND(threadgroup)
#undef KB31_COMPOUND

    // ---- Selection and negation (CUDA names) ----

    // Negates in place when flag is set; returns the new value.
    KB31_FN kb31_t cneg(bool flag) {
        if (flag) {
            val = neg_raw(val);
        }
        return *this;
    }
    static KB31_FN kb31_t cneg(kb31_t a, bool flag) { return a.cneg(flag); }
    static KB31_FN kb31_t csel(kb31_t a, kb31_t b, int sel_a) { return sel_a ? a : b; }
    friend KB31_FN kb31_t czero(kb31_t a, int set_z) { return set_z ? zero() : a; }

    // zero + this * (one - zero).
    KB31_FN kb31_t interpolateLinear(kb31_t one_value, kb31_t zero_value) const {
        return *this * (one_value - zero_value) + zero_value;
    }

    // XOR shuffle across the simdgroup (CUDA's __shfl_xor_sync over a full warp).
    KB31_FN void shfl_bfly(uint lane_mask) {
        val = metal::simd_shuffle_xor(val, ushort(lane_mask));
    }

    // Sum of a[i] * b[i * stride_b] for i < n with one reduction at the end: each product is below
    // MOD^2 < MOD * 2^32, and the accumulator drops MOD * 2^32 (= 0 after the reduction) whenever it
    // reaches it, so it stays below 2 MOD * 2^32 < 2^64.
    static KB31_FN kb31_t dot_product(thread const kb31_t* a, thread const kb31_t* b, uint n,
                                      uint stride_b = 1) {
        const ulong lim = ulong(MOD) << 32;
        ulong acc = 0;
        for (uint i = 0; i < n; i++) {
            acc += ulong(a[i].val) * ulong(b[i * stride_b].val);
            acc = acc >= lim ? acc - lim : acc;
        }
        return kb31_t(monty_reduce(acc));
    }

    // ---- Loads and stores (CUDA's `kb31_t::load(ptr, i)` / `store(ptr, i, v)`) ----

    static KB31_FN kb31_t load(device const kb31_t* p, uint i) { return p[i]; }
    static KB31_FN kb31_t load(constant const kb31_t* p, uint i) { return p[i]; }
    static KB31_FN kb31_t load(threadgroup const kb31_t* p, uint i) { return p[i]; }
    static KB31_FN kb31_t load(thread const kb31_t* p, uint i) { return p[i]; }
    static KB31_FN void store(device kb31_t* p, uint i, kb31_t v) { p[i] = v; }
    static KB31_FN void store(threadgroup kb31_t* p, uint i, kb31_t v) { p[i] = v; }
    static KB31_FN void store(thread kb31_t* p, uint i, kb31_t v) { p[i] = v; }

  private:
    // hi < 2 MOD: the result of redc before its final reduction, in [0, 2 MOD).
    static KB31_FN uint redc_wide(uint lo, uint hi) {
        const uint m = lo * MONTY_MU;
        const uint u = metal::mulhi(m, MOD);
        const uint r = hi - u;
        return hi < u ? r + MOD : r;
    }
};

static_assert(sizeof(kb31_t) == 4, "kb31_t must be one 32-bit word (p3 KoalaBear layout)");
static_assert(alignof(kb31_t) == 4, "kb31_t must be 4-byte aligned");
static_assert(kb31_t::to_monty(1) == kb31_t::ONE, "R mod p");
static_assert(kb31_t::MOD * kb31_t::MONTY_MU == 1u, "MONTY_MU is MOD^-1 mod 2^32");
static_assert(kb31_t::MOD * kb31_t::M == 0xffffffffu, "M is -MOD^-1 mod 2^32");
static_assert(kb31_t::to_monty_int(-1) == kb31_t::MOD - kb31_t::ONE, "-1 in Montgomery form");
