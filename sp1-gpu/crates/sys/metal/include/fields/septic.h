// KoalaBear septic extension F_{p^7} = F_p[z]/(z^7 - 3z - 5) and the septic curve
// y^2 = x^3 + 45x + 41z^3 over it (the Global chip's interaction digests), for the Metal backend.
// docs/metal-port/PLAN.md section 6, wave 1, item F2.
//
// Port of include/fields/kb31_septic_extension_t.cuh (CUDA/HIP/SYCL share that file) with the
// Rust references crates/hypercube/src/septic_{extension,curve,digest}.rs as the specification.
// The CUDA type and method names are kept so kernel ports change as little as possible. Where the
// CUDA header and the Rust reference differ, this header follows Rust (see notes/F2.md):
// - sqrt(1) returns 1 early, as Rust does (CUDA runs Cipolla on 1, which also gives 1: a
//   mutation without the early return passes the conformance suite);
// - is_square() and sqrt_checked() are added: Rust's sqrt() is "None unless square", CUDA left
//   the square test to its caller (global.cu computes pow_r() ^ ((p-1)/2)).
// Additions with no CUDA counterpart: sum_checker_y, double_point, add_incomplete,
// sub_incomplete, neg, check_on_point, the digest start point (DIGEST_SUM_START) and
// bb31_septic_digest_t::operator+ (Rust SepticDigest::add).
//
// Representation (bit-for-bit p3's / slop's, so device buffers are shared with the host):
// - a base element is one uint in Montgomery form with R = 2^32, fully reduced (< p);
// - a septic element is 7 base elements, the coefficient of z^0 first (SepticExtension<F>);
// - a curve point is x then y (14 uints, SepticCurve<F> is repr(C)); (0, 0) is the point at
//   infinity of the complete addition, as in the CUDA header.
// All types are plain aggregates (no constructors), so they may live in threadgroup memory.
// Values are `thread`: kernels load() from device/constant memory, operate, and store().
// DIFFERENCE FROM CUDA: a declaration `T x;` leaves x UNINITIALISED. CUDA's default
// constructors zero it (kb31_septic_extension_t() is 0; bb31_septic_curve_t() and
// bb31_septic_digest_t() are the point (0, 0), i.e. infinity). A kernel port that relies on that
// must write `T::zero()` / `bb31_septic_curve_t::infinity()` explicitly.
//
// The base field. F1 owns fields/kb31.h (KoalaBear), which did not exist when this header was
// written (F1 and F2 are parallel wave-1 items). septic_kb31_t below is a minimal, private
// KoalaBear with the same representation and the CUDA kb31_t method names, so the merge can make
// it an alias of F1's kb31_t once both conformance suites agree (notes/F2.md, "Merge").
//
// Translation rules (PLAN section 4): every function is always_inline with internal linkage
// (SP1_FIELD_INLINE, field_common.h); no 64-bit integer arithmetic (32-bit mul/mulhi only); no
// __int128; no recursion; no out-of-line by-value aggregate ops; constant tables are
// program-scope `constant` (internal linkage); fixed-count loops are written out (SP1_UNROLL*),
// so no coefficient array stays a private-memory alloca in the AIR (field_common.h).
#pragma once

#include <metal_stdlib>

#include "field_common.h"

// ---------------------------------------------------------------------------------------------
// KoalaBear base field (private to this header; see above)
// ---------------------------------------------------------------------------------------------

namespace sp1_septic_detail {

constant constexpr uint KB_P = 0x7f000001u;   // 2^31 - 2^24 + 1
constant constexpr uint KB_MU = 0x81000001u;  // p^-1 mod 2^32
constant constexpr uint KB_RR = 0x17f7efe4u;  // 2^64 mod p
constant constexpr uint KB_ONE = 0x01fffffeu; // 2^32 mod p

// Montgomery reduction of hi * 2^32 + lo (< p * 2^32): (hi * 2^32 + lo) / 2^32 mod p, in [0, p).
// m * p has the same low word as lo (m = lo * p^-1), so the low words cancel exactly.
static SP1_FIELD_INLINE uint kb_reduce(uint lo, uint hi) {
    uint m = lo * KB_MU;
    uint mp_hi = metal::mulhi(m, KB_P);
    uint r = hi - mp_hi;
    return hi < mp_hi ? r + KB_P : r;
}

static SP1_FIELD_INLINE uint kb_mul(uint a, uint b) {
    return kb_reduce(a * b, metal::mulhi(a, b));
}

static SP1_FIELD_INLINE uint kb_add(uint a, uint b) {
    uint r = a + b; // a, b < p < 2^31: no wrap
    return r >= KB_P ? r - KB_P : r;
}

static SP1_FIELD_INLINE uint kb_sub(uint a, uint b) {
    uint r = a - b;
    return a < b ? r + KB_P : r;
}

} // namespace sp1_septic_detail

// Montgomery form of a canonical constant, at compile time (x < p).
#define SP1_KB_MONT(x) ((uint)((((ulong)(x)) << 32) % 0x7f000001ul))

struct septic_kb31_t {
    uint val; // Montgomery form, < p

    static constant constexpr uint MOD = sp1_septic_detail::KB_P;

    static SP1_FIELD_INLINE septic_kb31_t from_raw(uint mont) {
        septic_kb31_t r;
        r.val = mont;
        return r;
    }
    static SP1_FIELD_INLINE septic_kb31_t zero() { return from_raw(0u); }
    static SP1_FIELD_INLINE septic_kb31_t one() { return from_raw(sp1_septic_detail::KB_ONE); }
    // x < p.
    static SP1_FIELD_INLINE septic_kb31_t from_canonical_u32(uint x) {
        return from_raw(sp1_septic_detail::kb_mul(x, sp1_septic_detail::KB_RR));
    }
    static SP1_FIELD_INLINE septic_kb31_t from_canonical_u16(ushort x) {
        return from_canonical_u32((uint)x);
    }
    static SP1_FIELD_INLINE septic_kb31_t two() { return from_canonical_u32(2u); }
    static SP1_FIELD_INLINE septic_kb31_t from_bool(bool b) { return b ? one() : zero(); }

    SP1_FIELD_INLINE uint as_canonical_u32() const {
        return sp1_septic_detail::kb_reduce(val, 0u);
    }

    friend SP1_FIELD_INLINE septic_kb31_t operator+(septic_kb31_t a, septic_kb31_t b) {
        return from_raw(sp1_septic_detail::kb_add(a.val, b.val));
    }
    friend SP1_FIELD_INLINE septic_kb31_t operator-(septic_kb31_t a, septic_kb31_t b) {
        return from_raw(sp1_septic_detail::kb_sub(a.val, b.val));
    }
    friend SP1_FIELD_INLINE septic_kb31_t operator*(septic_kb31_t a, septic_kb31_t b) {
        return from_raw(sp1_septic_detail::kb_mul(a.val, b.val));
    }
    SP1_FIELD_INLINE septic_kb31_t operator-() const {
        return from_raw(sp1_septic_detail::kb_sub(0u, val));
    }
    SP1_FIELD_INLINE thread septic_kb31_t& operator+=(septic_kb31_t b) {
        val = sp1_septic_detail::kb_add(val, b.val);
        return *this;
    }
    SP1_FIELD_INLINE thread septic_kb31_t& operator-=(septic_kb31_t b) {
        val = sp1_septic_detail::kb_sub(val, b.val);
        return *this;
    }
    SP1_FIELD_INLINE thread septic_kb31_t& operator*=(septic_kb31_t b) {
        val = sp1_septic_detail::kb_mul(val, b.val);
        return *this;
    }
    SP1_FIELD_INLINE bool operator==(septic_kb31_t b) const { return val == b.val; }
    SP1_FIELD_INLINE bool operator!=(septic_kb31_t b) const { return val != b.val; }

    SP1_FIELD_INLINE septic_kb31_t square() const { return *this * *this; }

    // a^e by square-and-multiply (CUDA kb31_t operator^; F1's kb31_t has the same operator).
    // Mind the precedence: `(a ^ e) == b`.
    friend SP1_FIELD_INLINE septic_kb31_t operator^(septic_kb31_t a, uint e) {
        septic_kb31_t result = one();
        septic_kb31_t base = a;
        // @sp1-loop: square-and-multiply on two by-value aggregates (septic base field / Cipolla pair); production: every SP1_FIELD_INLINE op is always_inline, so no call stays in the loop (R17 needs one); auto-* variants: tier B/C only (X2 review, E-W1-9)
        while (e != 0u) {
            if (e & 1u) {
                result *= base;
            }
            base *= base;
            e >>= 1;
        }
        return result;
    }

    // 1 / this (Fermat: this^(p-2)); 0 maps to 0.
    SP1_FIELD_INLINE septic_kb31_t reciprocal() const { return *this ^ (MOD - 2u); }
};

// ---------------------------------------------------------------------------------------------
// Constants (canonical values, as in the Rust sources; converted to Montgomery at compile time)
// ---------------------------------------------------------------------------------------------

namespace sp1_septic_detail {

// z^(i*p) (frobenius) and z^(i*p^2) (double frobenius) for i = 0..6, row i = 7 coefficients
// (Rust SepticExtension::z_pow_p / z_pow_p2; CUDA constants::frobenius_const).
constant uint FROBENIUS[49] = {
    SP1_KB_MONT(1u),          SP1_KB_MONT(0u),          SP1_KB_MONT(0u),
    SP1_KB_MONT(0u),          SP1_KB_MONT(0u),          SP1_KB_MONT(0u),
    SP1_KB_MONT(0u),          SP1_KB_MONT(1272123317u), SP1_KB_MONT(1950759909u),
    SP1_KB_MONT(1879852731u), SP1_KB_MONT(746569225u),  SP1_KB_MONT(180350946u),
    SP1_KB_MONT(1600835585u), SP1_KB_MONT(333893434u),  SP1_KB_MONT(129050189u),
    SP1_KB_MONT(1749509219u), SP1_KB_MONT(983995729u),  SP1_KB_MONT(711096547u),
    SP1_KB_MONT(1505254548u), SP1_KB_MONT(639452798u),  SP1_KB_MONT(68186395u),
    SP1_KB_MONT(1911662442u), SP1_KB_MONT(1095215454u), SP1_KB_MONT(1794102427u),
    SP1_KB_MONT(1173566779u), SP1_KB_MONT(140526665u),  SP1_KB_MONT(110899104u),
    SP1_KB_MONT(1387282150u), SP1_KB_MONT(1366416596u), SP1_KB_MONT(1212861u),
    SP1_KB_MONT(2104391040u), SP1_KB_MONT(1447859676u), SP1_KB_MONT(308944373u),
    SP1_KB_MONT(106444152u),  SP1_KB_MONT(1362577042u), SP1_KB_MONT(1411781189u),
    SP1_KB_MONT(1580508159u), SP1_KB_MONT(1332301780u), SP1_KB_MONT(1528790701u),
    SP1_KB_MONT(380217034u),  SP1_KB_MONT(1752756730u), SP1_KB_MONT(989817517u),
    SP1_KB_MONT(37669840u),   SP1_KB_MONT(439102875u),  SP1_KB_MONT(410223214u),
    SP1_KB_MONT(964813232u),  SP1_KB_MONT(1250258104u), SP1_KB_MONT(877333757u),
    SP1_KB_MONT(222095778u),
};

constant uint DOUBLE_FROBENIUS[49] = {
    SP1_KB_MONT(1u),          SP1_KB_MONT(0u),          SP1_KB_MONT(0u),
    SP1_KB_MONT(0u),          SP1_KB_MONT(0u),          SP1_KB_MONT(0u),
    SP1_KB_MONT(0u),          SP1_KB_MONT(1330073564u), SP1_KB_MONT(1724372201u),
    SP1_KB_MONT(942213154u),  SP1_KB_MONT(258987814u),  SP1_KB_MONT(1836986639u),
    SP1_KB_MONT(566030553u),  SP1_KB_MONT(2086945921u), SP1_KB_MONT(473977877u),
    SP1_KB_MONT(99096011u),   SP1_KB_MONT(1919717963u), SP1_KB_MONT(733784355u),
    SP1_KB_MONT(1167998744u), SP1_KB_MONT(19619652u),   SP1_KB_MONT(1354518805u),
    SP1_KB_MONT(1040563478u), SP1_KB_MONT(1866766699u), SP1_KB_MONT(1875293643u),
    SP1_KB_MONT(846885082u),  SP1_KB_MONT(1921678452u), SP1_KB_MONT(2127718474u),
    SP1_KB_MONT(1489297699u), SP1_KB_MONT(1350284585u), SP1_KB_MONT(1583164394u),
    SP1_KB_MONT(512913106u),  SP1_KB_MONT(1818487640u), SP1_KB_MONT(2116891899u),
    SP1_KB_MONT(318922921u),  SP1_KB_MONT(1013732863u), SP1_KB_MONT(887772098u),
    SP1_KB_MONT(1971095075u), SP1_KB_MONT(843183752u),  SP1_KB_MONT(711838602u),
    SP1_KB_MONT(1717807390u), SP1_KB_MONT(521017530u),  SP1_KB_MONT(1548716569u),
    SP1_KB_MONT(372606377u),  SP1_KB_MONT(357514301u),  SP1_KB_MONT(335089633u),
    SP1_KB_MONT(330400379u),  SP1_KB_MONT(1545190367u), SP1_KB_MONT(1813349020u),
    SP1_KB_MONT(1393941056u),
};

// The LogUp-GKR universal hash x * A + B (CUDA constants::A_EC_LOGUP / B_EC_LOGUP).
constant uint A_EC_LOGUP[7] = {
    SP1_KB_MONT(0x31415926u), SP1_KB_MONT(0x53589793u), SP1_KB_MONT(0x23846264u),
    SP1_KB_MONT(0x33832795u), SP1_KB_MONT(0x02884197u), SP1_KB_MONT(0x16939937u),
    SP1_KB_MONT(0x51058209u),
};
constant uint B_EC_LOGUP[7] = {
    SP1_KB_MONT(0x74944592u), SP1_KB_MONT(0x30781640u), SP1_KB_MONT(0x62862089u),
    SP1_KB_MONT(0x09862803u), SP1_KB_MONT(0x48253421u), SP1_KB_MONT(0x17067982u),
    SP1_KB_MONT(0x14808651u),
};

// CURVE_WITNESS_DUMMY_POINT_{X,Y} (septic_curve.rs).
constant uint DUMMY_X[7] = {
    SP1_KB_MONT(0x2718281u + (1u << 24)), SP1_KB_MONT(0x8284590u), SP1_KB_MONT(0x4523536u),
    SP1_KB_MONT(0x0287471u),              SP1_KB_MONT(0x3526624u), SP1_KB_MONT(0x9775724u),
    SP1_KB_MONT(0x7093699u),
};
constant uint DUMMY_Y[7] = {
    SP1_KB_MONT(1250555984u), SP1_KB_MONT(1592495468u), SP1_KB_MONT(656721246u),
    SP1_KB_MONT(420301347u),  SP1_KB_MONT(2125819749u), SP1_KB_MONT(819876460u),
    SP1_KB_MONT(17687681u),
};

// CURVE_CUMULATIVE_SUM_START_{X,Y} (septic_digest.rs; SepticDigest::zero()).
constant uint START_X[7] = {
    SP1_KB_MONT(0x1414213u), SP1_KB_MONT(0x5623730u), SP1_KB_MONT(0x9504880u),
    SP1_KB_MONT(0x1688724u), SP1_KB_MONT(0x2096980u), SP1_KB_MONT(0x7856967u),
    SP1_KB_MONT(0x1875376u),
};
constant uint START_Y[7] = {
    SP1_KB_MONT(2020310104u), SP1_KB_MONT(1513506566u), SP1_KB_MONT(1843922297u),
    SP1_KB_MONT(2003644209u), SP1_KB_MONT(805967281u),  SP1_KB_MONT(1882435203u),
    SP1_KB_MONT(1623804682u),
};

// DIGEST_SUM_START_{X,Y} (septic_digest.rs; SepticDigest::starting_digest()).
constant uint DIGEST_START_X[7] = {
    SP1_KB_MONT(0x1732050u), SP1_KB_MONT(0x8075688u), SP1_KB_MONT(0x7729352u),
    SP1_KB_MONT(0x7446341u), SP1_KB_MONT(0x5058723u), SP1_KB_MONT(0x6694280u),
    SP1_KB_MONT(0x5253810u),
};
constant uint DIGEST_START_Y[7] = {
    SP1_KB_MONT(1095433104u), SP1_KB_MONT(7540207u),   SP1_KB_MONT(1124564165u),
    SP1_KB_MONT(2035506693u), SP1_KB_MONT(11121645u),  SP1_KB_MONT(102781365u),
    SP1_KB_MONT(398772161u),
};

} // namespace sp1_septic_detail

// ---------------------------------------------------------------------------------------------
// Septic extension
// ---------------------------------------------------------------------------------------------

// Cipolla's extension F_p[t]/(t^2 - nonresidue), for the base-field square root in sqrt().
struct bb31_cipolla_t {
    septic_kb31_t real;
    septic_kb31_t imag;

    static SP1_FIELD_INLINE bb31_cipolla_t make(septic_kb31_t real, septic_kb31_t imag) {
        bb31_cipolla_t r;
        r.real = real;
        r.imag = imag;
        return r;
    }
    static SP1_FIELD_INLINE bb31_cipolla_t one() {
        return make(septic_kb31_t::one(), septic_kb31_t::zero());
    }
    SP1_FIELD_INLINE bb31_cipolla_t mul_ext(bb31_cipolla_t o, septic_kb31_t nonresidue) const {
        return make(real * o.real + nonresidue * imag * o.imag, real * o.imag + imag * o.real);
    }
    SP1_FIELD_INLINE bb31_cipolla_t pow(uint e, septic_kb31_t nonresidue) const {
        bb31_cipolla_t result = one();
        bb31_cipolla_t base = *this;
        // @sp1-loop: square-and-multiply on two by-value aggregates (septic base field / Cipolla pair); production: every SP1_FIELD_INLINE op is always_inline, so no call stays in the loop (R17 needs one); auto-* variants: tier B/C only (X2 review, E-W1-9)
        while (e != 0u) {
            if (e & 1u) {
                result = result.mul_ext(base, nonresidue);
            }
            e >>= 1;
            base = base.mul_ext(base, nonresidue);
        }
        return result;
    }
};

struct kb31_septic_extension_t {
    septic_kb31_t value[7];

    // --- construction, load and store ---

    static SP1_FIELD_INLINE kb31_septic_extension_t zero() {
        kb31_septic_extension_t r;
        SP1_UNROLL7(i, {
            r.value[i] = septic_kb31_t::zero();
        });
        return r;
    }
    static SP1_FIELD_INLINE kb31_septic_extension_t from_base(septic_kb31_t b) {
        kb31_septic_extension_t r = zero();
        r.value[0] = b;
        return r;
    }
    static SP1_FIELD_INLINE kb31_septic_extension_t one() {
        return from_base(septic_kb31_t::one());
    }
    static SP1_FIELD_INLINE kb31_septic_extension_t two() {
        return from_base(septic_kb31_t::two());
    }
    static SP1_FIELD_INLINE kb31_septic_extension_t from_canonical_u32(uint n) {
        return from_base(septic_kb31_t::from_canonical_u32(n));
    }
    // 7 Montgomery words.
    static SP1_FIELD_INLINE kb31_septic_extension_t load(const device uint* p) {
        kb31_septic_extension_t r;
        SP1_UNROLL7(i, {
            r.value[i] = septic_kb31_t::from_raw(p[i]);
        });
        return r;
    }
    static SP1_FIELD_INLINE kb31_septic_extension_t load(const constant uint* p) {
        kb31_septic_extension_t r;
        SP1_UNROLL7(i, {
            r.value[i] = septic_kb31_t::from_raw(p[i]);
        });
        return r;
    }
    static SP1_FIELD_INLINE kb31_septic_extension_t load(const threadgroup uint* p) {
        kb31_septic_extension_t r;
        SP1_UNROLL7(i, {
            r.value[i] = septic_kb31_t::from_raw(p[i]);
        });
        return r;
    }
    static SP1_FIELD_INLINE kb31_septic_extension_t load(const thread uint* p) {
        kb31_septic_extension_t r;
        SP1_UNROLL7(i, {
            r.value[i] = septic_kb31_t::from_raw(p[i]);
        });
        return r;
    }
    SP1_FIELD_INLINE void store(device uint* p) const {
        SP1_UNROLL7(i, {
            p[i] = value[i].val;
        });
    }
    SP1_FIELD_INLINE void store(threadgroup uint* p) const {
        SP1_UNROLL7(i, {
            p[i] = value[i].val;
        });
    }
    SP1_FIELD_INLINE void store(thread uint* p) const {
        SP1_UNROLL7(i, {
            p[i] = value[i].val;
        });
    }

    // --- arithmetic with a base element ---

    SP1_FIELD_INLINE thread kb31_septic_extension_t& operator+=(septic_kb31_t b) {
        value[0] += b;
        return *this;
    }
    SP1_FIELD_INLINE thread kb31_septic_extension_t& operator-=(septic_kb31_t b) {
        value[0] -= b;
        return *this;
    }
    SP1_FIELD_INLINE thread kb31_septic_extension_t& operator*=(septic_kb31_t b) {
        SP1_UNROLL7(i, {
            value[i] *= b;
        });
        return *this;
    }
    friend SP1_FIELD_INLINE kb31_septic_extension_t operator+(kb31_septic_extension_t a,
                                                              septic_kb31_t b) {
        a += b;
        return a;
    }
    friend SP1_FIELD_INLINE kb31_septic_extension_t operator-(kb31_septic_extension_t a,
                                                              septic_kb31_t b) {
        a -= b;
        return a;
    }
    friend SP1_FIELD_INLINE kb31_septic_extension_t operator*(kb31_septic_extension_t a,
                                                              septic_kb31_t b) {
        a *= b;
        return a;
    }

    // --- arithmetic in the extension ---

    SP1_FIELD_INLINE thread kb31_septic_extension_t& operator+=(kb31_septic_extension_t b) {
        SP1_UNROLL7(i, {
            value[i] += b.value[i];
        });
        return *this;
    }
    SP1_FIELD_INLINE thread kb31_septic_extension_t& operator-=(kb31_septic_extension_t b) {
        SP1_UNROLL7(i, {
            value[i] -= b.value[i];
        });
        return *this;
    }
    // Schoolbook product, then z^7 = 3z + 5 folds the degrees 12..7 down (as in CUDA).
    SP1_FIELD_INLINE thread kb31_septic_extension_t& operator*=(kb31_septic_extension_t b) {
        septic_kb31_t res[13];
        SP1_UNROLL13(i, {
            res[i] = septic_kb31_t::zero();
        });
        SP1_UNROLL7(i, {
            SP1_UNROLL7(j, {
                res[i + j] += value[i] * b.value[j];
            });
        });
        const septic_kb31_t five = septic_kb31_t::from_raw(SP1_KB_MONT(5u));
        const septic_kb31_t three = septic_kb31_t::from_raw(SP1_KB_MONT(3u));
        SP1_UNROLL6(k, {
            constexpr int i = 12 - k; // 12 down to 7
            res[i - 7] += res[i] * five;
            res[i - 6] += res[i] * three;
        });
        SP1_UNROLL7(i, {
            value[i] = res[i];
        });
        return *this;
    }
    friend SP1_FIELD_INLINE kb31_septic_extension_t operator+(kb31_septic_extension_t a,
                                                              kb31_septic_extension_t b) {
        a += b;
        return a;
    }
    friend SP1_FIELD_INLINE kb31_septic_extension_t operator-(kb31_septic_extension_t a,
                                                              kb31_septic_extension_t b) {
        a -= b;
        return a;
    }
    friend SP1_FIELD_INLINE kb31_septic_extension_t operator*(kb31_septic_extension_t a,
                                                              kb31_septic_extension_t b) {
        a *= b;
        return a;
    }
    SP1_FIELD_INLINE kb31_septic_extension_t operator-() const {
        kb31_septic_extension_t r;
        SP1_UNROLL7(i, {
            r.value[i] = -value[i];
        });
        return r;
    }
    SP1_FIELD_INLINE kb31_septic_extension_t square() const { return *this * *this; }

    SP1_FIELD_INLINE bool operator==(kb31_septic_extension_t rhs) const {
        bool eq = true;
        SP1_UNROLL7(i, {
            eq = eq && (value[i] == rhs.value[i]);
        });
        return eq;
    }
    SP1_FIELD_INLINE bool operator!=(kb31_septic_extension_t rhs) const { return !(*this == rhs); }
    SP1_FIELD_INLINE bool is_zero() const { return *this == zero(); }

    // --- frobenius, norm, inverse ---

    // sum_i value[i] * table[i] with table row 0 = 1 (z^0).
    SP1_FIELD_INLINE kb31_septic_extension_t apply_table(const constant uint* table) const {
        kb31_septic_extension_t res = from_base(value[0]);
        SP1_UNROLL6(k, {
            constexpr int i = k + 1; // 1 to 6
            SP1_UNROLL7(j, {
                res.value[j] += value[i] * septic_kb31_t::from_raw(table[7 * i + j]);
            });
        });
        return res;
    }
    // this^p.
    SP1_FIELD_INLINE kb31_septic_extension_t frobenius() const {
        return apply_table(sp1_septic_detail::FROBENIUS);
    }
    // this^(p^2).
    SP1_FIELD_INLINE kb31_septic_extension_t double_frobenius() const {
        return apply_table(sp1_septic_detail::DOUBLE_FROBENIUS);
    }
    // this^(r - 1) with r = 1 + p + ... + p^6 (so this^r is the norm, a base element).
    SP1_FIELD_INLINE kb31_septic_extension_t pow_r_1() const {
        kb31_septic_extension_t base = frobenius() * double_frobenius();
        kb31_septic_extension_t base_p2 = base.double_frobenius();
        kb31_septic_extension_t base_p4 = base_p2.double_frobenius();
        return base * base_p2 * base_p4;
    }
    // this^r (the norm), the coefficient of z^0 of this^(r-1) * this.
    SP1_FIELD_INLINE septic_kb31_t pow_r() const { return (pow_r_1() * *this).value[0]; }
    // 1 / this; 0 maps to 0.
    SP1_FIELD_INLINE kb31_septic_extension_t reciprocal() const {
        kb31_septic_extension_t r1 = pow_r_1();
        septic_kb31_t norm = (r1 * *this).value[0];
        return r1 * norm.reciprocal();
    }
    friend SP1_FIELD_INLINE kb31_septic_extension_t operator/(kb31_septic_extension_t a,
                                                              kb31_septic_extension_t b) {
        return a * b.reciprocal();
    }
    SP1_FIELD_INLINE thread kb31_septic_extension_t& operator/=(kb31_septic_extension_t b) {
        *this *= b.reciprocal();
        return *this;
    }

    // --- square root ---

    // The norm's Legendre symbol: true when this is a nonzero square (Rust is_square); the norm
    // is written to pow_r for sqrt().
    SP1_FIELD_INLINE bool is_square(thread septic_kb31_t& norm) const {
        norm = pow_r();
        return (norm ^ ((septic_kb31_t::MOD - 1u) >> 1)) == septic_kb31_t::one();
    }

    // A square root of this, given its norm pow_r = this.pow_r(). Precondition: this is a square
    // (is_square, or pow_r^((p-1)/2) == 1 as global.cu checks); otherwise the result is garbage.
    // Same steps and the same root as Rust SepticExtension::sqrt.
    SP1_FIELD_INLINE kb31_septic_extension_t sqrt(septic_kb31_t pow_r) const {
        if (*this == zero() || *this == one()) {
            return *this;
        }

        kb31_septic_extension_t n_iter = *this;
        kb31_septic_extension_t n_power = *this;
        // @sp1-loop: fixed 29 squarings of two septic aggregates; production: every SP1_FIELD_INLINE op is always_inline, so no call stays in the loop (R17 needs one); auto-* variants: tier B/C only (X2 review, E-W1-9)
        for (int i = 1; i < 30; i++) {
            n_iter *= n_iter;
            if (i >= 23) {
                n_power *= n_iter;
            }
        }

        kb31_septic_extension_t n_frobenius = n_power.frobenius();
        kb31_septic_extension_t denominator = n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        denominator *= *this;

        septic_kb31_t base = pow_r.reciprocal();
        septic_kb31_t g = septic_kb31_t::from_canonical_u32(3u); // KoalaBear::generator()
        septic_kb31_t a = septic_kb31_t::one();
        septic_kb31_t nonresidue = septic_kb31_t::one() - base;
        // @sp1-loop: Cipolla non-residue search on scalar base-field values; production: every SP1_FIELD_INLINE op is always_inline, so no call stays in the loop (R17 needs one); auto-* variants: tier B/C only (X2 review, E-W1-9)
        while ((nonresidue ^ ((septic_kb31_t::MOD - 1u) >> 1)) == septic_kb31_t::one()) {
            a *= g;
            nonresidue = a.square() - base;
        }

        bb31_cipolla_t x = bb31_cipolla_t::make(a, septic_kb31_t::one());
        x = x.pow((septic_kb31_t::MOD + 1u) >> 1, nonresidue);
        return denominator * x.real;
    }

    // Rust sqrt(): writes a root to root and returns true when this is a square (0 and 1
    // included); returns false otherwise (root is then zero).
    SP1_FIELD_INLINE bool sqrt_checked(thread kb31_septic_extension_t& root) const {
        if (*this == zero() || *this == one()) {
            root = *this;
            return true;
        }
        septic_kb31_t norm;
        if (!is_square(norm)) {
            root = zero();
            return false;
        }
        root = sqrt(norm);
        return true;
    }

    // --- global-chip helpers ---

    SP1_FIELD_INLINE kb31_septic_extension_t universal_hash() const {
        return *this * load(sp1_septic_detail::A_EC_LOGUP) + load(sp1_septic_detail::B_EC_LOGUP);
    }

    // x^3 + 45x + 41z^3 (SepticCurve::curve_formula).
    SP1_FIELD_INLINE kb31_septic_extension_t curve_formula() const {
        kb31_septic_extension_t result = *this * *this * *this;
        result += *this * septic_kb31_t::from_raw(SP1_KB_MONT(45u));
        result.value[3] += septic_kb31_t::from_raw(SP1_KB_MONT(41u));
        return result;
    }

    // y-coordinate classes of a digest (Rust is_receive / is_send / is_exception).
    SP1_FIELD_INLINE bool is_receive() const {
        uint limb = value[6].as_canonical_u32();
        return 1u <= limb && limb <= 63u * (1u << 24);
    }
    SP1_FIELD_INLINE bool is_send() const {
        uint limb = value[6].as_canonical_u32();
        return septic_kb31_t::MOD - 63u * (1u << 24) <= limb && limb <= septic_kb31_t::MOD - 1u;
    }
    SP1_FIELD_INLINE bool is_exception() const {
        uint limb = value[6].as_canonical_u32();
        return limb == 0u ||
               (63u * (1u << 24) < limb && limb < septic_kb31_t::MOD - 63u * (1u << 24));
    }
};

// ---------------------------------------------------------------------------------------------
// Septic curve y^2 = x^3 + 45x + 41z^3
// ---------------------------------------------------------------------------------------------

struct bb31_septic_curve_t {
    kb31_septic_extension_t x;
    kb31_septic_extension_t y;

    static SP1_FIELD_INLINE bb31_septic_curve_t make(kb31_septic_extension_t x,
                                                    kb31_septic_extension_t y) {
        bb31_septic_curve_t r;
        r.x = x;
        r.y = y;
        return r;
    }
    // The point at infinity of the complete addition, (0, 0).
    static SP1_FIELD_INLINE bb31_septic_curve_t infinity() {
        return make(kb31_septic_extension_t::zero(), kb31_septic_extension_t::zero());
    }
    // 14 Montgomery words, x then y.
    static SP1_FIELD_INLINE bb31_septic_curve_t load(const device uint* p) {
        return make(kb31_septic_extension_t::load(p), kb31_septic_extension_t::load(p + 7));
    }
    static SP1_FIELD_INLINE bb31_septic_curve_t load(const threadgroup uint* p) {
        return make(kb31_septic_extension_t::load(p), kb31_septic_extension_t::load(p + 7));
    }
    static SP1_FIELD_INLINE bb31_septic_curve_t load(const thread uint* p) {
        return make(kb31_septic_extension_t::load(p), kb31_septic_extension_t::load(p + 7));
    }
    SP1_FIELD_INLINE void store(device uint* p) const {
        x.store(p);
        y.store(p + 7);
    }
    SP1_FIELD_INLINE void store(threadgroup uint* p) const {
        x.store(p);
        y.store(p + 7);
    }
    SP1_FIELD_INLINE void store(thread uint* p) const {
        x.store(p);
        y.store(p + 7);
    }

    static SP1_FIELD_INLINE bb31_septic_curve_t dummy_point() {
        return make(kb31_septic_extension_t::load(sp1_septic_detail::DUMMY_X),
                    kb31_septic_extension_t::load(sp1_septic_detail::DUMMY_Y));
    }
    // CURVE_CUMULATIVE_SUM_START (SepticDigest::zero()).
    static SP1_FIELD_INLINE bb31_septic_curve_t start_point() {
        return make(kb31_septic_extension_t::load(sp1_septic_detail::START_X),
                    kb31_septic_extension_t::load(sp1_septic_detail::START_Y));
    }
    // DIGEST_SUM_START (SepticDigest::starting_digest()).
    static SP1_FIELD_INLINE bb31_septic_curve_t digest_start_point() {
        return make(kb31_septic_extension_t::load(sp1_septic_detail::DIGEST_START_X),
                    kb31_septic_extension_t::load(sp1_septic_detail::DIGEST_START_Y));
    }

    SP1_FIELD_INLINE bool is_infinity() const { return x.is_zero() && y.is_zero(); }
    SP1_FIELD_INLINE bool operator==(bb31_septic_curve_t o) const { return x == o.x && y == o.y; }
    SP1_FIELD_INLINE bool operator!=(bb31_septic_curve_t o) const { return !(*this == o); }
    SP1_FIELD_INLINE bool check_on_point() const { return y.square() == x.curve_formula(); }
    SP1_FIELD_INLINE bb31_septic_curve_t neg() const { return make(x, -y); }

    // Rust add_incomplete: assumes x != other.x (no exception case).
    SP1_FIELD_INLINE bb31_septic_curve_t add_incomplete(bb31_septic_curve_t o) const {
        kb31_septic_extension_t slope = (o.y - y) / (o.x - x);
        kb31_septic_extension_t rx = slope.square() - x - o.x;
        kb31_septic_extension_t ry = slope * (x - rx) - y;
        return make(rx, ry);
    }
    SP1_FIELD_INLINE bb31_septic_curve_t sub_incomplete(bb31_septic_curve_t o) const {
        return add_incomplete(o.neg());
    }
    // Rust double: assumes y != 0.
    SP1_FIELD_INLINE bb31_septic_curve_t double_point() const {
        kb31_septic_extension_t x2 = x * x;
        kb31_septic_extension_t slope =
            (x2 + x2 + x2 + septic_kb31_t::from_raw(SP1_KB_MONT(45u))) / (y + y);
        kb31_septic_extension_t rx = slope.square() - x - x;
        kb31_septic_extension_t ry = slope * (x - rx) - y;
        return make(rx, ry);
    }

    // Complete addition (SepticCurveComplete::add, with (0, 0) as infinity; CUDA operator+=).
    SP1_FIELD_INLINE thread bb31_septic_curve_t& operator+=(bb31_septic_curve_t b) {
        if (b.is_infinity()) {
            return *this;
        }
        if (is_infinity()) {
            *this = b;
            return *this;
        }
        if (x != b.x) {
            *this = add_incomplete(b);
        } else if (y == b.y) {
            *this = double_point();
        } else {
            *this = infinity();
        }
        return *this;
    }
    friend SP1_FIELD_INLINE bb31_septic_curve_t operator+(bb31_septic_curve_t a,
                                                         bb31_septic_curve_t b) {
        a += b;
        return a;
    }

    // Zero iff p3.x == (p1 + p2).x, barring exception cases (SepticCurve::sum_checker_x).
    static SP1_FIELD_INLINE kb31_septic_extension_t sum_checker_x(bb31_septic_curve_t p1,
                                                                  bb31_septic_curve_t p2,
                                                                  bb31_septic_curve_t p3) {
        kb31_septic_extension_t x_diff = p2.x - p1.x;
        kb31_septic_extension_t y_diff = p2.y - p1.y;
        return (p1.x + p2.x + p3.x) * x_diff * x_diff - y_diff * y_diff;
    }
    // Zero iff p3.y == (p1 + p2).y, barring exception cases (SepticCurve::sum_checker_y).
    static SP1_FIELD_INLINE kb31_septic_extension_t sum_checker_y(bb31_septic_curve_t p1,
                                                                  bb31_septic_curve_t p2,
                                                                  bb31_septic_curve_t p3) {
        return (p1.y + p3.y) * (p2.x - p1.x) - (p2.y - p1.y) * (p1.x - p3.x);
    }
};

// A global cumulative-sum digest (Rust SepticDigest): a curve point whose sums go through the
// start points to avoid the exception cases.
struct bb31_septic_digest_t {
    bb31_septic_curve_t point;

    static SP1_FIELD_INLINE bb31_septic_digest_t make(bb31_septic_curve_t p) {
        bb31_septic_digest_t d;
        d.point = p;
        return d;
    }
    // SepticDigest::zero(): the start of the accumulation.
    static SP1_FIELD_INLINE bb31_septic_digest_t zero() {
        return make(bb31_septic_curve_t::start_point());
    }
    SP1_FIELD_INLINE bool is_zero() const {
        return point == bb31_septic_curve_t::start_point();
    }
    // SepticDigest::add: start + (self - zero) + (rhs - zero) + zero - start.
    friend SP1_FIELD_INLINE bb31_septic_digest_t operator+(bb31_septic_digest_t a,
                                                          bb31_septic_digest_t b) {
        bb31_septic_curve_t start = bb31_septic_curve_t::digest_start_point();
        bb31_septic_curve_t z = bb31_septic_curve_t::start_point();
        bb31_septic_curve_t sum_a = start.add_incomplete(a.point).sub_incomplete(z);
        bb31_septic_curve_t sum_b = sum_a.add_incomplete(b.point).sub_incomplete(z);
        bb31_septic_curve_t result = sum_b.add_incomplete(z);
        return make(result.sub_incomplete(start));
    }
};
