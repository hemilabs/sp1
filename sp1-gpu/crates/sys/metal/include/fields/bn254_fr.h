// BN254 scalar field Fr (r = 21888242871839275222246405745257275088548364400416034343698204186575808495617)
// for the Metal backend: the wrap layer's Poseidon2-BN254 merkle tree, the MultiField32
// challenger and PoW (X2, X5), and later Groth16 (B0). docs/metal-port/PLAN.md section 6, wave 1,
// item F2.
//
// Port of the portable (HIP/SYCL, SP1_PORTABLE) path of include/fields/bn254_t.cuh, which is the
// same 32-bit CIOS Montgomery arithmetic as sppark's fr_t on CUDA. The type and method names are
// kept (bn254_t, set_to_zero, dbl, sqr, ^= 5, to/from, ...) so kernel ports change little. The
// Rust reference is p3-bn254-fr's Bn254Fr (ff's PrimeField derive), re-exported by slop-bn254.
//
// Representation (bit-for-bit Bn254Fr's, so device buffers are shared with the host):
// - 8 x 32-bit limbs, least significant first (Bn254Fr's [u64; 4] little-endian, split in two);
// - Montgomery form with R = 2^256, fully reduced (< r).
// Arithmetic requires canonical (< r) inputs and returns canonical results. from_canonical_limbs()
// and to_montgomery() accept any value below 2^256 and reduce it.
//
// Differences from the CUDA portable path (notes/F2.md):
// - only 32-bit multiplies (`a * b`, `mulhi`) and 32-bit carries: Apple GPUs emulate 64-bit
//   multiplies (risc0 D0 measured 64-bit mulhi about 4.7x slower than 32-bit);
// - sqr() is mul(*this, *this), not the dedicated schoolbook squaring (a later optimisation item);
// - the CIOS top word is carried instead of assumed zero (the CUDA "NO_CARRY" shortcut);
// - shfl_bfly() is not ported (no server-path user; sppark's NTT is CUDA-only).
//
// - DIFFERENCE FROM CUDA: `bn254_t x;` leaves x UNINITIALISED (CUDA's `bn254_t() : data{0}`
//   zeroes it); write `bn254_t::zero()` where a port relies on the zero.
// - operator[] returns a limb by value on a const value and a `thread uint&` on a mutable one
//   (CUDA returns a reference in both cases).
//
// Translation rules (PLAN section 4): always_inline with internal linkage everywhere
// (SP1_FIELD_INLINE, field_common.h); no 64-bit integer arithmetic; no __int128; constants are
// program-scope `constant` (internal linkage); fixed-count limb loops are written out
// (SP1_UNROLL*), so no limb array stays a private-memory alloca in the AIR; values are `thread`
// (load() from device/constant/threadgroup memory, operate, store()). Plain aggregate, no
// constructors, so it may live in threadgroup memory.
#pragma once

#include <metal_stdlib>

#include "field_common.h"

namespace sp1_bn254_fr_detail {

// r, little-endian 32-bit limbs (sppark ALT_BN128_r).
constant uint R_MOD[8] = {0xf0000001u, 0x43e1f593u, 0x79b97091u, 0x2833e848u,
                          0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u};
// 2^512 mod r (ALT_BN128_rRR).
constant uint R_RR[8] = {0xae216da7u, 0x1bb8e645u, 0xe35c59e3u, 0x53fe3ab1u,
                         0x53bb8085u, 0x8c49833du, 0x7f4e44a5u, 0x0216d0b1u};
// 2^256 mod r, the Montgomery form of 1 (ALT_BN128_rone).
constant uint R_ONE[8] = {0x4ffffffbu, 0xac96341cu, 0x9f60cd29u, 0x36fc7695u,
                          0x7879462eu, 0x666ea36fu, 0x9a07df2fu, 0x0e0a77c1u};
// r - 2, the Fermat inverse exponent.
constant uint R_MINUS_2[8] = {0xefffffffu, 0x43e1f593u, 0x79b97091u, 0x2833e848u,
                              0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u};
// -r^-1 mod 2^32 (ALT_BN128_m0).
constant constexpr uint M0 = 0xefffffffu;

// a + b + carry; carry (0 or 1) is updated.
static SP1_FIELD_INLINE uint addc(uint a, uint b, thread uint& carry) {
    uint s = a + b;
    uint c1 = s < a;
    uint s2 = s + carry;
    carry = c1 + (s2 < s);
    return s2;
}

// a - b - borrow; borrow (0 or 1) is updated.
static SP1_FIELD_INLINE uint subb(uint a, uint b, thread uint& borrow) {
    uint d = a - b;
    uint b1 = a < b;
    uint d2 = d - borrow;
    borrow = b1 + (d < borrow);
    return d2;
}

// lo word of a * b + t + carry; carry becomes the hi word (the sum is below 2^64).
static SP1_FIELD_INLINE uint mac(uint a, uint b, uint t, thread uint& carry) {
    uint lo = a * b;
    uint hi = metal::mulhi(a, b);
    lo += t;
    hi += lo < t;
    lo += carry;
    hi += lo < carry;
    carry = hi;
    return lo;
}

} // namespace sp1_bn254_fr_detail

struct bn254_t {
    static constant constexpr int N = 8;
    uint data[N]; // Montgomery form, < r, least significant limb first

    // --- construction, load and store ---

    static SP1_FIELD_INLINE bn254_t zero() {
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = 0u;
        });
        return r;
    }
    // R mod r, the Montgomery form of 1.
    static SP1_FIELD_INLINE bn254_t one() { return load(sp1_bn254_fr_detail::R_ONE); }
    // Raw limbs, no conversion (CUDA's bn254_t(a0, ..., a7) constructor).
    static SP1_FIELD_INLINE bn254_t from_limbs(uint a0, uint a1, uint a2, uint a3, uint a4, uint a5,
                                               uint a6, uint a7) {
        bn254_t r;
        r.data[0] = a0;
        r.data[1] = a1;
        r.data[2] = a2;
        r.data[3] = a3;
        r.data[4] = a4;
        r.data[5] = a5;
        r.data[6] = a6;
        r.data[7] = a7;
        return r;
    }
    static SP1_FIELD_INLINE bn254_t load(const device uint* p) {
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = p[i];
        });
        return r;
    }
    static SP1_FIELD_INLINE bn254_t load(const constant uint* p) {
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = p[i];
        });
        return r;
    }
    static SP1_FIELD_INLINE bn254_t load(const threadgroup uint* p) {
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = p[i];
        });
        return r;
    }
    static SP1_FIELD_INLINE bn254_t load(const thread uint* p) {
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = p[i];
        });
        return r;
    }
    SP1_FIELD_INLINE void store(device uint* p) const {
        SP1_UNROLL8(i, {
            p[i] = data[i];
        });
    }
    SP1_FIELD_INLINE void store(threadgroup uint* p) const {
        SP1_UNROLL8(i, {
            p[i] = data[i];
        });
    }
    SP1_FIELD_INLINE void store(thread uint* p) const {
        SP1_UNROLL8(i, {
            p[i] = data[i];
        });
    }

    // A canonical integer x (< 2^256, reduced mod r) to Montgomery form.
    // (Written as one product, not `x.to_montgomery(); return x;`: with the compiler-inlining G-IR
    // variants the by-value parameter written through a call is ir_scan tier S, R17b; X2.)
    static SP1_FIELD_INLINE bn254_t from_canonical_limbs(bn254_t x) {
        return x * load(sp1_bn254_fr_detail::R_RR);
    }
    static SP1_FIELD_INLINE bn254_t from_canonical_u32(uint x) {
        return from_canonical_limbs(from_limbs(x, 0u, 0u, 0u, 0u, 0u, 0u, 0u));
    }
    // Montgomery form to the canonical integer (< r).
    SP1_FIELD_INLINE bn254_t to_canonical() const {
        bn254_t x = *this;
        x.from_montgomery();
        return x;
    }

    SP1_FIELD_INLINE void set_to_zero() {
        SP1_UNROLL8(i, {
            data[i] = 0u;
        });
    }
    SP1_FIELD_INLINE bool is_zero() const {
        uint acc = 0u;
        SP1_UNROLL8(i, {
            acc |= data[i];
        });
        return acc == 0u;
    }
    SP1_FIELD_INLINE uint operator[](int i) const { return data[i]; }
    SP1_FIELD_INLINE thread uint& operator[](int i) { return data[i]; }
    SP1_FIELD_INLINE bool operator==(bn254_t b) const {
        uint acc = 0u;
        SP1_UNROLL8(i, {
            acc |= data[i] ^ b.data[i];
        });
        return acc == 0u;
    }
    SP1_FIELD_INLINE bool operator!=(bn254_t b) const { return !(*this == b); }

    // value >= r.
    SP1_FIELD_INLINE bool gte_p() const {
        uint borrow = 0u;
        SP1_UNROLL8(i, {
            (void)sp1_bn254_fr_detail::subb(data[i], sp1_bn254_fr_detail::R_MOD[i], borrow);
        });
        return borrow == 0u;
    }

    // t + hi * 2^256 reduced once by r (precondition: below 2r). Branchless select.
    static SP1_FIELD_INLINE bn254_t reduce_once(bn254_t t, uint hi) {
        bn254_t s;
        uint borrow = 0u;
        SP1_UNROLL8(i, {
            s.data[i] = sp1_bn254_fr_detail::subb(t.data[i], sp1_bn254_fr_detail::R_MOD[i], borrow);
        });
        bool do_sub = (hi != 0u) || (borrow == 0u);
        // Into a fresh value, not back into the by-value parameter `t` (ir_scan tier S with the
        // compiler-inlining G-IR variants: a parameter written after a call and read; X2).
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = do_sub ? s.data[i] : t.data[i];
        });
        return r;
    }

    // --- arithmetic ---

    friend SP1_FIELD_INLINE bn254_t operator+(bn254_t a, bn254_t b) {
        bn254_t t;
        uint carry = 0u;
        SP1_UNROLL8(i, {
            t.data[i] = sp1_bn254_fr_detail::addc(a.data[i], b.data[i], carry);
        });
        return reduce_once(t, carry);
    }
    friend SP1_FIELD_INLINE bn254_t operator-(bn254_t a, bn254_t b) {
        bn254_t t;
        uint borrow = 0u;
        SP1_UNROLL8(i, {
            t.data[i] = sp1_bn254_fr_detail::subb(a.data[i], b.data[i], borrow);
        });
        // Add r back if it went negative (masked, no branch).
        uint mask = borrow != 0u ? 0xffffffffu : 0u;
        uint carry = 0u;
        SP1_UNROLL8(i, {
            t.data[i] =
                sp1_bn254_fr_detail::addc(t.data[i], sp1_bn254_fr_detail::R_MOD[i] & mask, carry);
        });
        return t;
    }
    SP1_FIELD_INLINE bn254_t operator-() const { return zero() - *this; }
    SP1_FIELD_INLINE bn254_t dbl() const { return *this + *this; }

    // Montgomery product a * b / 2^256 mod r: CIOS, one reduction step per limb of a with the
    // shift fused into the reduction (as in bn254_t.cuh).
    friend SP1_FIELD_INLINE bn254_t operator*(bn254_t a, bn254_t b) {
        uint t[N + 1];
        SP1_UNROLL9(i, {
            t[i] = 0u;
        });
        uint t_top = 0u; // the bit above t[N]
        SP1_UNROLL8(i, {
            uint c = 0u;
            SP1_UNROLL8(j, {
                t[j] = sp1_bn254_fr_detail::mac(a.data[i], b.data[j], t[j], c);
            });
            uint s = t[N] + c;
            t_top += s < c;
            t[N] = s;

            uint m = t[0] * sp1_bn254_fr_detail::M0;
            c = 0u;
            (void)sp1_bn254_fr_detail::mac(m, sp1_bn254_fr_detail::R_MOD[0], t[0], c);
            SP1_UNROLL7(k, {
                constexpr int j = k + 1; // 1 to N - 1
                t[j - 1] = sp1_bn254_fr_detail::mac(m, sp1_bn254_fr_detail::R_MOD[j], t[j], c);
            });
            s = t[N] + c;
            t[N - 1] = s;
            t[N] = t_top + (s < c);
            t_top = 0u;
        });
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = t[i];
        });
        return reduce_once(r, t[N]);
    }
    SP1_FIELD_INLINE thread bn254_t& operator+=(bn254_t b) {
        *this = *this + b;
        return *this;
    }
    SP1_FIELD_INLINE thread bn254_t& operator-=(bn254_t b) {
        *this = *this - b;
        return *this;
    }
    SP1_FIELD_INLINE thread bn254_t& operator*=(bn254_t b) {
        *this = *this * b;
        return *this;
    }
    SP1_FIELD_INLINE bn254_t sqr() const { return *this * *this; }

    // x^5 (the Poseidon2 S-box).
    SP1_FIELD_INLINE bn254_t pow5() const {
        bn254_t x2 = sqr();
        bn254_t x4 = x2.sqr();
        return x4 * *this;
    }
    // CUDA's `x ^= 5`; like CUDA, only the exponent 5 is supported (other exponents leave x as
    // is), since that is the only one SP1 uses.
    SP1_FIELD_INLINE thread bn254_t& operator^=(int e) {
        if (e == 5) {
            *this = pow5();
        }
        return *this;
    }

    // 1 / this = this^(r-2) (left-to-right binary); 0 maps to 0.
    SP1_FIELD_INLINE bn254_t inv() const {
        bn254_t result = *this; // bit 253 of r - 2 is its top bit
        // @sp1-loop: Fermat inverse, square-and-multiply on one by-value bn254_t (8 leaves); production: every SP1_FIELD_INLINE op is always_inline, so no call stays in the loop (R17 needs one); auto-* variants: tier B/C only (X2 review, E-W1-9)
        for (int bit = 252; bit >= 0; bit--) {
            result = result.sqr();
            if ((sp1_bn254_fr_detail::R_MINUS_2[bit >> 5] >> (bit & 31)) & 1u) {
                result = result * *this;
            }
        }
        return result;
    }

    // Canonical (any value < 2^256) -> Montgomery: a * R mod r.
    SP1_FIELD_INLINE void to_montgomery() { *this = *this * load(sp1_bn254_fr_detail::R_RR); }
    // Montgomery -> canonical: a / R mod r.
    SP1_FIELD_INLINE void from_montgomery() {
        *this = *this * from_limbs(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
    // sppark's names: to() = into Montgomery form, from() = out of it.
    SP1_FIELD_INLINE void to() { to_montgomery(); }
    SP1_FIELD_INLINE void from() { from_montgomery(); }

    // a if sel_a != 0, else b.
    static SP1_FIELD_INLINE bn254_t csel(bn254_t a, bn254_t b, int sel_a) {
        bn254_t r;
        SP1_UNROLL8(i, {
            r.data[i] = sel_a ? a.data[i] : b.data[i];
        });
        return r;
    }
};
