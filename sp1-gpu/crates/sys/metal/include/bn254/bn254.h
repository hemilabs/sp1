// Copyright 2026 RISC Zero, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// SP1 Metal port (docs/metal-port/PLAN.md section 6, wave 5, item B0; notes/B0.md): copied from
// risc0 groth16-sys/kernels/metal/bn254.h at risc0 5ac79f1c9 (the code zk-miner main ships), with
// the SP1 changes listed under "Changes for SP1" below. The algorithms, layouts and values are
// risc0's; B0 re-tests them against SP1's references (gnark-crypto, sp1-gpu-plonk / -groth16).
//
// BN254 (alt_bn128) field and curve arithmetic for the Metal Groth16 prover (risc0's comment:
// port of the Intel SYCL prover's kernels/intel/bn254.hpp, same algorithms, same layout).
//
// Representation ("gnark layout")
// - An element is 8 x 32-bit limbs, least significant first, in Montgomery form with R = 2^256,
//   kept fully reduced: bit for bit gnark-crypto's fp.Element / fr.Element ([4]uint64 LE, raw
//   Montgomery, what gnark's ProvingKey.WriteDump writes), sppark's fp_t / fr_t, ark-ff's
//   in-memory BigInt, and SP1's sp1_gpu_plonk::{Fq, Fr} / BN254Fq after its loaders convert.
// - Arithmetic (+, -, *, sqr, neg, dbl, inv, pow) REQUIRES canonical inputs (value < P); results
//   are canonical. Non-canonical inputs are not detected by the arithmetic; callers that load
//   untrusted data check `is_canonical()` (and reject), or reduce raw integers with `to_mont()`.
// - `to_mont()` accepts ANY 256-bit integer v (including v >= P) and returns (v mod P) * R mod P.
//   `from_mont()` accepts any 256-bit value too and returns v * R^-1 mod P (canonical).
// - Only 32-bit multiplies (`a * b`, `mulhi(a, b)`) are used here: on Apple GPUs 64-bit
//   multiplies are emulated (risc0 D0: 64-bit mulhi ~4.7x slower). bn254_fast.h has the 64-bit
//   multiply-accumulate formulations risc0 G9 measured faster.
// - Fr here (Mont<FrParams>) is the same type, layout and arithmetic as F2's `bn254_t`
//   (fields/bn254_fr.h), the Fr of the SP1 Metal port: `fr_from_f2` / `fr_to_f2` convert for free
//   and B0's tests check that both give the same bits for every operation.
//
// Curves (a = 0): G1 over Fp (y^2 = x^3 + 3), G2 over Fp2 = Fp[u]/(u^2 + 1) (y^2 = x^3 + 3/(9+u)).
// - Affine (x, y); (0, 0) is the point at infinity (gnark's and SP1's G1Affine/G2Affine
//   convention; gnark's pk point slices hold it as 64 or 128 zero bytes).
// - Jacobian (X, Y, Z): x = X/Z^2, y = Y/Z^3; Z = 0 is infinity (sppark point_t layout).
//   Jacobian::inf() is (0, 0, 0); SP1's Rust G1Jacobian/G2Jacobian INFINITY is (1, 1, 0) and
//   gnark's is (1, 1, 0) too: compare infinity by Z == 0, never bytewise.
// - Xyzz (X, Y, ZZ, ZZZ): x = X/ZZ, y = Y/ZZZ, ZZ^3 = ZZZ^2; ZZ = 0 is infinity (X, Y ignored).
// - Fp2 is (c0, c1) = c0 + c1 u: gnark's E2 {A0, A1} in memory and in the pk dump. SP1's exported
//   pk_g2_*.bin files are [X.A1, X.A0, Y.A1, Y.A0] (canonical LE, A1 first); SP1's loader
//   (sp1-gpu-groth16 types.rs load_g2_points) swaps them back into this order.
//
// Changes for SP1 (PLAN section 4 rules; notes/B0.md)
// - Every function is BN254_FN (always_inline, internal_linkage; F2's SP1_FIELD_FN convention):
//   risc0 used plain `inline`. Internal linkage keeps an out-of-line copy from becoming a
//   linkonce_odr helper shared across the .air files of one metallib (R17b), and T1's `auto-*`
//   G-IR settings relax BN254_FN through the `#ifndef X_FN` convention.
// - BN254_OUTLINE (point dbl/add/mul_small) defaults to BN254_FN (risc0: empty). A kernel that
//   wants them out of line defines it to `__attribute__((noinline, internal_linkage))` first;
//   risc0 G12 saw wrong G2 window sums with out-of-line additions inside loops (the R17 shape).
// - Fixed-count limb loops are written out (SP1_UNROLL*, fields/field_common.h; risc0 had `for`
//   loops), so every limb index is a constant: the -O2 AIR of B0's TUs has no private-memory
//   alloca (risc0's form had 21,442 in the conformance TU), the shape of F2's shader-validation
//   finding. The remaining loops (pow's bits, mul_small's bits) carry scalars and by-value
//   elements only and are marked `@sp1-loop`.
// - Returned aggregates are built from named locals (`const auto r0_ = ...; return {r0_, ...};`)
//   and pow's accumulator starts from the table, not a call: with the ops out of line (T1's
//   auto-* G-IR settings) risc0's `return {a * b, ...}` and `r = one(); ... r *= x` are
//   ir_scan's tier-S (R17b) shape. pow's exponent words are read by constant index. The field
//   parameter accessors are BN254_LEAF (always inlined in every setting).
// - No threadgroup memory, no barriers, no SIMD-group functions in this header (bn254_fast.h's
//   `pair::` helpers exchange through simd_shuffle_xor only, never threadgroup memory: the M2
//   hard rule of risc0 f402661b0 holds trivially).
//
// Everything is `thread`-address-space value code: kernels copy `device` data into locals, operate,
// and store. No 64-bit integers in this file, no recursion.
#pragma once

#include <metal_stdlib>

#include "../fields/bn254_fr.h"

// Fixed-count loops are written out (SP1_UNROLL*, fields/field_common.h): wider counts here.
#ifndef SP1_UNROLL10
#define SP1_UNROLL10(i, ...) SP1_UNROLL9(i, __VA_ARGS__) SP1_UNROLL_STEP(i, 9, __VA_ARGS__)
#endif
#ifndef SP1_UNROLL15
#define SP1_UNROLL15(i, ...)                                                                     \
  SP1_UNROLL13(i, __VA_ARGS__)                                                                   \
  SP1_UNROLL_STEP(i, 13, __VA_ARGS__) SP1_UNROLL_STEP(i, 14, __VA_ARGS__)
#endif
#ifndef SP1_UNROLL16
#define SP1_UNROLL16(i, ...) SP1_UNROLL15(i, __VA_ARGS__) SP1_UNROLL_STEP(i, 15, __VA_ARGS__)
#endif

#ifndef BN254_FN
#define BN254_FN inline __attribute__((always_inline, internal_linkage))
#endif

// The field-parameter accessors (a constant table read, a scalar result): always inlined, also in
// T1's auto-* G-IR settings, which relax BN254_FN only. Out of line they are calls inside
// otherwise call-free limb code, which is what ir_scan's tier S looks for.
#define BN254_LEAF inline __attribute__((always_inline, internal_linkage))

#ifndef BN254_OUTLINE
// Point operations off the MSM hot path. Inline by default; define it to
// `__attribute__((noinline, internal_linkage))` to trade speed for front-end time.
#define BN254_OUTLINE BN254_FN
#endif

namespace bn254 {

// ----------------------------------------------------------------------------------------------
// 32-bit carry helpers
// ----------------------------------------------------------------------------------------------

// a + b + carry_in; carry_out set to the carry (0 or 1). carry_in must be 0 or 1.
BN254_FN uint32_t addc(uint32_t a, uint32_t b, uint32_t carry_in, thread uint32_t& carry_out) {
  uint32_t s = a + b;
  uint32_t c = s < a;
  uint32_t s2 = s + carry_in;
  carry_out = c + (s2 < s);
  return s2;
}

// a - b - borrow_in; borrow_out set to the borrow (0 or 1). borrow_in must be 0 or 1.
BN254_FN uint32_t subb(uint32_t a, uint32_t b, uint32_t borrow_in, thread uint32_t& borrow_out) {
  uint32_t d = a - b;
  uint32_t br = a < b;
  uint32_t d2 = d - borrow_in;
  borrow_out = br + (d < borrow_in);
  return d2;
}

// ----------------------------------------------------------------------------------------------
// Field parameters (identical to kernels/intel/bn254.hpp, i.e. sppark's ALT_BN128 constants)
// ----------------------------------------------------------------------------------------------

constant uint32_t FP_P[8] = {0xd87cfd47u, 0x3c208c16u, 0x6871ca8du, 0x97816a91u,
                             0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u};
constant uint32_t FP_RR[8] = {0x538afa89u, 0xf32cfc5bu, 0xd44501fbu, 0xb5e71911u,
                              0x0a417ff6u, 0x47ab1effu, 0xcab8351fu, 0x06d89f71u}; // R^2 mod P
constant uint32_t FP_ONE[8] = {0xc58f0d9du, 0xd35d438du, 0xf5c70b3du, 0x0a78eb28u,
                               0x7879462cu, 0x666ea36fu, 0x9a07df2fu, 0x0e0a77c1u}; // R mod P

constant uint32_t FR_P[8] = {0xf0000001u, 0x43e1f593u, 0x79b97091u, 0x2833e848u,
                             0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u};
constant uint32_t FR_RR[8] = {0xae216da7u, 0x1bb8e645u, 0xe35c59e3u, 0x53fe3ab1u,
                              0x53bb8085u, 0x8c49833du, 0x7f4e44a5u, 0x0216d0b1u};
constant uint32_t FR_ONE[8] = {0x4ffffffbu, 0xac96341cu, 0x9f60cd29u, 0x36fc7695u,
                               0x7879462eu, 0x666ea36fu, 0x9a07df2fu, 0x0e0a77c1u};

struct FpParams {
  static BN254_LEAF uint32_t p(int i) { return FP_P[i]; }
  static BN254_LEAF uint32_t rr(int i) { return FP_RR[i]; }
  static BN254_LEAF uint32_t one(int i) { return FP_ONE[i]; }
  static BN254_LEAF uint32_t m0() { return 0xe4866389u; } // -P^-1 mod 2^32
};

struct FrParams {
  static BN254_LEAF uint32_t p(int i) { return FR_P[i]; }
  static BN254_LEAF uint32_t rr(int i) { return FR_RR[i]; }
  static BN254_LEAF uint32_t one(int i) { return FR_ONE[i]; }
  static BN254_LEAF uint32_t m0() { return 0xefffffffu; } // -P^-1 mod 2^32
};

// ----------------------------------------------------------------------------------------------
// Montgomery field element
// ----------------------------------------------------------------------------------------------

template <class Params> struct Mont {
  uint32_t l[8];

  static BN254_FN Mont zero() {
    Mont r;
    SP1_UNROLL8(i, { {r.l[i] = 0;} })
    return r;
  }
  static BN254_FN Mont one() {
    Mont r;
    SP1_UNROLL8(i, { {r.l[i] = Params::one(i);} })
    return r;
  }
  // R^2 mod P as an element (multiplying by it converts into Montgomery form).
  static BN254_FN Mont rr() {
    Mont r;
    SP1_UNROLL8(i, { {r.l[i] = Params::rr(i);} })
    return r;
  }
  // The raw limbs as an element (no conversion).
  static BN254_FN Mont from_limbs(thread const uint32_t* v) {
    Mont r;
    SP1_UNROLL8(i, { {r.l[i] = v[i];} })
    return r;
  }
  static BN254_FN Mont from_limbs(const device uint32_t* v) {
    Mont r;
    SP1_UNROLL8(i, { {r.l[i] = v[i];} })
    return r;
  }
  static BN254_FN Mont from_limbs(constant uint32_t* v) {
    Mont r;
    SP1_UNROLL8(i, { {r.l[i] = v[i];} })
    return r;
  }

  BN254_FN bool is_zero() const {
    uint32_t acc = 0;
    SP1_UNROLL8(i, { {acc |= l[i];} })
    return acc == 0;
  }
  BN254_FN bool operator==(Mont o) const {
    uint32_t acc = 0;
    SP1_UNROLL8(i, { {acc |= l[i] ^ o.l[i];} })
    return acc == 0;
  }
  BN254_FN bool operator!=(Mont o) const { return !(*this == o); }

  // value < P, i.e. a valid (fully reduced) element.
  BN254_FN bool is_canonical() const {
    uint32_t borrow = 0;
    SP1_UNROLL8(i, { {(void)subb(l[i], Params::p(i), borrow, borrow);} })
    return borrow != 0;
  }

  // t (8 limbs, plus a carry-out bit `hi`) reduced once by P. Precondition t + hi*2^256 < 2P.
  static BN254_FN Mont reduce_once(thread const uint32_t* t, uint32_t hi) {
    uint32_t u[8];
    uint32_t borrow = 0;
    SP1_UNROLL8(i, { {u[i] = subb(t[i], Params::p(i), borrow, borrow);} })
    // Keep t - P unless it went negative (and t had no carry-out).
    bool keep_t = borrow && !hi;
    Mont r;
    SP1_UNROLL8(i, { {r.l[i] = keep_t ? t[i] : u[i];} })
    return r;
  }

  friend BN254_FN Mont operator+(Mont a, Mont b) {
    uint32_t t[8];
    uint32_t c = 0;
    SP1_UNROLL8(i, { {t[i] = addc(a.l[i], b.l[i], c, c);} })
    return reduce_once(t, c);
  }

  friend BN254_FN Mont operator-(Mont a, Mont b) {
    uint32_t t[8];
    uint32_t borrow = 0;
    SP1_UNROLL8(i, { {t[i] = subb(a.l[i], b.l[i], borrow, borrow);} })
    // Add P back if it went negative (masked, no branch).
    uint32_t mask = 0u - borrow;
    uint32_t c = 0;
    SP1_UNROLL8(i, { {t[i] = addc(t[i], Params::p(i) & mask, c, c);} })
    return from_limbs(t);
  }

  BN254_FN Mont neg() const { return is_zero() ? *this : zero() - *this; }
  BN254_FN Mont dbl() const { return *this + *this; }

  // Montgomery multiplication (CIOS, 32-bit operations only): a * b * R^-1 mod P.
  // Correct (result canonical) whenever a * b < P * R, in particular for a < 2^256 and b < P.
  friend BN254_FN Mont operator*(Mont a, Mont b) {
    uint32_t t[10];
    SP1_UNROLL10(i, { {t[i] = 0;} })
    SP1_UNROLL8(i, { {
      uint32_t c = 0;
      uint32_t bi = b.l[i];
      SP1_UNROLL8(j, { {
        // t[j] + a[j] * bi + c < 2^64: (hi, lo).
        uint32_t lo = a.l[j] * bi, hi = metal::mulhi(a.l[j], bi);
        uint32_t k;
        lo = addc(lo, t[j], 0, k);
        hi += k;
        lo = addc(lo, c, 0, k);
        hi += k;
        t[j] = lo;
        c = hi;
      } })
      uint32_t k;
      t[8] = addc(t[8], c, 0, k);
      t[9] = k;

      uint32_t m = t[0] * Params::m0();
      // t[0] + m * P[0] is 0 mod 2^32; only its carry matters.
      uint32_t lo = m * Params::p(0), hi = metal::mulhi(m, Params::p(0));
      (void)addc(lo, t[0], 0, k);
      c = hi + k;
      SP1_UNROLL7(j_k, { constexpr int j = 1 + j_k; {
        lo = m * Params::p(j);
        hi = metal::mulhi(m, Params::p(j));
        lo = addc(lo, t[j], 0, k);
        hi += k;
        lo = addc(lo, c, 0, k);
        hi += k;
        t[j - 1] = lo;
        c = hi;
      } })
      t[7] = addc(t[8], c, 0, k);
      t[8] = t[9] + k;
    } })
    return reduce_once(t, t[8]);
  }

  BN254_FN Mont sqr() const { return *this * *this; }

  BN254_FN thread Mont& operator+=(Mont o) { return *this = *this + o; }
  BN254_FN thread Mont& operator-=(Mont o) { return *this = *this - o; }
  BN254_FN thread Mont& operator*=(Mont o) { return *this = *this * o; }

  // Into Montgomery form: any 256-bit integer v -> (v mod P) * R mod P.
  BN254_FN Mont to_mont() const { return *this * rr(); }
  // Out of Montgomery form: v * R^-1 mod P, canonical for any 256-bit v.
  BN254_FN Mont from_mont() const {
    Mont one_raw = zero();
    one_raw.l[0] = 1;
    return *this * one_raw;
  }

  // self^e for a little-endian 256-bit exponent e (plain integer, not Montgomery).
  BN254_FN Mont pow(thread const uint32_t* e) const {
    // r = 1 from the table directly: initialising it through a call (one()) and then writing it
    // after the products' calls is ir_scan's tier-S shape at the auto-* settings.
    Mont r;
    SP1_UNROLL8(j, { r.l[j] = Params::one(j); })
    uint32_t word = 0;
    // @sp1-loop: square-and-multiply over one by-value Mont (8 limbs) and a scalar word; in production every op is BN254_FN (always_inline), so no call stays in the loop (auto-* settings: tier B/C only)
    for (int i = 255; i >= 0; i--) {
      // The next word of e by constant indices only (a loop-indexed e[i / 32] keeps the
      // caller's exponent array in private memory: an alloca).
      if ((i & 31) == 31) {
        const int w = i >> 5;
        word = e[0];
        SP1_UNROLL7(k_, {
          if (w == k_ + 1)
            word = e[k_ + 1];
        })
      }
      r = r.sqr();
      if ((word >> (i & 31)) & 1u)
        r = r * *this;
    }
    return r;
  }
  // Inverse by Fermat (self^(P-2)); zero maps to zero. ~256 S + ~128 M: not for hot loops.
  BN254_FN Mont inv() const {
    uint32_t e[8];
    uint32_t borrow = 0;
    SP1_UNROLL8(i, { {e[i] = subb(Params::p(i), i == 0 ? 2u : 0u, borrow, borrow);} })
    return pow(e);
  }
};

using Fp = Mont<FpParams>;
using Fr = Mont<FrParams>;

// F2's bn254_t (fields/bn254_fr.h) and Fr hold the same value in the same bits (8 LE limbs,
// Montgomery R = 2^256, canonical): these copy the limbs and nothing else.
BN254_FN Fr fr_from_f2(::bn254_t x) {
  Fr r;
  SP1_UNROLL8(i, { r.l[i] = x.data[i]; });
  return r;
}
BN254_FN ::bn254_t fr_to_f2(Fr x) {
  ::bn254_t r;
  SP1_UNROLL8(i, { r.data[i] = x.l[i]; });
  return r;
}

// ----------------------------------------------------------------------------------------------
// Fp2 = Fp[u] / (u^2 + 1), layout (c0, c1) = c0 + c1 u (sppark fp2_t / ark Fq2 order)
// ----------------------------------------------------------------------------------------------

struct Fp2 {
  Fp c0, c1;

  static BN254_FN Fp2 zero() {
    const auto r0_ = Fp::zero();
    const auto r1_ = Fp::zero();
    return {r0_, r1_};
  }
  static BN254_FN Fp2 one() {
    const auto r0_ = Fp::one();
    const auto r1_ = Fp::zero();
    return {r0_, r1_};
  }
  BN254_FN bool is_zero() const { return c0.is_zero() && c1.is_zero(); }
  BN254_FN bool is_canonical() const { return c0.is_canonical() && c1.is_canonical(); }
  BN254_FN bool operator==(Fp2 o) const { return c0 == o.c0 && c1 == o.c1; }
  BN254_FN bool operator!=(Fp2 o) const { return !(*this == o); }

  friend BN254_FN Fp2 operator+(Fp2 a, Fp2 b) {
    const auto r0_ = a.c0 + b.c0;
    const auto r1_ = a.c1 + b.c1;
    return {r0_, r1_};
  }
  friend BN254_FN Fp2 operator-(Fp2 a, Fp2 b) {
    const auto r0_ = a.c0 - b.c0;
    const auto r1_ = a.c1 - b.c1;
    return {r0_, r1_};
  }
  // Karatsuba: 3 M.
  friend BN254_FN Fp2 operator*(Fp2 a, Fp2 b) {
    Fp t0 = a.c0 * b.c0;
    Fp t1 = a.c1 * b.c1;
    Fp t2 = (a.c0 + a.c1) * (b.c0 + b.c1);
    const auto r0_ = t0 - t1;
    const auto r1_ = t2 - t0 - t1;
    return {r0_, r1_};
  }
  // (c0 + c1)(c0 - c1), 2 c0 c1: 2 M.
  BN254_FN Fp2 sqr() const {
    Fp t = c0 * c1;
    const auto r0_ = (c0 + c1) * (c0 - c1);
    const auto r1_ = t + t;
    return {r0_, r1_};
  }
  BN254_FN Fp2 neg() const {
    const auto r0_ = c0.neg();
    const auto r1_ = c1.neg();
    return {r0_, r1_};
  }
  BN254_FN Fp2 dbl() const { return *this + *this; }
  // 1 / (c0 + c1 u) = (c0 - c1 u) / (c0^2 + c1^2); zero maps to zero.
  BN254_FN Fp2 inv() const {
    Fp n = (c0.sqr() + c1.sqr()).inv();
    const auto r0_ = c0 * n;
    const auto r1_ = (c1 * n).neg();
    return {r0_, r1_};
  }
  BN254_FN thread Fp2& operator+=(Fp2 o) { return *this = *this + o; }
  BN254_FN thread Fp2& operator-=(Fp2 o) { return *this = *this - o; }
  BN254_FN thread Fp2& operator*=(Fp2 o) { return *this = *this * o; }
};

// ----------------------------------------------------------------------------------------------
// Points on y^2 = x^3 + b (a = 0) over F (Fp for G1, Fp2 for G2). b is not needed by the formulas.
// ----------------------------------------------------------------------------------------------

template <class F> struct Affine {
  F x, y;
  BN254_FN bool is_inf() const { return x.is_zero() && y.is_zero(); }
  static BN254_FN Affine inf() {
    const auto r0_ = F::zero();
    const auto r1_ = F::zero();
    return {r0_, r1_};
  }
  BN254_FN Affine neg() const { return is_inf() ? *this : Affine{x, y.neg()}; }
};

template <class F> struct Jacobian {
  F x, y, z;
  BN254_FN bool is_inf() const { return z.is_zero(); }
  static BN254_FN Jacobian inf() {
    const auto r0_ = F::zero();
    const auto r1_ = F::zero();
    const auto r2_ = F::zero();
    return {r0_, r1_, r2_};
  }
};

template <class F> struct Xyzz {
  F x, y, zz, zzz;

  static BN254_FN Xyzz inf() {
    const auto r0_ = F::zero();
    const auto r1_ = F::zero();
    const auto r2_ = F::zero();
    const auto r3_ = F::zero();
    return {r0_, r1_, r2_, r3_};
  }
  BN254_FN bool is_inf() const { return zz.is_zero(); }

  static BN254_FN Xyzz from_affine(Affine<F> p) {
    if (p.is_inf())
      return inf();
    const auto r0_ = p.x;
    const auto r1_ = p.y;
    const auto r2_ = F::one();
    const auto r3_ = F::one();
    return {r0_, r1_, r2_, r3_};
  }
  // 1 S + 1 M.
  static BN254_FN Xyzz from_jacobian(Jacobian<F> p) {
    if (p.z.is_zero())
      return inf();
    F z2 = p.z.sqr();
    const auto r0_ = p.x;
    const auto r1_ = p.y;
    const auto r2_ = z2;
    const auto r3_ = z2 * p.z;
    return {r0_, r1_, r2_, r3_};
  }
  // (X ZZ^2, Y ZZZ^2, ZZZ): Z = ZZZ / ZZ would need an inversion, but with ZZ^3 = ZZZ^2,
  // Z' = ZZZ gives Z'^2 = ZZ^3 and Z'^3 = ZZZ^3, so x = X ZZ^2 / ZZ^3 and y = Y ZZZ^2 / ZZZ^3.
  // 2 S + 2 M. Infinity maps to (0, 0, 0).
  BN254_FN Jacobian<F> to_jacobian() const {
    if (is_inf())
      return Jacobian<F>::inf();
    const auto r0_ = x * zz.sqr();
    const auto r1_ = y * zzz.sqr();
    const auto r2_ = zzz;
    return {r0_, r1_, r2_};
  }
  // One inversion: t = 1/(ZZ ZZZ), 1/ZZ = t ZZZ, 1/ZZZ = t ZZ. Infinity maps to (0, 0).
  BN254_FN Affine<F> to_affine() const {
    if (is_inf())
      return Affine<F>::inf();
    F t = (zz * zzz).inv();
    const auto r0_ = x * (t * zzz);
    const auto r1_ = y * (t * zz);
    return {r0_, r1_};
  }

  // 2 * self (dbl-2008-s-1, a = 0): 6 M + 3 S.
  BN254_OUTLINE Xyzz dbl() const {
    if (is_inf() || y.is_zero())
      return inf();
    F u = y.dbl();
    F v = u.sqr();
    F w = u * v;
    F s = x * v;
    F x2 = x.sqr();
    F m = x2.dbl() + x2;
    F x3 = m.sqr() - s.dbl();
    F y3 = m * (s - x3) - w * y;
    const auto r0_ = x3;
    const auto r1_ = y3;
    const auto r2_ = v * zz;
    const auto r3_ = w * zzz;
    return {r0_, r1_, r2_, r3_};
  }

  // 2 * q for affine q (mdbl-2008-s-1), inline: it is a branch of add_affine.
  static BN254_FN Xyzz dbl_affine(Affine<F> q) {
    if (q.y.is_zero()) // includes infinity (0, 0)
      return inf();
    F u = q.y.dbl();
    F v = u.sqr();
    F w = u * v;
    F s = q.x * v;
    F x2 = q.x.sqr();
    F m = x2.dbl() + x2;
    F x3 = m.sqr() - s.dbl();
    F y3 = m * (s - x3) - w * q.y;
    return {x3, y3, v, w};
  }

  // self + q for affine q (madd-2008-s): 8 M + 2 S on the generic path.
  BN254_FN Xyzz add_affine(Affine<F> q) const {
    if (q.is_inf())
      return *this;
    if (is_inf())
      return from_affine(q);
    F u2 = q.x * zz;
    F s2 = q.y * zzz;
    F p = u2 - x;
    F r = s2 - y;
    if (p.is_zero()) {
      if (r.is_zero())
        return dbl_affine(q);
      return inf();
    }
    F pp = p.sqr();
    F ppp = p * pp;
    F qq = x * pp;
    F x3 = r.sqr() - ppp - qq.dbl();
    F y3 = r * (qq - x3) - y * ppp;
    const auto r0_ = x3;
    const auto r1_ = y3;
    const auto r2_ = zz * pp;
    const auto r3_ = zzz * ppp;
    return {r0_, r1_, r2_, r3_};
  }

  // self + q (add-2008-s): 12 M + 2 S on the generic path.
  BN254_OUTLINE Xyzz add(Xyzz q) const {
    if (q.is_inf())
      return *this;
    if (is_inf())
      return q;
    F u1 = x * q.zz;
    F u2 = q.x * zz;
    F s1 = y * q.zzz;
    F s2 = q.y * zzz;
    F p = u2 - u1;
    F r = s2 - s1;
    if (p.is_zero()) {
      if (r.is_zero())
        return dbl();
      return inf();
    }
    F pp = p.sqr();
    F ppp = p * pp;
    F qq = u1 * pp;
    F x3 = r.sqr() - ppp - qq.dbl();
    F y3 = r * (qq - x3) - s1 * ppp;
    const auto r0_ = x3;
    const auto r1_ = y3;
    const auto r2_ = zz * q.zz * pp;
    const auto r3_ = zzz * q.zzz * ppp;
    return {r0_, r1_, r2_, r3_};
  }

  BN254_FN Xyzz neg() const {
    const auto r0_ = x;
    const auto r1_ = y.neg();
    const auto r2_ = zz;
    const auto r3_ = zzz;
    return {r0_, r1_, r2_, r3_};
  }

  // k * self for a 32-bit multiplier (MSM bucket/window reduction).
  BN254_OUTLINE Xyzz mul_small(uint32_t k) const {
    Xyzz acc = inf();
    // @sp1-loop: double-and-add over the scalar k on one by-value Xyzz; BN254_OUTLINE is always_inline by default (an out-of-line override brings back the R17 call-in-loop shape: review it then)
    for (int i = 31; i >= 0; i--) {
      acc = acc.dbl();
      if ((k >> i) & 1)
        acc = acc.add(*this);
    }
    return acc;
  }
};

using G1Affine = Affine<Fp>;
using G2Affine = Affine<Fp2>;
using G1Jacobian = Jacobian<Fp>;
using G2Jacobian = Jacobian<Fp2>;
using G1Xyzz = Xyzz<Fp>;
using G2Xyzz = Xyzz<Fp2>;

} // namespace bn254
