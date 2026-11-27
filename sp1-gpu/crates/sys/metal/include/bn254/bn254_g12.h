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

// SP1 Metal port (docs/metal-port/PLAN.md W5 item B0; notes/B0.md): copied from risc0
// groth16-sys/kernels/metal/bn254_g12.h at risc0 5ac79f1c9, with the changes listed in bn254.h
// ("Changes for SP1"). Values and formulas are risc0's; B0's tests check them against
// gnark-crypto and SP1's Rust.
//
// Item G12: Fp2 multiplication with lazy Montgomery reduction for the G2 MSM, next to (not
// replacing) bn254.h / bn254_fast.h. Every function returns bit for bit what the bn254.h / Fp2L
// operation it stands for returns (canonical inputs, canonical outputs).
//
// R17 (docs/metal-port/notes/R17.md): every function here is always_inline, the loops have
// constant bounds and no calls, and the 512-bit values are returned by value from inlined
// functions only, so no private aggregate is written element-wise around a call.
#pragma once

#include "bn254_fast.h"


namespace bn254 {

// A 512-bit unsigned integer, little-endian words.
struct W512 {
  uint32_t l[16];
};

// P^2 for BN254 Fp (the offset that keeps T0 - T1 non-negative below).
constant uint32_t FP_P2[16] = {0x275d69b1u, 0x3b5458a2u, 0x09eac101u, 0xa602072du,
                               0x6d96cadcu, 0x4a50189cu, 0x7a1242c8u, 0x04689e95u,
                               0x34c6b38du, 0x26edfa5cu, 0x16375606u, 0xb00b8551u,
                               0x0348d21cu, 0x599a6f7cu, 0x763cbf9cu, 0x0925c4b8u};

// The full 512-bit product a * b of any two 256-bit integers (row by row, 64-bit accumulate).
template <class Params> BN254_FN W512 mul_512(Mont<Params> a, Mont<Params> b) {
  W512 r;
  SP1_UNROLL16(i, { {r.l[i] = 0;} })
  SP1_UNROLL8(i, { {
    uint32_t bi = b.l[i];
    uint32_t c = 0;
    SP1_UNROLL8(j, { {
      ulong s = (ulong)a.l[j] * bi + r.l[i + j] + c;
      r.l[i + j] = (uint32_t)s;
      c = (uint32_t)(s >> 32);
    } })
    r.l[i + 8] = c;
  } })
  return r;
}

// a + b mod 2^512.
BN254_FN W512 add_512(W512 a, W512 b) {
  W512 r;
  ulong c = 0;
  SP1_UNROLL16(i, { {
    ulong s = (ulong)a.l[i] + b.l[i] + c;
    r.l[i] = (uint32_t)s;
    c = s >> 32;
  } })
  return r;
}

// a - b mod 2^512.
BN254_FN W512 sub_512(W512 a, W512 b) {
  W512 r;
  ulong br = 0;
  SP1_UNROLL16(i, { {
    ulong d = (ulong)a.l[i] - b.l[i] - br;
    r.l[i] = (uint32_t)d;
    br = (d >> 32) & 1;
  } })
  return r;
}

// a - b + P^2 mod 2^512 (exact when b < P^2 + a).
BN254_FN W512 sub_512_p2(W512 a, W512 b) {
  W512 r;
  ulong br = 0;
  ulong c = 0;
  SP1_UNROLL16(i, { {
    ulong d = (ulong)a.l[i] - b.l[i] - br;
    br = (d >> 32) & 1;
    ulong s = (ulong)(uint32_t)d + FP_P2[i] + c;
    r.l[i] = (uint32_t)s;
    c = s >> 32;
  } })
  return r;
}

// Montgomery reduction of t < P R: t R^-1 mod P, canonical. The first word of each row uses
// lo(m p0) = -t_i mod 2^32, so (t_i + m p0) >> 32 = mulhi(m, p0) + (t_i != 0) (Z9's identity).
// The rows leave t R^-1 + (something) < t / R + P < 2P, so one conditional subtraction.
template <class Params> BN254_FN Mont<Params> redc_512(W512 t) {
  uint32_t hi = 0;
  SP1_UNROLL8(i, { {
    uint32_t m = t.l[i] * Params::m0();
    uint32_t c = metal::mulhi(m, Params::p(0)) + (t.l[i] != 0 ? 1u : 0u);
    SP1_UNROLL7(j_k, { constexpr int j = 1 + j_k; {
      ulong s = (ulong)m * Params::p(j) + t.l[i + j] + c;
      t.l[i + j] = (uint32_t)s;
      c = (uint32_t)(s >> 32);
    } })
    ulong s = (ulong)t.l[i + 8] + c + hi;
    t.l[i + 8] = (uint32_t)s;
    hi = (uint32_t)(s >> 32);
  } })
  return Mont<Params>::reduce_once(t.l + 8, hi);
}

// mul_nc (bn254_fast.h) with the first word of each reduction row as mulhi(m, p0) + (t0 != 0)
// (see redc_512). Same result.
template <class Params> BN254_FN Mont<Params> mul_nch(Mont<Params> a, Mont<Params> b) {
  uint32_t t[8];
  SP1_UNROLL8(i, { {t[i] = 0;} })
  SP1_UNROLL8(i, { {
    uint32_t bi = b.l[i];
    ulong A = (ulong)a.l[0] * bi + t[0];
    uint32_t t0 = (uint32_t)A;
    A >>= 32;
    uint32_t m = t0 * Params::m0();
    ulong C = (ulong)(metal::mulhi(m, Params::p(0)) + (t0 != 0 ? 1u : 0u));
    SP1_UNROLL7(j_k, { constexpr int j = 1 + j_k; {
      A = (ulong)a.l[j] * bi + t[j] + A;
      uint32_t tj = (uint32_t)A;
      A >>= 32;
      C = (ulong)m * Params::p(j) + tj + C;
      t[j - 1] = (uint32_t)C;
      C >>= 32;
    } })
    t[7] = (uint32_t)(C + A);
  } })
  return Mont<Params>::reduce_once(t, 0);
}

// Fp field type with mul_nch (layout and values of Fp / FpF).
template <class Params> struct MontH {
  uint32_t l[8];
  using B = Mont<Params>;

  BN254_FN B base() const { return B::from_limbs(l); }
  static BN254_FN MontH of(B x) {
    MontH r;
    SP1_UNROLL8(i, { {r.l[i] = x.l[i];} })
    return r;
  }
  static BN254_FN MontH zero() { return of(B::zero()); }
  static BN254_FN MontH one() { return of(B::one()); }
  BN254_FN bool is_zero() const { return base().is_zero(); }
  BN254_FN bool is_canonical() const { return base().is_canonical(); }
  BN254_FN bool operator==(MontH o) const { return base() == o.base(); }
  BN254_FN bool operator!=(MontH o) const { return !(*this == o); }
  friend BN254_FN MontH operator+(MontH a, MontH b) { return of(a.base() + b.base()); }
  friend BN254_FN MontH operator-(MontH a, MontH b) { return of(a.base() - b.base()); }
  friend BN254_FN MontH operator*(MontH a, MontH b) { return of(mul_nch(a.base(), b.base())); }
  BN254_FN MontH neg() const { return of(base().neg()); }
  BN254_FN MontH dbl() const { return of(base().dbl()); }
  BN254_FN MontH sqr() const { return *this * *this; }
  static BN254_FN MontH mul_loose(MontH a, MontH b) { return a * b; }
  static BN254_FN MontH add_loose(MontH a, MontH b) { return of(add_nored(a.base(), b.base())); }
  BN254_FN MontH inv() const { return of(base().inv()); }
};

using FpH = MontH<FpParams>;

// Fp2 = Fp[u]/(u^2 + 1) over F (FpF or FpH: same values) with the product's Karatsuba terms
// kept as 512-bit integers and reduced twice instead of three times:
//   T0 = a0 b0, T1 = a1 b1, T2 = (a0 + a1)(b0 + b1) (sums unreduced, < 2P)
//   c0 = REDC(T0 - T1 + P^2)   (T1 < P^2, so non-negative; < 2 P^2 < P R)
//   c1 = REDC(T2 - T0 - T1)    (= a0 b1 + a1 b0 >= 0; < 2 P^2)
// Each REDC result is canonical and equals (bn254.h) Fp2's c0, c1. Squaring is Fp2L's.
template <class F> struct Fp2R {
  F c0, c1;
  using M = Mont<FpParams>;

  static BN254_FN Fp2R zero() {
    const auto r0_ = F::zero();
    const auto r1_ = F::zero();
    return {r0_, r1_};
  }
  static BN254_FN Fp2R one() {
    const auto r0_ = F::one();
    const auto r1_ = F::zero();
    return {r0_, r1_};
  }
  BN254_FN bool is_zero() const { return c0.is_zero() && c1.is_zero(); }
  BN254_FN bool is_canonical() const { return c0.is_canonical() && c1.is_canonical(); }
  BN254_FN bool operator==(Fp2R o) const { return c0 == o.c0 && c1 == o.c1; }
  BN254_FN bool operator!=(Fp2R o) const { return !(*this == o); }
  friend BN254_FN Fp2R operator+(Fp2R a, Fp2R b) {
    const auto r0_ = a.c0 + b.c0;
    const auto r1_ = a.c1 + b.c1;
    return {r0_, r1_};
  }
  friend BN254_FN Fp2R operator-(Fp2R a, Fp2R b) {
    const auto r0_ = a.c0 - b.c0;
    const auto r1_ = a.c1 - b.c1;
    return {r0_, r1_};
  }
  friend BN254_FN Fp2R operator*(Fp2R a, Fp2R b) {
    M a0 = a.c0.base(), a1 = a.c1.base(), b0 = b.c0.base(), b1 = b.c1.base();
    W512 t0 = mul_512(a0, b0);
    W512 t1 = mul_512(a1, b1);
    W512 s = add_512(t0, t1);
    F r0 = F::of(redc_512<FpParams>(sub_512_p2(t0, t1)));
    W512 t2 = mul_512(add_nored(a0, a1), add_nored(b0, b1));
    F r1 = F::of(redc_512<FpParams>(sub_512(t2, s)));
    return {r0, r1};
  }
  BN254_FN Fp2R sqr() const {
    F t = c0 * c1;
    F s = F::mul_loose(F::add_loose(c0, c1), c0 - c1);
    const auto r0_ = s;
    const auto r1_ = t + t;
    return {r0_, r1_};
  }
  BN254_FN Fp2R neg() const {
    const auto r0_ = c0.neg();
    const auto r1_ = c1.neg();
    return {r0_, r1_};
  }
  BN254_FN Fp2R dbl() const { return *this + *this; }
  BN254_FN Fp2R inv() const {
    F n = (c0.sqr() + c1.sqr()).inv();
    const auto r0_ = c0 * n;
    const auto r1_ = (c1 * n).neg();
    return {r0_, r1_};
  }
};

// Fp2R over FpF (mul_nc) and over FpH (mul_nch); Fp2LH: Fp2L's formulas over FpH.
using Fp2RF = Fp2R<FpF>;
using Fp2RH = Fp2R<FpH>;
using Fp2LH = Fp2T<FpH, true>;

} // namespace bn254
