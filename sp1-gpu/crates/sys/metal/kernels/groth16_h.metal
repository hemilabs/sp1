// Copyright 2026 RISC Zero, Inc. (the NTT, power-table and elementwise kernels below)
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

// gnark's Groth16 computeH over BN254 Fr on Metal (docs/metal-port/PLAN.md W5 item B3,
// notes/B3.md). The host side is `src/metal/groth16_h.rs`, which implements
// `sp1_groth16_compute_h` (the entry point HIP/SYCL build from `lib/groth16/groth16.cu`).
//
// Reused from risc0's tuned Metal Groth16 prover (risc0 5ac79f1c9, the code zk-miner main ships):
// - `g16h_ntt_fused`  = risc0 groth16-sys/kernels/metal/ntt.metal `ntt_fused_stages` (and its
//   `ntt_butterfly`), the `_w` (FrF) instantiation risc0 uses by default;
// - `g16h_mul_powers` = ntt.metal `ntt_mul_powers` (`_w`);
// - `g16h_powers`     = ntt.metal `ntt_powers` (risc0 instantiates it over Fr only; here FrF,
//                       the same values);
// - `g16h_quotient`   = SP1's `lib/groth16/groth16.cu` `g16Quotient` (a = (a b - c) den) in the
//                       shape of risc0's eltwise.metal kernels.
// The arithmetic and indexing are risc0's, unchanged; the changes are the SP1 conventions:
// - every kernel takes one `constant P& p [[buffer(0)]]` with device pointers (PLAN 3.3; risc0
//   bound each buffer at its own index), so the HAL's launch path packs and checks it;
// - non-template kernels (FrF only), `BN254_FN` (always_inline) helpers, `@sp1-loop` marks.
//
// Synchronisation (M2 hard rule, risc0 f402661b0): the one kernel with threadgroup memory,
// `g16h_ntt_fused`, orders it only with threadgroup_barrier(mem_flags::mem_threadgroup), each in
// uniform control flow (every thread runs every loop the same number of times: m = 2 * nthreads
// and ns are per-dispatch constants). No simdgroup_barrier, no SIMD-group functions.
//
// Notation (ntt.metal): n = 2^lg, w = omega (gnark's domain generator), tw[j] = w^j, j < n/2. A
// level q pairs i0 and i1 = i0 + 2^q (bit q of i0 clear) with twiddle w^jj,
// jj = (i0 mod 2^q) << (lg - 1 - q).
//   DIT (bit-reversed in, natural out; levels ascending):  (u, v) -> (u + v t, u - v t)
//   DIF (natural in, bit-reversed out; levels descending): (u, v) -> (u + v, (u - v) t)
// t = w^jj forward, w^-jj = -tw[n/2 - jj] inverse (sign folded into the butterfly). Inverse
// transforms are not scaled; the host folds 1/n into the coset tables.

#include <metal_stdlib>

#include "bn254/bn254.h"
#include "bn254/bn254_fast.h"

using namespace metal;
using namespace bn254;

#define G16H_INVERSE 1u
#define G16H_DIF 2u

// ---------------------------------------------------------------------------------------------
// g16h_powers: out[j] = c * base^j for j < count, from sq[k] = base^(2^k), k < 32 (host-built).
// ---------------------------------------------------------------------------------------------

struct G16hPowersParams {
  device FrF* out;
  uint count;
  uint _pad;
  uint c[8];
  uint sq[32][8];
};
static_assert(sizeof(G16hPowersParams) == 1072, "the host packs 1072 bytes");

[[max_total_threads_per_threadgroup(256)]]
kernel void g16h_powers(constant G16hPowersParams& p [[buffer(0)]],
                        uint gid [[thread_position_in_grid]]) {
  if (gid >= p.count)
    return;
  FrF r = FrF::of(Fr::from_limbs(p.c));
  uint j = gid;
  // @sp1-loop: square-and-multiply over the bits of j; one by-value FrF accumulator, constant-buffer table reads, no private array
  for (uint k = 0; j != 0; k++, j >>= 1)
    if (j & 1u)
      r = r * FrF::of(Fr::from_limbs(p.sq[k]));
  p.out[gid] = r;
}

// ---------------------------------------------------------------------------------------------
// g16h_ntt_fused: levels q0 .. q0+ns-1 (ascending DIT, descending DIF) of 2^cols adjacent
// columns. Threadgroup g owns the elements (h << (q0+ns)) | (r << q0) | (b << cols) | c,
// r < 2^ns, c < 2^cols, with b = g mod 2^(q0-cols), h = g >> (q0-cols); 2^(ns+cols-1) threads,
// one butterfly each per level; 2^(ns+cols) FrF of dynamic threadgroup memory (<= 16 KiB).
// ---------------------------------------------------------------------------------------------

struct G16hNttParams {
  device FrF* x;
  device const FrF* tw;
  uint lg;
  uint q0;
  uint ns;
  uint cols;
  uint flags;  // G16H_INVERSE | G16H_DIF
  uint _pad;
};
static_assert(sizeof(G16hNttParams) == 40, "the host packs 40 bytes");

BN254_FN void g16h_butterfly(thread FrF& a, thread FrF& b, device const FrF* tw, uint jj,
                             uint half_n, uint flags) {
  const FrF u = a;
  const FrF v = b;
  if (jj == 0) {
    a = u + v;
    b = u - v;
    return;
  }
  const bool inv = (flags & G16H_INVERSE) != 0;
  const FrF t = tw[inv ? half_n - jj : jj];
  if ((flags & G16H_DIF) == 0) {
    const FrF vt = v * t;
    a = inv ? u - vt : u + vt;
    b = inv ? u + vt : u - vt;
  } else {
    a = u + v;
    b = inv ? (v - u) * t : (u - v) * t;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void g16h_ntt_fused(constant G16hNttParams& p [[buffer(0)]],
                           threadgroup FrF* sh [[threadgroup(0)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint g [[threadgroup_position_in_grid]]) {
  const uint cols = p.cols;
  const uint ns = p.ns;
  const uint q0 = p.q0;
  const uint m = 1u << (ns + cols);
  const uint nthreads = m >> 1;
  const uint half_n = (1u << p.lg) >> 1;
  const uint col_mask = (1u << cols) - 1;
  const uint lowbits = q0 - cols;
  const uint blk = g & ((1u << lowbits) - 1);
  const uint base = ((g >> lowbits) << (q0 + ns)) | (blk << cols);
  device FrF* x = p.x;

  // @sp1-loop: tile load, exactly two iterations per thread (m = 2 nthreads); threadgroup and device memory only
  for (uint e = tid; e < m; e += nthreads)
    sh[e] = x[base | ((e >> cols) << q0) | (e & col_mask)];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c = tid & col_mask;
  const uint bf = tid >> cols;
  const uint low = (blk << cols) | c;  // i0 mod 2^q0
  const bool dif = (p.flags & G16H_DIF) != 0;
  // @sp1-loop: one level per iteration, ns uniform per dispatch (the barrier is in uniform control flow); by-value FrF and threadgroup memory only
  for (uint s = 0; s < ns; s++) {
    const uint lq = dif ? ns - 1 - s : s;
    const uint jr = bf & ((1u << lq) - 1);
    const uint r0 = ((bf >> lq) << (lq + 1)) | jr;
    const uint r1 = r0 + (1u << lq);
    const uint q = q0 + lq;
    const uint jj = ((jr << q0) | low) << (p.lg - 1 - q);
    const uint e0 = (r0 << cols) | c;
    const uint e1 = (r1 << cols) | c;
    FrF a = sh[e0];
    FrF b = sh[e1];
    g16h_butterfly(a, b, p.tw, jj, half_n, p.flags);
    sh[e0] = a;
    sh[e1] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // @sp1-loop: tile store, exactly two iterations per thread; threadgroup and device memory only
  for (uint e = tid; e < m; e += nthreads)
    x[base | ((e >> cols) << q0) | (e & col_mask)] = sh[e];
}

// ---------------------------------------------------------------------------------------------
// g16h_mul_powers: x[i] *= lo[k mod 2^lg_lo] * hi[k >> lg_lo], k = i, or the lg-bit reversal of
// i when bitrev != 0 (the coset powers g^k / n in bit-reversed position).
// ---------------------------------------------------------------------------------------------

struct G16hMulPowersParams {
  device FrF* x;
  device const FrF* lo;
  device const FrF* hi;
  uint lg;
  uint lg_lo;
  uint bitrev;
  uint _pad;
};
static_assert(sizeof(G16hMulPowersParams) == 40, "the host packs 40 bytes");

[[max_total_threads_per_threadgroup(256)]]
kernel void g16h_mul_powers(constant G16hMulPowersParams& p [[buffer(0)]],
                            uint gid [[thread_position_in_grid]]) {
  if (gid >= (1u << p.lg))
    return;
  const uint k = (p.bitrev != 0 && p.lg != 0) ? reverse_bits(gid) >> (32 - p.lg) : gid;
  const FrF f = p.lo[k & ((1u << p.lg_lo) - 1)] * p.hi[k >> p.lg_lo];
  p.x[gid] = p.x[gid] * f;
}

// ---------------------------------------------------------------------------------------------
// g16h_quotient: a[i] = (a[i] * b[i] - c[i]) * den, i < count (groth16.cu g16Quotient).
// ---------------------------------------------------------------------------------------------

struct G16hQuotientParams {
  device FrF* a;
  device const FrF* b;
  device const FrF* c;
  uint count;
  uint _pad;
  uint den[8];
};
static_assert(sizeof(G16hQuotientParams) == 64, "the host packs 64 bytes");

[[max_total_threads_per_threadgroup(256)]]
kernel void g16h_quotient(constant G16hQuotientParams& p [[buffer(0)]],
                          uint gid [[thread_position_in_grid]]) {
  if (gid >= p.count)
    return;
  const FrF x = p.a[gid];
  const FrF y = p.b[gid];
  const FrF z = p.c[gid];
  const FrF den = FrF::of(Fr::from_limbs(p.den));
  p.a[gid] = (x * y - z) * den;
}
