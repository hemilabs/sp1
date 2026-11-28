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

// The point kernels of the BN254 MSM as templates over the coordinate field (docs/metal-port/
// PLAN.md section 6, wave 5, item B2; notes/B2.md). Copied from risc0 5ac79f1c9
// groth16-sys/kernels/metal/msm_reduce.metal (bucket pieces, segment reduction; items
// G6/G9/G12) and msm_window.metal (window reduction; items G6/G12); the changes for SP1 are
// listed in kernels/groth16_msm.metal. Each `groth16_msm_<curve>_*.metal` translation unit
// instantiates some of them: the instantiations are spread over several TUs so that each TU's
// -O0 IR stays small enough for the G-IR scan (one TU with all of them was 269 MB of -O0 IR).
//
// bn254_msm_buckets_{g1,g2}       points, sorted, offset, hist, piece_off, totals -> pieces,
//                                 piece_bucket (piece p of window w0 + wl at
//                                 wl * max_pieces + p). Grid: (max pieces at n, wcount).
// bn254_msm_buckets_perm_{g1,g2}  the same, thread t sums piece perm[w][t] (risc0 G12).
// bn254_msm_segment_reduce_{g1,g2} pieces, piece_bucket, totals -> partial.
//                                 Grid: (max segs, wcount).
// bn254_msm_window_reduce_{g1,g2} partial, totals -> wsum (wsum[w] = sum of window w's segment
//   partials). One threadgroup per window, a power-of-two width, threadgroup(0) Xyzz<F>[width]:
//   a tree with threadgroup_barrier(mem_threadgroup) in uniform control flow between the levels
//   (the M2 rule, risc0 f402661b0). risc0 compiles its window TU with every function
//   always_inline (its G12 R17 finding: wrong G2 window sums with out-of-line point additions in
//   these loops); SP1's bn254 headers are always_inline by default (B0).
//
// Every function the MSM point kernels call is always_inline in EVERY build setting, risc0's
// rule for its window TU (msm_window.metal, risc0 G12): the pragma below also covers the bn254
// headers, which this header includes first, so T1's compiler-inlining G-IR settings (auto-*:
// `-DBN254_FN='inline ...'`) do not relax them here. No loop of these kernels calls a function,
// so the R17 call-in-loop shape cannot occur. Measured reason (notes/B2.md): with the field
// operations left to the compiler at -Oz (the auto-Oz variant, before this pragma), the G1
// MSMs of the G-DET stress gave wrong results in 2 of 30 and 1 of 30 repetitions under
// concurrent GPU load (the R17 defect; 3 of 200 each on a rerun; production O2 was 0 of 1,000).
#pragma once

#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)

#include <metal_stdlib>

#include "bn254.h"
#include "bn254_fast.h"
#include "msm_common.h"

// The kernels are at global scope (risc0 convention); the field and point types are bn254's.
using namespace metal;
using namespace bn254;

// k * p for any 32-bit k, double-and-add from the top set bit (cheap for small k, unlike
// Xyzz::mul_small, which always runs 32 rounds). SP1: one `add` call site, for the doublings too
// (acc.add(acc) is acc.dbl(): add's P == Q branch calls dbl, and both give infinity for
// infinity), so the inlined loop holds one point addition instead of a dbl and an add (cold
// pipeline time, notes/B2.md). Same operations in the same order as risc0's loop, so the same
// Xyzz result; each doubling costs add's 4 extra products (rare: a gap of g > 1 empty buckets).
template <class F> BN254_FN Xyzz<F> msm_mul_var(Xyzz<F> pt, uint32_t k) {
  if (k == 0)
    return Xyzz<F>::inf();
  int i = 30 - (int)clz(k);  // the bit below the top set bit
  Xyzz<F> acc = pt;
  bool doubled = false;      // bit i's doubling is done; its addition is next
  // @sp1-loop: double-and-add on one by-value Xyzz, two steps per bit; add is always_inline (BN254_OUTLINE default), so no call stays in the loop
  while (i >= 0) {
    if (doubled && !((k >> i) & 1)) {
      doubled = false;
      i--;
      continue;
    }
    const Xyzz<F> q = doubled ? pt : acc;
    acc = acc.add(q);
    if (doubled)
      i--;
    doubled = !doubled;
  }
  return acc;
}

// Sums piece pc of window w0 + wl (bn254_msm_buckets, bn254_msm_buckets_perm).
template <class F>
BN254_FN void msm_bucket_piece(constant MsmArgs& a, uint32_t pc, uint32_t wl) {
  constant MsmParams& p = a.p;
  const uint32_t w = p.w0 + wl;
  const uint32_t nb = p.nbuckets;
  const device uint32_t* poff = a.piece_off + (size_t)w * nb;

  // The bucket holding piece pc: the last b with poff[b] <= pc (poff[0] = 0, non-decreasing).
  uint32_t lo = 0, hi = nb;
  // @sp1-loop: binary search on two scalar bounds, no private array, no call
  while (hi - lo > 1) {
    const uint32_t mid = (lo + hi) >> 1;
    if (poff[mid] <= pc)
      lo = mid;
    else
      hi = mid;
  }
  const uint32_t b = lo;
  const uint32_t start = a.offset[(size_t)w * nb + b] + (pc - poff[b]) * p.piece;
  const uint32_t end = min(start + p.piece, a.hist[(size_t)w * nb + b]);

  const device uint32_t* idx = a.sorted + (size_t)w * p.n;
  const device Affine<F>* points = reinterpret_cast<const device Affine<F>*>(a.points);
  Xyzz<F> acc = Xyzz<F>::inf();
  // Booth sorts flag negative digits in the index (MSM_NEG): add -P.
  const uint32_t imask = p.booth ? ~MSM_NEG : ~0u;
  // @sp1-loop: one affine addition per entry into one by-value Xyzz; add_affine/neg are always_inline (BN254_FN), so no call stays in the loop (risc0 kept it out of line; R17 shape avoided)
  for (uint32_t k = start; k < end; k++) {
    const uint32_t e = idx[k];
    const uint32_t i = e & imask;
    if (i >= p.first) {
      const uint32_t j = i - p.first;
      if (j < p.npoints) {  // guaranteed by the host; keeps a bad call in bounds
        Affine<F> q = points[j];
        if (e & ~imask)
          q = q.neg();
        acc = acc.add_affine(q);
      }
    }
  }
  const size_t out = (size_t)wl * p.max_pieces + pc;
  reinterpret_cast<device Xyzz<F>*>(a.pieces)[out] = acc;
  a.piece_bucket[out] = b;
}

// The kernels themselves stay outside the always_inline region: marked always_inline, their
// linked -O0 bodies differed from their TUs' IR (ir_scan --scan-metallib, lib-O0), while
// everything they call is always_inline from the region above.
#pragma clang attribute pop

template <class F>
[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_buckets(constant MsmArgs& a [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint32_t pc = gid.x;
  const uint32_t wl = gid.y;
  if (wl >= a.p.wcount)
    return;
  const uint32_t w = a.p.w0 + wl;
  if (pc >= a.totals[2 * w + 1] || pc >= a.p.max_pieces)
    return;
  msm_bucket_piece<F>(a, pc, wl);
}

// Item G12: bn254_msm_buckets with thread t summing piece perm[w][t] (the pieces longest first),
// so that a SIMD group's lanes sum pieces of about the same length. Same outputs.
template <class F>
[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_buckets_perm(constant MsmArgs& a [[buffer(0)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  const uint32_t t = gid.x;
  const uint32_t wl = gid.y;
  if (wl >= a.p.wcount)
    return;
  const uint32_t w = a.p.w0 + wl;
  if (t >= a.totals[2 * w + 1] || t >= a.p.max_pieces)
    return;
  const uint32_t pc = a.perm[(size_t)w * a.p.max_pieces + t];
  if (pc >= a.p.max_pieces)
    return;
  msm_bucket_piece<F>(a, pc, wl);
}

template <class F>
[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_segment_reduce(constant MsmArgs& a [[buffer(0)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  constant MsmParams& p = a.p;
  const uint32_t s = gid.x;
  const uint32_t wl = gid.y;
  if (wl >= p.wcount || s >= p.max_segs)
    return;
  const uint32_t w = p.w0 + wl;
  const uint32_t np = min(a.totals[2 * w + 1], p.max_pieces);
  const uint32_t lo = s * p.seg;
  if (lo >= np)
    return;
  const uint32_t hi = min(lo + p.seg, np);
  const device Xyzz<F>* pc = reinterpret_cast<const device Xyzz<F>*>(a.pieces) + (size_t)wl * p.max_pieces;
  const device uint32_t* pb = a.piece_bucket + (size_t)wl * p.max_pieces;

  // Descending over the pieces: running = sum of the pieces seen, total = sum (b_k - b) P_k
  // for the current bucket b. Moving down g buckets adds g * running (msm_mul_var's
  // double-and-add); the last step moves down to bucket 0 (never used: every bucket here is
  // >= 1).
  //
  // SP1: risc0's loop (plus its tail step and msm_mul_var) as one loop with ONE point-addition
  // site: each iteration either decides the next step (no addition) or performs exactly one
  // `x.add(y)` into running, total or the multiple acc. risc0's form, inlined (always_inline),
  // had two msm_mul_var and three add sites: 47 s of cold G2 pipeline compilation and an -O0 IR
  // that ir_scan did not finish within 10 minutes (notes/B2.md). The additions are the same, in
  // the same order (acc.add(acc) is acc.dbl(), see msm_mul_var), so the results are the same
  // Xyzz values.
  const uint32_t len = hi - lo;
  uint32_t bprev = pb[hi - 1];
  Xyzz<F> running = Xyzz<F>::inf();
  Xyzz<F> total = Xyzz<F>::inf();
  Xyzz<F> acc = Xyzz<F>::inf();
  uint32_t t = 0;        // the piece step: piece hi - 1 - t while t < len, the tail at t = len
  uint32_t phase = 0;    // 0 next step, 1 acc = g * running, 2 total += acc, 3 running += piece
  uint32_t g = 0;        // the bucket gap of the multiplication
  int i = 0;             // msm_mul_var's bit
  bool doubled = false;  // msm_mul_var: bit i's doubling is done
  // @sp1-loop: a step machine over three by-value Xyzz with one always_inline add site, so no call stays in the loop
  while (true) {
    if (phase == 0) {
      if (t > len)
        break;
      const uint32_t b = t < len ? pb[hi - 1 - t] : 0u;
      if (b != bprev) {
        g = bprev - b;
        bprev = b;
        acc = running;
        i = 30 - (int)clz(g);
        doubled = false;
        phase = 1;
      } else {
        phase = 3;
      }
      continue;
    }
    if (phase == 1 && i < 0) {
      phase = 2;
      continue;
    }
    if (phase == 1 && doubled && !((g >> i) & 1)) {
      doubled = false;
      i--;
      continue;
    }
    if (phase == 3 && t == len) {
      t++;
      phase = 0;
      continue;
    }
    // The one addition of this iteration: dst = x + y.
    uint32_t dst;  // 0 running, 1 total, 2 acc
    Xyzz<F> x, y;
    if (phase == 1) {
      x = acc;
      y = doubled ? running : acc;
      dst = 2;
      if (doubled)
        i--;
      doubled = !doubled;
    } else if (phase == 2) {
      x = total;
      y = acc;
      dst = 1;
      phase = 3;
    } else {
      x = running;
      y = pc[hi - 1 - t];
      dst = 0;
      t++;
      phase = 0;
    }
    const Xyzz<F> r = x.add(y);
    if (dst == 0)
      running = r;
    else if (dst == 1)
      total = r;
    else
      acc = r;
  }
  reinterpret_cast<device Xyzz<F>*>(a.partial)[(size_t)w * p.max_segs + s] = total;
}


template <class F>
[[max_total_threads_per_threadgroup(64)]]
kernel void bn254_msm_window_reduce(constant MsmArgs& a [[buffer(0)]],
                                    threadgroup Xyzz<F>* tg [[threadgroup(0)]],
                                    uint w [[threadgroup_position_in_grid]],
                                    uint tid [[thread_position_in_threadgroup]],
                                    uint nthr [[threads_per_threadgroup]]) {
  constant MsmParams& p = a.p;
  if (w >= p.nwins)
    return;  // uniform: w is the threadgroup's index
  const uint32_t np = min(a.totals[2 * w + 1], p.max_pieces);
  const uint32_t nsegs = (np + p.seg - 1) / p.seg;
  const device Xyzz<F>* partial = reinterpret_cast<const device Xyzz<F>*>(a.partial);
  // SP1: risc0's strided sum and tree as one loop with ONE point-addition site (cold G2
  // pipeline and -O0 IR size, notes/B2.md). Every thread runs the same number of steps: S
  // strided steps (an index past the partials adds infinity, which leaves acc unchanged, as
  // risc0's loop that skips it) and log2(nthr) tree levels, so the threadgroup barriers are
  // reached in uniform control flow (the M2 rule). Level `stride`: threads below it add
  // tg[tid + stride] (written at the previous level, before the barrier) to tg[tid]; no thread
  // writes an index it or another thread reads in the same level. Same additions in the same
  // order as risc0's, so the same Xyzz sums.
  const uint32_t steps = (nsegs + nthr - 1) / nthr;
  const uint32_t levels = 31 - clz(nthr);  // nthr is a power of two (the host)
  Xyzz<F> acc = Xyzz<F>::inf();
  uint32_t stride = nthr;
  // @sp1-loop: one always_inline add per step on by-value Xyzz; uniform trip count, threadgroup barriers in uniform control flow
  for (uint32_t step = 0; step < steps + levels; step++) {
    const bool tree = step >= steps;
    Xyzz<F> x = acc;
    Xyzz<F> y = Xyzz<F>::inf();
    if (tree) {
      if (step == steps)
        tg[tid] = acc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stride >>= 1;
      if (tid < stride)
        y = tg[tid + stride];
    } else {
      const uint32_t j = tid + step * nthr;
      if (j < nsegs)
        y = partial[(size_t)w * p.max_segs + j];
    }
    const Xyzz<F> r = x.add(y);
    if (!tree || tid < stride) {
      acc = r;
      if (tree)
        tg[tid] = r;
    }
  }
  if (tid == 0)
    reinterpret_cast<device Xyzz<F>*>(a.wsum)[w] = acc;
}
