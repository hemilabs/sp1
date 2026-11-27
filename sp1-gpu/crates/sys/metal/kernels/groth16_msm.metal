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

// The BN254 G1/G2 MSM of the Metal Groth16 prover (docs/metal-port/PLAN.md section 6, wave 5,
// item B2; notes/B2.md). Host side: src/metal/msm.rs.
//
// Copied from risc0's tuned Metal MSM at risc0 5ac79f1c9 (the code zk-miner main ships):
// groth16-sys/kernels/metal/msm_sort.metal (the digit sort, items G6/G9/G12/G15) and
// msm_reduce.metal (bucket pieces and segment reduction, items G6/G9/G12). Only the tuned
// configuration is kept: the point kernels over bn254_fast.h's FpF (G1) and Fp2L (G2) (risc0's
// `_g1w` / `_g2w`, item G9), Booth digits (G9), the length order (`_perm`, G12) and the
// transposed scatter (G15); risc0's G6 `_g1` / `_g2` revert kernels are not ported. The window
// reduction is in groth16_msm_window.metal. Changes for SP1 (none changes a result):
// - Kernel names carry the prefix `bn254_msm_`; `_g1` is FpF and `_g2` is Fp2L.
// - One `constant MsmArgs& [[buffer(0)]]` per kernel (PLAN 3.3, msm_common.h).
// - Montgomery input scalars (`MsmParams::mont`, gnark's fr.Element): bn254_msm_hist_count
//   converts each scalar once (Fr::from_mont) and writes the canonical words to `canon`,
//   row-major or transposed, which bn254_msm_scatter then reads. risc0 takes canonical scalars.
// - The point additions are always_inline (BN254_OUTLINE's default, B0): risc0 kept the bucket
//   and segment kernels' additions out of line; inlined, no loop of this file calls a function
//   (no R17 call-in-loop shape; risc0 G12's measured cost of inlining was 8 %, notes/B2.md).
// - The 8-word scalar copies are written out (SP1_UNROLL8) instead of `for` loops.
//
// Scalars are little-endian 256-bit integers (8 x u32). Points are affine, Montgomery form,
// (0, 0) = infinity (bn254.h); bucket and window sums are Xyzz. No threadgroup memory except in
// bn254_msm_window_scan, ordered by threadgroup_barrier(mem_threadgroup) in uniform control flow
// (the M2 rule, risc0 f402661b0); no SIMD-group function.
//
// Kernels (MsmArgs buffers read -> written; grids in threads):
// bn254_msm_clear         -> hist = 0. Grid: nwins * nbuckets.
// bn254_msm_hist_count    scalars -> hist (atomic counts of nonzero digits), canon (when mont or
//                         tr). Grid: n.
// bn254_msm_window_scan   hist (counts) -> hist (bucket starts, the scatter cursors), offset
//                         (bucket starts), piece_off (first piece of each bucket), totals
//                         ({entries, pieces} per window). One threadgroup per window, any width
//                         <= 1024, threadgroup(0) uint[2 * width].
// bn254_msm_scatter       scalars or canon, hist (cursors; bucket ends afterwards) -> sorted
//                         (sorted[w * n + pos] = i | sign). Grid: n. Windows [w0, w0 + wcount)
//                         when wcount != 0 (G15: one window per dispatch for dense scalars).
// bn254_msm_len_clear     -> lhist = 0. Grid: nwins * MSM_LEN_BINS.
// bn254_msm_len_count     offset, hist -> lhist (piece lengths per bin). Grid: (nbuckets, nwins).
// bn254_msm_len_scan      lhist -> lhist (exclusive starts, longest bin first). Grid: nwins.
// bn254_msm_len_scatter   offset, hist, piece_off, lhist (cursors) -> perm. Grid: (nbuckets, nwins).
// bn254_msm_buckets_{g1,g2}       points, sorted, offset, hist, piece_off, totals -> pieces,
//                         piece_bucket (piece p of window w0 + wl at wl * max_pieces + p).
//                         Grid: (max pieces at n, wcount).
// bn254_msm_buckets_perm_{g1,g2}  the same, thread t sums piece perm[w][t] (G12).
// bn254_msm_segment_reduce_{g1,g2} pieces, piece_bucket, totals -> partial. Grid: (max segs, wcount).
//
// The orders inside a bucket (scatter) and inside a length bin (len_scatter) depend on atomics;
// every piece is still summed by one thread in entry order of a fixed set and the bucket of
// each entry is fixed, so the group elements are the same; the Xyzz representatives of a bucket
// sum can differ between runs (G-DET compares affine results, notes/B2.md).

#include <metal_stdlib>

#include "bn254/bn254.h"
#include "bn254/bn254_fast.h"
#include "bn254/msm_common.h"

using namespace metal;
using namespace bn254;

[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_clear(constant MsmArgs& a [[buffer(0)]],
                            uint gid [[thread_position_in_grid]]) {
  if (gid >= a.p.nwins * a.p.nbuckets)
    return;
  a.hist[gid] = 0;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_hist_count(constant MsmArgs& a [[buffer(0)]],
                                 uint gid [[thread_position_in_grid]]) {
  constant MsmParams& p = a.p;
  if (gid >= p.n)
    return;
  const device uint32_t* src = a.scalars + (size_t)gid * 8;
  const device uint32_t* s = src;
  uint32_t stride = 1;
  if (p.mont || p.tr) {
    // SP1: the canonical scalar (from Montgomery form when p.mont); risc0 G15: transposed when
    // p.tr. The digits below are read back from the copy this thread just wrote.
    const Fr v = Fr::from_limbs(src);
    const Fr c = p.mont ? v.from_mont() : v;
    stride = p.tr ? p.n : 1u;
    device uint32_t* dst = p.tr ? a.canon + gid : a.canon + (size_t)gid * 8;
    SP1_UNROLL8(k, { {dst[(size_t)k * stride] = c.l[k];} })
    s = dst;
  }
  device atomic_uint* hist = reinterpret_cast<device atomic_uint*>(a.hist);
  // @sp1-loop: one iteration per window; scalar digit arithmetic and an atomic counter, no private array, no call
  for (uint32_t w = 0; w < p.nwins; w++) {
    bool neg = false;
    const uint32_t d = msm_digit_of(p, s, w, neg, stride);
    if (d)
      atomic_fetch_add_explicit(&hist[w * p.nbuckets + d], 1u, memory_order_relaxed);
  }
}

[[max_total_threads_per_threadgroup(1024)]]
kernel void bn254_msm_window_scan(constant MsmArgs& a [[buffer(0)]],
                                  threadgroup uint32_t* tg [[threadgroup(0)]],
                                  uint w [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint nthr [[threads_per_threadgroup]]) {
  constant MsmParams& p = a.p;
  if (w >= p.nwins)
    return;  // uniform: w is the threadgroup's index
  const uint32_t nb = p.nbuckets;
  const uint32_t T = p.piece;
  const uint32_t chunk = (nb + nthr - 1) / nthr;
  const uint32_t lo = min(tid * chunk, nb);
  const uint32_t hi = min(lo + chunk, nb);
  device uint32_t* h = a.hist + (size_t)w * nb;
  device uint32_t* off = a.offset + (size_t)w * nb;
  device uint32_t* poff = a.piece_off + (size_t)w * nb;
  threadgroup uint32_t* tg_cnt = tg;
  threadgroup uint32_t* tg_pcs = tg + nthr;

  // 1. This thread's chunk totals.
  uint32_t cnt = 0, pcs = 0;
  // @sp1-loop: scalar sums over this thread's buckets, no private array, no call
  for (uint32_t b = lo; b < hi; b++) {
    const uint32_t c = h[b];
    cnt += c;
    pcs += (c + T - 1) / T;
  }
  tg_cnt[tid] = cnt;
  tg_pcs[tid] = pcs;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Exclusive scan over the threads (one thread; at most 1024 entries).
  if (tid == 0) {
    uint32_t sa = 0, sq = 0;
    // @sp1-loop: one thread scans threadgroup words with scalar accumulators, no private array, no call
    for (uint32_t t = 0; t < nthr; t++) {
      const uint32_t c = tg_cnt[t], k = tg_pcs[t];
      tg_cnt[t] = sa;
      tg_pcs[t] = sq;
      sa += c;
      sq += k;
    }
    a.totals[2 * w] = sa;
    a.totals[2 * w + 1] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Rewrite the chunk: bucket starts (also the scatter cursors) and first pieces.
  uint32_t ca = tg_cnt[tid], cq = tg_pcs[tid];
  // @sp1-loop: scalar running sums written to device memory, no private array, no call
  for (uint32_t b = lo; b < hi; b++) {
    const uint32_t c = h[b];
    off[b] = ca;
    h[b] = ca;
    poff[b] = cq;
    ca += c;
    cq += (c + T - 1) / T;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_scatter(constant MsmArgs& a [[buffer(0)]],
                              uint gid [[thread_position_in_grid]]) {
  constant MsmParams& p = a.p;
  if (gid >= p.n)
    return;
  // The canonical copy (SP1 mont, risc0 G15 tr) or the caller's canonical scalars.
  const bool copy = p.mont || p.tr;
  const uint32_t stride = p.tr ? p.n : 1u;
  const device uint32_t* s = copy ? (p.tr ? a.canon + gid : a.canon + (size_t)gid * 8)
                                  : a.scalars + (size_t)gid * 8;
  const uint32_t wend = p.wcount ? min(p.w0 + p.wcount, p.nwins) : p.nwins;
  device atomic_uint* hist = reinterpret_cast<device atomic_uint*>(a.hist);
  // @sp1-loop: one iteration per window; scalar digit arithmetic, an atomic cursor and a device store, no private array, no call
  for (uint32_t w = p.w0; w < wend; w++) {
    bool neg = false;
    const uint32_t d = msm_digit_of(p, s, w, neg, stride);
    if (d) {
      const uint32_t pos =
          atomic_fetch_add_explicit(&hist[w * p.nbuckets + d], 1u, memory_order_relaxed);
      a.sorted[(size_t)w * p.n + pos] = gid | (neg ? MSM_NEG : 0u);
    }
  }
}

// Item G12 length order (see the header comment).
[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_len_clear(constant MsmArgs& a [[buffer(0)]],
                                uint gid [[thread_position_in_grid]]) {
  if (gid >= a.p.nwins * MSM_LEN_BINS)
    return;
  a.lhist[gid] = 0;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_len_count(constant MsmArgs& a [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
  constant MsmParams& p = a.p;
  const uint32_t b = gid.x;
  const uint32_t w = gid.y;
  if (b >= p.nbuckets || w >= p.nwins)
    return;
  const size_t at = (size_t)w * p.nbuckets + b;
  const uint32_t c = a.hist[at] - a.offset[at];
  if (c == 0)
    return;
  const uint32_t T = p.piece;
  device atomic_uint* lh = reinterpret_cast<device atomic_uint*>(a.lhist) + (size_t)w * MSM_LEN_BINS;
  if (c / T)
    atomic_fetch_add_explicit(&lh[min(T, MSM_LEN_BINS - 1)], c / T, memory_order_relaxed);
  if (c % T)
    atomic_fetch_add_explicit(&lh[min(c % T, MSM_LEN_BINS - 1)], 1u, memory_order_relaxed);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_len_scan(constant MsmArgs& a [[buffer(0)]],
                               uint w [[thread_position_in_grid]]) {
  if (w >= a.p.nwins)
    return;
  device uint32_t* lh = a.lhist + (size_t)w * MSM_LEN_BINS;
  uint32_t acc = 0;
  // @sp1-loop: scalar running sum over the window's bins (longest first), no private array, no call
  for (uint32_t k = MSM_LEN_BINS; k-- > 0;) {
    const uint32_t c = lh[k];
    lh[k] = acc;
    acc += c;
  }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void bn254_msm_len_scatter(constant MsmArgs& a [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  constant MsmParams& p = a.p;
  const uint32_t b = gid.x;
  const uint32_t w = gid.y;
  if (b >= p.nbuckets || w >= p.nwins)
    return;
  const size_t at = (size_t)w * p.nbuckets + b;
  const uint32_t c = a.hist[at] - a.offset[at];
  const uint32_t T = p.piece;
  device atomic_uint* lh = reinterpret_cast<device atomic_uint*>(a.lhist) + (size_t)w * MSM_LEN_BINS;
  device uint32_t* pw = a.perm + (size_t)w * p.max_pieces;
  uint32_t pc = a.piece_off[at];
  // @sp1-loop: one iteration per piece of the bucket; scalar lengths, an atomic cursor and a device store, no private array, no call
  for (uint32_t done = 0; done < c; done += T, pc++) {
    const uint32_t len = min(T, c - done);
    const uint32_t pos =
        atomic_fetch_add_explicit(&lh[min(len, MSM_LEN_BINS - 1)], 1u, memory_order_relaxed);
    if (pos < p.max_pieces)  // the pieces of a window fit (host bound); keeps a bad call in bounds
      pw[pos] = pc;
  }
}

// k * p for any 32-bit k, double-and-add from the top set bit (cheap for small k, unlike
// Xyzz::mul_small, which always runs 32 rounds).
template <class F> BN254_FN Xyzz<F> msm_mul_var(Xyzz<F> pt, uint32_t k) {
  if (k == 0)
    return Xyzz<F>::inf();
  const int top = 31 - (int)clz(k);
  Xyzz<F> acc = pt;
  // @sp1-loop: double-and-add on one by-value Xyzz; dbl/add are always_inline (BN254_OUTLINE default), so no call stays in the loop
  for (int i = top - 1; i >= 0; i--) {
    acc = acc.dbl();
    if ((k >> i) & 1)
      acc = acc.add(pt);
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
  // for the current bucket b. Moving down g buckets adds g * running.
  uint32_t bprev = pb[hi - 1];
  Xyzz<F> running = pc[hi - 1];
  Xyzz<F> total = Xyzz<F>::inf();
  // @sp1-loop: running sums on two by-value Xyzz; add/dbl/msm_mul_var are always_inline, so no call stays in the loop
  for (uint32_t k = hi - 1; k-- > lo;) {
    const uint32_t b = pb[k];
    if (b != bprev) {
      const uint32_t g = bprev - b;
      total = total.add(g == 1 ? running : msm_mul_var(running, g));
      bprev = b;
    }
    running = running.add(pc[k]);
  }
  total = total.add(msm_mul_var(running, bprev));
  reinterpret_cast<device Xyzz<F>*>(a.partial)[(size_t)w * p.max_segs + s] = total;
}

// Explicit instantiations: `_g1` = FpF, `_g2` = Fp2L (risc0's `_g1w` / `_g2w`).
template [[host_name("bn254_msm_buckets_g1")]] kernel void
bn254_msm_buckets<FpF>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_buckets_g2")]] kernel void
bn254_msm_buckets<Fp2L>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_buckets_perm_g1")]] kernel void
bn254_msm_buckets_perm<FpF>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_buckets_perm_g2")]] kernel void
bn254_msm_buckets_perm<Fp2L>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_segment_reduce_g1")]] kernel void
bn254_msm_segment_reduce<FpF>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_segment_reduce_g2")]] kernel void
bn254_msm_segment_reduce<Fp2L>(constant MsmArgs&, uint2);
