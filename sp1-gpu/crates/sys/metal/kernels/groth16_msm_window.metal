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

// The window sums of the BN254 MSM (docs/metal-port/PLAN.md section 6, wave 5, item B2;
// notes/B2.md). Copied from risc0 groth16-sys/kernels/metal/msm_window.metal at risc0 5ac79f1c9
// (items G6/G12), `_g1w` / `_g2w` only (here `_g1` = FpF, `_g2` = Fp2L), with one
// `constant MsmArgs& [[buffer(0)]]` (msm_common.h). risc0 compiles this TU with every function
// always_inline (its G12 R17 finding: wrong G2 window sums with out-of-line point additions in
// these loops); SP1's bn254 headers are always_inline by default (B0), so no pragma is needed.
//
// bn254_msm_window_reduce_{g1,g2}  partial, totals -> wsum (wsum[w] = sum of window w's
//   segment partials). One threadgroup per window, a power-of-two width,
//   threadgroup(0) Xyzz<F>[width]: a tree with threadgroup_barrier(mem_threadgroup) in uniform
//   control flow between the levels (the M2 rule, risc0 f402661b0).

#include <metal_stdlib>

#include "bn254/bn254.h"
#include "bn254/bn254_fast.h"
#include "bn254/msm_common.h"

using namespace metal;
using namespace bn254;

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
  Xyzz<F> acc = Xyzz<F>::inf();
  // @sp1-loop: strided sum into one by-value Xyzz; add is always_inline, so no call stays in the loop
  for (uint32_t j = tid; j < nsegs; j += nthr)
    acc = acc.add(partial[(size_t)w * p.max_segs + j]);
  tg[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // @sp1-loop: tree levels; threadgroup Xyzz reads and writes with a threadgroup barrier per level in uniform control flow, add always_inline
  for (uint32_t stride = nthr >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const Xyzz<F> x = tg[tid];
      const Xyzz<F> y = tg[tid + stride];
      tg[tid] = x.add(y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0)
    reinterpret_cast<device Xyzz<F>*>(a.wsum)[w] = tg[0];
}

template [[host_name("bn254_msm_window_reduce_g1")]] kernel void
bn254_msm_window_reduce<FpF>(constant MsmArgs&, threadgroup Xyzz<FpF>*, uint, uint, uint);
template [[host_name("bn254_msm_window_reduce_g2")]] kernel void
bn254_msm_window_reduce<Fp2L>(constant MsmArgs&, threadgroup Xyzz<Fp2L>*, uint, uint, uint);
