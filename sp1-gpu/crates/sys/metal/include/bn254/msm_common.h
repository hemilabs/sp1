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

// SP1 Metal port (docs/metal-port/PLAN.md section 6, wave 5, item B2; notes/B2.md): copied from
// risc0 groth16-sys/kernels/metal/msm_common.h at risc0 5ac79f1c9 (the code zk-miner main ships),
// with these changes for SP1:
// - `MsmParams::_pad` is `mont`: the input scalars are Montgomery-form Fr (gnark's fr.Element,
//   what SP1's Groth16 hooks pass) and the count pass converts them (risc0's are canonical).
// - Every kernel takes one `constant MsmArgs& [[buffer(0)]]` (PLAN 3.3): the parameters followed by
//   every buffer as a device pointer (gpuAddress), instead of risc0's per-kernel buffer indices.
// - The helpers are BN254_FN (always_inline, internal_linkage; PLAN 4.3/4.4); the digit helpers
//   read the scalar words through constant-shaped expressions only (no private array).
//
// Shared definitions of the MSM kernels (groth16_msm.metal, groth16_msm_window.metal). The host
// mirror is `MsmParams` / the argument list in src/metal/msm.rs (same field order).
#pragma once

#include <metal_stdlib>

#include "bn254.h"

// One parameter block for every MSM dispatch (64 bytes).
struct MsmParams {
  uint32_t n;          // scalars sorted
  uint32_t wbits;      // window width c (1..17)
  uint32_t nwins;      // windows of the sort
  uint32_t nbuckets;   // buckets per window (bucket 0 is never used)
  uint32_t piece;      // T: at most T points are summed by one bucket thread (a "piece")
  uint32_t max_pieces; // per-window stride of the piece arrays (bound on pieces per window)
  uint32_t seg;        // S: pieces per segment_reduce thread
  uint32_t max_segs;   // per-window stride of the partial array (ceil(max_pieces / S))
  uint32_t first;      // scalar i uses point i - first; scalars below `first` are skipped
  uint32_t npoints;    // points available (n - first <= npoints, checked on the host)
  uint32_t w0;         // first window of this window group (buckets / segment_reduce / scatter)
  uint32_t wcount;     // windows in this group (scatter: 0 = all)
  uint32_t booth;      // 1: signed (Booth) digits, msm_digit_booth (risc0 item G9)
  uint32_t lenperm;    // 1: bucket threads take the pieces in length order (risc0 item G12)
  uint32_t tr;         // risc0 item G15: `canon` holds the canonical scalars transposed (word k of
                       // scalar i at k * n + i); 0 = row-major
  uint32_t mont;       // SP1: `scalars` are Montgomery Fr; the count pass writes canonical
                       // copies to `canon`, which the scatter then reads
};

// The argument block of every MSM kernel: the parameters, then every buffer (PLAN 3.3). A kernel
// reads only the buffers its comment names; the host binds valid buffers to all of them.
struct MsmArgs {
  MsmParams p;
  device const uint32_t* scalars;  // uint[n * 8], row-major (Montgomery when p.mont)
  device uint32_t* canon;          // uint[n * 8]: canonical scalars (transposed when p.tr)
  device uint32_t* hist;           // uint[nwins * nbuckets]
  device uint32_t* offset;         // uint[nwins * nbuckets]
  device uint32_t* piece_off;      // uint[nwins * nbuckets]
  device uint32_t* totals;         // uint[nwins * 2]
  device uint32_t* sorted;         // uint[nwins * n]
  device uint32_t* lhist;          // uint[nwins * MSM_LEN_BINS]
  device uint32_t* perm;           // uint[nwins * max_pieces]
  device const uint32_t* points;   // Affine<F>[npoints]
  device uint32_t* pieces;         // Xyzz<F>[wcount * max_pieces]
  device uint32_t* piece_bucket;   // uint[wcount * max_pieces]
  device uint32_t* partial;        // Xyzz<F>[nwins * max_segs]
  device uint32_t* wsum;           // Xyzz<F>[nwins]
};

// Sorted entries of a Booth sort carry the digit's sign in the top bit of the scalar index.
constant uint32_t MSM_NEG = 0x80000000u;

// Item G12 length order: piece lengths fall in MSM_LEN_BINS bins (min(length, bins - 1)).
constant uint32_t MSM_LEN_BINS = 1024;

// The c-bit digit of window w of a canonical little-endian 256-bit scalar (8 x u32, word k at
// s[k * stride]: 1 row-major, n transposed). Bits above 255 read as zero; the windows may
// straddle a limb boundary.
BN254_FN uint32_t msm_digit(const device uint32_t* s, uint32_t w, uint32_t c, uint32_t stride) {
  const uint32_t bit = w * c;
  const uint32_t lo = bit >> 5;
  const uint32_t sh = bit & 31;
  if (lo >= 8)
    return 0;
  uint32_t v = s[(size_t)lo * stride] >> sh;
  if (sh + c > 32 && lo + 1 < 8)
    v |= s[(size_t)(lo + 1) * stride] << (32 - sh);
  return v & ((1u << c) - 1);
}

// `nb` (<= 32) bits of a little-endian 256-bit scalar from bit `bit`; bits above 255 read 0.
BN254_FN uint32_t msm_bits(const device uint32_t* s, uint32_t bit, uint32_t nb, uint32_t stride) {
  const uint32_t lo = bit >> 5;
  const uint32_t sh = bit & 31;
  if (lo >= 8)
    return 0;
  uint32_t v = s[(size_t)lo * stride] >> sh;
  if (sh + nb > 32 && lo + 1 < 8)
    v |= s[(size_t)(lo + 1) * stride] << (32 - sh);
  return nb >= 32 ? v : v & ((1u << nb) - 1);
}

// The signed (Booth) c-bit digit of window w (risc0 item G9), c <= 17:
//   d_w = sum_{i<c} b_{wc+i} 2^i + b_{wc-1} - b_{wc+c-1} 2^c, with b_{-1} = 0,
// in [-2^(c-1), 2^(c-1)]. sum_{w<W} d_w 2^(wc) = s whenever s < 2^(Wc - 1) (the host picks W).
// Returns |d| and sets `neg` for d < 0.
BN254_FN uint32_t msm_digit_booth(const device uint32_t* s, uint32_t w, uint32_t c,
                                  thread bool& neg, uint32_t stride) {
  // The c + 1 bits from bit wc - 1 (for w = 0, bits 0..c-1 shifted up, bit -1 = 0).
  const uint32_t v =
      w == 0 ? (msm_bits(s, 0, c, stride) << 1) : msm_bits(s, w * c - 1, c + 1, stride);
  const uint32_t mag = (v >> 1) + (v & 1);
  const bool top = ((v >> c) & 1) != 0;
  neg = top && mag != (1u << c);
  // d = mag - top 2^c: for top, |d| = 2^c - mag (0 when mag = 2^c, i.e. all ones: d = 0).
  return top ? (1u << c) - mag : mag;
}

// The digit of window w in the sort's mode.
BN254_FN uint32_t msm_digit_of(constant MsmParams& p, const device uint32_t* s, uint32_t w,
                               thread bool& neg, uint32_t stride) {
  neg = false;
  return p.booth ? msm_digit_booth(s, w, p.wbits, neg, stride) : msm_digit(s, w, p.wbits, stride);
}
