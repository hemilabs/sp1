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

// The G1 (FpF) point kernels of the BN254 MSM
// (docs/metal-port/PLAN.md section 6, wave 5, item B2; notes/B2.md): instantiations of the point
// kernel templates of bn254/msm_points.h (copied from risc0 5ac79f1c9; see that header).

#include <metal_stdlib>

#include "bn254/msm_points.h"

using namespace metal;
using namespace bn254;

template [[host_name("bn254_msm_buckets_g1")]] kernel void
bn254_msm_buckets<FpF>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_buckets_perm_g1")]] kernel void
bn254_msm_buckets_perm<FpF>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_segment_reduce_g1")]] kernel void
bn254_msm_segment_reduce<FpF>(constant MsmArgs&, uint2);
template [[host_name("bn254_msm_window_reduce_g1")]] kernel void
bn254_msm_window_reduce<FpF>(constant MsmArgs&, threadgroup Xyzz<FpF>*, uint, uint, uint);
