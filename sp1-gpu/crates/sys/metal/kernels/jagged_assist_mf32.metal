// The MultiField32-challenger round-finalize kernels of the jagged evaluation proof (wrap)
// (docs/metal-port/PLAN.md section 6, W2 row I4b; E-W1b-7: the MultiField32 instantiation of
// `observe_exts_sample_ext(c0, c1, c2)`). Ported from
// `sys/lib/jagged_assist/branching_program.cu:145-196` interpolateAndObserve<kb31_t, ext,
// MultiField32Challenger> and `sys/include/jagged_assist/bp_cached.cuh`
// bpCachedInterpolateAndObserve<kb31_t, ext, MultiField32Challenger>: one thread on the device
// buffers, as CUDA. Each kernel inlines one BN254 permutation (one duplexing site); they are a TU
// of their own so that the -O0 IR of `jagged_assist.metal` stays scannable. A challenger whose
// shape is not the BN254/KoalaBear one raises FAULT_SHAPE. See `kernels/jagged_assist.metal` for
// the shared design notes.
#include <metal_stdlib>

#include "challenger/challenger.h"
#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "jagged_assist/jagged_assist.h"

using namespace metal;
using namespace sp1chal;
using namespace i4b;

// @sp1-kernel interpolateAndObserve_kernel_multi_field_32 args=ptr,bytes:32:8:ptrs,ptr,u8,ptr,ptr
kernel void interpolateAndObserve_kernel_multi_field_32(
    constant InterpolateParams<MultiField32ChallengerRaw>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0 || threadIdx.y != 0) {
        return;
    }
    const sp1::fault f = SP1_FAULT;
    MultiField32ChallengerDevice c = multi_field32_challenger(p.challenger);
    if (!f.check(c.valid(), sp1::FAULT_SHAPE)) {
        return;
    }
    interpolate_and_observe(p, c);
}

// MultiField32: one thread on the device buffers (CUDA's path).
// @sp1-kernel bp_cached_interpolate_kernel_multi_field_32 args=ptr,i32,bytes:32:8:ptrs,ptr,bytes:24:4,i32,ptr,ptr
SP1_LAUNCH_BOUNDS(32)
kernel void bp_cached_interpolate_kernel_multi_field_32(
    constant BpInterpolateParams<MultiField32ChallengerRaw>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS) {
    if (blockIdx.x != 0 || sp1_thread_rank != 0) {
        return;
    }
    const sp1::fault f = SP1_FAULT;
    MultiField32ChallengerDevice c = multi_field32_challenger(p.challenger);
    if (!f.check(c.valid(), sp1::FAULT_SHAPE)) {
        return;
    }
    ext_t y_0 = ext_t::zero();
    ext_t y_half = ext_t::zero();
    // @sp1-loop: serial sum of the partials; by-value accumulators, no call
    for (int i = 0; i < p.num_partials; i++) {
        y_0 += p.partials[i];
        y_half += p.partials[p.num_partials + i];
    }
    const ext_t y_1 = p.claim[0] - y_0;
    p.sum_values[3 * p.round_num + 0] = y_0;
    p.sum_values[3 * p.round_num + 1] = y_half;
    p.sum_values[3 * p.round_num + 2] = y_1;
    const Quad q = round_poly(y_0, y_half, y_1);
    const ext_t alpha = c.observe_exts_sample_ext(q.c0, q.c1, q.c2);
    p.rho[p.d.N - 1 - p.round_num] = alpha;
    p.claim[0] = eval_quad(q, alpha);
}
