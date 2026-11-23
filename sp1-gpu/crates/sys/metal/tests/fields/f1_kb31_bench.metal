// F1 throughput kernels (G-PERF record, not a gate): chained multiplies, one chain per thread.
// out[i] = a[i] * b[i]^R. `f1_bench_kb_mul_u64` is the 64-bit-multiply Montgomery product
// (Plonky3's `monty_reduce`, CUDA's portable path) for comparison with kb31.h's 32-bit one
// (PLAN 4.3: 64-bit multiplies only where measured faster).
#include <metal_stdlib>

#include "fields/kb31_ext.h"

using namespace metal;

constant uint F1_BENCH_KB_ROUNDS = 4096;
constant uint F1_BENCH_EXT_ROUNDS = 1024;

static inline __attribute__((always_inline)) uint f1_mul_u64(uint a, uint b) {
    const ulong x = ulong(a) * ulong(b);
    const ulong t = (x * ulong(kb31_t::MONTY_MU)) & 0xfffffffful;
    const ulong u = t * ulong(kb31_t::MOD);
    const uint hi = uint((x - u) >> 32);
    return x < u ? hi + kb31_t::MOD : hi;
}

kernel void f1_bench_kb_mul(device const kb31_t* a [[buffer(0)]], device const kb31_t* b [[buffer(1)]],
                            device kb31_t* out [[buffer(2)]], constant uint& n [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    kb31_t x = a[i];
    const kb31_t y = b[i];
    for (uint k = 0; k < F1_BENCH_KB_ROUNDS; k++) {
        x *= y;
    }
    out[i] = x;
}

kernel void f1_bench_kb_mul_u64(device const kb31_t* a [[buffer(0)]],
                                device const kb31_t* b [[buffer(1)]], device kb31_t* out [[buffer(2)]],
                                constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    uint x = a[i].val;
    const uint y = b[i].val;
    for (uint k = 0; k < F1_BENCH_KB_ROUNDS; k++) {
        x = f1_mul_u64(x, y);
    }
    out[i] = kb31_t(x);
}

kernel void f1_bench_ext_mul(device const kb31_extension_t* a [[buffer(0)]],
                             device const kb31_extension_t* b [[buffer(1)]],
                             device kb31_extension_t* out [[buffer(2)]], constant uint& n [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    kb31_extension_t x = a[i];
    const kb31_extension_t y = b[i];
    for (uint k = 0; k < F1_BENCH_EXT_ROUNDS; k++) {
        x *= y;
    }
    out[i] = x;
}
