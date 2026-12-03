// T1 positive control (never shipped): ir_scan.py tier S. An out-of-line function writes its
// by-value aggregate parameter after a call and reads it afterwards (F1 round 1's `pow` shape).
#include <metal_stdlib>
using namespace metal;

struct T1Ext { uint v[4]; };
__attribute__((noinline)) static T1Ext t1_mul(T1Ext a, T1Ext b) {
    T1Ext r;
    for (uint i = 0; i < 4; i++) r.v[i] = a.v[i] * b.v[(i + 1) & 3] + 1u;
    return r;
}
__attribute__((noinline)) static T1Ext t1_pow(T1Ext a, uint e) {
    T1Ext r = {{1u, 0u, 0u, 0u}};
    while (e != 0) {
        if (e & 1u) r = t1_mul(r, a);
        a = t1_mul(a, a);
        e >>= 1;
    }
    return r;
}
kernel void t1_tier_s(device const T1Ext* in [[buffer(0)]], device T1Ext* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = t1_pow(in[i], i + 3u);
}
