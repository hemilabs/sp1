// T1 positive control (never shipped): ir_scan.py --scan-metallib. ctl_xtu_a.metal and
// ctl_xtu_b.metal define the same external-linkage (linkonce_odr) helper with different bodies.
// The metallib linker keeps the first .air's copy, so t1_xtu_b's module runs ctl_xtu_a's body (R17b).
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline)) inline uint t1_xtu_helper(uint x) { return x * 5u + 5u; }

kernel void t1_xtu_b(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = t1_xtu_helper(i) ^ (i >> 3);
}
