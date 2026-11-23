// T1 positive control (never shipped): ir_scan.py tier I and metal_audit.py i128. `__int128` crashes
// the AGX compiler service at pipeline creation (PLAN 4.6); never create a pipeline from it.
#include <metal_stdlib>
using namespace metal;

kernel void t1_i128(device const ulong* a [[buffer(0)]], device ulong* out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    unsigned __int128 p = (unsigned __int128)a[2 * i] * (unsigned __int128)a[2 * i + 1];
    out[i] = (ulong)(p >> 64);
}
