// T1 positive control (never shipped): ir_scan.py tier P (R18's deterministic miscompile shape).
// An outlined helper builds a private 4x4 matrix from two 32-byte table-row loads and reads it in
// a loop.
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline)) static uint t1_rows(device const ulong4* tab, uint b, uint n, uint x) {
    const ulong4 rb = tab[b];
    const ulong4 rn = tab[n];
    uint m[4][4] = {{uint(rb.x), uint(rb.x >> 32), uint(rb.y), uint(rb.y >> 32)},
                    {uint(rb.z), uint(rb.z >> 32), uint(rb.w), uint(rb.w >> 32)},
                    {uint(rn.x), uint(rn.x >> 32), uint(rn.y), uint(rn.y >> 32)},
                    {uint(rn.z), uint(rn.z >> 32), uint(rn.w), uint(rn.w >> 32)}};
    uint acc = 0;
    for (uint j = 0; j < 4; j++) acc = acc * 31u + m[j][x & 3u] + m[x & 3u][j];
    return acc;
}
kernel void t1_tier_p(device const ulong4* tab [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) out[i] = t1_rows(tab, i % 7u, (i * 3u) % 7u, i);
}
