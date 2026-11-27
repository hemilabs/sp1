// T1 positive control (never shipped): metal_audit.py findings. `@sp1-kernel` lines here are read
// only by test_tools.py (metal_audit.py --sources controls), never by gen_kernel_table.py.
#include <metal_stdlib>
using namespace metal;

struct T1AuditParams { device uint* out; uint n; uint lane; };

// tg: 8,448 uint = 33,792 bytes of static threadgroup memory (> 32 KB).
kernel void t1_audit_tg(constant T1AuditParams& p [[buffer(0)]], uint i [[thread_position_in_grid]],
                        uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint big[8448];
    big[l] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < p.n) p.out[i] = big[(l + 1) % 8448u];
}

// lane: a constant delta of 33, and a lane read from the parameters (unbounded).
kernel void t1_audit_lane(constant T1AuditParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint v = i;
    v += simd_shuffle_down(v, ushort(33));
    v += simd_shuffle(v, ushort(p.lane));
    v += simd_shuffle_xor(v, ushort(p.lane & 31u));
    if (i < p.n) p.out[i] = v;
}

// simd32: an annotated kernel that uses simd_sum without `simd32`, with tg= below its 1 KB.
// @sp1-kernel t1_audit_simd args=ptr,u32,u32 tg=512
kernel void t1_audit_simd(constant T1AuditParams& p [[buffer(0)]], uint i [[thread_position_in_grid]],
                          uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint s[256];
    s[l & 255u] = simd_sum(i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < p.n) p.out[i] = s[(l + 1) & 255u];
}

// sbar: lanes of one SIMD-group exchange through threadgroup memory ordered only by a SIMD-group
// barrier (CUDA's __syncwarp shape; item SB1: wrong on an M2).
kernel void t1_audit_sbar(constant T1AuditParams& p [[buffer(0)]], uint i [[thread_position_in_grid]],
                          uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint s[32];
    s[l & 31u] = i;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (i < p.n) p.out[i] = s[(l + 1) & 31u];
}
