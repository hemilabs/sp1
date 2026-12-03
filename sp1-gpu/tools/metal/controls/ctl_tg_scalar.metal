// T1b normalisation control (never shipped): ir_scan.py --scan-metallib (PLAN E-W2-5). At -O0 the
// TU keeps a static threadgroup array and indexes it with a constant expression,
// `getelementptr inbounds ([1 x i32], ... @slot, i64 0, i64 0)`; the metallib linker scalarises the
// array (`@slot.0`, a plain i32), the shape of `bid_s` / `previous_sum` in jagged_fold_metadata.metal.
// t1_tg_one: one element; norm_inst folds the form, so it must NOT be reported (and must be
// reported with the fold off, which proves the control still produces the linker's form).
// t1_tg_two: two elements, scalarised to `@slot.0` / `@slot.1`; outside the fold, so it MUST still be
// reported at -O0 (the fold is no wider than E-W2-5's form). At -O2 the TU is already scalarised and
// neither is reported.
#include <metal_stdlib>
using namespace metal;

kernel void t1_tg_one(device uint* out [[buffer(0)]], device atomic_uint* ctr [[buffer(1)]],
                      uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint slot[1];
    if (l == 0) slot[0] = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = slot[0] + i;
}

kernel void t1_tg_two(device uint* out [[buffer(0)]], device atomic_uint* ctr [[buffer(1)]],
                      uint i [[thread_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
    threadgroup uint slot[2];
    if (l == 0) {
        slot[0] = atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
        slot[1] = 7u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = slot[0] + slot[1] + i;
}
