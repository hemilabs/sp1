// T1 positive control (never shipped): risc0's R17 reproducer (tools/metal_audit run_stress.sh
// `control repro`, risc0 zkp tests_r17.rs R17_REPRO), as a library kernel. ir_scan.py must report
// tier A in t1_r17_repro; on the GPU the last element reads back its initial value (77), which
// tests/metal_stress.rs reports. t1_r17_index_init initialises the array with an index loop and is
// correct (risc0's CONTROL variant).
#include <metal_stdlib>
using namespace metal;

__attribute__((noinline)) static void t1_put(device uint* row, uint col, uint v) { row[col] = v; }
struct T1Elem { uint v; T1Elem() : v(77u) {} };
struct T1ElemI { uint v; };
struct T1A3 { T1Elem e[3]; };
struct T1A3I { T1ElemI e[3]; T1A3I() { for (uint i = 0; i < 3; i++) e[i].v = 77u; } };

template <typename A>
static inline void t1_r17_body(device uint* scratch, device uint* out, constant uint4& prm, uint gid) {
    if (gid >= prm.x) return;
    device uint* row = scratch + gid * prm.z;
    A x;
#pragma nounroll
    for (uint i = 0; i < 3; i++) {
        uint v = (gid + i + 1) * 2654435761u;
        t1_put(row, i, v);
        x.e[i].v = v;
    }
    uint code = 0;
    for (uint i = 0; i < 3; i++)
        if (x.e[i].v != (gid + i + 1) * 2654435761u) code |= (1u << i);
    out[gid] = code;
}

kernel void t1_r17_repro(device uint* scratch [[buffer(0)]], device uint* out [[buffer(1)]],
                         constant uint4& prm [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    t1_r17_body<T1A3>(scratch, out, prm, gid);
}

kernel void t1_r17_index_init(device uint* scratch [[buffer(0)]], device uint* out [[buffer(1)]],
                              constant uint4& prm [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    t1_r17_body<T1A3I>(scratch, out, prm, gid);
}

// The stress harness's own positive control (tests/metal_stress.rs `control race`): each thread
// takes a ticket from one atomic counter; the ticket order depends on GPU scheduling, so repeated
// runs differ. The stress driver must report k > 0 for it, or it cannot see a nondeterministic kernel.
kernel void t1_ticket_race(device atomic_uint* counter [[buffer(0)]], device uint* out [[buffer(1)]],
                           constant uint4& prm [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.x) return;
    out[gid] = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
}
