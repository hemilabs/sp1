// Build smoke kernel of the Metal backend (docs/metal-port/PLAN.md, item H0).
//
// The library needs at least one kernel. This kernel lets a test check that the embedded
// `sp1_gpu.metallib` loads, builds a pipeline and runs. No getter maps to it.
#include <metal_stdlib>
using namespace metal;

// out[i] = i * 2654435761 + seed (mod 2^32), for i < n.
kernel void sp1_h0_smoke(device uint* out [[buffer(0)]],
                         constant uint& n [[buffer(1)]],
                         constant uint& seed [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < n) {
        out[i] = i * 2654435761u + seed;
    }
}
