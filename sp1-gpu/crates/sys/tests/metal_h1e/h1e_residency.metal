// H1e test kernels (docs/metal-port/PLAN.md section 3.3): the critic's struct-pointer probe
// (scratch/sp1/P0/critic/probes/p.metal, k_struct and k_table). Every buffer a kernel touches is
// reached only through a device pointer stored in a struct, never bound to the encoder, so the
// results are right only if the buffers are resident through the residency layer.
#include <metal_stdlib>
using namespace metal;

// Pointers in the kernel's parameter struct (bound with setBytes).
struct Params {
    device const uint* a;
    device const uint* b;
    device uint* out;
    uint n;
};

// out[i] = a[i] + 3 * b[i].
kernel void h1e_struct(constant Params& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        p.out[i] = p.a[i] + p.b[i] * 3u;
    }
}

// A pointer table in device memory (PLAN 3.3's PtrBox form).
struct PtrBox {
    device uint* p;
};
struct TParams {
    device const PtrBox* tbl;
    device uint* out;
    uint n;
};

// out[i] = tbl[i & 3].p[i] ^ 0x5a.
kernel void h1e_table(constant TParams& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) {
        p.out[i] = p.tbl[i & 3].p[i] ^ 0x5au;
    }
}
