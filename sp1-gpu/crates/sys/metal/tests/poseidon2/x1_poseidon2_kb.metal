// X1 test kernels: the Poseidon2 KoalaBear-16 permutations of `poseidon2/poseidon2_kb31_16.h` on
// whole states, for the conformance test against Plonky3 and the throughput measurement
// (`tests/metal_poseidon2_kb.rs`). Test library only; the production kernels are in
// `metal/kernels/poseidon2_kb.metal`.
#include <metal_stdlib>

#include "compat.h"
#include "poseidon2/poseidon2_kb31_16.h"

using namespace metal;

// out[16 i ..] = permute(in[16 i ..]) for i < n, one thread per state.
kernel void x1_permute(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                       constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    uint s[p2kb::WIDTH];
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < p2kb::WIDTH; k++) {
        s[k] = in[i * p2kb::WIDTH + k];
    }
    p2kb::permute(s);
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < p2kb::WIDTH; k++) {
        out[i * p2kb::WIDTH + k] = s[k];
    }
}

// The same with four lanes per state (quad::permute), round constants in threadgroup memory as in
// the Merkle kernels. The grid is whole SIMD-groups; quads past n redo state n - 1 and do not store.
kernel void x1_permute_quad(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                            constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]],
                            uint rank [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint rc[p2kb::ROUNDS_F * p2kb::WIDTH];
    // @sp1-loop: copies constants to threadgroup memory; no private array, no call
    for (uint k = rank; k < p2kb::ROUNDS_F * p2kb::WIDTH; k += threads) {
        rc[k] = p2kb::EXT_RC[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const p2kb::quad::ctx<threadgroup const uint*> c{rc, lane & 3u, lane};
    const uint q = i >> 2;
    const uint state = min(q, n - 1);
    uint x[4];
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < 4; k++) {
        x[k] = in[state * p2kb::WIDTH + 4 * c.j + k];
    }
    p2kb::quad::permute(x, c);
    if (q < n) {
#pragma unroll
        // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
        for (uint k = 0; k < 4; k++) {
            out[q * p2kb::WIDTH + 4 * c.j + k] = x[k];
        }
    }
}

// Throughput: each thread permutes its own state `reps` times in registers (one load and one
// store per thread), so the time is the permutation's.
kernel void x1_permute_bench(device uint* io [[buffer(0)]], constant uint& n [[buffer(1)]],
                             constant uint& reps [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) {
        return;
    }
    uint s[p2kb::WIDTH];
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < p2kb::WIDTH; k++) {
        s[k] = io[i * p2kb::WIDTH + k];
    }
    // @sp1-loop: test-only: inlined permute repeated in registers
    for (uint r = 0; r < reps; r++) {
        p2kb::permute(s);
    }
#pragma unroll
    // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
    for (uint k = 0; k < p2kb::WIDTH; k++) {
        io[i * p2kb::WIDTH + k] = s[k];
    }
}
