// Poseidon2 KoalaBear-16 Merkle tree kernels of the Metal backend (docs/metal-port/PLAN.md
// section 6, item X1): leaf hashing, layer compression, opening paths and openings.
//
// Ported from `lib/merkle_tree/merkle_tree.cu`, the kernels the KoalaBear getters return on CUDA
// and HIP by default (the "fast" kernels). The permutation is
// `metal/include/poseidon2/poseidon2_kb31_16.h`.
//
// | getter | CUDA kernel (merkle_tree.cu) |
// |---|---|
// | leaf_hash_merkle_tree_koala_bear_16_kernel | leafHashKbFast, :97-131 |
// | compress_merkle_tree_koala_bear_16_kernel | compressKbFast, :133-154 |
// | compress_small_layer_merkle_tree_koala_bear_16_kernel | compressKbQuad, :156-183 |
// | compress_batched_small_merkle_tree_koala_bear_16_kernel | compressBatchedKbQuad, :185-207 |
// | compress_batched_merkle_tree_koala_bear_16_kernel | compressBatched<KoalaBear>, :635-654 |
// | recompute_bottom_paths_merkle_tree_koala_bear_16_kernel | recomputeBottomPathsKbFast, :209-280 |
// | compute_paths_merkle_tree_koala_bear_16_kernel | computePaths<KoalaBear>, :688-716 |
// | compute_openings_merkle_tree_koala_bear_16_kernel | computeOpenings<KoalaBear>, :826-851 |
// | compute_paths_merkle_tree_bn254_kernel | computePaths<Bn254>, :688-716 |
// | compute_openings_merkle_tree_bn254_kernel | computeOpenings<Bn254>, :826-851 |
//
// The last two do no hashing: a BN254 digest (one bn254_t) is 8 words like a KoalaBear digest, and
// the openings are KoalaBear values for both trees, so the BN254 getters are the same kernels under
// their own names. The BN254 hashing kernels are X2's (`poseidon2_bn254.metal`).
//
// CUDA's generic kernels (`SP1_GPU_MERKLE_GENERIC`) compute the same digests as the fast ones; the
// Metal getters cannot read the environment (they are generated Rust), so Metal always has the fast
// kernels and ignores the variable (PARITY.md). CUDA's `compressBatched<KoalaBear>` is ported too
// because its getter is live, but the Merkle prover never launches it on Metal (the small-layer
// getters are non-null, so it takes the quad path).
//
// Layouts (as on CUDA): `input` is column-major, `widths` columns of `2^tree_height` KoalaBear
// words; `digests` is the tree in heap order (root at 0, children of node i at 2i+1 and 2i+2),
// 8 words per node, so a node is 32 bytes and 32-byte aligned; `paths[q * path_stride + level]` is
// a digest.
//
// Barriers: the batched kernels pass digests between threads of the threadgroup through device
// memory, so they use a device-memory threadgroup barrier (`__syncthreads_device`), where CUDA's
// `__syncthreads()` covers global memory too. `recomputeBottomPaths` exchanges through threadgroup
// memory only.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "poseidon2/poseidon2_kb31_16.h"

using namespace metal;

// The hasher argument. Rust passes `MerkleTreeHasherRaw<SP1Field>` (merkle_tree/src/hasher.rs,
// `#[repr(C)]`: three pointers and the Montgomery inverse, 32 bytes). CUDA's KoalaBearHasher is an
// empty struct and reads none of it; the round constants are compiled in. Its pointers are not
// device pointers for KoalaBear (empty buffers), so the annotation does not mark it `ptrs`.
struct KbHasherRaw {
    ulong internal_constants;
    ulong external_constants;
    ulong diffusion_matrix;
    uint monty_inverse;
};
static_assert(sizeof(KbHasherRaw) == 32, "MerkleTreeHasherRaw<SP1Field> is 32 bytes");

// The index parameters. Kernels that use no SIMD-group function declare CUDA's four index
// variables themselves instead of taking SP1_KERNEL_INDEX_ARGS: that macro also declares the SIMD
// lane and width, and metal_audit.py (G-IR) requires `simd32` of any kernel whose metallib
// signature has a SIMD-group index argument. `simd32` would make the launch check demand block
// sizes that are multiples of 32, which these kernels do not need (recompute_bottom_paths
// launches min(2^bottom, 256) threads).

// ---- Digest loads and stores (8 words, 32-byte aligned) ----

SP1_FN void load_digest(thread uint* s, const device uint* d) {
    const uint4 a = reinterpret_cast<const device uint4*>(d)[0];
    const uint4 b = reinterpret_cast<const device uint4*>(d)[1];
    s[0] = a.x;
    s[1] = a.y;
    s[2] = a.z;
    s[3] = a.w;
    s[4] = b.x;
    s[5] = b.y;
    s[6] = b.z;
    s[7] = b.w;
}

SP1_FN void store_digest(device uint* d, thread const uint* s) {
    reinterpret_cast<device uint4*>(d)[0] = uint4(s[0], s[1], s[2], s[3]);
    reinterpret_cast<device uint4*>(d)[1] = uint4(s[4], s[5], s[6], s[7]);
}

// Node `idx` = compress(left child, right child): the first 8 words of the permutation of the
// children's 16 words (TruncatedPermutation<_, 2, 8, 16>).
SP1_FN void compress_node(device uint* digests, ulong idx) {
    uint s[p2kb::WIDTH];
    const device uint* children = digests + (2 * idx + 1) * p2kb::DIGEST_WIDTH;
    load_digest(&s[0], children);
    load_digest(&s[8], children + p2kb::DIGEST_WIDTH);
    p2kb::permute(s);
    store_digest(digests + idx * p2kb::DIGEST_WIDTH, &s[0]);
}

// Fills the quad kernels' threadgroup copy of the external round constants (CUDA's KBQUAD_SETUP).
SP1_FN void load_round_constants(threadgroup uint* rc, uint rank, uint threads) {
    // @sp1-loop: copies constants to threadgroup memory; no private array, no call
    for (uint i = rank; i < p2kb::ROUNDS_F * p2kb::WIDTH; i += threads) {
        rc[i] = p2kb::EXT_RC[i];
    }
}

// The quad-per-node compression of node `idx`: lane j of the quad loads words 4j..4j+3 of the two
// children, and lanes 0 and 1 store the parent's two halves (unless `store` is false).
SP1_FN void compress_node_quad(device uint* digests, ulong idx, bool store,
                               thread const p2kb::quad::ctx<threadgroup const uint*>& c) {
    const device uint4* children =
        reinterpret_cast<const device uint4*>(digests + (2 * idx + 1) * p2kb::DIGEST_WIDTH);
    const uint4 v = children[c.j];
    uint x[4] = {v.x, v.y, v.z, v.w};
    p2kb::quad::permute(x, c);
    if (store && c.j < 2) {
        reinterpret_cast<device uint4*>(digests + idx * p2kb::DIGEST_WIDTH)[c.j] =
            uint4(x[0], x[1], x[2], x[3]);
    }
}

// ---- Leaf hashing ----

struct LeafHashParams {
    KbHasherRaw hasher;
    const device uint* input;
    device uint* digests;
    ulong widths;
    ulong tree_height;
};

// One thread per row: digests[row + 2^tree_height - 1] = sponge(row). When every element offset
// ((widths + 8) 2^tree_height) and the grid stride fit in 32 bits (every commit of a proof), the
// rows and offsets are 32-bit (LH1: the same words, about 3 % faster); otherwise 64-bit.
// @sp1-kernel leaf_hash_merkle_tree_koala_bear_16_kernel args=bytes:32:8,ptr,ptr,u64,u64
SP1_LAUNCH_BOUNDS(256)
kernel void leaf_hash_merkle_tree_koala_bear_16_kernel(
    constant LeafHashParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const ulong height = 1ul << p.tree_height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // Uniform: (widths + 8) height <= 2^32 - 1 bounds every offset (j + k) height below, and with
    // height <= 2^31 and stride < 2^31 the 32-bit row index idx + stride cannot wrap.
    if (p.tree_height < 32 && p.widths + p2kb::RATE <= (0xffffffffull >> p.tree_height) &&
        stride < (1ul << 31)) {
        const uint h32 = uint(height);
        const uint stride32 = uint(stride);
        // @sp1-loop: fresh private state per iteration (inlined hash), stored to device
        for (uint idx = blockIdx.x * blockDim.x + threadIdx.x; idx < h32; idx += stride32) {
            uint s[p2kb::WIDTH];
            p2kb::hash_row<uint>(s, p.input, idx, uint(p.widths), h32);
            store_digest(p.digests + (ulong(idx) + height - 1) * p2kb::DIGEST_WIDTH, &s[0]);
        }
        return;
    }
    // @sp1-loop: fresh private state per iteration (inlined hash), stored to device
    for (ulong idx = ulong(blockIdx.x) * blockDim.x + threadIdx.x; idx < height; idx += stride) {
        uint s[p2kb::WIDTH];
        p2kb::hash_row<ulong>(s, p.input, idx, p.widths, height);
        store_digest(p.digests + (idx + height - 1) * p2kb::DIGEST_WIDTH, &s[0]);
    }
}


// ---- Layer compression ----

struct CompressParams {
    KbHasherRaw hasher;
    device uint* digests;
    ulong layer_height;
};

// One thread per node of layer `layer_height` (2^layer_height nodes from index 2^layer_height - 1).
// Rust launches it with 128 threads (FAST_COMPRESS_BLOCK); the bound is CUDA's generic 512 so the
// generic launch shape (single_layer.rs) fits too.
// @sp1-kernel compress_merkle_tree_koala_bear_16_kernel args=bytes:32:8,ptr,u64
SP1_LAUNCH_BOUNDS(512)
kernel void compress_merkle_tree_koala_bear_16_kernel(
    constant CompressParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const ulong layer = 1ul << p.layer_height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: fresh private state per iteration (inlined hash), stored to device
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < layer; i += stride) {
        compress_node(p.digests, i + layer - 1);
    }
}


// One aligned quad of lanes per node (compressKbQuad). Rust launches 4 * 2^layer_height threads in
// blocks of 128 for layers with 2^8..2^14 nodes, so every SIMD-group is fully active; a quad is
// either wholly inside the layer or wholly outside it, so its shuffles never read an inactive lane.
// @sp1-kernel compress_small_layer_merkle_tree_koala_bear_16_kernel args=bytes:32:8,ptr,u64 tg=512 simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void compress_small_layer_merkle_tree_koala_bear_16_kernel(
    constant CompressParams& p [[buffer(0)]],
    SP1_KERNEL_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, rc, [p2kb::ROUNDS_F * p2kb::WIDTH]);
    load_round_constants(rc, sp1_thread_rank, blockDim.x);
    __syncthreads();
    const p2kb::quad::ctx<threadgroup const uint*> c{rc, sp1_lane & 3u, sp1_lane};
    const ulong layer = 1ul << p.layer_height;
    const ulong stride = (ulong(blockDim.x) * gridDim.x) >> 2;
    // @sp1-loop: fresh private state per iteration (inlined hash), stored to device
    for (ulong q = (ulong(blockIdx.x) * blockDim.x + threadIdx.x) >> 2; q < layer; q += stride) {
        compress_node_quad(p.digests, q + layer - 1, true, c);
    }
}


struct BatchedParams {
    KbHasherRaw hasher;
    device uint* digests;
    ulong start_layer;
    ulong end_layer;
};

// One threadgroup, layers start_layer down to end_layer, one quad per node; the threadgroup has at
// least 4 * 2^start_layer threads (compressBatchedKbQuad). Whole SIMD-groups stay converged for the
// shuffles: a SIMD-group works while its first quad is inside the layer, and its spare quads redo
// node 0 without storing it.
// @sp1-kernel compress_batched_small_merkle_tree_koala_bear_16_kernel args=bytes:32:8,ptr,u64,u64 tg=512 simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void compress_batched_small_merkle_tree_koala_bear_16_kernel(
    constant BatchedParams& p [[buffer(0)]],
    SP1_KERNEL_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, rc, [p2kb::ROUNDS_F * p2kb::WIDTH]);
    load_round_constants(rc, sp1_thread_rank, blockDim.x);
    __syncthreads();
    const p2kb::quad::ctx<threadgroup const uint*> c{rc, sp1_lane & 3u, sp1_lane};
    const uint q = threadIdx.x >> 2;
    // @sp1-loop: layers, uniform trip count (barrier inside); no private state crosses iterations
    for (int k = int(p.start_layer); k >= int(p.end_layer); k--) {
        const uint layer = 1u << uint(k);
        if (((threadIdx.x & ~31u) >> 2) < layer) {
            const ulong idx = ulong(q < layer ? q : 0u) + (layer - 1);
            compress_node_quad(p.digests, idx, q < layer, c);
        }
        // The next layer reads this one's digests, written by other threads to device memory.
        __syncthreads_device();
    }
}


// One threadgroup, layers start_layer down to end_layer, one thread per node (CUDA's generic
// compressBatched, launched with 128 threads for layers below 2^7 nodes).
// @sp1-kernel compress_batched_merkle_tree_koala_bear_16_kernel args=bytes:32:8,ptr,u64,u64
SP1_LAUNCH_BOUNDS(128)
kernel void compress_batched_merkle_tree_koala_bear_16_kernel(
    constant BatchedParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    // @sp1-loop: layers, uniform trip count (barrier inside); no private state crosses iterations
    for (int k = int(p.start_layer); k >= int(p.end_layer); k--) {
        const ulong layer = 1ul << uint(k);
        if (ulong(threadIdx.x) < layer) {
            compress_node(p.digests, threadIdx.x + (layer - 1));
        }
        __syncthreads_device();
    }
}


// ---- Opening paths ----

struct RecomputeParams {
    KbHasherRaw hasher;
    const device uint* input;
    device uint* paths;
    const device ulong* indices;
    ulong num_indices;
    ulong widths;
    ulong tree_height;
    ulong bottom_levels;
    const device ulong* leaf_rows;
    ulong leaf_height;
};

// The bottom `bottom_levels` path siblings of each query, rehashed from the leaf data
// (recomputeBottomPathsKbFast). One threadgroup per query: the query's 2^bottom_levels-leaf subtree
// is hashed into threadgroup memory (dynamic, `(2 * 2^bottom_levels - 2) * 32` bytes from Rust) and
// reduced level by level. The leaves are the input's rows: the tree's own (a 2^tree_height-row
// input), or, with leaf_rows, query q's subtree at row leaf_rows[q] of a leaf_height-row input.
// @sp1-kernel recompute_bottom_paths_merkle_tree_koala_bear_16_kernel args=bytes:32:8,ptr,ptr,ptr,u64,u64,u64,u64,ptr,u64
SP1_LAUNCH_BOUNDS(256)
kernel void recompute_bottom_paths_merkle_tree_koala_bear_16_kernel(
    constant RecomputeParams& p [[buffer(0)]],
    SP1_SMEM_ARG,
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    SP1_EXTERN_SHARED(uint, nodes);
    const bool windows = p.leaf_rows != nullptr;
    const ulong height = windows ? p.leaf_height : (1ul << p.tree_height);
    const ulong subtree = 1ul << p.bottom_levels;
    // @sp1-loop: one query per threadgroup (uniform); per-query state is scalar
    for (ulong q = blockIdx.x; q < p.num_indices; q += gridDim.x) {
        const ulong leaf = p.indices[q];
        const ulong base = (leaf >> p.bottom_levels) << p.bottom_levels;
        const ulong local = leaf - base;
        const ulong row = windows ? p.leaf_rows[q] : base;
        // @sp1-loop: fresh private state per iteration (inlined permute), stored to threadgroup
        for (ulong t = threadIdx.x; t < subtree; t += blockDim.x) {
            uint s[p2kb::WIDTH];
            p2kb::hash_row<ulong>(s, p.input, row + t, p.widths, height);
#pragma unroll
            // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
            for (uint i = 0; i < p2kb::DIGEST_WIDTH; i++) {
                nodes[t * p2kb::DIGEST_WIDTH + i] = s[i];
            }
        }
        __syncthreads();
        ulong level_base = 0;
        ulong level_len = subtree;
        // @sp1-loop: levels, uniform trip count (barriers inside); scalar indices only
        for (ulong k = 0; k < p.bottom_levels; k++) {
            if (threadIdx.x == 0) {
                const ulong sibling = level_base + ((local >> k) ^ 1);
                device uint* out = p.paths + (q * p.tree_height + k) * p2kb::DIGEST_WIDTH;
#pragma unroll
                // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
                for (uint i = 0; i < p2kb::DIGEST_WIDTH; i++) {
                    out[i] = nodes[sibling * p2kb::DIGEST_WIDTH + i];
                }
            }
            if (k + 1 == p.bottom_levels) {
                break;
            }
            const ulong next_base = level_base + level_len;
            // @sp1-loop: fresh private state per iteration (inlined permute), stored to threadgroup
            for (ulong t = threadIdx.x; t < (level_len >> 1); t += blockDim.x) {
                uint s[p2kb::WIDTH];
#pragma unroll
                // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
                for (uint i = 0; i < p2kb::DIGEST_WIDTH; i++) {
                    s[i] = nodes[(level_base + 2 * t) * p2kb::DIGEST_WIDTH + i];
                    s[p2kb::DIGEST_WIDTH + i] =
                        nodes[(level_base + 2 * t + 1) * p2kb::DIGEST_WIDTH + i];
                }
                p2kb::permute(s);
#pragma unroll
                // @sp1-loop: unrolled fixed-count loop; always_inline ops only, no call remains
                for (uint i = 0; i < p2kb::DIGEST_WIDTH; i++) {
                    nodes[(next_base + t) * p2kb::DIGEST_WIDTH + i] = s[i];
                }
            }
            __syncthreads();
            level_base = next_base;
            level_len >>= 1;
        }
        // The next query reuses the threadgroup memory; this query's reads must be done.
        __syncthreads();
    }
}


struct PathsParams {
    device uint* paths;
    ulong path_stride;
    ulong path_offset;
    const device ulong* indices;
    ulong index_shift;
    ulong num_indices;
    const device uint* digests;
    ulong stored_height;
};

// The stored levels of each query's path (computePaths). For a truncated tree the caller shifts the
// leaf indices down to the stored leaf level (index_shift) and offsets the output past the rehashed
// bottom siblings (path_offset); path_stride stays the full height. A digest is 8 words for both
// trees (8 KoalaBear words, or one 32-byte bn254_t).
// Tree: 0 for KoalaBear-16, 1 for BN254 (the same code under two getter names).
template <uint Tree>
SP1_LAUNCH_BOUNDS(1024)
kernel void compute_paths(
    constant PathsParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over queries; the path walk inside is scalar
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < p.num_indices; i += stride) {
        ulong idx = (1ul << p.stored_height) - 1 + (p.indices[i] >> p.index_shift);
        // @sp1-loop: path walk: scalar index and uint4 copies, no private array, no call
        for (ulong k = 0; k < p.stored_height; k++) {
            const ulong sibling = ((idx - 1) ^ 1) + 1;
            const device uint4* from =
                reinterpret_cast<const device uint4*>(p.digests + sibling * p2kb::DIGEST_WIDTH);
            device uint4* to = reinterpret_cast<device uint4*>(
                p.paths + (i * p.path_stride + p.path_offset + k) * p2kb::DIGEST_WIDTH);
            to[0] = from[0];
            to[1] = from[1];
            idx = (idx - 1) >> 1;
        }
    }
}

// @sp1-kernel compute_paths_merkle_tree_koala_bear_16_kernel args=ptr,u64,u64,ptr,u64,u64,ptr,u64
template [[host_name("compute_paths_merkle_tree_koala_bear_16_kernel")]] kernel void
compute_paths<0>(
    constant PathsParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]);

// @sp1-kernel compute_paths_merkle_tree_bn254_kernel args=ptr,u64,u64,ptr,u64,u64,ptr,u64
template [[host_name("compute_paths_merkle_tree_bn254_kernel")]] kernel void compute_paths<1>(
    constant PathsParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]);

// ---- Openings ----

struct OpeningsParams {
    const device PtrBox<const uint>* inputs;
    device uint* outputs;
    const device ulong* indices;
    ulong num_indices;
    ulong num_inputs;
    const device ulong* batch_sizes;
    const device ulong* batch_offsets;
    ulong matrix_height;
    ulong num_opening_values;
};

// outputs[i * num_opening_values + offset_b + j] = inputs[b][j * matrix_height + indices[i]]
// (computeOpenings): z over the input batches, x over the queries, y over the columns.
template <uint Tree>
SP1_LAUNCH_BOUNDS(1024)
kernel void compute_openings(
    constant OpeningsParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const ulong stride_x = ulong(blockDim.x) * gridDim.x;
    const ulong stride_y = ulong(blockDim.y) * gridDim.y;
    const ulong stride_z = ulong(blockDim.z) * gridDim.z;
    // @sp1-loop: grid-stride copy, scalar indices, no private array, no call
    for (ulong b = ulong(blockIdx.z) * blockDim.z + threadIdx.z; b < p.num_inputs; b += stride_z) {
        const device uint* in = p.inputs[b].p;
        const ulong offset = p.batch_offsets[b];
        const ulong batch_size = p.batch_sizes[b];
        // @sp1-loop: grid-stride copy, scalar indices, no private array, no call
        for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < p.num_indices;
             i += stride_x) {
            const ulong row = p.indices[i];
            // @sp1-loop: grid-stride copy, scalar indices, no private array, no call
            for (ulong j = ulong(blockIdx.y) * blockDim.y + threadIdx.y; j < batch_size;
                 j += stride_y) {
                p.outputs[i * p.num_opening_values + j + offset] = in[j * p.matrix_height + row];
            }
        }
    }
}

// @sp1-kernel compute_openings_merkle_tree_koala_bear_16_kernel args=ptr,ptr,ptr,u64,u64,ptr,ptr,u64,u64
template [[host_name("compute_openings_merkle_tree_koala_bear_16_kernel")]] kernel void
compute_openings<0>(
    constant OpeningsParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]);

// @sp1-kernel compute_openings_merkle_tree_bn254_kernel args=ptr,ptr,ptr,u64,u64,ptr,ptr,u64,u64
template [[host_name("compute_openings_merkle_tree_bn254_kernel")]] kernel void compute_openings<1>(
    constant OpeningsParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]);
