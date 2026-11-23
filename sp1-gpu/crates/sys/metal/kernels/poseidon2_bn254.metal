// Poseidon2 BN254-3 Merkle tree kernels of the Metal backend (docs/metal-port/PLAN.md section 6,
// item X2): the wrap layer's leaf hashing, layer compression and bottom opening paths.
//
// Ported from the HIP/SYCL register-resident BN254 kernels of `lib/merkle_tree/merkle_tree.cu`
// (the kernels the BN254 getters return on HIP and SYCL by default; CUDA returns the generic
// templates, which compute the same digests). The permutation and packing are
// `metal/include/poseidon2/poseidon2_bn254_3.h`.
//
// | getter | HIP/SYCL kernel (merkle_tree.cu) | CUDA kernel |
// |---|---|---|
// | leaf_hash_merkle_tree_bn254_kernel | leafHashBn254Fast, :463-476 | leafHash<Bn254...>, :10-26 |
// | compress_merkle_tree_bn254_kernel | compressBn254Fast, :478-491 | compress<Bn254...>, :571-592 |
// | compress_batched_merkle_tree_bn254_kernel | compressBatchedBn254Fast, :493-509 | compressBatched<Bn254...>, :635-654 |
// | recompute_bottom_paths_merkle_tree_bn254_kernel | recomputeBottomPathsBn254Fast, :511-560 | recomputeBottomPaths<Bn254...>, :719-783 |
//
// compute_paths_merkle_tree_bn254_kernel and compute_openings_merkle_tree_bn254_kernel hash
// nothing and are X1's (poseidon2_kb.metal).
//
// Layouts (as on CUDA): `input` is column-major, `widths` columns of `2^tree_height` KoalaBear
// Montgomery words; `digests` is the tree in heap order (root at 0, children of node i at 2i+1 and
// 2i+2), one bn254_t (8 words, Montgomery form, Bn254Fr's memory layout) per node; `paths[q *
// tree_height + level]` is a digest.
//
// The hasher argument is Rust's `MerkleTreeHasherRaw<Bn254Fr>` (merkle_tree/src/hasher.rs): three
// pointers to device copies of the round constants and the Montgomery inverse. CUDA's
// StaticHasher<Bn254> reads none of it (its constants are compiled in), and neither do these
// kernels; HIP's DeviceInitHasher also points at its own compiled-in constants. So the annotation
// does not mark it `ptrs`.
//
// Barriers: compress_batched passes digests between threads of the threadgroup through device
// memory, so it uses a device-memory threadgroup barrier (`__syncthreads_device`), where CUDA's
// `__syncthreads()` covers global memory too (as X1's batched kernels). recompute_bottom_paths
// exchanges through threadgroup memory only.
//
// Index parameters: these kernels use no SIMD-group function, so they declare CUDA's four index
// variables themselves rather than SP1_KERNEL_INDEX_ARGS (whose SIMD lane argument would make
// metal_audit require `simd32`; X1 note, hand-off to T1).
#include <metal_stdlib>

#include "compat.h"
#include "fields/bn254_fr.h"
#include "poseidon2/poseidon2_bn254_3.h"

using namespace metal;

// MerkleTreeHasherRaw<Bn254Fr>: `#[repr(C)]` { *const F, *const F, *const F, F } with Bn254Fr a
// [u64; 4], so 56 bytes, 8-byte aligned. Never read (see above).
struct BnHasherRaw {
    ulong internal_constants;
    ulong external_constants;
    ulong diffusion_matrix;
    uint monty_inverse[8];
};
static_assert(sizeof(BnHasherRaw) == 56, "MerkleTreeHasherRaw<Bn254Fr> is 56 bytes");

// A digest is one bn254_t: 8 words.
constant constexpr uint DIGEST_WORDS = 8;

SP1_FN bn254_t load_node(const device uint* digests, ulong idx) {
    return bn254_t::load(digests + idx * DIGEST_WORDS);
}

SP1_FN void store_node(device uint* digests, ulong idx, bn254_t v) {
    v.store(digests + idx * DIGEST_WORDS);
}

// Node `idx` = compress(left child, right child).
SP1_FN void compress_node(device uint* digests, ulong idx) {
    const bn254_t left = load_node(digests, 2 * idx + 1);
    const bn254_t right = load_node(digests, 2 * idx + 2);
    store_node(digests, idx, p2bn::compress_pair(left, right));
}

// ---- Leaf hashing ----

struct BnLeafHashParams {
    BnHasherRaw hasher;
    const device uint* input;
    device uint* digests;
    ulong widths;
    ulong tree_height;
};

// One thread per row: digests[row + 2^tree_height - 1] = leaf_digest(row). Rust launches 256
// threads per threadgroup.
// @sp1-kernel leaf_hash_merkle_tree_bn254_kernel args=bytes:56:8,ptr,ptr,u64,u64
SP1_LAUNCH_BOUNDS(256)
kernel void leaf_hash_merkle_tree_bn254_kernel(
    constant BnLeafHashParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const ulong height = 1ul << p.tree_height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over rows; fresh named bn254_t state per row (inlined), stored to device
    for (ulong idx = ulong(blockIdx.x) * blockDim.x + threadIdx.x; idx < height; idx += stride) {
        bn254_t digest;
        p2bn::leaf_digest(digest, p.input, idx, p.widths, height);
        store_node(p.digests, idx + height - 1, digest);
    }
}

// ---- Layer compression ----

struct BnCompressParams {
    BnHasherRaw hasher;
    device uint* digests;
    ulong layer_height;
};

// One thread per node of layer `layer_height` (2^layer_height nodes from index 2^layer_height - 1).
// Rust launches it with the generic path's block (single_layer.rs, the Metal arm of
// `compress_block`); the bound is CUDA's generic 512.
// @sp1-kernel compress_merkle_tree_bn254_kernel args=bytes:56:8,ptr,u64
SP1_LAUNCH_BOUNDS(512)
kernel void compress_merkle_tree_bn254_kernel(
    constant BnCompressParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const ulong layer = 1ul << p.layer_height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over nodes; fresh named bn254_t state per node (inlined), stored to device
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < layer; i += stride) {
        compress_node(p.digests, i + layer - 1);
    }
}

struct BnBatchedParams {
    BnHasherRaw hasher;
    device uint* digests;
    ulong start_layer;
    ulong end_layer;
};

// One threadgroup, layers start_layer down to end_layer, one thread per node (compressBatched;
// Rust launches 128 threads for the layers below 2^7 nodes).
//
// Rust's generic path passes `end_layer` as a `u32` local (`let end_layer = 0u32`), while the
// parameter is a `size_t`: the packer, like CUDA's launch, copies 8 bytes from a 4-byte value. As
// on CUDA (`(int)end_layer`), only the low 32 bits are used, which hold the value (X1 note).
// @sp1-kernel compress_batched_merkle_tree_bn254_kernel args=bytes:56:8,ptr,u64,u64
SP1_LAUNCH_BOUNDS(128)
kernel void compress_batched_merkle_tree_bn254_kernel(
    constant BnBatchedParams& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const int start = int(uint(p.start_layer));
    const int end = int(uint(p.end_layer));
    // @sp1-loop: layers, uniform trip count (barrier inside); no private state crosses iterations
    for (int k = start; k >= end; k--) {
        const ulong layer = 1ul << uint(k);
        if (ulong(threadIdx.x) < layer) {
            compress_node(p.digests, threadIdx.x + (layer - 1));
        }
        // The next layer reads this one's digests, written by other threads to device memory.
        __syncthreads_device();
    }
}

// ---- Opening paths ----

struct BnRecomputeParams {
    BnHasherRaw hasher;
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
// (recomputeBottomPathsBn254Fast). One threadgroup per query: the query's 2^bottom_levels-leaf
// subtree is hashed into threadgroup memory (dynamic, `(2 * 2^bottom_levels - 2) * 32` bytes from
// Rust, one digest slot per subtree node) and reduced level by level. The leaves are the input's
// rows: the tree's own (a 2^tree_height-row input), or, with leaf_rows, query q's subtree at row
// leaf_rows[q] of a leaf_height-row input.
// @sp1-kernel recompute_bottom_paths_merkle_tree_bn254_kernel args=bytes:56:8,ptr,ptr,ptr,u64,u64,u64,u64,ptr,u64
SP1_LAUNCH_BOUNDS(256)
kernel void recompute_bottom_paths_merkle_tree_bn254_kernel(
    constant BnRecomputeParams& p [[buffer(0)]],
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
        // @sp1-loop: fresh named bn254_t state per leaf (inlined), stored to threadgroup
        for (ulong t = threadIdx.x; t < subtree; t += blockDim.x) {
            bn254_t digest;
            p2bn::leaf_digest(digest, p.input, row + t, p.widths, height);
            digest.store(nodes + t * DIGEST_WORDS);
        }
        __syncthreads();
        ulong level_base = 0;
        ulong level_len = subtree;
        // @sp1-loop: levels, uniform trip count (barriers inside); scalar indices only
        for (ulong k = 0; k < p.bottom_levels; k++) {
            if (threadIdx.x == 0) {
                const ulong sibling = level_base + ((local >> k) ^ 1);
                bn254_t::load(nodes + sibling * DIGEST_WORDS)
                    .store(p.paths + (q * p.tree_height + k) * DIGEST_WORDS);
            }
            if (k + 1 == p.bottom_levels) {
                break;
            }
            const ulong next_base = level_base + level_len;
            // @sp1-loop: fresh named bn254_t state per node (inlined), stored to threadgroup
            for (ulong t = threadIdx.x; t < (level_len >> 1); t += blockDim.x) {
                const bn254_t left = bn254_t::load(nodes + (level_base + 2 * t) * DIGEST_WORDS);
                const bn254_t right =
                    bn254_t::load(nodes + (level_base + 2 * t + 1) * DIGEST_WORDS);
                p2bn::compress_pair(left, right).store(nodes + (next_base + t) * DIGEST_WORDS);
            }
            __syncthreads();
            level_base = next_base;
            level_len >>= 1;
        }
        // The next query reuses the threadgroup memory; this query's reads must be done.
        __syncthreads();
    }
}
