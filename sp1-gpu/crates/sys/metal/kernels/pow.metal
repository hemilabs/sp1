// Proof-of-work grinding kernels of the Metal backend (docs/metal-port/PLAN.md section 6, item X2;
// sections 3.0 "Determinism and grinding" and 4.13).
//
// | getter | CUDA (lib/challenger/challenger.cu, include/challenger/challenger.cuh) |
// |---|---|
// | grind_koala_bear | grindKernel :12-24 -> DuplexChallenger::grind_fast, challenger.cuh :176-210 |
// | grind_multi_field32 | grindMultiFieldKernel :28-40 -> MultiField32Challenger::grind, :448-534 |
// | grind_koala_bear_min (Metal only) | the deterministic-grind variant of grind_koala_bear |
// | grind_multi_field32_min (Metal only) | the deterministic-grind variant of grind_multi_field32 |
//
// The CUDA kernels are a first-wins race: every thread that finds a witness in [start, end) stores
// it to result[0] and sets the found flag, and the threads stop at their next flag check. Which
// witness wins depends on scheduling (CRITIQUE E1). The first two getters keep exactly that
// behaviour (any valid witness is accepted by the verifier, and the host re-checks it).
//
// The `_min` getters are the deterministic-grind test mode (PLAN 3.0, owner decision X2): every
// thread scans its candidates of [start, end) in increasing order and keeps its first (smallest)
// hit, the threadgroup takes the minimum with a fixed tree (simd_min, then a fixed-order scan of
// the SIMD-group minima), and the threadgroup minimum goes to the result word with
// atomic_fetch_min. A minimum does not depend on the order of the atomics (PLAN 4.13: atomics with
// order-independent results), so the result is the smallest witness in [start, end) on every run.
// The host launches increasing ranges and stops at the first range with a witness, so the witness
// is the smallest one overall: the one `find_first` gives on the CPU. The result word holds the
// witness as a canonical value (0xffffffff: none), not in Montgomery form. Only the Rust
// deterministic-grind path (sp1-gpu-challenger, feature `deterministic-grind`) launches them.
//
// The challenger arguments are Rust's `DuplexChallengerRawMut<KoalaBear>` and
// `MultiField32ChallengerRawMut<KoalaBear, Bn254Fr>` (challenger/src/{duplex,multi_field}.rs):
// four device pointers by value, so the annotation marks them `ptrs`.
//
// Search formulation (both challengers). A try observes the witness and samples, and that is
// always exactly one duplexing (the observation fills the rate and duplexes, or the sample finds
// pending input and duplexes); the sample is a fixed word of the permuted state. So each thread
// builds the sponge state with the pending inputs once and permutes it once per candidate:
// - DuplexChallenger (CUDA's own grind_fast): the state is the sponge state with the pending
//   inputs written over its first slots and the witness in the next one; the sample is element
//   RATE - 1 = 7 of the permuted state.
// - MultiField32Challenger (CUDA's grind runs the challenger per try; the formulation here is the
//   same computation): the pending inputs plus the witness (at most 16 KoalaBear values) are packed
//   8 per BN254 element (reduce_31) over the first one or two sponge slots; only the chunk that
//   holds the witness changes per candidate. The sample is the last output word: limbs 6 and 7 of
//   the canonical permuted state[1], as a 64-bit value reduced mod p (split_32's last digit).
//
// The found flag: Rust allocates 4 bytes and CUDA sets it with a 4-byte atomicExch. Here it is
// read with a relaxed atomic load at every loop check (the HIP/SYCL `grind_found`, which a plain
// load can keep stale) and set with an atomic store after the result store; as on CUDA there is
// no `return` on a hit, the loop condition sees the flag.
#include <metal_stdlib>

#include "compat.h"
#include "fields/bn254_fr.h"
#include "fields/kb31.h"
#include "poseidon2/poseidon2_bn254_3.h"
#include "poseidon2/poseidon2_kb31_16.h"

using namespace metal;

// Rust's `*RawMut` challengers: four device pointers.
struct DuplexRaw {
    device uint* sponge_state;  // WIDTH (16) KoalaBear Montgomery words
    device uint* input_buffer;  // WIDTH words, buffer_sizes[0] of them pending
    device ulong* buffer_sizes;  // [input size, output size]
    device uint* output_buffer;  // WIDTH words
};

struct MultiFieldRaw {
    device uint* sponge_state;  // WIDTH (3) bn254_t, Montgomery form
    device uint* input_buffer;  // WIDTH * num_duplex_elms (24) KoalaBear words
    device ulong* buffer_sizes;  // [input size, output size, num_duplex_elms, num_f_elms]
    device uint* output_buffer;  // WIDTH * num_f_elms (12) KoalaBear words
};

template <typename Challenger>
struct GrindParams {
    Challenger challenger;
    device uint* result;  // first-wins: result[0], the witness (Montgomery); min: unused
    ulong bits;
    ulong start;
    ulong end;
    // first-wins: the found flag (0 / non-zero); min: the minimum word (canonical, 0xffffffff
    // for none), which the host initialises.
    device atomic_uint* flag;
};

// No witness yet (min kernels).
constant constexpr uint NONE = 0xffffffffu;

// ---- Per-challenger search state ----

// DuplexChallenger: the sponge state with the pending inputs, and the witness slot.
struct DuplexSearch {
    uint initial[p2kb::WIDTH];
    uint pending;

    // `base` is the threadgroup copy built by thread 0 (CUDA's `base` shared array).
    SP1_FN void init(threadgroup const uint* base, uint pending_inputs) thread {
#pragma unroll
        // @sp1-loop: unrolled fixed-count copy from threadgroup memory; no call
        for (uint j = 0; j < p2kb::WIDTH; j++) {
            initial[j] = base[j];
        }
        pending = pending_inputs;
    }

    // Whether candidate `c` (< p) is a witness: the sample's low `bits` bits are zero.
    SP1_FN bool is_witness(uint c, uint mask) const thread {
        const uint witness = *kb31_t::from_canonical_u32(c);
        uint state[p2kb::WIDTH];
#pragma unroll
        // @sp1-loop: unrolled fixed-count select into a fresh private state; no call
        for (uint j = 0; j < p2kb::WIDTH; j++) {
            state[j] = j == pending ? witness : initial[j];
        }
        p2kb::permute(state);
        return (kb31_t::from_monty(state[p2kb::RATE - 1]) & mask) == 0u;
    }
};

// Thread 0 fills `base` with the sponge state, its first `pending` slots overwritten by the pending
// inputs (a full input buffer would have duplexed already, so pending < RATE).
SP1_FN uint duplex_setup(constant GrindParams<DuplexRaw>& p, threadgroup uint* base, uint rank) {
    const uint pending = uint(p.challenger.buffer_sizes[0]);
    if (rank == 0) {
        // @sp1-loop: copies device words to threadgroup memory; no private array, no call
        for (uint j = 0; j < p2kb::WIDTH; j++) {
            base[j] = j < pending ? p.challenger.input_buffer[j] : p.challenger.sponge_state[j];
        }
    }
    __syncthreads();
    return pending;
}

// MultiField32Challenger: the sponge slots that do not change per candidate, the packed fixed
// inputs of the slot that does, and the witness position in it.
struct MultiFieldSearch {
    bn254_t s0;
    bn254_t s1;
    bn254_t s2;
    uint fixed[8];   // the pending inputs of the witness's chunk, packed (canonical limbs)
    uint slot;       // which sponge slot the witness's chunk replaces (0 or 1)
    uint position;   // the witness's index in its chunk (0..7)

    // Every thread reads the challenger itself (about 50 words, once per launch). Returns false
    // (and sets the fault word) if the challenger is not the BN254/KoalaBear one CUDA assumes:
    // num_duplex_elms 8, num_f_elms 4, fewer than 16 pending inputs.
    SP1_FN bool init(constant GrindParams<MultiFieldRaw>& p, ::sp1::fault f) thread {
        const device ulong* sizes = p.challenger.buffer_sizes;
        const uint pending = uint(sizes[0]);
        if (!SP1_ASSERT(f, sizes[2] == p2bn::PACK && sizes[3] == 4 && pending < 2 * p2bn::PACK)) {
            return false;
        }
        const device uint* sponge = p.challenger.sponge_state;
        const device uint* input = p.challenger.input_buffer;
        s0 = bn254_t::load(sponge);
        s1 = bn254_t::load(sponge + 8);
        s2 = bn254_t::load(sponge + 16);
        slot = pending / p2bn::PACK;
        position = pending % p2bn::PACK;
        if (slot == 1) {
            // The first chunk is full and fixed.
            s0 = p2bn::reduce_koala_bear(input, 1, p2bn::PACK);
        }
        SP1_UNROLL8(l, { fixed[l] = 0u; });
        // @sp1-loop: at most 7 iterations; pack_at writes the fixed limb array with constant indices (unrolled inside), no call remains
        for (uint t = 0; t < position; t++) {
            p2bn::pack_at(fixed, kb31_t::from_monty(input[slot * p2bn::PACK + t]), t);
        }
        return true;
    }

    SP1_FN bool is_witness(uint c, uint mask) const thread {
        // The witness is from_canonical(c): its canonical value c goes into the packing.
        uint limbs[8];
        SP1_UNROLL8(l, { limbs[l] = fixed[l]; });
        p2bn::pack_at(limbs, c, position);
        const bn254_t chunk = p2bn::from_packed(limbs);
        bn254_t t0 = slot == 0 ? chunk : s0;
        bn254_t t1 = slot == 0 ? s1 : chunk;
        bn254_t t2 = s2;
        p2bn::permute(t0, t1, t2);
        // output_buffer[RATE * num_f_elms - 1]: split_32(state[1], 4)[3], bits 192..255.
        const bn254_t out = t1.to_canonical();
        const ulong digit = ulong(out.data[6]) | (ulong(out.data[7]) << 32);
        const uint sample = uint(digit % ulong(kb31_t::MOD));
        return (sample & mask) == 0u;
    }
};

// ---- Search loops ----

SP1_FN uint low_mask(ulong bits) { return bits >= 32 ? 0xffffffffu : (1u << uint(bits)) - 1u; }

// First wins (CUDA): candidates start + gid, + stride, ... below end, until a thread finds one.
template <typename Search>
SP1_FN void grind_first(thread const Search& s, device uint* result, device atomic_uint* flag,
                        ulong bits, ulong start, ulong end, ulong gid, ulong stride) {
    const uint mask = low_mask(bits);
    // @sp1-loop: grid-stride search; fresh private state per candidate (inlined permute), result to device
    for (ulong i = start + gid; i < end && atomic_load_explicit(flag, memory_order_relaxed) == 0u;
         i += stride) {
        if (s.is_witness(uint(i), mask)) {
            // No `return`: the loop condition sees the flag (challenger.cuh `grind_found`).
            result[0] = *kb31_t::from_canonical_u32(uint(i));
            atomic_store_explicit(flag, 1u, memory_order_relaxed);
            __threadfence();
        }
    }
}

// Deterministic: this thread's smallest witness, then the threadgroup's (fixed tree), then the
// atomic minimum. `slots` has one word per SIMD-group of the threadgroup.
template <typename Search>
SP1_FN void grind_min(thread const Search& s, device atomic_uint* min_word, threadgroup uint* slots,
                      ulong bits, ulong start, ulong end, ulong gid, ulong stride, uint rank,
                      uint lane, uint threads) {
    const uint mask = low_mask(bits);
    uint best = NONE;
    // @sp1-loop: grid-stride search in increasing order; stops at this thread's first hit or once past the published minimum (scalar state)
    for (ulong i = start + gid; i < end; i += stride) {
        // A candidate above a published minimum cannot be the answer.
        if (i > ulong(atomic_load_explicit(min_word, memory_order_relaxed))) {
            break;
        }
        if (s.is_witness(uint(i), mask)) {
            best = uint(i);
            break;
        }
    }
    const uint simd_best = simd_min(best);
    if (lane == 0) {
        slots[rank / SP1_WARP_SIZE] = simd_best;
    }
    __syncthreads();
    if (rank == 0) {
        uint group_best = NONE;
        // @sp1-loop: fixed-order scan of at most 8 threadgroup words; scalar
        for (uint k = 0; k < threads / SP1_WARP_SIZE; k++) {
            group_best = min(group_best, slots[k]);
        }
        if (group_best != NONE) {
            atomic_fetch_min_explicit(min_word, group_best, memory_order_relaxed);
        }
    }
}

// ---- Kernels (CUDA: __launch_bounds__(256, 1); Rust launches 256 threads per threadgroup) ----

// @sp1-kernel grind_koala_bear args=bytes:32:8:ptrs,ptr,u64,u64,u64,ptr tg=64
SP1_LAUNCH_BOUNDS(256)
kernel void grind_koala_bear(
    constant GrindParams<DuplexRaw>& p [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    SP1_SHARED_ARRAY(uint, base, [p2kb::WIDTH]);
    const uint pending = duplex_setup(p, base, threadIdx.x);
    DuplexSearch s;
    s.init(base, pending);
    grind_first(s, p.result, p.flag, p.bits, p.start, p.end,
                ulong(blockIdx.x) * blockDim.x + threadIdx.x, ulong(blockDim.x) * gridDim.x);
}

// @sp1-kernel grind_koala_bear_min args=bytes:32:8:ptrs,ptr,u64,u64,u64,ptr tg=96 simd32
SP1_LAUNCH_BOUNDS(256)
kernel void grind_koala_bear_min(
    constant GrindParams<DuplexRaw>& p [[buffer(0)]],
    SP1_KERNEL_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, base, [p2kb::WIDTH]);
    SP1_SHARED_ARRAY(uint, slots, [256 / SP1_WARP_SIZE]);
    const uint pending = duplex_setup(p, base, sp1_thread_rank);
    DuplexSearch s;
    s.init(base, pending);
    grind_min(s, p.flag, slots, p.bits, p.start, p.end,
              ulong(blockIdx.x) * blockDim.x + threadIdx.x, ulong(blockDim.x) * gridDim.x,
              sp1_thread_rank, sp1_lane, blockDim.x);
}

// @sp1-kernel grind_multi_field32 args=bytes:32:8:ptrs,ptr,u64,u64,u64,ptr
SP1_LAUNCH_BOUNDS(256)
kernel void grind_multi_field32(
    constant GrindParams<MultiFieldRaw>& p [[buffer(0)]],
    SP1_FAULT_ARG,
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 blockIdx [[threadgroup_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    MultiFieldSearch s;
    if (!s.init(p, SP1_FAULT)) {
        return;
    }
    grind_first(s, p.result, p.flag, p.bits, p.start, p.end,
                ulong(blockIdx.x) * blockDim.x + threadIdx.x, ulong(blockDim.x) * gridDim.x);
}

// @sp1-kernel grind_multi_field32_min args=bytes:32:8:ptrs,ptr,u64,u64,u64,ptr tg=32 simd32
SP1_LAUNCH_BOUNDS(256)
kernel void grind_multi_field32_min(
    constant GrindParams<MultiFieldRaw>& p [[buffer(0)]],
    SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    SP1_SHARED_ARRAY(uint, slots, [256 / SP1_WARP_SIZE]);
    MultiFieldSearch s;
    // A bad challenger is the same for every thread, so the whole threadgroup returns before the
    // barrier in grind_min.
    if (!s.init(p, SP1_FAULT)) {
        return;
    }
    grind_min(s, p.flag, slots, p.bits, p.start, p.end,
              ulong(blockIdx.x) * blockDim.x + threadIdx.x, ulong(blockDim.x) * gridDim.x,
              sp1_thread_rank, sp1_lane, blockDim.x);
}
