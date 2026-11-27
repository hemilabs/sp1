// CUDA-to-MSL compatibility layer of the Metal backend ("cuda2metal_sp1.h"; docs/metal-port/PLAN.md
// section 4 and the W1 row F3). The checklist for porting a kernel is
// docs/metal-port/TRANSLATION.md.
//
// Ported from, and kept equivalent to, the portable paths the HIP and SYCL builds use:
// - `include/runtime/gpu_compat.cuh` (the SP1_PORTABLE cooperative-groups shim: thread_block,
//   thread_block_tile<Size>, tiled_partition, plus, reduce);
// - `include/runtime/gpu_backend.cuh` (SYCL: execution-space keywords, index queries, barriers,
//   fences, HIP-style shuffles with CUDA's out-of-segment rules, relaxed device atomics, integer
//   intrinsics, SP1_WARP_SIZE, SP1_EXTERN_SHARED / SP1_SHARED_ARRAY / SP1_SHARED_VAR);
// - the risc0 Metal port's `cuda2metal.h` (shuffle/vote/atomic spellings, the fault word).
//
// What is here:
// 1. Kernel parameters. MSL has no `threadIdx` globals: a kernel takes them as attributed
//    parameters. `SP1_KERNEL_INDEX_ARGS` declares `threadIdx`, `blockIdx`, `blockDim`, `gridDim`
//    (CUDA's names, as `uint3`) and the linear rank / SIMD lane / SIMD width, so kernel bodies keep
//    CUDA's spelling. `SP1_FAULT_ARG` is the fault word, `SP1_SMEM_ARG` the dynamic threadgroup
//    memory. `tools/metal/gen_kernel_table.py` recognises these three macros and
//    `SP1_LAUNCH_BOUNDS(N)`.
// 2. `sp1::launch_ctx` (`SP1_LAUNCH_CTX`): the index values in one struct, for device helpers.
// 3. Barriers and fences; SIMD-group shuffles and votes in CUDA/HIP spelling, for any type whose
//    size is a multiple of 4 (shuffled as 32-bit words); relaxed 32-bit atomics; integer
//    intrinsics.
// 4. `cg::` (cooperative groups): `thread_block`, `thread_block_tile<Size>` (Size a power of two
//    up to 32), `tiled_partition`, `plus`, `reduce`, with CUDA's semantics.
// 5. The fault word (`sp1::fault`, `SP1_ASSERT`, `SP1_TRAP`, `sp1::clamp_index`), which replaces
//    `assert` and `__trap` (PLAN 3.5 and 4.11).
// 6. `PtrBox<T>` and `sp1::ptr_from_addr` for pointer tables in device memory (PLAN 3.3, E3).
// 7. CUDA spellings that need a rewrite (`__global__`, `__constant__`, `__shared__`,
//    `__launch_bounds__`, `assert`, `__trap`, `__noinline__`) expand to an identifier that names
//    the replacement, so the compile error says what to do.
//
// Rules this header follows (PLAN 4.3/4.4, the risc0 R17/R17b lessons): every function is
// `always_inline` with internal linkage (SP1_FN); word loops are fully unrolled over a union, with
// no lambda; no 64-bit atomics; no __int128.
#pragma once

#include <metal_stdlib>
// <metal_assert> first, so the `assert` redefinition below is not undone by a later include.
#include <metal_assert>

// `__device__ __forceinline__` expands to a repeated `inline`, which is legal but warned about.
#pragma clang diagnostic ignored "-Wduplicate-decl-specifier"

// ---------------------------------------------------------------------------------------------
// Function qualifiers
// ---------------------------------------------------------------------------------------------

// always_inline plus internal linkage. The IR audit (G-IR) may compile with
// `-DSP1_FN='inline __attribute__((internal_linkage))'` to let the compiler decide the inlining,
// as F1's KB31_FN; kernels never define it.
#ifndef SP1_FN
#define SP1_FN inline __attribute__((always_inline, internal_linkage))
#endif

// An out-of-line helper, for the rare measured case (PLAN 4.4: never a non-unrolled loop calling
// one that stores the last element of a private array; it must pass the IR and stress gates).
#define SP1_NOINLINE_FN __attribute__((noinline, internal_linkage))

#define __device__ SP1_FN
#define __forceinline__ SP1_FN
#define __host__
#define __inline__ inline
#define __restrict__
#define __align__(n) alignas(n)

// Spellings that need a rewrite (TRANSLATION.md). Each expands to an identifier that names what to
// write instead, so the compile error says it.
#define __global__ SP1_write_kernel_void_and_SP1_KERNEL_INDEX_ARGS_not___global__
#define __constant__ SP1_write_a_program_scope_constant_array_or_a_Params_field_not___constant__
#define __shared__ SP1_use_SP1_SHARED_ARRAY_or_SP1_SHARED_VAR_or_SP1_EXTERN_SHARED_not___shared__
#define __launch_bounds__(...) SP1_write_SP1_LAUNCH_BOUNDS_before_kernel_void_not___launch_bounds__
#define __noinline__ SP1_write_SP1_NOINLINE_FN_not___noinline__
#define __trap() SP1_write_SP1_TRAP_with_a_sp1_fault_not___trap()
#undef assert
#define assert(...) SP1_write_SP1_ASSERT_with_a_sp1_fault_not_assert(__VA_ARGS__)
// printf is removed (PLAN 4.11).
#define printf(...) ((void)0)

// ---------------------------------------------------------------------------------------------
// Kernel declaration
// ---------------------------------------------------------------------------------------------

/// CUDA `__launch_bounds__(N)`: write it before `kernel void` (a template's before `template` or
/// before `kernel`). N must be a literal: the kernel table generator reads it.
#define SP1_LAUNCH_BOUNDS(N) [[max_total_threads_per_threadgroup(N)]]

/// The index parameters of a kernel, after its `constant P& p [[buffer(0)]]`. They declare CUDA's
/// `threadIdx`, `blockIdx`, `blockDim` and `gridDim` (with `dispatchThreadgroups`, which the
/// runtime uses, `blockDim` is the launch's block and `gridDim` its grid, as on CUDA), plus:
/// - `sp1_thread_rank`: the linear thread index in the threadgroup (CUDA's
///   `cg::this_thread_block().thread_rank()`);
/// - `sp1_lane`: the SIMD lane;
/// - `sp1_simd_width`: the SIMD-group width (32 on every Apple GPU; `sp1::require_simd32`).
#define SP1_KERNEL_INDEX_ARGS                                                                     \
    uint3 threadIdx [[thread_position_in_threadgroup]],                                           \
        uint3 blockIdx [[threadgroup_position_in_grid]],                                          \
        uint3 blockDim [[threads_per_threadgroup]], uint3 gridDim [[threadgroups_per_grid]],      \
        uint sp1_thread_rank [[thread_index_in_threadgroup]],                                     \
        uint sp1_lane [[thread_index_in_simdgroup]],                                              \
        uint sp1_simd_width [[threads_per_simdgroup]]

/// SP1_KERNEL_INDEX_ARGS without the SIMD lane and width (`threadIdx`, `blockIdx`, `blockDim`,
/// `gridDim`, `sp1_thread_rank`), for kernels that do not depend on the SIMD-group (added by K1).
/// The G-IR audit (metal_audit.py) requires `simd32` for any kernel whose IR keeps a SIMD-group
/// argument, which an unoptimised (-O0) build does even when the kernel never reads it.
#define SP1_GRID_INDEX_ARGS                                                                       \
    uint3 threadIdx [[thread_position_in_threadgroup]],                                           \
        uint3 blockIdx [[threadgroup_position_in_grid]],                                          \
        uint3 blockDim [[threads_per_threadgroup]], uint3 gridDim [[threadgroups_per_grid]],      \
        uint sp1_thread_rank [[thread_index_in_threadgroup]]

/// The buffer index of the fault word. The runtime binds the launch's fault word there on every
/// dispatch (H1c); kernels that never fault leave the parameter out.
#define SP1_FAULT_BUFFER_INDEX 30

/// The fault-word parameter (`device atomic_uint* sp1_fault_word`).
#define SP1_FAULT_ARG device metal::atomic_uint* sp1_fault_word [[buffer(SP1_FAULT_BUFFER_INDEX)]]

/// The launch's dynamic threadgroup memory (CUDA's `shmem` launch argument), as bytes. Read it
/// through SP1_EXTERN_SHARED.
#define SP1_SMEM_ARG threadgroup uchar* sp1_smem [[threadgroup(0)]]

/// CUDA `extern __shared__ T name[]`: the dynamic threadgroup memory as `threadgroup T* name`. The
/// kernel takes SP1_SMEM_ARG. The memory is 16-byte aligned.
#define SP1_EXTERN_SHARED(T, name) threadgroup T* name = reinterpret_cast<threadgroup T*>(sp1_smem)
/// CUDA `__shared__ T name dims`, at kernel scope (MSL allows threadgroup variables only there).
/// Its bytes are the kernel's static threadgroup memory: the `tg=` of its @sp1-kernel annotation.
#define SP1_SHARED_ARRAY(T, name, dims) threadgroup T name dims
/// CUDA `__shared__ T name`, at kernel scope.
#define SP1_SHARED_VAR(T, name) threadgroup T name

// ---------------------------------------------------------------------------------------------
// Warp size
// ---------------------------------------------------------------------------------------------

/// The warp size the kernels count warps with (gpu_backend.cuh): Apple SIMD-groups are 32 wide.
#define SP1_WARP_SIZE 32
#ifndef warpSize
#define warpSize SP1_WARP_SIZE
#endif
static_assert(SP1_WARP_SIZE == 32, "the Metal port assumes 32-wide SIMD-groups (PLAN 4.8)");

namespace sp1 {

// ---------------------------------------------------------------------------------------------
// Launch context
// ---------------------------------------------------------------------------------------------

/// The index values of SP1_KERNEL_INDEX_ARGS in one value, for device helpers (which cannot see
/// the kernel's parameters). Build it with SP1_LAUNCH_CTX in the kernel body.
struct launch_ctx {
    uint3 threadIdx;
    uint3 blockIdx;
    uint3 blockDim;
    uint3 gridDim;
    uint rank;
    uint lane;
    uint simd_width;

    /// Threads in the block (CUDA's `blockDim.x * blockDim.y * blockDim.z`).
    SP1_FN uint block_size() const thread { return blockDim.x * blockDim.y * blockDim.z; }
    /// `blockIdx.x * blockDim.x + threadIdx.x`.
    SP1_FN uint global_x() const thread { return blockIdx.x * blockDim.x + threadIdx.x; }
    /// `blockIdx.y * blockDim.y + threadIdx.y`.
    SP1_FN uint global_y() const thread { return blockIdx.y * blockDim.y + threadIdx.y; }
    /// The x stride of a grid-stride loop: `blockDim.x * gridDim.x`.
    SP1_FN uint grid_stride_x() const thread { return blockDim.x * gridDim.x; }
    /// The y stride of a grid-stride loop: `blockDim.y * gridDim.y`.
    SP1_FN uint grid_stride_y() const thread { return blockDim.y * gridDim.y; }
};

}  // namespace sp1

/// A `sp1::launch_ctx` of the current thread, in a kernel that takes SP1_KERNEL_INDEX_ARGS.
#define SP1_LAUNCH_CTX                                                                            \
    (::sp1::launch_ctx{threadIdx, blockIdx, blockDim, gridDim, sp1_thread_rank, sp1_lane,       \
                       sp1_simd_width})

// ---------------------------------------------------------------------------------------------
// Barriers and fences
// ---------------------------------------------------------------------------------------------

/// CUDA `__syncthreads()`: a threadgroup execution barrier that orders threadgroup memory.
#define __syncthreads() metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup)

/// `__syncthreads()` where the threads of the block exchange data through device memory (PLAN
/// 4.8): orders device and threadgroup memory.
#define __syncthreads_device()                                                                    \
    metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup)

/// CUDA `__syncwarp([mask])` has no Metal spelling (item SB1). The MSL analogue,
/// `simdgroup_barrier(mem_threadgroup)`, does not order a threadgroup-memory exchange between the
/// lanes of one SIMD-group on every Apple GPU: on an M2 (applegpu_g14) risc0's NTT, which ordered
/// its 8-lane transposes that way, came out wrong at random elements in every multi-pass size,
/// and threadgroup barriers on both sides fixed it (risc0 f402661b0; the M5 never showed it).
/// Rewrite the exchange: `__syncthreads()` where every thread of the threadgroup reaches it (uniform
/// control flow), or registers exchanged with simd_shuffle* (challenger.h's WarpDuplex). The name
/// is poisoned, so a port that writes it does not compile. Do not call simdgroup_barrier directly
/// either.
#define __syncwarp(...) SP1_no_SIMD_group_barrier_use___syncthreads_or_simd_shuffle_not___syncwarp
#define __syncwarp_device(...)                                                                    \
    SP1_no_SIMD_group_barrier_use___syncthreads_device_or_simd_shuffle_not___syncwarp_device

/// CUDA `__threadfence()`: a device-scope sequentially consistent fence on device memory. This is
/// the fence of the last-threadgroup counter pattern probed correct on M5 (PLAN 4.9, E7).
SP1_FN void __threadfence() {
    metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst,
                               metal::thread_scope_device);
}

/// CUDA `__threadfence_block()`: a threadgroup-scope fence on device and threadgroup memory.
SP1_FN void __threadfence_block() {
    metal::atomic_thread_fence(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup,
                               metal::memory_order_seq_cst, metal::thread_scope_threadgroup);
}

// ---------------------------------------------------------------------------------------------
// SIMD-group shuffles of any type, as 32-bit words
// ---------------------------------------------------------------------------------------------

namespace sp1 {
namespace detail {

/// The words of a T (type punning through a union, which clang defines).
template <typename T>
union words {
    T value;
    uint w[sizeof(T) / 4];
};

template <typename T>
SP1_FN void check_shufflable() {
    static_assert(sizeof(T) % 4 == 0, "shuffled types are a whole number of 32-bit words");
    static_assert(__is_trivially_copyable(T), "shuffled types are trivially copyable");
}

}  // namespace detail

// The four MSL shuffles, for any trivially copyable T whose size is a multiple of 4. Every lane of
// the SIMD-group must execute them (no divergent shuffles). Out-of-range lanes follow MSL: the
// upper `delta` lanes of shuffle_down and the lower `delta` lanes of shuffle_up keep their own
// value, which is CUDA's rule too.
#define SP1_DEFINE_WORD_SHUFFLE(NAME, MSL)                                                        \
    template <typename T>                                                                         \
    SP1_FN T NAME(T v, ushort arg) {                                                              \
        detail::check_shufflable<T>();                                                            \
        detail::words<T> in, out;                                                                 \
        in.value = v;                                                                             \
        _Pragma("unroll") for (uint i = 0; i < sizeof(T) / 4; i++) {                              \
            out.w[i] = MSL(in.w[i], arg);                                                         \
        }                                                                                         \
        return out.value;                                                                         \
    }
SP1_DEFINE_WORD_SHUFFLE(shuffle, metal::simd_shuffle)  // @sp1-loop: unrolled word copy, no call
SP1_DEFINE_WORD_SHUFFLE(shuffle_down, metal::simd_shuffle_down)  // @sp1-loop: unrolled word copy, no call
SP1_DEFINE_WORD_SHUFFLE(shuffle_up, metal::simd_shuffle_up)  // @sp1-loop: unrolled word copy, no call
SP1_DEFINE_WORD_SHUFFLE(shuffle_xor, metal::simd_shuffle_xor)  // @sp1-loop: unrolled word copy, no call
#undef SP1_DEFINE_WORD_SHUFFLE

// Shuffles within segments of `width` lanes (a power of two up to 32), with CUDA's rules
// (gpu_backend.cuh): a source outside the caller's segment returns the caller's own value, and
// shfl's source lane is taken modulo `width` inside the segment. `lane` is the caller's SIMD lane.

template <typename T>
SP1_FN T shuffle_seg(T v, uint src_lane, uint lane, uint width) {
    uint base = lane & ~(width - 1);
    return shuffle(v, ushort(base + (src_lane & (width - 1))));
}

template <typename T>
SP1_FN T shuffle_down_seg(T v, uint delta, uint lane, uint width) {
    T r = shuffle_down(v, ushort(metal::min(delta, 31u)));
    return (lane & (width - 1)) + delta < width ? r : v;
}

template <typename T>
SP1_FN T shuffle_up_seg(T v, uint delta, uint lane, uint width) {
    T r = shuffle_up(v, ushort(metal::min(delta, 31u)));
    return (lane & (width - 1)) >= delta ? r : v;
}

template <typename T>
SP1_FN T shuffle_xor_seg(T v, uint lane_mask, uint lane, uint width) {
    T r = shuffle_xor(v, ushort(lane_mask & 31u));
    uint src = lane ^ lane_mask;
    return (src & ~(width - 1)) == (lane & ~(width - 1)) ? r : v;
}

}  // namespace sp1

// CUDA's warp shuffles over the full 32 lanes. The `_sync` forms take the member mask first and
// ignore it (every lane takes part). There is deliberately no `width` argument: a sub-warp width
// changes the result, so it must go through a `cg::thread_block_tile<Size>` or `sp1::*_seg`.
template <typename T>
SP1_FN T __shfl_sync(uint, T v, uint src_lane) {
    return sp1::shuffle(v, ushort(src_lane & 31u));
}
template <typename T>
SP1_FN T __shfl_down_sync(uint, T v, uint delta) {
    return sp1::shuffle_down(v, ushort(delta));
}
template <typename T>
SP1_FN T __shfl_up_sync(uint, T v, uint delta) {
    return sp1::shuffle_up(v, ushort(delta));
}
template <typename T>
SP1_FN T __shfl_xor_sync(uint, T v, uint lane_mask) {
    return sp1::shuffle_xor(v, ushort(lane_mask));
}
// HIP's spellings (the SP1_PORTABLE paths use them).
template <typename T>
SP1_FN T __shfl(T v, uint src_lane) {
    return sp1::shuffle(v, ushort(src_lane & 31u));
}
template <typename T>
SP1_FN T __shfl_down(T v, uint delta) {
    return sp1::shuffle_down(v, ushort(delta));
}
template <typename T>
SP1_FN T __shfl_up(T v, uint delta) {
    return sp1::shuffle_up(v, ushort(delta));
}
template <typename T>
SP1_FN T __shfl_xor(T v, uint lane_mask) {
    return sp1::shuffle_xor(v, ushort(lane_mask));
}

// ---------------------------------------------------------------------------------------------
// SIMD-group votes (32 lanes)
// ---------------------------------------------------------------------------------------------

/// Bit i set iff lane i is active and its predicate holds. `simd_ballot` returns a `simd_vote`,
/// which converts to an integer only through `vote_t`; the low 32 bits are the 32 lanes.
SP1_FN uint __ballot_sync(uint, bool pred) {
    return uint((metal::simd_vote::vote_t)metal::simd_ballot(pred));
}
SP1_FN uint __ballot(bool pred) {
    return uint((metal::simd_vote::vote_t)metal::simd_ballot(pred));
}
SP1_FN bool __any_sync(uint, bool pred) {
    return metal::simd_any(pred);
}
SP1_FN bool __any(bool pred) {
    return metal::simd_any(pred);
}
SP1_FN bool __all_sync(uint, bool pred) {
    return metal::simd_all(pred);
}
SP1_FN bool __all(bool pred) {
    return metal::simd_all(pred);
}
/// The mask of active lanes.
SP1_FN uint __activemask() {
    return uint((metal::simd_vote::vote_t)metal::simd_active_threads_mask());
}

// ---------------------------------------------------------------------------------------------
// 32-bit atomics: relaxed, device scope for device memory, as CUDA's plain atomics. Overloads
// take an atomic pointer or a plain 32-bit integer pointer in device or threadgroup memory and
// return the previous value. There are no 64-bit atomics (PLAN 4.12): a `ulong*` does not compile.
// ---------------------------------------------------------------------------------------------

#define SP1_DEFINE_ATOMIC_RMW(NAME, MSL, AS, T, AT)                                               \
    SP1_FN T NAME(AS AT* p, T v) {                                                                \
        return metal::MSL(p, v, metal::memory_order_relaxed);                                     \
    }                                                                                             \
    SP1_FN T NAME(AS T* p, T v) {                                                                 \
        return NAME(reinterpret_cast<AS AT*>(p), v);                                              \
    }

#define SP1_DEFINE_ATOMICS(AS, T, AT)                                                             \
    SP1_DEFINE_ATOMIC_RMW(atomicAdd, atomic_fetch_add_explicit, AS, T, AT)                        \
    SP1_DEFINE_ATOMIC_RMW(atomicSub, atomic_fetch_sub_explicit, AS, T, AT)                        \
    SP1_DEFINE_ATOMIC_RMW(atomicMax, atomic_fetch_max_explicit, AS, T, AT)                        \
    SP1_DEFINE_ATOMIC_RMW(atomicMin, atomic_fetch_min_explicit, AS, T, AT)                        \
    SP1_DEFINE_ATOMIC_RMW(atomicAnd, atomic_fetch_and_explicit, AS, T, AT)                        \
    SP1_DEFINE_ATOMIC_RMW(atomicOr, atomic_fetch_or_explicit, AS, T, AT)                          \
    SP1_DEFINE_ATOMIC_RMW(atomicXor, atomic_fetch_xor_explicit, AS, T, AT)                        \
    SP1_DEFINE_ATOMIC_RMW(atomicExch, atomic_exchange_explicit, AS, T, AT)                        \
    /* A strong CAS from MSL's weak one: retry spurious failures (expected still == cmp). */      \
    SP1_FN T atomicCAS(AS AT* p, T cmp, T val) {                                                  \
        T expected = cmp;                                                                         \
        while (!metal::atomic_compare_exchange_weak_explicit(p, &expected, val,                   \
                                                             metal::memory_order_relaxed,         \
                                                             metal::memory_order_relaxed) &&      \
               expected == cmp) {                                                                 \
        }                                                                                         \
        return expected;                                                                          \
    }                                                                                             \
    SP1_FN T atomicCAS(AS T* p, T cmp, T val) {                                                   \
        return atomicCAS(reinterpret_cast<AS AT*>(p), cmp, val);                                  \
    }

SP1_DEFINE_ATOMICS(device, uint, metal::atomic_uint)  // @sp1-loop: CAS retry on scalars
SP1_DEFINE_ATOMICS(device, int, metal::atomic_int)  // @sp1-loop: CAS retry on scalars
SP1_DEFINE_ATOMICS(threadgroup, uint, metal::atomic_uint)  // @sp1-loop: CAS retry on scalars
SP1_DEFINE_ATOMICS(threadgroup, int, metal::atomic_int)  // @sp1-loop: CAS retry on scalars
#undef SP1_DEFINE_ATOMICS
#undef SP1_DEFINE_ATOMIC_RMW

// ---------------------------------------------------------------------------------------------
// Integer intrinsics (CUDA semantics)
// ---------------------------------------------------------------------------------------------

SP1_FN int __popc(uint x) {
    return int(metal::popcount(x));
}
SP1_FN int __popcll(ulong x) {
    return int(metal::popcount(x));
}
/// Leading zeros; 32 for 0, as CUDA.
SP1_FN int __clz(uint x) {
    return int(metal::clz(x));
}
SP1_FN int __clzll(ulong x) {
    return int(metal::clz(x));
}
SP1_FN uint __brev(uint x) {
    return metal::reverse_bits(x);
}
SP1_FN ulong __brevll(ulong x) {
    return metal::reverse_bits(x);
}
/// 1-based index of the least significant set bit, 0 for 0.
SP1_FN int __ffs(uint x) {
    return x == 0 ? 0 : int(metal::ctz(x)) + 1;
}
SP1_FN int __ffsll(ulong x) {
    return x == 0 ? 0 : int(metal::ctz(x)) + 1;
}
SP1_FN uint __umulhi(uint a, uint b) {
    return metal::mulhi(a, b);
}
SP1_FN ulong __umul64hi(ulong a, ulong b) {
    return metal::mulhi(a, b);
}
SP1_FN int __mulhi(int a, int b) {
    return metal::mulhi(a, b);
}

// Read-only / cache-global loads are plain loads on Metal.
#define __ldg(p) (*(p))
#define __ldcg(p) (*(p))

// ---------------------------------------------------------------------------------------------
// Fault word (PLAN 3.5, 4.11)
// ---------------------------------------------------------------------------------------------

namespace sp1 {

/// Fault codes, ORed into the launch's fault word. Kernel-specific codes start at
/// FAULT_KERNEL_BASE.
enum : uint {
    FAULT_ASSERT = 1u << 0,  // an SP1_ASSERT failed (CUDA `assert`)
    FAULT_TRAP = 1u << 1,  // SP1_TRAP (CUDA `__trap`: an unreachable case was reached)
    FAULT_INDEX = 1u << 2,  // clamp_index clamped an out-of-range index
    FAULT_SIMD = 1u << 3,  // require_simd32: the SIMD-group is not 32 wide
    FAULT_SHAPE = 1u << 4,  // a launch-shape precondition of the kernel does not hold
    FAULT_KERNEL_BASE = 1u << 8,
};

/// The launch's fault word (SP1_FAULT_ARG). A copyable handle: pass it by value to helpers that
/// may fault. The host reads the word after the launch's command buffer completes; non-zero fails
/// the request with the kernel's name (H1c). Raising costs one atomic OR and happens only on the
/// failure path, so a check that holds costs a compare and a branch.
struct fault {
    device metal::atomic_uint* word;

    SP1_FN void raise(uint code) const thread {
        metal::atomic_fetch_or_explicit(word, code, metal::memory_order_relaxed);
    }

    /// `cond`, raising `code` when it is false.
    SP1_FN bool check(bool cond, uint code) const thread {
        if (!cond) {
            raise(code);
        }
        return cond;
    }
};

/// `i` when `i < n`, else the last valid index (0 when n is 0), raising FAULT_INDEX. For
/// untrusted indices (PLAN 4.11): the kernel keeps running after a fault, so it must not read
/// out of range. With n == 0 the caller must not read at all.
SP1_FN uint clamp_index(thread const fault& f, uint i, uint n) {
    if (i < n) {
        return i;
    }
    f.raise(FAULT_INDEX);
    return n == 0 ? 0u : n - 1;
}

/// True when the SIMD-group is 32 wide (always on Apple GPUs); raises FAULT_SIMD otherwise. For
/// kernels whose warp logic assumes 32 lanes (`simd32` in the kernel table).
SP1_FN bool require_simd32(thread const fault& f, uint simd_width) {
    return f.check(simd_width == SP1_WARP_SIZE, FAULT_SIMD);
}

}  // namespace sp1

/// The `sp1::fault` of a kernel that takes SP1_FAULT_ARG.
#define SP1_FAULT (::sp1::fault{sp1_fault_word})
/// CUDA `assert(cond)`: raises FAULT_ASSERT on `f` (a `sp1::fault`) when `cond` is false, and
/// evaluates to `cond`. The thread continues: guard what follows (`if (!SP1_ASSERT(...)) return;`).
#define SP1_ASSERT(f, ...) ((f).check(bool(__VA_ARGS__), ::sp1::FAULT_ASSERT))
/// CUDA `__trap()`: raises FAULT_TRAP on `f`. The thread continues: return after it.
#define SP1_TRAP(f) ((f).raise(::sp1::FAULT_TRAP))

// ---------------------------------------------------------------------------------------------
// Pointer tables in device memory (PLAN 3.3, E3)
// ---------------------------------------------------------------------------------------------

/// One device pointer in a device-memory table. `device T* device*` does not compile in any MSL
/// version, so CUDA's `T**` arguments become `device const PtrBox<T>*` (the table holds each
/// pointer's 8-byte `gpuAddress`; `PtrBox<const T>` for read-only targets). Every buffer a table
/// points into must be resident (the runtime's residency set does it).
template <typename T>
struct PtrBox {
    device T* p;
};
static_assert(sizeof(PtrBox<uint>) == 8, "a PtrBox is one 64-bit gpuAddress");

namespace sp1 {

/// A device pointer from a 64-bit `gpuAddress` (a `device const ulong*` address table, or a u64
/// field).
template <typename T>
SP1_FN device T* ptr_from_addr(ulong addr) {
    return reinterpret_cast<device T*>(addr);
}

}  // namespace sp1

// ---------------------------------------------------------------------------------------------
// Cooperative groups (the SP1_PORTABLE shim of gpu_compat.cuh, with CUDA's semantics)
// ---------------------------------------------------------------------------------------------

namespace cooperative_groups {

/// CUDA `cg::thread_block`.
struct thread_block {
    uint rank;
    uint lane;
    uint3 dim;

    SP1_FN uint size() const thread { return dim.x * dim.y * dim.z; }
    /// The linear thread index (x fastest), as CUDA.
    SP1_FN uint thread_rank() const thread { return rank; }
    SP1_FN void sync() const thread {
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
};

/// CUDA `cg::this_thread_block()`. MSL has no index globals, so it takes the launch context
/// (`cg::this_thread_block(SP1_LAUNCH_CTX)`).
SP1_FN thread_block this_thread_block(thread const sp1::launch_ctx& ctx) {
    return thread_block{ctx.rank, ctx.lane, ctx.blockDim};
}

/// CUDA `cg::thread_block_tile<Size>` for Size a power of two up to 32. A tile is `Size`
/// consecutive threads of the block's linear order, which on Apple GPUs are consecutive lanes of
/// one SIMD-group (the threadgroup's linear order fills SIMD-groups in order; tested by F3). The
/// block must be a whole number of SIMD-groups (the launch check of `simd32` kernels), so every
/// tile is full.
template <uint Size>
struct thread_block_tile {
    static_assert(Size >= 1 && Size <= 32 && (Size & (Size - 1)) == 0,
                  "a tile is a power of two of at most 32 threads");

    uint block_rank;
    uint lane;
    uint block_size;

    static constexpr SP1_FN uint size() { return Size; }
    static constexpr SP1_FN uint num_threads() { return Size; }
    SP1_FN uint thread_rank() const thread { return block_rank & (Size - 1); }
    /// The tile's index in the block.
    SP1_FN uint meta_group_rank() const thread { return block_rank / Size; }
    /// The number of tiles in the block.
    SP1_FN uint meta_group_size() const thread { return (block_size + Size - 1) / Size; }
    /// A tile barrier. On CUDA it is a warp barrier, so it orders shared memory too; on Apple GPUs
    /// a SIMD-group barrier does not order threadgroup memory between lanes everywhere (item SB1,
    /// see `__syncwarp`), so a call does not compile. Use `block.sync()` in uniform control flow,
    /// or the tile's shuffles.
    template <bool kSb1 = false>
    SP1_FN void sync() const thread {
        static_assert(kSb1, "item SB1: no SIMD-group barrier on Metal; use block.sync() in uniform "
                            "control flow, or exchange through the tile's shuffles");
    }

    template <typename T>
    SP1_FN T shfl(T v, uint src_rank) const thread {
        return sp1::shuffle_seg(v, src_rank, lane, Size);
    }
    template <typename T>
    SP1_FN T shfl_down(T v, uint delta) const thread {
        return sp1::shuffle_down_seg(v, delta, lane, Size);
    }
    template <typename T>
    SP1_FN T shfl_up(T v, uint delta) const thread {
        return sp1::shuffle_up_seg(v, delta, lane, Size);
    }
    template <typename T>
    SP1_FN T shfl_xor(T v, uint lane_mask) const thread {
        return sp1::shuffle_xor_seg(v, lane_mask, lane, Size);
    }
    /// The mask of this tile's lanes, in tile-rank order.
    static constexpr SP1_FN uint lane_mask() {
        return Size == 32 ? 0xffffffffu : (1u << (Size & 31u)) - 1u;
    }
    /// Bit r set iff the thread of tile rank r votes true (CUDA's tile ballot).
    SP1_FN uint ballot(bool pred) const thread {
        uint all = uint((metal::simd_vote::vote_t)metal::simd_ballot(pred));
        return (all >> (lane & ~(Size - 1) & 31u)) & lane_mask();
    }
    SP1_FN bool any(bool pred) const thread { return ballot(pred) != 0; }
    SP1_FN bool all(bool pred) const thread { return ballot(pred) == lane_mask(); }
};

/// CUDA `cg::tiled_partition<Size>(block)`.
template <uint Size>
SP1_FN thread_block_tile<Size> tiled_partition(thread const thread_block& block) {
    return thread_block_tile<Size>{block.rank, block.lane, block.size()};
}

/// A sub-tile of a tile (`cg::tiled_partition<4>(warp)`), as CUDA.
template <uint Size, uint Parent>
SP1_FN thread_block_tile<Size> tiled_partition(thread const thread_block_tile<Parent>& parent) {
    static_assert(Size <= Parent, "a sub-tile is no larger than its parent");
    // Ranks within the parent, as CUDA: thread_rank() is the rank in the sub-tile and
    // meta_group_rank() the sub-tile's index in the parent.
    return thread_block_tile<Size>{parent.thread_rank(), parent.lane, Parent};
}

/// CUDA `cg::plus<T>`.
template <typename T>
struct plus {
    SP1_FN T operator()(T a, T b) const thread { return a + b; }
};

/// CUDA `cg::reduce(group, val, op)`: every thread of the tile gets op over the tile's values
/// (CUDA's contract; HIP's shim returns it in rank 0 only). An xor butterfly: lane order differs
/// from CUDA's internal tree, which is exact for the operations the kernels reduce with
/// (KoalaBear field addition, integer add/min/max/xor). A non-associative op (floating point) may
/// differ in the last bits from CUDA.
template <uint Size, typename T, typename Op>
SP1_FN T reduce(thread const thread_block_tile<Size>& group, T val, Op op) {
    // @sp1-loop: unrolled butterfly on one by-value T, no private array
    _Pragma("unroll") for (uint offset = Size / 2; offset > 0; offset /= 2) {
        val = op(val, group.shfl_xor(val, offset));
    }
    return val;
}

}  // namespace cooperative_groups

namespace cg = cooperative_groups;
