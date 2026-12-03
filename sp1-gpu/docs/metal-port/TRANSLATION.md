# Porting an SP1 CUDA kernel to MSL: checklist

Binding for every kernel item (K, X, I, B, kernel PAR items). It turns PLAN section 4 into steps and
names the helpers in `crates/sys/metal/include/compat.h` (item F3). Paths are relative to
`sp1-gpu/crates/` unless they are absolute. When this file and PLAN.md disagree, PLAN.md (with its
errata) wins; say so in your item note.

## 1. Before writing code

- [ ] Port from the **portable path** (`#ifdef SP1_PORTABLE`, the HIP/SYCL code), never from the PTX
      path. Where SYCL and HIP differ, read both; SYCL (`include/runtime/gpu_backend.cuh`) has the
      clearest CUDA semantics for shuffles and atomics.
- [ ] Find the getters your kernels implement in `sys/src/*.rs` and their entry in
      `sys/src/metal/kernels/table.rs` (`module`, `usage`). Live getters first.
- [ ] Find the existing Rust tests that exercise the kernels (T3) and the CPU reference
      (p3/slop) you will compare against (G-BX).
- [ ] Note every `__shared__` size, `__launch_bounds__`, warp assumption, atomic and grid-wide wait
      in the kernel. Each one has a rule below.

## 2. File skeleton

Kernels go in `sys/metal/kernels/<module>.metal` (one file per W1/W2 row; the row names it).
Shared headers go in `sys/metal/include/` (fields: F1/F2; compat: F3).

```c++
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"

using namespace metal;

// One struct per kernel: every CUDA parameter, in CUDA's order (PLAN 3.3).
template <typename F>
struct FoldParams {
    device F* out;
    const device F* in;
    uint n;
};

template <typename F>
SP1_LAUNCH_BOUNDS(256)
kernel void fold(constant FoldParams<F>& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS) {
    for (uint i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += blockDim.x * gridDim.x) {
        p.out[i] = p.in[2 * i] + p.in[2 * i + 1];
    }
}

// @sp1-kernel fold_koala_bear_kernel args=ptr,ptr,u32
template [[host_name("fold_koala_bear_kernel")]] kernel void fold<kb31_t>(
    constant FoldParams<kb31_t>& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS);
```

Then run `python3 tools/metal/gen_kernel_table.py` and commit the regenerated table (on a merge
conflict, regenerate it; never merge `table.rs` by hand). The annotation format is in
`docs/metal-port/notes/H2.md` ("Annotation format").

## 3. Mapping

### Kernels and parameters

| CUDA | Metal | Notes |
|---|---|---|
| `__global__ void k(T* a, uint n)` | `kernel void k(constant P& p [[buffer(0)]], SP1_KERNEL_INDEX_ARGS)` with `struct P { device T* a; uint n; };` | The generator checks `args=` against `P`'s fields. No other `[[buffer(n)]]` parameter. `__global__` does not compile with compat.h (the error names the fix). |
| `threadIdx`, `blockIdx`, `blockDim`, `gridDim` | the same names, from `SP1_KERNEL_INDEX_ARGS` (`uint3`) | Only in the kernel body. Device helpers take a `sp1::launch_ctx` (`const sp1::launch_ctx ctx = SP1_LAUNCH_CTX;`), which also has `rank` (linear thread index), `lane`, `simd_width`, `global_x()`, `grid_stride_x()`. |
| `__launch_bounds__(N)` | `SP1_LAUNCH_BOUNDS(N)` between `template <...>` and `kernel void` (right before `kernel void`) | N must be a literal (the generator reads it). The PSO limit can be lower; the host checks it on every launch. |
| template kernel + `extern "C" void* getter() { return (void*)k<T>; }` | explicit instantiation with `[[host_name("<getter>")]]` and `// @sp1-kernel <getter> ...` | The getter itself is generated in Rust. |
| `T** ptrs` argument | `const device PtrBox<T>* ptrs` (or `device const ulong*` + `sp1::ptr_from_addr<T>(a)`) | `device T* device*` does not compile in any MSL version (E3). The table holds 8-byte `gpuAddress`es. |
| pointer inside a struct in device memory (`JaggedMle`, `ChipLayout`) | `device T*` field, filled with the `gpuAddress` | Works only if the target buffer is resident: the allocator's residency set does it (H1e). Do not bind it. |
| `__constant__ T tbl[N] = {...}` | program-scope `constant T tbl[N] = {...};` | Set at run time (`cudaMemcpyToSymbol`): a `Params` field or a device buffer. |
| by-value struct argument | a field of `P` of that struct type; `bytes:<size>:<align>[:ptrs]` in `args=` | `:ptrs` when it holds device pointers. |
| `size_t` / `unsigned long long` | `ulong` (`size_t` is 64-bit in MSL too) | `u64` in `args=`. |
| `uint3`/`float3` inside a struct shared with the host | `packed_uint3` or three scalars | MSL `uint3` is 16 bytes and 16-byte aligned; CUDA's is 12 and 4. |

### Shared memory

| CUDA | Metal |
|---|---|
| `extern __shared__ T s[]` / `SP1_EXTERN_SHARED(T, s)` | kernel parameter `SP1_SMEM_ARG`, then `SP1_EXTERN_SHARED(T, s);` (a `threadgroup T*`, 16-byte aligned) |
| `__shared__ T s[N]` / `SP1_SHARED_ARRAY(T, s, [N])` | `SP1_SHARED_ARRAY(T, s, [N]);` at **kernel scope** (MSL rejects threadgroup variables in helpers: pass a `threadgroup T*` down) |
| `__shared__ T v` / `SP1_SHARED_VAR(T, v)` | `SP1_SHARED_VAR(T, v);` at kernel scope |

- [ ] Static plus dynamic threadgroup memory ≤ **32 KB** (PLAN 4.5). Kernels sized for 48–96 KB are
      re-tiled or split; the host rejects oversize launches, because oversize silently corrupts.
- [ ] Put the static bytes in the annotation's `tg=`; the GPU test compares it with the PSO.
- [ ] Metal requires the dynamic size to be a multiple of 16 bytes; the launch path (H1c) rounds
      it up, so size per-thread offsets from the CUDA value, not the rounded one.
- [ ] Threadgroup variables have no initialiser: initialise them in the kernel, then barrier.

### Barriers, fences, warps

| CUDA | Metal (compat.h) |
|---|---|
| `__syncthreads()`, `block.sync()` | the same (`threadgroup_barrier(mem_threadgroup)`) |
| `__syncthreads()` where threads exchange through **device** memory | `__syncthreads_device()` |
| `__syncwarp()`, `tile.sync()`, `__syncwarp_device()` | **no Metal spelling (item SB1); they do not compile.** A SIMD-group barrier does not order threadgroup memory between the lanes of one SIMD-group on every Apple GPU (M2 / applegpu_g14: risc0's NTT transposes ordered that way were wrong at random elements; risc0 `f402661b0`). Rewrite the exchange: `__syncthreads()` where every thread of the threadgroup reaches it in uniform control flow, or registers exchanged with `simd_shuffle*` (challenger.h's `WarpDuplex`). Exchanges with no barrier that rely on warp lockstep are wrong for the same reason. `metal_audit.py` fails any `simdgroup_barrier` (`sbar`). |
| `__threadfence()` | the same (device-scope seq_cst fence; the probed last-threadgroup pattern) |
| `__threadfence_block()` | the same |
| `warpSize`, `SP1_WARP_SIZE` | 32 (`static_assert`ed). Mark the kernel `simd32` in its annotation when it assumes 32 lanes; call `sp1::require_simd32(f, sp1_simd_width)` if a wrong width would corrupt rather than just slow down. |
| `__shfl_sync/__shfl_down_sync/__shfl_up_sync/__shfl_xor_sync(mask, v, x)`, HIP `__shfl*(v, x)` | the same, **full 32 lanes only**, any type whose size is a multiple of 4 bytes (shuffled word by word). There is no `width` argument: a sub-warp width must go through a tile. |
| `__ballot_sync`, `__any_sync`, `__all_sync`, `__ballot`, `__any`, `__all`, `__activemask` | the same |
| `cg::this_thread_block()` | `cg::this_thread_block(ctx)` (`ctx` = `SP1_LAUNCH_CTX`) |
| `cg::tiled_partition<N>(block)`, `cg::tiled_partition<N>(tile)` | the same; N a power of two ≤ 32. `thread_rank`, `meta_group_rank`, `meta_group_size`, `size`, `sync`, `shfl`, `shfl_down`, `shfl_up`, `shfl_xor`, `ballot`, `any`, `all` follow CUDA, including the segment rule (a source outside the caller's N-lane segment returns the caller's own value). |
| `cg::reduce(tile, v, cg::plus<T>())` | the same. **Every** lane gets the total (CUDA's contract; HIP's shim gave only rank 0 a valid value). The order is an xor butterfly: exact for field addition and integer ops; do not use it for floating point. |
| `cg::reduce_update_async`, `cg::this_grid()`, `grid.sync()` | not provided. Use the portable path's CAS loop, and multi-pass instead of grid sync (PLAN non-goals). |

- [ ] Every lane of the SIMD-group executes each shuffle and vote (no shuffle inside a divergent
      branch). Tiles need the block to be a whole number of SIMD-groups; a `simd32` kernel's launch
      check enforces it.
- [ ] Check every shuffle source lane is in range (PLAN 4.8 audit). compat.h clamps full-warp
      `shfl` sources modulo 32 and keeps CUDA's out-of-range rule for `down`/`up`/`xor`, but the
      CUDA code's intent still has to hold.

### Atomics and inter-threadgroup waits

| CUDA | Metal (compat.h) |
|---|---|
| `atomicAdd/Sub/Max/Min/And/Or/Xor/Exch/CAS` on 32-bit `unsigned`/`int` in global or shared memory | the same names: relaxed, on `device` or `threadgroup` `uint*`/`int*` (or `atomic_uint*`/`atomic_int*`), returning the old value. `atomicCAS` is strong (it retries MSL's spurious weak failures). |
| 64-bit atomics | do not exist (PLAN 4.12): a `ulong*` overload is a compile error. Use a 32-bit pair or multi-pass. |
| `atomicAdd` on a field value | not allowed for anything that reaches the transcript, unless order-independent (field addition through a CAS loop is). PLAN 4.13. |

- [ ] **Ticketed look-back** (a dynamic ticket from an atomic counter, waiting only on lower tickets)
      is allowed, with a multi-pass fallback behind `SP1_METAL_LOOKBACK=multipass` (PLAN 4.9).
- [ ] **Never spin on a static `threadgroup_position_in_grid`** (deadlocks or wrong results).
- [ ] Last-threadgroup counters: `__threadfence()` before taking the ticket and again in the last
      threadgroup before reading the partials. Without the first fence the test kernel
      `f3_fence` reads stale partials (F3's positive control).

### Integer intrinsics and loads

`__popc`, `__popcll`, `__clz`, `__clzll`, `__brev`, `__brevll`, `__ffs`, `__ffsll`, `__umulhi`,
`__umul64hi`, `__mulhi` have CUDA semantics (`__clz(0)` = 32, `__ffs(0)` = 0). `__ldg(p)` and
`__ldcg(p)` are plain loads. `__int128` must not appear in kernel code (it crashes the AGX
compiler service at PSO creation; G-IR greps for `i128`). `asm`/PTX has no equivalent: that is why
you port the portable path.

### Faults instead of assert, trap and printf

| CUDA | Metal |
|---|---|
| `assert(cond)` | `SP1_ASSERT(f, cond)`: raises `sp1::FAULT_ASSERT` and evaluates to `cond`. The thread continues, so guard what follows (`if (!SP1_ASSERT(f, ok)) return;`). Plain `assert` does not compile with compat.h. |
| `__trap()` | `SP1_TRAP(f);` then `return` (or a safe value). |
| an untrusted index (from data, not from the launch shape) | `sp1::clamp_index(f, i, n)`: in range, or the last index plus `FAULT_INDEX`. |
| a kernel-specific invariant | `f.check(cond, sp1::FAULT_KERNEL_BASE << k)` |
| `printf` | removed (compat.h makes it a no-op). |

`f` is a `sp1::fault`: the kernel takes `SP1_FAULT_ARG` and does `const sp1::fault f = SP1_FAULT;`,
then passes `f` by value to helpers that can fault. The fault word is buffer index 30
(`SP1_FAULT_BUFFER_INDEX`); the runtime binds the launch's own word there on every dispatch and
fails the request with the kernel's name when it is non-zero (H1c). Raising is one atomic OR, on
the failure path only.

### Functions and C++

| CUDA | Metal |
|---|---|
| `__device__`, `__forceinline__`, `__device__ __forceinline__` | the same spelling: they become `SP1_FN` (always_inline, internal linkage) |
| `__host__` | removed |
| `__noinline__` | `SP1_NOINLINE_FN` (internal linkage), only with a measured reason and the R17 defences below. Plain `__noinline__` does not compile. |
| `__align__(n)` | `alignas(n)` (compat.h maps it) |
| `__restrict__` | removed |
| lambdas | allowed under `-std=metal3.2`, but a lambda in a loop is an R17 suspect: it needs the IR and stress gates. Prefer an always_inline functor (`struct Op { SP1_FN T operator()(T a, T b) const thread {...} };`). |
| member functions | `this` is in the `thread` address space: copy a `device`/`constant`/`threadgroup` element to a thread value before calling a non-compound member (F1's `constant` copy rule). |
| `std::array`, `cuda::std::*`, `<cstdint>` | MSL has `uint32_t`/`uint64_t`; no `std::`. Use plain arrays or a small struct. |

## 4. R17/R18 defences (PLAN 4.4)

- [ ] No out-of-line by-value aggregate operations (field ops are `SP1_FN`/`KB31_FN`).
- [ ] No non-unrolled loop that calls a noinline function and stores the last element of a private
      array (the R17 hazard: the next read can return the previous value). Unroll, store before the
      call, or keep the array out of private memory.
- [ ] No two 32-byte loads into a private matrix in an outlined helper.
- [ ] Every helper in a header has internal linkage (R17b: the metallib linker binds a shared
      helper to the first `.air`'s version). `SP1_FN` and `KB31_FN` do it; a `static constexpr`
      member function needs `SP1_FN` too (F3 found one without it at -O0).
- [ ] Default constructors of field types stay trivial (no zeroing loop).

## 5. Determinism (PLAN 4.13)

- [ ] Reductions are fixed trees (tile butterfly, then a fixed threadgroup tree, then a fixed
      cross-threadgroup pass). No order-dependent accumulation of anything that reaches the
      transcript.
- [ ] Atomics only for counters whose values do not reach the transcript, or with order-independent
      results.
- [ ] The PoW grind is the one sanctioned race (first witness wins); in deterministic-grind test
      mode it is a fixed-tree minimum (X2).

## 6. Gates for each kernel (PLAN section 7)

| Gate | What to run |
|---|---|
| G-BX | the T3 Rust tests of the crate, or a new test against p3/slop, on random plus edge shapes (n = 1, 31/32/33, powers of two ±1, the largest tier), reporting the first difference |
| G-DET | the same test 20 times (identical outputs); R17-shaped code (lambda in a loop, large private arrays, the zerocheck interpreter) also 1,000 times through `run_stress.sh` (T1) with a positive control that must fail |
| G-IR | `emit_ir.sh` + `ir_scan.py --fail-tiers ASP` (T1) at -O2/-O0/-Oz and with `-DSP1_FN='inline __attribute__((internal_linkage))'` (and the same for `KB31_FN`), `--scan-loops`, `--scan-metallib`, no `i128`; `metal_audit` for 32 KB and shuffle ranges. Until T1 lands: `metal -S -emit-llvm` at those levels with `-mmacosx-version-min=26.0`, `grep i128`, and check that every non-kernel `define` is `internal`. |
| G-VAL | one run under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1`: no validation errors, a zero fault word |
| G-MEM | peak GPU-resident bytes of the test, in the item note |
| G-REV | the note says what was ported from which CUDA/HIP/SYCL lines, what was verified vs assumed, and the PARITY.md rows |

Run every GPU test under `~/zkminer/bin/gpu-run --light` (or plain `gpu-run` for anything bigger),
with memguard running.

## 7. Known toolchain limits (macOS 27.2, M5 Max, metal 32023.922)

- **Shader validation + -O0 + any device atomic**: `newComputePipelineState` fails with
  `XPC_ERROR_CONNECTION_INTERRUPTED` (the compiler service crashes), with or without compat.h.
  -O2 and -Oz are fine under validation; -O0 is fine without validation. Run G-VAL on the -O2
  build. Reproducer: `/Users/user/zkminer/scratch/sp1/W1/F3/val-crash/README.md` (F3).
- `-std=metal3.1` rejects lambdas; use 3.2 (the build's flag).
- A program-scope `constant` array of a class type needs a `constexpr` constructor (F1's
  `kb31_t(int)`).
- `[[max_total_threads_per_threadgroup]]` must come before `kernel void`.

## 8. Review checklist (copy into the item note)

- [ ] Ported from the portable path; CUDA/HIP/SYCL line ranges cited.
- [ ] One `Params` struct per kernel, `args=` and `tg=` correct, generator rerun, table committed.
- [ ] Threadgroup memory ≤ 32 KB; shuffles uniform and in range; `simd32` set where 32 lanes are assumed.
- [ ] No grid sync, no static-index spin, no 64-bit atomic, no `__int128`, no printf.
- [ ] Asserts and traps are fault-word checks; untrusted indices clamped.
- [ ] Reductions fixed-order; nothing order-dependent reaches the transcript.
- [ ] R17/R18 defences hold; every header helper has internal linkage.
- [ ] G-BX, G-DET, G-IR, G-VAL, G-MEM results in the note.
