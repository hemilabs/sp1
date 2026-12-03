// Basic element-wise kernels of the Metal backend (docs/metal-port/PLAN.md section 6, W1 row K1):
// add / add-assign, the generic sum, and the transposes.
//
// Ported from the CUDA sources (there is no PTX path in them; HIP and SYCL compile the same code):
// - `sys/lib/algebra/algebra.cu:9-41`       addKernel, addAssignKernel and their 6 getters;
// - `sys/lib/sum_and_reduce/sum.cu:8-27`    sumKernel and its 3 getters;
// - `sys/lib/transpose/transpose.cu:8-102`  transpose_kernel_tiled, transpose_array_kernel and
//                                           their 5 getters (the untiled transpose_kernel has no
//                                           getter and is not ported).
//
// Every parameter keeps its CUDA type (size_t -> ulong), and every index is computed in 64 bits
// as on CUDA. Grid strides are `blockDim * gridDim` in 64 bits (CUDA computes them in 32 bits; the
// launch check keeps grid * block per dimension at most 2^32, where a 32-bit product would wrap to
// 0 and never end the loop).
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

using namespace metal;

// ---------------------------------------------------------------------------------------------
// add: c[i] = a[i] + b[i] (algebra.cu:9-14) and sum: C[i] = A[i] + B[i] (sum.cu:8-19)
// ---------------------------------------------------------------------------------------------

// addKernel<U, T>(U* a, T* b, U* c, size_t n). With U = ext and T = kb31 (the `base_ext` getter)
// the base element is added to the first coefficient, as CUDA's `ext + kb31`.
template <typename U, typename T>
struct AddParams {
    const device U* a;
    const device T* b;
    device U* c;
    ulong n;
};

template <typename U, typename T>
kernel void add_kernel(constant AddParams<U, T>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride element loop; scalar loads/stores, field ops inline, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < p.n; i += stride) {
        const U a = p.a[i];
        const T b = p.b[i];
        p.c[i] = a + b;
    }
}

// The u32 instantiation's `+` wraps mod 2^32, as CUDA's uint32_t addition.
// @sp1-kernel addKernelu32Ptr args=ptr,ptr,ptr,u64
template [[host_name("addKernelu32Ptr")]] kernel void add_kernel<uint, uint>(
    constant AddParams<uint, uint>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel add_koala_bear_kernel args=ptr,ptr,ptr,u64
template [[host_name("add_koala_bear_kernel")]] kernel void add_kernel<kb31_t, kb31_t>(
    constant AddParams<kb31_t, kb31_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel add_koala_bear_ext_ext_kernel args=ptr,ptr,ptr,u64
template [[host_name("add_koala_bear_ext_ext_kernel")]] kernel void
add_kernel<kb31_extension_t, kb31_extension_t>(
    constant AddParams<kb31_extension_t, kb31_extension_t>& p [[buffer(0)]],
    SP1_GRID_INDEX_ARGS);
// @sp1-kernel add_koala_bear_base_ext_kernel args=ptr,ptr,ptr,u64
template [[host_name("add_koala_bear_base_ext_kernel")]] kernel void
add_kernel<kb31_extension_t, kb31_t>(constant AddParams<kb31_extension_t, kb31_t>& p [[buffer(0)]],
                                     SP1_GRID_INDEX_ARGS);

// sumKernel<F>(F* A, F* B, F* C, size_t N): the same operation as addKernel<F, F>; a kernel of its
// own so each getter keeps its CUDA name.
template <typename F>
struct SumParams {
    const device F* A;
    const device F* B;
    device F* C;
    ulong N;
};

template <typename F>
kernel void sum_kernel(constant SumParams<F>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride element loop; scalar loads/stores, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < p.N; i += stride) {
        const F a = p.A[i];
        const F b = p.B[i];
        p.C[i] = a + b;
    }
}

// @sp1-kernel sum_kernel_u32 args=ptr,ptr,ptr,u64
template [[host_name("sum_kernel_u32")]] kernel void sum_kernel<uint>(
    constant SumParams<uint>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel sum_kernel_felt args=ptr,ptr,ptr,u64
template [[host_name("sum_kernel_felt")]] kernel void sum_kernel<kb31_t>(
    constant SumParams<kb31_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel sum_kernel_ext args=ptr,ptr,ptr,u64
template [[host_name("sum_kernel_ext")]] kernel void sum_kernel<kb31_extension_t>(
    constant SumParams<kb31_extension_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// add-assign: a[i] += b (algebra.cu:16-21)
// ---------------------------------------------------------------------------------------------

// addAssignKernel<T>(T* a, T b, size_t n).
template <typename T>
struct AddAssignParams {
    device T* a;
    T b;
    ulong n;
};

template <typename T>
kernel void add_assign_kernel(constant AddAssignParams<T>& p [[buffer(0)]],
                              SP1_GRID_INDEX_ARGS) {
    // The scalar is copied to a thread value first (F1's `constant` copy rule).
    const T b = p.b;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride element loop; in-place device update, no private array
    for (ulong i = ulong(blockDim.x) * blockIdx.x + threadIdx.x; i < p.n; i += stride) {
        p.a[i] += b;
    }
}

// @sp1-kernel add_assign_koala_bear_kernel args=ptr,felt,u64
template [[host_name("add_assign_koala_bear_kernel")]] kernel void add_assign_kernel<kb31_t>(
    constant AddAssignParams<kb31_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel add_assign_koala_bear_ext_kernel args=ptr,ext,u64
template [[host_name("add_assign_koala_bear_ext_kernel")]] kernel void
add_assign_kernel<kb31_extension_t>(constant AddAssignParams<kb31_extension_t>& p [[buffer(0)]],
                                    SP1_GRID_INDEX_ARGS);

// ---------------------------------------------------------------------------------------------
// Transposes (transpose.cu)
// ---------------------------------------------------------------------------------------------

// Both transposes take (in, out, dimX, dimY, dimZ).
template <typename T>
struct TransposeParams {
    const device T* in;
    device T* out;
    ulong dimX;
    ulong dimY;
    ulong dimZ;
};

// transpose_kernel_tiled (transpose.cu:31-59): for each of the dimZ matrices,
// out[y * dimX + x] = in[x * dimY + y]. Launched with block (32, 8, 1) and grid
// (ceil(dimX / 32), ceil(dimY / 32), dimZ) (cuda/src/tensor/transpose.rs); each block moves one
// 32 x 32 tile through threadgroup memory.
//
// CUDA pads the tile to 32 x 33 elements against bank conflicts. That is 16,896 bytes for the
// extension field, and Metal's shader validation doubles a kernel's static threadgroup memory
// (H1c note: 16 KiB reports 32 KiB under MTL_SHADER_VALIDATION), which would push it past the
// 32 KiB limit and fail G-VAL. The tile here is 32 x 32 with the column XOR-swizzled by the row
// (element (r, c) at r * 32 + (c ^ r)): the same conflict-free access pattern in 16,384 bytes. The
// mapping is a bijection per row, so the result is CUDA's exactly.
SP1_FN uint transpose_tile_index(uint row, uint col) {
    return row * 32u + (col ^ row);
}

template <typename T>
SP1_LAUNCH_BOUNDS(256)
kernel void transpose_tiled(constant TransposeParams<T>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    SP1_SHARED_ARRAY(T, tile, [32 * 32]);
    const ulong z = blockIdx.z;
    // Uniform per threadgroup: the whole group returns, so no barrier is skipped by part of it.
    if (z >= p.dimZ) {
        return;
    }
    const ulong dimX = p.dimX;
    const ulong dimY = p.dimY;
    const device T* in = p.in + z * dimX * dimY;
    device T* out = p.out + z * dimX * dimY;
    const ulong x0 = ulong(blockIdx.x) * 32, y0 = ulong(blockIdx.y) * 32;
    // @sp1-loop: 4 fixed iterations (unrolled), element copy into threadgroup memory
    _Pragma("unroll") for (uint k = 0; k < 32; k += 8) {
        const ulong x = x0 + threadIdx.y + k, y = y0 + threadIdx.x;
        if (x < dimX && y < dimY) {
            tile[transpose_tile_index(threadIdx.y + k, threadIdx.x)] = in[x * dimY + y];
        }
    }
    __syncthreads();
    // @sp1-loop: 4 fixed iterations (unrolled), element copy out of threadgroup memory
    _Pragma("unroll") for (uint k = 0; k < 32; k += 8) {
        const ulong y = y0 + threadIdx.y + k, x = x0 + threadIdx.x;
        if (x < dimX && y < dimY) {
            out[y * dimX + x] = tile[transpose_tile_index(threadIdx.x, threadIdx.y + k)];
        }
    }
}

// @sp1-kernel transpose_kernel_koala_bear args=ptr,ptr,u64,u64,u64 tg=4096
template [[host_name("transpose_kernel_koala_bear")]] kernel void transpose_tiled<kb31_t>(
    constant TransposeParams<kb31_t>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel transpose_kernel_u32 args=ptr,ptr,u64,u64,u64 tg=4096
template [[host_name("transpose_kernel_u32")]] kernel void transpose_tiled<uint>(
    constant TransposeParams<uint>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel transpose_kernel_koala_bear_extension args=ptr,ptr,u64,u64,u64 tg=16384
template [[host_name("transpose_kernel_koala_bear_extension")]] kernel void
transpose_tiled<kb31_extension_t>(constant TransposeParams<kb31_extension_t>& p [[buffer(0)]],
                                  SP1_GRID_INDEX_ARGS);

// transpose_array_kernel<T, N> (transpose.cu:61-84) on rows of N = 8 elements (digests):
// out[(z * dimX * dimY) + x * dimY + y] = in[(z * dimX * dimY) + y * dimX + x], row by row.
//
// Kept exactly as CUDA, including two of its quirks:
// - the index convention is the opposite of the tiled kernel's (it reads `in` as dimY x dimX);
// - the x loop strides by `blockDim.y * gridDim.y` and the y loop by `blockDim.x * gridDim.x`
//   (swapped). The Rust launch (block (32, 32, 1), grid (ceil(dimX / 32), ceil(dimY / 32), dimZ))
//   covers every (x, y) with the first iteration; a swapped stride can only make a thread copy a
//   further row that another thread copies too, with the same value.
template <typename T>
struct DigestRow {
    T v[8];
};

template <typename T>
kernel void transpose_array(constant TransposeParams<DigestRow<T>>& p [[buffer(0)]],
                            SP1_GRID_INDEX_ARGS) {
    const ulong startX = ulong(blockIdx.x) * blockDim.x + threadIdx.x;
    const ulong startY = ulong(blockIdx.y) * blockDim.y + threadIdx.y;
    const ulong gridStrideX = ulong(blockDim.y) * gridDim.y;
    const ulong gridStrideY = ulong(blockDim.x) * gridDim.x;
    const ulong startZ = ulong(blockIdx.z) * blockDim.z + threadIdx.z;
    const ulong gridStrideZ = ulong(blockDim.z) * gridDim.z;
    const ulong dimX = p.dimX, dimY = p.dimY, dimZ = p.dimZ;

    // Grid-stride loops copying one 32-byte row per step, device to device through a by-value
    // struct.
    // @sp1-loop: grid-stride row copy, no call, no private array
    for (ulong idxX = startX; idxX < dimX; idxX += gridStrideX) {
        // @sp1-loop: as above
        for (ulong idxY = startY; idxY < dimY; idxY += gridStrideY) {
            // @sp1-loop: as above
            for (ulong idxZ = startZ; idxZ < dimZ; idxZ += gridStrideZ) {
                p.out[idxZ * dimX * dimY + idxX * dimY + idxY] =
                    p.in[idxZ * dimX * dimY + idxY * dimX + idxX];
            }
        }
    }
}

// @sp1-kernel transpose_kernel_koala_bear_digest args=ptr,ptr,u64,u64,u64
template [[host_name("transpose_kernel_koala_bear_digest")]] kernel void transpose_array<kb31_t>(
    constant TransposeParams<DigestRow<kb31_t>>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
// @sp1-kernel transpose_kernel_u32_digest args=ptr,ptr,u64,u64,u64
template [[host_name("transpose_kernel_u32_digest")]] kernel void transpose_array<uint>(
    constant TransposeParams<DigestRow<uint>>& p [[buffer(0)]], SP1_GRID_INDEX_ARGS);
