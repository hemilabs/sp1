use std::marker::PhantomData;

use slop_algebra::{AbstractField, Field};
use slop_alloc::CpuBackend;
use slop_alloc::{mem::CopyError, Buffer, HasBackend};
use slop_bn254::{bn254_poseidon2_rc3, Bn254Fr, BNGC};
use slop_challenger::IopCtx;
use slop_merkle_tree::MerkleTreeTcsProof;
use slop_symmetric::{CryptographicHasher, PseudoCompressionFunction};
use slop_tensor::Tensor;
use sp1_gpu_cudart::{
    args,
    sys::{
        merkle_tree::{
            compress_batched_merkle_tree_bn254_kernel,
            compress_batched_merkle_tree_koala_bear_16_kernel,
            compress_batched_small_merkle_tree_koala_bear_16_kernel,
            compress_merkle_tree_bn254_kernel, compress_merkle_tree_koala_bear_16_kernel,
            compress_small_layer_merkle_tree_koala_bear_16_kernel,
            compute_openings_merkle_tree_bn254_kernel,
            compute_openings_merkle_tree_koala_bear_16_kernel,
            compute_paths_merkle_tree_bn254_kernel, compute_paths_merkle_tree_koala_bear_16_kernel,
            leaf_hash_merkle_tree_bn254_kernel, leaf_hash_merkle_tree_koala_bear_16_kernel,
            recompute_bottom_paths_merkle_tree_bn254_kernel,
            recompute_bottom_paths_merkle_tree_koala_bear_16_kernel,
        },
        runtime::{Dim3, KernelPtr},
    },
    CudaError, DeviceTensor, TaskScope,
};
use sp1_primitives::{SP1ExtensionField, SP1Field, SP1GlobalContext};
use thiserror::Error;

use crate::{MerkleTree, MerkleTreeHasher, MERKLE_TRUNCATED_LEVELS, MIN_TRUNCATED_HEIGHT};

/// # Safety
///
/// The implementor must make sure that the kernel signatures are the same as the ones expected
/// by [`MerkleTreeSingleLayerProver`].
pub unsafe trait MerkleTreeSingleLayerKernels<GC: IopCtx>: 'static + Send + Sync {
    fn leaf_hash_kernel() -> KernelPtr;

    fn compress_layer_kernel() -> KernelPtr;

    fn compress_batched_kernel() -> KernelPtr;

    fn compute_paths_kernel() -> KernelPtr;

    fn recompute_bottom_paths_kernel() -> KernelPtr;

    fn compute_openings_kernel() -> KernelPtr;

    /// Optional latency-oriented kernels for small layers, launched with
    /// [`SMALL_LAYER_THREADS_PER_NODE`] threads per node: `compress_small_layer_kernel` for
    /// layers with at most `2^SMALL_LAYER_MAX_LOG` nodes, `compress_batched_small_kernel` for the
    /// top `SMALL_BATCH_LAYERS` layers in one block. `None` keeps the generic launch shapes.
    fn compress_small_layer_kernel() -> Option<KernelPtr> {
        None
    }

    fn compress_batched_small_kernel() -> Option<KernelPtr> {
        None
    }
}

/// Threads per node of the small-layer kernels (one aligned quad of lanes per Poseidon2 state).
const SMALL_LAYER_THREADS_PER_NODE: u32 = 4;
/// Layers with at most `2^SMALL_LAYER_MAX_LOG` nodes use the small-layer kernel.
const SMALL_LAYER_MAX_LOG: usize = 14;
/// The batched small kernel covers layers `SMALL_BATCH_LAYERS - 1 ..= 0` in one 512-thread block.
const SMALL_BATCH_LAYERS: usize = 8;
/// Block size of the one-thread-per-node fast compress kernel.
const FAST_COMPRESS_BLOCK: u32 = 128;
/// Generic path: layers with fewer than `2^GENERIC_BATCH_THRESHOLD` nodes are batched.
const GENERIC_BATCH_THRESHOLD: usize = 7;
/// Generic path: threads of the batched compress launch.
const GENERIC_BATCHED_BLOCK: u32 = 128;
/// Threads per block of the leaf hash, compute-paths and compute-openings launches, and the most
/// threads per query of the bottom-path recompute launch.
const ROW_BLOCK: u32 = 256;
/// The smallest block a Metal launch is fitted to: one SIMD-group, which the quad kernels need.
const MIN_FITTED_BLOCK: u32 = 32;

/// Block sizes and batch depths of the Merkle launches.
///
/// CUDA, HIP and SYCL use fixed sizes ([`LaunchShape::CUDA`]). On Metal each size is fitted
/// below its pipeline's `maxTotalThreadsPerThreadgroup` ([`LaunchShape::fitted`];
/// docs/metal-port/PLAN.md X4). The leaf, layer, paths and openings kernels loop with a grid
/// stride and the bottom-path kernel with a block stride, so their block size changes only
/// timing. The two batched kernels cover a layer only if their block holds one thread (or quad)
/// per node, so fewer layers are batched when their block is smaller. Digests do not depend on
/// the shape (tested against the CPU tree with small limits).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaunchShape {
    /// Leaf hash: threads per block, one row per thread.
    leaf_block: u32,
    /// Fast path: the one-thread-per-node layer kernel.
    fast_compress_block: u32,
    /// Fast path: the quad small-layer kernel.
    small_layer_block: u32,
    /// Fast path: the top layers the batched small kernel covers in one block of
    /// `max(4 * 2^(layers - 1), 32)` threads.
    small_batch_layers: usize,
    /// Generic path: the one-thread-per-node layer kernel.
    compress_block: u32,
    /// Generic path: layers with fewer than `2^batch_threshold` nodes are batched.
    batch_threshold: usize,
    /// Generic path: threads of the batched launch (at least `2^(batch_threshold - 1)`).
    batched_block: u32,
    /// Bottom-path recompute: the most threads per query.
    bottom_block: u32,
    /// Compute paths: threads per block.
    paths_block: u32,
    /// Compute openings: threads per block.
    openings_block: u32,
}

/// Each Merkle kernel's `maxTotalThreadsPerThreadgroup` on this device (`None`: no limit known).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BlockLimits {
    leaf: Option<u32>,
    compress: Option<u32>,
    batched: Option<u32>,
    small_layer: Option<u32>,
    batched_small: Option<u32>,
    bottom: Option<u32>,
    paths: Option<u32>,
    openings: Option<u32>,
}

impl BlockLimits {
    /// The limits of `K`'s kernels on this device (all `None` on CUDA, HIP and SYCL).
    fn of<GC: IopCtx, K: MerkleTreeSingleLayerKernels<GC>>() -> Self {
        let max = |ptr: KernelPtr| sp1_gpu_cudart::sys::max_threads_per_block(&ptr);
        Self {
            leaf: max(K::leaf_hash_kernel()),
            compress: max(K::compress_layer_kernel()),
            batched: max(K::compress_batched_kernel()),
            small_layer: K::compress_small_layer_kernel().and_then(max),
            batched_small: K::compress_batched_small_kernel().and_then(max),
            bottom: max(K::recompute_bottom_paths_kernel()),
            paths: max(K::compute_paths_kernel()),
            openings: max(K::compute_openings_kernel()),
        }
    }
}

/// The largest power of two at most `wanted` (a power of two) and `limit`, and at least
/// [`MIN_FITTED_BLOCK`]; `wanted` when there is no limit.
fn fit_block(wanted: u32, limit: Option<u32>) -> u32 {
    match limit {
        None => wanted,
        Some(limit) => {
            let cap = wanted.min(limit).max(MIN_FITTED_BLOCK);
            1 << cap.ilog2()
        }
    }
}

impl LaunchShape {
    /// The CUDA sizes (upstream's tuning).
    const CUDA: Self = Self {
        leaf_block: ROW_BLOCK,
        fast_compress_block: FAST_COMPRESS_BLOCK,
        small_layer_block: FAST_COMPRESS_BLOCK,
        small_batch_layers: SMALL_BATCH_LAYERS,
        compress_block: 512,
        batch_threshold: GENERIC_BATCH_THRESHOLD,
        batched_block: GENERIC_BATCHED_BLOCK,
        bottom_block: ROW_BLOCK,
        paths_block: ROW_BLOCK,
        openings_block: ROW_BLOCK,
    };

    /// The shape of this build's backend for the kernels `K`.
    fn for_backend<GC: IopCtx, K: MerkleTreeSingleLayerKernels<GC>>() -> Self {
        // Large layers get 512 threads per block on CUDA (upstream's tuning, #2893) and 128 on
        // HIP, where `SP1_KERNEL` caps a block at 256.
        // Metal arm (docs/metal-port/PLAN.md H3, X4): CUDA's sizes, each fitted below its
        // pipeline's maxTotalThreadsPerThreadgroup, which is device-dependent and can be below the
        // kernel's declared limit (P1-M14: M1-M4 unmeasured). On the M5 every limit is at least
        // CUDA's size, so the shape is CUDA's.
        match sp1_gpu_cudart::sys::BACKEND {
            "hip" => Self { compress_block: 128, ..Self::CUDA },
            "metal" => Self::fitted(Self::CUDA, &BlockLimits::of::<GC, K>()),
            _ => Self::CUDA,
        }
    }

    /// `base` with every block fitted below `limits`, and the batch depths reduced to what the
    /// fitted batched blocks cover.
    fn fitted(base: Self, limits: &BlockLimits) -> Self {
        // The batched small kernel's block for `layers` top layers is 4 * 2^(layers - 1) threads.
        let small_batch_threads = fit_block(
            (SMALL_LAYER_THREADS_PER_NODE << (base.small_batch_layers - 1)).max(MIN_FITTED_BLOCK),
            limits.batched_small,
        );
        let small_batch_layers = base
            .small_batch_layers
            .min((small_batch_threads / SMALL_LAYER_THREADS_PER_NODE).ilog2() as usize + 1);
        // The generic batched kernel's top layer, 2^(threshold - 1) nodes, needs as many threads.
        let batched_block = fit_block(base.batched_block, limits.batched);
        let batch_threshold = base.batch_threshold.min(batched_block.ilog2() as usize + 1);
        Self {
            leaf_block: fit_block(base.leaf_block, limits.leaf),
            fast_compress_block: fit_block(base.fast_compress_block, limits.compress),
            small_layer_block: fit_block(base.small_layer_block, limits.small_layer),
            small_batch_layers,
            compress_block: fit_block(base.compress_block, limits.compress),
            batch_threshold,
            batched_block,
            bottom_block: fit_block(base.bottom_block, limits.bottom),
            paths_block: fit_block(base.paths_block, limits.paths),
            openings_block: fit_block(base.openings_block, limits.openings),
        }
    }
}

pub trait Hasher<F: Field, const WIDTH: usize>: 'static + Send + Sync {
    fn hasher() -> MerkleTreeHasher<F, CpuBackend, WIDTH>;
}

pub struct MerkleTreeSingleLayerProver<GC, W: Field, K, H, const WIDTH: usize> {
    hasher_device: MerkleTreeHasher<W, TaskScope, WIDTH>,
    shape: LaunchShape,
    _marker: PhantomData<(GC, K, H)>,
}

#[derive(Debug, Clone, Copy, Error)]
pub enum SingleLayerMerkleTreeProverError {
    #[error("cuda error: {0}")]
    Cuda(#[from] CudaError),
    #[error("copy error: {0}")]
    Copy(#[from] CopyError),
}

type ProverError = SingleLayerMerkleTreeProverError;
pub type MerkleTreeProverData<Digest> = (MerkleTree<Digest, TaskScope>, Digest, usize, usize);

/// A commitment whose hashing is launched but whose root digest is still on the device (item O2):
/// [`CudaTcsProver::commit_tensors_deferred`] makes it, [`CudaTcsProver::finish_commit`] reads the
/// root. Between the two the caller can launch more work and read back other values, so that one
/// host wait covers them all (the Metal backend's FRI commit phase).
pub struct PendingCommit<Digest> {
    tree: MerkleTree<Digest, TaskScope>,
    height: usize,
    width: usize,
}

/// An opening proof whose paths are computed on the device but not read back yet (item O2):
/// [`CudaTcsProver::prove_openings_at_indices_deferred`] and
/// [`CudaTcsProver::prove_openings_at_windows_deferred`] make it,
/// [`CudaTcsProver::finish_openings`] reads it (the Metal backend's FRI query phase launches every
/// round's openings first and then reads them all after one host wait).
pub struct PendingOpeningProof<Digest> {
    paths: Tensor<Digest, TaskScope>,
    log_tensor_height: usize,
    width: usize,
    merkle_root: Digest,
}

/// Because the single implementation of this trait is generic over many parameters that don't need
/// to be propagated up the stack, this trait defines the minimal API necessary to interact with the
/// Merkle tree prover and is generic only in the IopCtx.
pub trait CudaTcsProver<GC: IopCtx>: Send + Sync + 'static {
    fn new(scope: &TaskScope) -> Self
    where
        Self: Sized;

    fn commit_tensors(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<(GC::Digest, MerkleTreeProverData<GC::Digest>), ProverError>;

    /// `leaf_tensor` must hold the values the tree was committed from. Truncated trees rehash
    /// the queried leaves' subtrees from it to reproduce the bottom path siblings.
    fn prove_openings_at_indices(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Result<MerkleTreeTcsProof<GC::Digest>, ProverError>;

    /// As [`Self::prove_openings_at_indices`], with only the leaves a truncated tree rehashes:
    /// `windows` has the committed tensor's columns, and holds query `q`'s aligned subtree of
    /// `1 << truncated_levels` leaves from row `window_rows[q]` on.
    fn prove_openings_at_windows(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        windows: &Tensor<GC::F, TaskScope>,
        window_rows: &[usize],
        indices: &[usize],
    ) -> Result<MerkleTreeTcsProof<GC::Digest>, ProverError>;

    fn compute_openings_at_indices(
        &self,
        tensors: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Tensor<GC::F>;

    /// [`Self::commit_tensors`] without reading the root: the hashing is launched, and
    /// [`Self::finish_commit`] reads the root and returns what `commit_tensors` returns (O2).
    fn commit_tensors_deferred(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<PendingCommit<GC::Digest>, ProverError>;

    /// Reads a [`PendingCommit`]'s root (a host wait unless the stream is idle already).
    fn finish_commit(
        &self,
        pending: PendingCommit<GC::Digest>,
    ) -> (GC::Digest, MerkleTreeProverData<GC::Digest>);

    /// [`Self::prove_openings_at_indices`] without reading the paths back (O2).
    fn prove_openings_at_indices_deferred(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Result<PendingOpeningProof<GC::Digest>, ProverError>;

    /// [`Self::prove_openings_at_windows`] without reading the paths back (O2).
    fn prove_openings_at_windows_deferred(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        windows: &Tensor<GC::F, TaskScope>,
        window_rows: &[usize],
        indices: &[usize],
    ) -> Result<PendingOpeningProof<GC::Digest>, ProverError>;

    /// Reads a [`PendingOpeningProof`]'s paths (a host wait unless the stream is idle already).
    fn finish_openings(
        &self,
        pending: PendingOpeningProof<GC::Digest>,
    ) -> MerkleTreeTcsProof<GC::Digest>;

    /// [`Self::compute_openings_at_indices`] without reading the values back (O2): the caller
    /// reads the returned device tensor.
    fn compute_openings_at_indices_deferred(
        &self,
        tensors: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Tensor<GC::F, TaskScope>;
}

impl<GC: IopCtx, W, K, H, const WIDTH: usize> MerkleTreeSingleLayerProver<GC, W, K, H, WIDTH>
where
    W: Field,
    K: MerkleTreeSingleLayerKernels<GC>,
    H: Hasher<W, WIDTH>,
{
    /// A prover whose launches are fitted below `limits`, as on a Metal device whose pipelines
    /// have those limits: tests the fitted shapes on any device.
    #[cfg(test)]
    fn with_block_limits(scope: &TaskScope, limits: &BlockLimits) -> Self {
        let hasher_device = H::hasher().to_device_sync(scope).unwrap();
        let shape = LaunchShape::fitted(LaunchShape::CUDA, limits);
        Self { hasher_device, shape, _marker: PhantomData }
    }

    /// The paths of the queried leaves. A truncated tree's bottom siblings are rehashed from
    /// `leaves`: the committed tensor (`window_rows` `None`), or a tensor of its columns holding
    /// query `q`'s subtree from row `window_rows[q]` on.
    fn prove_openings(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaves: &Tensor<GC::F, TaskScope>,
        window_rows: Option<&[usize]>,
        indices: &[usize],
    ) -> Result<PendingOpeningProof<GC::Digest>, ProverError> {
        let tree = &data.0;
        let height = tree.height;
        let bottom = tree.truncated_levels();
        assert_eq!(leaves.sizes()[0], data.3, "leaf tensor does not match the tree");
        let paths = {
            let scope = tree.backend();
            let mut paths =
                Tensor::<GC::Digest, _>::with_sizes_in([indices.len(), height], scope.clone());
            let mut indices_buffer =
                Buffer::<usize, _>::with_capacity_in(indices.len(), scope.clone());
            indices_buffer.extend_from_host_slice(indices)?;
            let indices = indices_buffer;
            let mut rows_buffer = Buffer::<usize, _>::with_capacity_in(
                window_rows.map_or(0, |r| r.len()),
                scope.clone(),
            );
            let (leaf_rows, leaf_height) = match window_rows {
                Some(rows) => {
                    rows_buffer.extend_from_host_slice(rows)?;
                    (rows_buffer.as_ptr(), leaves.sizes()[1])
                }
                None => (std::ptr::null(), 0usize),
            };
            unsafe {
                paths.assume_init();

                if bottom > 0 {
                    // Rehash each query's bottom subtree from the leaf data.
                    let subtree = 1usize << bottom;
                    let shared_mem = (2 * subtree - 2) * std::mem::size_of::<GC::Digest>();
                    let width = leaves.sizes()[0];
                    let args = args!(
                        self.hasher_device.as_raw(),
                        leaves.as_ptr(),
                        paths.as_mut_ptr(),
                        indices.as_ptr(),
                        indices.len(),
                        width,
                        height,
                        bottom,
                        leaf_rows,
                        leaf_height
                    );
                    scope.launch_kernel(
                        K::recompute_bottom_paths_kernel(),
                        indices.len(),
                        subtree.min(self.shape.bottom_block as usize),
                        &args,
                        shared_mem,
                    )?;
                }

                // A tree of height 0 (one row) has empty paths, so the launch writes nothing.
                // Metal arm (docs/metal-port/PLAN.md H3, X4): skip it. Its `paths` pointer is the
                // empty tensor's dangling one, which SP1_METAL_DEBUG's pointer check refuses (X2
                // hand-off). CUDA, HIP and SYCL keep their launch.
                if height > 0 || sp1_gpu_cudart::sys::BACKEND != "metal" {
                    let block_dim = self.shape.paths_block as usize;
                    let grid_dim = indices.len().div_ceil(block_dim);
                    let args = args!(
                        paths.as_mut_ptr(),
                        height,
                        bottom,
                        indices.as_ptr(),
                        bottom,
                        indices.len(),
                        tree.digests.as_ptr(),
                        tree.stored_height
                    );
                    scope.launch_kernel(
                        K::compute_paths_kernel(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }
            paths
        };

        Ok(PendingOpeningProof {
            paths,
            log_tensor_height: data.2,
            width: data.3,
            merkle_root: data.1,
        })
    }
}

impl<GC: IopCtx, W, K, H, const WIDTH: usize> CudaTcsProver<GC>
    for MerkleTreeSingleLayerProver<GC, W, K, H, WIDTH>
where
    W: Field,
    K: MerkleTreeSingleLayerKernels<GC>,
    H: Hasher<W, WIDTH>,
{
    fn new(scope: &TaskScope) -> Self {
        let hasher = H::hasher();
        let hasher_device = hasher.to_device_sync(scope).unwrap();
        Self { hasher_device, shape: LaunchShape::for_backend::<GC, K>(), _marker: PhantomData }
    }

    fn commit_tensors(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<(GC::Digest, MerkleTreeProverData<GC::Digest>), ProverError> {
        let pending = self.commit_tensors_deferred(tensor)?;
        Ok(self.finish_commit(pending))
    }

    fn commit_tensors_deferred(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<PendingCommit<GC::Digest>, ProverError> {
        let scope = tensor.backend();
        let hasher_device = &self.hasher_device;

        let height = tensor.sizes()[1].ilog2() as usize;
        let width = tensor.sizes()[0];

        assert_eq!(1 << height, tensor.sizes()[1], "Height must be a power of two");
        assert_eq!(tensor.sizes().len(), 2, "Tensor must be 2D");

        let mut tree = MerkleTree::<GC::Digest, _>::uninit(height, scope.clone());
        unsafe {
            tree.assume_init();
            // Compute the leaf hashes.
            let block_dim = self.shape.leaf_block as usize;
            let grid_dim = (1usize << height).div_ceil(block_dim);
            let args = args!(
                hasher_device.as_raw(),
                tensor.as_ptr(),
                tree.digests.as_mut_ptr(),
                width,
                height
            );
            scope.launch_kernel(K::leaf_hash_kernel(), grid_dim, block_dim, &args, 0)?;
        }

        // Iterate over the layers and compute the compressions.
        let shape = &self.shape;
        if let (Some(_), Some(batched_small)) =
            (K::compress_small_layer_kernel(), K::compress_batched_small_kernel())
        {
            // Fast path: one thread per node for large layers, a quad of lanes per node for the
            // latency-bound small layers, and the top layers in a single block.
            let batch_start = height.min(shape.small_batch_layers);
            for k in (batch_start..height).rev() {
                let (kernel, threads, block) = match K::compress_small_layer_kernel() {
                    Some(small_layer) if k <= SMALL_LAYER_MAX_LOG => {
                        (small_layer, SMALL_LAYER_THREADS_PER_NODE << k, shape.small_layer_block)
                    }
                    _ => (K::compress_layer_kernel(), 1u32 << k, shape.fast_compress_block),
                };
                let block_dim: Dim3 = (block, 1, 1).into();
                let grid_dim: Dim3 = (threads.div_ceil(block), 1, 1).into();
                let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), k);
                unsafe {
                    scope.launch_kernel(kernel, grid_dim, block_dim, &args, 0)?;
                }
            }
            if batch_start > 0 {
                let start_layer = batch_start - 1;
                let threads = (SMALL_LAYER_THREADS_PER_NODE << start_layer).max(32);
                let block_dim: Dim3 = (threads, 1, 1).into();
                let grid_dim: Dim3 = (1u32, 1, 1).into();
                let end_layer = 0usize;
                let args = args!(
                    hasher_device.as_raw(),
                    tree.digests.as_mut_ptr(),
                    start_layer,
                    end_layer
                );
                unsafe {
                    scope.launch_kernel(batched_small, grid_dim, block_dim, &args, 0)?;
                }
            }
        } else {
            // Large layers (>= 128 nodes) get a launch each; the small top layers are batched into a
            // single launch below, since they all fit in one block. The block sizes are the
            // backend's ([`LaunchShape::for_backend`]).
            let batch_start = height.min(shape.batch_threshold);
            let compress_block = shape.compress_block;
            for k in (batch_start..height).rev() {
                let block_dim: Dim3 = (compress_block, 1, 1).into();
                let grid_dim: Dim3 = ((1u32 << k).div_ceil(block_dim.x), 1, 1).into();
                let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), k);
                unsafe {
                    scope.launch_kernel(
                        K::compress_layer_kernel(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }

            // Small layers: single batched launch (all fit in one block)
            if batch_start > 0 {
                let block_dim: Dim3 = (shape.batched_block, 1, 1).into();
                let grid_dim: Dim3 = (1u32, 1, 1).into();
                let start_layer = batch_start - 1; // highest small layer (inclusive)
                let end_layer = 0u32; // lowest layer (inclusive)
                let mut args = args!(
                    hasher_device.as_raw(),
                    tree.digests.as_mut_ptr(),
                    start_layer,
                    end_layer
                );
                // The kernel's `end_layer` is a `size_t`, and the launch copies 8 bytes from the
                // argument; the kernel uses only the low 32 bits.
                // Metal arm (docs/metal-port/PLAN.md H3, X4): pass a `usize`, so that no byte is
                // read from past the `u32` (X1/X2 hand-off). CUDA, HIP and SYCL keep the `u32`.
                let end_layer_wide = 0usize;
                if sp1_gpu_cudart::sys::BACKEND == "metal" {
                    args[3] = &end_layer_wide as *const usize as *mut std::ffi::c_void;
                }
                unsafe {
                    scope.launch_kernel(
                        K::compress_batched_kernel(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }
        }

        // Keep only the top levels; the bottom ones are rehashed from `tensor` per query.
        // The full tree lives only for the duration of this commit.
        if height >= MIN_TRUNCATED_HEIGHT {
            let stored_height = height - MERKLE_TRUNCATED_LEVELS;
            let stored_len = (1usize << (stored_height + 1)) - 1;
            let mut digests = Buffer::with_capacity_in(stored_len, scope.clone());
            digests.extend_from_device_slice(&tree.digests[..stored_len])?;
            tree = MerkleTree { digests, height, stored_height };
        }

        Ok(PendingCommit { tree, height, width: tensor.sizes()[0] })
    }

    fn finish_commit(
        &self,
        pending: PendingCommit<GC::Digest>,
    ) -> (GC::Digest, MerkleTreeProverData<GC::Digest>) {
        let PendingCommit { tree, height, width: total_width } = pending;
        let scope = tree.digests.backend();
        let (hasher, compressor) = GC::default_hasher_and_compressor();

        // Copy root digest from device to host synchronously
        let root = unsafe {
            let digests = tree.digests.owned_unchecked();
            digests[0].copy_into_host(scope)
        };

        let hash = hasher.hash_iter([
            GC::F::from_canonical_usize(height),
            GC::F::from_canonical_usize(total_width),
        ]);
        let compressed_root = compressor.compress([root, hash]);
        (compressed_root, (tree, root, height, total_width))
    }

    fn prove_openings_at_indices(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Result<MerkleTreeTcsProof<GC::Digest>, ProverError> {
        let pending = self.prove_openings_at_indices_deferred(data, leaf_tensor, indices)?;
        Ok(self.finish_openings(pending))
    }

    fn prove_openings_at_indices_deferred(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Result<PendingOpeningProof<GC::Digest>, ProverError> {
        assert_eq!(
            leaf_tensor.sizes()[1],
            1 << data.0.height,
            "leaf tensor does not match the tree"
        );
        self.prove_openings(data, leaf_tensor, None, indices)
    }

    fn prove_openings_at_windows(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        windows: &Tensor<GC::F, TaskScope>,
        window_rows: &[usize],
        indices: &[usize],
    ) -> Result<MerkleTreeTcsProof<GC::Digest>, ProverError> {
        let pending =
            self.prove_openings_at_windows_deferred(data, windows, window_rows, indices)?;
        Ok(self.finish_openings(pending))
    }

    fn prove_openings_at_windows_deferred(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        windows: &Tensor<GC::F, TaskScope>,
        window_rows: &[usize],
        indices: &[usize],
    ) -> Result<PendingOpeningProof<GC::Digest>, ProverError> {
        assert_eq!(window_rows.len(), indices.len(), "one window per query");
        let window = 1usize << data.0.truncated_levels();
        assert!(
            window_rows.iter().all(|&row| row + window <= windows.sizes()[1]),
            "windows do not hold the queries' subtrees"
        );
        self.prove_openings(data, windows, Some(window_rows), indices)
    }

    fn finish_openings(
        &self,
        pending: PendingOpeningProof<GC::Digest>,
    ) -> MerkleTreeTcsProof<GC::Digest> {
        let PendingOpeningProof { paths, log_tensor_height, width, merkle_root } = pending;
        let paths = DeviceTensor::from_raw(paths).to_host().unwrap();
        MerkleTreeTcsProof { paths, log_tensor_height, width, merkle_root }
    }

    fn compute_openings_at_indices(
        &self,
        tensors: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Tensor<GC::F> {
        let openings = self.compute_openings_at_indices_deferred(tensors, indices);
        DeviceTensor::from_raw(openings).to_host().unwrap()
    }

    fn compute_openings_at_indices_deferred(
        &self,
        tensors: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Tensor<GC::F, TaskScope> {
        {
            let num_opening_values = tensors.sizes()[0];
            let (tensor_ptrs_host, widths_host): (Vec<_>, Vec<usize>) =
                (vec![tensors.as_ptr()], vec![num_opening_values]);
            let scope = tensors.backend();
            let num_inputs = 1usize;
            let mut tensor_ptrs = Buffer::with_capacity_in(tensor_ptrs_host.len(), scope.clone());
            tensor_ptrs.extend_from_host_slice(&tensor_ptrs_host).unwrap();
            let mut widths = Buffer::with_capacity_in(widths_host.len(), scope.clone());
            widths.extend_from_host_slice(&widths_host).unwrap();
            let tensor_height = tensors.sizes()[1];

            // Allocate tensors for the openings.
            let mut openings = Tensor::<GC::F, _>::with_sizes_in(
                [indices.len(), num_opening_values],
                scope.clone(),
            );
            let mut indices_buffer =
                Buffer::<usize, _>::with_capacity_in(indices.len(), scope.clone());
            indices_buffer.extend_from_host_slice(indices).unwrap();
            let indices = indices_buffer;

            let offsets = widths_host
                .iter()
                .scan(0, |offset, &width| {
                    let old_offset = *offset;
                    *offset += width;
                    Some(old_offset)
                })
                .collect::<Vec<_>>();

            let mut offsets_buffer =
                Buffer::<usize, _>::with_capacity_in(offsets.len(), scope.clone());
            offsets_buffer.extend_from_host_slice(&offsets).unwrap();
            let offsets = offsets_buffer;
            unsafe {
                openings.assume_init();

                let block_dim = self.shape.openings_block as usize;
                let grid_dim = indices.len().div_ceil(block_dim);
                let args = args!(
                    tensor_ptrs.as_ptr(),
                    openings.as_mut_ptr(),
                    indices.as_ptr(),
                    indices.len(),
                    num_inputs,
                    widths.as_ptr(),
                    offsets.as_ptr(),
                    tensor_height,
                    num_opening_values
                );
                scope
                    .launch_kernel(K::compute_openings_kernel(), grid_dim, block_dim, &args, 0)
                    .unwrap();
            }
            openings
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2SP1Field16Kernels;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2Bn254Kernels;

pub type Poseidon2SP1Field16CudaProver = MerkleTreeSingleLayerProver<
    SP1GlobalContext,
    SP1Field,
    Poseidon2SP1Field16Kernels,
    Poseidon2SP1Field16Hasher,
    16,
>;

pub type Poseidon2Bn254CudaProver = MerkleTreeSingleLayerProver<
    BNGC<SP1Field, SP1ExtensionField>,
    Bn254Fr,
    Poseidon2Bn254Kernels,
    Poseidon2Bn254Hasher,
    3,
>;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2SP1Field16Hasher;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2Bn254Hasher;

impl Hasher<SP1Field, 16> for Poseidon2SP1Field16Hasher {
    fn hasher() -> MerkleTreeHasher<SP1Field, CpuBackend, 16> {
        MerkleTreeHasher::default()
    }
}

impl Hasher<Bn254Fr, 3> for Poseidon2Bn254Hasher {
    fn hasher() -> MerkleTreeHasher<Bn254Fr, CpuBackend, 3> {
        let (internal_round_constants, external_round_constants, diffusion_matrix_m1) =
            poseidon2_bn254_3_constants();
        MerkleTreeHasher::new(
            internal_round_constants.into(),
            external_round_constants.into(),
            diffusion_matrix_m1.into(),
            Bn254Fr::one(),
        )
    }
}

pub fn poseidon2_bn254_3_constants() -> (Vec<Bn254Fr>, Vec<[Bn254Fr; 3]>, Vec<Bn254Fr>) {
    const ROUNDS_F: usize = 8;
    const ROUNDS_P: usize = 56;
    let mut round_constants = bn254_poseidon2_rc3();
    let internal_start = ROUNDS_F / 2;
    let internal_end = (ROUNDS_F / 2) + ROUNDS_P;
    let internal_round_constants =
        round_constants.drain(internal_start..internal_end).map(|vec| vec[0]).collect::<Vec<_>>();
    let external_round_constants = round_constants;
    let diffusion_matrix_m1 = [Bn254Fr::one(), Bn254Fr::one(), Bn254Fr::two()].to_vec();
    (internal_round_constants, external_round_constants, diffusion_matrix_m1)
}

unsafe impl MerkleTreeSingleLayerKernels<SP1GlobalContext> for Poseidon2SP1Field16Kernels {
    #[inline]
    fn leaf_hash_kernel() -> KernelPtr {
        unsafe { leaf_hash_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn compress_layer_kernel() -> KernelPtr {
        unsafe { compress_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn compress_batched_kernel() -> KernelPtr {
        unsafe { compress_batched_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn compute_paths_kernel() -> KernelPtr {
        unsafe { compute_paths_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn recompute_bottom_paths_kernel() -> KernelPtr {
        unsafe { recompute_bottom_paths_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn compute_openings_kernel() -> KernelPtr {
        unsafe { compute_openings_merkle_tree_koala_bear_16_kernel() }
    }

    fn compress_small_layer_kernel() -> Option<KernelPtr> {
        let ptr = unsafe { compress_small_layer_merkle_tree_koala_bear_16_kernel() };
        (!ptr.0.is_null()).then_some(ptr)
    }

    fn compress_batched_small_kernel() -> Option<KernelPtr> {
        let ptr = unsafe { compress_batched_small_merkle_tree_koala_bear_16_kernel() };
        (!ptr.0.is_null()).then_some(ptr)
    }
}

unsafe impl MerkleTreeSingleLayerKernels<BNGC<SP1Field, SP1ExtensionField>>
    for Poseidon2Bn254Kernels
{
    #[inline]
    fn leaf_hash_kernel() -> KernelPtr {
        unsafe { leaf_hash_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn compress_layer_kernel() -> KernelPtr {
        unsafe { compress_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn compress_batched_kernel() -> KernelPtr {
        unsafe { compress_batched_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn compute_paths_kernel() -> KernelPtr {
        unsafe { compute_paths_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn recompute_bottom_paths_kernel() -> KernelPtr {
        unsafe { recompute_bottom_paths_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn compute_openings_kernel() -> KernelPtr {
        unsafe { compute_openings_merkle_tree_bn254_kernel() }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use slop_commit::Message;
    use slop_futures::queue::WorkerQueue;
    use slop_multilinear::Mle;
    use slop_stacked::interleave_multilinears_with_fixed_rate;
    use sp1_gpu_cudart::{run_in_place, PinnedBuffer};
    use sp1_hypercube::prover::{DefaultTraceGenerator, ProverSemaphore, TraceGenerator};

    use sp1_core_machine::io::SP1Stdin;
    use sp1_gpu_jagged_tracegen::test_utils::tracegen_setup::{
        self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT,
    };
    use sp1_gpu_jagged_tracegen::{full_tracegen, CORE_MAX_TRACE_SIZE};
    use sp1_gpu_utils::Felt;

    use super::*;
    use slop_merkle_tree::{ComputeTcsOpenings, TensorCsProver};

    /// Commit throughput (leaf hashing and compression) for a tensor of 64 columns by 2^22 rows.
    /// `cargo test --release -p sp1-gpu-merkle-tree bench_commit -- --ignored --nocapture`
    #[tokio::test]
    #[ignore]
    async fn bench_commit_koala_bear_16() {
        run_in_place(|scope| async move {
            let (width, log_height) = (64usize, 22usize);
            let n = width << log_height;
            let host: Vec<SP1Field> = (0..n)
                .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                .collect();
            let host = Tensor::from(host).reshape([width, 1 << log_height]);
            let tensor =
                sp1_gpu_cudart::DeviceTensor::from_host(&host, &scope).unwrap().into_inner();
            let prover = Poseidon2SP1Field16CudaProver::new(&scope);
            // The GPU's clocks ramp up over the first iterations: the best of the last ten.
            let mut best = f64::MAX;
            for i in 0..20 {
                scope.synchronize().await.unwrap();
                let t = std::time::Instant::now();
                let _ = prover.commit_tensors(&tensor).unwrap();
                scope.synchronize().await.unwrap();
                if i >= 10 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            let perms = (n / 8 + (1 << log_height)) as f64;
            eprintln!(
                "commit best: {:.2} ms, {:.2} G perms/s, {:.1} GB/s of trace",
                best * 1e3,
                perms / best / 1e9,
                (n * 4) as f64 / best / 1e9
            );
        })
        .await;
    }

    /// Commit throughput of the wrap's BN254 Poseidon2 Merkle tree, 64 columns by 2^20 rows.
    /// `cargo test --release -p sp1-gpu-merkle-tree bench_commit_bn254 -- --ignored --nocapture`
    #[tokio::test]
    #[ignore]
    async fn bench_commit_bn254() {
        run_in_place(|scope| async move {
            let (width, log_height) = (64usize, 20usize);
            let n = width << log_height;
            let host: Vec<SP1Field> = (0..n)
                .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                .collect();
            let host = Tensor::from(host).reshape([width, 1 << log_height]);
            let tensor =
                sp1_gpu_cudart::DeviceTensor::from_host(&host, &scope).unwrap().into_inner();
            let prover = Poseidon2Bn254CudaProver::new(&scope);
            // The GPU's clocks ramp up over the first iterations: the best of the last five.
            let mut best = f64::MAX;
            for i in 0..10 {
                scope.synchronize().await.unwrap();
                let t = std::time::Instant::now();
                let _ = prover.commit_tensors(&tensor).unwrap();
                scope.synchronize().await.unwrap();
                if i >= 5 {
                    best = best.min(t.elapsed().as_secs_f64());
                }
            }
            eprintln!("bn254 commit best: {:.2} ms", best * 1e3);
        })
        .await;
    }

    /// The BN254 commit and opening paths are the same with the default kernels (the HIP
    /// register-resident ones) and with the generic ones (`SP1_GPU_MERKLE_GENERIC`). The widths
    /// cover a single short value, an even and an odd number of packed values, and the heights a
    /// full and a truncated tree (bottom paths rehashed from the leaves).
    #[tokio::test]
    async fn test_poseidon2_bn254_fast_matches_generic() {
        run_in_place(|scope| async move {
            for (width, log_height) in [(3usize, 10usize), (16, 12), (37, 16), (64, 15)] {
                let n = width << log_height;
                let host: Vec<SP1Field> = (0..n)
                    .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                    .collect();
                let host = Tensor::from(host).reshape([width, 1 << log_height]);
                let tensor =
                    sp1_gpu_cudart::DeviceTensor::from_host(&host, &scope).unwrap().into_inner();
                let prover = Poseidon2Bn254CudaProver::new(&scope);
                let indices = vec![0, 42, 7, (1 << log_height) - 1];

                std::env::remove_var("SP1_GPU_MERKLE_GENERIC");
                let (fast_commit, fast_data) = prover.commit_tensors(&tensor).unwrap();
                let fast_proof =
                    prover.prove_openings_at_indices(&fast_data, &tensor, &indices).unwrap();

                std::env::set_var("SP1_GPU_MERKLE_GENERIC", "1");
                let (generic_commit, generic_data) = prover.commit_tensors(&tensor).unwrap();
                let generic_proof =
                    prover.prove_openings_at_indices(&generic_data, &tensor, &indices).unwrap();
                std::env::remove_var("SP1_GPU_MERKLE_GENERIC");

                assert_eq!(fast_commit, generic_commit, "width {width}, log height {log_height}");
                assert_eq!(fast_proof.merkle_root, generic_proof.merkle_root);
                assert_eq!(fast_proof.paths, generic_proof.paths);
            }
        })
        .await;
    }

    /// The KoalaBear commit and opening paths are the same with the RDNA permutation (HIP;
    /// poseidon2_kb31_16_rdna.cuh) and without it (`SP1_GPU_POSEIDON2_RDNA=0`), for widths a
    /// multiple of the rate and not, and full and truncated trees (whose bottom paths are rehashed
    /// per query).
    #[tokio::test]
    async fn test_poseidon2_koala_bear_rdna_matches_fast() {
        run_in_place(|scope| async move {
            for (width, log_height) in [(8usize, 10usize), (45, 12), (16, 16), (200, 15)] {
                let n = width << log_height;
                let host: Vec<SP1Field> = (0..n)
                    .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                    .collect();
                let host = Tensor::from(host).reshape([width, 1 << log_height]);
                let tensor =
                    sp1_gpu_cudart::DeviceTensor::from_host(&host, &scope).unwrap().into_inner();
                let prover = Poseidon2SP1Field16CudaProver::new(&scope);
                let indices = vec![0, 42, 7, (1 << log_height) - 1];

                std::env::remove_var("SP1_GPU_POSEIDON2_RDNA");
                let (rdna_commit, rdna_data) = prover.commit_tensors(&tensor).unwrap();
                let rdna_proof =
                    prover.prove_openings_at_indices(&rdna_data, &tensor, &indices).unwrap();

                std::env::set_var("SP1_GPU_POSEIDON2_RDNA", "0");
                let (fast_commit, fast_data) = prover.commit_tensors(&tensor).unwrap();
                let fast_proof =
                    prover.prove_openings_at_indices(&fast_data, &tensor, &indices).unwrap();
                std::env::remove_var("SP1_GPU_POSEIDON2_RDNA");

                assert_eq!(rdna_commit, fast_commit, "width {width}, log height {log_height}");
                assert_eq!(rdna_proof.merkle_root, fast_proof.merkle_root);
                assert_eq!(rdna_proof.paths, fast_proof.paths);
            }
        })
        .await;
    }

    /// Openings from the queried leaves' windows only (`prove_openings_at_windows`, as basefold's
    /// host codewords upload them) equal openings from the whole tensor, for full and truncated
    /// trees, with both hashes.
    #[tokio::test]
    async fn test_prove_openings_at_windows() {
        async fn check<P: CudaTcsProver<GC>, GC: IopCtx<F = SP1Field>>(
            prover: &P,
            scope: &TaskScope,
            width: usize,
            log_height: usize,
        ) {
            let height = 1usize << log_height;
            let host: Vec<SP1Field> = (0..width * height)
                .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                .collect();
            let tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                &Tensor::from(host.clone()).reshape([width, height]),
                scope,
            )
            .unwrap()
            .into_inner();
            let (_, data) = prover.commit_tensors(&tensor).unwrap();
            let window_log = data.0.truncated_levels();
            let window = 1usize << window_log;
            let indices = vec![0, 42, 7, height - 1, 43];
            // One window per query, in query order.
            let rows = indices.len() * window;
            let mut leaves = vec![SP1Field::zero(); width * rows];
            for (q, &index) in indices.iter().enumerate() {
                let start = (index >> window_log) << window_log;
                for c in 0..width {
                    for t in 0..window {
                        leaves[c * rows + q * window + t] = host[c * height + start + t];
                    }
                }
            }
            let window_rows = (0..indices.len()).map(|q| q * window).collect::<Vec<_>>();
            let leaf_rows = indices
                .iter()
                .enumerate()
                .map(|(q, &i)| q * window + (i & (window - 1)))
                .collect::<Vec<_>>();
            let leaves = sp1_gpu_cudart::DeviceTensor::from_host(
                &Tensor::from(leaves).reshape([width, rows]),
                scope,
            )
            .unwrap()
            .into_inner();

            let full = prover.prove_openings_at_indices(&data, &tensor, &indices).unwrap();
            let windowed =
                prover.prove_openings_at_windows(&data, &leaves, &window_rows, &indices).unwrap();
            assert_eq!(full.paths, windowed.paths, "width {width}, log height {log_height}");
            assert_eq!(full.merkle_root, windowed.merkle_root);
            assert_eq!(
                prover.compute_openings_at_indices(&tensor, &indices),
                prover.compute_openings_at_indices(&leaves, &leaf_rows),
                "width {width}, log height {log_height}"
            );
        }

        run_in_place(|scope| async move {
            let koala_bear = Poseidon2SP1Field16CudaProver::new(&scope);
            let bn254 = Poseidon2Bn254CudaProver::new(&scope);
            for (width, log_height) in [(8usize, 10usize), (45, 12), (16, 16), (200, 15)] {
                check(&koala_bear, &scope, width, log_height).await;
                check(&bn254, &scope, width, log_height).await;
            }
        })
        .await;
    }

    /// O2: the deferred calls (`commit_tensors_deferred` / `finish_commit`,
    /// `prove_openings_at_{indices,windows}_deferred` / `finish_openings`,
    /// `compute_openings_at_indices_deferred`) give what the immediate ones give, when several
    /// commitments and openings are launched before any is read back and then read in another
    /// order (basefold's FRI rounds on Metal), for full and truncated trees, with both hashes.
    #[tokio::test]
    async fn test_deferred_calls_match_the_immediate_ones() {
        async fn check<P: CudaTcsProver<GC>, GC: IopCtx<F = SP1Field>>(
            prover: &P,
            scope: &TaskScope,
        ) where
            GC::Digest: PartialEq + std::fmt::Debug,
        {
            let shapes = [(8usize, 10usize), (45, 12), (16, 16), (200, 15), (3, 1), (5, 0)];
            let tensors = shapes
                .iter()
                .enumerate()
                .map(|(k, &(width, log_height))| {
                    let host: Vec<SP1Field> = (0..width << log_height)
                        .map(|i| {
                            SP1Field::from_canonical_u32(
                                ((i + 977 * k) as u32).wrapping_mul(2654435761) >> 2,
                            )
                        })
                        .collect();
                    sp1_gpu_cudart::DeviceTensor::from_host(
                        &Tensor::from(host).reshape([width, 1 << log_height]),
                        scope,
                    )
                    .unwrap()
                    .into_inner()
                })
                .collect::<Vec<_>>();
            let immediate =
                tensors.iter().map(|t| prover.commit_tensors(t).unwrap()).collect::<Vec<_>>();
            // Launch every commitment, then read them back last to first.
            let pending = tensors
                .iter()
                .map(|t| prover.commit_tensors_deferred(t).unwrap())
                .collect::<Vec<_>>();
            let mut deferred =
                pending.into_iter().rev().map(|p| prover.finish_commit(p)).collect::<Vec<_>>();
            deferred.reverse();
            for (k, ((root, data), (root2, data2))) in immediate.iter().zip(&deferred).enumerate() {
                assert_eq!(root, root2, "shape {:?}", shapes[k]);
                assert_eq!((data.1, data.2, data.3), (data2.1, data2.2, data2.3));
            }
            // Openings: launch all (paths and values of every tensor), then read them back.
            let queries = |height: usize| {
                [0usize, 42, 7, height - 1, 43, 5].iter().map(|&i| i % height).collect::<Vec<_>>()
            };
            let mut launched = vec![];
            for (tensor, (_, data)) in tensors.iter().zip(&deferred) {
                let indices = queries(tensor.sizes()[1]);
                let values = prover.compute_openings_at_indices_deferred(tensor, &indices);
                let paths =
                    prover.prove_openings_at_indices_deferred(data, tensor, &indices).unwrap();
                launched.push((values, paths, indices));
            }
            for (k, ((values, paths, indices), (tensor, (_, data)))) in
                launched.into_iter().zip(tensors.iter().zip(&immediate)).enumerate()
            {
                let paths = prover.finish_openings(paths);
                let values = sp1_gpu_cudart::DeviceTensor::from_raw(values).to_host().unwrap();
                let want = prover.prove_openings_at_indices(data, tensor, &indices).unwrap();
                assert_eq!(paths.paths, want.paths, "shape {:?}", shapes[k]);
                assert_eq!(paths.merkle_root, want.merkle_root);
                assert_eq!(
                    (paths.log_tensor_height, paths.width),
                    (want.log_tensor_height, want.width)
                );
                assert_eq!(values, prover.compute_openings_at_indices(tensor, &indices));
            }
            // The windowed form (basefold's host codewords): one window per query.
            let (tensor, (_, data)) = (&tensors[3], &immediate[3]);
            let window = 1usize << data.0.truncated_levels();
            let indices = queries(tensor.sizes()[1]);
            let starts = indices.iter().map(|&i| i / window * window).collect::<Vec<_>>();
            let host = sp1_gpu_cudart::DeviceTensor::from_raw(tensor.clone())
                .to_host()
                .unwrap()
                .into_buffer()
                .into_vec();
            let (width, height) = (tensor.sizes()[0], tensor.sizes()[1]);
            let rows = indices.len() * window;
            let mut leaves = vec![SP1Field::zero(); width * rows];
            for (q, &start) in starts.iter().enumerate() {
                for c in 0..width {
                    for t in 0..window {
                        leaves[c * rows + q * window + t] = host[c * height + start + t];
                    }
                }
            }
            let leaves = sp1_gpu_cudart::DeviceTensor::from_host(
                &Tensor::from(leaves).reshape([width, rows]),
                scope,
            )
            .unwrap()
            .into_inner();
            let window_rows = (0..indices.len()).map(|q| q * window).collect::<Vec<_>>();
            let pending = prover
                .prove_openings_at_windows_deferred(data, &leaves, &window_rows, &indices)
                .unwrap();
            let want =
                prover.prove_openings_at_windows(data, &leaves, &window_rows, &indices).unwrap();
            assert_eq!(prover.finish_openings(pending).paths, want.paths);
        }

        run_in_place(|scope| async move {
            check(&Poseidon2SP1Field16CudaProver::new(&scope), &scope).await;
            check(&Poseidon2Bn254CudaProver::new(&scope), &scope).await;
        })
        .await;
    }

    /// The wrap's BN254 Merkle tree against the CPU prover's: commitments, paths and openings, for
    /// widths that pack into full and partial BN254 elements (8 values each) and fill the sponge's
    /// rate (2) fully or partly.
    #[tokio::test]
    async fn test_poseidon2_bn254() {
        run_in_place(|scope| async move {
            let cpu_prover = slop_merkle_tree::BnProver::<SP1Field, SP1ExtensionField>::default();
            let gpu_prover = Poseidon2Bn254CudaProver::new(&scope);
            let log_height = 10usize;
            let height = 1usize << log_height;
            for width in [1usize, 7, 8, 9, 15, 16, 17, 24, 61, 64, 100] {
                let value = |row: usize, col: usize| {
                    SP1Field::from_canonical_u32(
                        ((row * width + col) as u32).wrapping_mul(2654435761) >> 2,
                    )
                };
                let rows: Vec<SP1Field> = (0..height)
                    .flat_map(|row| (0..width).map(move |col| value(row, col)))
                    .collect();
                let columns: Vec<SP1Field> = (0..width)
                    .flat_map(|col| (0..height).map(move |row| value(row, col)))
                    .collect();
                let cpu_tensor = Tensor::from(rows).reshape([height, width]);
                let gpu_tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                    &Tensor::from(columns).reshape([width, height]),
                    &scope,
                )
                .unwrap()
                .into_inner();

                let message: Message<Tensor<SP1Field>> = vec![cpu_tensor].into();
                let (cpu_commit, cpu_data) = cpu_prover.commit_tensors(message.clone()).unwrap();
                let (gpu_commit, gpu_data) = gpu_prover.commit_tensors(&gpu_tensor).unwrap();
                assert_eq!(gpu_commit, cpu_commit, "width {width}");

                let indices = vec![0, 42, 7, height - 1];
                let cpu_proof = cpu_prover.prove_openings_at_indices(cpu_data, &indices).unwrap();
                let gpu_proof =
                    gpu_prover.prove_openings_at_indices(&gpu_data, &gpu_tensor, &indices).unwrap();
                assert_eq!(gpu_proof.merkle_root, cpu_proof.merkle_root, "width {width}");
                assert_eq!(gpu_proof.paths, cpu_proof.paths, "width {width}");
                assert_eq!(
                    gpu_prover.compute_openings_at_indices(&gpu_tensor, &indices),
                    cpu_prover.compute_openings_at_indices(message, &indices),
                    "width {width}"
                );
            }
        })
        .await;
    }

    /// X2 (docs/metal-port/PLAN.md): the BN254 tree against the CPU prover's where
    /// `test_poseidon2_bn254` does not reach: truncated trees (height 16 and above
    /// `MIN_TRUNCATED_HEIGHT`, whose bottom paths are rehashed per query by
    /// `recompute_bottom_paths`), the smallest trees (heights 0 and 1, only the batched compress
    /// kernel or none), full-range values, and more queries.
    #[tokio::test]
    async fn test_poseidon2_bn254_truncated_against_cpu() {
        run_in_place(|scope| async move {
            let cpu_prover = slop_merkle_tree::BnProver::<SP1Field, SP1ExtensionField>::default();
            let gpu_prover = Poseidon2Bn254CudaProver::new(&scope);
            for (width, log_height) in
                [(3usize, 16usize), (45, 16), (17, 17), (8, 1), (5, 0), (9, 7)]
            {
                let height = 1usize << log_height;
                // Full 31-bit values (the packing's spill into the next limb), with p - 1 and 0
                // at some positions.
                const P: u32 = 0x7f00_0001;
                let value = |row: usize, col: usize| {
                    let x = ((row * width + col) as u32).wrapping_mul(2654435761);
                    SP1Field::from_canonical_u32(match (row + col) % 13 {
                        0 => P - 1,
                        1 => 0,
                        _ => x % P,
                    })
                };
                let rows: Vec<SP1Field> = (0..height)
                    .flat_map(|row| (0..width).map(move |col| value(row, col)))
                    .collect();
                let columns: Vec<SP1Field> = (0..width)
                    .flat_map(|col| (0..height).map(move |row| value(row, col)))
                    .collect();
                let cpu_tensor = Tensor::from(rows).reshape([height, width]);
                let gpu_tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                    &Tensor::from(columns).reshape([width, height]),
                    &scope,
                )
                .unwrap()
                .into_inner();

                let message: Message<Tensor<SP1Field>> = vec![cpu_tensor].into();
                let (cpu_commit, cpu_data) = cpu_prover.commit_tensors(message.clone()).unwrap();
                let (gpu_commit, gpu_data) = gpu_prover.commit_tensors(&gpu_tensor).unwrap();
                assert_eq!(gpu_commit, cpu_commit, "width {width}, log height {log_height}");

                let mut indices = vec![0, 42 % height, 7 % height, height - 1];
                indices.extend((0..12).map(|k| (k * 2654435761usize) % height));
                let cpu_proof = cpu_prover.prove_openings_at_indices(cpu_data, &indices).unwrap();
                let gpu_proof =
                    gpu_prover.prove_openings_at_indices(&gpu_data, &gpu_tensor, &indices).unwrap();
                assert_eq!(gpu_proof.merkle_root, cpu_proof.merkle_root, "width {width}");
                assert_eq!(gpu_proof.paths, cpu_proof.paths, "width {width}");
                assert_eq!(
                    gpu_prover.compute_openings_at_indices(&gpu_tensor, &indices),
                    cpu_prover.compute_openings_at_indices(message, &indices),
                    "width {width}"
                );
            }
        })
        .await;
    }

    /// X2: 20 commits and openings of the same BN254 tensor (truncated tree) are identical
    /// (G-DET; no grinding is involved).
    #[tokio::test]
    async fn test_poseidon2_bn254_repeated_commits_are_identical() {
        run_in_place(|scope| async move {
            let (width, log_height) = (37usize, 16usize);
            let n = width << log_height;
            let host: Vec<SP1Field> = (0..n)
                .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                .collect();
            let host = Tensor::from(host).reshape([width, 1 << log_height]);
            let tensor =
                sp1_gpu_cudart::DeviceTensor::from_host(&host, &scope).unwrap().into_inner();
            let prover = Poseidon2Bn254CudaProver::new(&scope);
            let indices = vec![0, 1, 255, 256, 4097, (1 << log_height) - 1];
            let (commit, data) = prover.commit_tensors(&tensor).unwrap();
            let proof = prover.prove_openings_at_indices(&data, &tensor, &indices).unwrap();
            for _ in 0..20 {
                let (c, d) = prover.commit_tensors(&tensor).unwrap();
                let p = prover.prove_openings_at_indices(&d, &tensor, &indices).unwrap();
                assert_eq!(c, commit);
                assert_eq!(p.paths, proof.paths);
            }
        })
        .await;
    }

    /// The KoalaBear Merkle tree against the CPU prover's: commitments, paths and openings, for
    /// widths around the sponge's rate (8), full trees and truncated ones (height 16, whose bottom
    /// paths are rehashed per query), from synthetic data (no tracegen, so it also runs on
    /// backends whose tracegen kernels are not ported yet, such as Metal during its port).
    #[tokio::test]
    async fn test_poseidon2_koala_bear_16_against_cpu() {
        run_in_place(|scope| async move {
            let cpu_prover = slop_merkle_tree::Poseidon2KoalaBear16Prover::default();
            let gpu_prover = Poseidon2SP1Field16CudaProver::new(&scope);
            let cases = [1usize, 7, 8, 9, 15, 16, 17, 24, 61, 64, 100]
                .into_iter()
                .map(|width| (width, 10usize))
                .chain([(3, 16), (45, 16), (8, 1), (5, 0)]);
            for (width, log_height) in cases {
                let height = 1usize << log_height;
                let value = |row: usize, col: usize| {
                    SP1Field::from_canonical_u32(
                        ((row * width + col) as u32).wrapping_mul(2654435761) >> 2,
                    )
                };
                let rows: Vec<SP1Field> = (0..height)
                    .flat_map(|row| (0..width).map(move |col| value(row, col)))
                    .collect();
                let columns: Vec<SP1Field> = (0..width)
                    .flat_map(|col| (0..height).map(move |row| value(row, col)))
                    .collect();
                let cpu_tensor = Tensor::from(rows).reshape([height, width]);
                let gpu_tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                    &Tensor::from(columns).reshape([width, height]),
                    &scope,
                )
                .unwrap()
                .into_inner();

                let message: Message<Tensor<SP1Field>> = vec![cpu_tensor].into();
                let (cpu_commit, cpu_data) = cpu_prover.commit_tensors(message.clone()).unwrap();
                let (gpu_commit, gpu_data) = gpu_prover.commit_tensors(&gpu_tensor).unwrap();
                assert_eq!(gpu_commit, cpu_commit, "width {width}, log height {log_height}");

                let mut indices = vec![0, 42 % height, 7 % height, height - 1];
                indices.extend((0..8).map(|k| (k * 2654435761usize) % height));
                let cpu_proof = cpu_prover.prove_openings_at_indices(cpu_data, &indices).unwrap();
                let gpu_proof =
                    gpu_prover.prove_openings_at_indices(&gpu_data, &gpu_tensor, &indices).unwrap();
                assert_eq!(gpu_proof.merkle_root, cpu_proof.merkle_root, "width {width}");
                assert_eq!(gpu_proof.paths, cpu_proof.paths, "width {width}");
                assert_eq!(
                    gpu_prover.compute_openings_at_indices(&gpu_tensor, &indices),
                    cpu_prover.compute_openings_at_indices(message, &indices),
                    "width {width}"
                );
            }
        })
        .await;
    }

    /// X4 (docs/metal-port/PLAN.md): the fitted shapes. No device needed.
    #[test]
    fn test_launch_shape_fitting() {
        let uniform = |n: u32| BlockLimits {
            leaf: Some(n),
            compress: Some(n),
            batched: Some(n),
            small_layer: Some(n),
            batched_small: Some(n),
            bottom: Some(n),
            paths: Some(n),
            openings: Some(n),
        };
        let cuda = LaunchShape::CUDA;
        // No limit, or limits at least CUDA's sizes: CUDA's shape.
        assert_eq!(LaunchShape::fitted(cuda, &BlockLimits::default()), cuda);
        assert_eq!(LaunchShape::fitted(cuda, &uniform(1024)), cuda);
        assert_eq!(LaunchShape::fitted(cuda, &uniform(512)), cuda);

        let s = LaunchShape::fitted(cuda, &uniform(256));
        assert_eq!((s.compress_block, s.leaf_block, s.fast_compress_block), (256, 256, 128));
        // 256 threads cover the top 7 layers in quads (4 * 2^6), the generic batch is unchanged.
        assert_eq!((s.small_batch_layers, s.batch_threshold, s.batched_block), (7, 7, 128));

        let s = LaunchShape::fitted(cuda, &uniform(64));
        assert_eq!((s.compress_block, s.leaf_block, s.small_layer_block), (64, 64, 64));
        assert_eq!((s.bottom_block, s.paths_block, s.openings_block), (64, 64, 64));
        assert_eq!((s.small_batch_layers, s.batch_threshold, s.batched_block), (5, 7, 64));

        let s = LaunchShape::fitted(cuda, &uniform(32));
        assert_eq!((s.small_batch_layers, s.batch_threshold, s.batched_block), (4, 6, 32));

        // Limits that are not powers of two round down; a limit below one SIMD-group gives one
        // SIMD-group (the launch check then names the kernel).
        assert_eq!(fit_block(512, Some(448)), 256);
        assert_eq!(fit_block(128, Some(96)), 64);
        assert_eq!(fit_block(256, Some(1000)), 256);
        assert_eq!(fit_block(256, Some(16)), 32);
        assert_eq!(fit_block(256, None), 256);

        // Every fitted block is at most its limit and the batches fit their blocks.
        for n in [32u32, 33, 64, 96, 100, 128, 160, 192, 200, 256, 320, 448, 512, 640, 1024] {
            let s = LaunchShape::fitted(cuda, &uniform(n));
            for block in [
                s.leaf_block,
                s.fast_compress_block,
                s.small_layer_block,
                s.compress_block,
                s.batched_block,
                s.bottom_block,
                s.paths_block,
                s.openings_block,
            ] {
                assert!(block <= n && block.is_power_of_two() && block >= 32, "limit {n}");
            }
            let small_batch_threads =
                (SMALL_LAYER_THREADS_PER_NODE << (s.small_batch_layers - 1)).max(32);
            assert!(small_batch_threads <= n, "limit {n}");
            assert!(1u32 << (s.batch_threshold - 1) <= s.batched_block, "limit {n}");
        }
    }

    /// X4: the shape this build uses. On Metal it is CUDA's sizes fitted to this device's pipeline
    /// limits (printed for the item note); elsewhere the fixed sizes.
    #[tokio::test]
    async fn test_backend_launch_shape() {
        fn check<GC: IopCtx, K: MerkleTreeSingleLayerKernels<GC>>(name: &str) {
            let shape = LaunchShape::for_backend::<GC, K>();
            // Metal arm (docs/metal-port/PLAN.md H3, X4): the fitted shape.
            match sp1_gpu_cudart::sys::BACKEND {
                "metal" => {
                    let limits = BlockLimits::of::<GC, K>();
                    eprintln!("{name}: pipeline limits {limits:?}");
                    eprintln!("{name}: launch shape {shape:?}");
                    assert!(limits.leaf.is_some() && limits.compress.is_some());
                    assert!(limits.paths.is_some() && limits.openings.is_some());
                    assert_eq!(shape, LaunchShape::fitted(LaunchShape::CUDA, &limits));
                    // A pointer that no getter returned has no limit.
                    let stray = KernelPtr(std::ptr::null());
                    assert_eq!(sp1_gpu_cudart::sys::max_threads_per_block(&stray), None);
                }
                "hip" => {
                    assert_eq!(shape, LaunchShape { compress_block: 128, ..LaunchShape::CUDA })
                }
                _ => assert_eq!(shape, LaunchShape::CUDA),
            }
        }
        run_in_place(|_scope| async move {
            check::<SP1GlobalContext, Poseidon2SP1Field16Kernels>("koala_bear_16");
            check::<BNGC<SP1Field, SP1ExtensionField>, Poseidon2Bn254Kernels>("bn254");
        })
        .await;
    }

    /// X4: a commitment, its opening paths (from the whole tensor and from per-query windows) and
    /// openings against the CPU prover's (p3 `first_digest_layer`/`compress_and_inject`, the
    /// `MerkleTreeMmcs` construction), and the GPU proof against the CPU verifier, which must
    /// reject a changed value, path element or index.
    fn check_against_cpu<GC, P, C>(
        gpu: &P,
        cpu: &C,
        scope: &TaskScope,
        width: usize,
        log_height: usize,
        label: &str,
    ) where
        GC: IopCtx<F = SP1Field>,
        P: CudaTcsProver<GC>,
        C: ComputeTcsOpenings<GC, CpuBackend>,
    {
        const P31: u32 = 0x7f00_0001;
        let height = 1usize << log_height;
        // Full 31-bit values, with p - 1 and 0 at some positions.
        let value = |row: usize, col: usize| {
            let x = ((row * width + col) as u32).wrapping_mul(2654435761);
            SP1Field::from_canonical_u32(match (row + 3 * col) % 11 {
                0 => P31 - 1,
                1 => 0,
                _ => x % P31,
            })
        };
        let rows: Vec<SP1Field> =
            (0..height).flat_map(|row| (0..width).map(move |col| value(row, col))).collect();
        let columns: Vec<SP1Field> =
            (0..width).flat_map(|col| (0..height).map(move |row| value(row, col))).collect();
        let gpu_tensor = sp1_gpu_cudart::DeviceTensor::from_host(
            &Tensor::from(columns.clone()).reshape([width, height]),
            scope,
        )
        .unwrap()
        .into_inner();
        let message: Message<Tensor<SP1Field>> =
            vec![Tensor::from(rows).reshape([height, width])].into();

        let (cpu_commit, cpu_data) = cpu.commit_tensors(message.clone()).unwrap();
        let (gpu_commit, gpu_data) = gpu.commit_tensors(&gpu_tensor).unwrap();
        assert_eq!(gpu_commit, cpu_commit, "{label}: commitment");

        let mut indices = vec![0, 42 % height, 7 % height, height - 1, ((height / 2) | 1) % height];
        indices.extend((0..8).map(|k| (k * 2654435761usize + 12345) % height));
        let cpu_proof = cpu.prove_openings_at_indices(cpu_data, &indices).unwrap();
        let gpu_proof = gpu.prove_openings_at_indices(&gpu_data, &gpu_tensor, &indices).unwrap();
        assert_eq!(gpu_proof.merkle_root, cpu_proof.merkle_root, "{label}: root");
        assert_eq!(gpu_proof.paths, cpu_proof.paths, "{label}: paths");
        assert_eq!(gpu_proof.log_tensor_height, log_height, "{label}");
        assert_eq!(gpu_proof.width, width, "{label}");
        let openings = gpu.compute_openings_at_indices(&gpu_tensor, &indices);
        assert_eq!(
            openings,
            cpu.compute_openings_at_indices(message, &indices),
            "{label}: openings"
        );

        // The same paths from per-query windows of the leaves (basefold's host codewords).
        let window_log = gpu_data.0.truncated_levels();
        let window = 1usize << window_log;
        let window_height = indices.len() * window;
        let mut leaves = vec![SP1Field::zero(); width * window_height];
        for (q, &index) in indices.iter().enumerate() {
            let start = (index >> window_log) << window_log;
            for c in 0..width {
                for t in 0..window {
                    leaves[c * window_height + q * window + t] = columns[c * height + start + t];
                }
            }
        }
        let leaves = sp1_gpu_cudart::DeviceTensor::from_host(
            &Tensor::from(leaves).reshape([width, window_height]),
            scope,
        )
        .unwrap()
        .into_inner();
        let window_rows = (0..indices.len()).map(|q| q * window).collect::<Vec<_>>();
        let windowed =
            gpu.prove_openings_at_windows(&gpu_data, &leaves, &window_rows, &indices).unwrap();
        assert_eq!(windowed.paths, cpu_proof.paths, "{label}: window paths");

        // The CPU verifier accepts the GPU proof and rejects a changed one.
        let tcs = slop_merkle_tree::MerkleTreeTcs::<GC>::default();
        let verify = |indices: &[usize],
                      openings: &Tensor<SP1Field>,
                      proof: &MerkleTreeTcsProof<GC::Digest>| {
            tcs.verify_tensor_openings(&gpu_commit, indices, openings, width, log_height, proof)
        };
        verify(&indices, &openings, &gpu_proof).unwrap_or_else(|e| panic!("{label}: {e}"));
        let mut bad_openings = openings.clone();
        bad_openings.as_mut_slice()[width / 2] += SP1Field::one();
        assert!(verify(&indices, &bad_openings, &gpu_proof).is_err(), "{label}: changed value");
        if height > 1 {
            let mut bad_indices = indices.clone();
            bad_indices[1] ^= 1;
            assert!(verify(&bad_indices, &openings, &gpu_proof).is_err(), "{label}: index");
            let mut bad_proof = gpu_proof.clone();
            bad_proof.paths.as_mut_slice()[0] = gpu_proof.merkle_root;
            assert!(verify(&indices, &openings, &bad_proof).is_err(), "{label}: path");
        }
    }

    /// Small-tree heights cover each batch depth's boundary (fast path: 8 batched top layers,
    /// fewer when fitted; generic path: layers below 2^7 nodes), large ones a truncated tree.
    const KB_HEIGHTS: [usize; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16];
    const BN_HEIGHTS: [usize; 9] = [0, 1, 4, 5, 6, 7, 8, 10, 15];

    /// X4: the production shape of both trees against the CPU tree and the CPU verifier.
    #[tokio::test]
    async fn test_x4_trees_match_the_cpu_and_verify() {
        run_in_place(|scope| async move {
            let kb_cpu = slop_merkle_tree::Poseidon2KoalaBear16Prover::default();
            let kb_gpu = Poseidon2SP1Field16CudaProver::new(&scope);
            for log_height in KB_HEIGHTS {
                for width in [1usize, 9, 45] {
                    let label = format!("koala_bear width {width}, log height {log_height}");
                    check_against_cpu(&kb_gpu, &kb_cpu, &scope, width, log_height, &label);
                }
            }
            let bn_cpu = slop_merkle_tree::BnProver::<SP1Field, SP1ExtensionField>::default();
            let bn_gpu = Poseidon2Bn254CudaProver::new(&scope);
            for log_height in BN_HEIGHTS.into_iter().chain([16]) {
                for width in [1usize, 9, 17] {
                    let label = format!("bn254 width {width}, log height {log_height}");
                    check_against_cpu(&bn_gpu, &bn_cpu, &scope, width, log_height, &label);
                }
            }
        })
        .await;
    }

    /// X4: launch shapes fitted to smaller pipeline limits (as a Metal device whose pipelines
    /// allow fewer threads would get) give the same trees, paths and openings as the CPU.
    #[tokio::test]
    async fn test_x4_fitted_shapes_match_the_cpu() {
        let uniform = |n: u32| BlockLimits {
            leaf: Some(n),
            compress: Some(n),
            batched: Some(n),
            small_layer: Some(n),
            batched_small: Some(n),
            bottom: Some(n),
            paths: Some(n),
            openings: Some(n),
        };
        let mixed = BlockLimits {
            leaf: Some(192),
            compress: Some(448),
            batched: Some(96),
            small_layer: Some(64),
            batched_small: Some(160),
            bottom: Some(32),
            paths: Some(1000),
            openings: Some(33),
        };
        run_in_place(|scope| async move {
            let kb_cpu = slop_merkle_tree::Poseidon2KoalaBear16Prover::default();
            let bn_cpu = slop_merkle_tree::BnProver::<SP1Field, SP1ExtensionField>::default();
            for (name, limits) in
                [("32", uniform(32)), ("64", uniform(64)), ("256", uniform(256)), ("mixed", mixed)]
            {
                let kb = Poseidon2SP1Field16CudaProver::with_block_limits(&scope, &limits);
                assert_ne!(kb.shape, LaunchShape::CUDA, "limits {name}");
                for log_height in KB_HEIGHTS {
                    let label = format!("koala_bear limits {name}, log height {log_height}");
                    check_against_cpu(&kb, &kb_cpu, &scope, 9, log_height, &label);
                }
                let bn = Poseidon2Bn254CudaProver::with_block_limits(&scope, &limits);
                for log_height in BN_HEIGHTS {
                    let label = format!("bn254 limits {name}, log height {log_height}");
                    check_against_cpu(&bn, &bn_cpu, &scope, 9, log_height, &label);
                }
            }
        })
        .await;
    }

    /// X4 measurement (G-MEM, G-PERF): commit and opening times of the largest KoalaBear tier
    /// tested by X1 (64 x 2^22) and the wrap's BN254 tree (64 x 2^20), with the device memory
    /// in use (`cuda_mem_get_info`: allocated minus cached) after each step.
    /// `gpu-run cargo test --release -p sp1-gpu-merkle-tree measure_x4 -- --ignored --nocapture`
    #[tokio::test]
    #[ignore]
    async fn measure_x4_commit_and_openings() {
        async fn measure<GC: IopCtx<F = SP1Field>, P: CudaTcsProver<GC>>(
            name: &str,
            scope: &TaskScope,
            log_height: usize,
        ) {
            let used = || {
                let (free, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
                (total - free) as f64 / (1u64 << 20) as f64
            };
            let width = 64usize;
            let n = width << log_height;
            let before = used();
            let host: Vec<SP1Field> = (0..n)
                .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                .collect();
            let tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                &Tensor::from(host).reshape([width, 1 << log_height]),
                scope,
            )
            .unwrap()
            .into_inner();
            let uploaded = used();
            let prover = P::new(scope);
            let indices =
                (0..124).map(|k| (k * 2654435761usize) % (1 << log_height)).collect::<Vec<_>>();
            let (mut commit_best, mut open_best) = (f64::MAX, f64::MAX);
            let mut after_commit = 0.0;
            for i in 0..20 {
                scope.synchronize().await.unwrap();
                let t = std::time::Instant::now();
                let (_, data) = prover.commit_tensors(&tensor).unwrap();
                scope.synchronize().await.unwrap();
                let commit = t.elapsed().as_secs_f64();
                after_commit = used();
                let t = std::time::Instant::now();
                let proof = prover.prove_openings_at_indices(&data, &tensor, &indices).unwrap();
                let openings = prover.compute_openings_at_indices(&tensor, &indices);
                let open = t.elapsed().as_secs_f64();
                assert_eq!(proof.paths.sizes()[0], openings.sizes()[0]);
                if i >= 10 {
                    commit_best = commit_best.min(commit);
                    open_best = open_best.min(open);
                }
            }
            eprintln!(
                "{name} 64 x 2^{log_height}: commit best {:.2} ms, 124 openings best {:.2} ms; \
                 device memory in use {before:.0} MiB before, {uploaded:.0} MiB with the trace, \
                 {after_commit:.0} MiB with the stored tree",
                commit_best * 1e3,
                open_best * 1e3,
            );
        }
        run_in_place(|scope| async move {
            measure::<SP1GlobalContext, Poseidon2SP1Field16CudaProver>("koala_bear", &scope, 22)
                .await;
            measure::<BNGC<SP1Field, SP1ExtensionField>, Poseidon2Bn254CudaProver>(
                "bn254", &scope, 20,
            )
            .await;
        })
        .await;
    }

    /// X4: the GPU tree against p3's `FieldMerkleTreeMmcs` (the plan's `MerkleTreeMmcs`) directly,
    /// not through slop's prover: the uncompressed root equals the Mmcs commitment, every opening
    /// equals `open_batch`'s values and siblings, and `verify_batch` accepts the GPU's openings
    /// and paths.
    fn check_against_p3_mmcs<GC, P, M, W, const N: usize>(
        gpu: &P,
        mmcs: &M,
        scope: &TaskScope,
        width: usize,
        log_height: usize,
        label: &str,
    ) where
        GC: IopCtx<F = SP1Field>,
        GC::Digest: Into<[W; N]>,
        P: CudaTcsProver<GC>,
        M: slop_commit::Mmcs<SP1Field, Commitment = slop_symmetric::Hash<SP1Field, W, N>>,
        M::Proof: Into<Vec<[W; N]>> + From<Vec<[W; N]>>,
        W: Copy + PartialEq + std::fmt::Debug,
    {
        use slop_matrix::{dense::RowMajorMatrix, Dimensions};
        let height = 1usize << log_height;
        let value = |row: usize, col: usize| {
            SP1Field::from_canonical_u32(((row * width + col) as u32).wrapping_mul(2246822519) >> 1)
        };
        let rows: Vec<SP1Field> =
            (0..height).flat_map(|row| (0..width).map(move |col| value(row, col))).collect();
        let columns: Vec<SP1Field> =
            (0..width).flat_map(|col| (0..height).map(move |row| value(row, col))).collect();
        let gpu_tensor = sp1_gpu_cudart::DeviceTensor::from_host(
            &Tensor::from(columns).reshape([width, height]),
            scope,
        )
        .unwrap()
        .into_inner();

        let (commitment, tree) = mmcs.commit(vec![RowMajorMatrix::new(rows, width)]);
        let (_, data) = gpu.commit_tensors(&gpu_tensor).unwrap();
        let root: [W; N] = commitment.into();
        let gpu_root: [W; N] = data.1.into();
        assert_eq!(gpu_root, root, "{label}: root");

        let mut indices = vec![0, height - 1, height / 2];
        indices.extend((1..6).map(|k| (k * 2654435761usize) % height));
        let proof = gpu.prove_openings_at_indices(&data, &gpu_tensor, &indices).unwrap();
        let openings = gpu.compute_openings_at_indices(&gpu_tensor, &indices);
        let dimensions = [Dimensions { width, height }];
        for (q, &index) in indices.iter().enumerate() {
            let (values, siblings) = mmcs.open_batch(index, &tree);
            let siblings: Vec<[W; N]> = siblings.into();
            let row = openings.get(q).unwrap().as_slice().to_vec();
            assert_eq!(values, vec![row.clone()], "{label}: opening of row {index}");
            let path: Vec<[W; N]> =
                proof.paths.get(q).unwrap().as_slice().iter().map(|&d| d.into()).collect();
            assert_eq!(path, siblings, "{label}: path of row {index}");
            mmcs.verify_batch(&commitment, &dimensions, index, &[row], &path.into())
                .unwrap_or_else(|_| panic!("{label}: p3 rejects the path of row {index}"));
        }
    }

    #[tokio::test]
    async fn test_x4_roots_equal_the_p3_mmcs() {
        type KbPacking = <SP1Field as Field>::Packing;
        type Bn = BNGC<SP1Field, SP1ExtensionField>;
        run_in_place(|scope| async move {
            let (hash, compress) = SP1GlobalContext::default_hasher_and_compressor();
            let kb_mmcs =
                slop_merkle_tree::FieldMerkleTreeMmcs::<KbPacking, KbPacking, _, _, 8>::new(
                    hash, compress,
                );
            let (hash, compress) = Bn::default_hasher_and_compressor();
            let bn_mmcs = slop_merkle_tree::FieldMerkleTreeMmcs::<SP1Field, Bn254Fr, _, _, 1>::new(
                hash, compress,
            );
            let kb_gpu = Poseidon2SP1Field16CudaProver::new(&scope);
            let bn_gpu = Poseidon2Bn254CudaProver::new(&scope);
            for (width, log_height) in [(1usize, 0usize), (9, 1), (8, 7), (45, 10), (17, 16)] {
                let label = format!("koala_bear width {width}, log height {log_height}");
                check_against_p3_mmcs::<SP1GlobalContext, _, _, _, 8>(
                    &kb_gpu, &kb_mmcs, &scope, width, log_height, &label,
                );
                let label = format!("bn254 width {width}, log height {log_height}");
                check_against_p3_mmcs::<Bn, _, _, _, 1>(
                    &bn_gpu, &bn_mmcs, &scope, width, log_height, &label,
                );
            }
        })
        .await;
    }

    /// X4 (G-DET): 20 commits and openings of the same tensors, with both hashes, the production
    /// shape and a fitted one, give the same commitment, paths and openings.
    #[tokio::test]
    async fn test_x4_repeated_commits_are_identical() {
        async fn repeat<GC: IopCtx<F = SP1Field>, P: CudaTcsProver<GC>>(
            provers: &[P],
            scope: &TaskScope,
            width: usize,
            log_height: usize,
        ) {
            let height = 1usize << log_height;
            let host: Vec<SP1Field> = (0..width * height)
                .map(|i| SP1Field::from_canonical_u32((i as u32).wrapping_mul(2654435761) >> 2))
                .collect();
            let tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                &Tensor::from(host).reshape([width, height]),
                scope,
            )
            .unwrap()
            .into_inner();
            let indices = vec![0, 1, 255 % height, 4097 % height, height - 1];
            let (commit, data) = provers[0].commit_tensors(&tensor).unwrap();
            let proof = provers[0].prove_openings_at_indices(&data, &tensor, &indices).unwrap();
            let openings = provers[0].compute_openings_at_indices(&tensor, &indices);
            for i in 0..20 {
                let prover = &provers[i % provers.len()];
                let (c, d) = prover.commit_tensors(&tensor).unwrap();
                let p = prover.prove_openings_at_indices(&d, &tensor, &indices).unwrap();
                assert_eq!(c, commit, "run {i}");
                assert_eq!(p.paths, proof.paths, "run {i}");
                assert_eq!(prover.compute_openings_at_indices(&tensor, &indices), openings);
            }
        }
        run_in_place(|scope| async move {
            let small = BlockLimits {
                compress: Some(64),
                batched: Some(64),
                small_layer: Some(64),
                batched_small: Some(64),
                ..BlockLimits::default()
            };
            let kb = [
                Poseidon2SP1Field16CudaProver::new(&scope),
                Poseidon2SP1Field16CudaProver::with_block_limits(&scope, &small),
            ];
            repeat(&kb, &scope, 37, 16).await;
            let bn = [
                Poseidon2Bn254CudaProver::new(&scope),
                Poseidon2Bn254CudaProver::with_block_limits(&scope, &small),
            ];
            repeat(&bn, &scope, 37, 15).await;
        })
        .await;
    }

    #[tokio::test]
    async fn test_poseidon2_koala_bear_16() {
        let (machine, record, program) =
            tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()).await;

        run_in_place(|scope| async move {
            let old_prover = slop_merkle_tree::Poseidon2KoalaBear16Prover::default();

            // Generate traces using the host tracegen.
            let semaphore = ProverSemaphore::new(1);
            let trace_generator = DefaultTraceGenerator::new_in(machine.clone(), CpuBackend);
            let old_traces = trace_generator
                .generate_traces(
                    program.clone(),
                    record.clone(),
                    CORE_MAX_LOG_ROW_COUNT as usize,
                    semaphore.clone(),
                )
                .await;

            let preprocessed_traces = old_traces.preprocessed_traces.clone();

            let message = preprocessed_traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let interleaved_message =
                interleave_multilinears_with_fixed_rate(32, message, LOG_STACKING_HEIGHT);

            let interleaved_message = interleaved_message
                .into_iter()
                .map(|x| x.as_ref().guts().clone())
                .collect::<Message<_>>();

            let (old_preprocessed_commitment, old_prover_data) =
                old_prover.commit_tensors(interleaved_message.clone()).unwrap();

            let new_semaphore = ProverSemaphore::new(1);
            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = queue.pop().await.unwrap();

            let (_, new_traces, _, _) = full_tracegen(
                &machine,
                program,
                Arc::new(record),
                &buffer,
                CORE_MAX_TRACE_SIZE as usize,
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT,
                &scope,
                new_semaphore.clone(),
                false,
            )
            .await;
            let new_traces = Arc::new(new_traces);

            let tensor_prover = Poseidon2SP1Field16CudaProver::new(&scope);

            let (new_preprocessed_commit, new_cuda_prover_data) = tensor_prover
                .commit_tensors(&new_traces.dense().preprocessed_tensor(LOG_STACKING_HEIGHT))
                .unwrap();

            assert_eq!(new_preprocessed_commit, old_preprocessed_commitment);

            let indices = vec![42, 7];

            let old_proof =
                old_prover.prove_openings_at_indices(old_prover_data.clone(), &indices).unwrap();

            let old_openings =
                old_prover.compute_openings_at_indices(interleaved_message, &indices);

            let new_openings = tensor_prover.compute_openings_at_indices(
                &new_traces.dense().preprocessed_tensor(LOG_STACKING_HEIGHT),
                &indices,
            );

            let new_proof = tensor_prover
                .prove_openings_at_indices(
                    &new_cuda_prover_data,
                    &new_traces.dense().preprocessed_tensor(LOG_STACKING_HEIGHT),
                    &indices,
                )
                .unwrap();

            assert_eq!(new_proof.merkle_root, old_proof.merkle_root);
            assert_eq!(new_proof.log_tensor_height, old_proof.log_tensor_height);
            assert_eq!(new_proof.width, old_proof.width);
            assert_eq!(new_proof.paths, old_proof.paths);
            assert_eq!(new_openings, old_openings);

            let (new_main_commit, new_cuda_prover_data) = tensor_prover
                .commit_tensors(&new_traces.dense().main_tensor(LOG_STACKING_HEIGHT))
                .unwrap();
            let message = old_traces
                .main_trace_data
                .traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let interleaved_message =
                interleave_multilinears_with_fixed_rate(32, message, LOG_STACKING_HEIGHT);

            let interleaved_message = interleaved_message
                .into_iter()
                .map(|x| x.as_ref().guts().clone())
                .collect::<Message<_>>();

            let (old_main_commitment, old_prover_data) =
                old_prover.commit_tensors(interleaved_message.clone()).unwrap();

            assert_eq!(new_main_commit, old_main_commitment);

            let old_proof =
                old_prover.prove_openings_at_indices(old_prover_data.clone(), &indices).unwrap();

            let old_openings =
                old_prover.compute_openings_at_indices(interleaved_message, &indices);

            let new_openings = tensor_prover.compute_openings_at_indices(
                &new_traces.dense().main_tensor(LOG_STACKING_HEIGHT),
                &indices,
            );

            let new_proof = tensor_prover
                .prove_openings_at_indices(
                    &new_cuda_prover_data,
                    &new_traces.dense().main_tensor(LOG_STACKING_HEIGHT),
                    &indices,
                )
                .unwrap();

            assert_eq!(new_proof.merkle_root, old_proof.merkle_root);
            assert_eq!(new_proof.log_tensor_height, old_proof.log_tensor_height);
            assert_eq!(new_proof.width, old_proof.width);
            assert_eq!(new_proof.paths, old_proof.paths);
            assert_eq!(new_openings, old_openings);
        })
        .await
        .await
        .unwrap();
    }
}
