//! X1: the Poseidon2 KoalaBear-16 permutation (`metal/include/poseidon2/poseidon2_kb31_16.h`) and
//! the KoalaBear Merkle kernels (`metal/kernels/poseidon2_kb.metal`) against Plonky3.
//!
//! - The permutation (one thread per state, and four lanes per state) runs from a test library
//!   (`metal/tests/poseidon2`, built like F1's with the production flags) on random and edge
//!   states and must equal `sp1_primitives::poseidon2_init()` (SP1's `my_kb_16_perm`, Plonky3's
//!   `Poseidon2<KoalaBear, _, DiffusionMatrixKoalaBear, 16, 3>`) word for word.
//! - The Merkle kernels run from the production library through the getters and
//!   `cuda_launch_kernel`, with memory from `cuda_malloc`, in the launch shapes of
//!   `merkle_tree/src/single_layer.rs`. Leaves must equal `PaddingFreeSponge<_, 16, 8, 8>`, inner
//!   nodes `TruncatedPermutation<_, 2, 8, 16>`, and paths and openings the CPU tree's.
//!
//! `SP1_X1_N` sets the number of random permutation states (default 2^14). Run under
//! `gpu-run --light`; the `#[ignore]`d tests (largest tier, throughput) under plain `gpu-run`.
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;

use std::ffi::{c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use build_metal::{MacosMin, MetalBuild, MetalToolchain};
use metal::{Buffer, CommandQueue, Device, Library, MTLResourceOptions, MTLSize};
use slop_algebra::{AbstractField, PrimeField32};
use slop_symmetric::{
    CryptographicHasher, PaddingFreeSponge, Permutation, PseudoCompressionFunction,
    TruncatedPermutation,
};
use sp1_gpu_sys::merkle_tree::{
    compress_batched_merkle_tree_koala_bear_16_kernel,
    compress_batched_small_merkle_tree_koala_bear_16_kernel,
    compress_merkle_tree_koala_bear_16_kernel,
    compress_small_layer_merkle_tree_koala_bear_16_kernel,
    compute_openings_merkle_tree_bn254_kernel, compute_openings_merkle_tree_koala_bear_16_kernel,
    compute_paths_merkle_tree_bn254_kernel, compute_paths_merkle_tree_koala_bear_16_kernel,
    leaf_hash_merkle_tree_koala_bear_16_kernel,
    recompute_bottom_paths_merkle_tree_koala_bear_16_kernel,
};
use sp1_gpu_sys::metal::{buildinfo_value, METAL_MACOS_MIN};
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_launch_kernel, cuda_malloc, cuda_mem_copy_device_to_host,
    cuda_mem_copy_host_to_device, cuda_stream_synchronize, CudaRustError, Dim3, KernelPtr,
    CUDA_SUCCESS_CSL, DEFAULT_STREAM,
};
use sp1_primitives::{poseidon2_init, SP1Field, SP1Perm};

type F = SP1Field;
type Digest = [u32; 8];

const P: u32 = 0x7f00_0001;
const WIDTH: usize = 16;

// ---- Montgomery words <-> Plonky3 values (canonical values, R = 2^32) ----

fn to_monty(x: u32) -> u32 {
    (((x as u64) << 32) % P as u64) as u32
}

/// 2^-32 mod P.
fn r_inv() -> u64 {
    let mut acc = 1u64;
    let mut base = (1u64 << 32) % P as u64;
    let mut e = P as u64 - 2;
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * base % P as u64;
        }
        base = base * base % P as u64;
        e >>= 1;
    }
    acc
}

fn felt(raw: u32) -> F {
    assert!(raw < P, "word {raw:#x} is not reduced");
    F::from_canonical_u32((raw as u64 * r_inv() % P as u64) as u32)
}

fn word(x: F) -> u32 {
    to_monty(x.as_canonical_u32())
}

// ---- Plonky3 reference ----

fn perm() -> &'static SP1Perm {
    static PERM: OnceLock<SP1Perm> = OnceLock::new();
    PERM.get_or_init(poseidon2_init)
}

fn ref_permute(state: &[u32]) -> Vec<u32> {
    let mut s: [F; WIDTH] = std::array::from_fn(|i| felt(state[i]));
    perm().permute_mut(&mut s);
    s.iter().map(|&x| word(x)).collect()
}

fn ref_leaf(row: &[u32]) -> Digest {
    let hasher = PaddingFreeSponge::<SP1Perm, WIDTH, 8, 8>::new(perm().clone());
    hasher.hash_iter(row.iter().map(|&w| felt(w))).map(word)
}

fn ref_compress(left: &Digest, right: &Digest) -> Digest {
    let compressor = TruncatedPermutation::<SP1Perm, 2, 8, WIDTH>::new(perm().clone());
    compressor.compress([left.map(felt), right.map(felt)]).map(word)
}

/// The rows of a column-major `width x height` matrix.
fn row(input: &[u32], width: usize, height: usize, r: usize) -> Vec<u32> {
    (0..width).map(|c| input[c * height + r]).collect()
}

/// The full tree in heap order (root at 0), `2^(h+1) - 1` digests.
fn ref_tree(input: &[u32], width: usize, h: usize) -> Vec<Digest> {
    let height = 1usize << h;
    let mut d = vec![[0u32; 8]; 2 * height - 1];
    for r in 0..height {
        d[height - 1 + r] = ref_leaf(&row(input, width, height, r));
    }
    for idx in (0..height - 1).rev() {
        d[idx] = ref_compress(&d[2 * idx + 1], &d[2 * idx + 2]);
    }
    d
}

/// The path of leaf `index` (bottom sibling first), from a full reference tree.
fn ref_path(tree: &[Digest], h: usize, index: usize) -> Vec<Digest> {
    let mut idx = (1usize << h) - 1 + index;
    (0..h)
        .map(|_| {
            let sibling = ((idx - 1) ^ 1) + 1;
            idx = (idx - 1) >> 1;
            tree[sibling]
        })
        .collect()
}

// ---- Inputs ----

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A reduced Montgomery word.
    fn word(&mut self) -> u32 {
        (self.next() % P as u64) as u32
    }
}

/// A random column-major matrix with edge values (0, 1, p - 1 and their Montgomery forms) at a few
/// positions.
fn matrix(width: usize, height: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    let mut m: Vec<u32> = (0..width * height).map(|_| rng.word()).collect();
    let edges = [0, 1, P - 1, to_monty(1), to_monty(P - 1), P - 2];
    for (k, e) in edges.iter().enumerate() {
        let at = (k * 7919) % m.len();
        m[at] = *e;
    }
    m
}

// ---- Runtime helpers (C ABI, as cudart calls it) ----

#[track_caller]
fn ok(e: CudaRustError) {
    if e != unsafe { CUDA_SUCCESS_CSL } {
        // SAFETY: a non-success status carries a NUL-terminated message (H1d's status values).
        let msg = unsafe { CStr::from_ptr(e.message) }.to_string_lossy().into_owned();
        panic!("Metal runtime error: {msg}");
    }
}

/// Device memory from the allocator (a `gpuAddress`).
struct DevBuf {
    ptr: *mut c_void,
}

impl DevBuf {
    fn zeroed(bytes: usize) -> Self {
        let mut ptr = std::ptr::null_mut();
        ok(unsafe { cuda_malloc(&mut ptr, bytes.max(16)) });
        let buf = Self { ptr };
        let zeros = vec![0u8; bytes.max(16)];
        ok(unsafe { cuda_mem_copy_host_to_device(buf.ptr, zeros.as_ptr().cast(), zeros.len()) });
        buf
    }

    fn upload<T: Copy>(data: &[T]) -> Self {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::zeroed(bytes);
        if bytes > 0 {
            ok(unsafe { cuda_mem_copy_host_to_device(buf.ptr, data.as_ptr().cast(), bytes) });
        }
        buf
    }

    fn download<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        ok(unsafe { cuda_stream_synchronize(DEFAULT_STREAM) });
        ok(unsafe {
            cuda_mem_copy_device_to_host(
                out.as_mut_ptr().cast(),
                self.ptr,
                std::mem::size_of_val(&out[..]),
            )
        });
        out
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        ok(unsafe { cuda_free(self.ptr) });
    }
}

/// `MerkleTreeHasherRaw<SP1Field>` as `Poseidon2SP1Field16Hasher` makes it: empty buffers and
/// `monty_inverse = 1`. The kernels never read it.
#[repr(C)]
struct HasherRaw {
    internal_constants: *const u32,
    external_constants: *const u32,
    diffusion_matrix: *const u32,
    monty_inverse: u32,
}

fn hasher() -> HasherRaw {
    HasherRaw {
        internal_constants: std::ptr::NonNull::dangling().as_ptr(),
        external_constants: std::ptr::NonNull::dangling().as_ptr(),
        diffusion_matrix: std::ptr::NonNull::dangling().as_ptr(),
        monty_inverse: word(F::one()),
    }
}

/// A pointer to each argument, in order (CUDA's `void** args`).
macro_rules! args {
    ($($x:expr),* $(,)?) => {
        [$((&$x) as *const _ as *mut c_void),*]
    };
}

fn launch(kernel: KernelPtr, grid: Dim3, block: Dim3, args: &mut [*mut c_void], shmem: usize) {
    ok(unsafe {
        cuda_launch_kernel(kernel, grid, block, args.as_mut_ptr(), shmem, DEFAULT_STREAM)
    });
}

fn dim(x: usize) -> Dim3 {
    Dim3 { x: u32::try_from(x).unwrap(), y: 1, z: 1 }
}

// ---- The Merkle prover's launch sequences (merkle_tree/src/single_layer.rs) ----

/// Threads per node of the quad kernels, the largest quad layer and the batched layers
/// (`SMALL_LAYER_THREADS_PER_NODE`, `SMALL_LAYER_MAX_LOG`, `SMALL_BATCH_LAYERS`,
/// `FAST_COMPRESS_BLOCK`).
const QUAD: usize = 4;
const QUAD_MAX_LOG: usize = 14;
const BATCH_LAYERS: usize = 8;
const FAST_BLOCK: usize = 128;

fn leaf_hash(input: &DevBuf, digests: &DevBuf, width: usize, h: usize) {
    let hs = hasher();
    let (inp, dig, w, ht) = (input.ptr, digests.ptr, width as u64, h as u64);
    let grid = (1usize << h).div_ceil(256);
    let kernel = unsafe { leaf_hash_merkle_tree_koala_bear_16_kernel() };
    launch(kernel, dim(grid), dim(256), &mut args!(hs, inp, dig, w, ht), 0);
}

/// How the layers above the leaves are compressed.
#[derive(Clone, Copy, Debug)]
enum Layers {
    /// Rust's default path: one thread per node above 2^14 nodes, a quad per node down to 2^8,
    /// then the top 8 layers in one threadgroup of quads.
    Fast,
    /// Rust's generic path (`compress_small_layer` absent): one thread per node in blocks of 512
    /// down to 2^7 nodes, then `compress_batched` with 128 threads.
    Generic,
    /// One thread per node for every layer.
    PerNode,
}

fn compress_layers(digests: &DevBuf, h: usize, how: Layers) {
    let hs = hasher();
    let dig = digests.ptr;
    let (one, quad, batched_small, batched) = unsafe {
        (
            compress_merkle_tree_koala_bear_16_kernel(),
            compress_small_layer_merkle_tree_koala_bear_16_kernel(),
            compress_batched_small_merkle_tree_koala_bear_16_kernel(),
            compress_batched_merkle_tree_koala_bear_16_kernel(),
        )
    };
    match how {
        Layers::Fast => {
            let batch_start = h.min(BATCH_LAYERS);
            for k in (batch_start..h).rev() {
                let (kernel, threads) = if k <= QUAD_MAX_LOG {
                    (KernelPtr(quad.0), QUAD << k)
                } else {
                    (KernelPtr(one.0), 1usize << k)
                };
                let layer = k as u64;
                launch(
                    kernel,
                    dim(threads.div_ceil(FAST_BLOCK)),
                    dim(FAST_BLOCK),
                    &mut args!(hs, dig, layer),
                    0,
                );
            }
            if batch_start > 0 {
                let (start, end) = ((batch_start - 1) as u64, 0u64);
                let threads = (QUAD << start).max(32);
                launch(batched_small, dim(1), dim(threads), &mut args!(hs, dig, start, end), 0);
            }
        }
        Layers::Generic => {
            let batch_start = h.min(7);
            for k in (batch_start..h).rev() {
                let layer = k as u64;
                let grid = (1usize << k).div_ceil(512);
                launch(KernelPtr(one.0), dim(grid), dim(512), &mut args!(hs, dig, layer), 0);
            }
            if batch_start > 0 {
                let (start, end) = ((batch_start - 1) as u64, 0u64);
                launch(batched, dim(1), dim(128), &mut args!(hs, dig, start, end), 0);
            }
        }
        Layers::PerNode => {
            for k in (0..h).rev() {
                let layer = k as u64;
                let grid = (1usize << k).div_ceil(FAST_BLOCK);
                launch(KernelPtr(one.0), dim(grid), dim(FAST_BLOCK), &mut args!(hs, dig, layer), 0);
            }
        }
    }
}

/// Commits a column-major matrix on the GPU; returns the device tree.
fn commit(input: &DevBuf, width: usize, h: usize, how: Layers) -> DevBuf {
    let digests = DevBuf::zeroed(((2usize << h) - 1) * 32);
    leaf_hash(input, &digests, width, h);
    compress_layers(&digests, h, how);
    digests
}

/// The opening paths of `indices` as `prove_openings` computes them: the stored top of the tree
/// (`stored = h - bottom` levels), the bottom `bottom` siblings rehashed from `leaves` (the
/// committed matrix, or per-query windows starting at `window_rows`).
/// `leaves` is (matrix, width, rows) and `shape` (tree height, truncated levels).
fn paths(
    tree: &DevBuf,
    (leaves, width, leaf_height): (&DevBuf, usize, usize),
    (h, bottom): (usize, usize),
    indices: &[usize],
    window_rows: Option<&[usize]>,
) -> Vec<Digest> {
    let stored = h - bottom;
    // The truncated tree keeps levels 0..=stored (a copy, as commit_tensors makes).
    let stored_len = (2usize << stored) - 1;
    let top: Vec<Digest> = tree.download(stored_len);
    let top = DevBuf::upload(&top);
    let out = DevBuf::zeroed(indices.len() * h * 32);
    let idx64: Vec<u64> = indices.iter().map(|&i| i as u64).collect();
    let idx = DevBuf::upload(&idx64);
    let rows64: Vec<u64> = window_rows.unwrap_or(&[]).iter().map(|&r| r as u64).collect();
    let rows = DevBuf::upload(&rows64);
    let (out_p, idx_p, top_p, inp) = (out.ptr, idx.ptr, top.ptr, leaves.ptr);
    let (n, w, ht, b) = (indices.len() as u64, width as u64, h as u64, bottom as u64);
    if bottom > 0 {
        let hs = hasher();
        let (rows_p, lh) = match window_rows {
            Some(_) => (rows.ptr, leaf_height as u64),
            None => (std::ptr::null_mut(), 0u64),
        };
        let subtree = 1usize << bottom;
        let shmem = (2 * subtree - 2) * 32;
        let kernel = unsafe { recompute_bottom_paths_merkle_tree_koala_bear_16_kernel() };
        launch(
            kernel,
            dim(indices.len()),
            dim(subtree.min(256)),
            &mut args!(hs, inp, out_p, idx_p, n, w, ht, b, rows_p, lh),
            shmem,
        );
    }
    let sh = stored as u64;
    let kernel = unsafe { compute_paths_merkle_tree_koala_bear_16_kernel() };
    launch(
        kernel,
        dim(indices.len().div_ceil(256)),
        dim(256),
        &mut args!(out_p, ht, b, idx_p, b, n, top_p, sh),
        0,
    );
    out.download(indices.len() * h)
}

/// The first differing digest of two digest lists.
#[track_caller]
fn same_digests(what: &str, got: &[Digest], want: &[Digest]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(k) = (0..got.len()).find(|&k| got[k] != want[k]) {
        panic!("{what}: first difference at {k}: got {:08x?}, want {:08x?}", got[k], want[k]);
    }
}

// ---- Permutation (test library) ----

struct Gpu {
    device: Device,
    queue: CommandQueue,
    library: Library,
}

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
        let toolchain = MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain");
        let dir = crate_dir().join("metal");
        let build = MetalBuild {
            crate_dir: crate_dir(),
            kernels_dir: dir.join("tests").join("poseidon2"),
            include_dirs: vec![dir.join("include")],
            out_dir: Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_poseidon2_kb"),
            cache_dir: None,
            macos_min: MacosMin::parse(Some(METAL_MACOS_MIN)).unwrap(),
            debug_sources: false,
            jobs: Some(2),
        };
        let built = build.build(&toolchain).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            built.inputs.iter().any(|p| p.ends_with("poseidon2_kb31_16.h")),
            "the permutation header is not in the test library's key"
        );
        // The same flags and compiler as the production library.
        let record = std::fs::read_to_string(&built.buildinfo).unwrap();
        let value = |key: &str| {
            record.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')).unwrap()
        };
        assert_eq!(Some(value("metal_flags")), buildinfo_value("metal_flags"));
        assert_eq!(Some(value("metal_compiler")), buildinfo_value("metal_compiler"));
        eprintln!(
            "X1 test library {} ({:?}, key {})",
            built.metallib.display(),
            built.origin,
            built.key
        );
        let device = Device::system_default().expect("no Metal device");
        let library = device.new_library_with_file(&built.metallib).unwrap();
        let queue = device.new_command_queue();
        Gpu { device, queue, library }
    })
}

fn buffer<T: Copy>(data: &[T]) -> Buffer {
    let g = gpu();
    g.device.new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data).max(4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

/// Runs `name` (in, out, n) over `threads` threads in groups of `group`; returns `out` and the
/// commit-to-completion time.
fn run_test_kernel(name: &str, input: &[u32], n: u32, threads: u64, group: u64) -> (Vec<u32>, f64) {
    let g = gpu();
    let f = g.library.get_function(name, None).unwrap();
    let pso = g.device.new_compute_pipeline_state_with_function(&f).unwrap();
    let (bin, bout) = (buffer(input), buffer(&vec![u32::MAX; input.len()]));
    let cb = g.queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pso);
    enc.set_buffer(0, Some(&bin), 0);
    enc.set_buffer(1, Some(&bout), 0);
    enc.set_bytes(2, 4, (&n as *const u32).cast());
    enc.dispatch_thread_groups(
        MTLSize::new(threads.div_ceil(group), 1, 1),
        MTLSize::new(group, 1, 1),
    );
    enc.end_encoding();
    let t = Instant::now();
    cb.commit();
    cb.wait_until_completed();
    let secs = t.elapsed().as_secs_f64();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{name}");
    // SAFETY: the command buffer completed; `bout` holds input.len() words.
    let out = unsafe { std::slice::from_raw_parts(bout.contents() as *const u32, input.len()) };
    (out.to_vec(), secs)
}

/// Random states plus edge states: all zero, all p - 1, all one (Montgomery), single non-zero
/// lanes, alternating extremes.
fn states() -> Vec<u32> {
    let n: usize = std::env::var("SP1_X1_N").ok().map_or(1 << 14, |v| v.parse().unwrap());
    let mut s = Vec::new();
    for v in [0, P - 1, to_monty(1), 1, P - 2] {
        s.extend(std::iter::repeat_n(v, WIDTH));
    }
    for lane in 0..WIDTH {
        for v in [to_monty(1), P - 1] {
            let mut st = [0u32; WIDTH];
            st[lane] = v;
            s.extend(st);
        }
    }
    s.extend((0..WIDTH).map(|i| if i % 2 == 0 { 0 } else { P - 1 }));
    let mut rng = Rng(0x5831_5032);
    s.extend((0..n * WIDTH).map(|_| rng.word()));
    s
}

fn check_permutation(kernel: &str, threads_per_state: u64) {
    let input = states();
    let n = (input.len() / WIDTH) as u32;
    let threads = (n as u64 * threads_per_state).next_multiple_of(32);
    let (got, _) = run_test_kernel(kernel, &input, n, threads, 256);
    for (i, (state, out)) in input.chunks(WIDTH).zip(got.chunks(WIDTH)).enumerate() {
        let want = ref_permute(state);
        assert_eq!(out, &want[..], "{kernel}: state {i} = {state:08x?}");
    }
    eprintln!("{kernel}: {n} states equal Plonky3's permutation");
}

#[test]
fn permutation_matches_plonky3() {
    check_permutation("x1_permute", 1);
}

#[test]
fn quad_permutation_matches_plonky3() {
    check_permutation("x1_permute_quad", 4);
}

// ---- Merkle kernels (production library, through the getters) ----

/// Leaves for widths around the rate (1, 7, 8, 9, ...) and heights 2^0..2^10, against the sponge.
/// One case also runs a single 32-thread group, so the kernel's grid-stride loop covers the rows.
#[test]
fn leaf_hash_matches_the_sponge() {
    for &width in &[1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100] {
        for &h in &[0usize, 1, 5, 10] {
            let height = 1usize << h;
            let m = matrix(width, height, (width * 1000 + h) as u64);
            let input = DevBuf::upload(&m);
            let digests = DevBuf::zeroed(((2 * height) - 1) * 32);
            leaf_hash(&input, &digests, width, h);
            let got: Vec<Digest> = digests.download(2 * height - 1);
            let want: Vec<Digest> =
                (0..height).map(|r| ref_leaf(&row(&m, width, height, r))).collect();
            same_digests(&format!("leaves width {width} h {h}"), &got[height - 1..], &want);
        }
    }
    // Grid smaller than the matrix.
    let (width, h) = (9usize, 10usize);
    let height = 1usize << h;
    let m = matrix(width, height, 77);
    let input = DevBuf::upload(&m);
    let digests = DevBuf::zeroed((2 * height - 1) * 32);
    let hs = hasher();
    let (inp, dig, w, ht) = (input.ptr, digests.ptr, width as u64, h as u64);
    let kernel = unsafe { leaf_hash_merkle_tree_koala_bear_16_kernel() };
    launch(kernel, dim(1), dim(32), &mut args!(hs, inp, dig, w, ht), 0);
    let got: Vec<Digest> = digests.download(2 * height - 1);
    let want: Vec<Digest> = (0..height).map(|r| ref_leaf(&row(&m, width, height, r))).collect();
    same_digests("leaves with a grid-stride loop", &got[height - 1..], &want);
}

/// Whole trees with each compression path (fast, generic, one thread per node) for heights 0..=12,
/// and the fast path at 15 (one-thread-per-node layer 14 is quad; 15 has a one-thread layer).
#[test]
fn trees_match_the_cpu_tree() {
    for h in 0..=12usize {
        let width = 3 + h % 11;
        let height = 1usize << h;
        let m = matrix(width, height, 31 * h as u64 + 5);
        let want = ref_tree(&m, width, h);
        let input = DevBuf::upload(&m);
        for how in [Layers::Fast, Layers::Generic, Layers::PerNode] {
            let tree = commit(&input, width, h, how);
            let got: Vec<Digest> = tree.download(2 * height - 1);
            same_digests(&format!("tree h {h} width {width} {how:?}"), &got, &want);
        }
    }
    let (width, h) = (2usize, 16usize);
    let height = 1usize << h;
    let m = matrix(width, height, 1616);
    let want = ref_tree(&m, width, h);
    let input = DevBuf::upload(&m);
    let tree = commit(&input, width, h, Layers::Fast);
    let got: Vec<Digest> = tree.download(2 * height - 1);
    same_digests("tree h 16 fast", &got, &want);
}

/// Opening paths of full and truncated trees, from the committed matrix and from per-query
/// windows (`prove_openings_at_windows`), against the CPU tree.
#[test]
fn paths_match_the_cpu_tree() {
    // (height, truncated levels, width)
    for &(h, bottom, width) in
        &[(1usize, 0usize, 5usize), (6, 0, 8), (10, 3, 17), (11, 1, 9), (15, 8, 3), (9, 8, 2)]
    {
        let height = 1usize << h;
        let m = matrix(width, height, (h * 100 + bottom) as u64);
        let want_tree = ref_tree(&m, width, h);
        let input = DevBuf::upload(&m);
        let tree = commit(&input, width, h, Layers::Fast);
        let mut rng = Rng(h as u64);
        let mut indices = vec![0, height - 1, 42 % height, 43 % height];
        indices.extend((0..12).map(|_| (rng.next() as usize) % height));
        let want: Vec<Digest> = indices.iter().flat_map(|&i| ref_path(&want_tree, h, i)).collect();

        let got = paths(&tree, (&input, width, height), (h, bottom), &indices, None);
        same_digests(&format!("paths h {h} bottom {bottom}"), &got, &want);

        if bottom > 0 {
            // Each query's aligned subtree only, in query order.
            let window = 1usize << bottom;
            let rows = indices.len() * window;
            let mut leaves = vec![0u32; width * rows];
            for (q, &index) in indices.iter().enumerate() {
                let start = (index >> bottom) << bottom;
                for c in 0..width {
                    for t in 0..window {
                        leaves[c * rows + q * window + t] = m[c * height + start + t];
                    }
                }
            }
            let window_rows: Vec<usize> = (0..indices.len()).map(|q| q * window).collect();
            let leaves = DevBuf::upload(&leaves);
            let got =
                paths(&tree, (&leaves, width, rows), (h, bottom), &indices, Some(&window_rows));
            same_digests(&format!("window paths h {h} bottom {bottom}"), &got, &want);
        }
    }
}

/// Openings of three inputs at once (the kernel's batch dimension, a 3-D launch) and of one input
/// as Rust launches it, for both getters (the BN254 getter is the same kernel).
#[test]
fn openings_match_the_rows() {
    let height = 1usize << 9;
    let widths = [5usize, 1, 33];
    let mats: Vec<Vec<u32>> =
        widths.iter().enumerate().map(|(k, &w)| matrix(w, height, 900 + k as u64)).collect();
    let bufs: Vec<DevBuf> = mats.iter().map(|m| DevBuf::upload(m)).collect();
    let total: usize = widths.iter().sum();
    let offsets: Vec<u64> =
        widths.iter().scan(0u64, |o, &w| Some(std::mem::replace(o, *o + w as u64))).collect();
    let indices: Vec<u64> = vec![0, 511, 7, 300, 7, 128];
    let want: Vec<u32> = indices
        .iter()
        .flat_map(|&i| {
            mats.iter().zip(&widths).flat_map(move |(m, &w)| row(m, w, height, i as usize))
        })
        .collect();

    let ptrs: Vec<u64> = bufs.iter().map(|b| b.ptr as u64).collect();
    let (ptrs, sizes, offs, idx) = (
        DevBuf::upload(&ptrs),
        DevBuf::upload(&widths.iter().map(|&w| w as u64).collect::<Vec<_>>()),
        DevBuf::upload(&offsets),
        DevBuf::upload(&indices),
    );
    for getter in [
        compute_openings_merkle_tree_koala_bear_16_kernel,
        compute_openings_merkle_tree_bn254_kernel,
    ] {
        let out = DevBuf::zeroed(indices.len() * total * 4);
        let (pp, op, ip, sp, fp) = (ptrs.ptr, out.ptr, idx.ptr, sizes.ptr, offs.ptr);
        let (nq, ni, mh, nv) = (indices.len() as u64, 3u64, height as u64, total as u64);
        let grid = Dim3 { x: 2, y: 2, z: 2 };
        let block = Dim3 { x: 4, y: 8, z: 2 };
        launch(unsafe { getter() }, grid, block, &mut args!(pp, op, ip, nq, ni, sp, fp, mh, nv), 0);
        assert_eq!(out.download::<u32>(indices.len() * total), want, "3-D openings");
    }

    // One input, 1-D, as compute_openings_at_indices launches it.
    let one = DevBuf::upload(&[bufs[2].ptr as u64]);
    let (w2, o0) = (DevBuf::upload(&[33u64]), DevBuf::upload(&[0u64]));
    let out = DevBuf::zeroed(indices.len() * 33 * 4);
    let (pp, op, ip, sp, fp) = (one.ptr, out.ptr, idx.ptr, w2.ptr, o0.ptr);
    let (nq, ni, mh, nv) = (indices.len() as u64, 1u64, height as u64, 33u64);
    let kernel = unsafe { compute_openings_merkle_tree_koala_bear_16_kernel() };
    launch(kernel, dim(1), dim(256), &mut args!(pp, op, ip, nq, ni, sp, fp, mh, nv), 0);
    let want: Vec<u32> =
        indices.iter().flat_map(|&i| row(&mats[2], 33, height, i as usize)).collect();
    assert_eq!(out.download::<u32>(indices.len() * 33), want, "1-D openings");
}

/// The BN254 paths getter is the KoalaBear kernel: the same digests in, the same paths out.
#[test]
fn bn254_paths_getter_copies_the_same_words() {
    let h = 7usize;
    let mut rng = Rng(254);
    let words: Vec<u32> = (0..((2usize << h) - 1) * 8).map(|_| rng.next() as u32).collect();
    let tree = DevBuf::upload(&words);
    let indices: Vec<u64> = vec![0, 127, 64, 3];
    let idx = DevBuf::upload(&indices);
    let mut outs = Vec::new();
    for getter in
        [compute_paths_merkle_tree_koala_bear_16_kernel, compute_paths_merkle_tree_bn254_kernel]
    {
        let out = DevBuf::zeroed(indices.len() * h * 32);
        let (op, ip, tp) = (out.ptr, idx.ptr, tree.ptr);
        let (stride, offset, shift, n, sh) = (h as u64, 0u64, 0u64, 4u64, h as u64);
        launch(
            unsafe { getter() },
            dim(1),
            dim(256),
            &mut args!(op, stride, offset, ip, shift, n, tp, sh),
            0,
        );
        outs.push(out.download::<u32>(indices.len() * h * 8));
    }
    assert_eq!(outs[0], outs[1]);
    // And they are the tree's siblings.
    let digests: Vec<Digest> = words.chunks(8).map(|c| c.try_into().unwrap()).collect();
    let want: Vec<u32> =
        indices.iter().flat_map(|&i| ref_path(&digests, h, i as usize)).flatten().collect();
    assert_eq!(outs[0], want);
}

/// G-DET: 20 commits of the same matrix give the same tree, equal to the CPU tree.
#[test]
fn repeated_commits_are_identical() {
    let (width, h) = (37usize, 12usize);
    let height = 1usize << h;
    let m = matrix(width, height, 2020);
    let input = DevBuf::upload(&m);
    let first: Vec<Digest> = commit(&input, width, h, Layers::Fast).download(2 * height - 1);
    for run in 1..20 {
        let again: Vec<Digest> = commit(&input, width, h, Layers::Fast).download(2 * height - 1);
        same_digests(&format!("run {run}"), &again, &first);
    }
    same_digests("against the CPU", &first, &ref_tree(&m, width, h));
}

/// The largest commit shape of the bench (64 columns, 2^22 rows: 1 GiB of trace), sampled: 2,048
/// random leaves against the sponge and 2,048 random inner nodes of every layer against the
/// compressor of their GPU children. `gpu-run` (not --light): about 1.4 GiB of device memory.
#[test]
#[ignore = "largest tier: run with plain gpu-run, --release"]
fn largest_tier_sampled() {
    let (width, h) = (64usize, 22usize);
    let height = 1usize << h;
    let m = matrix(width, height, 22);
    let input = DevBuf::upload(&m);
    let tree = commit(&input, width, h, Layers::Fast);
    let d: Vec<Digest> = tree.download(2 * height - 1);
    let mut rng = Rng(4096);
    for _ in 0..2048 {
        let r = (rng.next() as usize) % height;
        assert_eq!(d[height - 1 + r], ref_leaf(&row(&m, width, height, r)), "leaf {r}");
    }
    for k in 0..h {
        let layer = 1usize << k;
        for _ in 0..(2048 / h).max(1) {
            let idx = layer - 1 + (rng.next() as usize) % layer;
            assert_eq!(d[idx], ref_compress(&d[2 * idx + 1], &d[2 * idx + 2]), "node {idx}");
        }
    }
    eprintln!("largest tier: 64 x 2^22 committed, samples equal the CPU");
}

/// Throughput (recorded in the X1 note): the permutation alone (one thread per state, 64
/// permutations per thread in registers), and the commit of 64 columns by 2^22 rows (the CUDA
/// bench's shape, `bench_commit_koala_bear_16`), best of the last 10 of 20 runs.
#[test]
#[ignore = "measurement: run with plain gpu-run, --release, --nocapture"]
fn measure_throughput() {
    let g = gpu();
    let f = g.library.get_function("x1_permute_bench", None).unwrap();
    let pso = g.device.new_compute_pipeline_state_with_function(&f).unwrap();
    let (n, reps) = (1u32 << 20, 64u32);
    let mut rng = Rng(1);
    let states: Vec<u32> = (0..n as usize * WIDTH).map(|_| rng.word()).collect();
    let io = buffer(&states);
    let mut best = f64::MAX;
    for _ in 0..10 {
        let cb = g.queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(&pso);
        enc.set_buffer(0, Some(&io), 0);
        enc.set_bytes(1, 4, (&n as *const u32).cast());
        enc.set_bytes(2, 4, (&reps as *const u32).cast());
        enc.dispatch_thread_groups(MTLSize::new(n as u64 / 256, 1, 1), MTLSize::new(256, 1, 1));
        enc.end_encoding();
        let t = Instant::now();
        cb.commit();
        cb.wait_until_completed();
        best = best.min(t.elapsed().as_secs_f64());
    }
    let perms = n as f64 * reps as f64;
    eprintln!(
        "permutation: {perms} perms in {:.3} ms (commit-to-completion wall time, best of 10): {:.3} G perms/s",
        best * 1e3,
        perms / best / 1e9
    );

    let (width, h) = (64usize, 22usize);
    let height = 1usize << h;
    let m: Vec<u32> = (0..width * height)
        .map(|i| to_monty(((i as u32).wrapping_mul(2654435761)) >> 2) % P)
        .collect();
    let input = DevBuf::upload(&m);
    let digests = DevBuf::zeroed(((2usize << h) - 1) * 32);
    let mut best = f64::MAX;
    for i in 0..20 {
        ok(unsafe { cuda_stream_synchronize(DEFAULT_STREAM) });
        let t = Instant::now();
        leaf_hash(&input, &digests, width, h);
        compress_layers(&digests, h, Layers::Fast);
        ok(unsafe { cuda_stream_synchronize(DEFAULT_STREAM) });
        if i >= 10 {
            best = best.min(t.elapsed().as_secs_f64());
        }
    }
    let perms = (width * height / 8 + height) as f64;
    eprintln!(
        "commit 64 x 2^22: best {:.2} ms, {:.3} G perms/s, {:.1} GB/s of trace (wall, incl. sync)",
        best * 1e3,
        perms / best / 1e9,
        (width * height * 4) as f64 / best / 1e9
    );
    let peak = sp1_gpu_sys::metal::stream::device().current_allocated_size();
    eprintln!("device currentAllocatedSize after the commit runs: {peak} bytes");
}
