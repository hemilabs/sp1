//! Helpers shared by the H1e residency tests (`metal_residency.rs`, `metal_residency_heap.rs`):
//! the test library built from `tests/metal_h1e/*.metal` with the production build's settings,
//! and the critic's struct-pointer probe run through allocator memory.

use std::{
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, OnceLock},
};

use metal::{CommandQueue, ComputePipelineState, Library, MTLSize};
use sp1_gpu_sys::metal::{
    addr::{self, Region},
    alloc,
    budget::{self, BudgetScope},
    residency, METAL_MACOS_MIN,
};
use std::sync::Arc;

use crate::build_metal::{MacosMin, MetalBuild, MetalToolchain};

/// The probe's size: 2^20 words per buffer (4 MiB), as in the critic's probe.
pub const N: u32 = 1 << 20;

/// The test lock, with a clean allocator: nothing cached, the allocator budget scope.
pub fn setup() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    budget::set_limit_override(None);
    budget::set_scope_override(Some(BudgetScope::Allocator));
    alloc::release_cached();
    guard
}

pub struct Gpu {
    pub library: Library,
}

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The test library, built once per process.
pub fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
        let toolchain = MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain");
        let build = MetalBuild {
            crate_dir: crate_dir(),
            kernels_dir: crate_dir().join("tests/metal_h1e"),
            include_dirs: vec![crate_dir().join("metal/include")],
            out_dir: Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_h1e"),
            cache_dir: None,
            macos_min: MacosMin::parse(Some(METAL_MACOS_MIN)).unwrap(),
            debug_sources: false,
            jobs: Some(1),
        };
        let built = build.build(&toolchain).unwrap_or_else(|e| panic!("{e}"));
        eprintln!(
            "H1e test library {} ({:?}, key {}, {} inputs, record {})",
            built.metallib.display(),
            built.origin,
            built.key,
            built.inputs.len(),
            built.buildinfo.display()
        );
        let device = alloc::device().expect("no Metal device");
        let library = device.new_library_with_file(&built.metallib).unwrap();
        Gpu { library }
    })
}

pub fn pipeline(name: &str) -> ComputePipelineState {
    let device = alloc::device().unwrap();
    let f = gpu().library.get_function(name, None).unwrap();
    device.new_compute_pipeline_state_with_function(&f).unwrap()
}

/// A device block of `words` u32 from the allocator.
pub fn block(words: u32) -> Arc<Region> {
    alloc::alloc_device(words as u64 * 4, None).unwrap()
}

pub fn words(region: &Region) -> &'static mut [u32] {
    let r = addr::resolve_device(region.gpu).unwrap();
    // SAFETY: shared memory of at least len bytes, used by one test at a time, with no GPU work
    // in flight when the host touches it.
    unsafe { std::slice::from_raw_parts_mut(r.cpu() as *mut u32, (region.len / 4) as usize) }
}

/// How the probe makes its buffers resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declare {
    /// Only the residency layer (set mode: the queue's set; heap mode: `use_resident`).
    Layer,
    /// Nothing at all (the negative control).
    Nothing,
}

/// The struct-pointer probe: `out = a + 3 b` through a `Params` struct of `gpuAddress`es bound
/// with `setBytes`, and no `useResource`. Returns the number of wrong words.
pub fn struct_probe(
    queue: &CommandQueue,
    a: &Region,
    b: &Region,
    out: &Region,
    declare: Declare,
) -> u32 {
    let pso = pipeline("h1e_struct");
    for (i, (x, y)) in words(a).iter_mut().zip(words(b).iter_mut()).enumerate() {
        *x = i as u32;
        *y = (i as u32).wrapping_mul(5);
    }
    words(out).fill(0);
    #[repr(C)]
    struct Params {
        a: u64,
        b: u64,
        out: u64,
        n: u32,
    }
    let p = Params { a: a.gpu, b: b.gpu, out: out.gpu, n: N };
    run(queue, &pso, &p, declare);
    words(out)
        .iter()
        .take(N as usize)
        .enumerate()
        .filter(|&(i, &v)| v != (i as u32).wrapping_add((i as u32).wrapping_mul(15)))
        .count() as u32
}

/// The pointer-table probe: `out[i] = tbl[i & 3].p[i] ^ 0x5a` with the table in device memory.
/// Returns the number of wrong words.
pub fn table_probe(
    queue: &CommandQueue,
    tables: &[Arc<Region>; 4],
    tbl: &Region,
    out: &Region,
    declare: Declare,
) -> u32 {
    let pso = pipeline("h1e_table");
    for (k, t) in tables.iter().enumerate() {
        for (i, w) in words(t).iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(k as u32 + 1);
        }
    }
    let ptrs = addr::resolve_device(tbl.gpu).unwrap().cpu() as *mut u64;
    for (k, t) in tables.iter().enumerate() {
        // SAFETY: tbl holds at least 4 u64.
        unsafe { ptrs.add(k).write(t.gpu) };
    }
    words(out).fill(0);
    #[repr(C)]
    struct TParams {
        tbl: u64,
        out: u64,
        n: u32,
    }
    let p = TParams { tbl: tbl.gpu, out: out.gpu, n: N };
    run(queue, &pso, &p, declare);
    words(out)
        .iter()
        .take(N as usize)
        .enumerate()
        .filter(|&(i, &v)| v != ((i as u32).wrapping_mul((i as u32 & 3) + 1) ^ 0x5a))
        .count() as u32
}

fn run<P>(queue: &CommandQueue, pso: &ComputePipelineState, params: &P, declare: Declare) {
    let cb = queue.new_command_buffer();
    let enc = cb.new_compute_command_encoder();
    enc.set_compute_pipeline_state(pso);
    enc.set_bytes(0, std::mem::size_of::<P>() as u64, (params as *const P).cast());
    if declare == Declare::Layer {
        residency::use_resident(enc);
    }
    enc.dispatch_thread_groups(MTLSize::new((N / 256) as u64, 1, 1), MTLSize::new(256, 1, 1));
    enc.end_encoding();
    // The stream layer's commit hook (H1b `add_commit_hook`).
    residency::before_commit(cb);
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed, "{:?}", cb.status());
}
