//! Shared helpers of the H1b stream/event tests: probe kernels compiled from source at run time
//! (so the production metallib carries no test kernels), untracked shared buffers that kernels
//! reach only through `gpuAddress` (the SP1 shape, PLAN section 3.3), and a launcher over
//! `Stream::encode_compute`. Included by `metal_stream.rs`.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use metal::{Buffer, ComputePipelineState, Library, MTLResourceOptions, MTLResourceUsage, MTLSize};
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::metal::stream::{device, Stream};
use sp1_gpu_sys::runtime::CudaRustError;

/// `unwrap` for results whose error is a `CudaRustError` (which has no `Debug`).
pub trait Must<T> {
    fn must(self) -> T;
}

impl<T> Must<T> for Result<T, CudaRustError> {
    #[track_caller]
    fn must(self) -> T {
        match self {
            Ok(v) => v,
            Err(e) => panic!("Metal runtime error: {:?}", status::message(e)),
        }
    }
}

pub const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct P { device uint* a; device uint* b; uint n; uint iters; uint tag; uint never; };
// Spins `iters` rounds per thread, then writes `tag` to a[i]. `never` is 0 at run time, which the
// compiler cannot know, so the loop is kept.
kernel void h1b_slow_write(constant P& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    uint x = i ^ p.tag;
    for (uint k = 0; k < p.iters; k++) { x = x * 1664525u + 1013904223u; }
    p.a[i] = p.tag + (x & p.never);
}
// b[i] = a[i].
kernel void h1b_copy(constant P& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    p.b[i] = p.a[i];
}
// Writes through `a`, which the test points at unmapped GPU memory.
kernel void h1b_fault(constant P& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    p.a[(ulong)i * 1048576ul] = p.tag;
}
// Writes far past the end of the buffer bound at index 1 (caught by shader validation).
kernel void h1b_fault_bound(constant P& p [[buffer(0)]], device uint* out [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    out[(ulong)i * 1048576ul + 4096ul] = p.tag;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Params {
    pub a: u64,
    pub b: u64,
    pub n: u32,
    pub iters: u32,
    pub tag: u32,
    pub never: u32,
}

pub struct Kernels {
    pub slow_write: ComputePipelineState,
    pub copy: ComputePipelineState,
    pub fault: ComputePipelineState,
    pub fault_bound: ComputePipelineState,
}

pub fn kernels() -> &'static Kernels {
    static K: OnceLock<Kernels> = OnceLock::new();
    K.get_or_init(|| {
        let opts = metal::CompileOptions::new();
        let lib: Library = device().new_library_with_source(SOURCE, &opts).expect("probe kernels");
        let pso = |name: &str| {
            let f = lib.get_function(name, None).unwrap();
            device().new_compute_pipeline_state_with_function(&f).unwrap()
        };
        Kernels {
            slow_write: pso("h1b_slow_write"),
            copy: pso("h1b_copy"),
            fault: pso("h1b_fault"),
            fault_bound: pso("h1b_fault_bound"),
        }
    })
}

/// A shared buffer of `n` u32 with hazard tracking off, filled with `fill`.
pub fn buffer(n: usize, fill: u32) -> Buffer {
    let b = device().new_buffer(
        (n * 4) as u64,
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
    );
    self::fill(&b, fill);
    b
}

/// Fills a shared buffer from the CPU.
pub fn fill(b: &Buffer, value: u32) {
    let n = b.length() as usize / 4;
    // SAFETY: shared storage of n u32; the tests write it only while the GPU does not use it.
    unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut u32, n) }.fill(value);
}

/// A copy of a shared buffer's first `n` u32.
pub fn read(b: &Buffer, n: usize) -> Vec<u32> {
    assert!(n * 4 <= b.length() as usize);
    // SAFETY: shared storage of at least n u32.
    unsafe { std::slice::from_raw_parts(b.contents() as *const u32, n) }.to_vec()
}

/// Encodes one dispatch of `pso` over `p.n` threads on `stream`. The buffers are made resident
/// with `useResource` (H1e's residency set replaces this later); the kernel only sees addresses.
pub fn launch(stream: &Stream, pso: &ComputePipelineState, p: Params, resident: &[&Buffer]) {
    stream
        .encode_compute(|pass| {
            let enc = pass.encoder;
            enc.set_compute_pipeline_state(pso);
            enc.set_bytes(
                0,
                std::mem::size_of::<Params>() as u64,
                &p as *const Params as *const std::ffi::c_void,
            );
            for b in resident {
                enc.use_resource(b, MTLResourceUsage::Read | MTLResourceUsage::Write);
            }
            let tg = 256u64;
            let groups = (p.n as u64).div_ceil(tg);
            enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tg, 1, 1));
            *pass.dispatches += 1;
        })
        .must();
}

pub fn slow(a: &Buffer, n: u32, iters: u32, tag: u32) -> Params {
    Params { a: a.gpu_address(), b: 0, n, iters, tag, never: 0 }
}

pub fn copy(a: &Buffer, b: &Buffer, n: u32) -> Params {
    Params { a: a.gpu_address(), b: b.gpu_address(), n, iters: 0, tag: 0, never: 0 }
}

/// Number of entries of `b` that differ from `want`.
pub fn mismatches(b: &Buffer, n: usize, want: u32) -> usize {
    read(b, n).iter().filter(|&&v| v != want).count()
}

/// Waits for `cond` up to `timeout`.
pub fn wait_until(timeout: Duration, mut cond: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while !cond() {
        if start.elapsed() > timeout {
            return false;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    true
}
