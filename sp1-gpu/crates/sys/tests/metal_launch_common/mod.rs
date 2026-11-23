//! Shared helpers of the H1c launch and copy tests: probe kernels compiled from source at run
//! time (the production metallib has no ported getter yet), wrapped as the [`KernelDesc`] and
//! [`Pipeline`] the launch path takes, and device memory from the allocator (H1a), so kernels
//! reach it through `gpuAddress` with the residency layer as in production. Included by
//! `metal_launch.rs` only.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use metal::Library;
use sp1_gpu_sys::metal::kernels::{ArgKind, KernelDesc, KernelStatus, KernelUsage};
use sp1_gpu_sys::metal::launch::launch_pipeline;
use sp1_gpu_sys::metal::pso::{Pipeline, PsoSource};
use sp1_gpu_sys::metal::status;
use sp1_gpu_sys::metal::stream::{device, Stream};
use sp1_gpu_sys::runtime::{
    cuda_free, cuda_free_host, cuda_malloc, cuda_malloc_host, CudaRustError, Dim3,
};

pub const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct AddP { device uint* a; uint n; uint v; };
// a[i] += v.
kernel void h1c_add(constant AddP& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) p.a[i] += p.v;
}

struct Ext { uint v[4]; };
struct Tail { uint a; uint b; uint c; };
struct LayoutP {
    uchar b8; ushort b16; uint b32; ulong b64; device uint* out; Ext e; bool flag; Tail t;
    uchar last;
};
// Writes every field to out[0..13].
kernel void h1c_layout(constant LayoutP& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    p.out[0] = p.b8; p.out[1] = p.b16; p.out[2] = p.b32;
    p.out[3] = uint(p.b64); p.out[4] = uint(p.b64 >> 32);
    p.out[5] = p.e.v[0]; p.out[6] = p.e.v[1]; p.out[7] = p.e.v[2]; p.out[8] = p.e.v[3];
    p.out[9] = p.flag ? 1u : 0u; p.out[10] = p.t.a; p.out[11] = p.t.b; p.out[12] = p.t.c;
    p.out[13] = p.last;
}

struct FaultP { device uint* a; uint n; uint bad; };
// a[i] = i; the thread i == bad raises fault bit 4 (index clamped) on the launch's word.
kernel void h1c_fault(constant FaultP& p [[buffer(0)]],
                      device atomic_uint* fault [[buffer(30)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    if (i == p.bad) atomic_fetch_or_explicit(fault, 4u, memory_order_relaxed);
    p.a[i] = i;
}

struct SmemP { device uint* out; uint n; };
// Each threadgroup reverses its thread indices through dynamic threadgroup memory.
kernel void h1c_smem(constant SmemP& p [[buffer(0)]],
                     threadgroup uint* smem [[threadgroup(0)]],
                     uint i [[thread_position_in_grid]],
                     uint t [[thread_position_in_threadgroup]],
                     uint w [[threads_per_threadgroup]]) {
    smem[t] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < p.n) p.out[i] = smem[w - 1 - t];
}

struct StaticP { device uint* out; uint n; };
// 16 KiB of static threadgroup memory.
kernel void h1c_static_tg(constant StaticP& p [[buffer(0)]],
                          uint i [[thread_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]]) {
    threadgroup uint s[4096];
    for (uint k = t; k < 4096; k += 256) s[k] = k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < p.n) p.out[i] = s[(t * 17) % 4096];
}

struct TableP { device const ulong* table; device uint* out; uint n; };
// out[i] = (*table[0])[i] + (*table[1])[i]: two buffers reached only through addresses held in
// device memory.
kernel void h1c_table(constant TableP& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    device const uint* x = reinterpret_cast<device const uint*>(p.table[0]);
    device const uint* y = reinterpret_cast<device const uint*>(p.table[1]);
    p.out[i] = x[i] + y[i];
}

struct CountP { device atomic_uint* c; };
// One count per launch.
kernel void h1c_count(constant CountP& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) atomic_fetch_add_explicit(p.c, 1u, memory_order_relaxed);
}

// No parameters at all.
kernel void h1c_noargs(uint i [[thread_position_in_grid]]) {}
"#;

/// The message of a Metal runtime error.
pub fn message_of(e: CudaRustError) -> Option<String> {
    // SAFETY: every error the Metal runtime returns is one of `status`'s values.
    unsafe { status::message(e) }.map(str::to_owned)
}

#[track_caller]
pub fn ok(e: CudaRustError) {
    assert!(e == status::SUCCESS, "expected success, got {:?}", message_of(e));
}

#[track_caller]
pub fn must(r: Result<(), CudaRustError>) {
    if let Err(e) = r {
        panic!("Metal runtime error: {:?}", message_of(e));
    }
}

#[track_caller]
pub fn err_of(r: Result<(), CudaRustError>) -> String {
    match r {
        Err(e) => message_of(e).unwrap_or_else(|| "<sentinel>".into()),
        Ok(()) => panic!("expected an error, got success"),
    }
}

pub struct Kernel {
    pub desc: &'static KernelDesc,
    pub pipeline: Arc<Pipeline>,
}

fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        device().new_library_with_source(SOURCE, &metal::CompileOptions::new()).expect("kernels")
    })
}

/// The probe kernel `name` with parameters `args`; `simd32` as the table would mark it.
pub fn kernel(name: &'static str, args: &'static [ArgKind], simd32: bool) -> Kernel {
    let f = library().get_function(name, None).unwrap();
    let state = device().new_compute_pipeline_state_with_function(&f).unwrap();
    let pipeline = Arc::new(Pipeline {
        name: name.to_string(),
        max_total_threads_per_threadgroup: state.max_total_threads_per_threadgroup() as u32,
        thread_execution_width: state.thread_execution_width() as u32,
        static_threadgroup_memory_length: state.static_threadgroup_memory_length() as u32,
        state,
        source: PsoSource::Compiled,
        create_time: Duration::ZERO,
    });
    let desc = Box::leak(Box::new(KernelDesc {
        name,
        module: "tests",
        usage: KernelUsage::TestOnly,
        status: KernelStatus::Ported,
        args,
        max_tg: 1024,
        static_tg_bytes: pipeline.static_threadgroup_memory_length,
        simd32,
    }));
    Kernel { desc, pipeline }
}

pub const ADD_ARGS: &[ArgKind] = &[ArgKind::Ptr, ArgKind::U32, ArgKind::U32];

pub fn add_kernel() -> &'static Kernel {
    static K: OnceLock<Kernel> = OnceLock::new();
    K.get_or_init(|| kernel("h1c_add", ADD_ARGS, false))
}

/// Launches `k` with the parameter values `args` (one pointer per parameter, as CUDA's `void**`).
pub fn launch(
    k: &Kernel,
    grid: Dim3,
    block: Dim3,
    args: &[*const c_void],
    shmem: usize,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    // SAFETY: each pointer points at a value of its parameter's kind (the tests' contract).
    unsafe {
        launch_pipeline(
            k.desc,
            &k.pipeline,
            grid,
            block,
            args.as_ptr() as *const *mut c_void,
            shmem,
            stream,
        )
    }
}

/// `a[i] += v` for `i < n`, 256 threads per threadgroup.
pub fn add(a: u64, n: u32, v: u32, stream: &Arc<Stream>) -> Result<(), CudaRustError> {
    let args = [
        &a as *const u64 as *const c_void,
        &n as *const u32 as *const c_void,
        &v as *const u32 as *const c_void,
    ];
    launch(add_kernel(), Dim3::x(n.div_ceil(256)), Dim3::x(256), &args, 0, stream)
}

/// Device memory from the allocator (`cuda_malloc`); freed on drop.
pub struct DeviceMem {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl DeviceMem {
    pub fn new(bytes: usize) -> Self {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_malloc(&mut ptr, bytes) });
        Self { ptr, bytes }
    }

    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }

    /// The memory as seen from the CPU (all device memory is shared).
    pub fn host(&self) -> *mut u8 {
        sp1_gpu_sys::metal::addr::resolve_device(self.addr()).unwrap().cpu()
    }

    pub fn read_u32(&self, n: usize) -> Vec<u32> {
        assert!(n * 4 <= self.bytes);
        // SAFETY: shared memory of `bytes` bytes; read after the GPU is done (the tests' contract).
        unsafe { std::slice::from_raw_parts(self.host() as *const u32, n) }.to_vec()
    }

    pub fn write_u32(&self, values: &[u32]) {
        assert!(values.len() * 4 <= self.bytes);
        // SAFETY: as above, written while the GPU does not use it.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), self.host() as *mut u32, values.len())
        };
    }
}

impl Drop for DeviceMem {
    fn drop(&mut self) {
        // SAFETY: allocated by `cuda_malloc`.
        ok(unsafe { cuda_free(self.ptr) });
    }
}

/// Pinned host memory (`cuda_malloc_host`); freed on drop.
pub struct PinnedMem {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl PinnedMem {
    pub fn new(bytes: usize) -> Self {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: a writable slot.
        ok(unsafe { cuda_malloc_host(&mut ptr, bytes) });
        Self { ptr, bytes }
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: host memory of `bytes` bytes (the tests read it only while the GPU does not
        // write it).
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.bytes) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, written only while the GPU does not use it.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
    }
}

impl Drop for PinnedMem {
    fn drop(&mut self) {
        // SAFETY: allocated by `cuda_malloc_host`.
        ok(unsafe { cuda_free_host(self.ptr) });
    }
}
