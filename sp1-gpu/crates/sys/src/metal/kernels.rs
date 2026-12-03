//! The getter -> pipeline table of the Metal backend (`docs/metal-port/PLAN.md` section 3.2, H2).
//!
//! On CUDA, every `extern "C" fn <name>() -> KernelPtr` declared in `sys/src` returns the address
//! of a `__global__` function. On Metal the getters are Rust functions (generated into
//! [`table`](self) by `sp1-gpu/tools/metal/gen_kernel_table.py`) that return a tagged id. The id
//! indexes [`KERNELS`], whose entry names the kernel in the metallib (`[[host_name]]` = getter
//! name) and describes its parameters and limits for the launch path.
//!
//! Getters whose kernel is not written in MSL yet are [`KernelStatus::Unported`]: the getter
//! still returns its id, so code that only collects kernel pointers keeps working, and the launch
//! path panics with the kernel's name ([`launchable_kernel`]) instead of running anything.
//!
//! The table is checked in. After adding or changing a getter declaration or an MSL kernel
//! (with its `// @sp1-kernel` annotation), regenerate it with
//! `python3 sp1-gpu/tools/metal/gen_kernel_table.py`; the test `metal_kernel_table` fails while it
//! is stale. On a merge conflict in `kernels/table.rs`, regenerate instead of merging by hand.

use std::ffi::c_void;

use crate::runtime::KernelPtr;

// Generated; rustfmt would make it differ from the generator output (`--check`).
#[rustfmt::skip]
mod table;

pub use table::{declared_getter_pointers, KERNELS, KERNEL_COUNT};

/// The high 32 bits of every Metal kernel pointer ("SP1M"), so a pointer that did not come from a
/// getter is recognised instead of being read as an id.
pub const KERNEL_PTR_TAG: usize = 0x5350_314D << 32;

/// The kind of one kernel parameter, in declaration order (CUDA's `void** args` order). H1c packs
/// the parameters into the `Params` struct (PLAN section 3.3) from these; the generator checks
/// them against the fields of the kernel's `constant Params& [[buffer(0)]]` struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgKind {
    /// A device pointer, passed as its `gpuAddress`.
    Ptr,
    U8,
    U16,
    U32,
    I32,
    U64,
    I64,
    F32,
    /// A C `bool` (one byte).
    Bool,
    /// A KoalaBear element (4 bytes, Montgomery form).
    Felt,
    /// A KoalaBear degree-4 extension element (16 bytes, 4-byte aligned).
    Ext,
    /// A by-value struct of `size` bytes with alignment `align` (`bytes:<size>:<align>` in the
    /// annotation). `ptrs` (`bytes:<size>:<align>:ptrs`) marks a struct that holds device
    /// pointers (as `gpuAddress`, 8-byte aligned), which the packer checks with
    /// `SP1_METAL_DEBUG=1` like `Ptr` arguments (PLAN section 3.3).
    Bytes {
        size: u32,
        align: u32,
        ptrs: bool,
    },
    /// A by-value struct of `size` bytes with alignment `align` whose first `ptr_words` 8-byte
    /// words are device pointers and whose other bytes are scalars (`bytes:<size>:<align>:ptrs<k>`
    /// in the annotation; added by I4a for `JaggedMle<JaggedSumcheckData>`, five pointers then a
    /// `size_t`). With `SP1_METAL_DEBUG=1` the packer checks only those words, so a scalar field is
    /// not reported as an unresolved pointer.
    BytesPtrPrefix {
        size: u32,
        align: u32,
        ptr_words: u32,
    },
}

impl ArgKind {
    /// Size in bytes of the parameter.
    pub const fn size(self) -> usize {
        match self {
            ArgKind::U8 | ArgKind::Bool => 1,
            ArgKind::U16 => 2,
            ArgKind::U32 | ArgKind::I32 | ArgKind::F32 | ArgKind::Felt => 4,
            ArgKind::Ptr | ArgKind::U64 | ArgKind::I64 => 8,
            ArgKind::Ext => 16,
            ArgKind::Bytes { size, .. } | ArgKind::BytesPtrPrefix { size, .. } => size as usize,
        }
    }

    /// Alignment in bytes of the parameter.
    pub const fn align(self) -> usize {
        match self {
            ArgKind::Ext => 4,
            ArgKind::Bytes { align, .. } | ArgKind::BytesPtrPrefix { align, .. } => align as usize,
            other => other.size(),
        }
    }
}

/// Whether a getter's kernel exists in the metallib.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelStatus {
    /// The metallib has a kernel named after the getter, described by its annotation.
    Ported,
    /// No MSL kernel yet: launching it panics with its name.
    Unported,
}

/// Who calls a getter (from the generator's scan of `sp1-gpu/crates`, PLAN section 3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelUsage {
    /// Non-test code of a crate outside `sys` calls it.
    Live,
    /// Only tests, benches or `perf` call it.
    TestOnly,
    /// Declared but not called anywhere.
    Unreferenced,
}

/// One getter's kernel.
#[derive(Debug)]
pub struct KernelDesc {
    /// The getter's name, which is also the kernel's `[[host_name]]` in the metallib.
    pub name: &'static str,
    /// The `sys/src` module that declares the getter.
    pub module: &'static str,
    pub usage: KernelUsage,
    pub status: KernelStatus,
    /// The kernel's parameters in declaration order (empty when unported).
    pub args: &'static [ArgKind],
    /// The kernel's `[[max_total_threads_per_threadgroup(N)]]`, or 1024 when the kernel has none
    /// (0 when unported). The generator reads it from the MSL source and rejects an annotation
    /// `max_tg=` that differs. The PSO's own limit can be lower and is what the launch check
    /// enforces.
    pub max_tg: u32,
    /// Static threadgroup memory in bytes; dynamic memory comes on top at launch.
    pub static_tg_bytes: u32,
    /// The kernel assumes 32-wide simdgroups (block sizes must be multiples of the PSO's
    /// `threadExecutionWidth`).
    pub simd32: bool,
}

/// The pointer a getter returns for kernel `id`.
const fn kernel_ptr(id: usize) -> KernelPtr {
    KernelPtr((KERNEL_PTR_TAG | id) as *const c_void)
}

/// The id of a pointer returned by a getter of this table, or `None` for any other pointer.
pub fn kernel_id(ptr: &KernelPtr) -> Option<usize> {
    let raw = ptr.0 as usize;
    let id = raw ^ KERNEL_PTR_TAG;
    (raw & !0xFFFF_FFFF == KERNEL_PTR_TAG && id < KERNEL_COUNT).then_some(id)
}

/// The table entry of a getter's pointer, or `None` for a pointer that no getter returned.
pub fn kernel_desc(ptr: &KernelPtr) -> Option<&'static KernelDesc> {
    kernel_id(ptr).map(|id| &KERNELS[id])
}

/// The entry for `name` and its id.
pub fn kernel_by_name(name: &str) -> Option<(usize, &'static KernelDesc)> {
    KERNELS.binary_search_by(|k| k.name.cmp(name)).ok().map(|id| (id, &KERNELS[id]))
}

/// The entry of a kernel about to be launched.
///
/// # Panics
///
/// When `ptr` did not come from a getter, or when the kernel is not ported to MSL yet; the
/// message names the kernel, never failing silently (PLAN section 3.2).
pub fn launchable_kernel(ptr: &KernelPtr) -> &'static KernelDesc {
    let Some(desc) = kernel_desc(ptr) else {
        panic!("Metal launch of {:p}, which no sp1-gpu-sys getter returned", ptr.0);
    };
    if desc.status == KernelStatus::Unported {
        panic!(
            "Metal kernel `{}` (getter declared in sys/src/{}.rs) is not ported to MSL yet; \
             see sp1-gpu/docs/metal-port/PARITY.md",
            desc.name, desc.module
        );
    }
    desc
}

/// The ported kernels with their ids: the pipelines to build (H1d's PSO cache and prewarm).
pub fn ported_kernels() -> impl Iterator<Item = (usize, &'static KernelDesc)> {
    KERNELS.iter().enumerate().filter(|(_, k)| k.status == KernelStatus::Ported)
}
