//! Device information and the remaining runtime functions on Metal (H1d; PLAN section 3.1 rows
//! "Device info" and "Profiling", errata E-W0-7).
//!
//! The functions exported here are the 9 of the 49 `runtime.rs` functions that no other W1 item
//! owns: `cuda_get_device_name`, `cuda_sm_count`, `sp1_video_memory_budget`, `sp1_hip_wave64`,
//! `sp1_hip_arena_bytes`, `sp1_hip_arena_scatters`, `sp1_profile_flush`, `nvtx_range_start` and
//! `nvtx_range_end`. Memory is H1a's, streams and events H1b's, launches and copies H1c's.
//!
//! Ported from the CUDA runtime (`lib/runtime/memory.cu:150-164`, `lib/runtime/stream.cu:982-1033`
//! and `:1166-1205`) and its SYCL counterpart (`lib/sycl/runtime.cpp:681-689`, `:752`, `:861-866`,
//! `:1082-1083`), which is the model for the values with no Apple meaning.

use std::{ffi::c_char, sync::OnceLock};

use metal::Device;

use super::status::{error, SUCCESS};
use crate::runtime::CudaRustError;

/// The process's Metal device (`MTLCreateSystemDefaultDevice`), or None on a Mac without one.
///
/// The first call also starts the PSO prewarm thread when `SP1_METAL_PREWARM=1`
/// ([`super::pso::start_prewarm_from_env`]): the first runtime call of a server (its memory query
/// at sizing) then starts compiling the kernels while the server still sets up.
pub fn device() -> Option<&'static Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    let mut created = false;
    let device = DEVICE
        .get_or_init(|| {
            created = true;
            Device::system_default()
        })
        .as_ref();
    if created && device.is_some() {
        super::pso::start_prewarm_from_env();
    }
    device
}

/// The Mac's physical memory in bytes (`hw.memsize`, which the GPU shares), read once; None
/// when sysctl does not answer.
pub fn physical_memory_bytes() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok())
    })
}

/// The device's name, e.g. `Apple M5 Max` (`MTLDevice.name`).
pub fn device_name() -> Option<&'static str> {
    static NAME: OnceLock<Option<String>> = OnceLock::new();
    NAME.get_or_init(|| device().map(|d| d.name().to_owned())).as_deref()
}

/// The GPU's core count (`AGXAccelerator`'s `gpu-core-count` in the IORegistry, the number System
/// Information reports; 32 on an M5 Max), or None when the registry does not have it.
pub fn gpu_core_count() -> Option<u32> {
    static COUNT: OnceLock<Option<u32>> = OnceLock::new();
    *COUNT.get_or_init(iokit::gpu_core_count)
}

/// `MTLDevice.architecture.name` (e.g. `applegpu_g17s`, the `metal-tt -arch` name), or None on
/// an OS without it. Offline binary archives are made per architecture ([`super::pso`]).
pub fn gpu_architecture() -> Option<&'static str> {
    static ARCH: OnceLock<Option<String>> = OnceLock::new();
    ARCH.get_or_init(|| device().and_then(|d| objc_util::architecture_name(d))).as_deref()
}

/// The OS build (`ProductBuildVersion`, e.g. `25A354`), read once: a new build can bring a new
/// GPU compiler, so offline archives are keyed by it.
pub fn os_build() -> Option<&'static str> {
    static BUILD: OnceLock<Option<String>> = OnceLock::new();
    BUILD
        .get_or_init(|| {
            system_version_value("ProductBuildVersion").or_else(|| {
                std::process::Command::new("/usr/sbin/sysctl")
                    .args(["-n", "kern.osversion"])
                    .output()
                    .ok()
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
                    .filter(|s| !s.is_empty())
            })
        })
        .as_deref()
}

/// The OS product version (`ProductVersion`, e.g. `27.2.1`), read once.
pub fn os_version() -> Option<&'static str> {
    static VERSION: OnceLock<Option<String>> = OnceLock::new();
    VERSION.get_or_init(|| system_version_value("ProductVersion")).as_deref()
}

/// A string value of `/System/Library/CoreServices/SystemVersion.plist`.
fn system_version_value(key: &str) -> Option<String> {
    let plist = std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").ok()?;
    plist
        .split(&format!("<key>{key}</key>"))
        .nth(1)
        .and_then(|rest| rest.split("<string>").nth(1))
        .and_then(|rest| rest.split("</string>").next())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Writes the device's name to `name`, NUL-terminated and cut to `len - 1` bytes, like the CUDA
/// shim's `snprintf` (`memory.cu:150-157`). Nothing is written when `len` is 0.
///
/// # Safety
///
/// `name` must be valid for writes of `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn cuda_get_device_name(name: *mut c_char, len: usize) -> CudaRustError {
    let Some(device_name) = device_name() else {
        return error("cuda_get_device_name: no Metal device");
    };
    if len == 0 {
        return SUCCESS;
    }
    if name.is_null() {
        return error("cuda_get_device_name: null buffer");
    }
    let n = device_name.len().min(len - 1);
    // SAFETY: the caller gives `len` writable bytes, and n + 1 <= len.
    unsafe {
        std::ptr::copy_nonoverlapping(device_name.as_ptr().cast::<c_char>(), name, n);
        *name.add(n) = 0;
    }
    SUCCESS
}

/// CUDA's multiprocessor count, used to size grids (`2 * sm_count` blocks in zerocheck and
/// LogUp-GKR): the GPU's core count on Metal, as SYCL gives its compute units
/// (`sycl/runtime.cpp:861`). An error when the count is unknown; `cuda_sm_count_cached` then
/// takes 128.
///
/// # Safety
///
/// `count` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn cuda_sm_count(count: *mut i32) -> CudaRustError {
    if count.is_null() {
        return error("cuda_sm_count: null pointer");
    }
    match gpu_core_count().and_then(|c| i32::try_from(c).ok()) {
        Some(c) => {
            // SAFETY: checked non-null; the caller gives a writable i32.
            unsafe { *count = c };
            SUCCESS
        }
        None => error("cuda_sm_count: the IORegistry has no gpu-core-count for this GPU"),
    }
}

/// The DXGI video memory budget: 0 ("unknown") everywhere but HIP on Windows, as on CUDA and
/// SYCL. Its one caller (`builder.rs:123`) reads it only on Windows HIP. The Metal working-set
/// budget is `cuda_mem_get_info`'s (H1a, PLAN section 2.2).
#[no_mangle]
pub extern "C" fn sp1_video_memory_budget() -> u64 {
    0
}

/// 0: Apple GPUs run 32-wide SIMD groups, never HIP's 64-wide wavefronts (E-W0-7).
#[no_mangle]
pub extern "C" fn sp1_hip_wave64() -> u32 {
    0
}

/// 0: there is no HIP arena on Metal (E-W0-7).
#[no_mangle]
pub extern "C" fn sp1_hip_arena_bytes() -> usize {
    0
}

/// 0: there is no HIP arena on Metal (E-W0-7).
#[no_mangle]
pub extern "C" fn sp1_hip_arena_scatters() -> u32 {
    0
}

/// The first writer of [`sp1_profile_flush`]: the `SP1_METAL_PROFILE` report, set by the launch
/// layer's profile (H1c) when `SP1_METAL_PROFILE=1`. The `SP1_GPU_KERNEL_PROFILE` profile and the
/// `SP1_METAL_TIMELINE` events (O1) are written by a hook of [`add_profile_flush_hook`].
static PROFILE_FLUSH: OnceLock<fn()> = OnceLock::new();

/// Sets the function [`sp1_profile_flush`] calls (once per process; a second call is refused).
pub fn set_profile_flush_hook(flush: fn()) -> Result<(), fn()> {
    PROFILE_FLUSH.set(flush)
}

/// More writers for [`sp1_profile_flush`] (O1: the kernel profile and the timeline, beside the
/// `SP1_METAL_PROFILE` report that [`set_profile_flush_hook`] holds).
static PROFILE_FLUSH_MORE: std::sync::Mutex<Vec<fn()>> = std::sync::Mutex::new(Vec::new());

/// Adds a function [`sp1_profile_flush`] calls, after the one of [`set_profile_flush_hook`] (O1).
pub fn add_profile_flush_hook(flush: fn()) {
    PROFILE_FLUSH_MORE.lock().unwrap_or_else(|e| e.into_inner()).push(flush);
}

/// Writes the kernel profile now (`stream.cu:1166`): calls the hook set by
/// [`set_profile_flush_hook`], if any, then those of [`add_profile_flush_hook`].
#[no_mangle]
pub extern "C" fn sp1_profile_flush() {
    if let Some(flush) = PROFILE_FLUSH.get() {
        flush();
    }
    let more = PROFILE_FLUSH_MORE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for flush in more {
        flush();
    }
}

/// An NVTX range: a no-op returning 0, as without NVTX on CUDA and on SYCL
/// (`sycl/runtime.cpp:1082`). (PLAN 3.1 allows `os_signpost` ranges or a no-op; the signpost
/// API is a set of C macros over private functions, so ranges are left to a profiling item.)
/// The return type is `NvtxRangeId`'s `repr(transparent)` u64.
#[no_mangle]
pub extern "C" fn nvtx_range_start(_name: *const c_char) -> u64 {
    0
}

/// Ends an NVTX range: a no-op (see [`nvtx_range_start`]).
#[no_mangle]
pub extern "C" fn nvtx_range_end(_id: u64) {}

/// Objective-C calls metal-rs 0.29 does not wrap.
mod objc_util {
    use std::ffi::{c_char, CStr};

    use metal::{
        foreign_types::ForeignTypeRef,
        objc::{
            runtime::{Object, Sel, BOOL, NO},
            Message,
        },
        DeviceRef,
    };

    fn sel(name: &CStr) -> Sel {
        Sel::register(name.to_str().expect("selector names are ASCII"))
    }

    /// `device.architecture.name.UTF8String`, checking `respondsToSelector:` first.
    pub(super) fn architecture_name(device: &DeviceRef) -> Option<String> {
        let device = device.as_ptr().cast::<Object>();
        // SAFETY: plain Objective-C messages to a live MTLDevice and the objects it returns
        // (not owned: `architecture` and `name` are +0), each checked for nil; the selector
        // is checked with respondsToSelector: before it is sent.
        unsafe {
            let responds: BOOL = (*device)
                .send_message(sel(c"respondsToSelector:"), (sel(c"architecture"),))
                .ok()?;
            if responds == NO {
                return None;
            }
            let arch: *mut Object = (*device).send_message(sel(c"architecture"), ()).ok()?;
            if arch.is_null() {
                return None;
            }
            let name: *mut Object = (*arch).send_message(sel(c"name"), ()).ok()?;
            if name.is_null() {
                return None;
            }
            let utf8: *const c_char = (*name).send_message(sel(c"UTF8String"), ()).ok()?;
            (!utf8.is_null()).then(|| CStr::from_ptr(utf8).to_string_lossy().into_owned())
        }
    }
}

/// The GPU's core count from the IORegistry (copied from risc0's
/// `zkp/src/hal/metal/poseidon254.rs` `iokit` module; IOKit and CoreFoundation are system
/// frameworks, no crate).
mod iokit {
    use std::ffi::{c_char, c_void};

    type CFTypeRef = *const c_void;

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
        fn IORegistryEntryCreateCFProperty(
            entry: u32,
            key: CFTypeRef,
            allocator: CFTypeRef,
            options: u32,
        ) -> CFTypeRef;
        fn IOObjectRelease(object: u32) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFStringCreateWithCString(
            alloc: CFTypeRef,
            s: *const c_char,
            encoding: u32,
        ) -> CFTypeRef;
        fn CFGetTypeID(cf: CFTypeRef) -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFNumberGetValue(number: CFTypeRef, the_type: isize, value: *mut c_void) -> u8;
        fn CFRelease(cf: CFTypeRef);
    }

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT64_TYPE: isize = 4;

    pub(super) fn gpu_core_count() -> Option<u32> {
        // SAFETY: plain IOKit / CoreFoundation calls; every object created here is released
        // (IOServiceGetMatchingService consumes `matching`), and the property's type is checked
        // before it is read.
        unsafe {
            let matching = IOServiceMatching(c"AGXAccelerator".as_ptr());
            if matching.is_null() {
                return None;
            }
            let service = IOServiceGetMatchingService(0, matching);
            if service == 0 {
                return None;
            }
            let key = CFStringCreateWithCString(
                std::ptr::null(),
                c"gpu-core-count".as_ptr(),
                K_CF_STRING_ENCODING_UTF8,
            );
            let value = if key.is_null() {
                std::ptr::null()
            } else {
                let v = IORegistryEntryCreateCFProperty(service, key, std::ptr::null(), 0);
                CFRelease(key);
                v
            };
            IOObjectRelease(service);
            if value.is_null() {
                return None;
            }
            let mut n: i64 = 0;
            let ok = CFGetTypeID(value) == CFNumberGetTypeID()
                && CFNumberGetValue(value, K_CF_NUMBER_SINT64_TYPE, (&mut n as *mut i64).cast())
                    != 0;
            CFRelease(value);
            (ok && n > 0 && n <= u32::MAX as i64).then_some(n as u32)
        }
    }
}

/// The IOKit call's result, for tests: lets them tell "no registry entry" from "not cached yet".
#[doc(hidden)]
pub fn gpu_core_count_uncached() -> Option<u32> {
    iokit::gpu_core_count()
}
