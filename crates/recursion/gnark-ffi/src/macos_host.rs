//! macOS answers to the Linux host queries of the final-wrap provers (sp1-gpu
//! docs/metal-port/PLAN.md V2, S10): `/proc/meminfo` becomes `sysctl hw.memsize` and the Mach VM
//! statistics, `/proc/sys/kernel/random/boot_id` becomes `sysctl kern.bootsessionuuid`, and
//! `/proc/self/exe` becomes `proc_pidpath`. macOS has no cgroups, `oom_score_adj`, `/dev/shm` or
//! `/run/lock`; the callers say what they do instead.
//!
//! Raw system calls, declared here, so the module needs no crate beyond `std`.
//!
//! Only [`available`] is used without the `native` feature (by `host_memory`); the rest serve the
//! native-only final-wrap modules (`groth16_queue`, `gpu_cache`, `cpu_helper`) and is built with
//! them.

#[cfg(feature = "native")]
use std::ffi::OsString;
use std::ffi::{c_char, c_int, c_void, CStr};
#[cfg(feature = "native")]
use std::os::unix::ffi::OsStringExt;
#[cfg(feature = "native")]
use std::path::PathBuf;

extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> c_int;
    fn mach_host_self() -> u32;
    fn host_statistics64(host: u32, flavor: c_int, info: *mut c_int, count: *mut u32) -> c_int;
    fn mach_port_deallocate(task: u32, name: u32) -> c_int;
    /// What `mach_task_self()` (a macro in `<mach/mach_init.h>`) reads.
    static mach_task_self_: u32;
    #[cfg(feature = "native")]
    fn proc_pidpath(pid: c_int, buffer: *mut c_void, buffersize: u32) -> c_int;
    #[cfg(feature = "native")]
    fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut c_void) -> c_int;
}

/// `RUSAGE_INFO_V4` (`<sys/resource.h>`).
#[cfg(feature = "native")]
const RUSAGE_INFO_V4: c_int = 4;

/// `rusage_info_v4` (`<sys/resource.h>`) up to `ri_phys_footprint`, then room for the rest of it
/// (37 more `u64`s in V4) and later revisions.
#[cfg(feature = "native")]
#[repr(C)]
struct RusageInfo {
    uuid: [u8; 16],
    /// `ri_user_time` .. `ri_resident_size`.
    before: [u64; 7],
    phys_footprint: u64,
    rest: [u64; 64],
}

/// `HOST_VM_INFO64` (`<mach/host_info.h>`).
const HOST_VM_INFO64: c_int = 4;
/// `PROC_PIDPATHINFO_MAXSIZE` (`<sys/proc_info.h>`).
#[cfg(feature = "native")]
const PROC_PIDPATHINFO_MAXSIZE: usize = 4096;

/// The leading fields of `vm_statistics64` (`<mach/vm_statistics.h>`), which every revision of the
/// structure starts with, followed by room for the fields later revisions append: the kernel fills
/// at most `count` 32-bit words and says how many it wrote.
#[repr(C)]
struct VmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    rest: [u32; 192],
}

/// The words of [`VmStatistics64`] up to and including `speculative_count`: the kernel must have
/// written at least these for the figures to mean anything (`HOST_VM_INFO64_REV0_COUNT` covers
/// them).
const VM_STATS_FIELDS_WORDS: u32 = (4 * 4 + 9 * 8 + 2 * 4) / 4;

/// A `u64` sysctl, or `None` if the call fails or returns another size.
fn sysctl_u64(name: &CStr) -> Option<u64> {
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `value` is valid for `len` bytes of writes; no new value is set.
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == std::mem::size_of::<u64>()).then_some(value)
}

/// A string sysctl, or `None` if the call fails.
#[cfg(feature = "native")]
fn sysctl_string(name: &CStr) -> Option<String> {
    let mut buf = [0u8; 256];
    let mut len = buf.len();
    // SAFETY: `buf` is valid for `len` bytes of writes; no new value is set.
    let rc = unsafe {
        sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0)
    };
    if rc != 0 {
        return None;
    }
    let bytes = &buf[..len.min(buf.len())];
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8(bytes[..end].to_vec()).ok()
}

/// Host RAM in bytes (`hw.memsize`), for what reads `MemTotal` on Linux.
#[cfg(any(feature = "native", test))]
pub(crate) fn memsize() -> Option<u64> {
    sysctl_u64(c"hw.memsize").filter(|&bytes| bytes > 0)
}

/// The host's VM statistics (`host_statistics64(HOST_VM_INFO64)`), or `None` if the call fails or
/// writes fewer words than [`VM_STATS_FIELDS_WORDS`].
fn vm_statistics() -> Option<VmStatistics64> {
    // SAFETY: all-zero is a valid `VmStatistics64` (plain integers).
    let mut stats: VmStatistics64 = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<VmStatistics64>() / 4) as u32;
    // SAFETY: takes nothing; returns a send right to the host port, which this task now holds.
    let host = unsafe { mach_host_self() };
    // SAFETY: `stats` is valid for `count` 32-bit words of writes; `host` is the host port.
    let rc = unsafe {
        host_statistics64(
            host,
            HOST_VM_INFO64,
            (&mut stats as *mut VmStatistics64).cast(),
            &mut count,
        )
    };
    // `mach_host_self` added a user reference to the send right; give it back, so that repeated
    // calls do not accumulate them.
    // SAFETY: `host` is a send right this task holds; `mach_task_self_` is this task's port.
    unsafe { mach_port_deallocate(mach_task_self_, host) };
    (rc == 0 && count >= VM_STATS_FIELDS_WORDS).then_some(stats)
}

/// The pages [`available`] counts: the free queue, whose `free_count` already includes the
/// speculative pages (`vm_stat` prints `free_count - speculative_count` as "Pages free" and the
/// speculative ones on a line of their own), and the inactive queue. Purgeable pages are not
/// added: they sit in the active and inactive queues already, so adding `purgeable_count` would
/// count the inactive ones twice and the active ones (which the kernel takes only under pressure)
/// as free.
fn available_pages(stats: &VmStatistics64) -> u64 {
    u64::from(stats.free_count) + u64::from(stats.inactive_count)
}

/// Memory the host can still give a process, in bytes, for what reads `MemAvailable` on Linux:
/// free (speculative included) and inactive pages, which the kernel hands out before it
/// compresses or swaps anything, times the page size (`hw.pagesize`): `vm_stat`'s "Pages free" +
/// "Pages speculative" + "Pages inactive". Like `MemAvailable`, it counts clean page cache as
/// available.
pub(crate) fn available() -> Option<u64> {
    let page_size = sysctl_u64(c"hw.pagesize").filter(|&size| size > 0)?;
    Some(available_pages(&vm_statistics()?) * page_size)
}

/// This boot's session UUID (`kern.bootsessionuuid`), for what reads the boot id on Linux: the
/// same for every process until the next boot.
#[cfg(feature = "native")]
pub(crate) fn boot_session_id() -> Option<String> {
    sysctl_string(c"kern.bootsessionuuid").filter(|id| !id.is_empty())
}

/// The path of the executable this process runs (`proc_pidpath`), for what reads
/// `/proc/self/exe` on Linux: the file the kernel mapped, with symbolic links resolved, rather
/// than the path the process was started by. `None` if the call fails (for example, when the file
/// has been deleted since).
#[cfg(feature = "native")]
pub(crate) fn executable_path() -> Option<PathBuf> {
    let mut buf = vec![0u8; PROC_PIDPATHINFO_MAXSIZE];
    // SAFETY: `buf` is valid for `buf.len()` bytes of writes.
    let len = unsafe {
        proc_pidpath(std::process::id() as c_int, buf.as_mut_ptr().cast(), buf.len() as u32)
    };
    if len <= 0 {
        return None;
    }
    buf.truncate(len as usize);
    Some(PathBuf::from(OsString::from_vec(buf)))
}

/// This process's `phys_footprint` (`proc_pid_rusage`, `RUSAGE_INFO_V4`): what macOS charges it
/// for, the Metal prover's shared GPU buffers included. `None` if the call fails.
#[cfg(feature = "native")]
pub(crate) fn phys_footprint() -> Option<u64> {
    let info = rusage()?;
    (info.phys_footprint > 0).then_some(info.phys_footprint)
}

/// This process's `ri_lifetime_max_phys_footprint` (`proc_pid_rusage`, `RUSAGE_INFO_V4`): the
/// highest [`phys_footprint`] it has had, including peaks shorter than any sampler's period (the
/// Metal Groth16 helper's MSMs: sp1-gpu docs/metal-port/notes/B5.md). `None` if the call fails.
#[cfg(feature = "native")]
pub(crate) fn lifetime_max_phys_footprint() -> Option<u64> {
    // `ri_lifetime_max_phys_footprint` is the 29th `u64` after the UUID (V3), so `rest[20]`.
    let max = rusage()?.rest[20];
    (max > 0).then_some(max)
}

/// `proc_pid_rusage(getpid(), RUSAGE_INFO_V4)`, or `None` if it fails.
#[cfg(feature = "native")]
fn rusage() -> Option<RusageInfo> {
    let mut info = RusageInfo { uuid: [0; 16], before: [0; 7], phys_footprint: 0, rest: [0; 64] };
    // SAFETY: `info` is larger than `rusage_info_v4`, which the call writes.
    let rc = unsafe {
        proc_pid_rusage(
            std::process::id() as c_int,
            RUSAGE_INFO_V4,
            (&mut info as *mut RusageInfo).cast(),
        )
    };
    (rc == 0).then_some(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_ram_is_known() {
        let total = memsize().expect("hw.memsize");
        assert!(total >= 4 << 30, "{total}");
    }

    /// The available figure is a real one: positive and below the host's RAM.
    #[test]
    fn available_memory_is_below_host_ram() {
        let total = memsize().unwrap();
        let available = available().expect("host_statistics64");
        assert!(available > 0 && available < total, "{available} of {total}");
    }

    /// The figure is `vm_stat`'s "Pages free" + "Pages speculative" + "Pages inactive" (the
    /// formula `gpu-run` and `memguard` use without purgeable, which these queues already hold):
    /// within the range of two `vm_stat` readings taken around it, give or take 64 MiB of churn.
    /// Pages move between queues all the time on a busy host, so a few tries are allowed; a
    /// figure that counts the speculative pages twice (hundreds of MiB above) fails every one.
    #[test]
    fn available_matches_vm_stat() {
        fn vm_stat() -> u64 {
            let out = std::process::Command::new("/usr/bin/vm_stat").output().expect("vm_stat");
            let text = String::from_utf8(out.stdout).unwrap();
            let page_size: u64 = text
                .split("page size of ")
                .nth(1)
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|n| n.parse().ok())
                .expect("page size");
            let pages = |label: &str| -> u64 {
                text.lines()
                    .find_map(|line| line.strip_prefix(label))
                    .map(|rest| rest.trim().trim_end_matches('.').parse().unwrap())
                    .unwrap_or_else(|| panic!("{label} in {text}"))
            };
            (pages("Pages free:") + pages("Pages speculative:") + pages("Pages inactive:"))
                * page_size
        }
        const SLACK: u64 = 64 << 20;
        let mut seen = Vec::new();
        for _ in 0..8 {
            let before = vm_stat();
            let available = available().unwrap();
            let after = vm_stat();
            let (lo, hi) = (before.min(after), before.max(after));
            if available + SLACK >= lo && available <= hi + SLACK {
                eprintln!("available {available} vm_stat {before}..{after}");
                return;
            }
            seen.push((available, before, after));
        }
        panic!("available never within the vm_stat readings: {seen:?}");
    }

    /// The footprint grows by what this process touches (here 512 MiB of anonymous memory) and
    /// shrinks once it is unmapped: a footprint read from the wrong field of `rusage_info_v4`
    /// would not. Mapped directly, as the allocator would keep freed memory.
    #[cfg(feature = "native")]
    #[test]
    fn phys_footprint_follows_touched_memory() {
        const SIZE: usize = 512 << 20;
        let before = phys_footprint().expect("proc_pid_rusage");
        // SAFETY: an anonymous private mapping, touched only within its length, then unmapped.
        let with = unsafe {
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE,
                -1,
                0,
            );
            assert_ne!(ptr, libc::MAP_FAILED);
            for offset in (0..SIZE).step_by(4096) {
                ptr.cast::<u8>().add(offset).write_volatile(1);
            }
            let with = phys_footprint().unwrap();
            assert_eq!(libc::munmap(ptr, SIZE), 0);
            with
        };
        let after = phys_footprint().unwrap();
        let most = (SIZE as u64) * 9 / 10;
        assert!(with >= before + most, "{before} -> {with}");
        assert!(after + most <= with, "{with} -> {after} after the unmap");
        // The lifetime maximum keeps the peak after the unmap (B5: read from the right field).
        let max = lifetime_max_phys_footprint().expect("ri_lifetime_max_phys_footprint");
        assert!(max >= with && max >= after + most, "lifetime max {max}, peak {with}, now {after}");
    }

    /// A UUID, and the same on every call.
    #[cfg(feature = "native")]
    #[test]
    fn boot_session_id_is_a_stable_uuid() {
        let id = boot_session_id().expect("kern.bootsessionuuid");
        assert_eq!(id.chars().filter(char::is_ascii_hexdigit).count(), 32, "{id}");
        assert_eq!(boot_session_id().as_deref(), Some(id.as_str()));
    }

    /// The running test binary, by the kernel's account, is the one `current_exe` names.
    #[cfg(feature = "native")]
    #[test]
    fn executable_path_is_this_binary() {
        let path = executable_path().expect("proc_pidpath");
        assert!(path.is_absolute(), "{}", path.display());
        let current = std::env::current_exe().unwrap().canonicalize().unwrap();
        assert_eq!(path.canonicalize().unwrap(), current);
    }
}
