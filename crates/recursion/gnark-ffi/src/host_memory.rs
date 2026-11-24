//! How much memory this process can still use: what decides between the final wrap's provers, and
//! how tightly the CPU helper must keep its heap.

use std::path::Path;

/// Memory this process can still use, in bytes: `MemAvailable`, or less where a cgroup v2 limit
/// leaves less headroom. In a container, or a systemd scope with `MemoryMax` (as a miner runs its
/// workers), host RAM says nothing about what this process may use. Page cache the kernel can drop
/// counts as available, as it does in `MemAvailable`: a prover reads ~7.5 GB of circuit files each
/// Groth16 proof, which its cgroup is charged for.
///
/// On macOS, where there is no `/proc` and no cgroup, it is what [`set_unified_memory_query`]
/// registered (the Metal prover registers one; docs/metal-port/PLAN.md E-W0-10), and without one
/// the host's free (speculative included) and inactive memory from the Mach VM statistics
/// (docs/metal-port/PLAN.md V2, S10): the figure for processes without a Metal prover, such as
/// the Groth16 CPU helper and CPU-only provers. Before V2 it was unknown there; sp1-prover's
/// `release_recycled_event_buffers_if_short` (below 64 GiB) and `default_record_turns` now read
/// the Mach figure on such a Mac (PARITY.md, V2 rows).
pub fn available() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        if let Some(query) = UNIFIED_MEMORY_QUERY.get() {
            return query();
        }
        if let Some(available) = crate::macos_host::available() {
            return Some(available);
        }
    }
    available_from(
        std::fs::read_to_string("/proc/meminfo").ok().as_deref(),
        std::fs::read_to_string("/proc/self/cgroup").ok().as_deref(),
        Path::new("/sys/fs/cgroup"),
    )
}

/// [`set_unified_memory_query`]'s query.
#[cfg(target_os = "macos")]
static UNIFIED_MEMORY_QUERY: std::sync::OnceLock<fn() -> Option<u64>> = std::sync::OnceLock::new();

/// macOS only: makes [`available`] (and so the final wrap's choices: giving back the recycled event
/// buffers, the CPU helper's heap limit, the GPU wrap's host-memory check, prestarting) ask `query`
/// for the rest of the process. A Mac's GPU shares the host's memory, so the Metal prover answers
/// from its working-set budget (docs/metal-port/PLAN.md E-W0-10). The first registration wins.
/// Nothing registers one on other hosts, nor on a Mac without the Metal prover, where [`available`]
/// reads the Mach VM statistics instead (V2, S10).
#[cfg(target_os = "macos")]
pub fn set_unified_memory_query(query: fn() -> Option<u64>) {
    let _ = UNIFIED_MEMORY_QUERY.set(query);
}

/// [`available`], or on Windows, where that is unknown, the physical memory the system reports
/// available (`GlobalMemoryStatusEx`): for the decisions made on Windows hosts too, such as
/// prestarting the GPU Groth16 helper. [`available`] itself stays unknown there, for the decisions
/// tuned on Linux only.
pub fn available_on_any_host() -> Option<u64> {
    #[cfg(windows)]
    {
        memory_status().map(|status| status.avail_phys)
    }
    #[cfg(not(windows))]
    available()
}

/// The host's physical memory on Windows (`GlobalMemoryStatusEx`), in bytes, which sizes the
/// final-wrap queue there.
#[cfg(all(windows, feature = "native"))]
pub(crate) fn total_physical_on_windows() -> Option<u64> {
    memory_status().map(|status| status.total_phys)
}

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

#[cfg(windows)]
fn memory_status() -> Option<MemoryStatusEx> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    // SAFETY: a zeroed MEMORYSTATUSEX with its length set, as the call requires.
    let mut status: MemoryStatusEx = unsafe { std::mem::zeroed() };
    status.length = std::mem::size_of::<MemoryStatusEx>() as u32;
    // SAFETY: `status` is a valid MEMORYSTATUSEX for the call to fill in.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

/// This process's cgroup v2 path, from `/proc/self/cgroup`.
#[cfg(feature = "native")]
pub(crate) fn own_cgroup() -> Option<String> {
    cgroup_v2_path(&std::fs::read_to_string("/proc/self/cgroup").ok()?).map(str::to_string)
}

/// The cgroup v2 line is `0::<path>`; on a hybrid host the v1 lines come first.
fn cgroup_v2_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup.lines().find_map(|line| line.strip_prefix("0::"))
}

/// [`available`] from the contents of `/proc/meminfo` and `/proc/self/cgroup`, with the cgroup v2
/// hierarchy mounted at `cgroup_root`.
fn available_from(
    meminfo: Option<&str>,
    proc_cgroup: Option<&str>,
    cgroup_root: &Path,
) -> Option<u64> {
    let available = meminfo.and_then(|meminfo| {
        meminfo.lines().find_map(|line| {
            let kb = line.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim();
            kb.parse::<u64>().ok().map(|kb| kb * 1024)
        })
    });
    let headroom =
        proc_cgroup.and_then(cgroup_v2_path).and_then(|path| cgroup_headroom(cgroup_root, path));
    match (available, headroom) {
        (Some(available), Some(headroom)) => Some(available.min(headroom)),
        (available, headroom) => available.or(headroom),
    }
}

/// The least headroom, `memory.max - memory.current` plus the inactive page cache in
/// `memory.stat`, of the cgroup at `path` under `root` and of its ancestors. `None` when none of
/// them has a limit.
fn cgroup_headroom(root: &Path, path: &str) -> Option<u64> {
    let read = |dir: &Path, file: &str| std::fs::read_to_string(dir.join(file)).ok();
    let mut dir = root.join(path.trim_start_matches('/'));
    let mut least: Option<u64> = None;
    loop {
        if let (Some(max), Some(current)) = (read(&dir, "memory.max"), read(&dir, "memory.current"))
        {
            if let (Ok(max), Ok(current)) =
                (max.trim().parse::<u64>(), current.trim().parse::<u64>())
            {
                let reclaimable = read(&dir, "memory.stat")
                    .and_then(|stat| {
                        stat.lines().find_map(|line| {
                            line.strip_prefix("inactive_file ")?.trim().parse::<u64>().ok()
                        })
                    })
                    .unwrap_or(0);
                let headroom = max.saturating_sub(current.saturating_sub(reclaimable));
                least = Some(least.map_or(headroom, |least| least.min(headroom)));
            }
        }
        if dir == root || !dir.pop() {
            return least;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// A limit anywhere up the cgroup tree caps what the proof may use, and the tightest wins.
    #[test]
    fn cgroup_limits_cap_available_memory() {
        let root = tempfile::tempdir().unwrap();
        let leaf = root.path().join("user.slice/worker.scope");
        std::fs::create_dir_all(&leaf).unwrap();
        let set = |dir: &Path, max: &str, current: &str| {
            std::fs::write(dir.join("memory.max"), max).unwrap();
            std::fs::write(dir.join("memory.current"), current).unwrap();
        };
        // No limits anywhere: no opinion.
        set(&leaf, "max\n", "100\n");
        assert_eq!(cgroup_headroom(root.path(), "/user.slice/worker.scope"), None);
        // The leaf has 24 GiB with 20 GiB in use; its parent allows more.
        set(&leaf, &(24 * GIB).to_string(), &(20 * GIB).to_string());
        set(&root.path().join("user.slice"), &(64 * GIB).to_string(), &(30 * GIB).to_string());
        assert_eq!(cgroup_headroom(root.path(), "/user.slice/worker.scope"), Some(4 * GIB));
        // Now the parent is the tighter one.
        set(&root.path().join("user.slice"), &(32 * GIB).to_string(), &(31 * GIB).to_string());
        assert_eq!(cgroup_headroom(root.path(), "/user.slice/worker.scope"), Some(GIB));
        // Page cache the kernel can drop is not in the way.
        let stat = format!("anon {}\nfile {}\ninactive_file {}\n", 25 * GIB, 6 * GIB, 5 * GIB);
        std::fs::write(root.path().join("user.slice/memory.stat"), stat).unwrap();
        assert_eq!(cgroup_headroom(root.path(), "/user.slice/worker.scope"), Some(4 * GIB));
    }

    #[test]
    fn available_memory_is_the_tighter_of_meminfo_and_the_cgroup() {
        let root = tempfile::tempdir().unwrap();
        let scope = root.path().join("user.slice/worker.scope");
        std::fs::create_dir_all(&scope).unwrap();
        std::fs::write(scope.join("memory.max"), (24 * GIB).to_string()).unwrap();
        std::fs::write(scope.join("memory.current"), (10 * GIB).to_string()).unwrap();
        let meminfo = |gib: u64| format!("MemTotal: 29000000 kB\nMemAvailable: {} kB\n", gib << 20);
        let hybrid = "12:memory:/user.slice\n1:name=systemd:/x\n0::/user.slice/worker.scope\n";
        let at = |meminfo: Option<&str>, cgroup: Option<&str>| {
            available_from(meminfo, cgroup, root.path())
        };

        assert_eq!(at(Some(&meminfo(20)), Some(hybrid)), Some(14 * GIB));
        assert_eq!(at(Some(&meminfo(9)), Some(hybrid)), Some(9 * GIB));
        // No v2 line, or no cgroup file: meminfo alone; and the reverse.
        assert_eq!(at(Some(&meminfo(20)), Some("12:memory:/user.slice\n")), Some(20 * GIB));
        assert_eq!(at(Some(&meminfo(20)), None), Some(20 * GIB));
        assert_eq!(at(None, Some(hybrid)), Some(14 * GIB));
        assert_eq!(at(Some("MemTotal: 1 kB\n"), None), None);
    }

    #[test]
    fn available_memory_is_readable_here() {
        if cfg!(target_os = "linux") {
            assert!(available().is_some());
        }
    }

    /// macOS (docs/metal-port/PLAN.md V2, S10): without a registered query, the Mach figure,
    /// which is known and below the host's RAM; macOS has no cgroup to cap it.
    #[cfg(target_os = "macos")]
    #[test]
    fn available_memory_on_macos_comes_from_mach_without_a_query() {
        assert!(UNIFIED_MEMORY_QUERY.get().is_none(), "no test here registers one");
        let total = crate::macos_host::memsize().unwrap();
        let available = available().expect("the Mach VM statistics");
        assert!(available > 0 && available < total, "{available} of {total}");
        assert_eq!(available_from(None, None, Path::new("/sys/fs/cgroup")), None);
    }
}
