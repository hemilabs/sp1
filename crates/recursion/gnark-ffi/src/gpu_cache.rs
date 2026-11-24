//! Per-circuit caches that every prover process on the host shares, and per-proof scratch
//! directories beside them.
//!
//! The Groth16 provers derive large, deterministic files from a circuit, keyed by its vkey hash:
//! - the GPU-format proving key (~9 GB, minutes to export), by default under `/dev/shm` (or
//!   `SP1_SHM_DIR`, see [`default_root`]);
//! - the GPU R1CS solver's prep-circuit artifacts, likewise;
//! - the CPU prover's stripped circuit (~1.5 GB), on disk beside the circuit artifacts.
//!
//! Several provers share each one: one per GPU, and possibly several proofs in one process.
//! [`ensure_built`] builds such a directory exactly once:
//! - Readers need no lock. A directory whose marker is present and matches the files is complete
//!   and never changes.
//! - Builders take an exclusive lock first, so a second process waits for the first build instead
//!   of running its own, which would double a multi-gigabyte peak, or deleting the first one's
//!   half-written files as "partial".
//! - The build goes to a staging directory that is synced and then renamed into place with the
//!   marker already inside, so a crash at any point leaves either nothing or a complete cache,
//!   never a partial one under the real name. The marker lists every file's size, so a cache whose
//!   files were later truncated or removed (by hand, or by storage that lost synced data) is
//!   detected and rebuilt rather than trusted. Staging directories left by a crashed builder are
//!   removed by the next one.
//!
//! Per-proof files must never go into these directories; see [`proof_tempdir`].

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};

use crate::host_lock;

/// What [`ensure_built`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheOutcome {
    /// The cache was already complete.
    Hit,
    /// Another process finished building it while this one waited for the lock.
    BuiltElsewhere,
    /// This call built it.
    Built,
}

/// Whether `dir` is a complete cache: it carries `marker`, and every file the marker lists has the
/// listed size. A marker that lists nothing (`ok`, the layout before manifests) is trusted as is.
pub(crate) fn is_complete(dir: &Path, marker: &str) -> bool {
    let Ok(manifest) = std::fs::read_to_string(dir.join(marker)) else {
        return false;
    };
    manifest.lines().filter(|line| !line.trim().is_empty() && line.trim() != "ok").all(|line| {
        let Some((size, name)) = line.split_once(' ') else {
            return false;
        };
        match (size.parse::<u64>(), std::fs::metadata(dir.join(name))) {
            (Ok(size), Ok(meta)) => meta.is_file() && meta.len() == size,
            _ => false,
        }
    })
}

/// Returns once `dir` is a complete cache, running `build` to fill it if no complete one exists.
///
/// `build` writes into the (empty) directory it is given. If it fails or panics, nothing is
/// published, the lock is released, and the next caller tries again.
pub(crate) fn ensure_built(
    dir: &Path,
    marker: &str,
    build: impl FnOnce(&Path) -> Result<()>,
) -> Result<CacheOutcome> {
    if is_complete(dir, marker) {
        return Ok(CacheOutcome::Hit);
    }

    let (parent, name) = parent_and_name(dir)?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create cache root {}", parent.display()))?;

    let _lock = lock_cache(dir, parent, &name)?;

    if is_complete(dir, marker) {
        return Ok(CacheOutcome::BuiltElsewhere);
    }

    // Only a lock holder builds, so with the lock held nothing else is writing under these names:
    // a directory that is not complete, or a staging directory, is debris from a crashed build.
    let staging_prefix = format!(".{name}.staging.");
    remove_debris(dir, parent, &staging_prefix)?;

    let staging = tempfile::Builder::new()
        .prefix(&staging_prefix)
        .tempdir_in(parent)
        .with_context(|| format!("failed to create a staging directory in {}", parent.display()))?;
    build(staging.path())?;
    publish(staging, dir, parent, marker)
}

/// Takes the build lock of the cache at `dir`, waiting for a build in progress. The lock lives
/// beside the cache, not in it, so it is never removed along with a partial directory and every
/// process keeps locking the same inode.
fn lock_cache(dir: &Path, parent: &Path, name: &str) -> Result<File> {
    let lock_path = parent.join(format!(".{name}.lock"));
    loop {
        let file = host_lock::open(&lock_path)
            .with_context(|| format!("failed to open cache lock {}", lock_path.display()))?;
        if !host_lock::try_lock(&file)
            .with_context(|| format!("failed to lock {}", lock_path.display()))?
        {
            tracing::info!(
                "waiting for another prover to finish building the cache at {}",
                dir.display()
            );
            host_lock::lock(&file)
                .with_context(|| format!("failed to lock {}", lock_path.display()))?;
        }
        // Someone deleted the lock file while we waited: lock the one that is there now, or two
        // builders would each hold "the" lock.
        if host_lock::is_current(&file, &lock_path) {
            return Ok(file);
        }
    }
}

/// Removes the cache at `dir`, so that the next [`ensure_built`] builds it again: for a cache that
/// looks complete but turns out to be unusable. Takes the build lock, so it never removes a build
/// in progress. Readers that already have its files open keep reading them.
///
/// `seen` is the [`identity`] of the copy found unusable. If the cache has been rebuilt since
/// (another prover found it unusable first), the new copy is left alone.
pub(crate) fn discard(dir: &Path, seen: Option<Identity>) -> Result<()> {
    let (parent, name) = parent_and_name(dir)?;
    let _lock = lock_cache(dir, parent, &name)?;
    if !dir.exists() {
        return Ok(());
    }
    if seen.is_some() && identity(dir) != seen {
        tracing::info!("{} has been rebuilt since it failed; keeping it", dir.display());
        return Ok(());
    }
    tracing::warn!("removing the unusable cache at {}", dir.display());
    std::fs::remove_dir_all(dir).with_context(|| format!("failed to remove {}", dir.display()))
}

/// Which copy of a cache directory this is: its inode and change time. Each build publishes a new
/// directory by renaming it into place, so this changes whenever it is rebuilt (the inode alone
/// would not do: a freed inode number is soon reused).
pub(crate) type Identity = (u64, i64, i64);

/// The [`Identity`] of the directory at `dir`; `None` where it cannot be told.
pub(crate) fn identity(dir: &Path) -> Option<Identity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(dir).ok().map(|meta| (meta.ino(), meta.ctime(), meta.ctime_nsec()))
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
}

/// Syncs the staged files, writes the marker listing them, and renames the directory into place.
fn publish(
    staging: tempfile::TempDir,
    dir: &Path,
    parent: &Path,
    marker: &str,
) -> Result<CacheOutcome> {
    let mut manifest = String::new();
    let mut entries = std::fs::read_dir(staging.path())
        .with_context(|| format!("failed to list {}", staging.path().display()))?
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        if !entry.file_type()?.is_file() {
            continue;
        }
        sync_path(&path)?;
        let name = entry.file_name().to_string_lossy().into_owned();
        manifest.push_str(&format!("{} {name}\n", entry.metadata()?.len()));
    }
    // The marker moves into place with the directory, so no reader can observe the cache before
    // the build has finished.
    let marker_path = staging.path().join(marker);
    std::fs::write(&marker_path, manifest).with_context(|| format!("failed to write {marker}"))?;
    sync_path(&marker_path)?;
    sync_path(staging.path())?;

    let staged = staging.keep();
    if let Err(err) = std::fs::rename(&staged, dir) {
        let _ = std::fs::remove_dir_all(&staged);
        // A builder that does not take this lock (an older binary) may have published first.
        if is_complete(dir, marker) {
            return Ok(CacheOutcome::BuiltElsewhere);
        }
        return Err(err)
            .with_context(|| format!("failed to move {} to {}", staged.display(), dir.display()));
    }
    // Make the rename itself durable.
    sync_path(parent)?;
    Ok(CacheOutcome::Built)
}

/// Flushes a file, or a directory's entries, to disk. On Windows a flush needs a handle with write
/// access (a read-only one fails with "Access is denied"), and a directory cannot be flushed: NTFS
/// journals its entries itself.
fn sync_path(path: &Path) -> Result<()> {
    if cfg!(windows) && path.is_dir() {
        return Ok(());
    }
    std::fs::OpenOptions::new()
        .read(true)
        .write(cfg!(windows))
        .open(path)
        .and_then(|file| file.sync_all())
        .with_context(|| format!("failed to sync {}", path.display()))
}

/// One proof's own directory; see [`proof_tempdir`]. Removed when dropped.
pub(crate) struct ProofDir {
    // Dropped in this order: the directory goes while its owner's lock is still held.
    dir: tempfile::TempDir,
    _owner: Option<File>,
}

impl ProofDir {
    pub(crate) fn path(&self) -> &Path {
        self.dir.path()
    }
}

/// How old a directory must be before a sweep may judge it abandoned. Its owner locks it right
/// after creating it; this covers the moment in between.
const SWEEP_MIN_AGE: Duration = Duration::from_secs(60);

/// How old another host's directory (or this host's from before a reboot) must be before a sweep
/// removes it: older than any proof, whose lock this host cannot see.
const FOREIGN_SWEEP_MIN_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// A fresh directory for one proof's files under `root` (by default RAM-backed `/dev/shm`), named
/// `<prefix><pid>_<host>_<random>` (see [`host_tag`]). Removed when dropped.
///
/// A prover killed mid-proof cannot remove its own, and in `/dev/shm` each one holds RAM (a GPU
/// witness is several GB), so every call first removes those of provers that are gone. The owner
/// holds a lock on its directory for as long as it exists, which is what tells the two apart. The
/// pid in the name is not enough: a shared directory (a mounted cache, or `/dev/shm` shared between
/// containers) can hold directories of provers in other pid namespaces, which look dead from here.
/// Nor is the lock, for another host's directory on storage shared between hosts, where a lock is
/// seen only on the host that took it: such a directory goes only once it is older than any proof.
pub(crate) fn proof_tempdir(root: Option<&Path>, prefix: &str) -> Result<ProofDir> {
    let root = root.map_or_else(default_root, Path::to_path_buf);
    std::fs::create_dir_all(&root)
        .with_context(|| format!("failed to create {}", root.display()))?;
    sweep_abandoned(&root, prefix);
    let host = host_tag().map(|tag| format!("{tag}_")).unwrap_or_default();
    let dir = tempfile::Builder::new()
        .prefix(&format!("{prefix}{}_{host}", std::process::id()))
        .tempdir_in(&root)
        .with_context(|| format!("failed to create a {prefix}* directory in {}", root.display()))?;
    // Without the lock (no flock on this filesystem, or not Unix, where a directory does not open
    // as a file) the directory still works; a sweep, unable to tell whether it is in use, leaves it
    // to this process, or to another host once it is older than any proof. On Unix it must open: a
    // directory left unlocked there is one a sweep may remove.
    let owner = match File::open(dir.path()) {
        Ok(file) => host_lock::try_lock(&file).unwrap_or(false).then_some(file),
        Err(e) if cfg!(unix) => {
            return Err(e).with_context(|| format!("failed to open {}", dir.path().display()))
        }
        Err(_) => None,
    };
    Ok(ProofDir { dir, _owner: owner })
}

/// [`proof_tempdir`] beside the cache at `cache`, where the cache's root (`SP1_GROTH16_PK_CACHE`,
/// `SP1_PLONK_GPU_CACHE`) puts the GPU path's large files: out of a small `/dev/shm`, say. Under
/// the default root without a cache (it is disabled), where none can be made beside it (a cache
/// mounted read-only, say), or where `SP1_SHM_DIR` names the place for each proof's files. The
/// default root is swept too, of directories made there before the cache moved, or by such a
/// fallback.
pub(crate) fn proof_tempdir_beside(cache: Option<&Path>, prefix: &str) -> Result<ProofDir> {
    let Some(root) = beside_root(cache, shm_dir().is_some()) else {
        return proof_tempdir(None, prefix);
    };
    if root != default_root() {
        sweep_abandoned(&default_root(), prefix);
    }
    proof_tempdir(Some(root), prefix).or_else(|e| {
        tracing::warn!("{e:#}; using {} instead", default_root().display());
        proof_tempdir(None, prefix)
    })
}

/// Where [`proof_tempdir_beside`] makes a proof's directory: beside the cache at `cache`, unless
/// there is none or `SP1_SHM_DIR` is set (`shm_dir_set`). `None` is the default root.
fn beside_root(cache: Option<&Path>, shm_dir_set: bool) -> Option<&Path> {
    cache.and_then(Path::parent).filter(|_| !shm_dir_set)
}

/// Removes `<root>/<prefix><pid>_*` directories that their owners have abandoned: this host's (or
/// one from before names had a host) once older than [`SWEEP_MIN_AGE`] where no one holds the
/// lock, and another host's once older than [`FOREIGN_SWEEP_MIN_AGE`]. Not where the lock cannot
/// be taken (no flock on this filesystem): the pid cannot tell, since a shared directory can hold
/// directories of provers in other pid namespaces. Off Unix, where a directory does not open as a
/// file, nothing is swept.
fn sweep_abandoned(root: &Path, prefix: &str) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name
            .strip_prefix(prefix)
            .and_then(|rest| rest.split_once('_'))
            .filter(|(pid, _)| pid.parse::<u32>().is_ok())
            .map(|(_, rest)| rest)
        else {
            continue;
        };
        // `<host>_<random>`, or just the random part (no `_` in it) from before names had a host.
        let foreign = rest.split_once('_').is_some_and(|(host, _)| Some(host) != host_tag());
        let path = entry.path();
        // `symlink_metadata`: a symlink with the right name is not a directory to sweep.
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let min_age = if foreign { FOREIGN_SWEEP_MIN_AGE } else { SWEEP_MIN_AGE };
        let old =
            meta.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age >= min_age);
        if !meta.is_dir() || !old {
            continue;
        }
        let Ok(dir) = File::open(&path) else {
            continue;
        };
        // Where taken, the lock is held while removing, so its owner cannot be mid-way through
        // using it.
        let abandoned = match host_lock::try_lock(&dir) {
            Ok(unheld) => unheld,
            Err(_) => foreign,
        };
        if abandoned {
            tracing::info!("removing {} left by a prover that is gone", path.display());
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

/// This host's part of per-proof directory names: the first 8 hex digits of its boot id (Linux),
/// the same in every container on it, whose locks this host sees; on macOS of its boot session
/// UUID (docs/metal-port/PLAN.md V2, S10). `None` elsewhere.
fn host_tag() -> Option<&'static str> {
    static TAG: OnceLock<Option<String>> = OnceLock::new();
    TAG.get_or_init(|| {
        #[cfg(target_os = "macos")]
        let id = crate::macos_host::boot_session_id()?;
        #[cfg(not(target_os = "macos"))]
        let id = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
        let tag: String = id.chars().filter(char::is_ascii_hexdigit).take(8).collect();
        (tag.len() == 8).then_some(tag)
    })
    .as_deref()
}

/// Where the GPU path's large per-circuit caches and per-proof files go unless configured
/// otherwise: `SP1_SHM_DIR` if set, else `/dev/shm` where it exists, else the system temp
/// directory.
///
/// `SP1_SHM_DIR` replaces `/dev/shm` everywhere the final-wrap provers would use it: as this
/// default, and for every proof's own files (witnesses, the GPU helper's FIFOs) even where a
/// cache's own variable puts the cache elsewhere. A process given one of its own, such as a
/// private temporary directory, then shares none of its proofs' files with another process.
pub(crate) fn default_root() -> PathBuf {
    default_root_from(shm_dir())
}

/// [`default_root`], given `SP1_SHM_DIR`.
fn default_root_from(shm_dir: Option<PathBuf>) -> PathBuf {
    if let Some(dir) = shm_dir {
        return dir;
    }
    let shm = Path::new("/dev/shm");
    if shm.is_dir() {
        shm.to_path_buf()
    } else {
        std::env::temp_dir()
    }
}

/// `SP1_SHM_DIR`, if set (see [`default_root`]).
fn shm_dir() -> Option<PathBuf> {
    std::env::var_os("SP1_SHM_DIR").filter(|dir| !dir.is_empty()).map(PathBuf::from)
}

fn parent_and_name(dir: &Path) -> Result<(&Path, String)> {
    let parent = dir
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| anyhow!("cache dir {} has no parent", dir.display()))?;
    let name = dir
        .file_name()
        .ok_or_else(|| anyhow!("cache dir {} has no name", dir.display()))?
        .to_string_lossy()
        .into_owned();
    Ok((parent, name))
}

fn remove_debris(dir: &Path, parent: &Path, staging_prefix: &str) -> Result<()> {
    if dir.exists() {
        tracing::warn!("removing incomplete cache at {}", dir.display());
        std::fs::remove_dir_all(dir)
            .with_context(|| format!("failed to remove incomplete cache {}", dir.display()))?;
    }
    for entry in std::fs::read_dir(parent)
        .with_context(|| format!("failed to list cache root {}", parent.display()))?
    {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with(staging_prefix) {
            tracing::warn!(
                "removing staging directory {} left by a crashed build",
                entry.path().display()
            );
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    const MARKER: &str = ".complete";

    /// A build that takes a while, so concurrent callers overlap, and writes two files.
    fn slow_build(builds: &AtomicUsize) -> impl FnOnce(&Path) -> Result<()> + '_ {
        move |out| {
            builds.fetch_add(1, Ordering::SeqCst);
            std::fs::write(out.join("a.bin"), vec![1u8; 4096])?;
            std::thread::sleep(Duration::from_millis(300));
            std::fs::write(out.join("b.bin"), vec![2u8; 4096])?;
            Ok(())
        }
    }

    fn assert_complete(dir: &Path) {
        assert!(is_complete(dir, MARKER));
        assert_eq!(std::fs::read(dir.join("a.bin")).unwrap(), vec![1u8; 4096]);
        assert_eq!(std::fs::read(dir.join("b.bin")).unwrap(), vec![2u8; 4096]);
    }

    fn leftovers(root: &Path) -> Vec<String> {
        std::fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".staging."))
            .collect()
    }

    /// macOS (docs/metal-port/PLAN.md V2, S10): no `/dev/shm`, so the default root is the temp
    /// dir, and the host tag is 8 hex digits of the boot session UUID, the same on every call.
    #[cfg(target_os = "macos")]
    #[test]
    fn macos_root_and_host_tag() {
        assert_eq!(default_root_from(None), std::env::temp_dir());
        let tag = host_tag().expect("kern.bootsessionuuid");
        assert_eq!(tag.len(), 8);
        assert!(tag.chars().all(|c| c.is_ascii_hexdigit()), "{tag}");
        let uuid = crate::macos_host::boot_session_id().unwrap();
        let digits: String = uuid.chars().filter(char::is_ascii_hexdigit).take(8).collect();
        assert_eq!(tag, digits);
    }

    /// `SP1_SHM_DIR` stands in for `/dev/shm`: as the default root, and for every proof's own
    /// directory, even beside a cache placed elsewhere.
    #[test]
    fn the_shm_dir_replaces_dev_shm() {
        let mine = PathBuf::from("/somewhere/private");
        assert_eq!(default_root_from(Some(mine.clone())), mine);
        let unset = default_root_from(None);
        assert!(unset == Path::new("/dev/shm") || unset == std::env::temp_dir(), "{unset:?}");

        let cache = Path::new("/caches/sp1_groth16_pk_cache_00");
        assert_eq!(beside_root(Some(cache), false), Some(Path::new("/caches")));
        assert_eq!(beside_root(Some(cache), true), None);
        assert_eq!(beside_root(None, false), None);
    }

    #[test]
    fn builds_once_then_hits() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let builds = AtomicUsize::new(0);
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Built);
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Hit);
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert_complete(&dir);
        assert!(leftovers(root.path()).is_empty());
    }

    #[test]
    fn concurrent_threads_build_exactly_once() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let builds = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let (dir, builds, start) = (dir.clone(), builds.clone(), start.clone());
                std::thread::spawn(move || {
                    start.wait();
                    let outcome = ensure_built(&dir, MARKER, slow_build(&builds)).unwrap();
                    // Whatever the outcome, the cache must be complete when the call returns.
                    assert_complete(&dir);
                    outcome
                })
            })
            .collect();
        let outcomes: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(builds.load(Ordering::SeqCst), 1, "outcomes: {outcomes:?}");
        assert_eq!(outcomes.iter().filter(|o| **o == CacheOutcome::Built).count(), 1);
        assert!(leftovers(root.path()).is_empty());
    }

    #[test]
    fn a_failed_build_publishes_nothing_and_the_next_caller_retries() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let err = ensure_built(&dir, MARKER, |out| {
            std::fs::write(out.join("a.bin"), b"half")?;
            Err(anyhow!("export failed"))
        })
        .unwrap_err();
        assert!(err.to_string().contains("export failed"));
        assert!(!dir.exists());
        assert!(leftovers(root.path()).is_empty());

        let builds = AtomicUsize::new(0);
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Built);
        assert_complete(&dir);
    }

    #[test]
    fn a_panicking_build_releases_the_lock() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let dir2 = dir.clone();
        let panicked = std::thread::spawn(move || {
            let _ = ensure_built(&dir2, MARKER, |_| panic!("export panicked"));
        })
        .join();
        assert!(panicked.is_err());

        // Would block forever if the lock were still held.
        let builds = AtomicUsize::new(0);
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Built);
        assert_complete(&dir);
        assert!(leftovers(root.path()).is_empty());
    }

    #[test]
    fn debris_from_a_crashed_build_is_replaced() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        // What the previous layout, or a builder killed mid-export, leaves behind.
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.bin"), b"torn").unwrap();
        let staging = root.path().join(".cache.staging.dead");
        std::fs::create_dir_all(&staging).unwrap();
        std::fs::write(staging.join("a.bin"), b"torn").unwrap();

        let builds = AtomicUsize::new(0);
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Built);
        assert_complete(&dir);
        assert!(leftovers(root.path()).is_empty());
    }

    #[test]
    fn a_complete_cache_from_the_previous_layout_is_reused() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.bin"), vec![1u8; 4096]).unwrap();
        std::fs::write(dir.join("b.bin"), vec![2u8; 4096]).unwrap();
        std::fs::write(dir.join(MARKER), b"ok\n").unwrap();
        let builds = AtomicUsize::new(0);
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Hit);
        assert_eq!(builds.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn proof_dirs_are_private_locked_and_removed_on_drop() {
        let root = tempfile::tempdir().unwrap();
        let a = proof_tempdir(Some(root.path()), "witness_").unwrap();
        let b = proof_tempdir(Some(root.path()), "witness_").unwrap();
        assert_ne!(a.path(), b.path());
        assert_eq!(a.path().parent(), Some(root.path()));
        let name = a.path().file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with(&format!("witness_{}_", std::process::id())), "{name}");
        // Its owner's lock is what keeps a sweep off it.
        let probe = File::open(a.path()).unwrap();
        assert!(!host_lock::try_lock(&probe).unwrap(), "the owner does not hold its directory");
        let (a_path, b_path) = (a.path().to_path_buf(), b.path().to_path_buf());
        drop(a);
        assert!(!a_path.exists());
        assert!(b_path.exists());
    }

    /// A prover killed mid-proof leaves its scratch directory behind; the next proof removes it
    /// (also one from another pid namespace whose pid a process here has), and nothing else: not a
    /// live prover's (here, or in another pid namespace, where its pid looks dead), not one just
    /// created, not another host's younger than a day, and not a cache whose name merely shares the
    /// prefix.
    #[cfg(unix)]
    #[test]
    fn only_abandoned_scratch_is_swept() {
        let root = tempfile::tempdir().unwrap();
        // A pid that certainly no longer runs: a child we started and reaped.
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let dead = child.id();
        child.wait().unwrap();
        let dir = |name: String| {
            let dir = root.path().join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("wire_values.bin"), b"x").unwrap();
            dir
        };
        let age_by = |dir: &Path, age: Duration| {
            let old = std::time::SystemTime::now() - age;
            File::open(dir).unwrap().set_modified(old).unwrap();
        };
        let age = |dir: &Path| age_by(dir, SWEEP_MIN_AGE * 2);
        let abandoned = dir(format!("witness_{dead}_abc"));
        let elsewhere = dir(format!("witness_{dead}_def"));
        let fresh = dir(format!("witness_{dead}_ghi"));
        let mine = dir(format!("witness_{}_jkl", std::process::id()));
        let pid_1 = dir("witness_1_mno".into());
        let unrelated = dir(format!("unrelated_{dead}_x"));
        let pk_cache = dir("sp1_groth16_pk_cache_4388a2".into());
        let prep_cache = dir("sp1_groth16_prep_circuit_4388a2".into());
        for dir in [&abandoned, &elsewhere, &mine, &pid_1, &unrelated, &pk_cache, &prep_cache] {
            age(dir);
        }
        // Another host's, on storage shared with it: this host cannot see its lock.
        let other = if host_tag() == Some("00000000") { "11111111" } else { "00000000" };
        let foreign = dir(format!("witness_{dead}_{other}_pqr"));
        age(&foreign);
        let foreign_old = dir(format!("witness_{dead}_{other}_stu"));
        age_by(&foreign_old, FOREIGN_SWEEP_MIN_AGE * 2);
        let tagged = host_tag().map(|tag| dir(format!("witness_{dead}_{tag}_vwx")));
        if let Some(tagged) = &tagged {
            age(tagged);
        }
        // A prover in another pid namespace: its pid is dead here, but it holds its directory.
        let other_namespace = File::open(&elsewhere).unwrap();
        assert!(host_lock::try_lock(&other_namespace).unwrap());
        // As this process does its own.
        let own = File::open(&mine).unwrap();
        assert!(host_lock::try_lock(&own).unwrap());

        let _new = proof_tempdir(Some(root.path()), "witness_").unwrap();
        sweep_abandoned(root.path(), "sp1_groth16_pk_");
        sweep_abandoned(root.path(), "sp1_groth16_prep_");

        assert!(!abandoned.exists(), "the dead prover's scratch was not removed");
        assert!(!pid_1.exists(), "a gone prover's whose pid is running here was not removed");
        assert!(!foreign_old.exists(), "another host's from over a day ago was not removed");
        assert!(tagged.is_none_or(|tagged| !tagged.exists()), "a tagged one was not removed");
        for (dir, what) in [
            (&foreign, "another host's from a few minutes ago"),
            (&elsewhere, "a live prover's in another pid namespace"),
            (&fresh, "a just-created one"),
            (&mine, "this process's"),
            (&unrelated, "an unrelated directory"),
            (&pk_cache, "the PK cache"),
            (&prep_cache, "the prep-circuit cache"),
        ] {
            assert!(dir.exists(), "{what} was removed");
        }
    }

    #[test]
    fn the_marker_lists_every_file_and_its_size() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let builds = AtomicUsize::new(0);
        ensure_built(&dir, MARKER, slow_build(&builds)).unwrap();
        let manifest = std::fs::read_to_string(dir.join(MARKER)).unwrap();
        assert_eq!(manifest, "4096 a.bin\n4096 b.bin\n");
    }

    /// What a crash on disk before the data reached it can leave: the directory and marker
    /// published, a file short. It must be rebuilt, not trusted.
    #[test]
    fn a_torn_cache_is_rebuilt() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let builds = AtomicUsize::new(0);
        ensure_built(&dir, MARKER, slow_build(&builds)).unwrap();
        std::fs::write(dir.join("b.bin"), b"short").unwrap();
        assert!(!is_complete(&dir, MARKER));
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Built);
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        assert_complete(&dir);

        // A listed file that disappeared counts the same.
        std::fs::remove_file(dir.join("a.bin")).unwrap();
        assert!(!is_complete(&dir, MARKER));
    }

    /// A cache that looks complete but cannot be used is discarded and then rebuilt, never while
    /// a build of it is in progress.
    #[test]
    fn a_discarded_cache_is_rebuilt() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let builds = AtomicUsize::new(0);
        ensure_built(&dir, MARKER, slow_build(&builds)).unwrap();
        let first = identity(&dir);
        discard(&dir, first).unwrap();
        assert!(!dir.exists());
        discard(&dir, first).unwrap();
        assert_eq!(ensure_built(&dir, MARKER, slow_build(&builds)).unwrap(), CacheOutcome::Built);
        assert_eq!(builds.load(Ordering::SeqCst), 2);

        // A prover that found the first copy unusable does not remove the rebuilt one.
        #[cfg(unix)]
        {
            assert_ne!(identity(&dir), first);
            discard(&dir, first).unwrap();
            assert!(is_complete(&dir, MARKER), "a rebuilt cache was discarded");
        }

        // Waits for a build in progress rather than removing it.
        let barrier = Barrier::new(2);
        let other = root.path().join("other");
        std::thread::scope(|scope| {
            let building = scope.spawn(|| {
                ensure_built(&other, MARKER, |out| {
                    barrier.wait();
                    std::thread::sleep(Duration::from_millis(300));
                    std::fs::write(out.join("a.bin"), b"a")?;
                    Ok(())
                })
                .unwrap()
            });
            barrier.wait();
            discard(&other, None).unwrap();
            assert_eq!(building.join().unwrap(), CacheOutcome::Built);
            assert!(!other.exists(), "discard ran before the build it waited for had finished");
        });
    }

    /// Several processes racing on one cold cache, as provers on different GPUs do. Each child
    /// re-runs this test binary with `GPU_CACHE_TEST_CHILD` set and goes through `child_main`.
    #[test]
    fn concurrent_processes_build_exactly_once() {
        if let Ok(dir) = std::env::var("GPU_CACHE_TEST_CHILD") {
            child_main(Path::new(&dir));
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("cache");
        let exe = std::env::current_exe().unwrap();
        let children: Vec<_> = (0..6)
            .map(|_| {
                std::process::Command::new(&exe)
                    .args(["--exact", &this_test(), "--nocapture", "--test-threads=1"])
                    .env("GPU_CACHE_TEST_CHILD", &dir)
                    .stdout(std::process::Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        let mut outcomes = Vec::new();
        for child in children {
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success(), "child failed: {out:?}");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(stdout.contains("1 passed"), "the child ran no test: {stdout}");
            let outcome = stdout
                .lines()
                // libtest prints `test <name> ... ` on the same line first.
                .find_map(|l| l.split_once("OUTCOME=").map(|(_, outcome)| outcome.trim()))
                .unwrap_or_else(|| panic!("no outcome in child output: {stdout}"))
                .to_string();
            outcomes.push(outcome);
        }
        let builds = std::fs::read_to_string(root.path().join("builds.log")).unwrap();
        assert_eq!(builds.lines().count(), 1, "builds: {builds:?}, outcomes: {outcomes:?}");
        assert_eq!(outcomes.iter().filter(|o| *o == "Built").count(), 1, "{outcomes:?}");
        assert_complete(&dir);
        assert!(leftovers(root.path()).is_empty());
    }

    /// This test's name as libtest knows it, so a rename cannot leave children running nothing.
    fn this_test() -> String {
        let module = module_path!().split_once("::").map_or(module_path!(), |(_, rest)| rest);
        format!("{module}::concurrent_processes_build_exactly_once")
    }

    // The child reports its outcome to the parent test on stdout.
    #[allow(clippy::print_stdout)]
    fn child_main(dir: &Path) {
        let log = dir.parent().unwrap().join("builds.log");
        let outcome = ensure_built(dir, MARKER, |out| {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&log)?;
            writeln!(f, "build by {}", std::process::id())?;
            std::fs::write(out.join("a.bin"), vec![1u8; 4096])?;
            std::thread::sleep(Duration::from_millis(500));
            std::fs::write(out.join("b.bin"), vec![2u8; 4096])?;
            Ok(())
        })
        .unwrap();
        assert_complete(dir);
        println!("OUTCOME={outcome:?}");
    }
}
