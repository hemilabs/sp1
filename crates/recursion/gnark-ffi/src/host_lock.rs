//! Exclusive file locks for the host-wide Groth16 queue and the per-circuit caches: `flock` on
//! Unix, `LockFileEx` on Windows.
//!
//! A lock belongs to an open file description (a handle, on Windows), so threads that each open
//! the file exclude each other, and the system releases the lock when the last descriptor closes,
//! however the holder exits. Lock files are never deleted: a process locking a deleted file and one
//! locking its replacement would both believe they hold the lock. [`is_current`] lets a holder
//! detect that. (On Windows a lock file cannot be deleted while it is open; see [`open`].)

use std::fs::File;
use std::io;
use std::path::Path;

/// Opens (creating if needed) a lock file every local user can lock. A file another user created
/// is opened read-only if need be, which `flock` accepts on local filesystems (not on NFS). A
/// symbolic link at `path` is never followed: the open fails instead.
#[cfg(unix)]
pub(crate) fn open(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let flags = libc::O_NOFOLLOW | libc::O_CLOEXEC;
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o666)
        .custom_flags(flags)
        .open(path)
    {
        Ok(file) => {
            // The mode above is masked by the umask; fchmod is not. Only the owner may, so other
            // users' attempts fail harmlessly.
            let _ = file.set_permissions(std::fs::Permissions::from_mode(0o666));
            Ok(file)
        }
        Err(write_err) => std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(flags)
            .open(path)
            .map_err(|_| write_err),
    }
}

/// Tries to take the lock without blocking. `Ok(false)` means another holder has it.
#[cfg(unix)]
pub(crate) fn try_lock(file: &File) -> io::Result<bool> {
    flock(file, libc::LOCK_EX | libc::LOCK_NB).map(|()| true).or_else(|err| {
        if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
            Ok(false)
        } else {
            Err(err)
        }
    })
}

/// Takes the lock, waiting as long as it takes.
#[cfg(unix)]
pub(crate) fn lock(file: &File) -> io::Result<()> {
    flock(file, libc::LOCK_EX)
}

#[cfg(unix)]
fn flock(file: &File, operation: libc::c_int) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    loop {
        // SAFETY: flock on a descriptor we own; no memory is passed.
        if unsafe { libc::flock(file.as_raw_fd(), operation) } == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() != io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Whether `path` still names the file `file` has open. False once someone has deleted or
/// replaced it, in which case a lock on `file` excludes nobody who opens `path` from now on.
#[cfg(unix)]
pub(crate) fn is_current(file: &File, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (file.metadata(), std::fs::metadata(path)) {
        (Ok(open), Ok(named)) => open.dev() == named.dev() && open.ino() == named.ino(),
        _ => false,
    }
}

/// Opens (creating if needed) a lock file, read-only if need be. It is shared for reading and
/// writing but not for deleting, so nobody can delete or rename it while a process has it open:
/// the file a lock is taken on is always the one at `path`. A reparse point (a symbolic link or a
/// junction) at `path` is not followed: it is opened as itself and refused.
#[cfg(windows)]
pub(crate) fn open(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 0x1;
    const FILE_SHARE_WRITE: u32 = 0x2;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let open = |write: bool| {
        std::fs::OpenOptions::new()
            .read(true)
            .write(write)
            .create(write)
            .truncate(false)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
    };
    let file = open(true).or_else(|write_err| open(false).map_err(|_| write_err))?;
    if file.metadata()?.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is a link, not a lock file", path.display()),
        ));
    }
    Ok(file)
}

/// Tries to take the lock without blocking. `Ok(false)` means another holder has it.
#[cfg(windows)]
pub(crate) fn try_lock(file: &File) -> io::Result<bool> {
    match file.try_lock() {
        Ok(()) => Ok(true),
        Err(std::fs::TryLockError::WouldBlock) => Ok(false),
        Err(std::fs::TryLockError::Error(err)) => Err(err),
    }
}

/// Takes the lock, waiting as long as it takes.
#[cfg(windows)]
pub(crate) fn lock(file: &File) -> io::Result<()> {
    file.lock()
}

/// Always: a lock file cannot be deleted or replaced while it is open (see [`open`]).
#[cfg(windows)]
pub(crate) fn is_current(_file: &File, _path: &Path) -> bool {
    true
}

// Elsewhere there is nothing to coordinate with: locking succeeds at once, as it did for these
// callers before they were locked at all.
#[cfg(not(any(unix, windows)))]
pub(crate) fn open(path: &Path) -> io::Result<File> {
    std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn try_lock(_file: &File) -> io::Result<bool> {
    Ok(true)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn lock(_file: &File) -> io::Result<()> {
    Ok(())
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn is_current(_file: &File, _path: &Path) -> bool {
    true
}

#[cfg(all(test, windows))]
mod windows_tests {
    /// Two handles of one lock file exclude each other, and closing the holder's frees it.
    #[test]
    fn a_lock_excludes_another_handle_until_it_is_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock");
        let holder = super::open(&path).unwrap();
        let waiter = super::open(&path).unwrap();
        assert!(super::try_lock(&holder).unwrap());
        assert!(!super::try_lock(&waiter).unwrap());
        drop(holder);
        assert!(super::try_lock(&waiter).unwrap());
    }

    /// An open lock file cannot be deleted, so it is always the file its path names.
    #[test]
    fn an_open_lock_file_cannot_be_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lock");
        let file = super::open(&path).unwrap();
        assert!(std::fs::remove_file(&path).is_err());
        assert!(super::is_current(&file, &path));
        drop(file);
        std::fs::remove_file(&path).unwrap();
    }
}

#[cfg(all(test, unix))]
mod tests {
    /// A symbolic link where a lock file should be is not followed, whether it points at a file
    /// or at nothing yet: neither the file it names is opened nor one is created there.
    #[test]
    fn a_link_in_place_of_a_lock_file_is_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        std::fs::write(&target, b"untouched").unwrap();
        let missing = dir.path().join("missing");
        for (name, to) in [("to-file", &target), ("to-nothing", &missing)] {
            let link = dir.path().join(name);
            std::os::unix::fs::symlink(to, &link).unwrap();
            let err = super::open(&link).expect_err("a link is not opened");
            assert_eq!(err.raw_os_error(), Some(libc::ELOOP), "{name}: {err}");
        }
        assert_eq!(std::fs::read(&target).unwrap(), b"untouched");
        assert!(!missing.exists());
        // A plain lock file still opens, close-on-exec.
        let file = super::open(&dir.path().join("lock")).unwrap();
        use std::os::fd::AsRawFd;
        let fd_flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFD) };
        assert_ne!(fd_flags & libc::FD_CLOEXEC, 0);
    }
}
