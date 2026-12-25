//! The connection between a [`crate::CudaProver`] and `sp1-gpu-server`.
//!
//! A Unix domain socket at [`crate::client::socket_path`] on Unix. Windows has no
//! `tokio::net::UnixStream`, so there it is a named pipe, `\\.\pipe\sp1-cuda-<user>-<id>`. Either
//! way it is a byte stream carrying the same length-delimited bincode messages.
//!
//! Pipe names are machine-wide on Windows, and any process may create one first: a client checks
//! that the pipe it opened is served by the server it started ([`server_process_id`]).
//!
//! On Unix the socket's directory may be one every user of the machine can write (`/tmp`, the
//! default), where another user can create the path before the server does, or connect to it. So
//! each end talks only to a peer that runs as its own user, the server refuses to replace another
//! user's file at the path, and no other user is given access to the socket (`same_user`).

use std::{io, path::Path};

/// The client's end of a connection.
#[cfg(unix)]
pub type ClientStream = tokio::net::UnixStream;
/// The client's end of a connection.
#[cfg(windows)]
pub type ClientStream = tokio::net::windows::named_pipe::NamedPipeClient;

/// The server's end of a connection.
#[cfg(unix)]
pub type ServerStream = tokio::net::UnixStream;
/// The server's end of a connection.
#[cfg(windows)]
pub type ServerStream = tokio::net::windows::named_pipe::NamedPipeServer;

/// Connects to the server listening at `path`.
pub async fn connect(path: &Path) -> io::Result<ClientStream> {
    #[cfg(unix)]
    {
        let stream = tokio::net::UnixStream::connect(path).await?;
        // The socket may be in the shared /tmp, so only a server run by this user is talked to
        // (the request carries the program and its input). First on Metal (sp1-gpu
        // docs/metal-port/PLAN.md SEC1), now on every Unix.
        same_user::check_peer(&stream, path, "server")?;
        Ok(stream)
    }
    #[cfg(windows)]
    {
        tokio::net::windows::named_pipe::ClientOptions::new().open(path)
    }
}

/// The id of the process serving the pipe `stream` is connected to.
#[cfg(windows)]
pub fn server_process_id(stream: &ClientStream) -> io::Result<u32> {
    use std::os::windows::io::AsRawHandle;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetNamedPipeServerProcessId(pipe: *mut std::ffi::c_void, server_pid: *mut u32) -> i32;
    }
    let mut pid = 0u32;
    // SAFETY: `stream` owns a valid pipe handle for the call; `pid` is a local it fills in.
    if unsafe { GetNamedPipeServerProcessId(stream.as_raw_handle(), &mut pid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(pid)
}

/// Accepts connections at a server's path.
pub struct Listener {
    #[cfg(unix)]
    inner: tokio::net::UnixListener,
    /// The pipe instance the next client will connect to. A named pipe has no listener as such:
    /// each instance serves one client, so one is always kept waiting.
    #[cfg(windows)]
    next: tokio::net::windows::named_pipe::NamedPipeServer,
    path: std::path::PathBuf,
}

impl Listener {
    /// Starts listening at `path`, replacing a socket file a dead server left behind.
    ///
    /// On Windows this fails if another server already listens at `path`, as binding a live
    /// socket would; a dead server's pipe disappears with its process.
    pub fn bind(path: &Path) -> io::Result<Self> {
        #[cfg(unix)]
        {
            // A socket another user left (or planted) in the shared /tmp cannot be replaced; say
            // so instead of failing to bind. (Metal's SEC1, sp1-gpu docs/metal-port/PLAN.md, like
            // the rest of `same_user`; now on every Unix.)
            same_user::check_existing_path(path)?;
            if let Err(e) = std::fs::remove_file(path) {
                if e.kind() != io::ErrorKind::NotFound {
                    tracing::warn!("Failed to remove orphaned socket: {}", e);
                }
            }
            // Only this user may connect, whatever the umask: on Linux the socket is made so
            // (`same_user::bind_private`), elsewhere its mode is narrowed once it is bound.
            #[cfg(target_os = "linux")]
            let inner = same_user::bind_private(path)?;
            #[cfg(not(target_os = "linux"))]
            let inner = tokio::net::UnixListener::bind(path)?;
            #[cfg(not(target_os = "linux"))]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
            }
            Ok(Self { inner, path: path.to_owned() })
        }
        #[cfg(windows)]
        {
            let next = tokio::net::windows::named_pipe::ServerOptions::new()
                .first_pipe_instance(true)
                .create(path)?;
            Ok(Self { next, path: path.to_owned() })
        }
    }

    /// Waits for the next client.
    pub async fn accept(&mut self) -> io::Result<ServerStream> {
        // A client of another user is refused, even one that connected before the socket's mode
        // was narrowed (Metal's SEC1, sp1-gpu docs/metal-port/PLAN.md; now on every Unix).
        #[cfg(unix)]
        {
            loop {
                let stream = self.inner.accept().await?.0;
                match same_user::check_peer(&stream, &self.path, "client") {
                    Ok(()) => return Ok(stream),
                    Err(e) => tracing::warn!("Refused a connection: {e}"),
                }
            }
        }
        #[cfg(windows)]
        {
            self.next.connect().await?;
            let fresh = tokio::net::windows::named_pipe::ServerOptions::new().create(&self.path)?;
            Ok(std::mem::replace(&mut self.next, fresh))
        }
    }

    /// The path clients connect to.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Removes what the listener leaves behind on shutdown: the socket file, on Unix.
    pub fn cleanup(&self) {
        #[cfg(unix)]
        if let Err(e) = std::fs::remove_file(&self.path) {
            tracing::error!("Failed to remove orphaned socket: {}", e);
        }
    }
}

/// Both ends of the socket must belong to the same user (first on Metal, sp1-gpu
/// docs/metal-port/PLAN.md SEC1; the same holds on every Unix). `/tmp`, where the socket is unless
/// [`crate::client::SOCKET_DIR_ENV`] names another directory, is shared by every user of the
/// machine and sticky, so another user can create the socket path before the server does (the
/// server then cannot replace it, and the client would otherwise talk to that user's listener),
/// or connect to a socket whose mode the umask left open.
#[cfg(unix)]
pub(crate) mod same_user {
    use std::io;
    use std::path::Path;

    extern "C" {
        fn geteuid() -> u32;
    }

    /// This process's effective user id.
    pub(crate) fn euid() -> u32 {
        // SAFETY: `geteuid` has no preconditions and cannot fail.
        unsafe { geteuid() }
    }

    /// Ok when `peer_uid` is `me`; else a permission error naming the socket and the peer.
    pub(crate) fn check_uid(peer_uid: u32, me: u32, path: &Path, peer: &str) -> io::Result<()> {
        if peer_uid == me {
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "the {peer} on {} runs as uid {peer_uid}, not as this user (uid {me}); refusing it",
                path.display()
            ),
        ))
    }

    /// The connected peer of `stream` must run as this user (`getpeereid`; `SO_PEERCRED` on Linux).
    pub(crate) fn check_peer(
        stream: &tokio::net::UnixStream,
        path: &Path,
        peer: &str,
    ) -> io::Result<()> {
        check_uid(stream.peer_cred()?.uid(), euid(), path, peer)
    }

    /// Whatever is at `path` already (a stale socket, or anything else) must belong to this user.
    pub(crate) fn check_existing_path(path: &Path) -> io::Result<()> {
        use std::os::unix::fs::MetadataExt;
        match std::fs::symlink_metadata(path) {
            Ok(meta) => check_uid(meta.uid(), euid(), path, "existing socket file"),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// Binds a listener at `path` that no other user can connect to from the moment it exists: the
    /// socket file is made under a mask that gives its group and others no access (connecting
    /// needs write permission on the socket), and its mode is checked afterwards.
    ///
    /// Not by narrowing the mode once the socket is bound, as on the other platforms: a server
    /// whose seccomp filter refuses mode changes (zk-miner confines its server so) could then not
    /// listen at all. The mask is the whole process's, so it is set for the `bind` call alone, and
    /// to `0o077` rather than `0o177`: a directory another thread makes in that moment stays
    /// usable by its owner.
    #[cfg(target_os = "linux")]
    pub(crate) fn bind_private(path: &Path) -> io::Result<tokio::net::UnixListener> {
        use std::os::unix::fs::PermissionsExt;
        // SAFETY: `umask` has no preconditions and cannot fail.
        let previous = unsafe { umask(0o077) };
        let bound = tokio::net::UnixListener::bind(path);
        // SAFETY: as above.
        unsafe { umask(previous) };
        let listener = bound?;
        // Checked, not assumed; a socket that came out open to others is narrowed, or not used.
        if std::fs::symlink_metadata(path)?.permissions().mode() & 0o077 != 0 {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(listener)
    }

    #[cfg(target_os = "linux")]
    extern "C" {
        /// `mode_t` is `unsigned int` on Linux.
        fn umask(mask: u32) -> u32;
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        fn rt() -> tokio::runtime::Runtime {
            tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
        }

        /// A socket path of its own under the user's temp dir (short: sun_path holds 104 bytes).
        fn sock(name: &str) -> std::path::PathBuf {
            let p = std::env::temp_dir().join(format!("sec1-{}-{name}.sock", std::process::id()));
            let _ = std::fs::remove_file(&p);
            p
        }

        #[test]
        fn another_users_peer_or_file_is_refused() {
            let path = Path::new("/tmp/sp1-gpu-server-metal-0.sock");
            assert!(check_uid(501, 501, path, "server").is_ok());
            let e = check_uid(502, 501, path, "server").unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::PermissionDenied);
            assert!(e.to_string().contains("uid 502") && e.to_string().contains("uid 501"), "{e}");
            // A file this user did not create (root's) at the socket path is refused before bind.
            // Run as root, the file is this user's own, and is not refused.
            let roots = Path::new(if cfg!(target_os = "macos") {
                "/private/etc/hosts"
            } else {
                "/etc/hosts"
            });
            let own = std::fs::symlink_metadata(roots).unwrap().uid() == euid();
            match check_existing_path(roots) {
                Err(e) if !own => assert_eq!(e.kind(), io::ErrorKind::PermissionDenied),
                Ok(()) if own => {}
                other => panic!("{}: {other:?}", roots.display()),
            }
            assert!(check_existing_path(Path::new("/nonexistent/sec1.sock")).is_ok());
            // A file of this user's own (a stale socket) is not refused.
            let mine = sock("own");
            std::fs::write(&mine, b"stale").unwrap();
            assert!(check_existing_path(&mine).is_ok());
            std::fs::remove_file(&mine).unwrap();
        }

        #[test]
        fn the_socket_is_private_and_both_ends_check_each_other() {
            let path = sock("pair");
            // A stale socket file of this user is replaced; the new one is closed to every other
            // user whatever the umask: 0600 where its mode is narrowed after `bind`, 0700 on
            // Linux, where it is made under a mask.
            std::fs::write(&path, b"stale").unwrap();
            rt().block_on(async {
                let mut listener = crate::transport::Listener::bind(&path).unwrap();
                let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, if cfg!(target_os = "linux") { 0o700 } else { 0o600 }, "{mode:o}");
                let (client, server) =
                    tokio::join!(crate::transport::connect(&path), listener.accept());
                client.unwrap();
                server.unwrap();
                listener.cleanup();
            });
            assert!(!path.exists());
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    /// A client can tell which process serves the pipe it opened.
    #[tokio::test]
    async fn the_pipe_names_its_server() {
        let path = std::path::PathBuf::from(format!(
            r"\\.\pipe\sp1-cuda-transport-test-{}",
            std::process::id()
        ));
        let _listener = super::Listener::bind(&path).unwrap();
        let client = super::connect(&path).await.unwrap();
        assert_eq!(super::server_process_id(&client).unwrap(), std::process::id());
    }
}
