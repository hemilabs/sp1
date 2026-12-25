//! The connection between a [`crate::CudaProver`] and `sp1-gpu-server`.
//!
//! A Unix domain socket at [`crate::client::socket_path`] on Unix. Windows has no
//! `tokio::net::UnixStream`, so there it is a named pipe, `\\.\pipe\sp1-cuda-<user>-<id>`. Either
//! way it is a byte stream carrying the same length-delimited bincode messages.
//!
//! Pipe names are machine-wide on Windows, and any process may create one first: a client checks
//! that the pipe it opened is served by the server it started ([`server_process_id`]), and a
//! caller can end the name with a token of its own so that nobody knows it beforehand
//! ([`crate::client::PIPE_TOKEN_ENV`]). The pipe is created for this user and the system only
//! (`pipe_security`).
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
    /// Who may open the pipe, given to each instance of it.
    #[cfg(windows)]
    security: pipe_security::Descriptor,
    path: std::path::PathBuf,
}

impl Listener {
    /// Starts listening at `path`, replacing a socket file a dead server left behind.
    ///
    /// On Windows this fails if another server already listens at `path`, as binding a live
    /// socket would; a dead server's pipe disappears with its process. The pipe is made for this
    /// user and the system only (`pipe_security`).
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
            use tokio::net::windows::named_pipe::ServerOptions;
            // With no descriptor of its own the pipe would get the default one, which lets every
            // user of the machine open it to read, and so connect to it.
            let security = pipe_security::Descriptor::for_this_user()?;
            let next = security.create(ServerOptions::new().first_pipe_instance(true), path)?;
            Ok(Self { next, security, path: path.to_owned() })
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
            use tokio::net::windows::named_pipe::ServerOptions;
            self.next.connect().await?;
            let fresh = self.security.create(&ServerOptions::new(), &self.path)?;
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

/// Who may open the server's pipe on Windows: the user the server runs as and the system, and
/// nobody else.
///
/// A pipe created without a security descriptor of its own (tokio's `ServerOptions::create`
/// passes none) gets the default one, which also lets every other user of the machine, and a
/// logon with no user at all, open it to read. That is enough to connect to it: to take the
/// instance the server keeps waiting for its client, as often as the server makes one. With this
/// descriptor another user's open is refused, and so is its attempt to add an instance of its own
/// to the server's pipe.
///
/// It cannot keep a name from being created by someone else before the server has it: see
/// [`crate::client::windows_pipe_path`] for that.
#[cfg(windows)]
pub(crate) mod pipe_security {
    use std::{ffi::c_void, io, path::Path, ptr};
    use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};

    const TOKEN_QUERY: u32 = 0x0008;
    /// `TokenUser`, of `TOKEN_INFORMATION_CLASS`.
    const TOKEN_USER: u32 = 1;
    const SDDL_REVISION_1: u32 = 1;

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(process: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
        fn GetTokenInformation(
            token: *mut c_void,
            class: u32,
            information: *mut c_void,
            length: u32,
            needed: *mut u32,
        ) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, string: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl: *const u16,
            revision: u32,
            descriptor: *mut *mut c_void,
            size: *mut u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn LocalFree(memory: *mut c_void) -> *mut c_void;
    }

    /// `SECURITY_ATTRIBUTES`.
    #[repr(C)]
    struct SecurityAttributes {
        length: u32,
        descriptor: *mut c_void,
        inherit_handle: i32,
    }

    /// `TOKEN_USER`: a `SID_AND_ATTRIBUTES`, whose SID follows it in the same buffer.
    #[repr(C)]
    struct TokenUser {
        sid: *mut c_void,
        attributes: u32,
    }

    /// The descriptor, in the security descriptor definition language, of a pipe that only the
    /// user with the SID `user` and the system may open: a protected list of two entries, each
    /// granting every right to a pipe (`FA`), the system's (`SY`) and the user's.
    pub(crate) fn sddl(user: &str) -> String {
        format!("D:P(A;;FA;;;SY)(A;;FA;;;{user})")
    }

    /// The SID of the user this process runs as, as a string (`S-1-5-21-...`).
    pub(crate) fn this_user_sid() -> io::Result<String> {
        let mut token = ptr::null_mut();
        // SAFETY: the pseudo-handle of this process is always valid; `token` is a local the call
        // fills in.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // A `TOKEN_USER` and the longest SID there is (68 bytes) fit, aligned for the pointer the
        // structure starts with.
        let mut user = [0u64; 16];
        let mut needed = 0u32;
        // SAFETY: `token` is the handle just opened; the buffer is `user`, of the length given.
        let read = unsafe {
            GetTokenInformation(
                token,
                TOKEN_USER,
                user.as_mut_ptr().cast(),
                std::mem::size_of_val(&user) as u32,
                &mut needed,
            )
        };
        let read = if read == 0 { Err(io::Error::last_os_error()) } else { Ok(()) };
        // SAFETY: `token` is a handle this function opened and has not closed.
        unsafe { CloseHandle(token) };
        read?;
        let mut string = ptr::null_mut();
        // SAFETY: the buffer starts with the `TOKEN_USER` the call above wrote, whose `sid`
        // points into the same buffer; `string` is a local the call fills in.
        let sid = unsafe { (*user.as_ptr().cast::<TokenUser>()).sid };
        if unsafe { ConvertSidToStringSidW(sid, &mut string) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the call returned a NUL-terminated string, read up to its NUL and then freed
        // as its documentation says, once.
        let sid = unsafe {
            let mut len = 0;
            while *string.add(len) != 0 {
                len += 1;
            }
            let sid = String::from_utf16_lossy(std::slice::from_raw_parts(string, len));
            LocalFree(string.cast());
            sid
        };
        Ok(sid)
    }

    /// A security descriptor for the server's pipe: [`sddl`] for the user this process runs as.
    ///
    /// Self-relative, so one block of memory with no pointer in it, kept here as words for its
    /// alignment: nothing to free, and it may move with the listener that holds it.
    pub(crate) struct Descriptor(Vec<u64>);

    impl Descriptor {
        /// The descriptor for the user this process runs as.
        pub(crate) fn for_this_user() -> io::Result<Self> {
            let sddl: Vec<u16> = sddl(&this_user_sid()?).encode_utf16().chain([0]).collect();
            let mut descriptor = ptr::null_mut();
            let mut size = 0u32;
            // SAFETY: `sddl` is NUL-terminated; the other two are locals the call fills in.
            let converted = unsafe {
                ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    sddl.as_ptr(),
                    SDDL_REVISION_1,
                    &mut descriptor,
                    &mut size,
                )
            };
            if converted == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut words = vec![0u64; (size as usize).div_ceil(8)];
            // SAFETY: the call returned a self-relative descriptor of `size` bytes, which fit in
            // `words`; it is freed as its documentation says, once, after the copy.
            unsafe {
                ptr::copy_nonoverlapping(
                    descriptor.cast::<u8>(),
                    words.as_mut_ptr().cast::<u8>(),
                    size as usize,
                );
                LocalFree(descriptor);
            }
            Ok(Self(words))
        }

        /// Creates an instance of the pipe at `path` with `options` and this descriptor. The
        /// first instance decides who may open the pipe; later ones are given the same.
        pub(crate) fn create(
            &self,
            options: &ServerOptions,
            path: &Path,
        ) -> io::Result<NamedPipeServer> {
            let mut attributes = SecurityAttributes {
                length: std::mem::size_of::<SecurityAttributes>() as u32,
                descriptor: self.0.as_ptr().cast_mut().cast(),
                inherit_handle: 0,
            };
            // SAFETY: `attributes` is a `SECURITY_ATTRIBUTES` that lives through the call, and
            // its descriptor is this one's, which the call only reads.
            unsafe {
                options
                    .create_with_security_attributes_raw(path, ptr::addr_of_mut!(attributes).cast())
            }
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
    use std::{ffi::c_void, os::windows::io::AsRawHandle, path::PathBuf, ptr};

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

    /// A pipe name of this test's own, by the client's rule: a server named after `label` and
    /// this process, with the `token` or with none.
    fn pipe(label: &str, token: Option<&str>) -> PathBuf {
        let server = format!("sp1-cuda-transport-test-{label}-{}", std::process::id());
        crate::client::windows_pipe_path(token, Some(&server), None, 0).unwrap().into()
    }

    /// Who the pipe `client` is connected to lets open it, in the security descriptor definition
    /// language: `D:` and its flags, then an entry for each account.
    fn dacl_of(client: &super::ClientStream) -> String {
        const SE_KERNEL_OBJECT: i32 = 6;
        const DACL_SECURITY_INFORMATION: u32 = 4;
        #[link(name = "advapi32")]
        extern "system" {
            fn GetSecurityInfo(
                handle: *mut c_void,
                object_type: i32,
                information: u32,
                owner: *mut *mut c_void,
                group: *mut *mut c_void,
                dacl: *mut *mut c_void,
                sacl: *mut *mut c_void,
                descriptor: *mut *mut c_void,
            ) -> u32;
            fn ConvertSecurityDescriptorToStringSecurityDescriptorW(
                descriptor: *mut c_void,
                revision: u32,
                information: u32,
                string: *mut *mut u16,
                len: *mut u32,
            ) -> i32;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn LocalFree(memory: *mut c_void) -> *mut c_void;
        }
        let mut descriptor = ptr::null_mut();
        let mut string = ptr::null_mut();
        // SAFETY: `client` owns a valid pipe handle; the outputs are locals the calls fill in,
        // read up to the NUL the second call ends its string with, and freed once.
        unsafe {
            let status = GetSecurityInfo(
                client.as_raw_handle(),
                SE_KERNEL_OBJECT,
                DACL_SECURITY_INFORMATION,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut descriptor,
            );
            assert_eq!(status, 0, "GetSecurityInfo");
            let converted = ConvertSecurityDescriptorToStringSecurityDescriptorW(
                descriptor,
                1,
                DACL_SECURITY_INFORMATION,
                &mut string,
                ptr::null_mut(),
            );
            assert_ne!(converted, 0, "{}", std::io::Error::last_os_error());
            let mut len = 0;
            while *string.add(len) != 0 {
                len += 1;
            }
            let dacl = String::from_utf16_lossy(std::slice::from_raw_parts(string, len));
            LocalFree(string.cast());
            LocalFree(descriptor);
            dacl
        }
    }

    /// Only the user the server runs as, and the system, may open the server's pipe: no entry
    /// for every user of the machine, as the default descriptor of a pipe has. Each later
    /// instance is an instance of the same pipe.
    #[tokio::test]
    async fn the_pipe_is_open_to_this_user_and_the_system_only() {
        let user = super::pipe_security::this_user_sid().unwrap();
        assert!(user.starts_with("S-1-"), "{user}");
        let only = super::pipe_security::sddl(&user);
        assert_eq!(only, format!("D:P(A;;FA;;;SY)(A;;FA;;;{user})"));

        let path = pipe("dacl", None);
        let mut listener = super::Listener::bind(&path).unwrap();
        let (first, served) = tokio::join!(super::connect(&path), listener.accept());
        let (first, _served) = (first.unwrap(), served.unwrap());
        assert_eq!(dacl_of(&first), only);
        let second = super::connect(&path).await.unwrap();
        assert_eq!(dacl_of(&second), only);
        assert_eq!(super::server_process_id(&second).unwrap(), std::process::id());
    }

    /// A server must be the first to create its pipe, and any process may create a name nobody
    /// has yet: a server whose name is taken cannot listen. With a token nobody knew, the name
    /// is its own.
    #[tokio::test]
    async fn a_taken_name_stops_the_server_and_a_token_gives_it_its_own() {
        use tokio::net::windows::named_pipe::ServerOptions;
        let taken = pipe("taken", None);
        // As another process would: no descriptor, and no claim to be the first.
        let _held = ServerOptions::new().create(&taken).unwrap();
        let refused = super::Listener::bind(&taken).err().expect("the name is taken");
        assert_eq!(refused.kind(), std::io::ErrorKind::PermissionDenied, "{refused}");

        let own = pipe("taken", Some("7c1d0e5fa2b94683"));
        assert_ne!(own, taken);
        let _listener = super::Listener::bind(&own).unwrap();
        let client = super::connect(&own).await.unwrap();
        assert_eq!(super::server_process_id(&client).unwrap(), std::process::id());
    }
}
