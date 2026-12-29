use sp1_core_executor::SP1Context;
use sp1_core_machine::io::SP1Stdin;
use sp1_core_machine::riscv::RiscvAir;
use sp1_hypercube::Machine;
use sp1_primitives::{Elf, SP1Field};
use sp1_prover::worker::ProofFromNetwork;
use sp1_prover_types::network_base_types::ProofMode;
use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Weak},
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Child,
    sync::Mutex,
};

use crate::{
    api::{Request, Response},
    pk::CudaProvingKey,
    transport::ClientStream,
    CudaClientError,
};

/// How long to wait for a server we started to open its socket (see `connect_inner`).
const SERVER_START_TIMEOUT: Duration = Duration::from_secs(60);

/// The global client to be shared, if other clients still exist (like in a proving key.)
static CLIENT: LazyLock<Mutex<HashMap<u32, Weak<CudaClientInner>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// A client that reads and writes length delimited [`Request`] messages to the server.
#[derive(Clone)]
pub(crate) struct CudaClient {
    /// The stream to the server.
    inner: Arc<CudaClientInner>,
}

impl CudaClient {
    /// Setup a new proving key.
    pub(crate) async fn setup(
        &self,
        elf: Elf,
        machine: Machine<SP1Field, RiscvAir<SP1Field>>,
    ) -> Result<CudaProvingKey, CudaClientError> {
        let request = Request::Setup { elf: elf.as_ref().into(), machine: machine.into() };
        let response = self.send_and_recv(request).await?.into_result()?;
        match response {
            Response::Setup { id, vk } => Ok(CudaProvingKey::new(id, elf, vk, self.clone())),
            _ => Err(CudaClientError::UnexpectedResponse(response.type_of())),
        }
    }

    pub(crate) async fn prove_with_mode(
        &self,
        pk: &CudaProvingKey,
        stdin: SP1Stdin,
        context: SP1Context<'static>,
        mode: ProofMode,
    ) -> Result<ProofFromNetwork, CudaClientError> {
        let key = pk.id();
        let proof_nonce = context.proof_nonce;
        let request = Request::ProveWithMode { mode, key, stdin, proof_nonce };
        let response = self.send_and_recv(request).await?.into_result()?;
        match response {
            Response::Proof { proof } => Ok(proof),
            _ => Err(CudaClientError::UnexpectedResponse(response.type_of())),
        }
    }

    /// Remove a proving key from the server side cache.
    pub(crate) async fn destroy(&self, key: [u8; 32]) -> Result<(), CudaClientError> {
        let request = Request::Destroy { key };
        let response = self.send_and_recv(request).await?.into_result()?;
        match response {
            Response::Ok => Ok(()),
            _ => Err(CudaClientError::UnexpectedResponse(response.type_of())),
        }
    }

    async fn lock(&self) -> tokio::sync::MutexGuard<'_, ClientStream> {
        self.inner.stream.as_ref().expect("expected a valid stream").lock().await
    }
}

impl CudaClient {
    /// Connects to the server at the socket given by [`socket_path`].
    pub(crate) async fn connect(cuda_id: u32) -> Result<Self, CudaClientError> {
        CudaClientInner::connect(cuda_id).await
    }

    /// Sends a request and awaits a response, all while holding the lock on the stream.
    ///
    /// This implementation is requierd to support concurrent connections to the same device.
    pub(crate) async fn send_and_recv(
        &self,
        request: Request,
    ) -> Result<Response, CudaClientError> {
        let mut stream = self.lock().await;
        self.send(&mut stream, request).await?;
        self.recv(&mut stream).await
    }

    /// Sends a [`Request`] message to the server.
    pub(crate) async fn send(
        &self,
        stream: &mut ClientStream,
        request: Request,
    ) -> Result<(), CudaClientError> {
        self.inner.send(stream, request).await
    }

    /// Reads a [`Response`] message from the server.
    pub(crate) async fn recv(
        &self,
        stream: &mut ClientStream,
    ) -> Result<Response, CudaClientError> {
        self.inner.recv(stream).await
    }
}

struct CudaClientInner {
    stream: Option<Mutex<ClientStream>>,
    _child: Child,
}

impl CudaClientInner {
    /// Connects to the server at the socket given by [`socket_path`].
    pub(crate) async fn connect(cuda_id: u32) -> Result<CudaClient, CudaClientError> {
        // See if theres a global client still alive.
        // This may be in other instance of the client, or a proving key!
        let mut global = CLIENT.lock().await;

        // If weve already connected to this device, return that client.
        if let Some(client) = global.get(&cuda_id).and_then(|weak| weak.upgrade()) {
            tracing::debug!("Found existing client for CUDA device {}", cuda_id);
            return Ok(CudaClient { inner: client });
        }

        // Where the server will listen, before one is started: a directory that cannot be used
        // (`SOCKET_DIR_ENV`), or on Windows a token that cannot be part of a pipe's name
        // (`PIPE_TOKEN_ENV`), is an error, never a reason to use another place.
        let socket_path = try_socket_path(cuda_id).map_err(|e| {
            CudaClientError::new_connect(e, "Could not tell where the `sp1-gpu-server` socket is")
        })?;

        // Actually start the server now that we know there isn't one running.
        let mut child = crate::server::start_server(cuda_id).await?;

        // Connect to the server we just started.
        let connection = Self::connect_inner(&socket_path, &mut child).await?;
        let inner = CudaClientInner { stream: Some(Mutex::new(connection)), _child: child };

        let inner = Arc::new(inner);
        let _ = global.insert(cuda_id, Arc::downgrade(&inner));

        Ok(CudaClient { inner })
    }

    /// Connects to the server at `socket_path`, retrying while the server `child` we just
    /// started is still coming up.
    ///
    /// The server opens its socket once its GPU runtime is up. The CUDA build does in about
    /// 0.15 s, but the HIP build on Windows took 0.7-1.3 s on an RX 9070 XT, more on a cold start
    /// or a loaded CPU, so a fixed second of retries made the first proofs fail with "Could not
    /// connect to `sp1-gpu-server` socket". Wait while the server runs, up to
    /// [`SERVER_START_TIMEOUT`]; a server that exits fails at once.
    async fn connect_inner(
        socket_path: &Path,
        child: &mut Child,
    ) -> Result<ClientStream, CudaClientError> {
        let deadline = std::time::Instant::now() + SERVER_START_TIMEOUT;
        loop {
            match Self::connect_once(socket_path).await {
                Ok(stream) => {
                    // Pipe names are machine-wide on Windows, and any process may create one
                    // first: a pipe another process serves would be sent our proofs and answer
                    // them. Only the server this client just started will do.
                    #[cfg(windows)]
                    {
                        let server = crate::transport::server_process_id(&stream).map_err(|e| {
                            CudaClientError::new_connect(e, "Could not tell who serves the pipe")
                        })?;
                        if Some(server) != child.id() {
                            return Err(CudaClientError::new_connect(
                                std::io::Error::other(format!(
                                    "{} is served by process {server}, not by the \
                                     `sp1-gpu-server` this client started",
                                    socket_path.display()
                                )),
                                "Refusing to use a pipe another process serves",
                            ));
                        }
                    }
                    return Ok(stream);
                }
                Err(err) => {
                    let exited = matches!(child.try_wait(), Ok(Some(_)));
                    if exited || std::time::Instant::now() >= deadline {
                        return Err(err);
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    }

    /// Connects to the server at the given path.
    async fn connect_once(path: &Path) -> Result<ClientStream, CudaClientError> {
        let stream = crate::transport::connect(path).await.map_err(|e| {
            CudaClientError::new_connect(e, "Could not connect to `sp1-gpu-server` socket")
        })?;

        Ok(stream)
    }

    /// Sends a [`Request`] message to the server.
    pub(crate) async fn send(
        &self,
        stream: &mut ClientStream,
        request: Request,
    ) -> Result<(), CudaClientError> {
        let request_bytes = bincode::serialize(&request).map_err(CudaClientError::Serialize)?;

        let len_le = (request_bytes.len() as u32).to_le_bytes();
        stream.write_all(&len_le).await.map_err(CudaClientError::Write)?;
        stream.write_all(&request_bytes).await.map_err(CudaClientError::Write)?;

        Ok(())
    }

    /// Reads a [`Response`] message from the server.
    pub(crate) async fn recv(
        &self,
        stream: &mut ClientStream,
    ) -> Result<Response, CudaClientError> {
        // Read the length of the response.
        let mut len_le = [0; 4];
        stream.read_exact(&mut len_le).await.map_err(CudaClientError::Read)?;

        // Allocate a buffer for the response.
        let len: usize = u32::from_le_bytes(len_le) as usize;
        let mut response_bytes = vec![0; len];
        stream.read_exact(&mut response_bytes).await.map_err(CudaClientError::Read)?;

        let response =
            bincode::deserialize(&response_bytes).map_err(CudaClientError::Deserialize)?;

        Ok(response)
    }
}

/// The environment variable that names the directory of the server's socket on Unix, for a
/// caller that has a directory of its own to keep it in (one no other user can write, say): see
/// [`socket_path`]. The server inherits it from the client that starts it, as it does
/// `SP1_GPU_SERVER_NAME`. Windows, where the socket is a named pipe, does not read it: see
/// [`PIPE_TOKEN_ENV`].
pub const SOCKET_DIR_ENV: &str = "SP1_GPU_SERVER_SOCKET_DIR";

/// The environment variable that holds the last part of the name of the server's pipe on Windows,
/// for a caller that wants a name no other process can know before the server listens on it (one
/// drawn at random for each server it starts, say): see [`socket_path`] and
/// [`windows_pipe_path`]. The server inherits it from the client that starts it, as it does
/// `SP1_GPU_SERVER_NAME`. Unix, where [`SOCKET_DIR_ENV`] places the socket, does not read it.
pub const PIPE_TOKEN_ENV: &str = "SP1_GPU_SERVER_PIPE_TOKEN";

/// The longest name of a named pipe on Windows, in characters, `\\.\pipe\` included
/// (`CreateNamedPipe`).
pub const WINDOWS_PIPE_NAME_MAX: usize = 256;

/// The line `sp1-gpu-server --capabilities` lists for a server that listens where its environment
/// says: in the directory [`SOCKET_DIR_ENV`] names on Unix, on the pipe [`PIPE_TOKEN_ENV`] names
/// on Windows. A server older than these variables listens at the default place whatever they
/// hold, where a client that set one does not look for it.
pub const SOCKET_FROM_ENV_CAPABILITY: &str = "socket-from-env";

/// The line `sp1-gpu-server --capabilities` lists for a server whose failed proofs carry a typed
/// cause (`sp1_prover::worker::ProofFailed`'s wire form, read with
/// [`crate::CudaClientError::server_error_payload`]).
pub const FAILURE_CAUSE_CAPABILITY: &str = "failure-cause-v1";

/// The line `sp1-gpu-server --capabilities` lists for a server that also prints one
/// `setting=NAME=VALUE` line ([`PROVING_SETTING_PREFIX`]) per operator setting in its
/// environment that changes how a proof is cut or checked (the shard tier, device trace
/// generation, the compress arity, intermediate verification, the shard self-checks).
pub const PROVING_SETTINGS_CAPABILITY: &str = "proving-settings-v1";

/// The prefix of a `--capabilities` line that reports a proving setting.
pub const PROVING_SETTING_PREFIX: &str = "setting=";

/// The directory of the server's socket on Unix when [`SOCKET_DIR_ENV`] names none.
const DEFAULT_SOCKET_DIR: &str = "/tmp";

/// The longest path the address of a Unix socket holds on the target platform, in bytes:
/// `sun_path` less its terminating NUL (108 bytes on Linux, 104 on macOS and the BSDs).
pub const UNIX_SOCKET_PATH_MAX: usize =
    if cfg!(any(target_os = "linux", target_os = "android")) { 107 } else { 103 };

/// The socket path for the given CUDA device id: a named pipe on Windows (see [`crate::transport`]).
///
/// Named `sp1-cuda-<id>`, or after the server build when `SP1_GPU_SERVER_NAME` names another one
/// (the server inherits the variable from the client that starts it): servers for different GPU
/// vendors on one machine number their devices from 0 each, and must not share a socket. On
/// Windows the pipe names the user too (`sp1-cuda-<user>-<id>`): pipe names are machine-wide, and
/// two users' provers on one machine would otherwise want the same pipe. With [`PIPE_TOKEN_ENV`]
/// set, the token ends the name (see [`windows_pipe_path`]).
///
/// On Unix the socket is in `/tmp`, or in the directory [`SOCKET_DIR_ENV`] names (see
/// [`unix_socket_path`]).
///
/// # Panics
///
/// On Unix, when [`SOCKET_DIR_ENV`] names a directory that cannot be used, and on Windows, when
/// [`PIPE_TOKEN_ENV`] holds what a pipe's name cannot: see [`try_socket_path`], which returns the
/// reason instead.
pub fn socket_path(cuda_id: u32) -> PathBuf {
    try_socket_path(cuda_id).unwrap_or_else(|e| panic!("{e}"))
}

/// [`socket_path`], or why [`SOCKET_DIR_ENV`] names no directory a socket can be in (on Windows,
/// why [`PIPE_TOKEN_ENV`] cannot end a pipe's name). Nothing falls back to `/tmp`, or to the
/// default pipe name, then: whoever set the variable did not want the socket there.
pub fn try_socket_path(cuda_id: u32) -> io::Result<PathBuf> {
    let server_name = std::env::var("SP1_GPU_SERVER_NAME").ok();
    #[cfg(unix)]
    {
        let dir = match std::env::var(SOCKET_DIR_ENV) {
            Ok(dir) => Some(dir),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(dir)) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "{SOCKET_DIR_ENV} is {dir:?}, which is not UTF-8: name the directory of \
                         the server's socket by a path that is"
                    ),
                ));
            }
        };
        unix_socket_path(dir.as_deref(), server_name.as_deref(), cuda_id, UNIX_SOCKET_PATH_MAX)
            .map(PathBuf::from)
    }
    #[cfg(windows)]
    {
        let token = match std::env::var(PIPE_TOKEN_ENV) {
            Ok(token) => Some(token),
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "{PIPE_TOKEN_ENV} is not Unicode: end the name of the server's pipe with \
                         ASCII letters, digits, '-', '_' and '.' only"
                    ),
                ));
            }
        };
        let username = std::env::var("USERNAME").ok();
        windows_pipe_path(token.as_deref(), server_name.as_deref(), username, cuda_id)
            .map(PathBuf::from)
    }
}

/// The first part of the socket's name: `sp1-cuda`, or what `SP1_GPU_SERVER_NAME` (`server_name`)
/// holds when that names another server build than the default.
fn socket_base(server_name: Option<&str>) -> &str {
    match server_name {
        Some(name) if !name.is_empty() && name != "sp1-gpu-server" => name,
        _ => "sp1-cuda",
    }
}

/// The path of the Unix socket for device `cuda_id` of the server `SP1_GPU_SERVER_NAME`
/// (`server_name`) names: `<dir>/<name>-<cuda_id>.sock`, in `dir` ([`SOCKET_DIR_ENV`]'s value) or,
/// with none or an empty one, in `/tmp`.
///
/// An error for a `dir` that is not an absolute path, and for a path longer than `max_len` bytes
/// ([`UNIX_SOCKET_PATH_MAX`] on the target platform): the address of a Unix socket holds no more,
/// and `bind` and `connect` would fail on it.
pub fn unix_socket_path(
    dir: Option<&str>,
    server_name: Option<&str>,
    cuda_id: u32,
    max_len: usize,
) -> io::Result<String> {
    let dir = match dir {
        Some(dir) if !dir.is_empty() => dir,
        _ => DEFAULT_SOCKET_DIR,
    };
    let invalid = |why: String| io::Error::new(io::ErrorKind::InvalidInput, why);
    if !dir.starts_with('/') {
        return Err(invalid(format!(
            "{SOCKET_DIR_ENV} is {dir:?}, which is not an absolute path: name the directory of \
             the server's socket by its full path, or unset it for {DEFAULT_SOCKET_DIR}"
        )));
    }
    let path = format!("{}/{}-{cuda_id}.sock", dir.trim_end_matches('/'), socket_base(server_name));
    if path.len() > max_len {
        return Err(invalid(format!(
            "the server's socket would be at {path}, which is {} bytes long, and the path of a \
             Unix socket holds at most {max_len}: use a directory with a shorter path \
             ({SOCKET_DIR_ENV}) or a shorter server name (SP1_GPU_SERVER_NAME)",
            path.len()
        )));
    }
    Ok(path)
}

/// The name of the Windows pipe for device `cuda_id` of the server `SP1_GPU_SERVER_NAME`
/// (`server_name`) names, run by `username` (`USERNAME`): `\\.\pipe\<name>-<user>-<cuda_id>`, and
/// with a `token` ([`PIPE_TOKEN_ENV`]'s value) that is not empty,
/// `\\.\pipe\<name>-<user>-<cuda_id>-<token>`.
///
/// Pipe names are machine-wide, any process may create one that does not exist yet, and a server
/// must be the first to create its own. The name without a token is the same at every start, so
/// whoever creates it first keeps the server from listening. A caller that draws a token at
/// random for each server it starts gives the server a name nobody can know before it listens.
///
/// An error for a token with a character other than an ASCII letter, a digit, `-`, `_` or `.`,
/// and for a name longer than [`WINDOWS_PIPE_NAME_MAX`] characters with it. The token is not
/// repeated in the error: until the server listens, nobody else should learn it.
pub fn windows_pipe_path(
    token: Option<&str>,
    server_name: Option<&str>,
    username: Option<String>,
    cuda_id: u32,
) -> io::Result<String> {
    let name = format!("{}-{}-{cuda_id}", socket_base(server_name), pipe_user(username));
    let token = match token {
        Some(token) if !token.is_empty() => token,
        _ => return Ok(format!(r"\\.\pipe\{name}")),
    };
    let invalid = |why: String| io::Error::new(io::ErrorKind::InvalidInput, why);
    if let Some(c) = token.chars().find(|c| !pipe_name_char(*c)) {
        return Err(invalid(format!(
            "{PIPE_TOKEN_ENV} holds {c:?}, which does not go in the name of the server's pipe: \
             use ASCII letters, digits, '-', '_' and '.' only, or unset it for the default name"
        )));
    }
    let path = format!(r"\\.\pipe\{name}-{token}");
    let len = path.chars().count();
    if len > WINDOWS_PIPE_NAME_MAX {
        return Err(invalid(format!(
            "the name of the server's pipe would be {len} characters long, and a pipe name holds \
             at most {WINDOWS_PIPE_NAME_MAX}: use a shorter token ({PIPE_TOKEN_ENV}, {} \
             characters now) or a shorter server name (SP1_GPU_SERVER_NAME)",
            token.len()
        )));
    }
    Ok(path)
}

/// Whether `c` is kept as it is in the user's part of a pipe name, and accepted in its token:
/// an ASCII letter, a digit, `-`, `_` or `.`. A pipe name may hold more (anything but a
/// backslash), and nothing here needs it to.
fn pipe_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
}

/// The user part of a pipe name: the user's name, kept to characters a pipe name may hold (the
/// client and the server it starts read the same `USERNAME`), or `user` without one.
fn pipe_user(username: Option<String>) -> String {
    let name: String = username
        .unwrap_or_default()
        .chars()
        .map(|c| if pipe_name_char(c) { c } else { '_' })
        .take(64)
        .collect();
    if name.is_empty() {
        "user".to_string()
    } else {
        name
    }
}

#[cfg(test)]
mod socket_path_tests {
    use super::{try_socket_path, unix_socket_path, SOCKET_DIR_ENV, UNIX_SOCKET_PATH_MAX};

    /// With no directory named the socket is where it always was, under the name it always had.
    #[test]
    fn the_default_is_tmp_and_the_servers_name() {
        let path = |name, id| unix_socket_path(None, name, id, 107).unwrap();
        assert_eq!(path(None, 0), "/tmp/sp1-cuda-0.sock");
        assert_eq!(path(Some(""), 1), "/tmp/sp1-cuda-1.sock");
        assert_eq!(path(Some("sp1-gpu-server"), 7), "/tmp/sp1-cuda-7.sock");
        assert_eq!(path(Some("sp1-gpu-server-hip"), 2), "/tmp/sp1-gpu-server-hip-2.sock");
        assert_eq!(path(Some("sp1-gpu-server-metal"), 0), "/tmp/sp1-gpu-server-metal-0.sock");
        // An empty variable is no directory.
        assert_eq!(unix_socket_path(Some(""), None, 3, 103).unwrap(), "/tmp/sp1-cuda-3.sock");
    }

    #[test]
    fn a_named_directory_holds_the_socket() {
        let path = |dir, name| unix_socket_path(Some(dir), name, 4, 107).unwrap();
        assert_eq!(path("/run/user/1000/prover", None), "/run/user/1000/prover/sp1-cuda-4.sock");
        assert_eq!(
            path("/home/prover/.sockets/", Some("sp1-gpu-server-sycl")),
            "/home/prover/.sockets/sp1-gpu-server-sycl-4.sock"
        );
        assert_eq!(path("/", None), "/sp1-cuda-4.sock");
    }

    /// A relative directory would be read against the client's current directory by one end and
    /// against the server's by the other.
    #[test]
    fn a_directory_that_is_not_absolute_is_refused() {
        for dir in ["run/prover", "./prover", "~/prover", "prover", r"C:\prover", " /tmp"] {
            let e = unix_socket_path(Some(dir), None, 0, 107).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{dir}");
            let e = e.to_string();
            assert!(e.contains(SOCKET_DIR_ENV) && e.contains("not an absolute path"), "{e}");
            assert!(e.contains(&format!("{dir:?}")), "{e}");
        }
    }

    /// The longest path that fits is used; one byte more is an error that says so, on Linux
    /// (107 bytes) as on macOS (103).
    #[test]
    fn a_path_the_socket_address_cannot_hold_is_refused() {
        for max_len in [103, 107] {
            // "<dir>/sp1-cuda-0.sock": the name takes 15 bytes and the separator one.
            let fits = format!("/{}", "d".repeat(max_len - 17));
            let path = unix_socket_path(Some(&fits), None, 0, max_len).unwrap();
            assert_eq!(path.len(), max_len);
            let e = unix_socket_path(Some(&format!("{fits}d")), None, 0, max_len).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
            let e = e.to_string();
            assert!(e.contains(&format!("{} bytes long", max_len + 1)), "{e}");
            assert!(e.contains(&format!("at most {max_len}")) && e.contains(SOCKET_DIR_ENV), "{e}");
            // A longer device number or server name counts too.
            assert!(unix_socket_path(Some(&fits), None, 10, max_len).is_err());
            assert!(unix_socket_path(Some(&fits), Some("sp1-gpu-server-hip"), 0, max_len).is_err());
        }
        // The default directory with the longest name zk-miner gives a server fits everywhere.
        let name = Some("zkminer-confined-sp1-gpu-server-metal");
        assert!(unix_socket_path(None, name, u32::MAX, 103).is_ok());
        assert!(unix_socket_path(None, name, u32::MAX, UNIX_SOCKET_PATH_MAX).is_ok());
    }

    /// The variable is read on Unix, where a directory that cannot be used is an error and not a
    /// reason to use `/tmp`; a named pipe on Windows has no directory. The only test here that
    /// sets it.
    #[test]
    fn the_directory_variable_is_read_on_unix_and_never_falls_back() {
        std::env::set_var(SOCKET_DIR_ENV, "not/absolute");
        let path = try_socket_path(0);
        std::env::remove_var(SOCKET_DIR_ENV);
        if cfg!(unix) {
            let e = path.unwrap_err().to_string();
            assert!(e.contains("not an absolute path"), "{e}");
        } else {
            let path = path.unwrap();
            assert!(path.to_string_lossy().starts_with(r"\\.\pipe\"), "{}", path.display());
        }
    }
}

#[cfg(test)]
mod pipe_name_tests {
    use super::{try_socket_path, windows_pipe_path, PIPE_TOKEN_ENV, WINDOWS_PIPE_NAME_MAX};

    #[test]
    fn the_pipe_names_the_user_in_characters_a_pipe_name_may_hold() {
        assert_eq!(super::pipe_user(Some("prover".into())), "prover");
        assert_eq!(super::pipe_user(Some(r"a\b c".into())), "a_b_c");
        assert_eq!(super::pipe_user(None), "user");
        assert_eq!(super::pipe_user(Some(String::new())), "user");
    }

    fn user() -> Option<String> {
        Some("prover".to_string())
    }

    /// With no token the pipe has the name it always had, the same at every start.
    #[test]
    fn the_default_name_is_the_servers_the_users_and_the_devices() {
        let path = |token, name, id| windows_pipe_path(token, name, user(), id).unwrap();
        assert_eq!(path(None, None, 0), r"\\.\pipe\sp1-cuda-prover-0");
        assert_eq!(path(None, Some("sp1-gpu-server"), 1), r"\\.\pipe\sp1-cuda-prover-1");
        assert_eq!(
            path(None, Some("sp1-gpu-server-hip"), 2),
            r"\\.\pipe\sp1-gpu-server-hip-prover-2"
        );
        // An empty variable is no token.
        assert_eq!(path(Some(""), None, 3), r"\\.\pipe\sp1-cuda-prover-3");
        assert_eq!(windows_pipe_path(None, None, None, 0).unwrap(), r"\\.\pipe\sp1-cuda-user-0");
    }

    /// A token ends the name, so two starts with two tokens listen on two names, and a name made
    /// without the token, or with another, is not the server's.
    #[test]
    fn a_token_ends_the_name() {
        let path = |token, name| windows_pipe_path(Some(token), name, user(), 4).unwrap();
        assert_eq!(
            path("3f9a0c5e77b1d2486a0e9c4d1b7f5a23", None),
            r"\\.\pipe\sp1-cuda-prover-4-3f9a0c5e77b1d2486a0e9c4d1b7f5a23"
        );
        assert_eq!(
            path("A-b_c.9", Some("sp1-gpu-server-sycl")),
            r"\\.\pipe\sp1-gpu-server-sycl-prover-4-A-b_c.9"
        );
        assert_ne!(path("0000", None), path("0001", None));
        assert_ne!(path("0000", None), windows_pipe_path(None, None, user(), 4).unwrap());
    }

    /// Only what is safe in a pipe's name whatever reads it: a backslash would name another pipe,
    /// and nothing else is needed. The error names the variable and the character, not the token.
    #[test]
    fn a_token_with_another_character_is_refused() {
        for (token, bad) in [
            (r"abc\def", '\\'),
            ("abc/def", '/'),
            ("abc def", ' '),
            ("abc\0def", '\0'),
            ("abc:def", ':'),
            ("abc*", '*'),
            ("%TEMP%", '%'),
            ("tok\u{e9}n", '\u{e9}'),
            ("\u{ff21}bc", '\u{ff21}'),
        ] {
            let e = windows_pipe_path(Some(token), None, user(), 0).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{token:?}");
            let e = e.to_string();
            assert!(e.contains(PIPE_TOKEN_ENV) && e.contains(&format!("{bad:?}")), "{e}");
            assert!(!e.contains(token), "the token is repeated: {e}");
        }
    }

    /// The longest name that fits is used; one character more is an error that says so, and does
    /// not repeat the token.
    #[test]
    fn a_name_a_pipe_cannot_have_is_refused() {
        // `\\.\pipe\sp1-cuda-prover-0-` is 27 characters.
        let fits = "t".repeat(WINDOWS_PIPE_NAME_MAX - 27);
        let path = windows_pipe_path(Some(&fits), None, user(), 0).unwrap();
        assert_eq!(path.chars().count(), WINDOWS_PIPE_NAME_MAX);
        let over = format!("{fits}t");
        let e = windows_pipe_path(Some(&over), None, user(), 0).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
        let e = e.to_string();
        assert!(e.contains(&format!("{} characters long", WINDOWS_PIPE_NAME_MAX + 1)), "{e}");
        assert!(e.contains(&format!("at most {WINDOWS_PIPE_NAME_MAX}")), "{e}");
        assert!(e.contains(PIPE_TOKEN_ENV) && !e.contains(&over), "{e}");
        // A longer device number or server name counts too.
        assert!(windows_pipe_path(Some(&fits), None, user(), 10).is_err());
        assert!(windows_pipe_path(Some(&fits), Some("sp1-gpu-server-hip"), user(), 0).is_err());
        // 128 random bits in hexadecimal fit beside the longest names there are.
        let token = "f".repeat(32);
        let name = Some("zkminer-confined-sp1-gpu-server-metal");
        let user = Some("u".repeat(300));
        assert!(windows_pipe_path(Some(&token), name, user, u32::MAX).is_ok());
    }

    /// The variable is read on Windows, where the token ends the name; a Unix socket has none.
    /// The only test here that sets it, and to a token that can be used, so that a test reading
    /// the path meanwhile still gets one.
    #[test]
    fn the_token_variable_is_read_on_windows() {
        std::env::set_var(PIPE_TOKEN_ENV, "0123abcd.token");
        let path = try_socket_path(3);
        std::env::remove_var(PIPE_TOKEN_ENV);
        if cfg!(windows) {
            let path = path.unwrap();
            assert!(path.to_string_lossy().ends_with("-3-0123abcd.token"), "{}", path.display());
        } else if let Ok(path) = path {
            assert!(!path.to_string_lossy().contains("0123abcd.token"), "{}", path.display());
        }
    }
}

impl Drop for CudaClientInner {
    fn drop(&mut self) {
        let stream = self.stream.take().expect("stream already taken");

        tokio::spawn(async move {
            let mut stream = stream.lock().await;

            if let Err(e) = stream.shutdown().await {
                tracing::error!("Failed to shutdown the stream: {}", e);
            }
        });
    }
}
