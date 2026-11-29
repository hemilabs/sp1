use sp1_core_executor::SP1Context;
use sp1_core_machine::io::SP1Stdin;
use sp1_core_machine::riscv::RiscvAir;
use sp1_hypercube::Machine;
use sp1_primitives::{Elf, SP1Field};
use sp1_prover::worker::ProofFromNetwork;
use sp1_prover_types::network_base_types::ProofMode;
use std::{
    collections::HashMap,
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

        // Actually start the server now that we know there isn't one running.
        let mut child = crate::server::start_server(cuda_id).await?;

        // Connect to the server we just started.
        let connection = Self::connect_inner(cuda_id, &mut child).await?;
        let inner = CudaClientInner { stream: Some(Mutex::new(connection)), _child: child };

        let inner = Arc::new(inner);
        let _ = global.insert(cuda_id, Arc::downgrade(&inner));

        Ok(CudaClient { inner })
    }

    /// Connects to the server at [`CUDA_SOCKET`], retrying while the server `child` we just
    /// started is still coming up.
    ///
    /// The server opens its socket once its GPU runtime is up. The CUDA build does in about
    /// 0.15 s, but the HIP build on Windows took 0.7-1.3 s on an RX 9070 XT, more on a cold start
    /// or a loaded CPU, so a fixed second of retries made the first proofs fail with "Could not
    /// connect to `sp1-gpu-server` socket". Wait while the server runs, up to
    /// [`SERVER_START_TIMEOUT`]; a server that exits fails at once.
    async fn connect_inner(
        cuda_id: u32,
        child: &mut Child,
    ) -> Result<ClientStream, CudaClientError> {
        let socket_path = socket_path(cuda_id);
        let deadline = std::time::Instant::now() + SERVER_START_TIMEOUT;
        loop {
            match Self::connect_once(&socket_path).await {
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

/// The socket path for the given CUDA device id: a named pipe on Windows (see [`crate::transport`]).
///
/// Named `sp1-cuda-<id>`, or after the server build when `SP1_GPU_SERVER_NAME` names another one
/// (the server inherits the variable from the client that starts it): servers for different GPU
/// vendors on one machine number their devices from 0 each, and must not share a socket. On
/// Windows the pipe names the user too (`sp1-cuda-<user>-<id>`): pipe names are machine-wide, and
/// two users' provers on one machine would otherwise want the same pipe.
pub fn socket_path(cuda_id: u32) -> PathBuf {
    let base = match std::env::var("SP1_GPU_SERVER_NAME") {
        Ok(name) if !name.is_empty() && name != "sp1-gpu-server" => name,
        _ => "sp1-cuda".to_string(),
    };
    #[cfg(unix)]
    {
        format!("/tmp/{base}-{cuda_id}.sock").into()
    }
    #[cfg(windows)]
    {
        format!(r"\\.\pipe\{base}-{}-{cuda_id}", pipe_user(std::env::var("USERNAME").ok())).into()
    }
}

/// The user part of a pipe name: the user's name, kept to characters a pipe name may hold (the
/// client and the server it starts read the same `USERNAME`), or `user` without one.
#[cfg(any(windows, test))]
fn pipe_user(username: Option<String>) -> String {
    let name: String = username
        .unwrap_or_default()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' })
        .take(64)
        .collect();
    if name.is_empty() {
        "user".to_string()
    } else {
        name
    }
}

#[cfg(test)]
mod pipe_name_tests {
    #[test]
    fn the_pipe_names_the_user_in_characters_a_pipe_name_may_hold() {
        assert_eq!(super::pipe_user(Some("prover".into())), "prover");
        assert_eq!(super::pipe_user(Some(r"a\b c".into())), "a_b_c");
        assert_eq!(super::pipe_user(None), "user");
        assert_eq!(super::pipe_user(Some(String::new())), "user");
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
