use sp1_core_executor::SP1Context;
use sp1_cuda::{
    api::{Request, Response},
    client::socket_path,
    transport::{Listener, ServerStream},
};
use sp1_gpu_cudart::TaskScope;
use sp1_gpu_prover::try_cuda_worker_builder_with_machine;
use sp1_primitives::Elf;
use sp1_prover::worker::{SP1LocalNode, SP1LocalNodeBuilder};
use sp1_prover::SP1VerifyingKey;
use std::collections::HashMap;
use std::sync::Arc;

use std::io;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A cached proving key and verifying key.
#[derive(Clone)]
struct CachedProgram {
    elf: Arc<Elf>,
    vk: SP1VerifyingKey,
}

/// The server for the sp1-gpu service.
pub struct Server {
    pub cuda_device_id: u32,
}

/// The prover every connection uses: one per process. Building one takes seconds and it keeps its
/// caches (proving keys, compiled recursion programs, GPU memory pool) from proof to proof, so a
/// client that reconnects does not pay for them again. One prover is also what the GPU has room
/// for: a prover per concurrent connection would each claim its own GPU memory.
type SharedProver = Arc<tokio::sync::OnceCell<Arc<SP1LocalNode>>>;

/// The context for a single connection to the server.
struct ConnectionCtx {
    pk_cache: HashMap<[u8; 32], CachedProgram>,
    prover: SharedProver,
    task_scope: TaskScope,
}

impl Server {
    /// Run the server, indefinitely.
    pub async fn run(self, task_scope: TaskScope) {
        eprintln!(
            "Running sp1-gpu-server {} with device {}",
            sp1_primitives::SP1_CRATE_VERSION,
            self.cuda_device_id
        );
        let socket_path = socket_path(self.cuda_device_id);

        // A Unix socket (replacing one a dead server left behind), or a named pipe on Windows.
        let mut listener = Listener::bind(&socket_path).expect("Failed to bind to socket addr");

        tracing::info!("Server listening @ {}", socket_path.display());
        let prover = SharedProver::default();
        loop {
            tokio::select! {
                res = listener.accept() => {
                    if let Ok(stream) = res {
                        tracing::info!("Connection accepted");

                        let task_scope = task_scope.clone();
                        let prover = prover.clone();

                        tokio::spawn(async move {
                            let mut stream = stream;

                            if let Err(e) = Self::handle_connection(task_scope, prover, &mut stream).await {
                                if e.kind() == io::ErrorKind::UnexpectedEof
                                    || e.kind() == io::ErrorKind::BrokenPipe
                                {
                                    tracing::info!("Connection disconnected");
                                    let _ = send_response(&mut stream, Response::ConnectionClosed).await;
                                } else {
                                    tracing::error!("Error handling connection: {:?}", e);
                                }
                            }
                        });
                    }
                }
                _ = tokio::signal::ctrl_c() => {
                    tracing::info!("Ctrl-C received, shutting down");

                    // Remove the socket file, explicitly.
                    listener.cleanup();

                    break;
                }
            }
        }
    }

    async fn handle_connection(
        task_scope: TaskScope,
        prover: SharedProver,
        stream: &mut ServerStream,
    ) -> Result<(), io::Error> {
        let mut ctx = ConnectionCtx { pk_cache: Default::default(), prover, task_scope };

        loop {
            let mut len = [0_u8; 4];
            stream.read_exact(&mut len).await?;

            let len = u32::from_le_bytes(len);
            let mut request_buf = vec![0; len as usize];
            stream.read_exact(&mut request_buf).await?;

            let request: Request = match bincode::deserialize(&request_buf) {
                Ok(request) => request,
                Err(e) => {
                    eprintln!("Error deserializing request: {e}");
                    let response = Response::InternalError(e.to_string());
                    send_response(stream, response).await?;
                    return Ok(());
                }
            };

            let proved = matches!(request, Request::ProveWithMode { .. });
            let response = Self::handle_request(&mut ctx, request).await;
            let sent = send_response(stream, response).await;
            // Between proofs, hand the memory the allocator kept for reuse back to the OS. This
            // takes seconds after a large proof (~4 s after rsp on a 186 GB host), so it runs after
            // the proof is sent, and off the runtime's worker threads. Also when the client has
            // gone and the proof could not be sent.
            if proved {
                tokio::task::spawn_blocking(|| {
                    if !sp1_gpu_host_alloc::keep_warm() {
                        sp1_core_executor::release_recycled_event_buffers();
                    }
                    sp1_gpu_host_alloc::release_free_memory();
                });
            }
            sent?;
        }
    }

    async fn handle_request(ctx: &mut ConnectionCtx, request: Request) -> Response {
        match request {
            Request::Setup { elf, machine } => {
                let elf_hash = sha256(&elf);
                if let Some(pk) = ctx.pk_cache.get(&elf_hash) {
                    return Response::Setup { id: elf_hash, vk: pk.vk.clone() };
                }

                let task_scope = ctx.task_scope.clone();
                let prover = match ctx
                    .prover
                    .get_or_try_init(|| async {
                        let machine = machine.into();
                        // A GPU the prover cannot be sized for (on Metal, a working-set budget
                        // below the 24 GB tier: docs/metal-port/PLAN.md V1′) is refused with
                        // this error, not a panic. Never an error on CUDA, HIP and SYCL.
                        let builder = try_cuda_worker_builder_with_machine(task_scope, machine)
                            .await
                            .map_err(|e| e.to_string())?;
                        SP1LocalNodeBuilder::from_worker_client_builder(builder)
                            .build()
                            .await
                            .map(Arc::new)
                            .map_err(|e| e.to_string())
                    })
                    .await
                {
                    Ok(prover) => prover,
                    Err(e) => {
                        return Response::InternalError(format!("Failed to create prover: {e}"))
                    }
                };

                tracing::info!("Running setup");
                let vk = match prover.setup(&elf).await {
                    Ok(vk) => vk,
                    Err(e) => return Response::InternalError(e.to_string()),
                };
                let pk = CachedProgram { elf: Arc::new(Elf::Dynamic(elf.into())), vk: vk.clone() };
                ctx.pk_cache.insert(elf_hash, pk);
                Response::Setup { id: elf_hash, vk }
            }
            Request::Destroy { key } => {
                tracing::info!("Destroying key");
                ctx.pk_cache.remove(&key);
                Response::Ok
            }
            Request::ProveWithMode { mode, key, stdin, proof_nonce } => {
                tracing::info!("Proving with mode: {mode:?}");
                let Some(cached) = ctx.pk_cache.get(&key) else {
                    return Response::InternalError(
                        "Missing proving key, do not drop the prover while maintaing a proving key generated by it.".to_string(),
                    );
                };
                let Some(prover) = ctx.prover.get() else {
                    return Response::InternalError(
                        "Prover not initialized, call Setup first.".to_string(),
                    );
                };
                let context = SP1Context::builder().proof_nonce(proof_nonce).build();
                match prover.prove_with_mode(&cached.elf, stdin, context, mode).await {
                    Ok(proof) => Response::Proof { proof },
                    Err(e) => Response::ProverError(e.to_string()),
                }
            }
        }
    }
}

fn sha256(data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().into()
}

async fn send_response(stream: &mut ServerStream, response: Response) -> Result<(), io::Error> {
    let response_bytes = bincode::serialize(&response).unwrap();
    let len = response_bytes.len() as u32;
    stream.write_all(&len.to_le_bytes()).await?;
    stream.write_all(&response_bytes).await?;

    Ok(())
}
