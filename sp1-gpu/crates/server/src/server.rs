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
    /// Metal (IT1): the server's activity for the idle trim, when it is on.
    #[cfg(target_os = "macos")]
    idle: Option<Arc<crate::idle_trim::IdleTrim>>,
}

/// Metal (IT1): a closed connection's keys are gone too.
#[cfg(target_os = "macos")]
impl Drop for ConnectionCtx {
    fn drop(&mut self) {
        if let Some(idle) = &self.idle {
            idle.keys_changed(0, self.pk_cache.len());
        }
    }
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
        // Metal arm (docs/metal-port/PLAN.md H3, V3): the per-phase G-MEM sampler, opt-in.
        #[cfg(target_os = "macos")]
        if sp1_gpu_cudart::sys::BACKEND == "metal" {
            start_metal_memory_sampler();
        }

        // A Unix socket (replacing one a dead server left behind), or a named pipe on Windows.
        let mut listener = Listener::bind(&socket_path).expect("Failed to bind to socket addr");

        tracing::info!("Server listening @ {}", socket_path.display());
        let prover = SharedProver::default();
        // Metal arm (docs/metal-port/PLAN.md H3, IT1 / E-W6b-16): an idle server trims its memory.
        #[cfg(target_os = "macos")]
        let idle = (sp1_gpu_cudart::sys::BACKEND == "metal")
            .then(crate::idle_trim::IdleTrim::from_env)
            .flatten();
        #[cfg(target_os = "macos")]
        if let Some(idle) = &idle {
            tokio::spawn(idle.clone().run());
        }
        loop {
            tokio::select! {
                res = listener.accept() => {
                    if let Ok(stream) = res {
                        tracing::info!("Connection accepted");

                        let task_scope = task_scope.clone();
                        let prover = prover.clone();
                        #[cfg(target_os = "macos")]
                        let idle = idle.clone();

                        tokio::spawn(async move {
                            let mut stream = stream;

                            if let Err(e) = Self::handle_connection(
                                task_scope,
                                prover,
                                #[cfg(target_os = "macos")]
                                idle,
                                &mut stream,
                            )
                            .await
                            {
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
        #[cfg(target_os = "macos")] idle: Option<Arc<crate::idle_trim::IdleTrim>>,
        stream: &mut ServerStream,
    ) -> Result<(), io::Error> {
        let mut ctx = ConnectionCtx {
            pk_cache: Default::default(),
            prover,
            task_scope,
            #[cfg(target_os = "macos")]
            idle,
        };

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
            // Metal (IT1): in flight until its response is sent and, after a proof, until the host
            // memory release below ends; waits for a trim under way, and a proof after a trim
            // refills what the trim released first.
            #[cfg(target_os = "macos")]
            let in_flight = match &ctx.idle {
                Some(idle) => Some(idle.begin(proved).await),
                None => None,
            };
            let response = Self::handle_request(&mut ctx, request).await;
            let sent = send_response(stream, response).await;
            // Between proofs, hand the memory the allocator kept for reuse back to the OS. This
            // takes seconds after a large proof (~4 s after rsp on a 186 GB host), so it runs after
            // the proof is sent, and off the runtime's worker threads. Also when the client has
            // gone and the proof could not be sent.
            if proved {
                tokio::task::spawn_blocking(move || {
                    if !sp1_gpu_host_alloc::keep_warm() {
                        sp1_core_executor::release_recycled_event_buffers();
                    }
                    sp1_gpu_host_alloc::release_free_memory();
                    #[cfg(target_os = "macos")]
                    drop(in_flight);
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
                        // Metal arm (docs/metal-port/PLAN.md V2): with SP1_METAL_HYBRID=1 the
                        // bring-up hybrid (Metal core, CPU compress/shrink/wrap, gnark CPU
                        // Groth16). Never on CUDA, HIP and SYCL (`metal_hybrid_requested` is
                        // false there), and not without the variable.
                        #[cfg(target_os = "macos")]
                        if sp1_gpu_prover::metal_hybrid_requested() {
                            let builder =
                                sp1_gpu_prover::try_metal_hybrid_worker_builder_with_machine(
                                    task_scope, machine,
                                )
                                .await
                                .map_err(|e| e.to_string())?;
                            return SP1LocalNodeBuilder::from_worker_client_builder(builder)
                                .build()
                                .await
                                .map(Arc::new)
                                .map_err(|e| e.to_string());
                        }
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
                let _replaced = ctx.pk_cache.insert(elf_hash, pk);
                #[cfg(target_os = "macos")]
                if let (Some(idle), None) = (&ctx.idle, &_replaced) {
                    idle.keys_changed(1, 0);
                }
                Response::Setup { id: elf_hash, vk }
            }
            Request::Destroy { key } => {
                tracing::info!("Destroying key");
                let _removed = ctx.pk_cache.remove(&key);
                #[cfg(target_os = "macos")]
                if let (Some(idle), Some(_)) = (&ctx.idle, &_removed) {
                    idle.keys_changed(0, 1);
                }
                Response::Ok
            }
            Request::ProveWithMode { mode, key, stdin, proof_nonce } => {
                tracing::info!("Proving with mode: {mode:?}");
                #[cfg(target_os = "macos")]
                sp1_gpu_cudart::sys::metal_timeline_mark(&format!("proof_begin {mode:?}"));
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
                #[cfg(target_os = "macos")]
                let start = std::time::Instant::now();
                let result = prover.prove_with_mode(&cached.elf, stdin, context, mode).await;
                // Metal arm (docs/metal-port/PLAN.md H3, V0): one G-MEM line per proof.
                #[cfg(target_os = "macos")]
                if sp1_gpu_cudart::sys::BACKEND == "metal" {
                    log_metal_memory(&format!("{mode:?}"), start.elapsed().as_secs_f64());
                }
                match result {
                    Ok(proof) => Response::Proof { proof },
                    Err(e) => Response::ProverError(e.to_string()),
                }
            }
        }
    }
}

/// Metal (docs/metal-port/PLAN.md V0, section 7 G-MEM): after each proof, the Metal allocator's
/// GPU-resident bytes (now and the process's peak) and the server's `phys_footprint` (now and its
/// lifetime maximum), and the process's trace buffer high-water marks (E-W2-1, E-W2-8, E-W2-11:
/// the pinned host buffer's host traces and staged inputs, and the device dense buffer, each as
/// used / length felts), on stderr as one `metal-mem` line. Other macOS builds print nothing.
#[cfg(target_os = "macos")]
fn log_metal_memory(mode: &str, secs: f64) {
    let Some((resident, peak_resident)) = sp1_gpu_cudart::sys::metal_alloc_resident_bytes() else {
        return;
    };
    let (footprint, max_footprint) = phys_footprint();
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let tb = sp1_gpu_jagged_tracegen::pinned_trace_buffer_high_water();
    let fill = |(used, len): (usize, usize)| {
        let pct = if len == 0 { 0.0 } else { 100.0 * used as f64 / len as f64 };
        format!("{used}/{len} ({pct:.1} %)")
    };
    eprintln!(
        "metal-mem: proof {mode} {secs:.3} s; GPU-resident {:.2} GiB (peak {:.2} GiB); \
         phys_footprint {:.2} GiB (lifetime max {:.2} GiB); trace buffer high water: \
         host traces {}, staged {}, device dense {}",
        gib(resident),
        gib(peak_resident),
        gib(footprint),
        gib(max_footprint),
        fill(tb.host_traces),
        fill(tb.staged),
        fill(tb.device_dense)
    );
    log_metal_host_waits(mode);
    // R1: the allocator's arena chunks left empty by the proof are released now, so the memory
    // held between proofs is no more than before; one `metal-pool` line of its counters.
    if let Some(line) = sp1_gpu_cudart::sys::metal_trim_pool() {
        eprintln!("metal-pool: proof {mode}; {line}");
    }
    // O1: the timeline and the kernel profile of this proof, when they are on.
    sp1_gpu_cudart::sys::metal_timeline_mark(&format!("proof_end {mode}"));
    sp1_gpu_cudart::sys::metal_profile_flush();
}

/// Metal (docs/metal-port/PLAN.md V8, G-PERF host-wait counts): after each proof, the
/// `SP1_METAL_PROFILE` counters of this proof (the difference from the previous proof's, or from
/// process start), on stderr as one `metal-waits` line, and with `SP1_METAL_PROFILE=1` the
/// per-stage table since process start (a server stopped by its client never reaches the atexit
/// report). The counters are process-wide: with proofs in flight together they mix.
#[cfg(target_os = "macos")]
fn log_metal_host_waits(mode: &str) {
    use std::sync::Mutex;
    static LAST: Mutex<Option<sp1_gpu_cudart::sys::MetalProfileTotals>> = Mutex::new(None);
    let Some(now) = sp1_gpu_cudart::sys::metal_profile_totals() else {
        return;
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let d = now.since(&last.unwrap_or_default());
    *last = Some(now);
    drop(last);
    eprintln!(
        "metal-waits: proof {mode}; host_waits {} ({:.3} s blocked); readbacks {}; \
         host_callbacks {}; launches {}",
        d.host_waits,
        d.host_wait_nanos as f64 / 1e9,
        d.readbacks,
        d.host_callbacks,
        d.launches
    );
    if let Some(report) = sp1_gpu_cudart::sys::metal_profile_report() {
        eprintln!("{report}");
    }
}

/// The variable that turns on [`start_metal_memory_sampler`]: the sampling period in milliseconds.
#[cfg(target_os = "macos")]
const METAL_MEM_SAMPLE_MS: &str = "SP1_METAL_MEM_SAMPLE_MS";

/// Metal (docs/metal-port/PLAN.md V3, section 7 G-MEM per phase, E-W2-9): with
/// `SP1_METAL_MEM_SAMPLE_MS=<period>` set (10 ms or more), a thread prints one `metal-mem-sample`
/// line on stderr each period: the wall clock (Unix seconds, to line up with the log's phase
/// events), the Metal allocator's GPU-resident bytes now and at peak, and `phys_footprint`. The
/// `metal-mem` line after each proof only has the proof's end; these give the curve through its
/// phases (core, compress, shrink, wrap, Groth16) and between proofs. Off when the variable is
/// unset, empty or not a number, and in other macOS builds (no Metal allocator).
#[cfg(target_os = "macos")]
fn start_metal_memory_sampler() {
    let Some(period) = metal_mem_sample_period(std::env::var(METAL_MEM_SAMPLE_MS).ok()) else {
        return;
    };
    if sp1_gpu_cudart::sys::metal_alloc_resident_bytes().is_none() {
        return;
    }
    let spawned = std::thread::Builder::new().name("metal-mem-sample".into()).spawn(move || {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        loop {
            let (resident, peak) =
                sp1_gpu_cudart::sys::metal_alloc_resident_bytes().unwrap_or((0, 0));
            let (footprint, _) = phys_footprint();
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0.0, |d| d.as_secs_f64());
            eprintln!(
                "metal-mem-sample: t {now:.3}; GPU-resident {:.3} GiB (peak {:.3} GiB); \
                 phys_footprint {:.3} GiB",
                gib(resident),
                gib(peak),
                gib(footprint)
            );
            std::thread::sleep(period);
        }
    });
    if let Err(e) = spawned {
        tracing::warn!("{METAL_MEM_SAMPLE_MS}: no sampler thread: {e}");
    }
}

/// The sampler period `SP1_METAL_MEM_SAMPLE_MS` asks for: `None` when unset, empty or not a
/// number; at least 10 ms.
#[cfg(target_os = "macos")]
fn metal_mem_sample_period(value: Option<String>) -> Option<std::time::Duration> {
    let ms: u64 = value?.trim().parse().ok()?;
    Some(std::time::Duration::from_millis(ms.max(10)))
}

/// This process's `phys_footprint` and its lifetime maximum, from
/// `proc_pid_rusage(RUSAGE_INFO_V4)`: `ri_phys_footprint` is the 8th and
/// `ri_lifetime_max_phys_footprint` the 29th 64-bit field after the 16-byte uuid
/// (`<sys/resource.h>`). Zeros if the call fails.
#[cfg(target_os = "macos")]
pub(crate) fn phys_footprint() -> (u64, u64) {
    #[repr(C)]
    struct RusageInfoV4 {
        uuid: [u8; 16],
        fields: [u64; 40],
    }
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    let mut info = RusageInfoV4 { uuid: [0; 16], fields: [0; 40] };
    // SAFETY: `info` is larger than a `rusage_info_v4` and valid for writes.
    let rc = unsafe {
        proc_pid_rusage(std::process::id() as i32, 4, (&mut info as *mut RusageInfoV4).cast())
    };
    if rc == 0 {
        (info.fields[7], info.fields[28])
    } else {
        (0, 0)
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

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn the_memory_sampler_is_opt_in() {
        assert_eq!(metal_mem_sample_period(None), None);
        assert_eq!(metal_mem_sample_period(Some(String::new())), None);
        assert_eq!(metal_mem_sample_period(Some("off".into())), None);
        let ms = |v: &str| metal_mem_sample_period(Some(v.into())).map(|d| d.as_millis());
        assert_eq!(ms("250"), Some(250));
        assert_eq!(ms(" 100 "), Some(100));
        // Never faster than 10 ms.
        assert_eq!(ms("0"), Some(10));
        assert_eq!(ms("1"), Some(10));
    }
}
