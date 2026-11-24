// mimalloc with large OS pages on hosts with enough RAM; see `sp1_gpu_host_alloc`.
#[global_allocator]
static GLOBAL: sp1_gpu_host_alloc::HostAlloc = sp1_gpu_host_alloc::HostAlloc;

use clap::Parser;
use server::Server;
use sp1_gpu_cudart::run_in_place;

mod server;

#[derive(Debug, Parser)]
struct Args {
    #[clap(long)]
    version: bool,
    /// Print what this server can do, one capability per line ([`CAPABILITIES`]), then
    /// `commit=<sha>` when the build knew its commit, and exit. A server older than this flag
    /// refuses it.
    #[clap(long)]
    capabilities: bool,
}

/// What `--capabilities` reports, one per line. Each name is stable: a client looks for the line.
/// - `fd-shared-memory`: the executor shares the guest's memory and trace ring with its runner
///   through file descriptors (memfds), never through names in `/dev/shm`.
const CAPABILITIES: &[&str] = &["fd-shared-memory"];

/// What `--capabilities` reports on the Metal build (docs/metal-port/PLAN.md V0, S5/S6), instead
/// of [`CAPABILITIES`]. No `fd-shared-memory`: that names the native x86-64 executor's memfd
/// sharing, and the Metal build (macOS arm64) runs the portable executor in process, with no
/// runner process and no memfd. Its lines are `key=value`, like `commit=`, so a client looking
/// for a capability name never matches them:
/// - `backend=metal`: the build's GPU backend, for a client that checks it runs the Metal build;
/// - `executor=portable`: the RISC-V executor the build runs (`native` would be the x86-64 JIT).
const METAL_CAPABILITIES: &[&str] = &["backend=metal", "executor=portable"];

/// The lines `--capabilities` prints before `commit=`, for this build.
fn capabilities() -> &'static [&'static str] {
    // Metal arm (docs/metal-port/PLAN.md H3, V0): the Metal build lists METAL_CAPABILITIES; CUDA,
    // HIP and SYCL list CAPABILITIES as before.
    if sp1_gpu_cudart::sys::BACKEND == "metal" {
        METAL_CAPABILITIES
    } else {
        CAPABILITIES
    }
}

/// The device id the server's socket is named after, from `CUDA_VISIBLE_DEVICES` (`sp1-cuda` sets
/// it on the server it starts). `metal` is whether this is the Metal build, which reads no device
/// variable (one GPU): there the variable is optional (0 when unset or empty), and a value that is
/// not one id is refused with an error instead of a panic (PLAN V0, S3). Elsewhere it must be set to
/// one id, as before.
fn device_id(value: Option<String>, metal: bool) -> Result<u32, String> {
    match value {
        Some(v) if metal && v.trim().is_empty() => Ok(0),
        Some(v) => v
            .trim()
            .parse()
            .map_err(|_| format!("CUDA_VISIBLE_DEVICES must be one device id (a u32), got {v:?}")),
        None if metal => Ok(0),
        None => Err("CUDA_VISIBLE_DEVICES must be set".to_string()),
    }
}

/// The macOS system allocator's variable for its cache of freed large blocks, which it reads at
/// process start (see [`restart_without_malloc_large_cache`]).
#[cfg(target_os = "macos")]
const MALLOC_LARGE_CACHE_ENV: &str = "MallocLargeCache";

/// Metal (docs/metal-port/PLAN.md V5, section 2.2; notes/V5.md fix round 2): starts this server
/// again, as the same process (`exec`), with `MallocLargeCache=0`, unless the variable is already
/// set (any value is kept, so `MallocLargeCache=1` keeps the cache). The system allocator (the
/// Metal build's host allocator) otherwise keeps every freed large block mapped and dirty, which
/// `phys_footprint` counts and `malloc_zone_pressure_relief` does not return: in a long-running
/// server it held 1.7-2.6 GiB beside gnark's peak and grew from proof to proof (zkop-mix(200),
/// 9 Groth16 proofs: server 7.65 -> 8.3 GiB during gnark). Without the cache it stayed at
/// 5.09 GiB, with compressed and Groth16 times unchanged. The Groth16 CPU helper this server
/// starts inherits the variable. If the `exec` fails, the server runs on with the cache.
#[cfg(target_os = "macos")]
fn restart_without_malloc_large_cache() {
    use std::os::unix::process::CommandExt;
    // Metal arm (docs/metal-port/PLAN.md H3, V5): only the Metal build restarts without the
    // large-block cache; other backends return here unchanged.
    if sp1_gpu_cudart::sys::BACKEND != "metal" || std::env::var_os(MALLOC_LARGE_CACHE_ENV).is_some()
    {
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let mut args = std::env::args_os();
    let mut command = std::process::Command::new(exe);
    if let Some(arg0) = args.next() {
        command.arg0(arg0);
    }
    // Only returns if it failed.
    let error = command.args(args).env(MALLOC_LARGE_CACHE_ENV, "0").exec();
    eprintln!(
        "could not restart with {MALLOC_LARGE_CACHE_ENV}=0 ({error}); running with the cache"
    );
}

fn main() {
    #[cfg(target_os = "macos")]
    restart_without_malloc_large_cache();
    // First, before the runtime or CUDA start: when started as its own Groth16 CPU helper, prove
    // and exit here. See `sp1_recursion_gnark_ffi::run_groth16_cpu_helper_if_requested`.
    sp1_recursion_gnark_ffi::run_groth16_cpu_helper_if_requested();
    serve();
}

#[tokio::main]
#[allow(clippy::print_stdout)]
async fn serve() {
    tracing_subscriber::fmt::init();

    let args = Args::parse();

    if args.version {
        println!("{}", sp1_primitives::SP1_CRATE_VERSION);
        return;
    }
    if args.capabilities {
        for capability in capabilities() {
            println!("{capability}");
        }
        if let Some(commit) = option_env!("SP1_GPU_SERVER_COMMIT") {
            println!("commit={commit}");
        }
        return;
    }

    tracing::info!("host allocator: {}", sp1_gpu_host_alloc::host_allocator_name());
    #[cfg(target_os = "macos")]
    if sp1_gpu_cudart::sys::BACKEND == "metal" {
        tracing::info!(
            "{MALLOC_LARGE_CACHE_ENV}={}",
            std::env::var(MALLOC_LARGE_CACHE_ENV).unwrap_or_else(|_| "(unset)".into())
        );
    }

    // Metal arm (docs/metal-port/PLAN.md H3, V0): the variable is optional on Metal (S3).
    let metal = sp1_gpu_cudart::sys::BACKEND == "metal";
    let cuda_device_id = if metal {
        match device_id(std::env::var("CUDA_VISIBLE_DEVICES").ok(), true) {
            Ok(id) => id,
            Err(e) => {
                eprintln!("Error starting server: {e}");
                std::process::exit(2);
            }
        }
    } else {
        std::env::var("CUDA_VISIBLE_DEVICES")
            .expect("CUDA_VISIBLE_DEVICES must be set")
            .parse()
            .expect("Expected only one CUDA device as a u32")
    };

    // The HIP and SYCL builds are pinned to their card by HIP_VISIBLE_DEVICES or ZE_AFFINITY_MASK,
    // so the id here only names the socket. HIP also filters devices by CUDA_VISIBLE_DEVICES: leave
    // it set and the id would hide the card (e.g. id 1 of the one device HIP_VISIBLE_DEVICES shows).
    // Metal arm (docs/metal-port/PLAN.md H3): removed too. Metal reads no device variable (one
    // GPU); the id only names the socket.
    if matches!(sp1_gpu_cudart::sys::BACKEND, "hip" | "sycl" | "metal") {
        std::env::remove_var("CUDA_VISIBLE_DEVICES");
    }

    let server = Server { cuda_device_id };

    if let Err(e) = run_in_place(|scope| server.run(scope)).await.await {
        eprintln!("Error running server: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PLAN V0 S5/S6: the Metal build never advertises `fd-shared-memory` and runs the portable
    /// executor; the other builds keep their list.
    #[test]
    fn capabilities_match_the_build() {
        let caps = capabilities();
        // Metal arm (docs/metal-port/PLAN.md H3, V0).
        if sp1_gpu_cudart::sys::BACKEND == "metal" {
            assert!(!caps.contains(&"fd-shared-memory"), "{caps:?}");
            assert!(caps.contains(&"backend=metal"), "{caps:?}");
            // The build runs the portable executor, as `executor=portable` says.
            let native: bool = sp1_core_executor::USES_NATIVE_X86_EXECUTOR;
            assert!(!native);
            assert!(caps.contains(&"executor=portable"), "{caps:?}");
        } else {
            assert_eq!(caps, CAPABILITIES);
        }
        // No line is a bare capability name a client might misread except the CUDA list.
        assert!(METAL_CAPABILITIES.iter().all(|c| c.contains('=')));
    }

    /// PLAN V0 S3: on Metal `CUDA_VISIBLE_DEVICES` is optional and only names the socket.
    #[test]
    fn device_id_on_metal_accepts_or_ignores_the_variable() {
        assert_eq!(device_id(None, true), Ok(0));
        assert_eq!(device_id(Some(String::new()), true), Ok(0));
        assert_eq!(device_id(Some(" ".to_string()), true), Ok(0));
        assert_eq!(device_id(Some("0".to_string()), true), Ok(0));
        assert_eq!(device_id(Some("3".to_string()), true), Ok(3));
        assert!(device_id(Some("0,1".to_string()), true).is_err());
        assert!(device_id(Some("GPU-abc".to_string()), true).is_err());
    }

    /// Off Metal the variable stays required, as before V0.
    #[test]
    fn device_id_elsewhere_is_required() {
        assert!(device_id(None, false).is_err());
        assert_eq!(device_id(Some("1".to_string()), false), Ok(1));
        assert!(device_id(Some("x".to_string()), false).is_err());
    }
}
