# H1d: PSO cache, prewarm, offline archive loader, device info, remaining runtime functions, entry-point symbols

Date 2026-11-22. Branch `sp1metal/H1d` (worktree `/Users/user/zkminer/deps/sp1-wt-H1d`), from `zkminer/metal` @ `a01ef7b0e` (H0 merged). Machine M5 Max (32 GPU cores, `applegpu_g17s`), 36 GB, macOS 27.2.1 (26B131), rustc 1.100.0 (clippy), rustfmt 1.97.1. Paths are relative to `sp1-gpu/crates/` unless they are absolute. Logs are in `/Users/user/zkminer/scratch/sp1/W1/H1d/`.

## What H1d delivers

PLAN §6 W1 row H1d, §3.1 rows "Device info", "Profiling" and "Non-getter entry points", §3.6, and errata E-W0-6 and E-W0-7.

| Requirement | Where | Status |
|---|---|---|
| 4 extern statics (E-W0-6): `CUDA_SUCCESS_CSL`, `CUDA_OUT_OF_MEMORY`, `CUDA_ERROR_NOT_READY_SLOP`, `DEFAULT_STREAM` | `sys/src/metal/status.rs` | done, as `#[no_mangle] pub static` with `repr(transparent)` `Sync` wrappers of `CudaRustError` and `CudaStreamHandle`. The encoding is SYCL's (`lib/sycl/sycl_errors.c`): null, 1, 2; `DEFAULT_STREAM` is null. Other errors are `status::error(msg)`, an interned NUL-terminated string that `sp1-gpu-cudart`'s `OtherError` prints. Each distinct message is stored once. |
| The remaining runtime functions (49/49 with H1a 16, H1b 13, H1c 11) | `sys/src/metal/info.rs` | done: these 9: `cuda_get_device_name`, `cuda_sm_count`, `sp1_video_memory_budget`, `sp1_hip_wave64`, `sp1_hip_arena_bytes`, `sp1_hip_arena_scatters`, `sp1_profile_flush`, `nvtx_range_start` and `nvtx_range_end`. The split of the other 40 is: H1a has malloc/free (sync and async), mem_get_info, release_cached, free_live_blocks, the host/huge/register 6 and the mem-pool 3. H1b has stream ×5, event ×7 and launch_host_function. H1c has launch_kernel, mem_set (sync and async), the 7 copies and device_synchronize. |
| Device name | `cuda_get_device_name` | `MTLDevice.name` (`Apple M5 Max`), written with the CUDA shim's `snprintf` semantics (`memory.cu:150-157`): cut to `len - 1` bytes plus a NUL, nothing for `len == 0`. |
| GPU core count | `cuda_sm_count` | IOKit `AGXAccelerator` `gpu-core-count` (copied from risc0 `poseidon254.rs` `iokit`; the IOKit and CoreFoundation frameworks are linked with `#[link]`, no `build.rs` change, no crate). 32 here, equal to `ioreg`. When it is unknown, the function returns an error, and `cuda_sm_count_cached` falls back to 128. |
| `wave64` 0, arena fns 0, `sp1_video_memory_budget` 0 (E-W0-7) | `info.rs` | done. The budget returns 0 ("unknown"), as on CUDA and SYCL. Its one caller (`builder.rs:123`) reads it only on Windows HIP. PLAN 3.1's "Budget per 2.2" is the `cuda_mem_get_info` budget, which is H1a's. |
| nvtx shims | `info.rs` | no-op returning 0, as SYCL does (`sycl/runtime.cpp:1082-1083`). PLAN 3.1 allows this ("`os_signpost` ranges or no-op"). |
| `sp1_profile_flush` | `info.rs` | calls a hook that H1c sets with `info::set_profile_flush_hook` once it records `SP1_GPU_KERNEL_PROFILE` timestamps. With no hook, it does nothing. |
| 7 non-getter entry points (E5) | `sys/src/metal/entry.rs` | The symbols exist. The values follow PLAN 3.1:<br>- `zerocheck_coop_smem_cap` = 32,768. CUDA has 96 KB, HIP and SYCL 64 KB (`sequential.cu:1073-1089`).<br>- `jagged_fold_metadata_section_size`/`block_dim` = 512/256, which is CUDA's `fold_metadata.cu:29-30`.<br>- `logup_gkr_device_rounds` = 0, the SYCL value (`round.cu:636-642`).<br>The DFT trio is a placeholder: `sppark_init` and `dft_init_twiddles` succeed and do nothing, like SYCL's lazily built twiddles (`sycl/ntt.cpp:275-291`). `batch_coset_dft` returns an error naming X3 for any non-empty domain, and success for `lg_domain_size == 0` (SYCL `ntt.cpp:311`). So no caller can take it for a transform. |
| PSO cache | `sys/src/metal/pso.rs` `PsoCache` / `global()` | One PSO per kernel name of the embedded `METALLIB`, created lazily. Concurrent requests for the same kernel compile once: a per-name `OnceLock`, created outside the map lock. Errors are cached and name the kernel. A `Pipeline` carries `maxTotalThreadsPerThreadgroup`, `threadExecutionWidth` and `staticThreadgroupMemoryLength` for H1c's launch checks (PLAN 3.1 "Launch"). There are counters for archive hits, compiles, failures and creation time. Each creation runs in an autorelease pool. Keyed by **name**, not pipeline id: H2's kernel table maps id → name, and H1c looks up by name (see "Merge notes"). |
| Prewarm thread | `pso::start_prewarm_from_env` / `start_prewarm` / `wait_for_prewarm` | With `SP1_METAL_PREWARM=1`, the first `info::device()` call starts one background thread (once per process). It creates every library function's PSO on `PREWARM_THREADS` = 4 workers. The server's first runtime call, its memory query at sizing, therefore starts the compiles, with no server change. |
| Binary-archive loader (fail-on-miss, pre-checksum) | `pso.rs` `open_offline_archive`, `PsoCache::create_state` | Read-only offline archives from `SP1_METAL_ARCHIVE_DIR`. Unset, that is the executable's directory ("beside the binary", PLAN 3.6); `off`, `0` or empty disables it. Names follow risc0's AOT convention, so O8 can reuse `tools/metal_aot/build_archive.py` with unit `sp1`: `sp1-<parallel_digest(metallib)[..24]>-<MTLDevice.architecture.name>-<os key>-<checksum16>.binarchive`, with OS keys `os<ProductBuildVersion>` then `macos<major>`. The content is checked against the name's checksum **before** Metal opens it. A mismatch is skipped and printed, never deleted, and the next candidate is tried. Every PSO is first tried with `FailOnBinaryArchiveMiss`, and a miss compiles from the library. A file of another metallib, architecture or OS key is never opened. There is no runtime-written archive (not in PLAN 3.6). |

`sys/src/metal/mod.rs` gets 4 `pub mod` lines (additive; that file is shared, see below).

## Tests and gates (all run, results measured)

GPU runs were under `~/zkminer/bin/gpu-run --light` with memguard running (pid 16641). `CARGO_TARGET_DIR=/Users/user/zkminer/deps/sp1-wt-H1d/target`. The test fixtures (archives) are written under `target/tmp/metal_h1d` (`CARGO_TARGET_TMPDIR`), never `/private/tmp`.

| Gate | Command / check | Result |
|---|---|---|
| Unit/integration tests | `cargo test -p sp1-gpu-sys --test metal_h1d --test metal_backend --test metal_build` | **20/20** (plus 2 child-only tests run by a parent) + H0's 3/3 + 8/8 pass. The tests (`sys/tests/metal_h1d.rs`) reach every symbol through `runtime.rs`, `dft.rs` and `kernels.rs` `extern` declarations, which also proves they link. They cover:<br>- status values and error interning (empty or interior-NUL messages);<br>- device name, compared with `MTLDevice.name`, including snprintf truncation, len 0 and a null buffer;<br>- `sm_count` == IOKit == `ioreg -r -c AGXAccelerator` (32);<br>- the HIP/Windows zeros, the profile-flush hook and nvtx;<br>- architecture and OS keys (`applegpu_g17s`, `os26B131`, `macos27`);<br>- the 4 policy values, and the DFT placeholders, including the X3 error;<br>- PSO cache: one PSO per kernel; the cached PSO runs the smoke kernel correctly; a missing kernel errors once, names itself and stays failed; 8 concurrent requests make 1 compile; prewarm of every function, and a second prewarm compiles nothing;<br>- `parallel_digest` against reference values computed with `build_archive.py`'s algorithm in Python: empty input, `abc`, and 2.5 MiB + 17 bytes (3 chunks);<br>- archive hit: no compile, and the archived PSO runs correctly;<br>- archive miss (a valid archive of another kernel): fail-on-miss, then a compile;<br>- a corrupt archive (64 bytes flipped, name of the good content) is never opened, the file is left in place, a good file of the next OS key beside it is used;<br>- selection: the exact-build key beats the major key; another arch, OS or metallib is neither opened nor rejected; a missing directory is fine;<br>- environment (child processes): `SP1_METAL_PREWARM=1` + `SP1_METAL_ARCHIVE_DIR` start the prewarm at the first device use and load the real-arch archive; with `off` and no prewarm, nothing starts. |
| Positive control (pre-checksum) | `if false &&` in front of the checksum comparison, then `--test metal_h1d corrupt` (`mutation-no-checksum.log`) | **fails** as it should: Metal opened the corrupt file (`report.path` set). Reverted. The test stopped at that assert, before it created a PSO from the file, so whether this particular damage aborts the process was not observed. risc0 K8 saw aborts, so the check stays mandatory. |
| G-DET | the `metal_h1d` binary 20 times, `gpu-run --light` | 20/20 pass (`gdet-*.log`). |
| G-VAL | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 SP1_METAL_DEBUG=1` on the `metal_h1d` binary | 20/20 pass, with `Metal API Validation Enabled` / `Metal GPU Validation Enabled` printed (`gval.log`) and no validation errors. **Finding:** under shader validation every archived PSO is a *miss* (Metal instruments the pipeline, so the stored binary does not match), and fail-on-miss then compiles. Seen first as 3 failing asserts in the first G-VAL run. The tests now expect `Compiled` under `MTL_SHADER_VALIDATION=1`. This is the designed behaviour (the archive never breaks a PSO), and it means G-VAL runs pay full compile cost. |
| G-IR | n/a | H1d adds no kernel. |
| G-MEM | — | The tests allocate at most 4 KiB of buffers plus the smoke PSO. Nothing to record. |
| G-PERF (recorded, not asserted) | test output | The smoke PSO compiled in 1.42 ms (first run) and 0.56 ms (a later, warm OS shader cache). That run was the single-test rerun, outside `gpu-run`, with one 4 KiB buffer. The real kernel set does not exist yet, so cold PSO and prewarm times for SP1 kernels are not measured: O8/ZS9 measure them. |
| E-W0-9 server link | `cargo build -p sp1-gpu-server` (debug) with `env.sh` + `scripts/metal-env.sh` (`server-link.log`, `undefined.txt`) | Still fails, as expected until H1a/H1b/H1c/H2/getters land: **178** undefined symbols (H0: 193). None of the 20 H1d symbols are among them. 0 `built for newer macOS` warnings. |
| G-REG (Mac) | `SP1_GPU_BACKEND={metal,none} cargo clippy -p sp1-gpu-sys --no-deps --all-targets --all-features -- -D warnings -A incomplete-features` | pass, pass (`clippy-*.log`). No `allow` attributes were added. The Objective-C calls use `objc::Message::send_message`, not `msg_send!`, so the `unexpected_cfgs` that risc0 had to allow does not arise. |
| G-REG (Linux, no GPU toolchain) | `cargo +1.97.1 check -p sp1-gpu-sys --target x86_64-unknown-linux-gnu` | pass (`greg-linux.log`). Every H1d file is under `#[cfg(metal_backend)] pub mod metal`, so non-macOS and CUDA/HIP/SYCL builds compile none of it. CUDA/HIP/SYCL/Windows Docker builds are C1's and were not run. |
| fmt | `cargo +1.97.1 fmt -p sp1-gpu-sys -- --check` | clean. |

## Verified vs assumed

- Verified: everything in the tests table. The archive name convention matches risc0 `archive.rs` `aot_stem`/`aot_checksum`/`parallel_digest`, and the Python reference values follow `build_archive.py`'s documented `chunked_digest`.
- **Not verified:** archives made by `metal-tt` (O8) loading through this path. The tests build archives with the runtime's `addComputePipelineFunctions` + `serializeToURL`. risc0 Z16 showed that `metal-tt` archives load the same way.
- **Not verified:** behaviour on M1–M4 and macOS 26 (P1-M14 pending). `MTLDevice.architecture` exists on macOS 14+.
- Assumed (from Apple's threading docs, as risc0 does): Metal devices, libraries, archives and PSOs are thread-safe, and `PsoCache` is marked `Send + Sync` on that basis. Concurrent PSO lookups through one archive were exercised only with 8 threads on one kernel.

## Merge notes (shared files and seams)

- `sys/src/metal/mod.rs`: 4 additive `pub mod` lines (`entry`, `info`, `pso`, `status`). It is shared with H1a/H1b/H1e, and merges should keep all lines.
- **`info::device()`** is the process's `MTLDevice` singleton, and its first call starts the prewarm. If H1a or H1b brings its own device singleton, the merge should keep one and call `pso::start_prewarm_from_env()` from its first initialisation.
- **`status::error`/`SUCCESS`/`OUT_OF_MEMORY`/`NOT_READY`** are meant for every Metal runtime function (H1a/H1b/H1c). If another item defines the same statics, the symbols clash at link time, and only one definition may survive.
- **X3** replaces `sppark_init`, `dft_init_twiddles` and `batch_coset_dft` in `entry.rs` with its `sys/src/metal/dft.rs`, deleting them from `entry.rs`. **H3** owns the four policy values: change the constants in `entry.rs`. **I4b** sets the fold-metadata geometry there.
- **H1c**: get pipelines with `pso::global()?.get(name)` (name from H2's table), use `Pipeline::{max_total_threads_per_threadgroup, thread_execution_width, static_threadgroup_memory_length}` for the launch checks, and register the kernel-profile writer with `info::set_profile_flush_hook`.
- **H2**: the coverage test should count these 20 symbols as Metal-provided: the 4 statics, 9 runtime functions and 7 entry points.
- **O8**: build archives with unit `sp1` and ship them beside `sp1-gpu-server`, or in `SP1_METAL_ARCHIVE_DIR`.

## PARITY.md rows to add

| Feature | CUDA | Metal (H1d) | Parity item |
|---|---|---|---|
| NVTX ranges (`nvtx_range_start/end`) | NVTX ranges when built with NVTX | no-op (as SYCL) | profiling item in W6 (`os_signpost`), optional |
| `sp1_profile_flush` / `SP1_GPU_KERNEL_PROFILE` | writes the GPU kernel profile | hook, empty until H1c records dispatch timestamps | H1c |
| `cuda_sm_count` | multiprocessor count | GPU core count (32 on M5 Max); grids are `2 × sm_count` | none (semantic equivalent); W6 may tune multipliers |
| `sp1_video_memory_budget` | 0 on CUDA (DXGI only on HIP Windows) | 0 | none |
| `zerocheck_coop_smem_cap` | 96 KB | 32 KB (cooperative zerocheck auto-disabled) | PAR4 (H3 policy) |
| `logup_gkr_device_rounds` | 1 | 0 (host rounds, the SYCL path) | I2c |
| `jagged_fold_metadata_*` geometry | 512 / 256 | 512 / 256 (CUDA values) until the Metal kernel exists | I4b |
| `batch_coset_dft` / `sppark_init` / `dft_init_twiddles` | sppark NTT | placeholder: init no-ops, DFT errors (`X3`) | X3 |
| PSO creation / cold start | CUDA module load (no PSO) | lazy PSO cache, `SP1_METAL_PREWARM`, offline archive with pre-checksum and fail-on-miss | O8 (archives), ZS9 (prewarm at worker start) |

## Files

- `sys/src/metal/status.rs`, `info.rs`, `pso.rs` and `entry.rs` (new).
- `sys/src/metal/mod.rs` (4 mod lines).
- `sys/tests/metal_h1d.rs` (new).
- This note.

No `Cargo.toml`, `build.rs` or `Cargo.lock` change, and no new crate. SHA-256 comes from the existing dependency `sp1-primitives` (`io::sha256_hash`).

## For reviewers

- Target dir `/Users/user/zkminer/deps/sp1-wt-H1d/target` (with the server build). Delete it at merge.
- Rerun: `source ~/zkminer/env.sh; CARGO_TARGET_DIR=$PWD/target ~/zkminer/bin/gpu-run --light -- cargo test -p sp1-gpu-sys --test metal_h1d`.
