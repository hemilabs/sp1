# P1-BUILD: compile spike of `sp1-gpu-server` on aarch64-apple-darwin (stub Metal backend)

Date 2026-11-22. Base `zkminer/metal` @ `c92de66f7` (= `d20bbb645` plus the plan docs). Machine M5 Max, 36 GB, macOS 27.2, rustc/cargo 1.97.1. Paths are relative to `sp1-gpu/crates/` unless they start with `crates/` (SP1 core tree) or are absolute. Line numbers are those of `zkminer/metal` (before the stub).

## Result

| Step | Outcome | Wall time (measured) |
|---|---|---|
| `cargo check -p sp1-gpu-server --keep-going`, fresh target, no Go | **fail**: one build script, `sp1-recursion-gnark-ffi` (`go` not found) | 53.3 s |
| same, Go 1.26.11 on PATH | **pass**: 0 errors in the whole dependency graph | 18.9 s (incremental) |
| control: `cargo check` with `SP1_GPU_BACKEND` unset (existing "none" path, cbindgen still runs) | pass | 4.0 s (incremental) |
| `cargo build -p sp1-gpu-server` (debug) | **link fails**: 193 undefined symbols, all declared in `sys/src/*.rs` | 58.1 s |

Peak RSS of a cargo/rustc step was 1.48 GB (`/usr/bin/time -l`); no proving run was started. memguard was running throughout.

Acceptance (PLAN section 6, W0): "Blocker list mapped to S1-S12 / H items" is met by the table below.

## The stub (not committed)

- Patch: `/Users/user/zkminer/scratch/sp1/W0/P1-BUILD/stub-metal-backend.patch` (9 added lines, `sys/build.rs` only). It is applied, uncommitted, in worktree `/Users/user/zkminer/deps/sp1-wt-P1-BUILD` (branch `sp1metal/P1-BUILD` at `c92de66f7`).
- When `SP1_GPU_BACKEND=metal`, the build script registers and emits `cfg(metal_backend)` and returns before cbindgen, CMake and nvcc run. It builds no kernels and links nothing. It does not touch `sys/src/lib.rs`, so `BACKEND` still reads `"cuda"` (see H0/H3 below).
- The existing code already compiles on macOS without the stub: with no backend detected, the build script runs cbindgen and then returns at `sys/build.rs:361-369`. Compared with that path, the stub only adds the cfg and skips cbindgen.
- Reproduce with `/Users/user/zkminer/scratch/sp1/W0/P1-BUILD/run.sh check|build`.

## Blockers, mapped to plan items

### A. Build-time

| # | Blocker | Where | Maps to |
|---|---|---|---|
| A1 | **The Go toolchain is required, even for `cargo check`.** `sp1-gpu-server` always enables `sp1-prover/native-gnark` (`server/Cargo.toml:17`). gnark-ffi's build script then runs `go build` (cgo) and panics when `go` is missing (`crates/recursion/gnark-ffi/build.rs:69-84`: "Failed to build Go library: ... NotFound"). This machine had no Go: the P0 tarball is gone. For this item I installed the official go1.26.11 darwin-arm64 tarball (sha256 `e3a42e67…cdff57`, verified) into scratch. `go.mod` asks for go 1.24.0. | gnark-ffi `build.rs:69-84` | S11 (Mac uses CPU gnark, which needs native gnark), Z18 (Makefile.mac SP1 targets + Go), V0/H0 build docs |
| A2 | **Deployment-target mismatch.** 36 `ld` warnings: objects were built for macOS 27.2 but the link targets 11.0. They come from C/Go objects in `ring` (21), `sp1-recursion-gnark-ffi` (13, the Go archive), `libmimalloc-sys` (1) and `blake3` (1) (counted in `build2.log`; corrected by the reviewer). The warnings are not fatal. Rust links for 11.0 while `cc`/cgo default to the SDK (27.2). | link step | E14 / H0 (`-mmacosx-version-min=26.0` from `ZKMINER_MACOS_MIN`; set the same minimum for cc/cgo objects); ZS kit packaging |
| A3 | **Linux system libraries.** The CUDA/HIP path links `stdc++`, `dl` and (CUDA) `gomp` (`sys/build.rs:569-572`). The stub returns before this point. H0's Metal branch must not emit these and must link `Metal`/`Foundation` instead. | `sys/build.rs:569-572` | H0 |

`cargo check` raised no compile errors anywhere in the dependency graph. All Linux/x86-only code on the server path is already behind a `cfg` and has a macOS or "other" branch. The blockers that remain are link-time (B) and behaviour at run time (C).

### B. Link-time (`cargo build`): 193 undefined symbols

Every undefined symbol is declared in `sys/src/*.rs`. Nothing outside `sp1-gpu-sys` is missing: gnark's Go archive links against CoreFoundation and Security and resolves. The full lists are `/Users/user/zkminer/scratch/sp1/W0/P1-BUILD/undefined-symbols.txt` and `undefined-by-category.txt`.

| Category | Count | Maps to |
|---|---|---|
| Runtime functions (`sys/src/runtime.rs`) referenced by the debug server link | 32 | H1a (malloc_host/huge, free_host/huge, mem_get_info, release_cached, free_live_blocks, malloc/free_async, mem pool), H1b (stream/event create/destroy/record/sync/query/wait, launch_host_function), H1c (launch_kernel, mem_set_async, memcpy H2D/D2H/D2D async, device_synchronize), H1d (sm_count) |
| **Runtime extern statics**: `CUDA_SUCCESS_CSL`, `CUDA_OUT_OF_MEMORY`, `CUDA_ERROR_NOT_READY_SLOP` (`runtime.rs:10,12,14`) and `DEFAULT_STREAM` (`runtime.rs:111`) | 4 | **H1d/H2: not in the plan's "49 functions + 7 entry points" count.** The Metal runtime must export these 4 data symbols (`#[no_mangle] pub static`), and H2's coverage test must include `extern static`s. |
| `sp1_hip_arena_bytes`, `sp1_hip_arena_scatters`, `sp1_hip_wave64` (`runtime.rs:27,32,40`; part of the 32). They are called on every backend: `prover_components/src/builder.rs:135,341`, `zerocheck/src/prover.rs:1361`, `logup_gkr/src/sumcheck.rs:83`. | (3) | H1d (return 0 on Metal) and H3 (explicit Metal arm) |
| Non-getter entry points: `sppark_init`, `dft_init_twiddles`, `batch_coset_dft`, `zerocheck_coop_smem_cap`, `jagged_fold_metadata_block_dim`, `jagged_fold_metadata_section_size`, `logup_gkr_device_rounds` | 7 | E5: X3 (DFT trio), H3 (values: coop cap 32 KB, device rounds 0), I4b (fold metadata), H1d (symbols) |
| `-> KernelPtr` getters referenced by the server link | 150 | H2 table plus K/X/I items. 150 of the plan's 175 "live" getters are referenced by this binary (debug build); H2 still covers all 175. |

### C. Behaviour at run time on macOS (compiles; wrong or missing behaviour)

| # | Blocker | Where | Maps to |
|---|---|---|---|
| C1 | `start_server` panics off x86_64 ("Unsupported architecture for CUDA server") | `crates/cuda/src/server.rs:3,250-257` | **S1** / V0 |
| C2 | Missing or version-mismatched server: download is refused off Linux, so the client errors and asks for a local install (no panic). The version must equal `SP1_CRATE_VERSION`. | `crates/cuda/src/server.rs:71-74,102-110` | **S2** / V0, Z9 |
| C3 | The server `expect`s `CUDA_VISIBLE_DEVICES`, and the client sets it (`crates/cuda/src/server.rs:54`). It is removed only when `BACKEND != "cuda"`, and with the stub `BACKEND` is `"cuda"`. | `server/src/main.rs:57-67` | **S3** / V0, H3 |
| C4 | `--capabilities` advertises `fd-shared-memory` unconditionally | `server/src/main.rs:23-25` | **S5** / V0 |
| C5 | The native JIT executor exists only on x86_64-linux. On macOS the build script picks the portable executor automatically. The `/proc/<pid>/exe` reads in the runner's monitor (`crates/core/runner/src/native.rs:617,631`) are only compiled with `sp1_use_native_executor` (`runner/src/lib.rs:18-30`), so they are not reached. `sp1-jit` shm has macOS branches (`crates/core/jit/src/shm.rs:93,150,249`; `memory.rs:65-80` uses memfd on Linux and `shm_open` on macOS). | `crates/core/executor/src/build.rs:42-68` | **S6** / V0 (verify only; no change expected) |
| C6 | Host allocator. The large-block cache is Linux-only (`host_alloc/src/lib.rs:35-64`). `host_ram_bytes()` returns 0 on macOS (`:311-314`), so the system allocator is always chosen and `keep_warm` is off (`:118-126`). The pinned host buffers (`cuda_malloc_host`/`_huge`) are undefined symbols (B). | `host_alloc/src/lib.rs:35-64,118-126,311-314`; `runtime.rs` malloc_host | **S8** / H1a, V1′ (shared `MTLBuffer` pinned allocator); host RAM query → PARITY row |
| C7 | gnark-ffi host memory and paths. `host_memory::available()` reads `/proc/meminfo` and the cgroup, so it is `None` on macOS (`crates/recursion/gnark-ffi/src/host_memory.rs:11-17`). That switches off `more_core_workers` and the normalize cache (`builder.rs:62,530`) and changes the wrap/Groth16 decisions (`crates/prover/src/worker/prover/recursion.rs:1180,1434,1673`; `groth16_bn254.rs:162`). Other paths: `/proc/sys/kernel/random/boot_id` gives no host tag (`gpu_cache.rs:356`); `/dev/shm` falls back to the temp dir (`gpu_cache.rs:380-387`); `/run/lock` falls back (`groth16_queue.rs:156-160`); `/proc/self/exe` uses `current_exe()` on macOS (`cpu_helper.rs:314-323`); `oom_score_adj` is a no-op (`subprocess.rs:308-342`); `gpu_device::total_memory` off Linux goes through the `device_caches` runtime that `builder.rs:358-375` registers, i.e. `cuda_mem_get_info`. | gnark-ffi files listed | **S10** / V2 (macOS `host_statistics64`/`sysctl` memory) |
| C8 | Sizing. `gpu_memory_gb()` unwraps `cuda_mem_get_info` (`builder.rs:88-91`) and panics below 16 (`:115`). It feeds the tier threshold (`:117ff`), `trace_buffer_count` (`:98-104`), `separate_recursion_stream` (`:49-55`), `groth16_gpu = gpu_memory_gb() > 20 || cuda_16gb_card` (`:498-500`, true on this Mac) and `shrink_persistent_pk` (`:505`). | `prover_components/src/builder.rs` | **S12** / V1′ (E8, X4) |
| C9 | **`BACKEND` reports `"cuda"` under `cfg(metal_backend)`** (`sys/src/lib.rs:16-22`). Every `== "cuda"` test takes the CUDA arm, for example `builder.rs:52,498`, `server/src/main.rs:65`, `zerocheck/src/prover.rs:1320`. | `sys/src/lib.rs:16-22` | **H0** (cfg lines in `sys/src/lib.rs`: `BACKEND = "metal"`) then **H3** (explicit Metal arm at each site) |
| C10 | Groth16/R1CS hooks already return `None` for any cfg other than HIP/SYCL (`sys/src/lib.rs:28-48,61-77`), so the H0 requirement holds with no change (checked by this compile). The GPU Groth16 *policy* still turns on (C8). | `sys/src/lib.rs` | H0 (no-op), V1′ (`groth16_gpu = false`), **S9** (never enable `groth16-cuda`: `server/Cargo.toml:43` keeps it an opt-in feature) |

Out of scope here: the zk-miner side (S4/S7 do not exist in the integration report; Z2/Z5 `/proc` reaper etc. belong to W4). This item compiled only `sp1-gpu-server` and its dependencies.

## Kept artefacts and cleanup

- Logs: `/Users/user/zkminer/scratch/sp1/W0/P1-BUILD/{check1,check2,check-nobackend,build1,build2}.log`.
- **Go toolchain kept** at `/Users/user/zkminer/scratch/sp1/W0/P1-BUILD/go-toolchain` (259 MB) and its module cache `gopath` (89 MB). Every later server-building item (H0, V0, T3) needs Go for gnark-ffi, and this Mac has no other Go. Use `PATH=$S/go-toolchain/go/bin:$PATH GOPATH=$S/gopath`. Move it to a shared tools location at the W0 gate, or delete it once one exists.
- `CARGO_TARGET_DIR` (`/Users/user/zkminer/scratch/sp1/W0/P1-BUILD/target`, 8.7 GB) deleted at the end of the item.

## Independent review (2026-11-22)

- Checked against the logs: 53.3 s/fail (`check1.log`), 18.9 s/0 errors and the stub warning (`check2.log`), 4.0 s (`check-nobackend.log`), 58.1 s link failure and max RSS 1,482,866,688 bytes (`build1.log`, `/usr/bin/time -l` over the whole cargo invocation), 36 deployment-target warnings (`build2.log`). The 193 symbols split 32/4/7/150 in `undefined-by-category.txt`, and all 150 getters are in the P0 live list `scratch/sp1/P0/critic/getters_live.txt` (175). The patch is 9 added lines and is the only diff in the worktree (`c92de66f7`). The cited lines (`runtime.rs:10,12,14,111`, `sys/src/lib.rs:16-22`, `server/Cargo.toml:17,43`, `crates/cuda/src/server.rs:250-257`, `sys/build.rs:361-369,569-572`) match.
- Corrected: the A2 per-crate split of the 36 warnings. It was 23/15/3; the log gives ring 21, gnark-ffi 13, mimalloc 1, blake3 1.
- Not backed by a log: the 8.7 GB target size (the directory is deleted, so this cannot be re-checked) and the sha256 check of the Go tarball (the tarball is gone; `go version` reports go1.26.11 darwin/arm64). The kept sizes were re-measured: go-toolchain 259M and gopath 89M (`du -sh`), with 209 GiB free.
