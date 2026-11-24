# SEC1: security review of the Metal port (Wave 3)

Scope (PLAN §6 W3 row): the unsafe C ABI with interval-map pointer resolution (out-of-range and stale
pointers); GPU out-of-bounds writes landing in shared buffers the host also reads; `/tmp/<name>-<id>.sock`
permissions; the unsigned binary and quarantine; fault-word handling (no fault silently ignored);
residency-set lifetime (use after release).

Branch `sp1metal/SEC1`, worktree `deps/sp1-wt-SEC1`, from `zkminer/metal` at `05dee0086` (V5 merged).
Scratch and logs: `/Users/user/zkminer/scratch/sp1/W3/SEC1/` (`env.sh` holds the setup). M5 Max, 36 GB,
macOS 27.2, release builds, memguard running, GPU tests under `gpu-run --light` (the server E2E under
exclusive `gpu-run`). V8 ran its benchmarks at the same time, so nothing here is timed.

**Threat model used.** zk-miner proves guest programs that come from the network, so guest code and its
inputs are untrusted. The prover's own host code (executor, tracegen, shard shapes) is trusted. Other local
user accounts on the same Mac are untrusted: macOS Macs are often shared, and `/private/tmp` is shared by
every user. Anything that can set the prover's environment or write its home directory is already the user
and out of scope.

## Result

Six findings in scope; four are fixed on this branch with tests (each fix has a positive control that fails
without it), two are written up for their owners. Plus informational items. **No blocker. Two majors, both
fixed.**

| # | Severity | Finding | State |
|---|---|---|---|
| S1 | **Major** (local, cross-user) | The final-wrap queue's lock files live in `/private/tmp` on macOS (V2/S10). macOS lets any user hard-link a file they do not own (measured: an unprivileged hard link to a root-owned file on the Data volume succeeds; `/private/tmp` and `/Users` are one volume). A slot file planted as a hard link to a file of the prover's user is opened (it is not a symlink, so `O_NOFOLLOW` does not help), then **truncated and overwritten** with `pid N since T` by `record_holder` and `set_len(0)` on release. Home directories are `drwxr-x---` group `staff`, so another standard account can reach e.g. `~/.zshrc`. | **Fixed**: `host_lock::open` refuses a lock file that is not a regular file with exactly one name (macOS only); the queue then runs unqueued, as for any unusable queue dir |
| S2 | **Major** (local, cross-user) | `/tmp/<name>-<id>.sock`: the client connects to whatever listens there. Another user who binds the path first (e.g. after a reboot) cannot be replaced by the server (sticky `/tmp`), and the client's first connect attempt reaches that user's listener, which then receives the ELF and the **stdin of the job** and can answer with any bincode `Response` (a forged proof is caught by the worker's verify, the job is lost). The server accepted any peer the socket mode allowed (0755 from umask 022 blocks connects on macOS; umask 002 would let group `staff` in). | **Fixed** (macOS arm64 only): the client and the server check the peer's uid with `getpeereid` (`peer_cred`) and refuse another user; the server refuses to bind over a path another user owns, with a message naming it, and makes the socket 0600 |
| S3 | **Medium** (memory safety after a device failure) | Residency-set lifetime: the allocator releases a buffer after `synchronize_all`, but once the device has failed (a failed command buffer or a kernel's fault word) `drain_gpu`/`wait_value`/`wait_for_orphans` give up at once, while command buffers of other streams may still be executing. A real release then (eviction, `release_cached`, `free_live_blocks`, `cudaFreeHost`, Destroy) drops the buffer and removes it from the residency set while kernels still write through its GPU address; Metal may map those addresses to the next allocation, including pinned buffers the host reads. Shown by the test below: without the fix, 262,144 bytes were released while the kernel was still running. | **Fixed**: after a device failure, buffers due for release are kept (allocated, resident) for the rest of the process (`alloc::quarantined_bytes`); the failure is sticky, so the process does no more GPU work |
| S4 | Minor (usability that pushes users to unsafe workarounds) | Unsigned binary and quarantine: the server is ad-hoc linker-signed; with `com.apple.quarantine` set, macOS SIGKILLs it before it prints anything (measured: exit 137, no output). The client then reported "version \"\" (signal: 9)" and told the user to rebuild. | **Fixed**: `check_installed_server` names the quarantine and the `xattr -d` command for a file the user built or installed themselves; nothing strips the attribute automatically |
| S5 | Minor | Fault-word window: `check_faults` reads only pages of command buffers whose status is `Completed`/`Error`. A host wait settles only its own stream's command buffers, so a fault in another stream's command buffer that has signaled its event but not yet reported completion is not seen at that wait. It becomes the sticky error at the next runtime call, so it is not lost, but the request in flight can finish first. The server sends a proof without a device-wide check. Impact is low: the worker verifies every proof before it submits it. | **Hand-off** (H1c / V7): before `Response::Proof`, settle every stream and call `check_faults` (or `cuda_device_synchronize`) once; cost one host wait per proof |
| S6 | Medium (availability) | A device failure is sticky for the process (as a CUDA context). The server keeps running and answers every later request with an error; it never exits. A worker that keeps one server per job sequence keeps losing claims until something restarts it. | **Hand-off** (ZS9 / ZS2): exit the server with a distinct code on a sticky device error, or have the worker restart it on the first `InternalError` that carries `sp1-gpu (Metal)` |

### What was checked and found sound (verified by reading and by tests)

- **Interval map and the copy ABI** (`addr.rs`, `copy.rs`). Every copy and fill resolves each end and checks
  `count <= remaining_capacity` before encoding; there is no `ptr + count` addition that could wrap. Freed
  blocks leave the map at once (a cached block does not resolve). Interior, double, cross-kind (device vs
  pinned vs registered) frees are errors. `cuda_host_register` rejects ranges that wrap the address space
  (`checked_add`). New tests `metal_sec1_pointers` (3/3): stale pointers after `cudaFree` fail every copy
  and fill with "not device memory"; counts `cap+1`, `usize::MAX`, `usize::MAX-8`, `2^62` all fail with
  "run past the end" (D2D, D2H, memset); a pointer near `u64::MAX` fails; registration of a wrapping range
  fails.
- **ABA on reuse.** A stale pointer to a block that was freed and **reallocated** resolves to the new block.
  This is the same contract as CUDA's caching allocator (use after free is the caller's bug); recorded, not
  a Metal deviation.
- **Two address namespaces.** A device end that is not a GPU address is tried as a CPU address (pinned memory
  is a valid device pointer on CUDA). Measured here, GPU addresses start at `0x10000018000` and pinned CPU
  addresses at `0x1011ad000`, and no device pointer resolved as a host pointer or vice versa (test
  `gpu_and_cpu_addresses_do_not_overlap`). That the two ranges stay disjoint is **assumed**, not
  guaranteed by Metal: a stale GPU address that equalled a mapped CPU address would be read as that host
  memory. Informational; a stricter `device_end` (host fallback only for `Host`/`Registered` regions) would
  narrow it, owner H1a/H1c.
- **Release-mode launches do not resolve pointers** (H1c's documented deviation from PLAN 3.3): a stale or
  wild pointer packed into a kernel's `Params` is dispatched as is. On Metal such writes are not dropped and
  land in other live allocations without any error, even under shader validation (H1b's probe, PARITY
  "Out-of-bounds device writes"). Mitigations in place: `SP1_METAL_DEBUG=1` checks every packed pointer
  (G-VAL ran clean at the W2 and W3 gates); data-dependent indices are clamped with `FAULT_INDEX`
  (`clamp_index`) where CUDA asserted or read out of bounds (zerocheck interpreter registers, pad/adj, the
  stacking byte histogram). The only guest-controlled values used as indices on the GPU are the histogram's
  byte values, which are clamped. Other indices (column/row tables, query indices) come from the prover's
  own shapes and the Fiat-Shamir sampler, as on CUDA. No out-of-bounds write is known; none is reachable from
  guest data by this reading. Not every one of the 13.7k MSL lines was read for this item; the reading
  covered every kernel that indexes with a value loaded from device memory (`jagged_mle`, `jagged_sumcheck`,
  `jagged_fold_metadata`, `jagged_stacking`, `logup_gkr`, `poseidon2_kb`/`_bn254` query paths).
- **Fault words.** Every launch binds its own word; pages are checked at every host wait and when a command
  buffer takes a new page; a non-zero word becomes the sticky error naming the kernel. No production path
  discards it: `clear_device_error`, `fail_next_command_buffer`, `inject_buffer_failures` and
  `remove_behind_the_layers_back` are referenced only from `sys/tests` (grep over `sp1-gpu/crates`). Pages of
  command buffers abandoned after an error are skipped on purpose (an error is already set). Remaining gap:
  S5.
- **Residency set.** Membership is keyed by the `MTLBuffer` object; a buffer leaves the set before it is
  dropped and the removal is committed while the allocator still holds it (H1e). Fault pages and staging
  buffers are bound to their command buffers (retained by Metal). Remaining gap was S3 (fixed).
- **Other C ABI handles.** Stream and event handles are `Arc` raw pointers trusted as live (`stream_from_handle`);
  a destroyed handle is undefined behaviour, as on CUDA. `cuda_launch_kernel` validates the kernel id
  against the getter table and panics (abort across `extern "C"`) for unknown or unported kernels; the
  argument count is the caller's contract, as on CUDA.
- **Binary.** `sp1-gpu-server` (built here) is `adhoc,linker-signed`, `codesign --verify --strict` passes,
  `spctl` rejects it (expected for unsigned). It links only system frameworks and `/usr/lib` libraries (no
  `@rpath`), so there is no dylib hijack path. It is started only from `~/.sp1/bin` (V0), never downloaded
  on macOS. Any post-link change (strip, `install_name_tool`) invalidates the ad-hoc signature and the
  kernel kills the binary at exec: the kit must re-sign ad hoc after such steps (hand-off ZS6).
  `SP1_GPU_SERVER_NAME` is joined into the binary and socket paths unchecked; the environment is trusted.

### Informational, not fixed

- **Linux has S2 upstream.** The `/tmp` socket path and the unchecked peer are upstream SP1 behaviour on
  Linux; the fix here is gated to macOS arm64 (fork rule). Report upstream if the owner wants.
- **Request size.** Both ends allocate `vec![0; len]` from a peer-supplied `u32` (up to 4 GiB). With S2's
  peer check only a process of the same user can send it.
- **Final-wrap queue DoS.** Another user can hold a slot's `flock` indefinitely on a shared Mac (the queue is
  host-wide by design, V2). Multi-user hosts should set `SP1_GROTH16_QUEUE_DIR` to a private directory
  (hand-off ZS8 docs).

## Changes (all gated to macOS, or to the Metal backend)

| File | Change | Gate |
|---|---|---|
| `crates/recursion/gnark-ffi/src/host_lock.rs` | `refuse_linked` after both opens in `open`: regular file with `nlink == 1`, else `PermissionDenied` | `target_os = "macos"` |
| `crates/cuda/src/transport.rs` | `same_user` module (`geteuid` via `extern "C"`, `peer_cred`); `connect` checks the server; `Listener::bind` refuses another user's file at the path and sets 0600; `accept` drops other-uid peers | `macos` + `aarch64` |
| `crates/cuda/src/server.rs` | `is_quarantined` (`getxattr` via `extern "C"`); clear error in `check_installed_server` | `macos` + `aarch64` (V0's block) |
| `sp1-gpu/crates/sys/src/metal/alloc.rs` | `StreamOrder::may_still_run` (default `false`), `QUARANTINE`, `quarantined_bytes`; `release_buffers` keeps buffers when it is true | Metal backend module |
| `sp1-gpu/crates/sys/src/metal/stream.rs` | `AllocOrder::may_still_run` = a device error is set | Metal backend module |

No new crate (two libSystem symbols declared with `extern "C"`). No clippy `allow`. **Shared files:** none
of `sys/build.rs`, `sys/src/metal/mod.rs`, the kernel table or any `Cargo.toml` is touched. `PARITY.md` is
not edited; rows to append at the merge are below. `alloc.rs`/`stream.rs` are H1a/H1b's files: the edits are
additive (one default trait method, one override, one early return).

## Tests and gates

| Gate | Command / evidence | Result |
|---|---|---|
| S3 test | `gpu-run --light cargo test --release -p sp1-gpu-sys --test metal_sec1_release` (`sys-release-fixed.log`, `sys-sec1-final.log`) | 1/1 pass (5.6 s): a 100M-iteration kernel still running on one stream, another stream fails, `cudaFree` + `release_cached` keep 262,144 bytes resident, the kernel then completes into the kept block |
| S3 repeat | the `metal_sec1_release` binary 5× (`sys-release-5x.log`) | 5/5 pass |
| S3 positive control | `may_still_run` forced to `false` (`sys-release-control.log`) | **fails**: "released 262144 bytes while GPU work may still run (quarantined 0)" |
| Pointer ABI tests | `--test metal_sec1_pointers` | 3/3 pass |
| S1 test | `cargo test --release -p sp1-recursion-gnark-ffi --features native --lib -- host_lock groth16_queue` (`gnark-ffi-tests.log`) | 14/14 pass, including `a_hard_link_in_place_of_a_lock_file_is_refused` |
| S1 positive control | `refuse_linked` removed, the queue taken through the planted link (`gnark-ffi-control2.log`) | **fails**: the linked "victim" file was truncated to 0 bytes (`left: []`) |
| S2/S4 tests | `cargo test --release -p sp1-cuda --lib` (`sp1-cuda-lib-2.log`) | 6/6 pass: uid decision, existing-file owner check (`/private/etc/hosts`, root's, refused), socket mode 0600 and a same-user round trip, quarantined Mach-O reported as quarantined and the attribute left in place |
| S4 measurement | quarantined copy of the server, `--version` | exit 137, no output; 0 / `6.8.1` after `xattr -d` |
| Server E2E through the changed transport | exclusive `gpu-run`, `cargo test --release -p sp1-cuda --test metal_server -- --ignored metal_server_proves_core metal_server_named_by_env` with the server built on this branch (`metal-server-e2e.log`) | 2/2 pass: core proofs verify through the peer-checked 0600 socket (device 0 and the `SP1_GPU_SERVER_NAME` socket) |
| G-REG, sys suites (Metal) | `gpu-run --light`, `metal_stream` 38, `metal_stream_fault` 1, `metal_residency` 10, `metal_residency_heap` 8, `metal_launch` 26, `metal_alloc_live_blocks` 1, `metal_policy_arms` 2, `metal_kernel_table` 11 (`sys-regression.log`); `metal_alloc` 20 (`sys-metal-alloc.log`, run after V8 released the GPU lock) | all pass |
| `SP1_GPU_BACKEND=none` | `cargo check -p sp1-gpu-sys --lib --tests` (`check-none.log`) | pass |
| Linux cross check | `cargo +1.97.1 check --target x86_64-unknown-linux-gnu`: `sp1-recursion-gnark-ffi --lib --tests` pass, `sp1-gpu-sys --lib` pass; `sp1-cuda` stops in `ring`'s C build script and gnark-ffi `--features native` in its Go/C build script (no cross toolchain here; same as V0/V2). Every change in those crates is under a macOS `cfg`, so the Linux code is unchanged by construction (`check-linux.log`) | pass / not checkable here, C1 covers |
| clippy | `--release --no-deps --all-targets -D warnings`: `sp1-cuda` clean, `sp1-gpu-sys` clean; gnark-ffi `--features native --lib --tests`: only the 7 pre-existing warnings V2 listed, none in `host_lock.rs` (`clippy2.log`, `clippy-sys.log`) | pass |
| fmt | `cargo +1.97.1 fmt` on `sp1-cuda`, `sp1-recursion-gnark-ffi`, `sp1-gpu-sys` | clean |
| G-MEM / G-PERF / T2′ | not applicable: no kernel or prover-path change; the S3 change runs only after a device failure, the socket check is one `getpeereid` per connection | — |

## PARITY rows to append (§2)

| Feature | CUDA | Metal | Parity item |
|---|---|---|---|
| Socket peer (SEC1) | any peer the socket mode allows; client connects to whatever listens at `/tmp/<name>-<id>.sock` | macOS arm64: both ends require the peer's uid to be this user (`getpeereid`), socket 0600, bind refuses another user's file at the path | none (stricter; Linux unchanged upstream) |
| Final-wrap slot lock files (SEC1) | any regular file at the slot path (Linux `protected_hardlinks` covers hard links) | macOS: a slot file must be a regular file with one name, else the queue is unusable and the wrap runs unqueued | none (stricter) |
| Release after a device failure (SEC1) | `cudaFree` after a sticky error returns the error; the context is unusable | buffers due for release are kept allocated and resident for the rest of the process (`alloc::quarantined_bytes`) | none |
| Quarantined server binary (SEC1) | n/a (Linux) | the client names the quarantine and the `xattr -d` command; nothing strips it | none |

## Hand-offs

- **H1c / V7:** S5, one device-wide fault check before the server sends a proof.
- **ZS9 / ZS2:** S6, restart or exit the server after a sticky device error.
- **ZS6:** re-sign ad hoc after any post-link step; document quarantine removal for self-built kits
  (never automatic).
- **ZS8:** docs for shared Macs: `SP1_GROTH16_QUEUE_DIR` to a private directory; the socket now refuses
  other users.
- **H1a/H1c (optional):** narrow `device_end`'s host fallback to `Host`/`Registered` regions.
- **Upstream (owner's call):** S2 also exists on Linux.

## Open

- None blocking. S5 and S6 are hand-offs with owners (above). Reviewer rounds (G-REV) have not run on this
  branch.
