# sp1-gpu-server

GPU prover server/daemon implementation.

Provides a server that accepts proving requests and generates proofs using the GPU prover. This enables remote proving workflows and integration with the SP1 SDK.

## Installation

```bash
cargo install --locked --root "$HOME/.sp1" --path sp1-gpu/crates/server/
```

## The server's socket

On Unix, `sp1-cuda` talks to the server over a Unix socket, `/tmp/sp1-cuda-<device>.sock` (or
`/tmp/<name>-<device>.sock` for a server that `SP1_GPU_SERVER_NAME` names). `/tmp` is shared by every
user of the machine, so on every Unix:

- the socket is closed to other users (no group or other permission), and each end refuses a peer
  that runs as another user;
- the server refuses to start where the socket's path already holds another user's file, and says
  so. Another user can still keep the server from starting that way.

To keep the socket out of their reach altogether, set `SP1_GPU_SERVER_SOCKET_DIR` to a directory
only you can write to (the server inherits it from the client that starts it, as it does
`SP1_GPU_SERVER_NAME`). It must be an absolute path, and short enough for
`<directory>/<name>-<device>.sock` to fit the address of a Unix socket (107 bytes on Linux, 103 on
macOS): otherwise the client and the server stop with an error instead of using `/tmp`. Windows uses
a named pipe and does not read the variable.

---

Part of [SP1-GPU](https://github.com/succinctlabs/sp1/tree/dev/sp1-gpu), the GPU-accelerated prover for SP1.

## Apple Metal build (macOS arm64)

The Metal build is the same crate built with `SP1_GPU_BACKEND=metal`, and it is installed as
`sp1-gpu-server-metal`. On an Apple-silicon Mac, `sp1-cuda` looks for that name in `~/.sp1/bin`,
unless `SP1_GPU_SERVER_NAME` names another one. It never downloads a server there: a server that
is missing, or that reports a `--version` other than the SDK's, is an error.

```bash
source sp1-gpu/scripts/metal-env.sh   # with the Metal toolchain and Go 1.24+ on PATH
cargo build --release -p sp1-gpu-server
mkdir -p "$HOME/.sp1/bin"
install -m 755 target/release/sp1-gpu-server "$HOME/.sp1/bin/sp1-gpu-server-metal"
```

On Metal, `CUDA_VISIBLE_DEVICES` is optional and only names the socket. `--capabilities` lists
`backend=metal` and `executor=portable`, and it does not list `fd-shared-memory`. See
`docs/metal-port/notes/V0.md`.
