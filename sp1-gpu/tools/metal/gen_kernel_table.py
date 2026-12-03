#!/usr/bin/env python3
"""Generate, check and audit the Metal getter table of sp1-gpu-sys (PLAN section 3.2, item H2).

Inputs
  * the Rust FFI declarations in ``sp1-gpu/crates/sys/src/*.rs``: every ``extern "C"`` item, with
    the ``#[cfg]`` gates of its module, block and item evaluated for a Metal build of the server
    (``feature = ".."`` against the features Cargo resolves for sp1-gpu-sys in that build; a gate
    on ``debug_assertions`` must not change the ABI);
  * the MSL sources in ``sp1-gpu/crates/sys/metal/**``: each kernel's library name
    (``[[host_name("...")]]`` or the name of a non-template ``kernel void``), its parameter list
    and ``[[max_total_threads_per_threadgroup(N)]]``, the ``struct`` definitions, plus one
    annotation comment per getter kernel (in ``metal/kernels/**/*.metal``):

        // @sp1-kernel <getter name> args=<kind>,<kind>,... [max_tg=<n>] [tg=<bytes>] [simd32]

    ``args`` lists the kernel's parameters in declaration order (the order of CUDA's ``void**``
    array): ptr, u8, u16, u32, i32, u64, i64, f32, bool, felt, ext, or ``bytes:<size>:<align>``
    for a by-value struct (``bytes:<size>:<align>:ptrs`` when it holds device pointers,
    ``bytes:<size>:<align>:ptrs<k>`` when only its first k 8-byte words are pointers, I4a);
    ``args=`` with nothing after it is a kernel without parameters. PLAN 3.3 packs the parameters
    into one struct bound as ``constant P& p [[buffer(0)]]``; the generator requires that shape
    and checks ``args`` against the fields of ``P`` (count, pointer or not, and scalar types it
    recognises). ``max_tg`` is optional: the table takes the kernel's
    ``[[max_total_threads_per_threadgroup(N)]]`` (1024 without one, the template's for a
    ``host_name`` instantiation), and a ``max_tg`` that differs is an error. ``tg`` is the static
    threadgroup memory in bytes (default 0), and ``simd32`` marks a kernel that assumes 32-wide
    simdgroups. The library name of a getter kernel is the getter's name.

    The compat layer's macros (``metal/include/compat.h``, item F3) are read as what they expand
    to: ``SP1_LAUNCH_BOUNDS(N)`` is ``[[max_total_threads_per_threadgroup(N)]]``, and the
    parameter macros ``SP1_KERNEL_INDEX_ARGS``, ``SP1_GRID_INDEX_ARGS`` (K1: the same without the
    SIMD lane and width), ``SP1_FAULT_ARG`` (the fault word at buffer 30, bound by the runtime) and
    ``SP1_SMEM_ARG`` are not parameters of the CUDA argument list.

Output
  ``sp1-gpu/crates/sys/src/metal/kernels/table.rs``: ``KERNELS`` (one ``KernelDesc`` per declared
  getter, sorted by name, the index being the getter's id) and one ``#[no_mangle]`` getter per
  entry. Getters without an MSL kernel are ``KernelStatus::Unported``; launching one panics with
  its name (``kernels.rs``).

Modes
  (default)       write the table.
  --check         fail if the checked-in table differs from what the inputs give (golden test).
  --coverage      audit the C ABI: every ``extern "C"`` item that non-test code on the server path
                  reaches must have a ``#[no_mangle]`` definition of the same kind under
                  ``sys/src/metal/``. Missing symbols that a Wave 1 item still owns are listed and
                  allowed; any other problem fails. With --strict every missing symbol fails (the
                  W1 -> W2 gate). --include-off-path also requires the entry points that only
                  crates off the server path reference (the GPU SNARK crates, W5/W7), and
                  --server-features audits a server build with extra Cargo features (e.g.
                  ``sp1-recursion-gnark-ffi/cuda``, which puts those crates on the path).
  --parity        print the PARITY.md rows of the getters that are not ported.
  --inventory     print every extern item with its kind, usage and Metal status.

"Reached by non-test code" follows P0's ``critic/live_getters.py``: a word-boundary match of the
Rust name in a ``.rs`` file of ``sp1-gpu/crates`` outside ``sys/src`` (or of a crate outside it
that reaches sp1-gpu-sys in the server build), cut at the file's first ``#[cfg(test)] mod``, in a
file that is not under ``tests/``, ``benches/`` or ``perf/``. In addition (P0 counted getters
only) an item is reached when a non-test ``fn`` of ``sys/src`` calls it and that function is
reached the same way (``dft_init_default_stream`` -> ``sppark_init``).

"The server path" is decided per referencing crate by Cargo itself: ``cargo tree --offline -p
sp1-gpu-server -e normal -i sp1-gpu-sys [--features ..]`` lists the crates of the server build
that depend on sp1-gpu-sys through dependencies active in that build (path dependencies outside
``sp1-gpu/crates`` included, optional dependencies whose feature is off excluded). Only those
crates can link a sys symbol. Cargo (``$CARGO`` or ``cargo``) is therefore needed in every mode.
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

TOOL = "sp1-gpu/tools/metal/gen_kernel_table.py"
TABLE_REL = Path("crates/sys/src/metal/kernels/table.rs")

# Metal build cfg: what `#[cfg]` predicates mean for a Metal build of sp1-gpu-sys.
# `debug_assertions` is not in it: a gate on it is evaluated for both profiles (`CfgEnv`), and
# `feature = ".."` is evaluated against the features the server build enables (`ServerBuild`).
METAL_CFG_FLAGS = {"metal_backend": True, "hip_backend": False, "sycl_backend": False,
                   "test": False}
METAL_CFG_VALUES = {"target_os": "macos", "target_arch": "aarch64", "target_family": "unix",
                    "target_vendor": "apple", "target_pointer_width": "64"}

ARG_KINDS = {"ptr", "u8", "u16", "u32", "i32", "u64", "i64", "f32", "bool", "felt", "ext"}
SCALAR_KINDS = {"u8", "u16", "u32", "i32", "u64", "i64", "f32", "bool"}
MAX_THREADGROUP_MEMORY = 32 * 1024
MAX_THREADS_PER_THREADGROUP = 1024

# Expected sizes of the ABI (PLAN sections 1, 3.1 and 3.2; errata E-W0-6). The audit fails when
# the sources stop matching them, so a new or removed extern is noticed and assigned an owner.
# P0 counted 272 declared getters, but 5 of them (`gkr_circuit_transition_koala_bear{,_extension}_kernel`,
# `logup_gkr_poly_koala_bear{,_extension}_kernel`, `gkr_tracegen_kernel`) sit in commented-out
# extern blocks of `sys/src/logup_gkr.rs`; 267 are declared in compiled code.
EXPECTED = {
    # X2 adds the two Metal-only deterministic-grind getters (`sys/src/challenger.rs`,
    # `cfg(metal_backend)`): 269 declared. Live: 175 (T3's test_cut fix made
    # `riscv_add_lookup_counts_kernel` live again), plus the two X2 getters, which
    # sp1-gpu-challenger references: 177. X5 adds four Metal-only transcript-replay getters that
    # only tests launch: 273 declared, live unchanged. W6 O6 adds the Metal-only FRI codeword fold
    # (`sys/src/basefold.rs`, reached through `fri_fold_even_odd_kernel()`): 274 declared, 178
    # live. O6 fix round 1 adds the three query-window kernels (reached through
    # `fri_window_kernels()`): 277 declared, 181 live. W7 O5 adds the Metal-only LogUp-GKR
    # interactions-rounds kernel (`sys/src/logup_gkr.rs`, reached through
    # `logup_gkr_interactions_rounds_kernel()`): 278 declared, 182 live. The rebase onto
    # hemilabs/sp1 02d758e20 (notes/REBASE-02d758e20.md) adds upstream's two factored jagged
    # two-round kernels (ported) and the two wave-uniform `v8` zerocheck kernels (unported; the
    # wave-uniform kernels are off on Metal): 282 declared, 186 live.
    "getters_declared": 282,
    "getters_live": 186,
    "runtime_fns": 49,
    "runtime_statics": 4,
    # W5 B5: B1's GPU R1CS solver (`sys/src/r1cs.rs`: create, solve, destroy) is on the server
    # path since `r1cs_solver_entry_points()` returns it on Metal: 7 + 3 entry points, 45 - 3 off
    # the path.
    "entry_points": 10,
    "off_path_entry_points": 42,
}

# "The server path" is the set of crates that are in the server's normal-dependency graph *and*
# reach `sp1-gpu-sys` through dependencies that are active in that build, as Cargo resolves it
# (`cargo tree -p sp1-gpu-server -e normal -i sp1-gpu-sys`, with the features of the build). Only
# those crates can reference, and so link, a sys symbol. Today the GPU SNARK crates
# (sp1-gpu-groth16, sp1-gpu-plonk) are in the server's graph, through sp1-recursion-gnark-ffi,
# but their `sp1-gpu-sys` dependency is optional behind their `cuda` feature, which the server
# build does not enable: their 45 entry points are off the path. Enabling that feature
# (`--server-features sp1-recursion-gnark-ffi/cuda`) puts them on it.
SERVER_CRATE = "sp1-gpu-server"
SYS_CRATE = "sp1-gpu-sys"

# Who exports each non-getter symbol on Metal (PLAN section 3.1, W1 table and errata E-W0-6/7).
# All of them land in Wave 1. Getters are exported by the generated table itself.
OWNERS = {
    # H1a: allocator, address map, budget.
    **{n: "H1a" for n in (
        "cuda_malloc", "cuda_free", "cuda_mem_get_info", "cuda_release_cached_memory",
        "cuda_free_live_blocks", "cuda_malloc_host", "cuda_malloc_host_huge", "cuda_free_host",
        "cuda_free_host_huge", "cuda_host_register", "cuda_host_unregister", "cuda_malloc_async",
        "cuda_free_async", "cuda_device_get_default_mem_pool", "cuda_device_get_mem_pool",
        "cuda_mem_pool_set_release_threshold", "sp1_video_memory_budget")},
    # H1b: streams, events, host callbacks.
    **{n: "H1b" for n in (
        "cuda_stream_create", "cuda_stream_destroy", "cuda_stream_synchronize",
        "cuda_stream_query", "cuda_stream_wait_event", "cuda_event_create",
        "cuda_event_create_timing", "cuda_event_destroy", "cuda_event_record",
        "cuda_event_synchronize", "cuda_event_query", "cuda_event_elapsed_time",
        "cuda_launch_host_function")},
    # H1c: launch, copies, memset, device sync.
    **{n: "H1c" for n in (
        "cuda_launch_kernel", "cuda_mem_set", "cuda_mem_set_async",
        "cuda_mem_copy_host_to_device", "cuda_mem_copy_device_to_host",
        "cuda_mem_copy_device_to_device",
        "cuda_mem_copy_host_to_device_async", "cuda_mem_copy_device_to_host_async",
        "cuda_mem_copy_device_to_device_async", "cuda_mem_copy_host_to_host_async",
        "cuda_device_synchronize")},
}
# H1d: device info, profiling shims, the extern statics and the symbols of the 7 entry points
# (whose values and bodies come from H3, I4b and X3).
H1D = (
    "cuda_get_device_name", "cuda_sm_count", "nvtx_range_start", "nvtx_range_end",
    "sp1_profile_flush", "sp1_hip_arena_bytes", "sp1_hip_arena_scatters", "sp1_hip_wave64",
    "CUDA_SUCCESS_CSL", "CUDA_OUT_OF_MEMORY", "CUDA_ERROR_NOT_READY_SLOP", "DEFAULT_STREAM")
OWNERS.update({n: "H1d" for n in H1D})
OWNERS.update({n: "H1d (symbol), X3 (body)" for n in
               ("sppark_init", "dft_init_twiddles", "batch_coset_dft")})
OWNERS.update({n: "H1d (symbol), H3 (value)" for n in
               ("zerocheck_coop_smem_cap", "logup_gkr_device_rounds")})
OWNERS.update({n: "H1d (symbol), H3/I4b (value)" for n in
               ("jagged_fold_metadata_block_dim", "jagged_fold_metadata_section_size")})
# W5: B1's GPU R1CS solver, on the server path since B5 armed it (`sys/src/metal/r1cs.rs`).
OWNERS.update({n: "B1 (symbol and body), B5 (armed)" for n in
               ("sp1_r1cs_solver_create", "sp1_r1cs_solver_solve", "sp1_r1cs_solver_destroy")})
# Wave of the owners that must be done at the W1 -> W2 gate (everything above).
W1_OWNERS_PREFIXES = ("H1a", "H1b", "H1c", "H1d")
# Owners of the off-path entry points, by the crate that references them, in wave order: a
# symbol both crates use belongs to the first.
OFF_PATH_OWNERS = {"sp1-gpu-groth16": "W5 (Metal Groth16, B items)",
                   "sp1-gpu-plonk": "W7 (PLONK parity)"}


class GenError(Exception):
    pass


# --------------------------------------------------------------------------------------------
# Rust source handling


def strip_comments(text: str) -> str:
    """Blank out // and /* */ comments (keeping newlines and string literals)."""
    out = []
    i, n = 0, len(text)
    depth = 0
    while i < n:
        c = text[i]
        if depth:
            if text.startswith("/*", i):
                depth += 1
                out.append("  ")
                i += 2
            elif text.startswith("*/", i):
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            depth = 1
            out.append("  ")
            i += 2
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif c == "'" and re.match(r"'(\\.|[^\\'])'", text[i:i + 4]):
            m = re.match(r"'(\\.|[^\\'])'", text[i:i + 4])
            out.append(m.group(0))
            i += len(m.group(0))
        else:
            out.append(c)
            i += 1
    return "".join(out)


def match_close(text: str, start: int, open_c: str, close_c: str) -> int:
    """Index of the bracket closing the one at `start`."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_c:
            depth += 1
        elif text[i] == close_c:
            depth -= 1
            if depth == 0:
                return i
    raise GenError(f"unbalanced {open_c}{close_c} at offset {start}")


ATTR_RE = re.compile(r"#\s*\[")


def leading_attrs(text: str, end: int) -> list[str]:
    """The outer attributes written directly before offset `end` (innermost last)."""
    attrs = []
    j = end
    while True:
        k = j
        while k > 0 and text[k - 1].isspace():
            k -= 1
        if k == 0 or text[k - 1] != "]":
            break
        # find the matching '[' backwards
        depth = 0
        p = k - 1
        while p >= 0:
            if text[p] == "]":
                depth += 1
            elif text[p] == "[":
                depth -= 1
                if depth == 0:
                    break
            p -= 1
        q = p - 1
        while q >= 0 and text[q].isspace():
            q -= 1
        if q < 0 or text[q] != "#":
            break
        attrs.insert(0, text[p + 1:k - 1].strip())
        j = q
    return attrs


@dataclasses.dataclass(frozen=True)
class CfgEnv:
    """The cfg of one Metal build of a crate: its enabled features and the profile."""
    features: frozenset = frozenset()
    debug_assertions: bool = False

    def values(self, expr: str) -> set[bool]:
        """The values of `cfg(expr)` in a debug and in a release build."""
        return {cfg_eval(expr, self.features, d) for d in (False, True)}

    def attrs_enabled(self, attrs: list[str], what: str) -> bool:
        """Whether an item with these attributes is compiled; it must not depend on the profile."""
        on = set()
        for d in (False, True):
            on.add(attrs_enabled(attrs, self.features, d))
        if len(on) != 1:
            raise GenError(f"{what} is compiled only with debug_assertions on or only off; the "
                           f"C ABI must not depend on the profile")
        return on.pop()


def cfg_eval(expr: str, features=frozenset(), debug_assertions: bool = False) -> bool:
    tokens = re.findall(r'[A-Za-z_][A-Za-z0-9_]*|"[^"]*"|[(),=]', expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take(expected=None):
        nonlocal pos
        tok = peek()
        if tok is None or (expected is not None and tok != expected):
            raise GenError(f"cannot parse cfg({expr})")
        pos += 1
        return tok

    def pred() -> bool:
        name = take()
        if name in ("any", "all", "not"):
            take("(")
            vals = []
            while peek() != ")":
                vals.append(pred())
                if peek() == ",":
                    take(",")
            take(")")
            if name == "any":
                return any(vals)
            if name == "all":
                return all(vals)
            if len(vals) != 1:
                raise GenError(f"not() takes one predicate: cfg({expr})")
            return not vals[0]
        if peek() == "=":
            take("=")
            value = take().strip('"')
            if name == "feature":
                return value in features
            if name not in METAL_CFG_VALUES:
                raise GenError(f"unknown cfg key {name!r} in cfg({expr})")
            return METAL_CFG_VALUES[name] == value
        if name == "debug_assertions":
            return debug_assertions
        if name not in METAL_CFG_FLAGS:
            raise GenError(f"unknown cfg flag {name!r} in cfg({expr})")
        return METAL_CFG_FLAGS[name]

    value = pred()
    if pos != len(tokens):
        raise GenError(f"trailing tokens in cfg({expr})")
    return value


def attrs_enabled(attrs: list[str], features=frozenset(), debug_assertions=False) -> bool:
    for a in attrs:
        m = re.fullmatch(r"cfg\s*\((.*)\)", a, re.S)
        if m and not cfg_eval(m.group(1), features, debug_assertions):
            return False
    return True


def attr_link_name(attrs: list[str]) -> str | None:
    for a in attrs:
        m = re.fullmatch(r'link_name\s*=\s*"([^"]+)"', a)
        if m:
            return m.group(1)
    return None


@dataclasses.dataclass
class ExternItem:
    rust_name: str
    symbol: str
    kind: str  # "fn" or "static"
    module: str  # file stem under sys/src
    line: int
    params: str
    ret: str
    public: bool
    enabled: bool  # compiled into a Metal build
    category: str = ""  # getter / runtime_fn / runtime_static / entry_point / off_path_... / other
    usage: str = ""  # live / test / none
    users: tuple[str, ...] = ()  # non-test files that reference it
    user_crates: tuple[str, ...] = ()  # the packages of those files
    server_path: bool = False  # a user crate reaches sp1-gpu-sys in the server build

    @property
    def is_getter(self) -> bool:
        return self.kind == "fn" and not self.params.strip() and self.ret == "KernelPtr"


def enabled_modules(lib_rs: str, env: CfgEnv) -> dict[str, bool]:
    text = strip_comments(lib_rs)
    mods = {}
    for m in re.finditer(r"\b(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", text):
        mods[m.group(1)] = env.attrs_enabled(leading_attrs(text, m.start()),
                                             f"sys/src/lib.rs: mod {m.group(1)}")
    return mods


def parse_extern_items(path: Path, module: str, module_enabled: bool,
                       env: CfgEnv) -> list[ExternItem]:
    raw = path.read_text()
    text = strip_comments(raw)
    items = []
    for m in re.finditer(r'\b(?:unsafe\s+)?extern\s+"C"\s*\{', text):
        block_line = raw.count("\n", 0, m.start()) + 1
        block_enabled = module_enabled and env.attrs_enabled(
            leading_attrs(text, m.start()), f"sys/src/{module}.rs:{block_line}: extern block")
        open_i = m.end() - 1
        close_i = match_close(text, open_i, "{", "}")
        body_start = open_i + 1
        pos = body_start
        while True:
            # next item: optional attrs, optional pub, fn|static
            im = re.compile(
                r"((?:#\s*\[[^\]]*\]\s*)*)(pub(?:\([^)]*\))?\s+)?(?:safe\s+|unsafe\s+)?"
                r"(fn|static)\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)").search(text, pos, close_i)
            if not im:
                break
            attrs = [a.strip() for a in re.findall(r"#\s*\[([^\]]*)\]", im.group(1))]
            kind, name = im.group(3), im.group(4)
            line = raw.count("\n", 0, im.start(3)) + 1
            if kind == "fn":
                p_open = text.index("(", im.end())
                p_close = match_close(text, p_open, "(", ")")
                params = " ".join(text[p_open + 1:p_close].split())
                semi = text.index(";", p_close)
                tail = " ".join(text[p_close + 1:semi].split())
                ret = tail[2:].strip() if tail.startswith("->") else ""
            else:
                semi = text.index(";", im.end())
                params = ""
                ret = " ".join(text[im.end():semi].split()).lstrip(":").strip()
            items.append(ExternItem(
                rust_name=name, symbol=attr_link_name(attrs) or name, kind=kind, module=module,
                line=line, params=params, ret=ret, public=bool(im.group(2)),
                enabled=block_enabled and env.attrs_enabled(
                    attrs, f"sys/src/{module}.rs:{line}: {name}")))
            pos = semi + 1
    return items


def test_cut(text: str) -> str:
    # Only an inline test module (`mod name {`) ends the production part of a file. A
    # `#[cfg(test)] mod name;` declaration (tracegen/src/lib.rs since G0) points at a file of its
    # own and must not hide the rest of this one (T3: it hid a live getter's only caller).
    m = re.search(r"#\[cfg\(test\)\]\s*\n\s*(pub\s+)?mod\s+\w+\s*\{", text)
    return text[:m.start()] if m else text


def is_test_path(rel: str) -> bool:
    return ("/tests/" in rel or "/benches/" in rel or "/perf/" in rel
            or rel.endswith("tests.rs"))


def rust_files(root: Path, skip_nested_packages: bool = False):
    """The .rs files under `root` (not under target/; with `skip_nested_packages`, not in a
    subdirectory that is a package of its own)."""
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "target" and not (
            skip_nested_packages and (Path(d) / x / "Cargo.toml").exists()))
        for f in sorted(files):
            if f.endswith(".rs"):
                yield Path(d) / f


def strip_disabled(text: str, env: CfgEnv) -> str:
    """Blank out each `#[cfg(..)]`-gated statement, block or item that a Metal build drops (in
    every profile: code that only one profile compiles is kept, which can only add users)."""
    out = list(text)
    for m in re.finditer(r"#\s*\[\s*cfg\s*\(", text):
        close = match_close(text, m.end() - 1, "(", ")")
        if True in env.values(text[m.end():close]):
            continue
        end_attr = text.index("]", close)
        k = end_attr + 1
        while k < len(text) and text[k].isspace():
            k += 1
        if k < len(text) and text[k] == "{":
            end = match_close(text, k, "{", "}")
        else:
            depth, end = 0, k
            while end < len(text):
                c = text[end]
                if c in "({[":
                    depth += 1
                elif c in ")}]":
                    if depth == 0:
                        end -= 1
                        break
                    depth -= 1
                    if depth == 0 and c == "}" and text[k:end].lstrip().startswith(
                            ("fn", "pub", "unsafe", "impl", "mod", "extern")):
                        break
                elif c == ";" and depth == 0:
                    break
                end += 1
        for i in range(m.start(), min(end + 1, len(text))):
            if out[i] != "\n":
                out[i] = " "
    return "".join(out)


def sys_wrappers(sys_src: Path, modules: dict[str, bool], env: CfgEnv) -> list[tuple[str, str]]:
    """(name, body) of every non-test `fn` with a body in the enabled sys/src modules."""
    out = []
    for path in sorted(sys_src.glob("*.rs")):
        if not modules.get(path.stem, path.stem == "lib"):
            continue
        text = strip_disabled(test_cut(strip_comments(path.read_text())), env)
        for m in re.finditer(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>{]*>)?\s*\(", text):
            p_close = match_close(text, m.end() - 1, "(", ")")
            k = p_close + 1
            while k < len(text) and text[k] not in "{;":
                k += 1
            if k >= len(text) or text[k] == ";":
                continue
            body_end = match_close(text, k, "{", "}")
            out.append((m.group(1), text[k:body_end + 1]))
    return out


# --------------------------------------------------------------------------------------------
# The server build (which crates can link a sys symbol)


@dataclasses.dataclass
class ServerBuild:
    """What Cargo resolves for `cargo build -p sp1-gpu-server [--features ..]` on this host."""
    features: tuple[str, ...]  # the extra `--features` of the build
    sys_features: frozenset  # the features of sp1-gpu-sys in it
    # The packages of the server's normal-dependency graph that depend on sp1-gpu-sys through
    # active dependencies (including sp1-gpu-sys itself): name -> package directory.
    reachers: dict[str, Path]

    def describe(self) -> str:
        crates = " ".join(sorted(n for n in self.reachers if n != SYS_CRATE))
        feats = ",".join(self.features) or "default"
        return (f"server build (features: {feats}; sp1-gpu-sys features: "
                f"{','.join(sorted(self.sys_features)) or 'none'}): {len(self.reachers) - 1} "
                f"crates reach {SYS_CRATE}: {crates}")


TREE_LINE_RE = re.compile(r"(\S+) v\S+ \(([^)]+)\)\|([^ ]*)(?: \(\*\))?")


def resolve_server_build(repo_gpu: Path, features: tuple[str, ...] = ()) -> ServerBuild:
    """Ask Cargo which packages of the server build depend on sp1-gpu-sys.

    `cargo tree -i` follows only the dependencies that the resolved features activate, so an
    optional `sp1-gpu-sys` dependency behind a feature the build does not enable is not followed,
    and a crate reached through a path dependency outside `sp1-gpu/crates` is."""
    manifest = repo_gpu / "crates/server/Cargo.toml"
    if not manifest.exists():
        raise GenError(f"no {SERVER_CRATE} manifest at {manifest}")
    cargo = os.environ.get("CARGO", "cargo")
    cmd = [cargo, "tree", "--offline", "--manifest-path", str(manifest), "-p", SERVER_CRATE,
           "-e", "normal", "-i", SYS_CRATE, "--prefix", "none", "-f", "{p}|{f}"]
    if features:
        cmd += ["--features", ",".join(features)]
    try:
        proc = subprocess.run(cmd, cwd=repo_gpu, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GenError(f"cannot run {' '.join(cmd)}: {e} (set CARGO)")
    if proc.returncode != 0:
        if "did not match any packages" in proc.stderr:
            # sp1-gpu-sys is not in the build at all: nothing can link a sys symbol.
            return ServerBuild(features, frozenset(), {SYS_CRATE: repo_gpu / "crates/sys"})
        raise GenError(f"{' '.join(cmd)} failed:\n{proc.stderr.strip()}")
    reachers: dict[str, Path] = {}
    sys_features: frozenset = frozenset()
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        m = TREE_LINE_RE.fullmatch(line.strip())
        if not m:
            raise GenError(f"cannot parse cargo tree line {line!r}")
        name, path, feats = m.group(1), Path(m.group(2)), m.group(3)
        reachers[name] = path
        if name == SYS_CRATE:
            sys_features = frozenset(f for f in feats.split(",") if f)
    if SYS_CRATE not in reachers or SERVER_CRATE not in reachers:
        raise GenError(f"unexpected cargo tree output:\n{proc.stdout}")
    return ServerBuild(features, sys_features, reachers)


def package_dirs(crates_root: Path, build: ServerBuild) -> dict[Path, str]:
    """Package directory -> package name, for every manifest under `crates_root` and every crate
    of the server build that reaches sp1-gpu-sys."""
    out = {p.resolve(): n for n, p in build.reachers.items()}
    for manifest in sorted(crates_root.rglob("Cargo.toml")):
        if "target" in manifest.relative_to(crates_root).parts:
            continue
        m = re.search(r'^\s*\[package\][^\[]*?^\s*name\s*=\s*"([^"]+)"', manifest.read_text(),
                      re.M | re.S)
        if m:
            out.setdefault(manifest.parent.resolve(), m.group(1))
    return out


def owning_package(path: Path, dirs: dict[Path, str]) -> str | None:
    for parent in path.resolve().parents:
        if parent in dirs:
            return dirs[parent]
    return None


def classify_usage(items: list[ExternItem], repo_gpu: Path, sys_src: Path,
                   modules: dict[str, bool], build: ServerBuild) -> None:
    crates_root = repo_gpu / "crates"
    repo_root = repo_gpu.parent.resolve()
    sys_src = sys_src.resolve()
    dirs = package_dirs(crates_root, build)
    ident = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    # The files to scan: all of sp1-gpu/crates, plus the crates outside it that reach sys in the
    # server build (none today; e.g. sp1-recursion-gnark-ffi with its `cuda` feature).
    files = [(p, "/" + p.relative_to(crates_root).as_posix()) for p in rust_files(crates_root)]
    for name, pkg_dir in sorted(build.reachers.items()):
        pkg_dir = pkg_dir.resolve()
        if pkg_dir.is_relative_to(crates_root.resolve()):
            continue
        rel_dir = pkg_dir.relative_to(repo_root) if pkg_dir.is_relative_to(repo_root) else pkg_dir
        files += [(p, f"/../../{rel_dir.as_posix()}/{p.relative_to(pkg_dir).as_posix()}")
                  for p in rust_files(pkg_dir, skip_nested_packages=True)]
    prod, test = [], []  # (relative path, package, set of identifiers)
    for path, rel in files:
        if path.resolve().is_relative_to(sys_src):
            continue
        pkg = owning_package(path, dirs)
        t = path.read_text(errors="ignore")
        test.append((rel, pkg, set(ident.findall(t))))
        if not is_test_path(rel):
            prod.append((rel, pkg, set(ident.findall(test_cut(t)))))
    env = CfgEnv(build.sys_features)
    wrappers = [(name, set(ident.findall(body)))
                for name, body in sys_wrappers(sys_src, modules, env)]

    def users_of(name: str, corpus):
        return [(rel, pkg) for rel, pkg, words in corpus if name in words]

    live_cache: dict[str, list[tuple[str, str]]] = {}

    def prod_users(name: str) -> list[tuple[str, str]]:
        if name not in live_cache:
            live_cache[name] = users_of(name, prod)
        return live_cache[name]

    for it in items:
        found = list(prod_users(it.rust_name))
        for wname, words in wrappers:
            if wname != it.rust_name and it.rust_name in words:
                found += [(f"{rel} (via sys {wname})", pkg) for rel, pkg in prod_users(wname)]
        if found:
            it.usage = "live"
            it.users = tuple(sorted({rel for rel, _ in found}))
            it.user_crates = tuple(sorted({pkg or "?" for _, pkg in found}))
            it.server_path = any(pkg in build.reachers for _, pkg in found)
        elif users_of(it.rust_name, test):
            it.usage, it.users = "test", tuple(rel for rel, _ in users_of(it.rust_name, test))
        else:
            it.usage = "none"


def categorize(it: ExternItem) -> str:
    if it.is_getter:
        return "getter"
    if it.module == "runtime":
        return "runtime_static" if it.kind == "static" else "runtime_fn"
    if it.usage != "live":
        return "other"
    return "entry_point" if it.server_path else "off_path_entry_point"


def load_rust(repo_gpu: Path, build: ServerBuild | None = None) -> list[ExternItem]:
    """The extern items of sys/src, classified for `build` (default: the default server build)."""
    if build is None:
        build = resolve_server_build(repo_gpu)
    env = CfgEnv(build.sys_features)
    sys_src = repo_gpu / "crates/sys/src"
    modules = enabled_modules((sys_src / "lib.rs").read_text(), env)
    items = []
    for path in sorted(sys_src.glob("*.rs")):
        if path.stem == "lib":
            continue
        if path.stem not in modules:
            raise GenError(f"{path} is not a module of lib.rs")
        items += parse_extern_items(path, path.stem, modules[path.stem], env)
    seen = {}
    for it in items:
        if it.enabled and it.symbol in seen:
            prev = seen[it.symbol]
            raise GenError(f"symbol {it.symbol} declared twice: {prev.module}.rs:{prev.line} and "
                           f"{it.module}.rs:{it.line}")
        seen[it.symbol] = it
    classify_usage(items, repo_gpu, sys_src, modules, build)
    for it in items:
        it.category = categorize(it)
    return items


# --------------------------------------------------------------------------------------------
# MSL sources


@dataclasses.dataclass
class Annotation:
    name: str
    args: tuple[str, ...]
    max_tg: int | None  # None: take the kernel's [[max_total_threads_per_threadgroup]]
    tg: int
    simd32: bool
    where: str


@dataclasses.dataclass
class KernelSig:
    where: str
    params: str | None  # the parameter list (None: could not be parsed)
    max_tg_attr: int | None  # [[max_total_threads_per_threadgroup(N)]] of the kernel
    template: str | None = None  # for a host_name instantiation: the template's name


@dataclasses.dataclass
class MslSource:
    kernels: dict[str, KernelSig]  # library name -> signature
    annotations: dict[str, Annotation]
    structs: dict[str, list[tuple[str, str]]]  # struct name -> [(file:line, body)]


ANNOT_RE = re.compile(r"//\s*@sp1-kernel\b(.*)$", re.M)
MAX_TG_ATTR_RE = re.compile(r"\[\[\s*max_total_threads_per_threadgroup\s*\(\s*(\d+)\s*\)\s*\]\]"
                            r"|\bSP1_LAUNCH_BOUNDS\s*\(\s*(\d+)\s*\)")
# Kernel parameters from compat.h (F3) that are not CUDA arguments: the index attributes, the
# fault word (buffer 30, bound by the runtime on every dispatch) and the dynamic threadgroup memory.
COMPAT_PARAM_MACROS = {"SP1_KERNEL_INDEX_ARGS", "SP1_GRID_INDEX_ARGS", "SP1_FAULT_ARG",
                       "SP1_SMEM_ARG"}


def max_tg_of(attr: re.Match | None) -> int | None:
    """N of a [[max_total_threads_per_threadgroup(N)]] or SP1_LAUNCH_BOUNDS(N) match."""
    return int(attr.group(1) or attr.group(2)) if attr else None
BYTES_RE = re.compile(r"bytes:(\d+):(\d+)(:ptrs(\d+)?)?")

# MSL scalar spellings -> ArgKind, for the Params-struct check.
MSL_SCALARS = {
    **dict.fromkeys(("uchar", "uint8_t"), "u8"),
    **dict.fromkeys(("ushort", "uint16_t"), "u16"),
    **dict.fromkeys(("uint", "uint32_t", "unsigned"), "u32"),
    **dict.fromkeys(("int", "int32_t"), "i32"),
    **dict.fromkeys(("ulong", "uint64_t", "size_t"), "u64"),
    **dict.fromkeys(("long", "int64_t"), "i64"),
    "float": "f32",
    "bool": "bool",
}
MSL_QUALIFIERS = {"const", "constant", "device", "threadgroup", "thread", "volatile", "struct",
                  "metal"}


def parse_arg_kind(tok: str, where: str) -> str:
    if tok in ARG_KINDS:
        return tok
    m = BYTES_RE.fullmatch(tok)
    if m:
        size, align = int(m.group(1)), int(m.group(2))
        if size == 0 or align not in (1, 2, 4, 8, 16) or size % align:
            raise GenError(f"{where}: bad by-value argument {tok}")
        if m.group(4) is not None:
            # I4a: the first k words are pointers, the rest scalars.
            k = int(m.group(4))
            if k == 0 or align != 8 or 8 * k > size:
                raise GenError(f"{where}: {tok}: ptrs<k> needs k >= 1, alignment 8 and "
                               f"8 * k <= size")
        elif m.group(3) and size % 8:
            raise GenError(f"{where}: {tok} holds pointers but its size is not a multiple of 8")
        return tok
    raise GenError(f"{where}: unknown argument kind {tok!r} (known: {sorted(ARG_KINDS)}, "
                   f"bytes:<size>:<align>[:ptrs[<k>]])")


def parse_annotation(body: str, where: str) -> Annotation:
    toks = body.split()
    if not toks:
        raise GenError(f"{where}: @sp1-kernel needs a getter name")
    name, fields = toks[0], toks[1:]
    args = None
    max_tg, tg, simd32 = None, 0, False
    for f in fields:
        if f.startswith("args="):
            if args is not None:
                raise GenError(f"{where}: args given twice")
            v = f[len("args="):]
            args = tuple(parse_arg_kind(a, where) for a in v.split(",")) if v else ()
        elif f.startswith("max_tg="):
            max_tg = int(f[len("max_tg="):])
        elif f.startswith("tg="):
            tg = int(f[len("tg="):])
        elif f == "simd32":
            simd32 = True
        else:
            raise GenError(f"{where}: unknown @sp1-kernel field {f!r}")
    if args is None:
        raise GenError(f"{where}: @sp1-kernel {name} has no args=")
    if max_tg is not None:
        if not 0 < max_tg <= MAX_THREADS_PER_THREADGROUP:
            raise GenError(f"{where}: max_tg={max_tg} is outside "
                           f"1..={MAX_THREADS_PER_THREADGROUP}")
        if simd32 and max_tg % 32:
            raise GenError(f"{where}: simd32 kernel with max_tg={max_tg}, not a multiple of 32")
    if not 0 <= tg <= MAX_THREADGROUP_MEMORY:
        raise GenError(f"{where}: tg={tg} exceeds the {MAX_THREADGROUP_MEMORY}-byte cap")
    return Annotation(name, args, max_tg, tg, simd32, where)


def split_top(text: str, sep: str) -> list[str]:
    """Split at `sep` outside (), <>, [] and {}."""
    parts, depth, cur = [], 0, []
    for c in text:
        if c in "(<[{":
            depth += 1
        elif c in ")>]}":
            depth -= 1
        if c == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def statement_head(text: str, start: int) -> int:
    """Offset where the declaration containing offset `start` begins."""
    lo = max(0, start - 600)
    head = text[lo:start]
    return lo + max(head.rfind(";"), head.rfind("}")) + 1


def param_list(text: str, open_paren: int) -> str:
    return text[open_paren + 1:match_close(text, open_paren, "(", ")")]


def load_msl(kernels_dir: Path) -> MslSource:
    kernels: dict[str, KernelSig] = {}
    annotations: dict[str, Annotation] = {}
    structs: dict[str, list[tuple[str, str]]] = {}
    template_max_tg: dict[str, int | None] = {}
    root = kernels_dir.parent.parent  # crates/sys
    sources = sorted(p for p in (root / "metal").rglob("*")
                     if p.suffix in (".metal", ".h", ".hpp") and p.is_file())
    for path in sources:
        raw = path.read_text()
        rel = path.relative_to(root).as_posix()
        text = strip_comments(raw)

        def where_of(offset: int) -> str:
            return f"{rel}:{raw.count(chr(10), 0, offset) + 1}"

        for m in re.finditer(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^{;]*)?\{", text):
            body = text[m.end():match_close(text, m.end() - 1, "{", "}")]
            structs.setdefault(m.group(1), []).append((where_of(m.start()), body))
        if not path.resolve().is_relative_to(kernels_dir.resolve()) or path.suffix != ".metal":
            continue
        for m in ANNOT_RE.finditer(raw):
            a = parse_annotation(m.group(1), where_of(m.start()))
            if a.name in annotations:
                raise GenError(f"{a.where}: second @sp1-kernel for {a.name} "
                               f"(first at {annotations[a.name].where})")
            annotations[a.name] = a

        def add(name: str, sig: KernelSig):
            if name in kernels:
                raise GenError(f"{sig.where}: kernel {name} also defined at {kernels[name].where}")
            kernels[name] = sig

        for m in re.finditer(r'\[\[\s*host_name\s*\(\s*"([^"]+)"\s*\)\s*\]\]', text):
            head = statement_head(text, m.start())
            km = re.compile(r"[^;{}]*?\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*"
                            r"(?:<[^(;]*>)?\s*\(").match(text, m.end())
            if km:
                attr = MAX_TG_ATTR_RE.search(text, head, km.end())
                add(m.group(1), KernelSig(where_of(m.start()), param_list(text, km.end() - 1),
                                          max_tg_of(attr), km.group(1)))
            else:
                add(m.group(1), KernelSig(where_of(m.start()), None, None))
        for m in re.finditer(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*(<?)", text):
            if m.group(2) == "<":  # explicit instantiation: named by its host_name
                continue
            head = statement_head(text, m.start())
            attr = MAX_TG_ATTR_RE.search(text, head, m.start())
            max_tg = max_tg_of(attr)
            # A `template <...>` declaration is not a library function by itself.
            if re.search(r"\btemplate\s*<", text[head:m.start()]):
                template_max_tg[m.group(1)] = max_tg
                continue
            if "host_name" in text[head:m.start()]:
                continue
            p_open = text.index("(", m.end() - 1)
            add(m.group(1), KernelSig(where_of(m.start()), param_list(text, p_open), max_tg))
    for sig in kernels.values():
        if sig.max_tg_attr is None and sig.template is not None:
            sig.max_tg_attr = template_max_tg.get(sig.template)
    return MslSource(kernels, annotations, structs)


def struct_fields(body: str) -> list[tuple[str, str]]:
    """(declaration, kind) of each data member: kind is ptr, an ArgKind scalar, array or other."""
    # Member function bodies and nested blocks end a declaration like a ';'.
    flat, i = [], 0
    while i < len(body):
        if body[i] == "{":
            i = match_close(body, i, "{", "}") + 1
            flat.append(";")
        else:
            flat.append(body[i])
            i += 1
    out = []
    for decl in split_top("".join(flat), ";"):
        decl = " ".join(decl.split())
        if "(" in decl or re.match(r"(static|using|typedef|template|friend|public|private|"
                                   r"protected)\b", decl):
            continue
        decl = re.sub(r"\balignas\s*\([^)]*\)", "", decl).strip()
        first, *more = split_top(decl, ",")
        base = re.sub(r"\*|&|\[[^\]]*\]", " ", first).split()
        base = [t.split("::")[-1] for t in base[:-1]]  # the type words, without the name
        base = [t for t in base if t not in MSL_QUALIFIERS]
        base_kind = MSL_SCALARS.get(base[-1], "other") if base else "other"
        if len(base) == 2 and base[0] == "unsigned":
            base_kind = {"char": "u8", "short": "u16", "int": "u32"}.get(base[1], "other")
        for d in [first, *more]:
            if "*" in d:
                out.append((d, "ptr"))
            elif re.search(r"\[[^\]]*\]\s*$", d):
                out.append((d, "array"))
            else:
                out.append((d, base_kind))
    return out


def arg_compatible(kind: str, field: str) -> bool:
    if kind == "ptr" or field == "ptr":
        return kind == field
    if kind in SCALAR_KINDS:
        return field in (kind, "other")
    if kind == "felt":
        return field in ("u32", "other")
    return field in ("other", "array")  # ext, bytes:..


def check_signature(name: str, a: Annotation, sig: KernelSig,
                    structs: dict[str, list[tuple[str, str]]]) -> list[str]:
    """The annotation's `args` against the kernel's parameters (PLAN 3.3: every parameter is a
    field of one `Params` struct bound as `constant P& p [[buffer(0)]]`)."""
    if sig.params is None:
        return [f"{sig.where}: cannot read the parameter list of kernel {name}"]
    buffers = []
    for p in split_top(sig.params, ","):
        if p in COMPAT_PARAM_MACROS:
            continue
        attrs = re.findall(r"\[\[(.*?)\]\]", p)
        bm = [re.search(r"\bbuffer\s*\(\s*(\d+)\s*\)", x) for x in attrs]
        bm = [b for b in bm if b]
        if bm or not attrs:
            buffers.append((int(bm[0].group(1)) if bm else None,
                            re.sub(r"\[\[.*?\]\]", "", p).strip()))
    if not a.args:
        if buffers:
            return [f"{a.where}: args= is empty but kernel {name} ({sig.where}) has "
                    f"{len(buffers)} buffer parameter(s)"]
        return []
    pm = (re.fullmatch(r"constant\s+(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^&]*>)?\s*&\s*"
                       r"[A-Za-z_][A-Za-z0-9_]*", buffers[0][1])
          if len(buffers) == 1 and buffers[0][0] == 0 else None)
    if not pm:
        return [f"{a.where}: kernel {name} ({sig.where}) must take its {len(a.args)} parameters as "
                f"one struct, `constant P& p [[buffer(0)]]` (PLAN 3.3); its buffer parameters are "
                f"{[b for _, b in buffers]}"]
    sname = pm.group(1)
    defs = {body for _, body in structs.get(sname, [])}
    if len(defs) != 1:
        state = "is not defined" if not defs else "is defined more than once differently"
        return [f"{a.where}: parameter struct {sname} of kernel {name} {state} in sys/metal"]
    fields = struct_fields(defs.pop())
    if len(fields) != len(a.args):
        return [f"{a.where}: args= lists {len(a.args)} parameters but struct {sname} of kernel "
                f"{name} has {len(fields)} fields: {[d for d, _ in fields]}"]
    errors = []
    for i, (kind, (decl, fkind)) in enumerate(zip(a.args, fields)):
        base = "bytes" if kind.startswith("bytes:") else kind
        if not arg_compatible(base, fkind):
            errors.append(f"{a.where}: parameter {i} of {name} is `{kind}` in args= but field "
                          f"`{decl}` of struct {sname} is {fkind}")
    return errors


# --------------------------------------------------------------------------------------------
# Table


@dataclasses.dataclass
class Entry:
    item: ExternItem
    ported: bool
    ann: Annotation | None
    max_tg: int = 0  # the kernel's threadgroup limit (ported entries)


def build_entries(items: list[ExternItem], msl: MslSource) -> tuple[list[Entry], list[str]]:
    getters = sorted((it for it in items if it.category == "getter" and it.enabled),
                     key=lambda it: it.symbol)
    names = {g.symbol for g in getters}
    errors = []
    for a in msl.annotations.values():
        if a.name not in names:
            errors.append(f"{a.where}: @sp1-kernel {a.name} names no getter declared in sys/src")
        elif a.name not in msl.kernels:
            errors.append(f"{a.where}: @sp1-kernel {a.name} has no kernel of that name "
                          f"([[host_name]] or kernel void)")
    entries = []
    for g in getters:
        sig = msl.kernels.get(g.symbol)
        ann = msl.annotations.get(g.symbol)
        if sig is not None and ann is None:
            errors.append(f"{sig.where}: kernel {g.symbol} implements a getter but "
                          f"has no // @sp1-kernel annotation")
        if not g.public:
            errors.append(f"sys/src/{g.module}.rs:{g.line}: getter {g.rust_name} is not pub")
        e = Entry(g, sig is not None and ann is not None, ann)
        if e.ported:
            errors += check_signature(g.symbol, ann, sig, msl.structs)
            limit = sig.max_tg_attr or MAX_THREADS_PER_THREADGROUP
            if not 0 < limit <= MAX_THREADS_PER_THREADGROUP:
                errors.append(f"{sig.where}: [[max_total_threads_per_threadgroup({limit})]] is "
                              f"outside 1..={MAX_THREADS_PER_THREADGROUP}")
            if ann.max_tg is not None and ann.max_tg != limit:
                errors.append(f"{ann.where}: max_tg={ann.max_tg} but kernel {g.symbol} has "
                              f"[[max_total_threads_per_threadgroup({limit})]]"
                              + ("" if sig.max_tg_attr else " (none given: the device limit)"))
            if ann.simd32 and limit % 32:
                errors.append(f"{ann.where}: simd32 kernel {g.symbol} with a threadgroup limit of "
                              f"{limit}, not a multiple of 32")
            e.max_tg = limit
        entries.append(e)
    internal = sorted(k for k in msl.kernels if k not in names)
    if errors:
        raise GenError("\n".join(errors))
    return entries, internal


def rust_arg(kind: str) -> str:
    m = BYTES_RE.fullmatch(kind)
    if m and m.group(4) is not None:
        return (f"ArgKind::BytesPtrPrefix {{ size: {m.group(1)}, align: {m.group(2)}, "
                f"ptr_words: {m.group(4)} }}")
    if m:
        return (f"ArgKind::Bytes {{ size: {m.group(1)}, align: {m.group(2)}, "
                f"ptrs: {'true' if m.group(3) else 'false'} }}")
    return "ArgKind::" + {"ptr": "Ptr", "u8": "U8", "u16": "U16", "u32": "U32", "i32": "I32",
                          "u64": "U64", "i64": "I64", "f32": "F32", "bool": "Bool",
                          "felt": "Felt", "ext": "Ext"}[kind]


def render_table(entries: list[Entry], internal: list[str]) -> str:
    n = len(entries)
    ported = sum(e.ported for e in entries)
    live = sum(e.item.usage == "live" for e in entries)
    live_unported = sum(e.item.usage == "live" and not e.ported for e in entries)
    out = [
        f"// @generated by {TOOL}; do not edit. Regenerate with",
        f"// `python3 {TOOL}` and check with `--check`.",
        "//",
        f"// {n} getters declared in sys/src, {live} reached by non-test code; {ported} ported to",
        f"// MSL, {live_unported} live getters still unported.",
    ]
    if internal:
        out.append("// Library kernels that are not getters: " + ", ".join(internal) + ".")
    out += [
        "",
        "use super::{" + ("ArgKind, " if any(e.ported and e.ann.args for e in entries) else "")
        + "KernelDesc, KernelStatus, KernelUsage};",
        "use crate::runtime::KernelPtr;",
        "",
        "/// Number of getters (and of [`KERNELS`] entries).",
        f"pub const KERNEL_COUNT: usize = {n};",
        "",
        "/// One entry per getter, sorted by name; a getter's id is its index.",
        "pub static KERNELS: [KernelDesc; KERNEL_COUNT] = [",
    ]
    for e in entries:
        it = e.item
        usage = {"live": "Live", "test": "TestOnly", "none": "Unreferenced"}[it.usage]
        out.append("    KernelDesc {")
        out.append(f'        name: "{it.symbol}",')
        out.append(f'        module: "{it.module}",')
        out.append(f"        usage: KernelUsage::{usage},")
        if e.ported:
            a = e.ann
            args = ", ".join(rust_arg(k) for k in a.args)
            out.append("        status: KernelStatus::Ported,")
            out.append(f"        args: &[{args}],")
            out.append(f"        max_tg: {e.max_tg},")
            out.append(f"        static_tg_bytes: {a.tg},")
            out.append(f"        simd32: {'true' if a.simd32 else 'false'},")
        else:
            out.append("        status: KernelStatus::Unported,")
            out.append("        args: &[],")
            out.append("        max_tg: 0,")
            out.append("        static_tg_bytes: 0,")
            out.append("        simd32: false,")
        out.append("    },")
    out.append("];")
    out.append("")
    for i, e in enumerate(entries):
        it = e.item
        out.append(f"/// Getter `{it.symbol}` (declared in `sys/src/{it.module}.rs`).")
        out.append("#[no_mangle]")
        out.append(f"pub extern \"C\" fn {it.symbol}() -> KernelPtr {{")
        out.append(f"    super::kernel_ptr({i})")
        out.append("}")
    out.append("")
    out.append("/// Every getter called through its `sys/src` declaration, with the id it should return.")
    out.append("/// The H2 test `metal_kernel_table` checks the pairs; it also makes every declaration link.")
    out.append("pub fn declared_getter_pointers() -> Vec<(usize, KernelPtr)> {")
    out.append("    // SAFETY: on Metal the getters are the functions above; they take nothing and only")
    out.append("    // compute a constant.")
    out.append("    unsafe {")
    out.append("        vec![")
    for i, e in enumerate(entries):
        it = e.item
        out.append(f"            ({i}, crate::{it.module}::{it.rust_name}()),")
    out.append("        ]")
    out.append("    }")
    out.append("}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------
# ABI coverage


def metal_definitions(metal_dir: Path, env: CfgEnv = CfgEnv()) -> dict[str, tuple[str, str]]:
    """symbol -> (kind, file:line) for every #[no_mangle]/#[export_name] item under metal_dir."""
    defs = {}
    root = metal_dir.parent.parent  # crates/sys
    for path in sorted(metal_dir.rglob("*.rs")):
        raw = path.read_text()
        text = strip_comments(raw)
        rel = path.relative_to(root).as_posix()
        for m in re.finditer(
                r"\bpub(?:\([^)]*\))?\s+(?:(?:unsafe\s+)?extern\s+\"C\"\s+fn|static(?:\s+mut)?)"
                r"\s+([A-Za-z_][A-Za-z0-9_]*)", text):
            attrs = leading_attrs(text, m.start())
            line = raw.count(chr(10), 0, m.start()) + 1
            if not env.attrs_enabled(attrs, f"{rel}:{line}: {m.group(1)}"):
                continue
            symbol = None
            for a in attrs:
                if re.fullmatch(r"(?:unsafe\s*\(\s*)?no_mangle\s*\)?", a):
                    symbol = m.group(1)
                em = re.fullmatch(r'(?:unsafe\s*\(\s*)?export_name\s*=\s*"([^"]+)"\s*\)?', a)
                if em:
                    symbol = em.group(1)
            if symbol is None:
                continue
            kind = "fn" if "fn" in m.group(0).split() else "static"
            where = f"{rel}:{line}"
            if symbol in defs:
                raise GenError(f"{where}: {symbol} also defined at {defs[symbol][1]}")
            defs[symbol] = (kind, where)
    return defs


def owner_of(it: ExternItem) -> str | None:
    if it.category == "getter":
        return "H2 (table)"
    if it.category == "off_path_entry_point":
        # The first wave that needs it (OFF_PATH_OWNERS is in wave order); a user crate
        # without an owner leaves the symbol unowned.
        if any(c not in OFF_PATH_OWNERS for c in it.user_crates):
            return None
        return next(o for c, o in OFF_PATH_OWNERS.items() if c in it.user_crates)
    return OWNERS.get(it.symbol)


def coverage(items: list[ExternItem], defs: dict[str, tuple[str, str]], strict: bool,
             include_off_path: bool = False):
    """The C-ABI audit. Returns (report lines, error lines).

    Required: every getter (the table defines all of them), all runtime functions and statics
    (PLAN 3.1 implements the whole runtime ABI), and the entry points that a crate on the server
    path references (a crate that reaches sp1-gpu-sys in the server build). Entry points that
    only crates off that path reference (today the GPU SNARK crates, whose sp1-gpu-sys dependency
    is behind their `cuda` feature) are listed with the wave that owns them and are required only
    with `include_off_path`. Missing symbols fail when `strict` is set or when nobody owns them.
    """
    lines, errors = [], []
    enabled = [it for it in items if it.enabled]
    counts = {key: 0 for key in EXPECTED}
    for it in enabled:
        if it.category == "getter":
            counts["getters_declared"] += 1
            counts["getters_live"] += it.usage == "live"
        elif it.category == "runtime_fn":
            counts["runtime_fns"] += 1
        elif it.category == "runtime_static":
            counts["runtime_statics"] += 1
        elif it.category == "entry_point":
            counts["entry_points"] += 1
        elif it.category == "off_path_entry_point":
            counts["off_path_entry_points"] += 1
    for key, want in EXPECTED.items():
        got = counts[key]
        lines.append(f"{key}: {got} (expected {want})")
        if got != want:
            errors.append(f"{key} is {got}, expected {want}: a sys/src extern was added or "
                          f"removed, or the server build reaches sys from other crates; update "
                          f"EXPECTED and OWNERS in {TOOL} (and the PLAN)")
    declared = {it.symbol: it for it in items}
    for name in sorted(OWNERS):
        if name not in declared or not declared[name].enabled:
            errors.append(f"OWNERS names {name}, which no enabled sys/src extern declares")
    required_cats = {"getter", "runtime_fn", "runtime_static", "entry_point"}
    if include_off_path:
        required_cats.add("off_path_entry_point")
    required = [it for it in enabled if it.category in required_cats]
    deferred = [it for it in enabled
                if it.category == "off_path_entry_point" and not include_off_path]
    missing = []
    for it in sorted(required, key=lambda it: (it.category, it.symbol)):
        d = defs.get(it.symbol)
        if d is None:
            missing.append(it)
        elif d[0] != it.kind:
            errors.append(f"{it.symbol}: declared as {it.kind} in sys/src/{it.module}.rs:"
                          f"{it.line} but defined as {d[0]} at {d[1]}")
    for sym, (kind, where) in sorted(defs.items()):
        if sym not in declared:
            errors.append(f"{where}: {sym} is exported by the Metal backend but no sys/src "
                          f"extern declares it")
        elif not declared[sym].enabled:
            errors.append(f"{where}: {sym} is exported but its declaration is cfg'd out on Metal")
    by_owner: dict[str, list[str]] = {}
    for it in missing:
        owner = owner_of(it)
        if owner is None:
            errors.append(f"{it.symbol} ({it.category}, sys/src/{it.module}.rs:{it.line}) has "
                          f"no Metal definition and no owner in {TOOL} OWNERS")
            continue
        by_owner.setdefault(owner, []).append(it.symbol)
    covered = len(required) - len(missing)
    lines.append(f"required symbols: {len(required)}; defined under sys/src/metal: {covered}; "
                 f"missing: {len(missing)}")
    for owner, syms in sorted(by_owner.items()):
        lines.append(f"  missing, owned by {owner} ({len(syms)}): {' '.join(syms)}")
        if owner == "H2 (table)":
            errors.append(f"getters missing from the table: {' '.join(syms)}")
        elif strict:
            errors.append(f"{len(syms)} symbols owned by {owner} are not exported yet")
    if deferred:
        groups: dict[str, list[str]] = {}
        for it in sorted(deferred, key=lambda it: it.symbol):
            state = "defined" if it.symbol in defs else "missing"
            owner = owner_of(it)
            if owner is None:
                errors.append(f"{it.symbol} (sys/src/{it.module}.rs:{it.line}) is referenced off "
                              f"the server path by {' '.join(it.user_crates)}, which have no "
                              f"owner in {TOOL} OFF_PATH_OWNERS")
            groups.setdefault(f"{owner}, {state}", []).append(it.symbol)
        for key, syms in sorted(groups.items()):
            lines.append(f"  deferred, off the server path ({key}, {len(syms)}): "
                         f"{' '.join(syms)}")
    off = [it for it in enabled if it.category == "other"]
    if off:
        lines.append(f"  not required (no non-test user, {len(off)}): "
                     f"{' '.join(sorted(i.symbol for i in off))}")
    return lines, errors


# --------------------------------------------------------------------------------------------


def repo_gpu_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=None,
                    help="the sp1-gpu directory (default: the one containing this tool)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--coverage", action="store_true")
    mode.add_argument("--parity", action="store_true")
    mode.add_argument("--inventory", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="with --coverage: fail on any missing required symbol (W1 -> W2 gate)")
    ap.add_argument("--include-off-path", action="store_true",
                    help="with --coverage: also require the entry points that only crates off the "
                         "server path reference (the GPU SNARK crates: W5/W7)")
    ap.add_argument("--server-features", default="",
                    help="comma-separated `--features` of the server build to audit (default: "
                         "none), e.g. sp1-recursion-gnark-ffi/cuda")
    args = ap.parse_args(argv)
    root = (args.root or repo_gpu_dir()).resolve()
    try:
        build = resolve_server_build(
            root, tuple(f for f in args.server_features.split(",") if f))
        items = load_rust(root, build)
        if args.coverage:
            defs = metal_definitions(root / "crates/sys/src/metal", CfgEnv(build.sys_features))
            lines, errors = coverage(items, defs, args.strict, args.include_off_path)
            lines.insert(0, build.describe())
            print("\n".join(lines))
            if errors:
                print("\nFAIL:\n  " + "\n  ".join(errors), file=sys.stderr)
                return 1
            print("OK" + (" (strict)" if args.strict else ""))
            return 0
        if args.inventory:
            for it in sorted(items, key=lambda it: (it.category, it.symbol)):
                state = "" if it.enabled else " (cfg'd out on Metal)"
                print(f"{it.category:20} {it.usage:5} {it.kind:6} {it.symbol} "
                      f"[{it.module}.rs:{it.line}]{state}")
            return 0
        msl = load_msl(root / "crates/sys/metal/kernels")
        entries, internal = build_entries(items, msl)
        if args.parity:
            print("| Getter | Declared in | Usage | Metal status | Parity item |")
            print("|---|---|---|---|---|")
            for e in entries:
                if not e.ported:
                    usage = {"live": "live", "test": "test only", "none": "unreferenced"}
                    print(f"| `{e.item.symbol}` | `sys/src/{e.item.module}.rs` | "
                          f"{usage[e.item.usage]} | Unported | "
                          f"{'kernel item (W1/W2)' if e.item.usage == 'live' else 'PAR13'} |")
            return 0
        table = render_table(entries, internal)
        target = root / TABLE_REL
        if args.check:
            current = target.read_text() if target.exists() else ""
            if current != table:
                diff = difflib.unified_diff(current.splitlines(), table.splitlines(),
                                            str(target), "generated", lineterm="", n=1)
                sys.stderr.write("\n".join(list(diff)[:80]) + "\n")
                print(f"{target} is stale: run python3 {TOOL}", file=sys.stderr)
                return 1
            print(f"{target.relative_to(root)} is current ({len(entries)} getters)")
            return 0
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(table)
        print(f"wrote {target.relative_to(root)} ({len(entries)} getters, "
              f"{sum(e.ported for e in entries)} ported)")
        return 0
    except GenError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
