#!/usr/bin/env python3
"""Generate, check and audit the Metal getter table of sp1-gpu-sys (PLAN section 3.2, item H2).

Inputs
  * the Rust FFI declarations in ``sp1-gpu/crates/sys/src/*.rs``: every ``extern "C"`` item, with
    the ``#[cfg]`` gates of its module, block and item evaluated for a Metal build;
  * the MSL sources in ``sp1-gpu/crates/sys/metal/kernels/**/*.metal``: each kernel's library name
    (``[[host_name("...")]]`` or the name of a non-template ``kernel void``), plus one annotation
    comment per getter kernel:

        // @sp1-kernel <getter name> args=<kind>,<kind>,... [max_tg=<n>] [tg=<bytes>] [simd32]

    ``args`` lists the kernel's parameters in declaration order (the order of CUDA's ``void**``
    array): ptr, u8, u16, u32, i32, u64, i64, f32, bool, felt, ext, or ``bytes:<size>:<align>``
    for a by-value struct; ``args=`` with nothing after it is a kernel without parameters.
    ``max_tg`` is the kernel's ``[[max_total_threads_per_threadgroup]]`` (default 1024), ``tg`` its
    static threadgroup memory in bytes (default 0), and ``simd32`` marks a kernel that assumes
    32-wide simdgroups. The library name of a getter kernel is the getter's name.

Output
  ``sp1-gpu/crates/sys/src/metal/kernels/table.rs``: ``KERNELS`` (one ``KernelDesc`` per declared
  getter, sorted by name, the index being the getter's id) and one ``#[no_mangle]`` getter per
  entry. Getters without an MSL kernel are ``KernelStatus::Unported``; launching one panics with
  its name (``kernels.rs``).

Modes
  (default)       write the table.
  --check         fail if the checked-in table differs from what the inputs give (golden test).
  --coverage      audit the C ABI: every ``extern "C"`` item that non-test code reaches must have a
                  ``#[no_mangle]`` definition of the same kind under ``sys/src/metal/``. Missing
                  symbols that a Wave 1 item still owns are listed and allowed; any other problem
                  fails. With --strict every missing symbol fails (the W1 -> W2 gate).
  --parity        print the PARITY.md rows of the getters that are not ported.
  --inventory     print every extern item with its kind, usage and Metal status.

"Reached by non-test code" follows P0's ``critic/live_getters.py``: a word-boundary match of the
Rust name in a ``.rs`` file of ``sp1-gpu/crates`` outside ``sys/src``, cut at the file's first
``#[cfg(test)] mod``, in a file that is not under ``tests/``, ``benches/`` or ``perf/``. In
addition (P0 counted getters only) an item is reached when a non-test ``fn`` of ``sys/src`` calls
it and that function is reached the same way (``dft_init_default_stream`` -> ``sppark_init``).
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import os
import re
import sys
from pathlib import Path

TOOL = "sp1-gpu/tools/metal/gen_kernel_table.py"
TABLE_REL = Path("crates/sys/src/metal/kernels/table.rs")

# Metal build cfg: what `#[cfg]` predicates mean for a Metal build of sp1-gpu-sys.
METAL_CFG_FLAGS = {"metal_backend": True, "hip_backend": False, "sycl_backend": False,
                   "test": False, "debug_assertions": True}
METAL_CFG_VALUES = {"target_os": "macos", "target_arch": "aarch64", "target_family": "unix",
                    "target_vendor": "apple", "target_pointer_width": "64"}

ARG_KINDS = {"ptr", "u8", "u16", "u32", "i32", "u64", "i64", "f32", "bool", "felt", "ext"}
MAX_THREADGROUP_MEMORY = 32 * 1024
MAX_THREADS_PER_THREADGROUP = 1024

# Expected sizes of the ABI (PLAN sections 1, 3.1 and 3.2; errata E-W0-6). The audit fails when
# the sources stop matching them, so a new or removed extern is noticed and assigned an owner.
# P0 counted 272 declared getters, but 5 of them (`gkr_circuit_transition_koala_bear{,_extension}_kernel`,
# `logup_gkr_poly_koala_bear{,_extension}_kernel`, `gkr_tracegen_kernel`) sit in commented-out
# extern blocks of `sys/src/logup_gkr.rs`; 267 are declared in compiled code.
EXPECTED = {
    "getters_declared": 267,
    "getters_live": 175,
    "runtime_fns": 49,
    "runtime_statics": 4,
    "entry_points": 7,
    "snark_entry_points": 45,
}

# The server's crate: its dependency closure is "the server path". Entry points that only crates
# outside it reach (sp1-gpu-groth16, sp1-gpu-plonk) are the GPU SNARK prover's, owned by W5/W7.
SERVER_CRATE = "sp1-gpu-server"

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
# Wave of the owners that must be done at the W1 -> W2 gate (everything above).
W1_OWNERS_PREFIXES = ("H1a", "H1b", "H1c", "H1d")
SNARK_OWNER_GROTH16 = "W5 (Metal Groth16, B items)"
SNARK_OWNER_PLONK = "W7 (PLONK parity)"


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


def cfg_eval(expr: str) -> bool:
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
                return False
            if name not in METAL_CFG_VALUES:
                raise GenError(f"unknown cfg key {name!r} in cfg({expr})")
            return METAL_CFG_VALUES[name] == value
        if name not in METAL_CFG_FLAGS:
            raise GenError(f"unknown cfg flag {name!r} in cfg({expr})")
        return METAL_CFG_FLAGS[name]

    value = pred()
    if pos != len(tokens):
        raise GenError(f"trailing tokens in cfg({expr})")
    return value


def attrs_enabled(attrs: list[str]) -> bool:
    for a in attrs:
        m = re.fullmatch(r"cfg\s*\((.*)\)", a, re.S)
        if m and not cfg_eval(m.group(1)):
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
    category: str = ""  # getter / runtime_fn / runtime_static / entry_point / other
    usage: str = ""  # live / test / none
    users: tuple[str, ...] = ()
    server_path: bool = False  # reached from a crate in the server's dependency closure

    @property
    def is_getter(self) -> bool:
        return self.kind == "fn" and not self.params.strip() and self.ret == "KernelPtr"


def enabled_modules(lib_rs: str) -> dict[str, bool]:
    text = strip_comments(lib_rs)
    mods = {}
    for m in re.finditer(r"\b(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", text):
        mods[m.group(1)] = attrs_enabled(leading_attrs(text, m.start()))
    return mods


def parse_extern_items(path: Path, module: str, module_enabled: bool) -> list[ExternItem]:
    raw = path.read_text()
    text = strip_comments(raw)
    items = []
    for m in re.finditer(r'\b(?:unsafe\s+)?extern\s+"C"\s*\{', text):
        block_enabled = module_enabled and attrs_enabled(leading_attrs(text, m.start()))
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
                enabled=block_enabled and attrs_enabled(attrs)))
            pos = semi + 1
    return items


def test_cut(text: str) -> str:
    m = re.search(r"#\[cfg\(test\)\]\s*\n\s*(pub\s+)?mod\s", text)
    return text[:m.start()] if m else text


def is_test_path(rel: str) -> bool:
    return ("/tests/" in rel or "/benches/" in rel or "/perf/" in rel
            or rel.endswith("tests.rs"))


def rust_files(root: Path):
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "target")
        for f in sorted(files):
            if f.endswith(".rs"):
                yield Path(d) / f


def strip_disabled(text: str) -> str:
    """Blank out each `#[cfg(..)]`-gated statement, block or item that a Metal build drops."""
    out = list(text)
    for m in re.finditer(r"#\s*\[\s*cfg\s*\(", text):
        close = match_close(text, m.end() - 1, "(", ")")
        if cfg_eval(text[m.end():close]):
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


def sys_wrappers(sys_src: Path, modules: dict[str, bool]) -> list[tuple[str, str]]:
    """(name, body) of every non-test `fn` with a body in the enabled sys/src modules."""
    out = []
    for path in sorted(sys_src.glob("*.rs")):
        if not modules.get(path.stem, path.stem == "lib"):
            continue
        text = strip_disabled(test_cut(strip_comments(path.read_text())))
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


def server_crate_dirs(crates_root: Path) -> set[str]:
    """Directory names (under crates/) of the server crate's normal-dependency closure."""
    deps: dict[str, set[str]] = {}
    dirs: dict[str, str] = {}
    for manifest in sorted(crates_root.glob("*/Cargo.toml")):
        name, section = None, ""
        for line in manifest.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            sm = re.fullmatch(r"\[([^\]]+)\]", line)
            if sm:
                section = sm.group(1).strip()
                continue
            if section == "package":
                nm = re.fullmatch(r'name\s*=\s*"([^"]+)"', line)
                if nm:
                    name = nm.group(1)
                    dirs[name] = manifest.parent.name
            elif section == "dependencies" or re.fullmatch(r"target\..*\.dependencies", section):
                dm = re.match(r"(sp1-gpu-[A-Za-z0-9_-]+)\s*=", line)
                if dm and name:
                    deps.setdefault(name, set()).add(dm.group(1))
    if SERVER_CRATE not in dirs:
        raise GenError(f"no {SERVER_CRATE} under {crates_root}")
    seen, todo = set(), [SERVER_CRATE]
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        todo += sorted(deps.get(c, ()))
    return {dirs[c] for c in seen if c in dirs}


def classify_usage(items: list[ExternItem], crates_root: Path, sys_src: Path,
                   modules: dict[str, bool]) -> None:
    server_dirs = server_crate_dirs(crates_root)
    sys_src = sys_src.resolve()
    ident = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    prod, test = [], []  # (relative path, set of identifiers)
    for path in rust_files(crates_root):
        if path.resolve().is_relative_to(sys_src):
            continue
        rel = "/" + path.relative_to(crates_root).as_posix()
        t = path.read_text(errors="ignore")
        test.append((rel, set(ident.findall(t))))
        if not is_test_path(rel):
            prod.append((rel, set(ident.findall(test_cut(t)))))
    wrappers = [(name, set(ident.findall(body))) for name, body in sys_wrappers(sys_src, modules)]

    def users_of(name: str, corpus):
        return [rel for rel, words in corpus if name in words]

    live_cache: dict[str, list[str]] = {}

    def prod_users(name: str) -> list[str]:
        if name not in live_cache:
            live_cache[name] = users_of(name, prod)
        return live_cache[name]

    for it in items:
        direct = prod_users(it.rust_name)
        via = []
        for wname, words in wrappers:
            if wname != it.rust_name and it.rust_name in words:
                via += [f"{u} (via sys {wname})" for u in prod_users(wname)]
        if direct or via:
            it.usage, it.users = "live", tuple(sorted(set(direct + via)))
            it.server_path = any(u.split("/")[1] in server_dirs for u in it.users)
        elif users_of(it.rust_name, test):
            it.usage, it.users = "test", tuple(users_of(it.rust_name, test))
        else:
            it.usage = "none"


def categorize(it: ExternItem) -> str:
    if it.is_getter:
        return "getter"
    if it.module == "runtime":
        return "runtime_static" if it.kind == "static" else "runtime_fn"
    if it.usage != "live":
        return "other"
    return "entry_point" if it.server_path else "snark_entry_point"


def load_rust(repo_gpu: Path) -> list[ExternItem]:
    sys_src = repo_gpu / "crates/sys/src"
    modules = enabled_modules((sys_src / "lib.rs").read_text())
    items = []
    for path in sorted(sys_src.glob("*.rs")):
        if path.stem == "lib":
            continue
        if path.stem not in modules:
            raise GenError(f"{path} is not a module of lib.rs")
        items += parse_extern_items(path, path.stem, modules[path.stem])
    seen = {}
    for it in items:
        if it.enabled and it.symbol in seen:
            prev = seen[it.symbol]
            raise GenError(f"symbol {it.symbol} declared twice: {prev.module}.rs:{prev.line} and "
                           f"{it.module}.rs:{it.line}")
        seen[it.symbol] = it
    classify_usage(items, repo_gpu / "crates", sys_src, modules)
    for it in items:
        it.category = categorize(it)
    return items


# --------------------------------------------------------------------------------------------
# MSL sources


@dataclasses.dataclass
class Annotation:
    name: str
    args: tuple[str, ...]
    max_tg: int
    tg: int
    simd32: bool
    where: str


@dataclasses.dataclass
class MslSource:
    kernels: dict[str, str]  # library name -> "file:line"
    annotations: dict[str, Annotation]


ANNOT_RE = re.compile(r"//\s*@sp1-kernel\b(.*)$", re.M)


def parse_arg_kind(tok: str, where: str) -> str:
    if tok in ARG_KINDS:
        return tok
    m = re.fullmatch(r"bytes:(\d+):(\d+)", tok)
    if m:
        size, align = int(m.group(1)), int(m.group(2))
        if size == 0 or align not in (1, 2, 4, 8, 16) or size % align:
            raise GenError(f"{where}: bad by-value argument {tok}")
        return tok
    raise GenError(f"{where}: unknown argument kind {tok!r} (known: {sorted(ARG_KINDS)}, "
                   f"bytes:<size>:<align>)")


def parse_annotation(body: str, where: str) -> Annotation:
    toks = body.split()
    if not toks:
        raise GenError(f"{where}: @sp1-kernel needs a getter name")
    name, fields = toks[0], toks[1:]
    args = None
    max_tg, tg, simd32 = MAX_THREADS_PER_THREADGROUP, 0, False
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
    if not 0 < max_tg <= MAX_THREADS_PER_THREADGROUP:
        raise GenError(f"{where}: max_tg={max_tg} is outside 1..={MAX_THREADS_PER_THREADGROUP}")
    if simd32 and max_tg % 32:
        raise GenError(f"{where}: simd32 kernel with max_tg={max_tg}, not a multiple of 32")
    if not 0 <= tg <= MAX_THREADGROUP_MEMORY:
        raise GenError(f"{where}: tg={tg} exceeds the {MAX_THREADGROUP_MEMORY}-byte cap")
    return Annotation(name, args, max_tg, tg, simd32, where)


def load_msl(kernels_dir: Path) -> MslSource:
    kernels: dict[str, str] = {}
    annotations: dict[str, Annotation] = {}
    root = kernels_dir.parent.parent  # crates/sys
    for path in sorted(kernels_dir.rglob("*.metal")):
        raw = path.read_text()
        rel = path.relative_to(root).as_posix()
        for m in ANNOT_RE.finditer(raw):
            where = f"{rel}:{raw.count(chr(10), 0, m.start()) + 1}"
            a = parse_annotation(m.group(1), where)
            if a.name in annotations:
                raise GenError(f"{where}: second @sp1-kernel for {a.name} "
                               f"(first at {annotations[a.name].where})")
            annotations[a.name] = a
        text = strip_comments(raw)

        def add(name: str, offset: int):
            where = f"{rel}:{text.count(chr(10), 0, offset) + 1}"
            if name in kernels:
                raise GenError(f"{where}: kernel {name} also defined at {kernels[name]}")
            kernels[name] = where

        for m in re.finditer(r'\[\[\s*host_name\s*\(\s*"([^"]+)"\s*\)\s*\]\]', text):
            add(m.group(1), m.start())
        for m in re.finditer(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*(<?)", text):
            if m.group(2) == "<":  # explicit instantiation: named by its host_name
                continue
            # A `template <...>` declaration is not a library function by itself.
            head = text[max(0, m.start() - 400):m.start()]
            last = max(head.rfind(";"), head.rfind("}"))
            if re.search(r"\btemplate\s*<", head[last + 1:]):
                continue
            stmt_start = max(0, m.start() - 400) + last + 1
            if "host_name" in text[stmt_start:m.start()]:
                continue
            add(m.group(1), m.start())
    return MslSource(kernels, annotations)


# --------------------------------------------------------------------------------------------
# Table


@dataclasses.dataclass
class Entry:
    item: ExternItem
    ported: bool
    ann: Annotation | None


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
        ported = g.symbol in msl.kernels
        ann = msl.annotations.get(g.symbol)
        if ported and ann is None:
            errors.append(f"{msl.kernels[g.symbol]}: kernel {g.symbol} implements a getter but "
                          f"has no // @sp1-kernel annotation")
        if not g.public:
            errors.append(f"sys/src/{g.module}.rs:{g.line}: getter {g.rust_name} is not pub")
        entries.append(Entry(g, ported and ann is not None, ann))
    internal = sorted(k for k in msl.kernels if k not in names)
    if errors:
        raise GenError("\n".join(errors))
    return entries, internal


def rust_arg(kind: str) -> str:
    m = re.fullmatch(r"bytes:(\d+):(\d+)", kind)
    if m:
        return f"ArgKind::Bytes {{ size: {m.group(1)}, align: {m.group(2)} }}"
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
            out.append(f"        max_tg: {a.max_tg},")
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


def metal_definitions(metal_dir: Path) -> dict[str, tuple[str, str]]:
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
            if not attrs_enabled(attrs):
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
            where = f"{rel}:{raw.count(chr(10), 0, m.start()) + 1}"
            if symbol in defs:
                raise GenError(f"{where}: {symbol} also defined at {defs[symbol][1]}")
            defs[symbol] = (kind, where)
    return defs


def owner_of(it: ExternItem) -> str | None:
    if it.category == "getter":
        return "H2 (table)"
    if it.category == "snark_entry_point":
        crates = {u.split("/")[1] for u in it.users}
        return SNARK_OWNER_GROTH16 if "groth16" in crates else SNARK_OWNER_PLONK
    return OWNERS.get(it.symbol)


def coverage(items: list[ExternItem], defs: dict[str, tuple[str, str]], strict: bool,
             include_snark: bool = False):
    """The C-ABI audit. Returns (report lines, error lines).

    Required: every getter (the table defines all of them), all runtime functions and statics
    (PLAN 3.1 implements the whole runtime ABI), and the entry points that the server path
    reaches. The entry points that only the GPU SNARK crates reach are listed with their wave and
    are required only with `include_snark`. Missing symbols fail when `strict` is set or when no
    Wave 1 item owns them.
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
        elif it.category == "snark_entry_point":
            counts["snark_entry_points"] += 1
    for key, want in EXPECTED.items():
        got = counts[key]
        lines.append(f"{key}: {got} (expected {want})")
        if got != want:
            errors.append(f"{key} is {got}, expected {want}: a sys/src extern was added or "
                          f"removed; update EXPECTED and OWNERS in {TOOL} (and the PLAN)")
    declared = {it.symbol: it for it in items}
    for name in sorted(OWNERS):
        if name not in declared or not declared[name].enabled:
            errors.append(f"OWNERS names {name}, which no enabled sys/src extern declares")
    required_cats = {"getter", "runtime_fn", "runtime_static", "entry_point"}
    if include_snark:
        required_cats.add("snark_entry_point")
    required = [it for it in enabled if it.category in required_cats]
    deferred = [it for it in enabled
                if it.category == "snark_entry_point" and not include_snark]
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
            groups.setdefault(f"{owner_of(it)}, {state}", []).append(it.symbol)
        for key, syms in sorted(groups.items()):
            lines.append(f"  deferred, GPU SNARK path only ({key}, {len(syms)}): {' '.join(syms)}")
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
    ap.add_argument("--include-snark", action="store_true",
                    help="with --coverage: also require the GPU SNARK entry points (W5/W7)")
    args = ap.parse_args(argv)
    root = (args.root or repo_gpu_dir()).resolve()
    try:
        items = load_rust(root)
        if args.coverage:
            defs = metal_definitions(root / "crates/sys/src/metal")
            lines, errors = coverage(items, defs, args.strict, args.include_snark)
            print("\n".join(lines))
            if errors:
                print("\nFAIL:\n  " + "\n  ".join(errors), file=sys.stderr)
                return 1
            print("OK" + (" (strict)" if args.strict else ""))
            return 0
        if args.inventory:
            for it in sorted(items, key=lambda it: (it.category, it.symbol)):
                state = "" if it.enabled else " (cfg'd out on Metal)"
                print(f"{it.category:15} {it.usage:5} {it.kind:6} {it.symbol} "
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
