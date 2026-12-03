#!/usr/bin/env python3
"""Self-tests of gen_kernel_table.py on a small synthetic sp1-gpu tree (item H2).

Run: python3 -I sp1-gpu/tools/metal/test_gen_kernel_table.py (the Rust test
`metal_kernel_table::generator_self_tests` runs it).
"""

import contextlib
import io
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_kernel_table as g  # noqa: E402

LIB_RS = """
pub mod runtime;
pub mod algebra;
#[cfg(any(hip_backend, sycl_backend))]
pub mod groth16;
#[cfg(metal_backend)]
pub mod metal;
pub mod dft;
"""

RUNTIME_RS = """
use std::ffi::c_void;
#[repr(transparent)]
pub struct KernelPtr(pub *const c_void);
extern "C" {
    pub static CUDA_SUCCESS_CSL: u32;
    pub fn cuda_malloc(ptr: *mut *mut c_void, count: usize) -> u32;
}
"""

ALGEBRA_RS = """
use crate::runtime::KernelPtr;
// extern "C" { pub fn commented_kernel() -> KernelPtr; }
/* extern "C" { pub fn block_commented_kernel() -> KernelPtr; } */
#[link_name = "algebra"]
extern "C" {
    pub fn add_kernel() -> KernelPtr;
    pub fn mul_kernel(
    ) -> KernelPtr;
    pub fn test_only_kernel() -> KernelPtr;
    pub fn dead_kernel() -> KernelPtr;
    #[cfg(hip_backend)]
    pub fn hip_only_kernel() -> KernelPtr;
}
"""

DFT_RS = """
pub unsafe fn dft_init() -> u32 { init_sys(1) }
pub fn hip_wrapper() -> u32 {
    #[cfg(hip_backend)]
    unsafe { hip_init() };
    0
}
pub fn debug_wrapper() -> u32 {
    #[cfg(debug_assertions)]
    unsafe { debug_probe() };
    0
}
extern "C" {
    #[link_name = "dft_init_twiddles"]
    fn init_sys(x: u32) -> u32;
    pub fn hip_init() -> u32;
    pub fn snark_ntt() -> u32;
    pub fn debug_probe() -> u32;
    #[cfg(feature = "nvidia-ntt")]
    pub fn ntt_only() -> u32;
}
"""

GROTH16_RS = """
extern "C" { pub fn groth16_thing() -> u32; }
"""

USER_RS = """
fn f() {
    unsafe { sys::algebra::add_kernel(); sys::algebra::mul_kernel(); sys::runtime::cuda_malloc(); }
    sys::dft::dft_init();
    sys::dft::hip_wrapper();
    sys::dft::debug_wrapper();
    sys::dft::ntt_only();
    sys::groth16::groth16_thing();
}
#[cfg(test)]
mod tests { fn t() { sys::algebra::test_only_kernel(); } }
"""

SNARK_RS = "fn g() { unsafe { sys::dft::snark_ntt() }; }\n"

KERNEL_METAL = """
#include <metal_stdlib>
using namespace metal;

struct AddParams {
    device uint* a;
    const device uint* b;
    uint n;
};

// @sp1-kernel add_kernel args=ptr,ptr,u32 max_tg=256 tg=1024 simd32
[[max_total_threads_per_threadgroup(256)]]
kernel void add_kernel(constant AddParams& p [[buffer(0)]],
                       uint i [[thread_position_in_grid]]) {}

struct Big { ulong x[3]; };

template <typename T>
struct MulParams {
    device T* a;
    Ext e;
    Big big;
    T scale() const { return 0; }
};

template <typename T>
[[max_total_threads_per_threadgroup(512)]]
kernel void mul_impl(constant MulParams<T>& p [[buffer(0)]]) {}

// @sp1-kernel mul_kernel args=ptr,ext,bytes:24:8:ptrs
template [[host_name("mul_kernel")]] kernel void mul_impl<uint>(
    constant MulParams<uint>& p [[buffer(0)]]);

kernel void internal_helper(device uint* a [[buffer(0)]]) {}
"""


def manifest(name, deps=(), features=None, dev=()):
    """A package manifest: `deps` are (name, path, extra) path dependencies."""
    lines = ["[package]", f'name = "{name}"', 'version = "0.1.0"', 'edition = "2021"', "",
             "[dependencies]"]
    lines += [f'{d} = {{ path = "{path}"{extra} }}' for d, path, extra in deps]
    lines += ["", "[dev-dependencies]"]
    lines += [f'{d} = {{ path = "{path}"{extra} }}' for d, path, extra in dev]
    if features:
        lines += ["", "[features]"] + [f"{k} = {v}" for k, v in features.items()]
    return "\n".join(lines) + "\n"


class Fixture:
    """A Cargo workspace: sp1-gpu/crates/{sys,user,server,snark} and other/ffi.

    The server depends on `user` (which depends on sys) and, through `other/ffi` outside
    sp1-gpu/crates, on `snark`, whose sys dependency is optional behind its `cuda` feature (the
    shape of sp1-recursion-gnark-ffi -> sp1-gpu-groth16). The server also has `snark` as a
    dev-dependency with `cuda` on, which a server build does not see."""

    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h2-gen-"))
        self.root = self.dir / "sp1-gpu"
        sys_dep = ("sp1-gpu-sys", "../sys", "")
        (self.dir / "Cargo.toml").write_text(
            '[workspace]\nresolver = "2"\nmembers = ["sp1-gpu/crates/*", "other/ffi"]\n')
        self.write("crates/sys/src/lib.rs", LIB_RS)
        self.write("crates/sys/src/runtime.rs", RUNTIME_RS)
        self.write("crates/sys/src/algebra.rs", ALGEBRA_RS)
        self.write("crates/sys/src/dft.rs", DFT_RS)
        self.write("crates/sys/src/groth16.rs", GROTH16_RS)
        self.write("crates/sys/src/metal/mod.rs", "pub mod kernels;\n")
        self.write("crates/sys/Cargo.toml",
                   manifest("sp1-gpu-sys", features={"nvidia-ntt": "[]"}))
        self.write("crates/server/Cargo.toml", manifest(
            "sp1-gpu-server",
            [("sp1-gpu-user", "../user", ""), ("fixture-ffi", "../../../other/ffi", "")],
            dev=[("sp1-gpu-snark", "../snark", ', features = ["cuda"]')]))
        self.write("crates/server/src/main.rs", "fn main() {}\n")
        self.write("crates/user/Cargo.toml", manifest(
            "sp1-gpu-user", [sys_dep], features={"ntt": '["sp1-gpu-sys/nvidia-ntt"]'}))
        self.write("crates/user/src/lib.rs", USER_RS)
        self.write("crates/snark/Cargo.toml", manifest(
            "sp1-gpu-snark", [("sp1-gpu-sys", "../sys", ", optional = true")],
            features={"cuda": '["dep:sp1-gpu-sys"]'}))
        self.write("crates/snark/src/lib.rs", SNARK_RS)
        self.write("../other/ffi/Cargo.toml", manifest(
            "fixture-ffi", [("sp1-gpu-snark", "../../sp1-gpu/crates/snark", "")],
            features={"cuda": '["sp1-gpu-snark/cuda"]'}))
        self.write("../other/ffi/src/lib.rs", "pub fn ffi() {}\n")
        self.write("crates/sys/metal/kernels/k.metal", KERNEL_METAL)

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))

    def run(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = g.main(["--root", str(self.root), *args])
        return code, out.getvalue() + err.getvalue()

    def close(self):
        shutil.rmtree(self.dir)


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)
        self.items = {it.symbol: it for it in g.load_rust(self.fx.root)}

    def test_extern_parsing(self):
        it = self.items
        self.assertNotIn("commented_kernel", it)
        self.assertNotIn("block_commented_kernel", it)
        self.assertEqual(it["dft_init_twiddles"].rust_name, "init_sys")
        self.assertEqual(it["CUDA_SUCCESS_CSL"].kind, "static")
        self.assertTrue(it["mul_kernel"].is_getter)
        self.assertFalse(it["hip_only_kernel"].enabled)
        self.assertFalse(it["groth16_thing"].enabled)
        self.assertTrue(it["add_kernel"].enabled)
        # A feature the server build does not enable on sp1-gpu-sys.
        self.assertFalse(it["ntt_only"].enabled)

    def test_usage(self):
        it = self.items
        self.assertEqual(it["add_kernel"].usage, "live")
        self.assertEqual(it["test_only_kernel"].usage, "test")
        self.assertEqual(it["dead_kernel"].usage, "none")
        # Reached through a non-test sys wrapper.
        self.assertEqual(it["dft_init_twiddles"].usage, "live")
        self.assertEqual(it["dft_init_twiddles"].category, "entry_point")
        # The wrapper's only call is cfg'd out on Metal.
        self.assertEqual(it["hip_init"].usage, "none")
        # Compiled in debug builds only: still a user (the C ABI must cover both profiles).
        self.assertEqual(it["debug_probe"].category, "entry_point")

    def test_server_path(self):
        # `snark` is in the server's graph (server -> other/ffi -> snark, a path outside
        # sp1-gpu/crates), but its sys dependency is optional and off: off the path.
        build = g.resolve_server_build(self.fx.root)
        self.assertEqual(set(build.reachers), {"sp1-gpu-sys", "sp1-gpu-user", "sp1-gpu-server"})
        self.assertEqual(build.sys_features, frozenset())
        snark = self.items["snark_ntt"]
        self.assertEqual(snark.category, "off_path_entry_point")
        self.assertEqual(snark.user_crates, ("sp1-gpu-snark",))
        # Turning the feature on through the crate outside sp1-gpu/crates puts it on the path.
        on = g.resolve_server_build(self.fx.root, ("fixture-ffi/cuda",))
        self.assertIn("sp1-gpu-snark", on.reachers)
        self.assertIn("fixture-ffi", on.reachers)
        items = {it.symbol: it for it in g.load_rust(self.fx.root, on)}
        self.assertEqual(items["snark_ntt"].category, "entry_point")
        # A sys feature enabled by the build enables the extern it gates.
        ntt = g.resolve_server_build(self.fx.root, ("sp1-gpu-user/ntt",))
        self.assertEqual(ntt.sys_features, frozenset({"nvidia-ntt"}))
        items = {it.symbol: it for it in g.load_rust(self.fx.root, ntt)}
        self.assertTrue(items["ntt_only"].enabled)
        self.assertEqual(items["ntt_only"].category, "entry_point")

    def test_server_path_in_coverage(self):
        # With the SNARK crate's feature on, its entry point is required: strict mode fails.
        code, out = self.fx.run("--coverage", "--server-features", "fixture-ffi/cuda")
        self.assertEqual(code, 1, out)
        self.assertIn("crates reach sp1-gpu-sys", out)
        self.assertIn("snark_ntt (entry_point", out)

    def test_profile_dependent_extern_is_an_error(self):
        self.fx.write("crates/sys/src/dft.rs", """
            extern "C" {
                #[cfg(debug_assertions)]
                pub fn debug_only() -> u32;
            }
            """)
        with self.assertRaisesRegex(g.GenError, "debug_assertions"):
            g.load_rust(self.fx.root)

    def test_msl_parsing(self):
        msl = g.load_msl(self.fx.root / "crates/sys/metal/kernels")
        self.assertEqual(sorted(msl.kernels), ["add_kernel", "internal_helper", "mul_kernel"])
        a = msl.annotations["add_kernel"]
        self.assertEqual((a.args, a.max_tg, a.tg, a.simd32), (("ptr", "ptr", "u32"), 256, 1024,
                                                              True))
        self.assertEqual(msl.annotations["mul_kernel"].args, ("ptr", "ext", "bytes:24:8:ptrs"))
        self.assertIsNone(msl.annotations["mul_kernel"].max_tg)
        # The instantiation inherits the template's launch bound.
        self.assertEqual(msl.kernels["mul_kernel"].max_tg_attr, 512)
        self.assertEqual(msl.kernels["add_kernel"].max_tg_attr, 256)
        fields = g.struct_fields(msl.structs["MulParams"][0][1])
        self.assertEqual([k for _, k in fields], ["ptr", "other", "other"])
        fields = g.struct_fields("device uint* a; const device float* b; ulong n, m; "
                                 "uint x[4]; unsigned short s; bool f; int2 v;")
        self.assertEqual([k for _, k in fields],
                         ["ptr", "ptr", "u64", "u64", "array", "u16", "bool", "other"])

    def test_table(self):
        code, out = self.fx.run()
        self.assertEqual(code, 0, out)
        table = (self.fx.root / g.TABLE_REL).read_text()
        self.assertIn('name: "add_kernel"', table)
        self.assertIn("args: &[ArgKind::Ptr, ArgKind::Ptr, ArgKind::U32],", table)
        self.assertIn("ArgKind::Bytes { size: 24, align: 8, ptrs: true }", table)
        self.assertIn("static_tg_bytes: 1024,", table)
        self.assertIn("max_tg: 512,", table)  # mul_kernel: from the template's attribute
        self.assertNotIn("hip_only_kernel", table)
        self.assertIn("Library kernels that are not getters: internal_helper.", table)
        # Sorted: add, dead, mul, test_only; dead and test_only unported.
        order = [line.split('"')[1] for line in table.splitlines() if "name: " in line]
        self.assertEqual(order, ["add_kernel", "dead_kernel", "mul_kernel", "test_only_kernel"])
        self.assertIn("(2, crate::algebra::mul_kernel()),", table)
        self.assertEqual(self.fx.run("--check")[0], 0)
        (self.fx.root / g.TABLE_REL).write_text(table.replace("max_tg: 256", "max_tg: 128"))
        code, out = self.fx.run("--check")
        self.assertEqual(code, 1)
        self.assertIn("is stale", out)

    def assert_gen_error(self, metal, needle):
        self.fx.write("crates/sys/metal/kernels/k.metal", metal)
        code, out = self.fx.run()
        self.assertEqual(code, 2, out)
        self.assertIn(needle, out)

    def test_pointer_prefix_kind(self):
        # I4a: a struct whose first k words are pointers.
        self.assertEqual(g.parse_arg_kind("bytes:48:8:ptrs5", "w"), "bytes:48:8:ptrs5")
        self.assertEqual(g.rust_arg("bytes:48:8:ptrs5"),
                         "ArgKind::BytesPtrPrefix { size: 48, align: 8, ptr_words: 5 }")
        self.assertEqual(g.rust_arg("bytes:24:8:ptrs"),
                         "ArgKind::Bytes { size: 24, align: 8, ptrs: true }")
        self.assertEqual(g.rust_arg("bytes:12:4"),
                         "ArgKind::Bytes { size: 12, align: 4, ptrs: false }")

    def test_annotation_errors(self):
        self.assert_gen_error("kernel void add_kernel() {}\n", "has no // @sp1-kernel annotation")
        self.assert_gen_error("// @sp1-kernel nope args=ptr\nkernel void nope() {}\n",
                              "names no getter")
        self.assert_gen_error("// @sp1-kernel add_kernel args=ptr\n", "has no kernel of that name")
        self.assert_gen_error("// @sp1-kernel add_kernel args=ptr tg=40000\n", "exceeds")
        self.assert_gen_error("// @sp1-kernel add_kernel args=ptr max_tg=2048\n", "outside")
        self.assert_gen_error("// @sp1-kernel add_kernel args=ptr max_tg=48 simd32\n",
                              "not a multiple of 32")
        self.assert_gen_error("// @sp1-kernel add_kernel args=float4\n", "unknown argument kind")
        self.assert_gen_error("// @sp1-kernel add_kernel args=bytes:20:4:ptrs\n",
                              "not a multiple of 8")
        # I4a: bytes:<size>:<align>:ptrs<k>
        self.assert_gen_error("// @sp1-kernel add_kernel args=bytes:48:4:ptrs5\n", "ptrs<k> needs")
        self.assert_gen_error("// @sp1-kernel add_kernel args=bytes:40:8:ptrs6\n", "ptrs<k> needs")
        self.assert_gen_error("// @sp1-kernel add_kernel args=bytes:48:8:ptrs0\n", "ptrs<k> needs")
        self.assert_gen_error("// @sp1-kernel add_kernel max_tg=64\n", "has no args=")
        self.assert_gen_error("kernel void add_kernel() {}\nkernel void add_kernel() {}\n",
                              "also defined")

    def kernel(self, annotation, params, attr="", struct="struct P { device uint* a; uint n; };"):
        return (f"{struct}\n// @sp1-kernel add_kernel {annotation}\n{attr}\n"
                f"kernel void add_kernel({params}) {{}}\n")

    def test_signature_errors(self):
        good = "constant P& p [[buffer(0)]], uint i [[thread_position_in_grid]]"
        self.fx.write("crates/sys/metal/kernels/k.metal", self.kernel("args=ptr,u32", good))
        self.assertEqual(self.fx.run()[0], 0)
        # The reviewer's probe: four kinds on a kernel with loose buffer parameters.
        self.assert_gen_error(self.kernel("args=ptr,ptr,ptr,u32 max_tg=256 tg=64 simd32",
                                          "device uint* a, uint i"),
                              "must take its 4 parameters as one struct")
        self.assert_gen_error(self.kernel("args=ptr,u32,u32", good),
                              "args= lists 3 parameters but struct P")
        self.assert_gen_error(self.kernel("args=u32,u32", good),
                              "parameter 0 of add_kernel is `u32` in args= but field")
        self.assert_gen_error(self.kernel("args=ptr,f32", good), "is u32")
        self.assert_gen_error(self.kernel("args=ptr,u32", good, struct=""), "is not defined")
        self.assert_gen_error(self.kernel("args=", good), "args= is empty")
        self.assert_gen_error(self.kernel("args=ptr,u32", "constant P& p [[buffer(1)]]"),
                              "one struct")
        self.assert_gen_error(self.kernel("args=ptr,u32", "device P* p [[buffer(0)]]"),
                              "one struct")

    def test_max_tg_comes_from_the_kernel(self):
        good = "constant P& p [[buffer(0)]]"
        attr = "[[max_total_threads_per_threadgroup(256)]]"
        self.fx.write("crates/sys/metal/kernels/k.metal", self.kernel("args=ptr,u32", good, attr))
        self.assertEqual(self.fx.run()[0], 0)
        self.assertIn("max_tg: 256,", (self.fx.root / g.TABLE_REL).read_text())
        self.fx.write("crates/sys/metal/kernels/k.metal", self.kernel("args=ptr,u32", good))
        self.assertEqual(self.fx.run()[0], 0)
        self.assertIn("max_tg: 1024,", (self.fx.root / g.TABLE_REL).read_text())
        self.assert_gen_error(self.kernel("args=ptr,u32 max_tg=128", good, attr),
                              "max_tg=128 but kernel add_kernel has "
                              "[[max_total_threads_per_threadgroup(256)]]")
        self.assert_gen_error(self.kernel("args=ptr,u32 max_tg=256", good),
                              "none given: the device limit")
        self.assert_gen_error(self.kernel("args=ptr,u32 simd32", good,
                                          "[[max_total_threads_per_threadgroup(48)]]"),
                              "not a multiple of 32")

    def test_compat_macros(self):
        """compat.h's (F3) launch-bounds macro sets max_tg, and its parameter macros are not
        CUDA arguments."""
        macros = "constant P& p [[buffer(0)]], SP1_FAULT_ARG, SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS"
        self.fx.write("crates/sys/metal/kernels/k.metal",
                      self.kernel("args=ptr,u32 simd32", macros, "SP1_LAUNCH_BOUNDS(256)"))
        self.assertEqual(self.fx.run()[0], 0)
        self.assertIn("max_tg: 256,", (self.fx.root / g.TABLE_REL).read_text())
        self.assert_gen_error(self.kernel("args=ptr,u32 max_tg=128", macros,
                                          "SP1_LAUNCH_BOUNDS( 256 )"),
                              "max_tg=128 but kernel add_kernel has")
        self.assert_gen_error(self.kernel("args=ptr,u32 simd32", macros, "SP1_LAUNCH_BOUNDS(48)"),
                              "not a multiple of 32")
        # A kernel without CUDA arguments may still take the compat parameters.
        self.fx.write("crates/sys/metal/kernels/k.metal",
                      self.kernel("args=", "SP1_FAULT_ARG, SP1_KERNEL_INDEX_ARGS"))
        self.assertEqual(self.fx.run()[0], 0)
        # Any other bare macro is still a buffer parameter.
        self.assert_gen_error(self.kernel("args=ptr,u32", macros + ", SP1_OTHER_ARG"),
                              "one struct")
        self.assert_gen_error(self.kernel("args=", "SP1_OTHER_ARG"), "args= is empty")
        # A template's SP1_LAUNCH_BOUNDS is inherited by its host_name instantiation.
        templ = KERNEL_METAL.replace("[[max_total_threads_per_threadgroup(512)]]",
                                     "SP1_LAUNCH_BOUNDS(512)")
        self.assertNotEqual(templ, KERNEL_METAL)
        self.fx.write("crates/sys/metal/kernels/k.metal", templ)
        self.assertEqual(self.fx.run()[0], 0)
        table = (self.fx.root / g.TABLE_REL).read_text()
        self.assertRegex(table, r'(?s)name: "mul_kernel",(?:(?!name:).)*max_tg: 512,')

    def coverage(self, defs, strict=False, include_off_path=False):
        saved = [(d, dict(d)) for d in (g.EXPECTED, g.OWNERS, g.OFF_PATH_OWNERS)]
        g.EXPECTED.clear()
        g.EXPECTED.update({"getters_declared": 4, "getters_live": 2, "runtime_fns": 1,
                           "runtime_statics": 1, "entry_points": 2, "off_path_entry_points": 1})
        g.OWNERS.clear()
        g.OWNERS.update({"cuda_malloc": "H1a", "CUDA_SUCCESS_CSL": "H1d",
                         "dft_init_twiddles": "H1d", "debug_probe": "H1d"})
        g.OFF_PATH_OWNERS.clear()
        g.OFF_PATH_OWNERS.update({"sp1-gpu-snark": "W7 (snark)"})
        try:
            return g.coverage(list(self.items.values()), defs, strict, include_off_path)
        finally:
            for d, old in saved:
                d.clear()
                d.update(old)

    def getter_defs(self):
        return {n: ("fn", "t") for n in ("add_kernel", "mul_kernel", "test_only_kernel",
                                         "dead_kernel")}

    def test_coverage(self):
        defs = self.getter_defs()
        lines, errors = self.coverage(defs)
        self.assertEqual(errors, [])
        text = "\n".join(lines)
        self.assertIn("missing, owned by H1a (1): cuda_malloc", text)
        self.assertIn("deferred, off the server path (W7 (snark), missing, 1): snark_ntt", text)
        _, errors = self.coverage(defs, strict=True)
        self.assertEqual(len(errors), 2, errors)  # H1a and H1d
        full = dict(defs, cuda_malloc=("fn", "x"), CUDA_SUCCESS_CSL=("static", "x"),
                    dft_init_twiddles=("fn", "x"), debug_probe=("fn", "x"))
        self.assertEqual(self.coverage(full, strict=True)[1], [])
        # Off-path entry points have no owner in OWNERS; owner_of names their wave.
        _, errors = self.coverage(full, strict=True, include_off_path=True)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("W7", errors[0])

    def test_coverage_errors(self):
        defs = dict(self.getter_defs(), cuda_malloc=("static", "a.rs:1"),
                    not_declared=("fn", "b.rs:2"), hip_only_kernel=("fn", "c.rs:3"))
        _, errors = self.coverage(defs)
        text = "\n".join(errors)
        self.assertIn("declared as fn", text)
        self.assertIn("no sys/src extern declares it", text)
        self.assertIn("cfg'd out on Metal", text)
        del defs["add_kernel"]
        _, errors = self.coverage(defs)
        self.assertIn("getters missing from the table: add_kernel", "\n".join(errors))
        # An off-path user crate nobody owns is an error, not a silent deferral.
        self.items["snark_ntt"].user_crates = ("sp1-gpu-snark", "sp1-gpu-other")
        _, errors = self.coverage(self.getter_defs())
        self.assertIn("no owner in", "\n".join(errors))

    def test_metal_definitions(self):
        self.fx.write("crates/sys/src/metal/runtime.rs", """
            #[no_mangle]
            pub extern "C" fn cuda_malloc() -> u32 { 0 }
            #[unsafe(no_mangle)]
            pub static CUDA_SUCCESS_CSL: u32 = 0;
            #[export_name = "dft_init_twiddles"]
            pub unsafe extern "C" fn init() -> u32 { 0 }
            #[cfg(hip_backend)]
            #[no_mangle]
            pub extern "C" fn hip_only_kernel() {}
            pub extern "C" fn not_exported() {}
            """)
        defs = g.metal_definitions(self.fx.root / "crates/sys/src/metal")
        self.assertEqual({k: v[0] for k, v in defs.items()},
                         {"cuda_malloc": "fn", "CUDA_SUCCESS_CSL": "static",
                          "dft_init_twiddles": "fn"})

    def test_cfg_eval(self):
        self.assertTrue(g.cfg_eval('all(metal_backend, target_os = "macos")'))
        self.assertFalse(g.cfg_eval("any(hip_backend, sycl_backend)"))
        self.assertTrue(g.cfg_eval("not(test)"))
        self.assertFalse(g.cfg_eval('feature = "nvidia-ntt"'))
        self.assertTrue(g.cfg_eval('feature = "nvidia-ntt"', frozenset({"nvidia-ntt"})))
        self.assertTrue(g.cfg_eval('not(feature = "nvidia-ntt")'))
        self.assertEqual(g.CfgEnv().values("debug_assertions"), {False, True})
        self.assertEqual(g.CfgEnv().values("not(any(debug_assertions, metal_backend))"), {False})
        with self.assertRaises(g.GenError):
            g.cfg_eval("mystery_flag")

    def test_test_cut(self):
        # T3: a `#[cfg(test)] mod name;` declaration does not end the production part of a file;
        # an inline `#[cfg(test)] mod name {` does.
        decl = "mod a;\n#[cfg(test)]\nmod host_path_tests;\npub fn f() { live_getter(); }\n"
        self.assertEqual(g.test_cut(decl), decl)
        inline = "pub fn f() { live_getter(); }\n#[cfg(test)]\nmod tests {\n    use_it();\n}\n"
        self.assertEqual(g.test_cut(inline), "pub fn f() { live_getter(); }\n")
        both = decl + "#[cfg(test)]\npub mod tests\n{\n}\n"
        self.assertEqual(g.test_cut(both), decl)


class RealTreeTests(unittest.TestCase):
    """The checked-in sources: counts the PLAN states (with the H2 erratum for 272 -> 267)."""

    def test_counts(self):
        items = g.load_rust(g.repo_gpu_dir())
        lines, errors = g.coverage(items, {}, strict=False)
        self.assertTrue(all("getters missing from the table" in e for e in errors), errors)
        text = "\n".join(lines)
        for key, want in g.EXPECTED.items():
            self.assertIn(f"{key}: {want} (expected {want})", text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
