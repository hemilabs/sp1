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
extern "C" {
    #[link_name = "dft_init_twiddles"]
    fn init_sys(x: u32) -> u32;
    pub fn hip_init() -> u32;
    pub fn snark_ntt() -> u32;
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
    sys::groth16::groth16_thing();
}
#[cfg(test)]
mod tests { fn t() { sys::algebra::test_only_kernel(); } }
"""

SNARK_RS = "fn g() { unsafe { sys::dft::snark_ntt() }; }\n"

KERNEL_METAL = """
#include <metal_stdlib>
using namespace metal;

// @sp1-kernel add_kernel args=ptr,ptr,u32 max_tg=256 tg=1024 simd32
[[max_total_threads_per_threadgroup(256)]]
kernel void add_kernel(device uint* a [[buffer(0)]]) {}

template <typename T>
kernel void mul_impl(device T* a [[buffer(0)]]) {}

// @sp1-kernel mul_kernel args=ptr,ext,bytes:24:8
template [[host_name("mul_kernel")]] kernel void mul_impl<uint>(device uint* a [[buffer(0)]]);

kernel void internal_helper(device uint* a [[buffer(0)]]) {}
"""


def manifest(name, deps=()):
    lines = ["[package]", f'name = "{name}"', "", "[dependencies]"]
    lines += [f"{d} = {{ workspace = true }}" for d in deps]
    lines += ["", "[dev-dependencies]", 'sp1-gpu-snark = { workspace = true }']
    return "\n".join(lines) + "\n"


class Fixture:
    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h2-gen-"))
        self.root = self.dir / "sp1-gpu"
        self.write("crates/sys/src/lib.rs", LIB_RS)
        self.write("crates/sys/src/runtime.rs", RUNTIME_RS)
        self.write("crates/sys/src/algebra.rs", ALGEBRA_RS)
        self.write("crates/sys/src/dft.rs", DFT_RS)
        self.write("crates/sys/src/groth16.rs", GROTH16_RS)
        self.write("crates/sys/src/metal/mod.rs", "pub mod kernels;\n")
        self.write("crates/sys/Cargo.toml", manifest("sp1-gpu-sys"))
        self.write("crates/server/Cargo.toml", manifest("sp1-gpu-server", ["sp1-gpu-user"]))
        self.write("crates/user/Cargo.toml", manifest("sp1-gpu-user", ["sp1-gpu-sys"]))
        self.write("crates/user/src/lib.rs", USER_RS)
        self.write("crates/snark/Cargo.toml", manifest("sp1-gpu-snark", ["sp1-gpu-sys"]))
        self.write("crates/snark/src/lib.rs", SNARK_RS)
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
        # Reached only from a crate outside the server's dependency closure.
        self.assertEqual(it["snark_ntt"].category, "snark_entry_point")

    def test_msl_parsing(self):
        msl = g.load_msl(self.fx.root / "crates/sys/metal/kernels")
        self.assertEqual(sorted(msl.kernels), ["add_kernel", "internal_helper", "mul_kernel"])
        a = msl.annotations["add_kernel"]
        self.assertEqual((a.args, a.max_tg, a.tg, a.simd32), (("ptr", "ptr", "u32"), 256, 1024,
                                                              True))
        self.assertEqual(msl.annotations["mul_kernel"].args, ("ptr", "ext", "bytes:24:8"))

    def test_table(self):
        code, out = self.fx.run()
        self.assertEqual(code, 0, out)
        table = (self.fx.root / g.TABLE_REL).read_text()
        self.assertIn('name: "add_kernel"', table)
        self.assertIn("args: &[ArgKind::Ptr, ArgKind::Ptr, ArgKind::U32],", table)
        self.assertIn("ArgKind::Bytes { size: 24, align: 8 }", table)
        self.assertIn("static_tg_bytes: 1024,", table)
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
        self.assert_gen_error("// @sp1-kernel add_kernel max_tg=64\n", "has no args=")
        self.assert_gen_error("kernel void add_kernel() {}\nkernel void add_kernel() {}\n",
                              "also defined")

    def coverage(self, defs, strict=False, include_snark=False):
        old = dict(g.EXPECTED), dict(g.OWNERS)
        g.EXPECTED.clear()
        g.EXPECTED.update({"getters_declared": 4, "getters_live": 2, "runtime_fns": 1,
                           "runtime_statics": 1, "entry_points": 1, "snark_entry_points": 1})
        g.OWNERS.clear()
        g.OWNERS.update({"cuda_malloc": "H1a", "CUDA_SUCCESS_CSL": "H1d",
                         "dft_init_twiddles": "H1d"})
        try:
            return g.coverage(list(self.items.values()), defs, strict, include_snark)
        finally:
            g.EXPECTED.clear()
            g.EXPECTED.update(old[0])
            g.OWNERS.clear()
            g.OWNERS.update(old[1])

    def getter_defs(self):
        return {n: ("fn", "t") for n in ("add_kernel", "mul_kernel", "test_only_kernel",
                                         "dead_kernel")}

    def test_coverage(self):
        defs = self.getter_defs()
        lines, errors = self.coverage(defs)
        self.assertEqual(errors, [])
        text = "\n".join(lines)
        self.assertIn("missing, owned by H1a (1): cuda_malloc", text)
        self.assertIn("deferred, GPU SNARK path only", text)
        _, errors = self.coverage(defs, strict=True)
        self.assertEqual(len(errors), 2, errors)  # H1a and H1d
        full = dict(defs, cuda_malloc=("fn", "x"), CUDA_SUCCESS_CSL=("static", "x"),
                    dft_init_twiddles=("fn", "x"))
        self.assertEqual(self.coverage(full, strict=True)[1], [])
        # snark entry points have no owner in OWNERS but owner_of names the wave.
        _, errors = self.coverage(full, strict=True, include_snark=True)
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
        with self.assertRaises(g.GenError):
            g.cfg_eval("mystery_flag")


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
