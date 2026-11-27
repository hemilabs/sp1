#!/usr/bin/env python3
"""Self-tests of the T1 gate tools: ir_scan.py (tiers, --scan-loops, --scan-metallib) and
metal_audit.py, on synthetic text and on the positive controls in controls/ compiled with the
production flags (emit_ir.sh, build_variant.sh). A tool that stops finding a control fails here.

Run: python3 -I sp1-gpu/tools/metal/test_tools.py   (after `source ~/zkminer/env.sh`)
Output goes to T1_TEST_DIR (default <worktree>/target/t1-tools-test). Without the Metal toolchain
the compiled-control tests are skipped (the synthetic ones still run).
"""
import io
import json
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ir_scan  # noqa: E402
import metal_audit  # noqa: E402

OUT = os.environ.get('T1_TEST_DIR') or os.path.normpath(os.path.join(HERE, '..', '..', '..', 'target',
                                                                      't1-tools-test'))
PY = sys.executable


def have_metal():
    try:
        return subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '--version'], capture_output=True).returncode == 0
    except OSError:
        return False


def run(*args):
    p = subprocess.run(list(args), capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def quiet(fn, *a):
    o, e = io.StringIO(), io.StringIO()
    with redirect_stdout(o), redirect_stderr(e):
        rc = fn(*a)
    return rc, o.getvalue() + e.getvalue()


class Synthetic(unittest.TestCase):
    def test_type_sizes(self):
        types = {'%struct.a': '{ i32, i64 }', '%struct.b': '{ [3 x %struct.a], i8 }'}
        ts = metal_audit.type_size
        self.assertEqual(ts('[256 x i32]', types), (1024, 4))
        self.assertEqual(ts('%struct.a', types), (16, 8))
        self.assertEqual(ts('%struct.b', types), (56, 8))
        self.assertEqual(ts('<3 x float>', types), (16, 16))
        self.assertEqual(ts('<{ i8, i32 }>', types), (5, 1))
        self.assertIsNone(ts('%struct.missing', types))

    def test_bounds(self):
        defs = {'%a': 'and i16 %x, 31', '%b': 'urem i32 %x, 32', '%c': 'trunc i32 %b to i16',
                '%d': 'add i16 %a, 1', '%e': 'or i16 %a, 3', '%f': 'select i1 %p, i16 %a, i16 7',
                '%g': 'trunc i32 %x to i16', '%h': 'phi i16 [ %a, %l1 ], [ 4, %l2 ]',
                '%s': 'alloca i32, align 4', '@stores %s': ['%b', '7'], '%t': 'load i32, i32* %s, align 4',
                '%u': 'lshr i32 %x, 27'}
        b = lambda v: metal_audit.bound(v, defs, {})  # noqa: E731
        self.assertEqual(b('%a'), 31)
        self.assertEqual(b('%c'), 31)
        self.assertEqual(b('%d'), 32)
        self.assertEqual(b('%e'), 31)
        self.assertEqual(b('%f'), 31)
        self.assertEqual(b('%g'), 65535)
        self.assertEqual(b('%h'), 31)
        self.assertEqual(b('%t'), 31)
        self.assertEqual(b('%u'), 31)
        self.assertIsNone(b('%x'))
        self.assertEqual(metal_audit.bound('%x', defs, {'%x': lambda: 5}), 5)

    def test_loop_sites_and_registry(self):
        root = os.path.join(OUT, 'loops-root')
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(os.path.join(root, 'k'))
        src = os.path.join(root, 'k', 'a.metal')
        with open(src, 'w') as fh:
            fh.write('kernel void f() {\n  for (int i = 0; i < 4; i++) {}\n'
                     '  // @sp1-loop: reviewed: no call\n  while (x) {}\n  do { } while (0);\n'
                     '  /* for (fake) */ const char* s = "for (x)";\n}\n')
        pre = ('# 1 "%s"\nkernel void f() {\n  for (int i = 0; i < 4; i++) {}\n\n  while (x) {}\n'
               '  do { } while (0);\n  const char* s = "for (x)";\n}\n# 1 "/sdk/metal_stdlib"\n'
               'for (int j = 0; j < 9; j++) {}\n' % src)
        sites = ir_scan.loop_sites(pre, root)
        self.assertEqual(sites, {('k/a.metal', 2, 'for (int i = 0; i < 4; i++)'), ('k/a.metal', 4, 'while (x)'),
                                 ('k/a.metal', 5, 'do'), ('k/a.metal', 5, 'while (0)')})
        reg = {('k/a.metal', 'for (int i = 0; i < 4; i++)'): (1, 'scalar', 1), ('k/a.metal', 'do'): (1, 'x', 2)}
        marked, by_reg, bad, stale = ir_scan.scan_loops(sites, root, reg)
        self.assertEqual([m[1] for m in marked], [4])
        self.assertEqual(len(by_reg), 2)
        self.assertEqual(len(bad), 1)
        self.assertIn('while (0)', bad[0])
        self.assertEqual(stale, [])
        regf = os.path.join(root, 'reg.txt')
        with open(regf, 'w') as fh:
            fh.write('k/a.metal | for (int i = 0; i < 4; i++) | x | reason\n')
        with self.assertRaises(ValueError):
            ir_scan.read_registry(regf)

    def test_scan_metallib_normalisation(self):
        ll = ('%struct.A = type { i32 }\ndefine void @k(%struct.A* %0) #0 {\n  %2 = tail call i32 @h(i32 1) #3, '
              '!dbg !7\n  ret void, !dbg !8\n}\ndefine linkonce_odr i32 @h(i32 %0) #1 {\n  %2 = mul i32 %0, 3\n'
              '  ret i32 %2\n}\n!air.kernel = !{!1}\n!1 = !{void (%struct.A*)* @k, !2, !3}\n')
        dis = ('0x00 -- k:\n%struct.B = type { i32 }\ndefine void @k(%struct.B* %0) #0 {\n  %2 = tail call fastcc '
               'i32 @h(i32 1) #2\n  ret void\n}\ndefine internal fastcc i32 @h(i32 %0) #1 {\n  %2 = mul i32 %0, %s\n'
               '  ret i32 %2\n}\n')
        path = os.path.join(OUT, 'norm.ll')
        os.makedirs(OUT, exist_ok=True)
        with open(path, 'w') as fh:
            fh.write(ll)
        self.assertEqual(ir_scan.scan_metallib(dis.replace('%s', '3'), [path])[1], [])
        bad = ir_scan.scan_metallib(dis.replace('%s', '5'), [path])[1]
        self.assertEqual(len(bad), 1)
        self.assertIn('k: h differs', bad[0])

    def test_scan_metallib_scalarised_tg_array(self):
        # T1b (E-W2-5): the linker's `@X.0` for the TU's one-element-array constant GEP.
        g = '@_ZZ1kE5bid_s'
        gep = lambda n, t, i, j, name=g: ('getelementptr inbounds ([%d x %s], [%d x %s] addrspace(3)* %s, '  # noqa: E731
                                          'i64 %d, i64 %d)' % (n, t, n, t, name, i, j))
        ll = ('define void @k(i32 %%0) #0 {\n  store i32 %%0, i32 addrspace(3)* %s, align 4, !dbg !7\n'
              '  %%2 = load i32, i32 addrspace(3)* %s, align 4\n  ret void\n}\n'
              '!air.kernel = !{!1}\n!1 = !{void (i32)* @k, !2, !3}\n')
        dis = ('0x00 -- k:\ndefine void @k(i32 %%0) #0 {\n  store i32 %%0, i32 addrspace(3)* %s, align 4\n'
               '  %%2 = load i32, i32 addrspace(3)* %s, align 4\n  ret void\n}\n')
        path = os.path.join(OUT, 'tg1.ll')
        os.makedirs(OUT, exist_ok=True)

        def scan(ll_ptr, lib_ptr, fold=True):
            with open(path, 'w') as fh:
                fh.write(ll % (ll_ptr, ll_ptr))
            return ir_scan.scan_metallib(dis % (lib_ptr, lib_ptr), [path], fold)[1]
        # positive control: folded, no finding; the same input without the fold is reported
        self.assertEqual(scan(gep(1, 'i32', 0, 0), g + '.0'), [])
        self.assertEqual(len(scan(gep(1, 'i32', 0, 0), g + '.0', fold=False)), 1)
        self.assertEqual(ir_scan.norm_inst('load i32, i32 addrspace(3)* %s, align 4' % gep(1, 'i32', 0, 0)),
                         'load i32, i32 addrspace(3)* %s.0, align 4' % g)
        # i32 indices and a non-inbounds GEP are the same form
        self.assertEqual(scan(gep(1, 'i32', 0, 0).replace('i64', 'i32').replace('inbounds ', ''), g + '.0'), [])
        # negative controls: each still differs
        for ll_ptr, lib_ptr in ((gep(1, 'i32', 0, 0), '@_ZZ1kE12previous_sum.0'),  # another global
                                (gep(2, 'i32', 0, 0), g + '.0'),                    # two elements
                                (gep(1, 'i32', 0, 1), g + '.0'),                    # index 1
                                (gep(1, 'i32', 1, 0), g + '.0'),                    # outer index 1
                                (gep(1, 'i32', 0, 0), g + '.1'),                    # element .1
                                (gep(1, 'i32', 0, 0), g)):                          # unscalarised name
            bad = scan(ll_ptr, lib_ptr)
            self.assertEqual(len(bad), 1, (ll_ptr, lib_ptr))
            self.assertIn('k: k differs', bad[0])
        # the element type must agree within the GEP: a mismatched source type is not folded
        mixed = 'getelementptr inbounds ([1 x i32], [1 x i16] addrspace(3)* %s, i64 0, i64 0)' % g
        self.assertEqual(ir_scan.fold_scalarised(mixed), mixed)

    def test_scan_metallib_duplicate_freeze(self):
        # SB1: the linker CSEs a repeated freeze of one operand; the TU's copy keeps both.
        ll = ('define void @k(i32 %%0, i1 %%1) #0 {\n  %%3 = freeze i32 %%0\n  %%4 = add i32 %%3, 1\n'
              '  br i1 %%1, label %%5, label %%7\n  %%6 = freeze i32 %%0\n  br label %%7\n'
              '  %%8 = phi i32 [ %%4, %%2 ], [ %%6, %%5 ]\n  %%9 = mul i32 %%8, %s\n  ret void\n}\n'
              '!air.kernel = !{!1}\n!1 = !{void (i32, i1)* @k, !2, !3}\n')
        dis = ('0x00 -- k:\ndefine void @k(i32 %0, i1 %1) #0 {\n  %3 = freeze i32 %0\n  %4 = add i32 %3, 1\n'
               '  br i1 %1, label %5, label %6\n  br label %6\n  %7 = phi i32 [ %4, %2 ], [ %3, %5 ]\n'
               '  %8 = mul i32 %7, 3\n  ret void\n}\n')
        path = os.path.join(OUT, 'freeze.ll')
        os.makedirs(OUT, exist_ok=True)
        for k, want in (('3', 0), ('5', 1)):
            with open(path, 'w') as fh:
                fh.write(ll % k)
            self.assertEqual(len(ir_scan.scan_metallib(dis, [path])[1]), want, k)
        # a freeze of another operand is not folded
        other = ['%3 = freeze i32 %0', '%4 = freeze i32 %1', '%5 = add i32 %4, %3']
        self.assertEqual(ir_scan.fold_dup_freeze(other), other)
        self.assertEqual(ir_scan.fold_dup_freeze(['%3 = freeze i32 %0', '%4 = freeze i32 %0', '%5 = add i32 %4, %3']),
                         ['%3 = freeze i32 %0', '%4 = add i32 %3, %3'])

    def test_empty_inputs_fail(self):
        empty = os.path.join(OUT, 'empty')
        os.makedirs(empty, exist_ok=True)
        self.assertEqual(quiet(ir_scan.main, [empty])[0], 2)
        self.assertEqual(quiet(ir_scan.main, ['--scan-loops', empty])[0], 2)
        self.assertEqual(quiet(ir_scan.main, ['--scan-metallib', 'x.metallib', empty])[0], 2)
        self.assertEqual(quiet(metal_audit.main, [empty])[0], 2)


@unittest.skipUnless(have_metal(), 'no Metal toolchain (source ~/zkminer/env.sh)')
class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ir = os.path.join(OUT, 'controls-ir')
        cls.ir0 = os.path.join(OUT, 'controls-ir-O0')
        cls.lib = os.path.join(OUT, 'controls-lib')
        cls.lib0 = os.path.join(OUT, 'controls-lib-O0')
        for args in ((cls.ir, '--setting', 'O2'), (cls.ir0, '--setting', 'O0')):
            rc, out = run(os.path.join(HERE, 'emit_ir.sh'), args[0], '--units', 'controls', *args[1:])
            assert rc == 0, out
        for args in ((cls.lib,), (cls.lib0, '--setting', 'O0')):
            rc, out = run(os.path.join(HERE, 'build_variant.sh'), args[0], '--units', 'controls', *args[1:])
            assert rc == 0, out

    def scan(self, d, tiers):
        js = d + '.json'
        rc, out = run(PY, '-I', os.path.join(HERE, 'ir_scan.py'), '--json', js, '--fail-tiers', tiers, d)
        with open(js) as fh:
            return rc, out, json.load(fh)

    def test_ir_scan_tiers(self):
        rc, out, js = self.scan(self.ir, 'API')
        self.assertEqual(rc, 1, out)
        got = {(d['tier'], os.path.basename(d['file'])) for d in js if d['tier'] in 'ASPI'}
        self.assertEqual(got, {('A', 'ctl_r17_repro.ll'), ('P', 'ctl_tier_p.ll'), ('I', 'ctl_i128.ll')}, out)
        # The index-init control and the ticket kernel are not tier A.
        self.assertEqual({d['fn'] for d in js if d['tier'] == 'A'}, {'t1_r17_repro'})
        rc, out, js = self.scan(self.ir0, 'S')
        self.assertEqual(rc, 1, out)
        self.assertEqual({(d['tier'], os.path.basename(d['file'])) for d in js if d['tier'] == 'S'},
                         {('S', 'ctl_tier_s.ll')}, out)
        self.assertIn('ir_scan totals: files=8 ', out)

    def test_scan_metallib_cross_tu(self):
        rc, out = run(PY, '-I', os.path.join(HERE, 'ir_scan.py'), '--scan-metallib',
                      os.path.join(self.lib, 'controls.metallib'), os.path.join(self.ir, 'controls'))
        self.assertEqual(rc, 1, out)
        bad = [ln for ln in out.split('\n') if ln.startswith('  t1_')]
        self.assertEqual(len(bad), 1, out)
        self.assertTrue(bad[0].startswith('  t1_xtu_b: _Z13t1_xtu_helperj differs'), out)

    def test_scan_metallib_scalarised_tg_o0(self):
        # T1b (E-W2-5) at -O0, the setting where the linker scalarises what the TU keeps: the
        # one-element array (t1_tg_one) is folded, the two-element one (t1_tg_two) and the cross-TU
        # helper (t1_xtu_b) are still reported. Without the fold, t1_tg_one is reported too.
        rc, out = run(PY, '-I', os.path.join(HERE, 'ir_scan.py'), '--scan-metallib',
                      os.path.join(self.lib0, 'controls.metallib'), os.path.join(self.ir0, 'controls'))
        self.assertEqual(rc, 1, out)
        bad = sorted(ln.split(':')[0].strip() for ln in out.split('\n') if ln.startswith('  t1_'))
        self.assertEqual(bad, ['t1_tg_two', 't1_xtu_b'], out)
        self.assertIn('t1_tg_two: t1_tg_two differs', out)
        lls = sorted(os.path.join(r, x) for r, _, fs in os.walk(os.path.join(self.ir0, 'controls'))
                     for x in fs if x.endswith('.ll'))
        dis = ir_scan.objdump(os.path.join(self.lib0, 'controls.metallib'))
        raw = sorted(b.split(':')[0] for b in ir_scan.scan_metallib(dis, lls, fold=False)[1])
        self.assertEqual(raw, ['t1_tg_one', 't1_tg_two', 't1_xtu_b'])
        self.assertIn('slot.0', dis)

    def test_scan_loops_controls(self):
        reg = os.path.join(OUT, 'empty-registry.txt')
        open(reg, 'w').close()
        rc, out = run(PY, '-I', os.path.join(HERE, 'ir_scan.py'), '--scan-loops', '--registry', reg, self.ir)
        self.assertEqual(rc, 1, out)
        self.assertIn('6 loop site(s): 0 marked @sp1-loop, 0 in', out)

    def test_metal_audit_controls(self):
        js = os.path.join(OUT, 'controls-audit.json')
        rc, out = run(PY, '-I', os.path.join(HERE, 'metal_audit.py'), '--sources', os.path.join(HERE, 'controls'),
                      '--json', js, self.ir)
        self.assertEqual(rc, 1, out)
        with open(js) as fh:
            res = json.load(fh)
        got = sorted((f['kernel'], f['kind'], f['gate']) for f in res['findings'])
        self.assertEqual(got, [('t1_audit_lane', 'lane', True), ('t1_audit_lane', 'lane-unproven', True),
                               ('t1_audit_sbar', 'sbar', True),
                               ('t1_audit_simd', 'simd32', True), ('t1_audit_simd', 'tg', True),
                               ('t1_audit_tg', 'tg', True), ('t1_i128', 'i128', True)], out)
        tg = {r['kernel']: r['tg'] for r in res['kernels']}
        self.assertEqual((tg['t1_audit_tg'], tg['t1_audit_simd']), (33792, 1024))
        # The metallib (no debug locations): constants and sizes still gate, unproven lanes are notes.
        rc, out = run(PY, '-I', os.path.join(HERE, 'metal_audit.py'), '--sources', os.path.join(HERE, 'controls'),
                      '--json', js, os.path.join(self.lib, 'controls.metallib'))
        self.assertEqual(rc, 1, out)
        with open(js) as fh:
            res = json.load(fh)
        got = sorted((f['kernel'], f['kind'], f['gate']) for f in res['findings'])
        self.assertEqual(got, [('t1_audit_lane', 'lane', True), ('t1_audit_lane', 'lane-unproven', False),
                               ('t1_audit_sbar', 'sbar', True),
                               ('t1_audit_simd', 'simd32', True), ('t1_audit_simd', 'tg', True),
                               ('t1_audit_tg', 'tg', True), ('t1_i128', 'i128', True)], out)

    def test_lane_waiver(self):
        src = os.path.join(OUT, 'waiver')
        os.makedirs(src, exist_ok=True)
        # A copy of the unbounded-lane kernel with a waiver comment: a note, not a failure.
        path = os.path.join(src, 'w.metal')
        with open(path, 'w') as fh:
            fh.write('#include <metal_stdlib>\nusing namespace metal;\nstruct W { device uint* o; uint l; };\n'
                     'kernel void t1_w(constant W& p [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n'
                     '    // @sp1-lane: the host passes l < 32 (test)\n'
                     '    p.o[i] = simd_shuffle(i, ushort(p.l));\n}\n')
        ll = os.path.join(src, 'w.ll')
        rc, out = run('xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.2', '-O2', '-mmacosx-version-min=26.0',
                      '-gline-tables-only', '-S', '-emit-llvm', '-c', path, '-o', ll)
        self.assertEqual(rc, 0, out)
        rc, out = run(PY, '-I', os.path.join(HERE, 'metal_audit.py'), '--sources', src, ll)
        self.assertEqual(rc, 0, out)
        self.assertIn('[waived lane-unproven] t1_w', out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
