"""Self-test of c1_audit.py: python3 -I sp1-gpu/scripts/test_c1_audit.py (exit 0 when all pass).

Covers the cases the C1 review round 1 raised: not(...)/any(...) cfg wrappers, version and feature
changes of an existing dependency, [workspace.dependencies] and [patch] changes (through the
resolved-graph comparison), the build_metal.rs gate and the file count.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_audit as A  # noqa: E402

failures = []
ran = []


def check(name, got, want):
    ran.append(name)
    if got != want:
        failures.append(f'{name}: got {got!r}, want {want!r}')


# cfg predicates
for target, want in [
    ('cfg(target_os = "macos")', True),
    ("cfg(target_os = 'macos')", False),  # not valid cfg syntax: fail closed
    ('cfg(not(target_os = "macos"))', False),
    ('cfg(any(target_os = "macos", unix))', False),
    ('cfg(any(target_os = "macos", target_os = "linux"))', False),
    ('cfg(any(target_os = "macos", all(unix, target_os = "macos")))', True),
    ('cfg(all(target_os = "macos", target_arch = "aarch64"))', True),
    ('cfg(all(unix, not(target_os = "macos")))', False),
    ('cfg(not(not(target_os = "macos")))', False),
    ('cfg(target_vendor = "apple")', False),
    ('cfg(any())', False),
    ('cfg(all())', False),
    ('cfg(unix)', False),
    ('cfg(target_os = "macos"', False),
    ('aarch64-apple-darwin', True),
    ('x86_64-unknown-linux-gnu', False),
    (None, False),
]:
    check(f'target_is_macos({target})', A.target_is_macos(target), want)

# mod gates
check('mod ungated', A.mod_gated('mod build_metal;\nfn main() {}\n', 'build_metal'), False)
check('mod gated', A.mod_gated('#[cfg(target_os = "macos")]\nmod build_metal;\n', 'build_metal'), True)
check('mod gated not', A.mod_gated('#[cfg(not(target_os = "macos"))]\nmod build_metal;\n', 'build_metal'), False)
check('mod gated metal_backend',
      A.mod_gated('#[cfg(metal_backend)]\n#[doc = "x"]\npub mod metal;\n', 'metal'), True)
check('mod twice, one ungated',
      A.mod_gated('#[cfg(metal_backend)]\npub mod metal;\npub mod metal {}\n', 'metal'), False)
check('mod missing', A.mod_gated('fn main() {}\n', 'metal'), False)
check('inner cfg', A.inner_cfg_gated('//! doc\n#![cfg(all(target_os = "macos", metal_backend))]\nuse x;\n'), True)
check('inner cfg any', A.inner_cfg_gated('#![cfg(any(target_os = "macos", unix))]\n'), False)
check('inner cfg late', A.inner_cfg_gated('use x;\n#![cfg(target_os = "macos")]\n'), False)

# the real tree: build_metal.rs is not gated in build.rs today, so it is shared
root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..'))
check('build_metal.rs', A.classify(root, 'sp1-gpu/crates/sys/build_metal.rs')[0], 'shared')
check('sys/src/metal', A.classify(root, 'sp1-gpu/crates/sys/src/metal/mod.rs')[0], 'metal')
check('tests/metal_backend', A.classify(root, 'sp1-gpu/crates/sys/tests/metal_backend.rs')[0], 'metal')
check('metal header', A.classify(root, 'sp1-gpu/crates/sys/metal/include/compat.h')[0], 'metal')
check('cuda header', A.classify(root, 'sp1-gpu/crates/sys/include/fields/kb31.cuh')[0], 'vendor')
check('cpp test', A.classify(root, 'sp1-gpu/crates/sys/tests/test_blst_arith.cpp')[0], 'vendor')
check('shared rs', A.classify(root, 'sp1-gpu/crates/server/src/main.rs')[0], 'shared')


# declared dependencies
def spec(req='^1', features=(), default=True, optional=False, name='x'):
    return (name, req, 'registry+https://github.com/rust-lang/crates.io-index', None, tuple(features),
            optional, default)


old = {('sp1-gpu-sys', 'normal', None, 'cc'): spec(name='cc')}
cases = [
    ('new not(macos)', {('sp1-gpu-sys', 'normal', 'cfg(not(target_os = "macos"))', 'itoa'): spec()}, True),
    ('new any(macos, unix)', {('sp1-gpu-sys', 'normal', 'cfg(any(target_os = "macos", unix))', 'bar'): spec()}, True),
    ('new macos', {('sp1-gpu-sys', 'normal', 'cfg(target_os = "macos")', 'metal'): spec('^0.29')}, False),
    ('new dev', {('sp1-gpu-sys', 'dev', None, 'foo'): spec()}, False),
    ('new build', {('sp1-gpu-sys', 'build', None, 'foo'): spec()}, True),
]
for name, add, want in cases:
    new = dict(old)
    new.update(add)
    rows = A.dep_verdicts(new, old)
    check(f'deps {name}', any(f for _, f in rows), want)
check('deps version change', any(f for _, f in A.dep_verdicts(
    {('sp1-gpu-sys', 'normal', None, 'cc'): spec('^2', name='cc')}, old)), True)
check('deps feature change', any(f for _, f in A.dep_verdicts(
    {('sp1-gpu-sys', 'normal', None, 'cc'): spec(features=['parallel'], name='cc')}, old)), True)
check('deps default-features change', any(f for _, f in A.dep_verdicts(
    {('sp1-gpu-sys', 'normal', None, 'cc'): spec(default=False, name='cc')}, old)), True)
check('deps unchanged', A.dep_verdicts(dict(old), old), [])
check('deps removed', any(f for _, f in A.dep_verdicts({}, old)), False)

# resolved graph: a [patch], a [workspace.dependencies] feature change or lockfile drift shows here
reg = 'registry+https://github.com/rust-lang/crates.io-index'
base_g = {('cc', '1.0.0', reg): ('default',), ('sp1-gpu-sys', '6.8.1', 'workspace'): ()}
check('graph same', A.graph_verdicts('linux', dict(base_g), base_g), [])
g = dict(base_g)
g[('baz', '1.0.0', reg)] = ()
check('graph new package', any(f for _, f in A.graph_verdicts('linux', g, base_g)), True)
g = dict(base_g)
del g[('cc', '1.0.0', reg)]
g[('cc', '1.0.0', 'git+https://github.com/x/cc?rev=1#1')] = ('default',)
check('graph patched source', any(f for _, f in A.graph_verdicts('linux', g, base_g)), True)
g = dict(base_g)
g[('cc', '1.0.0', reg)] = ('default', 'parallel')
check('graph features', any(f for _, f in A.graph_verdicts('linux', g, base_g)), True)

# macOS graph: metal 0.29 and its closure ok, metal 0.30 fails, other crates review
mac_new = {('metal', '0.29.0', reg): (), ('objc', '0.2.7', reg): (), ('other', '1.0.0', reg): ()}
rows = A.mac_verdicts(mac_new, {}, {'metal', 'objc'})
check('mac fail', any(f for _, f in rows), False)
check('mac review other', sum('review' in r for r, _ in rows), 1)
check('mac metal 0.30', any(f for _, f in A.mac_verdicts({('metal', '0.30.0', reg): ()}, {}, {'metal'})), True)

for f in failures:
    print('FAIL', f)
print(f'test_c1_audit: {len(ran) - len(failures)} passed, {len(failures)} failed')
sys.exit(1 if failures else 0)
