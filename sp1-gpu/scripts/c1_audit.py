"""C1 preflight audit (docs/metal-port/C1.md, step 2 of c1-preflight.sh).

    python3 -I sp1-gpu/scripts/c1_audit.py --root DIR --base REV --base-tree DIR --packages FILE
                                           [--allow-dirty]

Fails closed: anything it cannot classify as reaching macOS only is listed as shared (review) or
fails. Exit 0 pass, 1 fail. Its self-test is test_c1_audit.py.

1. Files changed since the merge base of --base and HEAD, as the working tree has them (the check
   step compiles the working tree): vendor (FAIL), shared (review), metal. A Rust file is metal
   only when its gate is verified: tests/metal_*.rs need an inner #![cfg(P)], sys/src/metal/ needs
   its `mod metal;` in sys/src/lib.rs under #[cfg(P)], build_metal.rs needs its `mod build_metal;`
   in build.rs under #[cfg(P)], with P implying macOS (target_os = "macos", metal_backend, an
   apple-darwin triple; `not(...)` never does, `any(...)` only when every arm does).
2. Declared dependencies (`cargo metadata --no-deps`, so `workspace = true` is resolved): every
   dependency added or changed (version, source, features, default-features, optional, target)
   since --base. Outside a target table whose cfg implies macOS: FAIL; dev-dependencies: review.
3. Resolved graph (`cargo metadata --filter-platform`) for x86_64-unknown-linux-gnu and
   x86_64-pc-windows-msvc at HEAD and at --base (an extracted tree, --base-tree): a package,
   version, source or enabled feature set that differs FAILs. This catches what 2 cannot read:
   [patch], [replace], [workspace.dependencies] feature or version changes, lockfile drift. For
   aarch64-apple-darwin the new packages are listed; one that `metal` does not pull in is review
   (the owner approved metal 0.29 alone).
4. Writes --packages: the workspace packages the changed files belong to, one per line,
   "tests NAME" or "lib NAME" (lib when the package depends on test-artifacts, whose guest ELFs
   only the Succinct toolchain builds), plus "nofeature NAME FEATURE" for a `cuda` feature the Mac
   check cannot enable.
"""

import argparse
import json
import os
import re
import subprocess
import sys

NON_MAC = ('x86_64-unknown-linux-gnu', 'x86_64-pc-windows-msvc')
MAC = 'aarch64-apple-darwin'

VENDOR = [r'^sp1-gpu/crates/sys/lib/', r'^sp1-gpu/crates/sys/include/', r'^sp1-gpu/crates/sys/sppark/',
          r'(^|/)CMakeLists\.txt$', r'\.cuh?$', r'\.hip$', r'^sp1-gpu/crates/sys/.*\.(cpp|hpp|c|h)$']
# Paths no cargo build of another backend reads (not Rust, not in a build script's inputs).
METAL_DATA = [r'^sp1-gpu/crates/sys/metal/', r'^sp1-gpu/crates/sys/tests/metal/.*\.metal$',
              r'^sp1-gpu/tools/metal/', r'^sp1-gpu/docs/metal-port/', r'^sp1-gpu/scripts/metal-env\.sh$',
              r'^sp1-gpu/scripts/c1-preflight\.sh$', r'^sp1-gpu/scripts/c1_audit\.py$',
              r'^sp1-gpu/scripts/test_c1_audit\.py$']


# ---- cfg predicates -------------------------------------------------------------------------

def parse_cfg(text):
    """A cfg predicate (the inside of cfg(...)) as a tree: ('name', n), ('kv', k, v) or
    (op, [children]) for all/any/not. Raises ValueError on anything else."""
    toks = re.findall(r'"(?:[^"\\]|\\.)*"|[A-Za-z_][A-Za-z0-9_]*|[(),=]|\S', text)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take(expect=None):
        nonlocal pos
        t = peek()
        if t is None or (expect is not None and t != expect):
            raise ValueError(f'cfg {text!r}: expected {expect or "a token"} at {t!r}')
        pos += 1
        return t

    def expr():
        t = take()
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', t):
            raise ValueError(f'cfg {text!r}: unexpected {t!r}')
        if peek() == '(':
            if t not in ('all', 'any', 'not'):
                raise ValueError(f'cfg {text!r}: unknown operator {t!r}')
            take('(')
            kids = []
            while peek() != ')':
                kids.append(expr())
                if peek() == ',':
                    take(',')
                elif peek() != ')':
                    raise ValueError(f'cfg {text!r}: expected , or )')
            take(')')
            if t == 'not' and len(kids) != 1:
                raise ValueError(f'cfg {text!r}: not() takes one predicate')
            return (t, kids)
        if peek() == '=':
            take('=')
            v = take()
            if not v.startswith('"'):
                raise ValueError(f'cfg {text!r}: expected a string after =')
            return ('kv', t, v[1:-1])
        return ('name', t)

    tree = expr()
    if pos != len(toks):
        raise ValueError(f'cfg {text!r}: trailing {toks[pos]!r}')
    return tree


def implies_macos(tree):
    """True only when the predicate cannot hold on a non-macOS target. metal_backend counts:
    sys/src/lib.rs compile_error!s it off macOS, and only SP1_GPU_BACKEND=metal sets it."""
    kind = tree[0]
    if kind == 'kv':
        return tree[1] == 'target_os' and tree[2] == 'macos'
    if kind == 'name':
        return tree[1] == 'metal_backend'
    if kind == 'all':
        return any(implies_macos(k) for k in tree[1])
    if kind == 'any':
        return bool(tree[1]) and all(implies_macos(k) for k in tree[1])
    return False  # not(...): conservatively never


def target_is_macos(target):
    """A Cargo dependency's `target` (None, a triple, or cfg(...)) reaches macOS only."""
    if target is None:
        return False
    target = target.strip()
    m = re.fullmatch(r'cfg\((.*)\)', target, re.S)
    if not m:
        return target.endswith('-apple-darwin')
    try:
        return implies_macos(parse_cfg(m.group(1)))
    except ValueError:
        return False


def cfg_attr_before(lines, i):
    """The cfg predicate texts of the #[cfg(...)] attributes directly above lines[i]."""
    preds = []
    j = i - 1
    while j >= 0:
        s = lines[j].strip()
        if not s or s.startswith('//'):
            j -= 1
            continue
        m = re.fullmatch(r'#\[cfg\((.*)\)\]', s)
        if m:
            preds.append(m.group(1))
        elif not s.startswith('#['):
            break
        j -= 1
    return preds


def mod_gated(text, mod):
    """Every `mod <mod>;` declaration in text sits under a #[cfg(P)] with P implying macOS."""
    lines = text.splitlines()
    found = False
    for i, ln in enumerate(lines):
        if re.fullmatch(r'\s*(pub(\([^)]*\))?\s+)?mod\s+' + re.escape(mod) + r'\s*[;{].*', ln):
            found = True
            preds = cfg_attr_before(lines, i)
            try:
                if not any(implies_macos(parse_cfg(p)) for p in preds):
                    return False
            except ValueError:
                return False
    return found


def inner_cfg_gated(text):
    """The file has an inner #![cfg(P)] with P implying macOS, before any item."""
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith('//'):
            continue
        m = re.fullmatch(r'#!\[cfg\((.*)\)\]', s)
        if m:
            try:
                if implies_macos(parse_cfg(m.group(1))):
                    return True
            except ValueError:
                return False
            continue
        if s.startswith('#!['):
            continue
        return False
    return False


# ---- file classification --------------------------------------------------------------------

def read(root, rel):
    try:
        with open(os.path.join(root, rel), encoding='utf-8') as f:
            return f.read()
    except OSError:
        return None


def classify(root, path):
    """(kind, reason) for a changed path: vendor, shared or metal."""
    # Metal data first: sys/metal/include/*.h are MSL headers, not CUDA ones.
    if any(re.search(p, path) for p in METAL_DATA):
        return 'metal', ''
    if any(re.search(p, path) for p in VENDOR):
        return 'vendor', ''
    sys_dir = 'sp1-gpu/crates/sys/'
    if path.startswith(sys_dir + 'src/metal/') and path.endswith('.rs'):
        lib = read(root, sys_dir + 'src/lib.rs') or ''
        if mod_gated(lib, 'metal'):
            return 'metal', ''
        return 'shared', '`mod metal;` in sys/src/lib.rs is not under a macOS-only #[cfg]'
    if path == sys_dir + 'build_metal.rs':
        build = read(root, sys_dir + 'build.rs') or ''
        if mod_gated(build, 'build_metal'):
            return 'metal', ''
        return 'shared', ('`mod build_metal;` in build.rs has no macOS-only #[cfg]: compiled into '
                          "sp1-gpu-sys's build script on every host")
    if re.fullmatch(re.escape(sys_dir) + r'tests/metal_[^/]+\.rs', path):
        text = read(root, path)
        if text is None:
            return 'shared', 'deleted'
        if inner_cfg_gated(text):
            return 'metal', ''
        return 'shared', 'no macOS-only #![cfg] at the top: an integration test every platform compiles'
    return 'shared', ''


# ---- cargo metadata -------------------------------------------------------------------------

def cargo_metadata(cwd, *extra):
    r = subprocess.run(['cargo', 'metadata', '--locked', '--offline', '--format-version', '1', *extra],
                       cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'cargo metadata {" ".join(extra)} in {cwd} failed:\n{r.stderr.strip()}')
    return json.loads(r.stdout)


def declared_deps(meta, root):
    """{(package, kind, target, name-or-rename): spec} for every workspace package."""
    ws = set(meta['workspace_members'])
    out = {}
    root = os.path.realpath(root)
    for p in meta['packages']:
        if p['id'] not in ws:
            continue
        for d in p['dependencies']:
            path = d.get('path')
            if path:
                path = os.path.relpath(os.path.realpath(path), root)
            key = (p['name'], d['kind'] or 'normal', d['target'], d['rename'] or d['name'])
            out[key] = (d['name'], d['req'], d['source'], path, tuple(sorted(d['features'])),
                        d['optional'], d['uses_default_features'])
    return out


def resolved(meta):
    """{(name, version, source): enabled features} of the resolve graph; workspace members (whose
    ids hold an absolute path) have source 'workspace'."""
    ws = set(meta['workspace_members'])
    pk = {p['id']: p for p in meta['packages']}
    out = {}
    for n in meta['resolve']['nodes']:
        p = pk[n['id']]
        src = 'workspace' if n['id'] in ws else (p['source'] or 'path')
        out[(p['name'], p['version'], src)] = tuple(sorted(n['features']))
    return out


def closure(meta, name):
    """Package names reachable from the package `name` in the resolve graph."""
    pk = {p['id']: p for p in meta['packages']}
    nodes = {n['id']: n for n in meta['resolve']['nodes']}
    todo = [i for i in nodes if pk[i]['name'] == name]
    seen = set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        todo.extend(d['pkg'] for d in nodes[i]['deps'])
    return {pk[i]['name'] for i in seen}


def dep_verdicts(new, old):
    """[(line, failed)] for the declared-dependency diff."""
    rows = []
    for key in sorted(set(new) | set(old), key=lambda k: tuple(str(x) for x in k)):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        pkg, kind, target, name = key
        where = f'{pkg} [{kind}{", target " + target if target else ""}] {name}'
        what = 'new' if a is None else 'removed' if b is None else 'changed'
        detail = '' if b is None else f' {b[1]}' + (f' features {list(b[4])}' if b[4] else '')
        if what == 'changed':
            detail = f' {a[1]} -> {b[1]}' + (f' features {list(a[4])} -> {list(b[4])}' if a[4] != b[4] else '')
        if target_is_macos(target):
            verdict, failed = 'ok (macOS only)', False
        elif what == 'removed':
            verdict, failed = 'review', False
        elif kind == 'dev':
            verdict, failed = 'review (dev-dependency: tests only, every platform)', False
        else:
            verdict, failed = 'FAIL (reaches every platform)', True
        rows.append((f'{what} dependency: {where}{detail}: {verdict}', failed))
    return rows


def graph_verdicts(platform, new, old):
    rows = []
    for k in sorted(set(new) - set(old)):
        rows.append((f'{platform}: new package {k[0]} {k[1]} ({k[2]}): FAIL', True))
    for k in sorted(set(old) - set(new)):
        rows.append((f'{platform}: package gone {k[0]} {k[1]} ({k[2]}): FAIL', True))
    for k in sorted(set(new) & set(old)):
        if new[k] != old[k]:
            add = sorted(set(new[k]) - set(old[k]))
            rem = sorted(set(old[k]) - set(new[k]))
            rows.append((f'{platform}: features of {k[0]} {k[1]} changed (+{add} -{rem}): FAIL', True))
    return rows


def mac_verdicts(new, old, metal_closure):
    rows = []
    for k in sorted(set(new) - set(old)):
        if k[0] == 'metal' and not k[1].startswith('0.29.'):
            rows.append((f'{MAC}: new package metal {k[1]}: FAIL (approved: metal 0.29)', True))
        elif k[0] in metal_closure:
            rows.append((f'{MAC}: new package {k[0]} {k[1]}: ok (metal 0.29 and its dependencies)', False))
        else:
            rows.append((f'{MAC}: new package {k[0]} {k[1]} ({k[2]}): review (not pulled in by metal; '
                         'needs owner approval)', False))
    return rows


# ---- main -----------------------------------------------------------------------------------

def git(root, *a):
    return subprocess.run(['git', *a], cwd=root, check=True, capture_output=True, text=True).stdout


def changed_files(root, mb, allow_dirty):
    """[(path, add, rem, note)] of the working tree against mb (tracked), plus untracked files."""
    rows = []
    for line in git(root, 'diff', '--numstat', '--no-renames', mb).splitlines():
        add, rem, path = line.split('\t')
        rows.append((path, add, rem, ''))
    if allow_dirty:
        for path in git(root, 'ls-files', '--others', '--exclude-standard').splitlines():
            rows.append((path, '?', '0', 'untracked'))
    return rows


def owning_packages(meta, root, paths):
    """{name: package} of the workspace packages whose directory holds one of the paths."""
    ws = set(meta['workspace_members'])
    dirs = []
    for p in meta['packages']:
        if p['id'] in ws:
            d = os.path.relpath(os.path.dirname(os.path.realpath(p['manifest_path'])), os.path.realpath(root))
            dirs.append((d, p))
    dirs.sort(key=lambda x: -len(x[0]))
    out = {}
    for path in paths:
        for d, p in dirs:
            if d != '.' and (path == d or path.startswith(d + '/')):
                out[p['name']] = p
                break
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--base-tree', required=True)
    ap.add_argument('--packages', required=True)
    ap.add_argument('--allow-dirty', action='store_true')
    a = ap.parse_args(argv)
    root = a.root
    mb = git(root, 'merge-base', a.base, 'HEAD').strip()
    fail = False

    rows = [(path, add, rem, note, *classify(root, path)) for path, add, rem, note in
            changed_files(root, mb, a.allow_dirty)]
    count = {k: sum(1 for r in rows if r[4] == k) for k in ('vendor', 'shared', 'metal')}
    print(f'files: {len(rows)} (vendor {count["vendor"]}, shared {count["shared"]}, metal {count["metal"]}) '
          f'against merge base {mb[:12]}, working tree{" with untracked files" if a.allow_dirty else ""}')
    for kind in ('vendor', 'shared', 'metal'):
        sel = [r for r in rows if r[4] == kind]
        print(f'{kind}: {len(sel)} files')
        for path, add, rem, note, _, reason in sel:
            extra = '; '.join(x for x in (note, reason) if x)
            print(f'  {path} (+{add} -{rem}){" - " + extra if extra else ""}')
        if kind == 'vendor' and sel:
            fail = True
            print('  FAIL: CUDA/HIP/SYCL sources changed; every non-Mac build compiles them')

    try:
        head_meta = cargo_metadata(root, '--no-deps')
        base_meta = cargo_metadata(a.base_tree, '--no-deps')
        print('declared dependencies (cargo metadata --no-deps):')
        dep_rows = dep_verdicts(declared_deps(head_meta, root), declared_deps(base_meta, a.base_tree))
        for line, failed in dep_rows:
            print(f'  {line}')
            fail |= failed
        if not dep_rows:
            print('  no change')
        for platform in (*NON_MAC, MAC):
            new_meta = cargo_metadata(root, '--filter-platform', platform)
            old_meta = cargo_metadata(a.base_tree, '--filter-platform', platform)
            new, old = resolved(new_meta), resolved(old_meta)
            if platform == MAC:
                g = mac_verdicts(new, old, closure(new_meta, 'metal'))
            else:
                g = graph_verdicts(platform, new, old)
            print(f'resolved graph {platform}: {len(new)} packages (base {len(old)})')
            for line, failed in g:
                print(f'  {line}')
                fail |= failed
            if not g:
                print('  identical to base (packages, versions, sources, features)')
    except (RuntimeError, ValueError, KeyError) as e:
        print(f'FAIL: dependency audit could not run: {e}')
        fail = True
        head_meta = None

    with open(a.packages, 'w', encoding='utf-8') as f:
        if head_meta is not None:
            pk = owning_packages(head_meta, root, [r[0] for r in rows])
            for name in sorted(pk):
                p = pk[name]
                dep_names = {d['name'] for d in p['dependencies']}
                f.write(f'{"lib" if "test-artifacts" in dep_names else "tests"} {name}\n')
                if 'cuda' in p['features']:
                    f.write(f'nofeature {name} cuda\n')
    return 1 if fail else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
