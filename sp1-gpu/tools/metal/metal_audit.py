#!/usr/bin/env python3
"""metal_audit: static per-kernel checks of SP1 Metal IR and linked metallibs (PLAN 4.5, 4.8, 7 G-IR
and risk 13; item T1). Pure stdlib; run with `python3 -I`.

For every kernel (the module's `!air.kernel` list) it follows the call graph from the kernel and
reports:
  tg     static threadgroup memory: the sum of the `addrspace(3)` globals the kernel reaches. Over
         32,768 bytes is a finding (Apple's limit; oversize silently corrupts). For a kernel with a
         `// @sp1-kernel <name> ... tg=<bytes>` annotation (H2's table input), an annotation below
         the IR's bytes is a finding: the launch check (static + dynamic <= 32 KB) would trust a
         number that is too small. A dynamic `threadgroup` parameter is listed (`dyn`); the host
         checks it at each launch.
  lane   the lane / delta / mask operand of every `air.simd_shuffle*`, `air.simd_broadcast*` and
         `air.quad_*` call: a constant >= 32 (quad: >= 4) is a finding. A non-constant operand
         must be provably in range (and/urem/lshr/select/phi of bounded values, the
         `thread_index_in_simdgroup` argument); otherwise it is `unproven`, a finding unless the
         source line (debug location; emit_ir.sh adds -gline-tables-only) or the line above carries
         `@sp1-lane: <reason>`. Without debug locations (a linked metallib) unproven lanes are
         reported only.
  simd32 a kernel annotated `@sp1-kernel` that calls simdgroup/quad functions or takes a simdgroup
         index argument must be annotated `simd32` (PLAN 4.8: the launch check then requires
         blocks that are multiples of the execution width).
  i128   any i128 in the kernel's code (PLAN 4.6).
  sbar   any `air.simdgroup.barrier` call (MSL simdgroup_barrier; compat.h maps no CUDA spelling to it
         any more, item SB1): on an M2 (applegpu_g14) it did not order a threadgroup-memory exchange
         between the lanes of one SIMD-group (risc0 f402661b0). Use threadgroup_barrier in uniform
         control flow, or simd_shuffle* without threadgroup memory.

usage: metal_audit.py [--sources DIR ...] [--json FILE] [--report-only] PATH...
  PATH: a directory of .ll files (emit_ir.sh), a .ll file, or a .metallib (disassembled with
  metal-objdump -d; every module is one kernel). --sources: where `@sp1-kernel` annotations are read
  (default: sys/metal/kernels). Exit 1 on any finding (0 with --report-only), 2 on usage errors.
"""
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = os.path.normpath(os.path.join(HERE, '..', '..', 'crates', 'sys'))
TG_LIMIT = 32768
SIMD_WIDTH = 32
QUAD_WIDTH = 4

DEF_RE = re.compile(r'^define\b.*?@("?[^\s(]+"?)\(')
CALL_RE = re.compile(r'\bcall\b[^@]*@("?[\w.$-]+"?)\((.*)\)')
GLOBAL_RE = re.compile(r'^@("?[\w.$-]+"?) = (.*?)\baddrspace\(3\) global (.*?)(?:, align (\d+))?(?:, !.*)?$')
USE_RE = re.compile(r'@("?[\w.$-]+"?)')
TYPE_DEF_RE = re.compile(r'^(%[\w.$"-]+) = type (.*)$')
MODULE_RE = re.compile(r'^0x[0-9a-f]+ -- ([\w.$]+):$')
ANNOT_RE = re.compile(r'//\s*@sp1-kernel\s+(\S+)(.*)$', re.M)
LANE_MARK_RE = re.compile(r'@sp1-lane:\s*\S')
DBG_RE = re.compile(r'!dbg !(\d+)')
LANE_FN_RE = re.compile(r'^air\.(simd_shuffle\w*|simd_broadcast\w*|quad_shuffle\w*|quad_broadcast\w*)\.')
SIMD_FN_RE = re.compile(r'^air\.(simd_|quad_)')
SBAR_FN = 'air.simdgroup.barrier'
SIMD_ARG_MD = ('air.thread_index_in_simdgroup', 'air.simdgroup_index_in_threadgroup',
               'air.threads_per_simdgroup', 'air.thread_index_in_quadgroup', 'air.quadgroup_index_in_threadgroup')


# ---- LLVM type sizes (the AIR datalayout: natural alignment, pointers 8 bytes) ----

SCALAR = {'i1': (1, 1), 'i8': (1, 1), 'i16': (2, 2), 'i32': (4, 4), 'i64': (8, 8), 'i128': (16, 16),
          'half': (2, 2), 'bfloat': (2, 2), 'float': (4, 4), 'double': (8, 8)}


def split_top(s, sep=','):
    out, depth, cur = [], 0, []
    for c in s:
        if c in '[{<(':
            depth += 1
        elif c in ']}>)':
            depth -= 1
        if c == sep and depth == 0:
            out.append(''.join(cur).strip())
            cur = []
        else:
            cur.append(c)
    if ''.join(cur).strip():
        out.append(''.join(cur).strip())
    return out


def type_size(t, types, depth=0):
    """(size, align) of LLVM type text `t`, or None when unknown."""
    t = t.strip()
    if depth > 40:
        return None
    if t in SCALAR:
        return SCALAR[t]
    if t.endswith('*') or t == 'ptr' or t.startswith('ptr '):
        return (8, 8)
    m = re.match(r'^\[(\d+) x (.*)\]$', t)
    if m:
        e = type_size(m.group(2), types, depth + 1)
        return None if e is None else (int(m.group(1)) * e[0], e[1])
    m = re.match(r'^<(\d+) x (.*)>$', t)
    if m:
        e = type_size(m.group(2), types, depth + 1)
        if e is None:
            return None
        n = int(m.group(1))
        n2 = 1
        while n2 < n:
            n2 *= 2
        return (n2 * e[0], n2 * e[0])
    packed = t.startswith('<{') and t.endswith('}>')
    if packed or (t.startswith('{') and t.endswith('}')):
        inner = t[2:-2] if packed else t[1:-1]
        off, al = 0, 1
        for f in split_top(inner):
            e = type_size(f, types, depth + 1)
            if e is None:
                return None
            a = 1 if packed else e[1]
            off = (off + a - 1) // a * a + e[0]
            al = max(al, a)
        return ((off + al - 1) // al * al, al)
    if t.startswith('%'):
        body = types.get(t)
        return None if body is None or body == 'opaque' else type_size(body, types, depth + 1)
    return None


# ---- module parsing ----

class Module:
    def __init__(self, name, text):
        self.name = name
        self.lines = text.split('\n')
        self.types = {}
        self.globals = {}     # name -> (bytes or None, type)
        self.fns = {}         # name -> (header, [instruction lines])
        self.kernels = []
        self.md = {}
        self.parse()

    def parse(self):
        cur = None
        for ln in self.lines:
            if cur is None:
                m = TYPE_DEF_RE.match(ln)
                if m:
                    self.types[m.group(1)] = m.group(2).strip()
                    continue
                m = GLOBAL_RE.match(ln)
                if m:
                    t = re.sub(r'\s+(undef|poison|zeroinitializer)$', '', m.group(3).strip())
                    self.globals[m.group(1).strip('"')] = t
                    continue
                m = DEF_RE.match(ln)
                if m and ln.rstrip().endswith('{'):
                    cur = m.group(1).strip('"')
                    self.fns[cur] = (ln, [])
                    continue
                if ln.startswith('!') and ' = ' in ln:
                    k, v = ln.split(' = ', 1)
                    if k[1:].isdigit():
                        self.md[int(k[1:])] = v
                    elif k == '!air.kernel':
                        self.kernel_nodes = [int(x) for x in re.findall(r'!(\d+)', v)]
                continue
            if ln.startswith('}'):
                cur = None
                continue
            s = ln.strip()
            if s and not s.startswith(';'):
                self.fns[cur][1].append(s)
        for n in getattr(self, 'kernel_nodes', []):
            v = self.md.get(n, '')
            m = re.search(r'\)\* @("?[\w.$-]+"?), ', v) or re.search(r'@("?[\w.$-]+"?)', v)
            if m:
                self.kernels.append((m.group(1).strip('"'), v))

    def tg_bytes(self, name):
        t = self.globals[name]
        e = type_size(t, self.types)
        return None if e is None else e[0]

    def reach(self, kernel):
        """Functions reachable from `kernel` (itself included) that this module defines."""
        seen, todo = set(), [kernel]
        while todo:
            f = todo.pop()
            if f in seen or f not in self.fns:
                continue
            seen.add(f)
            for ins in self.fns[f][1]:
                for m in CALL_RE.finditer(ins):
                    c = m.group(1).strip('"')
                    if c in self.fns:
                        todo.append(c)
        return seen

    def arg_md(self, kernel_md):
        """{arg index: attribute name} from a kernel's !air.kernel node."""
        out = {}
        ids = re.findall(r'!(\d+)', kernel_md)
        for i in ids:
            for j in re.findall(r'!(\d+)', self.md.get(int(i), '')):
                v = self.md.get(int(j), '')
                m = re.match(r'^!\{i32 (\d+), !"(air\.[\w.]+)"', v)
                if m:
                    out[int(m.group(1))] = m.group(2)
        return out


SDK_PARTS = ('.xctoolchain/', '/usr/metal/', '/lib/clang/', '.sdk/', '/usr/include/')


def _loc(mod, n):
    """((file, line), inlinedAt node or None) of DILocation !n."""
    s = mod.md.get(n, '')
    line = re.search(r'\bline: (\d+)', s)
    inl = re.search(r'\binlinedAt: !(\d+)', s)
    scope = re.search(r'\bscope: !(\d+)', s)
    seen, path = 0, None
    while scope and seen < 50:
        seen += 1
        ss = mod.md.get(int(scope.group(1)), '')
        fl = re.search(r'\bfile: !(\d+)', ss)
        if fl:
            fs = mod.md.get(int(fl.group(1)), '')
            fn = re.search(r'filename: "([^"]*)"', fs)
            dr = re.search(r'directory: "([^"]*)"', fs)
            if fn:
                path = fn.group(1)
                if not os.path.isabs(path) and dr:
                    path = os.path.join(dr.group(1), path)
            break
        scope = re.search(r'\bscope: !(\d+)', ss)
    loc = (path, int(line.group(1)) if line else None) if path else None
    return loc, int(inl.group(1)) if inl else None


def dbg_loc(mod, ins):
    """(file, line) of an instruction's !dbg location, or None: the innermost location in the
    project's own sources, i.e. not the toolchain's or SDK's headers (an SDK function inlined into
    our code reports the line that called it)."""
    m = DBG_RE.search(ins)
    if not m:
        return None
    n, first, hops = int(m.group(1)), None, 0
    while n is not None and hops < 64:
        hops += 1
        loc, n = _loc(mod, n)
        if loc is None:
            continue
        first = first or loc
        if not any(x in loc[0] for x in SDK_PARTS):
            return loc
    return first


# ---- value ranges for lane operands ----

INT_RE = re.compile(r'^-?\d+$')


def bound(v, defs, arg_bounds, seen=None):
    """An upper bound of the unsigned value `v` (SSA name or literal) in a function, or None."""
    v = v.strip()
    if INT_RE.match(v):
        n = int(v)
        return n if n >= 0 else None
    if v in arg_bounds:
        r = arg_bounds[v]
        return r() if callable(r) else r
    seen = set() if seen is None else seen
    if v in seen or v not in defs:
        return None
    seen = seen | {v}
    rhs = defs[v]

    def b(x):
        return bound(x, defs, arg_bounds, seen)

    m = re.match(r'^(and|or|xor|add|mul|urem|udiv|lshr|shl)(?: nuw| nsw| exact| disjoint)* (i\d+) ([^,]+), (.+)$', rhs)
    if m:
        op, bits, x, y = m.group(1), int(m.group(2)[1:]), m.group(3), m.group(4).split(',')[0]
        top = (1 << bits) - 1
        bx, by = b(x), b(y)
        if op == 'and':
            cand = [z for z in (bx, by) if z is not None]
            return min(cand) if cand else None
        if op in ('or', 'xor'):
            if bx is None or by is None:
                return None
            hi = max(bx, by)
            p = 1
            while p <= hi:
                p *= 2
            return min(p - 1, top)
        if op == 'urem':
            return None if by is None or by == 0 else min(by - 1, top) if INT_RE.match(y.strip()) else (
                min(by - 1, top) if by else None)
        if op == 'udiv':
            return bx if bx is not None else None
        if op == 'lshr':
            if INT_RE.match(y.strip()):
                return (bx if bx is not None else top) >> int(y)
            return bx
        if op in ('add', 'mul', 'shl'):
            if bx is None or by is None:
                return None
            r = bx + by if op == 'add' else bx * by if op == 'mul' else bx << by
            return r if r <= top else None
    m = re.match(r'^(zext|trunc|bitcast) (i\d+) ([^ ]+) to (i\d+)', rhs)
    if m:
        bx = b(m.group(3))
        to = (1 << int(m.group(4)[1:])) - 1
        if m.group(1) == 'trunc':
            return to if bx is None else min(bx, to)
        return bx
    m = re.match(r'^select i1 [^,]+, (i\d+) ([^,]+), (i\d+) (.+)$', rhs)
    if m:
        bx, by = b(m.group(2)), b(m.group(4))
        return None if bx is None or by is None else max(bx, by)
    m = re.match(r'^phi (i\d+) (.*)$', rhs)
    if m:
        vals = re.findall(r'\[ ([^,]+), %[\w.$-]+ \]', m.group(2))
        bs = [b(x) for x in vals]
        return None if not bs or any(x is None for x in bs) else max(bs)
    # -O0: a value kept in a private slot (alloca) is bounded by every value stored into it.
    m = re.match(r'^load (i\d+), (?:i\d+\*|ptr) (%[\w.$-]+)', rhs)
    if m and defs.get(m.group(2), '').startswith('alloca '):
        vals = defs.get('@stores ' + m.group(2), [])
        bs = [b(x) for x in vals]
        return None if not bs or any(x is None for x in bs) else max(bs)
    m = re.match(r'^(?:tail )?call (i\d+) @air\.get_simdgroup_size\b', rhs)
    if m:
        return SIMD_WIDTH
    return None


def params(header):
    """[(type text, %name)] of a `define` line."""
    inner = header[header.index('(', header.index('@')) + 1:header.rindex(')')]
    out = []
    for p in split_top(inner):
        names = re.findall(r'(%[\w.$-]+)\s*$', p)
        out.append((p, names[0] if names else None))
    return out


class Ranges:
    """Value bounds per function of one kernel's call graph. A parameter of a helper is bounded by
    its arguments at every call site in the module (interprocedural, depth-limited), so a helper
    such as `shfl_bfly(uint mask)` that stays out of line (-O0, compiler-inlining variants) is
    checked against its callers' masks."""

    def __init__(self, mod, kernel, kmd, fns):
        self.mod, self.kernel, self.fns = mod, kernel, fns
        self.argmd = mod.arg_md(kmd)
        self.defs, self.params, self.calls = {}, {}, defaultdict(list)
        for f, (header, insts) in mod.fns.items():
            d = {}
            for ins in insts:
                m = re.match(r'^(%[\w.$-]+) = (.*)$', ins)
                if m:
                    r = re.sub(r'^(tail |musttail |notail )', '', m.group(2))
                    d[m.group(1)] = DBG_RE.sub('', r).rstrip(', ')
                st = re.match(r'^store (i\d+) ([^,]+), (?:i\d+\*|ptr) (%[\w.$-]+)', ins)
                if st:
                    d.setdefault('@stores ' + st.group(3), []).append(st.group(2).strip())
                c = CALL_RE.search(ins)
                if c and c.group(1).strip('"') in mod.fns and f in fns:
                    self.calls[c.group(1).strip('"')].append((f, split_top(DBG_RE.sub('', c.group(2)))))
            self.defs[f] = d
            self.params[f] = [n for _t, n in params(header)]
        self.active = set()

    def arg_bounds(self, f):
        out = {}
        for i, name in enumerate(self.params[f]):
            if not name:
                continue
            if f == self.kernel:
                a = self.argmd.get(i)
                if a == 'air.thread_index_in_simdgroup':
                    out[name] = SIMD_WIDTH - 1
                elif a == 'air.thread_index_in_quadgroup':
                    out[name] = QUAD_WIDTH - 1
                elif a == 'air.threads_per_simdgroup':
                    out[name] = SIMD_WIDTH
            elif self.calls.get(f):
                out[name] = (lambda i=i: self.param_bound(f, i))
        return out

    def param_bound(self, f, i):
        if (f, i) in self.active or len(self.active) > 8:
            return None
        self.active.add((f, i))
        try:
            best = 0
            for caller, args in self.calls[f]:
                if i >= len(args):
                    return None
                b = self.bound(caller, args[i].split()[-1])
                if b is None:
                    return None
                best = max(best, b)
            return best
        finally:
            self.active.discard((f, i))

    def bound(self, f, v):
        return bound(v, self.defs[f], self.arg_bounds(f))


def lane_findings(mod, kernel, kmd, fns, sources_ok):
    out = []
    rg = Ranges(mod, kernel, kmd, fns)
    for f in sorted(fns):
        header, insts = mod.fns[f]
        for ins in insts:
            m = CALL_RE.search(ins)
            if not m:
                continue
            callee = m.group(1).strip('"')
            if not LANE_FN_RE.match(callee):
                continue
            width = QUAD_WIDTH if callee.startswith('air.quad_') else SIMD_WIDTH
            args = split_top(DBG_RE.sub('', m.group(2)))
            lane = next((a.split()[-1] for a in args[1:] if a.split()[0] == 'i16'), None)
            if lane is None:
                continue
            bd = rg.bound(f, lane)
            loc = dbg_loc(mod, ins)
            src = '%s:%s' % loc if loc else '?'
            if bd is not None and bd < width:
                continue
            if INT_RE.match(lane):
                kind, why = 'lane', 'constant %s >= %d' % (lane, width)
            else:
                kind = 'lane-unproven'
                why = 'operand %s not provably < %d%s' % (
                    lane, width, '' if bd is None else ' (bound %d)' % bd)
            waived = kind == 'lane-unproven' and loc and source_marked(loc, LANE_MARK_RE)
            out.append({'check': 'lane', 'kind': kind, 'kernel': kernel, 'fn': f, 'callee': callee,
                        'src': src, 'detail': why, 'waived': bool(waived),
                        'gate': kind == 'lane' or (not waived and loc is not None and sources_ok)})
    return out


_src_cache = {}


def source_marked(loc, rx):
    path, line = loc
    if not line:
        return False
    if path not in _src_cache:
        try:
            with open(path, errors='replace') as fh:
                _src_cache[path] = fh.read().split('\n')
        except OSError:
            _src_cache[path] = []
    src = _src_cache[path]
    return any(1 <= k <= len(src) and rx.search(src[k - 1]) for k in (line, line - 1))


def read_annotations(dirs):
    """{kernel: {'tg': bytes, 'simd32': bool, 'where': file:line}} from `// @sp1-kernel` lines."""
    out = {}
    for d in dirs:
        for r, _, fs in os.walk(d):
            for x in sorted(fs):
                if not x.endswith('.metal'):
                    continue
                p = os.path.join(r, x)
                with open(p, errors='replace') as fh:
                    text = fh.read()
                for m in ANNOT_RE.finditer(text):
                    fields = m.group(2).split()
                    tg = 0
                    for f in fields:
                        if f.startswith('tg='):
                            try:
                                tg = int(f[3:], 0)
                            except ValueError:
                                tg = None
                    out[m.group(1)] = {'tg': tg, 'simd32': 'simd32' in fields,
                                       'where': '%s:%d' % (p, text.count('\n', 0, m.start()) + 1)}
    return out


def audit_module(mod, ann, sources_ok):
    """[(kernel, summary dict)], [findings] of one module."""
    rows, out = [], []
    for kernel, kmd in mod.kernels:
        fns = mod.reach(kernel)
        used = set()
        for f in fns:
            for ins in mod.fns[f][1]:
                for u in USE_RE.findall(ins):
                    u = u.strip('"')
                    if u in mod.globals:
                        used.add(u)
        sizes = {g: mod.tg_bytes(g) for g in used}
        unknown = sorted(g for g, s in sizes.items() if s is None)
        tg = sum(s for s in sizes.values() if s is not None)
        header = mod.fns[kernel][0] if kernel in mod.fns else ''
        dyn = 'addrspace(3)*' in header or ' ptr addrspace(3)' in header
        simd = sorted({m.group(1).strip('"') for f in fns for ins in mod.fns[f][1]
                       for m in [CALL_RE.search(ins)] if m and SIMD_FN_RE.match(m.group(1).strip('"'))})
        argmd = set(mod.arg_md(kmd).values())
        simd_args = sorted(a for a in argmd if a in SIMD_ARG_MD)
        i128 = sorted(f for f in fns if any(re.search(r'\bi128\b', x) for x in [mod.fns[f][0]] + mod.fns[f][1]))
        sbar = sorted({f for f in fns for ins in mod.fns[f][1]
                       for m in [CALL_RE.search(ins)] if m and m.group(1).strip('"') == SBAR_FN})
        a = ann.get(kernel)
        rows.append({'kernel': kernel, 'module': mod.name, 'tg': tg, 'tg_globals': len(used),
                     'dyn': dyn, 'simd_calls': len(simd), 'annotated': a is not None,
                     'ann_tg': a['tg'] if a else None, 'simd32': a['simd32'] if a else None})

        def add(check, detail, gate=True, **kw):
            d = {'check': check, 'kind': check, 'kernel': kernel, 'fn': kernel, 'src': mod.name,
                 'detail': detail, 'gate': gate, 'waived': False}
            d.update(kw)
            out.append(d)

        if unknown:
            add('tg', 'cannot size threadgroup global(s) %s' % ', '.join(unknown))
        if tg > TG_LIMIT:
            add('tg', 'static threadgroup memory %d bytes > %d' % (tg, TG_LIMIT))
        if a is not None:
            if a['tg'] is None:
                add('tg', 'annotation tg= is not a number (%s)' % a['where'])
            elif a['tg'] < tg:
                add('tg', 'annotation tg=%d (%s) is below the IR\'s %d bytes' % (a['tg'], a['where'], tg))
            if (simd or simd_args) and not a['simd32']:
                add('simd32', 'uses %s but the annotation (%s) has no simd32' % (
                    ', '.join((simd + simd_args)[:4]), a['where']))
        for f in i128:
            add('i128', 'i128 in %s' % f, fn=f)
        for f in sbar:
            add('sbar', 'simdgroup_barrier in %s: it does not order threadgroup memory between lanes on '
                'every Apple GPU (SB1); use threadgroup_barrier in uniform control flow or simd_shuffle' % f,
                fn=f)
        out += lane_findings(mod, kernel, kmd, fns, sources_ok)
    return rows, out


def objdump(metallib):
    for cmd in (['metal-objdump', '-d', metallib], ['xcrun', '-sdk', 'macosx', 'metal-objdump', '-d', metallib]):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
    raise RuntimeError('metal-objdump -d %s failed (source env.sh for the Metal toolchain)' % metallib)


def modules_of(path):
    """[(name, text, has_debug_locations)] for a .ll file, a dir of them, or a .metallib."""
    if os.path.isdir(path):
        out = []
        for r, _, fs in os.walk(path):
            for x in sorted(fs):
                if x.endswith('.ll'):
                    out += modules_of(os.path.join(r, x))
        return out
    if path.endswith('.metallib'):
        mods, cur, buf = [], None, []
        for line in objdump(path).split('\n'):
            m = MODULE_RE.match(line)
            if m:
                if cur:
                    mods.append((cur, '\n'.join(buf), False))
                cur, buf = '%s:%s' % (os.path.basename(path), m.group(1)), []
                continue
            if cur:
                buf.append(line)
        if cur:
            mods.append((cur, '\n'.join(buf), False))
        return mods
    with open(path, errors='replace') as fh:
        text = fh.read()
    return [(path, text, '!DILocation' in text)]


def main(argv):
    sources, js, report_only, paths = [], None, False, []
    it = iter(argv)
    for a in it:
        if a == '--sources':
            sources.append(next(it))
        elif a == '--json':
            js = next(it)
        elif a == '--report-only':
            report_only = True
        elif a.startswith('-'):
            print(__doc__, file=sys.stderr)
            return 2
        else:
            paths.append(a)
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    ann = read_annotations(sources or [os.path.join(SYS, 'metal', 'kernels')])
    rows, findings = [], []
    for p in paths:
        if not os.path.exists(p):
            print('metal_audit: no such file: %s' % p, file=sys.stderr)
            return 2
        try:
            mods = modules_of(p)
        except RuntimeError as e:
            print('metal_audit: %s' % e, file=sys.stderr)
            return 2
        for name, text, dbg in mods:
            r, f = audit_module(Module(name, text), ann, dbg)
            rows += r
            findings += f
    if not rows:
        print('metal_audit: no kernels in %s' % ' '.join(paths), file=sys.stderr)
        return 2
    print('%-44s %7s %4s %5s %5s %6s' % ('kernel', 'tg', 'dyn', 'simd', 'ann', 'simd32'))
    for r in rows:
        print('%-44s %7d %4s %5d %5s %6s' % (r['kernel'][:44], r['tg'], 'y' if r['dyn'] else '-',
                                             r['simd_calls'],
                                             '-' if r['ann_tg'] is None else r['ann_tg'],
                                             '-' if r['simd32'] is None else 'y' if r['simd32'] else 'n'))
    gated = [f for f in findings if f['gate']]
    for f in findings:
        tag = 'FAIL' if f['gate'] else 'waived' if f['waived'] else 'note'
        print('[%s %s] %s (%s) %s: %s' % (tag, f['kind'], f['kernel'], f['fn'], f['src'], f['detail']))
    cnt = defaultdict(int)
    for f in gated:
        cnt[f['check']] += 1
    mx = max(r['tg'] for r in rows)
    print('metal_audit totals: kernels=%d max_tg=%d tg=%d lane=%d simd32=%d i128=%d sbar=%d notes=%d' % (
        len(rows), mx, cnt['tg'], cnt['lane'], cnt['simd32'], cnt['i128'], cnt['sbar'],
        len(findings) - len(gated)))
    if js:
        with open(js, 'w') as fh:
            json.dump({'kernels': rows, 'findings': findings}, fh, indent=1)
    return 1 if gated and not report_only else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
