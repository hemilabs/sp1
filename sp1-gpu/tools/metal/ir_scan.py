#!/usr/bin/env python3
"""SP1 Metal port G-IR gate (docs/metal-port/PLAN.md section 4.4 and 7, item T1): scan Metal LLVM IR
(from emit_ir.sh) for the Apple GPU private-array defect shapes, i128, and cross-TU binding.

Ported from risc0's tools/metal_audit/ir_scan.py (risc0-3.1-rebased 81ee699e3); the tier analyses
A/B/C/S/Z/P are unchanged. SP1 additions (T1):
  tier I: an `i128` value or type anywhere in a module (PLAN 4.6: `__int128` crashes the AGX compiler
          service at PSO creation). One finding per function (or `<module>` for globals/declares).
  --scan-loops: every loop of the project's own MSL sources (preprocessed text, `metal -E`) must be
          reviewed for the R17 lost-store shape, by a `@sp1-loop: <reason>` comment on its line or
          the line above, or by an entry of the registry (default tools/metal/loops_reviewed.txt).
  --scan-metallib: the linked metallib (`metal-objdump -d`) against the IR of its translation units
          (emit_ir.sh, same flags): every function of each kernel's module must be a function of the
          one TU that defines the kernel, with the same instruction count (R17b: the metallib linker
          binds a shared linkonce_odr helper to the first .air that has it). Generalises risc0's
          witgen-only `witgen_tu_gen.py --scan-metallib` to every kernel. Instructions are compared
          without metadata, attribute groups, call conventions, and (T1b) with the linker's
          scalarised one-element global arrays folded (`@X.0` for `getelementptr ([1 x T], @X, 0, 0)`).
          A function that still differs is compared once more with repeated `freeze` instructions of
          the same operand folded into the first (SB1: the linker CSEs them, which renumbers every
          later value); nothing else is folded.

The original risc0 description follows.

R17 audit: scan optimized Metal LLVM IR (from emit_ir.sh) for the Apple GPU private-array defect shape.

The defect (R17 minrepro, rv32im witgen exec_ToBits_5__W): a private (alloca) array is initialised,
then a loop that is NOT unrolled calls a function that stays a call (noinline or not inlined) and stores
into the array; after the loop, the element stored in the last iteration reads back its initial value.
In the IR of the reproducer the initialisation is the C++ constructor loop over the array (a loop whose
induction variable is a POINTER phi into the alloca); the same kernel with an index-loop initialisation
(i32 phi) is correct, as is the kernel with the store before the call.

For every function the scanner finds natural loops (dominator-based back edges) and reports:
  tier A: alloca X has a pointer-phi (constructor) init loop, a later loop L calls a user function and
          stores into X after the call, and X is loaded outside L          (exact reproducer shape)
          R17b: also without the loop L (straight line): the constructor init (a pointer-phi loop
          over X, or a call of a function that runs such a loop over its pointer argument, e.g.
          an out-of-line array/struct constructor at -O0) dominates a user call that dominates a
          store into X, and X is loaded after that store (the unrolled-map/mux shape:
          default-constructed aggregate, call, element stores, read)
  tier B: as A (loop form) but X is initialised some other way (stores, memset, index loop) or not
          at all
  tier C: a loop with a user call stores into some alloca (no load of it outside the loop seen)
  tier S: (R17b, the second trigger, R17 fix round 2) an out-of-line function with an aggregate
          by-value parameter (>= 2 scalar leaves, e.g. FpExt) spills it to an alloca X, then
          writes X after or through a user call (a store after the call, or a call that takes a
          pointer into X, e.g. `lhs *= rhs` in `operator*(FpExt lhs, Fp rhs) { lhs *= rhs;
          return lhs; }`), and reads X afterwards (S/param); or such a function writes a local
          aggregate X, calls, writes X again and reads it (S/local)
  tier Z: (W7-T1, UNVALIDATED HEURISTIC, informational) Z13's reported shape: in a function with no
          user call (fully inlined), a conditional branch B whose condition is not derived from an
          induction variable of a loop around B (so it survives unrolling: a runtime guard such as
          `if (bz != 0)`) guards a region G (the blocks only reachable through one edge of B)
          containing a whole loop L (in AIR the #pragma unroll loops are still loops, with an
          llvm.loop unroll hint; the back end unrolls them) that stores into an alloca'd private
          array X (>= 2 scalar leaves); the other edge of B bypasses G, and X is loaded at or after
          a block both paths reach (the merge). Z13 saw `if (MODE == 2 && bz != 0) { for m: v[m] =
          mul(v[m], t); ... }` on a `uint v[16]` fail 7/20-19/20 in a prototype that no longer
          exists. NO GPU FAILURE OF THIS SHAPE HAS BEEN REPRODUCED: the W7-T1 rebuild
          (docs/metal-port/r17/z13, tests_r17 `r17_shape_probe_z13`) and all its variants are 0/n
          once the CPU reference has the kernel's semantics (the first rebuild's "k = n" was a
          reference bug, fix round 1). A tier-Z finding is a place to look, not a demonstrated
          defect; run_stress.sh reports it and does not gate on it.
  tier P: (P31-16, R18 section 4's deterministic miscompile) in a non-kernel (outlined) function,
          two or more DISTINCT vector loads (>= 16 bytes) from device/constant memory, at least one
          of them >= 32 bytes (e.g. `load <4 x i64>` of a `ulong4` table row pair), feed, through
          any SSA arithmetic, the stores into one private aggregate alloca (>= 4 scalar leaves;
          R18: `const uint32_t X[4][4]` built from the rows b and n); `read_in_loop` says whether
          the alloca is also loaded inside a loop (R18's exact shape: X is read in the j loop).
          R18 measured b and n both from pair loads (`r18_pmnld`) wrong on every run. On 3.1
          (P31-16) the one-pair-load-plus-one-uint4-load variants R18 found correct are wrong
          too in some chain forms, while a semantically identical variant passes, so the tier is
          deliberately wider than R18's shape: one pair load whose second row is computed from
          the first (the shipped form) is the only reviewed table-row shape. Deterministic, not
          rate-dependent like tier A/S, so a GPU stress does not cover it; the scan does.
Plus, per function, the number of loops that contain a user call ("call loops"); a user call is a call
to anything but llvm.* / air.* intrinsics. "Dominates" is per instruction (block dominance, or
earlier in the same block), so the arms of an if/else do not combine into a shape.

usage: ir_scan.py [--json out.json] [--tiers ABCSPZI] [--fail-tiers ASPI] [--jobs N] <dir-or-.ll>...
       ir_scan.py --scan-loops [--registry FILE] [--root DIR] <preprocessed .i file or dir>...
       ir_scan.py --scan-metallib [--objdump TEXT] METALLIB IR_DIR
  --fail-tiers T: exit status 1 if any finding of a tier in T is reported (a test gate).
  --jobs N (or IR_SCAN_JOBS): scan N files in parallel processes (default 1; the -O0 IR of the
          rv32im/recursion TUs is ~3 GB of text, ~2-3 GB of Python memory per large file).
Pure stdlib; run with python3 -I.
"""
import json
import multiprocessing
import os
import re
import subprocess
import sys
from collections import defaultdict

DEF_RE = re.compile(r'^define\b.*?@("?[^\s(]+"?)\(')
LABEL_RE = re.compile(r'^([\w.$-]+):')
VAL_RE = re.compile(r'%[\w.$-]+')
CALL_RE = re.compile(r'\b(?:tail |musttail |notail )?call\b.*?@("?[\w.$-]+"?)\(')
DBG_RE = re.compile(r'!dbg !(\d+)')
TIERS = 'ABCSZPI'  # totals order (P31-16: P appended; SP1 T1: I appended, so column parsers keep working)
I128_RE = re.compile(r'\bi128\b')


def parse_metadata(lines):
    md = {}
    for ln in lines:
        if ln.startswith('!') and ' = ' in ln:
            k, v = ln.split(' = ', 1)
            if k[1:].isdigit():
                md[int(k[1:])] = v
    return md


def md_field(s, name):
    m = re.search(r'\b' + name + r': (!?\d+|"[^"]*")', s)
    return m.group(1) if m else None


def loc_of(md, n, cache):
    """(file, line) of DILocation !n (innermost), or None."""
    if n in cache:
        return cache[n]
    res = None
    s = md.get(n, '')
    if 'DILocation' in s:
        line = md_field(s, 'line')
        scope = md_field(s, 'scope')
        f = None
        seen = 0
        while scope and seen < 50:
            seen += 1
            ss = md.get(int(scope[1:]), '')
            fl = md_field(ss, 'file')
            if fl:
                fs = md.get(int(fl[1:]), '')
                fn = md_field(fs, 'filename')
                f = fn.strip('"') if fn else None
                break
            scope = md_field(ss, 'scope')
        res = (f, int(line) if line else None)
    cache[n] = res
    return res


class Fn:
    def __init__(self, name, header=''):
        self.name = name
        self.header = header    # the `define ... {` line
        self.blocks = []        # [label]
        self.insts = {}         # label -> [line]
        self.succ = {}


def parse_functions(lines):
    fns = []
    cur = None
    label = None
    for ln in lines:
        if cur is None:
            m = DEF_RE.match(ln)
            if m and ln.rstrip().endswith('{'):
                cur = Fn(m.group(1).strip('"'), ln)
                label = '%entry'
                cur.blocks.append(label)
                cur.insts[label] = []
            continue
        if ln.startswith('}'):
            fns.append(cur)
            cur = None
            continue
        m = LABEL_RE.match(ln)
        if m and not ln.startswith(' '):
            label = '%' + m.group(1)
            cur.blocks.append(label)
            cur.insts[label] = []
            continue
        s = ln.strip()
        if s and not s.startswith(';'):
            cur.insts[label].append(s)
    for f in fns:
        for b in f.blocks:
            term = f.insts[b][-1] if f.insts[b] else ''
            succ = []
            if term.startswith('br ') or term.startswith('switch ') or term.startswith('indirectbr'):
                succ = re.findall(r'label (%[\w.$-]+)', term)
            elif term.startswith('switch'):
                pass
            # switch spans several lines in LLVM text: collect labels from all trailing lines
            if not succ:
                for s in reversed(f.insts[b][-64:]):
                    succ += re.findall(r'label (%[\w.$-]+)', s)
                    if s.startswith('switch'):
                        break
                else:
                    succ = [x for s in f.insts[b][-1:] for x in re.findall(r'label (%[\w.$-]+)', s)]
            f.succ[b] = list(dict.fromkeys(succ))
    return fns


def dominators(f):
    blocks = f.blocks
    idx = {b: i for i, b in enumerate(blocks)}
    preds = defaultdict(list)
    for b in blocks:
        for s in f.succ[b]:
            if s in idx:
                preds[s].append(b)
    # reverse postorder
    order, seen = [], set()
    stack = [(blocks[0], iter(f.succ[blocks[0]]))]
    seen.add(blocks[0])
    while stack:
        b, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            order.append(b)
            stack.pop()
        elif nxt in idx and nxt not in seen:
            seen.add(nxt)
            stack.append((nxt, iter(f.succ[nxt])))
    rpo = list(reversed(order))
    rpo_i = {b: i for i, b in enumerate(rpo)}
    idom = {rpo[0]: rpo[0]}

    def intersect(a, b):
        while a != b:
            while rpo_i[a] > rpo_i[b]:
                a = idom[a]
            while rpo_i[b] > rpo_i[a]:
                b = idom[b]
        return a
    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            ps = [p for p in preds[b] if p in idom]
            if not ps:
                continue
            new = ps[0]
            for p in ps[1:]:
                new = intersect(p, new)
            if idom.get(b) != new:
                idom[b] = new
                changed = True
    return idom, preds, rpo_i


def dominates(idom, a, b):
    while True:
        if a == b:
            return True
        nb = idom.get(b)
        if nb is None or nb == b:
            return False
        b = nb


def natural_loops(f):
    idom, preds, rpo_i = dominators(f)
    loops = defaultdict(set)
    for b in f.blocks:
        if b not in idom:
            continue
        for s in f.succ[b]:
            if s in idom and dominates(idom, s, b):
                body = loops[s]
                body.add(s)
                work = [b]
                while work:
                    x = work.pop()
                    if x in body:
                        continue
                    body.add(x)
                    work.extend(p for p in preds[x] if p in idom)
    return loops


def user_call(s):
    m = CALL_RE.search(s)
    if not m:
        return None
    name = m.group(1).strip('"')
    if name.startswith('llvm.') or name.startswith('air.'):
        return None
    return name


def lhs(s):
    if s.startswith('%') and ' = ' in s:
        return s.split(' = ', 1)[0]
    return None


def loop_md(f, body, md):
    """llvm.loop hints (strings) on the loop's latch branches."""
    out = set()
    for b in body:
        for s in f.insts[b][-1:]:
            m = re.search(r'!llvm\.loop !(\d+)', s)
            if not m:
                continue
            node = md.get(int(m.group(1)), '')
            for ref in re.findall(r'!(\d+)', node):
                for st in re.findall(r'!"([^"]+)"', md.get(int(ref), '')):
                    out.add(st.replace('llvm.loop.', ''))
    return sorted(out)


TYPE_RE = re.compile(r'^(%[\w."$:<>, -]+|%"[^"]+") = type (.*)$')


def parse_types(lines):
    """%name -> its body text (`{ ... }`, `<{ ... }>` or `opaque`)."""
    out = {}
    for ln in lines:
        m = TYPE_RE.match(ln)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def split_type_list(t):
    """'i32, [4 x %class.Fp], { i32 }' -> top-level items."""
    out, depth, cur = [], 0, ''
    for c in t:
        if c in '[{<(':
            depth += 1
        elif c in ']}>)':
            depth -= 1
        if c == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += c
    if cur.strip():
        out.append(cur.strip())
    return out


def leaves(t, types, depth=0):
    """Scalar leaves of an IR type (pointers count 1; 0 for unknown/opaque)."""
    t = t.strip()
    if depth > 40:
        return 0
    if t.endswith('*'):
        return 1
    m = re.match(r'^\[(\d+) x (.*)\]$', t)
    if m:
        return int(m.group(1)) * leaves(m.group(2), types, depth + 1)
    m = re.match(r'^<?\{(.*)\}>?$', t)
    if m:
        return sum(leaves(x, types, depth + 1) for x in split_type_list(m.group(1)))
    if t.startswith('%'):
        body = types.get(t)
        return leaves(body, types, depth + 1) if body and body != 'opaque' else 0
    if re.match(r'^(i\d+|half|float|double|<\d+ x [^>]+>)$', t):
        return 1
    return 0


def fn_params(header):
    """[(type, '%N')] of a `define` line (attributes dropped)."""
    m = re.search(r'@"?[^\s(]+"?\((.*)\)[^)]*\{\s*$', header)
    if not m:
        return []
    out = []
    for item in split_type_list(m.group(1)):
        nm = re.search(r'(%[\w.$-]+)\s*$', item)
        if not nm:
            continue
        ty = item[:nm.start()].strip()
        # drop parameter attributes (noundef, byval(...), ...) after the type
        tm = re.match(r'^((?:\[[^\]]*\]|<?\{[^}]*\}>?|%"[^"]+"|%[\w.$:-]+|i\d+|float|half|double)'
                      r'(?:\s*addrspace\(\d+\))?\**)', ty)
        out.append((tm.group(1) if tm else ty.split(' ')[0], nm.group(1), ty))
    return out


def fn_ret(header):
    m = re.match(r'^define\s+((?:\w+\s+)*)(.*?)\s+@', header)
    if not m:
        return ''
    ret = m.group(2)
    for kw in ('noundef', 'nonnull', 'zeroext', 'signext', 'inreg', 'fastcc', 'dso_local'):
        ret = re.sub(r'\b%s\b' % kw, '', ret)
    ret = re.sub(r'\b(?:align|dereferenceable(?:_or_null)?)\(?\s*\d+\)?', '', ret)
    return ret.strip()


def call_args(s):
    """Value tokens passed in a call's argument list."""
    m = CALL_RE.search(s)
    if not m:
        return []
    o = s.find('(', m.end() - 1)
    return VAL_RE.findall(s[o:])


def derive(f, roots, through_calls=False):
    """value -> root for every pointer derived (gep/bitcast/phi/select/addrspacecast) from roots;
    also through a pointer slot (-O0: `store %p, %slot` then `load %slot`) and, with
    through_calls, a pointer returned by a call that takes a derived pointer (-O0:
    `r0::array::operator[](this, i)`)."""
    derived = {r: r for r in roots}
    defs = {}
    slots = {}
    for b in f.blocks:
        for s in f.insts[b]:
            v = lhs(s)
            if v:
                defs[v] = s
    stores = [s for b in f.blocks for s in f.insts[b] if s.startswith('store ') and '*' in s]
    changed = True
    while changed:
        changed = False
        for s in stores:
            parts = split_type_list(s[len('store '):].split(', align')[0])
            if len(parts) >= 2 and parts[0].rstrip().endswith('*') is False and '*' in parts[0]:
                vt, pt = VAL_RE.findall(parts[0]), VAL_RE.findall(parts[1])
                if vt and pt and vt[-1] in derived and pt[-1] not in slots and \
                        ' = alloca ' in defs.get(pt[-1], ''):
                    slots[pt[-1]] = derived[vt[-1]]
                    changed = True
        for v, s in defs.items():
            if v in derived:
                continue
            rhs = s.split(' = ', 1)[1]
            op = rhs.split(' ', 1)[0]
            if op in ('getelementptr', 'bitcast', 'phi', 'select', 'addrspacecast'):
                for t in VAL_RE.findall(rhs):
                    if t in derived:
                        derived[v] = derived[t]
                        changed = True
                        break
            elif op == 'load' and '*' in rhs.split(',', 1)[0]:
                for t in VAL_RE.findall(rhs):
                    if t in slots:
                        derived[v] = slots[t]
                        changed = True
                        break
            elif through_calls and CALL_RE.search(s) and user_call(s):
                rt = rhs.split('@', 1)[0]
                if '*' in rt:
                    for t in call_args(s):
                        if t in derived:
                            derived[v] = derived[t]
                            changed = True
                            break
    return derived


def writer_functions(fns):
    """Functions that write memory reached from a pointer parameter (a store or memcpy/memset
    destination derived from one, or such a pointer passed to a writer), e.g. FpExt::operator*=
    or Fp::operator=; not r0::array::operator[] (returns a pointer, writes nothing)."""
    info = {}
    for f in fns:
        params = [n for t, n, _ in fn_params(f.header) if t.endswith('*')]
        if not params:
            info[f.name] = (False, [])
            continue
        d = derive(f, params)
        own, calls = False, []
        for b in f.blocks:
            for s in f.insts[b]:
                if s.startswith('store '):
                    parts = split_type_list(s[len('store '):].split(', align')[0])
                    if len(parts) >= 2 and any(t in d for t in VAL_RE.findall(parts[1])):
                        own = True
                elif 'llvm.memcpy' in s or 'llvm.memmove' in s or 'llvm.memset' in s:
                    toks = VAL_RE.findall(s.split('(', 1)[1] if '(' in s else '')
                    if toks and toks[0] in d:
                        own = True
                else:
                    c = user_call(s)
                    if c and any(t in d for t in call_args(s)):
                        calls.append(c)
        info[f.name] = (own, calls)
    out = {n for n, (own, _) in info.items() if own}
    changed = True
    while changed:
        changed = False
        for n, (own, calls) in info.items():
            if n not in out and any(c in out or c not in info for c in calls):
                out.add(n)
                changed = True
    return out, set(info)


def init_functions(fns):
    """R17b: functions that run a pointer-phi loop over (memory reached from) a pointer
    parameter, e.g. an out-of-line array or struct constructor at -O0, or call one with such a
    pointer; their call on an alloca counts as a constructor-loop init (tier A)."""
    info = {}
    for f in fns:
        params = [n for t, n, _ in fn_params(f.header) if t.endswith('*')]
        if not params:
            continue
        d = derive(f, params)
        loops = natural_loops(f) if any(' = phi ' in s for b in f.blocks for s in f.insts[b]) else {}
        inloop = set(b for body in loops.values() for b in body)
        own = False
        calls = []
        for b in f.blocks:
            for s in f.insts[b]:
                v = lhs(s)
                if v and v in d and ' = phi ' in s and b in inloop and \
                        '*' in s.split(' = phi ', 1)[1].split('[')[0]:
                    own = True
                c = user_call(s)
                if c and any(t in d for t in call_args(s)):
                    calls.append(c)
        info[f.name] = (own, calls)
    out = {n for n, (own, _) in info.items() if own}
    changed = True
    while changed:
        changed = False
        for n, (own, calls) in info.items():
            if n not in out and any(c in out for c in calls):
                out.add(n)
                changed = True
    return out


class DomTree:
    def __init__(self, f):
        self.idom, self.preds, _ = dominators(f)
        kids = defaultdict(list)
        for b, p in self.idom.items():
            if b != p:
                kids[p].append(b)
        self.pre, self.post = {}, {}
        root = f.blocks[0]
        n = 0
        stack = [(root, 0)]
        while stack:
            b, st = stack.pop()
            if st == 0:
                self.pre[b] = n
                n += 1
                stack.append((b, 1))
                for k in kids[b]:
                    stack.append((k, 0))
            else:
                self.post[b] = n
                n += 1
        self.succ = f.succ
        self._reach = {}

    def dom(self, a, b):
        """block a dominates block b (reflexive)."""
        if a not in self.pre or b not in self.pre:
            return False
        return self.pre[a] <= self.pre[b] and self.post[b] <= self.post[a]

    def before(self, p, q):
        """instruction p=(block, i) dominates instruction q (strictly before it)."""
        if p[0] == q[0]:
            return p[1] < q[1]
        return self.dom(p[0], q[0])

    def reach_blocks(self, b):
        """blocks reachable from the successors of b."""
        r = self._reach.get(b)
        if r is None:
            r, work = set(), list(self.succ.get(b, []))
            while work:
                x = work.pop()
                if x in r:
                    continue
                r.add(x)
                work.extend(self.succ.get(x, []))
            self._reach[b] = r
        return r

    def reaches(self, p, q):
        """some path runs from instruction p to instruction q."""
        if p[0] == q[0] and p[1] < q[1]:
            return True
        return q[0] in self.reach_blocks(p[0])


def straight_line(f, md, types, init_fns, loop_seen, writers=None, defined=None):
    """R17b: tier A without a loop (constructor init -> user call -> store -> load, each
    dominating the next, the load reachable) and tier S (the second trigger shape)."""
    allocas = {}
    for b in f.blocks:
        for s in f.insts[b]:
            v = lhs(s)
            if v and ' = alloca ' in s:
                allocas[v] = s.split(' = alloca ', 1)[1].split(',')[0].strip()
    if not allocas:
        return []
    params = fn_params(f.header)
    agg_params = {n: t for t, n, _ in params if not t.endswith('*') and leaves(t, types) >= 2}
    byval_params = {n: t for t, n, full in params if 'byval' in full}
    ret = fn_ret(f.header)
    agg_sig = bool(agg_params or byval_params) or (leaves(ret, types) >= 2 and not ret.endswith('*'))
    d = derive(f, list(allocas), through_calls=True)
    loops = natural_loops(f) if any(' = phi ' in s for b in f.blocks for s in f.insts[b]) else {}
    loop_of = {}
    for h, body in loops.items():
        for b in body:
            loop_of.setdefault(b, set()).add(h)
    ev = defaultdict(lambda: {'init': [], 'write': [], 'cwrite': [], 'read': [], 'pinit': [],
                              'whole': []})
    writers = writers or set()
    defined = defined or set()
    calls = []   # (pos, callee, set(roots it takes))
    for b in f.blocks:
        for i, s in enumerate(f.insts[b]):
            pos = (b, i)
            v = lhs(s)
            if v and v in d and ' = phi ' in s and '*' in s.split(' = phi ', 1)[1].split('[')[0] \
                    and b in loop_of:
                ev[d[v]]['init'].append(pos)
            if s.startswith('store '):
                rest = s[len('store '):]
                parts = split_type_list(rest.split(', align')[0].split(', !')[0])
                if len(parts) >= 2:
                    ptoks = [t for t in VAL_RE.findall(parts[1]) if t in d]
                    if ptoks:
                        root = d[ptoks[-1]]
                        ev[root]['write'].append(pos)
                        vt = VAL_RE.findall(parts[0])
                        if vt and vt[-1] in agg_params:
                            ev[root]['pinit'].append(pos)
                        elif leaves(parts[0].rsplit(' ', 1)[0], types) >= 2:
                            ev[root]['whole'].append(pos)
                continue
            if ' = load ' in s:
                for t in VAL_RE.findall(s.split(' = load ', 1)[1]):
                    if t in d:
                        ev[d[t]]['read'].append(pos)
                        break
                continue
            if 'llvm.memcpy' in s or 'llvm.memmove' in s or 'llvm.memset' in s:
                toks = VAL_RE.findall(s.split('(', 1)[1] if '(' in s else '')
                if toks and toks[0] in d:
                    ev[d[toks[0]]]['write'].append(pos)
                    if len(toks) > 1 and toks[1] in byval_params and 'llvm.memset' not in s:
                        ev[d[toks[0]]]['pinit'].append(pos)
                    elif toks[0] == d[toks[0]] or ' = bitcast ' in s:
                        ev[d[toks[0]]]['whole'].append(pos)
                if len(toks) > 1 and toks[1] in d and 'llvm.memset' not in s:
                    ev[d[toks[1]]]['read'].append(pos)
                continue
            c = user_call(s)
            if c:
                roots = {d[t] for t in call_args(s) if t in d}
                for r in roots:
                    if c in init_fns:
                        ev[r]['init'].append(pos)
                    elif c in writers or c not in defined:
                        ev[r]['cwrite'].append(pos)
                    else:
                        ev[r]['read'].append(pos)
                calls.append((pos, c, roots))
    if not ev:
        return []
    dt = DomTree(f)
    calls_by_block = defaultdict(list)
    for pos, c, roots in calls:
        calls_by_block[pos[0]].append((pos[1], c, roots))

    def call_between(p, q, x):
        """a user call not taking x, dominated by p and dominating q (p dominates q)."""
        b = q[0]
        while True:
            for i, c, roots in calls_by_block.get(b, []):
                if x in roots:
                    continue
                if (b != q[0] or i < q[1]) and (b != p[0] or i > p[1]):
                    return (b, i), c
            if b == p[0]:
                return None
            nb = dt.idom.get(b)
            if nb is None or nb == b:
                return None
            b = nb
    out = []
    for x, e in ev.items():
        if x not in allocas:
            continue
        t = allocas[x]
        found = None
        # tier A, straight line: init -> call -> store/memcpy/call-write -> read
        if x not in loop_seen:
            for ip in e['init']:
                for wp in e['write'] + e['cwrite']:
                    if wp == ip or not dt.before(ip, wp):
                        continue
                    cb = call_between(ip, wp, x)
                    if not cb:
                        continue
                    lp = next((r for r in e['read'] if dt.reaches(wp, r)), None)
                    if lp:
                        found = ('A', 'ctor-loop' if ip[0] in loop_of and
                                 ip not in [(pp[0], pp[1]) for pp in e['cwrite']] else 'ctor-call',
                                 ip, cb, wp, lp)
                        break
                if found:
                    break
        # tier S: an aggregate-signature function writes a (param-spilled) aggregate after or
        # through a call and reads it back
        if not found and agg_sig and leaves(t, types) >= 2:
            firsts = [(p, 'param') for p in e['pinit']] + \
                     [(p, 'local') for p in e['whole'] + e['init']]
            for fp, kind in firsts:
                cand = [(w, None) for w in e['cwrite'] if dt.before(fp, w)]
                for w in e['write']:
                    if w != fp and dt.before(fp, w):
                        cb = call_between(fp, w, x)
                        if cb:
                            cand.append((w, cb))
                for w, cb in cand:
                    lp = next((r for r in e['read'] if dt.reaches(w, r)), None)
                    if lp:
                        found = ('S', kind, fp, cb or (w, 'write-call'), w, lp)
                        break
                if found:
                    break
        if not found:
            continue
        tier, init, ip, cb, wp, lp = found
        sline = f.insts[wp[0]][wp[1]]
        out.append({
            'loop_md': [], 'loop_blocks': 0, 'tier': tier, 'fn': f.name, 'loop': '-',
            'alloca': x, 'type': t, 'init': init, 'store_after_call': True, 'var_index': False,
            'read_after_loop': True, 'calls': [cb[1]] if isinstance(cb[1], str) and cb[1] != 'write-call'
            else [user_call(sline) or 'write-call'], 'store': sline,
            'n_stores': len(e['write']) + len(e['cwrite']), 'shape': 'straight-line',
        })
    return out


def analyse(f, md=None):
    # alloca-derived pointers
    allocas = {}
    derived = {}
    defs = {}
    for b in f.blocks:
        for i, s in enumerate(f.insts[b]):
            v = lhs(s)
            if v:
                defs[v] = (b, i, s)
                if ' = alloca ' in s:
                    allocas[v] = s.split(' = alloca ', 1)[1].split(',')[0]
                    derived[v] = v
    changed = True
    while changed:
        changed = False
        for v, (b, i, s) in defs.items():
            if v in derived:
                continue
            rhs = s.split(' = ', 1)[1]
            op = rhs.split(' ', 1)[0]
            if op in ('getelementptr', 'bitcast', 'phi', 'select', 'addrspacecast'):
                for t in VAL_RE.findall(rhs):
                    if t in derived:
                        derived[v] = derived[t]
                        changed = True
                        break
    if not allocas:
        return [], 0
    loops = natural_loops(f)
    # per alloca: init shape, ptr-phi (ctor) loops
    ctor_loop = set()
    memset = set()
    for v, (b, i, s) in defs.items():
        if v in derived and ' = phi ' in s and '*' in s.split(' = phi ', 1)[1].split('[')[0]:
            ctor_loop.add(derived[v])
    for b in f.blocks:
        for s in f.insts[b]:
            if 'llvm.memset' in s:
                for t in VAL_RE.findall(s):
                    if t in derived:
                        memset.add(derived[t])
    # loads/stores per alloca with location
    findings = []
    ncall_loops = 0
    for h, body in loops.items():
        calls = []
        for b in body:
            for i, s in enumerate(f.insts[b]):
                c = user_call(s)
                if c:
                    calls.append((b, i, c))
        if not calls:
            continue
        ncall_loops += 1
        call_blocks = defaultdict(list)
        for b, i, c in calls:
            call_blocks[b].append(i)
        stores = defaultdict(list)
        for b in body:
            for i, s in enumerate(f.insts[b]):
                if s.startswith('store '):
                    ptr = s.split(', ', 1)[1] if ', ' in s else ''
                    toks = VAL_RE.findall(ptr.split(',')[0] if ptr else '')
                    ptok = [t for t in toks if t in derived]
                    if not ptok:
                        continue
                    a = derived[ptok[-1]]
                    after = (b not in call_blocks) or any(ci < i for ci in call_blocks[b])
                    pdef = defs.get(ptok[-1], ('', 0, ''))[2]
                    varidx = (' = phi ' in pdef) or bool(re.search(r'i(?:32|64) %', pdef.split(' = ', 1)[-1]))
                    stores[a].append((b, i, s, after, varidx))
                elif 'llvm.memcpy' in s or 'llvm.memmove' in s:
                    toks = VAL_RE.findall(s.split('(', 1)[1] if '(' in s else '')
                    if toks and toks[0] in derived:
                        a = derived[toks[0]]
                        stores[a].append((b, i, s, True, False))
        for a, sts in stores.items():
            # loads of a outside the loop
            read_after = False
            for b in f.blocks:
                if b in body:
                    continue
                for s in f.insts[b]:
                    if (' = load ' in s or 'llvm.memcpy' in s) and any(
                            t in derived and derived[t] == a for t in VAL_RE.findall(s)):
                        read_after = True
                        break
                if read_after:
                    break
            after = any(x[3] for x in sts)
            if a in ctor_loop and after and read_after:
                tier = 'A'
            elif after and read_after:
                tier = 'B'
            else:
                tier = 'C'
            init = 'ctor-loop' if a in ctor_loop else ('memset' if a in memset else 'other')
            findings.append({
                'loop_md': loop_md(f, body, md or {}), 'loop_blocks': len(body),
                'tier': tier, 'fn': f.name, 'loop': h, 'alloca': a, 'type': allocas[a],
                'init': init, 'store_after_call': after, 'var_index': any(x[4] for x in sts),
                'read_after_loop': read_after, 'calls': sorted({c for _, _, c in calls}),
                'store': sts[0][2], 'n_stores': len(sts),
            })
    return findings, ncall_loops


UNROLL_HINTS = ('unroll.enable', 'unroll.full', 'unroll.count')


def guarded_update(f, md, types):
    """tier Z (Z13's shape): see the module docstring."""
    if any(user_call(x) for b in f.blocks for x in f.insts[b]):
        return []
    allocas = {}
    for b in f.blocks:
        for x in f.insts[b]:
            v = lhs(x)
            if v and ' = alloca ' in x:
                t = x.split(' = alloca ', 1)[1].split(',')[0].strip()
                if leaves(t, types) >= 2 or re.match(r'^\[\d+ x ', t):
                    allocas[v] = t
    if not allocas:
        return []
    d = derive(f, list(allocas))
    dt = DomTree(f)
    loops = natural_loops(f)
    loop_hints = {h: loop_md(f, body, md) for h, body in loops.items()}
    unroll_loops = [body for h, body in loops.items()
                    if any(any(k in hnt for k in UNROLL_HINTS) for hnt in loop_hints[h])]
    defs = {}
    for b in f.blocks:
        for x in f.insts[b]:
            v = lhs(x)
            if v:
                defs[v] = (b, x)
    # values derived from the header phis of each loop (the induction variables, folded by unrolling)
    iv_of = {}
    for h, body in loops.items():
        seeds = {lhs(x) for x in f.insts[h] if ' = phi ' in x}
        seeds.discard(None)
        der = set(seeds)
        changed = True
        while changed:
            changed = False
            for v, (b, x) in defs.items():
                if v in der or b not in body:
                    continue
                if any(t in der for t in VAL_RE.findall(x.split(' = ', 1)[1])):
                    der.add(v)
                    changed = True
        iv_of[h] = der
    stores, loads = defaultdict(list), defaultdict(list)
    for b in f.blocks:
        for i, x in enumerate(f.insts[b]):
            if x.startswith('store '):
                parts = split_type_list(x[len('store '):].split(', align')[0].split(', !')[0])
                if len(parts) >= 2:
                    pt = [t for t in VAL_RE.findall(parts[1]) if t in d]
                    if pt:
                        stores[d[pt[-1]]].append((b, i, x, pt[-1]))
            elif ' = load ' in x:
                for t in VAL_RE.findall(x.split(' = load ', 1)[1]):
                    if t in d:
                        loads[d[t]].append((b, i))
                        break
            elif 'llvm.memcpy' in x or 'llvm.memmove' in x:
                toks = VAL_RE.findall(x.split('(', 1)[1] if '(' in x else '')
                if len(toks) > 1 and toks[1] in d:
                    loads[d[toks[1]]].append((b, i))
    preds = dt.preds
    out = []
    seen = set()
    for b in f.blocks:
        term = f.insts[b][-1] if f.insts[b] else ''
        m = re.match(r'br i1 (%[\w.$-]+), label (%[\w.$-]+), label (%[\w.$-]+)', term)
        if not m:
            continue
        cond, s1, s2 = m.groups()
        if any(cond in iv_of[h] for h, body in loops.items() if b in body):
            continue
        for g0, other in ((s1, s2), (s2, s1)):
            if g0 == other or [p for p in preds[g0] if p in dt.pre] != [b]:
                continue
            region = {x for x in f.blocks if dt.dom(g0, x)}
            if other in region:
                continue
            reach_g = set()
            for x in region:
                reach_g |= dt.reach_blocks(x)
            merges = (reach_g - region) & (dt.reach_blocks(b) | {other}) & ({other} | dt.reach_blocks(other))
            if not merges:
                continue
            after = set(merges)
            for x in merges:
                after |= dt.reach_blocks(x)
            for x, sts in stores.items():
                if x not in allocas or x in seen:
                    continue
                for sb, si, sl, ptr in sts:
                    if sb not in region:
                        continue
                    # The store must be in a loop that lies entirely inside the guarded region
                    # (Z13's description: a guarded loop over v[]; a single guarded store is not
                    # matched. Unvalidated: no variant of the shape fails on the GPU, W7-T1 r1).
                    inner = [body for h, body in loops.items() if sb in body and body <= region]
                    if not inner:
                        continue
                    in_unroll = any(body in unroll_loops for body in inner)
                    ld = [(lb, li) for lb, li in loads.get(x, []) if lb in after - region]
                    if not ld:
                        continue
                    seen.add(x)
                    out.append({
                        'loop_md': sorted({h for hs in (loop_hints[h] for h, body in loops.items()
                                                        if sb in body) for h in hs}),
                        'loop_blocks': min(len(body) for body in inner), 'tier': 'Z', 'fn': f.name,
                        'loop': '-', 'alloca': x,
                        'type': allocas[x], 'init': 'guard ' + cond + ' in ' + b,
                        'store_after_call': False, 'var_index': None,  # not computed for tier Z
                        'read_after_loop': True, 'calls': [], 'store': sl,
                        'n_stores': len(sts), 'shape': 'guarded-loop-update(%s)' % (
                            'unroll hint' if in_unroll else 'no unroll hint'),
                    })
                    break
    return out


WIDE_LOAD_RE = re.compile(r'^(%[\w.$-]+) = load <(\d+) x i(\d+)>, <\d+ x i\d+> addrspace\((\d+)\)\*')


def kernel_names(lines):
    """Names in the module's !air.kernel list (the kernels; everything else is a helper)."""
    nodes = []
    for ln in lines:
        if ln.startswith('!air.kernel = '):
            nodes = [int(x) for x in re.findall(r'!(\d+)', ln.split('=', 1)[1])]
    out = set()
    if not nodes:
        return out
    want = {'!%d = ' % n for n in nodes}
    for ln in lines:
        if ln[:12].split(' = ')[0] + ' = ' in want:
            m = re.search(r'\)\* @("?[\w.$-]+"?), ', ln) or re.search(r'@("?[\w.$-]+"?)', ln)
            if m:
                out.add(m.group(1).strip('"'))
    return out


def pair_load_matrix(f, types, kernels):
    """tier P (R18 section 4): see the module docstring."""
    if f.name in kernels:
        return []
    insts = [(b, x) for b in f.blocks for x in f.insts[b]]
    src = {}  # value -> frozenset of vector-load ids (>= 16 bytes) feeding it
    wide = set()  # the >= 32-byte ones
    for b, x in insts:
        m = WIDE_LOAD_RE.match(x)
        if m and int(m.group(2)) * int(m.group(3)) >= 128 and m.group(4) != '0':
            src[m.group(1)] = frozenset([m.group(1)])
            if int(m.group(2)) * int(m.group(3)) >= 256:
                wide.add(m.group(1))
    if len(src) < 2 or not wide:
        return []
    allocas = {}
    for b, x in insts:
        v = lhs(x)
        if v and ' = alloca ' in x:
            t = x.split(' = alloca ', 1)[1].split(',')[0].strip()
            if leaves(t, types) >= 4:
                allocas[v] = t
    if not allocas:
        return []
    # forward taint over SSA operands (phi included; fixpoint for loop-carried values)
    changed = True
    while changed:
        changed = False
        for b, x in insts:
            v = lhs(x)
            if not v or ' = alloca ' in x:
                continue
            acc = src.get(v, frozenset())
            new = acc
            for t in VAL_RE.findall(x.split(' = ', 1)[1]):
                if t in src and t != v:
                    new = new | src[t]
            if new != acc:
                src[v] = new
                changed = True
    d = derive(f, list(allocas))
    feeds = defaultdict(set)
    first = {}
    for b, x in insts:
        if not x.startswith('store '):
            continue
        parts = split_type_list(x[len('store '):].split(', align')[0])
        if len(parts) < 2:
            continue
        vt, pt = VAL_RE.findall(parts[0]), VAL_RE.findall(parts[1])
        if not vt or not pt or pt[-1] not in d:
            continue
        a = d[pt[-1]]
        if vt[-1] in src:
            feeds[a] |= src[vt[-1]]
            first.setdefault(a, x)
    loops = natural_loops(f) if feeds else {}
    in_loop = set(blk for body in loops.values() for blk in body)
    out = []
    for a, ls in feeds.items():
        if len(ls) < 2 or not ls & wide:
            continue
        rd = any(bb in in_loop and x.split(' = ', 1)[-1].startswith('load ') and
                 any(t in d and d[t] == a for t in VAL_RE.findall(x.split(' = ', 1)[1]))
                 for bb, x in insts if lhs(x))
        out.append({
            'loop_md': [], 'loop_blocks': 0, 'tier': 'P', 'fn': f.name, 'loop': '-',
            'alloca': a, 'type': allocas[a], 'init': '%d vector loads (%d >= 32 B): %s' % (len(ls), len(ls & wide), ','.join(sorted(ls)[:6])),
            'store_after_call': False, 'var_index': None, 'read_after_loop': rd,
            'calls': [], 'store': first[a], 'n_stores': 0,
            'shape': 'pair-loads-into-private-matrix(read_in_loop=%s)' % rd,
        })
    return out


def demangle(names):
    if not names:
        return {}
    for tool in ('llvm-cxxfilt', 'c++filt'):
        try:
            p = subprocess.run([tool], input='\n'.join(names), capture_output=True, text=True,
                               check=True)
            out = p.stdout.splitlines()
            if len(out) == len(names):
                return dict(zip(names, out))
        except (OSError, subprocess.CalledProcessError):
            continue
    return {n: n for n in names}


def scan_file(path):
    with open(path) as fh:
        lines = fh.read().split('\n')
    md = parse_metadata(lines)
    cache = {}
    fns = parse_functions(lines)
    types = parse_types(lines)
    init_fns = init_functions(fns)
    writers, defined = writer_functions(fns)
    kernels = kernel_names(lines)
    out = i128_findings(lines)
    call_loops = 0
    for f in fns:
        fd, n = analyse(f, md)
        call_loops += n
        fd += straight_line(f, md, types, init_fns, {x['alloca'] for x in fd}, writers, defined)
        fd += guarded_update(f, md, types)
        fd += pair_load_matrix(f, types, kernels)
        for d in fd:
            m = DBG_RE.search(d['store'])
            d['src'] = loc_of(md, int(m.group(1)), cache) if m else None
            d['store'] = DBG_RE.sub('', d['store'])[:200]
            out.append(d)
    return out, len(fns), call_loops


def i128_findings(lines):
    """tier I (SP1 T1, PLAN 4.6): every function (or `<module>` for lines outside a function) whose
    IR mentions an i128 value or type."""
    out, cur, seen = [], '<module>', set()
    for ln in lines:
        m = DEF_RE.match(ln)
        if m:
            cur = m.group(1).strip('"')
        if I128_RE.search(ln) and not ln.startswith('!') and cur not in seen:
            seen.add(cur)
            out.append({
                'loop_md': [], 'loop_blocks': 0, 'tier': 'I', 'fn': cur, 'loop': '-',
                'alloca': '-', 'type': 'i128', 'init': '-', 'store_after_call': False,
                'var_index': None, 'read_after_loop': False, 'calls': [], 'n_stores': 0,
                'store': ln.strip(), 'shape': 'i128', 'src': None,
            })
        if ln.startswith('}'):
            cur = '<module>'
    return out


def _scan_one(path):
    fd, nf, ncl = scan_file(path)
    for d in fd:
        d['file'] = path
    return path, fd, nf, ncl


def main(argv):
    if argv and argv[0] == '--scan-loops':
        return main_scan_loops(argv[1:])
    if argv and argv[0] == '--scan-metallib':
        return main_scan_metallib(argv[1:])
    js = None
    tiers = 'ABCSPZI'
    fail = ''
    jobs = int(os.environ.get('IR_SCAN_JOBS', '1') or 1)
    paths = []
    it = iter(argv)
    for a in it:
        if a == '--json':
            js = next(it)
        elif a == '--tiers':
            tiers = next(it)
        elif a == '--fail-tiers':
            fail = next(it)
        elif a == '--jobs':
            jobs = int(next(it))
        else:
            paths.append(a)
    files = []
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print('ir_scan: no such file or directory: %s' % ', '.join(missing), file=sys.stderr)
        return 2
    for p in paths:
        if os.path.isdir(p):
            for r, _, fs in os.walk(p):
                files += [os.path.join(r, x) for x in fs if x.endswith('.ll')]
        else:
            files.append(p)
    if not files:
        # SP1 T1: an empty scan is an error, never a pass (an emit step that produced nothing).
        print('ir_scan: no .ll files under %s' % ', '.join(paths), file=sys.stderr)
        return 2
    allf = []
    summary = []
    if jobs > 1 and len(files) > 1:
        # largest first, so the long -O0 files do not start last
        order = sorted(files, key=lambda p: -os.path.getsize(p))
        with multiprocessing.Pool(min(jobs, len(files))) as pool:
            res = {r[0]: r for r in pool.imap_unordered(_scan_one, order)}
        results = [res[p] for p in sorted(files)]
    else:
        results = (_scan_one(p) for p in sorted(files))
    for path, fd, nf, ncl in results:
        allf += fd
        cnt = {t: sum(1 for d in fd if d['tier'] == t) for t in TIERS}
        summary.append((path, nf, ncl, cnt))
    dm = demangle(sorted({d['fn'] for d in allf} | {c for d in allf for c in d['calls']}))
    # P31-16: tier P is the last column, so the A/B/C/S/Z columns keep their positions ($4..$8).
    # SP1 T1: tier I is appended after P.
    print('%-70s %6s %6s %4s %4s %4s %4s %4s %4s %4s' % ('file', 'fns', 'cloops', 'A', 'B', 'C', 'S', 'Z', 'P',
                                                         'I'))
    for path, nf, ncl, cnt in summary:
        print('%-70s %6d %6d %4d %4d %4d %4d %4d %4d %4d' % (os.path.relpath(path)[-70:], nf, ncl, cnt['A'],
                                                             cnt['B'], cnt['C'], cnt['S'], cnt['Z'], cnt['P'],
                                                             cnt['I']))
    for d in allf:
        if d['tier'] not in tiers:
            continue
        src = '%s:%s' % d['src'] if d['src'] else '?'
        print('\n[%s] %s\n  fn    %s\n  src   %s\n  alloca %s %s init=%s var_index=%s n_stores=%d loop=%s%s\n'
              '  calls %s\n  store %s' % (
                  d['tier'], os.path.relpath(d['file']), dm.get(d['fn'], d['fn'])[:200], src,
                  d['alloca'], d['type'], d['init'], d['var_index'], d['n_stores'], ','.join(d['loop_md']) or '-',
                  ' shape=' + d['shape'] if d.get('shape') else '',
                  ', '.join(dm.get(c, c)[:80] for c in d['calls'][:4]), d['store']))
    tot = {t: sum(c[t] for _p, _n, _c, c in summary) for t in TIERS}
    print('\nir_scan totals: files=%d %s' % (len(summary), ' '.join('%s=%d' % (t, tot[t]) for t in TIERS)))
    if js:
        with open(js, 'w') as fh:
            json.dump(allf, fh, indent=1, default=str)
    bad = [d for d in allf if d['tier'] in fail]
    if bad:
        print('\nir_scan: %d finding(s) of tier(s) %s' % (len(bad), fail), file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------------------------
# SP1 T1: --scan-loops (every loop of the own MSL sources reviewed) and --scan-metallib (no
# cross-TU binding in the linked library). Pure stdlib, like the rest of the file.

HERE = os.path.dirname(os.path.abspath(__file__))
SP1_GPU_ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
DEFAULT_REGISTRY = os.path.join(HERE, 'loops_reviewed.txt')
LINEMARK_RE = re.compile(r'^#\s*(\d+)\s+"([^"]*)"')
LOOP_HEAD_RE = re.compile(r'\b(for|while)\s*\(')
DO_RE = re.compile(r'\bdo\s*\{')
LOOP_MARK_RE = re.compile(r'@sp1-loop:\s*\S')


def mask_code(t):
    """`t` with comments and string/char literals replaced by spaces (offsets and newlines kept)."""
    out = list(t)
    i, n = 0, len(t)
    while i < n:
        c = t[i]
        if t.startswith('//', i):
            j = t.find('\n', i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = ' '
            i = j
        elif t.startswith('/*', i):
            j = t.find('*/', i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != '\n':
                    out[k] = ' '
            i = j
        elif c in '"\'':
            j = i + 1
            while j < n and t[j] != c and t[j] != '\n':
                j += 2 if t[j] == '\\' else 1
            for k in range(i, min(j + 1, n)):
                if out[k] != '\n':
                    out[k] = ' '
            i = j + 1
        else:
            i += 1
    return ''.join(out)


def close_paren(t, i):
    """Index of the `)` that closes the `(` at t[i] (len(t) - 1 if unbalanced)."""
    depth = 0
    for j in range(i, len(t)):
        if t[j] == '(':
            depth += 1
        elif t[j] == ')':
            depth -= 1
            if depth == 0:
                return j
    return len(t) - 1


def norm_head(h):
    return ' '.join(h.split())


def loop_sites(pre, root):
    """{(relpath, line, head)} of the loops in preprocessed text `pre` whose source file is under
    `root` (the SDK's headers are not ours). A loop in a macro expansion is reported at the line of
    the macro use."""
    root = os.path.realpath(root)
    rel_cache = {}

    def own(path):
        if path not in rel_cache:
            r = None
            if path and not path.startswith('<'):
                a = os.path.realpath(path)
                if a == root or a.startswith(root + os.sep):
                    r = os.path.relpath(a, root)
            rel_cache[path] = r
        return rel_cache[path]

    kept, where = [], []
    cur, line = None, 0
    for ln in pre.split('\n'):
        m = LINEMARK_RE.match(ln)
        if m:
            line, cur = int(m.group(1)), m.group(2)
            kept.append('')
            where.append(None)
            continue
        r = own(cur)
        kept.append(ln if r else '')
        where.append((r, line) if r else None)
        line += 1
    text = '\n'.join(kept)
    mk = mask_code(text)
    starts, off = [], 0
    for ln in kept:
        starts.append(off)
        off += len(ln) + 1

    def site_at(pos):
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return where[lo]

    sites = set()
    for m in LOOP_HEAD_RE.finditer(mk):
        w = site_at(m.start())
        if not w:
            continue
        head = norm_head(text[m.start():close_paren(mk, m.end() - 1) + 1])
        sites.add((w[0], w[1], head))
    for m in DO_RE.finditer(mk):
        w = site_at(m.start())
        if w:
            sites.add((w[0], w[1], 'do'))
    return sites


def read_registry(path):
    """{(relpath, head): (count, reason, lineno)} of a loop registry: `relpath | head | count |
    reason` lines; `#` starts a comment line."""
    reg = {}
    if not os.path.exists(path):
        return reg
    with open(path) as fh:
        for no, ln in enumerate(fh, 1):
            t = ln.strip()
            if not t or t.startswith('#'):
                continue
            parts = [x.strip() for x in t.split('|')]
            if len(parts) != 4 or not parts[2].isdigit() or not parts[3]:
                raise ValueError('%s:%d: want `relpath | loop head | count | reason`' % (path, no))
            key = (parts[0], norm_head(parts[1]))
            if key in reg:
                raise ValueError('%s:%d: duplicate entry for %s %r' % (path, no, key[0], key[1]))
            reg[key] = (int(parts[2]), parts[3], no)
    return reg


def source_marked(root, rel, line, cache):
    """A `@sp1-loop: <reason>` comment on source line `line` of `rel` or on the line above."""
    if rel not in cache:
        try:
            with open(os.path.join(root, rel), errors='replace') as fh:
                cache[rel] = fh.read().split('\n')
        except OSError:
            cache[rel] = []
    src = cache[rel]
    return any(1 <= k <= len(src) and LOOP_MARK_RE.search(src[k - 1]) for k in (line, line - 1))


def scan_loops(sites, root, registry):
    """-> (reviewed_by_marker, reviewed_by_registry, unreviewed, stale): `unreviewed` lists the
    loops neither marked in the source nor covered by the registry; `stale` the registry entries
    that allow more sites than exist (informational: another unit may hold them)."""
    cache = {}
    marked, rest = [], defaultdict(list)
    for rel, line, head in sorted(sites):
        if source_marked(root, rel, line, cache):
            marked.append((rel, line, head))
        else:
            rest[(rel, head)].append(line)
    by_reg, bad = [], []
    for key, lines in sorted(rest.items()):
        allowed = registry.get(key, (0, '', 0))[0]
        if len(lines) <= allowed:
            by_reg += [(key[0], ln, key[1]) for ln in lines]
        else:
            bad.append('%s:%s: %r x%d (registry allows %d)' % (
                key[0], ','.join(map(str, lines)), key[1], len(lines), allowed))
    stale = ['%s %r: registry allows %d, found %d' % (k[0], k[1], v[0], len(rest.get(k, [])))
             for k, v in sorted(registry.items()) if len(rest.get(k, [])) < v[0]]
    return marked, by_reg, bad, stale


def main_scan_loops(argv):
    registry, root, paths = DEFAULT_REGISTRY, SP1_GPU_ROOT, []
    it = iter(argv)
    for a in it:
        if a == '--registry':
            registry = next(it)
        elif a == '--root':
            root = next(it)
        else:
            paths.append(a)
    files = []
    for p in paths:
        if os.path.isdir(p):
            for r, _, fs in os.walk(p):
                files += [os.path.join(r, x) for x in fs if x.endswith('.i')]
        elif os.path.exists(p):
            files.append(p)
        else:
            print('ir_scan --scan-loops: no such file: %s' % p, file=sys.stderr)
            return 2
    if not files:
        print('ir_scan --scan-loops: no preprocessed (.i) files in %s' % ' '.join(paths), file=sys.stderr)
        return 2
    sites = set()
    for f in sorted(files):
        with open(f, errors='replace') as fh:
            sites |= loop_sites(fh.read(), root)
    try:
        reg = read_registry(registry)
    except ValueError as e:
        print('ir_scan --scan-loops: %s' % e, file=sys.stderr)
        return 2
    marked, by_reg, bad, stale = scan_loops(sites, root, reg)
    print('ir_scan --scan-loops: %d translation unit(s), %d loop site(s): %d marked @sp1-loop, %d in %s, '
          '%d unreviewed' % (len(files), len(sites), len(marked), len(by_reg),
                             os.path.relpath(registry), len(bad)))
    for x in stale:
        print('  note: stale registry entry: %s' % x)
    if bad:
        print('ir_scan --scan-loops: loop(s) not reviewed for the R17 lost-store shape (add a '
              '`// @sp1-loop: <why it is safe>` comment, or a registry line; PLAN 4.4):\n  '
              + '\n  '.join(bad), file=sys.stderr)
        return 1
    return 0


MODULE_RE = re.compile(r'^0x[0-9a-f]+ -- ([\w.$]+):$')


NORM_MD_RE = re.compile(r',\s*!(?:[\w.]+)\s+!\d+')
NORM_ATTR_RE = re.compile(r'\s#\d+\b')
NORM_CC_RE = re.compile(r'\b(?:tail |musttail |notail )|\bfastcc ')


# T1b (PLAN E-W2-5): the metallib linker scalarises a one-element global array that is only
# accessed at element 0 (at -O0 the TU keeps the array: `threadgroup uint bid_s[1]` in
# jagged_fold_metadata.metal). The TU's constant expression
#   getelementptr inbounds ([1 x T], [1 x T] addrspace(N)* @X, i64 0, i64 0)
# then reads `@X.0` in the linked module, a global of type T: the same location. Only this exact
# form is folded (one element, both indices constant 0); any other array length or index, or
# another global's name, still differs.
ONE_ELEM_GEP_RE = re.compile(r'getelementptr (?:inbounds )?\(\[1 x ([^\[\]()]+)\], \[1 x \1\]'
                             r'(?: addrspace\(\d+\))?\* (@[\w.$-]+), i(?:32|64) 0, i(?:32|64) 0\)')


def fold_scalarised(t):
    """`getelementptr ([1 x T], [1 x T]* @X, 0, 0)` -> `@X.0` (see ONE_ELEM_GEP_RE)."""
    return ONE_ELEM_GEP_RE.sub(lambda m: m.group(2) + '.0', t)


def norm_inst(t, fold=True):
    """An instruction without what the metallib linker or the debug flags change: metadata
    attachments (!dbg, !tbaa, ...), attribute-group references, the calling convention / tail
    markers it adds to calls of functions it internalises, and (fold=True, T1b) its scalarised
    form of a one-element global array (fold_scalarised)."""
    t = ' '.join(NORM_CC_RE.sub('', NORM_ATTR_RE.sub('', NORM_MD_RE.sub('', t))).split())
    return fold_scalarised(t) if fold else t


NAMED_TYPE_RE = re.compile(r'%(?:"[^"]+"|[\w.$-]+)(?= = type )')
TYPE_REF_RE = re.compile(r'%(?:"(?:struct|class|union)\.[^"]+"|(?:struct|class|union)\.[\w.$-]+)')


def type_table(text):
    """{%name: structural body} of the module's named struct types, nested names expanded."""
    raw = {}
    for line in text.split('\n'):
        m = NAMED_TYPE_RE.match(line)
        if m:
            raw[m.group(0)] = line.split(' = type ', 1)[1].strip()

    def expand(body, depth=0):
        if depth > 20:
            return body
        return TYPE_REF_RE.sub(lambda m: expand(raw[m.group(0)], depth + 1) if m.group(0) in raw
                               else m.group(0), body)
    return {k: expand(v) for k, v in raw.items()}


def ir_bodies(text, fold=True):
    """{function: [normalised instructions]} of LLVM IR text (labels, comments, blank lines, `}` and
    llvm.dbg.* calls not counted). Named struct types are replaced by their structure: the metallib
    linker merges and renames identical types across translation units. `fold`: see norm_inst."""
    types = type_table(text)

    def structural(t):
        return TYPE_REF_RE.sub(lambda m: types.get(m.group(0), m.group(0)), t)
    out, cur, body = {}, None, []
    for line in text.split('\n'):
        if cur is None:
            m = DEF_RE.match(line)
            if m and line.rstrip().endswith('{'):
                cur, body = m.group(1).strip('"'), []
            continue
        if line.startswith('}'):
            out[cur] = body
            cur = None
            continue
        t = line.strip()
        if t and not t.startswith(';') and not LABEL_RE.match(t) and '@llvm.dbg.' not in t:
            body.append(structural(norm_inst(t, fold)))
    return out


def metallib_modules(dis):
    """{kernel: module IR text} of `metal-objdump -d` output of a metallib."""
    mods, cur, buf = {}, None, []
    for line in dis.split('\n'):
        m = MODULE_RE.match(line)
        if m:
            if cur:
                mods[cur] = '\n'.join(buf)
            cur, buf = m.group(1), []
            continue
        if cur:
            buf.append(line)
    if cur:
        mods[cur] = '\n'.join(buf)
    return mods


FREEZE_RE = re.compile(r'^(%\d+) = freeze (.+)$')
LOCAL_NUM_RE = re.compile(r'%(\d+)\b')


def fold_dup_freeze(body):
    """`body` (normalised instructions, ir_bodies) with every `%a = freeze T %v` that repeats an
    earlier `%c = freeze T %v` removed, its uses renamed to %c and every numbered local above %a
    renumbered down by one, as LLVM numbers values after the metallib linker CSEs the duplicate
    (SB1: challenger_replay_duplex). CSE of a freeze is a refinement; a different body stays
    different."""
    out = list(body)
    while True:
        seen, hit = {}, None
        for i, t in enumerate(out):
            m = FREEZE_RE.match(t)
            if m:
                if m.group(2) in seen:
                    hit = (i, int(m.group(1)[1:]), seen[m.group(2)])
                    break
                seen[m.group(2)] = m.group(1)
        if hit is None:
            return out
        i, dup, first = hit

        def ren(mm, dup=dup, first=first):
            k = int(mm.group(1))
            return first if k == dup else '%%%d' % (k - 1) if k > dup else mm.group(0)
        out = [LOCAL_NUM_RE.sub(ren, t) for j, t in enumerate(out) if j != i]


def scan_metallib(dis, ll_files, fold=True):
    """-> (modules, [findings]); see --scan-metallib in the module docstring. fold=False compares
    without folding the scalarised one-element arrays (norm_inst; the controls use it)."""
    tu_of, bodies = defaultdict(list), {}
    for path in ll_files:
        with open(path, errors='replace') as fh:
            text = fh.read()
        bodies[path] = ir_bodies(text, fold)
        for k in kernel_names(text.split('\n')):
            tu_of[k].append(path)
    mods = metallib_modules(dis)
    bad = []
    if not mods:
        bad.append('no kernel modules in the metallib disassembly')
    for k, text in sorted(mods.items()):
        tus = tu_of.get(k, [])
        if len(tus) != 1:
            bad.append('%s: defined by %d translation units of the IR dir (%s)' % (
                k, len(tus), ', '.join(os.path.basename(t) for t in tus) or 'none'))
            continue
        own = bodies[tus[0]]
        for fn, body in sorted(ir_bodies(text, fold).items()):
            if fn not in own:
                bad.append('%s: %s is not a function of %s' % (k, fn, os.path.basename(tus[0])))
            elif own[fn] != body and fold_dup_freeze(own[fn]) != fold_dup_freeze(body):
                i = next((j for j, (x, y) in enumerate(zip(body, own[fn])) if x != y),
                         min(len(body), len(own[fn])))
                bad.append('%s: %s differs from %s\'s copy (another TU\'s body?): %d vs %d '
                           'instructions, first difference at %d: %r vs %r' % (
                               k, fn, os.path.basename(tus[0]), len(body), len(own[fn]), i,
                               body[i] if i < len(body) else '-', own[fn][i] if i < len(own[fn]) else '-'))
    return mods, bad


def objdump(metallib):
    for tool in ('metal-objdump', None):
        cmd = [tool, '-d', metallib] if tool else ['xcrun', '-sdk', 'macosx', 'metal-objdump', '-d', metallib]
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
    raise RuntimeError('metal-objdump -d %s failed (source env.sh for the Metal toolchain)' % metallib)


def main_scan_metallib(argv):
    dis_path, args = None, []
    it = iter(argv)
    for a in it:
        if a == '--objdump':
            dis_path = next(it)
        else:
            args.append(a)
    if len(args) != 2:
        print('usage: ir_scan.py --scan-metallib [--objdump TEXT] METALLIB IR_DIR', file=sys.stderr)
        return 2
    lib, ird = args
    ll = []
    for r, _, fs in os.walk(ird):
        ll += [os.path.join(r, x) for x in fs if x.endswith('.ll')]
    if not ll:
        print('ir_scan --scan-metallib: no .ll files under %s' % ird, file=sys.stderr)
        return 2
    try:
        if dis_path:
            with open(dis_path, errors='replace') as fh:
                dis = fh.read()
        else:
            dis = objdump(lib)
    except (OSError, RuntimeError) as e:
        print('ir_scan --scan-metallib: %s' % e, file=sys.stderr)
        return 2
    mods, bad = scan_metallib(dis, sorted(ll))
    nfn = sum(len(ir_bodies(t)) for t in mods.values())
    print('ir_scan --scan-metallib: %s: %d kernel module(s), %d function(s), %d translation unit(s), '
          '%d finding(s)' % (os.path.relpath(lib), len(mods), nfn, len(ll), len(bad)))
    if bad:
        print('ir_scan --scan-metallib: the linked kernels contain code that is not their own TU\'s '
              '(R17b):\n  ' + '\n  '.join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
