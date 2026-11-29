#!/usr/bin/env python3
"""O1 (docs/metal-port/PLAN.md Wave 6): analyses an SP1_METAL_TIMELINE file.

usage: timeline.py <timeline.tsv> [--proofs 1,2,3] [--json out.json]

The file (sys/src/metal/timeline.rs) holds, on one host clock (ns):
  A unix_ns host_ns                         clock anchor
  T tid name                                thread name
  C stream commit start end task            a command buffer: commit, GPU start, GPU end, and the
                                            shard task of the committing thread (0: none)
  W tid kind start end stage task           a host wait (counted ones, plus the uncounted
                                            "backpressure", "destroy", "settle"), with the stage
                                            and shard task of the waiting thread
  S tid t stage task                        a stage change (task 0: the process-wide stage)
  M tid t text                              a mark: proof_begin/proof_end, shard_begin <path> <air>,
                                            shard_end
  D start end kernel                        a dispatch (only with SP1_GPU_KERNEL_PROFILE on)

For each proof (proof_begin..proof_end) it reports:
  - wall time, GPU busy (union of command buffer intervals), GPU idle and the idle fraction;
  - the same per shard kind: core (RiscvAir, prove_with_pk), lift (RecursionAir,
    setup_and_prove), compose (RecursionAir, prove_with_pk), and the time outside shards;
  - per stage: wall, GPU busy, idle, host waits (count and blocked time);
  - every GPU idle gap attributed to its cause: "wait" when a host wait was in progress at the
    moment the GPU went idle (the host drained the GPU to read a result; split into the wake-up
    part, until the wait returned, and the host part, from the wait's end to the next GPU start),
    else "host" (the GPU ran dry while the host was busy without waiting: tracegen, setup, glue);
  - GPU idle during residency set commits (Z events) is charged to "residency commit" first;
  - with dispatch events: kernel time per stage and per kernel, with bytes-moved models.
"""
import bisect, collections, json, struct, sys

# Bytes moved (read + write) and Poseidon2 permutations per dispatch, from its Params bytes
# (sys/metal/kernels/*.metal; the packing rule of launch.rs: natural alignment, pointers as 8
# bytes). Only the kernels modelled here get a bandwidth; the others are reported as "-".
def _u(h, off, fmt):
    b = bytes.fromhex(h)
    n = struct.calcsize('<' + fmt)
    return struct.unpack_from('<' + fmt, b, off)[0] if len(b) >= off + n else None

def model(name, h):
    """(bytes, perms) for one dispatch, or None."""
    if not h: return None
    if name.startswith('kb_ntt_dif_pass_'):
        k = int(name.rsplit('_', 1)[1]); total = _u(h, 16, 'Q')
        return (total * (1 << k) * 8, 0) if total is not None else None
    if name.startswith('kb_ntt_dif_first_'):
        k = int(name.rsplit('_', 1)[1]); lg_n = _u(h, 16, 'I'); lg_ext = _u(h, 20, 'I'); total = _u(h, 24, 'Q')
        if None in (lg_n, lg_ext, total): return None
        r_in = (1 << k) >> (lg_ext - lg_n)
        return (total * ((1 << k) * 4 + r_in * 4), 0)
    if name == 'kb_ntt_dif_tile':
        lg_top = _u(h, 8, 'I'); tiles = _u(h, 16, 'Q')
        return (tiles * (1 << lg_top) * 8, 0) if None not in (lg_top, tiles) else None
    if name == 'leaf_hash_merkle_tree_koala_bear_16_kernel':
        widths = _u(h, 48, 'Q'); th = _u(h, 56, 'Q')
        if None in (widths, th): return None
        rows = 1 << th
        return (rows * (widths * 4 + 32), rows * max(1, -(-widths // 8)))
    if name == 'compress_merkle_tree_koala_bear_16_kernel':
        lh = _u(h, 40, 'Q')
        if lh is None: return None
        nodes = 1 << lh
        return (nodes * 96, nodes)
    return None


def load(path):
    C, W, S, M, D, N = [], [], [], [], [], []
    for line in open(path, errors='replace'):
        f = line.rstrip('\n').split('\t')
        k = f[0]
        try:
            if k == 'C': C.append((int(f[3]), int(f[4]), int(f[2]), int(f[1]), int(f[5]) if len(f) > 5 else 0))
            elif k == 'W': W.append((int(f[3]), int(f[4]), f[2], f[5] if len(f) > 5 else '', int(f[1]), int(f[6]) if len(f) > 6 else 0))
            elif k == 'S': S.append((int(f[2]), f[3] if len(f) > 3 else '', int(f[1])))
            elif k == 'M': M.append((int(f[2]), f[3], int(f[1])))
            elif k == 'D': D.append((int(f[1]), int(f[2]), f[3], f[4] if len(f) > 4 else ''))
            elif k in ('N', 'R', 'Z'): N.append((int(f[2]), int(f[3]), k, int(f[4]), int(f[5])))
        except (IndexError, ValueError):
            pass
    C = [c for c in C if c[0] > 0 and c[1] >= c[0]]
    for x in (C, W, S, M, D, N): x.sort()
    return C, W, S, M, D, N

def union(intervals, lo, hi):
    """Merged [a,b) intervals clipped to [lo,hi)."""
    out = []
    for a, b in intervals:
        a, b = max(a, lo), min(b, hi)
        if b <= a: continue
        if out and a <= out[-1][1]:
            if b > out[-1][1]: out[-1][1] = b
        else:
            out.append([a, b])
    return out

def overlap(merged, lo, hi):
    """Length of merged ∩ [lo,hi)."""
    t = 0
    i = bisect.bisect_left([m[1] for m in merged], lo) if merged else 0
    while i < len(merged) and merged[i][0] < hi:
        a, b = max(merged[i][0], lo), min(merged[i][1], hi)
        if b > a: t += b - a
        i += 1
    return t

class StageAt:
    def __init__(self, S):
        self.t = [s[0] for s in S]; self.n = [s[1] for s in S]
    def __call__(self, t):
        i = bisect.bisect_right(self.t, t) - 1
        return self.n[i] if i >= 0 else ''
    def segments(self, lo, hi):
        i = max(bisect.bisect_right(self.t, lo) - 1, 0)
        cur = lo; name = self(lo); out = []
        j = bisect.bisect_right(self.t, lo)
        while j < len(self.t) and self.t[j] < hi:
            out.append((cur, self.t[j], name)); cur = self.t[j]; name = self.n[j]; j += 1
        out.append((cur, hi, name))
        return out

def shard_kind(text):
    """'shard_begin <id> <path> <air>' -> (id, kind)."""
    p = text.split()
    if len(p) >= 4: sid, path, air = p[1], p[2], p[3]
    else: sid, path, air = '?', p[1] if len(p) > 1 else '?', p[2] if len(p) > 2 else '?'
    if air.startswith('Riscv'): return sid, 'core'
    return sid, ('lift' if path == 'setup_and_prove' else 'compose')

def analyse(path, only=None):
    C, W, S, M, D, N = load(path)
    stage_at = StageAt(S)
    cb_iv = [(c[0], c[1]) for c in C]
    proofs = []
    begin = None
    for t, text, tid in M:
        if text.startswith('proof_begin'): begin = t
        elif text.startswith('proof_end') and begin is not None:
            proofs.append((begin, t)); begin = None
    results = []
    for pi, (lo, hi) in enumerate(proofs):
        if only and pi not in only: continue
        busy = union(cb_iv, lo, hi)
        busy_ns = sum(b - a for a, b in busy)
        # shards (by id; shards may overlap, e.g. a compose shard's host tracegen beside a core shard)
        shards = []; opened = {}; task_kind = {}
        for t, text, tid in M:
            if t < lo or t > hi: continue
            if text.startswith('shard_begin'):
                sid, k = shard_kind(text); opened[sid] = (t, k)
                try: task_kind[int(sid)] = k
                except ValueError: pass
            elif text.startswith('shard_end'):
                sid = text.split()[1] if len(text.split()) > 1 else None
                if sid in opened:
                    a, k = opened.pop(sid); shards.append((a, t, k))
        shards.sort()
        # time segments, each with the set of open shard kinds
        pts = sorted({lo, hi} | {x for a, b, _ in shards for x in (a, b)})
        segs = []
        for x, y in zip(pts, pts[1:]):
            ks = [k for a, b, k in shards if a <= x and b >= y]
            segs.append((x, y, ks[0] if len(ks) == 1 else ('outside' if not ks else 'overlap')))
        seg_starts = [g[0] for g in segs]
        def kind_at(t):
            i = bisect.bisect_right(seg_starts, t) - 1
            return segs[i][2] if i >= 0 else 'outside'
        kinds = collections.OrderedDict((k, [0, 0, 0]) for k in ('core', 'lift', 'compose', 'overlap', 'outside'))
        for x, y, k in segs:
            kinds[k][0] += y - x; kinds[k][1] += overlap(busy, x, y)
        for a, b, k in shards: kinds[k][2] += 1
        # stages (kind-qualified)
        st = collections.defaultdict(lambda: [0, 0, 0, 0])  # wall, busy, waits, wait_ns
        for a, b, name in stage_at.segments(lo, hi):
            # split by shard kind
            cuts = sorted({a, b} | {x for x in pts if a < x < b})
            for x, y in zip(cuts, cuts[1:]):
                key = (kind_at(x), name or '(none)')
                st[key][0] += y - x; st[key][1] += overlap(busy, x, y)
        Wp = [w for w in W if lo <= w[0] < hi]
        # E-W2-4: a wait inside a shard task belongs to that shard's kind, also while two shards
        # are in flight; one outside any task (task 0) gets the kind of the time it happened.
        def wait_kind(w):
            return task_kind.get(w[5], kind_at(w[0])) if w[5] else kind_at(w[0])
        for w in Wp:
            key = (wait_kind(w), w[3] or '(none)')
            st[key][2] += 1; st[key][3] += w[1] - w[0]
        # gaps
        gaps = []
        prev = lo
        for a, b in busy:
            if a > prev: gaps.append((prev, a))
            prev = b
        if hi > prev: gaps.append((prev, hi))
        wstarts = [w[0] for w in Wp]
        # residency set commits (Z): GPU idle during them is charged to "residency", not to a wait
        zmerged = union([(a, b) for a, b, k, by, n in N if k == 'Z'], lo, hi)
        cause = collections.defaultdict(lambda: [0, 0, 0, 0])  # n, total, wake, host
        longg = collections.defaultdict(lambda: [0, 0])  # gaps >= 2 ms: n, total
        for g0, g1 in gaps:
            # a wait in progress at g0 (started before g0, ends after g0)
            j = bisect.bisect_right(wstarts, g0)
            best = None
            for w in Wp[max(0, j - 64):j]:
                if w[0] <= g0 <= w[1] and (best is None or w[1] > best[1]): best = w
            key_kind = kind_at(g0)
            if g1 - g0 >= 2_000_000:
                lk = (key_kind, stage_at(g0) or '(none)', stage_at(g1) or '(none)',
                      ('wait:' + best[2]) if best is not None else 'host')
                lg = longg[lk]; lg[0] += 1; lg[1] += g1 - g0
            z = overlap(zmerged, g0, g1)
            if z:
                k = (key_kind, stage_at(g0) or '(none)', 'residency commit')
                c = cause[k]; c[0] += 1; c[1] += z; c[3] += z
                if g1 - g0 - z <= 0: continue
                g1 = g1 - z
            if best is not None:
                end = min(best[1], g1)
                k = (wait_kind(best), best[3] or '(none)', 'wait:' + best[2])
                c = cause[k]; c[0] += 1; c[1] += g1 - g0; c[2] += end - g0; c[3] += g1 - end
            else:
                k = (key_kind, stage_at(g0) or '(none)', 'host')
                c = cause[k]; c[0] += 1; c[1] += g1 - g0; c[3] += g1 - g0
        # kernels per stage, and per kernel: time, dispatches, modelled bytes and permutations
        kst = collections.defaultdict(lambda: [0, 0])
        kern = collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # ns, n, bytes, perms, modelled ns
        for a, b, name, h in D:
            if lo <= a < hi:
                k = (kind_at(a), stage_at(a) or '(none)')
                kst[k][0] += b - a; kst[k][1] += 1
                e = kern[name]; e[0] += b - a; e[1] += 1
                m = model(name, h)
                if m: e[2] += m[0]; e[3] += m[1]; e[4] += b - a
        # buffer creations (N) and releases (R) per kind/stage: count, bytes, host time
        alloc = collections.defaultdict(lambda: [0, 0, 0, 0])  # buffers, bytes, host ns, GPU idle ns
        for a, b, k, by, n in N:
            if lo <= a < hi:
                e = alloc[(kind_at(a), stage_at(a) or '(none)', k)]; e[0] += n; e[1] += by; e[2] += b - a
                e[3] += (b - a) - overlap(busy, a, b)
        # E-W2-4: the time two shards were in flight, split by shard task: each task's GPU busy
        # (its command buffers), its host waits, and the GPU idle its waits caused.
        ov = [(x, y) for x, y, k in segs if k == 'overlap']
        pairs = collections.Counter()
        for x, y in ov:
            pairs['+'.join(sorted(k for a, b, k in shards if a <= x and b >= y))] += y - x
        split = collections.defaultdict(lambda: [0, 0, 0, 0])  # busy, waits, wait ns, idle ns
        if ov:
            for task in {c[4] for c in C} | {w[5] for w in Wp}:
                kind = task_kind.get(task, 'none') if task else 'no task'
                tb = union([(c[0], c[1]) for c in C if c[4] == task], lo, hi)
                for x, y in ov:
                    split[kind][0] += overlap(tb, x, y)
            for w in Wp:
                if any(x <= w[0] < y for x, y in ov):
                    kind = task_kind.get(w[5], 'none') if w[5] else 'no task'
                    split[kind][1] += 1; split[kind][2] += w[1] - w[0]
            for g0, g1 in gaps:
                for x, y in ov:
                    a, b = max(g0, x), min(g1, y)
                    if b <= a: continue
                    j = bisect.bisect_right(wstarts, a); best = None
                    for w in Wp[max(0, j - 64):j]:
                        if w[0] <= a <= w[1] and (best is None or w[1] > best[1]): best = w
                    kind = (task_kind.get(best[5], 'none') if best[5] else 'no task') if best else 'host'
                    split[kind][3] += b - a
        results.append(dict(pairs=dict(pairs), split=dict(split), overlap=sum(y - x for x, y in ov), alloc=dict(alloc), proof=pi, wall=hi - lo, busy=busy_ns, gaps=len(gaps),
                            kinds=kinds, stages=dict(st), causes=dict(cause), kst=dict(kst), kern=dict(kern), longg=dict(longg),
                            shards=len(shards), waits=len(Wp), cbs=sum(1 for c in C if lo <= c[0] < hi)))
    return results

def s(ns): return ns / 1e9

def report(results):
    for r in results:
        print(f"== proof {r['proof']}: wall {s(r['wall']):.3f} s; GPU busy {s(r['busy']):.3f} s; "
              f"idle {s(r['wall']-r['busy']):.3f} s ({100*(1-r['busy']/r['wall']):.1f} %); "
              f"{r['shards']} shards, {r['cbs']} command buffers, {r['waits']} host waits, {r['gaps']} idle gaps")
        print("   kind            wall s   GPU busy s   idle s   idle %   shards")
        for k, (w, b, n) in r['kinds'].items():
            print(f"   {k:14s} {s(w):8.3f} {s(b):11.3f} {s(w-b):8.3f} {100*(w-b)/w if w else 0:7.1f} {n:7d}")
        print("   stage (kind/stage)                     wall s   busy s   idle s  idle %   waits  blocked s")
        for (k, n), (w, b, nw, wn) in sorted(r['stages'].items(), key=lambda x: -x[1][0]):
            if w < 5e6 and nw == 0: continue
            print(f"   {k+'/'+n:38s} {s(w):7.3f} {s(b):8.3f} {s(w-b):8.3f} {100*(w-b)/w if w else 0:6.1f} {nw:7d} {s(wn):9.3f}")
        print("   GPU idle gaps by cause (kind/stage/cause)          gaps   idle s  wake s  host s  mean us")
        for (k, n, c), (cnt, tot, wake, host) in sorted(r['causes'].items(), key=lambda x: -x[1][1]):
            if tot < 2e6: continue
            print(f"   {k+'/'+n+'/'+c:50s} {cnt:6d} {s(tot):8.3f} {s(wake):7.3f} {s(host):7.3f} {tot/cnt/1e3:8.1f}")
        print("   GPU idle gaps >= 2 ms (kind / stage when the GPU went idle -> stage when it resumed / cause)   gaps  idle s")
        for (k, a, b, c), (cnt, tot) in sorted(r['longg'].items(), key=lambda x: -x[1][1])[:30]:
            print(f"   {k+' / '+a+' -> '+b+' / '+c:70s} {cnt:6d} {s(tot):7.3f}")
        if r.get('split'):
            print(f"   two shards in flight: {s(r['overlap']):.3f} s, split by shard task (E-W2-4)")
            print("   shards open together: " + ", ".join(f"{k} {s(v):.3f} s" for k, v in sorted(r['pairs'].items(), key=lambda x: -x[1])))
            print("   task kind      GPU busy s   waits  blocked s  GPU idle caused s")
            for k, (b, n, wn, idle) in sorted(r['split'].items(), key=lambda x: -x[1][0]):
                if b == 0 and n == 0 and idle == 0: continue
                print(f"   {k:14s} {s(b):10.3f} {n:7d} {s(wn):10.3f} {s(idle):17.3f}")
        if r['alloc']:
            print("   buffer creations (N) / releases (R) / residency commits (Z)   count   GiB   host s  GPU idle s")
            for (k, n, c), (cnt, by, t, gi) in sorted(r['alloc'].items(), key=lambda x: (x[0][2], -x[1][2])):
                if t < 1e6 and by < 2**28: continue
                print(f"   {k+'/'+n+' '+c:56s} {cnt:6d} {by/2**30:7.2f} {s(t):7.3f} {s(gi):8.3f}")
            for c in ('N', 'R', 'Z'):
                v = [x for (k, n, cc), x in r['alloc'].items() if cc == c]
                if v: print(f"   total {c}: {sum(x[0] for x in v)} events, {sum(x[1] for x in v)/2**30:.2f} GiB, host {s(sum(x[2] for x in v)):.3f} s, GPU idle meanwhile {s(sum(x[3] for x in v)):.3f} s")
        if r['kst']:
            print("   kernel GPU time by kind/stage                     s   dispatches")
            for (k, n), (t, c) in sorted(r['kst'].items(), key=lambda x: -x[1][0]):
                if t < 2e6: continue
                print(f"   {k+'/'+n:44s} {s(t):7.3f} {c:9d}")
            tot = sum(v[0] for v in r['kern'].values())
            print(f"   top kernels (of {s(tot):.3f} s kernel time)          ms    pct  dispatches  mean us   GB/s  Gperm/s")
            for name, (t, n, by, pm, mt) in sorted(r['kern'].items(), key=lambda x: -x[1][0])[:25]:
                bw = f"{by / (mt / 1e9) / 1e9:6.0f}" if mt and by else "     -"
                pr = f"{pm / (mt / 1e9) / 1e9:7.3f}" if mt and pm else "      -"
                print(f"   {name:46s} {t/1e6:8.1f} {100*t/tot:5.1f}% {n:9d} {t/n/1e3:8.1f} {bw} {pr}")

if __name__ == '__main__':
    args = sys.argv[1:]
    only = None; jout = None
    if '--proofs' in args:
        i = args.index('--proofs'); only = {int(x) for x in args[i+1].split(',')}; del args[i:i+2]
    if '--json' in args:
        i = args.index('--json'); jout = args[i+1]; del args[i:i+2]
    res = analyse(args[0], only)
    report(res)
    if jout:
        def keyed(d): return {'|'.join(k) if isinstance(k, tuple) else k: v for k, v in d.items()}
        json.dump([dict(r, stages=keyed(r['stages']), causes=keyed(r['causes']), longg=keyed(r['longg']), alloc=keyed(r['alloc']), kst=keyed(r['kst']))
                   for r in res], open(jout, 'w'), indent=1)
