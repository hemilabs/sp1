#!/usr/bin/env python3
"""R1: replays the allocator's request stream from an SP1_METAL_TIMELINE trace (h/p/n allocs with
the request's size class, f/x frees by GPU address, H+/H- pinned host memory) under cache policies,
and reports per proof: fresh GiB (residency-commit cost ~19 ms/GiB), fresh count, drains (releases
outside a proof end), and the resident peak (live + cached + host)."""
import sys, collections

GiB = 1 << 30
MiB = 1 << 20
import os
CAP = int(float(os.environ.get("SIM_CAP_GIB", "4")) * GiB)
RMIN = 64 * MiB


def load(path):
    ev = []
    for line in open(path):
        f = line.rstrip('\n').split('\t')
        k = f[0]
        if k in ('h', 'p', 'n', 'f', 'x', 'H+', 'H-', 'G+', 'G-'):
            ev.append((int(f[2]), k, int(f[4]), int(f[5])))
        elif k == 'M' and (f[3].startswith('proof_begin') or f[3].startswith('proof_end')):
            ev.append((int(f[2]), 'M', f[3].split()[0], 0))
    ev.sort(key=lambda e: e[0])
    return ev


class Sim:
    def __init__(s, policy, evict_order='lru', small_own_cap=False, ratio=4, trim=True):
        s.policy, s.order, s.small_own_cap, s.ratio, s.trim = policy, evict_order, small_own_cap, ratio, trim
        s.cache = collections.defaultdict(list)  # size -> [seq]
        s.cached = 0
        s.live = {}  # addr -> size
        s.live_bytes = 0
        s.host = 0
        s.peak = 0
        s.seq = 0
        s.stats = collections.Counter()

    def resident(s):
        return s.live_bytes + s.cached + s.host

    def large_cached(s):
        return sum(k * len(v) for k, v in s.cache.items() if k >= RMIN)

    def take(s, lo, hi):
        for k in sorted(s.cache):
            if lo <= k <= hi and s.cache[k]:
                s.cache[k].pop()
                if not s.cache[k]:
                    del s.cache[k]
                s.cached -= k
                return k
        return None

    def evict(s, need, floor=0):
        items = [(q, k) for k, v in s.cache.items() if k >= RMIN for q in v]
        if s.order == 'lru':
            items.sort()
        elif s.order == 'mru':
            items.sort(reverse=True)
        elif s.order == 'largest':
            items.sort(key=lambda x: (-x[1], x[0]))
        elif s.order == 'smallest':
            items.sort(key=lambda x: (x[1], x[0]))
        freed = 0
        n = 0
        for q, k in items:
            if freed >= need or s.cached <= floor:
                break
            s.cache[k].remove(q)
            if not s.cache[k]:
                del s.cache[k]
            s.cached -= k
            freed += k
            n += 1
        if n:
            s.stats['drains'] += 1
            s.stats['evicted'] += freed
        return freed

    def note(s):
        s.peak = max(s.peak, s.resident())
        s.stats['peak'] = max(s.stats['peak'], s.resident())

    def alloc(s, addr, cls):
        k = s.take(cls, 2 * cls)
        if k is None and s.policy == 'reserve':
            if s.resident() + cls > s.peak and s.large_cached() > 0:
                if cls >= 16 * MiB:
                    k = s.take(cls, s.ratio * cls)
                    if k is not None:
                        s.stats['peak_reuse'] += 1
                if k is None:
                    s.evict(s.resident() + cls - s.peak)
        if k is None:
            k = cls
            s.stats['fresh'] += k
            s.stats['fresh_n'] += 1
        s.live[addr] = k
        s.live_bytes += k
        s.note()

    def free(s, addr):
        k = s.live.pop(addr, None)
        if k is None:
            return
        s.live_bytes -= k
        keep = s.cached + k <= CAP
        if s.policy == 'reserve' and not keep:
            if k >= RMIN:
                keep = True
            elif s.small_own_cap:
                keep = s.cached - s.large_cached() + k <= CAP
        if keep:
            s.cache[k].append(s.seq)
            s.seq += 1
            s.cached += k
        else:
            s.stats['drains'] += 1
            s.stats['over_cap_rel'] += k

    def proof_end(s):
        if s.policy == 'reserve' and s.trim and s.cached > CAP:
            s.evict(s.cached - CAP, CAP)
            s.stats['drains'] -= 1  # the trim's drain is outside the proof


def run(ev, **kw):
    s = Sim(**kw)
    per = []
    for t, k, b, a in ev:
        if k == 'M':
            if b == 'proof_begin':
                s.stats = collections.Counter()
                s.stats['peak'] = s.resident()
            else:
                s.proof_end()
                s.stats['end'] = s.resident()
                per.append(dict(s.stats))
            continue
        if k in ('h', 'p', 'n'):
            s.alloc(a, b)
        elif k in ('f', 'x'):
            s.free(a)
        elif k in ('H+', 'G+'):
            if s.policy == 'reserve' and s.resident() + b > s.peak and s.large_cached() > 0:
                s.evict(s.resident() + b - s.peak)
            s.host += b
            s.note()
        elif k in ('H-', 'G-'):
            s.host -= b
    return per, s.peak


def fmt(per, peak):
    rows = []
    for i, p in enumerate(per):
        rows.append(f"p{i}: fresh {p.get('fresh',0)/GiB:6.1f} GiB ({p.get('fresh_n',0):4d}) drains {p.get('drains',0):4d} "
                    f"evicted {p.get('evicted',0)/GiB:6.1f} peak {p.get('peak',0)/GiB:5.2f} end {p.get('end',0)/GiB:5.2f}")
    return ' | '.join(rows) + f" | process peak {peak/GiB:.2f}"


if __name__ == '__main__':
    ev = load(sys.argv[1])
    print('old      ', fmt(*run(ev, policy='old')))
    for order in ('lru', 'mru', 'largest', 'smallest'):
        for soc in (False, True):
            for ratio in (2, 4, 8):
                print(f'res {order:8s} smallcap={int(soc)} r{ratio}', fmt(*run(ev, policy='reserve', evict_order=order, small_own_cap=soc, ratio=ratio)))
