#!/usr/bin/env python3
"""R1: replays the trace with large blocks (>= 64 MiB) sub-allocated from arena chunks (best fit,
coalescing), small blocks under the old capped cache. Reports per proof fresh GiB (chunks plus
standalone blocks), drains, and the resident peak."""
import sys, collections, bisect
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import sim

GiB, MiB, RMIN, CAP = sim.GiB, sim.MiB, sim.RMIN, sim.CAP


class Chunk:
    def __init__(s, size):
        s.size = size
        s.free = [(0, size)]  # sorted (off, len)
        s.used = 0

    def best(s, n):
        b = None
        for i, (o, l) in enumerate(s.free):
            if l >= n and (b is None or l < s.free[b][1]):
                b = i
        return b

    def take(s, i, n):
        o, l = s.free[i]
        if l == n:
            s.free.pop(i)
        else:
            s.free[i] = (o + n, l - n)
        s.used += n
        return o

    def put(s, o, n):
        s.used -= n
        i = bisect.bisect(s.free, (o, 0))
        s.free.insert(i, (o, n))
        # coalesce
        j = max(i - 1, 0)
        while j < len(s.free) - 1:
            a, b = s.free[j], s.free[j + 1]
            if a[0] + a[1] == b[0]:
                s.free[j] = (a[0], a[1] + b[1])
                s.free.pop(j + 1)
            elif j > i:
                break
            else:
                j += 1


def run(ev, chunk, within_peak, trim, small_cap=CAP, keep_chunks=0, trim_order='largest'):
    chunks = []
    live = {}  # addr -> ('a', chunk, off, n) | ('s', n) | ('x', n) standalone large
    small_cache = collections.defaultdict(int)
    small_cached = 0
    live_bytes = 0  # small live + standalone large live
    host = 0
    peak = 0
    st = collections.Counter()
    per = []

    def resident():
        return sum(c.size for c in chunks) + live_bytes + small_cached + host

    def note():
        nonlocal peak
        r = resident()
        peak = max(peak, r)
        st['peak'] = max(st['peak'], r)

    for t, k, b, a in ev:
        if k == 'M':
            if b == 'proof_begin':
                st = collections.Counter()
                st['peak'] = resident()
            else:
                if trim == 'cap':
                    empt = sorted([c for c in chunks if c.used == 0], key=lambda c: -c.size if trim_order == 'largest' else c.size)
                    for c in empt:
                        idle = sum(x.size - x.used for x in chunks)
                        if small_cached + idle <= small_cap:
                            break
                        chunks.remove(c)
                elif trim:
                    keep = 0
                    for c in list(chunks):
                        if c.used == 0:
                            if keep < keep_chunks:
                                keep += 1
                                continue
                            chunks.remove(c)
                st['end'] = resident()
                st['idle'] = sum(c.size - c.used for c in chunks)
                per.append(dict(st))
            continue
        if k in ('h', 'p', 'n'):
            n = b
            if n >= RMIN:
                best = None
                for c in chunks:
                    i = c.best(n)
                    if i is not None and (best is None or c.free[i][1] < best[0].free[best[1]][1]):
                        best = (c, i)
                if best is None:
                    z = max(chunk, n)
                    if not within_peak or resident() + z <= peak or not chunks:
                        c = Chunk(z)
                        chunks.append(c)
                        st['fresh'] += z
                        st['chunks'] += 1
                        best = (c, 0)
                if best is None:
                    live[a] = ('x', n)
                    live_bytes += n
                    st['fresh'] += n
                    st['standalone'] += 1
                else:
                    c, i = best
                    o = c.take(i, n)
                    live[a] = ('a', c, o, n)
            else:
                # small: exact class or up to 2x from the small cache
                got = None
                for s in sorted(small_cache):
                    if n <= s <= 2 * n and small_cache[s] > 0:
                        got = s
                        break
                if got:
                    small_cache[got] -= 1
                    small_cached -= got
                    n = got
                else:
                    st['fresh'] += n
                live[a] = ('s', n)
                live_bytes += n
            note()
        elif k in ('f', 'x'):
            e = live.pop(a, None)
            if e is None:
                continue
            if e[0] == 'a':
                e[1].put(e[2], e[3])
            elif e[0] == 'x':
                live_bytes -= e[1]
                st['drains'] += 1
            else:
                live_bytes -= e[1]
                if small_cached + e[1] <= small_cap:
                    small_cache[e[1]] += 1
                    small_cached += e[1]
                else:
                    st['drains'] += 1
        elif k in ('H+', 'G+'):
            host += b
            note()
        elif k in ('H-', 'G-'):
            host -= b
    return per, peak


if __name__ == '__main__':
    ev = sim.load(sys.argv[1])
    for chunk in (2, 4, 6):
        for wp in (False,):
            for trim in (True, False):
                per, peak = run(ev, chunk * GiB, wp, trim)
                print(f'chunk {chunk:2d} GiB within_peak={int(wp)} trim={int(trim)}: ' + ' | '.join(
                    f"fresh {p.get('fresh',0)/GiB:5.1f} ch {p.get('chunks',0):2d} sa {p.get('standalone',0):3d} dr {p.get('drains',0):3d} pk {p.get('peak',0)/GiB:5.2f} end {p.get('end',0)/GiB:5.2f} idle {p.get('idle',0)/GiB:4.2f}" for p in per) + f' | process peak {peak/GiB:.2f}')
