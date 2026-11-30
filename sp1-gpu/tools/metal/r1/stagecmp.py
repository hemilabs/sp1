#!/usr/bin/env python3
"""R1: per-stage-family wall/GPU busy/idle (sum over shard kinds, mean of the proofs in the files)
and idle by cause, old vs new, from two O1 timeline.py reports."""
import re, sys, collections
def parse(f):
    fam = collections.defaultdict(lambda: [0.0, 0.0, 0.0]); cause = collections.Counter(); n = 0; tot = [0.0, 0.0, 0.0]
    for l in open(f):
        m = re.match(r'== proof (\d+): wall ([\d.]+) s; GPU busy ([\d.]+) s; idle ([\d.]+) s', l)
        if m:
            n += 1; tot = [a + float(b) for a, b in zip(tot, m.groups()[1:])]; continue
        m = re.match(r'\s+(\S+)/(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)$', l)
        if m:
            v = [float(x) for x in m.groups()[2:5]]; fam[m.group(2)] = [a + b for a, b in zip(fam[m.group(2)], v)]; continue
        m = re.match(r'\s+\S+/\S+/(\S+(?: \S+)?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$', l)
        if m:
            cause[m.group(1)] += float(m.group(3))
    return {k: [x / n for x in v] for k, v in fam.items()}, {k: v / n for k, v in cause.items()}, [x / n for x in tot]
o, oc, ot = parse(sys.argv[1]); w, wc, wt = parse(sys.argv[2])
print(f'proof (mean of {sys.argv[1]} vs {sys.argv[2]}): wall {ot[0]:.3f} -> {wt[0]:.3f} s, GPU busy {ot[1]:.3f} -> {wt[1]:.3f}, idle {ot[2]:.3f} -> {wt[2]:.3f}')
print(f"{'stage':24s} {'old wall':>8s} {'busy':>6s} {'idle':>6s} | {'new wall':>8s} {'busy':>6s} {'idle':>6s} | wall delta")
for s in sorted(o, key=lambda s: -o[s][0]):
    a = o[s]; b = w.get(s, [0, 0, 0])
    print(f'{s:24s} {a[0]:8.3f} {a[1]:6.3f} {a[2]:6.3f} | {b[0]:8.3f} {b[1]:6.3f} {b[2]:6.3f} | {b[0]-a[0]:+.3f} s ({100*(b[0]/a[0]-1) if a[0] else 0:+.1f} %)')
print('idle by cause (s per proof): ' + ', '.join(f'{k} {oc.get(k,0):.3f} -> {wc.get(k,0):.3f}' for k in sorted(set(oc) | set(wc), key=lambda k: -max(oc.get(k, 0), wc.get(k, 0)))[:8]))
