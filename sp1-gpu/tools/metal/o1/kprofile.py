#!/usr/bin/env python3
"""O1: per-proof kernel table from two cumulative SP1_GPU_KERNEL_PROFILE flushes.

usage: kprofile.py <after-file> [<before-file>] [--top N] [--proofs K] [--bytes bytes.tsv]

<after-file> minus <before-file> (each `<SP1_GPU_KERNEL_PROFILE>.<n>`, written after proof n-1)
is the GPU time of the proofs in between; --proofs K divides by K. With --bytes, a TSV of
`kernel <tab> bytes_per_thread <tab> note` (bytes each thread reads plus writes, derived from the
kernel source) gives achieved bandwidth = threads * bytes_per_thread / time.
"""
import sys

def read(path):
    rows = {}
    for line in open(path):
        if line.startswith('#') or not line.strip(): continue
        p = line.split()
        # total_ms count mean_us pct min_us max_us threads name
        rows[p[7]] = (float(p[0]), int(p[1]), int(p[6]))
    return rows

args = sys.argv[1:]
top = 20; k = 1; bpath = None
if '--top' in args: i = args.index('--top'); top = int(args[i+1]); del args[i:i+2]
if '--proofs' in args: i = args.index('--proofs'); k = int(args[i+1]); del args[i:i+2]
if '--bytes' in args: i = args.index('--bytes'); bpath = args[i+1]; del args[i:i+2]
after = read(args[0]); before = read(args[1]) if len(args) > 1 else {}
bpt = {}
if bpath:
    for line in open(bpath):
        if line.startswith('#') or not line.strip(): continue
        p = line.rstrip('\n').split('\t'); bpt[p[0]] = (float(p[1]), p[2] if len(p) > 2 else '')
rows = []
for name, (ms, n, th) in after.items():
    b = before.get(name, (0.0, 0, 0))
    rows.append((ms - b[0], n - b[1], th - b[2], name))
rows.sort(reverse=True)
total = sum(r[0] for r in rows)
print(f"# kernel GPU time per proof {total/k/1e3:.3f} s ({len(rows)} kernels); per proof below")
print(f"# {'rank':>4} {'ms':>9} {'pct':>6} {'launches':>9} {'mean_us':>9} {'threads':>13} {'B/thread':>9} {'GB/s':>7}  kernel")
for i, (ms, n, th, name) in enumerate(rows[:top]):
    bw = ''
    bp = ''
    if name in bpt and ms > 0:
        bp = f"{bpt[name][0]:.0f}"
        bw = f"{th * bpt[name][0] / (ms / 1e3) / 1e9:.0f}"
    print(f"  {i+1:4d} {ms/k:9.1f} {100*ms/total:5.1f}% {n//k:9d} {1e3*ms/max(n,1):9.1f} {th//k:13d} {bp:>9} {bw:>7}  {name}")
