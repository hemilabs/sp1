#!/usr/bin/env python3
"""O1: the LEADS.md roll-up of timeline.py --json outputs (one or more proofs; medians across them).

usage: summarize.py <proofs.json> [<more.json> ...]

Groups the GPU idle time of each proof into the W6 items' levers:
  residency    GPU idle during residency set commits (new buffers joining the set)
  wait:<fam>   gaps that a host wait drained, by stage family (O2's lever), split wake/host
  host:<stage> gaps with no host wait in progress (host-side work: tracegen, glue)
and prints the per-kind wall / busy / idle and per-stage-family wall / busy / idle.
"""
import json, statistics, sys, collections

FAM = [('logup_gkr_sumcheck', 'gkr_sumcheck'), ('logup_gkr_circuit', 'gkr_circuit'), ('logup_gkr', 'gkr_other'),
       ('basefold_query', 'basefold_query'), ('basefold_commit_phase', 'basefold_commit_phase'),
       ('basefold_batch', 'basefold_batch'), ('basefold', 'basefold_other'), ('zerocheck', 'zerocheck'),
       ('jagged_sumcheck', 'jagged_sumcheck'), ('jagged_eval', 'jagged_eval'), ('commit', 'commit'),
       ('setup', 'setup'), ('tracegen', 'tracegen'), ('evaluation_claims', 'evaluation_claims'),
       ('after_shard', 'between shards')]

def fam(stage):
    for p, f in FAM:
        if stage.startswith(p): return f
    return stage or '(none)'

def roll(r):
    out = collections.defaultdict(float)
    out['wall'] = r['wall'] / 1e9; out['busy'] = r['busy'] / 1e9; out['idle'] = (r['wall'] - r['busy']) / 1e9
    for k, (w, b, n) in r['kinds'].items():
        out[f'kind {k} wall'] += w / 1e9; out[f'kind {k} busy'] += b / 1e9; out[f'kind {k} idle'] += (w - b) / 1e9
    for key, (w, b, nw, wn) in r['stages'].items():
        kind, stage = key.split('|', 1)
        f = fam(stage)
        out[f'stage {f} wall'] += w / 1e9; out[f'stage {f} busy'] += b / 1e9; out[f'stage {f} idle'] += (w - b) / 1e9
        out[f'stage {f} waits'] += nw
        out[f'stagekind {kind}/{f} wall'] += w / 1e9; out[f'stagekind {kind}/{f} busy'] += b / 1e9
        out[f'stagekind {kind}/{f} idle'] += (w - b) / 1e9
    for key, (cnt, tot, wake, host) in r['causes'].items():
        kind, stage, cause = key.split('|')
        if cause == 'residency commit': c = 'residency'
        elif cause.startswith('wait:alloc'): c = 'alloc wait'
        elif cause.startswith('wait'): c = 'wait:' + fam(stage)
        else: c = 'host:' + fam(stage)
        out[f'cause {c}'] += tot / 1e9; out[f'cause {c} n'] += cnt
        out[f'causekind {kind} {c}'] += tot / 1e9
        if cause.startswith('wait'):
            out[f'cause {c} wake'] += wake / 1e9; out[f'cause {c} host'] += host / 1e9
    return out

rows = []
for path in sys.argv[1:]:
    for r in json.load(open(path)):
        rows.append(roll(r))
keys = sorted({k for r in rows for k in r})
med = {k: statistics.median([r.get(k, 0.0) for r in rows]) for k in keys}
lo_ = {k: min(r.get(k, 0.0) for r in rows) for k in keys}
hi_ = {k: max(r.get(k, 0.0) for r in rows) for k in keys}
print(f"# {len(rows)} proofs; medians [min..max] in seconds per proof")
for prefix in ('wall', 'busy', 'idle', 'kind ', 'cause ', 'causekind ', 'stage ', 'stagekind '):
    for k in keys:
        if k == prefix or (prefix.endswith(' ') and k.startswith(prefix)):
            if med[k] < 0.005 and not k.endswith(' n') and not k.endswith('waits'): continue
            print(f"{k:60s} {med[k]:9.3f}  [{lo_[k]:.3f}..{hi_[k]:.3f}]")
