#!/usr/bin/env python3
"""T3: run the existing sp1-gpu crate tests on Metal, one process per test, and write a status list.

PLAN section 6, row T3: the GPU-crate tests are the primary conformance suite; each kernel item
turns its tests green. Every test runs in a process of its own because an unported getter aborts
the whole process (`kernels::launchable_kernel` panics inside `extern "C"`), which would hide the
status of every later test in the same binary.

Subcommands (normally driven by `t3_status.sh`):

    t3_status.py run    --bins BINS.json --out RESULTS.tsv --logs DIR [--timeout S] [--only REGEX]
                        [--class light|heavy] [--retry RESULTS.tsv --retry-status STATUS]
    t3_status.py merge  --base RESULTS.tsv --update RETRY.tsv --out MERGED.tsv
    t3_status.py report --results RESULTS.tsv [--results MORE.tsv ...] --table KERNEL_TABLE.rs --md T3-status.md [--meta K=V ...]

`BINS.json` is the list of test executables, one JSON object per line as `cargo test --no-run
--message-format=json` prints its `compiler-artifact` messages. `run` is meant to be the command of
one `gpu-run --light` (the caller's admission), and runs the tests strictly one after another.

Status values:
    pass      the test passed
    fail      the test failed (assertion or panic) for a reason other than the ones below
    unported  the process stopped at a Metal kernel, probe or entry point that is not ported yet;
              `detail` names it (the first one reached, so later ones are not known yet)
    needs-elf the test loads a guest ELF that is only a placeholder on this Mac (prepare_elfs.sh)
    over-budget  an allocation did not fit the gpu-run class budget (t3_status.sh reruns these once
              under plain, exclusive `gpu-run`; the `class` column says which run gave the status)
    timeout   killed after --timeout seconds
    crash     the process died from a signal without any of the messages above
    ignored   `#[ignore]` upstream; listed, not run (run with the test's own instructions)
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

UNPORTED_PATTERNS = [
    # kernels::launchable_kernel (H2/H1c)
    (re.compile(r"Metal kernel `([^`]+)` \(getter declared in sys/src/([a-z_0-9]+)\.rs\) is not ported"),
     lambda m: (m.group(1), m.group(2))),
    # metal::layout_probes (T3)
    (re.compile(r"Metal layout probe `([^`]+)` is not ported"), lambda m: (m.group(1), "layout_probes")),
    # metal::entry (H1d): DFT and other entry points that return an error until their item lands
    (re.compile(r"([A-Za-z_0-9]+) is not ported to Metal yet \(([A-Za-z0-9′']+)"),
     lambda m: (m.group(1), "entry:" + m.group(2))),
]
ELF_PATTERNS = [
    re.compile(r"Failed to load ELF"),
    re.compile(r"(?i)elf.*(too short|invalid magic|could not parse|unexpected eof|parse error)"),
]
PANIC_LINE = re.compile(r"^thread '.*' panicked at (.*)$")


def list_tests(exe, cwd, ignored):
    args = [exe, "--list", "--format", "terse"]
    if ignored:
        args.append("--ignored")
    out = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"{exe} --list failed: {out.stderr[-2000:]}")
    names = []
    for line in out.stdout.splitlines():
        if line.endswith(": test"):
            names.append(line[: -len(": test")])
    return names


def classify(rc, output, timed_out):
    if timed_out:
        return "timeout", ""
    # A pass wins over every message below: some tests provoke a budget refusal on purpose.
    if rc == 0 and re.search(r"test result: ok\. 1 passed", output):
        return "pass", ""
    m = re.search(r"sp1-gpu-sys \(Metal\): a ([0-9.]+ GiB) allocation does not fit in the Metal working-set "
                  r"budget: ([0-9.]+ GiB) in use of ([0-9.]+ GiB)", output)
    if m:
        return "over-budget", f"{m.group(1)} with {m.group(2)} in use of {m.group(3)}"
    for pat, get in UNPORTED_PATTERNS:
        m = pat.search(output)
        if m:
            name, where = get(m)
            return "unported", f"{name} ({where})"
    if "not ported" in output:
        line = next(line for line in output.splitlines() if "not ported" in line)
        return "unported", line.strip()[:200]
    for pat in ELF_PATTERNS:
        if pat.search(output):
            return "needs-elf", ""
    if rc == 0 and re.search(r"test result: ok\. 0 passed", output):
        return "fail", "the test did not run (0 passed; name filter?)"
    panic = ""
    for line in output.splitlines():
        m = PANIC_LINE.match(line)
        if m:
            idx = output.splitlines().index(line)
            following = output.splitlines()[idx + 1 : idx + 2]
            panic = (m.group(1) + (": " + following[0].strip() if following else ""))[:240]
            break
    if rc < 0:
        return "crash", f"signal {-rc}" + (f"; {panic}" if panic else "")
    return "fail", panic or f"exit {rc}"


def short_target(art):
    target = art["target"]
    kind = target["kind"][0]
    pkg = art["package_id"]
    # package_id: "path+file:///…/crates/zerocheck#sp1-gpu-zerocheck@6.1.0" or "sp1-gpu-zerocheck 6.1.0 (…)"
    m = re.search(r"#([A-Za-z0-9_\-]+)@", pkg) or re.match(r"([A-Za-z0-9_\-]+) ", pkg)
    package = m.group(1) if m else pkg
    name = "lib" if kind == "lib" else f"{kind}:{target['name']}"
    return package, name


def cmd_run(a):
    arts = []
    with open(a.bins) as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if msg.get("reason") != "compiler-artifact" or not msg.get("executable"):
                continue
            if not msg.get("profile", {}).get("test"):
                continue
            arts.append(msg)
    arts.sort(key=lambda m: short_target(m))
    only = re.compile(a.only) if a.only else None
    retry = None
    if a.retry:
        retry = {(r["package"], r["target"], r["test"]) for r in read_rows(a.retry)
                 if r["status"] == a.retry_status}
    os.makedirs(a.logs, exist_ok=True)
    rows = []
    started = time.time()
    for art in arts:
        package, target = short_target(art)
        exe = art["executable"]
        cwd = os.path.dirname(art["manifest_path"])
        names = list_tests(exe, cwd, ignored=False)
        ignored = set(list_tests(exe, cwd, ignored=True))
        for name in names:
            full = f"{package} {target} {name}"
            if only and not only.search(full):
                continue
            if retry is not None and (package, target, name) not in retry:
                continue
            if name in ignored:
                rows.append((package, target, name, "ignored", "", "0.0", "-"))
                continue
            log = os.path.join(a.logs, re.sub(r"[^A-Za-z0-9_.\-]", "_", f"{package}__{target}__{name}")
                               + (".heavy" if a.cls == "heavy" else "") + ".log")
            t0 = time.time()
            timed_out = False
            with open(log, "w") as lf:
                lf.write(f"# {exe} --exact {name} --test-threads=1 --nocapture (cwd {cwd})\n")
                lf.flush()
                proc = subprocess.Popen(
                    [exe, "--exact", name, "--test-threads=1", "--nocapture"],
                    cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=a.timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    rc = proc.wait()
            secs = time.time() - t0
            with open(log, errors="replace") as lf:
                output = lf.read()
            status, detail = classify(rc, output, timed_out)
            rows.append((package, target, name, status, detail.replace("\t", " "), f"{secs:.1f}", a.cls))
            print(f"[{time.time() - started:7.0f}s] {status:9} {secs:7.1f}s {full}  {detail}", flush=True)
    write_rows(a.out, [dict(zip(COLUMNS, r)) for r in rows])
    counts = {}
    for r in rows:
        counts[r[3]] = counts.get(r[3], 0) + 1
    print("totals: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), flush=True)


COLUMNS = ["package", "target", "test", "status", "detail", "secs", "class"]


def read_rows(path):
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            rows.append(dict(zip(COLUMNS, line.rstrip("\n").split("\t"))))
    return rows


def write_rows(path, rows):
    with open(path, "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(r[c] for c in COLUMNS) + "\n")


def cmd_merge(a):
    update = {(r["package"], r["target"], r["test"]): r for r in read_rows(a.update)}
    rows = [update.get((r["package"], r["target"], r["test"]), r) for r in read_rows(a.base)]
    write_rows(a.out, rows)


def kernel_modules(table_path):
    text = open(table_path).read()
    return dict(re.findall(r'name: "([^"]+)",\s*module: "([^"]+)"', text))


STATUS_ORDER = ["pass", "fail", "unported", "over-budget", "needs-elf", "timeout", "crash", "ignored"]


def cmd_report(a):
    rows = [r for path in a.results for r in read_rows(path)]
    modules = kernel_modules(a.table)
    meta = dict(kv.split("=", 1) for kv in (a.meta or []))
    out = []
    w = out.append
    w("# T3 status: the sp1-gpu crate tests on Metal")
    w("")
    w("Generated by `sp1-gpu/tools/metal/t3/t3_status.sh` (T3, `docs/metal-port/PLAN.md` section 6); "
      "do not edit by hand, rerun the script. Each kernel item reruns it for its crates and commits the "
      "updated list (`--only` limits the run; `report` merges nothing, so commit a full run at merge).")
    w("")
    for k in ["date", "commit", "machine", "command", "budget", "elf"]:
        if k in meta:
            w(f"- {k}: {meta[k]}")
    w("")
    w("Status values: `pass`; `fail` (assertion or panic); `unported` (stopped at the first Metal kernel, "
      "probe or entry point that is not ported; later ones are not known yet); `needs-elf` (loads a guest "
      "ELF that is a placeholder on this Mac); `timeout`; `crash` (signal, no known message); `ignored` "
      "(`#[ignore]` upstream, not run); `over-budget` (an allocation did not fit even the exclusive "
      "class budget). Class `light` is `gpu-run --light` (2 GiB); `heavy` is the rerun of the light run's "
      "`over-budget` tests under plain, exclusive `gpu-run` (16 GiB).")
    w("")
    w("## Totals per crate")
    w("")
    w("| Package | " + " | ".join(STATUS_ORDER) + " | total |")
    w("|---|" + "---|" * (len(STATUS_ORDER) + 1))
    pkgs = sorted({r["package"] for r in rows})
    grand = {s: 0 for s in STATUS_ORDER}
    for pkg in pkgs:
        c = {s: 0 for s in STATUS_ORDER}
        for r in rows:
            if r["package"] == pkg:
                c[r["status"]] = c.get(r["status"], 0) + 1
        for s in STATUS_ORDER:
            grand[s] += c[s]
        w(f"| {pkg} | " + " | ".join(str(c[s]) for s in STATUS_ORDER) + f" | {sum(c.values())} |")
    w("| **all** | " + " | ".join(f"**{grand[s]}**" for s in STATUS_ORDER) + f" | **{sum(grand.values())}** |")
    w("")
    blockers = {}
    for r in rows:
        if r["status"] == "unported":
            blockers.setdefault(r["detail"], []).append(r)
    if blockers:
        w("## First blocking kernel (unported tests)")
        w("")
        w("A test is listed under the first unported kernel it reached. Porting that kernel moves the test "
          "on; it may then stop at the next one.")
        w("")
        w("| Kernel (where) | sys/src module | Tests |")
        w("|---|---|---|")
        for k, rs in sorted(blockers.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            name = k.split(" ")[0]
            mod = modules.get(name, "—")
            w(f"| `{k}` | {mod} | {len(rs)} |")
        w("")
    w("## Per test")
    w("")
    for pkg in pkgs:
        w(f"### {pkg}")
        w("")
        w("| Target | Test | Status | Detail | s | Class |")
        w("|---|---|---|---|---|---|")
        for r in rows:
            if r["package"] != pkg:
                continue
            detail = r["detail"].replace("|", "\\|")
            w(f"| {r['target']} | `{r['test']}` | {r['status']} | {detail} | {r['secs']} | {r['class']} |")
        w("")
    with open(a.md, "w") as f:
        f.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bins", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--logs", required=True)
    r.add_argument("--timeout", type=float, default=600)
    r.add_argument("--only")
    r.add_argument("--class", dest="cls", default="light", choices=["light", "heavy"])
    r.add_argument("--retry")
    r.add_argument("--retry-status", default="over-budget")
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True)
    m.add_argument("--update", required=True)
    m.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--results", required=True, action="append",
                   help="one or more results TSVs (e.g. one per --only group), concatenated")
    p.add_argument("--table", required=True)
    p.add_argument("--md", required=True)
    p.add_argument("--meta", action="append")
    a = ap.parse_args()
    {"run": cmd_run, "merge": cmd_merge, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
