#!/usr/bin/env python3
"""Offline (AOT) Metal binary archives for sp1_gpu.metallib (PLAN 3.6; T1 skeleton, finished by O8).

Ported from risc0's tools/metal_aot/build_archive.py (risc0-3.1-rebased 81ee699e3), without the
function-constant specialisation (SP1 has none yet). The runtime loader is H1d's
sys/src/metal/pso.rs (`SP1_METAL_ARCHIVE_DIR`, default: beside the executable): it opens only

    sp1-<digest(metallib)[:24]>-<arch>-<os key>-<checksum16>.binarchive

where digest and checksum are the parallel chunked sha256 below (pso.rs `parallel_digest`), arch is
`MTLDevice.architecture.name` (the `metal-tt -arch` name, e.g. applegpu_g17s on an M5 Max), and the
OS key is `os<ProductBuildVersion>` (tried first) or `macos<major>`. The checksum is checked before
Metal reads the file; every pipeline is created with fail-on-miss, so a kernel missing from the
archive is compiled from the library as without archives.

usage: build_archive.py --metallib FILE --arch ARCH [--arch ARCH ...] --out DIR
                        [--names N1,N2,...] [--unit sp1] [--os-key major|build|KEY]
                        [--macos-min M.m] [--metal-tt PATH] [--jobs N] [--manifest FILE]
  --names    kernels to put in the archive (default: every kernel of the metallib, from
             metal-objdump -d).
  --os-key   major (default): `macos<N>`, N = the major of --macos-min; build: `os<this Mac's
             ProductBuildVersion>`; anything else is used as given.
  --macos-min  default: this Mac's `<major>.0` (an archive is per OS: PLAN 3.6; macOS 26 archives
             need a macOS 26 machine to validate).
No GPU is used. Work files go to DIR/.work (persistent scratch, never the system temp directory).
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time

CHUNK = 1 << 20
MODULE_RE = re.compile(r'^0x[0-9a-f]+ -- ([\w.$]+):$', re.M)


def chunked_digest(data: bytes) -> str:
    """pso.rs `parallel_digest`: sha256(le64(len) || sha256(chunk_i)...) as hex."""
    h = hashlib.sha256(struct.pack('<Q', len(data)))
    for i in range(0, len(data), CHUNK):
        h.update(hashlib.sha256(data[i:i + CHUNK]).digest())
    return h.hexdigest()


def os_key(arg: str, macos_min: str) -> str:
    if arg == 'major':
        return 'macos' + macos_min.split('.')[0]
    if arg == 'build':
        b = subprocess.run(['sw_vers', '-buildVersion'], capture_output=True, text=True, check=True).stdout.strip()
        return 'os' + b
    return arg


def this_macos_major() -> str:
    v = subprocess.run(['sw_vers', '-productVersion'], capture_output=True, text=True, check=True).stdout.strip()
    return v.split('.')[0] + '.0'


def tool(name: str, explicit=None) -> str:
    if explicit:
        return explicit
    p = shutil.which(name)
    if p:
        return p
    return os.path.join(os.environ.get('METAL_TC', ''), 'usr', 'bin', name)


def tt_version(tt: str) -> str:
    r = subprocess.run([tt, '-version'], capture_output=True, text=True)
    out = (r.stdout or r.stderr).strip()
    return out.splitlines()[0] if out else 'unknown'


def kernel_names(metallib: str) -> list:
    dis = subprocess.run([tool('metal-objdump'), '-d', metallib], capture_output=True, text=True, check=True).stdout
    return sorted(set(MODULE_RE.findall(dis)))


def script_for(libpath, names):
    return {'libraries': {'paths': [{'label': 'lib', 'path': libpath}]},
            'pipelines': {'compute_pipelines': [{'compute_function': f'alias:lib#{n}'} for n in names]}}


def build_one(tt, arch, a, script, work, digest, key, names, version, lib_sha):
    raw = os.path.join(work, f'{arch}.binarchive')
    t0 = time.time()
    r = subprocess.run([tt, '-arch', arch, '-macos-version-min', a.macos_min, '-o', raw, script],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return arch, None, f'metal-tt failed for {arch}: {r.stderr.strip()[-2000:]}'
    with open(raw, 'rb') as fh:
        content = fh.read()
    stem = f'{a.unit}-{digest}-{arch}-{key}'
    name = f'{stem}-{chunked_digest(content)[:16]}.binarchive'
    for old in os.listdir(a.out):
        if old.startswith(stem + '-') and old.endswith('.binarchive'):
            os.remove(os.path.join(a.out, old))
    dst = os.path.join(a.out, name)
    shutil.copyfile(raw, dst + '.tmp')
    os.replace(dst + '.tmp', dst)
    os.remove(raw)
    rec = {'file': name, 'unit': a.unit, 'arch': arch, 'os_key': key, 'macos_min': a.macos_min,
           'metallib_digest24': digest, 'metallib_sha256': lib_sha, 'names': names, 'bytes': len(content),
           'sha256': hashlib.sha256(content).hexdigest(), 'metal_tt': version,
           'build_seconds': round(time.time() - t0, 1)}
    return arch, rec, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metallib', required=True)
    ap.add_argument('--unit', default='sp1')
    ap.add_argument('--names', default=None, help='comma-separated kernel names (default: all)')
    ap.add_argument('--arch', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--os-key', default='major')
    ap.add_argument('--metal-tt', default=None)
    ap.add_argument('--macos-min', default=None)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--manifest', default=None)
    a = ap.parse_args()
    tt = tool('metal-tt', a.metal_tt)
    if not os.path.exists(tt):
        sys.exit(f'metal-tt not found ({tt}); pass --metal-tt or source ~/zkminer/env.sh')
    if '-' in a.unit:
        sys.exit('unit names must not contain "-"')
    a.macos_min = a.macos_min or this_macos_major()
    if not re.match(r'^\d+\.\d+$', a.macos_min):
        sys.exit(f'--macos-min must be <major>.<minor> (got {a.macos_min!r})')
    with open(a.metallib, 'rb') as fh:
        lib = fh.read()
    digest = chunked_digest(lib)[:24]
    lib_sha = hashlib.sha256(lib).hexdigest()
    names = [n for n in a.names.split(',') if n] if a.names else kernel_names(a.metallib)
    if not names:
        sys.exit(f'no kernels in {a.metallib}')
    key = os_key(a.os_key, a.macos_min)
    if '-' in key:
        sys.exit(f'OS key {key!r} must not contain "-"')
    version = tt_version(tt)
    os.makedirs(a.out, exist_ok=True)
    work = os.path.join(a.out, '.work')
    os.makedirs(work, exist_ok=True)
    libpath = os.path.join(work, 'lib.metallib')
    shutil.copyfile(a.metallib, libpath)
    script = os.path.join(work, 'pipelines.mtlp-json')
    with open(script, 'w') as f:
        json.dump(script_for(libpath, names), f)
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = [ex.submit(build_one, tt, arch, a, script, work, digest, key, names, version, lib_sha)
                for arch in a.arch]
        for fut in concurrent.futures.as_completed(futs):
            arch, rec, err = fut.result()
            if err:
                print(err, file=sys.stderr)
                failed = True
                continue
            print(f"{os.path.join(a.out, rec['file'])} ({rec['bytes']} bytes, {len(names)} kernels, "
                  f"{rec['build_seconds']} s)", flush=True)
            if a.manifest:
                with open(a.manifest, 'a') as m:
                    m.write(json.dumps(rec) + '\n')
    shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
