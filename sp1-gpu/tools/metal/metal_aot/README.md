# Offline Metal binary archives (skeleton; T1, finished by O8)

`build_archive.py` builds `MTLBinaryArchive` files for `sp1_gpu.metallib` with the Metal toolchain's
`metal-tt` (no GPU), named for H1d's loader (`sys/src/metal/pso.rs`):
`sp1-<parallel_digest(metallib)[:24]>-<arch>-<os key>-<checksum16>.binarchive`. Ported from risc0's
`tools/metal_aot/build_archive.py` without function-constant specialisation.

```sh
source ~/zkminer/env.sh
LIB=$(find target -path '*/build/sp1-gpu-sys*/out/sp1_gpu.metallib' | xargs ls -t | head -1)
python3 -I sp1-gpu/tools/metal/metal_aot/build_archive.py --metallib "$LIB" \
    --arch applegpu_g17s --os-key build --out DIR --manifest DIR/manifest.jsonl
SP1_T1_AOT_DIR=DIR ~/zkminer/bin/gpu-run --light -- \
    cargo test -p sp1-gpu-sys --test metal_audit -- --ignored aot_archive_from_build_archive_py_is_hit
```

The library must be the one the binary embeds (the digest is in the name). Verified on the M5 Max
(T1 note): a 1-kernel archive of the H0 library was a hit (`PsoSource::Archive`). Left for O8: every
GPU family and OS key, the archive beside the server binary in the kit, and timings.
