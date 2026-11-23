# P1-ELF: guest ELFs from CI (owner decision D4)

Status: **done**. The 7 zk-miner SP1 guests are in `~/zkminer/fixtures/sp1/elf` with `SHA256SUMS`,
`PROVENANCE.md` and `restore.sh`. No Succinct toolchain was installed. Measured 2026-11-22 on the M5 Max.

## Source
- zk-miner CI already builds them: `build-windows.yml` job `sp1-guests` (ubuntu-latest) runs
  `sp1up --version 6.0.1`, then `cargo prove build` per guest. It uploads artifact `sp1-guests`, which the
  Windows worker job consumes via `ZKMINER_SP1_GUESTS_DIR`. The workflow is `workflow_dispatch` only.
- Fetched with `gh run download 45012929735 -R hemilabs/zk-miner -n sp1-guests` (commit `8fd3a88`).
  Run 45005063926 (`bf932db`) produced byte-identical files.
- The guest sources and lockfiles at `8fd3a88` equal the beta `metal-3.1-v2` `4d61d56` (empty diff over
  `crates/zkminer-prover/guests/{sp1,common}`).
- The set is exactly `EMBEDDED_GUESTS` in `zkminer-prove-sp1/build.rs`: fibonacci, sha256-chain,
  ecdsa-verify, bigint-mul, memory-merkle, chacha-mix, zkop-mix. The other guest dirs (torture, edge-case,
  and so on) are not embedded and are not in the artifact.
- No prebuilt ELFs existed on disk before this (no `~/.sp1`, none under `~/zkminer`). No GitHub releases
  are listed for hemilabs/zk-miner.

## Usable via `ZKMINER_SP1_GUESTS_DIR`
`ZKMINER_SP1_GUESTS_DIR=~/zkminer/fixtures/sp1/elf cargo check --locked -p zkminer-prove-sp1 --bin
zkminer-prove-sp1` in the beta worktree exits 0 (38.6 s). The build-script output sets all 7
`SP1_ELF_*-sp1-guest` to the fixture paths. `check-zkminer.log` shows only the exit and timing; the
build-script output itself was captured on the review re-run (`review/buildscript-output.txt`, 40.5 s, exit 0).

## SDK 6.8.1 vs CI `sp1up` 6.0.1
What the mismatch actually is:
- **Guest library:** every guest pins `sp1-zkvm =6.8.1` (lock: sp1-lib 6.8.1, sp1-primitives 6.10.0). The
  zkVM ABI in the ELF (entrypoint, syscalls, allocator) is therefore 6.8.1, which matches the SDK.
  Strings in the ELFs show `sp1-zkvm-6.8.1` sources.
- **Compiler:** cargo-prove 6.0.1 installs Succinct rustc toolchain tag `succinct-1.93.0-64bit` (the ELFs
  say `rustc version 1.93.0-dev`). cargo-prove 6.8.1 (and the pinned `d20bbb645`) would install
  `succinct-1.96.0-64bit-v2`.
- **Build flags:** I diffed `crates/build` between upstream v6.0.1 (`4559682e9`) and v6.8.1 (`c84ada1ed`).
  The only change to guest rustflags is `--image-base`, and only under the non-default `may_dump_elf`
  feature. The default flags are unchanged. The fork has no changes in `crates/{build,cli,zkvm}` against
  v6.8.1.

Measured validity at the pin: the pinned SDK's CPU executor (`ProverClient::builder().cpu()`,
`execute` only) runs all 7 with the worker's inputs, exit_code 0. zkop-mix at the scored 3202 iterations
gives **50,007,139 instructions, exactly `ZKOP_MIX_SP1_CYCLES`**. The counts and public values are
tabled in `PROVENANCE.md`. One run took 12.15 s wall including 7.44 s of client build (`build_client_s` in `exec2-ci.log`), with 8.6 GB max RSS
(`/usr/bin/time -l`). Most of that is the CPU prover client, not execution.

Cross-check against what ships: I extracted the ELFs embedded in the Linux `zkminer-prove-sp1` from
build-docker run 44519724863 (`dist-sp1`). Those were compiled by Dockerfile.build through build.rs and
`sp1_build` 6.8.1, with the same sp1up 6.0.1 toolchain. They are not byte-identical: the registry paths are
`/usr/local/cargo` vs `/home/runner/.cargo`. Their instruction counts and public values are identical to
the fixtures for all 8 runs (`exec2-docker.log`).

**Verdict:** the ELFs are valid for SDK 6.8.1 at `d20bbb645`, and they are the same programs the
Linux and Windows releases score with. Do **not** rebuild them with the 1.96 toolchain for the Mac alone.
That would make the Mac's zkop-mix differ from every other platform's and could move the cycle count off
`ZKOP_MIX_SP1_CYCLES`. Bump the toolchain on every platform at once (Dockerfile.build:353-354 and
build-windows.yml together), re-measuring the constant. That is a zk-miner decision, not a Metal-port
blocker.

## Proposed CI change (for ZS5/ZS7, not made here)
1. `build-windows.yml` `sp1-guests`: `retention-days: 7` is hard-coded. This artifact expires on
   2026-11-29, so `restore.sh` then needs a new run id. Use `${{ inputs.retention_days }}` there, or
   attach `sp1-guests` (plus SHA256SUMS) to releases. That gives the Mac kit (ZS5) a durable, toolchain-free
   source.
2. The Mac build (`Makefile.mac`/`build-macos.yml`, ZS5/ZS7) should set `ZKMINER_SP1_GUESTS_DIR` from that
   artifact, as the Windows worker job does. The Mac runner then also needs no Succinct toolchain.
3. Optional: `cargo prove build --docker`, or a fixed `CARGO_HOME`, for byte-reproducible ELFs across the
   Docker and runner paths (today they differ only in embedded paths).

## Files
- Fixtures: `~/zkminer/fixtures/sp1/elf/{*-sp1-guest,SHA256SUMS,PROVENANCE.md,restore.sh}`.
  `restore.sh` verifies the files, or re-downloads and checks them (tested on an empty copy).
- Scratch `~/zkminer/scratch/sp1/W0/P1-ELF/`:
  - `elfexec/`: execute-only crate (path dep on the fork's `crates/sdk` only; rebuild is about 2 min);
  - `exec*.log`, `check-zkminer.log`, `docker-crosscheck.log`;
  - `scripts/`: embedded-ELF search and extraction;
  - `dl/`: both CI artifacts and the Linux worker, kept as cross-check evidence, 66 MB;
  - `docker-elf-named/`: the ELFs extracted from the Linux worker.
  - Both cargo target dirs were deleted.

## Review (independent reviewer, 2026-11-22)
Checked against the logs and sources; the method matches D4 (CI artifact via `gh run download`, no Succinct
toolchain installed: no `~/.sp1`).
- Re-verified: `shasum -c SHA256SUMS` OK for the fixtures and both downloaded runs (byte-identical);
  `gh api` confirms artifact 14751200811 `sp1-guests`, expiry 2026-11-29T10:36:03Z and digest as recorded;
  run 45012929735 is `8fd3a88` (`max/usability`), job `sp1-guests` succeeded, run concluded failure
  (`test-windows`); run 45005063926 is `bf932db`. `git diff 8fd3a88 4d61d56` over the guest dirs is empty.
  `ZKOP_MIX_SP1_CYCLES = 50_007_139` and `ZKOP_MIX_ITERATIONS = 3202` (`zkminer-prover-protocol/src/types.rs`)
  match `exec2-ci.log`. `build-windows.yml` has `sp1up --version 6.0.1` and `retention-days: 7` on
  `sp1-guests`; `Dockerfile.build:353-354` installs sp1up 6.0.1. ELF strings show `sp1-zkvm-6.8.1`.
- All instruction counts and public values in the summary are in `exec2-ci.log` and `exec2-docker.log`
  (identical); `exec.log`/`exec-docker.log` are earlier runs with the same counts.
- Corrected: client build time was 7.44 s in `exec2-ci.log`, not 7.11 s. The claim that the build script
  sets all 7 `SP1_ELF_*` was not in `check-zkminer.log`; re-run and captured in
  `~/zkminer/scratch/sp1/W0/P1-ELF/review/` (review target dir deleted).
- Naming: commit `4d61d56` is the head of the local beta worktree, whose branch is
  `rebase/metal-3.1-full`; no local `metal-3.1-v2` ref exists in that worktree.
- Not independently verifiable here: the toolchain tags that cargo-prove 6.8.1 would install
  (`succinct-1.96.0-64bit-v2`) and the `crates/build` flag diff are taken from the implementer's source
  reading, not re-done.
