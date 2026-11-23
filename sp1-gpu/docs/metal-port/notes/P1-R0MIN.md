# P1-R0MIN: shipped RISC Zero metallibs target the macOS 26 minimum (X8)

Date 2026-11-22. Machine M5 Max, macOS 27.2.1 (26B131).

**Verdict: PASS.** The shipped kit's RISC Zero Metal worker is built for the macOS 26 minimum, in both its
Mach-O load commands and its embedded metallibs. No zk-miner issue is needed.

## Checks

The coordinator did the primary check. The W0 gate agent re-checked it on the newest kit tarball on disk and
logged the result.

| Check | Result |
|---|---|
| Embedded metallib AIR triples in `provers/zkminer-prove-risc0-metal` | **531** occurrences, all `air64_v28-apple-macosx26.0.0`. There are 0 `air64_v29` or `macosx27.2` triples, which is what a default build would record (E14). |
| `LC_BUILD_VERSION` of `provers/zkminer-prove-risc0-metal` | `minos 26.0`, `sdk 27.2` |
| `LC_BUILD_VERSION` of `zkminer` (CLI) | `minos 26.0`, `sdk 27.2` |
| `BUILDINFO` | `min_macos=26.0`, `binaries_minos=26.0`, `metal_target=26.0`, `metal_sdk=27.2`, `metal_compiler=Apple metal version 32023.922`, commit `f539d5cc0a41` |

- Kit re-checked by the gate agent: `/Users/user/zkminer/scratch/w10/rc2/dist/zkminer-0.1.0-macos-arm64.tar.gz`,
  sha256 `6ec9411eb14b9d5310cfba92b6635c407484ca8a68bc77219f66a561f05c4cb3`, dated 2026-11-19.
- Log: `/Users/user/zkminer/scratch/sp1/W0/P1-R0MIN/r0min-check.log`. The 192 MB extracted kit was deleted
  after the check.
- How the triples were read: `grep -aoE 'air64_v[0-9]+-apple-macosx[0-9.]+'` over the worker binary, which
  embeds the metallibs. `otool -l` was used for `LC_BUILD_VERSION`.

## Limits

- This shows what the kit records as its target. It does not show that the kit loads on a macOS 26 machine;
  P1-M14's owner run covers that question for the probe pack.
- No cargo build was run, so there was no `CARGO_TARGET_DIR`.

## Consequence for SP1

H0 must build the SP1 metallib the same way, from `ZKMINER_MACOS_MIN` with `-mmacosx-version-min=26.0`
(PLAN 3.0, E14), and should copy the kit's `BUILDINFO` fields (`metal_target`, `metal_compiler`).
