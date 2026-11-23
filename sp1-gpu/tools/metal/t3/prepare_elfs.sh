#!/usr/bin/env bash
# T3: make the `test-artifacts` crate compile on a Mac without the Succinct guest toolchain.
#
# `crates/test-artifacts/build.rs` points `include_elf!` at
# <target>/elf-compilation/riscv64im-succinct-zkvm-elf/release/<name>, and SP1_SKIP_PROGRAM_BUILD=true
# skips the guest builds. This script creates those files in the given target dir only (never in git):
#   - every name the build expects, as an EMPTY placeholder (a test that loads one fails at ELF parse,
#     which the status runner reports as `needs-elf`);
#   - `fibonacci-program-tests` (test_artifacts::FIBONACCI_ELF, the only artifact the sp1-gpu crate tests
#     load) as a COPY of a checked-in stand-in ELF (T3_FIB_ELF, default: the sp1-gpu fibonacci program
#     in prover_components/programs). The real artifact takes no input; the stand-in reads n, which
#     `tracegen_setup::setup` writes on macOS when SP1_GPU_TEST_FIB_STDIN_N is set (t3_status.sh sets
#     10, the n of the real artifact). It is not the artifact the CUDA tests use; T3-status.md says so.
#     It is copied on every run (T3_FIB_ELF=keep leaves an existing non-empty file, e.g. a real build).
# Other existing non-empty files are left alone (a real guest build wins).
set -euo pipefail
target="${1:?usage: prepare_elfs.sh <CARGO_TARGET_DIR>}"
repo="$(cd "$(dirname "$0")/../../../.." && pwd)"
fib="${T3_FIB_ELF:-$repo/sp1-gpu/crates/prover_components/programs/fibonacci/riscv64im-succinct-zkvm-elf}"
dir="$target/elf-compilation/riscv64im-succinct-zkvm-elf/release"
mkdir -p "$dir"
names=(auipc-sign-extension-test biguint-mul-test bls-decompress-test bls12381-add-test
  bls12381-double-test bls12381-fp-test bls12381-fp2-addsub-test bls12381-fp2-mul-test bls12381-mul-test
  bn254-add-test bn254-double-test bn254-fp-test bn254-fp2-addsub-test bn254-fp2-mul-test bn254-mul-test
  cycle-tracker-test ed-add-test ed-decompress-test ed25519-program fibonacci-blake3-test
  fibonacci-program-tests groth16_verify groth16_verify_blake3 hello-world-program keccak-permute-test
  keccak256-test memory-tester panic-test plonk_verify plonk_verify_blake3 secp256k1-add-test
  secp256k1-bench-test secp256k1-decompress-test secp256k1-double-test secp256k1-mul-test
  secp256r1-add-test secp256r1-decompress-test secp256r1-double-test sha-compress-test sha-extend-test
  sha2-test ssz-withdrawals-test tendermint-benchmark-program trap-exec-program trap-load-store-program
  u256x2048-mul verify-proof)
for n in "${names[@]}"; do
  f="$dir/$n"
  if [ "$n" = fibonacci-program-tests ]; then
    if [ "$fib" = keep ]; then [ -s "$f" ] || : > "$f"; continue; fi
    cmp -s "$fib" "$f" || cp "$fib" "$f"
    continue
  fi
  if [ -s "$f" ]; then continue; fi
  : > "$f"
done
echo "prepare_elfs: $dir ($(ls "$dir" | wc -l | tr -d ' ') files; fibonacci-program-tests <- $fib)"
