# Build environment for the Apple Metal backend of sp1-gpu on an Apple-silicon Mac
# (docs/metal-port/PLAN.md, item H0; errata E-W0-5 and E-W0-9). Source it, from bash or zsh, before
# `cargo build -p sp1-gpu-server` and the like:
#
#     source sp1-gpu/scripts/metal-env.sh
#
# Sources the Metal toolchain and Go 1.24+ must already be on PATH (zk-miner Macs:
# `source ~/zkminer/env.sh`). It sets the minimum macOS everywhere it is recorded, from
# ZKMINER_MACOS_MIN (default 26.0, the zk-miner kit's minimum; `sdk` keeps the toolchains' defaults):
#   - the Metal kernels (sp1-gpu-sys build.rs reads ZKMINER_MACOS_MIN itself);
#   - C/C++ objects built by the `cc` crate (ring, blake3, mimalloc): CFLAGS/CXXFLAGS for
#     aarch64-apple-darwin;
#   - cgo objects of gnark-ffi's Go archive: CGO_CFLAGS/CGO_LDFLAGS;
#   - the Rust link (LC_BUILD_VERSION minos): CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS, the same
#     flags as the kit's scripts/ci/assemble-macos.sh. No strip step (`-C strip=none`, with the
#     linker's -S instead): for a minimum of 12.0 or later the Command Line Tools' strip leaves a
#     string table dyld refuses to load.
# Without it, cc/cgo objects target the SDK (27.2) while Rust links for 11.0: 36 ld warnings in the
# server link (P1-BUILD A2).
#
# It never uses MACOSX_DEPLOYMENT_TARGET (the kit refuses it; it would also reach the guest builds)
# and stops when that is set. Sourcing it twice adds nothing twice. RUSTFLAGS must be unset: it would
# replace the target rustflags set here.

_sp1_metal_env() {
  local min="${ZKMINER_MACOS_MIN:-26.0}" flag rf
  if [ -n "${MACOSX_DEPLOYMENT_TARGET:-}" ]; then
    echo "metal-env.sh: unset MACOSX_DEPLOYMENT_TARGET (ZKMINER_MACOS_MIN sets the minimum macOS)" >&2
    return 1
  fi
  if [ -n "${RUSTFLAGS:-}" ]; then
    echo "metal-env.sh: RUSTFLAGS is set; it would replace CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS" >&2
    return 1
  fi
  case "$min" in
    sdk) ;;
    *.*)
      case "$min" in
        *[!0-9.]* | .* | *. | *.*.*)
          echo "metal-env.sh: ZKMINER_MACOS_MIN must be <major>.<minor> or sdk (got '$min')" >&2
          return 1 ;;
      esac ;;
    *)
      echo "metal-env.sh: ZKMINER_MACOS_MIN must be <major>.<minor> or sdk (got '$min')" >&2
      return 1 ;;
  esac
  export SP1_GPU_BACKEND=metal
  export ZKMINER_MACOS_MIN="$min"

  if [ "$min" != sdk ]; then
    flag="-mmacosx-version-min=$min"
    case " ${CFLAGS_aarch64_apple_darwin:-} " in *" $flag "*) ;; *)
      export CFLAGS_aarch64_apple_darwin="${CFLAGS_aarch64_apple_darwin:+$CFLAGS_aarch64_apple_darwin }$flag" ;;
    esac
    case " ${CXXFLAGS_aarch64_apple_darwin:-} " in *" $flag "*) ;; *)
      export CXXFLAGS_aarch64_apple_darwin="${CXXFLAGS_aarch64_apple_darwin:+$CXXFLAGS_aarch64_apple_darwin }$flag" ;;
    esac
    # Go's defaults for these are "-g -O2"; setting them replaces the defaults, so keep them.
    case " ${CGO_CFLAGS:-} " in *" $flag "*) ;; *)
      export CGO_CFLAGS="${CGO_CFLAGS:--g -O2} $flag" ;;
    esac
    case " ${CGO_LDFLAGS:-} " in *" $flag "*) ;; *)
      export CGO_LDFLAGS="${CGO_LDFLAGS:--g -O2} $flag" ;;
    esac
    rf="-C strip=none -C link-arg=-Wl,-S -C link-arg=$flag"
    case " ${CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS:-} " in *" link-arg=$flag "*) ;; *)
      export CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS="${CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS:+$CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS }$rf" ;;
    esac
  fi

  # Preflight: the tools a server build needs (sp1-gpu-sys's build.rs checks the same).
  if ! command -v metal >/dev/null 2>&1 && ! xcrun --sdk macosx --find metal >/dev/null 2>&1; then
    echo "metal-env.sh: warning: no Metal compiler (metal) on PATH or via xcrun" >&2
  fi
  local gov
  gov=$(go version 2>/dev/null | sed -n 's/^go version go\([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
  if [ -z "$gov" ] || [ "${gov% *}" -lt 1 ] || { [ "${gov% *}" -eq 1 ] && [ "${gov#* }" -lt 24 ]; }; then
    echo "metal-env.sh: warning: Go 1.24 or newer is not on PATH; gnark-ffi (sp1-gpu-server) needs it" >&2
  fi
  echo "metal-env.sh: SP1_GPU_BACKEND=metal, minimum macOS $min" >&2
}
# The status of `source` is the function's: nonzero when it refused.
if _sp1_metal_env; then unset -f _sp1_metal_env; else unset -f _sp1_metal_env; false; fi
