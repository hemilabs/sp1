# Metal kernel headers

This directory holds the shared MSL headers of the Metal backend (`-I` for every kernel in
`../kernels`). Every file here is part of the kernel library's cache key (`build_metal.rs`).

Owners (`docs/metal-port/PLAN.md` section 6, wave 1):
- `fields/{kb31,kb31_ext}.h`: F1.
- `fields/{septic,bn254_fr}.h`: F2.
- `compat.h`: F3.
- `logup_gkr/gkr.h`: I2a (LogUp-GKR layer types, circuit helpers, block reduction; I2b includes it).
- `jagged_assist/jagged_assist.h`: I4b (branching-program layer matrices, block reduction, round polynomial, round-finalize parameter structs of the jagged evaluation kernels).
- `zerocheck/zerocheck.h`: I3a (wave 2); I3b adds the interpreter kernels' helpers.
