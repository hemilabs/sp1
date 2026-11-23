// Shared helpers of the F2 field headers (septic.h, bn254_fr.h) for the Metal backend.
// docs/metal-port/PLAN.md section 6, wave 1, item F2; notes/F2.md.
#pragma once

// Every header function: always inlined, with internal linkage per TU (PLAN section 4.3, as F1's
// KB31_FN). Internal linkage keeps a helper that is ever emitted out of line (another build, an
// IR variant) from becoming a linkonce_odr symbol shared across TUs (R17b).
//
// SP1_FIELD_FN follows the `#ifndef X_FN` convention of kb31.h, so T1's compiler-inlining G-IR
// variants (`auto-*`: `-DSP1_FIELD_FN='inline __attribute__((internal_linkage))'`) relax it
// (errata E-W1-9, done by X2). Production builds never define it. SP1_FIELD_INLINE, the name the
// headers use, is always SP1_FIELD_FN.
#ifndef SP1_FIELD_FN
#define SP1_FIELD_FN inline __attribute__((always_inline, internal_linkage))
#endif
#undef SP1_FIELD_INLINE
#define SP1_FIELD_INLINE SP1_FIELD_FN

// Fixed-count loops over limbs and coefficients are written out with these macros rather than
// `for` loops. The Metal front end does not unroll loops at -O2 (it emits `llvm.loop` metadata and
// leaves the unrolling to the GPU compiler), so every fixed-size array indexed by a loop counter
// stays a private-memory (stack) alloca in the AIR: 59 allocas, including four [13 x i32]
// arrays, in a septic division kernel. Under MTL_SHADER_VALIDATION those kernels gave
// nondeterministic wrong results on whole simdgroups (notes/F2.md, "Shader validation
// finding"); written out, the same code has no alloca and gave none. In the body, `i` is a
// constexpr int (0, 1, ..., COUNT - 1), so every index is a constant.
// Usage: SP1_UNROLL7(i, { r.value[i] = ...; });
#define SP1_UNROLL_STEP(i, k, ...) { constexpr int i = k; __VA_ARGS__ }
#define SP1_UNROLL6(i, ...)                                                                        \
    SP1_UNROLL_STEP(i, 0, __VA_ARGS__) SP1_UNROLL_STEP(i, 1, __VA_ARGS__)                          \
    SP1_UNROLL_STEP(i, 2, __VA_ARGS__) SP1_UNROLL_STEP(i, 3, __VA_ARGS__)                          \
    SP1_UNROLL_STEP(i, 4, __VA_ARGS__) SP1_UNROLL_STEP(i, 5, __VA_ARGS__)
#define SP1_UNROLL7(i, ...) SP1_UNROLL6(i, __VA_ARGS__) SP1_UNROLL_STEP(i, 6, __VA_ARGS__)
#define SP1_UNROLL8(i, ...) SP1_UNROLL7(i, __VA_ARGS__) SP1_UNROLL_STEP(i, 7, __VA_ARGS__)
#define SP1_UNROLL9(i, ...) SP1_UNROLL8(i, __VA_ARGS__) SP1_UNROLL_STEP(i, 8, __VA_ARGS__)
#define SP1_UNROLL13(i, ...)                                                                       \
    SP1_UNROLL9(i, __VA_ARGS__) SP1_UNROLL_STEP(i, 9, __VA_ARGS__)                                 \
    SP1_UNROLL_STEP(i, 10, __VA_ARGS__) SP1_UNROLL_STEP(i, 11, __VA_ARGS__)                        \
    SP1_UNROLL_STEP(i, 12, __VA_ARGS__)
