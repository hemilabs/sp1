// The device Fiat-Shamir challengers of the Metal backend (docs/metal-port/PLAN.md section 6, item
// X5): the KoalaBear duplex challenger and the MultiField32 (BN254 sponge, KoalaBear samples)
// challenger, as the live server-path kernels use them.
//
// MSL port of `include/challenger/challenger.cuh` (DuplexChallenger, MultiField32Challenger) and
// `include/challenger/warp_duplex.cuh` (WarpDuplex, warpSumExt). The live users on CUDA are
// - `lib/jagged_assist/branching_program.cu` interpolateAndObserve (both challengers, one thread,
//   straight on the device buffers),
// - `include/jagged_assist/bp_cached.cuh` bpCachedInterpolateAndObserve (duplex: the warp challenger,
//   or `stage()` into threadgroup memory on one thread; MultiField32: one thread on the device
//   buffers),
// - `lib/logup_gkr/round.cu` gkrRoundFinalizeWarp (warp challenger; host rounds on Metal until I2c).
// The grind kernels (`pow.metal`, X2) do not use this header: they compute one duplexing per
// candidate directly.
//
// State layout: Rust's `DuplexChallengerRawMut<KoalaBear>` and
// `MultiField32ChallengerRawMut<KoalaBear, Bn254Fr>` (challenger/src/{duplex,multi_field}.rs), four
// device pointers each. KoalaBear values are Montgomery words (p3's in-memory form); `buffer_sizes`
// are Rust `usize`, 64-bit here. BN254 sponge elements are eight 32-bit Montgomery limbs (ff's
// `[u64; 4]` in memory).
// - duplex: sponge_state[16], input_buffer[16] (sizes[0] pending), output_buffer[16] (sizes[1]
//   ready, popped from the end), sizes {input, output};
// - MultiField32: sponge_state[3] BN254, input_buffer[24] (sizes[0] pending), output_buffer[12]
//   (sizes[1] ready), sizes {input, output, num_duplex_elms = 8, num_f_elms = 4}.
//
// The challengers are templates over the pointer types of their buffers. The duplex challenger runs
// on the device buffers (`DuplexChallengerDevice`), on a threadgroup copy (`stage()`, CUDA's
// shared-memory staging) or on a thread-private copy; the MultiField32 challenger runs on the
// device buffers, the only way the live kernels use it (CUDA's thread copy, `load()`, serves only
// the grind, which pow.metal computes directly; a staged MultiField32 is PAR6). Every
// operation gives the same values as Plonky3's `DuplexChallenger<KoalaBear, Poseidon2, 16, 8>` and
// `MultiField32Challenger<KoalaBear, Bn254Fr, Poseidon2Bn254<3>, 3, 2>`, which the CPU prover uses:
// - observe(x): clear the output, push x; a full rate (8 resp. 16 inputs) duplexes;
// - sample(): duplex if inputs are pending or the output is empty, then pop the last output;
// - sample_ext(): four samples, coefficient 0 first (`EF::from_base_fn`);
// - sample_bits(b): the canonical value of a sample, masked to its low b bits (b < 31);
// - check_witness(b, w): observe w, then sample_bits(b) == 0.
//
// Differences from CUDA, none visible in the values:
// - The duplex duplexing permutes a private copy of the sponge with the pending inputs written over
//   its first slots (what `warp_duplex.cuh` does) instead of copying the inputs into the sponge
//   buffer and permuting buffer to buffer.
// - MultiField32 packs the pending inputs with X2's `p2bn::pack_at` (Plonky3 reduce_31) and splits
//   the outputs from the canonical limbs (split_32), as CUDA's `reduceKoalaBear` and 64-bit `%` do.
//   CUDA asserts num_f_elms == 4 and num_duplex_elms * RATE >= pending; here `valid()` checks the
//   whole shape (8, 4, at most 16 pending, at most 8 ready) and the kernels raise their fault word
//   when it does not hold.
// - Observations and samples all go through one duplexing site per challenger (`step()`), and the
//   rest of the API (observe_ext, sample_ext, sample_bits, check_witness) is one shared template
//   over it (`sp1chal::api`), whose loops call step() from one site: each inlined duplexing is a
//   whole permutation (BN254 for MultiField32), and one per call site made kernels too large to
//   compile or scan in minutes (notes/X5.md). CUDA writes each call out; the transcript is the
//   same. **Live kernels observe and sample a round with one call, `observe_exts_sample_ext(c0,
//   c1, c2[, c3])`, not with three or four observe_ext calls and a sample_ext:** each of those
//   call sites inlines its own step(), and for MultiField32 the CUDA-shaped sequence made one
//   kernel whose cold pipeline compile took 34.5 s at -O2 against 2.9 s through one site
//   (notes/X5.md, "Live-shape PSO cost").
// - The warp challenger takes the SIMD lane as a value (CUDA reads threadIdx.x), runs on the first
//   SIMD-group of the threadgroup and keeps its state in registers, exchanged with simd_shuffle,
//   where CUDA stages it in shared memory ordered by __syncwarp (item SB1: a SIMD-group barrier
//   does not order threadgroup memory between lanes on every Apple GPU; see WarpDuplex). The quad
//   permutation reads the round constants from `constant` memory, as CUDA does.
//
// Every function is SP1_FN (always_inline, internal linkage); loops over the state are unrolled
// (PLAN 4.4), except the loop around step() in api::observe_then_sample (a reviewed `@sp1-loop`).
#pragma once

#include <metal_stdlib>

#include "compat.h"
#include "fields/bn254_fr.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "poseidon2/poseidon2_bn254_3.h"
#include "poseidon2/poseidon2_kb31_16.h"

// Four steps of SP1_UNROLL_STEP (field_common.h): `i` is the constant 0, 1, 2, 3 in the body.
#define SP1_CHAL_UNROLL4(i, ...)                                                                  \
    SP1_UNROLL_STEP(i, 0, __VA_ARGS__) SP1_UNROLL_STEP(i, 1, __VA_ARGS__)                          \
    SP1_UNROLL_STEP(i, 2, __VA_ARGS__) SP1_UNROLL_STEP(i, 3, __VA_ARGS__)

namespace sp1chal {

// ---- Rust's raw challengers (kernel arguments) ----

// `DuplexChallengerRawMut<KoalaBear>`.
struct DuplexChallengerRaw {
    device uint* sponge_state;   // 16 Montgomery words
    device uint* input_buffer;   // 16 words, buffer_sizes[0] of them pending
    device ulong* buffer_sizes;  // {input size, output size}
    device uint* output_buffer;  // 16 words, buffer_sizes[1] of them ready
};
static_assert(sizeof(DuplexChallengerRaw) == 32, "four 64-bit device pointers");

// `MultiField32ChallengerRawMut<KoalaBear, Bn254Fr>`.
struct MultiField32ChallengerRaw {
    device uint* sponge_state;   // 3 BN254 elements, 8 Montgomery limbs each
    device uint* input_buffer;   // 24 KoalaBear words, buffer_sizes[0] of them pending
    device ulong* buffer_sizes;  // {input size, output size, num_duplex_elms, num_f_elms}
    device uint* output_buffer;  // 12 KoalaBear words, buffer_sizes[1] of them ready
};
static_assert(sizeof(MultiField32ChallengerRaw) == 32, "four 64-bit device pointers");

// The low `bits` bits of a canonical value (CUDA: `rand & ((1 << bits) - 1)`, bits < 31).
SP1_FN uint low_bits(uint canonical, uint bits) {
    return bits >= 32u ? canonical : canonical & ((1u << bits) - 1u);
}

// ---- The challenger API, shared by every challenger below ----
//
// Each challenger type has one duplexing site, `kb31_t step(bool sample, kb31_t value)` (one
// observation of `value`, or one sample, returned). Everything else is written once here, over
// step(), and the challengers' members (SP1_CHAL_API_MEMBERS) forward to it, so the duplex,
// MultiField32 and warp challengers run the same wrapper code.
namespace api {

// Coefficient `j` (< 4) of `v`, selected by comparisons (no private array is indexed).
SP1_FN kb31_t coefficient(kb31_extension_t v, uint j) {
    return j == 0 ? v.value[0] : j == 1 ? v.value[1] : j == 2 ? v.value[2] : v.value[3];
}

// Observes the first `observations` (<= 16) coefficients of v0, v1, v2, v3 in order (coefficient
// 0 of v0 first, as consecutive observe_ext calls do), then takes `samples` (<= 4) samples: sample
// j is coefficient j of the result (the others are zero). The whole transcript goes through one
// step() site, so a kernel has one inlined permutation for it: the live "observe the round
// polynomial's coefficients, sample the challenge" shape is one call (observe_exts_sample_ext).
template <typename C>
SP1_FN kb31_extension_t observe_then_sample(thread C& c, kb31_extension_t v0, kb31_extension_t v1,
                                            kb31_extension_t v2, kb31_extension_t v3,
                                            uint observations, uint samples) {
    kb31_t a = kb31_t::zero();
    kb31_t b = kb31_t::zero();
    kb31_t d = kb31_t::zero();
    kb31_t e = kb31_t::zero();
    // @sp1-loop: at most 20 iterations around one inlined step(); inputs and results are selected by comparisons, no private array is indexed or stored
    for (uint k = 0; k < observations + samples; k++) {
        const bool sample = k >= observations;
        const uint q = k >> 2;
        const uint j = k & 3u;
        const kb31_t x = q == 0   ? coefficient(v0, j)
                         : q == 1 ? coefficient(v1, j)
                         : q == 2 ? coefficient(v2, j)
                                  : coefficient(v3, j);
        const kb31_t r = c.step(sample, sample ? kb31_t::zero() : x);
        const uint s = k - observations;
        a = sample && s == 0 ? r : a;
        b = sample && s == 1 ? r : b;
        d = sample && s == 2 ? r : d;
        e = sample && s == 3 ? r : e;
    }
    return kb31_extension_t(a, b, d, e);
}

template <typename C>
SP1_FN void observe_ext(thread C& c, kb31_extension_t v) {
    const kb31_extension_t z = kb31_extension_t::zero();
    observe_then_sample(c, v, z, z, z, 4, 0);
}

// Four samples, coefficient 0 first (`EF::from_base_fn`).
template <typename C>
SP1_FN kb31_extension_t sample_ext(thread C& c) {
    const kb31_extension_t z = kb31_extension_t::zero();
    return observe_then_sample(c, z, z, z, z, 0, 4);
}

// The live round shape: observe_ext(c0), observe_ext(c1), observe_ext(c2), sample_ext() (jagged
// interpolateAndObserve / bpCachedInterpolateAndObserve), through one step() site.
template <typename C>
SP1_FN kb31_extension_t observe_exts_sample_ext(thread C& c, kb31_extension_t c0,
                                                kb31_extension_t c1, kb31_extension_t c2) {
    return observe_then_sample(c, c0, c1, c2, kb31_extension_t::zero(), 12, 4);
}

// observe_ext(c0) ... observe_ext(c3), sample_ext() (the GKR round finalize), one step() site.
template <typename C>
SP1_FN kb31_extension_t observe_exts_sample_ext(thread C& c, kb31_extension_t c0,
                                                kb31_extension_t c1, kb31_extension_t c2,
                                                kb31_extension_t c3) {
    return observe_then_sample(c, c0, c1, c2, c3, 16, 4);
}

template <typename C>
SP1_FN uint sample_bits(thread C& c, uint bits) {
    return low_bits(kb31_t::from_monty(*c.step(true, kb31_t::zero())), bits);
}

// observe(witness), then sample_bits(bits) == 0, through one step() site.
template <typename C>
SP1_FN bool check_witness(thread C& c, uint bits, kb31_t witness) {
    const kb31_extension_t z = kb31_extension_t::zero();
    const kb31_extension_t r = observe_then_sample(c, kb31_extension_t(witness), z, z, z, 1, 1);
    return low_bits(kb31_t::from_monty(*r.value[0]), bits) == 0u;
}

}  // namespace api

// The API members of a challenger with a step() member (Q: empty, or `const` for WarpDuplex);
// each forwards to the shared code in sp1chal::api.
#define SP1_CHAL_API_MEMBERS(Q)                                                                   \
    SP1_FN void observe(kb31_t value) Q thread { step(false, value); }                            \
    SP1_FN kb31_t sample() Q thread { return step(true, kb31_t::zero()); }                        \
    SP1_FN void observe_ext(kb31_extension_t value) Q thread { api::observe_ext(*this, value); }  \
    SP1_FN kb31_extension_t sample_ext() Q thread { return api::sample_ext(*this); }              \
    SP1_FN kb31_extension_t observe_then_sample(kb31_extension_t v0, kb31_extension_t v1,         \
                                                kb31_extension_t v2, kb31_extension_t v3,         \
                                                uint observations, uint samples) Q thread {       \
        return api::observe_then_sample(*this, v0, v1, v2, v3, observations, samples);            \
    }                                                                                             \
    SP1_FN kb31_extension_t observe_exts_sample_ext(kb31_extension_t c0, kb31_extension_t c1,     \
                                                    kb31_extension_t c2) Q thread {               \
        return api::observe_exts_sample_ext(*this, c0, c1, c2);                                   \
    }                                                                                             \
    SP1_FN kb31_extension_t observe_exts_sample_ext(kb31_extension_t c0, kb31_extension_t c1,     \
                                                    kb31_extension_t c2, kb31_extension_t c3)     \
        Q thread {                                                                                \
        return api::observe_exts_sample_ext(*this, c0, c1, c2, c3);                               \
    }                                                                                             \
    SP1_FN uint sample_bits(uint bits) Q thread { return api::sample_bits(*this, bits); }         \
    SP1_FN bool check_witness(uint bits, kb31_t witness) Q thread {                               \
        return api::check_witness(*this, bits, witness);                                          \
    }

// ---- KoalaBear duplex challenger (width 16, rate 8) ----

constant constexpr uint DUPLEX_WIDTH = p2kb::WIDTH;
constant constexpr uint DUPLEX_RATE = p2kb::RATE;
// Words of a staged copy (CUDA's STAGE_ELEMENTS): sponge, input, output.
constant constexpr uint DUPLEX_STAGE_WORDS = 3 * DUPLEX_WIDTH;

// `W`: pointer to uint (16-word buffers), `S`: pointer to ulong (2 sizes), in any address space.
template <typename W, typename S>
struct DuplexChallengerT {
    W sponge_state;
    W input_buffer;
    S buffer_sizes;
    W output_buffer;

    // The sponge with the pending inputs over its first slots, permuted; the first RATE words are
    // the new output (the rest of the output buffer is zeroed, as on CUDA).
    SP1_FN void duplexing() thread {
        const ulong pending = buffer_sizes[0];
        uint s[DUPLEX_WIDTH];
#pragma unroll
        // @sp1-loop: unrolled fixed-count select into a private state; no call
        for (uint j = 0; j < DUPLEX_WIDTH; j++) {
            s[j] = ulong(j) < pending ? input_buffer[j] : sponge_state[j];
        }
        p2kb::permute(s);
#pragma unroll
        // @sp1-loop: unrolled fixed-count copy out of the private state; no call
        for (uint j = 0; j < DUPLEX_WIDTH; j++) {
            sponge_state[j] = s[j];
            output_buffer[j] = j < DUPLEX_RATE ? s[j] : 0u;
        }
        buffer_sizes[0] = 0;
        buffer_sizes[1] = DUPLEX_RATE;
    }

    // CUDA getVal: the sponge word idx mod 16.
    SP1_FN kb31_t get_val(ulong idx) const thread {
        return kb31_t::from_raw(sponge_state[idx % DUPLEX_WIDTH]);
    }

    // One observation of `value` (`sample` false) or one sample (`sample` true; `value` is
    // ignored and the sample returned), through a single duplexing site. The whole API comes here
    // (SP1_CHAL_API_MEMBERS), so a caller has one inlined permutation per API call site. See the
    // MultiField32 challenger's step() for why it matters.
    SP1_FN kb31_t step(bool sample, kb31_t value) thread {
        if (!sample) {
            buffer_sizes[1] = 0;
            const ulong n = buffer_sizes[0];
            input_buffer[n] = *value;
            buffer_sizes[0] = n + 1;
        }
        // An observation that fills the rate duplexes; a sample duplexes when inputs are pending
        // or no output is left.
        const bool duplex = sample ? (buffer_sizes[0] != 0 || buffer_sizes[1] == 0)
                                   : buffer_sizes[0] == DUPLEX_RATE;
        if (duplex) {
            duplexing();
        }
        if (!sample) {
            return value;
        }
        const ulong last = buffer_sizes[1] - 1;
        const uint word = output_buffer[last];
        buffer_sizes[1] = last;
        return kb31_t::from_raw(word);
    }

    SP1_CHAL_API_MEMBERS()

    // A copy of the state in `words` (DUPLEX_STAGE_WORDS words: sponge, input, output) and
    // `sizes` (2), and a challenger on it (CUDA's `stage()`; `words`/`sizes` may be threadgroup
    // or thread memory). Copy it back with unstage().
    template <typename W2, typename S2>
    SP1_FN DuplexChallengerT<W2, S2> stage(W2 words, S2 sizes) const thread {
#pragma unroll
        // @sp1-loop: unrolled fixed-count copy between memories; no private array, no call
        for (uint j = 0; j < DUPLEX_WIDTH; j++) {
            words[j] = sponge_state[j];
            words[DUPLEX_WIDTH + j] = input_buffer[j];
            words[2 * DUPLEX_WIDTH + j] = output_buffer[j];
        }
        sizes[0] = buffer_sizes[0];
        sizes[1] = buffer_sizes[1];
        DuplexChallengerT<W2, S2> c;
        c.sponge_state = words;
        c.input_buffer = words + DUPLEX_WIDTH;
        c.buffer_sizes = sizes;
        c.output_buffer = words + 2 * DUPLEX_WIDTH;
        return c;
    }

    // Writes a staged copy (see stage()) back to this challenger's buffers (CUDA's `unstage()`).
    template <typename W2, typename S2>
    SP1_FN void unstage(thread const DuplexChallengerT<W2, S2>& staged) thread {
#pragma unroll
        // @sp1-loop: unrolled fixed-count copy between memories; no private array, no call
        for (uint j = 0; j < DUPLEX_WIDTH; j++) {
            sponge_state[j] = staged.sponge_state[j];
            input_buffer[j] = staged.input_buffer[j];
            output_buffer[j] = staged.output_buffer[j];
        }
        buffer_sizes[0] = staged.buffer_sizes[0];
        buffer_sizes[1] = staged.buffer_sizes[1];
    }
};

using DuplexChallengerDevice = DuplexChallengerT<device uint*, device ulong*>;
using DuplexChallengerShared = DuplexChallengerT<threadgroup uint*, threadgroup ulong*>;
using DuplexChallengerLocal = DuplexChallengerT<thread uint*, thread ulong*>;

// The challenger on Rust's device buffers (a kernel argument, usually in `constant` memory).
SP1_FN DuplexChallengerDevice duplex_challenger(DuplexChallengerRaw raw) {
    DuplexChallengerDevice c;
    c.sponge_state = raw.sponge_state;
    c.input_buffer = raw.input_buffer;
    c.buffer_sizes = raw.buffer_sizes;
    c.output_buffer = raw.output_buffer;
    return c;
}

// ---- MultiField32 challenger (BN254 sponge of width 3, rate 2; KoalaBear inputs and samples) ----

constant constexpr uint MF_WIDTH = p2bn::WIDTH;
constant constexpr uint MF_RATE = p2bn::RATE;
constant constexpr uint MF_DUPLEX_ELMS = p2bn::PACK;  // KoalaBear inputs per BN254 element
constant constexpr uint MF_F_ELMS = 4;                // KoalaBear outputs per BN254 element
constant constexpr uint MF_INPUT_WORDS = MF_WIDTH * MF_DUPLEX_ELMS;  // 24
constant constexpr uint MF_OUTPUT_WORDS = MF_WIDTH * MF_F_ELMS;      // 12
constant constexpr uint MF_SPONGE_WORDS = MF_WIDTH * 8;              // 24
constant constexpr uint MF_SIZES = 4;

// The BN254 element sum_k canonical(p[k]) 2^(31 k) of the first n (<= 8) KoalaBear words at p
// (Plonky3 reduce_31; CUDA reduceKoalaBear), from any address space.
template <typename W>
SP1_FN bn254_t reduce_koala_bear(W p, ulong n) {
    uint limbs[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    SP1_UNROLL8(k, {
        if (ulong(k) < n) {
            p2bn::pack_at(limbs, kb31_t::from_monty(p[k]), uint(k));
        }
    });
    return p2bn::from_packed(limbs);
}

// split_32's digit `k` (< 4) of a canonical BN254 value: bits 64k..64k+63, reduced mod p.
SP1_FN kb31_t split_digit(thread const bn254_t& canonical, uint k) {
    const ulong digit = ulong(canonical.data[2 * k]) | (ulong(canonical.data[2 * k + 1]) << 32);
    return kb31_t::from_canonical_u32(uint(digit % ulong(kb31_t::MOD)));
}

template <typename W, typename S>
struct MultiField32ChallengerT {
    W sponge_state;
    W input_buffer;
    S buffer_sizes;
    W output_buffer;

    // The shape the BN254/KoalaBear challenger has (CUDA asserts part of it): 8 inputs per
    // element, 4 outputs per element, at most 16 pending inputs and 8 ready outputs.
    SP1_FN bool valid() const thread {
        return buffer_sizes[2] == MF_DUPLEX_ELMS && buffer_sizes[3] == MF_F_ELMS &&
               buffer_sizes[0] <= MF_RATE * MF_DUPLEX_ELMS &&
               buffer_sizes[1] <= MF_RATE * MF_F_ELMS;
    }

    SP1_FN void duplexing() thread {
        const ulong pending = buffer_sizes[0];
        bn254_t s0 = bn254_t::load(sponge_state);
        bn254_t s1 = bn254_t::load(sponge_state + 8);
        bn254_t s2 = bn254_t::load(sponge_state + 16);
        // Chunk i of the pending inputs overwrites sponge element i (pending <= 16: chunks 0, 1).
        if (pending > 0) {
            s0 = reduce_koala_bear(input_buffer, metal::min(pending, ulong(MF_DUPLEX_ELMS)));
        }
        if (pending > MF_DUPLEX_ELMS) {
            s1 = reduce_koala_bear(input_buffer + MF_DUPLEX_ELMS, pending - MF_DUPLEX_ELMS);
        }
        buffer_sizes[0] = 0;
        p2bn::permute(s0, s1, s2);
        s0.store(sponge_state);
        s1.store(sponge_state + 8);
        s2.store(sponge_state + 16);
        // The outputs: split_32 of the first RATE elements, 4 digits each, in push order.
        const bn254_t c0 = s0.to_canonical();
        const bn254_t c1 = s1.to_canonical();
        SP1_CHAL_UNROLL4(k, {
            output_buffer[k] = *split_digit(c0, uint(k));
            output_buffer[MF_F_ELMS + k] = *split_digit(c1, uint(k));
        });
        buffer_sizes[1] = MF_RATE * MF_F_ELMS;
    }

    // One observation of `value` (`sample` false) or one sample (`sample` true; `value` is
    // ignored and the sample returned), through a single duplexing site. Every inlined duplexing
    // carries a BN254 permutation (64 rounds of 8-limb Montgomery arithmetic): with one per call
    // site, a kernel that observes and samples a few extension elements grows past what the
    // compiler service and the G-IR scans handle in minutes (notes/X5.md). The whole API comes
    // here (SP1_CHAL_API_MEMBERS); a round's observations and sample belong in one
    // observe_exts_sample_ext() call.
    SP1_FN kb31_t step(bool sample, kb31_t value) thread {
        if (!sample) {
            buffer_sizes[1] = 0;
            const ulong n = buffer_sizes[0];
            input_buffer[n] = *value;
            buffer_sizes[0] = n + 1;
        }
        // An observation that fills the rate duplexes; a sample duplexes when inputs are pending
        // or no output is left.
        const bool duplex = sample ? (buffer_sizes[0] != 0 || buffer_sizes[1] == 0)
                                   : buffer_sizes[0] == MF_RATE * MF_DUPLEX_ELMS;
        if (duplex) {
            duplexing();
        }
        if (!sample) {
            return value;
        }
        const ulong last = buffer_sizes[1] - 1;
        const uint word = output_buffer[last];
        buffer_sizes[1] = last;
        return kb31_t::from_raw(word);
    }

    SP1_CHAL_API_MEMBERS()
};

using MultiField32ChallengerDevice = MultiField32ChallengerT<device uint*, device ulong*>;

SP1_FN MultiField32ChallengerDevice multi_field32_challenger(MultiField32ChallengerRaw raw) {
    MultiField32ChallengerDevice c;
    c.sponge_state = raw.sponge_state;
    c.input_buffer = raw.input_buffer;
    c.buffer_sizes = raw.buffer_sizes;
    c.output_buffer = raw.output_buffer;
    return c;
}

// ---- Warp-cooperative duplex challenger (warp_duplex.cuh) ----

// A duplex challenger driven by all 32 lanes of one SIMD-group, with its state in registers: lane
// l holds word l % 16 of the sponge, of the input buffer and of the output buffer (lanes l and
// l + 16 hold the same words), and every lane holds both sizes. The permutation is the
// four-lanes-per-state Poseidon2 of X1 (`p2kb::quad`), every aligned quad computing it.
//
// Lanes exchange words through simd_shuffle only, never through threadgroup memory (item SB1).
// CUDA's warp_duplex.cuh stages the state in shared memory and orders the lanes with __syncwarp;
// the first port did the same with simdgroup_barrier(mem_threadgroup). On an M2 (applegpu_g14)
// that barrier did not order a threadgroup-memory exchange between the lanes of one SIMD-group
// (risc0 f402661b0: every multi-pass NTT wrong at random elements; the M5 never showed it), and
// a threadgroup barrier cannot stand in here, because only the first SIMD-group of the GKR
// finalize's threadgroup runs the challenger. Registers plus shuffles need neither.
//
// Device memory is read and written lane by lane, never across lanes: stage() reads word l of each
// buffer in lane l < 16 and the sizes in lane 0, the lanes that unstage() writes them from, and
// shuffles the values to the other lanes. A word that one lane reads and another overwrites later
// with no barrier between (write-after-read across lanes) relies on SIMD-group lockstep, the
// ordering an M2 did not give.
//
// Every lane must call every method with the same arguments (control flow depends only on the
// sizes, which every lane holds), with the whole SIMD-group active (the shuffles read every lane);
// every lane returns the sample. The values are those of DuplexChallengerT on the same state.
struct WarpDuplex {
    uint sp;      // sponge word lane % 16
    uint in;      // input-buffer word lane % 16
    uint out;     // output-buffer word lane % 16
    ulong n_in;   // pending inputs (buffer_sizes[0]), the same in every lane
    ulong n_out;  // ready outputs (buffer_sizes[1]), the same in every lane
    uint lane;

    // The state of `g` (device, threadgroup or thread buffers): lane l < 16 reads word l of each
    // buffer and lane 0 the sizes; every lane gets its words and the sizes by shuffles.
    template <typename W, typename S>
    static SP1_FN WarpDuplex stage(thread const DuplexChallengerT<W, S>& g, uint lane) {
        const uint w = lane & (DUPLEX_WIDTH - 1u);
        const bool reader = lane < DUPLEX_WIDTH;
        const uint sp = reader ? g.sponge_state[w] : 0u;
        const uint in = reader ? g.input_buffer[w] : 0u;
        const uint out = reader ? g.output_buffer[w] : 0u;
        const ulong n_in = lane == 0 ? g.buffer_sizes[0] : 0ul;
        const ulong n_out = lane == 0 ? g.buffer_sizes[1] : 0ul;
        WarpDuplex d;
        d.sp = metal::simd_shuffle(sp, ushort(w));
        d.in = metal::simd_shuffle(in, ushort(w));
        d.out = metal::simd_shuffle(out, ushort(w));
        d.n_in = lane0_u64(n_in);
        d.n_out = lane0_u64(n_out);
        d.lane = lane;
        return d;
    }

    // Lane 0's value of `v`, in every lane (two 32-bit shuffles).
    static SP1_FN ulong lane0_u64(ulong v) {
        const uint lo = metal::simd_shuffle(uint(v), ushort(0));
        const uint hi = metal::simd_shuffle(uint(v >> 32), ushort(0));
        return ulong(lo) | (ulong(hi) << 32);
    }

    // Writes the state back to `g`: lanes 0..15 one word of each buffer, lane 0 the sizes.
    template <typename W, typename S>
    SP1_FN void unstage(thread const DuplexChallengerT<W, S>& g) const thread {
        if (lane < DUPLEX_WIDTH) {
            g.sponge_state[lane] = sp;
            g.input_buffer[lane] = in;
            g.output_buffer[lane] = out;
        }
        if (lane == 0) {
            g.buffer_sizes[0] = n_in;
            g.buffer_sizes[1] = n_out;
        }
    }

    // The sponge with the pending inputs over its first slots, permuted (DuplexChallengerT's
    // duplexing): quad lane j gathers words 4j..4j+3 by shuffles, the quad permutes, and every
    // lane takes its word of the result from quad 0 (every quad computed the same state).
    SP1_FN void duplexing() thread {
        const p2kb::quad::ctx<constant uint*> c{p2kb::EXT_RC, lane & 3u, lane};
        uint x[4];
#pragma unroll
        // @sp1-loop: unrolled fixed-count gather of the quad's four words by shuffles; no call
        for (uint k = 0; k < 4; k++) {
            const ushort src = ushort((4u * c.j + k) & (DUPLEX_WIDTH - 1u));
            const uint a = metal::simd_shuffle(in, src);
            const uint b = metal::simd_shuffle(sp, src);
            x[k] = ulong(src) < n_in ? a : b;
        }
        p2kb::quad::permute(x, c);
        const uint w = lane & (DUPLEX_WIDTH - 1u);
        const ushort owner = ushort(w >> 2);
        const uint t0 = metal::simd_shuffle(x[0], owner);
        const uint t1 = metal::simd_shuffle(x[1], owner);
        const uint t2 = metal::simd_shuffle(x[2], owner);
        const uint t3 = metal::simd_shuffle(x[3], owner);
        const uint k = w & 3u;
        const uint v = k == 0 ? t0 : k == 1 ? t1 : k == 2 ? t2 : t3;
        sp = v;
        out = w < DUPLEX_RATE ? v : 0u;
        n_in = 0;
        n_out = DUPLEX_RATE;
    }

    // As DuplexChallengerT::step(): one observation or one sample through one duplexing site.
    // `sample` must be the same in every lane.
    SP1_FN kb31_t step(bool sample, kb31_t v) thread {
        if (!sample) {
            n_out = 0;
            if (ulong(lane & (DUPLEX_WIDTH - 1u)) == n_in) {
                in = *v;
            }
            n_in = n_in + 1;
        }
        const bool duplex = sample ? (n_in != 0 || n_out == 0) : n_in == DUPLEX_RATE;
        if (duplex) {
            duplexing();
        }
        if (!sample) {
            return v;
        }
        const ulong last = n_out - 1;
        const uint r = metal::simd_shuffle(out, ushort(uint(last) & (DUPLEX_WIDTH - 1u)));
        n_out = last;
        return kb31_t::from_raw(r);
    }

    // observe_exts_sample_ext(c0, c1, c2, c3) (16 observations, coefficient 0 of c0 first, then
    // one extension sample) for a state with fewer than RATE pending inputs (always so between
    // calls: an observation that fills the rate duplexes), written for latency (O5): the LogUp-GKR
    // round finalize runs it once per dispatch in one SIMD-group, where the generic path (20
    // step() iterations around an unrolled permutation) took ~28 us of a 37 us finalize, most of it
    // fetching cold code. With k inputs pending, the 16 observations and the sample cause exactly
    // these duplexings (overwrite mode, rate 8): d = 0: words w < k keep their pending input,
    // words k..7 take observations 0..7-k; d = 1: words 0..7 take observations 8-k..15-k; and when
    // k > 0, d = 2 (the sample's): words w < k take observations 16-k+w, the others keep the
    // sponge. So word w < RATE of duplexing d takes observation pos = 8d + w - k when 0 <= pos < 16,
    // its pending input when pos < 0, else the sponge. Each lane w < 16 holds observation w and
    // reads observation pos by a shuffle; one rolled quad permutation per duplexing. Afterwards no
    // input is pending, input words 0..7 hold the last observation written to each (as step()
    // leaves them), the output buffer is the last duplexing's rate, of which the sample took
    // words 7, 6, 5, 4 (coefficients 0..3), leaving 4. The same state and sample as the generic
    // path (the device-round tests compare every challenge with Plonky3's DuplexChallenger, from
    // starting states with 0..7 inputs pending).
    SP1_FN kb31_extension_t round_observe_sample_ext(kb31_extension_t c0, kb31_extension_t c1,
                                                     kb31_extension_t c2,
                                                     kb31_extension_t c3) thread {
        const uint w = lane & (DUPLEX_WIDTH - 1u);
        const uint quarter = w >> 2;
        const kb31_extension_t cq = quarter == 0   ? c0
                                    : quarter == 1 ? c1
                                    : quarter == 2 ? c2
                                                   : c3;
        // Observation w (coefficient w & 3 of c_{w >> 2}).
        const uint observation = *api::coefficient(cq, w & 3u);
        const uint pending = uint(n_in);
        const uint duplexings = pending == 0 ? 2u : 3u;
        const bool rate = w < DUPLEX_RATE;
        const p2kb::quad::ctx<constant uint*> c{p2kb::EXT_RC, lane & 3u, lane};
        uint sponge = sp;
        uint input = in;
#pragma unroll(1)
        // @sp1-loop: two or three duplexings around one inlined rolled permutation (code size: this runs once per dispatch); by-value words, the quad's four words in registers
        for (uint d = 0; d < duplexings; d++) {
            const int pos = int(DUPLEX_RATE * d + w) - int(pending);
            const uint observed = metal::simd_shuffle(observation, ushort(uint(pos) & 15u));
            const bool takes = rate && pos >= 0 && pos < int(DUPLEX_WIDTH);
            const uint word = takes ? observed : (rate && pos < 0 ? in : sponge);
            input = takes ? observed : input;
            uint x[4];
#pragma unroll
            // @sp1-loop: unrolled fixed-count gather of the quad's four words by shuffles; no call
            for (uint k = 0; k < 4; k++) {
                x[k] = metal::simd_shuffle(word, ushort((4u * c.j + k) & (DUPLEX_WIDTH - 1u)));
            }
            p2kb::quad::permute_rolled(x, c);
            const ushort owner = ushort(w >> 2);
            const uint t0 = metal::simd_shuffle(x[0], owner);
            const uint t1 = metal::simd_shuffle(x[1], owner);
            const uint t2 = metal::simd_shuffle(x[2], owner);
            const uint t3 = metal::simd_shuffle(x[3], owner);
            const uint k = w & 3u;
            sponge = k == 0 ? t0 : k == 1 ? t1 : k == 2 ? t2 : t3;
        }
        sp = sponge;
        in = input;
        out = rate ? sponge : 0u;
        n_in = 0;
        n_out = DUPLEX_RATE - 4;
        return kb31_extension_t(kb31_t::from_raw(metal::simd_shuffle(sponge, ushort(7))),
                                kb31_t::from_raw(metal::simd_shuffle(sponge, ushort(6))),
                                kb31_t::from_raw(metal::simd_shuffle(sponge, ushort(5))),
                                kb31_t::from_raw(metal::simd_shuffle(sponge, ushort(4))));
    }

    // The shared API (warp_duplex.cuh has observe_ext and sample_ext; sample_bits and
    // check_witness have no live caller on the warp path and serve the transcript tests).
    SP1_CHAL_API_MEMBERS()
};

// observe_exts_sample_ext(c0, c1, c2, c3), the LogUp-GKR round shape (the finalize, and the
// replay kernel's 4-element OBSERVE_EXTS_SAMPLE_EXT, which tests it): on the warp challenger
// WarpDuplex::round_observe_sample_ext (O5) unless RATE or more inputs are pending (never between
// API calls), on the others the shared API.
template <typename C>
SP1_FN kb31_extension_t gkr_round_observe_sample_ext(thread C& c, kb31_extension_t c0,
                                                     kb31_extension_t c1, kb31_extension_t c2,
                                                     kb31_extension_t c3) {
    return c.observe_exts_sample_ext(c0, c1, c2, c3);
}

SP1_FN kb31_extension_t gkr_round_observe_sample_ext(thread WarpDuplex& c, kb31_extension_t c0,
                                                     kb31_extension_t c1, kb31_extension_t c2,
                                                     kb31_extension_t c3) {
    return c.n_in < ulong(DUPLEX_RATE) ? c.round_observe_sample_ext(c0, c1, c2, c3)
                                       : c.observe_exts_sample_ext(c0, c1, c2, c3);
}

// Lane 0's `v`, in every lane of the SIMD-group (item SB1: a value that one lane later overwrites in
// device memory is read by that lane only and broadcast, never read by every lane).
SP1_FN kb31_extension_t lane0_ext(kb31_extension_t v) {
    return kb31_extension_t(kb31_t::from_raw(metal::simd_shuffle(*v.value[0], ushort(0))),
                            kb31_t::from_raw(metal::simd_shuffle(*v.value[1], ushort(0))),
                            kb31_t::from_raw(metal::simd_shuffle(*v.value[2], ushort(0))),
                            kb31_t::from_raw(metal::simd_shuffle(*v.value[3], ushort(0))));
}

// The sum of `v` over the 32 lanes of the SIMD-group, in every lane (warp_duplex.cuh warpSumExt;
// field addition is order-independent, so the result does not depend on the tree).
SP1_FN kb31_extension_t warp_sum_ext(kb31_extension_t v) {
    // Four scalar words (Montgomery form is additive), so no aggregate is written through a call
    // (with the compiler-inlining G-IR variants, `v += t` on the by-value parameter is ir_scan tier
    // S, R17b).
    uint w0 = *v.value[0];
    uint w1 = *v.value[1];
    uint w2 = *v.value[2];
    uint w3 = *v.value[3];
#define SP1_CHAL_XOR_STEP(O)                                                                      \
    w0 = kb31_t::add_raw(w0, metal::simd_shuffle_xor(w0, ushort(O)));                            \
    w1 = kb31_t::add_raw(w1, metal::simd_shuffle_xor(w1, ushort(O)));                            \
    w2 = kb31_t::add_raw(w2, metal::simd_shuffle_xor(w2, ushort(O)));                            \
    w3 = kb31_t::add_raw(w3, metal::simd_shuffle_xor(w3, ushort(O)));
    SP1_CHAL_XOR_STEP(16)
    SP1_CHAL_XOR_STEP(8)
    SP1_CHAL_XOR_STEP(4)
    SP1_CHAL_XOR_STEP(2)
    SP1_CHAL_XOR_STEP(1)
#undef SP1_CHAL_XOR_STEP
    return kb31_extension_t(kb31_t::from_raw(w0), kb31_t::from_raw(w1), kb31_t::from_raw(w2),
                            kb31_t::from_raw(w3));
}

}  // namespace sp1chal

#undef SP1_CHAL_API_MEMBERS
