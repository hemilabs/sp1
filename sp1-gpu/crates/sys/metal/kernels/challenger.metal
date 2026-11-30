// Transcript-replay kernels of the device challengers (docs/metal-port/PLAN.md section 6, item X5):
// Metal-only getters that run a program of observe/sample operations on a device challenger
// (`metal/include/challenger/challenger.h`), so that the tests of sp1-gpu-challenger can check the
// transcript against the CPU challengers (Plonky3's DuplexChallenger and MultiField32Challenger).
// Only tests launch them (KernelUsage::TestOnly in the table); the live kernels that observe and
// sample on the device (jagged interpolateAndObserve / bpCachedInterpolateAndObserve, I4b; the
// LogUp-GKR device-round finalize, I2c) include the header directly.
//
// | getter | challenger | arguments |
// |---|---|---|
// | challenger_replay_duplex | DuplexChallengerRawMut by value (as the live kernels take it) | one program |
// | challenger_replay_duplex_batch | a device table of DuplexChallengerRawMut | one program per threadgroup |
// | challenger_replay_multi_field32 | MultiField32ChallengerRawMut by value | one program |
// | challenger_replay_multi_field32_batch | a device table of MultiField32ChallengerRawMut | one program per threadgroup |
//
// A program is a list of 32-bit operations (low byte: the code, the rest: the argument) that read
// canonical KoalaBear values from `values` and write canonical results to `out`:
//   OBSERVE (1 value), OBSERVE_EXT (4 values), SAMPLE (1 word), SAMPLE_EXT (4 words),
//   SAMPLE_BITS arg=bits (1 word), CHECK_WITNESS arg=bits (1 value, 1 word: 0/1),
//   OBSERVE_EXT_WARP_SUM (4 values v; observes 528 v: in the warp mode lane l contributes
//   (l + 1) v and warp_sum_ext adds them, 1 + ... + 32 = 528; the other modes multiply),
//   OBSERVE_EXTS_SAMPLE_EXT arg=n in 1..4 (4n values, 4 words: the live round shape,
//   observe_exts_sample_ext).
// `mode` picks how the challenger runs (the code paths the live kernels use):
//   duplex: 0 on the device buffers (one thread), 1 staged in threadgroup memory (one thread,
//   bpCachedInterpolateAndObserve's non-warp path), 2 staged in thread memory (one thread), 3 the
//   warp challenger (all 32 lanes of SIMD-group 0, state in registers exchanged by simd_shuffle,
//   item SB1; the bpCached warp path and the GKR finalize);
//   MultiField32: 0 on the device buffers (the only way the live kernels use it; CUDA's thread
//   copy, `load()`, serves only the grind, which pow.metal computes directly).
// The batch kernels and the MultiField32 single-program kernel run every operation through one
// call of the shared API (`observe_then_sample`, one step() site; run_program_steps), the code
// behind every challenger's observe_ext, sample_ext, check_witness and observe_exts_sample_ext.
// The duplex single-program kernel calls the API members one by one as CUDA's live kernels write
// them (run_program), in the two modes the live kernels use with their own argument shape: device
// buffers and the warp challenger. A MultiField32 kernel with one call site per API member would
// carry six BN254 permutations; its cold pipeline compile was about 100 s at -O2 (notes/X5.md).
// Launch: 32 threads per threadgroup; one threadgroup (single) or one per program (batch). A
// threadgroup's other lanes return at once, except in the warp mode. Faults: an unknown mode or
// operation, a MultiField32 challenger of the wrong shape, a SIMD-group that is not 32 wide.
#include <metal_stdlib>

#include "challenger/challenger.h"
#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

using namespace metal;
using namespace sp1chal;

namespace chal_replay {

enum : uint {
    OP_OBSERVE = 0,
    OP_OBSERVE_EXT = 1,
    OP_SAMPLE = 2,
    OP_SAMPLE_EXT = 3,
    OP_SAMPLE_BITS = 4,
    OP_CHECK_WITNESS = 5,
    OP_OBSERVE_EXT_WARP_SUM = 6,
    OP_OBSERVE_EXTS_SAMPLE_EXT = 7,
};

enum : uint {
    MODE_DEVICE = 0,
    MODE_THREADGROUP = 1,
    MODE_THREAD = 2,
    MODE_WARP = 3,
};

// The sum of (lane + 1) over the 32 lanes.
constant constexpr uint WARP_SUM_FACTOR = 528;

template <typename Raw>
struct ReplayParams {
    Raw challenger;
    device const uint* ops;
    device const uint* values;
    device uint* out;
    ulong num_ops;
    ulong mode;
};

// What OP_OBSERVE_EXT_WARP_SUM observes: the warp sum of (lane + 1) v, or 528 v off the warp
// path (a specialization, so the non-warp kernels do not reference SIMD-group functions even
// without optimisation).
template <bool WARP>
struct WarpSumOp {
    static SP1_FN kb31_extension_t of(kb31_extension_t v, uint) {
        return v * kb31_t::from_canonical_u32(WARP_SUM_FACTOR);
    }
};

template <>
struct WarpSumOp<true> {
    static SP1_FN kb31_extension_t of(kb31_extension_t v, uint lane) {
        return warp_sum_ext(v * kb31_t::from_canonical_u32(lane + 1));
    }
};

// One program of a batch: [op_begin, op_end) of `ops`, its first value and first output.
struct ReplaySequence {
    uint op_begin;
    uint op_end;
    uint value_begin;
    uint out_begin;
};

template <typename Raw>
struct ReplayBatchParams {
    device const Raw* challengers;
    device const ReplaySequence* sequences;
    device const uint* ops;
    device const uint* values;
    device uint* out;
    ulong num_sequences;
    ulong mode;
};

SP1_FN kb31_t value_at(device const uint* values, uint i) {
    return kb31_t::from_canonical_u32(values[i]);
}

SP1_FN kb31_extension_t ext_at(device const uint* values, uint i) {
    return kb31_extension_t(value_at(values, i), value_at(values, i + 1), value_at(values, i + 2),
                            value_at(values, i + 3));
}

// Runs ops [begin, end) on `c` through the challenger's whole API (observe, observe_ext, sample,
// sample_ext, sample_bits, check_witness): the single-program kernels. `writer`: this thread stores
// the outputs (lane 0); WARP: all 32 lanes run the same program on a WarpDuplex. An unknown
// operation clears the returned flag; the loop does not return early (see run_program_steps).
template <bool WARP, typename C>
SP1_FN bool run_program(thread C& c, device const uint* ops, uint begin, uint end,
                        device const uint* values, uint vi, device uint* out, uint oi,
                        bool writer, uint lane) {
    bool known = true;
    // @sp1-loop: run-time program length; the challenger state is in device or threadgroup memory, every challenger call is inlined, no call remains
    for (uint i = begin; i < end; i++) {
        const uint op = ops[i];
        const uint code = op & 0xffu;
        const uint arg = op >> 8;
        if (code == OP_OBSERVE) {
            c.observe(value_at(values, vi));
            vi += 1;
        } else if (code == OP_OBSERVE_EXT || code == OP_OBSERVE_EXT_WARP_SUM) {
            kb31_extension_t v = ext_at(values, vi);
            vi += 4;
            if (code == OP_OBSERVE_EXT_WARP_SUM) {
                v = WarpSumOp<WARP>::of(v, lane);
            }
            c.observe_ext(v);
        } else if (code == OP_SAMPLE) {
            const kb31_t s = c.sample();
            if (writer) {
                out[oi] = kb31_t::from_monty(*s);
            }
            oi += 1;
        } else if (code == OP_SAMPLE_EXT) {
            const kb31_extension_t s = c.sample_ext();
            if (writer) {
                out[oi] = kb31_t::from_monty(*s.value[0]);
                out[oi + 1] = kb31_t::from_monty(*s.value[1]);
                out[oi + 2] = kb31_t::from_monty(*s.value[2]);
                out[oi + 3] = kb31_t::from_monty(*s.value[3]);
            }
            oi += 4;
        } else if (code == OP_SAMPLE_BITS) {
            const uint s = c.sample_bits(arg);
            if (writer) {
                out[oi] = s;
            }
            oi += 1;
        } else if (code == OP_CHECK_WITNESS) {
            const bool ok = c.check_witness(arg, value_at(values, vi));
            vi += 1;
            if (writer) {
                out[oi] = ok ? 1u : 0u;
            }
            oi += 1;
        } else if (code == OP_OBSERVE_EXTS_SAMPLE_EXT && arg >= 1 && arg <= 4) {
            // The live round shapes for n = 3 (observe_exts_sample_ext) and n = 4 (the GKR
            // finalize's gkr_round_observe_sample_ext: the warp mode's latency path, O5), the
            // general form else.
            const kb31_extension_t v0 = ext_at(values, vi);
            const kb31_extension_t v1 = ext_at(values, vi + 4 * min(arg - 1, 1u));
            const kb31_extension_t v2 = ext_at(values, vi + 4 * min(arg - 1, 2u));
            const kb31_extension_t v3 = ext_at(values, vi + 4 * min(arg - 1, 3u));
            vi += 4 * arg;
            const kb31_extension_t s =
                arg == 3   ? c.observe_exts_sample_ext(v0, v1, v2)
                : arg == 4 ? gkr_round_observe_sample_ext(c, v0, v1, v2, v3)
                           : c.observe_then_sample(v0, v1, v2, v3, 4 * arg, 4);
            if (writer) {
                out[oi] = kb31_t::from_monty(*s.value[0]);
                out[oi + 1] = kb31_t::from_monty(*s.value[1]);
                out[oi + 2] = kb31_t::from_monty(*s.value[2]);
                out[oi + 3] = kb31_t::from_monty(*s.value[3]);
            }
            oi += 4;
        } else {
            known = false;
        }
    }
    return known;
}

// run_program through one call of the challenger API (observe_then_sample, the shared code behind
// observe_ext, sample_ext, check_witness and observe_exts_sample_ext; one step() site): the batch
// kernels and the MultiField32 single-program kernel. Each inlined API call carries a whole
// permutation; with one per call site and per mode, the first version of this file took the
// compiler service over 10 minutes for one MultiField32 pipeline, and its -O0 IR (219 MB) took
// ir_scan more than 10 minutes per kernel. Every operation is one observe_then_sample call with
// its counts: observe_ext observes 4 coefficients, sample_ext takes 4 samples, sample_bits and
// check_witness mask a sample to its low bits (check_witness after observing the witness),
// OBSERVE_EXTS_SAMPLE_EXT observes n extension elements and takes 4 samples. sample_bits() itself
// is low_bits of sample(), which is step(true, 0) (the same as observe_then_sample(.., 0, 1)).
// An unknown operation clears a flag and the loop runs on; it does not return out of the loop.
// With `return false` there (notes/X5.md, "Early-return finding"), the MultiField32 batch kernel
// raised its trap on programs whose operations were all valid, reproducibly at 1000 programs and
// more, and not with the flag.
template <bool WARP, typename C>
SP1_FN bool run_program_steps(thread C& c, device const uint* ops, uint begin, uint end,
                              device const uint* values, uint vi, device uint* out, uint oi,
                              bool writer, uint lane) {
    bool known = true;
    const kb31_extension_t z = kb31_extension_t::zero();
    // @sp1-loop: run-time program length; the challenger state is in memory, every challenger call is inlined, no call remains
    for (uint i = begin; i < end; i++) {
        const uint op = ops[i];
        const uint code = op & 0xffu;
        const uint arg = op >> 8;
        kb31_extension_t v0 = z;
        kb31_extension_t v1 = z;
        kb31_extension_t v2 = z;
        kb31_extension_t v3 = z;
        uint observations = 0;
        uint samples = 0;
        const bool exts = code == OP_OBSERVE_EXTS_SAMPLE_EXT && arg >= 1 && arg <= 4;
        if (code == OP_OBSERVE || code == OP_CHECK_WITNESS) {
            v0 = kb31_extension_t(value_at(values, vi));
            observations = 1;
            vi += 1;
        } else if (code == OP_OBSERVE_EXT) {
            v0 = ext_at(values, vi);
            observations = 4;
            vi += 4;
        } else if (code == OP_OBSERVE_EXT_WARP_SUM) {
            v0 = WarpSumOp<WARP>::of(ext_at(values, vi), lane);
            observations = 4;
            vi += 4;
        } else if (exts) {
            v0 = ext_at(values, vi);
            v1 = arg > 1 ? ext_at(values, vi + 4) : z;
            v2 = arg > 2 ? ext_at(values, vi + 8) : z;
            v3 = arg > 3 ? ext_at(values, vi + 12) : z;
            observations = 4 * arg;
            vi += 4 * arg;
        } else if (code > OP_OBSERVE_EXT_WARP_SUM) {
            known = false;  // an unknown code, or OBSERVE_EXTS_SAMPLE_EXT with n outside 1..4
        }
        if (code == OP_SAMPLE || code == OP_SAMPLE_BITS || code == OP_CHECK_WITNESS) {
            samples = 1;
        } else if (code == OP_SAMPLE_EXT || exts) {
            samples = 4;
        }
        const kb31_extension_t r = c.observe_then_sample(v0, v1, v2, v3, observations, samples);
        if (writer) {
            const uint s0 = kb31_t::from_monty(*r.value[0]);
            if (code == OP_SAMPLE_BITS) {
                out[oi] = low_bits(s0, arg);
            } else if (code == OP_CHECK_WITNESS) {
                out[oi] = low_bits(s0, arg) == 0u ? 1u : 0u;
            } else if (samples != 0) {
                out[oi] = s0;
            }
            if (samples == 4) {
                out[oi + 1] = kb31_t::from_monty(*r.value[1]);
                out[oi + 2] = kb31_t::from_monty(*r.value[2]);
                out[oi + 3] = kb31_t::from_monty(*r.value[3]);
            }
        }
        oi += samples;
    }
    return known;
}

// The program in `mode` with the whole-API interpreter (FULL_API, single-program kernels: modes
// device and warp) or the step() interpreter (batch kernels: every mode).
template <bool FULL_API, bool WARP, typename C>
SP1_FN bool run_any(thread C& c, device const uint* ops, uint begin, uint end,
                    device const uint* values, uint vi, device uint* out, uint oi, bool writer,
                    uint lane) {
    if (FULL_API) {
        return run_program<WARP>(c, ops, begin, end, values, vi, out, oi, writer, lane);
    }
    return run_program_steps<WARP>(c, ops, begin, end, values, vi, out, oi, writer, lane);
}

// The duplex program in `mode` on the device challenger `g`. Lanes other than 0 return at once
// except in the warp mode, so the threadgroup arrays are touched by one lane; the warp mode does
// not use them (its state is in registers).
template <bool FULL_API>
SP1_FN void replay_duplex(DuplexChallengerDevice g, ulong mode, device const uint* ops, uint begin,
                          uint end, device const uint* values, uint vi, device uint* out, uint oi,
                          threadgroup uint* sh, threadgroup ulong* shs, uint rank, uint lane,
                          uint simd_width, ::sp1::fault f) {
    if (mode == MODE_WARP) {
        if (!::sp1::require_simd32(f, simd_width) || rank >= SP1_WARP_SIZE) {
            return;
        }
        WarpDuplex w = WarpDuplex::stage(g, lane);
        if (!run_any<FULL_API, true>(w, ops, begin, end, values, vi, out, oi, lane == 0, lane)) {
            if (lane == 0) {
                SP1_TRAP(f);
            }
        }
        w.unstage(g);
        return;
    }
    if (rank != 0) {
        return;
    }
    bool ok = true;
    if (mode == MODE_DEVICE) {
        ok = run_any<FULL_API, false>(g, ops, begin, end, values, vi, out, oi, true, 0);
    } else if (!FULL_API && mode == MODE_THREADGROUP) {
        DuplexChallengerShared c = g.stage(sh, shs);
        ok = run_any<FULL_API, false>(c, ops, begin, end, values, vi, out, oi, true, 0);
        g.unstage(c);
    } else if (!FULL_API && mode == MODE_THREAD) {
        uint words[DUPLEX_STAGE_WORDS];
        ulong sizes[2];
        DuplexChallengerLocal c = g.stage(&words[0], &sizes[0]);
        ok = run_any<FULL_API, false>(c, ops, begin, end, values, vi, out, oi, true, 0);
        g.unstage(c);
    } else {
        ok = false;
    }
    if (!ok) {
        SP1_TRAP(f);
    }
}

SP1_FN void replay_multi_field32(MultiField32ChallengerDevice g, ulong mode,
                                 device const uint* ops, uint begin, uint end,
                                 device const uint* values, uint vi, device uint* out, uint oi,
                                 uint rank, ::sp1::fault f) {
    if (rank != 0) {
        return;
    }
    if (!SP1_ASSERT(f, g.valid())) {
        return;
    }
    const bool ok = mode == MODE_DEVICE &&
                    run_program_steps<false>(g, ops, begin, end, values, vi, out, oi, true, 0);
    if (!ok) {
        SP1_TRAP(f);
    }
}

}  // namespace chal_replay

using namespace chal_replay;

// No threadgroup memory: its two modes run on the device buffers and on the warp challenger,
// whose state is in registers (item SB1); the staged modes are the batch kernel's.
// @sp1-kernel challenger_replay_duplex args=bytes:32:8:ptrs,ptr,ptr,ptr,u64,u64 simd32
SP1_LAUNCH_BOUNDS(32)
kernel void challenger_replay_duplex(
    constant ReplayParams<DuplexChallengerRaw>& p [[buffer(0)]],
    SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    if (blockIdx.x != 0) {
        return;
    }
    replay_duplex<true>(duplex_challenger(p.challenger), p.mode, p.ops, 0, uint(p.num_ops),
                        p.values, 0, p.out, 0, nullptr, nullptr, sp1_thread_rank, sp1_lane,
                        sp1_simd_width, SP1_FAULT);
}

// @sp1-kernel challenger_replay_duplex_batch args=ptr,ptr,ptr,ptr,ptr,u64,u64 tg=208 simd32
SP1_LAUNCH_BOUNDS(32)
kernel void challenger_replay_duplex_batch(
    constant ReplayBatchParams<DuplexChallengerRaw>& p [[buffer(0)]],
    SP1_FAULT_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    // The staged copy (48 words) and its two sizes in one array, so the pipeline reports the
    // annotation's 208 bytes at every optimisation level: since SB1 only one thread touches the
    // sizes (the warp mode keeps its state in registers), and with separate arrays -O2 kept the
    // sizes in registers (192 bytes) while -O0 did not.
    SP1_SHARED_ARRAY(ulong, staged, [DUPLEX_STAGE_WORDS / 2 + 2]);
    threadgroup uint* sh = reinterpret_cast<threadgroup uint*>(&staged[0]);
    threadgroup ulong* shs = &staged[DUPLEX_STAGE_WORDS / 2];
    if (ulong(blockIdx.x) >= p.num_sequences) {
        return;
    }
    const ReplaySequence s = p.sequences[blockIdx.x];
    replay_duplex<false>(duplex_challenger(p.challengers[blockIdx.x]), p.mode, p.ops,
                         s.op_begin, s.op_end, p.values, s.value_begin, p.out, s.out_begin, sh,
                         shs, sp1_thread_rank, sp1_lane, sp1_simd_width, SP1_FAULT);
}

// @sp1-kernel challenger_replay_multi_field32 args=bytes:32:8:ptrs,ptr,ptr,ptr,u64,u64
SP1_LAUNCH_BOUNDS(32)
kernel void challenger_replay_multi_field32(
    constant ReplayParams<MultiField32ChallengerRaw>& p [[buffer(0)]],
    SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS) {
    if (blockIdx.x != 0) {
        return;
    }
    replay_multi_field32(multi_field32_challenger(p.challenger), p.mode, p.ops, 0,
                         uint(p.num_ops), p.values, 0, p.out, 0, sp1_thread_rank, SP1_FAULT);
}

// @sp1-kernel challenger_replay_multi_field32_batch args=ptr,ptr,ptr,ptr,ptr,u64,u64
SP1_LAUNCH_BOUNDS(32)
kernel void challenger_replay_multi_field32_batch(
    constant ReplayBatchParams<MultiField32ChallengerRaw>& p [[buffer(0)]],
    SP1_FAULT_ARG,
    SP1_GRID_INDEX_ARGS) {
    if (ulong(blockIdx.x) >= p.num_sequences) {
        return;
    }
    const ReplaySequence s = p.sequences[blockIdx.x];
    replay_multi_field32(multi_field32_challenger(p.challengers[blockIdx.x]), p.mode, p.ops,
                         s.op_begin, s.op_end, p.values, s.value_begin, p.out, s.out_begin,
                         sp1_thread_rank, SP1_FAULT);
}
