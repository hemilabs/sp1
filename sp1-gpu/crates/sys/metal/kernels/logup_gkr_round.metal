// LogUp-GKR sumcheck-round kernels of the Metal backend (docs/metal-port/PLAN.md section 6, W2
// row I2b: "LogUp-GKR sumcheck rounds on host rounds (`logup_gkr_device_rounds() = 0`, the SYCL
// path, `round.cu:636-642`, `sumcheck.rs:1152`)"). The circuit-generation kernels and the
// first-layer / interactions-layer evaluation kernels are I2a's (`logup_gkr.metal`); this file
// includes I2a's `logup_gkr/gkr.h` for the layer structs, the circuit values and the block
// reduction.
//
// Ported from (the CUDA sources compile unchanged for HIP; SYCL builds the same .cu with
// gpu_backend.cuh, so there is one portable path):
// - `sys/lib/logup_gkr/round.cu:47-193`   sumAsPolyCircuitLayer, firstSumAsPolyCircuitLayer,
//   fixLastVariableLastCircuitLayer;
// - `sys/lib/logup_gkr/round.cu:373-604`  fixAndSumCircuitLayer, fixAndSumLastCircuitLayer,
//   fixAndSumInteractionsLayer;
// - `sys/lib/logup_gkr/round.cu:247-364`  GkrRoundFinalize, gkrRoundFinalizeWarp,
//   gkrRoundFinalizeIfLast (the device rounds, I2c; see below);
// - `sys/include/logup_gkr/round.cuh:130-144, 295-327, 423-497` the "WithValues" variants
//   (fixLastVariableWithValues, sumAsPolyCircuitLayerFromValues,
//   fixLastVariableInteractionsLayerInnerWithValues, sumAsPolyInteractionLayerFromValues);
// - `sys/include/tracegen/jagged_tracegen/jagged.cuh:54-98` fixLastVariableUncheckedWithValues,
//   fixLastVariableTwoPaddingWithValues;
// - `sys/lib/logup_gkr/lookahead.cu:1-264` the two-round lookahead kernels
//   (logupGkrTwoRoundSumLayer, logupGkrTwoRoundFixAndSumLayer, for circuit and first layers).
// `fixLastVariableCircuitLayer` (round.cu:13-45, "Currently not used", no Rust caller) is not
// ported; its getter stays Unported (Unreferenced).
//
// Device rounds (I2c, round.cu:247-364): the three fix-and-sum kernels take CUDA's by-value
// `GkrRoundFinalize` (64 bytes of pointers). A null `counter` is a host round (the SYCL path and
// the Metal default: `logup_gkr_device_rounds()` is 0 unless SP1_METAL_GKR_DEVICE_ROUNDS=1,
// `sys/src/metal/entry.rs`). A non-null counter makes the last threadgroup of the launch to finish
// (a last-threadgroup counter with device-scope fences, PLAN 4.9; no spin, no wait on another
// threadgroup) finalize the round on the device: what the host does after the round
// (finalize_univariate, process_univariate_polynomial, the next claim and padding adjustment),
// with the KoalaBear duplex challenger driven by its first SIMD-group (X5's WarpDuplex, one
// `observe_exts_sample_ext(c0, c1, c2, c3)` call: the 4-argument overload, E-W1b-7; its state is in
// registers, exchanged by simd_shuffle, item SB1).
//
// Each fix-and-sum kernel is one body (a device function templated on `kDeviceRound`) and two
// kernels: the getter's name is the host-round variant (I2b's kernel: no finalize code, no static
// threadgroup memory), `<name>_device_round` the device-round one, which alone declares the
// finalize's threadgroup memory. The launch path
// (`sys/src/metal/gkr_device_rounds.rs`) runs the device-round variant for every launch whose
// counter is non-null, so the Rust callers keep CUDA's one getter per kernel, and host rounds do
// not pay for the finalize (it made the host-round launch 3-10 % slower at 2^18-2^20 pairs when
// both lived in one kernel, review-perf-r1).
//
// Threadgroup memory: the reductions use one extension element per SIMD-group of dynamic memory
// (128 B at the callers' 256-thread blocks); the device-round variants add 16 B of static memory
// for the finalize (GKR_FINALIZE_SHARED; the host-round variants 0), so there is nothing to
// re-tile for the 32 KB limit. The launch check enforces it on every launch.
//
// Determinism (PLAN 4.13): every output element is computed by one thread in CUDA's order; the
// per-block sums are fixed trees of exact field additions (gkr.h); no atomics on field values (the
// atomics are the fault word and the device finalize's threadgroup counter, whose order decides
// only which threadgroup finalizes, not any value: field addition is exact and order-independent).
//
// R17 shapes: CUDA's `ext_t acc[10]` of the two-round sum is ten named accumulators here (no
// private array), and its `#pragma unroll` loop over the ten block reductions is written out.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "logup_gkr/gkr.h"
#include "challenger/challenger.h"

using namespace metal;
using namespace gkr;

namespace gkr_round {

/// GkrRoundFinalize (round.cu:260-266, sumcheck.rs GkrRoundFinalize): the round's constants
/// (c, z, transition, b, 1/(0 - b), 1/(1 - b), 1/(1/2 - b)), the state carried between rounds
/// (claim, padding adjustment, eq adjustment), where the round's 4 coefficients go, the device
/// duplex challenger (DuplexChallengerRawMut: sponge_state, input_buffer, buffer_sizes,
/// output_buffer) and the count of threadgroups done (0 between rounds). Null `counter`: the host
/// finalizes the round.
struct RoundFinalize {
    const device ext* consts;
    device ext* state;
    device ext* coefficients;
    sp1chal::DuplexChallengerRaw challenger;
    device uint* counter;
};
static_assert(sizeof(RoundFinalize) == 64, "GkrRoundFinalize");

/// The threadgroup memory of the finalize (round.cu:351-353): the "last threadgroup" flag, 4 bytes,
/// which the pipelines report as 16 (rounded up to 16 bytes), the device-round variants' static
/// memory. CUDA also stages the warp challenger in shared memory; the Metal WarpDuplex keeps it in
/// registers (item SB1), so the finalize needs no other threadgroup memory. Declared at kernel
/// scope (MSL allows threadgroup variables only there), in the device-round kernels only (an
/// unused declaration stays in the IR at -O0).
#define GKR_FINALIZE_SHARED SP1_SHARED_ARRAY(uint, gkr_fin_last, [1])

/// 1/8 in KoalaBear (canonical): 8 * 1864368129 = 7p + 1.
constant uint INV_EIGHT = 1864368129u;

/// The fault code of a host-round fix-and-sum variant launched with a non-null
/// `GkrRoundFinalize::counter` (I2b's; see finalize_on_host).
constant uint FAULT_DEVICE_ROUNDS = sp1::FAULT_KERNEL_BASE << 0;

/// gkrRoundFinalizeWarp (round.cu:268-342), by the first SIMD-group of the last threadgroup, from
/// the launch's per-threadgroup partial sums (3 x numPartials: the evaluation at 0, at 1/2, the
/// eq mass). `alpha[0]` is the challenge the round folded with; this round's goes to `alpha[1]`.
/// Every lane computes the same values (warp sums); the challenger is driven by all 32 lanes;
/// lane 0 stores.
SP1_FN void finalize_round_warp(const device ext* partials, uint numPartials, device ext* alpha,
                                RoundFinalize f, uint lane) {
    ext laneZero = ext::zero();
    ext laneHalf = ext::zero();
    ext laneEq = ext::zero();
    // @sp1-loop: lane-strided sum of the partials; three by-value accumulators, no private array
    for (uint i = lane; i < numPartials; i += 32u) {
        laneZero += partials[i];
        laneHalf += partials[ulong(numPartials) + i];
        laneEq += partials[2 * ulong(numPartials) + i];
    }
    const ext sumZero = sp1chal::warp_sum_ext(laneZero);
    const ext sumHalf = sp1chal::warp_sum_ext(laneHalf);
    const ext eqSum = sp1chal::warp_sum_ext(laneEq);

    // Every value below is a new constant (no aggregate is re-assigned after a call: ir_scan tier
    // S at auto-O0 otherwise).
    const device ext* consts = f.consts;
    device ext* state = f.state;
    const ext one = ext::one();
    const ext c = consts[0];
    const ext z = consts[1];
    const ext b = consts[3];
    const ext previous = alpha[0];
    // Lane 0 overwrites state[0..2] below, so only lane 0 reads them (SB1: no write-after-read
    // across lanes without a barrier).
    const ext state0 = sp1chal::lane0_ext(lane == 0 ? state[0] : ext::zero());
    const ext state1 = sp1chal::lane0_ext(lane == 0 ? state[1] : ext::zero());
    const ext state2 = sp1chal::lane0_ext(lane == 0 ? state[2] : ext::zero());
    const ext folded = state1 * (c * previous + (one - c) * (one - previous));
    // A transition: the round turned the last circuit layer into an interactions layer.
    const bool transition = consts[2] != ext::zero();
    const ext padding = transition ? one : folded;
    const ext eqAdjustment = transition ? folded : state2;
    const ext correction = padding - eqSum;
    const ext evalZero = (sumZero + correction * (one - z)) * eqAdjustment;
    const ext evalHalf = (sumHalf + correction * felt::from_canonical_u32(4u)) *
                         felt::from_canonical_u32(INV_EIGHT) * eqAdjustment;
    const ext evalOne = state0 - evalZero;
    // The round polynomial p through (0, evalZero), (1, evalOne), (1/2, evalHalf), (b, 0):
    // p = (X - b) q, with q = A + B X + C X^2 the quadratic through (x, p(x) / (x - b)).
    const ext q0 = evalZero * consts[4];
    const ext q1 = evalOne * consts[5];
    const ext qHalf = evalHalf * consts[6];
    const ext qHalf2 = qHalf + qHalf;
    const ext qHalf4 = qHalf2 + qHalf2;
    const ext A = q0;
    const ext B = qHalf4 - q0 - q0 - q0 - q1;
    const ext C = q1 + q1 + q0 + q0 - qHalf4;
    const ext c0 = -(b * A);
    const ext c1 = A - b * B;
    const ext c2 = B - b * C;
    const ext c3 = C;

    // Observe the 4 coefficients, sample the next challenge (O5: WarpDuplex's latency-written
    // round path; X5's single step() site only for a state never seen between rounds).
    const sp1chal::DuplexChallengerDevice g = sp1chal::duplex_challenger(f.challenger);
    sp1chal::WarpDuplex w = sp1chal::WarpDuplex::stage(g, lane);
    const ext next = sp1chal::gkr_round_observe_sample_ext(w, c0, c1, c2, c3);
    w.unstage(g);

    if (lane == 0) {
        const ext claim = ((c3 * next + c2) * next + c1) * next + c0;
        f.coefficients[0] = c0;
        f.coefficients[1] = c1;
        f.coefficients[2] = c2;
        f.coefficients[3] = c3;
        alpha[1] = next;
        state[0] = claim;
        state[1] = padding;
        state[2] = eqAdjustment;
    }
}

/// gkrRoundFinalizeIfLast (round.cu:346-364), the device-round half: called by every thread of a
/// fix-and-sum kernel's device-round variant after its threadgroup stored its partial sums. The
/// last threadgroup to count itself finalizes the round: device-scope fence, count (relaxed atomic
/// add), threadgroup barrier, and in the last threadgroup a second fence before it reads the other
/// threadgroups' partials (the pattern probed 2,000/2,000 on M5, PLAN E7; no threadgroup waits for
/// another). Both barriers order device memory as well as threadgroup memory: CUDA's
/// __syncthreads is a full block fence (PLAN 4.8). The last threadgroup resets the counter for the
/// next round first (every threadgroup has counted, and the next round's launch runs after this
/// one), so a trap or a SIMD-width fault leaves it at 0 too. A device round without a device
/// challenge (`alpha` null) traps. A null counter does nothing.
SP1_FN void finalize_round_if_last(const device ext* partials, device ext* alpha, RoundFinalize f,
                                   threadgroup uint* last, uint rank, uint lane, uint simd_width,
                                   uint grid, sp1::fault fault) {
    if (f.counter == nullptr) {
        return;
    }
    // This threadgroup's partial sums before its count; the other threadgroups' after it.
    __threadfence();
    metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
    if (rank == 0) {
        last[0] = atomicAdd(f.counter, 1u) == grid - 1u ? 1u : 0u;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);
    if (last[0] == 0u) {
        return;
    }
    __threadfence();
    if (rank == 0) {
        atomicExch(f.counter, 0u);
    }
    if (alpha == nullptr) {
        if (rank == 0) {
            SP1_TRAP(fault);
        }
        return;
    }
    if (!sp1::require_simd32(fault, simd_width)) {
        return;
    }
    // The first SIMD-group: SIMD-groups are consecutive linear thread indices, so with 32-wide
    // SIMD-groups (checked above) ranks 0..31 are SIMD-group 0 and lane == rank there.
    if (rank < 32u) {
        finalize_round_warp(partials, grid, alpha, f, lane);
    }
}

/// gkrRoundFinalizeIfLast on the host-round path (round.cu:346-364 with SP1_SYCL defined: an empty
/// body), I2b's. The host-round variant of a fix-and-sum kernel never finalizes a round: the
/// launch path (`sys/src/metal/gkr_device_rounds.rs`) sends every launch with a non-null counter
/// to the device-round variant, so a non-null counter here is a dispatch that bypassed it, which
/// raises FAULT_DEVICE_ROUNDS instead of leaving the round unfinalized.
SP1_FN void finalize_on_host(RoundFinalize f, sp1::fault fault, uint rank) {
    if (f.counter != nullptr && rank == 0) {
        fault.raise(FAULT_DEVICE_ROUNDS);
    }
}

/// The end of a fix-and-sum kernel. The host-round variant (`kDeviceRound` false, the getter's
/// pipeline) is I2b's kernel: no finalize code and no static threadgroup memory (compiled into the
/// one kernel, the finalize made the host-round launch 3-10 % slower at 2^18-2^20 pairs,
/// review-perf-r1). The device-round variant finalizes the round in the last threadgroup.
template <bool kDeviceRound>
SP1_FN void finish_round(const device ext* partials, device ext* alpha, RoundFinalize f,
                         threadgroup uint* last, uint rank, uint lane, uint simd_width, uint grid,
                         sp1::fault fault) {
    if (kDeviceRound) {
        finalize_round_if_last(partials, alpha, f, last, rank, lane, simd_width, grid, fault);
    } else {
        finalize_on_host(f, fault, rank);
    }
}

SP1_FN SumAsPolyResult zero_result() {
    SumAsPolyResult r;
    r.evalZero = ext::zero();
    r.evalHalf = ext::zero();
    r.eqSum = ext::zero();
    return r;
}

SP1_FN void accumulate(thread SumAsPolyResult& acc, SumAsPolyResult r) {
    acc.evalZero += r.evalZero;
    acc.evalHalf += r.evalHalf;
    acc.eqSum += r.eqSum;
}

/// Componentwise sum (lookahead.cu:33-42 addValues): values(1/2) * 2 = values(0) + values(1).
SP1_FN CircuitValues add_values(CircuitValues a, CircuitValues b) {
    CircuitValues v;
    v.numeratorZero = a.numeratorZero + b.numeratorZero;
    v.numeratorOne = a.numeratorOne + b.numeratorOne;
    v.denominatorZero = a.denominatorZero + b.denominatorZero;
    v.denominatorOne = a.denominatorOne + b.denominatorOne;
    return v;
}

SP1_FN FirstLayerCircuitValues add_values(FirstLayerCircuitValues a, FirstLayerCircuitValues b) {
    FirstLayerCircuitValues v;
    v.numeratorZero = a.numeratorZero + b.numeratorZero;
    v.numeratorOne = a.numeratorOne + b.numeratorOne;
    v.denominatorZero = a.denominatorZero + b.denominatorZero;
    v.denominatorOne = a.denominatorOne + b.denominatorOne;
    return v;
}

/// loadLayerValues (lookahead.cu:18-30).
SP1_FN CircuitValues load_layer_values(GkrLayer d, ulong i) {
    return load_values(d.layer, i, d.height);
}

SP1_FN FirstLayerCircuitValues load_layer_values(GkrFirstLayer d, ulong i) {
    return load_first_values(d.numeratorValues, d.denominatorValues, i, d.height);
}

/// JaggedGkrLayer::fixLastVariableWithValues (round.cuh:130-144): folds, stores, and returns the
/// stored values.
SP1_FN CircuitValues dense_fix_last_variable_with_values(GkrLayer in, GkrLayer out,
                                                         ulong restrictedIdx, ulong zeroIdx,
                                                         ulong oneIdx, ext alpha) {
    const CircuitValues zero = load_values(in.layer, zeroIdx, in.height);
    const CircuitValues one = load_values(in.layer, oneIdx, in.height);
    const CircuitValues v = fix_last_variable(zero, one, alpha);
    store_values(out.layer, restrictedIdx, out.height, v);
    return v;
}

/// JaggedMle::fixLastVariableUncheckedWithValues (jagged.cuh:54-71); returns the restricted index.
SP1_FN ulong fix_last_variable_unchecked_with_values(GkrJaggedLayer in, GkrJaggedLayer out, ulong i,
                                                     ext alpha, thread CircuitValues& values) {
    const ulong colIdx = in.colIndex[i];
    const ulong startIdx = in.startIndices[colIdx];
    const ulong rowIdx = i - startIdx;
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;
    const ulong restrictedIndex = (ulong(out.startIndices[colIdx]) << 1) + rowIdx;
    values = dense_fix_last_variable_with_values(in.denseData, out.denseData, restrictedIndex,
                                                 zeroIdx, oneIdx, alpha);
    return restrictedIndex;
}

/// JaggedMle::fixLastVariableTwoPaddingWithValues (jagged.cuh:73-98); returns the restricted
/// index.
SP1_FN ulong fix_last_variable_two_padding_with_values(GkrJaggedLayer in, GkrJaggedLayer out,
                                                       ulong i, ext alpha,
                                                       thread CircuitValues& values) {
    const ulong colIdx = in.colIndex[i];
    const ulong startIdx = in.startIndices[colIdx];
    const ulong interactionHeight = ulong(in.startIndices[colIdx + 1]) - startIdx;
    const ulong rowIdx = i - startIdx;
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;
    const ulong restrictedIndex = (ulong(out.startIndices[colIdx]) << 1) + rowIdx;

    values = dense_fix_last_variable_with_values(in.denseData, out.denseData, restrictedIndex,
                                                 zeroIdx, oneIdx, alpha);

    const ulong remainderModFour = interactionHeight & 3;
    const bool isLast = (interactionHeight - 1) == rowIdx;
    if (remainderModFour != 0 && isLast) {
        dense_pad(out.denseData, restrictedIndex + 1);
        dense_pad(out.denseData, restrictedIndex + 2);
        out.colIndex[(restrictedIndex >> 1) + 1] = uint(colIdx);
    }
    if ((rowIdx & 1) != 0) {
        out.colIndex[restrictedIndex >> 1] = uint(colIdx);
    }
    return restrictedIndex;
}

/// sumAsPolyCircuitLayerFromValues (round.cuh:295-327). `i` is the output pair index.
SP1_FN SumAsPolyResult sum_as_poly_circuit_layer_from_values(
    CircuitValues valuesZero, CircuitValues valuesOne, ulong colIdx, ulong startIdx, ulong i,
    const device ext* eqRow, const device ext* eqInteraction, ext lambda) {
    const ulong rowIdx = i - startIdx;
    const ulong eqRowZeroIdx = rowIdx << 1;
    const ulong eqRowOneIdx = eqRowZeroIdx + 1;

    const ext eqInteractionValue = eqInteraction[colIdx];
    const ext eqValueZero = eqRow[eqRowZeroIdx] * eqInteractionValue;
    const ext eqValueOne = eqRow[eqRowOneIdx] * eqInteractionValue;
    const ext eqValueHalf = eqValueZero + eqValueOne;

    SumAsPolyResult r;
    r.evalZero = sum_as_poly(valuesZero, lambda, eqValueZero);
    r.evalHalf = sum_as_poly(add_values(valuesZero, valuesOne), lambda, eqValueHalf);
    r.eqSum = eqValueHalf;
    return r;
}

/// fixLastVariableInteractionsLayerInnerWithValues (round.cuh:425-461).
SP1_FN CircuitValues fix_last_variable_interactions_layer_inner_with_values(
    const device ext* input, device ext* output, ext alpha, ulong height, ulong outputHeight,
    ulong i) {
    const bool padding = (height & 1) != 0;
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;

    CircuitValues valuesZero;
    valuesZero.numeratorZero = input[zeroIdx];
    valuesZero.numeratorOne = input[height + zeroIdx];
    valuesZero.denominatorZero = input[2 * height + zeroIdx];
    valuesZero.denominatorOne = input[3 * height + zeroIdx];

    CircuitValues valuesOne;
    if (padding && i == outputHeight - 1) {
        valuesOne = padding_values();
    } else {
        valuesOne.numeratorZero = input[oneIdx];
        valuesOne.numeratorOne = input[height + oneIdx];
        valuesOne.denominatorZero = input[2 * height + oneIdx];
        valuesOne.denominatorOne = input[3 * height + oneIdx];
    }

    const CircuitValues v = fix_last_variable(valuesZero, valuesOne, alpha);
    output[i] = v.numeratorZero;
    output[outputHeight + i] = v.numeratorOne;
    output[2 * outputHeight + i] = v.denominatorZero;
    output[3 * outputHeight + i] = v.denominatorOne;
    return v;
}

/// sumAsPolyInteractionLayerFromValues (round.cuh:465-497). Reads eqPoly[2i + 1] also when the
/// second value is padding, as CUDA does.
SP1_FN SumAsPolyResult sum_as_poly_interaction_layer_from_values(CircuitValues valuesFirst,
                                                                 CircuitValues valuesSecond,
                                                                 const device ext* eqPoly,
                                                                 ext lambda, ulong i) {
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;
    const ext eqValueZero = eqPoly[zeroIdx];
    const ext eqValueOne = eqPoly[oneIdx];
    const ext eqValueHalf = eqValueZero + eqValueOne;

    SumAsPolyResult r;
    r.evalZero = sum_as_poly(valuesFirst, lambda, eqValueZero);
    r.evalHalf = sum_as_poly(add_values(valuesFirst, valuesSecond), lambda, eqValueHalf);
    r.eqSum = eqValueHalf;
    return r;
}

/// twoRoundFoldQuad (lookahead.cu:44-56): two fix_last_variable folds of one quad.
template <typename D>
SP1_FN CircuitValues two_round_fold_quad(D d, ulong baseIdx, ext alpha1, ext alpha2) {
    const auto v00 = load_layer_values(d, baseIdx);
    const auto v01 = load_layer_values(d, baseIdx + 1);
    const auto v10 = load_layer_values(d, baseIdx + 2);
    const auto v11 = load_layer_values(d, baseIdx + 3);
    const CircuitValues lo = fix_last_variable(v00, v01, alpha1);
    const CircuitValues hi = fix_last_variable(v10, v11, alpha1);
    return fix_last_variable(lo, hi, alpha2);
}

}  // namespace gkr_round

using namespace gkr_round;

// ---------------------------------------------------------------------------------------------
// Sum-as-poly of a circuit layer (round.cu:47-172)
// ---------------------------------------------------------------------------------------------

// sumAsPolyCircuitLayer / firstSumAsPolyCircuitLayer(ext_t* result,
//     const JaggedMle<JaggedGkrLayer> inputJaggedMle, const ext_t* eqRow,
//     const ext_t* eqInteraction, const ext_t lambda)
struct GkrRoundSumAsPolyCircuitLayerParams {
    device ext* result;
    GkrJaggedLayer input;
    const device ext* eqRow;
    const device ext* eqInteraction;
    ext lambda;
};

// @sp1-kernel logup_gkr_sum_as_poly_circuit_layer args=ptr,bytes:32:8,ptr,ptr,ext simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_sum_as_poly_circuit_layer(
    constant GkrRoundSumAsPolyCircuitLayerParams& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    const GkrJaggedLayer in = p.input;
    const ulong height = in.denseData.height;
    const ext lambda = p.lambda;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc = zero_result();
    // @sp1-loop: grid-stride over the entries; three by-value accumulators, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        const ulong colIdx = in.colIndex[i];
        const ulong startIdx = in.startIndices[colIdx];
        accumulate(acc, sum_as_poly_circuit_layer_inner(in.denseData.layer, colIdx, startIdx,
                                                        p.eqRow, p.eqInteraction, lambda, height,
                                                        i));
    }

    SP1_EXTERN_SHARED(ext, shared);
    store_block_sums(p.result, sp1_thread_rank, blockDim.x * blockDim.y * blockDim.z, blockIdx.x,
                     gridDim.x, acc, shared);
}

// firstSumAsPolyCircuitLayer (round.cu:97-172): the layer of the round whose eq row has 2 entries
// (sumcheck.rs sum_as_poly_materialized_round). It visits every other input pair (entries 2j:
// elements 4j and 4j + 1), the others being padding.
// @sp1-kernel logup_gkr_first_sum_as_poly_circuit_layer args=ptr,bytes:32:8,ptr,ptr,ext simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_first_sum_as_poly_circuit_layer(
    constant GkrRoundSumAsPolyCircuitLayerParams& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    const GkrJaggedLayer in = p.input;
    const ulong height = in.denseData.height;
    const device ext* layer = in.denseData.layer;
    const ext lambda = p.lambda;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc = zero_result();
    // @sp1-loop: grid-stride over every other entry; three by-value accumulators, no private array
    for (ulong j = ulong(blockIdx.x) * blockDim.x + threadIdx.x; j < (height >> 1); j += stride) {
        const ulong i = j << 1;
        const ulong colIdx = in.colIndex[i];
        const ulong startIdx = in.startIndices[colIdx];
        const ulong rowIdx = i - startIdx;
        const ulong eqRowZeroIdx = rowIdx << 1;
        const ulong eqRowOneIdx = eqRowZeroIdx + 1;

        const ext eqInteractionValue = p.eqInteraction[colIdx];
        const ext eqValueZero = p.eqRow[eqRowZeroIdx] * eqInteractionValue;
        const ext eqValueOne = p.eqRow[eqRowOneIdx] * eqInteractionValue;
        const ext eqValueHalf = eqValueZero + eqValueOne;
        acc.eqSum += eqValueHalf;

        const ulong zeroIdx = i << 1;
        const ulong oneIdx = (i << 1) + 1;
        const CircuitValues valuesZero = load_values(layer, zeroIdx, height);
        const CircuitValues valuesOne = load_values(layer, oneIdx, height);
        acc.evalZero += sum_as_poly(valuesZero, lambda, eqValueZero);
        acc.evalHalf += sum_as_poly(add_values(valuesZero, valuesOne), lambda, eqValueHalf);
    }

    SP1_EXTERN_SHARED(ext, shared);
    store_block_sums(p.result, sp1_thread_rank, blockDim.x * blockDim.y * blockDim.z, blockIdx.x,
                     gridDim.x, acc, shared);
}

// ---------------------------------------------------------------------------------------------
// The last circuit layer's fold into an interactions layer (round.cu:174-193)
// ---------------------------------------------------------------------------------------------

// fixLastVariableLastCircuitLayer(const ext_t* layer, ext_t alpha, ext_t* output,
//                                 const size_t height)
struct GkrRoundFixLastVariableLastCircuitLayerParams {
    const device ext* layer;
    ext alpha;
    device ext* output;
    ulong height;
};

// @sp1-kernel logup_gkr_fix_last_variable_last_circuit_layer args=ptr,ext,ptr,u64
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_last_variable_last_circuit_layer(
    constant GkrRoundFixLastVariableLastCircuitLayerParams& p [[buffer(0)]],
    SP1_GRID_INDEX_ARGS) {
    const ulong height = p.height;
    const ext alpha = p.alpha;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over the outputs; by-value field values, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        const ulong zeroIdx = i << 1;
        const ulong oneIdx = (i << 1) + 1;
        const CircuitValues zero = load_values(p.layer, zeroIdx, height * 2);
        const CircuitValues one = load_values(p.layer, oneIdx, height * 2);
        const CircuitValues v = fix_last_variable(zero, one, alpha);
        p.output[i] = v.numeratorZero;
        p.output[height + i] = v.numeratorOne;
        p.output[2 * height + i] = v.denominatorZero;
        p.output[3 * height + i] = v.denominatorOne;
    }
}

// ---------------------------------------------------------------------------------------------
// Fused fix-and-sum kernels (round.cu:373-604), host or device rounds
// ---------------------------------------------------------------------------------------------

// fixAndSumCircuitLayer(ext_t* univariate_result, const JaggedMle<JaggedGkrLayer> inputJaggedMle,
//     JaggedMle<JaggedGkrLayer> outputJaggedMle, ext_t alpha, ext_t* alphaDev,
//     const ext_t* eqRow, const ext_t* eqInteraction, const ext_t lambda,
//     const GkrRoundFinalize finalize)
//
// Each thread folds input entries 2i and 2i + 1 and evaluates the sum-as-poly terms of the output
// pair from the folded values in registers (CUDA's register-held path). The output pair's
// colIndex entry, which the sum reads, is written by the same thread (the second entry's row is
// odd: every input column has an even number of entries, as CUDA requires).
struct GkrRoundFixAndSumCircuitLayerParams {
    device ext* univariate_result;
    GkrJaggedLayer input;
    GkrJaggedLayer output;
    ext alpha;
    device ext* alphaDev;
    const device ext* eqRow;
    const device ext* eqInteraction;
    ext lambda;
    RoundFinalize finalize;
};

template <bool kDeviceRound>
SP1_FN void fix_and_sum_circuit_layer(constant GkrRoundFixAndSumCircuitLayerParams& p,
    threadgroup ext* shared, sp1::launch_ctx ctx, threadgroup uint* gkr_fin_last,
    sp1::fault fault) {
    const uint3 threadIdx = ctx.threadIdx;
    const uint3 blockIdx = ctx.blockIdx;
    const uint3 blockDim = ctx.blockDim;
    const uint3 gridDim = ctx.gridDim;
    const GkrJaggedLayer in = p.input;
    const GkrJaggedLayer out = p.output;
    const ext alpha = p.alphaDev != nullptr ? p.alphaDev[0] : p.alpha;
    const ext lambda = p.lambda;
    const ulong count = in.denseData.height >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc = zero_result();
    // @sp1-loop: grid-stride over input pairs; three by-value accumulators, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const ulong firstIdx = i << 1;
        CircuitValues cv1;
        fix_last_variable_unchecked_with_values(in, out, firstIdx, alpha, cv1);
        const ulong secondIdx = firstIdx + 1;
        CircuitValues cv2;
        const ulong restrictedIndex =
            fix_last_variable_two_padding_with_values(in, out, secondIdx, alpha, cv2);
        const ulong outputIndex = restrictedIndex >> 1;

        const ulong colIdx = out.colIndex[outputIndex];
        const ulong startIdx = out.startIndices[colIdx];
        accumulate(acc, sum_as_poly_circuit_layer_from_values(cv1, cv2, colIdx, startIdx,
                                                              outputIndex, p.eqRow,
                                                              p.eqInteraction, lambda));
    }

    store_block_sums(p.univariate_result, ctx.rank, blockDim.x * blockDim.y * blockDim.z,
                     blockIdx.x, gridDim.x, acc, shared);
    finish_round<kDeviceRound>(p.univariate_result, p.alphaDev, p.finalize, gkr_fin_last,
                               ctx.rank, ctx.lane, ctx.simd_width, gridDim.x, fault);
}

// @sp1-kernel logup_gkr_fix_and_sum_circuit_layer args=ptr,bytes:32:8,bytes:32:8,ext,ptr,ptr,ptr,ext,bytes:64:8:ptrs simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_and_sum_circuit_layer(
    constant GkrRoundFixAndSumCircuitLayerParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    SP1_EXTERN_SHARED(ext, shared);
    fix_and_sum_circuit_layer<false>(p, shared, SP1_LAUNCH_CTX, nullptr, SP1_FAULT);
}

// The device-round variant (not a getter: sys/src/metal/gkr_device_rounds.rs launches it).
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_and_sum_circuit_layer_device_round(
    constant GkrRoundFixAndSumCircuitLayerParams& p [[buffer(0)]], SP1_FAULT_ARG, SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    GKR_FINALIZE_SHARED;
    SP1_EXTERN_SHARED(ext, shared);
    fix_and_sum_circuit_layer<true>(p, shared, SP1_LAUNCH_CTX, gkr_fin_last, SP1_FAULT);
}

// fixAndSumLastCircuitLayer(ext_t* univariate_result, const JaggedGkrLayer inputJaggedMle,
//     ext_t alpha, ext_t* alphaDev, ext_t* output, const ext_t* eqInteraction, const ext_t lambda,
//     const GkrRoundFinalize finalize): the last circuit layer, folded into an interactions layer.
// Every other input pair is padding: thread i folds pairs (8i, 8i + 1) and (8i + 4, 8i + 5) into
// output entries 2i and 2i + 1, then reads them back for the sum (its own writes).
struct GkrRoundFixAndSumLastCircuitLayerParams {
    device ext* univariate_result;
    GkrLayer input;
    ext alpha;
    device ext* alphaDev;
    device ext* output;
    const device ext* eqInteraction;
    ext lambda;
    RoundFinalize finalize;
};

template <bool kDeviceRound>
SP1_FN void fix_and_sum_last_circuit_layer(constant GkrRoundFixAndSumLastCircuitLayerParams& p,
    threadgroup ext* shared, sp1::launch_ctx ctx, threadgroup uint* gkr_fin_last,
    sp1::fault fault) {
    const uint3 threadIdx = ctx.threadIdx;
    const uint3 blockIdx = ctx.blockIdx;
    const uint3 blockDim = ctx.blockDim;
    const uint3 gridDim = ctx.gridDim;
    const ext alpha = p.alphaDev != nullptr ? p.alphaDev[0] : p.alpha;
    const ext lambda = p.lambda;
    const ulong height = p.input.height >> 1;
    const device ext* layer = p.input.layer;
    device ext* output = p.output;
    const ulong outputHeight = (height + 1) >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc = zero_result();
    // @sp1-loop: grid-stride over output pairs; three by-value accumulators, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < outputHeight; i += stride) {
        ulong zeroIdx = i << 3;
        ulong oneIdx = (i << 3) + 1;
        CircuitValues zero = load_values(layer, zeroIdx, height * 2);
        CircuitValues one = load_values(layer, oneIdx, height * 2);
        CircuitValues v = fix_last_variable(zero, one, alpha);
        ulong outputIndex = i << 1;
        output[outputIndex] = v.numeratorZero;
        output[height + outputIndex] = v.numeratorOne;
        output[2 * height + outputIndex] = v.denominatorZero;
        output[3 * height + outputIndex] = v.denominatorOne;

        zeroIdx = (i << 3) + 4;
        oneIdx = (i << 3) + 5;
        // The second pair may be past the layer; sum_as_poly pads it then.
        if (oneIdx < (height << 2)) {
            zero = load_values(layer, zeroIdx, height * 2);
            one = load_values(layer, oneIdx, height * 2);
            v = fix_last_variable(zero, one, alpha);
            outputIndex = (i << 1) + 1;
            output[outputIndex] = v.numeratorZero;
            output[height + outputIndex] = v.numeratorOne;
            output[2 * height + outputIndex] = v.denominatorZero;
            output[3 * height + outputIndex] = v.denominatorOne;
        }

        accumulate(acc, sum_as_poly_interaction_layer_inner(output, p.eqInteraction, lambda,
                                                            height, i));
    }

    store_block_sums(p.univariate_result, ctx.rank, blockDim.x * blockDim.y * blockDim.z,
                     blockIdx.x, gridDim.x, acc, shared);
    finish_round<kDeviceRound>(p.univariate_result, p.alphaDev, p.finalize, gkr_fin_last,
                               ctx.rank, ctx.lane, ctx.simd_width, gridDim.x, fault);
}

// @sp1-kernel logup_gkr_fix_and_sum_last_circuit_layer args=ptr,bytes:16:8,ext,ptr,ptr,ptr,ext,bytes:64:8:ptrs simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_and_sum_last_circuit_layer(
    constant GkrRoundFixAndSumLastCircuitLayerParams& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    SP1_EXTERN_SHARED(ext, shared);
    fix_and_sum_last_circuit_layer<false>(p, shared, SP1_LAUNCH_CTX, nullptr, SP1_FAULT);
}

// The device-round variant (not a getter: sys/src/metal/gkr_device_rounds.rs launches it).
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_and_sum_last_circuit_layer_device_round(
    constant GkrRoundFixAndSumLastCircuitLayerParams& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    GKR_FINALIZE_SHARED;
    SP1_EXTERN_SHARED(ext, shared);
    fix_and_sum_last_circuit_layer<true>(p, shared, SP1_LAUNCH_CTX, gkr_fin_last, SP1_FAULT);
}

// fixAndSumInteractionsLayer(ext_t* univariate_result, const ext_t* input, ext_t* output,
//     ext_t alpha, ext_t* alphaDev, size_t height, size_t outputHeight,
//     const ext_t* eqInteraction, const ext_t lambda, const GkrRoundFinalize finalize)
struct GkrRoundFixAndSumInteractionsLayerParams {
    device ext* univariate_result;
    const device ext* input;
    device ext* output;
    ext alpha;
    device ext* alphaDev;
    ulong height;
    ulong outputHeight;
    const device ext* eqInteraction;
    ext lambda;
    RoundFinalize finalize;
};

template <bool kDeviceRound>
SP1_FN void fix_and_sum_interactions_layer(constant GkrRoundFixAndSumInteractionsLayerParams& p,
    threadgroup ext* shared, sp1::launch_ctx ctx, threadgroup uint* gkr_fin_last,
    sp1::fault fault) {
    const uint3 threadIdx = ctx.threadIdx;
    const uint3 blockIdx = ctx.blockIdx;
    const uint3 blockDim = ctx.blockDim;
    const uint3 gridDim = ctx.gridDim;
    const ext alpha = p.alphaDev != nullptr ? p.alphaDev[0] : p.alpha;
    const ext lambda = p.lambda;
    const ulong height = p.height;
    const ulong outputHeight = p.outputHeight;
    const ulong halfOutputHeight = (outputHeight + 1) >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc = zero_result();
    // @sp1-loop: grid-stride over output pairs; three by-value accumulators, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < halfOutputHeight;
         i += stride) {
        const ulong firstIdx = i << 1;
        const ulong secondIdx = (i << 1) + 1;
        const CircuitValues cv1 = fix_last_variable_interactions_layer_inner_with_values(
            p.input, p.output, alpha, height, outputHeight, firstIdx);
        CircuitValues cv2;
        if (secondIdx < outputHeight) {
            cv2 = fix_last_variable_interactions_layer_inner_with_values(
                p.input, p.output, alpha, height, outputHeight, secondIdx);
        } else {
            cv2 = padding_values();
        }
        accumulate(acc, sum_as_poly_interaction_layer_from_values(cv1, cv2, p.eqInteraction,
                                                                  lambda, i));
    }

    store_block_sums(p.univariate_result, ctx.rank, blockDim.x * blockDim.y * blockDim.z,
                     blockIdx.x, gridDim.x, acc, shared);
    finish_round<kDeviceRound>(p.univariate_result, p.alphaDev, p.finalize, gkr_fin_last,
                               ctx.rank, ctx.lane, ctx.simd_width, gridDim.x, fault);
}

// @sp1-kernel logup_gkr_fix_and_sum_interactions_layer args=ptr,ptr,ptr,ext,ptr,u64,u64,ptr,ext,bytes:64:8:ptrs simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_and_sum_interactions_layer(
    constant GkrRoundFixAndSumInteractionsLayerParams& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    SP1_EXTERN_SHARED(ext, shared);
    fix_and_sum_interactions_layer<false>(p, shared, SP1_LAUNCH_CTX, nullptr, SP1_FAULT);
}

// The device-round variant (not a getter: sys/src/metal/gkr_device_rounds.rs launches it).
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_and_sum_interactions_layer_device_round(
    constant GkrRoundFixAndSumInteractionsLayerParams& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    GKR_FINALIZE_SHARED;
    SP1_EXTERN_SHARED(ext, shared);
    fix_and_sum_interactions_layer<true>(p, shared, SP1_LAUNCH_CTX, gkr_fin_last, SP1_FAULT);
}

// ---------------------------------------------------------------------------------------------
// The interactions-layer rounds of a device-round sumcheck in one threadgroup (O5; Metal only)
// ---------------------------------------------------------------------------------------------

// logup_gkr_interactions_rounds: the last `rounds` device rounds of a LogUp-GKR sumcheck whose
// polynomial is already an interactions layer, then the last fix, in ONE threadgroup. It does what
// the host otherwise queues as 2 rounds + 2 launches (logup_gkr/src/sumcheck.rs
// materialized_rounds_on_device, fix_last_variable_materialized_round), in the same order on the
// same values: per round r, the eq table of the interactions fixed at the round's challenge
// (mle_fix_last_variable_..._constant_padding with padding 0, mle.metal), the fused fix-and-sum
// of the interactions layer (fix_and_sum_interactions_layer above, reading that eq table), the
// block's three sums, and the round's finalize (finalize_round_warp, by SIMD-group 0, which writes
// the next challenge to alphas[r + 1]); after the rounds, the layer fixed at alphas[rounds]
// (logup_gkr_fix_last_variable_interactions_layer). Interactions layers are small (one value per
// interaction column), so their rounds were dispatches of a few hundred threads whose cost was
// the dispatch and the finalize's cold code (~50 us each on an M5 Max); here the code stays hot
// across the rounds and there is one dispatch per layer.
//
// Ordering is inside the threadgroup only: threadgroup_barrier(mem_device | mem_threadgroup)
// between the phases (eq table -> fix-and-sum -> sums -> finalize -> next round), which orders
// the device-memory writes of the threadgroup's threads for its other threads (MSL). No other
// threadgroup exists (gridDim.x must be 1, FAULT_SHAPE otherwise), no atomic, no spin.
// Every value is the same field element as the per-round kernels compute (the same helpers, exact
// field arithmetic), and every stored word is canonical, so the outputs are the same words.
//
// Buffers: `layers` holds two layers of 4 * ceil(height / 2) values (round r writes half r & 1);
// `eqs` two eq tables of ceil(eqHeight / 2); `partials` the 3 sums; `output` the final layer
// (4 x the last height). `finalize` is round 0's: round r uses consts + GKR_ROUND_CONSTANTS * r and
// coefficients + 4 r (sumcheck.rs DeviceRoundsLayout), the state and the challenger as they are;
// the counter is not used. `alphas[0]` is round 0's challenge.
constant ulong GKR_ROUND_CONSTANTS = 7;

struct GkrInteractionsRoundsParams {
    const device ext* input;
    device ext* layers;
    device ext* output;
    const device ext* eq;
    device ext* eqs;
    device ext* partials;
    device ext* alphas;
    ulong height;
    ulong eqHeight;
    ulong rounds;
    ext lambda;
    RoundFinalize finalize;
};

// @sp1-kernel logup_gkr_interactions_rounds args=ptr,ptr,ptr,ptr,ptr,ptr,ptr,u64,u64,u64,ext,bytes:64:8:ptrs simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_interactions_rounds(constant GkrInteractionsRoundsParams& p [[buffer(0)]],
                                          SP1_FAULT_ARG, SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    SP1_EXTERN_SHARED(ext, shared);
    const sp1::launch_ctx ctx = SP1_LAUNCH_CTX;
    const sp1::fault fault = SP1_FAULT;
    // Uniform per launch: every thread returns or none does.
    if (!fault.check(ctx.gridDim.x == 1 && ctx.gridDim.y == 1 && ctx.gridDim.z == 1 &&
                         ctx.blockDim.y == 1 && ctx.blockDim.z == 1,
                     sp1::FAULT_SHAPE) ||
        !sp1::require_simd32(fault, ctx.simd_width)) {
        return;
    }
    const uint rank = ctx.rank;
    const uint threads = ctx.blockDim.x;
    const ext lambda = p.lambda;
    const ulong layerHalf = 4 * ((p.height + 1) >> 1);
    const ulong eqHalf = (p.eqHeight + 1) >> 1;
    const device ext* layer = p.input;
    ulong height = p.height;
    const device ext* eq = p.eq;
    ulong eqHeight = p.eqHeight;
    // @sp1-loop: one iteration per sumcheck round; every thread runs every iteration (uniform trip count) and reaches each barrier; by-value field values, no private array
    for (ulong r = 0; r < p.rounds; r++) {
        const ext alpha = p.alphas[r];

        // The eq table fixed at alpha (fix_last_variable_rows, padding 0).
        const ulong eqOut = (eqHeight + 1) >> 1;
        device ext* eqNext = p.eqs + (r & 1) * eqHalf;
        // @sp1-loop: threadgroup-stride over the outputs; by-value field values
        for (ulong i = rank; i < eqOut; i += threads) {
            const ext zeroValue = eq[i << 1];
            const ext oneValue =
                ((eqHeight & 1) != 0 && i == eqOut - 1) ? ext::zero() : eq[(i << 1) + 1];
            eqNext[i] = alpha.interpolateLinear(oneValue, zeroValue);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);

        // The fused fix-and-sum (fix_and_sum_interactions_layer, one threadgroup).
        const ulong outputHeight = (height + 1) >> 1;
        const ulong halfOutputHeight = (outputHeight + 1) >> 1;
        device ext* out = p.layers + (r & 1) * layerHalf;
        SumAsPolyResult acc = zero_result();
        // @sp1-loop: threadgroup-stride over output pairs; three by-value accumulators, no private array
        for (ulong i = rank; i < halfOutputHeight; i += threads) {
            const ulong firstIdx = i << 1;
            const ulong secondIdx = (i << 1) + 1;
            const CircuitValues cv1 = fix_last_variable_interactions_layer_inner_with_values(
                layer, out, alpha, height, outputHeight, firstIdx);
            CircuitValues cv2;
            if (secondIdx < outputHeight) {
                cv2 = fix_last_variable_interactions_layer_inner_with_values(
                    layer, out, alpha, height, outputHeight, secondIdx);
            } else {
                cv2 = padding_values();
            }
            accumulate(acc,
                       sum_as_poly_interaction_layer_from_values(cv1, cv2, eqNext, lambda, i));
        }
        store_block_sums(p.partials, rank, threads, 0, 1, acc, shared);
        metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);

        // The round's finalize: coefficients, the challenger, alphas[r + 1], the state.
        if (rank < 32u) {
            RoundFinalize f = p.finalize;
            f.consts = p.finalize.consts + GKR_ROUND_CONSTANTS * r;
            f.coefficients = p.finalize.coefficients + 4 * r;
            finalize_round_warp(p.partials, 1, p.alphas + r, f, ctx.lane);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup);

        layer = out;
        height = outputHeight;
        eq = eqNext;
        eqHeight = eqOut;
    }

    // The last fix, at the last challenge.
    const ext alpha = p.alphas[p.rounds];
    const ulong outputHeight = (height + 1) >> 1;
    // @sp1-loop: threadgroup-stride over the outputs; by-value field values, no private array
    for (ulong i = rank; i < outputHeight; i += threads) {
        fix_last_variable_interactions_layer_inner(layer, p.output, alpha, height, outputHeight,
                                                   i);
    }
}

// ---------------------------------------------------------------------------------------------
// Two-round lookahead (lookahead.cu)
// ---------------------------------------------------------------------------------------------

// logupGkrTwoRoundSumLayer<DenseData>(ext_t* result, const JaggedMle<DenseData> inputJaggedMle,
//     const ext_t* eqRow, const ext_t* eqInteraction, const ext_t lambda)
//
// One pass over QUADS (elements 4q .. 4q + 3 of one column) accumulating the two-round grid
// h(X, Y) on {0, 1, 1/2}^2 without h(1, 1), in the kernel's order: h(0,0), h(0,1), h(0,1/2),
// h(1,0), h(1,1/2), h(1/2,0), h(1/2,1), h(1/2,1/2) (midpoints unscaled), then the eq masses of the
// rows at Y = 0 and Y = 1. result[k * gridDim + blockIdx] is block blockIdx's sum of slot k.
template <typename J>
struct GkrRoundTwoRoundSumParams {
    device ext* result;
    J input;
    const device ext* eqRow;
    const device ext* eqInteraction;
    ext lambda;
};

// CUDA: __launch_bounds__(256).
template <typename J>
SP1_LAUNCH_BOUNDS(256) kernel void logup_gkr_two_round_sum_layer(
    constant GkrRoundTwoRoundSumParams<J>& p [[buffer(0)]], SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const J in = p.input;
    const ext lambda = p.lambda;
    const ulong quads = in.denseData.height >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    ext a0 = ext::zero(), a1 = ext::zero(), a2 = ext::zero(), a3 = ext::zero(),
        a4 = ext::zero(), a5 = ext::zero(), a6 = ext::zero(), a7 = ext::zero(),
        a8 = ext::zero(), a9 = ext::zero();
    // @sp1-loop: grid-stride over quads; ten named by-value accumulators, no private array
    for (ulong q = ulong(blockIdx.x) * blockDim.x + threadIdx.x; q < quads; q += stride) {
        const ulong pairIdx = q << 1;
        const ulong colIdx = in.colIndex[pairIdx];
        const ulong startIdx = in.startIndices[colIdx];
        const ulong quadRow = (pairIdx - startIdx) >> 1;

        const ext eqInteractionValue = p.eqInteraction[colIdx];
        const ext e00 = p.eqRow[quadRow << 2] * eqInteractionValue;
        const ext e01 = p.eqRow[(quadRow << 2) + 1] * eqInteractionValue;
        const ext e10 = p.eqRow[(quadRow << 2) + 2] * eqInteractionValue;
        const ext e11 = p.eqRow[(quadRow << 2) + 3] * eqInteractionValue;

        const auto v00 = load_layer_values(in.denseData, q << 2);
        const auto v01 = load_layer_values(in.denseData, (q << 2) + 1);
        const auto v10 = load_layer_values(in.denseData, (q << 2) + 2);
        const auto v11 = load_layer_values(in.denseData, (q << 2) + 3);

        a0 += sum_as_poly(v00, lambda, e00);
        a1 += sum_as_poly(v01, lambda, e01);
        a2 += sum_as_poly(add_values(v00, v01), lambda, e00 + e01);
        a3 += sum_as_poly(v10, lambda, e10);
        a4 += sum_as_poly(add_values(v10, v11), lambda, e10 + e11);
        a5 += sum_as_poly(add_values(v00, v10), lambda, e00 + e10);
        a6 += sum_as_poly(add_values(v01, v11), lambda, e01 + e11);
        a7 += sum_as_poly(add_values(add_values(v00, v01), add_values(v10, v11)), lambda,
                          e00 + e01 + e10 + e11);
        a8 += e00 + e10;
        a9 += e01 + e11;
    }

    SP1_EXTERN_SHARED(ext, shared);
    const uint rank = sp1_thread_rank;
    const uint bs = blockDim.x * blockDim.y * blockDim.z;
    const ulong g = gridDim.x;
    const ulong b = blockIdx.x;
    // CUDA's unrolled loop over the ten slots, written out (no private array).
    const ext s0 = block_reduce_add(rank, bs, a0, shared);
    const ext s1 = block_reduce_add(rank, bs, a1, shared);
    const ext s2 = block_reduce_add(rank, bs, a2, shared);
    const ext s3 = block_reduce_add(rank, bs, a3, shared);
    const ext s4 = block_reduce_add(rank, bs, a4, shared);
    const ext s5 = block_reduce_add(rank, bs, a5, shared);
    const ext s6 = block_reduce_add(rank, bs, a6, shared);
    const ext s7 = block_reduce_add(rank, bs, a7, shared);
    const ext s8 = block_reduce_add(rank, bs, a8, shared);
    const ext s9 = block_reduce_add(rank, bs, a9, shared);
    if (rank == 0) {
        p.result[b] = s0;
        p.result[g + b] = s1;
        p.result[2 * g + b] = s2;
        p.result[3 * g + b] = s3;
        p.result[4 * g + b] = s4;
        p.result[5 * g + b] = s5;
        p.result[6 * g + b] = s6;
        p.result[7 * g + b] = s7;
        p.result[8 * g + b] = s8;
        p.result[9 * g + b] = s9;
    }
}

// @sp1-kernel logup_gkr_two_round_sum_circuit_layer args=ptr,bytes:32:8,ptr,ptr,ext simd32
template [[host_name("logup_gkr_two_round_sum_circuit_layer")]] kernel void
logup_gkr_two_round_sum_layer<GkrJaggedLayer>(
    constant GkrRoundTwoRoundSumParams<GkrJaggedLayer>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel logup_gkr_two_round_sum_first_layer args=ptr,bytes:40:8,ptr,ptr,ext simd32
template [[host_name("logup_gkr_two_round_sum_first_layer")]] kernel void
logup_gkr_two_round_sum_layer<GkrJaggedFirstLayer>(
    constant GkrRoundTwoRoundSumParams<GkrJaggedFirstLayer>& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS);

// logupGkrTwoRoundFixAndSumLayer<DenseData>(ext_t* univariate_result,
//     const JaggedMle<DenseData> inputJaggedMle, JaggedMle<JaggedGkrLayer> outputJaggedMle,
//     ext_t alpha1, ext_t alpha2, const ext_t* eqRow, const ext_t* eqInteraction,
//     const ext_t lambda)
//
// Folds both challenges of a quad in one pass into the next circuit layer (a quarter of the input
// height; the metadata advanced two folds) and accumulates the third round's sums from the folded
// values. The thread of the even quad of an output pair folds both quads of the pair (odd-quad
// threads skip), so the round-3 sums never read another thread's output. The column's last active
// thread writes the trailing pads and the colIndex entries they complete.
//
// CUDA traps when a column has an odd pair height (the quad enumeration would mix columns); here
// the thread raises FAULT_TRAP and skips the quad, and the launch fails at the next sync.
template <typename J>
struct GkrRoundTwoRoundFixAndSumParams {
    device ext* univariate_result;
    J input;
    GkrJaggedLayer output;
    ext alpha1;
    ext alpha2;
    const device ext* eqRow;
    const device ext* eqInteraction;
    ext lambda;
};

template <typename J>
SP1_LAUNCH_BOUNDS(1024) kernel void logup_gkr_two_round_fix_and_sum_layer(
    constant GkrRoundTwoRoundFixAndSumParams<J>& p [[buffer(0)]], SP1_FAULT_ARG, SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    const J in = p.input;
    const GkrJaggedLayer out = p.output;
    const ext alpha1 = p.alpha1;
    const ext alpha2 = p.alpha2;
    const ext lambda = p.lambda;
    const ulong quads = in.denseData.height >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    const sp1::fault fault = SP1_FAULT;

    SumAsPolyResult acc = zero_result();
    // @sp1-loop: grid-stride over quads; three by-value accumulators, no private array
    for (ulong q = ulong(blockIdx.x) * blockDim.x + threadIdx.x; q < quads; q += stride) {
        const ulong pairIdx = q << 1;
        const ulong colIdx = in.colIndex[pairIdx];
        const ulong startIdx = in.startIndices[colIdx];
        const ulong interactionHeight = ulong(in.startIndices[colIdx + 1]) - startIdx;

        if ((interactionHeight & 1) != 0) {
            SP1_TRAP(fault);
            continue;
        }

        const ulong quadRow = (pairIdx - startIdx) >> 1;
        if ((quadRow & 1) != 0) {
            continue;
        }

        const ulong realQuads = interactionHeight >> 1;
        const ulong outStartElems = ulong(out.startIndices[colIdx]) << 1;
        const ulong restrictedIndex = outStartElems + quadRow;

        const CircuitValues valuesZero = two_round_fold_quad(in.denseData, q << 2, alpha1, alpha2);
        store_values(out.denseData.layer, restrictedIndex, out.denseData.height, valuesZero);

        CircuitValues valuesOne;
        if (quadRow + 1 < realQuads) {
            valuesOne = two_round_fold_quad(in.denseData, (q + 1) << 2, alpha1, alpha2);
            store_values(out.denseData.layer, restrictedIndex + 1, out.denseData.height,
                         valuesOne);
            out.colIndex[restrictedIndex >> 1] = uint(colIdx);
        } else {
            // The two-round fold over the intermediate layer's pads is the padding value; the
            // tail below materializes it.
            valuesOne = padding_values();
        }

        if (quadRow + 2 >= realQuads) {
            const ulong hp1 = ((interactionHeight + 3) >> 2) << 1;
            const ulong hp2 = ((hp1 + 3) >> 2) << 1;
            const ulong totalElems = hp2 << 1;
            // The column's zero tail: at most a few elements.
            // @sp1-loop: stores of the padding value only, no private array
            for (ulong t = realQuads; t < totalElems; t++) {
                dense_pad(out.denseData, outStartElems + t);
                if (((outStartElems + t) & 1) != 0) {
                    out.colIndex[(outStartElems + t) >> 1] = uint(colIdx);
                }
            }
        }

        // Round-3 sums from the folded output pair: the output row of valuesZero is quadRow
        // (even), so the twice-folded eq row is read at (quadRow, quadRow + 1).
        const ext eqInteractionValue = p.eqInteraction[colIdx];
        const ext eqValueZero = p.eqRow[quadRow] * eqInteractionValue;
        const ext eqValueOne = p.eqRow[quadRow + 1] * eqInteractionValue;
        const ext eqValueHalf = eqValueZero + eqValueOne;
        acc.eqSum += eqValueHalf;
        acc.evalZero += sum_as_poly(valuesZero, lambda, eqValueZero);
        acc.evalHalf += sum_as_poly(add_values(valuesZero, valuesOne), lambda, eqValueHalf);
    }

    SP1_EXTERN_SHARED(ext, shared);
    store_block_sums(p.univariate_result, sp1_thread_rank, blockDim.x * blockDim.y * blockDim.z,
                     blockIdx.x, gridDim.x, acc, shared);
}

// CUDA: no launch bounds (the 1024 default, as I2a).
// @sp1-kernel logup_gkr_two_round_fix_and_sum_circuit_layer args=ptr,bytes:32:8,bytes:32:8,ext,ext,ptr,ptr,ext simd32
template [[host_name("logup_gkr_two_round_fix_and_sum_circuit_layer")]]
kernel void logup_gkr_two_round_fix_and_sum_layer<GkrJaggedLayer>(
    constant GkrRoundTwoRoundFixAndSumParams<GkrJaggedLayer>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
// @sp1-kernel logup_gkr_two_round_fix_and_sum_first_layer args=ptr,bytes:40:8,bytes:32:8,ext,ext,ptr,ptr,ext simd32
template [[host_name("logup_gkr_two_round_fix_and_sum_first_layer")]]
kernel void logup_gkr_two_round_fix_and_sum_layer<GkrJaggedFirstLayer>(
    constant GkrRoundTwoRoundFixAndSumParams<GkrJaggedFirstLayer>& p [[buffer(0)]], SP1_FAULT_ARG,
    SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS);
