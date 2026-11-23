// LogUp-GKR layer types and helpers of the Metal backend (docs/metal-port/PLAN.md section 6, W2
// rows I2a and I2b). Owner: I2a; I2b's round kernels include it too.
//
// Ported from:
// - `sys/include/logup_gkr/round.cuh:14-169`        CircuitValues, JaggedGkrLayer;
// - `sys/include/logup_gkr/round.cuh:244-291`       sumAsPolyCircuitLayerInner (SumAsPolyResult);
// - `sys/include/logup_gkr/round.cuh:330-421`       fixLastVariableInteractionsLayerInner,
//                                                    sumAsPolyInteractionLayerInner;
// - `sys/include/logup_gkr/first_layer.cuh:9-176`   FirstLayerCircuitValues, JaggedFirstGkrLayer;
// - `sys/include/logup_gkr/execution.cuh:11-44`     circuitTransitionTwoPadding;
// - `sys/include/tracegen/jagged_tracegen/jagged.cuh:23-130` the JaggedMle members the GKR
//   kernels use (fixLastVariableUnchecked, fixLastVariableTwoPadding);
// - `sys/include/sum_and_reduce/reduce.cuh:19-65`   partialBlockReduce (the SIMD-group step written
//   out as an xor butterfly, as K1's reduce.metal does; see gkr::block_reduce_add).
//
// Layout. The by-value structs below are the `#[repr(C)]` raw structs the Rust callers pass
// (`logup_gkr/src/layer.rs` JaggedGkrLayerRaw / JaggedFirstGkrLayerRaw, `utils/src/jagged.rs`
// JaggedMleRaw): device pointers are 8-byte `gpuAddress`es, `size_t` is `ulong`. The
// static_asserts pin the sizes the kernel table's `bytes:<size>:8` annotations use.
//
// Indices are 64-bit (CUDA's size_t). Elements are read and written with `p[i]` on a `ulong` index
// instead of the field headers' `load(p, uint i)` / `store`, which take a 32-bit index.
//
// Every function is SP1_FN (always_inline, internal linkage; PLAN 4.4, R17b).
#pragma once

#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"

namespace gkr {

using felt = kb31_t;
using ext = kb31_extension_t;

// ---------------------------------------------------------------------------------------------
// Layer structs (the Rust raw structs)
// ---------------------------------------------------------------------------------------------

/// JaggedGkrLayer (round.cuh:105-169, layer.rs JaggedGkrLayerRaw): numerator_0 || numerator_1 ||
/// denominator_0 || denominator_1, each 2 * height elements.
struct GkrLayer {
    device ext* layer;
    ulong height;
};
static_assert(sizeof(GkrLayer) == 16, "JaggedGkrLayerRaw");

/// JaggedFirstGkrLayer (first_layer.cuh:107-176, layer.rs JaggedFirstGkrLayerRaw): numerator_0 ||
/// numerator_1 in KoalaBear, denominator_0 || denominator_1 in the extension.
struct GkrFirstLayer {
    device felt* numeratorValues;
    device ext* denominatorValues;
    ulong height;
};
static_assert(sizeof(GkrFirstLayer) == 24, "JaggedFirstGkrLayerRaw");

/// JaggedMle<JaggedGkrLayer> (jagged.cuh:23-33, jagged.rs JaggedMleRaw).
struct GkrJaggedLayer {
    device uint* colIndex;
    device uint* startIndices;
    GkrLayer denseData;
};
static_assert(sizeof(GkrJaggedLayer) == 32, "JaggedMleRaw<JaggedGkrLayer>");

/// JaggedMle<JaggedFirstGkrLayer>.
struct GkrJaggedFirstLayer {
    device uint* colIndex;
    device uint* startIndices;
    GkrFirstLayer denseData;
};
static_assert(sizeof(GkrJaggedFirstLayer) == 40, "JaggedMleRaw<JaggedFirstGkrLayer>");

// ---------------------------------------------------------------------------------------------
// Circuit values (round.cuh:14-102, first_layer.cuh:9-104)
// ---------------------------------------------------------------------------------------------

struct CircuitValues {
    ext numeratorZero;
    ext numeratorOne;
    ext denominatorZero;
    ext denominatorOne;
};

struct FirstLayerCircuitValues {
    felt numeratorZero;
    felt numeratorOne;
    ext denominatorZero;
    ext denominatorOne;
};

struct SumAsPolyResult {
    ext evalZero;
    ext evalHalf;
    ext eqSum;
};

/// CircuitValues::load (round.cuh:22-39): layer[i], layer[2h + i], layer[4h + i], layer[6h + i].
SP1_FN CircuitValues load_values(const device ext* layer, ulong i, ulong height) {
    CircuitValues v;
    v.numeratorZero = layer[i];
    v.numeratorOne = layer[2 * height + i];
    v.denominatorZero = layer[4 * height + i];
    v.denominatorOne = layer[6 * height + i];
    return v;
}

/// CircuitValues::store (round.cuh:84-94).
SP1_FN void store_values(device ext* layer, ulong i, ulong height, CircuitValues v) {
    layer[i] = v.numeratorZero;
    layer[2 * height + i] = v.numeratorOne;
    layer[4 * height + i] = v.denominatorZero;
    layer[6 * height + i] = v.denominatorOne;
}

/// CircuitValues::paddingValues (round.cuh:61-68): numerators 0, denominators 1.
SP1_FN CircuitValues padding_values() {
    CircuitValues v;
    v.numeratorZero = ext::zero();
    v.numeratorOne = ext::zero();
    v.denominatorZero = ext::one();
    v.denominatorOne = ext::one();
    return v;
}

/// CircuitValues::fix_last_variable (round.cuh:70-82).
SP1_FN CircuitValues fix_last_variable(CircuitValues zeroValues, CircuitValues oneValues,
                                       ext alpha) {
    CircuitValues v;
    v.numeratorZero = alpha.interpolateLinear(oneValues.numeratorZero, zeroValues.numeratorZero);
    v.numeratorOne = alpha.interpolateLinear(oneValues.numeratorOne, zeroValues.numeratorOne);
    v.denominatorZero =
        alpha.interpolateLinear(oneValues.denominatorZero, zeroValues.denominatorZero);
    v.denominatorOne = alpha.interpolateLinear(oneValues.denominatorOne, zeroValues.denominatorOne);
    return v;
}

/// CircuitValues::sumAsPoly (round.cuh:97-101).
SP1_FN ext sum_as_poly(CircuitValues v, ext lambda, ext eqValue) {
    const ext numerator = v.numeratorZero * v.denominatorOne + v.numeratorOne * v.denominatorZero;
    const ext denominator = v.denominatorZero * v.denominatorOne;
    return eqValue * (numerator * lambda + denominator);
}

/// FirstLayerCircuitValues::load (first_layer.cuh:18-34): numerator[i], numerator[i + 2h],
/// denominator[i], denominator[i + 2h].
SP1_FN FirstLayerCircuitValues load_first_values(const device felt* numeratorValues,
                                                 const device ext* denominatorValues, ulong i,
                                                 ulong height) {
    FirstLayerCircuitValues v;
    v.numeratorZero = numeratorValues[i];
    v.numeratorOne = numeratorValues[i + 2 * height];
    v.denominatorZero = denominatorValues[i];
    v.denominatorOne = denominatorValues[i + 2 * height];
    return v;
}

/// FirstLayerCircuitValues::store (first_layer.cuh:82-89).
SP1_FN void store_first_values(device felt* numeratorValues, device ext* denominatorValues,
                               ulong i, ulong height, FirstLayerCircuitValues v) {
    numeratorValues[i] = v.numeratorZero;
    numeratorValues[i + 2 * height] = v.numeratorOne;
    denominatorValues[i] = v.denominatorZero;
    denominatorValues[i + 2 * height] = v.denominatorOne;
}

/// FirstLayerCircuitValues::paddingValues (first_layer.cuh:54-61).
SP1_FN FirstLayerCircuitValues first_padding_values() {
    FirstLayerCircuitValues v;
    v.numeratorZero = felt::zero();
    v.numeratorOne = felt::zero();
    v.denominatorZero = ext::one();
    v.denominatorOne = ext::one();
    return v;
}

/// FirstLayerCircuitValues::fix_last_variable (first_layer.cuh:63-79): base-field numerators are
/// interpolated into the extension.
SP1_FN CircuitValues fix_last_variable(FirstLayerCircuitValues zeroValues,
                                       FirstLayerCircuitValues oneValues, ext alpha) {
    CircuitValues v;
    v.numeratorZero = alpha.interpolateLinear(oneValues.numeratorZero, zeroValues.numeratorZero);
    v.numeratorOne = alpha.interpolateLinear(oneValues.numeratorOne, zeroValues.numeratorOne);
    v.denominatorZero =
        alpha.interpolateLinear(oneValues.denominatorZero, zeroValues.denominatorZero);
    v.denominatorOne = alpha.interpolateLinear(oneValues.denominatorOne, zeroValues.denominatorOne);
    return v;
}

/// FirstLayerCircuitValues::sumAsPoly (first_layer.cuh:92-96).
SP1_FN ext sum_as_poly(FirstLayerCircuitValues v, ext lambda, ext eqValue) {
    const ext numerator = v.numeratorZero * v.denominatorOne + v.numeratorOne * v.denominatorZero;
    const ext denominator = v.denominatorZero * v.denominatorOne;
    return eqValue * (numerator * lambda + denominator);
}

// ---------------------------------------------------------------------------------------------
// Dense-data operations (the JaggedGkrLayer / JaggedFirstGkrLayer members)
// ---------------------------------------------------------------------------------------------

/// JaggedGkrLayer::fixLastVariable (round.cuh:116-128).
SP1_FN void dense_fix_last_variable(GkrLayer in, GkrLayer out, ulong restrictedIdx, ulong zeroIdx,
                                    ulong oneIdx, ext alpha) {
    const CircuitValues zero = load_values(in.layer, zeroIdx, in.height);
    const CircuitValues one = load_values(in.layer, oneIdx, in.height);
    store_values(out.layer, restrictedIdx, out.height, fix_last_variable(zero, one, alpha));
}

/// JaggedFirstGkrLayer::fixLastVariable (first_layer.cuh:118-132).
SP1_FN void dense_fix_last_variable(GkrFirstLayer in, GkrLayer out, ulong restrictedIdx,
                                    ulong zeroIdx, ulong oneIdx, ext alpha) {
    const FirstLayerCircuitValues zero =
        load_first_values(in.numeratorValues, in.denominatorValues, zeroIdx, in.height);
    const FirstLayerCircuitValues one =
        load_first_values(in.numeratorValues, in.denominatorValues, oneIdx, in.height);
    store_values(out.layer, restrictedIdx, out.height, fix_last_variable(zero, one, alpha));
}

/// JaggedGkrLayer::pad / JaggedFirstGkrLayer::pad (round.cuh:147-150, first_layer.cuh:134-137):
/// the output is a JaggedGkrLayer in both cases.
SP1_FN void dense_pad(GkrLayer out, ulong restrictedIdx) {
    store_values(out.layer, restrictedIdx, out.height, padding_values());
}

/// JaggedGkrLayer::circuitTransition (round.cuh:152-168).
SP1_FN void dense_circuit_transition(GkrLayer in, GkrLayer out, ulong restrictedIdx,
                                     ulong zeroIdx, ulong oneIdx) {
    const CircuitValues zero = load_values(in.layer, zeroIdx, in.height);
    const CircuitValues one = load_values(in.layer, oneIdx, in.height);
    CircuitValues v;
    v.numeratorZero = zero.numeratorZero * zero.denominatorOne +
                      zero.numeratorOne * zero.denominatorZero;
    v.denominatorZero = zero.denominatorZero * zero.denominatorOne;
    v.numeratorOne =
        one.numeratorZero * one.denominatorOne + one.numeratorOne * one.denominatorZero;
    v.denominatorOne = one.denominatorZero * one.denominatorOne;
    store_values(out.layer, restrictedIdx, out.height, v);
}

/// JaggedFirstGkrLayer::circuitTransition (first_layer.cuh:139-175). The products keep CUDA's
/// operand order (base times extension for the zero half, extension times base for the one half);
/// the extension-by-base product is commutative, so both orders give the same value.
SP1_FN void dense_circuit_transition(GkrFirstLayer in, GkrLayer out, ulong restrictedIdx,
                                     ulong zeroIdx, ulong oneIdx) {
    const FirstLayerCircuitValues zero =
        load_first_values(in.numeratorValues, in.denominatorValues, zeroIdx, in.height);
    CircuitValues v;
    v.numeratorZero = zero.numeratorZero * zero.denominatorOne +
                      zero.numeratorOne * zero.denominatorZero;
    v.denominatorZero = zero.denominatorZero * zero.denominatorOne;
    const FirstLayerCircuitValues one =
        load_first_values(in.numeratorValues, in.denominatorValues, oneIdx, in.height);
    v.numeratorOne =
        (one.denominatorOne * one.numeratorZero) + (one.denominatorZero * one.numeratorOne);
    v.denominatorOne = one.denominatorZero * one.denominatorOne;
    store_values(out.layer, restrictedIdx, out.height, v);
}

// ---------------------------------------------------------------------------------------------
// Jagged operations (jagged.cuh JaggedMle members, execution.cuh circuitTransitionTwoPadding)
// ---------------------------------------------------------------------------------------------

/// JaggedMle::fixLastVariableUnchecked (jagged.cuh:37-52); returns the restricted index.
template <typename J>
SP1_FN ulong fix_last_variable_unchecked(J in, GkrJaggedLayer out, ulong i, ext alpha) {
    const ulong colIdx = in.colIndex[i];
    const ulong startIdx = in.startIndices[colIdx];
    const ulong rowIdx = i - startIdx;
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;
    const ulong restrictedIndex = (ulong(out.startIndices[colIdx]) << 1) + rowIdx;
    dense_fix_last_variable(in.denseData, out.denseData, restrictedIndex, zeroIdx, oneIdx, alpha);
    return restrictedIndex;
}

/// JaggedMle::fixLastVariableTwoPadding (jagged.cuh:100-130); returns the restricted index.
template <typename J>
SP1_FN ulong fix_last_variable_two_padding(J in, GkrJaggedLayer out, ulong i, ext alpha) {
    const ulong colIdx = in.colIndex[i];
    const ulong startIdx = in.startIndices[colIdx];
    const ulong interactionHeight = ulong(in.startIndices[colIdx + 1]) - startIdx;
    const ulong rowIdx = i - startIdx;
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;
    const ulong restrictedIndex = (ulong(out.startIndices[colIdx]) << 1) + rowIdx;

    dense_fix_last_variable(in.denseData, out.denseData, restrictedIndex, zeroIdx, oneIdx, alpha);

    // A column whose length is not a multiple of four leaves the next column with an odd length:
    // two padding values after the column's last element.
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

/// circuitTransitionTwoPadding (execution.cuh:11-44). `i` is in [0, length(colIndex)).
template <typename J>
SP1_FN void circuit_transition_two_padding(J in, GkrJaggedLayer out, ulong i) {
    const ulong colIdx = in.colIndex[i];
    const ulong startIdx = in.startIndices[colIdx];
    const ulong interactionHeight = ulong(in.startIndices[colIdx + 1]) - startIdx;
    const ulong rowIdx = i - startIdx;
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;
    const ulong restrictedIndex = (ulong(out.startIndices[colIdx]) << 1) + rowIdx;

    dense_circuit_transition(in.denseData, out.denseData, restrictedIndex, zeroIdx, oneIdx);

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
}

// ---------------------------------------------------------------------------------------------
// Sum-as-poly inner steps (round.cuh:244-291, 330-421)
// ---------------------------------------------------------------------------------------------

/// sumAsPolyCircuitLayerInner (round.cuh:246-291). `i` is in [0, height).
SP1_FN SumAsPolyResult sum_as_poly_circuit_layer_inner(const device ext* layer, ulong colIdx,
                                                       ulong startIdx, const device ext* eqRow,
                                                       const device ext* eqInteraction,
                                                       ext lambda, ulong height, ulong i) {
    const ulong rowIdx = i - startIdx;
    const ulong eqRowZeroIdx = rowIdx << 1;
    const ulong eqRowOneIdx = eqRowZeroIdx + 1;

    const ext eqInteractionValue = eqInteraction[colIdx];
    const ext eqValueZero = eqRow[eqRowZeroIdx] * eqInteractionValue;
    const ext eqValueOne = eqRow[eqRowOneIdx] * eqInteractionValue;
    const ext eqValueHalf = eqValueZero + eqValueOne;

    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;
    const CircuitValues valuesZero = load_values(layer, zeroIdx, height);
    const CircuitValues valuesOne = load_values(layer, oneIdx, height);

    // The values at 1/2, times 2.
    CircuitValues valuesHalf;
    valuesHalf.numeratorZero = valuesZero.numeratorZero + valuesOne.numeratorZero;
    valuesHalf.numeratorOne = valuesZero.numeratorOne + valuesOne.numeratorOne;
    valuesHalf.denominatorZero = valuesZero.denominatorZero + valuesOne.denominatorZero;
    valuesHalf.denominatorOne = valuesZero.denominatorOne + valuesOne.denominatorOne;

    SumAsPolyResult r;
    r.evalZero = sum_as_poly(valuesZero, lambda, eqValueZero);
    r.evalHalf = sum_as_poly(valuesHalf, lambda, eqValueHalf);
    r.eqSum = eqValueHalf;
    return r;
}

/// fixLastVariableInteractionsLayerInner (round.cuh:330-369): the layer is 4 sections of `height`
/// elements; an odd height pads the last pair's value at 1.
SP1_FN void fix_last_variable_interactions_layer_inner(const device ext* input, device ext* output,
                                                       ext alpha, ulong height, ulong outputHeight,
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
}

/// sumAsPolyInteractionLayerInner (round.cuh:372-421). `i` is in [0, ceil(height / 2)).
SP1_FN SumAsPolyResult sum_as_poly_interaction_layer_inner(const device ext* layer,
                                                           const device ext* eqPoly, ext lambda,
                                                           ulong height, ulong i) {
    const bool padding = (height & 1) != 0;
    const ulong zeroIdx = i << 1;
    const ulong oneIdx = (i << 1) + 1;

    CircuitValues valuesZero;
    valuesZero.numeratorZero = layer[zeroIdx];
    valuesZero.numeratorOne = layer[height + zeroIdx];
    valuesZero.denominatorZero = layer[2 * height + zeroIdx];
    valuesZero.denominatorOne = layer[3 * height + zeroIdx];

    CircuitValues valuesOne;
    if (padding && oneIdx >= height) {
        valuesOne = padding_values();
    } else {
        valuesOne.numeratorZero = layer[oneIdx];
        valuesOne.numeratorOne = layer[height + oneIdx];
        valuesOne.denominatorZero = layer[2 * height + oneIdx];
        valuesOne.denominatorOne = layer[3 * height + oneIdx];
    }

    CircuitValues valuesHalf;
    valuesHalf.numeratorZero = valuesZero.numeratorZero + valuesOne.numeratorZero;
    valuesHalf.numeratorOne = valuesZero.numeratorOne + valuesOne.numeratorOne;
    valuesHalf.denominatorZero = valuesZero.denominatorZero + valuesOne.denominatorZero;
    valuesHalf.denominatorOne = valuesZero.denominatorOne + valuesOne.denominatorOne;

    // CUDA reads eqPoly[oneIdx] also when the value at one is padding (eq has 2 * outputHeight
    // entries in every caller).
    const ext eqValueZero = eqPoly[zeroIdx];
    const ext eqValueOne = eqPoly[oneIdx];
    const ext eqValueHalf = eqValueZero + eqValueOne;

    SumAsPolyResult r;
    r.evalZero = sum_as_poly(valuesZero, lambda, eqValueZero);
    r.evalHalf = sum_as_poly(valuesHalf, lambda, eqValueHalf);
    r.eqSum = eqValueHalf;
    return r;
}

// ---------------------------------------------------------------------------------------------
// Block reduction (reduce.cuh:19-65 partialBlockReduce, addition only)
// ---------------------------------------------------------------------------------------------
//
// The SIMD-group step is CUDA's `cg::reduce(tiled_partition<32>(block), v, cg::plus)` written out
// as five xor shuffles with constant masks into fresh locals (compat.h's generic cg::reduce fails
// G-IR with extension values, E-W1b-7; K1's reduce.metal does the same). Then CUDA's fixed tree
// over the SIMD-group partials, with its non-power-of-two tail fold. The kernels that call it are
// `simd32` (the block is a whole number of 32-wide SIMD-groups, so the SIMD lane is rank % 32).
// Field addition is exact, so the value does not depend on the tree's shape at all; the fixed tree
// keeps the work order fixed too (PLAN 4.13).

SP1_FN ext simd_xor(ext v, ushort mask) {
    return ext(felt(metal::simd_shuffle_xor(v.value[0].val, mask)),
               felt(metal::simd_shuffle_xor(v.value[1].val, mask)),
               felt(metal::simd_shuffle_xor(v.value[2].val, mask)),
               felt(metal::simd_shuffle_xor(v.value[3].val, mask)));
}

/// The sum over the SIMD-group's 32 lanes, in every lane. Every lane must call it.
SP1_FN ext simd_sum(ext v) {
    const ext s16 = v + simd_xor(v, 16);
    const ext s8 = s16 + simd_xor(s16, 8);
    const ext s4 = s8 + simd_xor(s8, 4);
    const ext s2 = s4 + simd_xor(s4, 2);
    return s2 + simd_xor(s2, 1);
}

/// partialBlockReduce: the block's sum; only rank 0's return value is valid (CUDA's contract).
/// `shared` holds block_size / 32 elements. It ends with a barrier, so back-to-back calls on the
/// same `shared` are ordered (CUDA's callers rely on rank 0 alone; the extra barrier makes every
/// thread's read of shared[0] finish before the next call writes it).
SP1_FN ext block_reduce_add(uint rank, uint block_size, ext val, threadgroup ext* shared) {
    const ext warp_sum = simd_sum(val);
    if ((rank & 31u) == 0) {
        shared[rank / 32u] = warp_sum;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const int n = int(block_size / 32u);
    int pow2 = 1;
    // @sp1-loop: integer doubling, no private array, no call
    while ((pow2 << 1) <= n) {
        pow2 <<= 1;
    }
    const int r = int(rank);
    if (pow2 < n) {
        const int tail = n - pow2;
        if (r < tail) {
            const ext a = shared[r];
            const ext b = shared[r + pow2];
            shared[r] = a + b;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    // @sp1-loop: fixed tree in threadgroup memory; the trip count depends on the block size only
    for (int stride = pow2 / 2; stride > 0; stride /= 2) {
        if (r < stride) {
            const ext a = shared[r];
            const ext b = shared[r + stride];
            shared[r] = a + b;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    const ext total = shared[0];
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return total;
}

/// The three block sums of a sum-as-poly kernel, stored by rank 0 as CUDA does:
/// result[blockIdx], result[gridDim + blockIdx], result[2 * gridDim + blockIdx].
SP1_FN void store_block_sums(device ext* result, uint rank, uint block_size, uint block,
                             uint grid, SumAsPolyResult acc, threadgroup ext* shared) {
    const ext zeroSum = block_reduce_add(rank, block_size, acc.evalZero, shared);
    const ext halfSum = block_reduce_add(rank, block_size, acc.evalHalf, shared);
    const ext eqSum = block_reduce_add(rank, block_size, acc.eqSum, shared);
    if (rank == 0) {
        result[block] = zeroSum;
        result[ulong(grid) + block] = halfSum;
        result[2 * ulong(grid) + block] = eqSum;
    }
}

}  // namespace gkr
