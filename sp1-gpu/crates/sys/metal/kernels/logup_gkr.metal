// LogUp-GKR circuit generation kernels of the Metal backend (docs/metal-port/PLAN.md section 6, W2
// row I2a: "LogUp-GKR circuit generation (first layers, interaction evaluation); 32 KB
// re-tiling"). The sumcheck-round kernels of round.cu and lookahead.cu are I2b's.
//
// Ported from (the CUDA sources compile unchanged for HIP; SYCL builds the same .cu with
// gpu_backend.cuh, so there is one portable path):
// - `sys/lib/logup_gkr/execution.cu:10-67`    logUpCircuitTransition, extractOutput;
// - `sys/lib/logup_gkr/first_layer.cu:9-183`  logupGkrFixLastVariableFirstCircuitLayer,
//   fixAndSumFirstCircuitLayer, logupGkrSumAsPolyFirstCircuitLayer,
//   LogUpFirstLayerTransitionKernel;
// - `sys/lib/logup_gkr/round.cu:195-245`      sumAsPolyInteractionsLayer,
//   fixLastVariableInteractionsLayer (the interactions-layer evaluation kernels);
// - `sys/lib/logup_gkr/tracegen.cu:1-226`     populateLastCircuitLayer (the interaction
//   evaluation that builds the circuit's first layer from the traces), with
//   `sys/include/logup_gkr/tracegen.cuh` (PairCol, Interactions).
//
// Threadgroup memory ("32 KB re-tiling"). None of these kernels needs re-tiling: the reductions
// use one extension element per SIMD-group of dynamic memory (128 B at the callers' 256-thread
// blocks), and populateLastCircuitLayer's staged interaction is 1,008 B of static memory, as on
// CUDA (POP_MAXV 16, POP_MAXW 48). The launch check enforces the 32 KB limit on every launch.
//
// Determinism (PLAN 4.13): every output element is computed by one thread in CUDA's order; the
// per-block sums are fixed trees of exact field additions (gkr.h); no atomics.
#include <metal_stdlib>

#include "compat.h"
#include "fields/kb31.h"
#include "fields/kb31_ext.h"
#include "logup_gkr/gkr.h"

using namespace metal;
using namespace gkr;

// ---------------------------------------------------------------------------------------------
// Circuit transitions (execution.cu:10-20, first_layer.cu:157-168)
// ---------------------------------------------------------------------------------------------

// logUpCircuitTransition(const JaggedMle<JaggedGkrLayer> input, JaggedMle<JaggedGkrLayer> output)
struct GkrCircuitTransitionParams {
    GkrJaggedLayer input;
    GkrJaggedLayer output;
};

// @sp1-kernel logup_gkr_circuit_transition args=bytes:32:8,bytes:32:8
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_circuit_transition(constant GkrCircuitTransitionParams& p [[buffer(0)]],
                                         SP1_GRID_INDEX_ARGS) {
    const GkrJaggedLayer in = p.input;
    const GkrJaggedLayer out = p.output;
    const ulong height = in.denseData.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over the input entries; by-value field values, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        circuit_transition_two_padding(in, out, i);
    }
}

// LogUpFirstLayerTransitionKernel(const JaggedMle<JaggedFirstGkrLayer> input,
//                                 JaggedMle<JaggedGkrLayer> output)
struct GkrFirstLayerTransitionParams {
    GkrJaggedFirstLayer input;
    GkrJaggedLayer output;
};

// @sp1-kernel logup_gkr_first_layer_transition args=bytes:40:8,bytes:32:8
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_first_layer_transition(constant GkrFirstLayerTransitionParams& p
                                             [[buffer(0)]],
                                             SP1_GRID_INDEX_ARGS) {
    const GkrJaggedFirstLayer in = p.input;
    const GkrJaggedLayer out = p.output;
    const ulong height = in.denseData.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over the input entries; by-value field values, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        circuit_transition_two_padding(in, out, i);
    }
}

// ---------------------------------------------------------------------------------------------
// Output extraction (execution.cu:22-67)
// ---------------------------------------------------------------------------------------------

// extractOutput(const JaggedMle<JaggedGkrLayer> input, ext_t* numerator, ext_t* denominator,
//               size_t gridHeight)
struct GkrExtractOutputParams {
    GkrJaggedLayer input;
    device ext* numerator;
    device ext* denominator;
    ulong gridHeight;
};

// @sp1-kernel logup_gkr_extract_output args=bytes:32:8,ptr,ptr,u64
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_extract_output(constant GkrExtractOutputParams& p [[buffer(0)]],
                                     SP1_GRID_INDEX_ARGS) {
    const ulong height = p.input.denseData.height;
    const device ext* layer = p.input.denseData.layer;
    device ext* numerator = p.numerator;
    device ext* denominator = p.denominator;
    const ulong gridHeight = p.gridHeight;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over the outputs; by-value field values, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < gridHeight; i += stride) {
        CircuitValues values;
        // Every other element is padding at this point: combine every other pair of points.
        if ((i << 1) < height) {
            const ulong zeroIdx = i << 2;
            const ulong oneIdx = (i << 2) + 1;
            const CircuitValues zero = load_values(layer, zeroIdx, height);
            values.numeratorZero = zero.numeratorZero * zero.denominatorOne +
                                   zero.numeratorOne * zero.denominatorZero;
            values.denominatorZero = zero.denominatorZero * zero.denominatorOne;
            const CircuitValues one = load_values(layer, oneIdx, height);
            values.numeratorOne =
                one.numeratorZero * one.denominatorOne + one.numeratorOne * one.denominatorZero;
            values.denominatorOne = one.denominatorZero * one.denominatorOne;
        } else {
            values = padding_values();
        }
        const ulong zeroIdx = i << 1;
        const ulong oneIdx = (i << 1) + 1;
        numerator[zeroIdx] = values.numeratorZero;
        numerator[oneIdx] = values.numeratorOne;
        denominator[zeroIdx] = values.denominatorZero;
        denominator[oneIdx] = values.denominatorOne;
    }
}

// ---------------------------------------------------------------------------------------------
// First-layer sumcheck kernels (first_layer.cu:9-155)
// ---------------------------------------------------------------------------------------------

// logupGkrFixLastVariableFirstCircuitLayer(const JaggedMle<JaggedFirstGkrLayer> input,
//                                          JaggedMle<JaggedGkrLayer> output, ext_t alpha)
struct GkrFixLastVariableFirstLayerParams {
    GkrJaggedFirstLayer input;
    GkrJaggedLayer output;
    ext alpha;
};

// @sp1-kernel logup_gkr_fix_last_variable_first_layer args=bytes:40:8,bytes:32:8,ext
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_last_variable_first_layer(
    constant GkrFixLastVariableFirstLayerParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const GkrJaggedFirstLayer in = p.input;
    const GkrJaggedLayer out = p.output;
    const ext alpha = p.alpha;
    const ulong height = in.denseData.height;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over the input entries; by-value field values, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
        fix_last_variable_two_padding(in, out, i, alpha);
    }
}

// fixAndSumFirstCircuitLayer(ext_t* univariate_result, const JaggedMle<JaggedFirstGkrLayer> input,
//                            JaggedMle<JaggedGkrLayer> output, const ext_t* eqRow,
//                            const ext_t* eqInteraction, const ext_t lambda, ext_t alpha)
//
// Each thread folds input entries 2i and 2i + 1 and then evaluates the sum-as-poly terms of the
// output pair it just wrote (CUDA reads the output back from device memory in the same thread,
// which program order covers). That pair is the thread's own only when every input column has an
// even number of entries (an even start index for every column), which holds for every first
// layer the prover builds; CUDA has the same requirement.
struct GkrFixAndSumFirstLayerParams {
    device ext* univariate_result;
    GkrJaggedFirstLayer input;
    GkrJaggedLayer output;
    const device ext* eqRow;
    const device ext* eqInteraction;
    ext lambda;
    ext alpha;
};

// @sp1-kernel logup_gkr_fix_and_sum_first_layer args=ptr,bytes:40:8,bytes:32:8,ptr,ptr,ext,ext simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_and_sum_first_layer(constant GkrFixAndSumFirstLayerParams& p
                                              [[buffer(0)]],
                                              SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const GkrJaggedFirstLayer in = p.input;
    const GkrJaggedLayer out = p.output;
    const ext alpha = p.alpha;
    const ext lambda = p.lambda;
    const ulong count = in.denseData.height >> 1;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc;
    acc.evalZero = ext::zero();
    acc.evalHalf = ext::zero();
    acc.eqSum = ext::zero();
    // @sp1-loop: grid-stride over input pairs; three by-value accumulators, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        // The first fold needs no padding check: the height is even.
        const ulong firstIdx = i << 1;
        fix_last_variable_unchecked(in, out, firstIdx, alpha);
        // The second may end a column, whose successor must also have even length.
        const ulong secondIdx = firstIdx + 1;
        const ulong restrictedIndex = fix_last_variable_two_padding(in, out, secondIdx, alpha);
        const ulong outputIndex = restrictedIndex >> 1;

        const ulong colIdx = out.colIndex[outputIndex];
        const ulong startIdx = out.startIndices[colIdx];
        const SumAsPolyResult r = sum_as_poly_circuit_layer_inner(
            out.denseData.layer, colIdx, startIdx, p.eqRow, p.eqInteraction, lambda,
            out.denseData.height, outputIndex);
        acc.evalZero += r.evalZero;
        acc.evalHalf += r.evalHalf;
        acc.eqSum += r.eqSum;
    }

    SP1_EXTERN_SHARED(ext, shared);
    store_block_sums(p.univariate_result, sp1_thread_rank, blockDim.x * blockDim.y * blockDim.z,
                     blockIdx.x, gridDim.x, acc, shared);
}

// logupGkrSumAsPolyFirstCircuitLayer(ext_t* result, const JaggedMle<JaggedFirstGkrLayer> input,
//                                    const ext_t* eqRow, const ext_t* eqInteraction,
//                                    const ext_t lambda)
struct GkrSumAsPolyFirstLayerParams {
    device ext* result;
    GkrJaggedFirstLayer input;
    const device ext* eqRow;
    const device ext* eqInteraction;
    ext lambda;
};

// @sp1-kernel logup_gkr_sum_as_poly_first_layer args=ptr,bytes:40:8,ptr,ptr,ext simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_sum_as_poly_first_layer(constant GkrSumAsPolyFirstLayerParams& p
                                              [[buffer(0)]],
                                              SP1_SMEM_ARG, SP1_KERNEL_INDEX_ARGS) {
    const GkrJaggedFirstLayer in = p.input;
    const device felt* inputNumerator = in.denseData.numeratorValues;
    const device ext* inputDenominator = in.denseData.denominatorValues;
    const ulong height = in.denseData.height;
    const ext lambda = p.lambda;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc;
    acc.evalZero = ext::zero();
    acc.evalHalf = ext::zero();
    acc.eqSum = ext::zero();
    // @sp1-loop: grid-stride over the entries; three by-value accumulators, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < height; i += stride) {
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
        const ulong oneIdx = zeroIdx + 1;
        const FirstLayerCircuitValues valuesZero =
            load_first_values(inputNumerator, inputDenominator, zeroIdx, height);
        const FirstLayerCircuitValues valuesOne =
            load_first_values(inputNumerator, inputDenominator, oneIdx, height);

        // The values at 1/2, times 2.
        FirstLayerCircuitValues valuesHalf;
        valuesHalf.numeratorZero = valuesZero.numeratorZero + valuesOne.numeratorZero;
        valuesHalf.numeratorOne = valuesZero.numeratorOne + valuesOne.numeratorOne;
        valuesHalf.denominatorZero = valuesZero.denominatorZero + valuesOne.denominatorZero;
        valuesHalf.denominatorOne = valuesZero.denominatorOne + valuesOne.denominatorOne;

        acc.evalZero += sum_as_poly(valuesZero, lambda, eqValueZero);
        acc.evalHalf += sum_as_poly(valuesHalf, lambda, eqValueHalf);
    }

    SP1_EXTERN_SHARED(ext, shared);
    store_block_sums(p.result, sp1_thread_rank, blockDim.x * blockDim.y * blockDim.z, blockIdx.x,
                     gridDim.x, acc, shared);
}

// ---------------------------------------------------------------------------------------------
// Interactions-layer kernels (round.cu:195-245)
// ---------------------------------------------------------------------------------------------

// sumAsPolyInteractionsLayer(ext_t* result, ext_t* layer, const ext_t* eqPoly, const ext_t lambda,
//                            const size_t height, const size_t outputHeight)
struct GkrSumAsPolyInteractionsLayerParams {
    device ext* result;
    device ext* layer;
    const device ext* eqPoly;
    ext lambda;
    ulong height;
    ulong outputHeight;
};

// @sp1-kernel logup_gkr_sum_as_poly_interactions_layer args=ptr,ptr,ptr,ext,u64,u64 simd32
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_sum_as_poly_interactions_layer(
    constant GkrSumAsPolyInteractionsLayerParams& p [[buffer(0)]], SP1_SMEM_ARG,
    SP1_KERNEL_INDEX_ARGS) {
    const ext lambda = p.lambda;
    const ulong height = p.height;
    const ulong outputHeight = p.outputHeight;
    const ulong stride = ulong(blockDim.x) * gridDim.x;

    SumAsPolyResult acc;
    acc.evalZero = ext::zero();
    acc.evalHalf = ext::zero();
    acc.eqSum = ext::zero();
    // @sp1-loop: grid-stride over the output pairs; three by-value accumulators, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < outputHeight; i += stride) {
        const SumAsPolyResult r =
            sum_as_poly_interaction_layer_inner(p.layer, p.eqPoly, lambda, height, i);
        acc.evalZero += r.evalZero;
        acc.evalHalf += r.evalHalf;
        acc.eqSum += r.eqSum;
    }

    SP1_EXTERN_SHARED(ext, shared);
    store_block_sums(p.result, sp1_thread_rank, blockDim.x * blockDim.y * blockDim.z, blockIdx.x,
                     gridDim.x, acc, shared);
}

// fixLastVariableInteractionsLayer(const ext_t* input, ext_t* output, ext_t alpha,
//                                  const ext_t* alphaDev, size_t height, size_t outputHeight):
// a non-null alphaDev replaces alpha (the challenge a device round sampled).
struct GkrFixLastVariableInteractionsLayerParams {
    const device ext* input;
    device ext* output;
    ext alpha;
    const device ext* alphaDev;
    ulong height;
    ulong outputHeight;
};

// @sp1-kernel logup_gkr_fix_last_variable_interactions_layer args=ptr,ptr,ext,ptr,u64,u64
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_fix_last_variable_interactions_layer(
    constant GkrFixLastVariableInteractionsLayerParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const ext alpha = p.alphaDev != nullptr ? p.alphaDev[0] : p.alpha;
    const ulong height = p.height;
    const ulong outputHeight = p.outputHeight;
    const ulong stride = ulong(blockDim.x) * gridDim.x;
    // @sp1-loop: grid-stride over the outputs; by-value field values, no private array
    for (ulong i = ulong(blockIdx.x) * blockDim.x + threadIdx.x; i < outputHeight; i += stride) {
        fix_last_variable_interactions_layer_inner(p.input, p.output, alpha, height, outputHeight,
                                                   i);
    }
}

// ---------------------------------------------------------------------------------------------
// The circuit's first layer from the traces (tracegen.cu, tracegen.cuh)
// ---------------------------------------------------------------------------------------------

/// PairCol<felt_t> (tracegen.cuh:3-17, interactions.rs PairColDevice): `size_t column_idx`,
/// `bool is_preprocessed` (a C bool byte; the three bytes after it are padding the host does
/// not initialise, so only the byte is read), `F weight`.
struct GkrPairCol {
    ulong column_idx;
    uchar is_preprocessed;
    felt weight;
};
static_assert(sizeof(GkrPairCol) == 16, "PairColDevice<KoalaBear>");

/// PairCol::get: trace[column_idx * height + rowIdx] * weight, from the preprocessed or the main
/// trace.
SP1_FN felt pair_col_get(GkrPairCol pc, const device felt* preprocessed, const device felt* mainTrace,
                         ulong rowIdx, ulong height) {
    const device felt* base = pc.is_preprocessed != 0 ? preprocessed : mainTrace;
    return base[pc.column_idx * height + rowIdx] * pc.weight;
}

/// Interactions<felt_t> (tracegen.cuh:19-35, interactions.rs InteractionsRaw).
struct GkrInteractions {
    const device ulong* values_ptr;
    const device ulong* multiplicities_ptr;
    const device ulong* values_col_weights_ptr;
    const device GkrPairCol* values_col_weights;
    const device felt* values_constants;
    const device GkrPairCol* mult_col_weights;
    const device felt* mult_constants;
    const device felt* arg_indices;
    const device uchar* is_send;
    ulong num_interactions;
};
static_assert(sizeof(GkrInteractions) == 80, "InteractionsRaw<KoalaBear>");

struct GkrInput {
    felt numerator;
    ext denominator;
};

/// interactionValue (tracegen.cu:20-66): the global-memory path, for interactions larger than the
/// staging bounds (or an odd trace height). denominator = alpha + beta_0 * arg + sum_k
/// beta_{k+1} * (c_k + sum_l w_l * col_l), numerator = +-(c_m + sum w * col).
SP1_FN GkrInput interaction_value(ulong index, ulong rowIdx, GkrInteractions interactions,
                                  const device felt* preprocessed, const device felt* mainTrace,
                                  ext alpha, const device ext* betas, ulong height) {
    ext denominator = alpha;
    denominator += betas[0] * interactions.arg_indices[index];

    const ulong v0 = interactions.values_ptr[index];
    const ulong v1 = interactions.values_ptr[index + 1];
    // @sp1-loop: over the interaction's values; by-value accumulators, no private array
    for (ulong k = v0; k < v1; k++) {
        felt acc = interactions.values_constants[k];
        const ulong w1 = interactions.values_col_weights_ptr[k + 1];
        // @sp1-loop: over the value's column weights; by-value accumulator, no private array
        for (ulong l = interactions.values_col_weights_ptr[k]; l < w1; l++) {
            acc += pair_col_get(interactions.values_col_weights[l], preprocessed, mainTrace, rowIdx,
                                height);
        }
        denominator += betas[k - v0 + 1] * acc;
    }

    const bool isSend = interactions.is_send[index] != 0;
    felt mult = interactions.mult_constants[index];
    const ulong m1 = interactions.multiplicities_ptr[index + 1];
    // @sp1-loop: over the multiplicity's column weights; by-value accumulator, no private array
    for (ulong k = interactions.multiplicities_ptr[index]; k < m1; k++) {
        mult += pair_col_get(interactions.mult_col_weights[k], preprocessed, mainTrace, rowIdx, height);
    }
    if (!isSend) {
        mult = felt::zero() - mult;
    }

    GkrInput value;
    value.numerator = mult;
    value.denominator = denominator;
    return value;
}

// One interaction's metadata staged in threadgroup memory (tracegen.cu:74-87).
constant constexpr int POP_MAXV = 16;  // values per staged interaction
constant constexpr int POP_MAXW = 48;  // column weights per staged interaction (values + mult)
struct PopStaged {
    uint staged, nv, nvw, nm;
    uint vstart[POP_MAXV + 1];
    uint wcol[POP_MAXW];
    uint wpre[POP_MAXW];
    felt wgt[POP_MAXW];
    felt vconst[POP_MAXV];
    felt mconst, arg;
    uint send;
    ext beta[POP_MAXV + 1];
};
static_assert(sizeof(PopStaged) == 1008, "the kernel table's tg=1008");

// populateLastCircuitLayer(Interactions<felt_t> interactions, const uint32_t* startIndices,
//     uint32_t* colIndex, felt_t* numeratorValues, ext_t* denominatorValues,
//     felt_t* const preprocessed, felt_t* const main, ext_t alpha, ext_t* const beta,
//     size_t interactionOffset, size_t traceHeight, size_t outputHeight, bool is_padding)
//
// One interaction per threadgroup x (fastest varying), row pairs over threadgroup y with a
// grid-stride loop. The staged path reads the two rows of a pair as two 32-bit loads where CUDA
// does one 64-bit load (`uint2`): the same words, without CUDA's requirement that the trace
// column start on an 8-byte boundary.
struct GkrPopulateLastCircuitLayerParams {
    GkrInteractions interactions;
    const device uint* startIndices;
    device uint* colIndex;
    device felt* numeratorValues;
    device ext* denominatorValues;
    const device felt* preprocessed;
    const device felt* mainTrace;
    ext alpha;
    const device ext* beta;
    ulong interactionOffset;
    ulong traceHeight;
    ulong outputHeight;
    bool is_padding;
};

// @sp1-kernel logup_gkr_populate_last_circuit_layer args=bytes:80:8,ptr,ptr,ptr,ptr,ptr,ptr,ext,ptr,u64,u64,u64,bool tg=1008
SP1_LAUNCH_BOUNDS(1024)
kernel void logup_gkr_populate_last_circuit_layer(
    constant GkrPopulateLastCircuitLayerParams& p [[buffer(0)]], SP1_GRID_INDEX_ARGS) {
    const GkrInteractions interactions = p.interactions;
    const ulong traceHeight = p.traceHeight;
    const ulong outputHeight = p.outputHeight;
    const bool is_padding = p.is_padding;
    const ext alpha = p.alpha;
    const device felt* preprocessed = p.preprocessed;
    const device felt* mainTrace = p.mainTrace;
    device felt* numeratorValues = p.numeratorValues;
    device ext* denominatorValues = p.denominatorValues;
    device uint* colIndex = p.colIndex;

    const ulong halfTraceHeight = traceHeight == 0 ? 1 : (traceHeight + 1) >> 1;

    const ulong j = blockIdx.x;
    // Uniform per threadgroup: the whole group returns before any barrier.
    if (j >= interactions.num_interactions) {
        return;
    }
    const ulong colIdx = j + p.interactionOffset;
    const ulong startIdx = ulong(p.startIndices[colIdx]) << 1;

    SP1_SHARED_VAR(PopStaged, s);
    if (!is_padding) {
        if (threadIdx.x == 0) {
            const ulong v0 = interactions.values_ptr[j];
            const ulong v1 = interactions.values_ptr[j + 1];
            const ulong m0 = interactions.multiplicities_ptr[j];
            const ulong m1 = interactions.multiplicities_ptr[j + 1];
            const ulong nw = interactions.values_col_weights_ptr[v1] -
                             interactions.values_col_weights_ptr[v0] + (m1 - m0);
            const bool staged = (v1 - v0 <= ulong(POP_MAXV)) && (nw <= ulong(POP_MAXW)) &&
                                (traceHeight % 2 == 0);
            s.staged = staged ? 1u : 0u;
            if (staged) {
                s.nv = uint(v1 - v0);
                uint w = 0;
                // @sp1-loop: one thread copies the interaction's values; scalars only, no call
                for (ulong k = v0; k < v1; k++) {
                    s.vstart[k - v0] = w;
                    s.vconst[k - v0] = interactions.values_constants[k];
                    const ulong l1 = interactions.values_col_weights_ptr[k + 1];
                    // @sp1-loop: the value's column weights; scalars only, no call
                    for (ulong l = interactions.values_col_weights_ptr[k]; l < l1; l++, w++) {
                        const GkrPairCol pc = interactions.values_col_weights[l];
                        s.wcol[w] = uint(pc.column_idx);
                        s.wpre[w] = pc.is_preprocessed != 0 ? 1u : 0u;
                        s.wgt[w] = pc.weight;
                    }
                }
                s.vstart[s.nv] = w;
                s.nvw = w;
                // @sp1-loop: the multiplicity's column weights; scalars only, no call
                for (ulong k = m0; k < m1; k++, w++) {
                    const GkrPairCol pc = interactions.mult_col_weights[k];
                    s.wcol[w] = uint(pc.column_idx);
                    s.wpre[w] = pc.is_preprocessed != 0 ? 1u : 0u;
                    s.wgt[w] = pc.weight;
                }
                s.nm = w - s.nvw;
                s.mconst = interactions.mult_constants[j];
                s.arg = interactions.arg_indices[j];
                s.send = interactions.is_send[j] != 0 ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s.staged != 0 && threadIdx.x <= s.nv) {
            s.beta[threadIdx.x] = p.beta[threadIdx.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong stride = ulong(blockDim.x) * gridDim.y;
    // @sp1-loop: grid-stride over row pairs; by-value field values, no private array
    for (ulong i = ulong(blockIdx.y) * blockDim.x + threadIdx.x; i < halfTraceHeight;
         i += stride) {
        const ulong parity = i & 1;
        const ulong restrictedIndex = startIdx + i;
        if (is_padding) {
            const FirstLayerCircuitValues values = first_padding_values();
            store_first_values(numeratorValues, denominatorValues, restrictedIndex, outputHeight,
                               values);
            store_first_values(numeratorValues, denominatorValues, restrictedIndex + 1,
                               outputHeight, values);
            store_first_values(numeratorValues, denominatorValues, restrictedIndex + 2,
                               outputHeight, values);
            store_first_values(numeratorValues, denominatorValues, restrictedIndex + 3,
                               outputHeight, values);
            colIndex[(restrictedIndex >> 1) + 1] = uint(colIdx);
        } else if (s.staged != 0) {
            // Rows 2i and 2i + 1 are adjacent (the trace height is even).
            const ext beta0 = s.beta[0];
            ext d0 = alpha + beta0 * s.arg;
            ext d1 = d0;
            const uint nv = s.nv;
            // @sp1-loop: over the staged values; by-value accumulators, no private array
            for (uint v = 0; v < nv; v++) {
                felt a0 = s.vconst[v];
                felt a1 = a0;
                const uint w1 = s.vstart[v + 1];
                // @sp1-loop: over the value's staged weights; by-value accumulators, no call
                for (uint w = s.vstart[v]; w < w1; w++) {
                    const device felt* base = s.wpre[w] != 0 ? preprocessed : mainTrace;
                    const ulong at = ulong(s.wcol[w]) * traceHeight + (i << 1);
                    const felt wgt = s.wgt[w];
                    a0 += base[at] * wgt;
                    a1 += base[at + 1] * wgt;
                }
                const ext b = s.beta[v + 1];
                d0 += b * a0;
                d1 += b * a1;
            }
            felt n0 = s.mconst;
            felt n1 = n0;
            const uint wEnd = s.nvw + s.nm;
            // @sp1-loop: over the staged multiplicity weights; by-value accumulators, no call
            for (uint w = s.nvw; w < wEnd; w++) {
                const device felt* base = s.wpre[w] != 0 ? preprocessed : mainTrace;
                const ulong at = ulong(s.wcol[w]) * traceHeight + (i << 1);
                const felt wgt = s.wgt[w];
                n0 += base[at] * wgt;
                n1 += base[at + 1] * wgt;
            }
            if (s.send == 0) {
                n0 = felt::zero() - n0;
                n1 = felt::zero() - n1;
            }
            FirstLayerCircuitValues values;
            values.numeratorZero = n0;
            values.numeratorOne = n1;
            values.denominatorZero = d0;
            values.denominatorOne = d1;
            store_first_values(numeratorValues, denominatorValues, restrictedIndex, outputHeight,
                               values);
        } else {
            const GkrInput zeroValue = interaction_value(j, i << 1, interactions, preprocessed,
                                                         mainTrace, alpha, p.beta, traceHeight);
            const GkrInput oneValue = interaction_value(j, (i << 1) + 1, interactions,
                                                        preprocessed, mainTrace, alpha, p.beta,
                                                        traceHeight);
            FirstLayerCircuitValues values;
            values.numeratorZero = zeroValue.numerator;
            values.numeratorOne = oneValue.numerator;
            values.denominatorZero = zeroValue.denominator;
            values.denominatorOne = oneValue.denominator;
            store_first_values(numeratorValues, denominatorValues, restrictedIndex, outputHeight,
                               values);
        }

        // The column index, once per pair of points.
        if (parity == 0) {
            colIndex[restrictedIndex >> 1] = uint(colIdx);
        }
    }
}
