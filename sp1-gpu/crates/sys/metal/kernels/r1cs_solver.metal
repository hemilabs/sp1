// The GPU R1CS solver of the Metal backend (docs/metal-port/PLAN.md section 6, wave 5, item B1;
// notes/B1.md): gnark's `R1CS.Solve` for SP1's Groth16 wrap circuit, on the circuit data that
// `r1cs_solve_plan prep-circuit-prod` writes. The host side is `src/metal/r1cs.rs`.
//
// MSL port of `lib/r1cs/r1cs_solver.cu` (CUDA) and its HIP per-layer variant
// (`lib/r1cs/r1cs_solver.hip.cu`, `pl_hint_kernel` / `pl_warp_kernel` / `pl_emit_kernel`):
// - CUDA runs one cooperative kernel over the 135,583 layers with a grid sync between the hint
//   phase and the R1C phase of each layer (`r1cs_solver.cu:424` in PLAN terms, the `g.sync()`s).
//   Apple GPUs have no grid sync and no forward-progress guarantee across threadgroups (PLAN 4.9),
//   so the sync becomes a multi-pass dispatch: `r1cs_hint_layer` and `r1cs_r1c_layer` run once per
//   layer (the serial compute encoder orders them, PLAN 3.5), as HIP's per-layer mode does.
// - Runs of small consecutive layers (most of the circuit's layers hold one to a few dozen R1Cs)
//   run in ONE threadgroup instead (`r1cs_solve_run`): its threads walk the run's layers in order
//   with `threadgroup_barrier(mem_flags::mem_device)` between the phases, in uniform control flow.
//   That is a barrier inside one threadgroup, which Metal defines, not a grid sync.
// - `r1cs_emit_abc` is CUDA's post-solve pass: A, B, C of every R1C, canonical, at gnark's
//   declaration index. It also checks the R1Cs that solve nothing (loc 0, A*B = C): the host
//   orders each layer's solving R1Cs first and the layer passes solve only those, so the 7.4 M
//   checks of SP1's circuit leave the layer-by-layer critical path. `r1cs_coeff_inv` (new)
//   inverts the coefficient table once per circuit.
//
// The solve is latency-bound (135,583 dependent layers, a few R1Cs each), so the arithmetic on
// its path is chosen for single-thread latency (notes/B1.md "Latency"): B0's `mul_nc` (about
// 0.7 us against 1.3 us for `Mont::operator*`), no multiply for coefficients 1 and -1 (60 % of
// the terms) and none for a product with one, the three sums of an R1C walked in one loop and
// reduced in one interleaved pass of only the xor steps that can meet a non-zero lane, a binary
// (Kaliski) inverse instead of Fermat's (about 60 us against 1.3 ms), and KoalaBear in F1's
// 32-bit Montgomery kb31_t instead of 64-bit `%`. Every one gives the same value.
//
// What is the same as CUDA: the wire-format structs, one simdgroup (CUDA: warp) per R1C with the
// lanes striding the terms, a 5-step xor-shuffle sum (CUDA `__shfl_xor_sync`), one thread per
// hint call, the hint formulas of `koalabear_stub.c`.
//
// Where this follows gnark (constraint/bn254/solver.go `solveR1C`, `divByCoeff`, the hints) and
// CUDA does not (notes/B1.md "Semantics"):
// - Unknown in L (R) with B (A) = 0: gnark checks A*B = C (that is, C = 0) and sets the wire to 0;
//   CUDA inverts 0 (giving 0) and stores -A (-B). Here: gnark's rule, C != 0 is an error.
// - Division by the coefficient with id 0: gnark panics; CUDA stores 0. Here: an error.
// - koalabear InvEHint / InvFHint / ReduceHint read their inputs mod p in full (gnark: big.Int Mod);
//   CUDA reduces the low 64 bits only for InvEHint. SplitLimbsHint with an input >= p is an error in
//   gnark; CUDA splits the low 64 bits. Here: gnark's results, and the error.
// - An unknown hint kind, or a hint with the wrong number of inputs or outputs, is an error here
//   (CUDA skips it silently; the prep tool already refuses unknown kinds).
// - Errors are recorded as the smallest failing (layered) R1C index and hint call index, so the
//   report is the same run to run (CUDA: the first CAS winner).
//
// Translation notes (PLAN section 4):
// - Each kernel takes one `constant P& p [[buffer(0)]]` (PLAN 3.3); no fault word (a bad witness is
//   an ordinary solve error reported through `err`, not a device fault that poisons the process).
// - No threadgroup memory, no simdgroup_barrier: lanes exchange only through simd_shuffle_xor, and
//   the run kernel orders device memory with threadgroup_barrier(mem_device) in uniform control
//   flow (the M2 hard rule of risc0 f402661b0).
// - BN254 Fr is B0's `bn254::Fr` (bn254/bn254.h: 8 x 32-bit limbs, Montgomery, gnark's layout:
//   coeffs.bin and the wires are gnark's fr.Element bytes). Multiplies are `mul_nc`, whose
//   32x32->64-bit multiply-accumulates are 64-bit integer adds (no 64-bit multiply); the divisions
//   by p of the koalabear hints are 64-bit integer divisions (8 per input).
// - Every limb index is a compile-time constant (SP1_UNROLL*), so no Fr lives in private memory.
#include <metal_stdlib>

#include "bn254/bn254.h"
#include "bn254/bn254_fast.h"
#include "fields/kb31.h"

using namespace metal;
using bn254::Fr;

namespace r1cs {

// ---- Wire formats (`r1cs_solver.cu` R1CDesc / Term / HintCall; Go `emitProdCircuit`) ----------

struct Term {
    uint cid;
    uint vid;
};

// R1CDesc: 8 words, then loc (u8) and 3 pad bytes: 36 bytes.
struct Desc {
    uint l_off, l_cnt;
    uint r_off, r_cnt;
    uint o_off, o_cnt;
    uint out_coeff;
    uint out_wire;
    uint loc_pad;  // loc in the low byte: 0 verify, 1 L, 2 R, 3 O
};

// HintCall: kind (u8) and 3 pad bytes, then 4 words: 20 bytes.
struct HintCall {
    uint kind_pad;  // kind in the low byte
    uint n_inputs;
    uint n_outputs;
    uint first_le;
    uint out_first;
};

// The error words (`err`, 4 x u32, set to {~0, 0, ~0, 0} before a solve).
constant constexpr uint ERR_R1C_MIN = 0;   // smallest failing layered R1C index
constant constexpr uint ERR_BITS = 1;      // OR of the ERR_* reasons
constant constexpr uint ERR_HINT_MIN = 2;  // smallest failing hint call index

constant constexpr uint ERR_UNSATISFIED = 1;  // A*B != C (verify, or a zero divisor)
constant constexpr uint ERR_COEFF_ZERO = 2;   // division by the coefficient with id 0
constant constexpr uint ERR_HINT_INPUT = 4;   // SplitLimbsHint input >= p
constant constexpr uint ERR_HINT_SHAPE = 8;   // unknown kind, or wrong input/output count

constant constexpr ulong KB_P = 2130706433ul;  // KoalaBear p = 2^31 - 2^24 + 1
constant constexpr uint KB_W = 3u;             // x^4 = 3

// gnark's constant coefficient ids (constraint.CoeffIdZero, CoeffIdOne, CoeffIdMinusOne).
constant constexpr uint COEFF_ZERO = 0;
constant constexpr uint COEFF_ONE = 1;
constant constexpr uint COEFF_MINUS_ONE = 3;

#define R1CS_FN static inline __attribute__((always_inline))

// ---- Fr loads and stores (two 16-byte words per element) ------------------------------------

R1CS_FN Fr load(device const uint4* v, uint i) {
    const uint4 a = v[2 * i];
    const uint4 b = v[2 * i + 1];
    Fr r;
    r.l[0] = a.x;
    r.l[1] = a.y;
    r.l[2] = a.z;
    r.l[3] = a.w;
    r.l[4] = b.x;
    r.l[5] = b.y;
    r.l[6] = b.z;
    r.l[7] = b.w;
    return r;
}

R1CS_FN void store(device uint4* v, uint i, Fr x) {
    v[2 * i] = uint4(x.l[0], x.l[1], x.l[2], x.l[3]);
    v[2 * i + 1] = uint4(x.l[4], x.l[5], x.l[6], x.l[7]);
}

R1CS_FN void record(device atomic_uint* err, uint slot, uint index, uint bits) {
    atomic_fetch_min_explicit(&err[slot], index, memory_order_relaxed);
    atomic_fetch_or_explicit(&err[ERR_BITS], bits, memory_order_relaxed);
}

// ---- Small integers and KoalaBear (koalabear_stub.c) ------------------------------------------

// v (< 2^64) as an Fr element (Montgomery form): `fr_from_u64`.
R1CS_FN Fr fr_from_u64(ulong v) {
    Fr c = Fr::zero();
    c.l[0] = uint(v);
    c.l[1] = uint(v >> 32);
    return bn254::mul_nc<bn254::FrParams>(c, Fr::rr());
}

// The canonical integer `can` (8 limbs, from_mont) divided by p: quotient limbs in q, remainder
// returned (`divrem_256_by_u32`).
R1CS_FN uint divrem_p(Fr can, thread Fr& q) {
    ulong rem = 0;
    SP1_UNROLL8(k_, {
        constexpr int i = 7 - k_;
        const ulong cur = (rem << 32) | ulong(can.l[i]);
        q.l[i] = uint(cur / KB_P);
        rem = cur % KB_P;
    })
    return uint(rem);
}

// koalabearinv: 0 -> 0 (koalabear_stub.c; SP1's Rust koalabearinv panics on 0). kb31_t (F1's
// 32-bit Montgomery KoalaBear) instead of the stub's 64-bit `%` arithmetic: the same field
// values, without emulated 64-bit multiplies and divisions on the latency-bound hint path.
R1CS_FN uint kb_inv(uint a) { return kb31_t::from_canonical_u32(a).reciprocal().as_canonical_u32(); }

// ---- BN254 Fr helpers for the latency-bound solve path ---------------------------------------

// Montgomery multiplication: B0's `mul_nc` (gnark's no-carry CIOS with 32x32->64-bit
// multiply-accumulates, bn254_fast.h), the same value as `Mont::operator*` for canonical inputs.
// Measured here at about 0.7 us of single-thread latency against 1.3 us for operator* (notes/B1.md):
// the solve is latency-bound (one thread or one simdgroup per R1C, layer after layer).
R1CS_FN Fr mul(Fr a, Fr b) { return bn254::mul_nc<bn254::FrParams>(a, b); }
R1CS_FN Fr to_mont(Fr x) { return mul(x, Fr::rr()); }
R1CS_FN Fr from_mont(Fr x) {
    Fr one_raw = Fr::zero();
    one_raw.l[0] = 1;
    return mul(x, one_raw);
}

// 2 * x mod P for x < P (raw limbs).
R1CS_FN Fr fr_dbl(Fr x) { return x + x; }

// Raw 256-bit helpers on the limbs of an Fr container (no reduction).
R1CS_FN bool raw_is_even(Fr x) { return (x.l[0] & 1u) == 0; }
R1CS_FN bool raw_is_zero(Fr x) { return x.is_zero(); }
R1CS_FN Fr raw_shr1(Fr x) {
    Fr r;
    SP1_UNROLL7(i, { r.l[i] = (x.l[i] >> 1) | (x.l[i + 1] << 31); })
    r.l[7] = x.l[7] >> 1;
    return r;
}
R1CS_FN Fr raw_shl1(Fr x) {
    Fr r;
    r.l[0] = x.l[0] << 1;
    SP1_UNROLL7(k_, { constexpr int i = k_ + 1; r.l[i] = (x.l[i] << 1) | (x.l[i - 1] >> 31); })
    return r;
}
R1CS_FN Fr raw_add(Fr a, Fr b) {
    Fr r;
    uint c = 0;
    SP1_UNROLL8(i, { r.l[i] = bn254::addc(a.l[i], b.l[i], c, c); })
    return r;
}
R1CS_FN Fr raw_sub(Fr a, Fr b) {
    Fr r;
    uint br = 0;
    SP1_UNROLL8(i, { r.l[i] = bn254::subb(a.l[i], b.l[i], br, br); })
    return r;
}
// a > b as unsigned 256-bit integers.
R1CS_FN bool raw_gt(Fr a, Fr b) {
    uint br = 0;
    SP1_UNROLL8(i, { (void)bn254::subb(b.l[i], a.l[i], br, br); })
    return br != 0;
}
R1CS_FN Fr raw_p() { Fr r; SP1_UNROLL8(i, { r.l[i] = bn254::FR_P[i]; }) return r; }

// x^-1 in Montgomery form (input aR, output a^-1 R), 0 -> 0: Kaliski's almost-Montgomery inverse
// (phase 1 gives r = x^-1 2^k mod P, 254 <= k <= 508), then 512 - k modular doublings
// (x^-1 2^512 = a^-1 R). Shifts, additions and comparisons on 8 limbs only: about 10x less
// latency than Fermat's 256 squarings and ~128 multiplies (Mont::inv), which one thread pays per
// solved division and InvZeroHint on the critical path. Same value as Mont::inv (an inverse is
// unique); the tests compare every result with gnark and the CPU.
R1CS_FN Fr fr_inv(Fr x) {
    if (x.is_zero()) return Fr::zero();
    const Fr p = raw_p();
    Fr u = p, v = x, r = Fr::zero(), s = Fr::zero();
    s.l[0] = 1;
    uint k = 0;
    // @sp1-loop: binary GCD steps on four by-value 8-limb values, at most 2 * 254 iterations
    while (!raw_is_zero(v)) {
        if (raw_is_even(u)) {
            u = raw_shr1(u);
            s = raw_shl1(s);
        } else if (raw_is_even(v)) {
            v = raw_shr1(v);
            r = raw_shl1(r);
        } else if (raw_gt(u, v)) {
            u = raw_shr1(raw_sub(u, v));
            r = raw_add(r, s);
            s = raw_shl1(s);
        } else {
            v = raw_shr1(raw_sub(v, u));
            s = raw_add(s, r);
            r = raw_shl1(r);
        }
        ++k;
    }
    // r < 2P here; r mod P, then P - r = x^-1 2^k.
    if (!raw_gt(p, r)) r = raw_sub(r, p);
    r = r.is_zero() ? r : raw_sub(p, r);
    // @sp1-loop: modular doublings of one by-value element, 512 - k <= 258 iterations
    for (uint i = k; i < 512; ++i) r = fr_dbl(r);
    return r;
}

// a * b with the cheap cases (a or b is one) taken without a multiply. Same value.
R1CS_FN Fr fr_prod(Fr a, Fr b) {
    const Fr one = Fr::one();
    if (a == one) return b;
    if (b == one) return a;
    return mul(a, b);
}

// ---- Linear expressions -----------------------------------------------------------------------

// coeff * wire, without a multiply for gnark's constant coefficients 1 and -1 (about 60 % of the
// SP1 circuit's terms; 16 % have coefficient 0 and are skipped by the callers). The host checks
// that coefficients 0, 1, 2, 3 are gnark's 0, 1, 2, -1. Same value.
R1CS_FN Fr coeff_times(uint cid, Fr coeff, Fr w) {
    if (cid == COEFF_ONE) return w;
    if (cid == COEFF_MINUS_ONE) return w.neg();
    return mul(coeff, w);
}
R1CS_FN Fr term_value(Term t, device const uint4* coeffs, device const uint4* wires) {
    return coeff_times(t.cid, load(coeffs, t.cid), load(wires, t.vid));
}

// A, B, C of one R1C (lane 0 gets the sums; the other lanes' values are not used).
struct Abc {
    Fr a, b, c;
};

// The three sums sum(coeff * wire) over L, R and O of `d`, lanes striding by 32. The three
// expressions are walked in one loop with every load issued before any use (term ids, then
// coefficients and wires), so their memory latencies overlap: one thread's chain of dependent
// loads is most of an R1C's time. With `skip_*`, terms on wire `unset` (the unknown) are left out of
// that expression. Then the three simdgroup sums (CUDA `warp_reduce_fr`), interleaved per step,
// taking only the xor steps that can meet a non-zero lane (lanes >= count hold zero; the counts
// are the same on every lane, so the branches are uniform).
// One lane's terms of L, R and O at index i (term 0, unused, where an expression has no term i:
// in range whenever the R1C has a term at all).
struct Terms3 {
    Term l, r, o;
};

R1CS_FN Terms3 terms_at(Desc d, uint i, device const Term* terms) {
    const Term tl = terms[i < d.l_cnt ? d.l_off + i : 0];
    const Term tr = terms[i < d.r_cnt ? d.r_off + i : 0];
    const Term to = terms[i < d.o_cnt ? d.o_off + i : 0];
    return Terms3{tl, tr, to};
}

// `first` holds terms_at(d, lane), which the caller loads with the descriptor. The next
// iteration's terms are loaded before this one's wires are used.
R1CS_FN Abc abc_sums(Desc d,
                     uint lane,
                     uint skip_loc,
                     Terms3 first,
                     device const Term* terms,
                     device const uint4* coeffs,
                     device const uint4* wires) {
    const uint unset = d.out_wire;
    const uint n = max(d.l_cnt, max(d.r_cnt, d.o_cnt));
    Fr pa = Fr::zero(), pb = Fr::zero(), pc = Fr::zero();
    Terms3 cur = first;
    // Every lane runs the same iterations (the bound is the R1C's, not the lane's), so the shuffles
    // below are in uniform control flow: a lane-dependent trip count left the lanes unconverged
    // at the shuffles under MTL_SHADER_VALIDATION (sporadic wrong sums; Metal promises nothing
    // about reconvergence).
    // @sp1-loop: one term of each expression per iteration into by-value Fr values; uniform per simdgroup
    for (uint base = 0; base < n; base += 32) {
        const uint i = base + lane;
        const bool hl = i < d.l_cnt, hr = i < d.r_cnt, ho = i < d.o_cnt;
        const Term tl = cur.l, tr = cur.r, to = cur.o;
        if (base + 32 < n) cur = terms_at(d, i + 32, terms);
        const Fr wl = load(wires, tl.vid), wr = load(wires, tr.vid), wo = load(wires, to.vid);
        const Fr cl = load(coeffs, tl.cid), cr = load(coeffs, tr.cid), co = load(coeffs, to.cid);
        const bool ul = hl && tl.cid != COEFF_ZERO && !(skip_loc == 1 && tl.vid == unset);
        const bool ur = hr && tr.cid != COEFF_ZERO && !(skip_loc == 2 && tr.vid == unset);
        const bool uo = ho && to.cid != COEFF_ZERO && !(skip_loc == 3 && to.vid == unset);
        if (ul) pa = pa + coeff_times(tl.cid, cl, wl);
        if (ur) pb = pb + coeff_times(tr.cid, cr, wr);
        if (uo) pc = pc + coeff_times(to.cid, co, wo);
    }
#define R1CS_SHUFFLE3_STEP(off)                                                                   \
    {                                                                                             \
        Fr oa, ob, oc;                                                                            \
        SP1_UNROLL8(i, {                                                                          \
            oa.l[i] = simd_shuffle_xor(pa.l[i], ushort(off));                                     \
            ob.l[i] = simd_shuffle_xor(pb.l[i], ushort(off));                                     \
            oc.l[i] = simd_shuffle_xor(pc.l[i], ushort(off));                                     \
        })                                                                                        \
        if (d.l_cnt > off) pa = pa + oa;                                                          \
        if (d.r_cnt > off) pb = pb + ob;                                                          \
        if (d.o_cnt > off) pc = pc + oc;                                                          \
    }
    if (n > 16) R1CS_SHUFFLE3_STEP(16)
    if (n > 8) R1CS_SHUFFLE3_STEP(8)
    if (n > 4) R1CS_SHUFFLE3_STEP(4)
    if (n > 2) R1CS_SHUFFLE3_STEP(2)
    if (n > 1) R1CS_SHUFFLE3_STEP(1)
#undef R1CS_SHUFFLE3_STEP
    return Abc{pa, pb, pc};
}

// Serial sum(coeff * wire) over terms [off, off + cnt) (one thread).
R1CS_FN Fr serial_sum(device const Term* terms,
                      uint off,
                      uint cnt,
                      device const uint4* coeffs,
                      device const uint4* wires) {
    Fr acc = Fr::zero();
    // @sp1-loop: one term per iteration into a by-value Fr, no private array
    for (uint k = 0; k < cnt; ++k) {
        const Term t = terms[off + k];
        if (t.cid == COEFF_ZERO) continue;
        acc = acc + term_value(t, coeffs, wires);
    }
    return acc;
}

// Serial sum(coeff * wire) of hint input expression `le` (one thread).
R1CS_FN Fr eval_le(uint le,
                   device const uint* le_off,
                   device const Term* le_terms,
                   device const uint4* coeffs,
                   device const uint4* wires) {
    const uint start = le_off[le];
    return serial_sum(le_terms, start, le_off[le + 1] - start, coeffs, wires);
}

// ---- One R1C (all 32 lanes of a simdgroup; lane 0 writes) -------------------------------------

R1CS_FN void solve_r1c(Desc d,
                       Terms3 first,
                       uint index,
                       uint lane,
                       device const Term* terms,
                       device const uint4* coeffs,
                       device const uint4* coeff_inv,
                       device uint4* wires,
                       device atomic_uint* err) {
    const uint loc = d.loc_pad & 0xffu;
    const uint unset = d.out_wire;
    const Abc s = abc_sums(d, lane, loc, first, terms, coeffs, wires);
    const Fr a = s.a, b = s.b, c = s.c;
    if (lane != 0) return;

    if (loc == 0) {
        if (fr_prod(a, b) != c) record(err, ERR_R1C_MIN, index, ERR_UNSATISFIED);
        return;
    }
    Fr wire = Fr::zero();
    if (loc == 3) {
        wire = fr_prod(a, b) - c;
    } else if (loc == 1 || loc == 2) {
        const Fr div = loc == 1 ? b : a;
        const Fr part = loc == 1 ? a : b;
        if (div.is_zero()) {
            // gnark: wire stays 0, after checking A*B = C, i.e. C = 0.
            if (!c.is_zero()) record(err, ERR_R1C_MIN, index, ERR_UNSATISFIED);
        } else {
            wire = fr_prod(c, fr_inv(div)) - part;
        }
    } else {
        record(err, ERR_R1C_MIN, index, ERR_HINT_SHAPE);
        return;
    }
    // gnark divByCoeff: the term is coeff * wire.
    const uint cid = d.out_coeff;
    if (cid == COEFF_ZERO) {
        record(err, ERR_R1C_MIN, index, ERR_COEFF_ZERO);
        return;
    }
    if (cid == COEFF_MINUS_ONE) {
        wire = wire.neg();
    } else if (cid != COEFF_ONE) {
        wire = mul(wire, load(coeff_inv, cid));
    }
    store(wires, unset, wire);
}

// ---- One hint call (one thread) ---------------------------------------------------------------

R1CS_FN void solve_hint(HintCall h,
                        uint index,
                        device const uint* le_off,
                        device const Term* le_terms,
                        device const uint4* coeffs,
                        device uint4* wires,
                        device atomic_uint* err) {
    const uint kind = h.kind_pad & 0xffu;
    const uint n_out = h.n_outputs;
    const uint out0 = h.out_first;
    device const uint4* w = wires;
    // Inputs and outputs per kind: nBits 1 -> any, InvZero 1 -> 1, SplitLimbs 1 -> 2,
    // Reduce 1 -> 2, InvF 1 -> 1, InvE 4 -> 4.
    const bool shape_ok = (kind == 0 && h.n_inputs == 1) ||
                          (kind == 1 && h.n_inputs == 1 && n_out == 1) ||
                          (kind == 2 && h.n_inputs == 1 && n_out == 2) ||
                          (kind == 3 && h.n_inputs == 1 && n_out == 2) ||
                          (kind == 4 && h.n_inputs == 1 && n_out == 1) ||
                          (kind == 5 && h.n_inputs == 4 && n_out == 4);
    if (!shape_ok) {
        record(err, ERR_HINT_MIN, index, ERR_HINT_SHAPE);
        return;
    }
    const Fr in0 = eval_le(h.first_le, le_off, le_terms, coeffs, w);

    switch (kind) {
    case 0: {  // bits.nBits: results[i] = bit i of the input
        const Fr can = from_mont(in0);
        const Fr one = Fr::one();
        const Fr zero = Fr::zero();
        // @sp1-loop: (the bit loop inside this unrolled word loop) one output bit per iteration, scalars only
        SP1_UNROLL8(k, {
            const uint word = can.l[k];
            for (uint b = 0; b < 32; ++b) {
                const uint i = uint(k) * 32 + b;
                if (i >= n_out) break;
                store(wires, out0 + i, ((word >> b) & 1u) ? one : zero);
            }
        })
        // @sp1-loop: bits above 255 of a 254-bit value are zero; scalars only
        for (uint i = 256; i < n_out; ++i) store(wires, out0 + i, zero);
        break;
    }
    case 1: {  // solver.InvZeroHint: 1/x, 0 -> 0
        store(wires, out0, fr_inv(in0));
        break;
    }
    case 2: {  // koalabear.SplitLimbsHint: (x mod 2^24, x / 2^24); x >= p is an error
        const Fr can = from_mont(in0);
        uint high = 0;
        SP1_UNROLL7(k_, { high |= can.l[k_ + 1]; })
        if (high != 0 || ulong(can.l[0]) >= KB_P) {
            record(err, ERR_HINT_MIN, index, ERR_HINT_INPUT);
            return;
        }
        store(wires, out0, fr_from_u64(can.l[0] & 0xFFFFFFu));
        store(wires, out0 + 1, fr_from_u64(can.l[0] >> 24));
        break;
    }
    case 3: {  // koalabear.ReduceHint: (x / p, x mod p)
        Fr q = Fr::zero();
        const uint r = divrem_p(from_mont(in0), q);
        store(wires, out0, to_mont(q));
        store(wires, out0 + 1, fr_from_u64(r));
        break;
    }
    case 4: {  // koalabear.InvFHint: (x mod p)^-1 in KoalaBear, 0 -> 0
        Fr q = Fr::zero();
        const uint r = divrem_p(from_mont(in0), q);
        store(wires, out0, fr_from_u64(kb_inv(r)));
        break;
    }
    case 5: {  // koalabear.InvEHint: inverse in KoalaBear[x]/(x^4 - 3) (koalabear_stub.c's formula)
        Fr q = Fr::zero();
        const kb31_t a0 = kb31_t::from_canonical_u32(divrem_p(from_mont(in0), q));
        const kb31_t a1 = kb31_t::from_canonical_u32(
            divrem_p(from_mont(eval_le(h.first_le + 1, le_off, le_terms, coeffs, w)), q));
        const kb31_t a2 = kb31_t::from_canonical_u32(
            divrem_p(from_mont(eval_le(h.first_le + 2, le_off, le_terms, coeffs, w)), q));
        const kb31_t a3 = kb31_t::from_canonical_u32(
            divrem_p(from_mont(eval_le(h.first_le + 3, le_off, le_terms, coeffs, w)), q));
        const kb31_t W = kb31_t::from_canonical_u32(uint(KB_W));
        // norm = conjugate(e) * e, in the quadratic subfield: (n0, n1)
        const kb31_t norm0 = a0 * a0 + W * (a2 * a2) - W * ((a1 * a3) + (a1 * a3));
        const kb31_t norm1 = ((a0 * a2) + (a0 * a2)) - a1 * a1 - W * (a3 * a3);
        // quad_inv(norm) = (n0 - n1 X) / (n0^2 - W n1^2)
        const kb31_t ni = (norm0 * norm0 - W * (norm1 * norm1)).reciprocal();
        const kb31_t inv0 = norm0 * ni;
        const kb31_t inv1 = -(norm1 * ni);
        // quad_mul(even, inv), quad_mul(odd, inv); e^-1 = (e0, -o0, e1, -o1)
        const kb31_t e0 = a0 * inv0 + W * (a2 * inv1);
        const kb31_t e1 = a0 * inv1 + a2 * inv0;
        const kb31_t o0 = a1 * inv0 + W * (a3 * inv1);
        const kb31_t o1 = a1 * inv1 + a3 * inv0;
        store(wires, out0, fr_from_u64(e0.as_canonical_u32()));
        store(wires, out0 + 1, fr_from_u64((-o0).as_canonical_u32()));
        store(wires, out0 + 2, fr_from_u64(e1.as_canonical_u32()));
        store(wires, out0 + 3, fr_from_u64((-o1).as_canonical_u32()));
        break;
    }
    default:
        break;
    }
}

}  // namespace r1cs

// ---------------------------------------------------------------------------------------------
// r1cs_coeff_inv: coeff_inv[i] = coeffs[i]^-1 (0 -> 0), once per circuit.
// ---------------------------------------------------------------------------------------------

struct R1csCoeffInvParams {
    device const uint4* coeffs;
    device uint4* coeff_inv;
    uint count;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void r1cs_coeff_inv(constant R1csCoeffInvParams& p [[buffer(0)]],
                           uint tid [[thread_position_in_grid]],
                           uint threads [[threads_per_grid]]) {
    // @sp1-loop: grid-stride over coefficients, one by-value Fr each
    for (uint i = tid; i < p.count; i += threads) {
        r1cs::store(p.coeff_inv, i, r1cs::fr_inv(r1cs::load(p.coeffs, i)));
    }
}

// ---------------------------------------------------------------------------------------------
// r1cs_hint_layer: the hint calls [first, first + count) of one layer, one thread each
// (HIP `pl_hint_kernel`).
// ---------------------------------------------------------------------------------------------

struct R1csHintLayerParams {
    device const r1cs::HintCall* calls;
    device const uint* le_off;
    device const r1cs::Term* le_terms;
    device const uint4* coeffs;
    device uint4* wires;
    device atomic_uint* err;
    uint first;
    uint count;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void r1cs_hint_layer(constant R1csHintLayerParams& p [[buffer(0)]],
                            uint tid [[thread_position_in_grid]],
                            uint threads [[threads_per_grid]]) {
    // @sp1-loop: grid-stride over the layer's hint calls (one thread each)
    for (uint i = tid; i < p.count; i += threads) {
        const uint idx = p.first + i;
        r1cs::solve_hint(p.calls[idx], idx, p.le_off, p.le_terms, p.coeffs, p.wires, p.err);
    }
}

// ---------------------------------------------------------------------------------------------
// r1cs_r1c_layer: the R1Cs [first, first + count) of one layer, one simdgroup each
// (HIP `pl_warp_kernel`).
// ---------------------------------------------------------------------------------------------

struct R1csR1cLayerParams {
    device const r1cs::Desc* descs;
    device const r1cs::Term* terms;
    device const uint4* coeffs;
    device const uint4* coeff_inv;
    device uint4* wires;
    device atomic_uint* err;
    uint first;
    uint count;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void r1cs_r1c_layer(constant R1csR1cLayerParams& p [[buffer(0)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint groups [[threadgroups_per_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint sgs [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint n_sg = groups * sgs;
    // @sp1-loop: grid-stride over the layer's R1Cs, uniform per simdgroup (the shuffles need all lanes)
    for (uint i = group * sgs + sg; i < p.count; i += n_sg) {
        const uint idx = p.first + i;
        const r1cs::Desc d = p.descs[idx];
        r1cs::solve_r1c(d, r1cs::terms_at(d, lane, p.terms), idx, lane, p.terms, p.coeffs,
                        p.coeff_inv, p.wires, p.err);
    }
}

// ---------------------------------------------------------------------------------------------
// r1cs_solve_run: the layers [first_layer, end_layer) in ONE threadgroup (a run of small
// layers): per layer the hint calls, a device-memory threadgroup barrier, the R1Cs, a barrier.
// layer_hints[L] = (first call, count), layer_descs[L] = (first R1C, count).
// ---------------------------------------------------------------------------------------------

struct R1csSolveRunParams {
    device const uint2* layer_hints;
    device const uint2* layer_descs;
    device const r1cs::HintCall* calls;
    device const uint* le_off;
    device const r1cs::Term* le_terms;
    device const r1cs::Desc* descs;
    device const r1cs::Term* terms;
    device const uint4* coeffs;
    device const uint4* coeff_inv;
    device uint4* wires;
    device atomic_uint* err;
    uint first_layer;
    uint end_layer;
};

[[max_total_threads_per_threadgroup(1024)]]
kernel void r1cs_solve_run(constant R1csSolveRunParams& p [[buffer(0)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint threads [[threads_per_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint sgs [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // @sp1-loop: one layer per iteration, uniform across the threadgroup (barriers inside)
    for (uint L = p.first_layer; L < p.end_layer; ++L) {
        const uint2 hl = p.layer_hints[L];
        // @sp1-loop: the layer's hint calls, one thread each
        for (uint i = tid; i < hl.y; i += threads) {
            const uint idx = hl.x + i;
            r1cs::solve_hint(p.calls[idx], idx, p.le_off, p.le_terms, p.coeffs, p.wires, p.err);
        }
        threadgroup_barrier(mem_flags::mem_device);
        const uint2 dl = p.layer_descs[L];
        // @sp1-loop: the layer's solving R1Cs, one simdgroup each (uniform per simdgroup)
        for (uint i = sg; i < dl.y; i += sgs) {
            const uint idx = dl.x + i;
            const r1cs::Desc d = p.descs[idx];
            r1cs::solve_r1c(d, r1cs::terms_at(d, lane, p.terms), idx, lane, p.terms, p.coeffs,
                            p.coeff_inv, p.wires, p.err);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ---------------------------------------------------------------------------------------------
// r1cs_emit_abc: A, B, C of every R1C (full sums over the solved wires), canonical (out of
// Montgomery form), at gnark's declaration index decl[i] (CUDA's post-solve pass,
// `emit_abc_warp` / HIP `pl_emit_kernel`), when `write`; and the checks (loc 0: A*B = C), which
// the host keeps out of the layer passes.
// ---------------------------------------------------------------------------------------------

struct R1csEmitAbcParams {
    device const r1cs::Desc* descs;
    device const r1cs::Term* terms;
    device const uint4* coeffs;
    device const uint4* wires;
    device const uint* decl;
    device uint4* out_a;
    device uint4* out_b;
    device uint4* out_c;
    device atomic_uint* err;
    uint count;
    uint write;
};

// One thread per R1C (a throughput pass; no simdgroup functions). The simdgroup form (abc_sums,
// as the layer passes use it) gave sporadic wrong sums here under MTL_SHADER_VALIDATION, which
// the serial form does not (notes/B1.md "G-VAL").
[[max_total_threads_per_threadgroup(256)]]
kernel void r1cs_emit_abc(constant R1csEmitAbcParams& p [[buffer(0)]],
                          uint tid [[thread_position_in_grid]],
                          uint threads [[threads_per_grid]]) {
    // @sp1-loop: grid-stride over all R1Cs, one thread each
    for (uint i = tid; i < p.count; i += threads) {
        const r1cs::Desc d = p.descs[i];
        const Fr a = r1cs::serial_sum(p.terms, d.l_off, d.l_cnt, p.coeffs, p.wires);
        const Fr b = r1cs::serial_sum(p.terms, d.r_off, d.r_cnt, p.coeffs, p.wires);
        const Fr c = r1cs::serial_sum(p.terms, d.o_off, d.o_cnt, p.coeffs, p.wires);
        if ((d.loc_pad & 0xffu) == 0 && r1cs::fr_prod(a, b) != c) {
            r1cs::record(p.err, r1cs::ERR_R1C_MIN, i, r1cs::ERR_UNSATISFIED);
        }
        if (p.write != 0) {
            const uint o = p.decl[i];
            r1cs::store(p.out_a, o, r1cs::from_mont(a));
            r1cs::store(p.out_b, o, r1cs::from_mont(b));
            r1cs::store(p.out_c, o, r1cs::from_mont(c));
        }
    }
}
