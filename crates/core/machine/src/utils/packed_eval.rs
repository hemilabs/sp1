//! A packed (SIMD) row checker for SP1 base traces: every AIR constraint of a chip on
//! every row, and the chip's share of the shard's LogUp sum, in ONE pass over the rows.
//!
//! The constraints are the chips' own `Air::eval`, the same code the debug folder
//! (`sp1_hypercube::debug_constraints`) and the CPU zerocheck (`ConstraintSumcheckFolder`) run, with
//! `Expr = Var = F::Packing`: one `eval` checks `P::WIDTH` consecutive rows (8 KoalaBear lanes on
//! x86-64-v3, 16 with AVX-512). Every SP1 AIR is single-row, so the rows are the hypercube points the
//! zerocheck sums over and no extended domain, commitment or challenge is needed. Each
//! `assert_zero` ORs the raw lane bits (KoalaBear is a canonical Montgomery `u32`, zero is 0), so the
//! check is exact: a lane is flagged iff some constraint value is a non-zero field element.
//!
//! The LogUp share: for challenges `alpha, betas` (drawn by the caller AFTER the record is fixed,
//! from a CSPRNG: a Schwartz-Zippel test, not Fiat-Shamir), the sum over rows of
//! `sum_sends m/fp - sum_receives m/fp` with `fp = alpha + betas[0]*kind + sum_i betas[i+1]*v_i`,
//! exactly the fingerprints `LogUpGkrVerifier::verify_public_values` builds, so a shard balances iff
//! the chips' sums plus the public values' digest add to zero (what the GKR output claim proves).
//! It reads the same gathered packed rows as the constraint check (the fusion), and skips an
//! interaction for a group of rows whose multiplicities are all zero.
//!
//! On 1e8-cycle traces the constraint part agrees with the debug folder on every row and takes
//! 7-8x less CPU on x86-64-v3.

use std::marker::PhantomData;

use rayon::prelude::*;
use slop_air::{
    Air, AirBuilder, AirBuilderWithPublicValues, ExtensionBuilder, PairBuilder, PairCol,
    PermutationAirBuilder,
};
use slop_algebra::{
    extension::BinomialExtensionField, AbstractExtensionField, AbstractField, Field, PackedField,
    PackedValue,
};
use slop_matrix::dense::RowMajorMatrixView;
use sp1_hypercube::{
    air::{EmptyMessageBuilder, MachineAir},
    Chip,
};
use sp1_primitives::{SP1ExtensionField, SP1Field};

use crate::{air::TrivialOperationBuilder, riscv::RiscvAir};

type F = SP1Field;
type EF = SP1ExtensionField;
/// The packed field of this build (`F::Packing`).
pub type P = <F as Field>::Packing;
type PE = BinomialExtensionField<P, 4>;

/// The packed checking folder. `TRACK` records the indices of failing constraints (with `Q = F`,
/// to name the constraints of a flagged row).
pub struct PackedFolder<'a, Q: PackedField<Scalar = F>, const TRACK: bool> {
    main: RowMajorMatrixView<'a, Q>,
    preprocessed: RowMajorMatrixView<'a, Q>,
    public_values: &'a [F],
    /// Per lane: the OR of every constraint value's raw bits (non-zero = the row fails).
    pub fail: [u32; 16],
    idx: usize,
    /// With `TRACK`: the indices of the failing constraints (lane 0).
    pub failed: Vec<usize>,
    _p: PhantomData<Q>,
}

impl<'a, Q: PackedField<Scalar = F>, const TRACK: bool> PackedFolder<'a, Q, TRACK> {
    /// A folder over one packed row (`main`, `pre`).
    pub fn new(main: &'a [Q], pre: &'a [Q], public_values: &'a [F]) -> Self {
        Self {
            main: RowMajorMatrixView::new_row(main),
            preprocessed: RowMajorMatrixView::new_row(pre),
            public_values,
            fail: [0; 16],
            idx: 0,
            failed: Vec::new(),
            _p: PhantomData,
        }
    }

    #[inline(always)]
    fn mark(&mut self, x: Q) {
        let s = x.as_slice();
        let mut any = 0u32;
        for (l, v) in s.iter().enumerate().take(Q::WIDTH) {
            // SAFETY: KoalaBear is a `repr(transparent)` `u32` in canonical Montgomery form, and
            // zero is 0.
            let raw: u32 = unsafe { core::mem::transmute_copy::<F, u32>(v) };
            self.fail[l] |= raw;
            any |= raw;
        }
        if TRACK {
            if any != 0 {
                self.failed.push(self.idx);
            }
            self.idx += 1;
        }
    }
}

impl<'a, Q: PackedField<Scalar = F>, const TRACK: bool> AirBuilder for PackedFolder<'a, Q, TRACK> {
    type F = F;
    type Expr = Q;
    type Var = Q;
    type M = RowMajorMatrixView<'a, Q>;

    fn main(&self) -> Self::M {
        self.main
    }
    fn is_first_row(&self) -> Self::Expr {
        unimplemented!("SP1 AIRs are single-row")
    }
    fn is_last_row(&self) -> Self::Expr {
        unimplemented!("SP1 AIRs are single-row")
    }
    fn is_transition_window(&self, _size: usize) -> Self::Expr {
        unimplemented!("SP1 AIRs are single-row")
    }
    #[inline(always)]
    fn assert_zero<I: Into<Self::Expr>>(&mut self, x: I) {
        self.mark(x.into());
    }
    #[inline(always)]
    fn assert_one<I: Into<Self::Expr>>(&mut self, x: I) {
        self.mark(x.into() - Q::one());
    }
    #[inline(always)]
    fn assert_eq<I1: Into<Self::Expr>, I2: Into<Self::Expr>>(&mut self, x: I1, y: I2) {
        self.mark(x.into() - y.into());
    }
}

impl<Q: PackedField<Scalar = F>, const TRACK: bool> PairBuilder for PackedFolder<'_, Q, TRACK> {
    fn preprocessed(&self) -> Self::M {
        self.preprocessed
    }
}

impl<Q: PackedField<Scalar = F>, const TRACK: bool> AirBuilderWithPublicValues
    for PackedFolder<'_, Q, TRACK>
{
    type PublicVar = F;
    fn public_values(&self) -> &[Self::PublicVar] {
        self.public_values
    }
}

impl<Q: PackedField<Scalar = F>, const TRACK: bool> ExtensionBuilder for PackedFolder<'_, Q, TRACK>
where
    BinomialExtensionField<Q, 4>: AbstractExtensionField<Q, F = EF>,
{
    type EF = EF;
    type ExprEF = BinomialExtensionField<Q, 4>;
    type VarEF = BinomialExtensionField<Q, 4>;
    fn assert_zero_ext<I: Into<Self::ExprEF>>(&mut self, x: I) {
        // The debug folder panics here (core traces are base field): flag every coefficient.
        let x: Self::ExprEF = x.into();
        for c in AbstractExtensionField::<Q>::as_base_slice(&x) {
            self.mark(*c);
        }
    }
}

impl<'a, Q: PackedField<Scalar = F>, const TRACK: bool> PermutationAirBuilder
    for PackedFolder<'a, Q, TRACK>
where
    BinomialExtensionField<Q, 4>: AbstractExtensionField<Q, F = EF>,
{
    type MP = RowMajorMatrixView<'a, Self::VarEF>;
    type RandomVar = Self::VarEF;
    fn permutation(&self) -> Self::MP {
        unimplemented!("no permutation trace")
    }
    fn permutation_randomness(&self) -> &[Self::RandomVar] {
        unimplemented!("no permutation trace")
    }
}

impl<Q: PackedField<Scalar = F>, const TRACK: bool> EmptyMessageBuilder
    for PackedFolder<'_, Q, TRACK>
{
}
impl<Q: PackedField<Scalar = F>, const TRACK: bool> TrivialOperationBuilder
    for PackedFolder<'_, Q, TRACK>
where
    BinomialExtensionField<Q, 4>: AbstractExtensionField<Q, F = EF>,
{
}

/// The LogUp challenges of one check: secret, drawn by the caller after the record is fixed.
#[derive(Debug, Clone)]
pub struct LogUpChallenges {
    /// The fingerprint's constant.
    pub alpha: EF,
    /// `partial_lagrange(beta_seed)`: `betas[0]` weighs the interaction kind, `betas[i + 1]` the
    /// i-th value.
    pub betas: Vec<EF>,
}

/// One interaction, linearised: fingerprint = c + sum_k col_k * coef_k (coef in EF), multiplicity
/// = m0 + sum_k col_k * w_k (signed: + send, - receive).
struct LinInteraction {
    c: PE,
    fp: Vec<(PairCol, PE)>,
    m0: F,
    m: Vec<(PairCol, F)>,
}

fn pe_from(e: EF) -> PE {
    let s: &[F] = AbstractExtensionField::<F>::as_base_slice(&e);
    PE::from_base_fn(|i| P::from(s[i]))
}

#[inline(always)]
fn pe_scale(e: &PE, x: P) -> PE {
    let s: &[P] = AbstractExtensionField::<P>::as_base_slice(e);
    PE::from_base_fn(|i| s[i] * x)
}

fn linearise(chip: &Chip<F, RiscvAir<F>>, ch: &LogUpChallenges) -> Vec<LinInteraction> {
    let mut out = Vec::new();
    for (ints, sign) in [(chip.sends(), F::one()), (chip.receives(), -F::one())] {
        for i in ints {
            let mut c = ch.alpha + ch.betas[0] * F::from_canonical_usize(i.argument_index());
            let mut fp: Vec<(PairCol, EF)> = Vec::new();
            assert!(i.values.len() < ch.betas.len(), "{}: interaction arity", chip.name());
            for (v, beta) in i.values.iter().zip(ch.betas[1..].iter()) {
                c += *beta * v.constant;
                for (col, w) in v.column_weights.iter() {
                    let coef = *beta * *w;
                    if let Some(e) = fp.iter_mut().find(|(k, _)| k == col) {
                        e.1 += coef;
                    } else {
                        fp.push((*col, coef));
                    }
                }
            }
            let m =
                i.multiplicity.column_weights.iter().map(|(col, w)| (*col, *w * sign)).collect();
            out.push(LinInteraction {
                c: pe_from(c),
                fp: fp.into_iter().map(|(k, e)| (k, pe_from(e))).collect(),
                m0: i.multiplicity.constant * sign,
                m,
            });
        }
    }
    out
}

/// What [`check_chip`] found on one chip trace.
#[derive(Debug, Default, Clone)]
pub struct ChipVerdict {
    /// Rows checked.
    pub rows: usize,
    /// Rows that fail a constraint.
    pub fail_rows: u64,
    /// The first failing rows (up to 8), ascending.
    pub first_rows: Vec<usize>,
    /// The failing constraints of the first failing row (scalar re-evaluation).
    pub first_constraints: Vec<usize>,
    /// The chip's LogUp share (`Some(None)`: a fingerprint vanished; `None`: not computed).
    pub logup: Option<Option<EF>>,
}

/// Rows per rayon task; a multiple of every packing width.
const BLOCK_ROWS: usize = 512;

#[inline(always)]
fn gather(dst: &mut [P], src: &[F], width: usize, base: usize, height: usize) {
    for l in 0..P::WIDTH {
        // Tail lanes copy the last row; their constraint flags and multiplicities are masked.
        let r = (base + l).min(height - 1);
        let row = &src[r * width..(r + 1) * width];
        for (c, v) in row.iter().enumerate() {
            dst[c].as_slice_mut()[l] = *v;
        }
    }
}

/// Checks every row of one chip trace (row-major `main` of `width` columns; `pre` the preprocessed
/// trace and its width): every constraint when `constraints`, and the chip's LogUp share when
/// `logup` is given, both from one gather of each group of rows.
pub fn check_chip(
    chip: &Chip<F, RiscvAir<F>>,
    pre: Option<(&[F], usize)>,
    main: &[F],
    width: usize,
    public_values: &[F],
    constraints: bool,
    logup: Option<&LogUpChallenges>,
) -> ChipVerdict
where
    RiscvAir<F>: for<'a> Air<PackedFolder<'a, P, false>> + for<'a> Air<PackedFolder<'a, F, true>>,
{
    let mut out = ChipVerdict::default();
    let ints = logup.map(|ch| linearise(chip, ch));
    let do_logup = ints.as_ref().is_some_and(|i| !i.is_empty());
    if logup.is_some() {
        out.logup = Some(Some(EF::zero()));
    }
    if width == 0 || main.is_empty() || (!constraints && !do_logup) {
        return out;
    }
    let height = main.len() / width;
    out.rows = height;
    let pw = pre.map_or(0, |p| p.1);
    let nblocks = height.div_ceil(BLOCK_ROWS);
    let empty: Vec<LinInteraction> = Vec::new();
    let ints = ints.as_ref().unwrap_or(&empty);

    let parts: Vec<(Vec<usize>, Option<EF>)> = (0..nblocks)
        .into_par_iter()
        .map_init(
            || (vec![P::zero(); width], vec![P::zero(); pw]),
            |(mb, pb), blk| {
                let mut fails = Vec::new();
                let start = blk * BLOCK_ROWS;
                let end = (start + BLOCK_ROWS).min(height);
                let (mut num, mut den) = (PE::zero(), PE::one());
                let mut base = start;
                while base < end {
                    gather(mb, main, width, base, height);
                    if let Some((ps, pwid)) = pre {
                        gather(pb, ps, pwid, base, ps.len() / pwid);
                    }
                    let live = (end - base).min(P::WIDTH);
                    if constraints {
                        let mut b = PackedFolder::<P, false>::new(mb, pb, public_values);
                        chip.eval(&mut b);
                        for l in 0..live {
                            if b.fail[l] != 0 {
                                fails.push(base + l);
                            }
                        }
                    }
                    if do_logup {
                        let mask = P::from_fn(|l| if l < live { F::one() } else { F::zero() });
                        let get = |k: &PairCol| match k {
                            PairCol::Main(c) => mb[*c],
                            PairCol::Preprocessed(c) => pb[*c],
                        };
                        for li in ints {
                            let mut m = P::from(li.m0);
                            for (k, w) in &li.m {
                                m += get(k) * *w;
                            }
                            let m = m * mask;
                            if m.as_slice().iter().all(|x| x.is_zero()) {
                                continue;
                            }
                            let mut d = li.c;
                            for (k, e) in &li.fp {
                                d += pe_scale(e, get(k));
                            }
                            // num/den + m/d
                            num = num * d + pe_scale(&den, m);
                            den *= d;
                        }
                    }
                    base += P::WIDTH;
                }
                if !do_logup {
                    return (fails, Some(EF::zero()));
                }
                let nb: &[P] = AbstractExtensionField::<P>::as_base_slice(&num);
                let db: &[P] = AbstractExtensionField::<P>::as_base_slice(&den);
                let mut acc = Some(EF::zero());
                for l in 0..P::WIDTH {
                    let n = EF::from_base_fn(|i| nb[i].as_slice()[l]);
                    let d = EF::from_base_fn(|i| db[i].as_slice()[l]);
                    acc = acc.and_then(|a| d.try_inverse().map(|inv| a + n * inv));
                }
                (fails, acc)
            },
        )
        .collect();

    let mut fails = Vec::new();
    let mut sum = Some(EF::zero());
    for (f, s) in parts {
        fails.extend(f);
        sum = sum.and_then(|a| s.map(|b| a + b));
    }
    if logup.is_some() {
        out.logup = Some(sum);
    }
    fails.sort_unstable();
    out.fail_rows = fails.len() as u64;
    out.first_rows = fails.iter().take(8).copied().collect();
    if let Some(&r) = fails.first() {
        let m = &main[r * width..(r + 1) * width];
        let p: &[F] = pre.map_or(&[], |(ps, pwid)| &ps[r * pwid..(r + 1) * pwid]);
        let mut b = PackedFolder::<F, true>::new(m, p, public_values);
        chip.eval(&mut b);
        out.first_constraints = b.failed;
    }
    out
}
