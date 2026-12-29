use num::BigUint;
use sp1_curves::{
    params::FieldParameters, AffinePoint, CurveType, EllipticCurve, EllipticCurveParameters,
};
use sp1_jit::{Interrupt, SyscallContext};

use crate::minimal::{
    precompiles::ec::{inverse_mod, EcResult},
    unprovable,
};

/// Execute a weierstrass add assign syscall.
pub(crate) unsafe fn weierstrass_add_assign_syscall<E: EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    arg2: u64,
) -> Result<Option<u64>, Interrupt> {
    crate::minimal::precompiles::ec::ec_add::<E>(ctx, arg1, arg2, add::<E>).map(|()| None)
}

/// zk-miner: `p + q`, and why the AIR does not accept it. Its trace generation divides by
/// `q.x - p.x` (and asserts it is not zero): two points with the same x are refused, the executor
/// has no sum to write for `p = -q` and the AIR none for `p = q`. Its subtractions assume reduced
/// inputs: a coordinate not below the modulus is noted, and the sum is that of the reduced
/// coordinates. A secp256k1 point off the curve is added with the AIR's formula (k256's
/// arithmetic does not take it; the AIR does not check the curve).
fn add<E: EllipticCurve>(p: &AffinePoint<E>, q: &AffinePoint<E>) -> EcResult<E> {
    let modulus = E::BaseField::modulus();
    let noted = (!reduced(&modulus, [&p.x, &p.y, &q.x, &q.y]))
        .then_some(unprovable::NON_CANONICAL_FIELD_ELEMENT);
    let (p, q) = (reduce(p, &modulus), reduce(q, &modulus));
    if p.x == q.x {
        return EcResult::Refused(noted.unwrap_or(unprovable::WEIERSTRASS_ADD_SAME_X));
    }
    // zk-miner: a secp256k1 point off the curve is handled like any other curve's (the AIR does
    // not check the curve): the sum is the AIR's chord formula, which k256's arithmetic does not
    // compute for such a point.
    let sum = if E::CURVE_TYPE == CurveType::Secp256k1 && !(on_secp256k1(&p) && on_secp256k1(&q)) {
        affine_add(&p, &q, &modulus)
    } else {
        p + q
    };
    match noted {
        Some(reason) => EcResult::Noted(reason, sum),
        None => EcResult::Ok(sum),
    }
}

/// Whether every value is below `modulus`.
pub(crate) fn reduced<'a>(
    modulus: &BigUint,
    values: impl IntoIterator<Item = &'a BigUint>,
) -> bool {
    values.into_iter().all(|v| v < modulus)
}

/// `p` with both coordinates reduced modulo `modulus` (`p` itself when they are).
pub(crate) fn reduce<E: EllipticCurveParameters>(
    p: &AffinePoint<E>,
    modulus: &BigUint,
) -> AffinePoint<E> {
    AffinePoint::new(&p.x % modulus, &p.y % modulus)
}

/// Whether the reduced point `p` is on secp256k1, `y^2 = x^3 + 7`.
pub(crate) fn on_secp256k1<E: EllipticCurveParameters>(p: &AffinePoint<E>) -> bool {
    let m = sp1_curves::weierstrass::secp256k1::Secp256k1BaseField::modulus();
    (&p.y * &p.y) % &m == (&p.x * &p.x % &m * &p.x + 7u32) % &m
}

/// The affine chord sum of the reduced points `p` and `q` (`p.x != q.x`), as the AIR computes it.
fn affine_add<E: EllipticCurveParameters>(
    p: &AffinePoint<E>,
    q: &AffinePoint<E>,
    m: &BigUint,
) -> AffinePoint<E> {
    let slope = (&q.y + m - &p.y) * inverse_mod(&((&q.x + m - &p.x) % m), m) % m;
    let sum_x = (&slope * &slope + m + m - &p.x - &q.x) % m;
    let sum_y = (&slope * ((&p.x + m - &sum_x) % m) + m - &p.y) % m;
    AffinePoint::new(sum_x, sum_y)
}
