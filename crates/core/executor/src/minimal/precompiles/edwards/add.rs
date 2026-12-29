use num::BigUint;
use sp1_curves::{edwards::EdwardsParameters, params::FieldParameters, AffinePoint, EllipticCurve};
use sp1_jit::{Interrupt, SyscallContext};

use crate::minimal::{
    precompiles::ec::{inverse_mod, EcResult},
    unprovable,
};

pub unsafe fn edwards_add<E: EdwardsParameters + EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    arg2: u64,
) -> Result<Option<u64>, Interrupt> {
    crate::minimal::precompiles::ec::ec_add::<E>(ctx, arg1, arg2, |p, q| {
        if on_curve::<E>(p) && on_curve::<E>(q) {
            return EcResult::Ok(p + q);
        }
        // zk-miner: dalek's addition takes only points on the curve; the sum written is the AIR's
        // formula on the reduced coordinates. The AIR does not check the curve; it requires each
        // coordinate below the modulus and non-zero denominators, and only those are noted.
        let sum = air_sum::<E>(p, q);
        if air_addable::<E>(p, q) {
            EcResult::Ok(sum)
        } else {
            EcResult::Noted(unprovable::EDWARDS_POINT, sum)
        }
    })
    .map(|()| None)
}

/// zk-miner: whether the AIR proves `p + q` for points it adds with its formula: both
/// points reduced, and both denominators `1 +- d x1 x2 y1 y2` non-zero (`FieldDenCols`).
fn air_addable<E: EdwardsParameters>(p: &AffinePoint<E>, q: &AffinePoint<E>) -> bool {
    let m = &E::BaseField::modulus();
    if [&p.x, &p.y, &q.x, &q.y].iter().any(|v| *v >= m) {
        return false;
    }
    let dxy = E::d_biguint() * (&p.x * &q.x % m) % m * (&p.y * &q.y % m) % m;
    let one = BigUint::from(1u32);
    (&one + &dxy) % m != BigUint::from(0u32) && (&one + m - &dxy) % m != BigUint::from(0u32)
}

/// zk-miner: the AIR's sum `((x1 y2 + y1 x2) / (1 + d x1 x2 y1 y2), (y1 y2 + x1 x2) / (1 - d x1 x2
/// y1 y2))` of the coordinates reduced modulo the field's modulus (a zero denominator, which the
/// AIR rejects, gives 0).
fn air_sum<E: EdwardsParameters>(p: &AffinePoint<E>, q: &AffinePoint<E>) -> AffinePoint<E> {
    let m = &E::BaseField::modulus();
    let (x1, y1, x2, y2) = (&p.x % m, &p.y % m, &q.x % m, &q.y % m);
    let dxy = E::d_biguint() * (&x1 * &x2 % m) % m * (&y1 * &y2 % m) % m;
    let den_x = (BigUint::from(1u32) + &dxy) % m;
    let den_y = (BigUint::from(1u32) + m - &dxy) % m;
    let sum_x = (&x1 * &y2 + &y1 * &x2) % m * inverse_mod(&den_x, m) % m;
    let sum_y = (&y1 * &y2 + &x1 * &x2) % m * inverse_mod(&den_y, m) % m;
    AffinePoint::new(sum_x, sum_y)
}

/// zk-miner: whether `p` is a point of the twisted Edwards curve `-x^2 + y^2 = 1 + d x^2 y^2`
/// with both coordinates reduced. The executor adds the point it decompresses from `y` and the
/// sign of `x` (see `sp1_curves`' `affine_to_dalek`), which is `p` exactly when this holds; the AIR
/// adds the coordinates given, so any other `p` is proven to a different sum.
fn on_curve<E: EdwardsParameters>(p: &AffinePoint<E>) -> bool {
    let modulus = E::BaseField::modulus();
    if p.x >= modulus || p.y >= modulus {
        return false;
    }
    let xx = &p.x * &p.x % &modulus;
    let yy = &p.y * &p.y % &modulus;
    let lhs = (&yy + &modulus - &xx) % &modulus;
    let rhs = (BigUint::from(1u32) + E::d_biguint() * xx % &modulus * yy) % &modulus;
    lhs == rhs
}
