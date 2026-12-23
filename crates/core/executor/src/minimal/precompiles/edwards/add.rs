use num::BigUint;
use sp1_curves::{edwards::EdwardsParameters, params::FieldParameters, AffinePoint, EllipticCurve};
use sp1_jit::{Interrupt, SyscallContext};

use crate::minimal::unprovable;

pub unsafe fn edwards_add<E: EdwardsParameters + EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    arg2: u64,
) -> Result<Option<u64>, Interrupt> {
    crate::minimal::precompiles::ec::ec_add::<E>(ctx, arg1, arg2, |p, q| {
        (!on_curve::<E>(p) || !on_curve::<E>(q)).then_some(unprovable::EDWARDS_POINT)
    })
    .map(|()| None)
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
