use num::Zero;
use sp1_curves::{params::FieldParameters, AffinePoint, CurveType, EllipticCurve};
use sp1_jit::{Interrupt, SyscallContext};

use super::add::{on_secp256k1, reduce, reduced};
use crate::minimal::{
    precompiles::ec::{inverse_mod, EcResult},
    unprovable,
};

/// Execute a weierstrass double assign syscall.
pub(crate) unsafe fn weierstrass_double_assign_syscall<E: EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    arg2: u64,
) -> Result<Option<u64>, Interrupt> {
    crate::minimal::precompiles::ec::ec_double::<E>(ctx, arg1, arg2, double::<E>).map(|()| None)
}

/// zk-miner: `2p`, and why the AIR does not accept it: its trace generation divides by `2 * p.y`
/// (and asserts it is not zero), so `y = 0` is refused (the executor has no point to write); the
/// coordinates are noted, and secp256k1 points off the curve doubled with the AIR's formula, as
/// for an addition.
fn double<E: EllipticCurve>(p: &AffinePoint<E>) -> EcResult<E> {
    let modulus = E::BaseField::modulus();
    let noted =
        (!reduced(&modulus, [&p.x, &p.y])).then_some(unprovable::NON_CANONICAL_FIELD_ELEMENT);
    let p = reduce(p, &modulus);
    if p.y.is_zero() {
        return EcResult::Refused(noted.unwrap_or(unprovable::WEIERSTRASS_DOUBLE_ZERO_Y));
    }
    if E::CURVE_TYPE == CurveType::Secp256k1 && !on_secp256k1(&p) {
        // secp256k1's a is 0.
        let m = &modulus;
        let slope = (&p.x * &p.x * 3u32) % m * inverse_mod(&((&p.y * 2u32) % m), m) % m;
        let x = (&slope * &slope + m + m - &p.x - &p.x) % m;
        let y = (&slope * ((&p.x + m - &x) % m) + m - &p.y) % m;
        let doubled = AffinePoint::new(x, y);
        return match noted {
            Some(reason) => EcResult::Noted(reason, doubled),
            None => EcResult::Ok(doubled),
        };
    }
    let doubled = E::ec_double(&p);
    match noted {
        Some(reason) => EcResult::Noted(reason, doubled),
        None => EcResult::Ok(doubled),
    }
}
