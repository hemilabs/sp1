use num::Zero;
use sp1_curves::{params::FieldParameters, AffinePoint, EllipticCurve};
use sp1_jit::{Interrupt, SyscallContext};

use super::add::reduced;
use crate::minimal::unprovable;

/// Execute a weierstrass double assign syscall.
pub(crate) unsafe fn weierstrass_double_assign_syscall<E: EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    arg2: u64,
) -> Result<Option<u64>, Interrupt> {
    crate::minimal::precompiles::ec::ec_double::<E>(ctx, arg1, arg2, unprovable_double::<E>)
        .map(|()| None)
}

/// zk-miner: why the AIR cannot prove `2p`: its trace generation divides by `2 * p.y` (and asserts
/// it is not zero), and a coordinate not below the modulus is refused as for an addition.
fn unprovable_double<E: EllipticCurve>(p: &AffinePoint<E>) -> Option<&'static str> {
    if !reduced(&E::BaseField::modulus(), [&p.x, &p.y]) {
        Some(unprovable::NON_CANONICAL_FIELD_ELEMENT)
    } else if p.y.is_zero() {
        Some(unprovable::WEIERSTRASS_DOUBLE_ZERO_Y)
    } else {
        None
    }
}
