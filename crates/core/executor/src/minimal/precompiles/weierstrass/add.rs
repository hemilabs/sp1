use num::BigUint;
use sp1_curves::{params::FieldParameters, AffinePoint, EllipticCurve};
use sp1_jit::{Interrupt, SyscallContext};

use crate::minimal::unprovable;

/// Execute a weierstrass add assign syscall.
pub(crate) unsafe fn weierstrass_add_assign_syscall<E: EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    arg2: u64,
) -> Result<Option<u64>, Interrupt> {
    crate::minimal::precompiles::ec::ec_add::<E>(ctx, arg1, arg2, unprovable_add::<E>)
        .map(|()| None)
}

/// zk-miner: why the AIR cannot prove `p + q`. Its trace generation divides by `q.x - p.x` (and
/// asserts it is not zero), and its subtractions assume reduced inputs: the executor reduces where
/// the AIR does not, so a coordinate not below the modulus is refused (secp256k1 already panics on
/// one). The equal points secp256k1's addition doubles have the same x.
fn unprovable_add<E: EllipticCurve>(
    p: &AffinePoint<E>,
    q: &AffinePoint<E>,
) -> Option<&'static str> {
    let modulus = E::BaseField::modulus();
    if !reduced(&modulus, [&p.x, &p.y, &q.x, &q.y]) {
        Some(unprovable::NON_CANONICAL_FIELD_ELEMENT)
    } else if p.x == q.x {
        Some(unprovable::WEIERSTRASS_ADD_SAME_X)
    } else {
        None
    }
}

/// Whether every value is below `modulus`.
pub(crate) fn reduced<'a>(
    modulus: &BigUint,
    values: impl IntoIterator<Item = &'a BigUint>,
) -> bool {
    values.into_iter().all(|v| v < modulus)
}
