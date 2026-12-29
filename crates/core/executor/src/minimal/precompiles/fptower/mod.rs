pub mod fp;
pub mod fp2_addsub;
pub mod fp2_mul;

pub(crate) use fp::fp_op_syscall;
pub(crate) use fp2_addsub::fp2_addsub_syscall;
pub(crate) use fp2_mul::fp2_mul_syscall;

use num::BigUint;

use crate::events::FieldOperation;

/// zk-miner: whether the AIR's trace generation fails on `a op b` modulo `modulus` with the raw
/// inputs (`FieldOpCols::populate_with_modulus`): a subtraction computes `modulus + a - b`, which
/// panics when `b` is larger, and a product's quotient by the modulus must fit `limb_bytes`. An
/// addition always fits. Inputs below the modulus never fail.
///
/// A subtraction also requires the minuend `a` to be below the modulus.
pub(crate) fn field_op_fails(
    a: &BigUint,
    b: &BigUint,
    modulus: &BigUint,
    op: FieldOperation,
    limb_bytes: usize,
) -> bool {
    match op {
        FieldOperation::Sub => a >= modulus || b > &(modulus + a),
        FieldOperation::Mul => a * b >= modulus << (8 * limb_bytes),
        FieldOperation::Add | FieldOperation::Div => false,
    }
}
