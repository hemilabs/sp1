use num::BigUint;
use sp1_curves::{params::NumWords, AffinePoint, EllipticCurve};
use sp1_jit::{Interrupt, SyscallContext};
use typenum::Unsigned;

use crate::minimal::unprovable;

/// zk-miner: the result of a curve operation as the executor computes it, with the reason the AIR
/// does not accept it, if there is one.
pub(crate) enum EcResult<E> {
    /// The result, and nothing rules a proof out.
    Ok(AffinePoint<E>),
    /// A result (computed on the reduced coordinates, with the AIR's own formula where the
    /// executor's usual one does not apply), and the reason the AIR does not accept it: noted, and
    /// the run goes on.
    Noted(&'static str, AffinePoint<E>),
    /// No result: the run is refused for this reason (`SyscallContext::refuse_unprovable`).
    Refused(&'static str),
}

/// Create an elliptic curve add event. It takes two pointers to memory locations, reads the points
/// from memory, adds them together, and writes the result back to the first memory location.
/// The generic parameter `N` is the number of u32 words in the point representation. For example,
/// for the secp256k1 curve, `N` would be 16 (64 bytes) because the x and y coordinates are 32 bytes
/// each.
///
/// zk-miner: `add` computes the sum and names why the AIR does not accept it, if it does not (see
/// [`EcResult`]); a refused addition writes nothing and stops the run.
pub(crate) unsafe fn ec_add<E: EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    arg2: u64,
    add: impl FnOnce(&AffinePoint<E>, &AffinePoint<E>) -> EcResult<E>,
) -> Result<(), Interrupt> {
    let p_ptr = arg1;
    if !p_ptr.is_multiple_of(8) {
        ctx.refuse_unprovable(unprovable::SYSCALL_POINTER);
        return Ok(());
    }
    let q_ptr = arg2;
    if !q_ptr.is_multiple_of(8) {
        ctx.refuse_unprovable(unprovable::SYSCALL_POINTER);
        return Ok(());
    }
    let num_words = <E::BaseField as NumWords>::WordsCurvePoint::USIZE;

    let clk = ctx.get_current_clk();
    ctx.read_slice_check(q_ptr, num_words)?;
    ctx.bump_memory_clk();
    ctx.read_write_slice_check(p_ptr, num_words)?;

    ctx.set_clk(clk);
    let p_affine = AffinePoint::<E>::from_words_le(ctx.mr_slice_unsafe(p_ptr, num_words));
    let q_affine = AffinePoint::<E>::from_words_le(ctx.mr_slice_without_prot(q_ptr, num_words));
    let Some(result_affine) = settle(ctx, add(&p_affine, &q_affine)) else {
        return Ok(());
    };

    let result_words = result_affine.to_words_le();

    // Bump the clock before writing to memory.
    ctx.bump_memory_clk();
    ctx.mw_slice_without_prot(p_ptr, &result_words);

    Ok(())
}

/// Create an elliptic curve double event.
///
/// It takes a pointer to a memory location, reads the point from memory, doubles it, and writes the
/// result back to the memory location.
///
/// zk-miner: `double` computes `2p` as `add` does for [`ec_add`]. The second argument is unused
/// here; `ecall_handler` notes one that is not zero.
pub(crate) unsafe fn ec_double<E: EllipticCurve>(
    ctx: &mut impl SyscallContext,
    arg1: u64,
    _: u64,
    double: impl FnOnce(&AffinePoint<E>) -> EcResult<E>,
) -> Result<(), Interrupt> {
    let p_ptr = arg1;
    if !p_ptr.is_multiple_of(8) {
        ctx.refuse_unprovable(unprovable::SYSCALL_POINTER);
        return Ok(());
    }

    let num_words = <E::BaseField as NumWords>::WordsCurvePoint::USIZE;

    ctx.read_write_slice_check(p_ptr, num_words)?;

    let p = ctx.mr_slice_unsafe(p_ptr, num_words);

    let p_affine = AffinePoint::<E>::from_words_le(p);
    let Some(result_affine) = settle(ctx, double(&p_affine)) else {
        return Ok(());
    };

    let result_words = result_affine.to_words_le();

    ctx.mw_slice_without_prot(p_ptr, &result_words);

    Ok(())
}

/// zk-miner: note or refuse as `result` says; the point to write, unless refused.
fn settle<E>(ctx: &mut impl SyscallContext, result: EcResult<E>) -> Option<AffinePoint<E>> {
    match result {
        EcResult::Ok(point) => Some(point),
        EcResult::Noted(reason, point) => {
            ctx.note_unprovable(reason);
            Some(point)
        }
        EcResult::Refused(reason) => {
            ctx.refuse_unprovable(reason);
            None
        }
    }
}

/// zk-miner: `a^-1` modulo the prime `m` (`0` for `a = 0`), for the AIR-formula fallbacks.
pub(crate) fn inverse_mod(a: &BigUint, m: &BigUint) -> BigUint {
    a.modpow(&(m - 2u32), m)
}
