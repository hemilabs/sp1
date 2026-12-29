use crate::SyscallCode;

use super::{
    debug::{delete_profile_symbols_syscall, dump_elf_syscall, insert_profile_symbols_syscall},
    hint::{hint_len, hint_read},
    precompiles::{
        edwards::{edwards_add, edwards_decompress_syscall},
        fptower::{fp2_addsub_syscall, fp2_mul_syscall, fp_op_syscall},
        keccak::keccak_permute,
        mprotect::{mprotect_flush_syscall, mprotect_syscall},
        poseidon2::poseidon2,
        sha256::{sha256_compress, sha256_extend},
        sig_return::sig_return_syscall,
        uint256::uint256_mul,
        uint256_ops::uint256_ops,
        uint256x2048::u256x2048_mul,
        weierstrass::{
            weierstrass_add_assign_syscall, weierstrass_decompress_syscall,
            weierstrass_double_assign_syscall,
        },
    },
    unprovable,
    write::write,
};

use slop_algebra::PrimeField32;
use sp1_curves::{
    edwards::ed25519::Ed25519,
    params::NumWords,
    weierstrass::{
        bls12_381::{Bls12381, Bls12381BaseField},
        bn254::{Bn254, Bn254BaseField},
        secp256k1::Secp256k1,
        secp256r1::Secp256r1,
    },
    EllipticCurve,
};
use sp1_jit::{Interrupt, RiscRegister, SyscallContext};
use sp1_primitives::SP1Field;
use typenum::Unsigned;

// Used by the x86_64 JIT executor, wherever `arch` builds it: only on Linux, and with profiling
// enabled only for tests.
#[cfg(any(sp1_use_native_executor, all(sp1_native_executor_available, test)))]
pub(super) extern "C" fn sp1_ecall_handler(ctx: *mut sp1_jit::JitContext) -> u64 {
    let ctx = unsafe { &mut *ctx };
    let code = SyscallCode::from_u32(ctx.rr(RiscRegister::X5) as u32);

    // Store the clock from when we enter.
    let (pc, clk) = (ctx.pc, ctx.clk);

    let result = ecall_handler(ctx, code).expect("ecall failed with interrupt");

    match code {
        SyscallCode::EXIT_UNCONSTRAINED => {
            // The `exit_unconstrained` resets the pc and clk to the values they were at when
            // the unconstrained block was entered.
            ctx.pc = ctx.pc.wrapping_add(4);
            ctx.clk = ctx.clk.wrapping_add(256);
        }
        SyscallCode::HALT => {
            // Explicity set the PC to one, to indicate that the program has halted.
            ctx.pc = 1;
            ctx.clk = clk.wrapping_add(256);
        }
        SyscallCode::SIG_RETURN => {
            // PC will be updated by sigreturn.
            ctx.clk = clk.wrapping_add(256);
        }
        // In the normal case, we just want to advance to the next instruction.
        _ => {
            ctx.pc = pc.wrapping_add(4);
            ctx.clk = clk.wrapping_add(256);
        }
    }

    result
}

pub fn ecall_handler(ctx: &mut impl SyscallContext, code: SyscallCode) -> Result<u64, Interrupt> {
    let arg1 = ctx.rr(RiscRegister::X10);
    let arg2 = ctx.rr(RiscRegister::X11);

    // Unconstrained mode is not allowed for any syscall other than WRITE and HALT.
    // zk-miner: a syscall an unconstrained block may not make, and `EXIT_UNCONSTRAINED` outside
    // one, are refused (the run cannot go on).
    if ctx.is_unconstrained()
        && (code != SyscallCode::WRITE && code != SyscallCode::EXIT_UNCONSTRAINED)
    {
        ctx.refuse_unprovable(unprovable::UNCONSTRAINED_SYSCALL);
        return Ok(code as u64);
    }
    if !ctx.is_unconstrained() && code == SyscallCode::EXIT_UNCONSTRAINED {
        ctx.refuse_unprovable(unprovable::UNCONSTRAINED_SYSCALL);
        return Ok(code as u64);
    }

    // zk-miner: note an ecall whose registers the AIR rejects; it still runs as before. Unconstrained
    // blocks are not proven.
    if !ctx.is_unconstrained() {
        if let Some(reason) = unprovable_ecall(ctx, code, arg1, arg2) {
            // zk-miner: refused (the run stops) where the CoreVM that replays this chunk requires
            // the arguments: SIG_RETURN checks them, POSEIDON2 requires a zero a1.
            if code == SyscallCode::SIG_RETURN || (code == SyscallCode::POSEIDON2 && arg2 != 0) {
                ctx.refuse_unprovable(reason);
                return Ok(code as u64);
            }
            ctx.note_unprovable(reason);
        }
    }

    match code {
        SyscallCode::SHA_EXTEND => unsafe { sha256_extend(ctx, arg1, arg2) },
        SyscallCode::SHA_COMPRESS => unsafe { sha256_compress(ctx, arg1, arg2) },
        SyscallCode::KECCAK_PERMUTE => unsafe { keccak_permute(ctx, arg1, arg2) },
        SyscallCode::SECP256K1_ADD => unsafe {
            weierstrass_add_assign_syscall::<Secp256k1>(ctx, arg1, arg2)
        },
        SyscallCode::SECP256K1_DOUBLE => unsafe {
            weierstrass_double_assign_syscall::<Secp256k1>(ctx, arg1, arg2)
        },
        SyscallCode::SECP256K1_DECOMPRESS => {
            Ok(weierstrass_decompress_syscall::<Secp256k1>(ctx, arg1, arg2))
        }
        SyscallCode::SECP256R1_ADD => unsafe {
            weierstrass_add_assign_syscall::<Secp256r1>(ctx, arg1, arg2)
        },
        SyscallCode::SECP256R1_DOUBLE => unsafe {
            weierstrass_double_assign_syscall::<Secp256r1>(ctx, arg1, arg2)
        },
        SyscallCode::SECP256R1_DECOMPRESS => {
            Ok(weierstrass_decompress_syscall::<Secp256r1>(ctx, arg1, arg2))
        }
        SyscallCode::BLS12381_ADD => unsafe {
            weierstrass_add_assign_syscall::<Bls12381>(ctx, arg1, arg2)
        },
        SyscallCode::BLS12381_DOUBLE => unsafe {
            weierstrass_double_assign_syscall::<Bls12381>(ctx, arg1, arg2)
        },
        SyscallCode::BLS12381_DECOMPRESS => {
            Ok(weierstrass_decompress_syscall::<Bls12381>(ctx, arg1, arg2))
        }
        SyscallCode::BN254_ADD => unsafe {
            weierstrass_add_assign_syscall::<Bn254>(ctx, arg1, arg2)
        },
        SyscallCode::BN254_DOUBLE => unsafe {
            weierstrass_double_assign_syscall::<Bn254>(ctx, arg1, arg2)
        },
        SyscallCode::ED_ADD => unsafe { edwards_add::<Ed25519>(ctx, arg1, arg2) },
        SyscallCode::ED_DECOMPRESS => unsafe { edwards_decompress_syscall(ctx, arg1, arg2) },
        SyscallCode::BLS12381_FP_ADD
        | SyscallCode::BLS12381_FP_SUB
        | SyscallCode::BLS12381_FP_MUL => unsafe {
            fp_op_syscall::<Bls12381BaseField>(ctx, arg1, arg2, code.fp_op_map())
        },
        SyscallCode::BLS12381_FP2_ADD | SyscallCode::BLS12381_FP2_SUB => unsafe {
            fp2_addsub_syscall::<Bls12381BaseField>(ctx, arg1, arg2, code.fp_op_map())
        },
        SyscallCode::BLS12381_FP2_MUL => unsafe {
            fp2_mul_syscall::<Bls12381BaseField>(ctx, arg1, arg2)
        },
        SyscallCode::BN254_FP_ADD
        | SyscallCode::BN254_FP_SUB
        | SyscallCode::BN254_FP_MUL => unsafe {
            fp_op_syscall::<Bn254BaseField>(ctx, arg1, arg2, code.fp_op_map())
        },
        SyscallCode::BN254_FP2_ADD | SyscallCode::BN254_FP2_SUB => unsafe {
            fp2_addsub_syscall::<Bn254BaseField>(ctx, arg1, arg2, code.fp_op_map())
        },
        SyscallCode::BN254_FP2_MUL => unsafe {
            fp2_mul_syscall::<Bn254BaseField>(ctx, arg1, arg2)
        },
        SyscallCode::UINT256_MUL => unsafe { uint256_mul(ctx, arg1, arg2) },
        SyscallCode::U256XU2048_MUL => Ok(u256x2048_mul(ctx, arg1, arg2)),
        SyscallCode::ENTER_UNCONSTRAINED => {
            ctx.enter_unconstrained().expect("Failed to enter unconstrained mode");
            Ok(Some(1))
        }
        SyscallCode::EXIT_UNCONSTRAINED => {
            ctx.exit_unconstrained();
            Ok(Some(0))
        }
        SyscallCode::HINT_LEN => unsafe { hint_len(ctx, arg1, arg2) },
        SyscallCode::HINT_READ => unsafe { hint_read(ctx, arg1, arg2) },
        SyscallCode::WRITE => unsafe { Ok(write(ctx, arg1, arg2)) },
        SyscallCode::UINT256_MUL_CARRY | SyscallCode::UINT256_ADD_CARRY => unsafe {
            uint256_ops(ctx, arg1, arg2)
        },
        SyscallCode::POSEIDON2 => unsafe { poseidon2(ctx, arg1, arg2) },
        SyscallCode::HALT => {
            ctx.set_exit_code(arg1 as u32);
            Ok(None)
        }
        SyscallCode::MPROTECT => mprotect_syscall(ctx, arg1, arg2),
        SyscallCode::HINT_MPROTECT_FLUSH => mprotect_flush_syscall(ctx, arg1, arg2),
        SyscallCode::SIG_RETURN => sig_return_syscall(ctx, arg1, arg2),
        SyscallCode::DUMP_ELF => Ok(dump_elf_syscall(ctx, arg1, arg2)),
        SyscallCode::INSERT_PROFILER_SYMBOLS => {
            Ok(insert_profile_symbols_syscall(ctx, arg1, arg2))
        }
        SyscallCode::DELETE_PROFILER_SYMBOLS => {
            Ok(delete_profile_symbols_syscall(ctx, arg1, arg2))
        }
        // zk-miner: the AIR binds the word to the digest's bytes; a word past 32 bits is refused.
        SyscallCode::COMMIT => {
            if let Ok(digest_word) = u32::try_from(arg2) {
                ctx.set_public_value_digest_word(arg1, digest_word);
            } else {
                ctx.refuse_unprovable(unprovable::COMMIT_WORD);
            }
            Ok(None)
        }
        // zk-miner: the deferred-proofs digest is kept (all zero unless the guest verified another
        // SP1 proof); a word that does not fit 32 bits is kept as non-zero.
        SyscallCode::COMMIT_DEFERRED_PROOFS => {
            ctx.set_deferred_proofs_digest_word(arg1, u32::try_from(arg2).unwrap_or(u32::MAX));
            Ok(None)
        }
        SyscallCode::VERIFY_SP1_PROOF => Ok(None),
    }
    .map(|opt: Option<u64>| opt.unwrap_or(code as u64))
}

/// zk-miner: why the AIR rejects this ecall's registers, if it does. The syscall instruction chip
/// requires `t0` unchanged (the executor writes the code back) and, for a syscall sent to its
/// precompile's table, both arguments below `2^48`; each precompile chip checks its pointers with
/// `SyscallAddrOperation` (aligned, at least `2^16`, the slice ending below `2^48`) and receives
/// fixed values for the arguments that are not pointers. `HALT`'s exit code and a
/// `COMMIT_DEFERRED_PROOFS` word are range checked as `KoalaBear` elements. The precompiles check the
/// values they read themselves.
fn unprovable_ecall(
    ctx: &impl SyscallContext,
    code: SyscallCode,
    arg1: u64,
    arg2: u64,
) -> Option<&'static str> {
    use SyscallCode as C;

    if ctx.rr(RiscRegister::X5) >> 32 != 0 && !matches!(code, C::ENTER_UNCONSTRAINED | C::HINT_LEN)
    {
        return Some(unprovable::SYSCALL_CODE);
    }
    if code.should_send() == 1 && (arg1 >> 48 != 0 || arg2 >> 48 != 0) {
        return Some(unprovable::SYSCALL_ARGUMENT);
    }

    let ptr = |ptr: u64, len: u64| {
        let ok = ptr >= 1 << 16
            && ptr.is_multiple_of(8)
            && ptr.checked_add(len).is_some_and(|end| end < 1 << 48);
        (!ok).then_some(unprovable::SYSCALL_POINTER)
    };
    let zero = |arg: u64| (arg != 0).then_some(unprovable::SYSCALL_ARGUMENT_NOT_ZERO);
    let add = |len: u64| ptr(arg1, len).or(ptr(arg2, len));
    let double = |len: u64| ptr(arg1, len).or(zero(arg2));

    match code {
        C::SHA_EXTEND => double(512),
        C::SHA_COMPRESS => ptr(arg1, 512).or(ptr(arg2, 64)),
        C::KECCAK_PERMUTE => double(200),
        C::POSEIDON2 => double(64),
        C::ED_ADD => add(point_bytes::<Ed25519>()),
        C::ED_DECOMPRESS => ptr(arg1, 64),
        C::SECP256K1_ADD => add(point_bytes::<Secp256k1>()),
        C::SECP256R1_ADD => add(point_bytes::<Secp256r1>()),
        C::BN254_ADD => add(point_bytes::<Bn254>()),
        C::BLS12381_ADD => add(point_bytes::<Bls12381>()),
        C::SECP256K1_DOUBLE => double(point_bytes::<Secp256k1>()),
        C::SECP256R1_DOUBLE => double(point_bytes::<Secp256r1>()),
        C::BN254_DOUBLE => double(point_bytes::<Bn254>()),
        C::BLS12381_DOUBLE => double(point_bytes::<Bls12381>()),
        C::BLS12381_FP_ADD | C::BLS12381_FP_SUB | C::BLS12381_FP_MUL => {
            add(field_bytes::<Bls12381BaseField>())
        }
        C::BN254_FP_ADD | C::BN254_FP_SUB | C::BN254_FP_MUL => add(field_bytes::<Bn254BaseField>()),
        C::BLS12381_FP2_ADD | C::BLS12381_FP2_SUB | C::BLS12381_FP2_MUL => {
            add(2 * field_bytes::<Bls12381BaseField>())
        }
        C::BN254_FP2_ADD | C::BN254_FP2_SUB | C::BN254_FP2_MUL => {
            add(2 * field_bytes::<Bn254BaseField>())
        }
        C::UINT256_MUL => ptr(arg1, 32).or(ptr(arg2, 64)),
        C::UINT256_ADD_CARRY | C::UINT256_MUL_CARRY => [
            arg1,
            arg2,
            ctx.rr(RiscRegister::X12),
            ctx.rr(RiscRegister::X13),
            ctx.rr(RiscRegister::X14),
        ]
        .into_iter()
        .find_map(|p| ptr(p, 32)),
        C::HALT => (arg1 >= u64::from(SP1Field::ORDER_U32)).then_some(unprovable::EXIT_CODE),
        C::COMMIT_DEFERRED_PROOFS => {
            (arg2 >= u64::from(SP1Field::ORDER_U32)).then_some(unprovable::COMMIT_DEFERRED_WORD)
        }
        // The SIG_RETURN chip asserts it has no real row without `mprotect`, and asserts the
        // program enables untrusted programs.
        C::SIG_RETURN
            if !(cfg!(feature = "mprotect") && ctx.elf_info().untrusted_memory.is_some()) =>
        {
            Some(unprovable::SIG_RETURN)
        }
        _ => None,
    }
}

/// The bytes of a point of `E`'s affine coordinates.
fn point_bytes<E: EllipticCurve>() -> u64 {
    8 * <E::BaseField as NumWords>::WordsCurvePoint::U64
}

/// The bytes of an element of the field `P`.
fn field_bytes<P: NumWords>() -> u64 {
    8 * P::WordsFieldElement::U64
}
