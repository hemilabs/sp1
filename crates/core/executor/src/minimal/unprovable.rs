//! zk-miner: the reasons the portable executor gives for a run it executes cleanly but whose proof
//! must fail (see `MinimalExecutor::unprovable`). Each names a check the AIR or the prover's trace
//! generation makes and the portable executor does not; the note never changes execution.

/// A `COMMIT` or `COMMIT_DEFERRED_PROOFS` past its digest's eight words, or to a word already
/// committed: the AIR checks every commit row against the shard's final digest, one bit per index.
pub const COMMIT_INDEX: &str = "a COMMIT or COMMIT_DEFERRED_PROOFS past the digest or to a word \
                                already committed";

/// A `COMMIT_DEFERRED_PROOFS` word that is not a `KoalaBear` element: the AIR range checks it.
pub const COMMIT_DEFERRED_WORD: &str =
    "a COMMIT_DEFERRED_PROOFS word that is not a KoalaBear field element";

/// An ELF with the untrusted-program note, on a build without the `mprotect` feature: every
/// user-mode chip then asserts it has no real row.
pub const UNTRUSTED_PROGRAM: &str =
    "an ELF that enables untrusted programs, which a build without mprotect cannot prove";

/// An instruction at a pc that is not a multiple of four past the program base: the program chip
/// only has rows for aligned pcs (the executor's fetch rounds down).
pub const MISALIGNED_PC: &str = "an instruction at a pc not a multiple of four past the base";

/// A load or store address below `2^16` or at or above `2^48` (the AIR's address range).
pub const MEMORY_ADDRESS: &str = "a load or store address outside [2^16, 2^48)";

/// An ecall whose `t0` has bits above the syscall code's 32: the executor writes the code back,
/// and the AIR requires `t0` to be unchanged.
pub const SYSCALL_CODE: &str = "an ecall whose t0 has bits set above the 32-bit syscall code";

/// A precompile ecall argument at or above `2^48`: the AIR requires the top 16 bits to be zero.
pub const SYSCALL_ARGUMENT: &str = "a precompile ecall argument at or above 2^48";

/// A precompile pointer below `2^16`, unaligned, or whose slice reaches `2^48`.
pub const SYSCALL_POINTER: &str =
    "a precompile pointer below 2^16, not 8-byte aligned, or whose slice reaches 2^48";

/// A precompile whose second argument the AIR receives as zero, called with another.
pub const SYSCALL_ARGUMENT_NOT_ZERO: &str =
    "a precompile ecall whose second argument must be zero, called with another";

/// `HALT` with an exit code that is not a `KoalaBear` element: the AIR range checks it.
pub const EXIT_CODE: &str = "a HALT exit code that is not a KoalaBear field element";

/// `SIG_RETURN`: its chip asserts it has no real row without `mprotect`, and needs an untrusted
/// program in any case.
pub const SIG_RETURN: &str =
    "a SIG_RETURN, which only an untrusted program on an mprotect build can prove";

/// A `HINT_READ` word over memory already accessed, or over data the proof initializes otherwise:
/// the hint is proven as the word's initial value.
pub const HINT_OVERWRITE: &str = "a HINT_READ over memory already accessed or holding other data";

/// `POSEIDON2` on a word that is not a `KoalaBear` element: the AIR range checks every input word.
pub const POSEIDON2_INPUT: &str = "a POSEIDON2 input word that is not a KoalaBear field element";

/// `SHA_EXTEND` or `SHA_COMPRESS` reading a word with bits above 32: the AIR requires them zero.
pub const SHA_WORD: &str = "a SHA_EXTEND or SHA_COMPRESS word with bits set above 32";

/// A Weierstrass curve precompile coordinate not below the base field's modulus. The executor
/// reduces where the AIR's trace generation works on the raw input (its subtractions panic on a
/// subtrahend past the modulus plus the minuend); reduced inputs always prove, so any other is
/// refused, even where a proof might exist.
pub const NON_CANONICAL_FIELD_ELEMENT: &str =
    "a Weierstrass precompile coordinate that is not below the field modulus";

/// An Fp or Fp2 operation the AIR's trace generation cannot carry on its raw inputs (the executor
/// reduces them first): a subtraction of more than the modulus plus the minuend, or a product
/// whose quotient by the modulus does not fit the field's limbs.
pub const FIELD_OPERATION: &str =
    "an Fp or Fp2 operation whose raw inputs the AIR cannot carry (see the subtraction and product)";

/// A Weierstrass `ADD` of two points with the same x: the AIR inverts `q.x - p.x`.
pub const WEIERSTRASS_ADD_SAME_X: &str = "a Weierstrass ADD of two points with the same x";

/// A Weierstrass `DOUBLE` of a point with `y = 0`: the AIR divides by `2y`.
pub const WEIERSTRASS_DOUBLE_ZERO_Y: &str = "a Weierstrass DOUBLE of a point with y = 0";

/// `ED_ADD` on a point that is not a reduced point of the curve: the executor adds the point it
/// decompresses from `y` and the sign of `x`, the AIR the coordinates given.
pub const EDWARDS_POINT: &str = "an ED_ADD of a point that is not a reduced point of the curve";

/// `ED_DECOMPRESS` of a `y` not below the field modulus: the AIR range checks it.
pub const ED_DECOMPRESS_Y: &str = "an ED_DECOMPRESS of a y that is not below the field modulus";

/// `UINT256_MUL` whose product's quotient by the modulus does not fit 256 bits (the AIR's carry).
pub const UINT256_CARRY: &str =
    "a UINT256_MUL whose product divided by the modulus does not fit 256 bits";

/// A precompile access to a word no load, store, hint word or the image touches: the prover
/// initializes and finalizes only those words (the splicing VM does not count a precompile's
/// accesses), so the global memory argument fails.
pub const PRECOMPILE_ONLY_MEMORY: &str =
    "a precompile access to memory no load, store, hint or image word touches";
