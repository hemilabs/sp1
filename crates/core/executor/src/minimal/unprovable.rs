//! zk-miner: the reasons the portable executor gives for a run it executes cleanly but whose proof
//! must fail (see `MinimalExecutor::unprovable`). Each names a check the AIR or the prover's trace
//! generation makes and the portable executor does not; the note never changes execution.

/// A `COMMIT` or `COMMIT_DEFERRED_PROOFS` past its digest's eight words, or to a word already
/// committed with another value: the AIR checks every commit row against the shard's final digest.
pub const COMMIT_INDEX: &str = "a COMMIT or COMMIT_DEFERRED_PROOFS past the digest or to a word \
                                already committed with another value";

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

/// A load or store address below `2^16` (the registers' guard). The AIR takes addresses up to
/// `2^48`, but the prover's touched-address bitmap (`CompressedMemory`) and this executor's memory
/// (`MAX_LOG_ADDR`) end at `2^40`: an access at or above `2^40` is an execution error
/// (`InvalidMemoryAccess`), so this note covers the range below.
pub const MEMORY_ADDRESS: &str = "a load or store address outside [2^16, 2^40)";

/// A `HINT_READ` that would write at or above `2^40`: the end of the prover's touched-address
/// bitmap and of the executor's memory. Refused (the executor stops); hints anywhere below are
/// accepted.
pub const HINT_ADDRESS: &str = "a HINT_READ that writes at or above 2^40";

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

/// `ED_ADD` with a coordinate not below the modulus or a zero denominator `1 +- d x1 x2 y1 y2`:
/// the AIR requires both. The AIR does not check the curve, and the executor adds any point with
/// the AIR's formula, so a point off the curve is not noted.
pub const EDWARDS_POINT: &str =
    "an ED_ADD of a coordinate not below the modulus, or with a zero denominator";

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

/// A `HALT` with no `COMMIT` or no `COMMIT_DEFERRED_PROOFS` before it: the run must commit both
/// digests before `HALT` (the recursion's `assert_complete` checks both commit flags). A word left
/// uncommitted is 0 in the executor and in the AIR alike. The SDK's `syscall_halt` commits all
/// sixteen.
pub const NO_COMMIT_BEFORE_HALT: &str =
    "a HALT before any COMMIT, or before any COMMIT_DEFERRED_PROOFS";

/// A `COMMIT` or `COMMIT_DEFERRED_PROOFS` more than `COMMIT_TO_HALT_LIMIT` instructions before the
/// `HALT`: the splicer keeps the commits and the halt in one shard, within the room it keeps for
/// `syscall_halt`. That depends on the element threshold: the provability check's shape pass
/// decides it exactly at every tier it runs at, and this conservative bound applies where that
/// pass does not run.
pub const COMMIT_LONG_BEFORE_HALT: &str = "a COMMIT or COMMIT_DEFERRED_PROOFS long before the HALT";

// zk-miner: reasons the portable executor refuses with `ExecutionError::Unprovable`
// (`SyscallContext::refuse_unprovable`, it stops) rather than notes, or notes and goes on where
// it can compute a result. No provable run reaches any of them.

/// A deprecated precompile (`*_DECOMPRESS` of a Weierstrass curve, `U256XU2048_MUL`): the executor
/// does not run it.
pub const DEPRECATED_PRECOMPILE: &str =
    "a deprecated precompile (a Weierstrass DECOMPRESS or U256XU2048_MUL)";

/// `ED_DECOMPRESS` with a sign other than 0 or 1: the chip receives the sign as a bit.
pub const ED_DECOMPRESS_SIGN: &str = "an ED_DECOMPRESS whose sign is neither 0 nor 1";

/// `ED_DECOMPRESS` of a `y` with no `x` on the curve: neither the executor nor the chip's trace
/// generation has a square root.
pub const ED_DECOMPRESS_NOT_SQUARE: &str = "an ED_DECOMPRESS of a y no point of the curve has";

/// A `COMMIT` word with bits above 32: the AIR binds the word to the digest's four bytes.
pub const COMMIT_WORD: &str = "a COMMIT word with bits set above 32";

/// A `HINT_READ` with no input left, of a length other than the next input's, or to an address not
/// a multiple of eight.
pub const HINT_READ_INPUT: &str =
    "a HINT_READ past the input, of another length than the next input's, or unaligned";

/// An ecall other than `WRITE` or `EXIT_UNCONSTRAINED` in an unconstrained block, or an
/// `EXIT_UNCONSTRAINED` outside one.
pub const UNCONSTRAINED_SYSCALL: &str =
    "a syscall an unconstrained block may not make, or EXIT_UNCONSTRAINED outside one";

/// An ecall whose `t0` names no syscall.
pub const INVALID_SYSCALL: &str = "an ecall with a syscall number that names no syscall";

/// A jump to a pc outside the program: the program chip has no row for it.
pub const PC_OUTSIDE_PROGRAM: &str = "an instruction fetched from outside the program";

/// A load or store whose address is not a multiple of its width: the AIR requires the alignment.
pub const MISALIGNED_ACCESS: &str = "a load or store at an address not aligned to its width";

/// An `MPROTECT` whose address is not a page in [0, 2^48) or whose protection is not one of the
/// permitted combinations.
pub const MPROTECT_ARGUMENT: &str = "an MPROTECT of an address or protection it does not accept";

/// `INSERT_PROFILER_SYMBOLS` or `DELETE_PROFILER_SYMBOLS` with a buffer that is not the profiler's
/// JSON (an empty or short buffer included).
pub const DEBUG_SYSCALL_ARGUMENT: &str =
    "a profiler-symbols syscall whose buffer is not the profiler's JSON";

/// A `WRITE` to a host hook file descriptor (ecrecover, Ed25519 decompression, BLS12-381, Fp,
/// RSA) whose buffer the hook does not accept (a wrong length, a zero or non-canonical element).
pub const HOOK_INPUT: &str = "a WRITE to a host hook with a buffer the hook does not accept";
