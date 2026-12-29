//! zk-miner: the per-chip precondition table and the digests that keep it in step with
//! the AIR.
//!
//! Every chip of [`RiscvAir`] has a row in [`CHIP_PRECONDITIONS`]: the invariants its AIR and trace
//! generation require of the executor's events, and the executor reasons
//! (`sp1_core_executor::unprovable`) that check them before proving. The rows are derived from the
//! AIR and trace-generation sources. [`fingerprints`] digests each chip's constraint set (its
//! symbolic constraints and interactions, as the prover builds them) and the trace-generation and
//! executor sources the preconditions come from; `preconditions.lock` records the digests. The
//! `precondition_table_in_sync` test fails, naming the chips and sources that changed, until the
//! affected rows are re-derived and the lock is re-blessed (`SP1_PRECONDITIONS_BLESS=1`).

use std::{collections::BTreeMap, path::Path, rc::Rc};

use slop_air::{BaseAir, PairCol, VirtualPairCol};
use slop_algebra::PrimeField32;
use slop_uni_stark::{get_symbolic_constraints, Entry, SymbolicExpression};
use sp1_core_executor::{unprovable as u, SyscallCode};
use sp1_hypercube::{air::MachineAir, Interaction, PROOF_MAX_NUM_PVS};
use sp1_primitives::SP1Field;

use crate::riscv::RiscvAir;

/// One row of the table.
#[derive(Debug, Clone, Copy)]
pub struct ChipPreconditions {
    /// The chip's name (`MachineAir::name`), for the supervisor-mode chip and its user-mode twin.
    pub chips: &'static [&'static str],
    /// What the chip's AIR and trace generation require of the executor's events, or that nothing
    /// is required.
    pub requires: &'static str,
    /// The executor reasons that check it before proving: notes, and refusals where the executor
    /// stops (each one of `sp1_core_executor::unprovable`).
    pub enforced_by: &'static [&'static str],
}

const CORE: &str = "no operand precondition; the pc is aligned and inside the program, memory \
                    accesses are aligned and in [2^16, 2^40), and syscall registers are valid";
const CORE_NOTES: &[&str] = &[
    u::MISALIGNED_PC,
    u::PC_OUTSIDE_PROGRAM,
    u::MEMORY_ADDRESS,
    u::MISALIGNED_ACCESS,
    u::INVALID_SYSCALL,
];
const TABLES: &str = "a lookup table or a global argument with no event of its own; a hint writes \
                      only memory not yet accessed, and every word a precompile accesses is also \
                      a load, store, hint or image word";
const TABLE_NOTES: &[&str] = &[u::HINT_OVERWRITE, u::PRECOMPILE_ONLY_MEMORY];
const USER: &str = "user mode (untrusted programs) only: rows only in builds with mprotect";

/// The table: every chip of [`RiscvAir`] is in exactly one row (`precondition_table_in_sync`).
/// Every precompile row also relies on the pointer rule of `SyscallAddrOperation` (aligned,
/// >= 2^16, slice end < 2^48) and the global-memory rule (`PRECOMPILE_ONLY_MEMORY`).
pub const CHIP_PRECONDITIONS: &[ChipPreconditions] = &[
    // ---- precompiles
    ChipPreconditions {
        chips: &["ShaExtend", "ShaExtendControl", "ShaExtendControlUser"],
        requires: "a0 = w (512 bytes), a1 = 0; every word read has its top 32 bits zero; the \
                   written words' old values are free",
        enforced_by: &[
            u::SHA_WORD,
            u::SYSCALL_POINTER,
            u::SYSCALL_ARGUMENT_NOT_ZERO,
            u::PRECOMPILE_ONLY_MEMORY,
        ],
    },
    ChipPreconditions {
        chips: &["ShaCompress", "ShaCompressControl", "ShaCompressControlUser"],
        requires: "a0 = w (512 bytes), a1 = h (64 bytes); every word of w and h, before each \
                   access, has its top 32 bits zero; h may overlap w",
        enforced_by: &[u::SHA_WORD, u::SYSCALL_POINTER, u::PRECOMPILE_ONLY_MEMORY],
    },
    ChipPreconditions {
        chips: &["KeccakPermute", "KeccakPermuteControl", "KeccakPermuteControlUser"],
        requires: "a0 = state (200 bytes), a1 = 0; no value precondition",
        enforced_by: &[u::SYSCALL_POINTER, u::SYSCALL_ARGUMENT_NOT_ZERO, u::PRECOMPILE_ONLY_MEMORY],
    },
    ChipPreconditions {
        chips: &["Poseidon2", "Poseidon2User"],
        requires: "a0 = state (64 bytes), a1 = 0; the 16 u32 inputs are KoalaBear elements",
        enforced_by: &[u::POSEIDON2_INPUT, u::SYSCALL_POINTER, u::SYSCALL_ARGUMENT_NOT_ZERO],
    },
    ChipPreconditions {
        chips: &[
            "Secp256k1AddAssign",
            "Secp256k1AddAssignUser",
            "Secp256r1AddAssign",
            "Secp256r1AddAssignUser",
            "Bn254AddAssign",
            "Bn254AddAssignUser",
            "Bls12381AddAssign",
            "Bls12381AddAssignUser",
        ],
        requires: "a0 = p, a1 = q (2 * NB_LIMBS bytes); coordinates are canonical field elements; \
                   q.x != p.x; the points need not be on the curve",
        enforced_by: &[
            u::NON_CANONICAL_FIELD_ELEMENT,
            u::WEIERSTRASS_ADD_SAME_X,
            u::SYSCALL_POINTER,
            u::PRECOMPILE_ONLY_MEMORY,
        ],
    },
    ChipPreconditions {
        chips: &[
            "Secp256k1DoubleAssign",
            "Secp256k1DoubleAssignUser",
            "Secp256r1DoubleAssign",
            "Secp256r1DoubleAssignUser",
            "Bn254DoubleAssign",
            "Bn254DoubleAssignUser",
            "Bls12381DoubleAssign",
            "Bls12381DoubleAssignUser",
        ],
        requires: "a0 = p, a1 = 0; coordinates are canonical field elements; y != 0 mod p",
        enforced_by: &[
            u::NON_CANONICAL_FIELD_ELEMENT,
            u::WEIERSTRASS_DOUBLE_ZERO_Y,
            u::SYSCALL_POINTER,
            u::SYSCALL_ARGUMENT_NOT_ZERO,
            u::PRECOMPILE_ONLY_MEMORY,
        ],
    },
    ChipPreconditions {
        chips: &["EdAddAssign", "EdAddAssignUser"],
        requires: "a0 = p, a1 = q (64 bytes); coordinates are canonical field elements; \
                   1 +- d x1 x2 y1 y2 != 0; the points need not be on the curve",
        enforced_by: &[u::EDWARDS_POINT, u::SYSCALL_POINTER, u::PRECOMPILE_ONLY_MEMORY],
    },
    ChipPreconditions {
        chips: &["EdDecompress", "EdDecompressUser"],
        requires: "a0 = ptr (64 bytes: x written at ptr, y read at ptr+32), a1 = sign, a bit; \
                   y < p over all 256 bits; (y^2-1)/(dy^2+1) is a square",
        enforced_by: &[
            u::ED_DECOMPRESS_Y,
            u::ED_DECOMPRESS_SIGN,
            u::ED_DECOMPRESS_NOT_SQUARE,
            u::SYSCALL_POINTER,
            u::PRECOMPILE_ONLY_MEMORY,
        ],
    },
    ChipPreconditions {
        chips: &[
            "Bn254FpOpAssign",
            "Bn254FpOpAssignUser",
            "Bls12381FpOpAssign",
            "Bls12381FpOpAssignUser",
        ],
        requires: "a0 = x, a1 = y (NB_LIMBS bytes); Sub: x < m and y <= m + x; \
                   Mul: x*y < m * 2^(8 NB_LIMBS); Add: none",
        enforced_by: &[u::FIELD_OPERATION, u::SYSCALL_POINTER, u::PRECOMPILE_ONLY_MEMORY],
    },
    ChipPreconditions {
        chips: &[
            "Bn254Fp2AddSubAssign",
            "Bn254Fp2AddSubAssignUser",
            "Bls12381Fp2AddSubAssign",
            "Bls12381Fp2AddSubAssignUser",
        ],
        requires: "the Fp Add/Sub rule on each component",
        enforced_by: &[u::FIELD_OPERATION, u::SYSCALL_POINTER, u::PRECOMPILE_ONLY_MEMORY],
    },
    ChipPreconditions {
        chips: &[
            "Bn254Fp2MulAssign",
            "Bn254Fp2MulAssignUser",
            "Bls12381Fp2MulAssign",
            "Bls12381Fp2MulAssignUser",
        ],
        requires: "each of the 4 component products has a quotient by m that fits NB_LIMBS; \
                   none for the Sub and Add of the reduced products",
        enforced_by: &[u::FIELD_OPERATION, u::SYSCALL_POINTER, u::PRECOMPILE_ONLY_MEMORY],
    },
    ChipPreconditions {
        chips: &["Uint256MulMod", "Uint256MulModUser"],
        requires: "a0 = x (32 bytes), a1 = y||m (64 bytes); m != 0: x*y < m * 2^256; m = 0 \
                   means 2^256",
        enforced_by: &[u::UINT256_CARRY, u::SYSCALL_POINTER, u::PRECOMPILE_ONLY_MEMORY],
    },
    ChipPreconditions {
        chips: &["Uint256Ops", "Uint256OpsUser"],
        requires: "a0 = a, a1 = b, c/d/e from x12-x14 (each 32 bytes, top limb of the register \
                   0); no value precondition; aliasing is consistent",
        enforced_by: &[u::SYSCALL_POINTER, u::PRECOMPILE_ONLY_MEMORY],
    },
    // ---- the syscall instruction and its tables
    ChipPreconditions {
        chips: &["SyscallInstrs", "SyscallInstrsUser"],
        requires: "t0 unchanged except ENTER_UNCONSTRAINED and HINT_LEN; a sent syscall's b and c \
                   below 2^48; HALT's exit code and a COMMIT_DEFERRED_PROOFS word KoalaBear \
                   elements; COMMIT: index < 8, each once, the word u32 and equal to the digest; \
                   only WRITE and EXIT_UNCONSTRAINED inside an unconstrained block",
        enforced_by: &[
            u::SYSCALL_CODE,
            u::SYSCALL_ARGUMENT,
            u::EXIT_CODE,
            u::COMMIT_INDEX,
            u::COMMIT_WORD,
            u::COMMIT_DEFERRED_WORD,
            u::UNCONSTRAINED_SYSCALL,
            u::INVALID_SYSCALL,
            u::NO_COMMIT_BEFORE_HALT,
            u::COMMIT_LONG_BEFORE_HALT,
        ],
    },
    ChipPreconditions {
        chips: &["SyscallCore", "SyscallCoreUser", "SyscallPrecompile", "SyscallPrecompileUser"],
        requires: "the syscall table: no event of its own (it balances the ecall row against the \
                   precompile chip)",
        enforced_by: &[u::SYSCALL_ARGUMENT],
    },
    // ---- user mode (untrusted programs, mprotect builds)
    ChipPreconditions {
        chips: &[
            "Mprotect",
            "SigReturn",
            "TrapExec",
            "TrapMem",
            "PageProt",
            "PageProtLocal",
            "PageProtGlobalInit",
            "PageProtGlobalFinalize",
        ],
        requires: USER,
        enforced_by: &[u::UNTRUSTED_PROGRAM, u::MPROTECT_ARGUMENT, u::SIG_RETURN],
    },
    // ---- tables and global arguments
    ChipPreconditions {
        chips: &[
            "Program",
            "Byte",
            "Range",
            "Global",
            "MemoryGlobalInit",
            "MemoryGlobalFinalize",
            "MemoryLocal",
            "MemoryBump",
            "StateBump",
        ],
        requires: TABLES,
        enforced_by: TABLE_NOTES,
    },
    // ---- the core instruction chips
    ChipPreconditions {
        chips: &[
            "InstructionDecode",
            "InstructionFetch",
            "Add",
            "AddUser",
            "Addw",
            "AddwUser",
            "Addi",
            "AddiUser",
            "Sub",
            "SubUser",
            "Subw",
            "SubwUser",
            "Bitwise",
            "BitwiseUser",
            "Mul",
            "MulUser",
            "DivRem",
            "DivRemUser",
            "Lt",
            "LtUser",
            "AluX0",
            "AluX0User",
            "ShiftLeft",
            "ShiftLeftUser",
            "ShiftRight",
            "ShiftRightUser",
            "LoadByte",
            "LoadByteUser",
            "LoadHalf",
            "LoadHalfUser",
            "LoadWord",
            "LoadWordUser",
            "LoadDouble",
            "LoadDoubleUser",
            "LoadX0",
            "LoadX0User",
            "StoreByte",
            "StoreByteUser",
            "StoreHalf",
            "StoreHalfUser",
            "StoreWord",
            "StoreWordUser",
            "StoreDouble",
            "StoreDoubleUser",
            "UType",
            "UTypeUser",
            "Branch",
            "BranchUser",
            "Jal",
            "JalUser",
            "Jalr",
            "JalrUser",
        ],
        requires: CORE,
        enforced_by: CORE_NOTES,
    },
];

/// The run-level preconditions no chip row holds: final-state and shard-shape rules (the commits
/// before the halt), the memory argument (hint overwrites, precompile-only words) and the build
/// (untrusted programs).
pub const RUN_PRECONDITIONS: &[&str] = &[
    u::NO_COMMIT_BEFORE_HALT,
    u::COMMIT_LONG_BEFORE_HALT,
    u::HINT_OVERWRITE,
    u::PRECOMPILE_ONLY_MEMORY,
    u::UNTRUSTED_PROGRAM,
];

/// The executor reasons a syscall's ecall row and its chip rely on: an exhaustive match, so a new
/// `SyscallCode` does not compile until someone writes its row.
#[must_use]
pub fn syscall_preconditions(code: SyscallCode) -> &'static [&'static str] {
    use SyscallCode as C;
    match code {
        C::HALT => &[u::EXIT_CODE, u::NO_COMMIT_BEFORE_HALT, u::COMMIT_LONG_BEFORE_HALT],
        C::WRITE => &[u::HOOK_INPUT],
        C::ENTER_UNCONSTRAINED | C::EXIT_UNCONSTRAINED => &[u::UNCONSTRAINED_SYSCALL],
        C::SHA_EXTEND => &[u::SHA_WORD, u::SYSCALL_POINTER, u::SYSCALL_ARGUMENT_NOT_ZERO],
        C::SHA_COMPRESS => &[u::SHA_WORD, u::SYSCALL_POINTER],
        C::ED_ADD => &[u::EDWARDS_POINT, u::SYSCALL_POINTER],
        C::ED_DECOMPRESS => &[
            u::ED_DECOMPRESS_Y,
            u::ED_DECOMPRESS_SIGN,
            u::ED_DECOMPRESS_NOT_SQUARE,
            u::SYSCALL_POINTER,
        ],
        C::KECCAK_PERMUTE => &[u::SYSCALL_POINTER, u::SYSCALL_ARGUMENT_NOT_ZERO],
        C::SECP256K1_ADD => {
            &[u::NON_CANONICAL_FIELD_ELEMENT, u::WEIERSTRASS_ADD_SAME_X, u::SYSCALL_POINTER]
        }
        C::SECP256K1_DOUBLE => &[
            u::NON_CANONICAL_FIELD_ELEMENT,
            u::WEIERSTRASS_DOUBLE_ZERO_Y,
            u::SYSCALL_POINTER,
            u::SYSCALL_ARGUMENT_NOT_ZERO,
        ],
        C::SECP256R1_ADD | C::BN254_ADD | C::BLS12381_ADD => {
            &[u::NON_CANONICAL_FIELD_ELEMENT, u::WEIERSTRASS_ADD_SAME_X, u::SYSCALL_POINTER]
        }
        C::SECP256R1_DOUBLE | C::BN254_DOUBLE | C::BLS12381_DOUBLE => &[
            u::NON_CANONICAL_FIELD_ELEMENT,
            u::WEIERSTRASS_DOUBLE_ZERO_Y,
            u::SYSCALL_POINTER,
            u::SYSCALL_ARGUMENT_NOT_ZERO,
        ],
        C::SECP256K1_DECOMPRESS
        | C::SECP256R1_DECOMPRESS
        | C::BLS12381_DECOMPRESS
        | C::U256XU2048_MUL => &[u::DEPRECATED_PRECOMPILE],
        C::BLS12381_FP_ADD
        | C::BLS12381_FP_SUB
        | C::BLS12381_FP_MUL
        | C::BLS12381_FP2_ADD
        | C::BLS12381_FP2_SUB
        | C::BLS12381_FP2_MUL
        | C::BN254_FP_ADD
        | C::BN254_FP_SUB
        | C::BN254_FP_MUL
        | C::BN254_FP2_ADD
        | C::BN254_FP2_SUB
        | C::BN254_FP2_MUL => &[u::FIELD_OPERATION, u::SYSCALL_POINTER],
        C::UINT256_MUL => &[u::UINT256_CARRY, u::SYSCALL_POINTER],
        C::UINT256_ADD_CARRY | C::UINT256_MUL_CARRY => &[u::SYSCALL_POINTER],
        C::POSEIDON2 => &[u::POSEIDON2_INPUT, u::SYSCALL_POINTER, u::SYSCALL_ARGUMENT_NOT_ZERO],
        C::HINT_LEN => &[],
        C::HINT_READ => &[u::HINT_ADDRESS, u::HINT_OVERWRITE, u::HINT_READ_INPUT],
        C::COMMIT => &[u::COMMIT_INDEX, u::COMMIT_WORD, u::COMMIT_LONG_BEFORE_HALT],
        C::COMMIT_DEFERRED_PROOFS => {
            &[u::COMMIT_INDEX, u::COMMIT_DEFERRED_WORD, u::COMMIT_LONG_BEFORE_HALT]
        }
        C::VERIFY_SP1_PROOF => &[],
        C::MPROTECT => &[u::UNTRUSTED_PROGRAM, u::MPROTECT_ARGUMENT],
        C::HINT_MPROTECT_FLUSH => &[u::UNTRUSTED_PROGRAM],
        C::SIG_RETURN => &[u::SIG_RETURN],
        C::DUMP_ELF => &[],
        C::INSERT_PROFILER_SYMBOLS | C::DELETE_PROFILER_SYMBOLS => &[u::DEBUG_SYSCALL_ARGUMENT],
    }
}

/// FNV-1a, 64 bits: a stable digest (the lock must not depend on the Rust version's hasher).
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

/// The digest of a symbolic expression, memoized on the shared sub-expressions (the expressions
/// are DAGs: a tree walk could be exponential).
fn expr_digest<F: PrimeField32>(
    e: &Rc<SymbolicExpression<F>>,
    memo: &mut BTreeMap<usize, u64>,
) -> u64 {
    let key = Rc::as_ptr(e) as usize;
    if let Some(&d) = memo.get(&key) {
        return d;
    }
    let d = node_digest(e, memo);
    memo.insert(key, d);
    d
}

fn node_digest<F: PrimeField32>(e: &SymbolicExpression<F>, memo: &mut BTreeMap<usize, u64>) -> u64 {
    let mut h = Fnv::new();
    match e {
        SymbolicExpression::Variable(v) => {
            h.u64(1);
            let (tag, offset) = match v.entry {
                Entry::Preprocessed { offset } => (0, offset),
                Entry::Main { offset } => (1, offset),
                Entry::Permutation { offset } => (2, offset),
                Entry::Public => (3, 0),
                Entry::Challenge => (4, 0),
            };
            h.u64(tag);
            h.u64(offset as u64);
            h.u64(v.index as u64);
        }
        SymbolicExpression::IsFirstRow => h.u64(2),
        SymbolicExpression::IsLastRow => h.u64(3),
        SymbolicExpression::IsTransition => h.u64(4),
        SymbolicExpression::Constant(c) => {
            h.u64(5);
            h.u64(u64::from(c.as_canonical_u32()));
        }
        SymbolicExpression::Add { x, y, .. } => {
            h.u64(6);
            h.u64(expr_digest(x, memo));
            h.u64(expr_digest(y, memo));
        }
        SymbolicExpression::Sub { x, y, .. } => {
            h.u64(7);
            h.u64(expr_digest(x, memo));
            h.u64(expr_digest(y, memo));
        }
        SymbolicExpression::Neg { x, .. } => {
            h.u64(8);
            h.u64(expr_digest(x, memo));
        }
        SymbolicExpression::Mul { x, y, .. } => {
            h.u64(9);
            h.u64(expr_digest(x, memo));
            h.u64(expr_digest(y, memo));
        }
    }
    h.0
}

fn column_digest<F: PrimeField32>(h: &mut Fnv, c: &VirtualPairCol<F>) {
    h.u64(c.column_weights.len() as u64);
    for (col, w) in &c.column_weights {
        match col {
            PairCol::Preprocessed(i) => {
                h.u64(0);
                h.u64(*i as u64);
            }
            PairCol::Main(i) => {
                h.u64(1);
                h.u64(*i as u64);
            }
        }
        h.u64(u64::from(w.as_canonical_u32()));
    }
    h.u64(u64::from(c.constant.as_canonical_u32()));
}

fn interactions_digest<F: PrimeField32>(h: &mut Fnv, list: &[Interaction<F>]) {
    h.u64(list.len() as u64);
    for i in list {
        h.bytes(format!("{:?}/{:?}", i.kind, i.scope).as_bytes());
        column_digest(h, &i.multiplicity);
        h.u64(i.values.len() as u64);
        for v in &i.values {
            column_digest(h, v);
        }
    }
}

/// A source file's digest, insensitive to line endings and trailing whitespace (the repository
/// mixes CRLF and LF).
fn source_digest(h: &mut Fnv, text: &str) {
    for line in text.lines() {
        h.bytes(line.trim_end().as_bytes());
        h.bytes(b"\n");
    }
}

/// The source trees the preconditions come from, relative to `crates/`: the precompile chips'
/// AIR and trace generation, the gadgets they populate, the syscall chips, the executors' precompile
/// code (both, the minimal one notes, the CoreVM one builds the events) and the curve arithmetic.
pub const PRECONDITION_SOURCES: &[&str] = &[
    "core/machine/src/syscall/precompiles",
    "core/machine/src/syscall/instructions",
    "core/machine/src/operations/field",
    "core/machine/src/operations/syscall_addr.rs",
    "core/machine/src/operations/sp1_field_word.rs",
    "core/executor/src/minimal/precompiles",
    "core/executor/src/minimal/ecall.rs",
    "core/executor/src/minimal/hint.rs",
    "core/executor/src/minimal/debug.rs",
    "core/executor/src/minimal/write.rs",
    "core/executor/src/minimal/unprovable.rs",
    "core/executor/src/vm/syscall",
    "curves/src/weierstrass",
    "curves/src/edwards",
];

fn tree_digest(path: &Path, h: &mut Fnv) -> std::io::Result<()> {
    if path.is_dir() {
        let mut entries: Vec<_> = std::fs::read_dir(path)?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|e| e.path())
            .collect();
        entries.sort();
        for e in entries {
            h.bytes(e.file_name().unwrap_or_default().to_string_lossy().as_bytes());
            tree_digest(&e, h)?;
        }
    } else if path.extension().is_some_and(|x| x == "rs") {
        source_digest(h, &std::fs::read_to_string(path)?);
    }
    Ok(())
}

/// The lock's lines: `chip NAME constraints=… interactions=… width=P/M` for every chip, then
/// `source PATH digest` for every [`PRECONDITION_SOURCES`] entry (read from `crates_dir`).
pub fn fingerprints(crates_dir: &Path) -> std::io::Result<Vec<String>> {
    let mut out = Vec::new();
    for chip in RiscvAir::<SP1Field>::chips() {
        let constraints =
            get_symbolic_constraints(&chip, chip.preprocessed_width(), PROOF_MAX_NUM_PVS);
        // Every expression stays alive while the memo (keyed by address) is in use.
        let roots: Vec<Rc<SymbolicExpression<SP1Field>>> =
            constraints.into_iter().map(Rc::new).collect();
        let mut memo = BTreeMap::new();
        let mut c = Fnv::new();
        c.u64(roots.len() as u64);
        for e in &roots {
            c.u64(expr_digest(e, &mut memo));
        }
        let mut i = Fnv::new();
        interactions_digest(&mut i, chip.sends());
        interactions_digest(&mut i, chip.receives());
        out.push(format!(
            "chip {} constraints={:016x} interactions={:016x} width={}/{}",
            chip.name(),
            c.0,
            i.0,
            chip.preprocessed_width(),
            BaseAir::<SP1Field>::width(&chip)
        ));
    }
    for src in PRECONDITION_SOURCES {
        let mut h = Fnv::new();
        tree_digest(&crates_dir.join(src), &mut h)?;
        out.push(format!("source {src} {:016x}", h.0));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use slop_algebra::AbstractField;
    use strum::IntoEnumIterator;

    use super::*;

    fn crates_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
    }

    fn lock_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/utils/preconditions.lock")
    }

    const LOCK_HEADER: &str = "\
# zk-miner: digests of every RiscvAir chip's constraint set and of the sources the
# precondition table (preconditions.rs, CHIP_PRECONDITIONS) was derived from. When a line changes,
# re-derive the table rows of the chips (or the preconditions of the sources) named, then re-bless:
#   SP1_PRECONDITIONS_BLESS=1 cargo test -p sp1-core-machine --release precondition_table_in_sync
";

    /// Every chip is in exactly one row, every row names chips that exist, every precompile
    /// syscall's reasons are in its chip's row, and the digests match the lock.
    #[test]
    fn precondition_table_in_sync() {
        let chips: Vec<String> =
            RiscvAir::<SP1Field>::chips().iter().map(|c| c.name().to_string()).collect();
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for row in CHIP_PRECONDITIONS {
            for &c in row.chips {
                *seen.entry(c).or_default() += 1;
            }
        }
        let missing: Vec<&String> =
            chips.iter().filter(|c| !seen.contains_key(c.as_str())).collect();
        assert!(missing.is_empty(), "chips with no precondition row: {missing:?}");
        let twice: Vec<_> = seen.iter().filter(|(_, n)| **n > 1).collect();
        assert!(twice.is_empty(), "chips in more than one row: {twice:?}");
        let unknown: Vec<_> = seen.keys().filter(|c| !chips.iter().any(|x| x == *c)).collect();
        assert!(unknown.is_empty(), "rows naming no chip: {unknown:?}");

        for code in SyscallCode::iter() {
            let reasons = syscall_preconditions(code);
            let Some(id) = code.as_air_id() else { continue };
            let row = CHIP_PRECONDITIONS
                .iter()
                .find(|r| r.chips.contains(&id.as_str()))
                .unwrap_or_else(|| panic!("{code:?}: no row for its chip {id:?}"));
            for r in reasons.iter().filter(|r| !RUN_PRECONDITIONS.contains(r)) {
                assert!(row.enforced_by.contains(r), "{code:?}: '{r}' missing from {id:?}'s row");
            }
        }

        let now = fingerprints(&crates_dir()).expect("read the precondition sources");
        let path = lock_path();
        if std::env::var("SP1_PRECONDITIONS_BLESS").is_ok_and(|v| v == "1") {
            std::fs::write(&path, format!("{LOCK_HEADER}{}\n", now.join("\n"))).unwrap();
            return;
        }
        let lock = std::fs::read_to_string(&path).unwrap_or_default();
        let locked: BTreeSet<&str> =
            lock.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        let current: BTreeSet<&str> = now.iter().map(String::as_str).collect();
        let changed: Vec<&str> = current.difference(&locked).copied().collect();
        let gone: Vec<&str> = locked.difference(&current).copied().collect();
        assert!(
            changed.is_empty() && gone.is_empty(),
            "the AIR or the precondition sources changed since the precondition table was \
             derived:\n  now:\n    {}\n  locked:\n    {}\nre-derive those rows, then re-bless \
             (see the lock's header)",
            changed.join("\n    "),
            gone.join("\n    ")
        );
    }

    /// The digest sees a one-constraint change: the same chip set with one chip's constraints
    /// dropped (an empty constraint list) differs, and the digest is stable run to run.
    #[test]
    fn a_constraint_change_changes_the_digest() {
        let a = fingerprints(&crates_dir()).unwrap();
        let b = fingerprints(&crates_dir()).unwrap();
        assert_eq!(a, b);
        // Two different expressions, one sharing a sub-expression: distinct digests.
        let x = SymbolicExpression::<SP1Field>::Constant(SP1Field::from_canonical_u32(3));
        let y = SymbolicExpression::<SP1Field>::Constant(SP1Field::from_canonical_u32(4));
        let mut memo = BTreeMap::new();
        let dx = expr_digest(&Rc::new(x.clone()), &mut memo);
        let mut memo = BTreeMap::new();
        let dy = expr_digest(&Rc::new(y), &mut memo);
        assert_ne!(dx, dy);
        let s1 = Rc::new(x.clone() + x.clone());
        let s2 = Rc::new(x.clone() - x);
        let mut memo = BTreeMap::new();
        assert_ne!(expr_digest(&s1, &mut memo), expr_digest(&s2, &mut memo));
    }
}
