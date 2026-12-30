//! zk-miner: guests the portable executor runs cleanly but notes as unprovable, proven on the CPU
//! prover: each fails to prove, and its honest variant proves. This ties the executor's notes to
//! the AIR they stand for.

use std::{borrow::Borrow, sync::Arc};

use slop_algebra::PrimeField32;
use slop_basefold::FriConfig;
use sp1_core_executor::{
    add_halt, unprovable, Instruction, MinimalExecutor, Opcode, Program, Register, SP1Context,
    SP1CoreOpts, SupervisorMode, SyscallCode,
};
use sp1_hypercube::{
    air::PublicValues,
    prover::{CpuShardProver, SP1InnerPcsProver, SimpleProver},
    SP1InnerPcs, ShardVerifier,
};
use sp1_primitives::{SP1Field, SP1GlobalContext};
use Register::{X10, X11, X5, X6, X7};

use crate::{io::SP1Stdin, riscv::RiscvAir, utils::prove_core};

/// Free memory well above the registers' guard.
const P: u64 = 0x10_0000;

fn li(rd: Register, value: u64) -> Instruction {
    Instruction::new(Opcode::ADDI, rd as u8, 0, value, false, true)
}

fn syscall(code: SyscallCode, a0: u64, a1: u64) -> Vec<Instruction> {
    vec![
        li(X5, code as u64),
        li(X10, a0),
        li(X11, a1),
        Instruction::new(Opcode::ECALL, X5 as u8, X10 as u64, X11 as u64, false, false),
    ]
}

fn store(addr: u64, words: &[u64]) -> Vec<Instruction> {
    let mut out = vec![li(X6, addr)];
    for (i, &word) in words.iter().enumerate() {
        out.push(li(X7, word));
        out.push(Instruction::new(Opcode::SD, X7 as u8, X6 as u64, 8 * i as u64, false, true));
    }
    out
}

fn program(instructions: Vec<Instruction>) -> Program {
    let mut instructions = with_commits(instructions);
    add_halt(&mut instructions);
    Program::new(instructions, 0, 0)
}

/// `instructions`, then the sixteen commits `syscall_halt` makes (zero words), skipping a word
/// the instructions commit themselves (an `li` of t0 to a commit code, then `li` a0, index).
fn with_commits(mut instructions: Vec<Instruction>) -> Vec<Instruction> {
    let mut taken = Vec::new();
    for w in instructions.windows(2) {
        let code = w[0].op_c & 0xffff_ffff;
        if w[0].opcode == Opcode::ADDI && w[0].op_a == X5 as u8 && w[1].op_a == X10 as u8 {
            taken.push((code, w[1].op_c));
        }
    }
    for code in [SyscallCode::COMMIT, SyscallCode::COMMIT_DEFERRED_PROOFS] {
        for i in 0..8 {
            if !taken.contains(&(code as u64, i)) {
                instructions.extend(syscall(code, i, 0));
            }
        }
    }
    instructions
}

/// The portable executor's note for `instructions` (then the halt), fed `inputs`.
fn note(instructions: &[Instruction], inputs: &[Vec<u8>]) -> Option<&'static str> {
    let mut executor = MinimalExecutor::<SupervisorMode>::new(
        Arc::new(program(instructions.to_vec())),
        false,
        None,
    );
    for input in inputs {
        executor.with_input(input);
    }
    // A run the executor refuses with a typed error counts as its note.
    loop {
        match executor.try_execute_chunk() {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(sp1_core_executor::ExecutionError::Unprovable(_)) => return executor.unprovable(),
            Err(e) => panic!("{e}"),
        }
    }
    assert!(executor.is_done());
    executor.unprovable()
}

/// Whether the CPU prover proves `instructions` (then the halt), fed `inputs`: every shard proof
/// verifies and the global cumulative sum (the memory argument across shards, which
/// `MachineVerifier::verify` leaves to the caller) is zero, as `sp1-prover`'s core verifier checks.
/// A panic anywhere in proving counts as a failure.
async fn proves(instructions: &[Instruction], inputs: &[Vec<u8>]) -> bool {
    let program = Arc::new(program(instructions.to_vec()));
    let mut stdin = SP1Stdin::new();
    for input in inputs {
        stdin.write_vec(input.clone());
    }
    tokio::spawn(async move {
        let verifier = ShardVerifier::from_basefold_parameters(
            FriConfig::default_fri_config(),
            21,
            22,
            RiscvAir::machine(),
        );
        let shard_prover =
            CpuShardProver::<SP1GlobalContext, SP1InnerPcs, SP1InnerPcsProver, _>::new(
                verifier.clone(),
            );
        let prover = SimpleProver::new(verifier, shard_prover);
        let (pk, vk) = prover.setup(program.clone()).await;
        let pk = unsafe { pk.into_inner() };
        let Ok((proof, _)) =
            prove_core(&prover, pk, program, stdin, SP1CoreOpts::default(), SP1Context::default())
                .await
        else {
            return false;
        };
        if prover.verify(&vk, &proof).is_err() {
            return false;
        }
        let mut sum = Some(vk.initial_global_cumulative_sum);
        for shard in &proof.shard_proofs {
            let values: &PublicValues<[_; 4], [_; 3], [_; 4], _> =
                shard.public_values.as_slice().borrow();
            sum = sum.and_then(|sum| sum.checked_add(values.global_cumulative_sum));
        }
        sum.is_some_and(|sum| sum.is_zero())
    })
    .await
    .unwrap_or(false)
}

/// Asserts the executor notes `bad` with `reason` and `bad` fails to prove, while `good` is not
/// noted and proves.
async fn check(
    reason: &'static str,
    bad: &[Instruction],
    good: &[Instruction],
    inputs: &[Vec<u8>],
) {
    assert_eq!(note(bad, inputs), Some(reason));
    assert_eq!(note(good, inputs), None);
    assert!(proves(good, inputs).await, "the honest variant must prove ({reason})");
    assert!(!proves(bad, inputs).await, "the noted program must not prove ({reason})");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_store_below_the_guard_does_not_prove() {
    check(unprovable::MEMORY_ADDRESS, &store(0x8000, &[1]), &store(0x1_0000, &[1]), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_misaligned_pc_does_not_prove() {
    let jump = |offset: u64| {
        vec![Instruction::new(Opcode::JAL, 0, offset, 0, true, true), li(X6, 1), li(X6, 2)]
    };
    check(unprovable::MISALIGNED_PC, &jump(6), &jump(8), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_double_with_a_second_argument_does_not_prove() {
    // BN254's generator, (1, 2).
    let double = |a1: u64| {
        let mut out = store(P, &[1, 0, 0, 0, 2, 0, 0, 0]);
        out.extend(syscall(SyscallCode::BN254_DOUBLE, P, a1));
        out
    };
    check(unprovable::SYSCALL_ARGUMENT_NOT_ZERO, &double(8), &double(0), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_poseidon2_input_past_the_modulus_does_not_prove() {
    let p = u64::from(SP1Field::ORDER_U32);
    let hash = |word: u64| {
        let mut out = store(P, &[1, 2, 3, word, 5, 6, 7, 8]);
        out.extend(syscall(SyscallCode::POSEIDON2, P, 0));
        out
    };
    check(unprovable::POSEIDON2_INPUT, &hash(p), &hash(p - 1), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hint_over_a_stored_word_does_not_prove() {
    let read = |stored: u64| {
        let mut out = store(stored, &[1]);
        out.extend(syscall(SyscallCode::HINT_READ, P, 16));
        out
    };
    check(unprovable::HINT_OVERWRITE, &read(P + 8), &read(P + 0x100), &[vec![9u8; 16]]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_trailing_hint_zero_over_a_stored_word_does_not_prove() {
    let read = |stored: u64| {
        let mut out = store(stored, &[1]);
        out.extend(syscall(SyscallCode::HINT_READ, P, 8));
        out
    };
    check(unprovable::HINT_OVERWRITE, &read(P + 8), &read(P + 0x100), &[vec![9u8; 8]]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_exit_code_past_the_modulus_does_not_prove() {
    let p = u64::from(SP1Field::ORDER_U32);
    let halt = |code: u64| [with_commits(Vec::new()), syscall(SyscallCode::HALT, code, 0)].concat();
    check(unprovable::EXIT_CODE, &halt(p), &halt(p - 1), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wide_t0_does_not_prove() {
    let commit = |t0: u64| {
        let mut out = syscall(SyscallCode::COMMIT, 0, 0);
        out[0] = li(X5, t0);
        out
    };
    let code = SyscallCode::COMMIT as u64;
    check(unprovable::SYSCALL_CODE, &commit(code | 1 << 32), &commit(code), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wide_sha_word_does_not_prove() {
    // SHA_COMPRESS of w = 1s at P and h = 2s at P + 0x1000, h[7] widened or not.
    let compress = |h7: u64| {
        let mut out = store(P, &[1; 64]);
        out.extend(store(P + 0x1000, &[2, 2, 2, 2, 2, 2, 2, h7]));
        out.extend(syscall(SyscallCode::SHA_COMPRESS, P, P + 0x1000));
        out
    };
    check(unprovable::SHA_WORD, &compress(2 | 1 << 40), &compress(2), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_precompile_on_untouched_memory_does_not_prove() {
    // KECCAK_PERMUTE of a state no store has touched, or of one stored.
    let keccak = |stored: bool| {
        let mut out = if stored { store(P, &[3; 25]) } else { Vec::new() };
        out.extend(syscall(SyscallCode::KECCAK_PERMUTE, P, 0));
        out
    };
    check(unprovable::PRECOMPILE_ONLY_MEMORY, &keccak(false), &keccak(true), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_uint256_carry_past_256_bits_does_not_prove() {
    // x = y = 2^256 - 1, modulus 1 (does not fit) or 0 (2^256, fits).
    let mul = |modulus: u64| {
        let mut out = store(P, &[u64::MAX; 4]);
        out.extend(store(P + 0x100, &[u64::MAX, u64::MAX, u64::MAX, u64::MAX, modulus, 0, 0, 0]));
        out.extend(syscall(SyscallCode::UINT256_MUL, P, P + 0x100));
        out
    };
    check(unprovable::UINT256_CARRY, &mul(1), &mul(0), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sig_return_does_not_prove() {
    // Restores x1..x31 from zeros, then the halt.
    let bad = syscall(SyscallCode::SIG_RETURN, P, 0);
    assert_eq!(note(&bad, &[]), Some(unprovable::SIG_RETURN));
    assert!(!proves(&bad, &[]).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_weierstrass_add_of_the_same_x_does_not_prove() {
    // BN254: G = (1, 2) plus -G = (1, p - 2).
    let m = [0x3c208c16d87cfd47, 0x97816a916871ca8d, 0xb85045b68181585d, 0x30644e72e131a029];
    let neg_two = [m[0] - 2, m[1], m[2], m[3]];
    let add = |q: &[u64]| {
        let mut out = store(P, &[1, 0, 0, 0, 2, 0, 0, 0]);
        out.extend(store(P + 0x100, q));
        out.extend(syscall(SyscallCode::BN254_ADD, P, P + 0x100));
        out
    };
    let mut minus = vec![1, 0, 0, 0];
    minus.extend(neg_two);
    let bad = add(&minus);
    assert_eq!(note(&bad, &[]), Some(unprovable::WEIERSTRASS_ADD_SAME_X));
    assert!(!proves(&bad, &[]).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_ed_decompress_of_a_high_y_does_not_prove() {
    // y = 4/5 (the generator's), with bit 255 set or not.
    let y = [0x6666666666666658, 0x6666666666666666, 0x6666666666666666, 0x6666666666666666];
    let decompress = |high: u64| {
        let mut out = store(P, &[0, 0, 0, 0, y[0], y[1], y[2], y[3] | high]);
        out.extend(syscall(SyscallCode::ED_DECOMPRESS, P, 0));
        out
    };
    check(unprovable::ED_DECOMPRESS_Y, &decompress(1 << 63), &decompress(0), &[]).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_deferred_word_past_the_modulus_does_not_prove() {
    let p = u64::from(SP1Field::ORDER_U32);
    check(
        unprovable::COMMIT_DEFERRED_WORD,
        &syscall(SyscallCode::COMMIT_DEFERRED_PROOFS, 0, p),
        &syscall(SyscallCode::COMMIT_DEFERRED_PROOFS, 0, p - 1),
        &[],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_field_operation_the_air_cannot_carry_does_not_prove() {
    // BN254's modulus, little-endian.
    let m = [0x3c208c16d87cfd47u64, 0x97816a916871ca8d, 0xb85045b68181585d, 0x30644e72e131a029];
    let fp = |code: SyscallCode, x: &[u64], y: &[u64]| {
        let mut out = store(P, x);
        out.extend(store(P + 0x100, y));
        out.extend(syscall(code, P, P + 0x100));
        out
    };
    // 1 - (p + 5): the trace generation's p + 1 - (p + 5) underflows. p + 1 (not reduced) + 5
    // proves.
    check(
        unprovable::FIELD_OPERATION,
        &fp(SyscallCode::BN254_FP_SUB, &[1, 0, 0, 0], &[m[0] + 5, m[1], m[2], m[3]]),
        &fp(SyscallCode::BN254_FP_ADD, &[m[0] + 1, m[1], m[2], m[3]], &[5, 0, 0, 0]),
        &[],
    )
    .await;
    // (2^256 - 1)^2: its quotient by p does not fit 256 bits. (p - 1)^2 proves.
    let reduced = [m[0] - 1, m[1], m[2], m[3]];
    check(
        unprovable::FIELD_OPERATION,
        &fp(SyscallCode::BN254_FP_MUL, &[u64::MAX; 4], &[u64::MAX; 4]),
        &fp(SyscallCode::BN254_FP_MUL, &reduced, &reduced),
        &[],
    )
    .await;
}
