use std::sync::Arc;

use super::*;
use crate::{Program, SupervisorMode};

#[test]
fn test_chunk_stops_correctly() {
    use bincode::serialize;
    use sp1_jit::MinimalTrace;
    use test_artifacts::KECCAK256_ELF;

    let program = Program::from(&KECCAK256_ELF).unwrap();
    let program = Arc::new(program);

    let mut executor = MinimalExecutor::<SupervisorMode>::new(program.clone(), true, Some(10));
    executor.with_input(&serialize(&5_usize).unwrap());
    for i in 0..5 {
        executor.with_input(&serialize(&vec![i; i]).unwrap());
    }

    let mut lask_clk = 1;
    let mut last_pc = program.pc_start_abs;
    let mut last_registers = executor.registers();
    let mut chunk_count = 0;
    while let Some(chunk) = executor.execute_chunk() {
        assert_eq!(chunk.clk_start(), lask_clk, "chunk {chunk_count} clk_start mismatch");
        assert_eq!(chunk.pc_start(), last_pc, "chunk {chunk_count} pc_start mismatch");
        assert_eq!(
            chunk.start_registers(),
            last_registers,
            "chunk {chunk_count} registers mismatch"
        );

        lask_clk = chunk.clk_end();
        last_pc = executor.pc();
        last_registers = executor.registers();
        chunk_count += 1;
    }

    assert!(chunk_count > 5, "no chunks were executed");
}

/// Differential tests comparing the portable executor against the native `x86_64` executor.
/// Only compiled on `x86_64` with the profiling feature enabled.
#[cfg(all(target_arch = "x86_64", feature = "profiling"))]
mod differential_tests {
    use std::sync::Arc;

    use crate::{
        debug::compare_states, minimal::arch::x86_64::MinimalExecutor as NativeExecutor, Program,
        SupervisorMode,
    };
    use sp1_jit::debug::DebugState;
    use sp1_primitives::Elf;

    use super::MinimalExecutor;

    #[allow(clippy::cast_precision_loss)]
    fn run_program_and_compare_end_state(program: &Elf) {
        let program = Program::from(program).unwrap();
        let program = Arc::new(program);

        // Run the native x86_64 executor
        let mut native_executor =
            NativeExecutor::<SupervisorMode>::new(program.clone(), false, None);
        let native_time = {
            let start = std::time::Instant::now();
            while native_executor.execute_chunk().is_some() {}
            start.elapsed()
        };

        // Run the portable executor
        let mut portable_executor =
            MinimalExecutor::<SupervisorMode>::new(program.clone(), false, None);
        let portable_time = {
            let start = std::time::Instant::now();
            while portable_executor.execute_chunk().is_some() {}
            start.elapsed()
        };

        // Report performance
        let cycles = portable_executor.global_clk();
        let portable_mhz = cycles as f64 / (portable_time.as_micros() as f64);
        eprintln!("cycles={cycles}");
        eprintln!("Portable executor MHz={portable_mhz} MHz");

        let native_cycles = native_executor.global_clk();
        let native_mhz = native_cycles as f64 / (native_time.as_micros() as f64);
        eprintln!("Native executor MHz={native_mhz} MHz");

        // Compare states
        let (is_equal, report) = compare_states(
            &program,
            &portable_executor.current_state(),
            &native_executor.current_state(),
        );
        assert!(is_equal, "state mismatch:\n{report}");
    }

    #[test]
    fn test_run_keccak_with_input() {
        use bincode::serialize;
        use test_artifacts::KECCAK256_ELF;

        let program = Program::from(&KECCAK256_ELF).unwrap();
        let program = Arc::new(program);

        // Run the portable executor
        let mut portable_executor =
            MinimalExecutor::<SupervisorMode>::new(program.clone(), false, None);
        portable_executor.with_input(&serialize(&5_usize).unwrap());
        for i in 0..5 {
            portable_executor.with_input(&serialize(&vec![i; i]).unwrap());
        }
        while portable_executor.execute_chunk().is_some() {}

        // Run the native x86_64 executor
        let mut native_executor =
            NativeExecutor::<SupervisorMode>::new(program.clone(), false, None);
        native_executor.with_input(&serialize(&5_usize).unwrap());
        for i in 0..5 {
            native_executor.with_input(&serialize(&vec![i; i]).unwrap());
        }
        while native_executor.execute_chunk().is_some() {}

        let (is_equal, report) = compare_states(
            &program,
            &portable_executor.current_state(),
            &native_executor.current_state(),
        );
        assert!(is_equal, "state mismatch:\n{report}");
    }

    #[test]
    fn test_run_fibonacci() {
        run_program_and_compare_end_state(&test_artifacts::FIBONACCI_ELF);
    }

    #[test]
    fn test_run_sha256() {
        run_program_and_compare_end_state(&test_artifacts::SHA2_ELF);
    }

    #[test]
    fn test_run_sha_extend() {
        run_program_and_compare_end_state(&test_artifacts::SHA_EXTEND_ELF);
    }

    #[test]
    fn test_run_sha_compress() {
        run_program_and_compare_end_state(&test_artifacts::SHA_COMPRESS_ELF);
    }

    #[test]
    fn test_run_keccak_permute() {
        run_program_and_compare_end_state(&test_artifacts::KECCAK_PERMUTE_ELF);
    }

    #[test]
    fn test_run_secp256k1_add() {
        run_program_and_compare_end_state(&test_artifacts::SECP256K1_ADD_ELF);
    }

    #[test]
    fn test_run_secp256k1_double() {
        run_program_and_compare_end_state(&test_artifacts::SECP256K1_DOUBLE_ELF);
    }

    #[test]
    fn test_run_secp256r1_add() {
        run_program_and_compare_end_state(&test_artifacts::SECP256R1_ADD_ELF);
    }

    #[test]
    fn test_run_secp256r1_double() {
        run_program_and_compare_end_state(&test_artifacts::SECP256R1_DOUBLE_ELF);
    }

    #[test]
    fn test_run_bls12_381_add() {
        run_program_and_compare_end_state(&test_artifacts::BLS12381_ADD_ELF);
    }

    #[test]
    fn test_ed_add() {
        run_program_and_compare_end_state(&test_artifacts::ED_ADD_ELF);
    }

    #[test]
    fn test_bn254_add() {
        run_program_and_compare_end_state(&test_artifacts::BN254_ADD_ELF);
    }

    #[test]
    fn test_bn254_double() {
        run_program_and_compare_end_state(&test_artifacts::BN254_DOUBLE_ELF);
    }

    #[test]
    fn test_bn254_mul() {
        run_program_and_compare_end_state(&test_artifacts::BN254_MUL_ELF);
    }

    #[test]
    fn test_uint256_mul() {
        run_program_and_compare_end_state(&test_artifacts::UINT256_MUL_ELF);
    }

    #[test]
    fn test_bls12_381_fp() {
        run_program_and_compare_end_state(&test_artifacts::BLS12381_FP_ELF);
    }

    #[test]
    fn test_bls12_381_fp2_mul() {
        run_program_and_compare_end_state(&test_artifacts::BLS12381_FP2_MUL_ELF);
    }

    #[test]
    fn test_bls12_381_fp2_addsub() {
        run_program_and_compare_end_state(&test_artifacts::BLS12381_FP2_ADDSUB_ELF);
    }

    #[test]
    fn test_bn254_fp() {
        run_program_and_compare_end_state(&test_artifacts::BN254_FP_ELF);
    }

    #[test]
    fn test_bn254_fp2_addsub() {
        run_program_and_compare_end_state(&test_artifacts::BN254_FP2_ADDSUB_ELF);
    }

    #[test]
    fn test_bn254_fp2_mul() {
        run_program_and_compare_end_state(&test_artifacts::BN254_FP2_MUL_ELF);
    }

    #[test]
    fn test_ed_decompress() {
        run_program_and_compare_end_state(&test_artifacts::ED_DECOMPRESS_ELF);
    }

    #[test]
    fn test_ed25519_verify() {
        run_program_and_compare_end_state(&test_artifacts::ED25519_ELF);
    }

    #[test]
    fn test_ssz_withdrawls() {
        run_program_and_compare_end_state(&test_artifacts::SSZ_WITHDRAWALS_ELF);
    }

    #[test]
    #[ignore = "Expensive test that is very useful for debugging"]
    fn test_compare_registers_at_each_timestamp() {
        use crate::debug::render_current_instruction;
        use sp1_jit::debug;
        use std::fmt::Write;

        const ELF: Elf = test_artifacts::ED25519_ELF;

        let program = Program::from(&ELF).unwrap();
        let program = Arc::new(program);

        std::thread::scope(|s| {
            // Portable executor (MinimalExecutor when profiling is enabled)
            let mut portable =
                MinimalExecutor::<SupervisorMode>::new(program.clone(), true, Some(50));
            let portable_rx =
                portable.new_debug_receiver().expect("Failed to create debug receiver");

            // Native x86_64 executor
            let mut native = NativeExecutor::<SupervisorMode>::new(program.clone(), true, None);
            let native_rx = native.new_debug_receiver().expect("Failed to create debug receiver");

            s.spawn(move || while portable.execute_chunk().is_some() {});
            s.spawn(move || while native.execute_chunk().is_some() {});
            s.spawn(move || {
                let mut got_prev: Option<debug::State> = None;
                let mut expected_prev: Option<debug::State> = None;

                for (cycle, (portable_msg, native_msg)) in
                    portable_rx.into_iter().zip(native_rx).enumerate()
                {
                    let (portable_msg, native_msg) = match (portable_msg, native_msg) {
                        (Some(portable), Some(native)) => (portable, native),
                        (Some(_), None) => {
                            eprintln!("portable={portable_msg:?}");
                            eprintln!("native=  {native_msg:?}");
                            panic!("Portable executor finished, but native executor did not");
                        }
                        (None, Some(_)) => {
                            eprintln!("portable={portable_msg:?}");
                            eprintln!("native=  {native_msg:?}");
                            panic!("Native executor finished, but portable executor did not");
                        }
                        (None, None) => break,
                    };

                    let (is_equal, mut report) =
                        compare_states(&program, &portable_msg, &native_msg);
                    if let (Some(got), Some(expected)) = (got_prev, expected_prev) {
                        let got = render_current_instruction(&program, &got);
                        let expected = render_current_instruction(&program, &expected);
                        writeln!(report).unwrap();
                        writeln!(report, "PREVIOUS INSTRUCTION").unwrap();
                        writeln!(report, "       GOT: {got}").unwrap();
                        writeln!(report, "  EXPECTED: {expected}").unwrap();
                    }
                    if is_equal {
                        eprintln!("state matches at cycle {cycle}");
                    } else {
                        eprintln!("{report}");
                        panic!("state mismatch at cycle {cycle}");
                    }
                    got_prev = Some(portable_msg);
                    expected_prev = Some(native_msg);
                }
            });
        });
    }
}

/// Zk-miner: the instruction cap and the deferred-proofs digest, on hand-assembled programs (no
/// guest ELF, so these run where SP1's toolchain does not).
#[cfg(sp1_use_portable_executor)]
mod zkminer_caps {
    use std::sync::Arc;

    use crate::{
        minimal::unprovable, utils::add_halt, ExecutionError, Instruction, MinimalExecutor, Opcode,
        Program, Register, SupervisorMode, SyscallCode, UserMode,
    };
    use num::BigUint;
    use slop_algebra::PrimeField32;
    use sp1_curves::{
        edwards::ed25519::Ed25519, params::FieldParameters, weierstrass::bn254::Bn254,
        weierstrass::secp256k1::Secp256k1, AffinePoint, EllipticCurve, EllipticCurveParameters,
    };
    use sp1_primitives::SP1Field;
    use Register::{X10, X11, X12, X13, X14, X5, X6, X7};

    /// `x29 += 1` then a jump back to it, for ever: no memory is touched, so no trace chunk ever
    /// fills.
    fn register_loop() -> Program {
        let instructions = vec![
            Instruction::new(Opcode::ADD, 29, 29, 1, false, true),
            Instruction::new(Opcode::JAL, 0, (-4i64) as u64, 0, true, true),
        ];
        Program::new(instructions, 0, 0)
    }

    /// Commits `word` as deferred-proofs digest word 0, then halts.
    fn commits_deferred_digest(word: u64) -> Program {
        let mut instructions = vec![
            Instruction::new(
                Opcode::ADD,
                Register::X5 as u8,
                0,
                SyscallCode::COMMIT_DEFERRED_PROOFS as u64,
                false,
                true,
            ),
            Instruction::new(Opcode::ADD, Register::X10 as u8, 0, 0, false, true),
            Instruction::new(Opcode::ADD, Register::X11 as u8, 0, word, false, true),
            Instruction::new(
                Opcode::ECALL,
                Register::X5 as u8,
                Register::X10 as u64,
                Register::X11 as u64,
                false,
                false,
            ),
        ];
        add_halt(&mut instructions);
        Program::new(instructions, 0, 0)
    }

    #[test]
    fn a_register_loop_stops_at_the_cap_with_no_trace() {
        let mut executor =
            MinimalExecutor::<SupervisorMode>::new(Arc::new(register_loop()), false, None);
        executor.set_max_cycles(Some(10_000));
        match executor.try_execute_chunk() {
            Err(ExecutionError::ExceededCycleLimit(cap)) => assert_eq!(cap, 10_000),
            Err(e) => panic!("expected the cap, got {e:?}"),
            Ok(chunk) => panic!("expected the cap, got a chunk: {}", chunk.is_some()),
        }
        assert_eq!(executor.instructions_run(), 10_000);
    }

    #[test]
    fn a_register_loop_stops_at_the_cap_while_tracing() {
        // A trace buffer far larger than the loop could fill: only the cap stops it.
        let mut executor =
            MinimalExecutor::<SupervisorMode>::new(Arc::new(register_loop()), false, Some(1 << 27));
        executor.set_max_cycles(Some(50_000));
        assert!(matches!(executor.try_execute_chunk(), Err(ExecutionError::ExceededCycleLimit(_))));
    }

    #[test]
    fn a_program_under_the_cap_halts() {
        let mut executor = MinimalExecutor::<SupervisorMode>::new(
            Arc::new(commits_deferred_digest(0)),
            false,
            None,
        );
        executor.set_max_cycles(Some(1_000));
        while executor.try_execute_chunk().unwrap().is_some() {}
        assert!(executor.is_done());
    }

    #[test]
    fn the_committed_deferred_proofs_digest_is_kept() {
        let mut executor = MinimalExecutor::<SupervisorMode>::new(
            Arc::new(commits_deferred_digest(5)),
            false,
            None,
        );
        while executor.try_execute_chunk().unwrap().is_some() {}
        assert_eq!(executor.deferred_proofs_digest(), [5, 0, 0, 0, 0, 0, 0, 0]);
        let mut none = MinimalExecutor::<SupervisorMode>::new(
            Arc::new(commits_deferred_digest(0)),
            false,
            None,
        );
        while none.try_execute_chunk().unwrap().is_some() {}
        assert_eq!(none.deferred_proofs_digest(), [0; 8]);
    }

    /// A program that makes each `(index, word)` commit with `code`, then halts.
    fn commits(code: SyscallCode, words: &[(u64, u64)]) -> Program {
        let mut instructions = Vec::new();
        for &(index, word) in words {
            instructions.extend([
                Instruction::new(Opcode::ADD, Register::X5 as u8, 0, code as u64, false, true),
                Instruction::new(Opcode::ADD, Register::X10 as u8, 0, index, false, true),
                Instruction::new(Opcode::ADD, Register::X11 as u8, 0, word, false, true),
                Instruction::new(
                    Opcode::ECALL,
                    Register::X5 as u8,
                    Register::X10 as u64,
                    Register::X11 as u64,
                    false,
                    false,
                ),
            ]);
        }
        let mut instructions = with_commits(instructions);
        add_halt(&mut instructions);
        Program::new(instructions, 0, 0)
    }

    /// `instructions`, then the sixteen commits `syscall_halt` makes (zero words), skipping a
    /// word the instructions commit themselves (a `t0` of a commit code, then an `a0` index).
    fn with_commits(mut instructions: Vec<Instruction>) -> Vec<Instruction> {
        let mut taken = Vec::new();
        for w in instructions.windows(2) {
            if w[0].op_a == X5 as u8 && w[1].op_a == X10 as u8 {
                taken.push((w[0].op_c & 0xffff_ffff, w[1].op_c));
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

    fn run_to_halt(program: Program) -> MinimalExecutor<SupervisorMode> {
        let mut executor = MinimalExecutor::<SupervisorMode>::new(Arc::new(program), false, None);
        while executor.try_execute_chunk().unwrap().is_some() {}
        assert!(executor.is_done());
        executor
    }

    /// The halt's commits (each index once, or again with the same value) are provable; an index
    /// past the digest, or one written again with another value, runs to the end (never a panic)
    /// and is noted, for either digest.
    #[test]
    fn a_commit_no_proof_can_carry_is_noted() {
        let all: Vec<(u64, u64)> = (0..8).map(|i| (i, 7)).collect();
        for code in [SyscallCode::COMMIT, SyscallCode::COMMIT_DEFERRED_PROOFS] {
            assert_eq!(run_to_halt(commits(code, &all)).unprovable(), None, "{code:?}");
            assert_eq!(run_to_halt(commits(code, &[])).unprovable(), None, "{code:?}");
            let again = [(0, 0), (0, 0), (5, 9), (5, 9)];
            assert_eq!(run_to_halt(commits(code, &again)).unprovable(), None, "{code:?}");
            for bad in [vec![(8, 0)], vec![(u64::MAX, 1)], vec![(3, 1), (3, 0)]] {
                let executor = run_to_halt(commits(code, &bad));
                assert_eq!(
                    executor.unprovable(),
                    Some(unprovable::COMMIT_INDEX),
                    "{code:?} {bad:?}"
                );
            }
        }
        // A second write never replaces the first, so a non-zero word cannot be zeroed to slip past a
        // check of the digest; the double write is refused on its own anyway.
        let twice = run_to_halt(commits(SyscallCode::COMMIT_DEFERRED_PROOFS, &[(0, 5), (0, 0)]));
        assert_eq!(twice.deferred_proofs_digest(), [5, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(twice.unprovable(), Some(unprovable::COMMIT_INDEX));
    }

    /// Free memory well above the registers' guard, for the programs below.
    const P: u64 = 0x10_0000;
    /// A second region, apart from `P`.
    const Q: u64 = 0x10_1000;

    /// `rd = value`.
    fn li(rd: Register, value: u64) -> Instruction {
        Instruction::new(Opcode::ADDI, rd as u8, 0, value, false, true)
    }

    /// An ecall of `code` with `a0` and `a1`.
    fn syscall(code: SyscallCode, a0: u64, a1: u64) -> [Instruction; 4] {
        [
            li(X5, code as u64),
            li(X10, a0),
            li(X11, a1),
            Instruction::new(Opcode::ECALL, X5 as u8, X10 as u64, X11 as u64, false, false),
        ]
    }

    /// Stores `words` from `addr` on (with `SD`, through `x6` and `x7`).
    fn store(addr: u64, words: &[u64]) -> Vec<Instruction> {
        let mut out = vec![li(X6, addr)];
        for (i, &word) in words.iter().enumerate() {
            out.push(li(X7, word));
            out.push(Instruction::new(Opcode::SD, X7 as u8, X6 as u64, 8 * i as u64, false, true));
        }
        out
    }

    /// Stores zeros over the first KiB of `P` and of `Q`, so the precompiles below access memory a
    /// store has touched (as a guest's buffers are).
    fn touched() -> Vec<Instruction> {
        let mut out = store(P, &[0; 128]);
        out.extend(store(Q, &[0; 128]));
        out
    }

    /// `touched()`, then `instructions`.
    fn on_touched(instructions: impl IntoIterator<Item = Instruction>) -> Vec<Instruction> {
        let mut out = touched();
        out.extend(instructions);
        out
    }

    /// `instructions`, then the halt.
    fn program(instructions: Vec<Instruction>) -> Program {
        let mut instructions = with_commits(instructions);
        add_halt(&mut instructions);
        Program::new(instructions, 0, 0)
    }

    /// The note a run of `instructions` (then the halt), fed `inputs`, ends with.
    fn note_with(instructions: Vec<Instruction>, inputs: &[&[u8]]) -> Option<&'static str> {
        let mut executor =
            MinimalExecutor::<SupervisorMode>::new(Arc::new(program(instructions)), false, None);
        for input in inputs {
            executor.with_input(input);
        }
        // A refusal counts as its note.
        loop {
            match executor.try_execute_chunk() {
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(ExecutionError::Unprovable(_)) => return executor.unprovable(),
                Err(e) => panic!("{e}"),
            }
        }
        assert!(executor.is_done());
        executor.unprovable()
    }

    fn note(instructions: Vec<Instruction>) -> Option<&'static str> {
        note_with(instructions, &[])
    }

    /// `value` as `n` little-endian u64 words.
    fn words(value: &BigUint, n: usize) -> Vec<u64> {
        let mut words = value.to_u64_digits();
        assert!(words.len() <= n);
        words.resize(n, 0);
        words
    }

    /// `p` stored at `addr`, then the ecall `code(addr, a1)`.
    fn on_point(code: SyscallCode, addr: u64, p: &[u64], a1: u64) -> Vec<Instruction> {
        let mut out = store(addr, p);
        out.extend(syscall(code, addr, a1));
        out
    }

    /// No instruction of an untrusted-program ELF is provable without `mprotect` (every
    /// user-mode chip asserts it has no real row); the same program trusted is.
    #[test]
    fn an_untrusted_program_is_noted() {
        let mut untrusted = program(vec![li(X6, 1)]);
        untrusted.enable_untrusted_programs = true;
        let executor = MinimalExecutor::<UserMode>::new(Arc::new(untrusted), false, None);
        let expected = (!cfg!(feature = "mprotect")).then_some(unprovable::UNTRUSTED_PROGRAM);
        assert_eq!(executor.unprovable(), expected);
        assert_eq!(note(vec![li(X6, 1)]), None);
    }

    /// A load or store below `2^16` (the AIR's register guard) is noted, one at `2^16` is
    /// not, and neither is one in an unconstrained block (not proven).
    #[test]
    fn a_memory_access_below_the_guard_is_noted() {
        let load = |addr: u64| {
            vec![li(X6, addr), Instruction::new(Opcode::LD, X7 as u8, X6 as u64, 0, false, true)]
        };
        assert_eq!(note(store(0x8000, &[1])), Some(unprovable::MEMORY_ADDRESS));
        assert_eq!(note(load(0xfff8)), Some(unprovable::MEMORY_ADDRESS));
        // The address is the sum: a base above the guard and an offset back below it.
        let mut below = vec![li(X6, 0x1_0000)];
        below.push(Instruction::new(Opcode::SD, X7 as u8, X6 as u64, (-8i64) as u64, false, true));
        assert_eq!(note(below), Some(unprovable::MEMORY_ADDRESS));
        assert_eq!(note(store(0x1_0000, &[1])), None);
        assert_eq!(note(load(0x1_0000)), None);
        // As a guest does: the block runs while ENTER_UNCONSTRAINED's t0 = 1, and is skipped once
        // EXIT_UNCONSTRAINED resumes after the ENTER with t0 = 0.
        let mut block = store(0x8000, &[1]);
        block.extend(syscall(SyscallCode::EXIT_UNCONSTRAINED, 0, 0));
        let skip = 4 * (block.len() as u64 + 1);
        let mut unconstrained = syscall(SyscallCode::ENTER_UNCONSTRAINED, 0, 0).to_vec();
        unconstrained.push(Instruction::new(Opcode::BEQ, X5 as u8, 0, skip, false, true));
        unconstrained.extend(block);
        assert_eq!(note(unconstrained), None);
    }

    /// A precompile pointer below `2^16` is noted too: every pointer argument (and `uint256_ops`'
    /// three register pointers) is checked with its slice; in range, none is noted.
    #[test]
    fn a_precompile_pointer_below_the_guard_is_noted() {
        let low = 0x8000;
        let bad = [
            syscall(SyscallCode::POSEIDON2, low, 0).to_vec(),
            syscall(SyscallCode::SHA_EXTEND, low, 0).to_vec(),
            syscall(SyscallCode::SHA_COMPRESS, P, low).to_vec(),
            syscall(SyscallCode::SHA_COMPRESS, low, P).to_vec(),
            syscall(SyscallCode::KECCAK_PERMUTE, low, 0).to_vec(),
            syscall(SyscallCode::UINT256_MUL, P, low).to_vec(),
            syscall(SyscallCode::BN254_FP_ADD, low, P).to_vec(),
            syscall(SyscallCode::BLS12381_FP2_MUL, P, low).to_vec(),
        ];
        for program in bad {
            assert_eq!(note(program.clone()), Some(unprovable::SYSCALL_POINTER), "{program:?}");
        }
        let carry = |x14: u64| {
            let mut out = vec![li(X12, Q), li(X13, Q + 0x100), li(X14, x14)];
            out.extend(syscall(SyscallCode::UINT256_ADD_CARRY, P, P + 0x100));
            out
        };
        assert_eq!(note(carry(low)), Some(unprovable::SYSCALL_POINTER));
        assert_eq!(note(on_touched(carry(Q + 0x200))), None);
        for program in [
            syscall(SyscallCode::POSEIDON2, P, 0),
            syscall(SyscallCode::SHA_EXTEND, P, 0),
            syscall(SyscallCode::SHA_COMPRESS, P, Q),
            syscall(SyscallCode::KECCAK_PERMUTE, P, 0),
            syscall(SyscallCode::UINT256_MUL, P, Q),
            syscall(SyscallCode::BN254_FP_ADD, P, Q),
            syscall(SyscallCode::BLS12381_FP2_MUL, P, Q),
        ] {
            assert_eq!(note(on_touched(program)), None, "{program:?}");
        }
    }

    /// A pc two past a multiple of four (here a `JAL` by 6) is noted: the executor's
    /// fetch rounds it down, the program chip has no row for it. A `JAL` by 8 is not.
    #[test]
    fn a_misaligned_pc_is_noted() {
        let jump = |offset: u64| {
            vec![Instruction::new(Opcode::JAL, 0, offset, 0, true, true), li(X6, 1), li(X6, 2)]
        };
        assert_eq!(note(jump(6)), Some(unprovable::MISALIGNED_PC));
        assert_eq!(note(jump(8)), None);
        // Through JALR as well: x6 = 10, and JALR clears only bit 0.
        let jalr = vec![
            li(X6, 10),
            Instruction::new(Opcode::JALR, 0, X6 as u64, 0, false, true),
            li(X7, 1),
            li(X7, 2),
        ];
        assert_eq!(note(jalr), Some(unprovable::MISALIGNED_PC));
    }

    /// `HINT_READ` of `len` bytes to `addr`.
    fn hint(addr: u64, len: u64) -> [Instruction; 4] {
        syscall(SyscallCode::HINT_READ, addr, len)
    }

    /// A hint word over memory already accessed, or over an image word it differs from,
    /// is noted, and so is the trailing zero word when it lands on such memory. Honest reads, which
    /// land on fresh memory and back to back (each trailing zero is the next read's first word), are
    /// not.
    #[test]
    fn a_hint_over_existing_memory_is_noted() {
        let eight = [7u8; 8];
        let sixteen = [9u8; 16];
        let five = [3u8; 5];
        // Honest: consecutive reads, the first a multiple of eight long, then an empty one.
        let mut honest = hint(P, 8).to_vec();
        honest.extend(hint(P + 8, 16));
        honest.extend(hint(P + 24, 0));
        honest.extend(hint(P + 24, 5));
        assert_eq!(note_with(honest, &[&eight, &sixteen, &[], &five]), None);
        // A read, then the memory is used, as it would be.
        let mut used = hint(P, 16).to_vec();
        used.extend(store(P, &[1]));
        used.push(Instruction::new(Opcode::LD, X7 as u8, X6 as u64, 8, false, true));
        assert_eq!(note_with(used, &[&sixteen]), None);

        // Over a word already stored.
        let mut over = store(P + 8, &[1]);
        over.extend(hint(P, 16));
        assert_eq!(note_with(over, &[&sixteen]), Some(unprovable::HINT_OVERWRITE));
        // Over a word only read (a load stamps it).
        let mut read =
            vec![li(X6, P), Instruction::new(Opcode::LD, X7 as u8, X6 as u64, 0, false, true)];
        read.extend(hint(P, 5));
        assert_eq!(note_with(read, &[&five]), Some(unprovable::HINT_OVERWRITE));
        // Over a word a precompile read, with no trace kept (the read stamps it all the same).
        let mut hashed = syscall(SyscallCode::SHA_COMPRESS, Q, P).to_vec();
        hashed.extend(hint(Q, 8));
        assert_eq!(note_with(hashed, &[&eight]), Some(unprovable::HINT_OVERWRITE));
        // The trailing zero of an eight-byte read over a stored word, even a zero one.
        for word in [0, 5] {
            let mut trailing = store(P + 8, &[word]);
            trailing.extend(hint(P, 8));
            assert_eq!(note_with(trailing, &[&eight]), Some(unprovable::HINT_OVERWRITE), "{word}");
        }
        // The trailing zero over an earlier hint's data word, which the proof initializes.
        let mut zeroed = hint(P + 8, 8).to_vec();
        zeroed.extend(hint(P, 8));
        assert_eq!(note_with(zeroed, &[&eight, &eight]), Some(unprovable::HINT_OVERWRITE));
        // A second hint over an earlier one's words, with nothing read between, is initialized with
        // the later hint, as the proof does.
        let mut again = hint(P, 16).to_vec();
        again.extend(hint(P, 16));
        assert_eq!(note_with(again, &[&sixteen, &[1u8; 16]]), None);
    }

    /// Hints below `2^16`, at any aligned address, are not noted.
    #[test]
    fn hints_below_the_registers_guard_are_not_noted() {
        let eight = [7u8; 8];
        assert_eq!(note_with(hint(0, 16).to_vec(), &[&[1u8; 16]]), None);
        for addr in [0, 8, 0x10, 0x100, 0x8000, 0xfff8] {
            assert_eq!(note_with(hint(addr, 8).to_vec(), &[&eight]), None, "{addr:#x}");
        }
    }

    /// A hint over an image word must match it: the proof initializes the word from the image.
    #[test]
    fn a_hint_over_the_image_is_noted() {
        let run = |image: u64, input: [u8; 5]| {
            let mut program = program(hint(P, 5).to_vec());
            program.memory_image = Arc::new([(P, image)].into_iter().collect());
            let mut executor =
                MinimalExecutor::<SupervisorMode>::new(Arc::new(program), false, None);
            executor.with_input(&input);
            while executor.try_execute_chunk().unwrap().is_some() {}
            executor.unprovable()
        };
        let word = u64::from_le_bytes([1, 2, 3, 4, 5, 0, 0, 0]);
        assert_eq!(run(word + 1, [1, 2, 3, 4, 5]), Some(unprovable::HINT_OVERWRITE));
        assert_eq!(run(word, [1, 2, 3, 4, 5]), None);
    }

    /// A `POSEIDON2` input word at or above the `KoalaBear` modulus is noted; one below is
    /// not.
    #[test]
    fn a_poseidon2_input_past_the_modulus_is_noted() {
        let p = u64::from(SP1Field::ORDER_U32);
        for (word, expected) in [
            (p, Some(unprovable::POSEIDON2_INPUT)),
            (p << 32, Some(unprovable::POSEIDON2_INPUT)),
            (u64::from(u32::MAX), Some(unprovable::POSEIDON2_INPUT)),
            (p - 1, None),
            (((p - 1) << 32) | (p - 1), None),
        ] {
            let mut program = store(P, &[1, 2, 3, word, 5, 6, 7, 8]);
            program.extend(syscall(SyscallCode::POSEIDON2, P, 0));
            assert_eq!(note(program), expected, "{word:#x}");
        }
    }

    fn point<E: EllipticCurve>(p: &AffinePoint<E>) -> Vec<u64> {
        p.to_words_le()
    }

    /// Weierstrass `ADD` of points with the same x (here `P + (-P)` on BN254, and
    /// secp256k1's `P + P`, which the executor doubles), and `DOUBLE` of a point with `y = 0`, are
    /// noted; `P + 2P` and `2P` are not. A coordinate not below the modulus is noted too.
    #[test]
    fn a_degenerate_weierstrass_operation_is_noted() {
        let add = |code, p: &[u64], q: &[u64]| {
            let mut out = store(P, p);
            out.extend(store(Q, q));
            out.extend(syscall(code, P, Q));
            out
        };
        let g = Bn254::ec_generator();
        let g2 = Bn254::ec_double(&g);
        let m = <Bn254 as EllipticCurveParameters>::BaseField::modulus();
        let neg_g = AffinePoint::<Bn254>::new(g.x.clone(), &m - &g.y);
        let code = SyscallCode::BN254_ADD;
        assert_eq!(
            note(add(code, &point(&g), &point(&neg_g))),
            Some(unprovable::WEIERSTRASS_ADD_SAME_X)
        );
        assert_eq!(note(add(code, &point(&g), &point(&g2))), None);
        let mut wide = point(&g);
        wide[..4].copy_from_slice(&words(&(&g.x + &m), 4));
        assert_eq!(
            note(add(code, &wide, &point(&g2))),
            Some(unprovable::NON_CANONICAL_FIELD_ELEMENT)
        );

        let k = Secp256k1::ec_generator();
        let k2 = Secp256k1::ec_double(&k);
        let code = SyscallCode::SECP256K1_ADD;
        assert_eq!(
            note(add(code, &point(&k), &point(&k))),
            Some(unprovable::WEIERSTRASS_ADD_SAME_X)
        );
        assert_eq!(note(add(code, &point(&k), &point(&k2))), None);

        let double = |p: &[u64]| on_point(SyscallCode::BN254_DOUBLE, P, p, 0);
        let flat = AffinePoint::<Bn254>::new(g.x.clone(), BigUint::from(0u32));
        assert_eq!(note(double(&point(&flat))), Some(unprovable::WEIERSTRASS_DOUBLE_ZERO_Y));
        assert_eq!(note(double(&wide)), Some(unprovable::NON_CANONICAL_FIELD_ELEMENT));
        assert_eq!(note(double(&point(&g))), None);
        assert_eq!(note(on_point(SyscallCode::SECP256K1_DOUBLE, P, &point(&k), 0)), None);
    }

    /// `ED_ADD` of a point other than the one the executor decompresses (`x + p`, or an x
    /// off the curve) is noted, `G + G` and `G + 2G` are not; `ED_DECOMPRESS` of a stored y with bit
    /// 255 set, or in `[p, 2^255)`, is noted, of the generator's y is not.
    #[test]
    fn a_non_canonical_edwards_point_is_noted() {
        let g = Ed25519::ec_generator();
        let g2 = Ed25519::ec_double(&g);
        let m = <Ed25519 as EllipticCurveParameters>::BaseField::modulus();
        let add = |p: &[u64], q: &[u64]| {
            let mut out = store(P, p);
            out.extend(store(Q, q));
            out.extend(syscall(SyscallCode::ED_ADD, P, Q));
            out
        };
        let with_x = |x: BigUint| {
            let mut p = point(&g);
            p[..4].copy_from_slice(&words(&x, 4));
            p
        };
        assert_eq!(note(add(&with_x(&g.x + &m), &point(&g2))), Some(unprovable::EDWARDS_POINT));
        // Reduced but off the curve: not noted (the AIR does not check the curve).
        assert_eq!(note(add(&point(&g2), &with_x(&g.x + 2u32))), None);
        assert_eq!(note(add(&point(&g), &point(&g))), None);
        assert_eq!(note(add(&point(&g), &point(&g2))), None);

        let decompress = |y: BigUint| {
            let mut out = store(P + 32, &words(&y, 4));
            out.extend(syscall(SyscallCode::ED_DECOMPRESS, P, 0));
            out
        };
        let high = &g.y | (BigUint::from(1u32) << 255);
        assert_eq!(note(decompress(high)), Some(unprovable::ED_DECOMPRESS_Y));
        // p + 1 reads as y = 1, whose x is 0: it decompresses.
        assert_eq!(note(decompress(&m + 1u32)), Some(unprovable::ED_DECOMPRESS_Y));
        assert_eq!(note(on_touched(decompress(g.y.clone()))), None);
    }

    /// A `DOUBLE` (and `POSEIDON2`) with a second argument other than zero is noted (the AIR
    /// receives zero); a precompile argument at or above `2^48` is noted whatever it is.
    #[test]
    fn a_double_with_a_second_argument_is_noted() {
        let g = point(&Bn254::ec_generator());
        let k = point(&Secp256k1::ec_generator());
        for (code, p) in [(SyscallCode::BN254_DOUBLE, &g), (SyscallCode::SECP256K1_DOUBLE, &k)] {
            assert_eq!(note(on_point(code, P, p, 8)), Some(unprovable::SYSCALL_ARGUMENT_NOT_ZERO));
            assert_eq!(note(on_point(code, P, p, 1 << 48)), Some(unprovable::SYSCALL_ARGUMENT));
            assert_eq!(note(on_point(code, P, p, 0)), None);
        }
        assert_eq!(
            note(syscall(SyscallCode::POSEIDON2, P, Q).to_vec()),
            Some(unprovable::SYSCALL_ARGUMENT_NOT_ZERO)
        );
    }

    /// `SIG_RETURN` in a trusted program is noted (it runs, restoring the registers from
    /// memory, and continues).
    #[test]
    fn a_sig_return_is_noted() {
        assert_eq!(
            note(syscall(SyscallCode::SIG_RETURN, P, 0).to_vec()),
            Some(unprovable::SIG_RETURN)
        );
    }

    /// The ecall registers the syscall chip checks: `t0`'s bits above the code (the executor writes
    /// the code back), `HALT`'s exit code and a `COMMIT_DEFERRED_PROOFS` word as `KoalaBear` elements.
    #[test]
    fn an_ecall_register_the_air_rejects_is_noted() {
        let p = u64::from(SP1Field::ORDER_U32);
        let mut high = syscall(SyscallCode::COMMIT, 0, 1);
        high[0] = li(X5, SyscallCode::COMMIT as u64 | 1 << 32);
        assert_eq!(note(high.to_vec()), Some(unprovable::SYSCALL_CODE));
        // HINT_LEN writes its result to t0, so its upper bits are free.
        let mut len = syscall(SyscallCode::HINT_LEN, 0, 0);
        len[0] = li(X5, SyscallCode::HINT_LEN as u64 | 1 << 32);
        assert_eq!(note(len.to_vec()), None);

        let halt = |code: u64| {
            let mut out = with_commits(Vec::new());
            out.extend(syscall(SyscallCode::HALT, code, 0));
            out.push(li(X6, 1));
            out
        };
        assert_eq!(note(halt(p)), Some(unprovable::EXIT_CODE));
        assert_eq!(note(halt(1 << 32)), Some(unprovable::EXIT_CODE));
        assert_eq!(note(halt(p - 1)), None);

        let deferred =
            |word| run_to_halt(commits(SyscallCode::COMMIT_DEFERRED_PROOFS, &[(0, word)]));
        assert_eq!(deferred(p).unprovable(), Some(unprovable::COMMIT_DEFERRED_WORD));
        assert_eq!(deferred(p - 1).unprovable(), None);
    }

    /// `SHA_EXTEND` and `SHA_COMPRESS` read 32-bit words; one with bits above 32 is noted.
    #[test]
    fn a_wide_sha_word_is_noted() {
        let mut extend = store(P + 8 * 3, &[1 << 32]);
        extend.extend(syscall(SyscallCode::SHA_EXTEND, P, 0));
        assert_eq!(note(extend), Some(unprovable::SHA_WORD));
        let mut compress_h = store(Q + 8 * 7, &[1 << 40]);
        compress_h.extend(syscall(SyscallCode::SHA_COMPRESS, P, Q));
        assert_eq!(note(compress_h), Some(unprovable::SHA_WORD));
        let mut compress_w = store(P + 8 * 63, &[1 << 63]);
        compress_w.extend(syscall(SyscallCode::SHA_COMPRESS, P, Q));
        assert_eq!(note(compress_w), Some(unprovable::SHA_WORD));
        let mut honest = touched();
        honest.extend(store(P, &[u64::from(u32::MAX); 16]));
        honest.extend(store(Q, &[u64::from(u32::MAX); 8]));
        honest.extend(syscall(SyscallCode::SHA_EXTEND, P, 0));
        honest.extend(syscall(SyscallCode::SHA_COMPRESS, P, Q));
        assert_eq!(note(honest), None);
    }

    /// An Fp/Fp2 operation the AIR's trace generation cannot carry on its raw inputs is noted (a
    /// subtraction of more than the modulus plus the minuend, a product whose quotient by the
    /// modulus does not fit the limbs); a non-reduced addition, which proves, is not. `UINT256_MUL`
    /// is noted only when the quotient of the product by a non-zero modulus does not fit 256 bits.
    #[test]
    fn a_field_operation_the_air_cannot_carry_is_noted() {
        let m = <Bn254 as EllipticCurveParameters>::BaseField::modulus();
        let max = (BigUint::from(1u32) << 256) - 1u32;
        let fp = |code, x: &BigUint, y: &BigUint, n: usize| {
            let mut out = store(P, &words(x, n));
            out.extend(store(Q, &words(y, n)));
            out.extend(syscall(code, P, Q));
            out
        };
        let one = BigUint::from(1u32);
        let five = BigUint::from(5u32);
        let bad = Some(unprovable::FIELD_OPERATION);
        assert_eq!(note(fp(SyscallCode::BN254_FP_SUB, &one, &(&m + 5u32), 4)), bad);
        assert_eq!(note(fp(SyscallCode::BN254_FP_SUB, &one, &(&m + 1u32), 4)), None);
        assert_eq!(note(fp(SyscallCode::BN254_FP_MUL, &max, &max, 4)), bad);
        assert_eq!(note(fp(SyscallCode::BN254_FP_MUL, &(&m - 1u32), &(&m - 1u32), 4)), None);
        assert_eq!(note(fp(SyscallCode::BN254_FP_ADD, &max, &max, 4)), None);
        assert_eq!(note(fp(SyscallCode::BN254_FP_ADD, &m, &five, 4)), None);
        // The second components of Fp2 elements.
        let high = |v: &BigUint| v << 256;
        assert_eq!(note(fp(SyscallCode::BN254_FP2_ADD, &high(&max), &high(&max), 8)), None);
        assert_eq!(note(fp(SyscallCode::BN254_FP2_MUL, &high(&max), &high(&max), 8)), bad);
        // a0 * b1, across the components.
        assert_eq!(note(fp(SyscallCode::BN254_FP2_MUL, &max, &high(&max), 8)), bad);
        let reduced = &(&m - 1u32) | high(&(&m - 1u32));
        assert_eq!(note(fp(SyscallCode::BN254_FP2_MUL, &reduced, &reduced, 8)), None);

        let mul = |x: &BigUint, y: &BigUint, modulus: &BigUint| {
            let mut out = store(P, &words(x, 4));
            let mut y_and_modulus = words(y, 4);
            y_and_modulus.extend(words(modulus, 4));
            out.extend(store(Q, &y_and_modulus));
            out.extend(syscall(SyscallCode::UINT256_MUL, P, Q));
            out
        };
        assert_eq!(note(mul(&max, &max, &one)), Some(unprovable::UINT256_CARRY));
        assert_eq!(note(mul(&max, &max, &BigUint::from(0u32))), None);
        assert_eq!(note(mul(&max, &max, &max)), None);
        assert_eq!(note(mul(&(&m - 1u32), &(&m - 2u32), &m)), None);
    }

    /// A precompile access to a word no load, store, hint word or the image touches is noted
    /// (the prover initializes only those), unless a later store touches it; a word only a
    /// trailing hint zero wrote does not count as touched.
    #[test]
    fn a_precompile_on_untouched_memory_is_noted() {
        let keccak = syscall(SyscallCode::KECCAK_PERMUTE, P, 0);
        assert_eq!(note(keccak.to_vec()), Some(unprovable::PRECOMPILE_ONLY_MEMORY));
        assert_eq!(note(on_touched(keccak)), None);
        let mut later = keccak.to_vec();
        later.extend(store(P, &[0; 25]));
        assert_eq!(note(later), None);
        let mut partly = store(P, &[0; 24]);
        partly.extend(keccak);
        assert_eq!(note(partly), Some(unprovable::PRECOMPILE_ONLY_MEMORY));
        // SHA_EXTEND writes w[16..64] as well as reading w[0..16].
        let mut extend = store(P, &[0; 16]);
        extend.extend(syscall(SyscallCode::SHA_EXTEND, P, 0));
        assert_eq!(note(extend), Some(unprovable::PRECOMPILE_ONLY_MEMORY));
        // A hint word is touched; its trailing zero is not, until a store touches it.
        let mut hinted = store(P, &[0; 17]);
        hinted.extend(hint(P + 8 * 17, 64));
        hinted.extend(syscall(SyscallCode::KECCAK_PERMUTE, P, 0));
        assert_eq!(note_with(hinted, &[&[1u8; 64]]), None);
        let mut trailing = store(P, &[0; 8]);
        trailing.extend(hint(P + 8 * 8, 64));
        trailing.extend(store(P + 8 * 17, &[0; 8]));
        trailing.extend(syscall(SyscallCode::KECCAK_PERMUTE, P, 0));
        assert_eq!(
            note_with(trailing.clone(), &[&[1u8; 64]]),
            Some(unprovable::PRECOMPILE_ONLY_MEMORY)
        );
        trailing.extend(store(P + 8 * 16, &[0]));
        assert_eq!(note_with(trailing, &[&[1u8; 64]]), None);
    }

    /// The results for inputs a proof carries are what the curve crate computes (the reduced
    /// fallbacks never run for them).
    #[test]
    fn provable_curve_results_are_unchanged() {
        use sp1_curves::weierstrass::{bls12_381::Bls12381, secp256r1::Secp256r1};
        fn run<E: EllipticCurve>(
            code: SyscallCode,
            p: &AffinePoint<E>,
            q: Option<&AffinePoint<E>>,
        ) -> Vec<u64> {
            let n = p.to_words_le().len();
            let mut out = store(P, &p.to_words_le());
            match q {
                Some(q) => {
                    out.extend(store(Q, &q.to_words_le()));
                    out.extend(syscall(code, P, Q));
                }
                None => out.extend(syscall(code, P, 0)),
            }
            let mut executor =
                MinimalExecutor::<SupervisorMode>::new(Arc::new(program(out)), false, None);
            while executor.try_execute_chunk().unwrap().is_some() {}
            assert_eq!(executor.unprovable(), None, "{code:?}");
            (0..n as u64).map(|i| executor.get_memory_value(P + 8 * i).value).collect()
        }
        fn check<E: EllipticCurve>(add: SyscallCode, double: Option<SyscallCode>) {
            let g = E::ec_generator();
            let mut a = g.clone();
            let mut b = E::ec_double(&g);
            for _ in 0..4 {
                assert_eq!(run(add, &a, Some(&b)), E::ec_add(&a, &b).to_words_le(), "{add:?}");
                if let Some(double) = double {
                    assert_eq!(run(double, &b, None), E::ec_double(&b).to_words_le(), "{double:?}");
                }
                (a, b) = (E::ec_add(&a, &b), E::ec_double(&b));
            }
        }
        check::<Secp256k1>(SyscallCode::SECP256K1_ADD, Some(SyscallCode::SECP256K1_DOUBLE));
        check::<Secp256r1>(SyscallCode::SECP256R1_ADD, Some(SyscallCode::SECP256R1_DOUBLE));
        check::<Bn254>(SyscallCode::BN254_ADD, Some(SyscallCode::BN254_DOUBLE));
        check::<Bls12381>(SyscallCode::BLS12381_ADD, Some(SyscallCode::BLS12381_DOUBLE));
        check::<Ed25519>(SyscallCode::ED_ADD, None);
    }
}

/// zk-miner: a guest `write` to the public-values or hint stream builds host memory of whatever
/// length it names, for a fixed cycle cost and from unmapped guest memory; it is admitted against
/// the memory limit first, kept for the streams, and over it records `TooMuchMemory` and is skipped
/// before anything is allocated. Without a limit nothing changes.
#[cfg(not(sp1_use_native_executor))]
#[test]
fn guest_writes_count_against_the_memory_limit() {
    use crate::{Instruction, Opcode};
    use sp1_jit::{RiscRegister, SyscallContext};
    use sp1_primitives::consts::fd::{FD_HINT, FD_PUBLIC_VALUES};

    const LIMIT: u64 = 1 << 20;
    let program = Arc::new(Program::new(
        vec![Instruction::new(Opcode::ADD, 29, 0, 5, false, true)],
        0x1000,
        0x1000,
    ));
    let new = |limit| {
        MinimalExecutor::<SupervisorMode>::new_with_limit(program.clone(), false, None, limit)
    };
    let mut executor = new(Some(LIMIT));
    // A small write to each stream is admitted and kept.
    for fd in [FD_PUBLIC_VALUES, FD_HINT] {
        executor.rw(RiscRegister::X12, 64);
        unsafe { super::write::write(&mut executor, u64::from(fd), 0x10_0000) };
        assert!(!executor.memory_error_for_test(), "fd {fd}");
    }
    assert_eq!(executor.public_values_stream().len(), 64);
    // 16 GiB named in one call: refused before anything is built.
    executor.rw(RiscRegister::X12, 1 << 34);
    unsafe { super::write::write(&mut executor, u64::from(FD_PUBLIC_VALUES), 0x10_0000) };
    assert!(executor.memory_error_for_test());
    assert_eq!(executor.public_values_stream().len(), 64);

    // Many writes that each fit but together pass the limit are refused once the streams hold it.
    let mut executor = new(Some(LIMIT));
    let mut refused_at = None;
    for i in 0..64 {
        executor.rw(RiscRegister::X12, LIMIT / 16);
        unsafe { super::write::write(&mut executor, u64::from(FD_HINT), 0x10_0000) };
        if executor.memory_error_for_test() {
            refused_at = Some(i);
            break;
        }
    }
    assert!(refused_at.is_some_and(|i| i <= 16), "{refused_at:?}");

    // No limit: a write is never refused here.
    let mut executor = new(None);
    executor.rw(RiscRegister::X12, 1 << 20);
    unsafe { super::write::write(&mut executor, u64::from(FD_PUBLIC_VALUES), 0x10_0000) };
    assert!(!executor.memory_error_for_test());
    assert_eq!(executor.public_values_stream().len(), 1 << 20);
}
