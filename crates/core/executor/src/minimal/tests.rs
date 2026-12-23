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

/// zk-miner: the instruction cap and the deferred-proofs digest, on hand-assembled programs (no
/// guest ELF, so these run where SP1's toolchain does not).
#[cfg(sp1_use_portable_executor)]
mod zkminer_caps {
    use std::sync::Arc;

    use crate::{
        utils::add_halt, ExecutionError, Instruction, MinimalExecutor, Opcode, Program, Register,
        SupervisorMode, SyscallCode,
    };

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
        add_halt(&mut instructions);
        Program::new(instructions, 0, 0)
    }

    fn run_to_halt(program: Program) -> MinimalExecutor<SupervisorMode> {
        let mut executor = MinimalExecutor::<SupervisorMode>::new(Arc::new(program), false, None);
        while executor.try_execute_chunk().unwrap().is_some() {}
        assert!(executor.is_done());
        executor
    }

    /// The halt's commits (each index once) are provable; an index past the digest, or one written
    /// twice, runs to the end (never a panic) and is noted, for either digest.
    #[test]
    fn a_commit_no_proof_can_carry_is_noted() {
        let all: Vec<(u64, u64)> = (0..8).map(|i| (i, 7)).collect();
        for code in [SyscallCode::COMMIT, SyscallCode::COMMIT_DEFERRED_PROOFS] {
            assert!(!run_to_halt(commits(code, &all)).unprovable_commit(), "{code:?}");
            assert!(!run_to_halt(commits(code, &[])).unprovable_commit(), "{code:?}");
            for bad in
                [vec![(8, 0)], vec![(u64::MAX, 1)], vec![(3, 1), (3, 0)], vec![(0, 0), (0, 0)]]
            {
                let executor = run_to_halt(commits(code, &bad));
                assert!(executor.unprovable_commit(), "{code:?} {bad:?}");
            }
        }
        // A second write never replaces the first, so a non-zero word cannot be zeroed to slip past a
        // check of the digest; the double write is refused on its own anyway.
        let twice = run_to_halt(commits(SyscallCode::COMMIT_DEFERRED_PROOFS, &[(0, 5), (0, 0)]));
        assert_eq!(twice.deferred_proofs_digest(), [5, 0, 0, 0, 0, 0, 0, 0]);
        assert!(twice.unprovable_commit());
    }
}
