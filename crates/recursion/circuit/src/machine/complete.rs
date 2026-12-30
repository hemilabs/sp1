use itertools::Itertools;
use slop_algebra::AbstractField;
use sp1_primitives::SP1Field;
use sp1_recursion_compiler::{
    circuit::CircuitV2Builder,
    ir::{Builder, Config, Felt},
};
use sp1_recursion_executor::RecursionPublicValues;

/// Assertions on recursion public values which represent a complete proof.
///
/// The assertions consist of checking all the expected boundary conditions from a compress proof
/// that represents the end of the recursion tower.
pub(crate) fn assert_complete<C: Config>(
    builder: &mut Builder<C>,
    public_values: &RecursionPublicValues<Felt<SP1Field>>,
    is_complete: Felt<SP1Field>,
) {
    let RecursionPublicValues {
        prev_committed_value_digest,
        prev_deferred_proofs_digest,
        deferred_proofs_digest,
        prev_exit_code,
        next_pc,
        initial_timestamp,
        start_reconstruct_deferred_digest,
        end_reconstruct_deferred_digest,
        global_cumulative_sum,
        contains_first_shard,
        previous_init_addr,
        last_init_addr,
        previous_finalize_addr,
        last_finalize_addr,
        previous_init_page_idx,
        previous_finalize_page_idx,
        prev_commit_syscall,
        commit_syscall,
        prev_commit_deferred_syscall,
        commit_deferred_syscall,
        prev_deferred_proof,
        ..
    } = public_values;

    // Assert that the `is_complete` flag is boolean.
    builder.assert_felt_eq(is_complete * (is_complete - SP1Field::one()), SP1Field::zero());

    // Assert the `prev_committed_value_digest` is all zeroes.
    for word in prev_committed_value_digest {
        for limb in word {
            builder.assert_felt_eq(is_complete * *limb, SP1Field::zero());
        }
    }

    // Assert the `prev_deferred_proofs_digest` is all zeroes.
    for limb in prev_deferred_proofs_digest {
        builder.assert_felt_eq(is_complete * *limb, SP1Field::zero());
    }

    // Assert that `next_pc` is equal to the `HALT_PC` (so program execution has completed)
    builder.assert_felt_eq(
        is_complete * (next_pc[0] - SP1Field::from_canonical_u64(sp1_core_executor::HALT_PC)),
        SP1Field::zero(),
    );
    builder.assert_felt_eq(is_complete * next_pc[1], SP1Field::zero());
    builder.assert_felt_eq(is_complete * next_pc[2], SP1Field::zero());

    // Assert that the first shard has been included.
    builder
        .assert_felt_eq(is_complete * (*contains_first_shard - SP1Field::one()), SP1Field::zero());

    // Assert that the initial timestamp is equal to 1.
    for limb in initial_timestamp[0..3].iter() {
        builder.assert_felt_eq(is_complete * *limb, SP1Field::zero());
    }
    builder
        .assert_felt_eq(is_complete * (initial_timestamp[3] - SP1Field::one()), SP1Field::zero());

    // Assert that the `previous_init_addr` is 0.
    for limb in previous_init_addr.iter() {
        builder.assert_felt_eq(is_complete * *limb, SP1Field::zero());
    }

    // Assert that the `last_init_addr` is not 0.
    // SAFETY: `last_init_addr` are with valid u16 limbs, as it's checked in each core shard.
    // If `is_complete = 0`, then the right hand side is `p - 1`, which cannot equal sum of three
    // u16 limbs due to the size of `p`. If `is_complete = 1`, then the right hand side is `0`, so
    // this constrains that `last_init_addr` cannot be identical to `0`.
    builder.assert_felt_ne(
        last_init_addr[0] + last_init_addr[1] + last_init_addr[2],
        is_complete - SP1Field::one(),
    );

    // Assert that the `previous_finalize_addr` is 0.
    for limb in previous_finalize_addr.iter() {
        builder.assert_felt_eq(is_complete * *limb, SP1Field::zero());
    }

    // Assert that the `last_finalize_addr` is not 0. Same method as `last_init_addr`.
    builder.assert_felt_ne(
        last_finalize_addr[0] + last_finalize_addr[1] + last_finalize_addr[2],
        is_complete - SP1Field::one(),
    );

    // Assert that the `previous_init_page_idx` is 0.
    for limb in previous_init_page_idx.iter() {
        builder.assert_felt_eq(is_complete * *limb, SP1Field::zero());
    }

    // Assert that the `previous_finalize_page_idx` is 0.
    for limb in previous_finalize_page_idx.iter() {
        builder.assert_felt_eq(is_complete * *limb, SP1Field::zero());
    }

    // The start reconstruct deferred digest should be zero.
    for start_digest in start_reconstruct_deferred_digest {
        builder.assert_felt_eq(is_complete * *start_digest, SP1Field::zero());
    }

    // The end reconstruct deferred digest should be equal to the deferred proofs digest.
    for (end_digest, deferred_digest) in
        end_reconstruct_deferred_digest.iter().zip_eq(deferred_proofs_digest.iter())
    {
        builder.assert_felt_eq(is_complete * (*end_digest - *deferred_digest), SP1Field::zero());
    }
    // The initial deferred proof index should be equal to zero
    builder.assert_felt_eq(is_complete * *prev_deferred_proof, SP1Field::zero());

    // Assert that the starting `prev_exit_code` is equal to 0.
    builder.assert_felt_eq(is_complete * *prev_exit_code, SP1Field::zero());

    // The starting `prev_commit_syscall` must be zero.
    builder.assert_felt_eq(is_complete * *prev_commit_syscall, SP1Field::zero());

    // The starting `prev_commit_deferred_syscall` must be zero.
    builder.assert_felt_eq(is_complete * *prev_commit_deferred_syscall, SP1Field::zero());

    // The final `commit_syscall` must be one.
    builder.assert_felt_eq(is_complete * (*commit_syscall - SP1Field::one()), SP1Field::zero());

    // The final `commit_deferred_syscall` must be one.
    builder.assert_felt_eq(
        is_complete * (*commit_deferred_syscall - SP1Field::one()),
        SP1Field::zero(),
    );

    // The global cumulative sum should sum be equal to the zero digest.
    builder.assert_digest_zero_v2(is_complete, *global_cumulative_sum);
}

/// zk-miner: one assertion of [`assert_complete`] that a root's public values violate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompleteViolation {
    /// `prev_committed_value_digest` is not all zero.
    PrevCommittedValueDigest,
    /// `prev_deferred_proofs_digest` is not all zero.
    PrevDeferredProofsDigest,
    /// `next_pc` is not `HALT_PC`: the program did not halt.
    NextPc,
    /// The first shard is not included.
    ContainsFirstShard,
    /// `initial_timestamp` is not 1.
    InitialTimestamp,
    /// `previous_init_addr` is not 0.
    PreviousInitAddr,
    /// `last_init_addr` is 0: no address other than 0 was initialized.
    LastInitAddrZero,
    /// `previous_finalize_addr` is not 0.
    PreviousFinalizeAddr,
    /// `last_finalize_addr` is 0: no address other than 0 was finalized.
    LastFinalizeAddrZero,
    /// `previous_init_page_idx` is not 0.
    PreviousInitPageIdx,
    /// `previous_finalize_page_idx` is not 0.
    PreviousFinalizePageIdx,
    /// `start_reconstruct_deferred_digest` is not all zero.
    StartReconstructDeferredDigest,
    /// `end_reconstruct_deferred_digest` (the digest of the deferred proofs the prover supplied)
    /// differs from the `deferred_proofs_digest` the guest committed.
    DeferredDigestMismatch,
    /// `prev_deferred_proof` is not 0.
    PrevDeferredProof,
    /// `prev_exit_code` is not 0.
    PrevExitCode,
    /// `prev_commit_syscall` is not 0.
    PrevCommitSyscall,
    /// `prev_commit_deferred_syscall` is not 0.
    PrevCommitDeferredSyscall,
    /// `commit_syscall` is not 1: no `COMMIT` ran.
    CommitSyscall,
    /// `commit_deferred_syscall` is not 1: no `COMMIT_DEFERRED_PROOFS` ran.
    CommitDeferredSyscall,
    /// `global_cumulative_sum` is not the zero digest: the global interactions (memory init,
    /// finalize and the shards' memory and syscall hand-offs) do not balance.
    GlobalCumulativeSum,
}

/// zk-miner: [`assert_complete`] with `is_complete = 1`, evaluated natively: every assertion the
/// recursion makes on the public values of a root (complete) compress proof, in the circuit's
/// order. `Ok` exactly when the circuit's assertions hold (a differential test below runs both on
/// the same values). Returns every violated assertion, in that order.
pub fn check_complete_native(
    public_values: &RecursionPublicValues<SP1Field>,
) -> Result<(), Vec<CompleteViolation>> {
    use CompleteViolation as V;
    let zero = SP1Field::zero();
    let one = SP1Field::one();
    let all_zero = |limbs: &[SP1Field]| limbs.iter().all(|l| *l == zero);
    let pv = public_values;
    let mut out = Vec::new();
    let mut check = |ok: bool, violation: CompleteViolation| {
        if !ok {
            out.push(violation);
        }
    };
    check(pv.prev_committed_value_digest.iter().all(|w| all_zero(w)), V::PrevCommittedValueDigest);
    check(all_zero(&pv.prev_deferred_proofs_digest), V::PrevDeferredProofsDigest);
    check(
        pv.next_pc[0] == SP1Field::from_canonical_u64(sp1_core_executor::HALT_PC)
            && pv.next_pc[1] == zero
            && pv.next_pc[2] == zero,
        V::NextPc,
    );
    check(pv.contains_first_shard == one, V::ContainsFirstShard);
    check(
        all_zero(&pv.initial_timestamp[0..3]) && pv.initial_timestamp[3] == one,
        V::InitialTimestamp,
    );
    check(all_zero(&pv.previous_init_addr), V::PreviousInitAddr);
    // `assert_felt_ne(l0 + l1 + l2, is_complete - 1)`: the field sum, as the circuit takes it.
    check(
        pv.last_init_addr[0] + pv.last_init_addr[1] + pv.last_init_addr[2] != zero,
        V::LastInitAddrZero,
    );
    check(all_zero(&pv.previous_finalize_addr), V::PreviousFinalizeAddr);
    check(
        pv.last_finalize_addr[0] + pv.last_finalize_addr[1] + pv.last_finalize_addr[2] != zero,
        V::LastFinalizeAddrZero,
    );
    check(all_zero(&pv.previous_init_page_idx), V::PreviousInitPageIdx);
    check(all_zero(&pv.previous_finalize_page_idx), V::PreviousFinalizePageIdx);
    check(all_zero(&pv.start_reconstruct_deferred_digest), V::StartReconstructDeferredDigest);
    check(
        pv.end_reconstruct_deferred_digest == pv.deferred_proofs_digest,
        V::DeferredDigestMismatch,
    );
    check(pv.prev_deferred_proof == zero, V::PrevDeferredProof);
    check(pv.prev_exit_code == zero, V::PrevExitCode);
    check(pv.prev_commit_syscall == zero, V::PrevCommitSyscall);
    check(pv.prev_commit_deferred_syscall == zero, V::PrevCommitDeferredSyscall);
    check(pv.commit_syscall == one, V::CommitSyscall);
    check(pv.commit_deferred_syscall == one, V::CommitDeferredSyscall);
    check(
        pv.global_cumulative_sum == sp1_hypercube::septic_digest::SepticDigest::<SP1Field>::zero(),
        V::GlobalCumulativeSum,
    );
    if out.is_empty() {
        Ok(())
    } else {
        Err(out)
    }
}

/// zk-miner: the native mirror against the circuit. Each case compiles `assert_complete` with
/// `is_complete = 1` over public values read from the witness stream, runs it on the recursion
/// executor (an assertion that does not hold stops the run), and requires the circuit and
/// [`check_complete_native`] to agree.
#[cfg(test)]
mod tests {
    use std::{borrow::Borrow, sync::Arc};

    use slop_algebra::{extension::BinomialExtensionField, AbstractField};
    use sp1_hypercube::{inner_perm, septic_digest::SepticDigest};
    use sp1_primitives::{SP1DiffusionMatrix, SP1Field};
    use sp1_recursion_compiler::{
        circuit::{AsmCompiler, CircuitV2Builder},
        config::InnerConfig,
        ir::{Builder, Felt},
    };
    use sp1_recursion_executor::{
        Block, Executor, RecursionPublicValues, RECURSIVE_PROOF_NUM_PV_ELTS,
    };

    use super::{assert_complete, check_complete_native, CompleteViolation};

    type F = SP1Field;
    type EF = BinomialExtensionField<SP1Field, 4>;
    type C = InnerConfig;

    fn flat(pv: &RecursionPublicValues<F>) -> [F; RECURSIVE_PROOF_NUM_PV_ELTS] {
        // SAFETY: `RecursionPublicValues<F>` is `repr(C)` and made only of `F`s.
        unsafe { std::mem::transmute_copy(pv) }
    }

    fn circuit_accepts(pv: &RecursionPublicValues<F>) -> bool {
        let mut builder = Builder::<C>::default();
        let felts: Vec<Felt<F>> = builder.hint_felts_v2(RECURSIVE_PROOF_NUM_PV_ELTS);
        let pv_var: &RecursionPublicValues<Felt<F>> = felts.as_slice().borrow();
        let is_complete: Felt<F> = builder.hint_felt_v2();
        assert_complete(&mut builder, pv_var, is_complete);
        let block = builder.into_root_block();
        let mut compiler = AsmCompiler::default();
        let program = Arc::new(compiler.compile_inner(block).validate().unwrap());
        let mut executor = Executor::<F, EF, SP1DiffusionMatrix>::new(program, inner_perm());
        let mut stream: Vec<Block<F>> = flat(pv).iter().map(|f| Block::from(*f)).collect();
        stream.push(Block::from(F::one()));
        executor.witness_stream = stream.into();
        executor.run().is_ok()
    }

    /// The root public values of a complete run.
    fn honest() -> RecursionPublicValues<F> {
        RecursionPublicValues::<F> {
            next_pc: [F::one(), F::zero(), F::zero()],
            contains_first_shard: F::one(),
            initial_timestamp: [F::zero(), F::zero(), F::zero(), F::one()],
            last_timestamp: [F::zero(), F::zero(), F::from_canonical_u32(3), F::one()],
            last_init_addr: [F::from_canonical_u32(31), F::zero(), F::zero()],
            last_finalize_addr: [F::zero(), F::from_canonical_u32(0x7800), F::zero()],
            commit_syscall: F::one(),
            commit_deferred_syscall: F::one(),
            global_cumulative_sum: SepticDigest::<F>::zero(),
            is_complete: F::one(),
            num_included_shard: F::from_canonical_u32(2),
            ..Default::default()
        }
    }

    type Mutation = (&'static str, fn(&mut RecursionPublicValues<F>), Option<CompleteViolation>);

    fn mutations() -> Vec<Mutation> {
        use CompleteViolation as V;

        vec![
            ("honest", |_| {}, None),
            (
                "prev pv digest",
                |p| p.prev_committed_value_digest[3][2] = F::one(),
                Some(V::PrevCommittedValueDigest),
            ),
            (
                "prev deferred digest",
                |p| p.prev_deferred_proofs_digest[7] = F::one(),
                Some(V::PrevDeferredProofsDigest),
            ),
            ("next pc 0", |p| p.next_pc[0] = F::zero(), Some(V::NextPc)),
            ("next pc high", |p| p.next_pc[2] = F::one(), Some(V::NextPc)),
            ("no first shard", |p| p.contains_first_shard = F::zero(), Some(V::ContainsFirstShard)),
            (
                "first shard twice",
                |p| p.contains_first_shard = F::from_canonical_u32(2),
                Some(V::ContainsFirstShard),
            ),
            (
                "initial ts 9",
                |p| p.initial_timestamp[3] = F::from_canonical_u32(9),
                Some(V::InitialTimestamp),
            ),
            ("initial ts high", |p| p.initial_timestamp[0] = F::one(), Some(V::InitialTimestamp)),
            ("prev init addr", |p| p.previous_init_addr[1] = F::one(), Some(V::PreviousInitAddr)),
            ("last init addr 0", |p| p.last_init_addr = [F::zero(); 3], Some(V::LastInitAddrZero)),
            (
                "last init addr high only",
                |p| p.last_init_addr = [F::zero(), F::zero(), F::one()],
                None,
            ),
            (
                "prev finalize addr",
                |p| p.previous_finalize_addr[0] = F::one(),
                Some(V::PreviousFinalizeAddr),
            ),
            (
                "last finalize addr 0",
                |p| p.last_finalize_addr = [F::zero(); 3],
                Some(V::LastFinalizeAddrZero),
            ),
            (
                "prev init page",
                |p| p.previous_init_page_idx[0] = F::one(),
                Some(V::PreviousInitPageIdx),
            ),
            (
                "prev finalize page",
                |p| p.previous_finalize_page_idx[2] = F::one(),
                Some(V::PreviousFinalizePageIdx),
            ),
            (
                "start reconstruct",
                |p| p.start_reconstruct_deferred_digest[0] = F::one(),
                Some(V::StartReconstructDeferredDigest),
            ),
            (
                "committed deferred digest, no proofs",
                |p| p.deferred_proofs_digest[0] = F::one(),
                Some(V::DeferredDigestMismatch),
            ),
            (
                "reconstructed = committed",
                |p| {
                    p.deferred_proofs_digest = [F::from_canonical_u32(5); 8];
                    p.end_reconstruct_deferred_digest = [F::from_canonical_u32(5); 8];
                },
                None,
            ),
            (
                "prev deferred proof",
                |p| p.prev_deferred_proof = F::one(),
                Some(V::PrevDeferredProof),
            ),
            ("prev exit code", |p| p.prev_exit_code = F::one(), Some(V::PrevExitCode)),
            ("exit code 1 (not checked)", |p| p.exit_code = F::one(), None),
            ("prev commit", |p| p.prev_commit_syscall = F::one(), Some(V::PrevCommitSyscall)),
            (
                "prev commit deferred",
                |p| p.prev_commit_deferred_syscall = F::one(),
                Some(V::PrevCommitDeferredSyscall),
            ),
            ("no COMMIT", |p| p.commit_syscall = F::zero(), Some(V::CommitSyscall)),
            (
                "commit flag 2",
                |p| p.commit_syscall = F::from_canonical_u32(2),
                Some(V::CommitSyscall),
            ),
            (
                "no COMMIT_DEFERRED_PROOFS",
                |p| p.commit_deferred_syscall = F::zero(),
                Some(V::CommitDeferredSyscall),
            ),
            (
                "global sum off",
                |p| p.global_cumulative_sum.0.x.0[0] += F::one(),
                Some(V::GlobalCumulativeSum),
            ),
            (
                "global sum all-zero coords",
                |p| p.global_cumulative_sum = SepticDigest(Default::default()),
                Some(V::GlobalCumulativeSum),
            ),
            (
                "committed digest any (not checked)",
                |p| p.committed_value_digest[0][0] = F::from_canonical_u32(7),
                None,
            ),
            (
                "vk digest/root any (not checked here)",
                |p| {
                    p.sp1_vk_digest[0] = F::from_canonical_u32(7);
                    p.vk_root[0] = F::from_canonical_u32(7);
                },
                None,
            ),
            (
                "last timestamp any (not checked)",
                |p| p.last_timestamp = [F::from_canonical_u32(7); 4],
                None,
            ),
            ("deferred proof index any", |p| p.deferred_proof = F::from_canonical_u32(7), None),
        ]
    }

    #[test]
    fn native_mirror_matches_the_circuit() {
        for (name, mutate, expected) in mutations() {
            let mut pv = honest();
            mutate(&mut pv);
            let native = check_complete_native(&pv);
            let circuit = circuit_accepts(&pv);
            assert_eq!(native.is_ok(), circuit, "{name}: native {native:?}, circuit ok={circuit}");
            match expected {
                None => assert!(native.is_ok(), "{name}: {native:?}"),
                Some(v) => assert_eq!(native, Err(vec![v]), "{name}"),
            }
        }
    }

    /// Random values in every field: the mirror and the circuit agree, mostly on a rejection.
    #[test]
    fn native_mirror_matches_the_circuit_on_random_values() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5eed);
        let mut accepted = 0;
        for i in 0..200 {
            let mut pv = honest();
            let mut flat_pv = flat(&pv);
            // Perturb 1-3 random positions, with small values or 0/1, so that many cases stay near
            // the boundary.
            for _ in 0..rng.gen_range(1..=3) {
                let idx = rng.gen_range(0..RECURSIVE_PROOF_NUM_PV_ELTS);
                flat_pv[idx] = match rng.gen_range(0..3) {
                    0 => F::zero(),
                    1 => F::one(),
                    _ => F::from_canonical_u32(rng.gen_range(0..1 << 20)),
                };
            }
            pv = *flat_pv.as_slice().borrow();
            let native = check_complete_native(&pv);
            let circuit = circuit_accepts(&pv);
            assert_eq!(native.is_ok(), circuit, "case {i}: native {native:?}");
            accepted += native.is_ok() as usize;
        }
        // Both outcomes occur (82 accepted, 118 rejected with this seed).
        assert!(accepted > 0 && accepted < 200, "{accepted}");
    }
}
