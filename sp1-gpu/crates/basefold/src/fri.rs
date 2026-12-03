use itertools::Itertools;
use std::{marker::PhantomData, sync::Arc};

use slop_algebra::{AbstractExtensionField, AbstractField, ExtensionField, TwoAdicField};
use slop_alloc::{Buffer, HasBackend};
use slop_basefold::{BasefoldProof, FriConfig, BATCH_GRINDING_BITS};
use slop_basefold_prover::{host_fold_even_odd, BasefoldProverError};
use slop_challenger::{CanObserve, CanSampleBits, FieldChallenger, IopCtx};
use slop_commit::Rounds;
use slop_merkle_tree::MerkleTreeOpeningAndProof;
use slop_multilinear::{partial_lagrange_blocking, Mle, MultilinearPcsChallenger, Point};
use slop_tensor::Tensor;
use sp1_primitives::{SP1ExtensionField, SP1Field};

use sp1_gpu_cudart::{
    args,
    sys::{
        basefold::{
            batch_koala_bear_base_ext_kernel, batch_koala_bear_base_ext_kernel_flattened,
            flatten_to_base_koala_bear_base_ext_kernel,
            transpose_even_odd_koala_bear_base_ext_kernel,
        },
        runtime::KernelPtr,
    },
    DeviceBuffer, DeviceMle, DeviceTensor, TaskScope,
};
use sp1_gpu_merkle_tree::{
    CudaTcsProver, MerkleTreeProverData, PendingCommit, SingleLayerMerkleTreeProverError,
};
use sp1_gpu_utils::{Ext, Felt, JaggedTraceMle, TraceDenseData};

use crate::{
    encode_batch, host_codewords_enabled, CudaDftKoalaBear, CudaStackedPcsProverData,
    DeviceGrindingChallenger, GrindingPowCudaProver, HostCodeword,
};

/// A FRI commit-phase round's even/odd leaves and their Merkle commitment, launched with the root
/// still on the device ([`FriCudaProver::commit_phase_leaves`], item O2).
type CommittedLeaves<F, Digest> = (Tensor<F, TaskScope>, PendingCommit<Digest>);

/// The FRI query phase's openings: the committed rounds' component openings, then the
/// commit-phase rounds' openings ([`FriCudaProver::query_openings_batched`], item O2).
type QueryOpenings<GC> = (Vec<MerkleTreeOpeningAndProof<GC>>, Vec<MerkleTreeOpeningAndProof<GC>>);

/// A round's codeword at the opening: on the device (kept, or encoded again), or in pinned host
/// memory, whose queried leaves are uploaded when the queries are known.
enum RoundCodeword {
    Device(Arc<Tensor<Felt, TaskScope>>),
    Host(Arc<HostCodeword>),
    /// Metal (item O6): dropped and not encoded again; the queries' windows are evaluated from the
    /// round's coefficients (the preprocessed or main traces) at the opening.
    #[cfg(target_os = "macos")]
    Coefficients {
        preprocessed: bool,
        sizes: [usize; 2],
    },
}

impl RoundCodeword {
    fn sizes(&self) -> [usize; 2] {
        match self {
            RoundCodeword::Device(codeword) => [codeword.sizes()[0], codeword.sizes()[1]],
            RoundCodeword::Host(codeword) => codeword.sizes(),
            #[cfg(target_os = "macos")]
            RoundCodeword::Coefficients { sizes, .. } => *sizes,
        }
    }
}

/// # Safety
///
pub unsafe trait MleBatchKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn batch_mle_kernel() -> KernelPtr;
}

/// # Safety
///
pub unsafe trait RsCodeWordBatchKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn batch_rs_codeword_kernel() -> KernelPtr;
}

/// # Safety
pub unsafe trait RsCodeWordTransposeKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn transpose_even_odd_kernel() -> KernelPtr;
}

/// # Safety
pub unsafe trait MleFlattenKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn flatten_to_base_kernel() -> KernelPtr;
}

pub struct FriCudaProver<GC, P, F> {
    pub tcs_prover: P,
    pub config: FriConfig<F>,
    pub log_height: u32,
    _marker: PhantomData<GC>,
}

impl<GC: IopCtx<F = Felt, EF = Ext>, P> FriCudaProver<GC, P, GC::F>
where
    GC::F: TwoAdicField,
    GC::EF: ExtensionField<GC::F> + TwoAdicField,
    P: CudaTcsProver<GC>,

    TaskScope: MleBatchKernel<GC::F, GC::EF>
        + RsCodeWordBatchKernel<GC::F, GC::EF>
        + RsCodeWordTransposeKernel<GC::F, GC::EF>
        + MleFlattenKernel<GC::F, GC::EF>,
{
    pub fn new(tcs_prover: P, config: FriConfig<GC::F>, log_height: u32) -> Self {
        Self { tcs_prover, config, log_height, _marker: PhantomData }
    }

    pub fn encode_and_commit(
        &self,
        use_preprocessed: bool,
        drop_traces: bool,
        jagged_trace_mle: &JaggedTraceMle<Felt, TaskScope>,
    ) -> Result<
        (<GC as IopCtx>::Digest, CudaStackedPcsProverData<GC>),
        SingleLayerMerkleTreeProverError,
    > {
        let encoder = CudaDftKoalaBear::default();
        let scope = jagged_trace_mle.dense().dense.backend().clone();

        let virtual_tensor = if use_preprocessed {
            jagged_trace_mle.preprocessed_virtual_tensor(self.log_height)
        } else {
            jagged_trace_mle.main_virtual_tensor(self.log_height)
        };
        let sizes =
            [virtual_tensor.sizes()[0], 1 << (self.log_height as usize + self.config.log_blowup())];

        let mut dst = Tensor::<GC::F, TaskScope>::with_sizes_in(sizes, scope);
        unsafe {
            dst.assume_init();
        }

        encode_batch(encoder, self.config.log_blowup as u32, virtual_tensor, &mut dst).unwrap();

        // A dropped codeword goes to pinned host memory while the Merkle tree is hashed, if it
        // fits there.
        let host_codeword = if drop_traces && host_codewords_enabled() {
            HostCodeword::copy_from(&dst)?
        } else {
            None
        };

        // Commit to the tensors.

        let (commitment, tcs_data) = self.tcs_prover.commit_tensors(&dst)?;

        if let Some(host_codeword) = &host_codeword {
            // Before `dst` is freed.
            host_codeword.order_after_copy(dst.backend())?;
        }
        let codeword_mle = if drop_traces { None } else { Some(Arc::new(dst)) };
        let prover_data = CudaStackedPcsProverData {
            merkle_tree_tcs_data: tcs_data,
            codeword_mle,
            host_codeword: host_codeword.map(Arc::new),
        };

        Ok((commitment, prover_data))
    }

    #[allow(clippy::type_complexity)]
    pub fn batch(
        &self,
        batching_coefficients: &Tensor<GC::EF>,
        mles: &TraceDenseData<GC::F, TaskScope>,
        total_num_polynomials: usize,
        codeword_size: usize,
        evaluation_claims: Vec<GC::EF>,
    ) -> (Mle<GC::EF, TaskScope>, Tensor<GC::F, TaskScope>, GC::EF) {
        // The batched codeword is the encoding of the batched multilinear (the encoding is
        // linear), so the rounds' codewords themselves are not read here.
        let log_stacking_height = self.log_height;

        // Compute the random linear combination of the MLEs of the columns of the matrices
        let num_variables = log_stacking_height;
        let scope: TaskScope = mles.backend().clone();
        // All three buffers below are fully overwritten by the kernels, so skip the zero-init.
        let mut batch_mle = Mle::new(Tensor::<GC::EF, TaskScope>::with_sizes_in(
            [1, 1 << num_variables],
            scope.clone(),
        ));
        let mut batch_codeword = Tensor::<GC::F, TaskScope>::with_sizes_in(
            [<GC::EF as AbstractExtensionField<GC::F>>::D, codeword_size],
            scope.clone(),
        );

        unsafe {
            let block_dim = 256;
            let grid_dim = (1usize << num_variables).div_ceil(block_dim);
            let batch_size = total_num_polynomials;
            let powers_device = DeviceBuffer::from_host(batching_coefficients.as_buffer(), &scope)
                .unwrap()
                .into_inner();
            let mle_args = args!(
                mles.dense.as_ptr(),
                batch_mle.guts_mut().as_mut_ptr(),
                powers_device.as_ptr(),
                (1 << num_variables) as usize,
                batch_size
            );
            batch_mle.assume_init();
            scope
                .launch_kernel(TaskScope::batch_mle_kernel(), grid_dim, block_dim, &mle_args, 0)
                .unwrap();
        }

        let block_dim = 256;
        let mut batch_mle_flattened = Mle::new(Tensor::<GC::F, TaskScope>::with_sizes_in(
            [<GC::EF as AbstractExtensionField<GC::F>>::D, 1 << num_variables],
            scope.clone(),
        ));
        let grid_dim = (1usize << num_variables).div_ceil(block_dim);
        unsafe {
            let args = args!(
                batch_mle.guts().as_ptr(),
                batch_mle_flattened.guts_mut().as_mut_ptr(),
                1usize << num_variables
            );
            batch_mle_flattened.assume_init();
            batch_codeword.assume_init();
            scope
                .launch_kernel(TaskScope::flatten_to_base_kernel(), grid_dim, block_dim, &args, 0)
                .unwrap();
        }
        let encoder = CudaDftKoalaBear::default();
        encode_batch(
            encoder,
            self.config.log_blowup as u32,
            batch_mle_flattened.guts().as_view(),
            &mut batch_codeword,
        )
        .unwrap();

        // Compute the batched evaluation claim.
        let batch_eval_claim = evaluation_claims
            .into_iter()
            .zip(batching_coefficients.as_slice())
            .map(|(eval, coeff)| eval * *coeff)
            .sum::<GC::EF>();

        (batch_mle, batch_codeword, batch_eval_claim)
    }

    /// The first half of a FRI commit-phase round (see [`Self::commit_phase_round`]): the even/odd
    /// leaves of the current codeword and their Merkle commitment, launched but with the root still
    /// on the device, so that the caller can read the round's other value back in the same host
    /// wait (item O2).
    fn commit_phase_leaves(
        &self,
        current_codeword: &Tensor<GC::F, TaskScope>,
    ) -> Result<CommittedLeaves<GC::F, GC::Digest>, SingleLayerMerkleTreeProverError> {
        // On CPU, the current codeword is in row-major form, which means that in order to put
        // even and odd entries together all we need to do is rehsape it to multiply the number of
        // columns by 2 and divide the number of rows by 2.
        let codeword_size = current_codeword.sizes()[1];
        let batch_size = current_codeword.sizes()[0];
        let scope = current_codeword.backend().clone();

        let mut leaves = Tensor::with_sizes_in([batch_size * 2, codeword_size / 2], scope.clone());
        let output_codeword_size = codeword_size / 2;
        let block_dim = 256;
        let grid_dim = output_codeword_size.div_ceil(block_dim);
        unsafe {
            let args = args!(current_codeword.as_ptr(), leaves.as_mut_ptr(), output_codeword_size);
            leaves.assume_init();
            scope
                .launch_kernel(
                    TaskScope::transpose_even_odd_kernel(),
                    grid_dim,
                    block_dim,
                    &args,
                    0,
                )
                .unwrap();
        }

        let pending = self.tcs_prover.commit_tensors_deferred(&leaves)?;
        Ok((leaves, pending))
    }

    #[allow(clippy::type_complexity)]
    fn commit_phase_round(
        &self,
        current_mle: Mle<GC::EF, TaskScope>,
        current_codeword: Tensor<GC::F, TaskScope>,
        (leaves, pending): CommittedLeaves<GC::F, GC::Digest>,
        challenger: &mut GC::Challenger,
    ) -> Result<
        (
            GC::EF,
            Mle<GC::EF, TaskScope>,
            Tensor<GC::F, TaskScope>,
            GC::Digest,
            Tensor<GC::F, TaskScope>,
            MerkleTreeProverData<GC::Digest>,
        ),
        SingleLayerMerkleTreeProverError,
    > {
        // Perform a single round of the FRI commit phase, returning the commitment, folded
        // codeword, and folding parameter. The leaves and their commitment were launched by
        // [`Self::commit_phase_leaves`].
        let scope = current_codeword.backend().clone();
        let (commit, prover_data) = self.tcs_prover.finish_commit(pending);
        // Observe the commitment.
        challenger.observe(commit);

        let beta: GC::EF = challenger.sample_ext_element();

        // Fold the mle.
        let folded_mle: Mle<_, TaskScope> = {
            let device_mle = DeviceMle::from(current_mle);
            device_mle.fold(beta).into()
        };
        let folded_num_variables = folded_mle.num_variables();

        // Metal arm (docs/metal-port/PLAN.md H3, item O6): fold the committed leaves on the device
        // (the CPU prover's `fold_even_odd`, one kernel) instead of encoding the folded MLE again
        // (flatten plus a coset DFT) or, below 4 variables, folding on the host after a readback.
        // Same field elements, so the transcript is unchanged. CUDA, HIP and SYCL keep upstream's
        // path; `SP1_METAL_FRI_CODEWORD_FOLD=0` restores it on Metal.
        #[cfg(target_os = "macos")]
        if let Some(kernel) = metal_codeword_fold_kernel() {
            let folded_codeword = fold_leaves_even_odd(kernel, &leaves, beta, &scope);
            return Ok((beta, folded_mle, folded_codeword, commit, leaves, prover_data));
        }

        if folded_num_variables < 4 {
            let current_codeword_transposed =
                DeviceTensor::from_raw(current_codeword.clone()).transpose();
            let current_codeword_vec = current_codeword_transposed.to_host().unwrap();
            let current_codeword_vec =
                current_codeword_vec.into_buffer().into_extension::<GC::EF>().into_vec();
            let folded_codeword_vec = host_fold_even_odd(current_codeword_vec, beta);
            let folded_codeword_storage =
                Buffer::from(folded_codeword_vec).flatten_to_base::<GC::F>();
            let mut new_size = current_codeword.sizes().to_vec();
            new_size[1] /= 2;
            let folded_codeword =
                DeviceBuffer::from_host(&folded_codeword_storage, folded_mle.backend())
                    .unwrap()
                    .into_inner();
            let folded_codeword = Tensor::from(folded_codeword).reshape([new_size[1], new_size[0]]);
            let folded_codeword = DeviceTensor::from_raw(folded_codeword).transpose().into_inner();
            return Ok((beta, folded_mle, folded_codeword, commit, leaves, prover_data));
        }

        let folded_height = 1 << folded_num_variables;
        let mut folded_mle_flattened = Tensor::<GC::F, TaskScope>::with_sizes_in(
            [<GC::EF as AbstractExtensionField<GC::F>>::D, folded_height],
            scope.clone(),
        );

        // Fully overwritten by `encode_batch`.
        let mut folded_codeword = Tensor::<GC::F, TaskScope>::with_sizes_in(
            [<GC::EF as AbstractExtensionField<GC::F>>::D, folded_height << self.config.log_blowup],
            scope.clone(),
        );

        let block_dim = 256;
        let grid_dim = folded_height.div_ceil(block_dim);
        unsafe {
            let args =
                args!(folded_mle.guts().as_ptr(), folded_mle_flattened.as_mut_ptr(), folded_height);
            folded_mle_flattened.assume_init();
            scope
                .launch_kernel(TaskScope::flatten_to_base_kernel(), grid_dim, block_dim, &args, 0)
                .unwrap();
        }
        let encoder = CudaDftKoalaBear::default();
        encode_batch(
            encoder,
            self.config.log_blowup as u32,
            folded_mle_flattened.as_view(),
            &mut folded_codeword,
        )
        .unwrap();

        Ok((beta, folded_mle, folded_codeword, commit, leaves, prover_data))
    }

    /// The FRI query phase's openings with one host wait (item O2, Metal): every round's opened
    /// values and Merkle paths are launched (the committed rounds' codewords, then each
    /// commit-phase round's leaves at the halved indices), then all are read back, in the order
    /// of upstream's round-by-round loop.
    fn query_openings_batched(
        &self,
        prover_data: &Rounds<&CudaStackedPcsProverData<GC>>,
        codewords: &[RoundCodeword],
        commit_phase_values: Vec<Tensor<GC::F, TaskScope>>,
        commit_phase_data: Vec<MerkleTreeProverData<GC::Digest>>,
        query_indices: &[usize],
        mles: &JaggedTraceMle<GC::F, TaskScope>,
    ) -> Result<QueryOpenings<GC>, BasefoldProverError<SingleLayerMerkleTreeProverError>> {
        // The task of the traces (the opening's `scope`).
        let scope = mles.dense().dense.backend();
        let mut component_pending = vec![];
        for (data, codeword) in prover_data.iter().zip(codewords.iter()) {
            let pending = match codeword {
                RoundCodeword::Device(codeword) => (
                    self.tcs_prover.compute_openings_at_indices_deferred(codeword, query_indices),
                    self.tcs_prover.prove_openings_at_indices_deferred(
                        &data.merkle_tree_tcs_data,
                        codeword,
                        query_indices,
                    ),
                    None,
                ),
                // Item O6: the windows evaluated from the coefficients, read like the host ones.
                #[cfg(target_os = "macos")]
                RoundCodeword::Coefficients { preprocessed, sizes } => {
                    let window_log = data.merkle_tree_tcs_data.0.truncated_levels();
                    let coefficients = if *preprocessed {
                        mles.preprocessed_virtual_tensor(self.log_height)
                    } else {
                        mles.main_virtual_tensor(self.log_height)
                    };
                    let queried = open_windows_from_coefficients(
                        metal_window_kernels().expect("the window kernels chose this arm"),
                        coefficients,
                        sizes[1],
                        window_log,
                        query_indices,
                        scope,
                    );
                    (
                        self.tcs_prover.compute_openings_at_indices_deferred(
                            &queried.leaves,
                            &queried.leaf_rows,
                        ),
                        self.tcs_prover.prove_openings_at_windows_deferred(
                            &data.merkle_tree_tcs_data,
                            &queried.leaves,
                            &queried.window_rows,
                            query_indices,
                        ),
                        // The evaluated windows stay alive until their launches are read back.
                        Some(queried),
                    )
                }
                RoundCodeword::Host(codeword) => {
                    let window_log = data.merkle_tree_tcs_data.0.truncated_levels();
                    let queried = codeword
                        .upload_windows(query_indices, window_log, scope)
                        .map_err(|e| BasefoldProverError::TcsCommitError(e.into()))?;
                    (
                        self.tcs_prover.compute_openings_at_indices_deferred(
                            &queried.leaves,
                            &queried.leaf_rows,
                        ),
                        self.tcs_prover.prove_openings_at_windows_deferred(
                            &data.merkle_tree_tcs_data,
                            &queried.leaves,
                            &queried.window_rows,
                            query_indices,
                        ),
                        // The uploaded windows stay alive until their launches are read back.
                        Some(queried),
                    )
                }
            };
            component_pending.push(pending);
        }

        let mut query_pending = vec![];
        let mut indices = query_indices.to_vec();
        for (leaves, data) in commit_phase_values.into_iter().zip_eq(commit_phase_data) {
            for index in indices.iter_mut() {
                *index >>= 1;
            }
            let values = self.tcs_prover.compute_openings_at_indices_deferred(&leaves, &indices);
            let proof =
                self.tcs_prover.prove_openings_at_indices_deferred(&data, &leaves, &indices);
            // The leaves and the tree stay alive until their launches are read back.
            query_pending.push((values, proof, leaves, data));
        }

        let mut component_polynomials_query_openings_and_proofs = vec![];
        for (values, proof, _queried) in component_pending {
            let proof = proof.map_err(BasefoldProverError::TcsCommitError)?;
            let values = DeviceTensor::from_raw(values).to_host().unwrap();
            let proof = self.tcs_prover.finish_openings(proof);
            component_polynomials_query_openings_and_proofs
                .push(MerkleTreeOpeningAndProof::<GC> { values, proof });
        }
        let mut query_phase_openings_and_proofs = vec![];
        for (values, proof, _leaves, _data) in query_pending {
            let proof = proof.map_err(BasefoldProverError::TcsCommitError)?;
            let values = DeviceTensor::from_raw(values).to_host().unwrap();
            let proof = self.tcs_prover.finish_openings(proof);
            query_phase_openings_and_proofs.push(MerkleTreeOpeningAndProof { values, proof });
        }
        Ok((component_polynomials_query_openings_and_proofs, query_phase_openings_and_proofs))
    }

    fn final_poly(&self, final_codeword: Tensor<GC::F, TaskScope>) -> GC::EF {
        let final_codeword_host = DeviceTensor::from_raw(final_codeword).to_host().unwrap();
        let final_codeword_transposed = final_codeword_host.transpose();
        GC::EF::from_base_slice(
            &final_codeword_transposed.storage.as_slice()
                [0..(<GC::EF as AbstractExtensionField<GC::F>>::D)],
        )
    }

    #[inline]
    pub fn prove_trusted_evaluations_basefold(
        &self,
        mut eval_point: Point<GC::EF>,
        evaluation_claims: Vec<GC::EF>,
        mles: &JaggedTraceMle<GC::F, TaskScope>,
        prover_data: Rounds<&CudaStackedPcsProverData<GC>>,
        challenger: &mut GC::Challenger,
    ) -> Result<BasefoldProof<GC>, BasefoldProverError<SingleLayerMerkleTreeProverError>>
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
    {
        let scope = mles.dense().dense.backend().clone();
        // The Metal backend's SP1_METAL_PROFILE stages of the PCS opening (docs/metal-port I5,
        // E-W1b-6): codeword encode, batch grind and batching here, then the commit phase and the
        // query phase below.
        #[cfg(target_os = "macos")]
        sp1_gpu_cudart::sys::metal_profile_stage("basefold_batch");
        // Sub-phase markers: attribute basefold_prove's per-shard peak (5090
        // 100K = +6.75 GiB delta) across {codeword_encode, batch,
        // commit_phase, query}. See sp1_gpu_cudart::vram_snapshot_mib doc.
        sp1_gpu_cudart::vram_reset_peak();
        let mut codewords: Vec<RoundCodeword> = Vec::new();
        let num_rounds = prover_data.len();
        for (round, data) in prover_data.iter().enumerate() {
            if let Some(ref codeword) = data.codeword_mle {
                codewords.push(RoundCodeword::Device(codeword.clone()));
            } else if let Some(ref codeword) = data.host_codeword {
                codewords.push(RoundCodeword::Host(codeword.clone()));
            } else {
                // Codeword was dropped: a main trace's (`drop_ldes`), or, in the first of two
                // rounds, the preprocessed traces' (kept without it by the shard prover's cache).
                let virtual_tensor = if round == 0 && num_rounds > 1 {
                    mles.preprocessed_virtual_tensor(self.log_height)
                } else {
                    mles.main_virtual_tensor(self.log_height)
                };
                // Metal arm (item O6): do not encode the round again; the opening evaluates only
                // the queries' windows from the coefficients (same field elements). CUDA, HIP and
                // SYCL keep upstream's re-encoding; `SP1_METAL_FRI_WINDOW_OPEN=0` restores it here.
                #[cfg(target_os = "macos")]
                if metal_window_kernels().is_some() {
                    let sizes = [
                        virtual_tensor.sizes()[0],
                        1 << (self.log_height as usize + self.config.log_blowup()),
                    ];
                    let preprocessed = round == 0 && num_rounds > 1;
                    codewords.push(RoundCodeword::Coefficients { preprocessed, sizes });
                    continue;
                }
                let mut dst = Tensor::<Felt, TaskScope>::with_sizes_in(
                    [
                        virtual_tensor.sizes()[0],
                        1 << (self.log_height as usize + self.config.log_blowup()),
                    ],
                    scope.clone(),
                );
                unsafe {
                    dst.assume_init();
                }

                let encoder = CudaDftKoalaBear::default();
                encode_batch(encoder, self.config.log_blowup as u32, virtual_tensor, &mut dst)
                    .unwrap();

                codewords.push(RoundCodeword::Device(Arc::new(dst)));
            }
        }

        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_prove:codeword_encode",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );

        let total_num_polynomials = codewords.iter().map(|c| c.sizes()[0]).sum::<usize>();
        let num_batching_variables = total_num_polynomials.next_power_of_two().ilog2();
        let codeword_size = codewords.first().expect("a committed round").sizes()[1];

        // Grind for batch randomness.
        let batch_grinding_witness =
            GrindingPowCudaProver::grind(challenger, BATCH_GRINDING_BITS, &scope);

        let batching_point = challenger.sample_point::<GC::EF>(num_batching_variables);
        let batching_coefficients = partial_lagrange_blocking(&batching_point);

        // Batch the mles and codewords.
        sp1_gpu_cudart::vram_reset_peak();
        let (mle_batch, codeword_batch, batched_eval_claim) = self.batch(
            &batching_coefficients,
            mles.dense(),
            total_num_polynomials,
            codeword_size,
            evaluation_claims,
        );
        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_prove:batch",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );
        // From this point on, run the BaseFold protocol on the random linear combination codeword,
        // the random linear combination multilinear, and the random linear combination of the
        // evaluation claims.
        let mut current_mle = mle_batch;
        let mut current_codeword = codeword_batch;
        // Initialize the vecs that go into a BaseFoldProof.
        let log_len = current_mle.num_variables();
        let mut univariate_messages: Vec<[GC::EF; 2]> = vec![];
        let mut fri_commitments = vec![];
        let mut commit_phase_data = vec![];
        let mut current_batched_eval_claim = batched_eval_claim;
        let mut commit_phase_values = vec![];

        assert_eq!(
            current_mle.num_variables(),
            eval_point.dimension() as u32,
            "eval point dimension mismatch"
        );

        challenger.observe(Felt::from_canonical_usize(eval_point.dimension()));
        sp1_gpu_cudart::vram_reset_peak();
        #[cfg(target_os = "macos")]
        sp1_gpu_cudart::sys::metal_profile_stage("basefold_commit_phase");
        // Metal arm (docs/metal-port/PLAN.md H3, item O2): a round's leaves and their Merkle
        // commitment do not depend on the round's message, so they are launched before the
        // message's value `g(.., 0)` is read back, and that one host wait covers the root's read
        // too (one wait per round instead of two). The transcript is unchanged: the challenger
        // still observes the message, then the commitment, then samples the folding parameter.
        // CUDA, HIP and SYCL keep upstream's order (read back, then commit).
        let early_commit = sp1_gpu_cudart::sys::BACKEND == "metal";
        for _ in 0..eval_point.dimension() {
            // Compute claims for `g(X_0, X_1, ..., X_{d-1}, 0)` and `g(X_0, X_1, ..., X_{d-1}, 1)`.
            let last_coord = eval_point.remove_last_coordinate();
            let zero_evals = {
                use sp1_gpu_cudart::DeviceMle;
                let device_mle = DeviceMle::from(current_mle.clone());
                device_mle.fixed_at_zero(&eval_point)
            };
            let mut committed = None;
            if early_commit {
                committed = Some(
                    self.commit_phase_leaves(&current_codeword)
                        .map_err(BasefoldProverError::CommitPhaseError)?,
                );
            }
            let zero_values = zero_evals.to_host_vec().unwrap();
            let zero_val = zero_values[0];
            let one_val = (current_batched_eval_claim - zero_val) / last_coord + zero_val;
            let uni_poly = [zero_val, one_val];
            univariate_messages.push(uni_poly);

            uni_poly.iter().for_each(|elem| challenger.observe_ext_element(*elem));

            // Perform a single round of the FRI commit phase, returning the commitment, folded
            // codeword, and folding parameter.
            let committed = match committed {
                Some(committed) => committed,
                None => self
                    .commit_phase_leaves(&current_codeword)
                    .map_err(BasefoldProverError::CommitPhaseError)?,
            };
            let (beta, folded_mle, folded_codeword, commitment, leaves, prover_data) = self
                .commit_phase_round(current_mle, current_codeword, committed, challenger)
                .map_err(BasefoldProverError::CommitPhaseError)?;

            fri_commitments.push(commitment);
            commit_phase_data.push(prover_data);
            commit_phase_values.push(leaves);

            current_mle = folded_mle;
            current_codeword = folded_codeword;
            current_batched_eval_claim = zero_val + beta * one_val;
        }

        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_prove:commit_phase",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );
        sp1_gpu_cudart::vram_reset_peak();

        #[cfg(target_os = "macos")]
        sp1_gpu_cudart::sys::metal_profile_stage("basefold_query");
        let final_poly = self.final_poly(current_codeword);
        challenger.observe_ext_element(final_poly);

        let fri_config = self.config;
        let pow_bits = fri_config.proof_of_work_bits;
        let pow_witness = GrindingPowCudaProver::grind(challenger, pow_bits, &scope);
        // FRI Query Phase.
        let query_indices: Vec<usize> = (0..fri_config.num_queries)
            .map(|_| challenger.sample_bits(log_len as usize + fri_config.log_blowup()))
            .collect();

        // Metal arm (docs/metal-port/PLAN.md H3, item O2): the query indices are fixed, so the
        // openings of every round are launched first and read back after them, in one host wait
        // (the rest find the stream idle) instead of two per round. Same values in the same order.
        // CUDA, HIP and SYCL keep upstream's round-by-round reads.
        if sp1_gpu_cudart::sys::BACKEND == "metal" {
            let (component_polynomials_query_openings_and_proofs, query_phase_openings_and_proofs) =
                self.query_openings_batched(
                    &prover_data,
                    &codewords,
                    commit_phase_values,
                    commit_phase_data,
                    &query_indices,
                    mles,
                )?;
            let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
            tracing::debug!(
                target: "sp1_gpu_vram",
                phase = "basefold_prove:query",
                current_mib = cur_mib,
                peak_mib = peak_mib,
                "phase peak"
            );
            return Ok(BasefoldProof {
                univariate_messages,
                fri_commitments,
                component_polynomials_query_openings_and_proofs,
                query_phase_openings_and_proofs,
                final_poly,
                pow_witness,
                batch_grinding_witness,
            });
        }

        // Open the original polynomials at the query indices.
        let mut component_polynomials_query_openings_and_proofs = vec![];
        for (data, codeword) in prover_data.iter().zip(codewords.iter()) {
            let (values, proof) = match codeword {
                RoundCodeword::Device(codeword) => (
                    self.tcs_prover.compute_openings_at_indices(codeword, &query_indices),
                    self.tcs_prover.prove_openings_at_indices(
                        &data.merkle_tree_tcs_data,
                        codeword,
                        &query_indices,
                    ),
                ),
                #[cfg(target_os = "macos")]
                RoundCodeword::Coefficients { preprocessed, sizes } => {
                    let window_log = data.merkle_tree_tcs_data.0.truncated_levels();
                    let coefficients = if *preprocessed {
                        mles.preprocessed_virtual_tensor(self.log_height)
                    } else {
                        mles.main_virtual_tensor(self.log_height)
                    };
                    let queried = open_windows_from_coefficients(
                        metal_window_kernels().expect("the window kernels chose this arm"),
                        coefficients,
                        sizes[1],
                        window_log,
                        &query_indices,
                        &scope,
                    );
                    (
                        self.tcs_prover
                            .compute_openings_at_indices(&queried.leaves, &queried.leaf_rows),
                        self.tcs_prover.prove_openings_at_windows(
                            &data.merkle_tree_tcs_data,
                            &queried.leaves,
                            &queried.window_rows,
                            &query_indices,
                        ),
                    )
                }
                RoundCodeword::Host(codeword) => {
                    let window_log = data.merkle_tree_tcs_data.0.truncated_levels();
                    let queried = codeword
                        .upload_windows(&query_indices, window_log, &scope)
                        .map_err(|e| BasefoldProverError::TcsCommitError(e.into()))?;
                    (
                        self.tcs_prover
                            .compute_openings_at_indices(&queried.leaves, &queried.leaf_rows),
                        self.tcs_prover.prove_openings_at_windows(
                            &data.merkle_tree_tcs_data,
                            &queried.leaves,
                            &queried.window_rows,
                            &query_indices,
                        ),
                    )
                }
            };
            let proof = proof.map_err(BasefoldProverError::TcsCommitError)?;
            let opening = MerkleTreeOpeningAndProof::<GC> { values, proof };
            component_polynomials_query_openings_and_proofs.push(opening);
        }

        // Provide openings for the FRI query phase.
        let mut query_phase_openings_and_proofs = vec![];
        let mut indices = query_indices;
        for (leaves, data) in commit_phase_values.into_iter().zip_eq(commit_phase_data) {
            for index in indices.iter_mut() {
                *index >>= 1;
            }
            let values = self.tcs_prover.compute_openings_at_indices(&leaves, &indices);

            let proof = self
                .tcs_prover
                .prove_openings_at_indices(&data, &leaves, &indices)
                .map_err(BasefoldProverError::TcsCommitError)?;
            let opening = MerkleTreeOpeningAndProof { values, proof };
            query_phase_openings_and_proofs.push(opening);
        }

        let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
        tracing::debug!(
            target: "sp1_gpu_vram",
            phase = "basefold_prove:query",
            current_mib = cur_mib,
            peak_mib = peak_mib,
            "phase peak"
        );

        Ok(BasefoldProof {
            univariate_messages,
            fri_commitments,
            component_polynomials_query_openings_and_proofs,
            query_phase_openings_and_proofs,
            final_poly,
            pow_witness,
            batch_grinding_witness,
        })
    }
}

/// The Metal FRI codeword-fold kernel (item O6), or `None` to keep upstream's re-encoding: always
/// `None` on CUDA, HIP and SYCL, and on Metal with `SP1_METAL_FRI_CODEWORD_FOLD=0` (read once).
#[cfg(target_os = "macos")]
fn metal_codeword_fold_kernel() -> Option<KernelPtr> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("SP1_METAL_FRI_CODEWORD_FOLD").as_deref() != Ok("0"));
    if on {
        sp1_gpu_cudart::sys::basefold::fri_fold_even_odd_kernel()
    } else {
        None
    }
}

/// p3's `fold_even_odd` of a FRI commit-phase round on the device (item O6, Metal): `leaves` is the
/// round's committed `[2D, h]` even/odd matrix (`transpose_even_odd` of a `[D, 2h]` codeword); the
/// result is the folded `[D, h]` codeword, `out[j] = (e_j + o_j) / 2 + (beta / 2) g^-bitrev(j)
/// (e_j - o_j)` with `g` of order `2h`.
#[cfg(target_os = "macos")]
fn fold_leaves_even_odd(
    kernel: KernelPtr,
    leaves: &Tensor<Felt, TaskScope>,
    beta: Ext,
    scope: &TaskScope,
) -> Tensor<Felt, TaskScope> {
    let d = <Ext as AbstractExtensionField<Felt>>::D;
    assert_eq!(leaves.sizes()[0], 2 * d, "FRI leaves are [2D, h]");
    let height = leaves.sizes()[1];
    assert!(height.is_power_of_two(), "FRI codeword height is a power of two");
    let log_height = height.ilog2();
    let one_half = slop_algebra::Field::inverse(&Felt::two());
    let half_beta = beta * one_half;
    let g_inv = slop_algebra::Field::inverse(&Felt::two_adic_generator(log_height as usize + 1));
    // Fully overwritten by the kernel.
    let mut folded = Tensor::<Felt, TaskScope>::with_sizes_in([d, height], scope.clone());
    let block_dim = 256;
    let grid_dim = height.div_ceil(block_dim);
    unsafe {
        let args = args!(
            leaves.as_ptr(),
            folded.as_mut_ptr(),
            half_beta,
            one_half,
            g_inv,
            log_height,
            height
        );
        folded.assume_init();
        scope.launch_kernel(kernel, grid_dim, block_dim, &args, 0).unwrap();
    }
    folded
}

/// The Metal query-window kernels (item O6, fix round 1), or `None` to encode dropped codewords
/// again at the opening as upstream does: always `None` on CUDA, HIP and SYCL, and on Metal with
/// `SP1_METAL_FRI_WINDOW_OPEN=0` (read once).
#[cfg(target_os = "macos")]
fn metal_window_kernels() -> Option<(KernelPtr, KernelPtr, KernelPtr)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("SP1_METAL_FRI_WINDOW_OPEN").as_deref() != Ok("0"));
    if on {
        sp1_gpu_cudart::sys::basefold::fri_window_kernels()
    } else {
        None
    }
}

/// Slots per group in `fri_window_partial` (the kernel's eight named sums).
#[cfg(target_os = "macos")]
const WINDOW_GROUP: usize = 8;

/// log2 of the number of coefficient blocks `fri_window_partial` folds into a window's node
/// (`p mod (X^(N/4) - beta)`), when a node is at least one window long; else no folding.
#[cfg(target_os = "macos")]
const WINDOW_LOG_FOLD: usize = 2;

/// The leaves an opening reads from a dropped codeword, evaluated on the device from the round's
/// coefficients `coefficients` (`[cols, N]`, the columns' coefficients) instead of encoding the
/// whole codeword (`[cols, codeword_len]`, bit-reversed evaluations on the order-`codeword_len`
/// subgroup) again. The result has the layout of [`HostCodeword::upload_windows`]: each distinct
/// aligned window of `1 << window_log` leaves once, in increasing order.
///
/// Window `s` (leaves `s W .. s W + W`) is the coset `c <w_W>` with `c = w^bitrev(s)` (over the
/// `log2(codeword_len) - window_log` high bits), leaf `s W + t` at `c w_W^bitrev(t)`; see
/// `metal/kernels/basefold.metal` for the kernels.
#[cfg(target_os = "macos")]
fn open_windows_from_coefficients(
    kernels: (KernelPtr, KernelPtr, KernelPtr),
    coefficients: slop_tensor::TensorView<'_, Felt, TaskScope>,
    codeword_len: usize,
    window_log: usize,
    indices: &[usize],
    scope: &TaskScope,
) -> crate::QueriedLeaves {
    open_windows_with_fold(
        kernels,
        coefficients,
        codeword_len,
        window_log,
        WINDOW_LOG_FOLD,
        indices,
        scope,
    )
}

/// [`open_windows_from_coefficients`] with `2^log_fold` coefficient blocks per node (reduced
/// while a node would be shorter than a window).
#[cfg(target_os = "macos")]
fn open_windows_with_fold(
    kernels: (KernelPtr, KernelPtr, KernelPtr),
    coefficients: slop_tensor::TensorView<'_, Felt, TaskScope>,
    codeword_len: usize,
    window_log: usize,
    log_fold: usize,
    indices: &[usize],
    scope: &TaskScope,
) -> crate::QueriedLeaves {
    let (powers_kernel, partial_kernel, eval_kernel) = kernels;
    let cols = coefficients.sizes()[0];
    let height = coefficients.sizes()[1];
    assert!(height.is_power_of_two() && codeword_len.is_power_of_two() && codeword_len >= height);
    let window = 1usize << window_log;
    assert!(window <= height, "a window is at most a column's height");
    let log_len = codeword_len.ilog2() as usize;
    let log_fold = log_fold.min(height.ilog2() as usize - window_log);
    let node_log = height.ilog2() as usize - log_fold;

    // The distinct windows, in increasing order (as `HostCodeword::upload_windows`).
    let mut starts = indices.iter().map(|&i| i >> window_log).collect::<Vec<_>>();
    starts.sort_unstable();
    starts.dedup();
    let num_windows = starts.len();
    let window_rows = indices
        .iter()
        .map(|&i| starts.binary_search(&(i >> window_log)).unwrap() << window_log)
        .collect::<Vec<_>>();
    let leaf_rows = indices
        .iter()
        .zip(&window_rows)
        .map(|(&i, &row)| row + (i & (window - 1)))
        .collect::<Vec<_>>();

    // c_k = w^bitrev(s_k), C_k = c_k^W and the node beta_k = c_k^L (L = N / F).
    let omega = Felt::two_adic_generator(log_len);
    let high_bits = log_len - window_log;
    let cosets = starts
        .iter()
        .map(|&s| {
            let rev = if high_bits == 0 {
                0
            } else {
                s.reverse_bits() >> (usize::BITS as usize - high_bits)
            };
            omega.exp_u64(rev as u64)
        })
        .collect::<Vec<_>>();
    // Group the windows by node, in order of first appearance, 8 slots per group.
    let mut nodes: Vec<(Felt, Vec<usize>)> = Vec::new();
    for (k, c) in cosets.iter().enumerate() {
        let beta = c.exp_power_of_2(node_log);
        match nodes.iter_mut().find(|(b, _)| *b == beta) {
            Some((_, ks)) => ks.push(k),
            None => nodes.push((beta, vec![k])),
        }
    }
    let fold = 1usize << log_fold;
    let mut slots: Vec<u32> = Vec::new();
    let mut betas: Vec<Felt> = Vec::new();
    for (beta, ks) in &nodes {
        for group in ks.chunks(WINDOW_GROUP) {
            slots.extend(group.iter().map(|&k| k as u32));
            slots.resize(slots.len().next_multiple_of(WINDOW_GROUP), u32::MAX);
            betas.extend(beta.powers().take(fold));
        }
    }
    let nslots = slots.len();
    let groups = nslots / WINDOW_GROUP;
    let slot_value = |values: &[Felt], s: u32| {
        if s == u32::MAX {
            Felt::zero()
        } else {
            values[s as usize]
        }
    };
    let bases_by_window = cosets.iter().map(|c| c.exp_power_of_2(window_log)).collect::<Vec<_>>();
    // One upload: per slot the coset and the base, the nodes' powers and the W powers of w_W
    // (the slots' windows go in a second buffer).
    let mut host = slots.iter().map(|&s| slot_value(&cosets, s)).collect::<Vec<_>>();
    host.extend(slots.iter().map(|&s| slot_value(&bases_by_window, s)));
    host.extend_from_slice(&betas);
    host.extend(Felt::two_adic_generator(window_log).powers().take(window));
    let mut points = Buffer::<Felt, TaskScope>::with_capacity_in(host.len(), scope.clone());
    points.extend_from_host_slice(&host).unwrap();
    let mut slot_buffer = Buffer::<u32, TaskScope>::with_capacity_in(nslots, scope.clone());
    slot_buffer.extend_from_host_slice(&slots).unwrap();
    let cosets_ptr = points.as_ptr();
    // SAFETY: offsets within the buffer of `2 nslots + F groups + W` elements.
    let (bases_ptr, betas_ptr, twiddles_ptr) = unsafe {
        (
            points.as_ptr().add(nslots),
            points.as_ptr().add(2 * nslots),
            points.as_ptr().add(2 * nslots + betas.len()),
        )
    };

    let num_powers = (height >> log_fold) >> window_log;
    let lanes = cols << window_log;
    // Split the sum over j so that the partial-sum launch has about 2^19 threads, into at most 4
    // chunks (the evaluation sums them for every leaf) of at least 64 terms.
    let target_threads = 1usize << 19;
    let max_chunks = (num_powers / 64).clamp(1, 4);
    let num_chunks = (target_threads / (lanes * groups).max(1)).clamp(1, max_chunks);
    let chunk_len = num_powers.div_ceil(num_chunks);
    let num_chunks = num_powers.div_ceil(chunk_len);

    // All fully overwritten by the kernels (every window has one slot).
    let mut powers = Tensor::<Felt, TaskScope>::with_sizes_in([num_powers, nslots], scope.clone());
    let mut partial = Tensor::<Felt, TaskScope>::with_sizes_in(
        [num_chunks * num_windows * cols, window],
        scope.clone(),
    );
    let rows = num_windows << window_log;
    let mut leaves = Tensor::<Felt, TaskScope>::with_sizes_in([cols, rows], scope.clone());
    let block_dim = 256usize;
    unsafe {
        powers.assume_init();
        partial.assume_init();
        leaves.assume_init();

        let nslots_u32 = nslots as u32;
        let args = args!(bases_ptr, powers.as_mut_ptr(), nslots_u32, num_powers);
        let grid = (num_powers * nslots).div_ceil(block_dim);
        scope.launch_kernel(powers_kernel, grid, block_dim, &args, 0).unwrap();

        let (log_window, log_fold_u32, cols_u32) =
            (window_log as u32, log_fold as u32, cols as u32);
        let qpad_u32 = num_windows as u32;
        let args = args!(
            coefficients.as_ptr(),
            powers.as_ptr(),
            cosets_ptr,
            slot_buffer.as_ptr(),
            betas_ptr,
            partial.as_mut_ptr(),
            height,
            chunk_len,
            log_window,
            log_fold_u32,
            cols_u32,
            nslots_u32,
            qpad_u32
        );
        let grid = (lanes.div_ceil(block_dim), groups, num_chunks);
        scope.launch_kernel(partial_kernel, grid, block_dim, &args, 0).unwrap();

        let (num_windows_u32, num_chunks_u32) = (num_windows as u32, num_chunks as u32);
        let args = args!(
            partial.as_ptr(),
            twiddles_ptr,
            leaves.as_mut_ptr(),
            log_window,
            cols_u32,
            qpad_u32,
            num_windows_u32,
            num_chunks_u32
        );
        let grid = (rows * cols).div_ceil(block_dim);
        scope.launch_kernel(eval_kernel, grid, block_dim, &args, 0).unwrap();
    }
    crate::QueriedLeaves { leaves, window_rows, leaf_rows }
}

unsafe impl MleBatchKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn batch_mle_kernel() -> KernelPtr {
        unsafe { batch_koala_bear_base_ext_kernel() }
    }
}

unsafe impl RsCodeWordBatchKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn batch_rs_codeword_kernel() -> KernelPtr {
        unsafe { batch_koala_bear_base_ext_kernel_flattened() }
    }
}

unsafe impl RsCodeWordTransposeKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn transpose_even_odd_kernel() -> KernelPtr {
        unsafe { transpose_even_odd_koala_bear_base_ext_kernel() }
    }
}

unsafe impl MleFlattenKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn flatten_to_base_kernel() -> KernelPtr {
        unsafe { flatten_to_base_koala_bear_base_ext_kernel() }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use slop_alloc::{CpuBackend, ToHost};
    use slop_basefold::BasefoldVerifier;
    use slop_basefold_prover::BasefoldProver;
    use slop_commit::Message;
    use slop_futures::queue::WorkerQueue;
    use slop_merkle_tree::Poseidon2KoalaBear16Prover;
    use slop_multilinear::{Evaluations, Mle, MleEval};
    use slop_stacked::interleave_multilinears_with_fixed_rate;
    use sp1_gpu_cudart::{run_sync_in_place, PinnedBuffer};
    use sp1_gpu_merkle_tree::{CudaTcsProver, Poseidon2SP1Field16CudaProver};
    use sp1_gpu_tracegen::CudaTraceGenerator;
    use sp1_hypercube::prover::{ProverSemaphore, TraceGenerator};

    use sp1_core_machine::io::SP1Stdin;
    use sp1_gpu_jagged_tracegen::test_utils::tracegen_setup::{
        self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT,
    };
    use sp1_gpu_jagged_tracegen::{full_tracegen, CORE_MAX_TRACE_SIZE};
    use sp1_gpu_utils::{Ext, Felt, TestGC};
    use sp1_primitives::fri_params::core_fri_config;
    use sp1_primitives::SP1GlobalContext;

    use super::*;

    #[test]
    fn test_basefold() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (machine, record, program) =
            rt.block_on(tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()));

        run_sync_in_place(|scope| {
            let verifier = BasefoldVerifier::<SP1GlobalContext>::new(core_fri_config(), 2);
            let old_prover =
                BasefoldProver::<SP1GlobalContext, Poseidon2KoalaBear16Prover>::new(&verifier);

            let new_cuda_prover = FriCudaProver::<TestGC, _, Felt>::new(
                Poseidon2SP1Field16CudaProver::new(&scope),
                verifier.fri_config,
                LOG_STACKING_HEIGHT,
            );

            // Generate traces using the host tracegen.
            let semaphore = ProverSemaphore::new(1);
            let trace_generator = CudaTraceGenerator::new_in(machine.clone(), scope.clone());
            let old_traces = rt.block_on(trace_generator.generate_traces(
                program.clone(),
                record.clone(),
                CORE_MAX_LOG_ROW_COUNT as usize,
                semaphore.clone(),
            ));

            let preprocessed_traces = old_traces.preprocessed_traces.clone();

            let message = preprocessed_traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let host_message: Message<_> = message
                .clone()
                .into_iter()
                .map(|mle| {
                    let mle = Arc::unwrap_or_clone(mle);
                    let guts = mle.into_guts();
                    let device_mle = sp1_gpu_cudart::DeviceMle::from(guts);
                    device_mle.to_host().unwrap()
                })
                .collect();

            let interleaved_message =
                interleave_multilinears_with_fixed_rate(32, host_message, LOG_STACKING_HEIGHT);

            let interleaved_message =
                interleaved_message.into_iter().map(|x| x.as_ref().clone()).collect::<Message<_>>();

            let (old_preprocessed_commitment, old_preprocessed_prover_data) =
                old_prover.commit_mles(interleaved_message.clone()).unwrap();

            let new_semaphore = ProverSemaphore::new(1);
            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = rt.block_on(queue.pop()).unwrap();
            let (_, new_traces, _, _) = rt.block_on(full_tracegen(
                &machine,
                program,
                Arc::new(record),
                &buffer,
                CORE_MAX_TRACE_SIZE as usize,
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT,
                &scope,
                new_semaphore,
                false,
            ));

            let (new_preprocessed_commit, new_preprocessed_prover_data) =
                new_cuda_prover.encode_and_commit(true, false, &new_traces).unwrap();

            assert_eq!(new_preprocessed_commit, old_preprocessed_commitment);

            let (new_main_commit, new_main_prover_data) =
                new_cuda_prover.encode_and_commit(false, false, &new_traces).unwrap();
            let message = old_traces
                .main_trace_data
                .traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let mut host_message = Vec::new();
            for mle in message.into_iter() {
                let mle = Arc::unwrap_or_clone(mle);
                let guts = mle.into_guts();
                let device_mle = sp1_gpu_cudart::DeviceMle::from(guts);
                let mle_host = device_mle.to_host().unwrap();
                host_message.push(mle_host);
            }

            let host_message = host_message.into_iter().collect::<Message<Mle<Felt, CpuBackend>>>();

            let interleaved_message_2 =
                interleave_multilinears_with_fixed_rate(32, host_message, LOG_STACKING_HEIGHT);

            let (old_main_commitment, old_main_prover_data) =
                old_prover.commit_mles(interleaved_message_2.clone()).unwrap();

            assert_eq!(new_main_commit, old_main_commitment);

            let mut rng = rand::thread_rng();

            let eval_point_host = Point::<Ext>::rand(&mut rng, LOG_STACKING_HEIGHT);

            let evaluation_claims_1: Vec<_> = interleaved_message
                .clone()
                .into_iter()
                .map(|mle| mle.eval_at(&eval_point_host))
                .collect();

            let evaluation_claims_1 = Evaluations { round_evaluations: evaluation_claims_1 };

            let evaluation_claims_2: Vec<_> = interleaved_message_2
                .clone()
                .into_iter()
                .map(|mle| mle.eval_at(&eval_point_host))
                .collect();

            let host_evaluation_claims_1: Vec<MleEval<Ext, CpuBackend>> = evaluation_claims_1
                .round_evaluations
                .iter()
                .map(|mle| mle.to_host().unwrap())
                .collect();

            let host_evaluation_claims_2: Vec<MleEval<Ext, CpuBackend>> =
                evaluation_claims_2.iter().map(|mle| mle.to_host().unwrap()).collect();

            let flattened_evaluation_claims = vec![
                MleEval::new(
                    host_evaluation_claims_1
                        .into_iter()
                        .flat_map(|x: MleEval<Ext, CpuBackend>| x.evaluations().storage.to_vec())
                        .collect(),
                ),
                MleEval::new(
                    host_evaluation_claims_2
                        .into_iter()
                        .flat_map(|x: MleEval<Ext, CpuBackend>| x.evaluations().storage.to_vec())
                        .collect(),
                ),
            ];

            let evaluation_claims_2 = Evaluations { round_evaluations: evaluation_claims_2 };

            let mut challenger = SP1GlobalContext::default_challenger();

            scope.synchronize_blocking().unwrap();
            let now = std::time::Instant::now();

            let basefold_proof = old_prover
                .prove_trusted_mle_evaluations(
                    eval_point_host.clone(),
                    vec![interleaved_message, interleaved_message_2].into_iter().collect(),
                    vec![evaluation_claims_1.clone(), evaluation_claims_2.clone()]
                        .into_iter()
                        .collect(),
                    vec![old_preprocessed_prover_data, old_main_prover_data].into_iter().collect(),
                    &mut challenger,
                )
                .unwrap();

            scope.synchronize_blocking().unwrap();
            tracing::info!("Old proof time: {:?}", now.elapsed());

            let mut challenger = SP1GlobalContext::default_challenger();

            let flat_evaluation_claims: Vec<Ext> = evaluation_claims_1
                .round_evaluations
                .iter()
                .chain(evaluation_claims_2.round_evaluations.iter())
                .flat_map(|mle_eval| mle_eval.iter().copied())
                .collect();

            scope.synchronize_blocking().unwrap();

            let now = std::time::Instant::now();

            let new_basefold_proof = new_cuda_prover
                .prove_trusted_evaluations_basefold(
                    eval_point_host.clone(),
                    flat_evaluation_claims,
                    &new_traces,
                    [&new_preprocessed_prover_data, &new_main_prover_data].into_iter().collect(),
                    &mut challenger,
                )
                .unwrap();

            scope.synchronize_blocking().unwrap();
            tracing::info!("New proof time: {:?}", now.elapsed());

            // Because the batch grinding is non-deterministic between CPU and GPU, the
            // grinding witnesses may differ, causing all subsequent proof values (batching
            // point, univariate messages, etc.) to diverge. Instead of comparing proof
            // components directly, we verify both proofs independently.

            verifier
                .verify_mle_evaluations(
                    &[old_preprocessed_commitment, old_main_commitment],
                    eval_point_host.clone(),
                    &flattened_evaluation_claims,
                    &basefold_proof,
                    &mut SP1GlobalContext::default_challenger(),
                )
                .unwrap();

            verifier
                .verify_mle_evaluations(
                    &[new_preprocessed_commit, new_main_commit],
                    eval_point_host,
                    &flattened_evaluation_claims,
                    &new_basefold_proof,
                    &mut SP1GlobalContext::default_challenger(),
                )
                .unwrap();
        })
        .unwrap();
    }

    /// The query windows evaluated from the coefficients (item O6, Metal) equal the windows of the
    /// codeword `encode_batch` computes, for truncated (W = 256) and untruncated (W = 1) trees,
    /// several blowups, one or many chunks of the sum, and repeated or shared windows.
    #[cfg(target_os = "macos")]
    #[test]
    fn window_openings_match_encoding() {
        use rand::{Rng, SeedableRng};
        if sp1_gpu_cudart::sys::basefold::fri_window_kernels().is_none() {
            // Metal arm (docs/metal-port/PLAN.md H3, item O6): only a non-Metal build may skip.
            assert_ne!(sp1_gpu_cudart::sys::BACKEND, "metal", "the Metal build has the kernels");
            return;
        }
        let cases: [(usize, usize, usize, usize, usize); 8] = [
            // (cols, log height, log blowup, window log, queries)
            (3, 10, 2, 8, 124),
            (1, 8, 2, 8, 30),
            (5, 13, 2, 8, 124),
            (4, 16, 2, 8, 124),
            (2, 12, 3, 8, 94),
            (2, 6, 1, 0, 40),
            (7, 12, 2, 0, 124),
            (40, 14, 2, 8, 124),
        ];
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x06);
        run_sync_in_place(|scope| {
            for (cols, log_h, log_blowup, window_log, num_queries) in cases {
                let height = 1usize << log_h;
                let len = height << log_blowup;
                let host: Vec<Felt> = (0..cols * height).map(|_| rng.gen::<Felt>()).collect();
                let mut buffer =
                    Buffer::<Felt, TaskScope>::with_capacity_in(host.len(), scope.clone());
                buffer.extend_from_host_slice(&host).unwrap();
                let coefficients = Tensor::from(buffer).reshape([cols, height]);
                let mut codeword =
                    Tensor::<Felt, TaskScope>::with_sizes_in([cols, len], scope.clone());
                encode_batch(
                    CudaDftKoalaBear::default(),
                    log_blowup as u32,
                    coefficients.as_view(),
                    &mut codeword,
                )
                .unwrap();
                let codeword = DeviceTensor::from_raw(codeword).to_host().unwrap();
                // Random queries, plus a repeated index and two in one window.
                let mut indices: Vec<usize> =
                    (0..num_queries - 3).map(|_| rng.gen_range(0..len)).collect();
                indices.push(indices[0]);
                indices.push(len - 1);
                indices.push((len - 1) & !((1 << window_log) - 1));
                for log_fold in 0..=3 {
                    let queried = open_windows_with_fold(
                        sp1_gpu_cudart::sys::basefold::fri_window_kernels().unwrap(),
                        coefficients.as_view(),
                        len,
                        window_log,
                        log_fold,
                        &indices,
                        &scope,
                    );
                    let rows = queried.leaves.sizes()[1];
                    let leaves = DeviceTensor::from_raw(queried.leaves).to_host().unwrap();
                    let (leaves, codeword) = (leaves.as_slice(), codeword.as_slice());
                    let window = 1usize << window_log;
                    for (q, &i) in indices.iter().enumerate() {
                        let start = (i >> window_log) << window_log;
                        assert_eq!(queried.leaf_rows[q], queried.window_rows[q] + (i - start));
                        for c in 0..cols {
                            for t in 0..window {
                                assert_eq!(
                                    leaves[c * rows + queried.window_rows[q] + t],
                                    codeword[c * len + start + t],
                                    "cols {cols} log_h {log_h} blowup {log_blowup} w {window_log} \
                                 fold {log_fold}: query {q} index {i} col {c} t {t}"
                                );
                            }
                        }
                    }
                }
            }
        })
        .unwrap();
    }

    /// Timing of the query-window evaluation against encoding the round again, at the size of a
    /// 2^28 core round (128 columns of 2^21, blowup 4, 124 queries, W = 256); `O6_WIN_COLS`
    /// overrides the column count. Run under exclusive gpu-run.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "O6 timing; run under exclusive gpu-run"]
    fn window_openings_timing() {
        use rand::{Rng, SeedableRng};
        let cols: usize =
            std::env::var("O6_WIN_COLS").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
        let (log_h, log_blowup, window_log, num_queries) = (21usize, 2usize, 8usize, 124usize);
        let height = 1usize << log_h;
        let len = height << log_blowup;
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x0606);
        run_sync_in_place(|scope| {
            let host: Vec<Felt> = (0..cols * height).map(|_| rng.gen::<Felt>()).collect();
            let mut buffer = Buffer::<Felt, TaskScope>::with_capacity_in(host.len(), scope.clone());
            buffer.extend_from_host_slice(&host).unwrap();
            let coefficients = Tensor::from(buffer).reshape([cols, height]);
            for rep in 0..6 {
                let indices: Vec<usize> = (0..num_queries).map(|_| rng.gen_range(0..len)).collect();
                let mut fold_ms = vec![];
                for log_fold in [0usize, 2, 3] {
                    scope.synchronize_blocking().unwrap();
                    let t0 = std::time::Instant::now();
                    let queried = open_windows_with_fold(
                        sp1_gpu_cudart::sys::basefold::fri_window_kernels().unwrap(),
                        coefficients.as_view(),
                        len,
                        window_log,
                        log_fold,
                        &indices,
                        &scope,
                    );
                    scope.synchronize_blocking().unwrap();
                    fold_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                    drop(queried);
                }
                let windows_ms = format!("{fold_ms:.2?} (fold 0, 2, 3)");

                let t0 = std::time::Instant::now();
                let mut codeword =
                    Tensor::<Felt, TaskScope>::with_sizes_in([cols, len], scope.clone());
                encode_batch(
                    CudaDftKoalaBear::default(),
                    log_blowup as u32,
                    coefficients.as_view(),
                    &mut codeword,
                )
                .unwrap();
                scope.synchronize_blocking().unwrap();
                let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
                drop(codeword);
                eprintln!(
                    "O6 window timing cols {cols} rep {rep}: windows {windows_ms} ms, \
                     encode {encode_ms:.2} ms"
                );
            }
        })
        .unwrap();
    }
}
