#![allow(unused)]

//! FFI bindings for the Go code. The functions exported in this module are safe to call from Rust.
//! All C strings and other C memory should be freed in Rust, including C Strings returned by Go.
//! Although we cast to *mut c_char because the Go signatures can't be immutable, the Go functions
//! should not modify the strings.

use crate::{Groth16Bn254Proof, PlonkBn254Proof};
use std::ffi::{c_char, CStr, CString};

#[allow(warnings, clippy::all)]
mod bind {
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}
use bind::*;

/// Registers the host's GPU entry points for the Groth16 prover (see `go/sp1/groth16_gpu.go`), as
/// C function pointers: `compute_h` for gnark's quotient polynomial, `msm_g1` and `msm_g2` for its
/// multi-scalar multiplications. Zeros unregister them; the prover then runs on the CPU, as it does
/// when `SP1_GROTH16_GPU=0`. `gpu_total_memory` is the GPU's total memory in bytes (0 if unknown),
/// which picks where the G2 MSM runs by default.
pub fn set_groth16_gpu_hooks(
    compute_h: usize,
    msm_g1: usize,
    msm_g2: usize,
    gpu_total_memory: u64,
) {
    GROTH16_GPU_HOOKS.store(compute_h != 0, std::sync::atomic::Ordering::Relaxed);
    unsafe { SetGroth16GpuHooks(compute_h as _, msm_g1 as _, msm_g2 as _, gpu_total_memory as _) }
}

static GROTH16_GPU_HOOKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records whether the GPU registered above runs the Groth16 prover's G2 MSM faster than the CPU
/// does alongside the G1 MSMs, in place of the default choice (by the GPU's memory and the host's
/// CPU count). `SP1_GROTH16_G2_ON_CPU` still overrides it.
pub fn set_groth16_g2_msm_on_gpu(on_gpu: bool) {
    unsafe { SetGroth16G2MsmOnGpu(on_gpu as _) }
}

/// Whether this process registered GPU entry points for the Groth16 prover. They exist only in this
/// process, so `prove_isolated` then proves here rather than in a CPU helper.
pub fn groth16_gpu_hooks_registered() -> bool {
    GROTH16_GPU_HOOKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Registers the host's wait for a GPU setup it runs on another thread while gnark reads the
/// circuit (`wait`: a C function pointer, `extern "C" fn()`, that returns once
/// [`set_groth16_gpu_hooks`] has registered the hooks or will not; 0 unregisters it). The Metal
/// Groth16 helper's prover waits on it before it decides whether it proves on the GPU; elsewhere
/// it is not used.
pub fn set_groth16_gpu_setup_wait(wait: usize) {
    unsafe { SetGroth16GpuSetupWait(wait as _) }
}

/// Registers the host's GPU R1CS solver for the Groth16 prover above (sp1-gpu's
/// `sp1_r1cs_solver_create`, `_solve` and `_destroy`, as C function pointers), which then solves
/// the circuit on the GPU where [`set_groth16_r1cs_prep_dir`] names its data. Zeros unregister it.
pub fn set_groth16_gpu_r1cs_solver(create: usize, solve: usize, destroy: usize) {
    GROTH16_GPU_R1CS_SOLVER.store(create != 0, std::sync::atomic::Ordering::Relaxed);
    unsafe { SetGroth16GpuR1csSolver(create as _, solve as _, destroy as _) }
}

static GROTH16_GPU_R1CS_SOLVER: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether this process registered a GPU R1CS solver for the Groth16 prover.
pub fn groth16_gpu_r1cs_solver_registered() -> bool {
    GROTH16_GPU_R1CS_SOLVER.load(std::sync::atomic::Ordering::Relaxed)
}

/// Destroys the GPU R1CS solver the Groth16 prover keeps between proofs (with its circuit data, ~5
/// GB of device memory), if any. The next proof creates it again.
pub fn release_groth16_gpu_r1cs_solver() {
    unsafe { ReleaseGroth16GpuR1csSolver() }
}

/// Names the GPU R1CS solver's circuit data (`r1cs_solve_plan prep-circuit-prod`'s output) for the
/// Groth16 proofs in this process of the circuit in `data_dir` (as passed to
/// [`prove_groth16_bn254`]); `None` has gnark solve them on the CPU.
pub fn set_groth16_r1cs_prep_dir(data_dir: &str, dir: Option<&str>) {
    let data_dir = CString::new(data_dir).expect("CString::new failed");
    let dir = CString::new(dir.unwrap_or("")).expect("CString::new failed");
    unsafe { SetGroth16R1csPrepDir(data_dir.as_ptr() as *mut c_char, dir.as_ptr() as *mut c_char) }
}

/// Names a copy of the Groth16 R1CS in `data_dir` without its debug information (see
/// [`export_groth16_stripped_r1cs`]), which [`prove_groth16_bn254`] then reads instead of the full
/// one; `None` for none.
pub fn set_groth16_stripped_r1cs(data_dir: &str, path: Option<&str>) {
    let data_dir = CString::new(data_dir).expect("CString::new failed");
    let path = CString::new(path.unwrap_or("")).expect("CString::new failed");
    unsafe {
        SetGroth16StrippedR1cs(data_dir.as_ptr() as *mut c_char, path.as_ptr() as *mut c_char)
    }
}

enum ProofSystem {
    Plonk,
    Groth16,
}

enum ProofResult {
    Plonk(*mut C_PlonkBn254Proof),
    Groth16(*mut C_Groth16Bn254Proof),
}

impl ProofSystem {
    fn build_fn(&self) -> unsafe extern "C" fn(*mut c_char) {
        match self {
            ProofSystem::Plonk => bind::BuildPlonkBn254,
            ProofSystem::Groth16 => bind::BuildGroth16Bn254,
        }
    }

    fn prove_fn(&self) -> ProveFunction {
        match self {
            ProofSystem::Plonk => ProveFunction::Plonk(bind::ProvePlonkBn254),
            ProofSystem::Groth16 => ProveFunction::Groth16(bind::ProveGroth16Bn254),
        }
    }

    fn verify_fn(
        &self,
    ) -> unsafe extern "C" fn(
        *mut c_char,
        *mut c_char,
        *mut c_char,
        *mut c_char,
        *mut c_char,
        *mut c_char,
        *mut c_char,
    ) -> *mut c_char {
        match self {
            ProofSystem::Plonk => bind::VerifyPlonkBn254,
            ProofSystem::Groth16 => bind::VerifyGroth16Bn254,
        }
    }

    fn test_fn(&self) -> unsafe extern "C" fn(*mut c_char, *mut c_char) -> *mut c_char {
        match self {
            ProofSystem::Plonk => bind::TestPlonkBn254,
            ProofSystem::Groth16 => bind::TestGroth16Bn254,
        }
    }
}

enum ProveFunction {
    Plonk(unsafe extern "C" fn(*mut c_char, *mut c_char) -> *mut C_PlonkBn254Proof),
    Groth16(unsafe extern "C" fn(*mut c_char, *mut c_char) -> *mut C_Groth16Bn254Proof),
}

fn build(system: ProofSystem, data_dir: &str) {
    let data_dir = CString::new(data_dir).expect("CString::new failed");
    unsafe {
        (system.build_fn())(data_dir.as_ptr() as *mut c_char);
    }
}

fn prove(system: ProofSystem, data_dir: &str, witness_path: &str) -> ProofResult {
    let data_dir = CString::new(data_dir).expect("CString::new failed");
    let witness_path = CString::new(witness_path).expect("CString::new failed");

    unsafe {
        match system.prove_fn() {
            ProveFunction::Plonk(func) => {
                let proof =
                    func(data_dir.as_ptr() as *mut c_char, witness_path.as_ptr() as *mut c_char);
                ProofResult::Plonk(proof)
            }
            ProveFunction::Groth16(func) => {
                let proof =
                    func(data_dir.as_ptr() as *mut c_char, witness_path.as_ptr() as *mut c_char);
                ProofResult::Groth16(proof)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify(
    system: ProofSystem,
    data_dir: &str,
    proof: &str,
    vkey_hash: &str,
    committed_values_digest: &str,
    exit_code: &str,
    vk_root: &str,
    proof_nonce: &str,
) -> Result<(), String> {
    let data_dir = CString::new(data_dir).expect("CString::new failed");
    let proof = CString::new(proof).expect("CString::new failed");
    let vkey_hash = CString::new(vkey_hash).expect("CString::new failed");
    let committed_values_digest =
        CString::new(committed_values_digest).expect("CString::new failed");
    let exit_code = CString::new(exit_code).expect("CString::new failed");
    let proof_nonce = CString::new(proof_nonce).expect("CString::new failed");
    let vk_root = CString::new(vk_root).expect("CString::new failed");

    let err_ptr = unsafe {
        (system.verify_fn())(
            data_dir.as_ptr() as *mut c_char,
            proof.as_ptr() as *mut c_char,
            vkey_hash.as_ptr() as *mut c_char,
            committed_values_digest.as_ptr() as *mut c_char,
            exit_code.as_ptr() as *mut c_char,
            vk_root.as_ptr() as *mut c_char,
            proof_nonce.as_ptr() as *mut c_char,
        )
    };
    if err_ptr.is_null() {
        Ok(())
    } else {
        unsafe {
            // Safety: The error message is returned from the go code and is guaranteed to be valid.
            Err(ptr_to_string_freed(err_ptr))
        }
    }
}

fn test(system: ProofSystem, witness_json: &str, constraints_json: &str) {
    unsafe {
        let witness_json = CString::new(witness_json).expect("CString::new failed");
        let constraints_json = CString::new(constraints_json).expect("CString::new failed");
        let err_ptr = (system.test_fn())(
            witness_json.as_ptr() as *mut c_char,
            constraints_json.as_ptr() as *mut c_char,
        );
        if !err_ptr.is_null() {
            // Safety: The error message is returned from the go code and is guaranteed to be valid.
            panic!("Test failed: {:?}", ptr_to_string_freed(err_ptr));
        }
    }
}

// Public API functions

pub fn build_plonk_bn254(data_dir: &str) {
    build(ProofSystem::Plonk, data_dir)
}

pub fn prove_plonk_bn254(data_dir: &str, witness_path: &str) -> PlonkBn254Proof {
    match prove(ProofSystem::Plonk, data_dir, witness_path) {
        ProofResult::Plonk(proof) => unsafe { plonk_bn254_proof_from_raw(proof) },
        _ => unreachable!(),
    }
}

pub fn verify_plonk_bn254(
    data_dir: &str,
    proof: &str,
    vkey_hash: &str,
    committed_values_digest: &str,
    exit_code: &str,
    vk_root: &str,
    proof_nonce: &str,
) -> Result<(), String> {
    verify(
        ProofSystem::Plonk,
        data_dir,
        proof,
        vkey_hash,
        committed_values_digest,
        exit_code,
        vk_root,
        proof_nonce,
    )
}

pub fn test_plonk_bn254(witness_json: &str, constraints_json: &str) {
    test(ProofSystem::Plonk, witness_json, constraints_json)
}

pub fn build_groth16_bn254(data_dir: &str) {
    build(ProofSystem::Groth16, data_dir)
}

/// Export Groth16 proving key as flat binary files for GPU prover.
pub fn export_groth16_gpu_data(data_dir: &str, output_dir: &str) {
    let data_dir_cstring = CString::new(data_dir).expect("CString::new failed");
    let output_dir_cstring = CString::new(output_dir).expect("CString::new failed");
    unsafe {
        let err = bind::ExportGroth16GpuData(
            data_dir_cstring.as_ptr() as *mut c_char,
            output_dir_cstring.as_ptr() as *mut c_char,
        );
        if !err.is_null() {
            let msg = ptr_to_string_freed(err);
            panic!("ExportGroth16GpuData failed: {msg}");
        }
    }
}

/// Solve Groth16 R1CS and export witness data for GPU prover. `pk_dir` is the directory
/// `export_groth16_gpu_data` wrote, and is only read. `output_dir` must belong to this proof
/// alone: provers share `pk_dir`, so per-proof files written there would clobber each other.
pub fn export_groth16_gpu_witness(
    data_dir: &str,
    witness_path: &str,
    pk_dir: &str,
    output_dir: &str,
) {
    let data_dir_cstring = CString::new(data_dir).expect("CString::new failed");
    let witness_path_cstring = CString::new(witness_path).expect("CString::new failed");
    let pk_dir_cstring = CString::new(pk_dir).expect("CString::new failed");
    let output_dir_cstring = CString::new(output_dir).expect("CString::new failed");
    unsafe {
        let err = bind::ExportGroth16GpuWitness(
            data_dir_cstring.as_ptr() as *mut c_char,
            witness_path_cstring.as_ptr() as *mut c_char,
            pk_dir_cstring.as_ptr() as *mut c_char,
            output_dir_cstring.as_ptr() as *mut c_char,
        );
        if !err.is_null() {
            let msg = ptr_to_string_freed(err);
            panic!("ExportGroth16GpuWitness failed: {msg}");
        }
    }
}

/// Export PLONK proving data (SRS, selectors, permutation polys) as flat
/// binary files for the GPU PLONK prover. Mirrors `ExportPlonkData` (Go).
pub fn export_plonk_gpu_data(data_dir: &str, output_dir: &str) {
    let data_dir_cstring = CString::new(data_dir).expect("CString::new failed");
    let output_dir_cstring = CString::new(output_dir).expect("CString::new failed");
    unsafe {
        let err = bind::ExportPlonkGpuData(
            data_dir_cstring.as_ptr() as *mut c_char,
            output_dir_cstring.as_ptr() as *mut c_char,
        );
        if !err.is_null() {
            let msg = ptr_to_string_freed(err);
            panic!("ExportPlonkGpuData failed: {msg}");
        }
    }
}

/// Solve the PLONK SCS and export per-proof witness data (L/R/O wires +
/// BSB22 polys + commitments) for the GPU PLONK prover. Mirrors
/// `ExportSolvedWitness` (Go).
pub fn export_plonk_gpu_witness(data_dir: &str, witness_path: &str, output_dir: &str) {
    let data_dir_cstring = CString::new(data_dir).expect("CString::new failed");
    let witness_path_cstring = CString::new(witness_path).expect("CString::new failed");
    let output_dir_cstring = CString::new(output_dir).expect("CString::new failed");
    unsafe {
        let err = bind::ExportPlonkGpuWitness(
            data_dir_cstring.as_ptr() as *mut c_char,
            witness_path_cstring.as_ptr() as *mut c_char,
            output_dir_cstring.as_ptr() as *mut c_char,
        );
        if !err.is_null() {
            let msg = ptr_to_string_freed(err);
            panic!("ExportPlonkGpuWitness failed: {msg}");
        }
    }
}

pub fn prove_groth16_bn254(data_dir: &str, witness_path: &str) -> Groth16Bn254Proof {
    match prove(ProofSystem::Groth16, data_dir, witness_path) {
        ProofResult::Groth16(proof) => unsafe { groth16_bn254_proof_from_raw(proof) },
        _ => unreachable!(),
    }
}

/// Proves with the R1CS at `r1cs_path` (typically the stripped circuit) and keeps nothing in the Go
/// runtime afterwards, unlike [`prove_groth16_bn254`], which caches the R1CS and proving key for
/// the life of the process. For a short-lived process such as `groth16_cpu_helper`.
///
/// `Err` only when the R1CS cannot be read, so the caller can try another; any other failure
/// panics in Go, which ends the process.
pub fn prove_groth16_bn254_with_r1cs(
    data_dir: &str,
    r1cs_path: &str,
    witness_path: &str,
) -> Result<Groth16Bn254Proof, String> {
    let data_dir = CString::new(data_dir).expect("CString::new failed");
    let r1cs_path = CString::new(r1cs_path).expect("CString::new failed");
    let witness_path = CString::new(witness_path).expect("CString::new failed");
    unsafe {
        let mut r1cs_err: *mut c_char = std::ptr::null_mut();
        let proof = bind::ProveGroth16Bn254WithR1cs(
            data_dir.as_ptr() as *mut c_char,
            r1cs_path.as_ptr() as *mut c_char,
            witness_path.as_ptr() as *mut c_char,
            &mut r1cs_err,
        );
        if !r1cs_err.is_null() {
            return Err(ptr_to_string_freed(r1cs_err));
        }
        assert!(!proof.is_null(), "ProveGroth16Bn254WithR1cs returned no proof");
        Ok(groth16_bn254_proof_from_raw(proof))
    }
}

/// Reads the circuit that [`export_groth16_gpu_witness`] solves into its Go cache ahead of the
/// proof (see `prestart`).
pub fn prefetch_groth16_gpu_witness_circuit(data_dir: &str, pk_dir: &str) -> Result<(), String> {
    let data_dir_cstring = CString::new(data_dir).expect("CString::new failed");
    let pk_dir_cstring = CString::new(pk_dir).expect("CString::new failed");
    unsafe {
        let err = bind::PrefetchGroth16GpuWitnessCircuit(
            data_dir_cstring.as_ptr() as *mut c_char,
            pk_dir_cstring.as_ptr() as *mut c_char,
        );
        if err.is_null() {
            Ok(())
        } else {
            Err(ptr_to_string_freed(err))
        }
    }
}

/// Drops the circuit and proving key that [`prove_groth16_bn254`] and
/// [`export_groth16_gpu_witness`] keep in Go globals (~12 GB on the v6.1.0 circuit), and returns
/// the memory to the host. The next call reloads them.
pub fn release_groth16_caches() {
    unsafe { bind::ReleaseGroth16Caches() }
}

/// [`release_groth16_caches`], except that the circuit [`export_groth16_gpu_witness`] solves stays
/// cached for the next proof.
pub fn trim_groth16_caches() {
    unsafe { bind::TrimGroth16Caches() }
}

/// Writes the Groth16 R1CS in `data_dir` to `output_path` without its debug information, which
/// the prover does not use and which makes up about a third of the file.
pub fn export_groth16_stripped_r1cs(data_dir: &str, output_path: &str) {
    let data_dir_cstring = CString::new(data_dir).expect("CString::new failed");
    let output_path_cstring = CString::new(output_path).expect("CString::new failed");
    unsafe {
        let err = bind::ExportGroth16StrippedR1cs(
            data_dir_cstring.as_ptr() as *mut c_char,
            output_path_cstring.as_ptr() as *mut c_char,
        );
        if !err.is_null() {
            let msg = ptr_to_string_freed(err);
            panic!("ExportGroth16StrippedR1cs failed: {msg}");
        }
    }
}

pub fn verify_groth16_bn254(
    data_dir: &str,
    proof: &str,
    vkey_hash: &str,
    committed_values_digest: &str,
    exit_code: &str,
    vk_root: &str,
    proof_nonce: &str,
) -> Result<(), String> {
    verify(
        ProofSystem::Groth16,
        data_dir,
        proof,
        vkey_hash,
        committed_values_digest,
        exit_code,
        vk_root,
        proof_nonce,
    )
}

pub fn test_groth16_bn254(witness_json: &str, constraints_json: &str) {
    test(ProofSystem::Groth16, witness_json, constraints_json)
}

pub fn test_koalabear_poseidon2() {
    unsafe {
        let err_ptr = bind::TestPoseidonKoalaBear2();
        if !err_ptr.is_null() {
            // Safety: The error message is returned from the go code and is guaranteed to be valid.
            panic!("TestPoseidonKoalaBear2 failed: {}", ptr_to_string_freed(err_ptr));
        }
    }
}

/// Converts a C string into a Rust String.
///
/// # Safety
/// This function does not free the pointer, so the caller must ensure that the pointer is handled
/// correctly.
unsafe fn ptr_to_string_cloned(input: *mut c_char) -> String {
    CStr::from_ptr(input).to_owned().into_string().expect("CStr::into_string failed")
}

/// Converts a C string into a Rust String.
///
/// # Safety
/// This function frees the pointer, so the caller must ensure that the pointer is not used
/// after this function is called.
unsafe fn ptr_to_string_freed(input: *mut c_char) -> String {
    let string = ptr_to_string_cloned(input);
    bind::FreeString(input);
    string
}

unsafe fn plonk_bn254_proof_from_raw(c_proof: *mut C_PlonkBn254Proof) -> PlonkBn254Proof {
    let proof = PlonkBn254Proof {
        public_inputs: [
            ptr_to_string_cloned((*c_proof).PublicInputs[0]),
            ptr_to_string_cloned((*c_proof).PublicInputs[1]),
            ptr_to_string_cloned((*c_proof).PublicInputs[2]),
            ptr_to_string_cloned((*c_proof).PublicInputs[3]),
            ptr_to_string_cloned((*c_proof).PublicInputs[4]),
        ],
        encoded_proof: ptr_to_string_cloned((*c_proof).EncodedProof),
        raw_proof: ptr_to_string_cloned((*c_proof).RawProof),
        plonk_vkey_hash: [0; 32],
    };
    bind::FreePlonkBn254Proof(c_proof);
    proof
}

unsafe fn groth16_bn254_proof_from_raw(c_proof: *mut C_Groth16Bn254Proof) -> Groth16Bn254Proof {
    let proof = Groth16Bn254Proof {
        public_inputs: [
            ptr_to_string_cloned((*c_proof).PublicInputs[0]),
            ptr_to_string_cloned((*c_proof).PublicInputs[1]),
            ptr_to_string_cloned((*c_proof).PublicInputs[2]),
            ptr_to_string_cloned((*c_proof).PublicInputs[3]),
            ptr_to_string_cloned((*c_proof).PublicInputs[4]),
        ],
        encoded_proof: ptr_to_string_cloned((*c_proof).EncodedProof),
        raw_proof: ptr_to_string_cloned((*c_proof).RawProof),
        groth16_vkey_hash: [0; 32],
    };
    bind::FreeGroth16Bn254Proof(c_proof);
    proof
}

#[cfg(test)]
mod tests {
    #![allow(clippy::print_stdout)]

    use slop_algebra::AbstractField;
    use slop_symmetric::Permutation;
    use sp1_hypercube::inner_perm;
    use sp1_primitives::SP1Field;

    #[test]
    #[allow(clippy::uninlined_format_args)]
    pub fn test_koalabear_poseidon2() {
        let perm = inner_perm();
        let zeros = [SP1Field::zero(); 16];
        let result = perm.permute(zeros);
        println!("{result:?}");
        super::test_koalabear_poseidon2();
    }
}
