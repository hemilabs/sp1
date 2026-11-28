//go:build darwin

package sp1

// The Metal GPU Groth16 helper (sp1-gpu docs/metal-port/PLAN.md W5 B5): on macOS the CPU helper
// process (groth16_cpu_helper, the Metal server started as its own helper) can register the
// Metal entry points of sp1-gpu-sys as the GPU prover's hooks before it proves. Then
// ProveGroth16WithR1cs proves with the GPU prover (groth16_gpu.go: computeH and the MSMs on the
// GPU, solve on the GPU R1CS solver where its circuit data is named, else gnark's solver on the
// R1CS read here), checked against the verifying key, and falls back to gnark's CPU prover. Other
// platforms build prove_groth16_isolated_nogpu.go, whose helper never tries the GPU prover.

import (
	"fmt"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bn254"
)

// proveWithR1csOnGpu is the GPU prover's proof for ProveGroth16WithR1cs, or nil where no GPU hooks
// are registered (useGpuProver) or the GPU proof failed or did not verify (gnark's CPU prover then
// proves).
func proveWithR1csOnGpu(dataDir string, r1cs constraint.ConstraintSystem, pk groth16.ProvingKey, fullWitness witness.Witness) groth16.Proof {
	if !useGpuProver() {
		return nil
	}
	bn, ok := r1cs.(*cs.R1CS)
	if !ok {
		fmt.Printf("GPU Groth16 prover not used (an R1CS of type %T), proving on the CPU\n", r1cs)
		return nil
	}
	meta, err := r1csMetaOf(bn)
	if err != nil {
		fmt.Printf("GPU Groth16 prover not used (%v), proving on the CPU\n", err)
		return nil
	}
	circuit := &groth16Circuit{dataDir: dataDir, meta: meta, r1cs: bn}
	return proveGroth16OnGpu(circuit, pk, fullWitness)
}
