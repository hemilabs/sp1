//go:build !darwin

package sp1

import (
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
)

// proveWithR1csOnGpu: never on this platform (see prove_groth16_isolated_gpu.go); the helper
// proves with gnark's CPU prover, as it always has.
func proveWithR1csOnGpu(string, constraint.ConstraintSystem, groth16.ProvingKey, witness.Witness) groth16.Proof {
	return nil
}
