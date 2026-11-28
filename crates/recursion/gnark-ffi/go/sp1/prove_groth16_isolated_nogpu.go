//go:build !darwin

package sp1

import (
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
)

// proveWithR1csOnGpu: never on this platform (see prove_groth16_isolated_gpu.go); the helper
// proves with gnark's CPU prover, as it always has.
func proveWithR1csOnGpu(string, *constraint.ConstraintSystem, string, *provingKeyFile, witness.Witness) groth16.Proof {
	return nil
}

// provesWithKeyReadLate: never on this platform; the helper reads the proving key before the
// witness, as it always has.
func provesWithKeyReadLate() bool { return false }

// SetGpuSetupWait: no GPU setup to wait for on this platform (see prove_groth16_isolated_gpu.go).
func SetGpuSetupWait(uintptr) {}
