//go:build !sp1_groth16_fixed_blinding

package sp1

import "github.com/consensys/gnark-crypto/ecc/bn254/fr"

// overrideBlinding leaves the GPU prover's blinding scalars r and s (proveGroth16Gpu) as gnark's
// crypto/rand drew them. Only the test builds of groth16_blinding_fixed.go replace them.
func overrideBlinding(_, _ *fr.Element) error { return nil }
