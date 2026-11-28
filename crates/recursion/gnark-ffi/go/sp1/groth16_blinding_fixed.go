//go:build sp1_groth16_fixed_blinding && darwin

package sp1

// The fixed-randomness test mode of the GPU Groth16 prover (sp1-gpu docs/metal-port/PLAN.md W5
// B4): with SP1_GROTH16_FIXED_BLINDING="<r>,<s>" (decimal or 0x-hex values below the scalar field's
// modulus) the GPU prover uses these blinding scalars instead of random ones, so that its proof
// can be compared byte for byte with gnark's CPU prover given the same r and s
// (sp1-gpu/tools/metal/b4/gnark_ref). A proof made this way is sound but not zero-knowledge.
//
// Compiled only with the Go build tag sp1_groth16_fixed_blinding, which gnark-ffi's build script
// passes only for its macOS feature groth16-fixed-blinding, never in a product build. Without the
// variable the test build proves with gnark's random r and s, as a product build does.

/*
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"math/big"
	"strings"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

// FixedBlindingEnv names the variable that fixes r and s.
const FixedBlindingEnv = "SP1_GROTH16_FIXED_BLINDING"

// overrideBlinding replaces r and s with the values SP1_GROTH16_FIXED_BLINDING names, if it is set.
// The variable is read from the C environment at each proof (Go's own copy is taken once at start),
// so that a test in the host process can change it between proofs.
func overrideBlinding(r, s *fr.Element) error {
	name := C.CString(FixedBlindingEnv)
	defer C.free(unsafe.Pointer(name))
	value := C.getenv(name)
	if value == nil {
		return nil
	}
	v := C.GoString(value)
	fixedR, fixedS, err := ParseFixedBlinding(v)
	if err != nil {
		return err
	}
	*r, *s = fixedR, fixedS
	fmt.Printf("GPU Groth16 prover: fixed blinding r, s from %s (test mode: not zero-knowledge)\n", FixedBlindingEnv)
	return nil
}

// ParseFixedBlinding reads "<r>,<s>": two values below the modulus, decimal or 0x-hex.
func ParseFixedBlinding(v string) (fr.Element, fr.Element, error) {
	var r, s fr.Element
	parts := strings.Split(v, ",")
	if len(parts) != 2 {
		return r, s, fmt.Errorf("%s=%q: want <r>,<s>", FixedBlindingEnv, v)
	}
	for i, dst := range []*fr.Element{&r, &s} {
		if err := setCanonical(dst, strings.TrimSpace(parts[i])); err != nil {
			return r, s, fmt.Errorf("%s=%q: %w", FixedBlindingEnv, v, err)
		}
	}
	return r, s, nil
}

// setCanonical sets e to the value in text, which must be below the modulus (SetString would
// reduce a larger one, so that two spellings would name the same scalar).
func setCanonical(e *fr.Element, text string) error {
	v, ok := new(big.Int).SetString(text, 0)
	if !ok || v.Sign() < 0 || v.Cmp(fr.Modulus()) >= 0 {
		return fmt.Errorf("%q is not a scalar below the modulus", text)
	}
	e.SetBigInt(v)
	return nil
}
