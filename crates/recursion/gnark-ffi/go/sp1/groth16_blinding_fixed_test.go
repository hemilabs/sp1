//go:build sp1_groth16_fixed_blinding && darwin

package sp1

import (
	"math/big"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func TestParseFixedBlinding(t *testing.T) {
	q := fr.Modulus()
	qm1 := new(fr.Element).SetBigInt(q) // reduces to 0
	if !qm1.IsZero() {
		t.Fatal("q does not reduce to 0")
	}
	r, s, err := ParseFixedBlinding("0x10, 17")
	if err != nil {
		t.Fatal(err)
	}
	var want fr.Element
	want.SetUint64(16)
	if !r.Equal(&want) {
		t.Fatalf("r = %s", r.String())
	}
	want.SetUint64(17)
	if !s.Equal(&want) {
		t.Fatalf("s = %s", s.String())
	}
	qMinus1 := new(big.Int).Sub(fr.Modulus(), big.NewInt(1))
	if _, _, err := ParseFixedBlinding(qMinus1.String() + ",0"); err != nil {
		t.Fatalf("q-1 refused: %v", err)
	}
	for _, bad := range []string{"", "1", "1,2,3", "x,1", "-1,1", fr.Modulus().String() + ",1", "1," + fr.Modulus().String()} {
		if _, _, err := ParseFixedBlinding(bad); err == nil {
			t.Fatalf("%q accepted", bad)
		}
	}
}
