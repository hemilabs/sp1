//go:build darwin && !icicle

package sp1

import (
	"bytes"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
	"github.com/consensys/gnark/backend/groth16"
	groth16_bn254 "github.com/consensys/gnark/backend/groth16/bn254"
)

// The parallel reader gives the file's bytes in order, whatever the sizes of the reads made of it
// and wherever the file ends (W6 G16).
func TestParallelReaderReadsInOrder(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	const min, chunk = 4096, 1000
	for _, size := range []int{0, 1, 999, 1000, 1001, 4095, 4096, 4097, 8 * 1000, 9*1000 + 7, 100_003} {
		want := make([]byte, size)
		rng.Read(want)
		path := filepath.Join(t.TempDir(), "f")
		if err := os.WriteFile(path, want, 0o644); err != nil {
			t.Fatal(err)
		}
		for _, reads := range [][]int{{1 << 20}, {min}, {min - 1, 1, min + 1, 3 * min, 7}, {8, 5 * min, 100}} {
			f, err := os.Open(path)
			if err != nil {
				t.Fatal(err)
			}
			r := &parallelReader{f: f, min: min, chunk: chunk}
			var got []byte
			for i := 0; ; i++ {
				p := make([]byte, reads[i%len(reads)])
				n, err := io.ReadFull(r, p)
				got = append(got, p[:n]...)
				if err == io.EOF || err == io.ErrUnexpectedEOF {
					break
				}
				if err != nil {
					t.Fatalf("size %d reads %v: %v", size, reads, err)
				}
			}
			f.Close()
			if !bytes.Equal(got, want) {
				t.Fatalf("size %d reads %v: %d bytes read differ from the file's %d", size, reads, len(got), len(want))
			}
		}
	}
}

// A proving key read through the parallel reader (its point slices split into parts) is the key
// ReadDump reads from the file in order, and readPkDomain reads the key's domain.
func TestParallelReaderReadsTheProvingKey(t *testing.T) {
	dataDir := writeGroth16TestData(t, compileMetaTestCircuit(t, false))
	path := filepath.Join(dataDir, groth16PkPath)
	plain := &provingKeyFile{path: path}
	split := &provingKeyFile{path: path, reader: func(f *os.File) io.Reader {
		return &parallelReader{f: f, min: 64, chunk: 40}
	}}
	dump := func(pk groth16.ProvingKey) []byte {
		var b bytes.Buffer
		if err := pk.WriteDump(&b); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	want, got := dump(plain.get()), dump(split.get())
	if !bytes.Equal(got, want) {
		t.Fatal("the proving key read in parts differs from ReadDump's")
	}
	file, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, file) {
		t.Fatal("the proving key read in parts does not dump to its file")
	}
	domain, err := readPkDomain(path)
	if err != nil {
		t.Fatal(err)
	}
	pk, ok := plain.get().(*groth16_bn254.ProvingKey)
	if !ok {
		t.Fatalf("a proving key of type %T", plain.get())
	}
	if !sameDomain(domain, &pk.Domain) {
		t.Fatal("readPkDomain did not read the key's domain")
	}
	other := fft.NewDomain(2*pk.Domain.Cardinality, fft.WithoutPrecompute())
	if sameDomain(other, &pk.Domain) {
		t.Fatal("sameDomain takes another domain for the key's")
	}
}
