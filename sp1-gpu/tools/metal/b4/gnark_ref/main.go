// Command b4gnarkref is the CPU reference of the SP1 Metal Groth16 prover's proof assembly test
// (sp1-recursion-gnark-ffi tests/metal_groth16.rs; sp1-gpu docs/metal-port/PLAN.md W5 item B4,
// notes/B4.md): SP1's own CPU Groth16 path (gnark-ffi's sp1.ProveGroth16: gnark's R1CS solver and
// gnark's unmodified groth16.Prove, then SP1's NewSP1Groth16Proof serialisation), with gnark's
// blinding scalars r and s fixed.
//
// gnark's prover draws r and s with fr.Element.SetRandom, which reads 32 bytes per scalar from
// crypto/rand.Reader and takes them as the element's in-memory limbs (little-endian words,
// Montgomery form), rejecting values not below the modulus. For a fixed proof this tool replaces
// crypto/rand.Reader with a reader that yields exactly the limbs of r, then those of s, and fails
// on any further read; after the proof it checks that both were read. gnark itself is not changed.
//
// Usage (offline; GOPATH is env.sh's module cache; ~14 GB RSS: run it alone, under gpu-run):
//
//	GOFLAGS=-mod=readonly GOPROXY=off go run . prove -circuit DIR -witness FILE -out DIR \
//	    -blinding 'NAME=R,S;NAME=R,S;...'   # R, S decimal or 0x-hex below the modulus;
//	                                         # NAME=random proves with crypto/rand
//	GOFLAGS=-mod=readonly GOPROXY=off go run . verify -circuit DIR -proof FILE
//
// prove writes <out>/<NAME>.json: SP1's Proof JSON (public_inputs, encoded_proof, raw_proof), as
// gnark-ffi's ProveGroth16Bn254 returns it to Rust, plus "blinding": "R,S" as given.
package main

import (
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"

	sp1 "github.com/succinctlabs/sp1-recursion-gnark/sp1"
)

func must(err error) {
	if err != nil {
		panic(err)
	}
}

// fixedReader yields buf once, then fails.
type fixedReader struct {
	buf  []byte
	read int
}

func (f *fixedReader) Read(p []byte) (int, error) {
	if f.read >= len(f.buf) {
		return 0, errors.New("b4gnarkref: gnark read more randomness than r and s")
	}
	n := copy(p, f.buf[f.read:])
	f.read += n
	return n, nil
}

// scalar parses a value below the modulus.
func scalar(text string) fr.Element {
	v, ok := new(big.Int).SetString(strings.TrimSpace(text), 0)
	if !ok || v.Sign() < 0 || v.Cmp(fr.Modulus()) >= 0 {
		panic(fmt.Sprintf("%q is not a scalar below the modulus", text))
	}
	var e fr.Element
	e.SetBigInt(v)
	return e
}

// limbs is what SetRandom must read to produce e.
func limbs(e fr.Element) []byte {
	out := make([]byte, 32)
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint64(out[8*i:], e[i])
	}
	return out
}

type output struct {
	sp1.Proof
	Blinding string `json:"blinding"`
}

func prove(args []string) {
	fs := flag.NewFlagSet("prove", flag.ExitOnError)
	circuit := fs.String("circuit", "", "SP1 Groth16 circuit directory")
	witness := fs.String("witness", "", "witness JSON (SP1's GnarkWitness)")
	out := fs.String("out", "", "output directory")
	blinding := fs.String("blinding", "", "NAME=R,S;... (NAME=random: crypto/rand)")
	must(fs.Parse(args))
	if *circuit == "" || *witness == "" || *out == "" || *blinding == "" {
		fs.Usage()
		os.Exit(2)
	}
	must(os.MkdirAll(*out, 0o755))
	system := rand.Reader
	for _, item := range strings.Split(*blinding, ";") {
		name, rs, ok := strings.Cut(strings.TrimSpace(item), "=")
		if !ok {
			panic(fmt.Sprintf("blinding item %q: want NAME=R,S", item))
		}
		var reader *fixedReader
		if rs == "random" {
			rand.Reader = system
		} else {
			r, s, ok := strings.Cut(rs, ",")
			if !ok {
				panic(fmt.Sprintf("blinding %q: want R,S", rs))
			}
			reader = &fixedReader{buf: append(limbs(scalar(r)), limbs(scalar(s))...)}
			rand.Reader = reader
		}
		start := time.Now()
		proof := sp1.ProveGroth16(*circuit, *witness)
		elapsed := time.Since(start)
		rand.Reader = system
		if reader != nil && reader.read != len(reader.buf) {
			panic(fmt.Sprintf("%s: gnark read %d of the %d bytes of r and s", name, reader.read, len(reader.buf)))
		}
		data, err := json.MarshalIndent(output{proof, rs}, "", "  ")
		must(err)
		path := filepath.Join(*out, name+".json")
		must(os.WriteFile(path, data, 0o644))
		fmt.Printf("b4gnarkref: %s (blinding %s) in %s -> %s\n", name, rs, elapsed, path)
	}
}

func verify(args []string) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	circuit := fs.String("circuit", "", "SP1 Groth16 circuit directory")
	proofPath := fs.String("proof", "", "proof JSON (public_inputs, raw_proof)")
	must(fs.Parse(args))
	data, err := os.ReadFile(*proofPath)
	must(err)
	var p sp1.Proof
	must(json.Unmarshal(data, &p))
	pi := p.PublicInputs
	if err := sp1.VerifyGroth16(*circuit, p.RawProof, pi[0], pi[1], pi[2], pi[3], pi[4]); err != nil {
		fmt.Printf("b4gnarkref: %s does NOT verify: %v\n", *proofPath, err)
		os.Exit(1)
	}
	fmt.Printf("b4gnarkref: %s verifies\n", *proofPath)
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: b4gnarkref prove|verify ...")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "prove":
		prove(os.Args[2:])
	case "verify":
		verify(os.Args[2:])
	default:
		fmt.Fprintln(os.Stderr, "usage: b4gnarkref prove|verify ...")
		os.Exit(2)
	}
}
