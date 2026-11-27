// Command b3wrapabc writes the SP1 Groth16 wrap circuit's computeH inputs and gnark's H for them,
// for the SP1 Metal computeH test (sp1-gpu/crates/sys/tests/metal_groth16_h.rs
// `compute_h_matches_gnark_on_the_sp1_wrap_circuit`; docs/metal-port/PLAN.md W5 item B3,
// notes/B3.md).
//
// It solves SP1's R1CS (groth16_circuit.bin, gnark's WriteTo) for SP1's witness input
// (groth16_witness.json, the JSON SP1 hands gnark-ffi) with gnark's own solver, as SP1's
// ProveGroth16 does (the witness through SP1's NewCircuit and gnark's frontend.NewWitness), reads
// the domain from SP1's proving key (groth16_pk.bin, gnark's dump: a marker, then the domain;
// the rest of the 5.86 GB key is not read), and runs gnark's computeH (backend/groth16/bn254/
// prove.go at SP1's gnark pin, verbatim but for utils.Parallelize) on solution.A, .B, .C.
//
// Usage (offline; GOPATH is env.sh's module cache; about 2.4 GB of R1CS read, run it alone):
//
//	GOFLAGS=-mod=readonly GOPROXY=off go run . -circuit ~/.sp1/circuits/groth16/v6.1.0 -out DIR
//
// DIR: a.bin, b.bin, c.bin (n_in elements: the R1CS's constraint count), consts.bin (the six
// constants gnark-ffi's gpuComputeH passes), h.bin (2^lg elements) and meta.txt (n_in, lg, wires,
// timings). Elements as gnark holds them in memory ([4]uint64 LE, Montgomery form).
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math/big"
	"math/bits"
	"os"
	"path/filepath"
	"time"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
	"github.com/consensys/gnark/backend/groth16"
	cs "github.com/consensys/gnark/constraint/bn254"
	"github.com/consensys/gnark/frontend"

	sp1 "github.com/succinctlabs/sp1-recursion-gnark/sp1"
)

func must(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	circuit := flag.String("circuit", "", "SP1 Groth16 circuit directory (groth16_circuit.bin, groth16_pk.bin, groth16_witness.json)")
	r1csName := flag.String("r1cs", "groth16_circuit.bin", "R1CS file in the circuit directory")
	witnessPath := flag.String("witness", "", "witness JSON (default: <circuit>/groth16_witness.json)")
	out := flag.String("out", "", "output directory")
	flag.Parse()
	if *circuit == "" || *out == "" {
		fmt.Fprintln(os.Stderr, "usage: b3wrapabc -circuit DIR -out DIR [-r1cs NAME] [-witness FILE]")
		os.Exit(2)
	}
	if *witnessPath == "" {
		*witnessPath = filepath.Join(*circuit, "groth16_witness.json")
	}
	must(os.MkdirAll(*out, 0o755))
	meta, err := os.Create(filepath.Join(*out, "meta.txt"))
	must(err)
	defer meta.Close()
	put := func(k string, v interface{}) { fmt.Fprintf(meta, "%s=%v\n", k, v); fmt.Printf("%s=%v\n", k, v) }

	// The domain, from the proving key's head.
	domain := readPkDomain(filepath.Join(*circuit, "groth16_pk.bin"))
	lg := bits.TrailingZeros64(domain.Cardinality)
	if domain.Cardinality != 1<<lg {
		panic(fmt.Sprintf("domain cardinality %d", domain.Cardinality))
	}

	// The R1CS.
	t := time.Now()
	f, err := os.Open(filepath.Join(*circuit, *r1csName))
	must(err)
	r1cs := groth16.NewCS(ecc.BN254)
	_, err = r1cs.ReadFrom(bufio.NewReaderSize(f, 1<<20))
	must(err)
	f.Close()
	put("r1cs_read_s", time.Since(t).Seconds())

	// The witness and the solve.
	raw, err := os.ReadFile(*witnessPath)
	must(err)
	var input sp1.WitnessInput
	must(json.Unmarshal(raw, &input))
	assignment := sp1.NewCircuit(input)
	w, err := frontend.NewWitness(&assignment, ecc.BN254.ScalarField())
	must(err)
	t = time.Now()
	sol, err := r1cs.(*cs.R1CS).Solve(w)
	must(err)
	solution := sol.(*cs.R1CSSolution)
	put("solve_s", time.Since(t).Seconds())
	put("wires", len(solution.W))
	put("n_in", len(solution.A))
	put("lg", lg)
	put("domain_cardinality", domain.Cardinality)
	if len(solution.B) != len(solution.A) || len(solution.C) != len(solution.A) {
		panic("solution lengths differ")
	}

	writeElems(filepath.Join(*out, "a.bin"), solution.A)
	writeElems(filepath.Join(*out, "b.bin"), solution.B)
	writeElems(filepath.Join(*out, "c.bin"), solution.C)
	k := consts(&domain)
	writeElems(filepath.Join(*out, "consts.bin"), k[:])
	t = time.Now()
	h := computeH(solution.A, solution.B, solution.C, &domain)
	put("gnark_computeH_s", time.Since(t).Seconds())
	writeElems(filepath.Join(*out, "h.bin"), h)
}

func readPkDomain(path string) fft.Domain {
	f, err := os.Open(path)
	must(err)
	defer f.Close()
	r := bufio.NewReader(f)
	var marker uint64
	must(binary.Read(r, binary.LittleEndian, &marker))
	if marker != 0xdeadbeef {
		panic(fmt.Sprintf("marker %x: not a gnark dump", marker))
	}
	var d fft.Domain
	_, err = d.ReadFrom(r)
	must(err)
	return d
}

func writeElems(path string, v []fr.Element) {
	f, err := os.Create(path)
	must(err)
	w := bufio.NewWriterSize(f, 16<<20)
	if len(v) > 0 {
		_, err = w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*32))
		must(err)
	}
	must(w.Flush())
	must(f.Close())
}

// consts are gnark-ffi's gpuComputeH's (groth16_gpu.go).
func consts(domain *fft.Domain) [6]fr.Element {
	var den, one fr.Element
	one.SetOne()
	den.Exp(domain.FrMultiplicativeGen, big.NewInt(int64(domain.Cardinality)))
	den.Sub(&den, &one).Inverse(&den)
	return [6]fr.Element{
		domain.Generator, domain.GeneratorInv, domain.CardinalityInv,
		domain.FrMultiplicativeGen, domain.FrMultiplicativeGenInv, den,
	}
}

// computeH is gnark's (see the package comment).
func computeH(a, b, c []fr.Element, domain *fft.Domain) []fr.Element {
	n := len(a)

	// add padding to ensure input length is domain cardinality
	padding := make([]fr.Element, int(domain.Cardinality)-n)
	a = append(a, padding...)
	b = append(b, padding...)
	c = append(c, padding...)
	n = len(a)

	domain.FFTInverse(a, fft.DIF)
	domain.FFTInverse(b, fft.DIF)
	domain.FFTInverse(c, fft.DIF)

	domain.FFT(a, fft.DIT, fft.OnCoset())
	domain.FFT(b, fft.DIT, fft.OnCoset())
	domain.FFT(c, fft.DIT, fft.OnCoset())

	var den, one fr.Element
	one.SetOne()
	den.Exp(domain.FrMultiplicativeGen, big.NewInt(int64(domain.Cardinality)))
	den.Sub(&den, &one).Inverse(&den)

	// h = ifft_coset(ca o cb - cc)
	// reusing a to avoid unnecessary memory allocation
	for i := 0; i < n; i++ {
		a[i].Mul(&a[i], &b[i]).
			Sub(&a[i], &c[i]).
			Mul(&a[i], &den)
	}

	// ifft_coset
	domain.FFTInverse(a, fft.DIF, fft.OnCoset())

	return a
}
