// Command b3gnarkh writes gnark reference cases for the SP1 Metal computeH
// (sp1-gpu/crates/sys/src/metal/groth16_h.rs; docs/metal-port/PLAN.md W5 item B3, notes/B3.md).
//
// Each case is a domain of 2^lg (gnark's fft.NewDomain, as gnark's Groth16 setup makes it), the
// n_in constraint evaluations a, b, c, the six constants SP1's gnark-ffi hands the GPU
// (go/sp1/groth16_gpu.go gpuComputeH: omega, omega^-1, n^-1, g, g^-1, 1/(g^n - 1)) and gnark's H:
// computeH below is backend/groth16/bn254/prove.go computeH at the gnark SP1 pins
// (github.com/p4u/gnark v0.0.0-20251217225531-cd7874155e26, Apache-2.0), verbatim except that
// utils.Parallelize (internal) is a plain loop, on gnark-crypto's own fft at the version SP1's
// gnark-ffi pins. Elements are written as gnark holds them in memory: [4]uint64 little-endian,
// Montgomery form (what gnark passes to the GPU entry point).
//
// Usage (offline; GOPATH is env.sh's module cache):
//
//	GOFLAGS=-mod=readonly GOPROXY=off go run . cases -out DIR [-maxlg L] [-seed S]
//
// DIR/cases.txt lists one case per line: "<name> <lg> <n_in> <pattern>"; DIR/<name>/ holds
// a.bin, b.bin, c.bin (n_in elements each), consts.bin (6 elements) and h.bin (2^lg elements).
package main

import (
	"bufio"
	"flag"
	"fmt"
	"math/big"
	"math/rand"
	"os"
	"path/filepath"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
)

func main() {
	if len(os.Args) < 2 || os.Args[1] != "cases" {
		fmt.Fprintln(os.Stderr, "usage: b3gnarkh cases -out DIR [-maxlg L] [-seed S]")
		os.Exit(2)
	}
	fs := flag.NewFlagSet("cases", flag.ExitOnError)
	out := fs.String("out", "", "output directory")
	maxlg := fs.Int("maxlg", 22, "largest domain (log2) to write")
	minlg := fs.Int("minlg", 0, "smallest domain (log2) to write")
	seed := fs.Int64("seed", 1, "random seed")
	fs.Parse(os.Args[2:])
	must(os.MkdirAll(*out, 0o755))
	writeCases(*out, *minlg, *maxlg, *seed)
}

func must(err error) {
	if err != nil {
		panic(err)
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

// consts are gpuComputeH's (groth16_gpu.go).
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

func writeElems(path string, v []fr.Element) {
	f, err := os.Create(path)
	must(err)
	w := bufio.NewWriterSize(f, 16<<20)
	if len(v) > 0 {
		b := unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*32)
		_, err = w.Write(b)
		must(err)
	}
	must(w.Flush())
	must(f.Close())
}

func randElem(rng *rand.Rand) fr.Element {
	var x fr.Element
	b := new(big.Int).Rand(rng, fr.Modulus())
	x.SetBigInt(b)
	return x
}

// edge values: 0, 1, 2, p-1, p-2, (p-1)/2, 2^64, 2^128, 2^255 mod p, R mod p (as an integer).
func edgeElems() []fr.Element {
	m := fr.Modulus()
	ints := []*big.Int{
		big.NewInt(0), big.NewInt(1), big.NewInt(2),
		new(big.Int).Sub(m, big.NewInt(1)), new(big.Int).Sub(m, big.NewInt(2)),
		new(big.Int).Rsh(new(big.Int).Sub(m, big.NewInt(1)), 1),
		new(big.Int).Lsh(big.NewInt(1), 64), new(big.Int).Lsh(big.NewInt(1), 128),
		new(big.Int).Mod(new(big.Int).Lsh(big.NewInt(1), 255), m),
		new(big.Int).Mod(new(big.Int).Lsh(big.NewInt(1), 256), m),
	}
	out := make([]fr.Element, len(ints))
	for i, v := range ints {
		out[i].SetBigInt(v)
	}
	return out
}

// inputs of one case. Patterns:
//   - random: uniform a, b, c;
//   - satisfied: uniform a, b and c = a * b (a satisfied R1CS: A*B - C vanishes on the domain,
//     so H is the true quotient, as in a real proof);
//   - edge: every element from the edge values, the rest random, mixed per array;
//   - zero: all zero (H = 0);
//   - maxval: every element p - 1.
func inputs(rng *rand.Rand, nIn int, pattern string) (a, b, c []fr.Element) {
	a = make([]fr.Element, nIn)
	b = make([]fr.Element, nIn)
	c = make([]fr.Element, nIn)
	edge := edgeElems()
	var pm1 fr.Element
	pm1.SetBigInt(new(big.Int).Sub(fr.Modulus(), big.NewInt(1)))
	for i := 0; i < nIn; i++ {
		switch pattern {
		case "random":
			a[i], b[i], c[i] = randElem(rng), randElem(rng), randElem(rng)
		case "satisfied":
			a[i], b[i] = randElem(rng), randElem(rng)
			c[i].Mul(&a[i], &b[i])
		case "edge":
			pick := func() fr.Element {
				if rng.Intn(4) == 0 {
					return randElem(rng)
				}
				return edge[rng.Intn(len(edge))]
			}
			a[i], b[i], c[i] = pick(), pick(), pick()
		case "zero":
		case "maxval":
			a[i], b[i], c[i] = pm1, pm1, pm1
		default:
			panic("unknown pattern " + pattern)
		}
	}
	return
}

type caseSpec struct {
	lg      int
	nIn     int // -1: n, -2: n - 1, -3: n/2 + 3
	pattern string
}

func writeCases(dir string, minlg, maxlg int, seed int64) {
	var specs []caseSpec
	for lg := 0; lg <= 13; lg++ {
		specs = append(specs, caseSpec{lg, -1, "random"}, caseSpec{lg, -2, "satisfied"})
	}
	for _, lg := range []int{1, 4, 9, 10, 11, 12} {
		specs = append(specs, caseSpec{lg, 1, "random"}, caseSpec{lg, -3, "edge"},
			caseSpec{lg, 0, "zero"}, caseSpec{lg, -1, "maxval"}, caseSpec{lg, -1, "edge"})
	}
	for _, lg := range []int{14, 15, 16, 17, 18} {
		specs = append(specs, caseSpec{lg, -1, "random"}, caseSpec{lg, -3, "satisfied"})
	}
	specs = append(specs, caseSpec{20, -2, "satisfied"}, caseSpec{20, -1, "edge"},
		caseSpec{22, -3, "satisfied"}, caseSpec{24, -2, "satisfied"})

	list, err := os.Create(filepath.Join(dir, "cases.txt"))
	must(err)
	defer list.Close()
	rng := rand.New(rand.NewSource(seed))
	for _, s := range specs {
		if s.lg < minlg || s.lg > maxlg {
			continue
		}
		n := 1 << s.lg
		nIn := s.nIn
		switch nIn {
		case -1:
			nIn = n
		case -2:
			nIn = n - 1
		case -3:
			nIn = n/2 + 3
		}
		if nIn > n {
			nIn = n
		}
		name := fmt.Sprintf("lg%02d_n%d_%s", s.lg, nIn, s.pattern)
		domain := fft.NewDomain(uint64(n))
		if domain.Cardinality != uint64(n) {
			panic(fmt.Sprintf("domain of %d has cardinality %d", n, domain.Cardinality))
		}
		a, b, c := inputs(rng, nIn, s.pattern)
		k := consts(domain)
		sub := filepath.Join(dir, name)
		must(os.MkdirAll(sub, 0o755))
		writeElems(filepath.Join(sub, "a.bin"), a)
		writeElems(filepath.Join(sub, "b.bin"), b)
		writeElems(filepath.Join(sub, "c.bin"), c)
		writeElems(filepath.Join(sub, "consts.bin"), k[:])
		ac := append([]fr.Element{}, a...)
		bc := append([]fr.Element{}, b...)
		cc := append([]fr.Element{}, c...)
		h := computeH(ac, bc, cc, domain)
		writeElems(filepath.Join(sub, "h.bin"), h)
		fmt.Fprintf(list, "%s %d %d %s\n", name, s.lg, nIn, s.pattern)
	}
}
