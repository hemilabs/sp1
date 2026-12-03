// gnark_ref: gnark's R1CS solve as the reference for the Metal R1CS solver (SP1 Metal port, item
// B1; sp1-gpu/docs/metal-port/notes/B1.md). Not a Rust crate and not on any production path.
//
// Subcommands (all files little-endian; an Fr element is gnark's fr.Element, [4]uint64 LE = 32
// bytes, Montgomery form unless "canonical"):
//
//	solve <build_dir> <witness.json> <out_dir>
//	    SP1's Groth16 wrap circuit (<build_dir>/groth16_circuit.bin, constraints.json), solved by
//	    gnark for the SP1 witness JSON. Writes inputs.bin (the wires [0, nbPublic+nbSecret): ONE,
//	    then the witness vector, Montgomery: what wires_initial holds before the solve),
//	    wires.bin (all wires, Montgomery), solution_{a,b,c}.bin (canonical, gnark's Bytes()
//	    reversed: emitAbcReference's layout) and ref.txt (counts and SHA-256 of each file).
//
//	synth <out_root>
//	    Small synthetic circuits that use every hint kind the GPU solver knows (bits.nBits,
//	    solver.InvZeroHint and the four koalabear hints), unknowns in R (Div) and O, zero
//	    divisors gnark accepts (DivUnchecked 0/0), linear expressions of hundreds of terms, deep
//	    chains (thousands of layers) and layers of every width around the GPU's run limits. For each
//	    case <out_root>/<case>/: build/groth16_circuit.bin (gnark's R1CS WriteTo, the format
//	    r1cs_solve_plan reads) and the same files as `solve`; for a witness gnark refuses,
//	    expect_fail.txt (gnark's error) and inputs.bin only.
//
// Build offline: GOFLAGS=-mod=readonly GOPROXY=off go build -o <bin> . (env.sh's module cache).
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
	"math/rand"
	"os"
	"path/filepath"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	cs "github.com/consensys/gnark/constraint/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"

	sp1 "github.com/succinctlabs/sp1-recursion-gnark/sp1"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/koalabear"
)

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "[gnark_ref] "+format+"\n", args...)
	os.Exit(2)
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	switch os.Args[1] {
	case "solve":
		if len(os.Args) != 5 {
			usage()
		}
		solveSp1(os.Args[2], os.Args[3], os.Args[4])
	case "synth":
		if len(os.Args) != 3 {
			usage()
		}
		synth(os.Args[2])
	default:
		usage()
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: gnark_ref solve <build_dir> <witness.json> <out_dir>")
	fmt.Fprintln(os.Stderr, "       gnark_ref synth <out_root>")
	os.Exit(1)
}

// ---- Output files ----------------------------------------------------------------------------

type summary struct {
	lines []string
}

func (s *summary) add(format string, args ...any) {
	s.lines = append(s.lines, fmt.Sprintf(format, args...))
}

func (s *summary) write(path string) {
	f, err := os.Create(path)
	if err != nil {
		fail("create %s: %v", path, err)
	}
	for _, l := range s.lines {
		fmt.Fprintln(f, l)
	}
	f.Close()
}

// writeElems writes elems as raw Montgomery limbs, or canonical LE when canonical.
func writeElems(path string, elems []fr.Element, canonical bool) string {
	f, err := os.Create(path)
	if err != nil {
		fail("create %s: %v", path, err)
	}
	h := sha256.New()
	bw := bufio.NewWriterSize(io.MultiWriter(f, h), 1<<20)
	var buf [32]byte
	for i := range elems {
		if canonical {
			raw := elems[i].Bytes() // big-endian canonical
			for j := 0; j < 32; j++ {
				buf[j] = raw[31-j]
			}
		} else {
			for limb := 0; limb < 4; limb++ {
				binary.LittleEndian.PutUint64(buf[limb*8:], elems[i][limb])
			}
		}
		if _, err := bw.Write(buf[:]); err != nil {
			fail("write %s: %v", path, err)
		}
	}
	if err := bw.Flush(); err != nil {
		fail("write %s: %v", path, err)
	}
	f.Close()
	return hex.EncodeToString(h.Sum(nil))
}

// writeSolution writes the reference files of one solve into dir.
func writeSolution(dir string, r *cs.R1CS, w witness.Witness, s *summary) {
	vec, ok := w.Vector().(fr.Vector)
	if !ok {
		fail("witness vector type %T", w.Vector())
	}
	nbInputs := r.GetNbPublicVariables() + r.GetNbSecretVariables()
	if len(vec) != nbInputs-1 {
		fail("witness has %d values, the circuit %d inputs", len(vec), nbInputs-1)
	}
	inputs := make([]fr.Element, nbInputs)
	inputs[0].SetOne()
	copy(inputs[1:], vec)
	s.add("n_inputs=%d", nbInputs)
	s.add("inputs.bin=%s", writeElems(filepath.Join(dir, "inputs.bin"), inputs, false))

	t0 := time.Now()
	sol, err := r.Solve(w)
	if err != nil {
		s.add("expect_fail=1")
		if e := os.WriteFile(filepath.Join(dir, "expect_fail.txt"), []byte(err.Error()+"\n"), 0o644); e != nil {
			fail("write expect_fail.txt: %v", e)
		}
		fmt.Fprintf(os.Stderr, "[gnark_ref] %s: gnark refuses the witness: %v\n", dir, err)
		return
	}
	rs := sol.(*cs.R1CSSolution)
	s.add("gnark_solve_ms=%d", time.Since(t0).Milliseconds())
	s.add("n_wires=%d", len(rs.W))
	s.add("n_constraints=%d", len(rs.A))
	s.add("wires.bin=%s", writeElems(filepath.Join(dir, "wires.bin"), rs.W, false))
	s.add("solution_a.bin=%s", writeElems(filepath.Join(dir, "solution_a.bin"), rs.A, true))
	s.add("solution_b.bin=%s", writeElems(filepath.Join(dir, "solution_b.bin"), rs.B, true))
	s.add("solution_c.bin=%s", writeElems(filepath.Join(dir, "solution_c.bin"), rs.C, true))
}

// ---- solve: SP1's circuit --------------------------------------------------------------------

func solveSp1(buildDir, witnessPath, outDir string) {
	os.Setenv("CONSTRAINTS_JSON", filepath.Join(buildDir, "constraints.json"))
	os.Setenv("GROTH16", "1")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		fail("mkdir %s: %v", outDir, err)
	}
	t0 := time.Now()
	obj := groth16.NewCS(ecc.BN254)
	f, err := os.Open(filepath.Join(buildDir, "groth16_circuit.bin"))
	if err != nil {
		fail("open R1CS: %v", err)
	}
	if _, err := obj.ReadFrom(bufio.NewReaderSize(f, 1<<20)); err != nil {
		fail("read R1CS: %v", err)
	}
	f.Close()
	r := obj.(*cs.R1CS)
	fmt.Fprintf(os.Stderr, "[gnark_ref] R1CS loaded in %s\n", time.Since(t0))

	data, err := os.ReadFile(witnessPath)
	if err != nil {
		fail("read witness: %v", err)
	}
	var input sp1.WitnessInput
	if err := json.Unmarshal(data, &input); err != nil {
		fail("unmarshal witness: %v", err)
	}
	assignment := sp1.NewCircuit(input)
	w, err := frontend.NewWitness(&assignment, ecc.BN254.ScalarField())
	if err != nil {
		fail("new witness: %v", err)
	}
	var s summary
	s.add("case=sp1 %s", witnessPath)
	writeSolution(outDir, r, w, &s)
	s.write(filepath.Join(outDir, "ref.txt"))
	fmt.Fprintf(os.Stderr, "[gnark_ref] done in %s: %s\n", time.Since(t0), outDir)
}

// ---- synth: synthetic circuits ---------------------------------------------------------------

var kbP = big.NewInt(2130706433)

// mixCircuit uses every hint kind and both kinds of solved unknowns (Div: R; Mul: O).
type mixCircuit struct {
	Pub [3]frontend.Variable `gnark:",public"`
	Big []frontend.Variable
	Kb  []frontend.Variable
	// Depth of the final chain; Wide products summed into one long linear expression.
	Depth, Wide int `gnark:"-"`
}

func (c *mixCircuit) Define(api frontend.API) error {
	cmp := api.Compiler()
	n, m := len(c.Big), len(c.Kb)
	acc := api.Add(c.Pub[0], 1)
	api.AssertIsEqual(c.Pub[2], api.Mul(c.Pub[0], c.Pub[1]))
	for i := 0; i < n; i++ {
		x := c.Big[i]
		y := c.Big[(i*7+3)%n]
		k := c.Kb[i%m]
		switch i % 12 {
		case 0:
			acc = api.Mul(acc, x)
		case 1:
			acc = api.Add(api.Mul(x, y, 5), acc)
		case 2:
			acc = api.Div(acc, api.Add(x, 1)) // unknown in R, divisor A
		case 3:
			acc = api.Add(acc, api.IsZero(k), api.IsZero(x)) // InvZeroHint (k may be 0)
		case 4:
			bits := api.ToBinary(x, 254) // nBits, 254 outputs
			acc = api.Add(acc, api.FromBinary(bits[:120]...))
			kb := api.ToBinary(k, 31) // nBits, 31 outputs
			acc = api.Mul(acc, api.Add(kb[0], kb[30], 1))
		case 5:
			v := api.Mul(x, y)
			out, err := cmp.NewHint(koalabear.ReduceHint, 2, v) // 254-bit input
			if err != nil {
				return err
			}
			api.AssertIsEqual(api.Add(api.Mul(out[0], kbP), out[1]), v)
			acc = api.Add(acc, out[1])
		case 6:
			out, err := cmp.NewHint(koalabear.SplitLimbsHint, 2, k) // input < p
			if err != nil {
				return err
			}
			api.AssertIsEqual(api.Add(out[0], api.Mul(out[1], 1<<24)), k)
			acc = api.Mul(acc, api.Add(out[0], out[1], 1))
		case 7:
			out, err := cmp.NewHint(koalabear.InvFHint, 1, x) // full-width input, mod p
			if err != nil {
				return err
			}
			out2, err := cmp.NewHint(koalabear.InvFHint, 1, k) // k may be 0
			if err != nil {
				return err
			}
			acc = api.Add(acc, out[0], out2[0])
		case 8:
			// InvEHint on KoalaBear values and on full-width values (CUDA reduces only the low
			// 64 bits of these; gnark the whole input).
			out, err := cmp.NewHint(koalabear.InvEHint, 4, k, c.Kb[(i+1)%m], c.Kb[(i+2)%m], c.Kb[(i+3)%m])
			if err != nil {
				return err
			}
			out2, err := cmp.NewHint(koalabear.InvEHint, 4, x, y, api.Mul(x, y), k)
			if err != nil {
				return err
			}
			acc = api.Add(acc, out[0], out[1], out[2], out[3], out2[0], out2[3])
		case 9:
			// One long linear expression (> 32 terms per lane set) on the left of a product.
			terms := make([]frontend.Variable, 0, 300)
			for j := 0; j < 300; j++ {
				terms = append(terms, api.Mul(c.Big[(i+j)%n], int64(j*31+7)))
			}
			sum := api.Add(terms[0], terms[1], terms[2:]...)
			acc = api.Mul(sum, acc)
		case 10:
			// 0 / 0: gnark leaves the unknown at 0 (CUDA would store -B); k*0 is 0 when k is 0.
			z := api.Mul(k, 0)
			q := api.DivUnchecked(api.Mul(k, api.IsZero(k)), api.Add(z, api.Mul(k, api.IsZero(k))))
			acc = api.Add(acc, q)
		case 11:
			acc = api.Sub(api.Mul(acc, acc), api.Inverse(api.Add(x, y, 2)))
		}
	}
	for d := 0; d < c.Depth; d++ {
		acc = api.Mul(acc, api.Add(acc, c.Big[d%n]))
	}
	prods := make([]frontend.Variable, 0, c.Wide)
	for w := 0; w < c.Wide; w++ {
		prods = append(prods, api.Mul(c.Big[w%n], c.Big[(w*13+1)%n]))
	}
	if len(prods) >= 2 {
		acc = api.Mul(acc, api.Add(prods[0], prods[1], prods[2:]...))
	}
	api.AssertIsDifferent(acc, c.Pub[1]) // one more InvZero-style constraint pair
	return nil
}

// layersCircuit: stages of independent products whose widths step across the GPU's run limits
// (256 R1Cs, 1024 hint calls), so runs and single layers alternate.
type layersCircuit struct {
	In     []frontend.Variable
	Widths []int `gnark:"-"`
	Hints  []int `gnark:"-"`
}

func (c *layersCircuit) Define(api frontend.API) error {
	prev := c.In
	for s, w := range c.Widths {
		next := make([]frontend.Variable, w)
		for i := 0; i < w; i++ {
			a := prev[i%len(prev)]
			b := prev[(i*5+s+1)%len(prev)]
			next[i] = api.Mul(api.Add(a, s+1), b)
		}
		for i := 0; i < c.Hints[s]; i++ {
			next[i%w] = api.Add(next[i%w], api.IsZero(next[(i+1)%w]))
		}
		prev = next
	}
	return nil
}

func randFr(r *rand.Rand) *big.Int {
	b := make([]byte, 32)
	r.Read(b)
	v := new(big.Int).SetBytes(b)
	return v.Mod(v, fr.Modulus())
}

func randKb(r *rand.Rand, zeroEvery int, i int) *big.Int {
	if zeroEvery > 0 && i%zeroEvery == 0 {
		return big.NewInt(0)
	}
	return big.NewInt(r.Int63n(2130706433))
}

type synthCase struct {
	name    string
	circuit frontend.Circuit
	assign  frontend.Circuit
}

func mixCase(name string, seed int64, n, m, depth, wide int, mutate func(*mixCircuit)) synthCase {
	r := rand.New(rand.NewSource(seed))
	c := &mixCircuit{Big: make([]frontend.Variable, n), Kb: make([]frontend.Variable, m), Depth: depth, Wide: wide}
	a := &mixCircuit{Big: make([]frontend.Variable, n), Kb: make([]frontend.Variable, m), Depth: depth, Wide: wide}
	p0, p1 := randFr(r), randFr(r)
	p2 := new(big.Int).Mul(p0, p1)
	p2.Mod(p2, fr.Modulus())
	a.Pub = [3]frontend.Variable{p0, p1, p2}
	for i := range a.Big {
		a.Big[i] = randFr(r)
	}
	for i := range a.Kb {
		a.Kb[i] = randKb(r, 5, i)
	}
	if mutate != nil {
		mutate(a)
	}
	return synthCase{name, c, a}
}

func layersCase(name string, seed int64) synthCase {
	r := rand.New(rand.NewSource(seed))
	widths := []int{1, 2, 31, 32, 33, 1, 255, 256, 257, 1, 1, 1, 1023, 1024, 1025, 3, 4097, 1, 7, 300, 2, 1, 1, 64}
	hints := []int{0, 1, 0, 32, 0, 1, 255, 0, 257, 1, 0, 1, 1023, 1024, 1025, 0, 4097, 1, 7, 300, 0, 0, 1, 64}
	c := &layersCircuit{In: make([]frontend.Variable, 64), Widths: widths, Hints: hints}
	a := &layersCircuit{In: make([]frontend.Variable, 64), Widths: widths, Hints: hints}
	for i := range a.In {
		a.In[i] = randFr(r)
	}
	return synthCase{name, c, a}
}

func synth(root string) {
	cases := []synthCase{
		mixCase("mix-small", 1, 48, 16, 40, 100, nil),
		mixCase("mix-a", 2, 1200, 64, 3000, 20000, nil),
		mixCase("mix-b", 3, 1200, 64, 3000, 20000, nil),
		layersCase("layers", 4),
		// Witnesses gnark refuses: an unsatisfied assertion, a SplitLimbsHint input >= p, and
		// a non-zero over a zero divisor.
		mixCase("bad-assert", 5, 48, 16, 40, 100, func(a *mixCircuit) {
			v := new(big.Int).Add(a.Pub[2].(*big.Int), big.NewInt(1))
			a.Pub[2] = v.Mod(v, fr.Modulus())
		}),
		mixCase("bad-split", 6, 48, 16, 40, 100, func(a *mixCircuit) {
			for i := range a.Kb {
				if i%5 != 0 {
					a.Kb[i] = new(big.Int).Add(kbP, big.NewInt(int64(i)))
				}
			}
		}),
	}
	for _, sc := range cases {
		dir := filepath.Join(root, sc.name)
		build := filepath.Join(dir, "build")
		if err := os.MkdirAll(build, 0o755); err != nil {
			fail("mkdir %s: %v", build, err)
		}
		t0 := time.Now()
		ccs, err := frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, sc.circuit)
		if err != nil {
			fail("%s: compile: %v", sc.name, err)
		}
		rc := ccs.(*cs.R1CS)
		f, err := os.Create(filepath.Join(build, "groth16_circuit.bin"))
		if err != nil {
			fail("%s: %v", sc.name, err)
		}
		if _, err := rc.WriteTo(f); err != nil {
			fail("%s: write R1CS: %v", sc.name, err)
		}
		f.Close()
		w, err := frontend.NewWitness(sc.assign, ecc.BN254.ScalarField())
		if err != nil {
			fail("%s: witness: %v", sc.name, err)
		}
		var s summary
		s.add("case=%s", sc.name)
		s.add("compile_ms=%d", time.Since(t0).Milliseconds())
		writeSolution(dir, rc, w, &s)
		s.write(filepath.Join(dir, "ref.txt"))
		fmt.Fprintf(os.Stderr, "[gnark_ref] %s: %d constraints in %s\n", sc.name, rc.GetNbConstraints(), time.Since(t0))
	}
}
