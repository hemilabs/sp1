// Command b0gnarkref writes gnark-crypto reference vectors for the SP1 Metal BN254 headers
// (sp1-gpu/crates/sys/metal/include/bn254/*.h; docs/metal-port/PLAN.md W5 item B0,
// notes/B0.md), and samples SP1's Groth16 proving key in gnark's dump layout.
//
// It uses the gnark-crypto version SP1's gnark-ffi pins (crates/recursion/gnark-ffi/go/go.mod), so
// the arithmetic is the one that produces and consumes SP1's Groth16 proofs. Every element is
// written as gnark holds it in memory: [4]uint64 little-endian limbs, Montgomery form (R = 2^256),
// which is also what ProvingKey.WriteDump writes. Points are gnark G1Affine {X, Y} (64 bytes) and
// G2Affine {X.A0, X.A1, Y.A0, Y.A1} (128 bytes); (0, 0) is infinity.
//
// Usage (offline; GOPATH is env.sh's module cache):
//
//	GOFLAGS=-mod=readonly GOPROXY=off go run . vectors -out DIR [-n N] [-seed S]
//	GOFLAGS=-mod=readonly GOPROXY=off go run . pk -pk groth16_pk.bin -out DIR [-samples K]
//
// vectors: DIR/<name>.bin, raw little-endian, one record per case (layouts in writeVectors).
// pk: DIR/pk_meta.txt (key=value lines) and DIR/pk_<slice>_{raw,export}.bin samples.
package main

import (
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math/big"
	"math/rand"
	"os"
	"path/filepath"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fp"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: b0gnarkref vectors|pk ...")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "vectors":
		fs := flag.NewFlagSet("vectors", flag.ExitOnError)
		out := fs.String("out", "", "output directory")
		n := fs.Int("n", 4096, "random cases per family (edge cases are added)")
		seed := fs.Int64("seed", 1, "random seed")
		fs.Parse(os.Args[2:])
		must(os.MkdirAll(*out, 0o755))
		writeVectors(*out, *n, *seed)
	case "pk":
		fs := flag.NewFlagSet("pk", flag.ExitOnError)
		pk := fs.String("pk", "", "groth16_pk.bin (gnark WriteDump)")
		out := fs.String("out", "", "output directory")
		samples := fs.Int("samples", 4096, "points sampled per slice (first, last and strided)")
		fs.Parse(os.Args[2:])
		must(os.MkdirAll(*out, 0o755))
		samplePk(*pk, *out, *samples)
	default:
		fmt.Fprintln(os.Stderr, "unknown mode", os.Args[1])
		os.Exit(2)
	}
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}

// ---------------------------------------------------------------------------------------------
// Raw (in-memory) encodings
// ---------------------------------------------------------------------------------------------

type sink struct {
	f *os.File
	w *bufio.Writer
}

func create(dir, name string) *sink {
	f, err := os.Create(filepath.Join(dir, name+".bin"))
	must(err)
	return &sink{f, bufio.NewWriterSize(f, 1<<20)}
}

func (s *sink) close() {
	must(s.w.Flush())
	must(s.f.Close())
}

func (s *sink) raw(p unsafe.Pointer, n int) {
	_, err := s.w.Write(unsafe.Slice((*byte)(p), n))
	must(err)
}

func (s *sink) fp(e *fp.Element)      { s.raw(unsafe.Pointer(e), 32) }
func (s *sink) fr(e *fr.Element)      { s.raw(unsafe.Pointer(e), 32) }
func (s *sink) e2(e *bn254.E2)        { s.raw(unsafe.Pointer(e), 64) }
func (s *sink) g1(p *bn254.G1Affine)  { s.raw(unsafe.Pointer(p), 64) }
func (s *sink) g2(p *bn254.G2Affine)  { s.raw(unsafe.Pointer(p), 128) }
func (s *sink) g1j(p *bn254.G1Jac)    { s.raw(unsafe.Pointer(p), 96) }
func (s *sink) g2j(p *bn254.G2Jac)    { s.raw(unsafe.Pointer(p), 192) }
func (s *sink) u32(v uint32)          { must(binary.Write(s.w, binary.LittleEndian, v)) }
func (s *sink) canonical(v [4]uint64) { must(binary.Write(s.w, binary.LittleEndian, v)) }

// ---------------------------------------------------------------------------------------------
// Field vectors
// ---------------------------------------------------------------------------------------------

// Edge values as integers below the modulus m: 0, 1, 2, 3, m-1, m-2, (m-1)/2, (m+1)/2, 2^32-1,
// 2^32, 2^64-1, 2^64, 2^128, 2^192, 2^255 mod m, 2^256 mod m (R: Montgomery limbs R^2 mod m),
// R^-1 mod m (Montgomery limbs 1), single top limbs, and m - 2^k for a few k.
func edgeInts(m *big.Int) []*big.Int {
	one := big.NewInt(1)
	pow := func(k uint) *big.Int { return new(big.Int).Lsh(one, k) }
	sub := func(a, b *big.Int) *big.Int { return new(big.Int).Sub(a, b) }
	mod := func(a *big.Int) *big.Int { return new(big.Int).Mod(a, m) }
	half := new(big.Int).Rsh(m, 1)
	r := mod(pow(256))
	rinv := new(big.Int).ModInverse(r, m)
	vals := []*big.Int{
		big.NewInt(0), big.NewInt(1), big.NewInt(2), big.NewInt(3),
		sub(m, one), sub(m, big.NewInt(2)), half, new(big.Int).Add(half, one),
		sub(pow(32), one), pow(32), sub(pow(64), one), pow(64), pow(128), pow(192),
		mod(pow(255)), r, rinv, mod(sub(pow(256), one)),
		pow(224), sub(pow(253), one), sub(m, pow(32)), sub(m, pow(128)),
	}
	return vals
}

func randInt(rng *rand.Rand, m *big.Int) *big.Int {
	var buf [40]byte
	rng.Read(buf[:])
	return new(big.Int).Mod(new(big.Int).SetBytes(buf[:]), m)
}

// fp/fr files, n2 = len(edge)^2 + n records each:
//
//	<f>_a, <f>_b: inputs (Montgomery); <f>_add, _sub, _mul, _sqr (a^2), _neg (-a), _dbl (2a),
//	_inv (1/a, 0 -> 0, gnark's Inverse), _exp (a^e, e = the canonical integer of b), _canon (a's
//	canonical limbs, [4]uint64 LE: what from_mont returns).
func writeFieldVectors(dir string, n int, seed int64) {
	type ops struct {
		name string
		m    *big.Int
	}
	for _, f := range []ops{{"fp", fp.Modulus()}, {"fr", fr.Modulus()}} {
		rng := rand.New(rand.NewSource(seed))
		edges := edgeInts(f.m)
		var as, bs []*big.Int
		for _, x := range edges {
			for _, y := range edges {
				as = append(as, x)
				bs = append(bs, y)
			}
		}
		for i := 0; i < n; i++ {
			as = append(as, randInt(rng, f.m))
			bs = append(bs, randInt(rng, f.m))
		}
		names := []string{"a", "b", "add", "sub", "mul", "sqr", "neg", "dbl", "inv", "exp", "canon"}
		files := map[string]*sink{}
		for _, nm := range names {
			files[nm] = create(dir, f.name+"_"+nm)
		}
		for i := range as {
			if f.name == "fp" {
				var a, b, t fp.Element
				a.SetBigInt(as[i])
				b.SetBigInt(bs[i])
				files["a"].fp(&a)
				files["b"].fp(&b)
				files["add"].fp(t.Add(&a, &b))
				files["sub"].fp(t.Sub(&a, &b))
				files["mul"].fp(t.Mul(&a, &b))
				files["sqr"].fp(t.Square(&a))
				files["neg"].fp(t.Neg(&a))
				files["dbl"].fp(t.Double(&a))
				files["inv"].fp(t.Inverse(&a))
				files["exp"].fp(t.Exp(a, bs[i]))
				files["canon"].canonical(a.Bits())
			} else {
				var a, b, t fr.Element
				a.SetBigInt(as[i])
				b.SetBigInt(bs[i])
				files["a"].fr(&a)
				files["b"].fr(&b)
				files["add"].fr(t.Add(&a, &b))
				files["sub"].fr(t.Sub(&a, &b))
				files["mul"].fr(t.Mul(&a, &b))
				files["sqr"].fr(t.Square(&a))
				files["neg"].fr(t.Neg(&a))
				files["dbl"].fr(t.Double(&a))
				files["inv"].fr(t.Inverse(&a))
				files["exp"].fr(t.Exp(a, bs[i]))
				files["canon"].canonical(a.Bits())
			}
		}
		for _, s := range files {
			s.close()
		}
	}

	// fp2: components from the fp edge list (a few) and random; ops add sub mul sqr neg dbl inv.
	rng := rand.New(rand.NewSource(seed + 2))
	m := fp.Modulus()
	edges := edgeInts(m)[:10]
	var as, bs []bn254.E2
	mk := func(x, y *big.Int) bn254.E2 {
		var e bn254.E2
		e.A0.SetBigInt(x)
		e.A1.SetBigInt(y)
		return e
	}
	for _, x := range edges {
		for _, y := range edges {
			as = append(as, mk(x, y))
			bs = append(bs, mk(y, x))
		}
	}
	for i := 0; i < n; i++ {
		as = append(as, mk(randInt(rng, m), randInt(rng, m)))
		bs = append(bs, mk(randInt(rng, m), randInt(rng, m)))
	}
	names := []string{"a", "b", "add", "sub", "mul", "sqr", "neg", "dbl", "inv"}
	files := map[string]*sink{}
	for _, nm := range names {
		files[nm] = create(dir, "fp2_"+nm)
	}
	for i := range as {
		a, b := as[i], bs[i]
		var t bn254.E2
		files["a"].e2(&a)
		files["b"].e2(&b)
		files["add"].e2(t.Add(&a, &b))
		files["sub"].e2(t.Sub(&a, &b))
		files["mul"].e2(t.Mul(&a, &b))
		files["sqr"].e2(t.Square(&a))
		files["neg"].e2(t.Neg(&a))
		files["dbl"].e2(t.Double(&a))
		files["inv"].e2(t.Inverse(&a))
	}
	for _, s := range files {
		s.close()
	}
}

// ---------------------------------------------------------------------------------------------
// Curve vectors
// ---------------------------------------------------------------------------------------------

// <g>_p, <g>_q: affine inputs; <g>_add = p + q, <g>_dbl = 2p, <g>_neg = -p (affine);
// <g>_pj: p as a Jacobian point with a random Z (X Z^2, Y Z^3, Z; infinity (1, 1, 0));
// <g>_k: a 32-bit multiplier (u32), <g>_mul = k p (affine).
// Cases: edge pairs over {inf, g, -g, 2g, p0, -p0} (every combination: P + P, P + (-P), inf + P,
// P + inf, inf + inf), then n random pairs, every 8th of them with q = p and every 8th + 1 with
// q = -p.
func writeCurveVectors(dir string, n int, seed int64) {
	rng := rand.New(rand.NewSource(seed + 3))
	r := fr.Modulus()
	_, _, g1, g2 := bn254.Generators()

	{
		var two, p0, ng, n2, np0 bn254.G1Affine
		two.Double(&g1)
		p0.ScalarMultiplication(&g1, randInt(rng, r))
		ng.Neg(&g1)
		n2.Neg(&two)
		np0.Neg(&p0)
		inf := bn254.G1Affine{}
		edge := []bn254.G1Affine{inf, g1, ng, two, n2, p0, np0}
		var ps, qs []bn254.G1Affine
		for _, x := range edge {
			for _, y := range edge {
				ps = append(ps, x)
				qs = append(qs, y)
			}
		}
		for i := 0; i < n; i++ {
			var p, q bn254.G1Affine
			p.ScalarMultiplication(&g1, randInt(rng, r))
			switch i % 8 {
			case 0:
				q = p
			case 1:
				q.Neg(&p)
			default:
				q.ScalarMultiplication(&g1, randInt(rng, r))
			}
			ps = append(ps, p)
			qs = append(qs, q)
		}
		names := []string{"p", "q", "add", "dbl", "neg", "pj", "k", "mul"}
		files := map[string]*sink{}
		for _, nm := range names {
			files[nm] = create(dir, "g1_"+nm)
		}
		for i := range ps {
			p, q := ps[i], qs[i]
			var t bn254.G1Affine
			files["p"].g1(&p)
			files["q"].g1(&q)
			files["add"].g1(t.Add(&p, &q))
			files["dbl"].g1(t.Double(&p))
			files["neg"].g1(t.Neg(&p))
			var pj bn254.G1Jac
			pj.FromAffine(&p)
			if !p.IsInfinity() {
				var z, z2, z3 fp.Element
				z.SetBigInt(randInt(rng, fp.Modulus()))
				if z.IsZero() {
					z.SetOne()
				}
				z2.Square(&z)
				z3.Mul(&z2, &z)
				pj.X.Mul(&pj.X, &z2)
				pj.Y.Mul(&pj.Y, &z3)
				pj.Z.Mul(&pj.Z, &z)
			}
			files["pj"].g1j(&pj)
			k := rng.Uint32()
			if i < 8 {
				k = uint32(i) // 0..7 at the edge cases
			}
			files["k"].u32(k)
			files["mul"].g1(t.ScalarMultiplication(&p, new(big.Int).SetUint64(uint64(k))))
		}
		for _, s := range files {
			s.close()
		}
	}

	{
		var two, p0, ng, n2, np0 bn254.G2Affine
		two.Double(&g2)
		p0.ScalarMultiplication(&g2, randInt(rng, r))
		ng.Neg(&g2)
		n2.Neg(&two)
		np0.Neg(&p0)
		inf := bn254.G2Affine{}
		edge := []bn254.G2Affine{inf, g2, ng, two, n2, p0, np0}
		var ps, qs []bn254.G2Affine
		for _, x := range edge {
			for _, y := range edge {
				ps = append(ps, x)
				qs = append(qs, y)
			}
		}
		for i := 0; i < n; i++ {
			var p, q bn254.G2Affine
			p.ScalarMultiplication(&g2, randInt(rng, r))
			switch i % 8 {
			case 0:
				q = p
			case 1:
				q.Neg(&p)
			default:
				q.ScalarMultiplication(&g2, randInt(rng, r))
			}
			ps = append(ps, p)
			qs = append(qs, q)
		}
		names := []string{"p", "q", "add", "dbl", "neg", "pj", "k", "mul"}
		files := map[string]*sink{}
		for _, nm := range names {
			files[nm] = create(dir, "g2_"+nm)
		}
		for i := range ps {
			p, q := ps[i], qs[i]
			var t bn254.G2Affine
			files["p"].g2(&p)
			files["q"].g2(&q)
			files["add"].g2(t.Add(&p, &q))
			files["dbl"].g2(t.Double(&p))
			files["neg"].g2(t.Neg(&p))
			var pj bn254.G2Jac
			pj.FromAffine(&p)
			if !p.IsInfinity() {
				var z, z2, z3 bn254.E2
				z.A0.SetBigInt(randInt(rng, fp.Modulus()))
				z.A1.SetBigInt(randInt(rng, fp.Modulus()))
				if z.IsZero() {
					z.SetOne()
				}
				z2.Square(&z)
				z3.Mul(&z2, &z)
				pj.X.Mul(&pj.X, &z2)
				pj.Y.Mul(&pj.Y, &z3)
				pj.Z.Mul(&pj.Z, &z)
			}
			files["pj"].g2j(&pj)
			k := rng.Uint32()
			if i < 8 {
				k = uint32(i)
			}
			files["k"].u32(k)
			files["mul"].g2(t.ScalarMultiplication(&p, new(big.Int).SetUint64(uint64(k))))
		}
		for _, s := range files {
			s.close()
		}
	}
}

func writeVectors(dir string, n int, seed int64) {
	writeFieldVectors(dir, n, seed)
	writeCurveVectors(dir, n, seed)
	// The curve constants, for the record (b = 3, b' = 3 / (9 + u)), Montgomery.
	var b1 fp.Element
	b1.SetUint64(3)
	var twist, b2 bn254.E2
	twist.A0.SetUint64(9)
	twist.A1.SetUint64(1)
	b2.Inverse(&twist)
	b2.MulByElement(&b2, &b1)
	s := create(dir, "curve_b")
	s.fp(&b1)
	s.e2(&b2)
	s.close()
}

// ---------------------------------------------------------------------------------------------
// Proving-key sample (gnark ProvingKey.ReadDump's layout, read without loading the slices)
// ---------------------------------------------------------------------------------------------

// countingReader tracks the file offset of what has been consumed.
type countingReader struct {
	r   *bufio.Reader
	off int64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.off += int64(n)
	return n, err
}

func samplePk(path, dir string, samples int) {
	f, err := os.Open(path)
	must(err)
	defer f.Close()
	cr := &countingReader{r: bufio.NewReaderSize(f, 16<<20)}
	meta, err := os.Create(filepath.Join(dir, "pk_meta.txt"))
	must(err)
	defer meta.Close()
	put := func(k string, v interface{}) { fmt.Fprintf(meta, "%s=%v\n", k, v) }

	// Marker (0xdeadbeef as a native uint64), then the domain (fft.Domain.WriteTo).
	var marker uint64
	must(binary.Read(cr, binary.LittleEndian, &marker))
	if marker != 0xdeadbeef {
		panic(fmt.Sprintf("marker %x: not a gnark dump written on a little-endian 64-bit host", marker))
	}
	var domain fft.Domain
	_, err = domain.ReadFrom(cr)
	must(err)
	put("domain_cardinality", domain.Cardinality)

	// The scalar points and counts, through gnark's own decoder (RawEncoding: uncompressed
	// big-endian coordinates with the flag bits), exactly as ReadDump decodes them.
	var alpha, beta, delta bn254.G1Affine
	var g2beta, g2delta bn254.G2Affine
	var nbWires, nbInfA, nbInfB uint64
	dec := bn254.NewDecoder(cr, bn254.NoSubgroupChecks())
	for _, v := range []interface{}{&alpha, &beta, &delta, &g2beta, &g2delta, &nbWires, &nbInfA, &nbInfB} {
		must(dec.Decode(v))
	}
	infA := make([]bool, nbWires)
	infB := make([]bool, nbWires)
	must(dec.Decode(&infA))
	must(dec.Decode(&infB))
	var nbCommitments uint32
	must(dec.Decode(&nbCommitments))
	put("nb_wires", nbWires)
	put("nb_infinity_a", nbInfA)
	put("nb_infinity_b", nbInfB)
	put("nb_commitments", nbCommitments)
	cA, cB := 0, 0
	for i := range infA {
		if infA[i] {
			cA++
		}
		if infB[i] {
			cB++
		}
	}
	put("mask_infinity_a", cA)
	put("mask_infinity_b", cB)

	// Scalars: raw (in memory = dump layout) and SP1's export layout (export_groth16_gpu_data.go
	// writeG1File / writeG2File: RawBytes() with each 32-byte word reversed).
	scal1 := create(dir, "pk_scalars_g1_raw")
	scal1e := create(dir, "pk_scalars_g1_export")
	for _, p := range []*bn254.G1Affine{&alpha, &beta, &delta} {
		scal1.g1(p)
		writeG1Export(scal1e, p)
	}
	scal1.close()
	scal1e.close()
	scal2 := create(dir, "pk_scalars_g2_raw")
	scal2e := create(dir, "pk_scalars_g2_export")
	for _, p := range []*bn254.G2Affine{&g2beta, &g2delta} {
		scal2.g2(p)
		writeG2Export(scal2e, p)
	}
	scal2.close()
	scal2e.close()
	// omega: raw Montgomery and canonical (the metadata file's LE canonical bytes).
	om := create(dir, "pk_omega")
	om.fr(&domain.Generator)
	om.canonical(domain.Generator.Bits())
	om.close()

	// The point slices (unsafe.WriteSlice: u64 LE length, then the raw elements).
	for _, sl := range []struct {
		name string
		size int
	}{{"g1_a", 64}, {"g1_b", 64}, {"g1_z", 64}, {"g1_k", 64}, {"g2_b", 128}} {
		var length uint64
		must(binary.Read(cr, binary.LittleEndian, &length))
		start := cr.off
		put(sl.name+"_len", length)
		put(sl.name+"_offset", start)
		// Sample indices: the first and last samples/4, and the rest strided over the slice.
		pick := map[uint64]bool{}
		q := uint64(samples / 4)
		for i := uint64(0); i < q && i < length; i++ {
			pick[i] = true
			pick[length-1-i] = true
		}
		if rest := uint64(samples) - 2*q; length > 0 && rest > 0 {
			step := length / rest
			if step == 0 {
				step = 1
			}
			for i := uint64(0); i < length; i += step {
				pick[i] = true
			}
		}
		raw := create(dir, "pk_"+sl.name+"_raw")
		exp := create(dir, "pk_"+sl.name+"_export")
		idx := create(dir, "pk_"+sl.name+"_index")
		buf := make([]byte, sl.size)
		infinities, noncanon, offcurve, emitted := 0, 0, 0, 0
		var infIdx []uint64
		for i := uint64(0); i < length; i++ {
			_, err := io.ReadFull(cr, buf)
			must(err)
			if sl.size == 64 {
				p := (*bn254.G1Affine)(unsafe.Pointer(&buf[0]))
				inf, nc := g1Flags(p)
				if inf {
					infinities++
					infIdx = append(infIdx, i)
				}
				if nc {
					noncanon++
				}
				// Every infinity is emitted too, so the GPU sees the slice's edge cases.
				if pick[i] || inf {
					emitted++
					if !inf && !p.IsOnCurve() {
						offcurve++
					}
					raw.raw(unsafe.Pointer(&buf[0]), 64)
					writeG1Export(exp, p)
					idx.u32(uint32(i))
				}
			} else {
				p := (*bn254.G2Affine)(unsafe.Pointer(&buf[0]))
				inf, nc := g2Flags(p)
				if inf {
					infinities++
					infIdx = append(infIdx, i)
				}
				if nc {
					noncanon++
				}
				// Every infinity is emitted too, so the GPU sees the slice's edge cases.
				if pick[i] || inf {
					emitted++
					if !inf && !p.IsOnCurve() {
						offcurve++
					}
					raw.raw(unsafe.Pointer(&buf[0]), 128)
					writeG2Export(exp, p)
					idx.u32(uint32(i))
				}
			}
		}
		raw.close()
		exp.close()
		idx.close()
		put(sl.name+"_infinities", infinities)
		put(sl.name+"_noncanonical", noncanon)
		put(sl.name+"_sampled", emitted)
		if len(infIdx) > 64 {
			infIdx = infIdx[:64]
		}
		put(sl.name+"_infinity_indices", fmt.Sprint(infIdx))
		put(sl.name+"_sample_offcurve", offcurve)
	}
	for i := uint32(0); i < nbCommitments; i++ {
		var length uint64
		must(binary.Read(cr, binary.LittleEndian, &length))
		put(fmt.Sprintf("commitment%d_basis_len", i), length)
		_, err := io.CopyN(io.Discard, cr, int64(length)*64)
		must(err)
		must(binary.Read(cr, binary.LittleEndian, &length))
		put(fmt.Sprintf("commitment%d_basis_exp_sigma_len", i), length)
		_, err = io.CopyN(io.Discard, cr, int64(length)*64)
		must(err)
	}
	put("consumed_bytes", cr.off)
	st, err := f.Stat()
	must(err)
	put("file_bytes", st.Size())
}

func canonicalFp(e *fp.Element) bool {
	// Raw limbs below the modulus (fp.Element's own check on the unconverted words).
	q := fp.Modulus()
	v := new(big.Int)
	w := (*[4]uint64)(unsafe.Pointer(e))
	for i := 3; i >= 0; i-- {
		v.Lsh(v, 64)
		v.Or(v, new(big.Int).SetUint64(w[i]))
	}
	return v.Cmp(q) < 0
}

func g1Flags(p *bn254.G1Affine) (inf, noncanonical bool) {
	return p.X.IsZero() && p.Y.IsZero(), !canonicalFp(&p.X) || !canonicalFp(&p.Y)
}

func g2Flags(p *bn254.G2Affine) (inf, noncanonical bool) {
	inf = p.X.IsZero() && p.Y.IsZero()
	noncanonical = !canonicalFp(&p.X.A0) || !canonicalFp(&p.X.A1) || !canonicalFp(&p.Y.A0) ||
		!canonicalFp(&p.Y.A1)
	return
}

// SP1's writeG1File (export_plonk_data.go): RawBytes(), each 32-byte word byte-reversed.
func writeG1Export(s *sink, p *bn254.G1Affine) {
	raw := p.RawBytes()
	var buf [64]byte
	reverse(buf[0:32], raw[0:32])
	reverse(buf[32:64], raw[32:64])
	_, err := s.w.Write(buf[:])
	must(err)
}

// SP1's writeG2File (export_groth16_gpu_data.go): the same over the 128-byte RawBytes(),
// [X.A1, X.A0, Y.A1, Y.A0].
func writeG2Export(s *sink, p *bn254.G2Affine) {
	raw := p.RawBytes()
	var buf [128]byte
	for i := 0; i < 4; i++ {
		reverse(buf[32*i:32*i+32], raw[32*i:32*i+32])
	}
	_, err := s.w.Write(buf[:])
	must(err)
}

func reverse(dst, src []byte) {
	for i, j := 0, len(src)-1; i < len(src); i, j = i+1, j-1 {
		dst[i] = src[j]
	}
}
