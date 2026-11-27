// Command b2gnarkmsm is the CPU MSM reference of the SP1 Metal BN254 MSM
// (sp1-gpu/crates/sys/src/metal/msm.rs; docs/metal-port/PLAN.md W5 item B2, notes/B2.md):
// gnark-crypto's G1/G2 MultiExp, the CPU MSM of SP1's Groth16 prover (gnark-ffi), at the
// gnark-crypto version SP1's gnark-ffi pins (crates/recursion/gnark-ffi/go/go.mod).
//
// Layouts are gnark's in-memory ones (what SP1's GPU hooks receive): G1Affine {X, Y} 64 bytes,
// G2Affine {X.A0, X.A1, Y.A0, Y.A1} 128 bytes, fr.Element 32 bytes, all [4]uint64 LE Montgomery;
// (0, 0) is infinity.
//
// Usage (offline; GOPATH is env.sh's module cache):
//
//	b2gnarkmsm points -curve g1|g2 -n N -seed S -out FILE
//	    N random points k_i * generator (k_i uniform in Fr), raw.
//	b2gnarkmsm msm -curve g1|g2 -points FILE [-poff BYTES] -n N -scalars FILE -out FILE
//	    The affine sum_i scalars[i] * points[i] of N points read at byte offset poff of FILE
//	    (for example a slice of groth16_pk.bin) and N scalars, raw.
//	b2gnarkmsm masks -points groth16_pk.bin -out DIR
//	    The key's InfinityA / InfinityB wire masks (one byte per wire, 1 = the wire's A / B
//	    point is infinity and gnark drops the wire from MSM A / B), as gnark's ReadDump decodes
//	    them: DIR/infinity_a.bin, DIR/infinity_b.bin.
package main

import (
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"runtime"
	"time"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
)

// writeMasks decodes the dump header of a gnark Groth16 key (ProvingKey.WriteDump: marker,
// domain, alpha/beta/delta G1, beta/delta G2, nbWires, nbInfinityA, nbInfinityB, InfinityA,
// InfinityB) and writes the two masks.
func writeMasks(pk, dir string) {
	f, err := os.Open(pk)
	must(err)
	defer f.Close()
	r := bufio.NewReaderSize(f, 16<<20)
	var marker uint64
	must(binary.Read(r, binary.LittleEndian, &marker))
	if marker != 0xdeadbeef {
		panic("not a gnark dump written on a little-endian 64-bit host")
	}
	var domain fft.Domain
	_, err = domain.ReadFrom(r)
	must(err)
	var alpha, beta, delta bn254.G1Affine
	var g2beta, g2delta bn254.G2Affine
	var nbWires, nbInfA, nbInfB uint64
	dec := bn254.NewDecoder(r, bn254.NoSubgroupChecks())
	for _, v := range []interface{}{&alpha, &beta, &delta, &g2beta, &g2delta, &nbWires, &nbInfA, &nbInfB} {
		must(dec.Decode(v))
	}
	infA := make([]bool, nbWires)
	infB := make([]bool, nbWires)
	must(dec.Decode(&infA))
	must(dec.Decode(&infB))
	for name, m := range map[string][]bool{"infinity_a.bin": infA, "infinity_b.bin": infB} {
		b := make([]byte, len(m))
		for i, v := range m {
			if v {
				b[i] = 1
			}
		}
		must(os.WriteFile(dir+"/"+name, b, 0o644))
	}
	fmt.Printf("nb_wires=%d nb_infinity_a=%d nb_infinity_b=%d\n", nbWires, nbInfA, nbInfB)
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}

func readAt(path string, off int64, n int) []byte {
	f, err := os.Open(path)
	must(err)
	defer f.Close()
	buf := make([]byte, n)
	_, err = f.ReadAt(buf, off)
	if err == io.EOF {
		err = nil
	}
	must(err)
	return buf
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: b2gnarkmsm points|msm ...")
		os.Exit(2)
	}
	fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	curve := fs.String("curve", "g1", "g1 or g2")
	n := fs.Int("n", 0, "number of points")
	seed := fs.Int64("seed", 1, "random seed (points)")
	out := fs.String("out", "", "output file")
	points := fs.String("points", "", "points file (msm)")
	poff := fs.Int64("poff", 0, "byte offset of the points in the points file (msm)")
	scalars := fs.String("scalars", "", "scalars file (msm)")
	fs.Parse(os.Args[2:])
	size := 64
	if *curve == "g2" {
		size = 128
	} else if *curve != "g1" {
		panic("curve must be g1 or g2")
	}
	switch os.Args[1] {
	case "masks":
		writeMasks(*points, *out)
	case "points":
		rng := rand.New(rand.NewSource(*seed))
		ks := make([]fr.Element, *n)
		for i := range ks {
			var b [32]byte
			rng.Read(b[:])
			ks[i].SetBytes(b[:])
		}
		var raw []byte
		if size == 64 {
			_, _, g1, _ := bn254.Generators()
			pts := bn254.BatchScalarMultiplicationG1(&g1, ks)
			raw = unsafe.Slice((*byte)(unsafe.Pointer(&pts[0])), len(pts)*64)
		} else {
			_, _, _, g2 := bn254.Generators()
			pts := bn254.BatchScalarMultiplicationG2(&g2, ks)
			raw = unsafe.Slice((*byte)(unsafe.Pointer(&pts[0])), len(pts)*128)
		}
		must(os.WriteFile(*out, raw, 0o644))
	case "msm":
		pb := readAt(*points, *poff, *n*size)
		sb := readAt(*scalars, 0, *n*32)
		sc := unsafe.Slice((*fr.Element)(unsafe.Pointer(&sb[0])), *n)
		cfg := ecc.MultiExpConfig{NbTasks: runtime.NumCPU()}
		t0 := time.Now()
		var res []byte
		if size == 64 {
			pts := unsafe.Slice((*bn254.G1Affine)(unsafe.Pointer(&pb[0])), *n)
			var j bn254.G1Jac
			_, err := j.MultiExp(pts, sc, cfg)
			must(err)
			var a bn254.G1Affine
			a.FromJacobian(&j)
			res = append(res, unsafe.Slice((*byte)(unsafe.Pointer(&a)), 64)...)
		} else {
			pts := unsafe.Slice((*bn254.G2Affine)(unsafe.Pointer(&pb[0])), *n)
			var j bn254.G2Jac
			_, err := j.MultiExp(pts, sc, cfg)
			must(err)
			var a bn254.G2Affine
			a.FromJacobian(&j)
			res = append(res, unsafe.Slice((*byte)(unsafe.Pointer(&a)), 128)...)
		}
		fmt.Fprintf(os.Stderr, "b2gnarkmsm: %s MultiExp of %d terms: %.1f ms (%d tasks)\n", *curve, *n,
			float64(time.Since(t0).Microseconds())/1e3, cfg.NbTasks)
		must(os.WriteFile(*out, res, 0o644))
	default:
		fmt.Fprintln(os.Stderr, "unknown mode", os.Args[1])
		os.Exit(2)
	}
}
