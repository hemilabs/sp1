//go:build darwin

package sp1

// The Metal GPU Groth16 helper (sp1-gpu docs/metal-port/PLAN.md W5 B5): on macOS the CPU helper
// process (groth16_cpu_helper, the Metal server started as its own helper) can register the
// Metal entry points of sp1-gpu-sys as the GPU prover's hooks before it proves. Then
// ProveGroth16WithR1cs proves with the GPU prover (groth16_gpu.go: computeH and the MSMs on the
// GPU, solve on the GPU R1CS solver where its circuit data is named, else gnark's solver on the
// R1CS read here), checked against the verifying key, and falls back to gnark's CPU prover. Other
// platforms build prove_groth16_isolated_nogpu.go, whose helper never tries the GPU prover.
//
// W6 G16 (notes/G16.md): the helper sets the Metal device up while it reads the R1CS (the host
// arms the hooks on another thread and registers SetGpuSetupWait, which the prover waits on before
// it decides), and reads the proving key after the solve, beside computeH, so that the solve does
// not run with the key's 5.9 GB in the Go heap under the helper's GOMEMLIMIT.

/*
#include <stdint.h>

typedef void (*sp1_g16_wait_fn)(void);

static void sp1_g16_call_wait(uintptr_t f) {
	((sp1_g16_wait_fn)f)();
}
*/
import "C"

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"runtime/debug"
	"sync"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
	"github.com/consensys/gnark-crypto/utils/unsafe"
	"github.com/consensys/gnark/backend/groth16"
	groth16_bn254 "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bn254"
)

// gpuSetupWait is the host's function (a C function pointer; 0 for none) that returns once the
// GPU setup it started on another thread is done: the hooks are then registered (SetGpuHooks), or
// will not be.
var gpuSetupWait struct {
	sync.Mutex
	fn uintptr
}

// SetGpuSetupWait registers the host's wait for its GPU setup (0 unregisters it).
func SetGpuSetupWait(fn uintptr) {
	gpuSetupWait.Lock()
	gpuSetupWait.fn = fn
	gpuSetupWait.Unlock()
}

// gpuSetupPending: whether the host registered a GPU setup still to wait for.
func gpuSetupPending() bool {
	gpuSetupWait.Lock()
	defer gpuSetupWait.Unlock()
	return gpuSetupWait.fn != 0
}

// waitGpuSetup waits for the host's GPU setup, if it registered one, once.
func waitGpuSetup() {
	gpuSetupWait.Lock()
	fn := gpuSetupWait.fn
	gpuSetupWait.fn = 0
	gpuSetupWait.Unlock()
	if fn == 0 {
		return
	}
	start := time.Now()
	C.sp1_g16_call_wait(C.uintptr_t(fn))
	fmt.Printf("Waiting for the GPU setup took %s\n", time.Since(start))
}

// keyAfterSolveEnv set to 0 has the GPU helper read the proving key before the solve, as before
// W6 G16 (for measurement).
const keyAfterSolveEnv = "SP1_METAL_GROTH16_KEY_AFTER_SOLVE"

func keyAfterSolve() bool { return os.Getenv(keyAfterSolveEnv) != "0" }

// provesWithKeyReadLate: whether ProveGroth16WithR1cs leaves reading the proving key to the GPU
// prover, which reads it after the solve: the GPU prover is armed or being set up, and
// SP1_METAL_GROTH16_KEY_AFTER_SOLVE is not 0. Where it then does not prove after all, the caller
// reads the key for gnark's CPU prover.
func provesWithKeyReadLate() bool {
	return keyAfterSolve() && (gpuSetupPending() || useGpuProver())
}

// parallelReadMin is the smallest read parallelReader splits, and parallelReadChunk the size of
// each part: ReadDump reads each of the key's point slices (0.8-2.0 GB) with one read, which
// bufio passes through whole.
const (
	parallelReadMin   = 64 << 20
	parallelReadChunk = 32 << 20
	parallelReaders   = 8
)

// parallelReader reads a file in order, as the file itself does, but splits each large read into
// parallel reads at their offsets, so that the copies from the page cache and the faults of the
// fresh destination pages run on several cores: the bytes read are the same.
type parallelReader struct {
	f   *os.File
	off int64
	// The smallest read split and the least size of a part (parallelReadMin, parallelReadChunk;
	// lower in tests).
	min, chunk int
}

func newParallelReader(f *os.File) io.Reader {
	return &parallelReader{f: f, min: parallelReadMin, chunk: parallelReadChunk}
}

// readFullAt reads len(p) bytes at off; io.ErrUnexpectedEOF if the file ends before.
func readFullAt(f *os.File, p []byte, off int64) (int, error) {
	n, err := f.ReadAt(p, off)
	if n == len(p) {
		return n, nil
	}
	if err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return n, err
}

func (r *parallelReader) Read(p []byte) (int, error) {
	if len(p) < r.min {
		n, err := r.f.ReadAt(p, r.off)
		r.off += int64(n)
		if n > 0 && err == io.EOF {
			err = nil
		}
		return n, err
	}
	chunk := max(r.chunk, (len(p)+parallelReaders-1)/parallelReaders)
	chunk = min(chunk, len(p))
	parts := (len(p) + chunk - 1) / chunk
	ns := make([]int, parts)
	errs := make([]error, parts)
	var wg sync.WaitGroup
	sem := make(chan struct{}, parallelReaders)
	for i := 0; i < parts; i++ {
		lo := i * chunk
		hi := min(lo+chunk, len(p))
		wg.Add(1)
		sem <- struct{}{}
		go func(i, lo, hi int) {
			defer wg.Done()
			defer func() { <-sem }()
			ns[i], errs[i] = readFullAt(r.f, p[lo:hi], r.off+int64(lo))
		}(i, lo, hi)
	}
	wg.Wait()
	// What was read in order: the parts up to the first short one. The file ending there is
	// io.EOF only when nothing was read, as for any reader.
	n := 0
	var err error
	for i := 0; i < parts && err == nil; i++ {
		n += ns[i]
		err = errs[i]
	}
	r.off += int64(n)
	if err == io.ErrUnexpectedEOF {
		if n > 0 {
			return n, nil
		}
		return 0, io.EOF
	}
	return n, err
}

// parallelKeyReadEnv set to 0 reads the proving key in order, as before W6 G16 (for
// measurement).
const parallelKeyReadEnv = "SP1_METAL_GROTH16_PARALLEL_KEY_READ"

// readPkDomain reads the evaluation domain at the start of the proving key dump in path (what
// ReadDump reads first), without the rest.
func readPkDomain(path string) (*fft.Domain, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := bufio.NewReader(f)
	if err := unsafe.ReadMarker(r); err != nil {
		return nil, fmt.Errorf("read marker: %w", err)
	}
	var domain fft.Domain
	if _, err := domain.ReadFrom(r); err != nil {
		return nil, fmt.Errorf("read domain: %w", err)
	}
	return &domain, nil
}

// proveWithR1csOnGpu is the GPU prover's proof for ProveGroth16WithR1cs, or nil where no GPU hooks
// are registered (useGpuProver) or the GPU proof failed or did not verify (gnark's CPU prover then
// proves). Where the key is read after the solve, it takes the R1CS (*r1cs is then nil; the
// caller reads it again from r1csPath for a CPU proof) and drops it once solved.
func proveWithR1csOnGpu(dataDir string, r1cs *constraint.ConstraintSystem, r1csPath string, pk *provingKeyFile, fullWitness witness.Witness) groth16.Proof {
	waitGpuSetup()
	if !useGpuProver() {
		return nil
	}
	bn, ok := (*r1cs).(*cs.R1CS)
	if !ok {
		fmt.Printf("GPU Groth16 prover not used (an R1CS of type %T), proving on the CPU\n", *r1cs)
		return nil
	}
	meta, err := r1csMetaOf(bn)
	if err != nil {
		fmt.Printf("GPU Groth16 prover not used (%v), proving on the CPU\n", err)
		return nil
	}
	circuit := &groth16Circuit{dataDir: dataDir, meta: meta, r1cs: bn}
	if os.Getenv(helperFreeOsMemoryEnv) != "0" {
		beforeGpuMsms = returnFreedHeapToOs
		defer func() { beforeGpuMsms = nil }()
	}
	if os.Getenv(parallelKeyReadEnv) != "0" {
		pk.reader = newParallelReader
	}
	var key groth16.ProvingKey
	if keyAfterSolve() {
		domain, err := readPkDomain(pk.path)
		if err != nil {
			fmt.Printf("GPU Groth16 prover: the proving key's domain is unreadable (%v); reading the key now\n", err)
			key = pk.get()
		} else {
			circuit.domain = domain
			circuit.readPk = func() (*groth16_bn254.ProvingKey, error) {
				key, ok := pk.get().(*groth16_bn254.ProvingKey)
				if !ok {
					return nil, fmt.Errorf("a proving key of type %T", pk.get())
				}
				return key, nil
			}
			circuit.loadR1cs = func() (*cs.R1CS, error) {
				r, err := readR1cs(r1csPath)
				if err != nil {
					return nil, err
				}
				r1cs, ok := r.(*cs.R1CS)
				if !ok {
					return nil, fmt.Errorf("an R1CS of type %T", r)
				}
				return r1cs, nil
			}
			circuit.dropR1csAfterSolve = true
			*r1cs = nil
		}
	} else {
		key = pk.get()
	}
	return proveGroth16OnGpu(circuit, key, fullWitness)
}

// helperFreeOsMemoryEnv set to 0 keeps the helper from returning its freed Go heap to the OS
// before the MSMs (returnFreedHeapToOs), for measurement.
const helperFreeOsMemoryEnv = "SP1_METAL_GROTH16_FREE_OS_MEMORY"

// returnFreedHeapToOs collects garbage and returns the freed Go heap to the OS before the MSMs,
// where the Metal buffers come on top of the Go heap: under the helper's GOMEMLIMIT Go otherwise
// keeps the solver's freed pages, up to the limit, and the helper's footprint peaked at the limit
// plus the MSMs' buffers in some runs (sp1-gpu docs/metal-port/notes/B5.md, fix round 2).
func returnFreedHeapToOs() {
	start := time.Now()
	debug.FreeOSMemory()
	fmt.Printf("Returning the freed Go heap to the OS took %s\n", time.Since(start))
}
