//! X5 (docs/metal-port/PLAN.md section 6): the device challengers of the Metal backend
//! (`sys/metal/include/challenger/challenger.h`) against the CPU challengers the prover uses
//! (Plonky3's `DuplexChallenger<KoalaBear, Poseidon2, 16, 8>` and
//! `MultiField32Challenger<KoalaBear, Bn254Fr, Poseidon2Bn254, 3, 2>`).
//!
//! Each case is a random challenger state (a random CPU prefix of observes and samples, so every
//! pending-input and ready-output count occurs) and a random program of observe / observe_ext /
//! sample / sample_ext / sample_bits / check_witness operations, plus the shapes of the live
//! kernels (3 or 4 observed extension coefficients, then a sampled challenge). The device runs the
//! program through the replay kernels (`sys/metal/kernels/challenger.metal`) and the CPU runs it on
//! a clone; every sample and the final state (sponge, pending inputs, ready outputs, sizes) must
//! be equal. The duplex challenger runs in all four modes the live kernels use (on the device
//! buffers, staged in threadgroup memory, staged in thread memory, the warp-cooperative
//! challenger), MultiField32 on the device buffers (its only live mode).
//!
//! - `*_batch_transcripts_equal_cpu`: `SP1_X5_SEQUENCES` programs (default 10^4) per mode in one
//!   launch, one program per threadgroup over a device table of challengers.
//! - `*_device_challenger_transcripts_equal_cpu`: the live argument shape (and, for the duplex,
//!   the whole challenger API: observe_ext, sample_ext, sample_bits, check_witness; device and
//!   warp modes): Rust's
//!   `DuplexChallenger<F, TaskScope>` / `MultiField32Challenger<F, Bn254Fr, TaskScope>` built with
//!   `FromChallenger`, passed by value (`as_mut_raw()`), read back with `to_host_sync()`.
//! - `repeated_replays_are_identical`: G-DET, 20 replays of the same batch (1000 programs) give
//!   the same output words and final states (sponge, inputs, outputs, sizes), and the first equals
//!   the CPU. `SP1_X5_DET_REPEATS` / `SP1_X5_DET_MODES` (e.g. `2` for the duplex thread copy only)
//!   select a longer stress run.
//! - `duplex_batch_kernel_times` (ignored; SB1's measurement): the batch kernel's time per launch
//!   in each duplex mode, `SP1_X5_TIME_LAUNCHES` launches back to back.
//!
//! The kernels exist on the Metal backend only: with another `SP1_GPU_BACKEND` the tests compile
//! and return at once. Run under `gpu-run --light`.
#![cfg(target_os = "macos")]

use slop_algebra::{AbstractExtensionField, AbstractField, PrimeField32};
use slop_alloc::CpuBackend;
use slop_bn254::{
    outer_perm, Bn254Fr, OuterPerm, OUTER_CHALLENGER_RATE, OUTER_CHALLENGER_STATE_WIDTH,
};
use slop_challenger::{
    CanSample, CanSampleBits, FieldChallenger, FromChallenger, GrindingChallenger,
};
use sp1_gpu_challenger::{DuplexChallenger, KoalaBearDuplexChallenger, MultiField32Challenger};
use sp1_gpu_cudart::sys::challenger::{transcript_replay, TranscriptReplay};
use sp1_gpu_cudart::sys::runtime::KernelPtr;
use sp1_gpu_cudart::{args, DeviceBuffer, TaskScope};
use sp1_hypercube::inner_perm;
use sp1_primitives::{SP1ExtensionField, SP1Field};

type F = SP1Field;
type EF = SP1ExtensionField;
type Mf32 = slop_challenger::MultiField32Challenger<
    F,
    Bn254Fr,
    OuterPerm,
    OUTER_CHALLENGER_STATE_WIDTH,
    OUTER_CHALLENGER_RATE,
>;

const P: u32 = 0x7f00_0001;
/// Threads per threadgroup of the replay kernels.
const BLOCK: usize = 32;
/// Duplex modes: device buffers, threadgroup copy, thread copy, warp challenger.
const DUPLEX_MODES: [u64; 4] = [0, 1, 2, 3];
/// Duplex modes of the single-program kernel (the whole challenger API, the live argument shape):
/// device buffers, warp challenger.
const DUPLEX_SINGLE_MODES: [u64; 2] = [0, 3];
/// MultiField32 mode: device buffers (the only one the live kernels use).
const MF_MODES: [u64; 1] = [0];
/// Lane factor sum of OBSERVE_EXT_WARP_SUM: 1 + 2 + ... + 32.
const WARP_SUM_FACTOR: u32 = 528;

// ---- Programs ----

#[derive(Clone, Debug)]
enum Op {
    Observe(F),
    ObserveExt(EF),
    Sample,
    SampleExt,
    SampleBits(u32),
    CheckWitness(u32, F),
    ObserveExtWarpSum(EF),
    /// `observe_exts_sample_ext`: observe 1-4 extension elements, then sample one.
    ObserveExtsSampleExt(Vec<EF>),
}

/// The canonical coefficients of an extension element, coefficient 0 first.
fn ext_words(x: EF) -> [u32; 4] {
    let c: &[F] = AbstractExtensionField::<F>::as_base_slice(&x);
    [
        c[0].as_canonical_u32(),
        c[1].as_canonical_u32(),
        c[2].as_canonical_u32(),
        c[3].as_canonical_u32(),
    ]
}

/// A program in the kernels' encoding: operations, canonical input values, output word count.
#[derive(Default)]
struct Encoded {
    ops: Vec<u32>,
    values: Vec<u32>,
    outputs: usize,
}

fn encode(program: &[Op], e: &mut Encoded) {
    for op in program {
        match op.clone() {
            Op::Observe(x) => {
                e.ops.push(0);
                e.values.push(x.as_canonical_u32());
            }
            Op::ObserveExt(x) => {
                e.ops.push(1);
                e.values.extend(ext_words(x));
            }
            Op::Sample => {
                e.ops.push(2);
                e.outputs += 1;
            }
            Op::SampleExt => {
                e.ops.push(3);
                e.outputs += 4;
            }
            Op::SampleBits(bits) => {
                e.ops.push(4 | (bits << 8));
                e.outputs += 1;
            }
            Op::CheckWitness(bits, w) => {
                e.ops.push(5 | (bits << 8));
                e.values.push(w.as_canonical_u32());
                e.outputs += 1;
            }
            Op::ObserveExtWarpSum(x) => {
                e.ops.push(6);
                e.values.extend(ext_words(x));
            }
            Op::ObserveExtsSampleExt(xs) => {
                e.ops.push(7 | ((xs.len() as u32) << 8));
                for x in xs {
                    e.values.extend(ext_words(x));
                }
                e.outputs += 4;
            }
        }
    }
}

/// The CPU transcript of `program`: the output words the kernels write.
fn cpu_run<C>(c: &mut C, program: &[Op]) -> Vec<u32>
where
    C: FieldChallenger<F> + CanSampleBits<usize> + GrindingChallenger<Witness = F>,
{
    let mut out = Vec::new();
    for op in program {
        match op.clone() {
            Op::Observe(x) => c.observe(x),
            Op::ObserveExt(x) => c.observe_ext_element(x),
            Op::Sample => out.push(CanSample::<F>::sample(c).as_canonical_u32()),
            Op::SampleExt => {
                let s: EF = c.sample_ext_element();
                out.extend(ext_words(s));
            }
            Op::SampleBits(bits) => out.push(c.sample_bits(bits as usize) as u32),
            Op::CheckWitness(bits, w) => out.push(c.check_witness(bits as usize, w) as u32),
            Op::ObserveExtWarpSum(x) => {
                c.observe_ext_element(x * F::from_canonical_u32(WARP_SUM_FACTOR))
            }
            Op::ObserveExtsSampleExt(xs) => {
                for x in xs {
                    c.observe_ext_element(x);
                }
                let s: EF = c.sample_ext_element();
                out.extend(ext_words(s));
            }
        }
    }
    out
}

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A field element: mostly uniform, sometimes an edge value.
    fn felt(&mut self) -> F {
        match self.below(16) {
            0 => F::zero(),
            1 => F::one(),
            2 => F::from_canonical_u32(P - 1),
            3 => F::from_canonical_u32(P - 2),
            _ => F::from_canonical_u32(self.below(P as u64) as u32),
        }
    }

    fn ext(&mut self) -> EF {
        EF::from_base_slice(&[self.felt(), self.felt(), self.felt(), self.felt()])
    }

    fn op(&mut self) -> Op {
        match self.below(100) {
            0..=29 => Op::Observe(self.felt()),
            30..=49 => Op::ObserveExt(self.ext()),
            50..=64 => Op::Sample,
            65..=79 => Op::SampleExt,
            80..=87 => Op::SampleBits(self.below(31) as u32),
            88..=92 => Op::CheckWitness(self.below(5) as u32, self.felt()),
            93..=96 => {
                Op::ObserveExtsSampleExt((0..1 + self.below(4)).map(|_| self.ext()).collect())
            }
            _ => Op::ObserveExtWarpSum(self.ext()),
        }
    }

    /// A program: random operations, or one of the live kernels' shapes.
    fn program(&mut self) -> Vec<Op> {
        match self.below(8) {
            // interpolateAndObserve / bpCachedInterpolateAndObserve (3 coefficients, alpha) and
            // gkrRoundFinalizeWarp (4 coefficients, the next challenge): as CUDA writes them
            // (observe_ext calls, sample_ext), or as the Metal kernels do (one
            // observe_exts_sample_ext), for a few rounds.
            0 | 1 => {
                let n = 3 + self.below(2) as usize;
                let mut p = Vec::new();
                for _ in 0..1 + self.below(3) {
                    let xs: Vec<EF> = (0..n).map(|_| self.ext()).collect();
                    if self.below(2) == 0 {
                        p.extend(xs.into_iter().map(Op::ObserveExt));
                        p.push(Op::SampleExt);
                    } else {
                        p.push(Op::ObserveExtsSampleExt(xs));
                    }
                }
                p
            }
            // A long absorb (several duplexings), then samples past one output block.
            2 => {
                let n = 1 + self.below(40);
                let mut p: Vec<Op> = (0..n).map(|_| Op::Observe(self.felt())).collect();
                p.extend((0..1 + self.below(12)).map(|_| Op::Sample));
                p
            }
            _ => {
                let n = 1 + self.below(48);
                (0..n).map(|_| self.op()).collect()
            }
        }
    }

    /// A CPU prefix that leaves a challenger in a random state.
    fn prefix<C: FieldChallenger<F>>(&mut self, c: &mut C) {
        for _ in 0..self.below(40) {
            if self.below(3) == 0 {
                let _: F = c.sample();
            } else {
                c.observe(self.felt());
            }
        }
    }
}

fn sequences() -> usize {
    std::env::var("SP1_X5_SEQUENCES").ok().and_then(|v| v.parse().ok()).unwrap_or(10_000)
}

/// `v`, padded to at least one element (a launch argument must be a real buffer).
fn padded<T: Copy>(v: &[T], fill: T) -> Vec<T> {
    if v.is_empty() {
        vec![fill]
    } else {
        v.to_vec()
    }
}

/// The replay kernels, or `None` (and a note) when the build is not the Metal backend.
fn kernels() -> Option<TranscriptReplay> {
    let k = transcript_replay();
    if k.is_none() {
        eprintln!("skipped: the transcript-replay kernels exist on the Metal backend only");
    }
    k
}

/// Reads a device buffer back; on failure, names the device error (a kernel fault word).
fn host<T: Copy + 'static>(k: &TranscriptReplay, b: &DeviceBuffer<T>) -> Vec<T> {
    b.to_host().unwrap_or_else(|e| panic!("readback failed ({e:?}): {:?}", (k.device_error)()))
}

/// G-MEM: the allocator's peak GPU-resident bytes and the device's peak `currentAllocatedSize`
/// (per process: a figure covers every test that ran before it in the same process).
fn print_memory(k: &TranscriptReplay, label: &str) {
    let (resident, device) = (k.memory_peaks)();
    eprintln!(
        "{label}: peak GPU-resident {resident} B (allocator), peak device allocated {device} B"
    );
}

/// Launches `kernel` with `grid` threadgroups of BLOCK threads.
fn launch(scope: &TaskScope, kernel: KernelPtr, grid: usize, args: &[*mut std::ffi::c_void]) {
    unsafe { scope.launch_kernel(kernel, (grid, 1, 1), BLOCK, args, 0).unwrap() };
}

// ---- Final states ----

/// The parts of a duplex state the protocol depends on.
fn duplex_state(
    sponge: &[F],
    input: &[F],
    output: &[F],
    sizes: &[usize],
) -> (Vec<F>, Vec<F>, Vec<F>, Vec<usize>) {
    (sponge.to_vec(), input[..sizes[0]].to_vec(), output[..sizes[1]].to_vec(), sizes.to_vec())
}

fn duplex_expected(c: &KoalaBearDuplexChallenger) -> (Vec<F>, Vec<F>, Vec<F>, Vec<usize>) {
    let g: DuplexChallenger<F, CpuBackend> = c.clone().into();
    duplex_state(&g.sponge_state, &g.input_buffer, &g.output_buffer, &g.buffer_sizes)
}

type Mf32State = (Vec<Bn254Fr>, Vec<F>, Vec<F>, Vec<usize>);

fn mf32_state(sponge: &[Bn254Fr], input: &[F], output: &[F], sizes: &[usize]) -> Mf32State {
    (sponge.to_vec(), input[..sizes[0]].to_vec(), output[..sizes[1]].to_vec(), sizes.to_vec())
}

fn mf32_expected(c: &Mf32) -> Mf32State {
    let g: MultiField32Challenger<F, Bn254Fr, CpuBackend> = c.clone().into();
    mf32_state(&g.sponge_state, &g.input_buffer, &g.output_buffer, &g.buffer_sizes)
}

// ---- Batch (one launch per mode) ----

/// Flat device copies of `n` challengers and the table of their raw pointers.
struct Batch<S> {
    sponge: DeviceBuffer<S>,
    input: DeviceBuffer<F>,
    output: DeviceBuffer<F>,
    sizes: DeviceBuffer<usize>,
    table: DeviceBuffer<u64>,
}

impl<S: Copy + 'static> Batch<S> {
    /// `widths`: elements per challenger of sponge, input, output, sizes.
    fn new(
        scope: &TaskScope,
        sponge: &[S],
        input: &[F],
        output: &[F],
        sizes: &[usize],
        widths: [usize; 4],
        n: usize,
    ) -> Self {
        let mut sponge = DeviceBuffer::from_host_slice(sponge, scope).unwrap();
        let mut input = DeviceBuffer::from_host_slice(input, scope).unwrap();
        let mut output = DeviceBuffer::from_host_slice(output, scope).unwrap();
        let mut sizes = DeviceBuffer::from_host_slice(sizes, scope).unwrap();
        // The raw challenger layout: sponge, input, sizes, output (DuplexChallengerRawMut).
        let mut table = Vec::with_capacity(4 * n);
        for i in 0..n {
            table.push(sponge.as_mut_ptr().wrapping_add(widths[0] * i) as u64);
            table.push(input.as_mut_ptr().wrapping_add(widths[1] * i) as u64);
            table.push(sizes.as_mut_ptr().wrapping_add(widths[3] * i) as u64);
            table.push(output.as_mut_ptr().wrapping_add(widths[2] * i) as u64);
        }
        let table = DeviceBuffer::from_host_slice(&table, scope).unwrap();
        Self { sponge, input, output, sizes, table }
    }
}

/// The programs of a batch, concatenated, with one (op begin, op end, value begin, out begin)
/// entry per program.
fn encode_batch(programs: &[Vec<Op>]) -> (Encoded, Vec<u32>) {
    let mut e = Encoded::default();
    let mut seqs = Vec::with_capacity(4 * programs.len());
    for p in programs {
        let (op0, v0, o0) = (e.ops.len(), e.values.len(), e.outputs);
        encode(p, &mut e);
        seqs.extend([op0 as u32, e.ops.len() as u32, v0 as u32, o0 as u32]);
    }
    (e, seqs)
}

/// Runs the batch kernel over the `seqs.len() / 4` programs; returns the output words.
fn run_batch(
    k: &TranscriptReplay,
    scope: &TaskScope,
    kernel: KernelPtr,
    table: &DeviceBuffer<u64>,
    e: &Encoded,
    seqs: &[u32],
    mode: u64,
) -> Vec<u32> {
    let n = seqs.len() / 4;
    let seqs = DeviceBuffer::from_host_slice(seqs, scope).unwrap();
    let ops = DeviceBuffer::from_host_slice(&padded(&e.ops, 0), scope).unwrap();
    let values = DeviceBuffer::from_host_slice(&padded(&e.values, 0), scope).unwrap();
    let mut out =
        DeviceBuffer::from_host_slice(&vec![0xdead_beefu32; e.outputs.max(1)], scope).unwrap();
    let args = args!(
        table.as_ptr(),
        seqs.as_ptr(),
        ops.as_ptr(),
        values.as_ptr(),
        out.as_mut_ptr(),
        n as u64,
        mode
    );
    launch(scope, kernel, n, &args);
    let mut words = host(k, &out);
    words.truncate(e.outputs);
    words
}

/// Compares the device output words of program `i` with the CPU's.
fn check_outputs(label: &str, i: usize, program: &[Op], device: &[u32], cpu: &[u32]) {
    if device != cpu {
        let first = device.iter().zip(cpu).position(|(a, b)| a != b).unwrap_or(0);
        panic!(
            "{label}: program {i} diverges at output word {first}: device {:#x}, CPU {:#x}\n\
             program: {program:?}",
            device.get(first).copied().unwrap_or(0),
            cpu.get(first).copied().unwrap_or(0)
        );
    }
}

#[test]
fn duplex_batch_transcripts_equal_cpu() {
    let Some(k) = kernels() else { return };
    let n = sequences();
    let mut rng = Rng(0x5eed_0005);
    let starts: Vec<KoalaBearDuplexChallenger> = (0..n)
        .map(|_| {
            let mut c = KoalaBearDuplexChallenger::new(inner_perm());
            rng.prefix(&mut c);
            c
        })
        .collect();
    let programs: Vec<Vec<Op>> = (0..n).map(|_| rng.program()).collect();
    let (e, seqs) = encode_batch(&programs);

    // The CPU transcripts and final states.
    let mut cpu_out = Vec::with_capacity(n);
    let mut cpu_state = Vec::with_capacity(n);
    for (c, p) in starts.iter().zip(&programs) {
        let mut c = c.clone();
        cpu_out.push(cpu_run(&mut c, p));
        cpu_state.push(duplex_expected(&c));
    }

    // The flat start states.
    let (mut sponge, mut input, mut output, mut sizes) = (vec![], vec![], vec![], vec![]);
    for c in &starts {
        let g: DuplexChallenger<F, CpuBackend> = c.clone().into();
        sponge.extend_from_slice(&g.sponge_state);
        input.extend_from_slice(&g.input_buffer);
        output.extend_from_slice(&g.output_buffer);
        sizes.extend_from_slice(&g.buffer_sizes);
    }

    sp1_gpu_cudart::run_sync_in_place(|t| {
        for mode in DUPLEX_MODES {
            let label = format!("duplex batch mode {mode}");
            let b = Batch::new(&t, &sponge, &input, &output, &sizes, [16, 16, 16, 2], n);
            let words = run_batch(
                &k,
                &t,
                unsafe { (k.challenger_replay_duplex_batch)() },
                &b.table,
                &e,
                &seqs,
                mode,
            );
            let (sp, inp, out, sz) =
                (host(&k, &b.sponge), host(&k, &b.input), host(&k, &b.output), host(&k, &b.sizes));
            let mut o = 0;
            for i in 0..n {
                let len = cpu_out[i].len();
                check_outputs(&label, i, &programs[i], &words[o..o + len], &cpu_out[i]);
                o += len;
                let got = duplex_state(
                    &sp[16 * i..16 * i + 16],
                    &inp[16 * i..16 * i + 16],
                    &out[16 * i..16 * i + 16],
                    &sz[2 * i..2 * i + 2],
                );
                assert_eq!(got, cpu_state[i], "{label}: program {i} final state");
            }
            eprintln!("{label}: {n} programs, {} ops, {} output words equal", e.ops.len(), o);
        }
        print_memory(&k, "after the batch");
    })
    .unwrap();
}

#[test]
fn multi_field32_batch_transcripts_equal_cpu() {
    let Some(k) = kernels() else { return };
    let n = sequences();
    let mut rng = Rng(0x5eed_0032);
    let starts: Vec<Mf32> = (0..n)
        .map(|_| {
            let mut c = Mf32::new(outer_perm()).unwrap();
            rng.prefix(&mut c);
            c
        })
        .collect();
    let programs: Vec<Vec<Op>> = (0..n).map(|_| rng.program()).collect();
    let (e, seqs) = encode_batch(&programs);

    let mut cpu_out = Vec::with_capacity(n);
    let mut cpu_state = Vec::with_capacity(n);
    for (c, p) in starts.iter().zip(&programs) {
        let mut c = c.clone();
        cpu_out.push(cpu_run(&mut c, p));
        cpu_state.push(mf32_expected(&c));
    }

    let (mut sponge, mut input, mut output, mut sizes) = (vec![], vec![], vec![], vec![]);
    for c in &starts {
        let g: MultiField32Challenger<F, Bn254Fr, CpuBackend> = c.clone().into();
        sponge.extend_from_slice(&g.sponge_state);
        input.extend_from_slice(&g.input_buffer);
        output.extend_from_slice(&g.output_buffer);
        sizes.extend_from_slice(&g.buffer_sizes);
    }
    assert_eq!(sponge.len(), 3 * n);
    assert_eq!(input.len(), 24 * n);
    assert_eq!(output.len(), 12 * n);

    sp1_gpu_cudart::run_sync_in_place(|t| {
        for mode in MF_MODES {
            let label = format!("MultiField32 batch mode {mode}");
            let b = Batch::new(&t, &sponge, &input, &output, &sizes, [3, 24, 12, 4], n);
            let words = run_batch(
                &k,
                &t,
                unsafe { (k.challenger_replay_multi_field32_batch)() },
                &b.table,
                &e,
                &seqs,
                mode,
            );
            let (sp, inp, out, sz) =
                (host(&k, &b.sponge), host(&k, &b.input), host(&k, &b.output), host(&k, &b.sizes));
            let mut o = 0;
            for i in 0..n {
                let len = cpu_out[i].len();
                check_outputs(&label, i, &programs[i], &words[o..o + len], &cpu_out[i]);
                o += len;
                let got = mf32_state(
                    &sp[3 * i..3 * i + 3],
                    &inp[24 * i..24 * i + 24],
                    &out[12 * i..12 * i + 12],
                    &sz[4 * i..4 * i + 4],
                );
                assert_eq!(got, cpu_state[i], "{label}: program {i} final state");
            }
            eprintln!("{label}: {n} programs, {} ops, {} output words equal", e.ops.len(), o);
        }
        print_memory(&k, "after the batch");
    })
    .unwrap();
}

// ---- The live argument shape (challenger by value, Rust's device challenger types) ----

/// Uploads one program and returns (ops, values, out) device buffers.
fn upload_program(
    scope: &TaskScope,
    e: &Encoded,
) -> (DeviceBuffer<u32>, DeviceBuffer<u32>, DeviceBuffer<u32>) {
    (
        DeviceBuffer::from_host_slice(&padded(&e.ops, 0), scope).unwrap(),
        DeviceBuffer::from_host_slice(&padded(&e.values, 0), scope).unwrap(),
        DeviceBuffer::from_host_slice(&vec![0xdead_beefu32; e.outputs.max(1)], scope).unwrap(),
    )
}

const SINGLE_CASES: usize = 200;

#[test]
fn duplex_device_challenger_transcripts_equal_cpu() {
    let Some(k) = kernels() else { return };
    let mut rng = Rng(0x5eed_1005);
    sp1_gpu_cudart::run_sync_in_place(|t| {
        for mode in DUPLEX_SINGLE_MODES {
            for i in 0..SINGLE_CASES {
                let mut cpu = KoalaBearDuplexChallenger::new(inner_perm());
                rng.prefix(&mut cpu);
                let program = rng.program();
                let mut e = Encoded::default();
                encode(&program, &mut e);

                let mut dev = DuplexChallenger::<F, TaskScope>::from_challenger(&cpu, &t);
                let (ops, values, mut out) = upload_program(&t, &e);
                let args = args!(
                    dev.as_mut_raw(),
                    ops.as_ptr(),
                    values.as_ptr(),
                    out.as_mut_ptr(),
                    e.ops.len() as u64,
                    mode
                );
                launch(&t, unsafe { (k.challenger_replay_duplex)() }, 1, &args);
                let mut words = host(&k, &out);
                words.truncate(e.outputs);
                let back = dev.to_host_sync().unwrap();

                let cpu_words = cpu_run(&mut cpu, &program);
                check_outputs(&format!("duplex mode {mode}"), i, &program, &words, &cpu_words);
                let got = duplex_state(
                    &back.sponge_state,
                    &back.input_buffer,
                    &back.output_buffer,
                    &back.buffer_sizes,
                );
                assert_eq!(got, duplex_expected(&cpu), "duplex mode {mode}: program {i} state");
            }
        }
    })
    .unwrap();
}

#[test]
fn multi_field32_device_challenger_transcripts_equal_cpu() {
    let Some(k) = kernels() else { return };
    let mut rng = Rng(0x5eed_1032);
    sp1_gpu_cudart::run_sync_in_place(|t| {
        for mode in MF_MODES {
            for i in 0..SINGLE_CASES {
                let mut cpu = Mf32::new(outer_perm()).unwrap();
                rng.prefix(&mut cpu);
                let program = rng.program();
                let mut e = Encoded::default();
                encode(&program, &mut e);

                let mut dev =
                    MultiField32Challenger::<F, Bn254Fr, TaskScope>::from_challenger(&cpu, &t);
                let (ops, values, mut out) = upload_program(&t, &e);
                let args = args!(
                    dev.as_mut_raw(),
                    ops.as_ptr(),
                    values.as_ptr(),
                    out.as_mut_ptr(),
                    e.ops.len() as u64,
                    mode
                );
                launch(&t, unsafe { (k.challenger_replay_multi_field32)() }, 1, &args);
                let mut words = host(&k, &out);
                words.truncate(e.outputs);
                let back = dev.to_host_sync().unwrap();

                let cpu_words = cpu_run(&mut cpu, &program);
                check_outputs(
                    &format!("MultiField32 mode {mode}"),
                    i,
                    &program,
                    &words,
                    &cpu_words,
                );
                let got = mf32_state(
                    &back.sponge_state,
                    &back.input_buffer,
                    &back.output_buffer,
                    &back.buffer_sizes,
                );
                assert_eq!(got, mf32_expected(&cpu), "MultiField32 mode {mode}: program {i} state");
            }
        }
    })
    .unwrap();
}

// ---- G-DET ----

#[test]
fn repeated_replays_are_identical() {
    let Some(k) = kernels() else { return };
    const N: usize = 1000;
    let repeats: usize =
        std::env::var("SP1_X5_DET_REPEATS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    // `SP1_X5_DET_MODES`: duplex modes (comma-separated), "mf" for MultiField32; default all.
    let modes = std::env::var("SP1_X5_DET_MODES").unwrap_or_else(|_| "0,1,2,3,mf".into());
    let modes: Vec<&str> = modes.split(',').map(str::trim).collect();
    let mut rng = Rng(0x5eed_0d37);
    let starts: Vec<KoalaBearDuplexChallenger> = (0..N)
        .map(|_| {
            let mut c = KoalaBearDuplexChallenger::new(inner_perm());
            rng.prefix(&mut c);
            c
        })
        .collect();
    let mf_starts: Vec<Mf32> = (0..N)
        .map(|_| {
            let mut c = Mf32::new(outer_perm()).unwrap();
            rng.prefix(&mut c);
            c
        })
        .collect();
    let programs: Vec<Vec<Op>> = (0..N).map(|_| rng.program()).collect();
    let (e, seqs) = encode_batch(&programs);

    // The CPU transcripts and final states (the first replay must equal them).
    let mut cpu = (vec![], vec![]);
    let mut mf_cpu = (vec![], vec![]);
    for ((c, m), p) in starts.iter().zip(&mf_starts).zip(&programs) {
        let (mut c, mut m) = (c.clone(), m.clone());
        cpu.0.extend(cpu_run(&mut c, p));
        cpu.1.push(duplex_expected(&c));
        mf_cpu.0.extend(cpu_run(&mut m, p));
        mf_cpu.1.push(mf32_expected(&m));
    }

    let (mut sp, mut inp, mut out, mut sz) = (vec![], vec![], vec![], vec![]);
    for s in &starts {
        let g: DuplexChallenger<F, CpuBackend> = s.clone().into();
        sp.extend_from_slice(&g.sponge_state);
        inp.extend_from_slice(&g.input_buffer);
        out.extend_from_slice(&g.output_buffer);
        sz.extend_from_slice(&g.buffer_sizes);
    }
    let (mut msp, mut minp, mut mout, mut msz) = (vec![], vec![], vec![], vec![]);
    for s in &mf_starts {
        let g: MultiField32Challenger<F, Bn254Fr, CpuBackend> = s.clone().into();
        msp.extend_from_slice(&g.sponge_state);
        minp.extend_from_slice(&g.input_buffer);
        mout.extend_from_slice(&g.output_buffer);
        msz.extend_from_slice(&g.buffer_sizes);
    }

    sp1_gpu_cudart::run_sync_in_place(|t| {
        for mode in DUPLEX_MODES {
            if !modes.contains(&mode.to_string().as_str()) {
                continue;
            }
            let label = format!("duplex mode {mode}");
            let mut first = None;
            for r in 0..repeats {
                let b = Batch::new(&t, &sp, &inp, &out, &sz, [16, 16, 16, 2], N);
                let words = run_batch(
                    &k,
                    &t,
                    unsafe { (k.challenger_replay_duplex_batch)() },
                    &b.table,
                    &e,
                    &seqs,
                    mode,
                );
                let (s, i, o, z) = (
                    host(&k, &b.sponge),
                    host(&k, &b.input),
                    host(&k, &b.output),
                    host(&k, &b.sizes),
                );
                let got = (words, s, i, o, z);
                match &first {
                    None => {
                        assert_eq!(got.0, cpu.0, "{label}: replay 0 output words differ from CPU");
                        for (n, want) in cpu.1.iter().enumerate() {
                            let state = duplex_state(
                                &got.1[16 * n..16 * n + 16],
                                &got.2[16 * n..16 * n + 16],
                                &got.3[16 * n..16 * n + 16],
                                &got.4[2 * n..2 * n + 2],
                            );
                            assert_eq!(&state, want, "{label}: replay 0 program {n} final state");
                        }
                        first = Some(got);
                    }
                    Some(f) => assert!(*f == got, "{label}: replay {r} differs from replay 0"),
                }
            }
            eprintln!("{label}: {repeats} replays of {N} programs identical and equal to the CPU");
        }
        if modes.contains(&"mf") {
            for mode in MF_MODES {
                let label = format!("MultiField32 mode {mode}");
                let mut first = None;
                for r in 0..repeats {
                    let b = Batch::new(&t, &msp, &minp, &mout, &msz, [3, 24, 12, 4], N);
                    let words = run_batch(
                        &k,
                        &t,
                        unsafe { (k.challenger_replay_multi_field32_batch)() },
                        &b.table,
                        &e,
                        &seqs,
                        mode,
                    );
                    let (s, i, o, z) = (
                        host(&k, &b.sponge),
                        host(&k, &b.input),
                        host(&k, &b.output),
                        host(&k, &b.sizes),
                    );
                    let got = (words, s, i, o, z);
                    match &first {
                        None => {
                            assert_eq!(got.0, mf_cpu.0, "{label}: replay 0 output words differ");
                            for (n, want) in mf_cpu.1.iter().enumerate() {
                                let state = mf32_state(
                                    &got.1[3 * n..3 * n + 3],
                                    &got.2[24 * n..24 * n + 24],
                                    &got.3[12 * n..12 * n + 12],
                                    &got.4[4 * n..4 * n + 4],
                                );
                                assert_eq!(&state, want, "{label}: replay 0 program {n} state");
                            }
                            first = Some(got);
                        }
                        Some(f) => assert!(*f == got, "{label}: replay {r} differs from replay 0"),
                    }
                }
                eprintln!(
                    "{label}: {repeats} replays of {N} programs identical and equal to the CPU"
                );
            }
        }
    })
    .unwrap();
}

/// SB1 measurement (`--ignored --nocapture`, nothing else on the GPU): the duplex batch kernel's
/// time per launch in each mode, `SP1_X5_TIME_LAUNCHES` launches (default 200) back to back on
/// 1000 programs with one readback at the end, three rounds. Mode 3 is the warp challenger (SB1
/// moved its state from threadgroup memory to registers); modes 0-2 run on one thread. The replays
/// keep mutating the states (each is still a valid challenger state), so the outputs are not
/// checked here; the other tests check them.
#[test]
#[ignore = "measurement for the SB1 note"]
fn duplex_batch_kernel_times() {
    let Some(k) = kernels() else { return };
    const N: usize = 1000;
    let launches: usize =
        std::env::var("SP1_X5_TIME_LAUNCHES").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let mut rng = Rng(0x5eed_5b01);
    let starts: Vec<KoalaBearDuplexChallenger> = (0..N)
        .map(|_| {
            let mut c = KoalaBearDuplexChallenger::new(inner_perm());
            rng.prefix(&mut c);
            c
        })
        .collect();
    let programs: Vec<Vec<Op>> = (0..N).map(|_| rng.program()).collect();
    let (e, seqs) = encode_batch(&programs);
    let (mut sp, mut inp, mut out, mut sz) = (vec![], vec![], vec![], vec![]);
    for s in &starts {
        let g: DuplexChallenger<F, CpuBackend> = s.clone().into();
        sp.extend_from_slice(&g.sponge_state);
        inp.extend_from_slice(&g.input_buffer);
        out.extend_from_slice(&g.output_buffer);
        sz.extend_from_slice(&g.buffer_sizes);
    }
    sp1_gpu_cudart::run_sync_in_place(|t| {
        let seqs_d = DeviceBuffer::from_host_slice(&seqs, &t).unwrap();
        let ops = DeviceBuffer::from_host_slice(&padded(&e.ops, 0), &t).unwrap();
        let values = DeviceBuffer::from_host_slice(&padded(&e.values, 0), &t).unwrap();
        let mut words = DeviceBuffer::from_host_slice(&vec![0u32; e.outputs.max(1)], &t).unwrap();
        let kernel = || unsafe { (k.challenger_replay_duplex_batch)() };
        for round in 0..3 {
            for mode in DUPLEX_MODES {
                let b = Batch::new(&t, &sp, &inp, &out, &sz, [16, 16, 16, 2], N);
                let args = args!(
                    b.table.as_ptr(),
                    seqs_d.as_ptr(),
                    ops.as_ptr(),
                    values.as_ptr(),
                    words.as_mut_ptr(),
                    N as u64,
                    mode
                );
                launch(&t, kernel(), N, &args);
                let _ = host(&k, &words);
                let t0 = std::time::Instant::now();
                for _ in 0..launches {
                    launch(&t, kernel(), N, &args);
                }
                let _ = host(&k, &words);
                let us = t0.elapsed().as_secs_f64() * 1e6 / launches as f64;
                eprintln!(
                    "SB1 duplex batch mode {mode} round {round}: {us:.2} us per launch ({N} \
                     programs, {} ops, {launches} launches)",
                    e.ops.len()
                );
            }
        }
    })
    .unwrap();
}
