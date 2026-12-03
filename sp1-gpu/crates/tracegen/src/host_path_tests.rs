//! G0 (docs/metal-port/PLAN.md §6 W2): the chips that the Metal tracegen gate sends to the host
//! (Global and the recursion chips) get CPU-identical traces there, and the gate routes them as
//! the generators partition them.
//!
//! The host path of both generators writes a chip's trace with `generate_trace_into` /
//! `generate_preprocessed_trace_into` into a slice of a reused pinned buffer
//! (`sp1-gpu-jagged-tracegen` `HostMainTracegenJob::run`, `host_preprocessed_tracegen`), or
//! calls `generate_trace` (`CudaTraceGenerator`). The buffer holds the previous shard's traces, so
//! a chip that leaves a cell unwritten would leak stale data into the trace. These tests fill the
//! slice with two different poison values and require both results to equal the CPU prover's
//! `generate_trace` / `generate_preprocessed_trace` (sp1-hypercube `prover/trace.rs`), and the
//! Global chip's cumulative sum (a public value) to be the same.

use std::mem::MaybeUninit;

use rand::{rngs::StdRng, Rng, SeedableRng};
use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use slop_symmetric::Permutation;
use sp1_core_executor::events::GlobalInteractionEvent;
use sp1_core_machine::global::GlobalChip;
use sp1_core_machine::riscv::RiscvAir;
use sp1_hypercube::air::MachineAir;
use sp1_hypercube::{Machine, MachineRecord};
use sp1_recursion_executor::{
    Address, AnalyzedInstruction, BaseAluEvent, BaseAluInstr, BaseAluIo, BaseAluOpcode, BasicBlock,
    Block, ExecutionRecord, ExtAluEvent, ExtAluInstr, ExtAluIo, ExtAluOpcode, ExtFeltEvent,
    ExtFeltInstr, Instruction, Poseidon2Event, Poseidon2Instr, Poseidon2Io,
    Poseidon2LinearLayerInstr, Poseidon2LinearLayerIo, Poseidon2SBoxInstr, Poseidon2SBoxIo,
    PrefixSumChecksEvent, RawProgram, RecursionProgram, RootProgram, SelectEvent, SelectInstr,
    SelectIo, SeqBlock, PERMUTATION_WIDTH,
};
use sp1_recursion_machine::RecursionAir;

use crate::tracegen_gate::{metal_gpu_tracegen_allowed, METAL_GATED_CHIPS, METAL_GPU_TRACEGEN_VAR};
use crate::{CudaTracegenAir, F};

type EF = slop_algebra::extension::BinomialExtensionField<F, 4>;

/// Compress/shrink use degree 3 with 2 var events per row, wrap degree 3 with 1
/// (`crates/prover/src/components.rs`); the wide machine has every recursion chip.
type CompressAir = RecursionAir<F, 3, 2>;
type WrapAir = RecursionAir<F, 3, 1>;

/// Event counts: empty, one, around a 32-row boundary, and a larger shard.
const SIZES: [usize; 6] = [0, 1, 31, 32, 33, 1000];

/// Two poison values for the reused buffer, neither of which a trace cell plausibly equals by
/// chance everywhere.
fn poisons() -> [F; 2] {
    [F::from_canonical_u32(0x7eadbeef % F::ORDER_U32), F::from_canonical_u32(0x1234567)]
}

fn assume_init(buf: Vec<MaybeUninit<F>>) -> Vec<F> {
    // SAFETY: every element was initialised with a poison value before the trace was written.
    buf.into_iter().map(|x| unsafe { x.assume_init() }).collect()
}

/// The main trace of `air` as the host path writes it into a reused buffer holding `poison`.
fn host_main_trace<A: MachineAir<F>>(air: &A, record: &A::Record, poison: F) -> Vec<F> {
    let len = air.num_rows(record).unwrap() * air.width();
    let mut buf = vec![MaybeUninit::new(poison); len];
    air.generate_trace_into(record, &mut A::Record::default(), &mut buf);
    assume_init(buf)
}

/// The preprocessed trace of `air` as the host path writes it into a reused buffer.
fn host_preprocessed_trace<A: MachineAir<F>>(
    air: &A,
    program: &A::Program,
    poison: F,
) -> Option<Vec<F>> {
    let height = air.preprocessed_num_rows(program)?;
    let mut buf = vec![MaybeUninit::new(poison); height * air.preprocessed_width()];
    air.generate_preprocessed_trace_into(program, &mut buf);
    Some(assume_init(buf))
}

fn first_diff(a: &[F], b: &[F], width: usize) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => {
            format!("first diff at row {} col {}: {} vs {}", i / width, i % width, a[i], b[i])
        }
        None => format!("lengths {} vs {}", a.len(), b.len()),
    }
}

/// Checks every main trace of `machine`'s chips that `record` includes; returns how many chips
/// were checked.
fn check_main_traces<A: MachineAir<F>>(machine: &Machine<F, A>, record: &A::Record) -> usize {
    let mut checked = 0;
    for chip in machine.chips() {
        let air = chip.air.as_ref();
        if !METAL_GATED_CHIPS.contains(&air.name()) || !air.included(record) {
            continue;
        }
        let cpu = air.generate_trace(record, &mut A::Record::default()).values;
        for poison in poisons() {
            let host = host_main_trace(air, record, poison);
            assert!(
                host == cpu,
                "{} main trace: {}",
                air.name(),
                first_diff(&host, &cpu, air.width())
            );
        }
        checked += 1;
    }
    checked
}

fn check_preprocessed_traces<A: MachineAir<F>>(
    machine: &Machine<F, A>,
    program: &A::Program,
) -> usize {
    let mut checked = 0;
    for chip in machine.chips() {
        let air = chip.air.as_ref();
        if !METAL_GATED_CHIPS.contains(&air.name()) {
            continue;
        }
        let cpu = air.generate_preprocessed_trace(program).map(|t| t.values);
        for poison in poisons() {
            let host = host_preprocessed_trace(air, program, poison);
            assert_eq!(host.is_some(), cpu.is_some(), "{}", air.name());
            if let (Some(host), Some(cpu)) = (&host, &cpu) {
                assert!(
                    host == cpu,
                    "{} preprocessed trace: {}",
                    air.name(),
                    first_diff(host, cpu, air.preprocessed_width())
                );
            }
        }
        checked += usize::from(cpu.is_some());
    }
    checked
}

fn block(rng: &mut StdRng) -> Block<F> {
    Block(rng.gen())
}

fn recursion_record(rng: &mut StdRng, n: usize) -> ExecutionRecord<F> {
    let base_alu_events = (0..n)
        .map(|_| {
            let (in1, in2): (F, F) = (rng.gen(), rng.gen());
            let out = match rng.gen_range(0..4) {
                0 => in1 + in2,
                1 => in1 - in2,
                2 => in1 * in2,
                _ => in1 / if in2.is_zero() { F::one() } else { in2 },
            };
            BaseAluEvent { out, in1, in2 }
        })
        .collect();
    let ext_alu_events = (0..n)
        .map(|_| {
            let (b1, b2) = (block(rng), block(rng));
            let (in1, in2): (EF, EF) = (b1.ext(), b2.ext());
            let out = match rng.gen_range(0..4) {
                0 => in1 + in2,
                1 => in1 - in2,
                2 => in1 * in2,
                _ => in1 / if in2.is_zero() { EF::one() } else { in2 },
            };
            ExtAluEvent { out: Block::from(out.as_base_slice()), in1: b1, in2: b2 }
        })
        .collect();
    let poseidon2_events = (0..n)
        .map(|_| {
            let input = rng.gen();
            Poseidon2Event { input, output: sp1_hypercube::inner_perm().permute(input) }
        })
        .collect();
    let poseidon2_linear_layer_events = (0..n)
        .map(|_| Poseidon2LinearLayerIo {
            input: core::array::from_fn(|_| block(rng)),
            output: core::array::from_fn(|_| block(rng)),
        })
        .collect();
    let poseidon2_sbox_events = (0..n)
        .map(|_| {
            let input = block(rng);
            let output = Block(core::array::from_fn(|i| input.0[i].exp_const_u64::<7>()));
            Poseidon2SBoxIo { input, output }
        })
        .collect();
    let ext_felt_conversion_events = (0..n).map(|_| ExtFeltEvent { input: block(rng) }).collect();
    let select_events = (0..n)
        .map(|_| {
            let bit = F::from_bool(rng.gen());
            let (in1, in2) = (rng.gen(), rng.gen());
            let (out1, out2) = if bit.is_one() { (in1, in2) } else { (in2, in1) };
            SelectEvent { bit, out1, out2, in1, in2 }
        })
        .collect();
    let prefix_sum_checks_events = (0..n)
        .map(|_| PrefixSumChecksEvent {
            x1: rng.gen(),
            x2: block(rng),
            zero: rng.gen(),
            one: block(rng),
            acc: block(rng),
            new_acc: block(rng),
            field_acc: rng.gen(),
            new_field_acc: rng.gen(),
        })
        .collect();
    ExecutionRecord {
        base_alu_events,
        ext_alu_events,
        poseidon2_events,
        poseidon2_linear_layer_events,
        poseidon2_sbox_events,
        ext_felt_conversion_events,
        select_events,
        prefix_sum_checks_events,
        ..Default::default()
    }
}

fn recursion_instr(rng: &mut StdRng, kind: usize) -> AnalyzedInstruction<F> {
    let addr = |rng: &mut StdRng| Address(rng.gen());
    let instr = match kind {
        0 => Instruction::BaseAlu(BaseAluInstr {
            opcode: [
                BaseAluOpcode::AddF,
                BaseAluOpcode::SubF,
                BaseAluOpcode::MulF,
                BaseAluOpcode::DivF,
            ][rng.gen_range(0..4)],
            mult: rng.gen(),
            addrs: BaseAluIo { out: addr(rng), in1: addr(rng), in2: addr(rng) },
        }),
        1 => Instruction::ExtAlu(ExtAluInstr {
            opcode: [
                ExtAluOpcode::AddE,
                ExtAluOpcode::SubE,
                ExtAluOpcode::MulE,
                ExtAluOpcode::DivE,
            ][rng.gen_range(0..4)],
            mult: rng.gen(),
            addrs: ExtAluIo { out: addr(rng), in1: addr(rng), in2: addr(rng) },
        }),
        2 => Instruction::Poseidon2(Box::new(Poseidon2Instr {
            addrs: Poseidon2Io {
                input: rng.gen::<[F; PERMUTATION_WIDTH]>().map(Address),
                output: rng.gen::<[F; PERMUTATION_WIDTH]>().map(Address),
            },
            mults: rng.gen(),
        })),
        3 => Instruction::Poseidon2LinearLayer(Box::new(Poseidon2LinearLayerInstr {
            addrs: Poseidon2LinearLayerIo {
                input: core::array::from_fn(|_| addr(rng)),
                output: core::array::from_fn(|_| addr(rng)),
            },
            mults: core::array::from_fn(|_| F::one()),
            external: rng.gen(),
        })),
        4 => Instruction::Poseidon2SBox(Poseidon2SBoxInstr {
            addrs: Poseidon2SBoxIo { input: addr(rng), output: addr(rng) },
            mults: F::one(),
            external: rng.gen(),
        }),
        5 => Instruction::ExtFelt(ExtFeltInstr {
            addrs: core::array::from_fn(|_| addr(rng)),
            mults: rng.gen(),
            ext2felt: rng.gen(),
        }),
        _ => Instruction::Select(SelectInstr {
            addrs: SelectIo {
                bit: addr(rng),
                out1: addr(rng),
                out2: addr(rng),
                in1: addr(rng),
                in2: addr(rng),
            },
            mult1: rng.gen(),
            mult2: rng.gen(),
        }),
    };
    AnalyzedInstruction::new(instr, rng.gen())
}

/// A program with `n` instructions of each kind that has a preprocessed trace, interleaved.
fn recursion_program(rng: &mut StdRng, n: usize) -> RecursionProgram<F> {
    let instrs = (0..n).flat_map(|_| 0..7).map(|kind| recursion_instr(rng, kind)).collect();
    // SAFETY: the program is never executed; preprocessed tracegen does not need its invariants.
    unsafe {
        RecursionProgram::new_unchecked(RootProgram {
            inner: RawProgram { seq_blocks: vec![SeqBlock::Basic(BasicBlock { instrs })] },
            total_memory: 0,
            shape: None,
            event_counts: Default::default(),
        })
    }
}

fn global_record(rng: &mut StdRng, n: usize) -> sp1_core_executor::ExecutionRecord {
    let global_interaction_events = (0..n)
        .map(|_| GlobalInteractionEvent {
            message: core::array::from_fn(|_| rng.gen::<F>().as_canonical_u32()),
            is_receive: rng.gen(),
            kind: rng.gen_range(0..(1 << 6)),
        })
        .collect();
    sp1_core_executor::ExecutionRecord { global_interaction_events, ..Default::default() }
}

#[test]
fn recursion_host_main_traces_equal_cpu() {
    let mut rng = StdRng::seed_from_u64(0x6000);
    for n in SIZES {
        let record = recursion_record(&mut rng, n);
        let wide = check_main_traces(&CompressAir::machine_wide_with_all_chips(), &record);
        let compress = check_main_traces(&CompressAir::compress_machine(), &record);
        let wrap = check_main_traces(&WrapAir::wrap_machine(), &record);
        // The recursion chips are always included, so an empty record checks their padding.
        assert_eq!(wide, 8, "n={n}");
        assert_eq!((compress, wrap), (5, 6), "n={n}");
    }
}

#[test]
fn recursion_host_preprocessed_traces_equal_cpu() {
    let mut rng = StdRng::seed_from_u64(0x6001);
    for n in SIZES {
        let program = recursion_program(&mut rng, n);
        // All 8 have a preprocessed trace (PrefixSumChecks' is host-only on every backend).
        assert_eq!(
            check_preprocessed_traces(&CompressAir::machine_wide_with_all_chips(), &program),
            8,
            "n={n}"
        );
        let compress = check_preprocessed_traces(&CompressAir::compress_machine(), &program);
        let wrap = check_preprocessed_traces(&WrapAir::wrap_machine(), &program);
        assert_eq!((compress, wrap), (5, 6), "n={n}");
    }
}

#[test]
fn global_host_trace_and_cumulative_sum_equal_cpu() {
    let mut rng = StdRng::seed_from_u64(0x6002);
    let air = RiscvAir::<F>::Global(GlobalChip);
    for n in SIZES.into_iter().chain([512, 513, 1 << 15, (1 << 15) + 1]) {
        let cpu_record = global_record(&mut rng, n);
        let cpu = air.generate_trace(&cpu_record, &mut Default::default()).values;
        let cpu_sum = *cpu_record.global_cumulative_sum.lock().unwrap();
        let cpu_public_values = cpu_record.public_values::<F>();
        for poison in poisons() {
            let record = sp1_core_executor::ExecutionRecord {
                global_interaction_events: cpu_record.global_interaction_events.clone(),
                ..Default::default()
            };
            let host = host_main_trace(&air, &record, poison);
            assert!(
                host == cpu,
                "Global n={n}: {}",
                first_diff(&host, &cpu, slop_air::BaseAir::<F>::width(&air))
            );
            assert_eq!(*record.global_cumulative_sum.lock().unwrap(), cpu_sum, "n={n}");
            assert_eq!(record.public_values::<F>(), cpu_public_values, "n={n}");
        }
    }
}

/// The gated chips as the generators see them (`supports_device_*` on the machine's AIR enum,
/// which `tracegen/src/lib.rs` and `jagged_tracegen/src/lib.rs` partition on).
fn gated_airs_device_flags() -> Vec<(String, bool, bool)> {
    let mut out = Vec::new();
    let mut push = |name: &str, main: bool, prep: bool| {
        if METAL_GATED_CHIPS.contains(&name) {
            out.push((name.to_string(), main, prep));
        }
    };
    for chip in CompressAir::machine_wide_with_all_chips().chips() {
        let air = chip.air.as_ref();
        push(
            air.name(),
            air.supports_device_main_tracegen(),
            air.supports_device_preprocessed_tracegen(),
        );
    }
    let global = RiscvAir::<F>::Global(GlobalChip);
    push(
        global.name(),
        global.supports_device_main_tracegen(),
        global.supports_device_preprocessed_tracegen(),
    );
    out
}

/// Checks the device flags of every gated chip against `allowed` (on Metal) or `true` (on the
/// other backends, unchanged by G0).
fn check_routing(allowed: &[&str]) {
    let flags = gated_airs_device_flags();
    let names: Vec<_> = flags.iter().map(|(n, ..)| n.as_str()).collect();
    assert_eq!(names.len(), METAL_GATED_CHIPS.len(), "{names:?}");
    for (name, main, prep) in flags {
        // Metal arm (docs/metal-port/PLAN.md H3, G0): device only when listed; elsewhere always.
        let device = sp1_gpu_cudart::sys::BACKEND != "metal" || allowed.contains(&name.as_str());
        assert_eq!(main, device, "{name} main");
        // Global has no preprocessed trace and PrefixSumChecks has no device one (as on CUDA).
        let has_prep = !matches!(name.as_str(), "Global" | "PrefixSumChecks");
        assert_eq!(prep, device && has_prep, "{name} preprocessed");
    }
}

#[test]
fn gated_chips_route_by_backend_and_variable() {
    // In this process the variable is as the test runner set it (unset by default).
    check_routing(metal_gpu_tracegen_allowed());
    // Metal arm (docs/metal-port/PLAN.md H3, G0): unset means no chip on the device.
    if sp1_gpu_cudart::sys::BACKEND == "metal" && std::env::var(METAL_GPU_TRACEGEN_VAR).is_err() {
        assert!(metal_gpu_tracegen_allowed().is_empty());
    }
}

/// Runs [`routing_child`] in a child process with `value` in the variable and `expected` as the
/// chips it must allow.
fn run_routing_child(value: &str, expected: &str) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "host_path_tests::routing_child", "--nocapture"])
        .env(METAL_GPU_TRACEGEN_VAR, value)
        .env("G0_EXPECT_ALLOWED", expected)
        .output()
        .unwrap();
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
        "child with {METAL_GPU_TRACEGEN_VAR}={value:?} failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn the_variable_takes_effect_in_a_fresh_process() {
    run_routing_child("", "");
    run_routing_child("none", "");
    run_routing_child("Global,BaseAlu,Bogus", "Global,BaseAlu");
    run_routing_child("Poseidon2WideDeg3", "Poseidon2WideDeg3");
    run_routing_child("all", &METAL_GATED_CHIPS.join(","));
}

/// Child of [`the_variable_takes_effect_in_a_fresh_process`] only.
#[test]
#[ignore = "child process of the_variable_takes_effect_in_a_fresh_process"]
fn routing_child() {
    let expected = std::env::var("G0_EXPECT_ALLOWED").expect("run by the parent test only");
    let expected: Vec<&str> = expected.split(',').filter(|s| !s.is_empty()).collect();
    assert_eq!(metal_gpu_tracegen_allowed(), expected.as_slice());
    check_routing(&expected);
}
