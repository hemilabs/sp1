//! zk-miner: the integrated provability check before proving (see
//! `sp1_core_executor::provability`).
//!
//! [`provability_check`] executes a program ONCE and runs every layer on that one execution: the
//! executor's notes on each instruction and syscall; the run's committed values and final state,
//! checked for completeness as the recursion checks them; the shape pass at every tier the job
//! may be proven at; the final-state global-memory check; and the selective precompile check. The
//! same check runs inside any `execute` whose context asks for it
//! (`SP1ContextBuilder::provability_check`), with no second execution.
//!
//! This module holds the parts that need the prover's chips: the final-state global-memory check
//! ([`final_state_memory_check`]) and the assembly of the report ([`assemble_report`]).

use std::{marker::PhantomData, sync::Arc, time::Instant};

use slop_algebra::{AbstractField, Field, PrimeField32};
use sp1_core_executor::{
    plan::TierPlan,
    provability::{Layer, LayerVerdict, ProvabilityOpts, ProvabilityReport, Refusal},
    CompressedMemory, ExecutionRecord, Program, Provability, SP1Context, SP1CoreOpts, SplitOpts,
};
use sp1_core_machine::{
    io::SP1Stdin,
    riscv::RiscvAir,
    utils::{SelpreOutcome, SelpreViolation},
};
use sp1_hypercube::{
    air::MachineAir, first_failing_row, Chip, DebugPublicValuesConstraintFolder, InteractionKind,
    Machine, MachineRecord,
};
use sp1_primitives::{SP1ExtensionField, SP1Field};

use sp1_core_executor_runner::MinimalExecutorRunner;

use crate::worker::{
    emit_global_memory_shards, global_memory_bitmap, FinalVmState, GlobalMemoryShard,
    MemoryShardEvents, SP1ExecutorConfig,
};

type F = SP1Field;
type EF = SP1ExtensionField;

const MEMORY_GLOBAL_CHIPS: [&str; 2] = ["MemoryGlobalInit", "MemoryGlobalFinalize"];
const CONTROL_KINDS: [InteractionKind; 2] =
    [InteractionKind::MemoryGlobalInitControl, InteractionKind::MemoryGlobalFinalizeControl];

/// What [`final_state_memory_check`] reads: the inputs the controller's global memory task and
/// the core worker's memory shards read.
pub struct GlobalMemoryInput<'a> {
    /// The program.
    pub program: &'a Arc<Program>,
    /// The prover's options at the element threshold to check (it sets the memory split).
    pub opts: &'a SP1CoreOpts,
    /// The words the splicer marked touched, over the whole run (no hints, no image).
    pub touched: &'a CompressedMemory,
    /// The executor, halted: its hints and final memory.
    pub executor: &'a MinimalExecutorRunner,
    /// The final VM state (registers, timestamp, pc, exit code, digest, nonce).
    pub final_state: &'a FinalVmState,
    /// The deferred-proofs digest the memory shards carry (zero with no deferred proofs).
    pub deferred_digest: [u32; 8],
    /// The words precompile events accessed (from the precompile check), if it ran.
    pub precompile_words: Option<&'a CompressedMemory>,
    /// Trace every memory shard up to this many; past it only the boundary shards
    /// (`ProvabilityOpts::final_state_full_shards`).
    pub full_shards: u64,
}

/// Counters of a passing [`final_state_memory_check`].
#[derive(Debug, Clone, Copy, Default)]
pub struct GlobalMemoryStats {
    /// Memory shards built.
    pub shards: u64,
    /// Memory shards whose chips were traced and checked (the rest: counts and chain only).
    pub checked_shards: u64,
    /// Init events.
    pub init_events: u64,
    /// Finalize events.
    pub finalize_events: u64,
    /// Whether the touched cross-check ran (the portable executor only).
    pub cross_checked: bool,
    /// Seconds: building the events (bitmap walk, final memory reads).
    pub emit_secs: f64,
    /// Seconds: the two chips' dependencies (their counts in the public values).
    pub deps_secs: f64,
    /// Seconds: trace generation of the two chips.
    pub trace_secs: f64,
    /// Seconds: row constraints.
    pub constraint_secs: f64,
    /// Seconds: the control-chain count.
    pub count_secs: f64,
}

/// The sends (+) minus receives (-) of `chip`'s memory-global control interactions over every row
/// of `main` (the chips have no preprocessed trace), keyed by kind and values.
fn control_counts(
    chip: &Chip<F, RiscvAir<F>>,
    main: &slop_matrix::dense::RowMajorMatrix<F>,
) -> hashbrown::HashMap<(InteractionKind, Vec<u32>), F> {
    use rayon::prelude::*;
    use slop_matrix::Matrix;
    let interactions: Vec<_> = chip
        .sends()
        .iter()
        .map(|i| (i, true))
        .chain(chip.receives().iter().map(|i| (i, false)))
        .filter(|(i, _)| CONTROL_KINDS.contains(&i.kind))
        .collect();
    let width = main.width();
    if width == 0 || interactions.is_empty() {
        return hashbrown::HashMap::new();
    }
    let mut counts = (0..main.height())
        .into_par_iter()
        .fold(hashbrown::HashMap::new, |mut acc: hashbrown::HashMap<_, F>, row| {
            let r = &main.values[row * width..(row + 1) * width];
            for (it, is_send) in &interactions {
                let m: F = it.multiplicity.apply(&[], r);
                if m.is_zero() {
                    continue;
                }
                let values: Vec<u32> =
                    it.values.iter().map(|v| v.apply::<F, F>(&[], r).as_canonical_u32()).collect();
                *acc.entry((it.kind, values)).or_insert(F::zero()) += if *is_send { m } else { -m };
            }
            acc
        })
        .reduce(hashbrown::HashMap::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(F::zero()) += v;
            }
            a
        });
    counts.retain(|_, v| !v.is_zero());
    counts
}

/// The machine, built once per process.
fn machine() -> &'static Machine<F, RiscvAir<F>> {
    static MACHINE: std::sync::OnceLock<Machine<F, RiscvAir<F>>> = std::sync::OnceLock::new();
    MACHINE.get_or_init(RiscvAir::<F>::machine)
}

/// The final-state global-memory check. It runs the controller's own emitter
/// ([`emit_global_memory_shards`]) on the run's final state, builds each memory shard's record as
/// the core worker does ([`GlobalMemoryShard::into_record`]), traces the two memory-global chips
/// and checks their row constraints and their control chain (sends minus receives of the
/// init/finalize control kinds, with the public values' own, per shard). Before that it checks
/// that the bitmap covers every word the run accessed:
///
/// - the touched cross-check: every word a proven access stamped (load, store, precompile) is in
///   the bitmap (splicer-touched words, hint words, image words), the words the prover initializes
///   and finalizes; it compares the executor's memory with the splicer's own touched set;
/// - with the precompile check's words, every word a precompile accessed is in the bitmap.
///
/// # Errors
/// What fails, as text.
pub fn final_state_memory_check(
    input: &GlobalMemoryInput<'_>,
) -> Result<GlobalMemoryStats, String> {
    let t_all = Instant::now();
    let program = input.program;
    let split = SplitOpts::try_new(
        input.opts,
        program.instructions.len(),
        program.enable_untrusted_programs,
    )
    .map_err(|e| e.to_string())?;
    let threshold = split.memory;
    let mut stats = GlobalMemoryStats::default();

    // The bitmap the controller drains: touched, hint words, image words.
    let mut bitmap = CompressedMemory::new();
    bitmap.merge(input.touched);
    let hint_init = global_memory_bitmap(&mut bitmap, input.executor.hints(), program);

    let uncovered = |addr: u64| {
        format!(
            "word {addr:#x} is accessed, but no global init/finalize row carries it: the global \
             cumulative sum cannot be zero"
        )
    };
    match input.executor.first_stamped_word_outside(|addr| bitmap.get(addr)) {
        Some(Some(addr)) => return Err(uncovered(addr)),
        Some(None) => stats.cross_checked = true,
        None => {}
    }
    if let Some(words) = input.precompile_words {
        // Addresses below 32 are registers (a precompile reading its argument registers, as the
        // U256 ops do): the core's register rows carry them, not the memory bitmap.
        if let Some(addr) = words.is_set().into_iter().find(|a| *a >= 32 && !bitmap.get(*a)) {
            return Err(uncovered(addr));
        }
    }

    let fs = input.final_state;
    let emitted_registers =
        (0..32u64).filter(|&i| i == 0 || fs.registers[i as usize].timestamp != 0);
    let finalize_events =
        bitmap.count_set() as u64 + emitted_registers.filter(|&i| !bitmap.get(i)).count() as u64;
    let expected_shards =
        if threshold == 0 { finalize_events } else { finalize_events.div_ceil(threshold as u64) };
    let check_all = expected_shards <= input.full_shards;

    let machine = machine();
    let chips: Vec<&Chip<F, RiscvAir<F>>> =
        machine.chips().iter().filter(|c| MEMORY_GLOBAL_CHIPS.contains(&c.name())).collect();
    let chip_names: Vec<String> = MEMORY_GLOBAL_CHIPS.iter().map(|s| (*s).to_string()).collect();

    let mut check_shard = |shard: MemoryShardEvents| -> Result<(), String> {
        let index = stats.shards;
        stats.shards += 1;
        stats.init_events += shard.initialize_events.len() as u64;
        stats.finalize_events += shard.finalize_events.len() as u64;
        // A shard holding a word below 2^16 (a register row, a low hint) is a boundary shard;
        // the events are ascending, so their first ones tell.
        let low = [&shard.initialize_events, &shard.finalize_events]
            .iter()
            .any(|events| events.first().is_some_and(|e| e.addr < 1 << 16));
        if !(check_all || low || index == 0 || index + 1 == expected_shards) {
            return Ok(());
        }
        stats.checked_shards += 1;
        let mut record = GlobalMemoryShard {
            final_state: *fs,
            initialize_events: shard.initialize_events,
            finalize_events: shard.finalize_events,
            page_prot_initialize_events: vec![],
            page_prot_finalize_events: vec![],
            previous_init_addr: shard.previous_init_addr,
            previous_finalize_addr: shard.previous_finalize_addr,
            previous_init_page_idx: 0,
            previous_finalize_page_idx: 0,
            last_init_addr: shard.last_init_addr,
            last_finalize_addr: shard.last_finalize_addr,
            last_init_page_idx: 0,
            last_finalize_page_idx: 0,
        }
        .into_record(
            program.clone(),
            fs.proof_nonce,
            input.opts.global_dependencies_opt,
            input.deferred_digest,
        );
        // The memory-global chips' dependencies set the shard's init/finalize counts in its
        // public values (the control chain's ends); the other chips' are not needed here.
        let td = Instant::now();
        machine.generate_dependencies(std::iter::once(&mut record), Some(&chip_names));
        stats.deps_secs += td.elapsed().as_secs_f64();

        let pv: Vec<F> = record.public_values::<F>();
        let mut balance: hashbrown::HashMap<(InteractionKind, Vec<u32>), F> =
            hashbrown::HashMap::new();
        for chip in &chips {
            if !chip.included(&record) {
                continue;
            }
            let tt = Instant::now();
            let main = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                chip.generate_trace(&record, &mut ExecutionRecord::default())
            }))
            .map_err(|_| {
                format!("memory shard {index}: {} trace generation panicked", chip.name())
            })?;
            stats.trace_secs += tt.elapsed().as_secs_f64();
            let tk = Instant::now();
            let failing = first_failing_row::<F, EF, RiscvAir<F>>(chip, None, &main, &pv);
            stats.constraint_secs += tk.elapsed().as_secs_f64();
            if let Some((row, constraints)) = failing {
                return Err(format!(
                    "memory shard {index}: {} constraints {constraints:?} fail on row {row}",
                    chip.name()
                ));
            }
            let tc = Instant::now();
            for (k, v) in control_counts(chip, &main) {
                *balance.entry(k).or_insert(F::zero()) += v;
            }
            stats.count_secs += tc.elapsed().as_secs_f64();
        }
        // The public values' own interactions (`eval_public_values`).
        let mut folder = DebugPublicValuesConstraintFolder::<F> {
            perm_challenges: (&F::zero(), &[]),
            alpha: F::zero(),
            accumulator: F::zero(),
            interactions: vec![],
            public_values: &pv,
            _marker: PhantomData,
        };
        ExecutionRecord::eval_public_values(&mut folder);
        for (kind, _scope, values, m) in folder.interactions {
            if CONTROL_KINDS.contains(&kind) {
                let values = values.iter().map(|x| x.as_canonical_u32()).collect();
                *balance.entry((kind, values)).or_insert(F::zero()) += m;
            }
        }
        if let Some(((kind, values), _)) = balance.iter().find(|(_, v)| !v.is_zero()) {
            return Err(format!(
                "memory shard {index}: the {kind:?} chain does not balance at {values:?}"
            ));
        }
        Ok(())
    };

    let executor = input.executor;
    emit_global_memory_shards(
        program,
        &bitmap,
        &hint_init,
        &fs.registers,
        threshold,
        |addr| {
            let v = executor.get_memory_value(addr);
            (v.value, v.clk)
        },
        &mut check_shard,
    )?;
    stats.emit_secs = t_all.elapsed().as_secs_f64()
        - stats.deps_secs
        - stats.trace_secs
        - stats.constraint_secs
        - stats.count_secs;
    if stats.shards == 0 {
        return Err("no global memory shard: the zero address is never initialized".into());
    }
    Ok(stats)
}

/// What the full check layer (layer 6, `ProvabilityOpts::full_constraints`) reads: the run as the
/// prover will see it. The check re-executes the program from its input, so nothing of the
/// measurement's own execution is kept for it.
pub(crate) struct FullCheckInput<'a> {
    /// The program.
    pub program: &'a Arc<Program>,
    /// The program's input, as the executor read it.
    pub stdin: &'a [Vec<u8>],
    /// The check's options.
    pub opts: &'a ProvabilityOpts,
    /// The shape pass's plans (they price the check).
    pub plans: &'a [TierPlan],
    /// The proof nonce.
    pub nonce: [u32; 4],
    /// The execution's cycle cap.
    pub max_cycles: Option<u64>,
}

/// The full check as a layer: priced from the tier's plan first, refused above the cap without
/// running, else run (`crate::fullcheck::full_check`). `Err` says why it did not run.
pub(crate) async fn full_check_layer(
    input: FullCheckInput<'_>,
) -> Result<(Result<String, Refusal>, f64), String> {
    use crate::fullcheck::{full_check, predict, CostModel, FullCheckOpts};
    let setting = &input.opts.full_check;
    let Some(tier) = setting.tier.or_else(|| input.opts.tiers.iter().copied().max()) else {
        return Err("no tier to check at".into());
    };
    let mut opts = FullCheckOpts::at_tier(tier);
    opts.dependencies_in_trace = setting.dependencies_in_trace;
    opts.records_in_flight = setting.records_in_flight.max(1);
    opts.nonce = input.nonce;
    opts.max_cycles = input.max_cycles;
    opts.threads = input.opts.threads;
    let estimate = input
        .plans
        .iter()
        .find(|p| p.element_threshold == tier)
        .map(|plan| predict(plan, &CostModel::default(), opts.records_in_flight));
    if let Some(cap) = setting.cpu_secs_cap {
        let Some(estimate) = estimate else {
            return Err(format!("no shape plan at tier {tier} to price it against the cap"));
        };
        if estimate.cpu_secs > cap as f64 {
            return Ok((
                Err(Refusal::FullCheckCap {
                    predicted_cpu_secs: estimate.cpu_secs.ceil() as u64,
                    cap,
                }),
                0.0,
            ));
        }
    }
    let mut stdin = SP1Stdin::new();
    for buf in input.stdin {
        stdin.write_slice(buf);
    }
    let t = Instant::now();
    let r = full_check(input.program.clone(), stdin, opts).await;
    let secs = t.elapsed().as_secs_f64();
    let predicted =
        estimate.map_or(String::new(), |e| format!("predicted {:.1} CPU-s; ", e.cpu_secs));
    Ok((
        match r {
            Ok(rep) => Ok(format!(
                "tier {tier}: {predicted}{} core, {} memory, {} precompile shards, {} rows",
                rep.core_shards, rep.memory_shards, rep.precompile_shards, rep.rows
            )),
            Err(e) => Err(Refusal::FullCheck(format!("tier {tier}: {}", e.failure))),
        },
        secs,
    ))
}

/// The layers' raw outcomes, as `execute` collects them on one execution.
pub(crate) struct LayerOutcomes {
    pub opts: ProvabilityOpts,
    /// Whether the executor tracks notes at all (the native executor does not).
    pub notes_ran: bool,
    pub note: Option<String>,
    pub completeness: Option<Result<(), String>>,
    pub plans: Option<(Vec<TierPlan>, f64)>,
    pub memory: Option<(Result<GlobalMemoryStats, String>, f64)>,
    pub precompiles: Option<(SelpreOutcome, bool, f64)>,
    /// `Err`: why it did not run (not asked for: empty).
    pub full_check: Result<(Result<String, Refusal>, f64), String>,
    pub execute_secs: f64,
    pub started: Instant,
}

fn micros(secs: f64) -> u64 {
    (secs * 1e6) as u64
}

fn violation_text(v: &SelpreViolation) -> String {
    match v {
        SelpreViolation::Constraint { chip, code, row, constraints, event } => format!(
            "{chip} ({code:?}) constraints {constraints:?} fail on row {row}{}",
            event.map_or(String::new(), |(i, clk, a, b)| format!(
                " (event {i}, clk {clk}, args {a:#x} {b:#x})"
            ))
        ),
        SelpreViolation::Interaction { code, kind, values, by_chip } => {
            format!("{code:?}: local {kind:?} interaction unbalanced at {values:?} ({by_chip})")
        }
        SelpreViolation::TraceGen { code, stage, message } => {
            format!("{code:?}: {stage} panicked: {message}")
        }
        SelpreViolation::Execution(m) => format!("replay: {m}"),
        SelpreViolation::Unsupported(m) => format!("unsupported: {m}"),
    }
}

/// Turns the layers' outcomes into the report, in [`Layer`] order.
pub(crate) fn assemble_report(o: LayerOutcomes) -> ProvabilityReport {
    let mut report =
        ProvabilityReport { execute_micros: micros(o.execute_secs), ..Default::default() };
    // The commit-to-halt note is a conservative bound for runs the shape pass does not check;
    // where it runs, its replay of the splicer at every tier decides.
    let shape_pass_ran = o.plans.as_ref().is_some_and(|(plans, _)| !plans.is_empty());
    let note_refuses = |n: &String| {
        o.opts.notes
            && !(shape_pass_ran
                && n.as_str() == sp1_core_executor::unprovable::COMMIT_LONG_BEFORE_HALT)
    };
    report.layers.push(LayerVerdict {
        layer: Layer::Notes,
        ran: o.notes_ran,
        refusal: o.note.clone().filter(note_refuses).map(Refusal::Note),
        micros: 0,
        detail: o.note.map_or(String::new(), |n| format!("note: {n}")),
    });
    report.layers.push(LayerVerdict {
        layer: Layer::Completeness,
        ran: o.completeness.is_some(),
        refusal: o.completeness.and_then(Result::err).map(Refusal::Completeness),
        micros: 0,
        detail: String::new(),
    });
    let (plans, plan_secs) = o.plans.unwrap_or_default();
    let plan_refusal = plans.iter().find_map(|p| {
        p.error.clone().map(|error| Refusal::Plan { tier: p.element_threshold, error })
    });
    report.layers.push(LayerVerdict {
        layer: Layer::ShapePlan,
        ran: !plans.is_empty(),
        refusal: plan_refusal,
        micros: micros(plan_secs),
        detail: plans
            .iter()
            .map(|p| format!("{}: {} shards, {} cells", p.element_threshold, p.shards(), p.area()))
            .collect::<Vec<_>>()
            .join("; "),
    });
    report.tier_plans = plans;
    match o.memory {
        Some((r, secs)) => {
            report.memory_shards = r.as_ref().map_or(0, |s| s.shards);
            report.layers.push(LayerVerdict {
                layer: Layer::FinalStateBalance,
                ran: true,
                refusal: r.as_ref().err().cloned().map(Refusal::FinalStateBalance),
                micros: micros(secs),
                detail: r.map_or(String::new(), |s| {
                    format!(
                        "{} shards ({} traced), {} init, {} finalize; emit {:.2}s deps {:.2}s trace {:.2}s \
                         constraints {:.2}s control {:.2}s",
                        s.shards,
                        s.checked_shards,
                        s.init_events,
                        s.finalize_events,
                        s.emit_secs,
                        s.deps_secs,
                        s.trace_secs,
                        s.constraint_secs,
                        s.count_secs
                    )
                }),
            });
        }
        None => report.layers.push(LayerVerdict {
            layer: Layer::FinalStateBalance,
            ran: false,
            refusal: None,
            micros: 0,
            detail: String::new(),
        }),
    }
    match o.precompiles {
        Some((r, capped, secs)) => {
            let stats = match &r {
                Ok(s) => s.clone(),
                Err(e) => e.1.clone(),
            };
            report.precompile_events = stats.precompile_events.values().sum();
            let refusal = if capped {
                Some(Refusal::PrecompileCap { cap: o.opts.precompile_event_cap.unwrap_or(0) })
            } else {
                r.as_ref().err().map(|e| Refusal::Precompile(violation_text(&e.0)))
            };
            report.layers.push(LayerVerdict {
                layer: Layer::Precompiles,
                ran: true,
                refusal,
                micros: micros(secs),
                detail: format!(
                    "{} events ({} not checked), {} records, {} rows; replay {:.2}s trace {:.2}s deps {:.2}s \
                     tracegen {:.2}s constraints {:.2}s interactions {:.2}s; {:?}",
                    report.precompile_events,
                    stats.unchecked_events,
                    stats.records,
                    stats.rows_checked,
                    stats.t_replay.as_secs_f64(),
                    stats.t_trace_events.as_secs_f64(),
                    stats.t_dependencies.as_secs_f64(),
                    stats.t_tracegen.as_secs_f64(),
                    stats.t_constraints.as_secs_f64(),
                    stats.t_interactions.as_secs_f64(),
                    stats.precompile_events
                ),
            });
        }
        None => report.layers.push(LayerVerdict {
            layer: Layer::Precompiles,
            ran: false,
            refusal: None,
            micros: 0,
            detail: String::new(),
        }),
    }
    let (ran, refusal, secs, detail) = match o.full_check {
        Ok((Ok(detail), secs)) => (true, None, secs, detail),
        // Priced above its cap: refused without running.
        Ok((Err(r @ Refusal::FullCheckCap { .. }), _)) => (false, Some(r), 0.0, String::new()),
        Ok((Err(r), secs)) => (true, Some(r), secs, String::new()),
        Err(why) => (false, None, 0.0, why),
    };
    report.layers.push(LayerVerdict {
        layer: Layer::FullCheck,
        ran,
        refusal,
        micros: micros(secs),
        detail,
    });
    // Fail closed: a layer the options ask for that did not run refuses, rather than passing.
    for verdict in &mut report.layers {
        if !verdict.ran && verdict.refusal.is_none() && o.opts.requests(verdict.layer) {
            verdict.refusal = Some(Refusal::LayerNotRun(verdict.layer));
        }
    }
    report.total_micros = micros(o.started.elapsed().as_secs_f64());
    report
}

/// The provability that a caller reading only `ExecutionReport::provability` sees: the first
/// refusal of the report, else `Provable`.
pub(crate) fn provability_of(report: &ProvabilityReport) -> Provability {
    match report.first_refusal() {
        Some(r) => Provability::Unprovable(r.to_string()),
        None => Provability::Provable,
    }
}

/// Execute `program` on `stdin` once and run every layer `opts` asks for on that execution.
///
/// # Errors
/// [`Refusal::Execution`] if the execution fails; else the first layer's refusal. The report of a
/// refused job is in the error's context only as its cause; call `execute` with
/// `SP1ContextBuilder::provability_check` for the full report either way.
pub async fn provability_check(
    program: Arc<Program>,
    stdin: SP1Stdin,
    opts: ProvabilityOpts,
    max_cycles: Option<u64>,
) -> Result<ProvabilityReport, Refusal> {
    let report = provability_report(program, stdin, opts, max_cycles).await?;
    match report.first_refusal() {
        Some(r) => Err(r.clone()),
        None => Ok(report),
    }
}

/// [`provability_check`], returning the full report whatever it found.
///
/// # Errors
/// [`Refusal::Execution`] if the execution fails.
pub async fn provability_report(
    program: Arc<Program>,
    stdin: SP1Stdin,
    opts: ProvabilityOpts,
    max_cycles: Option<u64>,
) -> Result<ProvabilityReport, Refusal> {
    let mut context = SP1Context::builder();
    context.provability_check(opts);
    if let Some(m) = max_cycles {
        context.max_cycles(m);
    }
    let context = context.build();
    let (_, _, report) = crate::worker::execute_with_options(
        program,
        stdin,
        context,
        SP1CoreOpts::default(),
        SP1ExecutorConfig::default(),
    )
    .await
    .map_err(|e| Refusal::Execution(format!("{e:#}")))?;
    report
        .provability_report
        .ok_or_else(|| Refusal::Execution("the executor did not run the check".into()))
}

#[cfg(test)]
mod tests {
    use sp1_core_executor::{
        add_halt, provability::Layer, Instruction, Opcode, Register, SyscallCode,
    };

    use super::*;

    /// `rd = value`.
    fn li(rd: Register, value: u64) -> Instruction {
        Instruction::new(Opcode::ADDI, rd as u8, 0, value, false, true)
    }

    /// Stores a word, commits both digests' words as `syscall_halt` does, and halts.
    fn program() -> Arc<Program> {
        let mut instructions = vec![
            li(Register::X6, 0x10_0000),
            li(Register::X7, 5),
            Instruction::new(Opcode::SD, Register::X7 as u8, Register::X6 as u64, 0, false, true),
        ];
        for code in [SyscallCode::COMMIT, SyscallCode::COMMIT_DEFERRED_PROOFS] {
            for i in 0..8 {
                instructions.extend([
                    li(Register::X5, code as u64),
                    li(Register::X10, i),
                    li(Register::X11, 0),
                    Instruction::new(
                        Opcode::ECALL,
                        Register::X5 as u8,
                        Register::X10 as u64,
                        Register::X11 as u64,
                        false,
                        false,
                    ),
                ]);
            }
        }
        add_halt(&mut instructions);
        Arc::new(Program::new(instructions, 0, 0))
    }

    fn opts() -> ProvabilityOpts {
        ProvabilityOpts { tiers: vec![1 << 22, 1 << 25], ..Default::default() }
    }

    #[tokio::test]
    async fn an_honest_run_passes_every_layer() {
        let report = provability_report(program(), SP1Stdin::new(), opts(), None).await.unwrap();
        assert_eq!(report.first_refusal(), None, "{report:?}");
        for layer in [Layer::Completeness, Layer::ShapePlan, Layer::FinalStateBalance] {
            assert!(report.layer(layer).is_some_and(|l| l.ran), "{layer:?}: {report:?}");
        }
        assert_eq!(report.tier_plans.len(), 2);
        assert!(report.memory_shards >= 1);
        // The full check, asked for: it runs and passes.
        let full = ProvabilityOpts { full_constraints: true, ..opts() };
        let report = provability_report(program(), SP1Stdin::new(), full, None).await.unwrap();
        let layer = report.layer(Layer::FullCheck).unwrap();
        assert!(layer.ran && layer.refusal.is_none(), "{layer:?}");
        assert_eq!(report.first_refusal(), None, "{report:?}");
    }

    /// Above its cost cap the full check refuses without running.
    #[tokio::test]
    async fn the_full_check_refuses_above_its_cap() {
        let mut capped = ProvabilityOpts { full_constraints: true, ..opts() };
        capped.full_check.cpu_secs_cap = Some(0);
        let report = provability_report(program(), SP1Stdin::new(), capped, None).await.unwrap();
        let layer = report.layer(Layer::FullCheck).unwrap();
        assert!(!layer.ran, "{layer:?}");
        assert!(
            matches!(report.first_refusal(), Some(Refusal::FullCheckCap { cap: 0, .. })),
            "{report:?}"
        );
        // Without a shape plan there is nothing to price it with: asked for with a cap, it does
        // not run, and the check fails closed.
        let mut unplanned = ProvabilityOpts {
            full_constraints: true,
            tiers: vec![],
            final_state_balance: false,
            ..opts()
        };
        unplanned.full_check = sp1_core_executor::provability::FullCheckSetting {
            tier: Some(1 << 22),
            cpu_secs_cap: Some(1000),
            ..Default::default()
        };
        let report = provability_report(program(), SP1Stdin::new(), unplanned, None).await.unwrap();
        assert_eq!(report.first_refusal(), Some(&Refusal::LayerNotRun(Layer::FullCheck)));
    }
}
