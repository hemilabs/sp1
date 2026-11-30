//! T2′ (docs/metal-port/PLAN.md section 6, Wave 1): the recording-challenger transcript harness.
//!
//! The CPU prover (`sp1-hypercube`'s `CpuShardProver`) and the Metal prover (`CudaShardProver`
//! on the Metal backend) prove the **same** core shard, taken from a fixture on disk. For each
//! proof the harness records every observe and sample of its Fiat-Shamir transcript and reports
//! the first divergence between two transcripts with its stage and transcript run.
//!
//! How a transcript is recorded. The CPU prover is built for `SP1GlobalContext` only, and the
//! Metal prover runs parts of the transcript on the device (LogUp-GKR rounds, the jagged-assist
//! branching program), so neither prover's own challenger can be wrapped. A Fiat-Shamir transcript
//! is a function of the proof, though: the verifier observes exactly the prover's messages, in
//! the prover's order, and samples the same challenges. So the harness replays each proof through
//! the unchanged CPU verifier, generic over a test `IopCtx` ([`RecordingGC`]) whose challenger
//! ([`RecordingChallenger`]) wraps the prover's `DuplexChallenger` and logs every base-field
//! observe, every sampled base-field element, every `sample_bits` and every grind check. Stages
//! come from driving the verifier's public steps one at a time (`vk`, `header`, `logup_gkr`,
//! `zerocheck`, `pcs`); each replay is checked against one call of the full `verify_shard`, which
//! runs first and is the reference (same operations and verdict on an accepted proof; on a proof
//! it rejects, for example for its shape, the operations both recorded agree and the transcript
//! ends where `verify_shard` stopped), and the recording challenger against the plain one (same
//! final state).
//!
//! A transcript run is a run of observes followed by a run of samples inside a stage (close to one
//! sumcheck, GKR or FRI round, but not counted the same way: see [`transcript_runs`]). Grinding witnesses are marked, so a comparison outside the
//! deterministic-grind mode can tell "equal up to the grind" from a real divergence.
//!
//! Tests:
//! - `recording_*`, `divergence_*` and `merge_replays_*`: unit tests, no GPU, no fixture.
//! - `t2p_capture` (ignored): executes a fixture guest (`T2P_FIXTURE`, `fib` or `zkop`), picks
//!   one shard and writes its manifest to `$T2P_FIXTURE_ROOT/<name>` (default
//!   `~/zkminer/fixtures/sp1/t2p`): ELF hash, input, options, shard index, chip heights and a
//!   summary of the record. Every later run re-executes the guest (seconds) and checks the
//!   summary, instead of storing the record (its byte-lookup maps have struct keys, which JSON
//!   cannot hold). Each prover gets its own record of the same shard: `global_dependencies_opt`
//!   off for the CPU prover, on for the GPU prover (its tracegen counts the Global chip's byte
//!   lookups, `jagged_tracegen::update_global_dependencies`); capture checks that they agree.
//! - `t2p_cpu` (ignored): proves the fixture with the CPU prover `T2P_REPEAT` times (default 2),
//!   checks the replay guards and the positive controls, compares the runs with each other and
//!   with the stored CPU golden (written if absent or with `T2P_UPDATE=1`). With
//!   `SP1_METAL_DETERMINISTIC_GRIND=1` (built with `--features
//!   sp1-gpu-challenger/deterministic-grind`, as `t2p.sh` does) every run's
//!   proof bytes must be equal; without it the transcripts must be equal up to the first grind.
//! - `t2p_metal` (ignored): proves the fixture with the Metal prover `T2P_REPEAT` times (one by
//!   default) and compares each transcript with the CPU golden. Until the W2 IOP kernels are ported the
//!   process stops at the first unported kernel (an abort that names it).
//! - `t2p_compare` (ignored): compares two stored transcripts (`T2P_A`, `T2P_B`).
//!
//! `sp1-gpu/tools/metal/t2p/t2p.sh` runs them under `gpu-run` with the env this harness needs.
#![cfg(target_os = "macos")]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use slop_air::BaseAir;
use slop_algebra::{AbstractField, ExtensionField, PrimeField32, PrimeField64};
use slop_challenger::{
    CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger, IopCtx,
    VariableLengthChallenger,
};
use slop_commit::Rounds;
use slop_multilinear::{Evaluations, MleEval};
use sp1_core_executor::{ExecutionRecord, Program, SP1CoreOpts, ShardingThreshold};
use sp1_core_machine::{io::SP1Stdin, riscv::RiscvAir, utils::generate_records};
use sp1_gpu_utils::{Ext, Felt};
use sp1_hypercube::{
    air::{MachineAir, PROOF_NONCE_NUM_WORDS},
    prover::{CpuShardProver, PcsProof, SP1InnerPcsProver, SimpleProver, ZerocheckAir},
    LogUpGkrVerifier, MachineVerifyingKey, SP1InnerPcs, ShardProof, ShardVerifier, SP1SC,
};
use sp1_primitives::{fri_params::core_fri_config, SP1GlobalContext};

type PlainGC = SP1GlobalContext;
type CoreSC<GC> = SP1SC<GC, RiscvAir<Felt>>;
type CoreProof<GC> = ShardProof<GC, PcsProof<GC, CoreSC<GC>>>;

/// The core shard verifier's parameters (`sp1-prover` `CoreProver::verifier`, the same values as
/// `jagged_tracegen::test_utils::tracegen_setup`).
const CORE_LOG_STACKING_HEIGHT: u32 = 21;
const CORE_MAX_LOG_ROW_COUNT: usize = 22;

fn core_shard_verifier<GC>() -> ShardVerifier<GC, CoreSC<GC>>
where
    GC: IopCtx<F = Felt, EF = Ext>,
{
    ShardVerifier::from_basefold_parameters(
        core_fri_config(),
        CORE_LOG_STACKING_HEIGHT,
        CORE_MAX_LOG_ROW_COUNT,
        RiscvAir::machine(),
    )
}

// ------------------------------------------------------------------------------------------------
// The recording challenger.
// ------------------------------------------------------------------------------------------------

/// One recorded transcript operation, in base-field elements (canonical values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// One base-field element observed.
    Observe(u32),
    /// One base-field element sampled (an extension sample is `D` of these).
    Sample(u32),
    /// `sample_bits(bits)`: the sampled element and the low `bits` bits returned.
    SampleBits { bits: u32, element: u32, value: u32 },
    /// A grind check of `bits` bits starts: the next operation observes the witness.
    Grind { bits: u32 },
    /// This challenger was cloned; the clone records as `child`.
    Fork { child: u32 },
}

impl Op {
    fn is_sample(&self) -> bool {
        matches!(self, Op::Sample(_) | Op::SampleBits { .. })
    }

    fn text(&self) -> String {
        match *self {
            Op::Observe(v) => format!("observe {v}"),
            Op::Sample(v) => format!("sample {v}"),
            Op::SampleBits { bits, element, value } => {
                format!("sample_bits {bits} {element} {value}")
            }
            Op::Grind { bits } => format!("grind {bits}"),
            Op::Fork { child } => format!("fork {child}"),
        }
    }

    fn parse(s: &str) -> Option<Op> {
        let mut it = s.split(' ');
        let kind = it.next()?;
        let mut num = || it.next().and_then(|x| x.parse::<u32>().ok());
        let op = match kind {
            "observe" => Op::Observe(num()?),
            "sample" => Op::Sample(num()?),
            "sample_bits" => Op::SampleBits { bits: num()?, element: num()?, value: num()? },
            "grind" => Op::Grind { bits: num()? },
            "fork" => Op::Fork { child: num()? },
            _ => return None,
        };
        Some(op)
    }
}

/// A recorded operation with the stage it was recorded in and the challenger that did it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub stage: String,
    pub chal: u32,
    pub op: Op,
}

#[derive(Default)]
struct LogState {
    stage: String,
    events: Vec<Event>,
    next_id: u32,
}

/// The shared log of a recording challenger and all its clones.
#[derive(Clone, Default)]
pub struct Log(Arc<Mutex<LogState>>);

impl Log {
    pub fn set_stage(&self, stage: &str) {
        self.0.lock().unwrap().stage = stage.to_string();
    }

    pub fn events(&self) -> Vec<Event> {
        self.0.lock().unwrap().events.clone()
    }

    fn push(&self, chal: u32, op: Op) {
        let mut state = self.0.lock().unwrap();
        let stage = state.stage.clone();
        state.events.push(Event { stage, chal, op });
    }

    fn new_id(&self) -> u32 {
        let mut state = self.0.lock().unwrap();
        let id = state.next_id;
        state.next_id += 1;
        id
    }
}

/// A transcript context the harness can record (V5: the KoalaBear duplex context of core,
/// compress and shrink, and the BN254 MultiField32 context of wrap): how its challenger observes a
/// digest, in base-field elements, how a positive control changes one, and the challenger's state
/// for guard 2 of [`record_transcript_with`].
pub trait Recordable:
    IopCtx<
    F = Felt,
    EF = Ext,
    Challenger: GrindingChallenger<Witness = Felt> + Serialize + DeserializeOwned,
>
{
    /// The base-field elements the challenger observes for `digest`, in order.
    fn digest_felts(digest: &Self::Digest) -> Vec<Felt>;
    /// `digest` with element `i` increased by one; a one-element digest (BN254) always has its
    /// element 0 increased.
    fn bump_digest(digest: &mut Self::Digest, i: usize);
    /// The positive control's label for `bump_digest(main_commitment, 3)`: the element it changes.
    const MAIN_COMMITMENT_CONTROL: &'static str;
    /// The challenger's whole state (sponge, pending inputs, ready outputs).
    fn state(challenger: &Self::Challenger) -> String;
}

impl Recordable for PlainGC {
    const MAIN_COMMITMENT_CONTROL: &'static str = "main_commitment[3]";

    fn digest_felts(digest: &Self::Digest) -> Vec<Felt> {
        digest.to_vec()
    }

    fn bump_digest(digest: &mut Self::Digest, i: usize) {
        digest[i] += Felt::one();
    }

    fn state(c: &Self::Challenger) -> String {
        format!("{:?} {:?} {:?}", c.sponge_state, c.input_buffer, c.output_buffer)
    }
}

/// The wrap context (`SP1OuterGlobalContext`): BN254 digests, MultiField32 challenger.
pub type OuterGC = sp1_primitives::SP1OuterGlobalContext;
type OuterDigest = slop_symmetric::Hash<Felt, slop_bn254::Bn254Fr, 1>;
/// `MultiField32Challenger::num_f_elms` for KoalaBear in BN254: the base-field elements one BN254
/// element of a digest is observed as (`CanObserve<Hash<..>>`, `split_32`).
const OUTER_F_ELMS_PER_DIGEST_ELEMENT: usize = 4;

impl Recordable for OuterGC {
    const MAIN_COMMITMENT_CONTROL: &'static str = "main_commitment[0] (its one BN254 element)";

    fn digest_felts(digest: &Self::Digest) -> Vec<Felt> {
        digest
            .into_iter()
            .flat_map(|pf| slop_algebra::split_32::<_, Felt>(pf, OUTER_F_ELMS_PER_DIGEST_ELEMENT))
            .collect()
    }

    fn bump_digest(digest: &mut Self::Digest, _i: usize) {
        let mut a: [_; 1] = (*digest).into();
        a[0] += AbstractField::one();
        *digest = a.into();
    }

    fn state(c: &Self::Challenger) -> String {
        format!("{:?} {:?} {:?}", c.sponge_state, c.input_buffer, c.output_buffer)
    }
}

/// The prover's challenger (`DuplexChallenger`, or the wrap's `MultiField32Challenger`), with
/// every operation logged. Every trait method is built from the inner challenger's base-field
/// `observe` and `sample`, exactly as Plonky3's challengers compose them (both sample an extension
/// element as `D` base samples, `sample_bits` as one base sample masked, and observe a digest as
/// its base-field elements), so the inner challenger goes through the same states as a plain one
/// (`recording_challenger_is_transparent`, `recording_outer_challenger_is_transparent`).
pub struct RecordingChallengerOf<P: Recordable> {
    inner: P::Challenger,
    log: Option<Log>,
    id: u32,
}

/// The recording challenger of the KoalaBear duplex context.
pub type RecordingChallenger = RecordingChallengerOf<PlainGC>;

impl<P: Recordable> RecordingChallengerOf<P> {
    /// A challenger that records into `log`.
    pub fn recording(log: &Log) -> Self {
        let id = log.new_id();
        Self { inner: P::default_challenger(), log: Some(log.clone()), id }
    }

    /// A challenger that records nothing (`RecordingGC::default_challenger`).
    pub fn unrecorded(inner: P::Challenger) -> Self {
        Self { inner, log: None, id: 0 }
    }

    pub fn inner(&self) -> &P::Challenger {
        &self.inner
    }

    fn record(&self, op: Op) {
        if let Some(log) = &self.log {
            log.push(self.id, op);
        }
    }

    fn sample_base(&mut self) -> Felt {
        let f: Felt = self.inner.sample();
        self.record(Op::Sample(f.as_canonical_u32()));
        f
    }
}

impl<P: Recordable> Clone for RecordingChallengerOf<P> {
    fn clone(&self) -> Self {
        let id = match &self.log {
            Some(log) => {
                let child = log.new_id();
                log.push(self.id, Op::Fork { child });
                child
            }
            None => 0,
        };
        Self { inner: self.inner.clone(), log: self.log.clone(), id }
    }
}

/// Serialized as the inner challenger; deserialized unrecorded. (`IopCtx` types are serializable;
/// the verifier never serializes a challenger.)
impl<P: Recordable> Serialize for RecordingChallengerOf<P> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.inner.serialize(serializer)
    }
}

impl<'de, P: Recordable> Deserialize<'de> for RecordingChallengerOf<P> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        P::Challenger::deserialize(deserializer).map(Self::unrecorded)
    }
}

impl<P: Recordable> CanObserve<Felt> for RecordingChallengerOf<P> {
    fn observe(&mut self, value: Felt) {
        self.record(Op::Observe(value.as_canonical_u32()));
        self.inner.observe(value);
    }
}

/// Also the KoalaBear context's digest (`[Felt; 8]`).
impl<P: Recordable, const N: usize> CanObserve<[Felt; N]> for RecordingChallengerOf<P> {
    fn observe(&mut self, values: [Felt; N]) {
        for value in values {
            self.observe(value);
        }
    }
}

/// The wrap context's digest: its BN254 element observed as the base-field elements
/// `MultiField32Challenger` splits it into.
impl CanObserve<OuterDigest> for RecordingChallengerOf<OuterGC> {
    fn observe(&mut self, digest: OuterDigest) {
        for value in OuterGC::digest_felts(&digest) {
            self.observe(value);
        }
    }
}

impl<P: Recordable, EF: ExtensionField<Felt>> CanSample<EF> for RecordingChallengerOf<P> {
    fn sample(&mut self) -> EF {
        EF::from_base_fn(|_| self.sample_base())
    }
}

impl<P: Recordable> CanSampleBits<usize> for RecordingChallengerOf<P> {
    fn sample_bits(&mut self, bits: usize) -> usize {
        // As `DuplexChallenger::sample_bits` and `MultiField32Challenger::sample_bits`: one
        // base-field sample, masked.
        let f: Felt = self.inner.sample();
        let value = (f.as_canonical_u64() as usize) & ((1 << bits) - 1);
        self.record(Op::SampleBits {
            bits: bits as u32,
            element: f.as_canonical_u32(),
            value: value as u32,
        });
        value
    }
}

impl<P: Recordable> FieldChallenger<Felt> for RecordingChallengerOf<P> {}

impl<P: Recordable> GrindingChallenger for RecordingChallengerOf<P> {
    type Witness = Felt;

    fn grind(&mut self, bits: usize) -> Felt {
        let witness = slop_challenger::grind_pow(&mut self.inner.clone(), bits);
        assert!(self.check_witness(bits, witness));
        witness
    }

    fn check_witness(&mut self, bits: usize, witness: Felt) -> bool {
        self.record(Op::Grind { bits: bits as u32 });
        self.observe(witness);
        self.sample_bits(bits) == 0
    }
}

/// A context `P` with the recording challenger.
#[derive(Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct RecordingGCOf<P>(std::marker::PhantomData<P>);

// By hand: derives would bound `P` itself, not only `PhantomData<P>`.
impl<P> Clone for RecordingGCOf<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Copy for RecordingGCOf<P> {}

impl<P> Default for RecordingGCOf<P> {
    fn default() -> Self {
        Self(std::marker::PhantomData)
    }
}

/// `SP1GlobalContext` with the recording challenger.
pub type RecordingGC = RecordingGCOf<PlainGC>;
/// The wrap context (`SP1OuterGlobalContext`) with the recording challenger (V5).
pub type RecordingOuterGC = RecordingGCOf<OuterGC>;

impl<P: Recordable> IopCtx for RecordingGCOf<P>
where
    RecordingChallengerOf<P>: CanObserve<P::Digest>,
{
    type F = Felt;
    type EF = Ext;
    type Digest = P::Digest;
    type Challenger = RecordingChallengerOf<P>;
    type Hasher = P::Hasher;
    type Compressor = P::Compressor;

    fn default_hasher_and_compressor() -> (Self::Hasher, Self::Compressor) {
        P::default_hasher_and_compressor()
    }

    fn default_challenger() -> Self::Challenger {
        RecordingChallengerOf::unrecorded(P::default_challenger())
    }
}

/// Re-types a value between `IopCtx`s through its serialized form (the context types are unit
/// structs, so the bytes are the same).
fn retype<T: Serialize, U: DeserializeOwned>(value: &T) -> U {
    serde_json::from_slice(&serde_json::to_vec(value).unwrap()).unwrap()
}

// ------------------------------------------------------------------------------------------------
// Transcripts.
// ------------------------------------------------------------------------------------------------

/// A recorded transcript and the verifier's verdict on the proof it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transcript {
    pub events: Vec<Event>,
    /// `None` if the proof verified, else the verifier's error.
    pub error: Option<String>,
}

/// The inverse of the verdict escaping in [`Transcript::to_text`].
fn unescape_verdict(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    let mut chars = v.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

impl Transcript {
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        writeln!(s, "# T2' transcript v1: seq stage challenger op").unwrap();
        // One line: a verdict can hold newlines (a caught `assert_eq!` panic; E-W1b-9), escaped
        // as `\n` (and `\` as `\\`).
        let verdict =
            self.error.as_deref().unwrap_or("ok").replace('\\', "\\\\").replace('\n', "\\n");
        writeln!(s, "# verdict: {verdict}").unwrap();
        for (i, e) in self.events.iter().enumerate() {
            writeln!(s, "{i}\t{}\t{}\t{}", e.stage, e.chal, e.op.text()).unwrap();
        }
        s
    }

    pub fn from_text(text: &str) -> Self {
        let mut events = Vec::new();
        let mut error = None;
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("# verdict: ") {
                error = (v != "ok").then(|| unescape_verdict(v));
                continue;
            }
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 4, "bad transcript line: {line}");
            events.push(Event {
                stage: cols[1].to_string(),
                chal: cols[2].parse().unwrap(),
                op: Op::parse(cols[3]).unwrap_or_else(|| panic!("bad op: {line}")),
            });
        }
        Self { events, error }
    }

    /// Number of events per stage, in stage order.
    pub fn stage_counts(&self) -> Vec<(String, usize)> {
        let mut out: Vec<(String, usize)> = Vec::new();
        for e in &self.events {
            match out.last_mut() {
                Some((s, n)) if *s == e.stage => *n += 1,
                _ => out.push((e.stage.clone(), 1)),
            }
        }
        out
    }

    pub fn grind_count(&self) -> usize {
        self.events.iter().filter(|e| matches!(e.op, Op::Grind { .. })).count()
    }
}

/// The transcript run of every event: inside a stage, run r is the r-th run of observes (and
/// other non-sample operations) followed by its run of samples. A run is close to one protocol
/// round (a sumcheck, GKR or FRI round) but not equal to it: a protocol round can span several
/// runs (the LogUp-GKR stage counts its PoW, its per-layer messages and its openings as runs too),
/// so reports say "transcript run", never "round".
pub fn transcript_runs(events: &[Event]) -> Vec<u32> {
    let mut out = Vec::with_capacity(events.len());
    let mut run = 0u32;
    let mut prev: Option<&Event> = None;
    for e in events {
        match prev {
            Some(p) if p.stage != e.stage => run = 0,
            Some(p) if p.op.is_sample() && !e.op.is_sample() => run += 1,
            _ => {}
        }
        out.push(run);
        prev = Some(e);
    }
    out
}

/// What kind of difference the first divergence is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DivergenceKind {
    /// The observed grinding witness differs (both grinds check the same number of bits). Allowed
    /// outside the deterministic-grind mode: everything after it differs too.
    GrindWitness,
    /// Any other difference of operation, value, stage or challenger.
    Mismatch,
    /// One transcript ends here (its verifier stopped, or the proofs have different shapes).
    Length,
    /// Every operation is equal but the verdicts differ: a check after the last challenger
    /// operation failed on one side (for example the basefold query openings, checked after the
    /// query indices are sampled). The index is the end of the transcripts.
    Verdict,
}

#[derive(Clone, Debug)]
pub struct Divergence {
    pub index: usize,
    pub kind: DivergenceKind,
    pub stage: String,
    /// The transcript run inside `stage` ([`transcript_runs`]), not a protocol round.
    pub run: u32,
    /// Grind checks before this event.
    pub grinds_before: usize,
    pub a: Option<Event>,
    pub b: Option<Event>,
}

/// The label of operations only `verify_shard` recorded on a rejected proof ([`merge_replays`]).
const UNSTAGED: &str = "unstaged-after-";

/// Two stage labels name the same stage, or one of them is an unstaged label (whose operations
/// have no stage of their own).
fn same_stage(x: &str, y: &str) -> bool {
    x == y || x.starts_with(UNSTAGED) || y.starts_with(UNSTAGED)
}

/// Two events are the same operation on the same challenger in the same stage.
fn same_event(x: &Event, y: &Event) -> bool {
    x.chal == y.chal && x.op == y.op && same_stage(&x.stage, &y.stage)
}

/// The first event at which `a` and `b` differ, or the end if only their verdicts differ, or
/// `None` if they are equal. The stage reported is a staged one where either side has it.
pub fn first_divergence(a: &Transcript, b: &Transcript) -> Option<Divergence> {
    let n = a.events.len().min(b.events.len());
    let grinds =
        |events: &[Event]| events.iter().filter(|e| matches!(e.op, Op::Grind { .. })).count();
    let Some(index) = (0..n)
        .find(|&i| !same_event(&a.events[i], &b.events[i]))
        .or_else(|| (a.events.len() != b.events.len()).then_some(n))
    else {
        if a.error == b.error {
            return None;
        }
        return Some(Divergence {
            index: n,
            kind: DivergenceKind::Verdict,
            stage: a.events.last().map_or_else(|| "vk".to_string(), |e| e.stage.clone()),
            run: transcript_runs(&a.events).last().copied().unwrap_or(0),
            grinds_before: grinds(&a.events),
            a: None,
            b: None,
        });
    };
    let ea = a.events.get(index).cloned();
    let eb = b.events.get(index).cloned();
    let longer = if a.events.len() > index { &a.events } else { &b.events };
    let run = transcript_runs(longer)[index];
    let stage = [&ea, &eb]
        .into_iter()
        .flatten()
        .map(|e| e.stage.clone())
        .find(|s| !s.starts_with(UNSTAGED))
        .unwrap_or_else(|| longer[index].stage.clone());
    let grinds_before = grinds(&longer[..index]);
    let kind = match (&ea, &eb) {
        (Some(x), Some(y)) => {
            let after_grind = index > 0
                && same_event(&a.events[index - 1], &b.events[index - 1])
                && matches!(a.events[index - 1].op, Op::Grind { .. });
            let both_observe = matches!((x.op, y.op), (Op::Observe(_), Op::Observe(_)));
            if after_grind && both_observe && same_stage(&x.stage, &y.stage) && x.chal == y.chal {
                DivergenceKind::GrindWitness
            } else {
                DivergenceKind::Mismatch
            }
        }
        _ => DivergenceKind::Length,
    };
    Some(Divergence { index, kind, stage, run, grinds_before, a: ea, b: eb })
}

/// What the stage of a [`Divergence`] refers to, for kinds where it is not the plain one.
fn stage_note(kind: DivergenceKind) -> &'static str {
    match kind {
        DivergenceKind::Length => " (of the first event only the longer transcript has)",
        DivergenceKind::Verdict => " (of the last event, after which only the verdicts differ)",
        DivergenceKind::GrindWitness | DivergenceKind::Mismatch => "",
    }
}

/// A human-readable report of the first divergence, with a few events of context.
pub fn divergence_report(a_name: &str, a: &Transcript, b_name: &str, b: &Transcript) -> String {
    let mut s = String::new();
    writeln!(
        s,
        "{a_name}: {} events, verdict {}; {b_name}: {} events, verdict {}",
        a.events.len(),
        a.error.as_deref().unwrap_or("ok"),
        b.events.len(),
        b.error.as_deref().unwrap_or("ok"),
    )
    .unwrap();
    writeln!(s, "{a_name} stages: {:?}", a.stage_counts()).unwrap();
    writeln!(s, "{b_name} stages: {:?}", b.stage_counts()).unwrap();
    let Some(d) = first_divergence(a, b) else {
        writeln!(s, "transcripts and verdicts are equal").unwrap();
        return s;
    };
    writeln!(
        s,
        "FIRST DIVERGENCE at event {} ({:?}): stage {}{}, transcript run {} (an \
         observe-then-sample run inside the stage, not a protocol round), after {} grind check(s)",
        d.index,
        d.kind,
        d.stage,
        stage_note(d.kind),
        d.run,
        d.grinds_before
    )
    .unwrap();
    let show = |e: &Option<Event>| match e {
        Some(e) => format!("[{} chal {}] {}", e.stage, e.chal, e.op.text()),
        None => "(end of transcript)".to_string(),
    };
    writeln!(s, "  {a_name}: {}", show(&d.a)).unwrap();
    writeln!(s, "  {b_name}: {}", show(&d.b)).unwrap();
    let start = d.index.saturating_sub(4);
    writeln!(s, "  context (equal in both):").unwrap();
    let runs = transcript_runs(&a.events);
    for (i, (e, run)) in a.events.iter().zip(&runs).enumerate().take(d.index).skip(start) {
        writeln!(s, "    {i}\t{}\trun {}\t{}", e.stage, run, e.op.text()).unwrap();
    }
    s
}

// ------------------------------------------------------------------------------------------------
// Replaying a proof through the verifier.
// ------------------------------------------------------------------------------------------------

/// Records the transcript of `proof` stage by stage and checks it against one full
/// `verify_shard` call and against the plain challenger.
///
/// The full call runs first and is the reference: its operations and its verdict are the
/// transcript's. The staged replay only labels them with stages. It leaves out `verify_shard`'s
/// shape checks (public-values length and zero tail, degree lengths, the two opening rounds, chip
/// set and order, GKR opening shapes, row and column counts after the PCS step), so on a proof
/// `verify_shard` rejects it may observe more than the full call, or panic in verifier code that
/// assumes a valid shape. Then (guard 1 for a rejected proof) the two must agree on every
/// operation both recorded, the transcript is the full call's operations, and the verdict names
/// where `verify_shard` stopped and what the staged replay did.
pub fn record_transcript(
    vk: &MachineVerifyingKey<PlainGC>,
    proof: &CoreProof<PlainGC>,
) -> Transcript {
    record_transcript_with(
        &core_shard_verifier::<RecordingGC>(),
        &core_shard_verifier::<PlainGC>(),
        vk,
        proof,
    )
}

/// [`record_transcript`] for a shard of any machine `A` (V4: the recursion machine), given its
/// shard verifier for the recording and for the plain context (the same parameters). The proof
/// type does not depend on the machine.
///
/// Generic over the context `P` too (V5: the wrap machine's BN254 context, [`OuterGC`]).
pub fn record_transcript_with<P, A>(
    verifier: &ShardVerifier<RecordingGCOf<P>, SP1SC<RecordingGCOf<P>, A>>,
    plain_verifier: &ShardVerifier<P, SP1SC<P, A>>,
    vk: &MachineVerifyingKey<P>,
    proof: &CoreProof<P>,
) -> Transcript
where
    P: Recordable,
    RecordingChallengerOf<P>: CanObserve<P::Digest>,
    A: ZerocheckAir<Felt, Ext>,
{
    let rvk: MachineVerifyingKey<RecordingGCOf<P>> = retype(vk);
    let rproof: CoreProof<RecordingGCOf<P>> = retype(proof);

    // The full `verify_shard` call.
    let full_log = Log::default();
    let mut full_challenger = RecordingChallengerOf::<P>::recording(&full_log);
    full_log.set_stage("vk");
    rvk.observe_into(&mut full_challenger);
    full_log.set_stage("shard");
    let full =
        verifier.verify_shard(&rvk, &rproof, &mut full_challenger).map_err(|e| e.to_string());
    let full_events = full_log.events();

    // The staged replay. A panic inside it is caught only so that a proof `verify_shard` rejects
    // still gets a report; on an accepted proof it fails guard 1 below.
    let log = Log::default();
    let mut challenger = RecordingChallengerOf::<P>::recording(&log);
    let staged = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        staged_verify::<P, A>(verifier, &rvk, &rproof, &mut challenger, &log)
    }))
    .map_err(|payload| panic_text(payload.as_ref()));
    let staged_events = log.events();

    // Guard 1.
    let transcript = merge_replays(&full, &full_events, staged, staged_events);

    // Guard 2: the recording challenger is transparent. The plain verifier ends in the same
    // challenger state and gives the same verdict.
    let mut plain = P::default_challenger();
    vk.observe_into(&mut plain);
    let plain_result = plain_verifier.verify_shard(vk, proof, &mut plain);
    assert_eq!(plain_result.is_ok(), full.is_ok());
    if full.is_ok() {
        assert_eq!(P::state(&plain), P::state(full_challenger.inner()));
    }

    transcript
}

/// Guard 1 of [`record_transcript`]: the staged replay records the full `verify_shard` call's
/// operations (and, on an accepted proof, accepts it too). On a rejected proof only the operations
/// both recorded must agree; the transcript is the full call's operations, labelled with the
/// staged replay's stages where it has them. `staged` is `Err` if the replay panicked.
fn merge_replays(
    full: &Result<(), String>,
    full_events: &[Event],
    staged: Result<Result<(), String>, String>,
    staged_events: Vec<Event>,
) -> Transcript {
    let ops = |events: &[Event]| events.iter().map(|e| (e.chal, e.op)).collect::<Vec<_>>();
    match full {
        Ok(()) => {
            assert_eq!(
                ops(&staged_events),
                ops(full_events),
                "the staged replay drifted from verify_shard"
            );
            if let Ok(Err(e)) | Err(e) = staged {
                panic!("verify_shard accepts the proof, the staged replay does not: {e}");
            }
            Transcript { events: staged_events, error: None }
        }
        Err(full_error) => {
            let common = staged_events.len().min(full_events.len());
            assert_eq!(
                ops(&staged_events[..common]),
                ops(&full_events[..common]),
                "the staged replay drifted from verify_shard (on a rejected proof)"
            );
            match staged {
                // Both stopped at the same operation: the staged verdict names the stage.
                Ok(Err(e)) if staged_events.len() == full_events.len() => {
                    Transcript { events: staged_events, error: Some(e) }
                }
                // A shape check stopped `verify_shard` where the staged replay went on (or the
                // replay stopped first, which a shape check would explain too).
                staged => {
                    let mut events = staged_events[..common].to_vec();
                    // Operations only the full call recorded have no stage of their own: they
                    // are labelled after the last stage the staged replay reached.
                    let tail_stage =
                        format!("{UNSTAGED}{}", events.last().map_or("vk", |e| e.stage.as_str()));
                    events.extend(
                        full_events[common..]
                            .iter()
                            .map(|e| Event { stage: tail_stage.clone(), ..e.clone() }),
                    );
                    let stopped_in = events.last().map_or("vk", |e| e.stage.as_str()).to_string();
                    let replay = match staged {
                        Ok(Ok(())) => "accepted the proof".to_string(),
                        Ok(Err(e)) => format!("rejected it: {e}"),
                        Err(p) => format!("panicked: {p}"),
                    };
                    let error = format!(
                        "shape: {full_error} (verify_shard recorded {} events, the last one in \
                         stage {stopped_in}; the staged replay recorded {} events and {replay})",
                        full_events.len(),
                        staged_events.len(),
                    );
                    Transcript { events, error: Some(error) }
                }
            }
        }
    }
}

/// The message of a caught panic.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "(non-string panic payload)".to_string())
}

/// `ShardVerifier::verify_shard`, one public step at a time so that every recorded operation
/// carries its stage. The shape checks are left out: `record_transcript` runs the full call first
/// and uses this replay only for the stage labels of the operations both recorded.
fn staged_verify<P, A>(
    verifier: &ShardVerifier<RecordingGCOf<P>, SP1SC<RecordingGCOf<P>, A>>,
    vk: &MachineVerifyingKey<RecordingGCOf<P>>,
    proof: &CoreProof<RecordingGCOf<P>>,
    challenger: &mut RecordingChallengerOf<P>,
    log: &Log,
) -> Result<(), String>
where
    P: Recordable,
    RecordingChallengerOf<P>: CanObserve<P::Digest>,
    A: ZerocheckAir<Felt, Ext>,
{
    let max_log_row_count = verifier.jagged_pcs_verifier.max_log_row_count;

    log.set_stage("vk");
    vk.observe_into(challenger);

    // As `verify_shard`: public values, main commitment, chip count, then per chip its height
    // and name.
    log.set_stage("header");
    VariableLengthChallenger::<Felt, P::Digest>::observe_constant_length_extension_slice::<Felt>(
        challenger,
        &proof.public_values,
    );
    challenger.observe(proof.main_commitment);
    let names = proof.opened_values.chips.keys().cloned().collect::<BTreeSet<_>>();
    // (`CanObserve::<Felt>` spelled out: the challenger also observes the generic digest.)
    CanObserve::<Felt>::observe(challenger, Felt::from_canonical_usize(names.len()));
    for (name, chip_values) in proof.opened_values.chips.iter() {
        let acc = chip_values.degree.iter().fold(Felt::zero(), |acc, &x| x + Felt::two() * acc);
        CanObserve::<Felt>::observe(challenger, acc);
        CanObserve::<Felt>::observe(challenger, Felt::from_canonical_usize(name.len()));
        for byte in name.as_bytes() {
            CanObserve::<Felt>::observe(challenger, Felt::from_canonical_u8(*byte));
        }
    }
    let shard_chips = verifier
        .machine
        .chips()
        .iter()
        .filter(|chip| names.contains(chip.name()))
        .cloned()
        .collect::<BTreeSet<_>>();
    let degrees = proof
        .opened_values
        .chips
        .iter()
        .map(|(name, values)| (name.clone(), values.degree.clone()))
        .collect::<BTreeMap<_, _>>();

    log.set_stage("logup_gkr");
    LogUpGkrVerifier::<RecordingGCOf<P>, SP1SC<RecordingGCOf<P>, A>>::verify_logup_gkr(
        &shard_chips,
        &degrees,
        max_log_row_count,
        &proof.logup_gkr_proof,
        &proof.public_values,
        challenger,
    )
    .map_err(|e| format!("logup_gkr: {e}"))?;

    log.set_stage("zerocheck");
    verifier
        .verify_zerocheck(
            &shard_chips,
            &proof.opened_values,
            &proof.logup_gkr_proof.logup_evaluations,
            proof,
            &proof.public_values,
            challenger,
        )
        .map_err(|e| format!("zerocheck: {e}"))?;

    // As `verify_shard`: the preprocessed and main openings, flattened per round.
    log.set_stage("pcs");
    let preprocessed = proof
        .opened_values
        .chips
        .values()
        .map(|o| o.preprocessed.local.clone())
        .filter(|x| !x.is_empty())
        .map(|x| x.into_iter().collect::<MleEval<_>>())
        .collect::<Evaluations<_>>();
    let main = proof
        .opened_values
        .chips
        .values()
        .map(|o| o.main.local.iter().copied().collect::<MleEval<_>>())
        .collect::<Evaluations<_>>();
    let openings = Rounds { rounds: vec![preprocessed, main] };
    let flattened = openings
        .into_iter()
        .map(|round| round.into_iter().flat_map(IntoIterator::into_iter).collect::<MleEval<_>>())
        .collect::<Vec<_>>();
    verifier
        .jagged_pcs_verifier
        .verify_trusted_evaluations(
            &[vk.preprocessed_commit, proof.main_commitment],
            proof.zerocheck_proof.point_and_eval.0.clone(),
            flattened.as_slice(),
            &proof.evaluation_proof,
            challenger,
        )
        .map_err(|e| format!("pcs: {e}"))?;
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// Fixtures.
// ------------------------------------------------------------------------------------------------

/// A fixture: one shard of a guest run.
struct Spec {
    name: &'static str,
    /// The guest ELF in `~/zkminer/fixtures/sp1/elf`.
    elf: &'static str,
    /// The guest's input (`u32` LE via `write_slice`, as the zk-miner worker writes it).
    input: u32,
    /// `sharding_threshold.element_threshold`. One record is executed with it for both provers;
    /// `ELEMENT_THRESHOLD` (CPU path) and `SP1_GPU_ELEMENT_THRESHOLD` (GPU path, the Metal
    /// prover's trace-buffer sizing) must be unset or equal to it ([`check_threshold_env`];
    /// `t2p.sh` exports both, E-W1-5), and the Metal run requires the GPU one.
    element_threshold: u64,
    /// Which record of the run.
    shard: usize,
}

fn spec(name: &str) -> Spec {
    let env_u64 = |k: &str| std::env::var(k).ok().map(|v| v.parse::<u64>().expect(k));
    let mut s = match name {
        // About 2^20 cycles in one shard (input 100,000 ran 504,966 cycles).
        "fib" => Spec {
            name: "fib",
            elf: "fibonacci-sp1-guest",
            input: 208_000,
            element_threshold: 1 << 27,
            shard: 0,
        },
        // The worker's zkop-mix warm-up input (3,289,451 instructions), first shard.
        "zkop" => Spec {
            name: "zkop",
            elf: "zkop-mix-sp1-guest",
            input: 200,
            element_threshold: 1 << 27,
            shard: 0,
        },
        other => panic!("unknown T2P_FIXTURE {other} (fib or zkop)"),
    };
    if let Some(v) = env_u64("T2P_INPUT") {
        s.input = v as u32;
    }
    if let Some(v) = env_u64("T2P_ELEMENT_THRESHOLD") {
        s.element_threshold = v;
    }
    if let Some(v) = env_u64("T2P_SHARD") {
        s.shard = v as usize;
    }
    s
}

/// E-W1-5: the threshold variables of both paths, where set, pin the fixture's threshold.
fn check_threshold_env(spec: &Spec) {
    for var in ["ELEMENT_THRESHOLD", "SP1_GPU_ELEMENT_THRESHOLD"] {
        if let Ok(v) = std::env::var(var) {
            assert_eq!(
                v.trim().parse::<u64>().ok(),
                Some(spec.element_threshold),
                "{var}={v} differs from fixture {}'s element threshold {} (t2p.sh exports both)",
                spec.name,
                spec.element_threshold
            );
        }
    }
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").expect("HOME"))
}

fn fixture_root() -> PathBuf {
    std::env::var("T2P_FIXTURE_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join("zkminer/fixtures/sp1/t2p"))
}

fn fixture_name() -> String {
    std::env::var("T2P_FIXTURE").unwrap_or_else(|_| "fib".to_string())
}

fn fixture_dir() -> PathBuf {
    fixture_root().join(fixture_name())
}

fn elf_dir() -> PathBuf {
    std::env::var("T2P_ELF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join("zkminer/fixtures/sp1/elf"))
}

/// The core options of the fixture's execution (the GPU worker's, `try_local_gpu_opts`, with
/// the fixture's threshold).
fn fixture_opts(spec: &Spec, global_dependencies_opt: bool) -> SP1CoreOpts {
    let defaults = SP1CoreOpts::default();
    SP1CoreOpts {
        shard_size: 1 << 24,
        sharding_threshold: ShardingThreshold {
            element_threshold: spec.element_threshold,
            ..defaults.sharding_threshold
        },
        global_dependencies_opt,
        ..defaults
    }
}

/// FNV-1a over everything written to it: enough to tell two event lists apart.
struct Fnv(u64);

impl std::io::Write for Fnv {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        for &b in buf {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn fnv_json<T: Serialize + ?Sized>(value: &T) -> String {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    serde_json::to_writer(&mut h, value).unwrap();
    format!("{:016x}", h.0)
}

/// What must be equal between the CPU and the GPU record of a fixture: a hash of every field of
/// the record (every event list, the public values, the counters and timestamps), except the ones
/// that differ by construction or are checked elsewhere. The destructuring names every field, so
/// a field added to `ExecutionRecord` fails to compile here until it is placed.
fn record_summary(r: &ExecutionRecord) -> serde_json::Value {
    let ExecutionRecord {
        // Checked through the ELF's sha256.
        program: _,
        cpu_event_count,
        alu_x0_events,
        add_events,
        addw_events,
        addi_events,
        mul_events,
        sub_events,
        subw_events,
        bitwise_events,
        shift_left_events,
        shift_right_events,
        divrem_events,
        lt_events,
        memory_load_byte_events,
        memory_load_half_events,
        memory_load_word_events,
        memory_load_x0_events,
        memory_load_double_events,
        memory_store_byte_events,
        memory_store_half_events,
        memory_store_word_events,
        memory_store_double_events,
        utype_events,
        branch_events,
        jal_events,
        jalr_events,
        // The byte lookups differ by construction: the GPU tracegen counts the Global chip's
        // itself (`global_dependencies_opt`), and the counts are filled by dependency generation.
        byte_lookups: _,
        byte_lookup_counts: _,
        dependencies_in_trace,
        precompile_events,
        global_memory_initialize_events,
        global_memory_finalize_events,
        global_page_prot_initialize_events,
        global_page_prot_finalize_events,
        cpu_local_memory_access,
        cpu_local_page_prot_access,
        syscall_events,
        global_interaction_events,
        instruction_fetch_events,
        instruction_decode_events,
        trap_exec_events,
        trap_load_store_events,
        global_cumulative_sum,
        global_interaction_event_count,
        bump_memory_events,
        bump_state_events,
        public_values,
        next_nonce,
        shape,
        estimated_trace_area,
        initial_timestamp,
        last_timestamp,
        pc_start,
        next_pc,
        exit_code,
        // Off for the CPU record, on for the GPU record (see `execute_fixture`).
        global_dependencies_opt: _,
    } = r;
    // The hash maps in deterministic order.
    let precompiles = precompile_events
        .events
        .iter()
        .map(|(code, events)| (*code as u32, events))
        .collect::<BTreeMap<_, _>>();
    let shape = shape.as_ref().map(|shape| {
        shape.inner.iter().map(|(id, h)| (format!("{id:?}"), *h)).collect::<BTreeMap<_, _>>()
    });
    let global_cumulative_sum = *global_cumulative_sum.lock().unwrap();
    let fields: Vec<(&str, serde_json::Value)> = vec![
        ("cpu_event_count", serde_json::json!(cpu_event_count)),
        ("alu_x0_events", serde_json::json!(fnv_json(alu_x0_events))),
        ("add_events", serde_json::json!(fnv_json(add_events))),
        ("addw_events", serde_json::json!(fnv_json(addw_events))),
        ("addi_events", serde_json::json!(fnv_json(addi_events))),
        ("mul_events", serde_json::json!(fnv_json(mul_events))),
        ("sub_events", serde_json::json!(fnv_json(sub_events))),
        ("subw_events", serde_json::json!(fnv_json(subw_events))),
        ("bitwise_events", serde_json::json!(fnv_json(bitwise_events))),
        ("shift_left_events", serde_json::json!(fnv_json(shift_left_events))),
        ("shift_right_events", serde_json::json!(fnv_json(shift_right_events))),
        ("divrem_events", serde_json::json!(fnv_json(divrem_events))),
        ("lt_events", serde_json::json!(fnv_json(lt_events))),
        ("memory_load_byte_events", serde_json::json!(fnv_json(memory_load_byte_events))),
        ("memory_load_half_events", serde_json::json!(fnv_json(memory_load_half_events))),
        ("memory_load_word_events", serde_json::json!(fnv_json(memory_load_word_events))),
        ("memory_load_x0_events", serde_json::json!(fnv_json(memory_load_x0_events))),
        ("memory_load_double_events", serde_json::json!(fnv_json(memory_load_double_events))),
        ("memory_store_byte_events", serde_json::json!(fnv_json(memory_store_byte_events))),
        ("memory_store_half_events", serde_json::json!(fnv_json(memory_store_half_events))),
        ("memory_store_word_events", serde_json::json!(fnv_json(memory_store_word_events))),
        ("memory_store_double_events", serde_json::json!(fnv_json(memory_store_double_events))),
        ("utype_events", serde_json::json!(fnv_json(utype_events))),
        ("branch_events", serde_json::json!(fnv_json(branch_events))),
        ("jal_events", serde_json::json!(fnv_json(jal_events))),
        ("jalr_events", serde_json::json!(fnv_json(jalr_events))),
        ("dependencies_in_trace", serde_json::json!(dependencies_in_trace)),
        ("precompile_events", serde_json::json!(fnv_json(&precompiles))),
        (
            "precompile_event_count",
            serde_json::json!(precompiles.values().map(|v| v.len()).sum::<usize>()),
        ),
        ("memory_init", serde_json::json!(fnv_json(global_memory_initialize_events))),
        ("memory_finalize", serde_json::json!(fnv_json(global_memory_finalize_events))),
        ("page_prot_init", serde_json::json!(fnv_json(global_page_prot_initialize_events))),
        ("page_prot_finalize", serde_json::json!(fnv_json(global_page_prot_finalize_events))),
        ("local_memory", serde_json::json!(fnv_json(cpu_local_memory_access))),
        ("local_page_prot", serde_json::json!(fnv_json(cpu_local_page_prot_access))),
        ("syscall_events", serde_json::json!(fnv_json(syscall_events))),
        ("global_interaction_events", serde_json::json!(fnv_json(global_interaction_events))),
        ("instruction_fetch", serde_json::json!(fnv_json(instruction_fetch_events))),
        ("instruction_decode", serde_json::json!(fnv_json(instruction_decode_events))),
        ("trap_exec_events", serde_json::json!(fnv_json(trap_exec_events))),
        ("trap_load_store_events", serde_json::json!(fnv_json(trap_load_store_events))),
        ("global_cumulative_sum", serde_json::json!(fnv_json(&global_cumulative_sum))),
        ("global_interaction_event_count", serde_json::json!(global_interaction_event_count)),
        ("bump_memory_events", serde_json::json!(fnv_json(bump_memory_events))),
        ("bump_state_events", serde_json::json!(fnv_json(bump_state_events))),
        ("public_values", serde_json::json!(fnv_json(public_values))),
        ("next_nonce", serde_json::json!(next_nonce)),
        ("shape", serde_json::json!(fnv_json(&shape))),
        ("estimated_trace_area", serde_json::json!(estimated_trace_area)),
        ("initial_timestamp", serde_json::json!(initial_timestamp)),
        ("last_timestamp", serde_json::json!(last_timestamp)),
        ("pc_start", serde_json::json!(pc_start)),
        ("next_pc", serde_json::json!(next_pc)),
        ("exit_code", serde_json::json!(exit_code)),
    ];
    serde_json::Value::Object(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn sha256_hex(path: &Path) -> String {
    let out = std::process::Command::new("shasum")
        .args(["-a", "256"])
        .arg(path)
        .output()
        .expect("shasum");
    String::from_utf8(out.stdout).unwrap().split(' ').next().unwrap().to_string()
}

fn peak_rss_bytes() -> u64 {
    // SAFETY: getrusage fills the struct; ru_maxrss is in bytes on macOS.
    unsafe {
        let mut usage: rusage::Rusage = std::mem::zeroed();
        rusage::getrusage(0, &mut usage);
        usage.ru_maxrss as u64
    }
}

/// `getrusage` without a libc dependency (macOS layout of `struct rusage`).
mod rusage {
    #[repr(C)]
    pub struct Timeval {
        pub tv_sec: i64,
        pub tv_usec: i32,
    }
    #[repr(C)]
    pub struct Rusage {
        pub ru_utime: Timeval,
        pub ru_stime: Timeval,
        pub ru_maxrss: i64,
        pub ru_ixrss: i64,
        pub ru_idrss: i64,
        pub ru_isrss: i64,
        pub ru_minflt: i64,
        pub ru_majflt: i64,
        pub ru_nswap: i64,
        pub ru_inblock: i64,
        pub ru_oublock: i64,
        pub ru_msgsnd: i64,
        pub ru_msgrcv: i64,
        pub ru_nsignals: i64,
        pub ru_nvcsw: i64,
        pub ru_nivcsw: i64,
    }
    extern "C" {
        pub fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
}

fn env_echo() -> String {
    let mut vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| {
            k.contains("THRESHOLD")
                || k.contains("SLOTS")
                || k.contains("WORKER")
                || k.starts_with("SP1_")
                || k.starts_with("T2P_")
                || k.starts_with("RISC0_METAL")
                || k.starts_with("MTL_")
                || k.starts_with("GPU_RUN")
        })
        .collect();
    vars.sort();
    vars.iter().map(|(k, v)| format!("{k}={v}\n")).collect()
}

/// Whether the deterministic-grind mode is on. Requested (`SP1_METAL_DETERMINISTIC_GRIND=1`)
/// without the feature compiled in is an error, not a silent first-wins run.
fn deterministic_grind() -> bool {
    let requested = std::env::var(slop_challenger::DETERMINISTIC_GRIND_ENV).is_ok_and(|v| v == "1");
    let enabled = slop_challenger::deterministic_grind_enabled();
    assert_eq!(
        requested,
        enabled,
        "{} is set but the deterministic-grind feature is not compiled in: build with \
         `--features sp1-gpu-challenger/deterministic-grind` (t2p.sh does)",
        slop_challenger::DETERMINISTIC_GRIND_ENV
    );
    enabled
}

fn repeat_count(default: usize) -> usize {
    std::env::var("T2P_REPEAT").map(|v| v.parse().expect("T2P_REPEAT")).unwrap_or(default)
}

// ------------------------------------------------------------------------------------------------
// The provers.
// ------------------------------------------------------------------------------------------------

struct ProofRun {
    vk: MachineVerifyingKey<PlainGC>,
    proof: CoreProof<PlainGC>,
    setup_secs: f64,
    prove_secs: f64,
}

async fn prove_cpu(record: ExecutionRecord, runs: usize) -> Vec<ProofRun> {
    let verifier = core_shard_verifier::<PlainGC>();
    let shard_prover =
        CpuShardProver::<PlainGC, SP1InnerPcs, SP1InnerPcsProver, RiscvAir<Felt>>::new(
            verifier.clone(),
        );
    let prover = SimpleProver::new(verifier, shard_prover);
    let program = record.program.clone();
    let mut out = Vec::new();
    for i in 0..runs {
        let t = Instant::now();
        let (pk, vk) = prover.setup(program.clone()).await;
        // SAFETY: as `sp1_core_machine::utils::run_test_core`: the proving key is used only here.
        let pk = unsafe { pk.into_inner() };
        let setup_secs = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let proof = prover.prove_shard(pk, record.clone()).await;
        let prove_secs = t.elapsed().as_secs_f64();
        eprintln!("t2p: cpu run {i}: setup {setup_secs:.2} s, prove {prove_secs:.2} s");
        out.push(ProofRun { vk, proof, setup_secs, prove_secs });
    }
    out
}

/// What one Metal run produced besides its proof (I6): the shard's phases
/// (`sp1_gpu_shard_prover::metal_phases`, wall time and peak GPU-resident bytes), the G-MEM line
/// after the run, and the pinned trace buffer's high-water mark (E-W1b-10).
struct MetalRunInfo {
    phases: Vec<sp1_gpu_shard_prover::metal_phases::ShardPhase>,
    mem: String,
    pinned: sp1_gpu_jagged_tracegen::PinnedTraceBufferUse,
}

/// The Metal prover's runs, or the sizing refusal (G-BUD: a budget below the 24 GB tier) before
/// anything is allocated for the prover.
async fn prove_metal(
    record: ExecutionRecord,
    runs: usize,
    element_threshold: u64,
) -> Result<Vec<(ProofRun, MetalRunInfo)>, sp1_gpu_prover::metal_tier::MetalSizingError> {
    sp1_gpu_cudart::run_in_place(move |scope| async move {
        let (cuda_prover, verifier) =
            sp1_gpu_prover::try_core_prover_and_verifier(scope, RiscvAir::machine()).await?;
        eprintln!("t2p: {}", memory_line("prover built").trim_end());
        // E-W1-5: the Metal prover sized its trace buffers for the fixture's threshold.
        assert_eq!(
            sp1_gpu_prover::local_gpu_opts().sharding_threshold.element_threshold,
            element_threshold,
            "the Metal prover's element threshold is not the fixture's"
        );
        assert_eq!(verifier.log_stacking_height(), CORE_LOG_STACKING_HEIGHT);
        assert_eq!(verifier.max_log_row_count(), CORE_MAX_LOG_ROW_COUNT);
        assert_eq!(*verifier.fri_config(), core_fri_config());
        let prover = SimpleProver::new(verifier.shard_verifier().clone(), cuda_prover);
        let program = record.program.clone();
        let mut out = Vec::new();
        for i in 0..runs {
            let t = Instant::now();
            eprintln!(
                "t2p: metal run {i}: setup (an unported kernel aborts the process here or below)"
            );
            let (pk, vk) = prover.setup(program.clone()).await;
            // SAFETY: the proving key is used only here.
            let pk = unsafe { pk.into_inner() };
            let setup_secs = t.elapsed().as_secs_f64();
            let t = Instant::now();
            eprintln!("t2p: metal run {i}: prove shard");
            let proof = prover.prove_shard(pk, record.clone()).await;
            let prove_secs = t.elapsed().as_secs_f64();
            eprintln!("t2p: metal run {i}: setup {setup_secs:.2} s, prove {prove_secs:.2} s");
            let info = MetalRunInfo {
                phases: sp1_gpu_shard_prover::metal_phases::last_shard_phases(),
                mem: memory_line(&format!("after run {i}")),
                pinned: sp1_gpu_jagged_tracegen::pinned_trace_buffer_high_water(),
            };
            out.push((ProofRun { vk, proof, setup_secs, prove_secs }, info));
        }
        Ok(out)
    })
    .await
    .await
    .unwrap()
}

/// The per-phase lines of one Metal run (I6: per-phase timing and GPU-resident peak).
fn phase_report(i: usize, info: &MetalRunInfo) -> String {
    let mut s = String::new();
    for p in &info.phases {
        writeln!(
            s,
            "run {i} phase {:<18} {:>9.2} ms  peak GPU-resident {}  cudart live {} MiB (peak {} MiB)",
            p.name,
            p.secs * 1e3,
            p.peak_resident_bytes.map_or("n/a".to_string(), |b| format!("{b} B ({:.2} GiB)", gib(b))),
            p.cudart_live_mib,
            p.cudart_peak_mib
        )
        .unwrap();
    }
    let total: f64 = info.phases.iter().map(|p| p.secs).sum();
    let peak = info.phases.iter().filter_map(|p| p.peak_resident_bytes).max();
    writeln!(
        s,
        "run {i} phases total {:.2} ms, shard peak GPU-resident {}",
        total * 1e3,
        peak.map_or("n/a".to_string(), |b| format!("{b} B ({:.2} GiB)", gib(b)))
    )
    .unwrap();
    let pct = |(used, len): (usize, usize)| {
        if len == 0 {
            0.0
        } else {
            100.0 * used as f64 / len as f64
        }
    };
    let (host, staged) = (info.pinned.host_traces, info.pinned.staged);
    writeln!(
        s,
        "run {i} pinned trace buffer high water (E-W1b-10): host traces {} of {} felts ({:.1} %), \
         with staged device inputs {} of {} felts ({:.1} %)",
        host.0,
        host.1,
        pct(host),
        staged.0,
        staged.1,
        pct(staged)
    )
    .unwrap();
    s += &info.mem;
    s
}

/// Min, median and max of `xs` (sorted copy).
fn min_median_max(xs: &[f64]) -> (f64, f64, f64) {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[0], v[v.len() / 2], v[v.len() - 1])
}

/// Per-phase min / median / max over the runs after the first (the first pays the cold PSO and
/// pool costs), or over the one run there is.
fn phase_summary(infos: &[&MetalRunInfo], prove_secs: &[f64]) -> String {
    let skip = usize::from(infos.len() > 1);
    let warm = &infos[skip..];
    let mut s = String::new();
    let (a, b, c) = min_median_max(&prove_secs[skip..]);
    writeln!(
        s,
        "summary over {} run(s){}: prove_shard {:.3} / {:.3} / {:.3} s (min / median / max)",
        warm.len(),
        if skip == 1 { " after the first" } else { "" },
        a,
        b,
        c
    )
    .unwrap();
    let names: Vec<&str> = warm[0].phases.iter().map(|p| p.name).collect();
    for (k, name) in names.iter().enumerate() {
        let secs: Vec<f64> =
            warm.iter().filter_map(|i| i.phases.get(k).map(|p| p.secs * 1e3)).collect();
        let peak = warm.iter().filter_map(|i| i.phases.get(k)?.peak_resident_bytes).max();
        let (a, b, c) = min_median_max(&secs);
        writeln!(
            s,
            "summary phase {name:<18} {a:>9.2} / {b:>9.2} / {c:>9.2} ms, max peak GPU-resident {}",
            peak.map_or("n/a".to_string(), |b| format!("{b} B ({:.2} GiB)", gib(b)))
        )
        .unwrap();
    }
    s
}

// ------------------------------------------------------------------------------------------------
// Positive controls.
// ------------------------------------------------------------------------------------------------

/// A positive control: a proof with one field changed, the stage the harness must name, and, for
/// a shape change, the kind of divergence.
struct Control<P: Recordable> {
    what: &'static str,
    stage: &'static str,
    kind: Option<DivergenceKind>,
    proof: CoreProof<P>,
}

/// Proofs with one value or one shape changed in a known stage. The harness must report the
/// first divergence in that stage. The shape changes are the failures a wrong Metal tracegen or
/// jagged commit would produce (W2): `verify_shard` rejects them in a shape check, where the
/// staged replay (which has no shape checks) would go on or panic.
fn mutated_proofs<P: Recordable>(proof: &CoreProof<P>) -> Vec<Control<P>> {
    let bump = |x: &mut Ext| *x += Ext::one();
    let mut out = Vec::new();
    let mut push = |what, stage, kind, proof| out.push(Control { what, stage, kind, proof });

    let mut p = proof.clone();
    P::bump_digest(&mut p.main_commitment, 3);
    push(P::MAIN_COMMITMENT_CONTROL, "header", None, p);

    let rounds = proof.logup_gkr_proof.round_proofs.len();
    for k in [0, rounds / 2] {
        let mut p = proof.clone();
        bump(&mut p.logup_gkr_proof.round_proofs[k].numerator_1);
        let what = if k == 0 {
            "logup round_proofs[0].numerator_1"
        } else {
            "logup round_proofs[mid].numerator_1"
        };
        push(what, "logup_gkr", None, p);
    }

    for r in [0, 3] {
        let mut p = proof.clone();
        bump(&mut p.zerocheck_proof.univariate_polys[r].coefficients[1]);
        let what =
            if r == 0 { "zerocheck univariate_polys[0]" } else { "zerocheck univariate_polys[3]" };
        push(what, "zerocheck", None, p);
    }

    let mut p = proof.clone();
    bump(&mut p.evaluation_proof.sumcheck_proof.univariate_polys[2].coefficients[1]);
    push("jagged sumcheck univariate_polys[2]", "pcs", None, p);

    // A FRI commit-phase commitment: observed by the basefold verifier.
    let mut p = proof.clone();
    P::bump_digest(&mut p.evaluation_proof.pcs_proof.basefold_proof.fri_commitments[0], 0);
    push("basefold fri_commitments[0]", "pcs", Some(DivergenceKind::Mismatch), p);

    // A FRI query opening: checked after the query indices are sampled, the last challenger
    // operation, so every operation is equal and only the verdict differs.
    let mut p = proof.clone();
    p.evaluation_proof.pcs_proof.basefold_proof.query_phase_openings_and_proofs[0]
        .values
        .as_mut_slice()[0] += Felt::one();
    push(
        "basefold query_phase_openings_and_proofs[0].values[0]",
        "pcs",
        Some(DivergenceKind::Verdict),
        p,
    );

    // Shape changes. A nonzero public value past `num_pv_elts`: rejected before the header.
    let mut p = proof.clone();
    *p.public_values.last_mut().unwrap() += Felt::one();
    push(
        "shape: public_values[last] (past num_pv_elts)",
        "header",
        Some(DivergenceKind::Length),
        p,
    );

    // The first chip's degree one coordinate longer (a leading zero, so the height it encodes and
    // the value observed are unchanged): rejected inside the header, at that chip.
    let mut p = proof.clone();
    p.opened_values.chips.values_mut().next().unwrap().degree.add_dimension(Felt::zero());
    push(
        "shape: first chip's degree one coordinate longer",
        "header",
        Some(DivergenceKind::Length),
        p,
    );

    // The opening rounds one short: rejected after the header, before LogUp-GKR.
    let mut p = proof.clone();
    p.evaluation_proof.row_counts_and_column_counts.rounds.pop();
    push(
        "shape: row_counts_and_column_counts one round short",
        "logup_gkr",
        Some(DivergenceKind::Length),
        p,
    );

    // One main-trace row count changed: the jagged PCS verifier rejects it.
    let mut p = proof.clone();
    p.evaluation_proof.row_counts_and_column_counts.rounds[1][0].0 += 1;
    push("shape: main row count of the first table + 1", "pcs", Some(DivergenceKind::Length), p);

    // The jagged PCS's original main commitment: never observed, bound to the observed main
    // commitment and the table sizes by a hash, so it stops at the same check as the row count.
    let mut p = proof.clone();
    P::bump_digest(&mut p.evaluation_proof.merkle_tree_commitments.rounds[1], 0);
    push(
        "shape: jagged merkle_tree_commitments[1] (hash-bound to the table sizes)",
        "pcs",
        Some(DivergenceKind::Length),
        p,
    );

    // The GKR openings one chip short (a chip set that disagrees with the header): rejected after
    // the header; the staged replay goes into the GKR verifier with mismatched chip sets.
    let mut p = proof.clone();
    p.logup_gkr_proof.logup_evaluations.chip_openings.pop_last();
    push("shape: GKR chip_openings one chip short", "logup_gkr", Some(DivergenceKind::Length), p);

    // The opened values one chip short: the header observes a different chip count, then
    // `verify_shard` rejects the chip set.
    let mut p = proof.clone();
    p.opened_values.chips.pop_last();
    push("shape: opened_values one chip short", "header", Some(DivergenceKind::Mismatch), p);
    out
}

/// Runs the positive controls against the unmutated transcript `base`. Returns a report.
fn positive_controls(
    vk: &MachineVerifyingKey<PlainGC>,
    proof: &CoreProof<PlainGC>,
    base: &Transcript,
) -> String {
    positive_controls_with(&record_transcript, &[], vk, proof, base)
}

/// [`positive_controls`] with the transcript recorder of any machine (V4: the recursion
/// machine's, [`record_transcript_with`]). `kinds` replaces the pinned divergence kind of the
/// named controls where that machine's verifier stops elsewhere (still in the same stage).
fn positive_controls_with<P: Recordable>(
    record: &dyn Fn(&MachineVerifyingKey<P>, &CoreProof<P>) -> Transcript,
    kinds: &[(&str, DivergenceKind)],
    vk: &MachineVerifyingKey<P>,
    proof: &CoreProof<P>,
    base: &Transcript,
) -> String {
    let mut report = String::new();
    let mut zerocheck_runs = Vec::new();
    for Control { what, stage, kind, proof: p } in mutated_proofs(proof) {
        let kind = kinds.iter().find(|(name, _)| *name == what).map(|(_, k)| *k).or(kind);
        let t = record(vk, &p);
        let d = first_divergence(base, &t)
            .unwrap_or_else(|| panic!("positive control {what}: no divergence reported"));
        writeln!(
            report,
            "control {what}: first divergence at event {} ({:?}), stage {}{}, transcript run {}; \
             verdict {}",
            d.index,
            d.kind,
            d.stage,
            stage_note(d.kind),
            d.run,
            t.error.as_deref().unwrap_or("ok")
        )
        .unwrap();
        assert_eq!(d.stage, stage, "positive control {what}: wrong stage\n{report}");
        assert_ne!(d.kind, DivergenceKind::GrindWitness, "{what}");
        if let Some(kind) = kind {
            assert_eq!(d.kind, kind, "positive control {what}: wrong kind\n{report}");
        }
        assert!(t.error.is_some(), "positive control {what}: the mutated proof verified");
        if stage == "zerocheck" {
            zerocheck_runs.push((d.index, d.run));
        }
    }
    // The later sumcheck round diverges later.
    assert!(zerocheck_runs[0] < zerocheck_runs[1], "{zerocheck_runs:?}\n{report}");
    report
}

// ------------------------------------------------------------------------------------------------
// Unit tests (no GPU, no fixture).
// ------------------------------------------------------------------------------------------------

#[test]
fn recording_challenger_is_transparent() {
    // Random programs over the whole API: every output equal to the plain challenger's, and the
    // same final state.
    let mut seed: u64 = 0x5eed_1234;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let log = Log::default();
    for case in 0..200 {
        let mut plain = PlainGC::default_challenger();
        let mut rec = RecordingChallenger::recording(&log);
        for _ in 0..(next() % 60) {
            match next() % 8 {
                0 => {
                    let v = Felt::from_canonical_u32((next() % 0x7f00_0001) as u32);
                    plain.observe(v);
                    rec.observe(v);
                }
                1 => {
                    let d: [Felt; 8] = std::array::from_fn(|i| Felt::from_canonical_usize(i * 7));
                    plain.observe(d);
                    rec.observe(d);
                }
                2 => {
                    let e = Ext::from_canonical_u32((next() % 1000) as u32);
                    plain.observe_ext_element(e);
                    rec.observe_ext_element(e);
                }
                3 => {
                    let a: Felt = plain.sample();
                    let b: Felt = rec.sample();
                    assert_eq!(a, b, "case {case}");
                }
                4 => {
                    let a: Ext = plain.sample_ext_element();
                    let b: Ext = rec.sample_ext_element();
                    assert_eq!(a, b, "case {case}");
                }
                5 => {
                    let bits = (next() % 31) as usize;
                    assert_eq!(plain.sample_bits(bits), rec.sample_bits(bits), "case {case}");
                }
                6 => {
                    let bits = (next() % 4) as usize;
                    let w = Felt::from_canonical_u32((next() % 64) as u32);
                    assert_eq!(plain.check_witness(bits, w), rec.check_witness(bits, w));
                }
                _ => {
                    let data: Vec<Felt> =
                        (0..(next() % 20)).map(Felt::from_canonical_u64).collect();
                    VariableLengthChallenger::<Felt, [Felt; 8]>::observe_variable_length_slice(
                        &mut plain, &data,
                    );
                    VariableLengthChallenger::<Felt, [Felt; 8]>::observe_variable_length_slice(
                        &mut rec, &data,
                    );
                }
            }
        }
        assert_eq!(plain.sponge_state, rec.inner().sponge_state, "case {case}");
        assert_eq!(plain.input_buffer, rec.inner().input_buffer, "case {case}");
        assert_eq!(plain.output_buffer, rec.inner().output_buffer, "case {case}");
    }
    assert!(!log.events().is_empty());
}

#[test]
fn recording_grind_matches_plain_grind_check() {
    // `grind` on the recording challenger returns a witness the plain challenger accepts, and
    // records the grind marker, the witness observe and the bits sample.
    let log = Log::default();
    let mut rec = RecordingChallenger::recording(&log);
    let mut plain = PlainGC::default_challenger();
    for i in 0..5u32 {
        rec.observe(Felt::from_canonical_u32(i));
        plain.observe(Felt::from_canonical_u32(i));
    }
    let w = rec.grind(8);
    assert!(plain.check_witness(8, w));
    assert_eq!(plain.sponge_state, rec.inner().sponge_state);
    let events = log.events();
    let n = events.len();
    assert_eq!(events[n - 3].op, Op::Grind { bits: 8 });
    assert_eq!(events[n - 2].op, Op::Observe(w.as_canonical_u32()));
    assert!(matches!(events[n - 1].op, Op::SampleBits { bits: 8, value: 0, .. }));
}

#[test]
fn recording_clones_are_forks() {
    let log = Log::default();
    let mut a = RecordingChallenger::recording(&log);
    a.observe(Felt::one());
    let mut b = a.clone();
    b.observe(Felt::two());
    let events = log.events();
    assert_eq!(events[1].op, Op::Fork { child: 1 });
    assert_eq!(events[2].chal, 1);
    // A context challenger records nothing.
    let mut c = RecordingGC::default_challenger();
    c.observe(Felt::one());
    assert_eq!(log.events().len(), 3);
}

fn ev(stage: &str, op: Op) -> Event {
    Event { stage: stage.to_string(), chal: 0, op }
}

#[test]
fn divergence_reports_stage_run_and_kind() {
    let base = Transcript {
        events: vec![
            ev("header", Op::Observe(1)),
            ev("header", Op::Observe(2)),
            ev("zerocheck", Op::Sample(5)),
            ev("zerocheck", Op::Observe(3)), // run 1
            ev("zerocheck", Op::Sample(6)),
            ev("zerocheck", Op::Observe(4)), // run 2
            ev("zerocheck", Op::Sample(7)),
            ev("pcs", Op::Grind { bits: 4 }),
            ev("pcs", Op::Observe(9)),
            ev("pcs", Op::SampleBits { bits: 4, element: 16, value: 0 }),
        ],
        error: None,
    };
    assert!(first_divergence(&base, &base).is_none());
    assert_eq!(transcript_runs(&base.events), vec![0, 0, 0, 1, 1, 2, 2, 0, 0, 0]);

    let mut b = base.clone();
    b.events[5].op = Op::Observe(40);
    let d = first_divergence(&base, &b).unwrap();
    assert_eq!(
        (d.index, d.kind, d.stage.as_str(), d.run),
        (5, DivergenceKind::Mismatch, "zerocheck", 2)
    );

    let mut b = base.clone();
    b.events[8].op = Op::Observe(10);
    let d = first_divergence(&base, &b).unwrap();
    assert_eq!((d.index, d.kind, d.stage.as_str()), (8, DivergenceKind::GrindWitness, "pcs"));
    assert_eq!(d.grinds_before, 1);

    let mut b = base.clone();
    b.events.truncate(4);
    b.error = Some("zerocheck: bad".into());
    let d = first_divergence(&base, &b).unwrap();
    assert_eq!(
        (d.index, d.kind, d.stage.as_str(), d.run),
        (4, DivergenceKind::Length, "zerocheck", 1)
    );
    assert!(divergence_report("a", &base, "b", &b).contains("FIRST DIVERGENCE at event 4"));

    // Equal operations, different verdicts (a shape check after the last operation).
    let mut b = base.clone();
    b.error = Some("shape: row counts".into());
    let d = first_divergence(&base, &b).unwrap();
    assert_eq!(
        (d.index, d.kind, d.stage.as_str(), d.grinds_before),
        (10, DivergenceKind::Verdict, "pcs", 1)
    );
    assert!(divergence_report("a", &base, "b", &b).contains("(Verdict)"));

    let text = base.to_text();
    assert_eq!(Transcript::from_text(&text), base);
    assert_eq!(Transcript::from_text(&b.to_text()), b);
}

/// E-W1b-9: a verdict with newlines (a caught `assert_eq!` panic) and backslashes survives the
/// one-line text format.
#[test]
fn verdict_with_newlines_round_trips() {
    for verdict in
        ["a\nb", "assertion `left == right` failed\n  left: 1\n right: 2", "x\\ny\\", "\n"]
    {
        let t =
            Transcript { events: vec![ev("vk", Op::Observe(7))], error: Some(verdict.to_string()) };
        let text = t.to_text();
        assert_eq!(text.lines().filter(|l| l.starts_with("# verdict: ")).count(), 1, "{text}");
        let back = Transcript::from_text(&text);
        assert_eq!(back.error.as_deref(), Some(verdict));
        assert_eq!(back.events.len(), 1);
    }
}

#[test]
fn merge_replays_reports_shape_rejections() {
    let staged = vec![
        ev("vk", Op::Observe(1)),
        ev("header", Op::Observe(2)),
        ev("header", Op::Observe(3)),
        ev("logup_gkr", Op::Sample(4)),
    ];
    let as_full = |events: &[Event]| {
        events.iter().map(|e| Event { stage: "shard".into(), ..e.clone() }).collect::<Vec<_>>()
    };

    // Accepted by both: the staged transcript.
    let t = merge_replays(&Ok(()), &as_full(&staged), Ok(Ok(())), staged.clone());
    assert_eq!(t, Transcript { events: staged.clone(), error: None });

    // (a)/(b): `verify_shard` stopped inside the header for shape, the staged replay went on and
    // panicked in verifier code. The transcript is the full call's prefix, with stages.
    let full_err = Err("invalid shape of proof".to_string());
    let t = merge_replays(&full_err, &as_full(&staged[..2]), Err("boom".into()), staged.clone());
    assert_eq!(t.events, staged[..2].to_vec());
    let e = t.error.unwrap();
    assert!(e.starts_with("shape: invalid shape of proof"), "{e}");
    assert!(
        e.contains("verify_shard recorded 2 events, the last one in stage header")
            && e.contains("panicked: boom"),
        "{e}"
    );

    // The staged replay stopped first: the rest of the full call's operations, labelled after
    // the last stage it reached (never the full call's placeholder label).
    let t = merge_replays(&full_err, &as_full(&staged), Err("boom".into()), staged[..3].to_vec());
    assert_eq!(&t.events[..3], &staged[..3]);
    assert_eq!(t.events[3].stage, "unstaged-after-header");
    assert_eq!(t.events[3].op, staged[3].op);
    let base = Transcript { events: staged.clone(), error: None };
    // An unstaged event matches the staged one with the same operation: only the verdict
    // differs, at the end, named by the staged side.
    let d = first_divergence(&base, &t).unwrap();
    assert_eq!((d.index, d.kind, d.stage.as_str()), (4, DivergenceKind::Verdict, "logup_gkr"));
    // A changed unstaged operation is reported in the golden's stage.
    let mut changed = t.clone();
    changed.events[3].op = Op::Sample(40);
    let d = first_divergence(&base, &changed).unwrap();
    assert_eq!((d.index, d.kind, d.stage.as_str()), (3, DivergenceKind::Mismatch, "logup_gkr"));
    // An operation past the golden's end keeps the unstaged label (no staged side has one).
    let mut longer = t.clone();
    longer.events.push(ev("unstaged-after-header", Op::Observe(5)));
    let d = first_divergence(&base, &longer).unwrap();
    assert_eq!(
        (d.index, d.kind, d.stage.as_str()),
        (4, DivergenceKind::Length, "unstaged-after-header")
    );
    assert!(t
        .error
        .unwrap()
        .contains("recorded 4 events, the last one in stage unstaged-after-header"));

    // (c): every operation equal, the staged replay accepts, `verify_shard` rejects after the
    // PCS step.
    let t = merge_replays(&full_err, &as_full(&staged), Ok(Ok(())), staged.clone());
    assert_eq!(t.events, staged);
    assert!(t.error.unwrap().contains("accepted the proof"));
    let base = Transcript { events: staged.clone(), error: None };
    let rejected = merge_replays(&full_err, &as_full(&staged), Ok(Ok(())), staged.clone());
    assert_eq!(first_divergence(&base, &rejected).unwrap().kind, DivergenceKind::Verdict);

    // Both stopped at the same operation: the staged verdict, which names the stage.
    let t = merge_replays(
        &Err("x".into()),
        &as_full(&staged),
        Ok(Err("logup_gkr: bad".into())),
        staged.clone(),
    );
    assert_eq!(t.error.as_deref(), Some("logup_gkr: bad"));
}

#[test]
#[should_panic(expected = "the staged replay drifted from verify_shard (on a rejected proof)")]
fn merge_replays_catches_drift_on_rejected_proofs() {
    let staged = vec![ev("header", Op::Observe(2)), ev("header", Op::Observe(3))];
    let full = vec![ev("shard", Op::Observe(2)), ev("shard", Op::Observe(9))];
    merge_replays(&Err("x".into()), &full, Ok(Ok(())), staged);
}

#[test]
#[should_panic(expected = "the staged replay does not")]
fn merge_replays_catches_a_staged_panic_on_accepted_proofs() {
    let staged = vec![ev("header", Op::Observe(2))];
    let full = vec![ev("shard", Op::Observe(2))];
    merge_replays(&Ok(()), &full, Err("boom".into()), staged);
}

#[test]
fn metal_run_acceptance_checks_the_verdict() {
    let golden = Transcript {
        events: vec![
            ev("logup_gkr", Op::Grind { bits: 12 }),
            ev("logup_gkr", Op::Observe(77)),
            ev("logup_gkr", Op::Sample(5)),
        ],
        error: None,
    };
    // A race-mode witness: everything after it differs.
    let mut raced = golden.clone();
    raced.events[1].op = Op::Observe(72826921);
    raced.events[2].op = Op::Sample(6);
    assert_eq!(first_divergence(&golden, &raced).unwrap().kind, DivergenceKind::GrindWitness);
    assert_eq!(metal_run_problem(false, &golden, &raced), None);
    assert!(metal_run_problem(true, &golden, &raced).unwrap().contains("GrindWitness"));

    // The same, but the proof is rejected later: the race-mode comparison alone would pass it.
    let mut rejected = raced.clone();
    rejected.error = Some("zerocheck: inconsistency with claimed sum".into());
    assert_eq!(first_divergence(&golden, &rejected).unwrap().kind, DivergenceKind::GrindWitness);
    let problem = metal_run_problem(false, &golden, &rejected).unwrap();
    assert!(problem.contains("does not verify"), "{problem}");
    assert!(metal_run_problem(true, &golden, &rejected).is_some());

    assert_eq!(metal_run_problem(true, &golden, &golden), None);
}

#[test]
#[should_panic(expected = "metal: run 1 does not verify")]
fn compare_repeats_checks_every_verdict() {
    let ok = Transcript { events: vec![ev("pcs", Op::Observe(1))], error: None };
    let bad = Transcript { error: Some("pcs: bad".into()), ..ok.clone() };
    compare_repeats("metal", &[ok, bad], &[vec![], vec![]], &mut String::new());
}

// ------------------------------------------------------------------------------------------------
// The harness (ignored; `sp1-gpu/tools/metal/t2p/t2p.sh`).
// ------------------------------------------------------------------------------------------------

fn write_text(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// The proof and its verifying key, serialized (JSON: field order fixed, maps are `BTreeMap`s).
fn proof_bytes(run: &ProofRun) -> Vec<u8> {
    serde_json::to_vec(&(&run.vk, &run.proof)).unwrap()
}

/// Compares the runs with run 0: transcripts (and proof bytes in the deterministic-grind mode)
/// equal, or, outside it, equal up to the first grinding witness.
fn compare_repeats(
    label: &str,
    transcripts: &[Transcript],
    bytes: &[Vec<u8>],
    report: &mut String,
) {
    let det = deterministic_grind();
    for (i, t) in transcripts.iter().enumerate() {
        assert!(
            t.error.is_none(),
            "{label}: run {i} does not verify ({})\n{report}{}",
            t.error.as_deref().unwrap_or_default(),
            divergence_report("run0", &transcripts[0], &format!("run{i}"), t)
        );
    }
    for i in 1..transcripts.len() {
        let d = first_divergence(&transcripts[0], &transcripts[i]);
        writeln!(
            report,
            "{label} repeat {i} vs 0: {}; proof bytes {}",
            match &d {
                None => "transcripts equal".to_string(),
                Some(d) =>
                    format!("first divergence at {} ({:?}, stage {})", d.index, d.kind, d.stage),
            },
            if bytes[i] == bytes[0] { "equal" } else { "differ" }
        )
        .unwrap();
        if det {
            assert!(
                d.is_none(),
                "{label}: repeat {i} differs in deterministic-grind mode\n{report}{}",
                divergence_report("run0", &transcripts[0], &format!("run{i}"), &transcripts[i])
            );
            assert!(bytes[i] == bytes[0], "{label}: repeat {i} proof bytes differ\n{report}");
        } else if let Some(d) = d {
            assert_eq!(
                d.kind,
                DivergenceKind::GrindWitness,
                "{label}: repeat {i} differs before a grind\n{report}{}",
                divergence_report("run0", &transcripts[0], &format!("run{i}"), &transcripts[i])
            );
        }
    }
}

/// Executes the fixture's guest and returns its shard, with `global_dependencies_opt` as given
/// (off for the CPU prover, on for the GPU prover), its summary and the whole run's cycles.
fn execute_fixture(
    spec: &Spec,
    global_dependencies_opt: bool,
) -> (ExecutionRecord, serde_json::Value, u64) {
    let elf_path = elf_dir().join(spec.elf);
    let elf = fs::read(&elf_path).unwrap_or_else(|e| panic!("{}: {e}", elf_path.display()));
    let program = Arc::new(Program::from(&elf).expect("ELF"));
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&spec.input.to_le_bytes());
    let t = Instant::now();
    let (records, cycles) = generate_records::<Felt>(
        program,
        stdin,
        fixture_opts(spec, global_dependencies_opt),
        [0; PROOF_NONCE_NUM_WORDS],
    )
    .expect("execution");
    eprintln!(
        "t2p: {} global_dependencies_opt={global_dependencies_opt}: {} records, {cycles} cycles, {:.1} s",
        spec.name,
        records.len(),
        t.elapsed().as_secs_f64()
    );
    let record = records.into_iter().nth(spec.shard).expect("no such shard");
    let summary = record_summary(&record);
    (record, summary, cycles)
}

/// The fixture's shard for one prover, re-executed and checked against the captured manifest:
/// the same ELF bytes, options and shard.
fn fixture_record(global_dependencies_opt: bool) -> ExecutionRecord {
    let dir = fixture_dir();
    let manifest_path = dir.join("manifest.json");
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&manifest_path)
            .unwrap_or_else(|e| panic!("{}: {e} (run t2p_capture)", manifest_path.display())),
    )
    .unwrap();
    let spec = spec(&fixture_name());
    check_threshold_env(&spec);
    assert_eq!(manifest["input_u32_le"], spec.input, "T2P_INPUT differs from the fixture");
    assert_eq!(manifest["element_threshold"], spec.element_threshold);
    assert_eq!(manifest["shard"], spec.shard);
    assert_eq!(
        manifest["elf_sha256"].as_str().unwrap(),
        sha256_hex(&elf_dir().join(spec.elf)),
        "the fixture ELF changed"
    );
    let (record, summary, _) = execute_fixture(&spec, global_dependencies_opt);
    assert_eq!(summary, manifest["record_summary"], "the shard differs from the captured one");
    record
}

#[tokio::test]
#[ignore = "T2′ fixture capture; run via sp1-gpu/tools/metal/t2p/t2p.sh"]
async fn t2p_capture() {
    let spec = spec(&fixture_name());
    check_threshold_env(&spec);
    let dir = fixture_dir();
    fs::create_dir_all(&dir).unwrap();
    let elf_path = elf_dir().join(spec.elf);

    // The CPU record and the GPU record must be the same shard of the same run.
    let (cpu_record, cpu_summary, cycles) = execute_fixture(&spec, false);
    let (gpu_record, gpu_summary, _) = execute_fixture(&spec, true);
    assert_eq!(cpu_summary, gpu_summary, "the CPU and the GPU record are not the same shard");
    assert!(!cpu_record.global_dependencies_opt && gpu_record.global_dependencies_opt);
    // Executing again gives the same shard (the fixture is re-executed at every run).
    let (_, again, _) = execute_fixture(&spec, false);
    assert_eq!(cpu_summary, again, "execution is not deterministic");

    let machine = RiscvAir::<Felt>::machine();
    let heights = machine
        .chips()
        .iter()
        .filter_map(|c| {
            c.num_rows(&cpu_record).filter(|&n| n > 0).map(|n| (c.name().to_string(), n))
        })
        .collect::<BTreeMap<_, _>>();
    let area: usize = machine
        .chips()
        .iter()
        .filter_map(|c| heights.get(c.name()).map(|&h| h * (c.width() + c.preprocessed_width())))
        .sum();
    let manifest = serde_json::json!({
        "item": "T2' (sp1-gpu/docs/metal-port/PLAN.md section 6)",
        "fixture": spec.name,
        "elf": spec.elf,
        "elf_dir": elf_dir(),
        "elf_sha256": sha256_hex(&elf_path),
        "input_u32_le": spec.input,
        "element_threshold": spec.element_threshold,
        "shard_size": fixture_opts(&spec, false).shard_size,
        "shard": spec.shard,
        "cycles_whole_run": cycles,
        "chip_heights": heights,
        "trace_area_main_plus_preprocessed": area,
        "record_summary": cpu_summary,
        "records": "re-executed at every run: global_dependencies_opt off for the CPU prover, on for the GPU prover",
        "proof_nonce": vec![0u32; PROOF_NONCE_NUM_WORDS],
        "env": env_echo(),
    });
    write_text(&dir.join("manifest.json"), &serde_json::to_string_pretty(&manifest).unwrap());
    eprintln!("t2p: fixture {} written to {}", spec.name, dir.display());
    eprintln!("{}", serde_json::to_string_pretty(&manifest).unwrap());
}

#[tokio::test]
#[ignore = "T2′ CPU prover runs; run via sp1-gpu/tools/metal/t2p/t2p.sh"]
async fn t2p_cpu() {
    let dir = fixture_dir();
    let record = fixture_record(false);
    let runs = repeat_count(2);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let out_dir = dir.join(format!("cpu-{mode}"));
    let mut report = format!(
        "# T2' CPU run, fixture {}, {runs} run(s), mode {mode}\n{}",
        fixture_name(),
        env_echo()
    );

    let proofs = prove_cpu(record, runs).await;
    let mut transcripts = Vec::new();
    let mut bytes = Vec::new();
    for (i, run) in proofs.iter().enumerate() {
        let t = Instant::now();
        let transcript = record_transcript(&run.vk, &run.proof);
        writeln!(
            report,
            "run {i}: setup {:.2} s, prove {:.2} s, replay {:.2} s, {} events, {} grind checks, stages {:?}, verdict {}",
            run.setup_secs,
            run.prove_secs,
            t.elapsed().as_secs_f64(),
            transcript.events.len(),
            transcript.grind_count(),
            transcript.stage_counts(),
            transcript.error.as_deref().unwrap_or("ok"),
        )
        .unwrap();
        assert!(transcript.error.is_none(), "the CPU proof does not verify: {report}");
        bytes.push(proof_bytes(run));
        transcripts.push(transcript);
    }
    compare_repeats("cpu", &transcripts, &bytes, &mut report);

    // Positive controls on run 0.
    report += &positive_controls(&proofs[0].vk, &proofs[0].proof, &transcripts[0]);

    // The golden: written once, then compared.
    let golden = out_dir.join("transcript.txt");
    if !golden.exists() || std::env::var("T2P_UPDATE").is_ok_and(|v| v == "1") {
        write_text(&golden, &transcripts[0].to_text());
        fs::write(out_dir.join("proof.bin"), &bytes[0]).unwrap();
        writeln!(report, "golden written: {}", golden.display()).unwrap();
    } else {
        let stored = Transcript::from_text(&fs::read_to_string(&golden).unwrap());
        let d = first_divergence(&stored, &transcripts[0]);
        let stored_bytes = fs::read(out_dir.join("proof.bin")).unwrap();
        writeln!(
            report,
            "vs stored golden: {}; proof bytes {}",
            d.as_ref().map_or("transcripts equal".to_string(), |d| format!(
                "divergence at {} ({:?}, stage {})",
                d.index, d.kind, d.stage
            )),
            if stored_bytes == bytes[0] { "equal" } else { "differ" }
        )
        .unwrap();
        if det {
            assert!(
                d.is_none() && stored_bytes == bytes[0],
                "differs from the stored golden\n{report}{}",
                divergence_report("golden", &stored, "run0", &transcripts[0])
            );
        } else if let Some(d) = d {
            assert_eq!(d.kind, DivergenceKind::GrindWitness, "{report}");
        }
    }
    writeln!(report, "peak RSS {:.2} GiB", peak_rss_bytes() as f64 / (1u64 << 30) as f64).unwrap();
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
}

#[tokio::test]
#[ignore = "T2′ Metal prover runs; run via sp1-gpu/tools/metal/t2p/t2p.sh"]
async fn t2p_metal() {
    let dir = fixture_dir();
    let spec = spec(&fixture_name());
    assert!(
        std::env::var("SP1_GPU_ELEMENT_THRESHOLD").is_ok(),
        "set SP1_GPU_ELEMENT_THRESHOLD={} (t2p.sh does): the Metal prover's trace buffers must be \
         sized for the fixture's threshold (E-W1-5)",
        spec.element_threshold
    );
    let record = fixture_record(true);
    let runs = repeat_count(1);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let golden_path = dir.join(format!("cpu-{mode}/transcript.txt"));
    let golden = Transcript::from_text(
        &fs::read_to_string(&golden_path)
            .unwrap_or_else(|e| panic!("{}: {e} (run t2p_cpu first)", golden_path.display())),
    );
    let out_dir = dir.join(format!("metal-{mode}"));
    let mut report = format!(
        "# T2' Metal run, fixture {}, {runs} run(s), mode {mode}\n{}",
        fixture_name(),
        env_echo()
    );

    let proofs = prove_metal(record, runs, spec.element_threshold)
        .await
        .unwrap_or_else(|e| panic!("the Metal prover refused this budget: {e}"));
    let mut transcripts = Vec::new();
    let mut bytes = Vec::new();
    for (i, (run, info)) in proofs.iter().enumerate() {
        report += &phase_report(i, info);
        let transcript = record_transcript(&run.vk, &run.proof);
        write_text(&out_dir.join(format!("transcript-{i}.txt")), &transcript.to_text());
        writeln!(report, "run {i}: setup {:.2} s, prove {:.2} s", run.setup_secs, run.prove_secs)
            .unwrap();
        report += &divergence_report("cpu", &golden, "metal", &transcript);
        bytes.push(proof_bytes(run));
        transcripts.push(transcript);
    }
    report += &phase_summary(
        &proofs.iter().map(|(_, info)| info).collect::<Vec<_>>(),
        &proofs.iter().map(|(run, _)| run.prove_secs).collect::<Vec<_>>(),
    );
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    for (i, t) in transcripts.iter().enumerate() {
        writeln!(
            report,
            "metal run {i}: {}",
            metal_run_problem(det, &golden, t).as_deref().unwrap_or("accepted")
        )
        .unwrap();
    }
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
    for (i, t) in transcripts.iter().enumerate() {
        if let Some(problem) = metal_run_problem(det, &golden, t) {
            panic!(
                "Metal run {i}: {problem}\n{report}{}",
                divergence_report("cpu", &golden, "metal", t)
            );
        }
        if det {
            let cpu_bytes = fs::read(dir.join("cpu-det/proof.bin")).unwrap();
            assert!(
                bytes[i] == cpu_bytes,
                "Metal run {i}: proof bytes differ from the CPU golden\n{report}"
            );
        }
    }
    compare_repeats("metal", &transcripts, &bytes, &mut report);
}

/// G-BUD (PLAN section 7; I6): under a working-set budget below the 24 GB tier
/// (`SP1_METAL_MAX_WORKING_SET_BYTES`, about 10.7 GiB for a 16 GB Mac) the Metal core prover
/// refuses with the budget error, without a panic and before anything is allocated for it. Run
/// as `T2P_BUDGET=11489037516 t2p.sh refuse`.
#[tokio::test]
#[ignore = "T2′ G-BUD refusal; run via sp1-gpu/tools/metal/t2p/t2p.sh refuse"]
async fn t2p_metal_refuses() {
    let budget: u64 = std::env::var("SP1_METAL_MAX_WORKING_SET_BYTES")
        .expect("set SP1_METAL_MAX_WORKING_SET_BYTES (t2p.sh does from T2P_BUDGET)")
        .parse()
        .expect("SP1_METAL_MAX_WORKING_SET_BYTES in bytes");
    let (_, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    assert_eq!(
        total as u64, budget,
        "the allocator's budget is not SP1_METAL_MAX_WORKING_SET_BYTES"
    );
    // A task of its own, so that a panic comes back as a `JoinError` and is reported as one. The
    // allocator's free bytes are read inside the task scope (its streams hold a few small
    // buffers of their own) just before and after the prover is asked for.
    let outcome = tokio::spawn(async {
        sp1_gpu_cudart::run_in_place(|scope| async move {
            let (free_before, _) = sp1_gpu_cudart::cuda_memory_info().unwrap();
            let r = sp1_gpu_prover::try_core_prover_and_verifier(scope, RiscvAir::machine())
                .await
                .map(|_| ());
            let (free_after, _) = sp1_gpu_cudart::cuda_memory_info().unwrap();
            (r, free_before, free_after)
        })
        .await
        .await
        .unwrap()
    })
    .await;
    let report = match &outcome {
        Err(join) => panic!("the Metal prover panicked instead of refusing: {join}"),
        Ok((Ok(()), ..)) => {
            panic!("the Metal prover was built under a {:.2} GiB budget", gib(budget))
        }
        Ok((Err(e), free_before, free_after)) => format!(
            "# T2' G-BUD refusal, fixture {}\n{}refused cleanly: {e}\nbudget {budget} B ({:.2} GiB), \
             allocator free before {free_before} B, after {free_after} B\n{}",
            fixture_name(),
            env_echo(),
            gib(budget),
            memory_line("after the refusal")
        ),
    };
    eprintln!("{report}");
    write_text(
        &fixture_dir().join(format!("metal-budget/refuse-report-{}.txt", std::process::id())),
        &report,
    );
    let (r, free_before, free_after) = outcome.unwrap();
    let e = r.unwrap_err();
    assert_eq!(e.budget, budget);
    assert!(e.budget < e.min_budget);
    assert!(e.to_string().contains("SP1_METAL_MAX_WORKING_SET_BYTES"), "{e}");
    assert_eq!(free_after, free_before, "the refusal allocated device memory");
}

// ------------------------------------------------------------------------------------------------
// The commit stage (I1): Metal setup and main-trace commitment against the CPU golden.
// ------------------------------------------------------------------------------------------------

/// The commit stage's part of a transcript, stages `vk` and `header`, as `verify_shard` records
/// it (`staged_verify`'s first two stages), from a prover's verifying key, public values, main
/// commitment and main chip heights (sorted by name, as `opened_values.chips`).
fn commit_stage_transcript(
    vk: &MachineVerifyingKey<PlainGC>,
    public_values: &[Felt],
    main_commitment: [Felt; 8],
    chips: &BTreeMap<String, usize>,
) -> Transcript {
    let rvk: MachineVerifyingKey<RecordingGC> = retype(vk);
    let log = Log::default();
    let mut challenger = RecordingChallenger::recording(&log);
    log.set_stage("vk");
    rvk.observe_into(&mut challenger);
    log.set_stage("header");
    VariableLengthChallenger::<Felt, [Felt; 8]>::observe_constant_length_extension_slice::<Felt>(
        &mut challenger,
        public_values,
    );
    challenger.observe(main_commitment);
    challenger.observe(Felt::from_canonical_usize(chips.len()));
    for (name, &height) in chips {
        challenger.observe(Felt::from_canonical_usize(height));
        challenger.observe(Felt::from_canonical_usize(name.len()));
        for byte in name.as_bytes() {
            challenger.observe(Felt::from_canonical_u8(*byte));
        }
    }
    Transcript { events: log.events(), error: None }
}

/// The leading `vk` and `header` events of a full transcript.
fn commit_stage_prefix(t: &Transcript) -> Transcript {
    let events =
        t.events.iter().take_while(|e| e.stage == "vk" || e.stage == "header").cloned().collect();
    Transcript { events, error: None }
}

/// This process's `phys_footprint` and its lifetime maximum (G-MEM, PLAN 2.2 item 7), from
/// `proc_pid_rusage(RUSAGE_INFO_V4)`: `ri_phys_footprint` is the 8th and
/// `ri_lifetime_max_phys_footprint` the 29th 64-bit field after the 16-byte uuid
/// (`<sys/resource.h>`).
fn phys_footprint() -> (u64, u64) {
    #[repr(C)]
    struct RusageInfoV4 {
        uuid: [u8; 16],
        fields: [u64; 40],
    }
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
    }
    let mut info = RusageInfoV4 { uuid: [0; 16], fields: [0; 40] };
    // SAFETY: `info` is larger than a `rusage_info_v4` and valid for writes.
    let rc = unsafe {
        proc_pid_rusage(std::process::id() as i32, 4, (&mut info as *mut RusageInfoV4).cast())
    };
    assert_eq!(rc, 0, "proc_pid_rusage");
    (info.fields[7], info.fields[28])
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// One line of G-MEM numbers after a phase: the device bytes `sp1-gpu-cudart` holds now and the
/// phase's peak (`vram_snapshot_mib`, reset at the phase start), `cuda_memory_info`'s budget minus
/// free (the allocator's bytes in use, not its cache, plus the budget's host reserve), and
/// `phys_footprint` (now and the process's lifetime maximum).
fn memory_line(phase: &str) -> String {
    let (cur_mib, peak_mib) = sp1_gpu_cudart::vram_snapshot_mib();
    let (free, total) = sp1_gpu_cudart::cuda_memory_info().unwrap();
    let (fp, fp_max) = phys_footprint();
    format!(
        "G-MEM {phase}: cudart live {cur_mib} MiB (phase peak {peak_mib} MiB), budget - free \
         {:.2} GiB, phys_footprint {:.2} GiB (lifetime max {:.2} GiB)\n",
        gib((total - free) as u64),
        gib(fp),
        gib(fp_max)
    )
}

/// What one Metal commit-stage run produced.
struct CommitRun {
    vk: MachineVerifyingKey<PlainGC>,
    public_values: Vec<Felt>,
    main_commitment: [Felt; 8],
    chips: BTreeMap<String, usize>,
    setup_secs: f64,
    commit_secs: f64,
}

/// The Metal prover's commit stage on the fixture: `setup` (preprocessed jagged tracegen, coset
/// DFT, Merkle commitment: the vk), then the main traces as `prove_shard_with_pk` makes them
/// (`main_tracegen_permit`, from the CPU record through the pinned shared buffer) and their
/// commitment as `CudaShardProverInner::commit_traces` makes it (`sp1_gpu_commit::commit_multilinears`
/// with the core basefold prover's parameters and the tier's `drop_ldes`). Nothing after the
/// commitment runs.
async fn commit_metal(
    record: ExecutionRecord,
    runs: usize,
    element_threshold: u64,
) -> (Vec<CommitRun>, String) {
    use sp1_gpu_cudart::PinnedBuffer;
    use sp1_gpu_merkle_tree::{CudaTcsProver, Poseidon2SP1Field16CudaProver};
    use sp1_hypercube::prover::ProverSemaphore;
    sp1_gpu_cudart::run_in_place(move |scope| async move {
        let mut mem = String::new();
        sp1_gpu_cudart::vram_reset_peak();
        let (cuda_prover, verifier) =
            sp1_gpu_prover::core_prover_and_verifier(scope.clone(), RiscvAir::machine()).await;
        let opts = sp1_gpu_prover::local_gpu_opts();
        assert_eq!(
            opts.sharding_threshold.element_threshold, element_threshold,
            "the Metal prover's element threshold is not the fixture's"
        );
        assert_eq!(verifier.log_stacking_height(), CORE_LOG_STACKING_HEIGHT);
        assert_eq!(verifier.max_log_row_count(), CORE_MAX_LOG_ROW_COUNT);
        mem += &memory_line("prover built (trace buffers, twiddles, bytecode)");
        let machine = RiscvAir::<Felt>::machine();
        let prover = SimpleProver::new(verifier.shard_verifier().clone(), cuda_prover);
        let basefold = sp1_gpu_basefold::FriCudaProver::<PlainGC, _, Felt>::new(
            Poseidon2SP1Field16CudaProver::new(&scope),
            core_fri_config(),
            CORE_LOG_STACKING_HEIGHT,
        );
        // The prover's own pinned buffers are its pool's; this one has the same size
        // (`trace_buffer_sizes(...).core`, as `core_prover_and_verifier` sizes them).
        let capacity = sp1_gpu_prover::trace_buffer_sizes(&opts).core;
        let queue = Arc::new(slop_futures::queue::WorkerQueue::new(vec![
            PinnedBuffer::<Felt>::with_capacity(capacity),
        ]));
        let program = record.program.clone();
        let record = Arc::new(record);
        let mut out = Vec::new();
        for i in 0..runs {
            sp1_gpu_cudart::vram_reset_peak();
            let t = Instant::now();
            let (pk, vk) = prover.setup(program.clone()).await;
            // SAFETY: the proving key is used only here.
            let pk = unsafe { pk.into_inner() };
            let setup_secs = t.elapsed().as_secs_f64();
            mem += &memory_line(&format!("run {i} setup (preprocessed commit)"));
            sp1_gpu_cudart::vram_reset_peak();
            let t = Instant::now();
            let buffer = queue.clone().pop().await.unwrap();
            let (public_values, chip_set, _permit, traces) =
                sp1_gpu_jagged_tracegen::main_tracegen_permit(
                    &machine,
                    record.clone(),
                    &pk.preprocessed_data,
                    &buffer,
                    CORE_LOG_STACKING_HEIGHT,
                    CORE_MAX_LOG_ROW_COUNT as u32,
                    &scope,
                    ProverSemaphore::new(1),
                    true,
                    None,
                )
                .await;
            mem += &memory_line(&format!("run {i} main tracegen"));
            sp1_gpu_cudart::vram_reset_peak();
            let (main_commitment, _data) = sp1_gpu_commit::commit_multilinears::<PlainGC, _>(
                &traces,
                CORE_MAX_LOG_ROW_COUNT as u32,
                false,
                opts.drop_ldes,
                &basefold,
            )
            .unwrap();
            scope.synchronize().await.unwrap();
            let commit_secs = t.elapsed().as_secs_f64();
            mem += &memory_line(&format!("run {i} main commit"));
            let shard_chips = machine.smallest_cluster(&chip_set).unwrap();
            let chips: BTreeMap<String, usize> = traces
                .dense()
                .main_table_index
                .iter()
                .map(|(name, t)| (name.clone(), t.poly_size))
                .collect();
            assert_eq!(chips.len(), shard_chips.len(), "main table index vs the shard's cluster");
            eprintln!(
                "t2p: metal commit run {i}: setup {setup_secs:.2} s, main tracegen + commit \
                 {commit_secs:.2} s"
            );
            out.push(CommitRun {
                vk,
                public_values,
                main_commitment,
                chips,
                setup_secs,
                commit_secs,
            });
            drop(traces);
            drop(buffer);
        }
        (out, mem)
    })
    .await
    .await
    .unwrap()
}

/// T2′ acceptance of the commit stage (I1; E-W1b-9): the Metal prover's vk (preprocessed
/// commitment and everything else in it) and main commitment equal the CPU golden's, and the
/// `vk` and `header` stages of the transcript they give equal the golden's event for event.
/// Every repeat must equal run 0.
#[tokio::test]
#[ignore = "T2′ Metal commit stage; run via sp1-gpu/tools/metal/t2p/t2p.sh commit"]
async fn t2p_metal_commit() {
    let dir = fixture_dir();
    let spec = spec(&fixture_name());
    assert!(
        std::env::var("SP1_GPU_ELEMENT_THRESHOLD").is_ok(),
        "set SP1_GPU_ELEMENT_THRESHOLD={} (t2p.sh does, E-W1-5)",
        spec.element_threshold
    );
    let record = fixture_record(true);
    let runs = repeat_count(1);
    let mode = if deterministic_grind() { "det" } else { "race" };
    let golden_dir = dir.join(format!("cpu-{mode}"));
    let golden = Transcript::from_text(
        &fs::read_to_string(golden_dir.join("transcript.txt"))
            .unwrap_or_else(|e| panic!("{}: {e} (run t2p_cpu first)", golden_dir.display())),
    );
    let (golden_vk, golden_proof): (MachineVerifyingKey<PlainGC>, CoreProof<PlainGC>) =
        serde_json::from_slice(&fs::read(golden_dir.join("proof.bin")).unwrap()).unwrap();
    let golden_prefix = commit_stage_prefix(&golden);
    let golden_chips: BTreeMap<String, usize> = golden_proof
        .opened_values
        .chips
        .iter()
        .map(|(name, v)| {
            let h = v.degree.iter().fold(Felt::zero(), |acc, &x| x + Felt::two() * acc);
            (name.clone(), h.as_canonical_u32() as usize)
        })
        .collect();
    // The golden's own commit-stage transcript, rebuilt from its proof, is its prefix (a check
    // of this function against the staged replay).
    assert!(
        first_divergence(
            &golden_prefix,
            &commit_stage_transcript(
                &golden_vk,
                &golden_proof.public_values,
                golden_proof.main_commitment,
                &golden_chips
            )
        )
        .is_none(),
        "commit_stage_transcript does not rebuild the golden's vk and header stages"
    );

    let mut report = format!(
        "# T2' Metal commit stage, fixture {}, {runs} run(s), golden cpu-{mode}\n{}",
        fixture_name(),
        env_echo()
    );
    let (runs_out, mem) = commit_metal(record, runs, spec.element_threshold).await;
    report += &mem;
    let mut problems = Vec::new();
    for (i, run) in runs_out.iter().enumerate() {
        writeln!(
            report,
            "run {i}: setup {:.2} s, main tracegen + commit {:.2} s",
            run.setup_secs, run.commit_secs
        )
        .unwrap();
        let vk_equal =
            serde_json::to_vec(&run.vk).unwrap() == serde_json::to_vec(&golden_vk).unwrap();
        let pre_equal = run.vk.preprocessed_commit == golden_vk.preprocessed_commit;
        let main_equal = run.main_commitment == golden_proof.main_commitment;
        let pv_equal = run.public_values == golden_proof.public_values;
        let chips_equal = run.chips == golden_chips;
        writeln!(
            report,
            "run {i}: preprocessed commitment {}, vk {}, main commitment {}, public values {}, \
             main chip heights {} ({} chips)",
            if pre_equal { "equal" } else { "DIFFERS" },
            if vk_equal { "equal" } else { "DIFFERS" },
            if main_equal { "equal" } else { "DIFFERS" },
            if pv_equal { "equal" } else { "DIFFER" },
            if chips_equal { "equal" } else { "DIFFER" },
            run.chips.len()
        )
        .unwrap();
        let t =
            commit_stage_transcript(&run.vk, &run.public_values, run.main_commitment, &run.chips);
        write_text(&dir.join(format!("metal-{mode}/commit-transcript-{i}.txt")), &t.to_text());
        let counts = t.stage_counts();
        writeln!(report, "run {i}: commit-stage transcript {} events {counts:?}", t.events.len())
            .unwrap();
        report += &divergence_report("cpu", &golden_prefix, "metal", &t);
        if !(vk_equal && main_equal && pv_equal && chips_equal) {
            problems.push(format!("run {i}: a commitment, the vk or the header differs"));
        }
        if first_divergence(&golden_prefix, &t).is_some() {
            problems.push(format!("run {i}: the commit-stage transcript differs from the golden"));
        }
        let first = &runs_out[0];
        if i > 0
            && (serde_json::to_vec(&run.vk).unwrap() != serde_json::to_vec(&first.vk).unwrap()
                || run.main_commitment != first.main_commitment)
        {
            problems.push(format!("run {i}: differs from run 0"));
        }
    }
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    writeln!(
        report,
        "verdict: {}",
        if problems.is_empty() { "accepted".into() } else { problems.join("; ") }
    )
    .unwrap();
    write_text(
        &dir.join(format!("metal-{mode}/commit-report-{}.txt", std::process::id())),
        &report,
    );
    eprintln!("{report}");
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// Why one Metal run fails G-BX against the CPU golden, or `None` if it passes: the proof must
/// verify, and its transcript must equal the golden (deterministic-grind mode) or equal it up to
/// a grinding witness (race mode). The verdict is checked on its own: in race mode the first
/// grind is the LogUp-GKR PoW, so the transcript comparison says nothing about what follows it.
fn metal_run_problem(det: bool, golden: &Transcript, t: &Transcript) -> Option<String> {
    if let Some(e) = &t.error {
        return Some(format!("the Metal proof does not verify: {e}"));
    }
    match first_divergence(golden, t) {
        None => None,
        Some(d) if !det && d.kind == DivergenceKind::GrindWitness => None,
        Some(d) => Some(format!(
            "differs from the CPU golden: first divergence at event {} ({:?}, stage {})",
            d.index, d.kind, d.stage
        )),
    }
}

#[test]
#[ignore = "T2′ compare two stored transcripts: T2P_A, T2P_B"]
fn t2p_compare() {
    let a = std::env::var("T2P_A").expect("T2P_A");
    let b = std::env::var("T2P_B").expect("T2P_B");
    let ta = Transcript::from_text(&fs::read_to_string(&a).unwrap());
    let tb = Transcript::from_text(&fs::read_to_string(&b).unwrap());
    eprintln!("{}", divergence_report(&a, &ta, &b, &tb));
}

// ------------------------------------------------------------------------------------------------
// V4: the recursion machine (compress) on Metal.
// ------------------------------------------------------------------------------------------------
//
// Two fixtures per core fixture (`fib`, `zkop`), both outside the core fixture's goldens:
// - the **lift shard**: the normalize (lift) program of the fixture's core shard, built as the
//   worker builds it (`get_normalize_program` with the reduce shape of arity `DEFAULT_ARITY`), fed
//   the CPU deterministic-grind golden proof `cpu-det/proof.bin` (so the CPU and the Metal recursion
//   prover prove the same recursion record in either grind mode), executed by the recursion
//   executor, with its dependencies generated as `RecursionProverWorker` does. Its goldens are in
//   `<fixture>/lift-cpu-<mode>/`.
// - the **compressed proof**: the whole guest proven in compressed mode through `SP1LocalNode`,
//   once with the CPU components (`cpu_worker_builder_with_machine`) and once with the Metal worker
//   (`try_cuda_worker_builder_with_machine`, the server's builder), with the same core options
//   (the Metal tier's, at the fixture's threshold). Its transcript is the replay of the final
//   compress-machine shard proof. Goldens in `<fixture>/compress-cpu-<mode>/`.

type RecProgram = sp1_recursion_executor::RecursionProgram<Felt>;
type RecRecord = sp1_recursion_executor::ExecutionRecord<Felt>;
type RecAir = sp1_prover::CompressAir<Felt>;

/// The compress shard verifier (`sp1_prover`'s `RecursionProver::verifier` parameters), for any
/// context.
fn compress_shard_verifier<GC>() -> ShardVerifier<GC, SP1SC<GC, RecAir>>
where
    GC: IopCtx<F = Felt, EF = Ext>,
{
    use sp1_prover::SP1ProverComponents;
    let plain = sp1_prover::CpuSP1ProverComponents::compress_verifier();
    ShardVerifier::from_basefold_parameters(
        *plain.fri_config(),
        plain.log_stacking_height(),
        plain.max_log_row_count(),
        RecAir::compress_machine(),
    )
}

/// The positive controls whose divergence kind differs on the compress machine. Its shard proofs
/// carry exactly `RECURSIVE_PROOF_NUM_PV_ELTS` public values, all observed, so the last one is
/// not past `num_pv_elts`: the change is observed in the header (a `Mismatch`, not the core
/// machine's `Length` at the zero-tail check).
const RECURSION_CONTROL_KINDS: [(&str, DivergenceKind); 1] =
    [("shape: public_values[last] (past num_pv_elts)", DivergenceKind::Mismatch)];

/// [`record_transcript`] for a compress-machine shard proof.
fn record_compress_transcript(
    vk: &MachineVerifyingKey<PlainGC>,
    proof: &CoreProof<PlainGC>,
) -> Transcript {
    record_transcript_with(
        &compress_shard_verifier::<RecordingGC>(),
        &compress_shard_verifier::<PlainGC>(),
        vk,
        proof,
    )
}

/// The lift shard of the fixture (see above): its program, its record, and a summary (chip
/// heights, public values, the input proof's hash) that every run checks.
struct LiftShard {
    program: Arc<RecProgram>,
    record: RecRecord,
    summary: serde_json::Value,
}

fn lift_shard() -> LiftShard {
    use sp1_prover::SP1ProverComponents;
    use sp1_recursion_circuit::witness::Witnessable;
    let dir = fixture_dir();
    let input_path = dir.join("cpu-det/proof.bin");
    let input = fs::read(&input_path).unwrap_or_else(|e| {
        panic!("{}: {e} (run T2P_DET=1 t2p.sh cpu first)", input_path.display())
    });
    let (vk, proof): (MachineVerifyingKey<PlainGC>, CoreProof<PlainGC>) =
        serde_json::from_slice(&input).unwrap();
    // The core shard's shape, as the core worker takes it (`shape_from_record`) from the record
    // it proved: the fixture's CPU record, checked against its manifest.
    let core_record = fixture_record(false);
    let core_verifier = sp1_prover::CpuSP1ProverComponents::core_verifier(RiscvAir::machine());
    let shape = sp1_hypercube::prover::shape_from_record(&core_verifier, &core_record)
        .expect("the core shard has no shape");
    drop(core_record);
    let t = Instant::now();
    let recursive_core = sp1_prover::recursion::recursive_verifier::<
        SP1GlobalContext,
        _,
        sp1_recursion_compiler::config::InnerConfig,
    >(core_verifier.shard_verifier());
    let reduce_shape = sp1_prover::shapes::SP1RecursionProofShape::retrieve_or_compute_reduce_shape(
        RiscvAir::machine(),
        sp1_prover::shapes::DEFAULT_ARITY,
    );
    let program = sp1_prover::worker::get_normalize_program(
        sp1_hypercube::SP1VerifyingKey { vk: vk.clone() },
        &core_verifier,
        &recursive_core,
        &shape,
        &reduce_shape,
    );
    let build_secs = t.elapsed().as_secs_f64();
    // The witness as `get_normalize_witness` writes it for a core shard of a proof without
    // deferred proofs (`DeferredInputs::initial_deferred_digest()` is zero), not complete.
    let vk_root =
        sp1_prover::recursion::RecursionVks::new(None, sp1_prover::shapes::DEFAULT_ARITY, true)
            .root();
    let witness = sp1_recursion_circuit::machine::SP1NormalizeWitnessValues::<
        SP1GlobalContext,
        sp1_hypercube::SP1PcsProofInner,
    > {
        vk,
        shard_proofs: vec![proof],
        is_complete: false,
        vk_root,
        reconstruct_deferred_digest: [Felt::zero(); 8],
        num_deferred_proofs: Felt::zero(),
    };
    let mut stream = Vec::new();
    Witnessable::<sp1_recursion_compiler::config::InnerConfig>::write(&witness, &mut stream);
    let t = Instant::now();
    let mut runtime = sp1_recursion_executor::Executor::<Felt, Ext, _>::new(
        program.clone(),
        sp1_hypercube::inner_perm(),
    );
    runtime.witness_stream = stream.into();
    runtime.run().expect("the normalize program failed");
    let mut record = runtime.record;
    sp1_prover::CpuSP1ProverComponents::compress_verifier()
        .machine()
        .generate_dependencies(std::iter::once(&mut record), None);
    let exec_secs = t.elapsed().as_secs_f64();
    let machine = RecAir::compress_machine();
    let heights = machine
        .chips()
        .iter()
        .filter_map(|c| c.num_rows(&record).map(|n| (c.name().to_string(), n)))
        .collect::<BTreeMap<_, _>>();
    let area: usize = machine
        .chips()
        .iter()
        .filter_map(|c| heights.get(c.name()).map(|&h| h * (c.width() + c.preprocessed_width())))
        .sum();
    let public_values = record.public_values.as_array().map(|f| f.as_canonical_u32()).to_vec();
    let summary = serde_json::json!({
        "input": "cpu-det/proof.bin",
        "input_sha256": sha256_hex(&input_path),
        "program_instructions": program.inner.iter().count(),
        "chip_heights": heights,
        "trace_area_main_plus_preprocessed": area,
        "public_values_fnv": fnv_json(&public_values),
    });
    eprintln!(
        "t2p: lift shard of {}: program built in {build_secs:.2} s, executed in {exec_secs:.2} s, \
         trace area {area}",
        fixture_name()
    );
    LiftShard { program, record, summary }
}

/// One recursion shard proof: `setup_and_prove_shard`, as the recursion prover worker runs a
/// normalize program.
async fn prove_lift_cpu(shard: &LiftShard, runs: usize) -> Vec<ProofRun> {
    use sp1_hypercube::prover::{AirProver, ProverSemaphore};
    let prover = CpuShardProver::<PlainGC, SP1InnerPcs, SP1InnerPcsProver, RecAir>::new(
        compress_shard_verifier::<PlainGC>(),
    );
    let mut out = Vec::new();
    for i in 0..runs {
        let t = Instant::now();
        let (vk, proof, _permit) = prover
            .setup_and_prove_shard(
                shard.program.clone(),
                shard.record.clone(),
                None,
                ProverSemaphore::new(1),
            )
            .await;
        let prove_secs = t.elapsed().as_secs_f64();
        eprintln!("t2p: cpu lift run {i}: setup and prove {prove_secs:.2} s");
        out.push(ProofRun { vk, proof, setup_secs: 0.0, prove_secs });
    }
    out
}

async fn prove_lift_metal(
    shard: &LiftShard,
    runs: usize,
) -> Result<Vec<(ProofRun, MetalRunInfo)>, sp1_gpu_prover::metal_tier::MetalSizingError> {
    use sp1_hypercube::prover::{AirProver, ProverSemaphore};
    // The worker builder's refusal first (G-BUD); `recursion_prover_and_verifier` panics instead.
    sp1_gpu_prover::check_gpu_sizing()?;
    let program = shard.program.clone();
    let record = shard.record.clone();
    let out = sp1_gpu_cudart::run_in_place(move |scope| async move {
        let (prover, verifier) = sp1_gpu_prover::recursion_prover_and_verifier(scope).await;
        eprintln!("t2p: {}", memory_line("recursion prover built").trim_end());
        let plain = compress_shard_verifier::<PlainGC>();
        assert_eq!(verifier.log_stacking_height(), plain.log_stacking_height());
        assert_eq!(verifier.max_log_row_count(), plain.max_log_row_count());
        let mut out = Vec::new();
        for i in 0..runs {
            let t = Instant::now();
            let (vk, proof, _permit) = prover
                .setup_and_prove_shard(
                    program.clone(),
                    record.clone(),
                    None,
                    ProverSemaphore::new(1),
                )
                .await;
            let prove_secs = t.elapsed().as_secs_f64();
            eprintln!("t2p: metal lift run {i}: setup and prove {prove_secs:.2} s");
            let info = MetalRunInfo {
                phases: sp1_gpu_shard_prover::metal_phases::last_shard_phases(),
                mem: memory_line(&format!("after lift run {i}")),
                pinned: sp1_gpu_jagged_tracegen::pinned_trace_buffer_high_water(),
            };
            out.push((ProofRun { vk, proof, setup_secs: 0.0, prove_secs }, info));
        }
        out
    })
    .await
    .await
    .unwrap();
    Ok(out)
}

/// The lift shard's summary, written next to its CPU golden and checked by every later run.
fn check_lift_summary(dir: &Path, summary: &serde_json::Value, report: &mut String) {
    let path = dir.join("lift-manifest.json");
    if path.exists() {
        let stored: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(&stored, summary, "the lift shard differs from the one of {}", path.display());
        writeln!(report, "lift shard equal to {}", path.display()).unwrap();
    } else {
        write_text(&path, &serde_json::to_string_pretty(summary).unwrap());
        writeln!(report, "lift shard summary written: {}", path.display()).unwrap();
    }
    writeln!(report, "lift shard: {summary}").unwrap();
}

/// Writes the CPU golden (`out_dir/{transcript.txt,proof.bin}`) once, then compares with it:
/// equal in the deterministic-grind mode, equal up to a grind otherwise.
fn cpu_golden(out_dir: &Path, t: &Transcript, bytes: &[u8], det: bool, report: &mut String) {
    let golden = out_dir.join("transcript.txt");
    if !golden.exists() || std::env::var("T2P_UPDATE").is_ok_and(|v| v == "1") {
        write_text(&golden, &t.to_text());
        fs::write(out_dir.join("proof.bin"), bytes).unwrap();
        writeln!(report, "golden written: {}", golden.display()).unwrap();
        return;
    }
    let stored = Transcript::from_text(&fs::read_to_string(&golden).unwrap());
    let d = first_divergence(&stored, t);
    let stored_bytes = fs::read(out_dir.join("proof.bin")).unwrap();
    writeln!(
        report,
        "vs stored golden: {}; proof bytes {}",
        d.as_ref().map_or("transcripts equal".to_string(), |d| format!(
            "divergence at {} ({:?}, stage {})",
            d.index, d.kind, d.stage
        )),
        if stored_bytes == bytes { "equal" } else { "differ" }
    )
    .unwrap();
    if det {
        assert!(
            d.is_none() && stored_bytes == bytes,
            "differs from the stored golden\n{report}{}",
            divergence_report("golden", &stored, "run0", t)
        );
    } else if let Some(d) = d {
        assert_eq!(d.kind, DivergenceKind::GrindWitness, "{report}");
    }
}

#[tokio::test]
#[ignore = "V4 CPU recursion (lift shard) runs; run via sp1-gpu/tools/metal/t2p/t2p.sh lift-cpu"]
async fn t2p_lift_cpu() {
    let dir = fixture_dir();
    let runs = repeat_count(2);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let out_dir = dir.join(format!("lift-cpu-{mode}"));
    let mut report = format!(
        "# T2' (V4) CPU lift-shard run, fixture {}, {runs} run(s), mode {mode}\n{}",
        fixture_name(),
        env_echo()
    );
    let shard = lift_shard();
    check_lift_summary(&dir, &shard.summary, &mut report);
    let proofs = prove_lift_cpu(&shard, runs).await;
    let mut transcripts = Vec::new();
    let mut bytes = Vec::new();
    for (i, run) in proofs.iter().enumerate() {
        let t = Instant::now();
        let transcript = record_compress_transcript(&run.vk, &run.proof);
        writeln!(
            report,
            "run {i}: setup and prove {:.2} s, replay {:.2} s, {} events, {} grind checks, stages {:?}, verdict {}",
            run.prove_secs,
            t.elapsed().as_secs_f64(),
            transcript.events.len(),
            transcript.grind_count(),
            transcript.stage_counts(),
            transcript.error.as_deref().unwrap_or("ok"),
        )
        .unwrap();
        assert!(transcript.error.is_none(), "the CPU lift proof does not verify: {report}");
        bytes.push(proof_bytes(run));
        transcripts.push(transcript);
    }
    compare_repeats("cpu lift", &transcripts, &bytes, &mut report);
    writeln!(
        report,
        "public values: {} in the proof, RECURSIVE_PROOF_NUM_PV_ELTS {}",
        proofs[0].proof.public_values.len(),
        sp1_recursion_executor::RECURSIVE_PROOF_NUM_PV_ELTS
    )
    .unwrap();
    report += &positive_controls_with(
        &record_compress_transcript,
        &RECURSION_CONTROL_KINDS,
        &proofs[0].vk,
        &proofs[0].proof,
        &transcripts[0],
    );
    cpu_golden(&out_dir, &transcripts[0], &bytes[0], det, &mut report);
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
}

#[tokio::test]
#[ignore = "V4 Metal recursion (lift shard) runs; run via sp1-gpu/tools/metal/t2p/t2p.sh lift-metal"]
async fn t2p_lift_metal() {
    let dir = fixture_dir();
    let runs = repeat_count(1);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let golden_dir = dir.join(format!("lift-cpu-{mode}"));
    let golden_path = golden_dir.join("transcript.txt");
    let golden =
        Transcript::from_text(&fs::read_to_string(&golden_path).unwrap_or_else(|e| {
            panic!("{}: {e} (run t2p.sh lift-cpu first)", golden_path.display())
        }));
    let out_dir = dir.join(format!("lift-metal-{mode}"));
    let mut report = format!(
        "# T2' (V4) Metal lift-shard run, fixture {}, {runs} run(s), mode {mode}\n{}",
        fixture_name(),
        env_echo()
    );
    let shard = lift_shard();
    check_lift_summary(&dir, &shard.summary, &mut report);
    let proofs = prove_lift_metal(&shard, runs)
        .await
        .unwrap_or_else(|e| panic!("the Metal prover refused this budget: {e}"));
    let mut transcripts = Vec::new();
    let mut bytes = Vec::new();
    for (i, (run, info)) in proofs.iter().enumerate() {
        report += &phase_report(i, info);
        writeln!(report, "run {i} pinned trace buffer (process high water): {:?}", info.pinned)
            .unwrap();
        let transcript = record_compress_transcript(&run.vk, &run.proof);
        write_text(&out_dir.join(format!("transcript-{i}.txt")), &transcript.to_text());
        writeln!(report, "run {i}: setup and prove {:.2} s", run.prove_secs).unwrap();
        report += &divergence_report("cpu", &golden, "metal", &transcript);
        bytes.push(proof_bytes(run));
        transcripts.push(transcript);
    }
    report += &phase_summary(
        &proofs.iter().map(|(_, info)| info).collect::<Vec<_>>(),
        &proofs.iter().map(|(run, _)| run.prove_secs).collect::<Vec<_>>(),
    );
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    for (i, t) in transcripts.iter().enumerate() {
        writeln!(
            report,
            "metal lift run {i}: {}",
            metal_run_problem(det, &golden, t).as_deref().unwrap_or("accepted")
        )
        .unwrap();
    }
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
    for (i, t) in transcripts.iter().enumerate() {
        if let Some(problem) = metal_run_problem(det, &golden, t) {
            panic!(
                "Metal lift run {i}: {problem}\n{report}{}",
                divergence_report("cpu", &golden, "metal", t)
            );
        }
        if det {
            let cpu_bytes = fs::read(golden_dir.join("proof.bin")).unwrap();
            assert!(
                bytes[i] == cpu_bytes,
                "Metal lift run {i}: proof bytes differ from the CPU golden\n{report}"
            );
        }
    }
    let before = report.len();
    compare_repeats("metal lift", &transcripts, &bytes, &mut report);
    eprintln!("{}", &report[before..]);
}

/// One whole compressed proof through a local node, with what it took.
struct CompressRun {
    proof: sp1_prover::worker::ProofFromNetwork,
    secs: f64,
    verified: Result<(), String>,
    mem: String,
}

/// The guest and input of the fixture, as the worker writes the input.
fn fixture_guest() -> (Vec<u8>, SP1Stdin) {
    let spec = spec(&fixture_name());
    check_threshold_env(&spec);
    let elf_path = elf_dir().join(spec.elf);
    let elf = fs::read(&elf_path).unwrap_or_else(|e| panic!("{}: {e}", elf_path.display()));
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(fixture_dir().join("manifest.json")).expect("fixture manifest"),
    )
    .unwrap();
    assert_eq!(manifest["elf_sha256"].as_str().unwrap(), sha256_hex(&elf_path), "the ELF changed");
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&spec.input.to_le_bytes());
    (elf, stdin)
}

/// The core options of both nodes: the Metal worker's (`try_local_gpu_opts`, at the fixture's
/// threshold through `SP1_GPU_ELEMENT_THRESHOLD`), with `global_dependencies_opt` off for the CPU
/// components (whose tracegen does not count the Global chip's byte lookups).
fn compress_opts(global_dependencies_opt: bool) -> SP1CoreOpts {
    let spec = spec(&fixture_name());
    let mut opts = sp1_gpu_prover::try_local_gpu_opts()
        .unwrap_or_else(|e| panic!("the Metal tier refused this budget: {e}"));
    assert_eq!(
        opts.sharding_threshold.element_threshold, spec.element_threshold,
        "set SP1_GPU_ELEMENT_THRESHOLD={} (t2p.sh does)",
        spec.element_threshold
    );
    opts.global_dependencies_opt = global_dependencies_opt;
    opts
}

async fn prove_compressed(
    node: &sp1_prover::worker::SP1LocalNode,
    elf: &[u8],
    stdin: &SP1Stdin,
    runs: usize,
    label: &str,
) -> (sp1_hypercube::SP1VerifyingKey, Vec<CompressRun>) {
    let vk = node.setup(elf).await.expect("setup");
    // IT1 (PLAN E-W6b-16): with `T2P_TRIM_BETWEEN=1`, the server's idle trim and its refill
    // before every run after the first, as the server does before a proof after an idle period,
    // so that those runs are proofs made after a trim (det: byte-equal); `=2`: the trim alone.
    let trim_between = std::env::var("T2P_TRIM_BETWEEN").ok();
    let mut out = Vec::new();
    for i in 0..runs {
        if matches!(trim_between.as_deref(), Some("1" | "2")) && i > 0 {
            let t = sp1_gpu_prover::metal_idle::trim();
            eprintln!("t2p: idle trim before {label} compressed run {i}: {t:?}");
            if trim_between.as_deref() == Some("1") {
                let r = sp1_gpu_prover::metal_idle::refill();
                eprintln!("t2p: idle refill before {label} compressed run {i}: {r:?}");
            }
        }
        let t = Instant::now();
        let proof = node
            .prove_with_mode(
                elf,
                stdin.clone(),
                sp1_core_executor::SP1Context::default(),
                sp1_prover_types::network_base_types::ProofMode::Compressed,
            )
            .await
            .unwrap_or_else(|e| panic!("{label} compressed proof {i}: {e:#}"));
        let secs = t.elapsed().as_secs_f64();
        let verified = node.verify(&vk, &proof.proof).map_err(|e| format!("{e:#}"));
        let mem = memory_line(&format!("after {label} compressed run {i}"));
        eprintln!(
            "t2p: {label} compressed run {i}: {secs:.2} s, verify {}",
            verified.as_ref().err().map_or("ok", |e| e.as_str())
        );
        out.push(CompressRun { proof, secs, verified, mem });
    }
    (vk, out)
}

/// The compress-machine shard proof of a compressed proof, and its transcript.
fn compressed_shard(
    run: &CompressRun,
) -> (MachineVerifyingKey<PlainGC>, CoreProof<PlainGC>, Transcript) {
    let sp1_prover::worker::SP1Proof::Compressed(rp) = &run.proof.proof else {
        panic!("not a compressed proof: {}", run.proof.proof)
    };
    let vk: MachineVerifyingKey<PlainGC> = retype(&rp.vk);
    let proof: CoreProof<PlainGC> = retype(&rp.proof);
    let t = record_compress_transcript(&vk, &proof);
    (vk, proof, t)
}

/// A compressed proof's bytes: the proof (compress vk, shard proof and vk Merkle proof) and the
/// public values, as JSON.
fn compressed_bytes(run: &CompressRun) -> Vec<u8> {
    serde_json::to_vec(&(&run.proof.proof, run.proof.public_values.as_slice())).unwrap()
}

fn compress_report(label: &str, runs: &[CompressRun], transcripts: &[Transcript]) -> String {
    use std::borrow::Borrow;
    let mut s = String::new();
    // What the compressed proof covers: its public values, and whether its vk is the lift
    // program's (one normalize proof, no compose) or another (a compose program's).
    if let Some(r) = runs.first() {
        let (vk, proof, _) = compressed_shard(r);
        let pv: &sp1_recursion_executor::RecursionPublicValues<Felt> =
            proof.public_values.as_slice().borrow();
        let lift_vk = fs::read(fixture_dir().join("lift-cpu-det/proof.bin")).ok().map(|b| {
            serde_json::from_slice::<(MachineVerifyingKey<PlainGC>, CoreProof<PlainGC>)>(&b)
                .unwrap()
                .0
        });
        writeln!(
            s,
            "{label} compressed proof: num_included_shard {}, is_complete {}, contains_first_shard              {}, vk {} the fixture's shard-0 lift vk",
            pv.num_included_shard,
            pv.is_complete,
            pv.contains_first_shard,
            match &lift_vk {
                Some(l) if *l == vk => "equals",
                Some(_) => "differs from (a compose program's)",
                None => "not compared with",
            }
        )
        .unwrap();
    }
    for (i, (r, t)) in runs.iter().zip(transcripts).enumerate() {
        writeln!(
            s,
            "{label} run {i}: {:.2} s, node verify {}, {} events, {} grind checks, stages {:?}, \
             replay verdict {}",
            r.secs,
            r.verified.as_ref().err().map_or("ok", |e| e.as_str()),
            t.events.len(),
            t.grind_count(),
            t.stage_counts(),
            t.error.as_deref().unwrap_or("ok"),
        )
        .unwrap();
        s += &r.mem;
    }
    let secs = runs.iter().skip(1).map(|r| r.secs).collect::<Vec<_>>();
    if !secs.is_empty() {
        let (min, med, max) = min_median_max(&secs);
        writeln!(s, "{label} compressed proof time, runs 1..: min {min:.2} / median {med:.2} / max {max:.2} s")
            .unwrap();
    }
    s
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "V4 CPU compressed proof; run via sp1-gpu/tools/metal/t2p/t2p.sh compress-cpu"]
async fn t2p_compress_cpu() {
    let dir = fixture_dir();
    let runs = repeat_count(1);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let out_dir = dir.join(format!("compress-cpu-{mode}"));
    let mut report = format!(
        "# T2' (V4) CPU compressed proof, fixture {}, {runs} run(s), mode {mode}\n{}",
        fixture_name(),
        env_echo()
    );
    let (elf, stdin) = fixture_guest();
    let opts = compress_opts(false);
    writeln!(report, "core opts: {opts:?}").unwrap();
    // One core worker and one recursion prover worker (each CPU shard proof holds up to ~17 GiB
    // here), unless set.
    let builder = sp1_prover::worker::cpu_worker_builder_with_machine(RiscvAir::machine())
        .with_core_opts(opts)
        .with_config(|c| {
            if std::env::var_os("SP1_WORKER_NUM_CORE_WORKERS").is_none() {
                c.prover_config.core_prover_config.num_core_workers = 1;
            }
            if std::env::var_os("SP1_WORKER_NUM_RECURSION_PROVER_WORKERS").is_none() {
                c.prover_config.recursion_prover_config.num_recursion_prover_workers = 1;
            }
        });
    let node = sp1_prover::worker::SP1LocalNodeBuilder::from_worker_client_builder(builder)
        .build()
        .await
        .expect("CPU node");
    let (_vk, proofs) = prove_compressed(&node, &elf, &stdin, runs, "cpu").await;
    let transcripts = proofs.iter().map(|r| compressed_shard(r).2).collect::<Vec<_>>();
    let bytes = proofs.iter().map(compressed_bytes).collect::<Vec<_>>();
    report += &compress_report("cpu", &proofs, &transcripts);
    for (i, r) in proofs.iter().enumerate() {
        assert!(r.verified.is_ok(), "CPU compressed run {i} does not verify\n{report}");
    }
    compare_repeats("cpu compressed", &transcripts, &bytes, &mut report);
    cpu_golden(&out_dir, &transcripts[0], &bytes[0], det, &mut report);
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "V4 Metal compressed proof; run via sp1-gpu/tools/metal/t2p/t2p.sh compress-metal"]
async fn t2p_compress_metal() {
    let dir = fixture_dir();
    let runs = repeat_count(1);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let out_dir = dir.join(format!("compress-metal-{mode}"));
    let mut report = format!(
        "# T2' (V4) Metal compressed proof, fixture {}, {runs} run(s), mode {mode}\n{}",
        fixture_name(),
        env_echo()
    );
    // In the deterministic-grind mode the CPU golden must exist; in race mode it is optional
    // (the whole proof differs after the first core shard's first grind, so only its verdict and
    // shape are compared).
    let golden_dir = dir.join(format!("compress-cpu-{mode}"));
    let golden = fs::read_to_string(golden_dir.join("transcript.txt"))
        .ok()
        .map(|text| Transcript::from_text(&text));
    assert!(
        !det || golden.is_some(),
        "no CPU golden in {} (run compress-cpu)",
        golden_dir.display()
    );
    let (elf, stdin) = fixture_guest();
    writeln!(report, "core opts: {:?}", compress_opts(true)).unwrap();
    let (proofs, high_water) = sp1_gpu_cudart::run_in_place(move |scope| async move {
        let builder =
            sp1_gpu_prover::try_cuda_worker_builder_with_machine(scope, RiscvAir::machine())
                .await
                .unwrap_or_else(|e| panic!("the Metal worker refused this budget: {e}"));
        let node = sp1_prover::worker::SP1LocalNodeBuilder::from_worker_client_builder(builder)
            .build()
            .await
            .expect("Metal node");
        eprintln!("t2p: {}", memory_line("Metal node built").trim_end());
        let (_vk, proofs) = prove_compressed(&node, &elf, &stdin, runs, "metal").await;
        (proofs, sp1_gpu_jagged_tracegen::pinned_trace_buffer_high_water())
    })
    .await
    .await
    .unwrap();
    let shards = proofs.iter().map(compressed_shard).collect::<Vec<_>>();
    let transcripts = shards.iter().map(|s| s.2.clone()).collect::<Vec<_>>();
    let bytes = proofs.iter().map(compressed_bytes).collect::<Vec<_>>();
    report += &compress_report("metal", &proofs, &transcripts);
    writeln!(report, "pinned trace buffer high water (process): {high_water:?}").unwrap();
    for (i, t) in transcripts.iter().enumerate() {
        write_text(&out_dir.join(format!("transcript-{i}.txt")), &t.to_text());
        if let Some(golden) = &golden {
            report += &divergence_report("cpu", golden, "metal", t);
        }
    }
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    let cpu_bytes = det.then(|| fs::read(golden_dir.join("proof.bin")).unwrap());
    let mut problems = Vec::new();
    for (i, (r, t)) in proofs.iter().zip(&transcripts).enumerate() {
        let problem = if let Err(e) = &r.verified {
            Some(format!("the node verifier rejects it: {e}"))
        } else if let Some(e) = &t.error {
            Some(format!("the compress shard verifier rejects it: {e}"))
        } else if let (Some(golden), Some(cpu_bytes)) = (&golden, &cpu_bytes) {
            metal_run_problem(true, golden, t).or_else(|| {
                (bytes[i] != *cpu_bytes)
                    .then(|| "proof bytes differ from the CPU golden".to_string())
            })
        } else {
            None
        };
        writeln!(report, "metal compressed run {i}: {}", problem.as_deref().unwrap_or("accepted"))
            .unwrap();
        if let Some(p) = problem {
            problems.push(format!("run {i}: {p}"));
        }
    }
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
    assert!(problems.is_empty(), "{problems:?}\n{report}");
    if det {
        let before = report.len();
        compare_repeats("metal compressed", &transcripts, &bytes, &mut report);
        eprintln!("{}", &report[before..]);
    }
}

/// G-BUD (V4): under a working-set budget below the 24 GB tier the Metal worker builder (the
/// server's; it builds the compress prover with the core one) refuses with the budget error,
/// without a panic and before anything is allocated. Run as `t2p.sh compress-refuse`.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "V4 G-BUD refusal; run via sp1-gpu/tools/metal/t2p/t2p.sh compress-refuse"]
async fn t2p_compress_metal_refuses() {
    let budget: u64 = std::env::var("SP1_METAL_MAX_WORKING_SET_BYTES")
        .expect("set SP1_METAL_MAX_WORKING_SET_BYTES (t2p.sh does from T2P_BUDGET)")
        .parse()
        .expect("SP1_METAL_MAX_WORKING_SET_BYTES in bytes");
    let outcome = tokio::spawn(async {
        sp1_gpu_cudart::run_in_place(|scope| async move {
            let (free_before, _) = sp1_gpu_cudart::cuda_memory_info().unwrap();
            let r =
                sp1_gpu_prover::try_cuda_worker_builder_with_machine(scope, RiscvAir::machine())
                    .await
                    .map(|_| ());
            let (free_after, _) = sp1_gpu_cudart::cuda_memory_info().unwrap();
            (r, free_before, free_after)
        })
        .await
        .await
        .unwrap()
    })
    .await;
    let report = match &outcome {
        Err(join) => panic!("the Metal worker builder panicked instead of refusing: {join}"),
        Ok((Ok(()), ..)) => {
            panic!("the Metal worker was built under a {:.2} GiB budget", gib(budget))
        }
        Ok((Err(e), free_before, free_after)) => format!(
            "# T2' (V4) G-BUD refusal of the worker builder, fixture {}\n{}refused cleanly: {e}\n\
             budget {budget} B ({:.2} GiB), allocator free before {free_before} B, after \
             {free_after} B\n{}",
            fixture_name(),
            env_echo(),
            gib(budget),
            memory_line("after the refusal")
        ),
    };
    eprintln!("{report}");
    write_text(
        &fixture_dir()
            .join(format!("metal-budget/compress-refuse-report-{}.txt", std::process::id())),
        &report,
    );
    let (r, free_before, free_after) = outcome.unwrap();
    let e = r.unwrap_err();
    assert_eq!(e.budget, budget);
    assert!(e.budget < e.min_budget);
    assert_eq!(free_after, free_before, "the refusal allocated device memory");
}

// ------------------------------------------------------------------------------------------------
// V5: shrink and wrap on Metal (the wrap machine on BN254: Poseidon2-BN254 Merkle trees, X2/X4,
// and the MultiField32 challenger, X5).
// ------------------------------------------------------------------------------------------------
//
// Three fixtures per core fixture (`fib`, `zkop`), all outside the earlier goldens, and all built
// from the V4 compressed golden `compress-cpu-det/proof.bin` (so the CPU and the Metal provers
// prove the same records in either grind mode):
// - the **shrink shard**: the shrink program as `ShrinkProver::new` builds it (the reduce shape's
//   dummy input of arity 1, vk verification on), fed the compressed golden as
//   `ShrinkProver::prove` feeds it, executed by the recursion executor; proven with
//   `setup_and_prove_shard` by the CPU shrink prover (`cpu_worker_builder_with_machine`'s) and by
//   the Metal one (`try_cuda_worker_builder_with_machine`'s: `new_cuda_prover_with_buffers` with
//   the shrink verifier). Goldens `<fixture>/shrink-cpu-<mode>/`.
// - the **wrap shard**: the wrap program as `WrapProver::new` builds it (the shrink shape from the
//   shrink program's preprocessed heights, vk verification on), fed the CPU deterministic-grind
//   shrink golden `shrink-cpu-det/proof.bin` as `WrapProver::prove` feeds it; proven on the
//   BN254 context by the CPU wrap prover (`CpuWrapProverBuilder`'s) and the Metal one
//   (`CudaProverWrapComponents`). Its transcript is recorded with the MultiField32 recording
//   challenger ([`RecordingOuterGC`]). Goldens `<fixture>/wrap-cpu-<mode>/`.
// - the **shrink-wrap proof** (the wrap seal Groth16/PLONK take): `SP1LocalNode::shrink_wrap` of
//   the compressed golden, through a local node with the CPU components and through one with the
//   Metal worker (the server's builder). Its transcript is the replay of the wrap shard proof.
//   Goldens `<fixture>/shrinkwrap-cpu-<mode>/`.

type ShrinkAirF = sp1_prover::ShrinkAir<Felt>;
type WrapAirF = sp1_prover::WrapAir<Felt>;
type OuterProof = CoreProof<OuterGC>;

/// The shrink shard verifier (`sp1_prover`'s `RecursionProver::shrink_verifier` parameters), for
/// any context.
fn shrink_shard_verifier<GC>() -> ShardVerifier<GC, SP1SC<GC, ShrinkAirF>>
where
    GC: IopCtx<F = Felt, EF = Ext>,
{
    use sp1_prover::SP1ProverComponents;
    let plain = sp1_prover::CpuSP1ProverComponents::shrink_verifier();
    ShardVerifier::from_basefold_parameters(
        *plain.fri_config(),
        plain.log_stacking_height(),
        plain.max_log_row_count(),
        ShrinkAirF::shrink_machine(),
    )
}

/// The wrap shard verifier (`sp1_prover`'s `WrapProver::wrap_verifier` parameters), for the
/// BN254 context and its recording twin.
fn wrap_shard_verifier<GC>() -> ShardVerifier<GC, SP1SC<GC, WrapAirF>>
where
    GC: IopCtx<F = Felt, EF = Ext>,
{
    use sp1_prover::SP1ProverComponents;
    let plain = sp1_prover::CpuSP1ProverComponents::wrap_verifier();
    ShardVerifier::from_basefold_parameters(
        *plain.fri_config(),
        plain.log_stacking_height(),
        plain.max_log_row_count(),
        WrapAirF::wrap_machine(),
    )
}

/// [`record_transcript`] for a shrink-machine shard proof.
fn record_shrink_transcript(
    vk: &MachineVerifyingKey<PlainGC>,
    proof: &CoreProof<PlainGC>,
) -> Transcript {
    record_transcript_with(
        &shrink_shard_verifier::<RecordingGC>(),
        &shrink_shard_verifier::<PlainGC>(),
        vk,
        proof,
    )
}

/// [`record_transcript`] for a wrap-machine shard proof, on the BN254 context (MultiField32
/// recording challenger).
fn record_wrap_transcript(vk: &MachineVerifyingKey<OuterGC>, proof: &OuterProof) -> Transcript {
    record_transcript_with(
        &wrap_shard_verifier::<RecordingOuterGC>(),
        &wrap_shard_verifier::<OuterGC>(),
        vk,
        proof,
    )
}

/// A recursion-machine shard fixture (shrink or wrap): its program, its record, and a summary
/// that every run checks against `<fixture>/<name>-manifest.json`.
struct RecShard {
    name: &'static str,
    program: Arc<RecProgram>,
    record: RecRecord,
    summary: serde_json::Value,
}

/// The recursion vk map as the default prover config builds it (vk verification on).
fn recursion_vks() -> sp1_prover::recursion::RecursionVks {
    sp1_prover::recursion::RecursionVks::new(None, sp1_prover::shapes::DEFAULT_ARITY, true)
}

/// The compressed golden of V4 (`compress-cpu-det/proof.bin`: the proof and its public values).
fn compressed_golden(
) -> (sp1_hypercube::SP1RecursionProof<SP1GlobalContext, sp1_hypercube::SP1PcsProofInner>, PathBuf)
{
    let path = fixture_dir().join("compress-cpu-det/proof.bin");
    let bytes = fs::read(&path).unwrap_or_else(|e| {
        panic!("{}: {e} (run T2P_DET=1 t2p.sh compress-cpu first)", path.display())
    });
    let (proof, _public_values): (sp1_prover::worker::SP1Proof, Vec<u8>) =
        serde_json::from_slice(&bytes).unwrap();
    let sp1_prover::worker::SP1Proof::Compressed(rp) = proof else {
        panic!("{}: not a compressed proof", path.display())
    };
    (*rp, path)
}

/// The witness `ShrinkProver::prove` and `WrapProver::prove` write: one proof, complete, with the
/// Merkle proof of its vk in the recursion vk map.
fn root_witness(
    vks: &sp1_prover::recursion::RecursionVks,
    vk: MachineVerifyingKey<PlainGC>,
    proof: CoreProof<PlainGC>,
    vk_merkle_proof: sp1_hypercube::MerkleProof<SP1GlobalContext>,
) -> sp1_recursion_circuit::machine::SP1CompressWithVKeyWitnessValues<sp1_hypercube::SP1PcsProofInner>
{
    use sp1_hypercube::HashableKey;
    let values = vec![vk.hash_koalabear()];
    sp1_recursion_circuit::machine::SP1CompressWithVKeyWitnessValues {
        compress_val: sp1_recursion_circuit::machine::SP1ShapedWitnessValues {
            vks_and_proofs: vec![(vk, proof)],
            is_complete: true,
        },
        merkle_val: sp1_recursion_circuit::machine::SP1MerkleProofWitnessValues {
            root: vks.root(),
            values,
            vk_merkle_proofs: vec![vk_merkle_proof],
        },
    }
}

/// Runs a recursion program on its witness stream and summarises the record.
fn execute_rec_shard<A: MachineAir<Felt, Record = RecRecord>>(
    name: &'static str,
    program: Arc<RecProgram>,
    stream: Vec<sp1_recursion_executor::Block<Felt>>,
    machine_chips: &[sp1_hypercube::Chip<Felt, A>],
    input: (&str, &Path),
    build_secs: f64,
) -> RecShard {
    let t = Instant::now();
    let mut runtime = sp1_recursion_executor::Executor::<Felt, Ext, _>::new(
        program.clone(),
        sp1_hypercube::inner_perm(),
    );
    runtime.witness_stream = stream.into();
    runtime.run().unwrap_or_else(|e| panic!("the {name} program failed: {e}"));
    let record = runtime.record;
    let exec_secs = t.elapsed().as_secs_f64();
    let heights = machine_chips
        .iter()
        .filter_map(|c| c.num_rows(&record).map(|n| (c.name().to_string(), n)))
        .collect::<BTreeMap<_, _>>();
    let area: usize = machine_chips
        .iter()
        .filter_map(|c| heights.get(c.name()).map(|&h| h * (c.width() + c.preprocessed_width())))
        .sum();
    let public_values = record.public_values.as_array().map(|f| f.as_canonical_u32()).to_vec();
    let summary = serde_json::json!({
        "input": input.0,
        "input_sha256": sha256_hex(input.1),
        "program_instructions": program.inner.iter().count(),
        "chip_heights": heights,
        "trace_area_main_plus_preprocessed": area,
        "public_values_fnv": fnv_json(&public_values),
    });
    eprintln!(
        "t2p: {name} shard of {}: program built in {build_secs:.2} s, executed in {exec_secs:.2} s, \
         trace area {area}",
        fixture_name()
    );
    RecShard { name, program, record, summary }
}

/// The shrink shard of the fixture (see above).
fn shrink_shard() -> RecShard {
    use sp1_prover::SP1ProverComponents;
    use sp1_recursion_circuit::witness::Witnessable;
    let (rp, input_path) = compressed_golden();
    let vks = recursion_vks();
    let t = Instant::now();
    // As `ShrinkProver::new`.
    let verifier = sp1_prover::CpuSP1ProverComponents::compress_verifier();
    let reduce_shape = sp1_prover::shapes::SP1RecursionProofShape::retrieve_or_compute_reduce_shape(
        RiscvAir::machine(),
        sp1_prover::shapes::DEFAULT_ARITY,
    );
    let dummy = reduce_shape.dummy_input(
        1,
        vks.height(),
        verifier.shard_verifier().machine().chips().iter().cloned().collect::<BTreeSet<_>>(),
        verifier.max_log_row_count(),
        *verifier.fri_config(),
        verifier.log_stacking_height() as usize,
    );
    let program = Arc::new(sp1_prover::recursion::shrink_program_from_input(
        &sp1_prover::recursion::recursive_verifier(verifier.shard_verifier()),
        true,
        &dummy,
    ));
    let build_secs = t.elapsed().as_secs_f64();
    // As `ShrinkProver::prove`.
    let sp1_hypercube::SP1RecursionProof { vk, proof, vk_merkle_proof } = rp;
    let witness = root_witness(&vks, vk, proof, vk_merkle_proof);
    let mut stream = Vec::new();
    Witnessable::<sp1_recursion_compiler::config::InnerConfig>::write(&witness, &mut stream);
    execute_rec_shard(
        "shrink",
        program,
        stream,
        ShrinkAirF::shrink_machine().chips(),
        ("compress-cpu-det/proof.bin", &input_path),
        build_secs,
    )
}

/// The wrap program, as `sp1_prover`'s `wrap_program_from_input` builds it (that function is
/// crate-private; this is its body).
fn wrap_program(
    input: &sp1_recursion_circuit::machine::SP1CompressWithVKeyWitnessValues<
        sp1_hypercube::SP1PcsProofInner,
    >,
) -> RecProgram {
    use sp1_prover::SP1ProverComponents;
    use sp1_recursion_circuit::{witness::Witnessable, WrapConfig};
    use sp1_recursion_compiler::{
        circuit::AsmCompiler,
        ir::{Builder, DslIrProgram},
    };
    let verifier = sp1_prover::CpuSP1ProverComponents::shrink_verifier();
    let recursive = sp1_prover::recursion::recursive_verifier::<SP1GlobalContext, _, WrapConfig>(
        verifier.shard_verifier(),
    );
    let mut builder = Builder::<WrapConfig>::default();
    let input = Witnessable::<WrapConfig>::read(input, &mut builder);
    sp1_recursion_circuit::machine::SP1CompressRootVerifierWithVKey::<WrapConfig, _>::verify(
        &mut builder,
        &recursive,
        input,
        true,
        sp1_recursion_circuit::machine::PublicValuesOutputDigest::Root,
    );
    let block = builder.into_root_block();
    // SAFETY: as in `wrap_program_from_input`: the circuit is well-formed and uses no
    // synchronization primitives.
    let dsl = unsafe { DslIrProgram::new_unchecked(block) };
    AsmCompiler::default().compile(dsl)
}

/// The wrap shard of the fixture (see above). `shrink_heights` are the shrink program's
/// preprocessed table heights (`WrapProver::new` takes them from the shrink proving key).
fn wrap_shard(shrink_heights: BTreeMap<String, usize>) -> RecShard {
    use sp1_prover::SP1ProverComponents;
    use sp1_recursion_circuit::{witness::Witnessable, WrapConfig};
    let input_path = fixture_dir().join("shrink-cpu-det/proof.bin");
    let input = fs::read(&input_path).unwrap_or_else(|e| {
        panic!("{}: {e} (run T2P_DET=1 t2p.sh shrink-cpu first)", input_path.display())
    });
    let (vk, proof): (MachineVerifyingKey<PlainGC>, CoreProof<PlainGC>) =
        serde_json::from_slice(&input).unwrap();
    let vks = recursion_vks();
    let t = Instant::now();
    // As `WrapProver::new`.
    let verifier = sp1_prover::CpuSP1ProverComponents::shrink_verifier();
    let shape = sp1_prover::shapes::SP1RecursionProofShape {
        shape: sp1_recursion_executor::shape::RecursionShape::new(shrink_heights),
    };
    let dummy = shape.dummy_input(
        1,
        vks.height(),
        verifier.shard_verifier().machine().chips().iter().cloned().collect::<BTreeSet<_>>(),
        verifier.max_log_row_count(),
        *verifier.fri_config(),
        verifier.log_stacking_height() as usize,
    );
    let program = Arc::new(wrap_program(&dummy));
    let build_secs = t.elapsed().as_secs_f64();
    // As `WrapProver::prove`: the shrink proof with the Merkle proof of the shrink vk.
    let vk_merkle_proof = vks.open(&vk).expect("the shrink vk is not in the vk map").1;
    let witness = root_witness(&vks, vk, proof, vk_merkle_proof);
    let mut stream = Vec::new();
    Witnessable::<WrapConfig>::write(&witness, &mut stream);
    execute_rec_shard(
        "wrap",
        program,
        stream,
        WrapAirF::wrap_machine().chips(),
        ("shrink-cpu-det/proof.bin", &input_path),
        build_secs,
    )
}

/// The shrink program's preprocessed table heights: a CPU setup of the shrink shard's program, as
/// `ShrinkProver::new` reads them from its proving key.
async fn shrink_heights(program: Arc<RecProgram>) -> BTreeMap<String, usize> {
    use sp1_hypercube::prover::{AirProver, ProverSemaphore};
    type Prover = CpuShardProver<PlainGC, SP1InnerPcs, SP1InnerPcsProver, ShrinkAirF>;
    let prover = Prover::new(shrink_shard_verifier::<PlainGC>());
    let (pk, _vk) = prover.setup(program, ProverSemaphore::new(1)).await;
    <Prover as AirProver<PlainGC, SP1SC<PlainGC, ShrinkAirF>>>::preprocessed_table_heights(
        pk.pk.clone(),
    )
    .await
}

/// One shard proof of a recursion-machine fixture, and (Metal) what the prover recorded.
struct ShardRun<P: Recordable> {
    vk: MachineVerifyingKey<P>,
    proof: CoreProof<P>,
    secs: f64,
    info: Option<MetalRunInfo>,
}

impl<P: Recordable> ShardRun<P> {
    fn bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&(&self.vk, &self.proof)).unwrap()
    }
}

/// A proof of [`prove_rec_shard`]: verifying key, shard proof, seconds, and (Metal) the run's
/// phases and memory.
type RawShardRun<GC, Pf> = (MachineVerifyingKey<GC>, ShardProof<GC, Pf>, f64, Option<MetalRunInfo>);

/// `runs` proofs of `shard` with `setup_and_prove_shard`, as the shrink and wrap provers prove
/// without a kept proving key.
async fn prove_rec_shard<GC, SC, Pr>(
    prover: &Pr,
    shard: &RecShard,
    runs: usize,
    label: &str,
    metal: bool,
) -> Vec<RawShardRun<GC, PcsProof<GC, SC>>>
where
    GC: IopCtx<F = Felt>,
    SC: sp1_hypercube::ShardContext<GC>,
    SC::Air: MachineAir<Felt, Program = RecProgram, Record = RecRecord>,
    Pr: sp1_hypercube::prover::AirProver<GC, SC>,
{
    use sp1_hypercube::prover::ProverSemaphore;
    let mut out = Vec::new();
    for i in 0..runs {
        let t = Instant::now();
        let (vk, proof, _permit) = prover
            .setup_and_prove_shard(
                shard.program.clone(),
                shard.record.clone(),
                None,
                ProverSemaphore::new(1),
            )
            .await;
        let secs = t.elapsed().as_secs_f64();
        eprintln!("t2p: {label} {} run {i}: setup and prove {secs:.2} s", shard.name);
        let info = metal.then(|| MetalRunInfo {
            phases: sp1_gpu_shard_prover::metal_phases::last_shard_phases(),
            mem: memory_line(&format!("after {label} {} run {i}", shard.name)),
            pinned: sp1_gpu_jagged_tracegen::pinned_trace_buffer_high_water(),
        });
        out.push((vk, proof, secs, info));
    }
    out
}

fn shard_runs<P: Recordable>(
    runs: Vec<RawShardRun<P, PcsProof<P, CoreSC<P>>>>,
) -> Vec<ShardRun<P>> {
    runs.into_iter().map(|(vk, proof, secs, info)| ShardRun { vk, proof, secs, info }).collect()
}

/// A shard fixture's summary, written next to its CPU golden (`<name>-manifest.json`) and checked
/// by every later run.
fn check_rec_summary(shard: &RecShard, report: &mut String) {
    let path = fixture_dir().join(format!("{}-manifest.json", shard.name));
    if path.exists() {
        let stored: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            stored,
            shard.summary,
            "the {} shard differs from the one of {}",
            shard.name,
            path.display()
        );
        writeln!(report, "{} shard equal to {}", shard.name, path.display()).unwrap();
    } else {
        write_text(&path, &serde_json::to_string_pretty(&shard.summary).unwrap());
        writeln!(report, "{} shard summary written: {}", shard.name, path.display()).unwrap();
    }
    writeln!(report, "{} shard: {}", shard.name, shard.summary).unwrap();
}

/// The machine-specific part of a shard fixture's checks.
struct RecCheck<P: Recordable> {
    name: &'static str,
    record: fn(&MachineVerifyingKey<P>, &CoreProof<P>) -> Transcript,
    control_kinds: &'static [(&'static str, DivergenceKind)],
}

const SHRINK_CHECK: RecCheck<PlainGC> = RecCheck {
    name: "shrink",
    record: record_shrink_transcript,
    control_kinds: &RECURSION_CONTROL_KINDS,
};

const WRAP_CHECK: RecCheck<OuterGC> = RecCheck {
    name: "wrap",
    record: record_wrap_transcript,
    control_kinds: &RECURSION_CONTROL_KINDS,
};

/// The CPU runs of a shard fixture: each run verifies, the runs agree (byte-equal in the
/// deterministic-grind mode), the positive controls name their stages, and run 0 is (or equals)
/// the stored golden `<fixture>/<name>-cpu-<mode>/`.
fn rec_cpu_check<P: Recordable>(check: &RecCheck<P>, runs: &[ShardRun<P>], mut report: String) {
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let out_dir = fixture_dir().join(format!("{}-cpu-{mode}", check.name));
    let mut transcripts = Vec::new();
    let mut bytes = Vec::new();
    for (i, run) in runs.iter().enumerate() {
        let t = Instant::now();
        let transcript = (check.record)(&run.vk, &run.proof);
        writeln!(
            report,
            "run {i}: setup and prove {:.2} s, replay {:.2} s, {} events, {} grind checks, stages {:?}, verdict {}",
            run.secs,
            t.elapsed().as_secs_f64(),
            transcript.events.len(),
            transcript.grind_count(),
            transcript.stage_counts(),
            transcript.error.as_deref().unwrap_or("ok"),
        )
        .unwrap();
        assert!(
            transcript.error.is_none(),
            "the CPU {} proof does not verify: {report}",
            check.name
        );
        bytes.push(run.bytes());
        transcripts.push(transcript);
    }
    compare_repeats(&format!("cpu {}", check.name), &transcripts, &bytes, &mut report);
    writeln!(report, "public values: {} in the proof", runs[0].proof.public_values.len()).unwrap();
    report += &positive_controls_with(
        &check.record,
        check.control_kinds,
        &runs[0].vk,
        &runs[0].proof,
        &transcripts[0],
    );
    cpu_golden(&out_dir, &transcripts[0], &bytes[0], det, &mut report);
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
}

/// The Metal runs of a shard fixture against the CPU golden: each verifies and equals it (in the
/// deterministic-grind mode byte for byte; otherwise up to a grinding witness), and the runs
/// agree with each other.
fn rec_metal_check<P: Recordable>(check: &RecCheck<P>, runs: &[ShardRun<P>], mut report: String) {
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let golden_dir = fixture_dir().join(format!("{}-cpu-{mode}", check.name));
    let golden_path = golden_dir.join("transcript.txt");
    let golden = Transcript::from_text(&fs::read_to_string(&golden_path).unwrap_or_else(|e| {
        panic!("{}: {e} (run t2p.sh {}-cpu first)", golden_path.display(), check.name)
    }));
    let out_dir = fixture_dir().join(format!("{}-metal-{mode}", check.name));
    let mut transcripts = Vec::new();
    let mut bytes = Vec::new();
    for (i, run) in runs.iter().enumerate() {
        if let Some(info) = &run.info {
            report += &phase_report(i, info);
            writeln!(report, "run {i} pinned trace buffer (process high water): {:?}", info.pinned)
                .unwrap();
        }
        let transcript = (check.record)(&run.vk, &run.proof);
        write_text(&out_dir.join(format!("transcript-{i}.txt")), &transcript.to_text());
        writeln!(report, "run {i}: setup and prove {:.2} s", run.secs).unwrap();
        report += &divergence_report("cpu", &golden, "metal", &transcript);
        bytes.push(run.bytes());
        transcripts.push(transcript);
    }
    let infos = runs.iter().filter_map(|r| r.info.as_ref()).collect::<Vec<_>>();
    if infos.len() == runs.len() {
        report += &phase_summary(&infos, &runs.iter().map(|r| r.secs).collect::<Vec<_>>());
    }
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    for (i, t) in transcripts.iter().enumerate() {
        writeln!(
            report,
            "metal {} run {i}: {}",
            check.name,
            metal_run_problem(det, &golden, t).as_deref().unwrap_or("accepted")
        )
        .unwrap();
    }
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
    for (i, t) in transcripts.iter().enumerate() {
        if let Some(problem) = metal_run_problem(det, &golden, t) {
            panic!(
                "Metal {} run {i}: {problem}\n{report}{}",
                check.name,
                divergence_report("cpu", &golden, "metal", t)
            );
        }
        if det {
            let cpu_bytes = fs::read(golden_dir.join("proof.bin")).unwrap();
            assert!(
                bytes[i] == cpu_bytes,
                "Metal {} run {i}: proof bytes differ from the CPU golden\n{report}",
                check.name
            );
        }
    }
    let before = report.len();
    compare_repeats(&format!("metal {}", check.name), &transcripts, &bytes, &mut report);
    eprintln!("{}", &report[before..]);
}

fn rec_report_header(what: &str, runs: usize) -> String {
    let mode = if deterministic_grind() { "det" } else { "race" };
    format!(
        "# T2' (V5) {what}, fixture {}, {runs} run(s), mode {mode}\n{}",
        fixture_name(),
        env_echo()
    )
}

/// The wrap vk of a run against the node's (the shrink-wrap golden's, required): the wrap
/// program here is a copy of `sp1_prover`'s crate-private builder, so an equal vk shows it is the
/// same program.
fn check_wrap_vk(vk: &MachineVerifyingKey<OuterGC>, report: &mut String) {
    let path = fixture_dir().join("shrinkwrap-cpu-det/proof.bin");
    match fs::read(&path) {
        Ok(b) => {
            let node: sp1_hypercube::SP1WrapProof<OuterGC, sp1_hypercube::SP1PcsProofOuter> =
                serde_json::from_slice(&b).unwrap();
            assert!(node.vk == *vk, "the wrap vk differs from the node's ({})", path.display());
            writeln!(report, "wrap vk equals the node's ({})", path.display()).unwrap();
        }
        // Required: the wrap program here is a copy of sp1-prover's crate-private builder, and
        // only the node's vk shows that the copy builds the same program (V5 review).
        Err(e) => panic!(
            "no node wrap vk to compare with ({}: {e}); run `T2P_DET=1 t2p.sh shrinkwrap-cpu \
             <fixture>` first",
            path.display()
        ),
    }
}

#[tokio::test]
#[ignore = "V5 CPU shrink shard runs; run via sp1-gpu/tools/metal/t2p/t2p.sh shrink-cpu"]
async fn t2p_shrink_cpu() {
    let runs = repeat_count(2);
    let mut report = rec_report_header("CPU shrink-shard run", runs);
    let shard = shrink_shard();
    check_rec_summary(&shard, &mut report);
    let prover = CpuShardProver::<PlainGC, SP1InnerPcs, SP1InnerPcsProver, ShrinkAirF>::new(
        shrink_shard_verifier::<PlainGC>(),
    );
    let runs = shard_runs(
        prove_rec_shard::<PlainGC, SP1SC<PlainGC, ShrinkAirF>, _>(
            &prover, &shard, runs, "cpu", false,
        )
        .await,
    );
    rec_cpu_check(&SHRINK_CHECK, &runs, report);
}

#[tokio::test]
#[ignore = "V5 Metal shrink shard runs; run via sp1-gpu/tools/metal/t2p/t2p.sh shrink-metal"]
async fn t2p_shrink_metal() {
    let runs = repeat_count(1);
    let mut report = rec_report_header("Metal shrink-shard run", runs);
    let shard = Arc::new(shrink_shard());
    check_rec_summary(&shard, &mut report);
    sp1_gpu_prover::check_gpu_sizing()
        .unwrap_or_else(|e| panic!("the Metal prover refused this budget: {e}"));
    let s = shard.clone();
    let runs = sp1_gpu_cudart::run_in_place(move |scope| async move {
        use sp1_prover::SP1ProverComponents;
        // As `try_cuda_worker_builder_with_machine` builds the shrink prover.
        let opts = sp1_gpu_prover::local_gpu_opts();
        let verifier = sp1_gpu_prover::SP1CudaProverComponents::shrink_verifier();
        let prover = sp1_gpu_prover::new_cuda_prover_with_buffers::<
            SP1GlobalContext,
            sp1_gpu_prover::CudaProverRecursionComponents,
        >(
            &verifier,
            sp1_gpu_prover::SHRINK_TRACE_ALLOCATION,
            sp1_gpu_prover::trace_buffer_count(),
            sp1_gpu_prover::lazy_shrink_wrap_buffers(),
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope,
        )
        .await;
        eprintln!("t2p: {}", memory_line("shrink prover built").trim_end());
        prove_rec_shard::<PlainGC, SP1SC<PlainGC, ShrinkAirF>, _>(&prover, &s, runs, "metal", true)
            .await
    })
    .await
    .await
    .unwrap();
    rec_metal_check(&SHRINK_CHECK, &shard_runs(runs), report);
}

/// The wrap shard (its input is the shrink golden, its shape the shrink program's).
async fn wrap_fixture(report: &mut String) -> RecShard {
    let shrink = shrink_shard();
    check_rec_summary(&shrink, report);
    let heights = shrink_heights(shrink.program.clone()).await;
    drop(shrink);
    writeln!(report, "shrink preprocessed heights: {heights:?}").unwrap();
    let shard = wrap_shard(heights);
    check_rec_summary(&shard, report);
    shard
}

#[tokio::test]
#[ignore = "V5 CPU wrap shard runs; run via sp1-gpu/tools/metal/t2p/t2p.sh wrap-cpu"]
async fn t2p_wrap_cpu() {
    let runs = repeat_count(1);
    let mut report = rec_report_header("CPU wrap-shard run", runs);
    let shard = wrap_fixture(&mut report).await;
    let prover = CpuShardProver::<
        OuterGC,
        sp1_hypercube::SP1OuterPcs,
        sp1_hypercube::prover::SP1OuterPcsProver,
        WrapAirF,
    >::new(wrap_shard_verifier::<OuterGC>());
    let runs = shard_runs(
        prove_rec_shard::<OuterGC, SP1SC<OuterGC, WrapAirF>, _>(
            &prover, &shard, runs, "cpu", false,
        )
        .await,
    );
    drop(prover);
    check_wrap_vk(&runs[0].vk, &mut report);
    rec_cpu_check(&WRAP_CHECK, &runs, report);
}

#[tokio::test]
#[ignore = "V5 Metal wrap shard runs; run via sp1-gpu/tools/metal/t2p/t2p.sh wrap-metal"]
async fn t2p_wrap_metal() {
    let runs = repeat_count(1);
    let mut report = rec_report_header("Metal wrap-shard run", runs);
    let shard = Arc::new(wrap_fixture(&mut report).await);
    sp1_gpu_prover::check_gpu_sizing()
        .unwrap_or_else(|e| panic!("the Metal prover refused this budget: {e}"));
    let s = shard.clone();
    let runs = sp1_gpu_cudart::run_in_place(move |scope| async move {
        use sp1_prover::SP1ProverComponents;
        // As `try_cuda_worker_builder_with_machine` builds the wrap prover.
        let opts = sp1_gpu_prover::local_gpu_opts();
        let verifier = sp1_gpu_prover::SP1CudaProverComponents::wrap_verifier();
        let prover = sp1_gpu_prover::new_cuda_prover_with_buffers::<
            OuterGC,
            sp1_gpu_prover::CudaProverWrapComponents,
        >(
            &verifier,
            sp1_gpu_prover::WRAP_TRACE_ALLOCATION,
            sp1_gpu_prover::trace_buffer_count(),
            sp1_gpu_prover::lazy_shrink_wrap_buffers(),
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope,
        )
        .await;
        eprintln!("t2p: {}", memory_line("wrap prover built").trim_end());
        prove_rec_shard::<OuterGC, SP1SC<OuterGC, WrapAirF>, _>(&prover, &s, runs, "metal", true)
            .await
    })
    .await
    .await
    .unwrap();
    let runs = shard_runs(runs);
    check_wrap_vk(&runs[0].vk, &mut report);
    rec_metal_check(&WRAP_CHECK, &runs, report);
}

/// One shrink-wrap proof through a local node.
struct WrapRun {
    proof: sp1_hypercube::SP1WrapProof<OuterGC, sp1_hypercube::SP1PcsProofOuter>,
    secs: f64,
    mem: String,
}

impl WrapRun {
    fn bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.proof).unwrap()
    }

    fn transcript(&self) -> Transcript {
        record_wrap_transcript(&self.proof.vk, &self.proof.proof)
    }
}

async fn shrink_wrap_runs(
    node: &sp1_prover::worker::SP1LocalNode,
    runs: usize,
    label: &str,
) -> Vec<WrapRun> {
    let (rp, _) = compressed_golden();
    let input = sp1_prover::worker::SP1Proof::Compressed(Box::new(rp));
    let mut out = Vec::new();
    for i in 0..runs {
        let t = Instant::now();
        let proof = node
            .shrink_wrap(&input)
            .await
            .unwrap_or_else(|e| panic!("{label} shrink-wrap proof {i}: {e:#}"));
        let secs = t.elapsed().as_secs_f64();
        let mem = memory_line(&format!("after {label} shrink-wrap run {i}"));
        eprintln!("t2p: {label} shrink-wrap run {i}: {secs:.2} s");
        out.push(WrapRun { proof, secs, mem });
    }
    out
}

fn shrink_wrap_report(label: &str, runs: &[WrapRun], transcripts: &[Transcript]) -> String {
    let mut s = String::new();
    for (i, (r, t)) in runs.iter().zip(transcripts).enumerate() {
        writeln!(
            s,
            "{label} run {i}: {:.2} s, {} events, {} grind checks, stages {:?}, replay verdict {}",
            r.secs,
            t.events.len(),
            t.grind_count(),
            t.stage_counts(),
            t.error.as_deref().unwrap_or("ok"),
        )
        .unwrap();
        s += &r.mem;
    }
    let secs = runs.iter().skip(1).map(|r| r.secs).collect::<Vec<_>>();
    if !secs.is_empty() {
        let (min, med, max) = min_median_max(&secs);
        writeln!(
            s,
            "{label} shrink-wrap time, runs 1..: min {min:.2} / median {med:.2} / max {max:.2} s"
        )
        .unwrap();
    }
    s
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "V5 CPU shrink-wrap proof; run via sp1-gpu/tools/metal/t2p/t2p.sh shrinkwrap-cpu"]
async fn t2p_shrinkwrap_cpu() {
    let runs = repeat_count(1);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let out_dir = fixture_dir().join(format!("shrinkwrap-cpu-{mode}"));
    let mut report = rec_report_header("CPU shrink-wrap proof", runs);
    // As V4's CPU node: one core worker and one recursion prover worker unless set.
    let builder = sp1_prover::worker::cpu_worker_builder_with_machine(RiscvAir::machine())
        .with_core_opts(compress_opts(false))
        .with_config(|c| {
            if std::env::var_os("SP1_WORKER_NUM_CORE_WORKERS").is_none() {
                c.prover_config.core_prover_config.num_core_workers = 1;
            }
            if std::env::var_os("SP1_WORKER_NUM_RECURSION_PROVER_WORKERS").is_none() {
                c.prover_config.recursion_prover_config.num_recursion_prover_workers = 1;
            }
        });
    let node = sp1_prover::worker::SP1LocalNodeBuilder::from_worker_client_builder(builder)
        .build()
        .await
        .expect("CPU node");
    let proofs = shrink_wrap_runs(&node, runs, "cpu").await;
    let transcripts = proofs.iter().map(WrapRun::transcript).collect::<Vec<_>>();
    let bytes = proofs.iter().map(WrapRun::bytes).collect::<Vec<_>>();
    report += &shrink_wrap_report("cpu", &proofs, &transcripts);
    compare_repeats("cpu shrink-wrap", &transcripts, &bytes, &mut report);
    cpu_golden(&out_dir, &transcripts[0], &bytes[0], det, &mut report);
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "V5 Metal shrink-wrap proof; run via sp1-gpu/tools/metal/t2p/t2p.sh shrinkwrap-metal"]
async fn t2p_shrinkwrap_metal() {
    let runs = repeat_count(1);
    let det = deterministic_grind();
    let mode = if det { "det" } else { "race" };
    let out_dir = fixture_dir().join(format!("shrinkwrap-metal-{mode}"));
    let mut report = rec_report_header("Metal shrink-wrap proof", runs);
    // In the deterministic-grind mode the CPU golden must exist; in race mode it is optional (the
    // shrink proof's first grind already differs, so only the verdict is compared).
    let golden_dir = fixture_dir().join(format!("shrinkwrap-cpu-{mode}"));
    let golden = fs::read_to_string(golden_dir.join("transcript.txt"))
        .ok()
        .map(|text| Transcript::from_text(&text));
    assert!(
        !det || golden.is_some(),
        "no CPU golden in {} (run shrinkwrap-cpu)",
        golden_dir.display()
    );
    let proofs = sp1_gpu_cudart::run_in_place(move |scope| async move {
        let builder =
            sp1_gpu_prover::try_cuda_worker_builder_with_machine(scope, RiscvAir::machine())
                .await
                .unwrap_or_else(|e| panic!("the Metal worker refused this budget: {e}"));
        let node = sp1_prover::worker::SP1LocalNodeBuilder::from_worker_client_builder(builder)
            .build()
            .await
            .expect("Metal node");
        eprintln!("t2p: {}", memory_line("Metal node built").trim_end());
        shrink_wrap_runs(&node, runs, "metal").await
    })
    .await
    .await
    .unwrap();
    let transcripts = proofs.iter().map(WrapRun::transcript).collect::<Vec<_>>();
    let bytes = proofs.iter().map(WrapRun::bytes).collect::<Vec<_>>();
    report += &shrink_wrap_report("metal", &proofs, &transcripts);
    for (i, t) in transcripts.iter().enumerate() {
        write_text(&out_dir.join(format!("transcript-{i}.txt")), &t.to_text());
        if let Some(golden) = &golden {
            report += &divergence_report("cpu", golden, "metal", t);
        }
    }
    writeln!(report, "peak RSS {:.2} GiB", gib(peak_rss_bytes())).unwrap();
    let cpu_bytes = det.then(|| fs::read(golden_dir.join("proof.bin")).unwrap());
    let mut problems = Vec::new();
    for (i, t) in transcripts.iter().enumerate() {
        let problem = if let Some(e) = &t.error {
            Some(format!("the wrap shard verifier rejects it: {e}"))
        } else if let (Some(golden), Some(cpu_bytes)) = (&golden, &cpu_bytes) {
            metal_run_problem(true, golden, t).or_else(|| {
                (bytes[i] != *cpu_bytes)
                    .then(|| "proof bytes differ from the CPU golden".to_string())
            })
        } else {
            None
        };
        writeln!(report, "metal shrink-wrap run {i}: {}", problem.as_deref().unwrap_or("accepted"))
            .unwrap();
        if let Some(p) = problem {
            problems.push(format!("run {i}: {p}"));
        }
    }
    write_text(&out_dir.join(format!("report-{}.txt", std::process::id())), &report);
    eprintln!("{report}");
    assert!(problems.is_empty(), "{problems:?}\n{report}");
    if det {
        let before = report.len();
        compare_repeats("metal shrink-wrap", &transcripts, &bytes, &mut report);
        eprintln!("{}", &report[before..]);
    }
}

/// The MultiField32 recording challenger (V5) is transparent: random programs over the whole API,
/// BN254 digests included, give the plain challenger's outputs and its final state; its grind
/// returns a witness the plain challenger accepts and records the grind marker, the witness and
/// the bits sample.
#[test]
fn recording_outer_challenger_is_transparent() {
    let mut seed: u64 = 0x0b_254f_5eed;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let log = Log::default();
    for case in 0..200 {
        let mut plain = OuterGC::default_challenger();
        let mut rec = RecordingChallengerOf::<OuterGC>::recording(&log);
        for _ in 0..(next() % 60) {
            match next() % 8 {
                0 => {
                    let v = Felt::from_canonical_u32((next() % 0x7f00_0001) as u32);
                    plain.observe(v);
                    rec.observe(v);
                }
                1 => {
                    // A digest: one BN254 element, observed as four base-field elements. Every
                    // other one spans the whole field (all four 32-bit limbs of the split used),
                    // as the Poseidon2-BN254 hashes of the wrap proofs do.
                    let d: OuterDigest = if next() % 2 == 0 {
                        [full_field_bn254([next(), next(), next(), next()])].into()
                    } else {
                        [slop_bn254::Bn254Fr::from_canonical_u64(next())].into()
                    };
                    plain.observe(d);
                    rec.observe(d);
                }
                2 => {
                    let e = Ext::from_canonical_u32((next() % 1000) as u32);
                    plain.observe_ext_element(e);
                    rec.observe_ext_element(e);
                }
                3 => {
                    let a: Felt = plain.sample();
                    let b: Felt = rec.sample();
                    assert_eq!(a, b, "case {case}");
                }
                4 => {
                    let a: Ext = plain.sample_ext_element();
                    let b: Ext = rec.sample_ext_element();
                    assert_eq!(a, b, "case {case}");
                }
                5 => {
                    let bits = (next() % 31) as usize;
                    assert_eq!(plain.sample_bits(bits), rec.sample_bits(bits), "case {case}");
                }
                6 => {
                    let bits = (next() % 4) as usize;
                    let w = Felt::from_canonical_u32((next() % 64) as u32);
                    assert_eq!(plain.check_witness(bits, w), rec.check_witness(bits, w));
                }
                _ => {
                    let data: Vec<Felt> =
                        (0..(next() % 20)).map(Felt::from_canonical_u64).collect();
                    VariableLengthChallenger::<Felt, OuterDigest>::observe_variable_length_slice(
                        &mut plain, &data,
                    );
                    VariableLengthChallenger::<Felt, OuterDigest>::observe_variable_length_slice(
                        &mut rec, &data,
                    );
                }
            }
        }
        assert_eq!(OuterGC::state(&plain), OuterGC::state(rec.inner()), "case {case}");
    }
    assert!(!log.events().is_empty());

    let log = Log::default();
    let mut rec = RecordingChallengerOf::<OuterGC>::recording(&log);
    let mut plain = OuterGC::default_challenger();
    for i in 0..5u32 {
        rec.observe(Felt::from_canonical_u32(i));
        plain.observe(Felt::from_canonical_u32(i));
    }
    let w = rec.grind(8);
    assert!(plain.check_witness(8, w));
    assert_eq!(OuterGC::state(&plain), OuterGC::state(rec.inner()));
    let events = log.events();
    let n = events.len();
    assert_eq!(events[n - 3].op, Op::Grind { bits: 8 });
    assert_eq!(events[n - 2].op, Op::Observe(w.as_canonical_u32()));
    assert!(matches!(events[n - 1].op, Op::SampleBits { bits: 8, value: 0, .. }));
}

/// A BN254 element from four 64-bit words (`((w0 * 2^64 + w1) * 2^64 + w2) * 2^64 + w3`, reduced),
/// for digests that span the whole field rather than 64 bits.
fn full_field_bn254(words: [u64; 4]) -> slop_bn254::Bn254Fr {
    let two_64 = slop_bn254::Bn254Fr::from_canonical_u64(1 << 32)
        * slop_bn254::Bn254Fr::from_canonical_u64(1 << 32);
    words.iter().fold(slop_bn254::Bn254Fr::zero(), |acc, &w| {
        acc * two_64 + slop_bn254::Bn254Fr::from_canonical_u64(w)
    })
}

/// A positive control for the transparency test above: a recorder that observed a digest's four
/// base-field elements in the wrong order ends in another state. The digest spans the whole field,
/// so that every one of its four base-field elements is non-zero (the upper ones too).
#[test]
fn outer_digest_felts_order_matters() {
    let d: OuterDigest = [full_field_bn254([
        0x1234_5678_9abc_def0,
        0x0fed_cba9_8765_4321,
        0x5555_aaaa_3333_cccc,
        0x0123_4567_89ab_cdef,
    ])]
    .into();
    let felts = OuterGC::digest_felts(&d);
    assert_eq!(felts.len(), OUTER_F_ELMS_PER_DIGEST_ELEMENT);
    assert!(felts.iter().all(|f| *f != Felt::zero()), "{felts:?}");
    let mut plain = OuterGC::default_challenger();
    plain.observe(d);
    let mut reversed = OuterGC::default_challenger();
    for f in felts.iter().rev() {
        reversed.observe(*f);
    }
    let mut same = OuterGC::default_challenger();
    for f in &felts {
        same.observe(*f);
    }
    assert_eq!(OuterGC::state(&plain), OuterGC::state(&same));
    let a: Felt = plain.sample();
    let b: Felt = reversed.sample();
    assert_ne!(a, b);
}
