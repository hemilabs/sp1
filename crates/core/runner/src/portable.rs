#[cfg(feature = "profiling")]
use hashbrown::HashMap;
use sp1_core_executor::{
    with_output_consumers, ExecutionError, MinimalExecutorEnum, OutputConsumers, Program,
    Provability, UnsafeMemory, DEFAULT_MEMORY_LIMIT,
};
use sp1_jit::{MemValue, TraceChunkRaw};
use std::sync::Arc;

/// Minimal trace portable executor that caps memory entries
pub struct MinimalExecutorRunner {
    inner: MinimalExecutorEnum,
    output_consumers: OutputConsumers,
}

impl MinimalExecutorRunner {
    /// Create a new minimal executor and transpile the program.
    ///
    /// # Arguments
    ///
    /// * `program` - The program to execute.
    /// * `is_debug` - Whether to compile the program with debugging.
    /// * `max_trace_size` - The maximum trace size in terms of [`MemValue`]s. If not set tracing
    ///   will be disabled.
    /// * `memory_limit` - The memory limit bytes.
    /// * `shm_slot_size` - Share trace ring buffer slot size, Not used
    ///   by portable executor, we are just preseving the same API interface
    #[must_use]
    #[inline]
    pub fn new(
        program: Arc<Program>,
        is_debug: bool,
        max_trace_size: Option<u64>,
        memory_limit: u64,
        _shm_slot_size: usize,
    ) -> Self {
        Self {
            inner: MinimalExecutorEnum::new_with_limit(
                program,
                is_debug,
                max_trace_size,
                Some(memory_limit),
            ),
            output_consumers: OutputConsumers::default(),
        }
    }

    /// Whether [`Self::set_max_chunk_cycles`] has an effect. zk-miner: the portable executor now
    /// honours a cycle-based cut (in addition to the trace-size cut), so the proving path can cut
    /// the first chunk early and start the GPU pipeline sooner, as the native runner does.
    pub const SUPPORTS_MAX_CHUNK_CYCLES: bool = true;

    /// zk-miner: set the optional cycle-based trace-chunk cut, forwarded to the portable executor.
    /// `None`/`Some(0)` disables it (the measure/gas path leaves it unset — a cheap no-op).
    pub fn set_max_chunk_cycles(&mut self, cycles: Option<u64>) {
        self.inner.set_max_chunk_cycles(cycles);
    }

    /// zk-miner: stop with `ExceededCycleLimit` once this many instructions (unconstrained ones
    /// included) have run, checked every instruction. `None`: no cap.
    pub fn set_max_cycles(&mut self, max_cycles: Option<u64>) {
        self.inner.set_max_cycles(max_cycles);
    }

    /// zk-miner: the deferred-proofs digest the guest committed, all zero unless it verified
    /// another SP1 proof. `None` where the executor does not keep it (the native runner).
    #[must_use]
    pub fn deferred_proofs_digest(&self) -> Option<[u32; sp1_jit::DEFERRED_PROOFS_DIGEST_WORDS]> {
        Some(self.inner.deferred_proofs_digest())
    }

    /// zk-miner: whether the run so far can be proven: the first reason the portable executor
    /// noted it cannot (see `MinimalExecutor::unprovable`), or provable. The native runner does
    /// not check.
    #[must_use]
    pub fn provability(&self) -> Provability {
        match self.inner.unprovable() {
            Some(reason) => Provability::Unprovable(reason.to_string()),
            None => Provability::Provable,
        }
    }

    /// zk-miner: the final-state summary the completeness check reads, once the run has ended.
    /// `None` where the executor does not keep it (the native runner).
    #[must_use]
    pub fn final_state_summary(&self) -> Option<sp1_core_executor::ExecutorFinalState> {
        Some(self.inner.final_state_summary())
    }

    /// zk-miner: the lowest word a proven access stamped that `covered` does not hold
    /// (`Some(None)`: every one is covered). `None` where the executor cannot tell (the native
    /// runner).
    #[must_use]
    pub fn first_stamped_word_outside(&self, covered: impl Fn(u64) -> bool) -> Option<Option<u64>> {
        Some(self.inner.first_stamped_word_outside(covered))
    }

    /// zk-miner: the precompile ecalls so far, (all, hashes). `None` where the executor does not
    /// count them (the native runner).
    #[must_use]
    pub fn precompile_ecalls(&self) -> Option<(u64, u64)> {
        Some(self.inner.precompile_ecalls())
    }

    /// Redirect guest output to the configured channels.
    pub fn set_output_consumers(&mut self, consumers: OutputConsumers) {
        self.output_consumers = consumers;
    }

    /// Create a new minimal executor with no tracing or debugging.
    #[must_use]
    #[inline]
    pub fn simple(program: Arc<Program>) -> Self {
        Self::new(program, false, None, DEFAULT_MEMORY_LIMIT, 0)
    }

    /// Create a new tracing minimal executor with default configs
    ///
    /// # Arguments
    ///
    /// * `program` - The program to execute.
    /// * `max_trace_size` - The maximum trace size in terms of [`MemValue`]s. If not set, it will
    ///   be set to 2 gb worth of memory events.
    #[must_use]
    #[inline]
    pub fn simple_tracing(program: Arc<Program>, max_trace_size: u64) -> Self {
        Self::new(program, false, Some(max_trace_size), DEFAULT_MEMORY_LIMIT, 0)
    }

    /// Create a new minimal executor with debugging.
    #[must_use]
    #[inline]
    pub fn debug(program: Arc<Program>) -> Self {
        Self::new(program, true, None, DEFAULT_MEMORY_LIMIT, 0)
    }

    /// Add input to the executor.
    #[inline]
    pub fn with_input(&mut self, input: &[u8]) {
        self.inner.with_input(input);
    }

    /// Execute the program. Returning a trace chunk if the program has not completed.
    #[inline]
    pub fn execute_chunk(&mut self) -> Option<TraceChunkRaw> {
        let consumers = self.output_consumers.clone();
        with_output_consumers(&consumers, || self.inner.execute_chunk())
    }

    /// Execute the program. Returning a trace chunk if the program has not completed.
    #[inline]
    pub fn try_execute_chunk(&mut self) -> Result<Option<TraceChunkRaw>, ExecutionError> {
        let consumers = self.output_consumers.clone();
        with_output_consumers(&consumers, || self.inner.try_execute_chunk())
    }

    /// Get the registers of the JIT function.
    #[must_use]
    #[inline]
    pub fn registers(&self) -> [u64; 32] {
        self.inner.registers()
    }

    /// Get the program counter of the JIT function.
    #[must_use]
    #[inline]
    pub fn pc(&self) -> u64 {
        self.inner.pc()
    }

    /// Check if the program has halted.
    #[must_use]
    #[inline]
    pub fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    /// Get the current value at an address.
    #[must_use]
    #[inline]
    pub fn get_memory_value(&self, addr: u64) -> MemValue {
        self.inner.get_memory_value(addr)
    }

    /// Get the program of the JIT function.
    #[must_use]
    #[inline]
    pub fn program(&self) -> Arc<Program> {
        self.inner.program()
    }

    /// Get the current clock of the JIT function.
    ///
    /// This clock is incremented by 8 or 256 depending on the instruction.
    #[must_use]
    #[inline]
    pub fn clk(&self) -> u64 {
        self.inner.clk()
    }

    /// Get the global clock of the JIT function.
    ///
    /// This clock is incremented by 1 per instruction.
    #[must_use]
    #[inline]
    pub fn global_clk(&self) -> u64 {
        self.inner.global_clk()
    }

    /// Get the exit code of the JIT function.
    #[must_use]
    #[inline]
    pub fn exit_code(&self) -> u32 {
        self.inner.exit_code()
    }

    /// Get the public values stream of the JIT function.
    #[must_use]
    #[inline]
    pub fn public_values_stream(&self) -> &Vec<u8> {
        self.inner.public_values_stream()
    }

    /// Consume self, and return the public values stream.
    #[must_use]
    #[inline]
    pub fn into_public_values_stream(self) -> Vec<u8> {
        self.inner.into_public_values_stream()
    }

    /// Get the public value digest words committed by the guest via `COMMIT` syscalls.
    #[must_use]
    #[inline]
    pub fn public_value_digest(&self) -> [u32; sp1_jit::PUBLIC_VALUE_DIGEST_WORDS] {
        self.inner.public_value_digest()
    }

    /// Get the hints of the JIT function.
    #[must_use]
    #[inline]
    pub fn hints(&self) -> &[(u64, Vec<u8>)] {
        self.inner.hints()
    }

    /// Get the lengths of all the hints.
    #[must_use]
    #[inline]
    pub fn hint_lens(&self) -> Vec<usize> {
        self.inner.hint_lens()
    }

    /// Get an unsafe memory view of the JIT function.
    ///
    /// This allows reading without lifetime and mutability constraints.
    #[must_use]
    #[allow(clippy::cast_ptr_alignment)]
    #[inline]
    pub fn unsafe_memory(&self) -> UnsafeMemory {
        self.inner.unsafe_memory()
    }

    /// Get the page protection record for a specific page index.
    #[must_use]
    #[inline]
    pub fn get_page_prot_record(&self, page_idx: u64) -> Option<sp1_jit::PageProtValue> {
        self.inner.get_page_prot_record(page_idx)
    }

    #[inline]
    pub fn reset(&mut self) {
        self.inner.reset()
    }

    /// Take the cycle tracker totals, consuming them.
    #[cfg(feature = "profiling")]
    #[must_use]
    #[inline]
    pub fn take_cycle_tracker_totals(&mut self) -> HashMap<String, u64> {
        self.inner.take_cycle_tracker_totals()
    }

    /// Take the invocation tracker, consuming it.
    #[cfg(feature = "profiling")]
    #[must_use]
    #[inline]
    pub fn take_invocation_tracker(&mut self) -> HashMap<String, u64> {
        self.inner.take_invocation_tracker()
    }
}
