//! zk-miner: the executor's final state, as the recursion's completeness check reads it.

/// What the compress root's `assert_complete` (and the global memory argument it ends with)
/// depends on, as far as the portable executor's own state tells. The registers' final timestamps
/// come from the gas VM's final state instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutorFinalState {
    /// The pc the run ended at (`HALT_PC` after a `HALT`).
    pub pc: u64,
    /// The exit code `HALT` set.
    pub exit_code: u32,
    /// The `COMMIT` word indices written (constrained code only), one bit each.
    pub public_value_digest_written: u8,
    /// The `COMMIT_DEFERRED_PROOFS` word indices written, one bit each.
    pub deferred_proofs_digest_written: u8,
    /// The committed public-values digest words.
    pub public_value_digest: [u32; 8],
    /// The committed deferred-proofs digest words (a word over 32 bits kept as `u32::MAX`).
    pub deferred_proofs_digest: [u32; 8],
    /// The executor's note on the global memory argument, if it recorded one.
    pub global_memory_unbalanced: Option<&'static str>,
}
