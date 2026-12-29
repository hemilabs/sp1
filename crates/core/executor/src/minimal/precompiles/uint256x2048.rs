use sp1_jit::SyscallContext;

pub(crate) fn u256x2048_mul(ctx: &mut impl SyscallContext, _arg1: u64, _arg2: u64) -> Option<u64> {
    // zk-miner: deprecated; refused.
    ctx.refuse_unprovable(crate::minimal::unprovable::DEPRECATED_PRECOMPILE);
    None
}
