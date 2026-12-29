use sp1_jit::{Interrupt, SyscallContext};
use sp1_primitives::consts::{PAGE_SIZE, PERMITTED_PROTS};

use crate::memory::MAX_LOG_ADDR;

#[allow(clippy::unnecessary_wraps)]
pub fn mprotect_syscall(
    ctx: &mut impl SyscallContext,
    addr: u64,
    prot: u64,
) -> Result<Option<u64>, Interrupt> {
    // zk-miner: an address or protection these checks reject is refused. (An ecall in an
    // unconstrained block is refused before this, by `ecall_handler`.)
    let Ok(prot) = u8::try_from(prot) else {
        ctx.refuse_unprovable(crate::minimal::unprovable::MPROTECT_ARGUMENT);
        return Ok(None);
    };
    if !addr.is_multiple_of(PAGE_SIZE as u64)
        || addr >= 1 << MAX_LOG_ADDR
        || !PERMITTED_PROTS.contains(&prot)
    {
        ctx.refuse_unprovable(crate::minimal::unprovable::MPROTECT_ARGUMENT);
        return Ok(None);
    }
    // The page must be in the untrusted region (`page_prot_write` asserts it).
    if !ctx.elf_info().untrusted_memory.is_some_and(|(s, e)| addr >= s && addr < e) {
        ctx.refuse_unprovable(crate::minimal::unprovable::UNTRUSTED_PROGRAM);
        return Ok(None);
    }
    assert!(!ctx.is_unconstrained(), "mprotect is disabled in unconstrained mode");

    ctx.page_prot_write(addr, prot);

    Ok(None)
}

#[allow(clippy::unnecessary_wraps)]
pub fn mprotect_flush_syscall(
    ctx: &mut impl SyscallContext,
    _: u64,
    _: u64,
) -> Result<Option<u64>, Interrupt> {
    ctx.page_prot_flush();

    Ok(None)
}
