use sp1_jit::{Interrupt, SyscallContext};

#[allow(clippy::unnecessary_wraps)]
pub unsafe fn hint_read(
    ctx: &mut impl SyscallContext,
    ptr: u64,
    len: u64,
) -> Result<Option<u64>, Interrupt> {
    // zk-miner: a read needs a next input of exactly `len` bytes and an 8-aligned address;
    // otherwise the run cannot go on, and is refused.
    if ctx.input_buffer().front().is_none_or(|next| next.len() as u64 != len)
        || !ptr.is_multiple_of(8)
    {
        ctx.refuse_unprovable(crate::minimal::unprovable::HINT_READ_INPUT);
        return Ok(None);
    }
    // zk-miner: the words (and the trailing zero word) must lie below `2^40`, the end of the
    // prover's touched-address bitmap and of this executor's memory.
    let end = len.div_ceil(8).checked_mul(8).and_then(|n| ptr.checked_add(n + 8));
    if end.is_none_or(|end| end > 1 << crate::memory::MAX_LOG_ADDR) {
        ctx.refuse_unprovable(crate::minimal::unprovable::HINT_ADDRESS);
        return Ok(None);
    }

    // SAFETY: The input stream is not empty, as checked above, so the back is not None
    let vec = unsafe { ctx.input_buffer().pop_front().unwrap_unchecked() };

    ctx.trace_hint(ptr, vec.clone());

    // Chunk the bytes into words.
    let (chunks, remainder) = vec.as_chunks::<8>();
    // Get the number of chunks.
    let chunk_count = chunks.len();
    // Get the remainder of the bytes.

    // For each chunk, write the word to the memory.
    for (i, chunk) in chunks.iter().enumerate() {
        let word = u64::from_le_bytes(*chunk);

        ctx.mw_hint(ptr + (i * 8) as u64, word);
    }

    // zk-miner: a hint whose length is a multiple of eight still writes a zero word after it, which
    // the proof's memory initialization leaves out (see `chunked_memory_init_events`).
    if remainder.is_empty() {
        ctx.mw_hint_trailing_zero(ptr + (chunk_count * 8) as u64);
        return Ok(None);
    }

    // Write the final word to the memory.
    let final_word = {
        let mut buf = [0u8; 8];
        buf[..remainder.len()].copy_from_slice(remainder);
        u64::from_le_bytes(buf)
    };
    ctx.mw_hint(ptr + (chunk_count * 8) as u64, final_word);

    Ok(None)
}

#[allow(clippy::unnecessary_wraps)]
pub unsafe fn hint_len(
    ctx: &mut impl SyscallContext,
    _op_a: u64,
    _op_b: u64,
) -> Result<Option<u64>, Interrupt> {
    let input_stream: &mut std::collections::VecDeque<Vec<u8>> = ctx.input_buffer();
    let value = input_stream.front().map_or(u64::MAX, |data| data.len() as u64);

    ctx.trace_value(value);

    Ok(Some(value))
}
