//! The twiddle tables and modular helpers of the Metal NTT (item X3; `metal/kernels/ntt.metal`).
//!
//! Port of the host side of `lib/ntt/kb_ntt.cu` (`tables`, `mul_mod`, `pow_mod`, `to_monty`). The
//! tables are built on the CPU, once per process, directly into two shared device buffers from
//! the allocator (H1a), so they are resident (H1e) and reach the kernels by `gpuAddress`:
//!
//! - `top`: level [`MAX_LEVEL`]'s twiddles w_{2^24}^j, j < 2^23 (32 MiB);
//! - `levels`: level m's twiddles w_{2^(m+1)}^j, j < 2^m, at offset 2^m - 1, for
//!   m <= [`CONTIGUOUS_LEVELS`] (8 MiB). Level m > `CONTIGUOUS_LEVELS` reads `top` at stride
//!   2^(MAX_LEVEL - m).
//!
//! Every entry is in Montgomery form (R = 2^32), as KoalaBear is stored on every backend. w is
//! p3's (= sppark's) 2^24-th root of unity [`ROOT_2_24`]; [`check_root`] verifies its order, and
//! `tests/metal_ntt.rs` checks the tables against p3's `two_adic_generator`.
//!
//! The buffers are synchronous allocations (not `cuda_malloc_async` as on HIP), so
//! `cuda_free_live_blocks` never frees them; they live as long as the process.

use std::sync::{Arc, OnceLock};

use super::addr::Region;
use super::alloc::alloc_device;

/// The KoalaBear prime 2^31 - 2^24 + 1.
pub const P: u32 = 0x7f00_0001;
/// The two-adicity of KoalaBear's multiplicative group: transforms of up to 2^24 elements.
pub const TWO_ADICITY: u32 = 24;
/// The 2^24-th root of unity, canonical (p3's `KoalaBear::two_adic_generator(24)`).
pub const ROOT_2_24: u32 = 0x6ac4_9f88;
/// The multiplicative group generator (sppark's and p3's `generator()`).
pub const GROUP_GEN: u32 = 3;
/// Butterflies of half-size 2^m, m <= MAX_LEVEL.
pub const MAX_LEVEL: u32 = TWO_ADICITY - 1;
/// Levels with a contiguous table of their own.
pub const CONTIGUOUS_LEVELS: u32 = 20;
/// Entries of the `top` table.
pub const TOP_LEN: usize = 1 << MAX_LEVEL;
/// Entries of the `levels` table.
pub const LEVELS_LEN: usize = (2 << CONTIGUOUS_LEVELS) - 1;

/// a * b mod P.
pub const fn mul_mod(a: u32, b: u32) -> u32 {
    ((a as u64 * b as u64) % P as u64) as u32
}

/// a^e mod P.
pub const fn pow_mod(mut a: u32, mut e: u64) -> u32 {
    let mut r = 1u32;
    while e != 0 {
        if e & 1 == 1 {
            r = mul_mod(r, a);
        }
        a = mul_mod(a, a);
        e >>= 1;
    }
    r
}

/// The Montgomery form of a canonical value (`x * 2^32 mod P`).
pub const fn to_monty(canonical: u32) -> u32 {
    (((canonical as u64) << 32) % P as u64) as u32
}

/// The canonical value of a Montgomery word (`x * 2^-32 mod P`).
pub const fn from_monty(monty: u32) -> u32 {
    mul_mod(monty % P, R_INV)
}

/// 2^-32 mod P.
pub const R_INV: u32 = pow_mod(((1u64 << 32) % P as u64) as u32, (P - 2) as u64);

/// Checks that [`ROOT_2_24`] has order exactly 2^24.
pub fn check_root() -> Result<(), String> {
    let half = pow_mod(ROOT_2_24, 1 << (TWO_ADICITY - 1));
    let full = mul_mod(half, half);
    if half == P - 1 && full == 1 {
        Ok(())
    } else {
        Err(format!("Metal NTT: {ROOT_2_24:#x} is not a primitive 2^24-th root of unity"))
    }
}

/// Fills `top` (w^k, k < TOP_LEN) and `levels` (level m at offset 2^m - 1) in Montgomery form.
///
/// # Panics
///
/// When the slices do not have [`TOP_LEN`] and [`LEVELS_LEN`] entries.
pub fn fill_tables(top: &mut [u32], levels: &mut [u32]) {
    assert_eq!(top.len(), TOP_LEN);
    assert_eq!(levels.len(), LEVELS_LEN);
    let mut a = 1u32;
    for t in top.iter_mut() {
        *t = to_monty(a);
        a = mul_mod(a, ROOT_2_24);
    }
    for m in 0..=CONTIGUOUS_LEVELS {
        let base = (1usize << m) - 1;
        for j in 0..(1usize << m) {
            levels[base + j] = top[j << (MAX_LEVEL - m)];
        }
    }
}

/// The device twiddle tables.
#[derive(Debug)]
pub struct Tables {
    top: Arc<Region>,
    levels: Arc<Region>,
}

impl Tables {
    /// The `top` table's device pointer.
    pub fn top(&self) -> u64 {
        self.top.gpu
    }

    /// The `levels` table's device pointer.
    pub fn levels(&self) -> u64 {
        self.levels.gpu
    }

    /// The tables as the kernels read them (host view of the shared buffers).
    pub fn host_views(&self) -> (&[u32], &[u32]) {
        // SAFETY: both regions are shared buffers of at least that many u32s, written once in
        // `build` before the tables were published and never written again.
        unsafe {
            (
                std::slice::from_raw_parts(self.top.cpu as *const u32, TOP_LEN),
                std::slice::from_raw_parts(self.levels.cpu as *const u32, LEVELS_LEN),
            )
        }
    }

    fn build() -> Result<Self, String> {
        check_root()?;
        let alloc = |len: usize, what: &str| {
            alloc_device((len * 4) as u64, None)
                .map_err(|e| format!("Metal NTT: the {what} twiddle table: {e:?}"))
        };
        let top = alloc(TOP_LEN, "top")?;
        let levels = alloc(LEVELS_LEN, "levels")?;
        // SAFETY: fresh synchronous allocations of shared buffers (no GPU work uses them yet),
        // each at least `len * 4` bytes and 4-byte aligned (page-aligned buffers).
        let (t, l) = unsafe {
            (
                std::slice::from_raw_parts_mut(top.cpu as *mut u32, TOP_LEN),
                std::slice::from_raw_parts_mut(levels.cpu as *mut u32, LEVELS_LEN),
            )
        };
        fill_tables(t, l);
        Ok(Self { top, levels })
    }
}

/// The process's tables, built on first use (`sppark_init`, `dft_init_twiddles` or the first
/// transform). An error (no device, out of memory) is kept and returned to every caller.
pub fn tables() -> Result<&'static Tables, String> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    TABLES.get_or_init(Tables::build).as_ref().map_err(Clone::clone)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monty_round_trips() {
        for x in [0, 1, 2, 3, P - 1, 0x1234_5678 % P] {
            assert_eq!(from_monty(to_monty(x)), x);
        }
        assert_eq!(to_monty(1), 0x01ff_fffe);
        check_root().unwrap();
    }
}
