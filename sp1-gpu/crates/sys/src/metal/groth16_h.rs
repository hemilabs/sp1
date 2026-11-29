//! gnark's Groth16 computeH on Metal (docs/metal-port/PLAN.md W5 item B3, notes/B3.md): the
//! quotient polynomial H of gnark's BN254 Groth16 prover, for the GPU hook that SP1's gnark-ffi
//! calls (`go/sp1/groth16_gpu.go` `gpuComputeH`), over the kernels in
//! `metal/kernels/groth16_h.metal` (risc0's Metal Groth16 NTT, risc0 5ac79f1c9).
//!
//! [`sp1_groth16_compute_h`] has the C signature and the semantics of the HIP/SYCL entry point of
//! the same name (`sys/src/groth16.rs`, `lib/groth16/groth16.cu:786-853`): with a, b, c the
//! `n_in` constraint evaluations (zero-padded to the domain of n = 2^lg),
//!
//! ```text
//! h = ifft_coset(fft_coset(ifft(a)) * fft_coset(ifft(b)) - fft_coset(ifft(c))) / (g^n - 1)
//! ```
//!
//! in the bit-reversed order gnark's `FFTInverse(DIF, OnCoset)` leaves it, so h is bit for bit
//! gnark's `computeH` (backend/groth16/bn254/prove.go) for the same inputs. All values are
//! gnark-crypto's in-memory `fr.Element`s (four little-endian u64 limbs, Montgomery form,
//! R = 2^256), host memory. `consts` is omega, omega^-1, n^-1, g, g^-1 and 1/(g^n - 1) of gnark's
//! domain, in that order.
//!
//! The pass sequence is `groth16.cu`'s (itself the Intel/CUDA prover's `NTT_sequence`): per input,
//! the inverse transform as a DIF network (natural in, bit-reversed out), the coset powers
//! g^k / n in bit-reversed position, the forward transform as a DIT network (bit-reversed in,
//! natural out); then the quotient (a b - c) den; then the inverse DIF transform and
//! g^-k / n in bit-reversed position. No bit-reversal pass is needed. The NTT levels run in
//! risc0's fused schedule (`NttSchedule::Fused { cols: 2 }`, its default): the first 9 levels in
//! one 512-element threadgroup tile, then passes of 7 levels over 4 adjacent columns.
//!
//! Differences from `groth16.cu` (none changes a result):
//! - The six constants are checked on the host first (omega a primitive n-th root with
//!   omega^-1 its inverse, n^-1, g^-1 and den consistent); an inconsistent set returns 3 instead
//!   of a wrong H. gnark's domain always passes.
//! - omega^-1 is not used for twiddles: the inverse levels read w^-j = -w^(n/2 - j) from the one
//!   forward table (risc0's `ntt.metal` rule), half the table memory of `groth16.cu`'s two.
//! - The coset power tables use a 2^12 low window (risc0) instead of 2^ceil(lg/2), and fold 1/n
//!   into the high table (risc0's `coset_hi_ninv`) instead of a separate multiply.
//! - Return codes: 0 success, 1 a GPU or argument error (message on stderr, as `groth16.cu`), 2
//!   `n_in > 2^lg` (as `groth16.cu`), 3 inconsistent constants, 4 `lg` above Fr's two-adicity (28).
//!
//! The function and [`sp1_groth16_release`] are `extern "C"` but not exported (`#[no_mangle]`):
//! gnark-ffi takes them as function pointers (`SetGpuHooks`), which B5 hands over from
//! `groth16_entry_points` (`sys/src/lib.rs`). Calls are serialized by one lock, run on one
//! stream of their own, and keep the domain tables (twiddles and coset powers, n/2 + 4 * 2^12
//! elements at most) between calls until [`sp1_groth16_release`], as on HIP/SYCL.

use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use super::alloc::{cuda_free_async, cuda_malloc_async, cuda_release_cached_memory};
use super::copy::{
    cuda_mem_copy_device_to_host_async, cuda_mem_copy_host_to_device_async, cuda_mem_set_async,
};
use super::kernels::{ArgKind, KernelDesc, KernelStatus, KernelUsage};
use super::launch::launch_pipeline;
use super::pso::{self, Pipeline};
use super::status;
use super::stream::{self, cuda_stream_create, cuda_stream_synchronize, Stream};
use crate::runtime::{CudaRustError, CudaStreamHandle, Dim3};

/// Bytes per Fr element.
pub const FR_BYTES: usize = 32;
/// Largest domain: Fr's two-adicity.
pub const MAX_LG: u32 = 28;
/// log2 of the elements one `g16h_ntt_fused` threadgroup holds at most (512 Fr = 16 KiB).
pub const FUSED_LOG: u32 = 9;
/// log2 of the adjacent columns of the strided fused passes (risc0's default schedule).
pub const FUSED_COLS: u32 = 2;
/// log2 of the low window of the coset power tables.
pub const LG_LO: u32 = 12;
/// Threads per threadgroup of the elementwise kernels.
const BLOCK: u32 = 256;

const INVERSE: u32 = 1;
const DIF: u32 = 2;

/// Host BN254 Fr arithmetic for the domain tables and the constant checks (a few hundred
/// operations per call): four little-endian u64 limbs in Montgomery form, gnark's layout.
pub mod host_fr {
    /// An element: gnark-crypto's `fr.Element` limbs.
    pub type Fr = [u64; 4];

    /// The modulus r.
    pub const MODULUS: Fr =
        [0x43e1f593f0000001, 0x2833e84879b97091, 0xb85045b68181585d, 0x30644e72e131a029];
    /// -r^-1 mod 2^64.
    pub const INV: u64 = 0xc2e1f593efffffff;
    /// 1 in Montgomery form (2^256 mod r; gnark's `fr.One()`).
    pub const ONE: Fr =
        [0xac96341c4ffffffb, 0x36fc76959f60cd29, 0x666ea36f7879462e, 0x0e0a77c19a07df2f];

    fn ge_modulus(a: &Fr) -> bool {
        for i in (0..4).rev() {
            if a[i] != MODULUS[i] {
                return a[i] > MODULUS[i];
            }
        }
        true
    }

    fn sub_modulus(a: &mut Fr) {
        let mut borrow = 0u64;
        for (x, m) in a.iter_mut().zip(MODULUS) {
            let (d, b1) = x.overflowing_sub(m);
            let (d, b2) = d.overflowing_sub(borrow);
            *x = d;
            borrow = u64::from(b1 || b2);
        }
    }

    /// Whether `a` is below the modulus.
    pub fn is_canonical(a: &Fr) -> bool {
        !ge_modulus(a)
    }

    /// a * b * R^-1 (CIOS; canonical inputs, canonical result).
    pub fn mul(a: &Fr, b: &Fr) -> Fr {
        let mut t = [0u64; 6];
        for &bi in b {
            let mut carry = 0u128;
            for j in 0..4 {
                let s = u128::from(t[j]) + u128::from(a[j]) * u128::from(bi) + carry;
                t[j] = s as u64;
                carry = s >> 64;
            }
            let s = u128::from(t[4]) + carry;
            t[4] = s as u64;
            t[5] = (s >> 64) as u64;
            let m = t[0].wrapping_mul(INV);
            let mut carry = (u128::from(t[0]) + u128::from(m) * u128::from(MODULUS[0])) >> 64;
            for j in 1..4 {
                let s = u128::from(t[j]) + u128::from(m) * u128::from(MODULUS[j]) + carry;
                t[j - 1] = s as u64;
                carry = s >> 64;
            }
            let s = u128::from(t[4]) + carry;
            t[3] = s as u64;
            t[4] = t[5] + (s >> 64) as u64;
            t[5] = 0;
        }
        let mut r = [t[0], t[1], t[2], t[3]];
        if t[4] != 0 || ge_modulus(&r) {
            sub_modulus(&mut r);
        }
        r
    }

    /// a^2.
    pub fn sqr(a: &Fr) -> Fr {
        mul(a, a)
    }

    /// a + b.
    pub fn add(a: &Fr, b: &Fr) -> Fr {
        let mut r = [0u64; 4];
        let mut carry = false;
        for i in 0..4 {
            let (s, c1) = a[i].overflowing_add(b[i]);
            let (s, c2) = s.overflowing_add(u64::from(carry));
            r[i] = s;
            carry = c1 || c2;
        }
        if carry || ge_modulus(&r) {
            sub_modulus(&mut r);
        }
        r
    }

    /// a - b.
    pub fn sub(a: &Fr, b: &Fr) -> Fr {
        let mut r = [0u64; 4];
        let mut borrow = false;
        for i in 0..4 {
            let (d, b1) = a[i].overflowing_sub(b[i]);
            let (d, b2) = d.overflowing_sub(u64::from(borrow));
            r[i] = d;
            borrow = b1 || b2;
        }
        if borrow {
            let mut carry = false;
            for (x, m) in r.iter_mut().zip(MODULUS) {
                let (s, c1) = x.overflowing_add(m);
                let (s, c2) = s.overflowing_add(u64::from(carry));
                *x = s;
                carry = c1 || c2;
            }
        }
        r
    }

    /// a^(2^k).
    pub fn sqr_n(a: &Fr, k: u32) -> Fr {
        (0..k).fold(*a, |x, _| sqr(&x))
    }

    /// The eight little-endian u32 limbs of `a` (the MSL layout).
    pub fn to_words(a: &Fr) -> [u32; 8] {
        let mut w = [0u32; 8];
        for (i, x) in a.iter().enumerate() {
            w[2 * i] = *x as u32;
            w[2 * i + 1] = (*x >> 32) as u32;
        }
        w
    }

    /// The element at `bytes` (32 bytes, gnark's in-memory layout).
    pub fn from_bytes(bytes: &[u8]) -> Fr {
        let mut r = [0u64; 4];
        for (i, x) in r.iter_mut().enumerate() {
            *x = u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap());
        }
        r
    }
}

use host_fr::Fr as HostFr;

/// The domain constants of one call (`consts`), checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainConsts {
    pub omega: HostFr,
    pub omega_inv: HostFr,
    pub n_inv: HostFr,
    pub g: HostFr,
    pub g_inv: HostFr,
    pub den: HostFr,
}

impl DomainConsts {
    /// The six constants at `bytes` (6 x 32 bytes), in `sp1_groth16_compute_h`'s order.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let e = |i: usize| host_fr::from_bytes(&bytes[i * FR_BYTES..(i + 1) * FR_BYTES]);
        Self { omega: e(0), omega_inv: e(1), n_inv: e(2), g: e(3), g_inv: e(4), den: e(5) }
    }

    /// Whether these are the constants of a domain of 2^lg with coset generator g: every value
    /// canonical, omega^(2^lg) = 1 with omega^(2^(lg-1)) = -1 (a primitive root; omega = 1 when
    /// lg = 0), omega omega^-1 = 1, 2^lg n^-1 = 1, g g^-1 = 1 and den (g^(2^lg) - 1) = 1.
    pub fn check(&self, lg: u32) -> Result<(), String> {
        use host_fr::*;
        let all = [self.omega, self.omega_inv, self.n_inv, self.g, self.g_inv, self.den];
        if !all.iter().all(is_canonical) {
            return Err("a constant is not a canonical Fr element".into());
        }
        let minus_one = sub(&[0; 4], &ONE);
        if lg == 0 {
            if self.omega != ONE {
                return Err("omega is not 1 for a domain of 1".into());
            }
        } else if sqr_n(&self.omega, lg - 1) != minus_one {
            return Err(format!("omega is not a primitive 2^{lg}-th root of unity"));
        }
        if mul(&self.omega, &self.omega_inv) != ONE {
            return Err("omega^-1 is not the inverse of omega".into());
        }
        if (0..lg).fold(self.n_inv, |x, _| add(&x, &x)) != ONE {
            return Err(format!("n^-1 is not the inverse of 2^{lg}"));
        }
        if mul(&self.g, &self.g_inv) != ONE {
            return Err("g^-1 is not the inverse of g".into());
        }
        let gn = sqr_n(&self.g, lg);
        if mul(&self.den, &sub(&gn, &ONE)) != ONE {
            return Err("den is not 1 / (g^n - 1)".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

const FR_ARG: ArgKind = ArgKind::Bytes { size: 32, align: 4, ptrs: false };
const SQ_ARG: ArgKind = ArgKind::Bytes { size: 32 * 32, align: 4, ptrs: false };
const POWERS_ARGS: &[ArgKind] = &[ArgKind::Ptr, ArgKind::U32, ArgKind::U32, FR_ARG, SQ_ARG];
const NTT_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U32,
];
const MUL_POWERS_ARGS: &[ArgKind] = &[
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::Ptr,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U32,
    ArgKind::U32,
];
const QUOTIENT_ARGS: &[ArgKind] =
    &[ArgKind::Ptr, ArgKind::Ptr, ArgKind::Ptr, ArgKind::U32, ArgKind::U32, FR_ARG];

const fn desc(name: &'static str, args: &'static [ArgKind]) -> KernelDesc {
    KernelDesc {
        name,
        module: "groth16_h",
        usage: KernelUsage::Live,
        status: KernelStatus::Ported,
        args,
        max_tg: 256,
        static_tg_bytes: 0,
        simd32: false,
    }
}

static POWERS: KernelDesc = desc("g16h_powers", POWERS_ARGS);
static NTT: KernelDesc = desc("g16h_ntt_fused", NTT_ARGS);
static MUL_POWERS: KernelDesc = desc("g16h_mul_powers", MUL_POWERS_ARGS);
static QUOTIENT: KernelDesc = desc("g16h_quotient", QUOTIENT_ARGS);

/// Every kernel of computeH, with its argument layout (the MSL structs' `static_assert`ed sizes).
pub fn kernel_descs() -> [&'static KernelDesc; 4] {
    [&POWERS, &NTT, &MUL_POWERS, &QUOTIENT]
}

/// Builds computeH's pipelines ahead of its first call (W6 G16; see `msm::prepare_pipelines`).
pub fn prepare_pipelines() -> Result<(), String> {
    kernels().map(|_| ())
}

struct Kernel {
    desc: &'static KernelDesc,
    pipeline: Arc<Pipeline>,
}

struct Kernels {
    powers: Kernel,
    ntt: Kernel,
    mul_powers: Kernel,
    quotient: Kernel,
    /// log2 of the largest fused tile the NTT pipeline can run (one thread per butterfly).
    fused_log: u32,
}

fn kernels() -> Result<&'static Kernels, String> {
    static KERNELS: OnceLock<Result<Kernels, String>> = OnceLock::new();
    KERNELS
        .get_or_init(|| {
            let cache = pso::global()?;
            let k = |desc: &'static KernelDesc| -> Result<Kernel, String> {
                Ok(Kernel { desc, pipeline: cache.get(desc.name)? })
            };
            let ntt = k(&NTT)?;
            let max = ntt.pipeline.max_total_threads_per_threadgroup.min(256);
            if max < 2 {
                return Err(format!("g16h_ntt_fused runs only {max} threads per threadgroup"));
            }
            // 2^(fused_log - 1) butterflies per tile, one per thread.
            let fused_log = FUSED_LOG.min(max.ilog2() + 1);
            Ok(Kernels {
                powers: k(&POWERS)?,
                ntt,
                mul_powers: k(&MUL_POWERS)?,
                quotient: k(&QUOTIENT)?,
                fused_log,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$(&$v as *const _ as *const c_void),*] };
}

fn launch(
    k: &Kernel,
    grid: u32,
    block: u32,
    args: &[*const c_void],
    shmem: usize,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    debug_assert_eq!(args.len(), k.desc.args.len());
    // SAFETY: each pointer points at a value of its parameter's kind (the callers below), and
    // the device pointers are this module's validated allocations.
    unsafe {
        launch_pipeline(
            k.desc,
            &k.pipeline,
            Dim3::x(grid),
            Dim3::x(block),
            args.as_ptr() as *const *mut c_void,
            shmem,
            stream,
        )
    }
}

/// One-thread-per-element launch of `k` over `count` elements.
fn launch_1d(
    k: &Kernel,
    count: u64,
    args: &[*const c_void],
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    let block = BLOCK.min(k.pipeline.max_total_threads_per_threadgroup);
    let grid = u32::try_from(count.div_ceil(u64::from(block)))
        .map_err(|_| status::error("sp1-gpu (Metal) computeH: grid too large"))?;
    launch(k, grid, block, args, 0, stream)
}

/// One fused pass: levels q0 .. q0 + ns - 1 over 2^cols adjacent columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    pub q0: u32,
    pub ns: u32,
    pub cols: u32,
}

/// The fused passes of a transform of 2^lg in DIT (ascending) order, with tiles of at most
/// 2^max_log elements (risc0's `NttPlan::passes`, `NttSchedule::Fused { cols: FUSED_COLS }`).
pub fn passes(lg: u32, max_log: u32) -> Vec<Pass> {
    let cols = FUSED_COLS.min(max_log - 1);
    let mut out = Vec::new();
    let mut q0 = 0;
    while q0 < lg {
        let (ns, c) = if q0 == 0 {
            (lg.min(max_log), 0)
        } else {
            let ns = (max_log - cols).min(lg - q0);
            (ns, (max_log - ns).min(q0))
        };
        out.push(Pass { q0, ns, cols: c });
        q0 += ns;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

/// The cached tables of the last domain (device pointers on the state's stream).
struct Domain {
    lg: u32,
    omega: HostFr,
    g: HostFr,
    /// w^j, j < max(n/2, 1).
    tw: u64,
    /// g^k, k < 2^lg_lo.
    g_lo: u64,
    /// n^-1 g^(k 2^lg_lo), k < 2^(lg - lg_lo).
    g_hi: u64,
    /// g^-k, k < 2^lg_lo.
    ginv_lo: u64,
    /// n^-1 g^-(k 2^lg_lo), k < 2^(lg - lg_lo).
    ginv_hi: u64,
}

impl Domain {
    fn ptrs(&self) -> [u64; 5] {
        [self.tw, self.g_lo, self.g_hi, self.ginv_lo, self.ginv_hi]
    }
}

struct State {
    stream: CudaStreamHandle,
    domain: Option<Domain>,
}

// SAFETY: the stream handle is an `Arc<Stream>` pointer (Send + Sync), used only under the lock.
unsafe impl Send for State {}

fn state() -> &'static Mutex<Option<State>> {
    static STATE: Mutex<Option<State>> = Mutex::new(None);
    &STATE
}

fn verbose() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("SP1_GROTH16_GPU_VERBOSE").is_ok_and(|v| v.starts_with('1')))
}

fn fail(message: impl AsRef<str>) -> CudaRustError {
    status::error(format!("sp1-gpu (Metal) computeH: {}", message.as_ref()))
}

fn malloc(bytes: usize, handle: CudaStreamHandle) -> Result<u64, CudaRustError> {
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: a writable slot; `handle` is the state's live stream.
    status::to_result(unsafe { cuda_malloc_async(&mut p, bytes.max(FR_BYTES), handle) })?;
    Ok(p as u64)
}

fn free(ptr: u64, handle: CudaStreamHandle) -> Result<(), CudaRustError> {
    // SAFETY: `ptr` came from `malloc` on this stream (0 is a no-op).
    status::to_result(unsafe { cuda_free_async(ptr as *mut c_void, handle) })
}

/// out[j] = c * base^j for j < count.
fn powers(
    k: &Kernels,
    out: u64,
    count: u64,
    c: &HostFr,
    base: &HostFr,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    let mut sq = [[0u32; 8]; 32];
    let mut s = *base;
    for row in sq.iter_mut() {
        *row = host_fr::to_words(&s);
        s = host_fr::sqr(&s);
    }
    let count32 = count as u32;
    let pad = 0u32;
    let cw = host_fr::to_words(c);
    launch_1d(&k.powers, count, &args![out, count32, pad, cw, sq], stream)
}

/// The tables for a domain of 2^lg (built on the GPU, in stream order).
fn prepare_domain(
    k: &Kernels,
    st: &mut State,
    lg: u32,
    c: &DomainConsts,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    if let Some(d) = &st.domain {
        if d.lg == lg && d.omega == c.omega && d.g == c.g {
            return Ok(());
        }
    }
    release_domain(st)?;
    let n = 1u64 << lg;
    let lg_lo = lg.min(LG_LO);
    let (lo_n, hi_n) = (1u64 << lg_lo, 1u64 << (lg - lg_lo));
    let tw_n = (n / 2).max(1);
    let h = st.stream;
    let mut d =
        Domain { lg, omega: c.omega, g: c.g, tw: 0, g_lo: 0, g_hi: 0, ginv_lo: 0, ginv_hi: 0 };
    let built = (|| {
        d.tw = malloc(tw_n as usize * FR_BYTES, h)?;
        d.g_lo = malloc(lo_n as usize * FR_BYTES, h)?;
        d.g_hi = malloc(hi_n as usize * FR_BYTES, h)?;
        d.ginv_lo = malloc(lo_n as usize * FR_BYTES, h)?;
        d.ginv_hi = malloc(hi_n as usize * FR_BYTES, h)?;
        let one = host_fr::ONE;
        powers(k, d.tw, tw_n, &one, &c.omega, stream)?;
        powers(k, d.g_lo, lo_n, &one, &c.g, stream)?;
        powers(k, d.g_hi, hi_n, &c.n_inv, &host_fr::sqr_n(&c.g, lg_lo), stream)?;
        powers(k, d.ginv_lo, lo_n, &one, &c.g_inv, stream)?;
        powers(k, d.ginv_hi, hi_n, &c.n_inv, &host_fr::sqr_n(&c.g_inv, lg_lo), stream)
    })();
    match built {
        Ok(()) => {
            st.domain = Some(d);
            Ok(())
        }
        Err(e) => {
            for p in d.ptrs() {
                let _ = free(p, h);
            }
            Err(e)
        }
    }
}

fn release_domain(st: &mut State) -> Result<(), CudaRustError> {
    let Some(d) = st.domain.take() else { return Ok(()) };
    let mut result = Ok(());
    for p in d.ptrs() {
        result = result.and(free(p, st.stream));
    }
    result
}

/// All lg butterfly levels of the 2^lg elements at `x`: ascending (DIT, bit-reversed in) or,
/// with [`DIF`], descending (natural in, bit-reversed out); [`INVERSE`] uses w^-1.
fn levels(
    k: &Kernels,
    x: u64,
    tw: u64,
    lg: u32,
    flags: u32,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    let mut ps = passes(lg, k.fused_log);
    if flags & DIF != 0 {
        ps.reverse();
    }
    let pad = 0u32;
    for Pass { q0, ns, cols } in ps {
        let log_m = ns + cols;
        let threads = 1u32 << (log_m - 1);
        let groups =
            u32::try_from((1u64 << lg) >> log_m).map_err(|_| fail("too many NTT threadgroups"))?;
        let shmem = (1usize << log_m) * FR_BYTES;
        launch(
            &k.ntt,
            groups,
            threads,
            &args![x, tw, lg, q0, ns, cols, flags, pad],
            shmem,
            stream,
        )?;
    }
    Ok(())
}

/// x[i] *= lo[k mod 2^lg_lo] hi[k >> lg_lo], k the lg-bit reversal of i.
fn mul_powers_bitrev(
    k: &Kernels,
    x: u64,
    lo: u64,
    hi: u64,
    lg: u32,
    stream: &Arc<Stream>,
) -> Result<(), CudaRustError> {
    let (lg_lo, bitrev, pad) = (lg.min(LG_LO), 1u32, 0u32);
    launch_1d(&k.mul_powers, 1u64 << lg, &args![x, lo, hi, lg, lg_lo, bitrev, pad], stream)
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The body of [`sp1_groth16_compute_h`] once the arguments are checked.
///
/// # Safety
///
/// `h_out` holds 2^lg elements, `inputs` n_in each (or `n_in` is 0).
unsafe fn compute_h(
    st: &mut State,
    h_out: *mut u8,
    inputs: [*const u8; 3],
    n_in: usize,
    lg: u32,
    c: &DomainConsts,
) -> Result<(), CudaRustError> {
    let t0 = Instant::now();
    let k = kernels().map_err(fail)?;
    let handle = st.stream;
    // SAFETY: the state's stream is live for the process.
    let stream = unsafe { stream::stream_from_handle(handle) };
    let n = 1usize << lg;
    // The proof's STARK stages are done: release their cached blocks first (as groth16.cu).
    cuda_release_cached_memory();
    let abc = malloc(3 * n * FR_BYTES, handle)?;
    let x = [abc, abc + (n * FR_BYTES) as u64, abc + (2 * n * FR_BYTES) as u64];
    let result = (|| {
        // Uploads first, while the stream is idle (pageable sources are then copied by the CPU
        // straight into the shared buffer, copy.rs), then the tables and the transforms.
        for (xi, src) in x.iter().zip(inputs) {
            if n_in > 0 {
                // SAFETY: `src` holds n_in elements (caller); `xi` is n elements of `abc`.
                status::to_result(unsafe {
                    cuda_mem_copy_host_to_device_async(
                        *xi as *mut c_void,
                        src as *const c_void,
                        n_in * FR_BYTES,
                        handle,
                    )
                })?;
            }
            if n_in < n {
                // SAFETY: the tail of `xi`'s n elements.
                status::to_result(unsafe {
                    cuda_mem_set_async(
                        (*xi + (n_in * FR_BYTES) as u64) as *mut c_void,
                        0,
                        (n - n_in) * FR_BYTES,
                        handle,
                    )
                })?;
            }
        }
        let t_up = ms(t0);
        prepare_domain(k, st, lg, c, &stream)?;
        let d = st.domain.as_ref().expect("prepared");
        for xi in x {
            // Coefficients times n (bit-reversed), times g^k / n, then the coset evaluations.
            levels(k, xi, d.tw, lg, INVERSE | DIF, &stream)?;
            mul_powers_bitrev(k, xi, d.g_lo, d.g_hi, lg, &stream)?;
            levels(k, xi, d.tw, lg, 0, &stream)?;
        }
        let (count, pad, den) = (n as u32, 0u32, host_fr::to_words(&c.den));
        launch_1d(&k.quotient, n as u64, &args![x[0], x[1], x[2], count, pad, den], &stream)?;
        // The coefficients of H in gnark's (bit-reversed) order.
        levels(k, x[0], d.tw, lg, INVERSE | DIF, &stream)?;
        mul_powers_bitrev(k, x[0], d.ginv_lo, d.ginv_hi, lg, &stream)?;
        // SAFETY: `h_out` holds n elements (caller).
        status::to_result(unsafe {
            cuda_mem_copy_device_to_host_async(
                h_out as *mut c_void,
                x[0] as *const c_void,
                n * FR_BYTES,
                handle,
            )
        })?;
        // SAFETY: the state's live stream.
        status::to_result(unsafe { cuda_stream_synchronize(handle) })?;
        if verbose() {
            eprintln!("[groth16-gpu] H (2^{lg}, Metal): {:.1} ms (uploads {t_up:.1} ms)", ms(t0));
        }
        Ok(())
    })();
    let freed = free(abc, handle);
    result?;
    freed
}

/// gnark's computeH (see the module documentation): 0 on success, else 1 (error, message on
/// stderr), 2 (`n_in` above 2^lg), 3 (inconsistent constants) or 4 (`lg` above 28).
///
/// # Safety
///
/// `h` holds 2^lg elements, `a`, `b` and `c` `n_in` each (they may be dangling when `n_in` is 0),
/// `consts` 6, all host memory in gnark's `fr.Element` layout.
pub unsafe extern "C" fn sp1_groth16_compute_h(
    h: *mut u8,
    a: *const u8,
    b: *const u8,
    c: *const u8,
    n_in: usize,
    lg: u32,
    consts: *const u8,
) -> i32 {
    let report = |what: &str| eprintln!("[groth16-gpu] H failed: {what}");
    if lg > MAX_LG {
        report(&format!("domain 2^{lg} above Fr's two-adicity 2^{MAX_LG}"));
        return 4;
    }
    let n = 1usize << lg;
    if n_in > n {
        return 2;
    }
    if h.is_null() || consts.is_null() || (n_in > 0 && (a.is_null() || b.is_null() || c.is_null()))
    {
        report("null pointer");
        return 1;
    }
    // SAFETY: `consts` holds 6 elements (caller).
    let k = DomainConsts::from_bytes(unsafe { std::slice::from_raw_parts(consts, 6 * FR_BYTES) });
    if let Err(e) = k.check(lg) {
        report(&e);
        return 3;
    }
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let mut handle = CudaStreamHandle(std::ptr::null_mut());
        // SAFETY: a writable slot.
        if let Err(e) = status::to_result(unsafe { cuda_stream_create(&mut handle) }) {
            // SAFETY: made by `status::error`.
            report(unsafe { status::message(e) }.unwrap_or("stream creation"));
            return 1;
        }
        *guard = Some(State { stream: handle, domain: None });
    }
    let st = guard.as_mut().expect("created above");
    // SAFETY: the caller's contract.
    match unsafe { compute_h(st, h, [a, b, c], n_in, lg, &k) } {
        Ok(()) => 0,
        Err(e) => {
            // SAFETY: errors here come from `status::error` or the runtime's statics.
            report(unsafe { status::message(e) }.unwrap_or("Metal error"));
            // A failed call leaves no tables that might be half built.
            let _ = release_domain(st);
            1
        }
    }
}

/// Frees the cached domain tables (the next call builds them again).
pub extern "C" fn sp1_groth16_release() {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = guard.as_mut() {
        let _ = release_domain(st);
        // SAFETY: the state's live stream.
        let _ = unsafe { cuda_stream_synchronize(st.stream) };
    }
}

/// Device bytes the cached domain tables hold (0 when none), for G-MEM.
pub fn table_bytes() -> u64 {
    let guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().and_then(|s| s.domain.as_ref()).map_or(0, |d| {
        let lg_lo = d.lg.min(LG_LO);
        let elems =
            ((1u64 << d.lg) / 2).max(1) + 2 * (1u64 << lg_lo) + 2 * (1u64 << (d.lg - lg_lo));
        elems * FR_BYTES as u64
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::launch::layout;

    #[test]
    fn host_fr_constants() {
        // -r^-1: r * INV = -1 mod 2^64.
        assert_eq!(host_fr::MODULUS[0].wrapping_mul(host_fr::INV), u64::MAX);
        // ONE = 2^256 mod r = 2^256 - 5 r (5 r < 2^256 < 6 r).
        let mut five_r = [0u64; 4];
        for _ in 0..5 {
            five_r = add_raw(&five_r, &host_fr::MODULUS);
        }
        let neg = sub_raw(&[0; 4], &five_r);
        assert_eq!(neg, host_fr::ONE);
        assert_eq!(host_fr::mul(&host_fr::ONE, &host_fr::ONE), host_fr::ONE);
    }

    fn add_raw(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let mut r = [0; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let s = u128::from(a[i]) + u128::from(b[i]) + c;
            r[i] = s as u64;
            c = s >> 64;
        }
        r
    }

    fn sub_raw(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let mut r = [0; 4];
        let mut borrow = 0i128;
        for i in 0..4 {
            let d = i128::from(a[i]) - i128::from(b[i]) - borrow;
            r[i] = d as u64;
            borrow = i128::from(d < 0);
        }
        r
    }

    #[test]
    fn argument_layouts_match_the_msl_structs() {
        // The MSL structs' static_assert'ed sizes (groth16_h.metal).
        for (d, size) in [(&POWERS, 1072), (&NTT, 40), (&MUL_POWERS, 40), (&QUOTIENT, 64)] {
            assert_eq!(layout(d.args).1, size, "{}", d.name);
        }
        assert_eq!(layout(POWERS_ARGS).0, vec![0, 8, 12, 16, 48]);
        assert_eq!(layout(QUOTIENT_ARGS).0, vec![0, 8, 16, 24, 28, 32]);
    }

    #[test]
    fn passes_cover_every_level_within_the_tile() {
        assert_eq!(passes(0, 9), vec![]);
        assert_eq!(passes(5, 9), vec![Pass { q0: 0, ns: 5, cols: 0 }]);
        assert_eq!(
            passes(24, 9),
            vec![
                Pass { q0: 0, ns: 9, cols: 0 },
                Pass { q0: 9, ns: 7, cols: 2 },
                Pass { q0: 16, ns: 7, cols: 2 },
                Pass { q0: 23, ns: 1, cols: 8 },
            ]
        );
        for max_log in 2..=FUSED_LOG {
            for lg in 0..=MAX_LG {
                let ps = passes(lg, max_log);
                let mut q = 0;
                for p in &ps {
                    assert_eq!(p.q0, q);
                    assert!(p.ns >= 1 && p.ns + p.cols <= max_log && p.cols <= p.q0);
                    q += p.ns;
                }
                assert_eq!(q, lg);
            }
        }
    }
}
