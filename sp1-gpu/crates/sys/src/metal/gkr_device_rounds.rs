//! I2c: the device-round variants of the three LogUp-GKR fix-and-sum kernels.
//!
//! CUDA has one kernel per getter (`logup_gkr_fix_and_sum_{circuit,last_circuit,interactions}_layer`,
//! `sys/lib/logup_gkr/round.cu:373-604`) whose by-value `GkrRoundFinalize` argument decides at run
//! time whether the last block finalizes the round (non-null `counter`, `round.cu:346-364`). On
//! Metal the finalize compiled into the kernel made every **host-round** launch 3-10 % slower at
//! 2^18-2^20 pairs (register allocation of the whole function; review-perf-r1), so each kernel is
//! two library functions (`metal/kernels/logup_gkr_round.metal`): the getter's name is the
//! host-round variant (I2b's kernel), `<name>_device_round` the device-round one.
//!
//! [`device_round_variant`] is called by `cuda_launch_kernel` for every launch: for one of those
//! three kernels with a non-null `GkrRoundFinalize::counter` it returns the device-round variant's
//! descriptor and pipeline, so the Rust callers (`logup_gkr/src/sumcheck.rs`) keep CUDA's one
//! getter per kernel. Every other launch pays one comparison of the kernel id.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use super::kernels::{ArgKind, KernelDesc, KERNELS};
use super::pso::{self, Pipeline};
use super::status;
use crate::runtime::CudaRustError;

/// The kernels with a device-round variant (their getters' names).
pub const KERNEL_NAMES: [&str; 3] = [
    "logup_gkr_fix_and_sum_circuit_layer",
    "logup_gkr_fix_and_sum_last_circuit_layer",
    "logup_gkr_fix_and_sum_interactions_layer",
];

/// The library-name suffix of a device-round variant.
pub const DEVICE_ROUND_SUFFIX: &str = "_device_round";

/// The static threadgroup memory of a device-round variant as its pipeline reports it
/// (`GKR_FINALIZE_SHARED`: the 4-byte "last threadgroup" flag, rounded up to 16; the warp
/// challenger keeps its state in registers since item SB1).
pub const DEVICE_ROUND_STATIC_TG_BYTES: u32 = 16;

/// The 8-byte word of `GkrRoundFinalize` that holds `counter` (`consts, state, coefficients`, the
/// 4 challenger pointers, `counter`).
const COUNTER_WORD: usize = 7;

/// One kernel with a device-round variant.
pub struct Variant {
    /// The getter's kernel id (index into [`KERNELS`]).
    pub host_id: usize,
    /// The index of the `GkrRoundFinalize` argument (the last one).
    pub finalize_arg: usize,
    /// The device-round variant: the getter's descriptor with the variant's library name and
    /// static threadgroup memory.
    pub desc: KernelDesc,
    pipeline: OnceLock<Arc<Pipeline>>,
}

/// The three variants, in [`KERNEL_NAMES`] order.
pub fn variants() -> &'static [Variant; 3] {
    static VARIANTS: OnceLock<[Variant; 3]> = OnceLock::new();
    VARIANTS.get_or_init(|| {
        KERNEL_NAMES.map(|name| {
            let host_id = KERNELS
                .iter()
                .position(|d| d.name == name)
                .unwrap_or_else(|| panic!("sp1-gpu (Metal): no getter {name} in the table"));
            let host = &KERNELS[host_id];
            let finalize_arg = host.args.len().checked_sub(1).unwrap_or_else(|| {
                panic!("sp1-gpu (Metal): kernel {name} is not ported (no arguments)")
            });
            assert!(
                matches!(
                    host.args[finalize_arg],
                    ArgKind::Bytes { size: 64, align: 8, ptrs: true }
                ),
                "sp1-gpu (Metal): kernel {name}: last argument is not a GkrRoundFinalize"
            );
            let variant_name: &'static str =
                Box::leak(format!("{name}{DEVICE_ROUND_SUFFIX}").into_boxed_str());
            Variant {
                host_id,
                finalize_arg,
                desc: KernelDesc {
                    name: variant_name,
                    module: host.module,
                    usage: host.usage,
                    status: host.status,
                    args: host.args,
                    max_tg: host.max_tg,
                    static_tg_bytes: DEVICE_ROUND_STATIC_TG_BYTES,
                    simd32: host.simd32,
                },
                pipeline: OnceLock::new(),
            }
        })
    })
}

impl Variant {
    /// The variant's pipeline, created once through H1d's PSO cache.
    pub fn pipeline(&self) -> Result<Arc<Pipeline>, CudaRustError> {
        if let Some(p) = self.pipeline.get() {
            return Ok(Arc::clone(p));
        }
        let pipeline = pso::global()
            .and_then(|cache| cache.get(self.desc.name))
            .map_err(|e| status::error(format!("sp1-gpu (Metal): {e}")))?;
        Ok(Arc::clone(self.pipeline.get_or_init(|| pipeline)))
    }
}

/// For a launch of kernel `id` with `args`: the device-round variant's descriptor and pipeline when
/// `id` is one of [`KERNEL_NAMES`] and its `GkrRoundFinalize::counter` is non-null, else `None`
/// (launch the getter's own pipeline).
///
/// # Safety
///
/// `args` is the launch's argument array (`cuda_launch_kernel`'s contract): for those three
/// kernels, `args[finalize_arg]` points at the 64-byte `GkrRoundFinalize`.
pub unsafe fn device_round_variant(
    id: usize,
    args: *const *mut c_void,
) -> Option<Result<(&'static KernelDesc, Arc<Pipeline>), CudaRustError>> {
    let v = variants().iter().find(|v| v.host_id == id)?;
    // SAFETY: the caller's contract; the finalize is 8 aligned 8-byte words.
    let counter = unsafe {
        let finalize = (*args.add(v.finalize_arg)) as *const u64;
        finalize.add(COUNTER_WORD).read_unaligned()
    };
    if counter == 0 {
        return None;
    }
    Some(v.pipeline().map(|p| (&v.desc, p)))
}
