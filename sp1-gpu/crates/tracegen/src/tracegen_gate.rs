//! The Metal tracegen gate (docs/metal-port/PLAN.md §6 W2 item G0, CRITIQUE E4).
//!
//! On CUDA, HIP and SYCL the Global chip and the recursion chips always generate their traces on
//! the device: `supports_device_{main,preprocessed}_tracegen` return `true` unconditionally. Their
//! kernels (the Global decompress/finalize kernels with the septic-curve scans, and the 15
//! recursion tracegen kernels) are not ported to Metal yet (PAR1, PAR2), so on Metal these chips
//! take the host tracegen path, which is the CPU prover's own `generate_trace_into` /
//! `generate_preprocessed_trace_into`, unless `SP1_METAL_GPU_TRACEGEN` lists them.
//!
//! `SP1_METAL_GPU_TRACEGEN` is a comma list of chip names (as `MachineAir::name` gives them, see
//! [`METAL_GATED_CHIPS`]), or `all`, or `none`/`0`/empty. The default is `none`. It is read once
//! per process. Listing a chip whose kernels are unported makes its first launch panic with the
//! kernel name (`sys/src/metal/kernels.rs` `launchable_kernel` refuses `Unported` entries), never
//! a silent wrong trace. The variable is ignored on the other backends.

use sp1_hypercube::air::MachineAir;

use crate::F;

/// The chips whose device tracegen is gated on Metal: Global (PAR2) and the recursion chips
/// (PAR1). `Poseidon2Wide` is named per degree, and only degree 3 exists: the degree-9 chip has no
/// width (`Poseidon2WideChip::<9>::width` panics).
pub const METAL_GATED_CHIPS: &[&str] = &[
    "Global",
    "BaseAlu",
    "ExtAlu",
    "Poseidon2WideDeg3",
    "Poseidon2LinearLayer",
    "Poseidon2SBox",
    "ExtFeltConvert",
    "Select",
    "PrefixSumChecks",
];

/// The environment variable that lists the chips allowed to use device tracegen on Metal.
pub const METAL_GPU_TRACEGEN_VAR: &str = "SP1_METAL_GPU_TRACEGEN";

/// The chips that `value` (of [`METAL_GPU_TRACEGEN_VAR`], `None` when unset) allows, and the
/// names in it that are not gated chips.
pub fn parse_metal_gpu_tracegen(value: Option<&str>) -> (Vec<&'static str>, Vec<String>) {
    let Some(value) = value.map(str::trim) else { return (Vec::new(), Vec::new()) };
    match value {
        "all" => (METAL_GATED_CHIPS.to_vec(), Vec::new()),
        "" | "none" | "0" => (Vec::new(), Vec::new()),
        list => {
            let mut allowed = Vec::new();
            let mut unknown = Vec::new();
            for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                match METAL_GATED_CHIPS.iter().find(|chip| **chip == name) {
                    Some(chip) if !allowed.contains(chip) => allowed.push(*chip),
                    Some(_) => {}
                    None => unknown.push(name.to_string()),
                }
            }
            (allowed, unknown)
        }
    }
}

/// Whether the gated chip `name` may use device tracegen on `backend` when `allowed` lists the
/// chips that [`METAL_GPU_TRACEGEN_VAR`] allows.
pub fn device_tracegen_allowed_on(backend: &str, allowed: &[&str], name: &str) -> bool {
    match backend {
        // Metal arm (docs/metal-port/PLAN.md H3, G0): host tracegen unless the chip is listed in
        // `SP1_METAL_GPU_TRACEGEN` (PAR1 recursion chips, PAR2 Global).
        "metal" => allowed.contains(&name),
        // CUDA, HIP and SYCL: always on the device, as before G0.
        _ => true,
    }
}

/// The chips that [`METAL_GPU_TRACEGEN_VAR`] allows in this process (read once).
pub fn metal_gpu_tracegen_allowed() -> &'static [&'static str] {
    static ALLOWED: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    ALLOWED.get_or_init(|| {
        let value = std::env::var(METAL_GPU_TRACEGEN_VAR).ok();
        let (allowed, unknown) = parse_metal_gpu_tracegen(value.as_deref());
        if !unknown.is_empty() {
            tracing::warn!(
                "{METAL_GPU_TRACEGEN_VAR}: ignoring {unknown:?}, not gated chips (known: \
                 {METAL_GATED_CHIPS:?})"
            );
        }
        allowed
    })
}

/// Whether the gated chip `air` generates its traces on the device on this backend.
pub(crate) fn device_tracegen_allowed<A: MachineAir<F>>(air: &A) -> bool {
    let name = air.name();
    debug_assert!(METAL_GATED_CHIPS.contains(&name), "{name} is not a gated chip");
    // Metal arm (docs/metal-port/PLAN.md H3, G0): the gate above; other backends return true.
    let backend = sp1_gpu_cudart::sys::BACKEND;
    if backend != "metal" {
        return true;
    }
    device_tracegen_allowed_on(backend, metal_gpu_tracegen_allowed(), name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_lists_names_all_and_none() {
        assert_eq!(parse_metal_gpu_tracegen(None), (vec![], vec![]));
        for none in ["", " ", "none", "0"] {
            assert_eq!(parse_metal_gpu_tracegen(Some(none)), (vec![], vec![]), "{none:?}");
        }
        assert_eq!(parse_metal_gpu_tracegen(Some("all")).0, METAL_GATED_CHIPS);
        assert_eq!(
            parse_metal_gpu_tracegen(Some(" Global, BaseAlu ,,Global,Mul,Poseidon2Wide")),
            (vec!["Global", "BaseAlu"], vec!["Mul".to_string(), "Poseidon2Wide".to_string()])
        );
    }

    #[test]
    fn gate_is_closed_on_metal_and_open_elsewhere() {
        for name in METAL_GATED_CHIPS {
            assert!(!device_tracegen_allowed_on("metal", &[], name), "{name}");
            assert!(device_tracegen_allowed_on("metal", METAL_GATED_CHIPS, name), "{name}");
            for backend in ["cuda", "hip", "sycl"] {
                assert!(device_tracegen_allowed_on(backend, &[], name), "{backend} {name}");
            }
        }
        assert!(device_tracegen_allowed_on("metal", &["Global"], "Global"));
        assert!(!device_tracegen_allowed_on("metal", &["Global"], "BaseAlu"));
    }
}
