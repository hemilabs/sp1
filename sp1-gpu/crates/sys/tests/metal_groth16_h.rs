//! B3: gnark's Groth16 computeH on Metal (`sp1_gpu_sys::metal::groth16_h`, kernels
//! `metal/kernels/groth16_h.metal`; docs/metal-port/PLAN.md W5 item B3, notes/B3.md), against
//! gnark itself, bit for bit:
//! - random, satisfied (c = a b), edge-value, zero and p - 1 inputs over domains 2^0 .. 2^22 (2^24
//!   in an ignored test), with n_in = n, n - 1, n/2 + 3, 1 and 0, written by
//!   `tools/metal/b3/gnark_h` (Go: gnark's computeH on gnark-crypto's fft at SP1's pins, and the
//!   six constants gnark-ffi's `gpuComputeH` passes);
//! - the SP1 Groth16 wrap circuit's own A, B, C (2^24 domain from SP1's proving key; ignored,
//!   needs `SP1_B3_WRAP=<dir>` from `tools/metal/b3/wrap_abc`);
//! - the host Fr arithmetic against SP1's Rust Fr (`sp1_gpu_plonk::fields::Fr`);
//! - argument and constant checks, and the table cache.
//!
//! Needs Go (`source ~/zkminer/env.sh`) to write the cases, or `SP1_B3_CASES=<dir>` written before
//! by `go run . cases -out <dir>`. Run it under `gpu-run --light` (cases up to 2^22); the 2^24
//! tests need plain (exclusive) `gpu-run`. `SP1_B3_REPEAT=<n>` runs every case n times and
//! requires identical bits each time (G-DET).
#![cfg(all(target_os = "macos", metal_backend))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use sp1_gpu_plonk::fields::Fr;
use sp1_gpu_sys::metal::alloc;
use sp1_gpu_sys::metal::groth16_h::{
    host_fr, sp1_groth16_compute_h, sp1_groth16_release, table_bytes, DomainConsts, FR_BYTES,
};

/// The entry point keeps process-wide tables: one test at a time.
fn lock() -> std::sync::MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn repeat() -> usize {
    std::env::var("SP1_B3_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1)
}

fn gnark_tool() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/metal/b3/gnark_h")
}

fn cases_dir() -> &'static PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        if let Some(d) = std::env::var_os("SP1_B3_CASES") {
            return PathBuf::from(d);
        }
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("b3_gnark_cases");
        let status = Command::new("go")
            .current_dir(gnark_tool())
            .env("GOFLAGS", "-mod=readonly")
            .env("GOPROXY", "off")
            .args(["run", ".", "cases", "-out", dir.to_str().unwrap(), "-maxlg", "22"])
            .status()
            .expect("run go (source ~/zkminer/env.sh for Go and its module cache)");
        assert!(status.success(), "go run . cases failed");
        dir
    })
}

struct Case {
    name: String,
    lg: u32,
    n_in: usize,
}

fn cases() -> Vec<Case> {
    let list = std::fs::read_to_string(cases_dir().join("cases.txt")).expect("cases.txt");
    list.lines()
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            Case { name: f[0].into(), lg: f[1].parse().unwrap(), n_in: f[2].parse().unwrap() }
        })
        .collect()
}

fn read(dir: &Path, name: &str) -> Vec<u8> {
    let p = dir.join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Runs the entry point; the return code and H.
fn run(a: &[u8], b: &[u8], c: &[u8], n_in: usize, lg: u32, consts: &[u8]) -> (i32, Vec<u8>) {
    let mut h = vec![0xa5u8; (1usize << lg) * FR_BYTES];
    // SAFETY: the buffers have the sizes the entry point reads and writes.
    let rc = unsafe {
        sp1_groth16_compute_h(
            h.as_mut_ptr(),
            a.as_ptr(),
            b.as_ptr(),
            c.as_ptr(),
            n_in,
            lg,
            consts.as_ptr(),
        )
    };
    (rc, h)
}

fn check(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if got != want {
        let bad: Vec<usize> = (0..got.len() / FR_BYTES)
            .filter(|&i| {
                got[i * FR_BYTES..(i + 1) * FR_BYTES] != want[i * FR_BYTES..(i + 1) * FR_BYTES]
            })
            .collect();
        panic!(
            "{what}: {} of {} elements differ from gnark's H, first at {}",
            bad.len(),
            got.len() / FR_BYTES,
            bad[0]
        );
    }
}

fn check_case_dir(what: &str, dir: &Path, n_in: usize, lg: u32) {
    let (a, b, c) = (read(dir, "a.bin"), read(dir, "b.bin"), read(dir, "c.bin"));
    let (consts, want) = (read(dir, "consts.bin"), read(dir, "h.bin"));
    assert_eq!(a.len(), n_in * FR_BYTES, "{what}: a.bin");
    let mut first: Option<Vec<u8>> = None;
    for rep in 0..repeat() {
        let t = std::time::Instant::now();
        let (rc, h) = run(&a, &b, &c, n_in, lg, &consts);
        let secs = t.elapsed().as_secs_f64();
        assert_eq!(rc, 0, "{what}: return code");
        check(what, &h, &want);
        if let Some(f) = &first {
            assert!(f == &h, "{what}: run {rep} differs from run 0");
        } else {
            first = Some(h);
        }
        if lg >= 16 {
            println!("{what}: equal to gnark (run {rep}, {:.1} ms)", secs * 1e3);
        }
    }
}

#[test]
fn compute_h_matches_gnark() {
    let _l = lock();
    let mut count = 0;
    let all = cases();
    let expected = all.iter().filter(|c| c.lg <= 22).count();
    for case in all.into_iter().filter(|c| c.lg <= 22) {
        check_case_dir(&case.name, &cases_dir().join(&case.name), case.n_in, case.lg);
        count += 1;
    }
    println!("{count} cases equal to gnark's H, {} run(s) each", repeat());
    // 71 cases from 2^0 to 2^22 (tools/metal/b3/gnark_h writeCases).
    assert_eq!(count, expected);
    assert!(count >= 71, "only {count} cases");
    record_peak();
}

/// The same at 2^24, the SP1 wrap circuit's domain (SP1_B3_CASES written with -maxlg 24).
#[test]
#[ignore]
fn compute_h_matches_gnark_at_2_24() {
    let _l = lock();
    let case = cases().into_iter().find(|c| c.lg == 24).expect("a 2^24 case (-maxlg 24)");
    check_case_dir(&case.name, &cases_dir().join(&case.name), case.n_in, case.lg);
    record_peak();
}

/// The SP1 Groth16 wrap circuit's A, B, C and gnark's H for them (`tools/metal/b3/wrap_abc`).
#[test]
#[ignore]
fn compute_h_matches_gnark_on_the_sp1_wrap_circuit() {
    let _l = lock();
    let dir = PathBuf::from(std::env::var_os("SP1_B3_WRAP").expect("SP1_B3_WRAP=<dir>"));
    let meta = std::fs::read_to_string(dir.join("meta.txt")).expect("meta.txt");
    let get = |k: &str| -> usize {
        meta.lines()
            .find_map(|l| l.strip_prefix(k)?.strip_prefix('='))
            .unwrap_or_else(|| panic!("{k} in meta.txt"))
            .parse()
            .unwrap()
    };
    let (n_in, lg) = (get("n_in"), get("lg") as u32);
    println!("SP1 wrap circuit: {n_in} constraints, domain 2^{lg}");
    check_case_dir("sp1 wrap circuit", &dir, n_in, lg);
    record_peak();
}

/// One gnark case of 2^lg (lg <= 13) whose constants and inputs can be altered.
struct SmallCase {
    a: Vec<u8>,
    b: Vec<u8>,
    c: Vec<u8>,
    consts: Vec<u8>,
    want: Vec<u8>,
    n_in: usize,
}

fn small_case(lg: u32) -> SmallCase {
    let case = cases().into_iter().find(|c| c.lg == lg && c.n_in == 1 << lg).unwrap();
    let d = cases_dir().join(&case.name);
    let r = |n| read(&d, n);
    SmallCase {
        a: r("a.bin"),
        b: r("b.bin"),
        c: r("c.bin"),
        consts: r("consts.bin"),
        want: r("h.bin"),
        n_in: case.n_in,
    }
}

#[test]
fn bad_arguments_are_refused_and_leave_the_next_call_correct() {
    let _l = lock();
    let SmallCase { a, b, c, consts, want, n_in } = small_case(10);
    // n_in above the domain.
    let big = vec![0u8; (n_in + 1) * FR_BYTES];
    assert_eq!(run(&big, &big, &big, n_in + 1, 10, &consts).0, 2);
    // Above the two-adicity (refused before anything is written, so a small output will do).
    let mut small = vec![0u8; FR_BYTES];
    // SAFETY: the entry point refuses lg 29 before reading or writing any buffer.
    let rc = unsafe {
        sp1_groth16_compute_h(
            small.as_mut_ptr(),
            a.as_ptr(),
            b.as_ptr(),
            c.as_ptr(),
            n_in,
            29,
            consts.as_ptr(),
        )
    };
    assert_eq!(rc, 4);
    // Every constant altered (one limb bit), and omega replaced by a non-primitive root.
    for i in 0..6 {
        let mut k = consts.clone();
        k[i * FR_BYTES] ^= 1;
        assert_eq!(run(&a, &b, &c, n_in, 10, &k).0, 3, "constant {i}");
    }
    let mut k = consts.clone();
    let omega = host_fr::from_bytes(&consts[..32]);
    let sq = host_fr::sqr(&omega);
    for (j, w) in sq.iter().enumerate() {
        k[8 * j..8 * j + 8].copy_from_slice(&w.to_le_bytes());
    }
    assert_eq!(run(&a, &b, &c, n_in, 10, &k).0, 3, "omega^2");
    // The constants of 2^10 for 2^11.
    let s11 = small_case(11);
    assert_eq!(run(&s11.a, &s11.b, &s11.c, 1 << 11, 11, &consts).0, 3);
    // Null output.
    // SAFETY: the entry point refuses the null pointer before reading anything.
    let rc = unsafe {
        sp1_groth16_compute_h(
            std::ptr::null_mut(),
            a.as_ptr(),
            b.as_ptr(),
            c.as_ptr(),
            n_in,
            10,
            consts.as_ptr(),
        )
    };
    assert_eq!(rc, 1);
    // n_in = 0 takes dangling input pointers (nothing is read): H of zero inputs is zero.
    let mut h = vec![0xffu8; (1 << 10) * FR_BYTES];
    let dangling = std::ptr::NonNull::<u8>::dangling().as_ptr();
    // SAFETY: n_in = 0, so the inputs are not read.
    let rc = unsafe {
        sp1_groth16_compute_h(h.as_mut_ptr(), dangling, dangling, dangling, 0, 10, consts.as_ptr())
    };
    assert_eq!(rc, 0);
    assert!(h.iter().all(|&x| x == 0));
    // And a good call after all that.
    let (rc, got) = run(&a, &b, &c, n_in, 10, &consts);
    assert_eq!(rc, 0);
    check("after refusals", &got, &want);
}

#[test]
fn tables_are_cached_per_domain_and_released() {
    let _l = lock();
    let SmallCase { a, b, c, consts, want, n_in } = small_case(13);
    assert_eq!(run(&a, &b, &c, n_in, 13, &consts).0, 0);
    let lo = 1u64 << 12;
    let expect = ((1u64 << 12) + 2 * lo + 2 * 2) * FR_BYTES as u64;
    assert_eq!(table_bytes(), expect);
    let (rc, h) = run(&a, &b, &c, n_in, 13, &consts);
    assert_eq!(rc, 0);
    check("cached tables", &h, &want);
    sp1_groth16_release();
    assert_eq!(table_bytes(), 0);
    let (rc, h) = run(&a, &b, &c, n_in, 13, &consts);
    assert_eq!(rc, 0);
    check("rebuilt tables", &h, &want);
    sp1_groth16_release();
}

#[test]
fn constant_checks_accept_gnark_domains() {
    for case in cases() {
        let k = read(&cases_dir().join(&case.name), "consts.bin");
        DomainConsts::from_bytes(&k)
            .check(case.lg)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
    }
}

#[test]
fn host_fr_matches_sp1_rust() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let modulus = host_fr::MODULUS;
    let mut edge: Vec<[u64; 4]> = vec![[0; 4], host_fr::ONE, [1, 0, 0, 0]];
    edge.push(host_fr::sub(&[0; 4], &[1, 0, 0, 0]));
    edge.push([modulus[0] - 1, modulus[1], modulus[2], modulus[3]]);
    let mut vals = edge.clone();
    for _ in 0..4096 {
        let v = [next(), next(), next(), next() & 0x2fff_ffff_ffff_ffff];
        vals.push(v);
    }
    assert_eq!(Fr::ONE.0, host_fr::ONE);
    for (i, x) in vals.iter().enumerate() {
        let y = &vals[(i * 7 + 3) % vals.len()];
        let (fx, fy) = (Fr(*x), Fr(*y));
        assert_eq!(host_fr::mul(x, y), (fx * fy).0, "mul {i}");
        assert_eq!(host_fr::add(x, y), (fx + fy).0, "add {i}");
        assert_eq!(host_fr::sub(x, y), (fx - fy).0, "sub {i}");
        assert_eq!(host_fr::sqr(x), (fx * fx).0, "sqr {i}");
        assert!(host_fr::is_canonical(x));
    }
    assert!(!host_fr::is_canonical(&modulus));
}

fn record_peak() {
    let s = alloc::stats();
    println!(
        "B3 G-MEM: allocator peak resident {} B, device currentAllocatedSize peak {} B, \
         tables now {} B",
        s.peak_resident_bytes,
        s.peak_device_allocated_bytes,
        table_bytes()
    );
}

#[test]
fn zz_memory_report() {
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
        fn getpid() -> i32;
    }
    let mut buf = [0u64; 64];
    // SAFETY: RUSAGE_INFO_V4 (4) fills a rusage_info_v4 (37 words) into a 64-word buffer.
    let rc = unsafe { proc_pid_rusage(getpid(), 4, buf.as_mut_ptr()) };
    assert_eq!(rc, 0, "proc_pid_rusage");
    record_peak();
    println!("B3 G-MEM: phys_footprint {} B (lifetime max {} B)", buf[9], buf[30]);
}
