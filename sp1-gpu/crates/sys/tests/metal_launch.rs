//! H1c: kernel launches, copies, fills and the device synchronize on Metal (PLAN section 6 W1,
//! sections 3.1, 3.3 and 3.5; the W1→W2 gate's "50 dispatches then read without explicit flush"
//! and "launch check rejects an oversize block").
//!
//! Run under `gpu-run --light` (each test allocates at most a few tens of MiB). Scenarios that
//! need a process of their own (a sticky device error from a fault word, `SP1_METAL_DEBUG=1`,
//! `SP1_METAL_DISPATCHES_PER_CB`, the abort on an unported getter) run as `#[ignore]`d child
//! tests that the parent test starts by running this binary again with `H1C_CHILD=1`. The
//! `#[ignore]` test `measure_launch_and_copy_costs` takes the H1c note's measurements; run it with
//! `--ignored --nocapture --test-threads=1 measure` on a quiet machine.
#![cfg(all(target_os = "macos", metal_backend))]

mod metal_launch_common;

use std::ffi::c_void;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use metal_launch_common::*;
use sp1_gpu_sys::metal::kernels::ArgKind;
use sp1_gpu_sys::metal::launch::{
    self, check_launch, dispatches_per_command_buffer, layout, pack, parse_dispatches, profile,
    Limits, DEFAULT_DISPATCHES_PER_CB,
};
use sp1_gpu_sys::metal::stream::{
    clear_device_error, device_error, into_handle, stream_from_handle, Stream, StreamConfig,
};
use sp1_gpu_sys::runtime::{
    cuda_device_synchronize, cuda_launch_host_function, cuda_mem_copy_device_to_device,
    cuda_mem_copy_device_to_device_async, cuda_mem_copy_device_to_host,
    cuda_mem_copy_device_to_host_async, cuda_mem_copy_host_to_device,
    cuda_mem_copy_host_to_device_async, cuda_mem_copy_host_to_host_async, cuda_mem_set,
    cuda_mem_set_async, cuda_stream_create, cuda_stream_destroy, cuda_stream_synchronize,
    CudaStreamHandle, Dim3,
};

fn new_stream() -> Arc<Stream> {
    Stream::new(StreamConfig::default())
}

fn p<T>(v: &T) -> *const c_void {
    v as *const T as *const c_void
}

/// True in the child process of a parent test.
fn is_child() -> bool {
    std::env::var("H1C_CHILD").is_ok_and(|v| v == "1")
}

/// Runs the ignored test `name` of this binary in a child process with `env`; returns its exit
/// success and its combined output.
fn run_child(name: &str, env: &[(&str, &str)]) -> (bool, String) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1"]);
    cmd.env("H1C_CHILD", "1");
    // Each child sets the modes it tests and nothing else (a G-VAL run of the parent exports
    // SP1_METAL_DEBUG=1, which changes when launches wait).
    cmd.env_remove("SP1_METAL_DEBUG");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

// ---- parameter packing -------------------------------------------------------------------------

const LAYOUT_ARGS: &[ArgKind] = &[
    ArgKind::U8,
    ArgKind::U16,
    ArgKind::U32,
    ArgKind::U64,
    ArgKind::Ptr,
    ArgKind::Ext,
    ArgKind::Bool,
    ArgKind::Bytes { size: 12, align: 4, ptrs: false },
    ArgKind::U8,
];

#[test]
fn layout_is_c_layout() {
    let (offsets, size) = layout(LAYOUT_ARGS);
    assert_eq!(offsets, vec![0, 2, 4, 8, 16, 24, 40, 44, 56]);
    assert_eq!(size, 64);
    assert_eq!(layout(&[]), (vec![], 0));
    assert_eq!(layout(&[ArgKind::U32, ArgKind::U8]), (vec![0, 4], 8));
    assert_eq!(layout(&[ArgKind::U8, ArgKind::Ext]), (vec![0, 4], 20));
}

/// The packer's layout is the one MSL gives the kernel's `Params` struct: every field read back
/// on the GPU equals what was packed.
#[test]
fn packed_params_match_the_msl_struct() {
    let k = kernel("h1c_layout", LAYOUT_ARGS, false);
    let out = DeviceMem::new(64 * 4);
    out.write_u32(&[0xFFFF_FFFF; 64]);
    let (b8, b16, b32, b64) = (0xA5u8, 0xBEEFu16, 0x1234_5678u32, 0x0102_0304_0506_0708u64);
    let ext = [11u32, 22, 33, 44];
    let flag = true;
    let tail = [7u32, 8, 9];
    let last = 0x5Au8;
    let ptr = out.addr();
    let args = [p(&b8), p(&b16), p(&b32), p(&b64), p(&ptr), p(&ext), p(&flag), p(&tail), p(&last)];
    let s = new_stream();
    must(launch(&k, Dim3::x(1), Dim3::x(32), &args, 0, &s));
    must(s.synchronize());
    assert_eq!(
        out.read_u32(14),
        vec![0xA5, 0xBEEF, 0x1234_5678, 0x0506_0708, 0x0102_0304, 11, 22, 33, 44, 1, 7, 8, 9, 0x5A]
    );
}

#[test]
fn pack_rejects_bad_arguments() {
    let mut ptrs = Vec::new();
    let big = [ArgKind::Bytes { size: 4097, align: 1, ptrs: false }];
    let v = [0u8; 4097];
    let args = [p(&v)];
    // SAFETY: one argument of 4097 bytes.
    let e = unsafe { pack("k_big", &big, args.as_ptr() as _, &mut ptrs) }.err().unwrap();
    assert!(e.contains("k_big") && e.contains("4097"), "{e}");
    let args: [*const c_void; 1] = [std::ptr::null()];
    // SAFETY: a null entry is what is tested.
    let e =
        unsafe { pack("k_null", &[ArgKind::U32], args.as_ptr() as _, &mut ptrs) }.err().unwrap();
    assert!(e.contains("k_null") && e.contains("argument 0"), "{e}");
    // SAFETY: a null array is what is tested.
    let e = unsafe { pack("k_arr", &[ArgKind::U32], std::ptr::null(), &mut ptrs) }.err().unwrap();
    assert!(e.contains("null argument array"), "{e}");
    // Pointer words are collected: Ptr arguments and the words of `ptrs` structs.
    let kinds = [ArgKind::U32, ArgKind::Ptr, ArgKind::Bytes { size: 16, align: 8, ptrs: true }];
    let (a, b, c) = (1u32, 0xAAAA_0000u64, [0xBBBB_0000u64, 0xCCCC_0000]);
    let args = [p(&a), p(&b), p(&c)];
    let mut ptrs = Vec::new();
    // SAFETY: values of the listed kinds.
    let params = unsafe { pack("k", &kinds, args.as_ptr() as _, &mut ptrs) }.unwrap();
    assert_eq!(params.as_bytes().len(), 32);
    assert_eq!(ptrs, vec![(1, 0xAAAA_0000), (2, 0xBBBB_0000), (2, 0xCCCC_0000)]);
}

// ---- launch checks -------------------------------------------------------------------------------

fn limits(max_threads: u32, static_tg: u32, simd32: bool) -> Limits {
    Limits {
        max_threads,
        execution_width: 32,
        static_tg_bytes: static_tg,
        simd32,
        max_tg_bytes: 32 * 1024,
    }
}

#[test]
fn launch_check_rules() {
    let l = limits(1024, 0, false);
    assert_eq!(check_launch("k", Dim3::x(4), Dim3::x(1024), 0, &l), Ok(true));
    let e = check_launch("k_big", Dim3::x(4), Dim3::new(32, 33, 1), 0, &l).unwrap_err();
    assert!(e.contains("k_big") && e.contains("1056") && e.contains("1024"), "{e}");
    assert!(check_launch("k", Dim3::x(1), Dim3::new(0, 1, 1), 0, &l).unwrap_err().contains("zero"));
    // Empty grids encode nothing.
    assert_eq!(check_launch("k", Dim3::new(0, 1, 1), Dim3::x(64), 0, &l), Ok(false));
    // simd32: multiples of the execution width only.
    let s = limits(1024, 0, true);
    assert!(check_launch("k_simd", Dim3::x(1), Dim3::x(48), 0, &s).unwrap_err().contains("k_simd"));
    assert_eq!(check_launch("k", Dim3::x(1), Dim3::new(16, 2, 1), 0, &s), Ok(true));
    assert_eq!(check_launch("k", Dim3::x(1), Dim3::x(48), 0, &l), Ok(true));
    // Threadgroup memory: static + dynamic rounded up to 16, at most 32 KiB.
    let t = limits(1024, 16 * 1024, false);
    assert_eq!(check_launch("k", Dim3::x(1), Dim3::x(64), 16 * 1024, &t), Ok(true));
    let e = check_launch("k_tg", Dim3::x(1), Dim3::x(64), 16 * 1024 + 1, &t).unwrap_err();
    assert!(e.contains("k_tg") && e.contains("16400"), "{e}");
    // Grid dimension past the 32-bit thread index.
    let e = check_launch("k_grid", Dim3::x(u32::MAX), Dim3::x(2), 0, &l).unwrap_err();
    assert!(e.contains("k_grid") && e.contains("thread_position_in_grid"), "{e}");
    assert_eq!(check_launch("k", Dim3::x(1 << 22), Dim3::x(1024), 0, &l), Ok(true));
}

#[test]
fn dispatch_cap_setting() {
    assert_eq!(parse_dispatches(None), DEFAULT_DISPATCHES_PER_CB);
    assert_eq!(parse_dispatches(Some("")), DEFAULT_DISPATCHES_PER_CB);
    assert_eq!(parse_dispatches(Some(" 64 ")), 64);
    for bad in ["0", "-1", "x", "65537"] {
        assert!(std::panic::catch_unwind(|| parse_dispatches(Some(bad))).is_err(), "{bad}");
    }
}

/// W1 gate: the launch check rejects an oversize block (and a non-multiple block of a `simd32`
/// kernel, and too much threadgroup memory), naming the kernel, and nothing runs.
#[test]
fn oversize_launches_are_rejected_and_nothing_runs() {
    let k = add_kernel();
    let n = 4096u32;
    let a = DeviceMem::new(n as usize * 4);
    a.write_u32(&vec![0; n as usize]);
    let s = new_stream();
    let (addr, v) = (a.addr(), 1u32);
    let args = [p(&addr), p(&n), p(&v)];
    let max = k.pipeline.max_total_threads_per_threadgroup;
    let before = profile::snapshot().launches;
    let e = err_of(launch(k, Dim3::x(4), Dim3::x(max + 32), &args, 0, &s));
    assert!(e.contains("h1c_add") && e.contains("maxTotalThreadsPerThreadgroup"), "{e}");
    let e = err_of(launch(k, Dim3::x(4), Dim3::x(256), &args, 32 * 1024 + 16, &s));
    assert!(e.contains("h1c_add") && e.contains("threadgroup memory"), "{e}");
    let simd = kernel("h1c_add", ADD_ARGS, true);
    let e = err_of(launch(&simd, Dim3::x(4), Dim3::x(48), &args, 0, &s));
    assert!(e.contains("SIMD-group"), "{e}");
    must(s.synchronize());
    assert!(a.read_u32(n as usize).iter().all(|&x| x == 0), "a rejected launch ran");
    // Other tests launch concurrently; this stream itself encoded nothing.
    let _ = before;
    assert_eq!(s.pending_value(), 0, "a rejected launch opened a command buffer");
    // The same launch with a legal block runs.
    must(launch(k, Dim3::x(16), Dim3::x(256), &args, 0, &s));
    must(s.synchronize());
    assert!(a.read_u32(n as usize).iter().all(|&x| x == 1));
}

/// W1 gate: 50 dispatches, then a read with no explicit flush (the D2H into pageable memory
/// commits and waits by itself). Through the C ABI: `cuda_stream_create` and
/// `cuda_mem_copy_device_to_host_async`.
#[test]
fn fifty_dispatches_then_read_without_flush() {
    let mut h = CudaStreamHandle(std::ptr::null_mut());
    // SAFETY: a writable slot.
    ok(unsafe { cuda_stream_create(&mut h) });
    // SAFETY: a live handle.
    let s = unsafe { stream_from_handle(h) };
    let n = 1u32 << 16;
    let a = DeviceMem::new(n as usize * 4);
    // SAFETY: device memory of n u32.
    ok(unsafe { cuda_mem_set_async(a.ptr, 0, n as usize * 4, h) });
    for i in 0..50u32 {
        must(add(a.addr(), n, i + 1, &s));
    }
    let mut out = vec![0u32; n as usize];
    // SAFETY: pageable memory of n u32 and device memory of n u32.
    ok(unsafe {
        cuda_mem_copy_device_to_host_async(out.as_mut_ptr() as _, a.ptr, n as usize * 4, h)
    });
    let want = (1..=50).sum::<u32>();
    assert!(out.iter().all(|&x| x == want), "{}", out.iter().filter(|&&x| x != want).count());
    drop(s);
    // SAFETY: created above.
    ok(unsafe { cuda_stream_destroy(h) });
}

/// More dispatches than one command buffer takes: the launcher commits at the cap, and the
/// stream keeps every dispatch in order across the command buffers.
#[test]
fn dispatch_cap_commits_and_keeps_order() {
    let cap = dispatches_per_command_buffer();
    let n = 1024u32;
    let a = DeviceMem::new(n as usize * 4);
    a.write_u32(&vec![0; n as usize]);
    let s = new_stream();
    let rounds = 2 * cap + 7;
    for _ in 0..rounds {
        must(add(a.addr(), n, 1, &s));
    }
    must(s.synchronize());
    let got = a.read_u32(n as usize);
    let bad: Vec<(usize, u32)> =
        got.iter().copied().enumerate().filter(|&(_, x)| x != rounds).take(8).collect();
    assert!(
        bad.is_empty(),
        "want {rounds}; {} wrong, first {bad:?}",
        got.iter().filter(|&&x| x != rounds).count()
    );
    // The exact count of commits at the cap is checked by `child_dispatch_cap`: other tests'
    // synchronous allocations commit every stream's open work too (H1a/H1b `drain_all_gpu`).
    assert!(s.pending_value() >= 3, "{} command buffers", s.pending_value());
}

/// Threads racing on one stream: every launch runs exactly once (the launcher's fault page and
/// flush handling under contention).
#[test]
fn concurrent_launches_on_one_stream() {
    let k = kernel("h1c_count", &[ArgKind::Ptr], false);
    let c = DeviceMem::new(4);
    c.write_u32(&[0]);
    let s = new_stream();
    let (threads, per) = (8u32, 700u32);
    let addr = c.addr();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                for _ in 0..per {
                    must(launch(&k, Dim3::x(1), Dim3::x(32), &[p(&addr)], 0, &s));
                }
            });
        }
    });
    must(s.synchronize());
    assert_eq!(c.read_u32(1)[0], threads * per);
}

#[test]
fn dynamic_threadgroup_memory() {
    let k = kernel("h1c_smem", &[ArgKind::Ptr, ArgKind::U32], false);
    let n = 4096u32;
    let out = DeviceMem::new(n as usize * 4);
    let s = new_stream();
    for tg in [64u32, 256, 1024] {
        let addr = out.addr();
        // One launch with less memory first: the length set for each launch is its own.
        must(launch(&k, Dim3::x(n / 64), Dim3::x(64), &[p(&addr), p(&n)], 64 * 4, &s));
        must(launch(&k, Dim3::x(n / tg), Dim3::x(tg), &[p(&addr), p(&n)], tg as usize * 4, &s));
        must(s.synchronize());
        let got = out.read_u32(n as usize);
        for (i, &x) in got.iter().enumerate() {
            let i = i as u32;
            let base = i / tg * tg;
            assert_eq!(x, base + (tg - 1 - (i - base)), "tg {tg} i {i}");
        }
    }
}

#[test]
fn static_plus_dynamic_threadgroup_memory_limit() {
    let k = kernel("h1c_static_tg", &[ArgKind::Ptr, ArgKind::U32], false);
    // 16 KiB, as declared; Metal's shader validation reports more (32 KiB on the M5 Max,
    // macOS 27.2), and the check uses what the PSO reports.
    let st = k.pipeline.static_threadgroup_memory_length as usize;
    assert!(st >= 16 * 1024, "{st}");
    let free = 32 * 1024 - st;
    let n = 256u32;
    let out = DeviceMem::new(n as usize * 4);
    let s = new_stream();
    let addr = out.addr();
    let e = err_of(launch(&k, Dim3::x(1), Dim3::x(256), &[p(&addr), p(&n)], free + 1, &s));
    assert!(e.contains("h1c_static_tg") && e.contains(&format!("{st} static")), "{e}");
    must(launch(&k, Dim3::x(1), Dim3::x(256), &[p(&addr), p(&n)], free / 16 * 16, &s));
    must(s.synchronize());
    let got = out.read_u32(n as usize);
    assert!(got.iter().enumerate().all(|(t, &x)| x == (t as u32 * 17) % 4096));
}

/// Buffers reached only through addresses stored in device memory: resident through the
/// allocator's residency layer, with no `useResource` (E2).
#[test]
fn pointers_held_in_device_memory() {
    let k = kernel("h1c_table", &[ArgKind::Ptr, ArgKind::Ptr, ArgKind::U32], false);
    let n = 1u32 << 18;
    let (x, y, out) = (
        DeviceMem::new(n as usize * 4),
        DeviceMem::new(n as usize * 4),
        DeviceMem::new(n as usize * 4),
    );
    let table = DeviceMem::new(16);
    let s = new_stream();
    let xs: Vec<u32> = (0..n).collect();
    let ys: Vec<u32> = (0..n).map(|i| i.wrapping_mul(7)).collect();
    let words = [x.addr(), y.addr()];
    // SAFETY: pageable sources of the right sizes, device destinations.
    unsafe {
        must(sp1_gpu_sys::metal::copy::copy_h2d(x.ptr, xs.as_ptr() as _, n as usize * 4, &s));
        must(sp1_gpu_sys::metal::copy::copy_h2d(y.ptr, ys.as_ptr() as _, n as usize * 4, &s));
        must(sp1_gpu_sys::metal::copy::copy_h2d(table.ptr, words.as_ptr() as _, 16, &s));
    }
    let (t, o) = (table.addr(), out.addr());
    must(launch(&k, Dim3::x(n / 256), Dim3::x(256), &[p(&t), p(&o), p(&n)], 0, &s));
    must(s.synchronize());
    let got = out.read_u32(n as usize);
    let bad = (0..n as usize).filter(|&i| got[i] != xs[i].wrapping_add(ys[i])).count();
    assert_eq!(bad, 0);
}

#[test]
fn kernels_without_parameters_and_empty_grids() {
    let k = kernel("h1c_noargs", &[], false);
    let s = new_stream();
    must(launch(&k, Dim3::x(4), Dim3::x(64), &[], 0, &s));
    // SAFETY: no parameters, so a null array is fine.
    must(unsafe {
        launch::launch_pipeline(
            k.desc,
            &k.pipeline,
            Dim3::x(1),
            Dim3::x(32),
            std::ptr::null(),
            0,
            &s,
        )
    });
    must(s.synchronize());
    let before = s.pending_value();
    let a = DeviceMem::new(64);
    must(add(a.addr(), 0, 1, &s)); // grid 0
    assert_eq!(s.pending_value(), before, "an empty grid opened a command buffer");
}

// ---- copies and fills --------------------------------------------------------------------------

fn pattern(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
}

/// Every copy direction, with pageable and pinned host memory, on an idle and on a busy stream,
/// at odd offsets and lengths.
#[test]
fn copies_in_every_direction() {
    let s = new_stream();
    let h = into_handle(Arc::clone(&s));
    let n = 1 << 20;
    let a = DeviceMem::new(n);
    let b = DeviceMem::new(n);
    let mut pin = PinnedMem::new(n);
    let src = pattern(n, 3);
    let before = profile::snapshot();
    // H2D from pageable memory on an idle stream: copied by the CPU.
    // SAFETY (all calls below): pointers and sizes as allocated above.
    ok(unsafe { cuda_mem_copy_host_to_device_async(a.ptr, src.as_ptr() as _, n, h) });
    let mut back = vec![0u8; n];
    ok(unsafe { cuda_mem_copy_device_to_host_async(back.as_mut_ptr() as _, a.ptr, n, h) });
    assert_eq!(back, src);
    // H2D from pageable memory on a busy stream: staged, in stream order. The source is reused at
    // once, as CUDA allows.
    must(add(a.addr(), 1024, 0, &s));
    let mut src2 = pattern(4096, 9);
    ok(unsafe {
        cuda_mem_copy_host_to_device_async(
            (a.ptr as *mut u8).add(5) as _,
            src2.as_ptr() as _,
            4091,
            h,
        )
    });
    src2.fill(0xEE);
    let mut back2 = vec![0u8; 4096];
    ok(unsafe { cuda_mem_copy_device_to_host_async(back2.as_mut_ptr() as _, a.ptr, 4096, h) });
    assert_eq!(&back2[..5], &src[..5]);
    assert_eq!(&back2[5..], &pattern(4096, 9)[..4091]);
    let mid = profile::snapshot().since(&before);
    // With SP1_METAL_DEBUG every launch waits, so the stream is idle and nothing is staged.
    let staged = if sp1_gpu_sys::metal::residency::debug_enabled() { 0 } else { 1 };
    assert!(
        mid.staged_uploads >= staged && mid.readbacks >= 2 && mid.small_readbacks >= 1,
        "{mid:?}"
    );
    // D2D at odd offsets, then D2H into pinned memory (a blit), then a stream sync.
    ok(unsafe {
        cuda_mem_copy_device_to_device_async(
            (b.ptr as *mut u8).add(3) as _,
            (a.ptr as *mut u8).add(1) as _,
            n - 7,
            h,
        )
    });
    ok(unsafe { cuda_mem_copy_device_to_host_async(pin.ptr, b.ptr, n, h) });
    ok(unsafe { cuda_stream_synchronize(h) });
    let mut want_b = vec![0u8; n];
    // SAFETY: reads b after the stream is idle.
    unsafe { std::ptr::copy_nonoverlapping(b.host(), want_b.as_mut_ptr(), n) };
    assert_eq!(&pin.bytes()[3..n - 4], &back_full(&a, n)[1..n - 6]);
    assert_eq!(pin.bytes(), &want_b[..]);
    // H2D from pinned memory (a blit) and H2H pinned→pageable and pageable→pinned.
    pin.bytes_mut().copy_from_slice(&pattern(n, 77));
    ok(unsafe { cuda_mem_copy_host_to_device_async(b.ptr, pin.ptr, n, h) });
    let mut page = vec![0u8; n];
    ok(unsafe { cuda_mem_copy_host_to_host_async(page.as_mut_ptr() as _, pin.ptr, n, h) });
    assert_eq!(page, pattern(n, 77));
    let other = pattern(n, 5);
    ok(unsafe { cuda_mem_copy_host_to_host_async(pin.ptr, other.as_ptr() as _, n, h) });
    assert_eq!(pin.bytes(), &other[..]);
    assert_eq!(back_full(&b, n), pattern(n, 77));
    // A large pageable upload on a busy stream waits and copies on the CPU.
    let big = 6 << 20;
    let c = DeviceMem::new(big);
    let bigsrc = pattern(big, 1);
    must(add(a.addr(), 1024, 0, &s));
    let w = profile::snapshot();
    ok(unsafe { cuda_mem_copy_host_to_device_async(c.ptr, bigsrc.as_ptr() as _, big, h) });
    assert!(profile::snapshot().since(&w).copy_waits >= staged);
    assert_eq!(back_full(&c, big), bigsrc);
    // SAFETY: the handle holds one count.
    drop(unsafe { Arc::from_raw(h.0 as *const Stream) });
}

fn back_full(m: &DeviceMem, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    // SAFETY: pageable memory of n bytes, device memory of at least n bytes.
    ok(unsafe { cuda_mem_copy_device_to_host(v.as_mut_ptr() as _, m.ptr, n) });
    v
}

/// Fills at any offset and length leave their neighbours alone; the synchronous variants work on
/// the default stream.
#[test]
fn fills_and_synchronous_copies() {
    let n = 4096;
    let a = DeviceMem::new(n);
    let src = pattern(n, 42);
    // SAFETY (below): pointers and sizes as allocated.
    ok(unsafe { cuda_mem_copy_host_to_device(a.ptr, src.as_ptr() as _, n) });
    for (off, len, v) in [(0usize, 4096usize, 0u8), (3, 13, 0xAB), (1001, 1, 0x11), (8, 4000, 0x5C)]
    {
        let mut want = back_full(&a, n);
        want[off..off + len].fill(v);
        ok(unsafe { cuda_mem_set((a.ptr as *mut u8).add(off) as _, v, len) });
        assert_eq!(back_full(&a, n), want, "fill {off}+{len}");
    }
    let b = DeviceMem::new(n);
    ok(unsafe { cuda_mem_copy_device_to_device(b.ptr, a.ptr, n) });
    assert_eq!(back_full(&b, n), back_full(&a, n));
}

/// A blit (fill or copy) followed by a kernel that reads its output, and a kernel followed by a
/// copy of its output, in one command buffer: ordered (H1b's encoder fence; the heap-mode
/// hand-off of H1e, run this binary with `SP1_METAL_RESIDENCY=heap` too).
#[test]
fn blits_and_kernels_are_ordered() {
    let n = 1u32 << 20;
    let bytes = n as usize * 4;
    let (a, b) = (DeviceMem::new(bytes), DeviceMem::new(bytes));
    let s = new_stream();
    let h = into_handle(Arc::clone(&s));
    for round in 0..10u32 {
        let v = (round % 200) as u8 + 1;
        // SAFETY (below): device memory of `bytes` bytes.
        ok(unsafe { cuda_mem_set_async(a.ptr, v, bytes, h) });
        must(add(a.addr(), n, round, &s));
        ok(unsafe { cuda_mem_copy_device_to_device_async(b.ptr, a.ptr, bytes, h) });
        must(add(b.addr(), n, 1, &s));
        ok(unsafe { cuda_stream_synchronize(h) });
        let want = u32::from_ne_bytes([v; 4]).wrapping_add(round + 1);
        let got = b.read_u32(n as usize);
        assert_eq!(got.iter().filter(|&&x| x != want).count(), 0, "round {round}");
    }
    // SAFETY: the handle holds one count.
    drop(unsafe { Arc::from_raw(h.0 as *const Stream) });
}

#[test]
fn copy_errors_name_the_pointer() {
    let s = new_stream();
    let a = DeviceMem::new(256);
    // The allocator rounds to a size class; copies may use the whole of it, not more.
    let cap =
        sp1_gpu_sys::metal::addr::resolve_device(a.addr()).unwrap().remaining_capacity() as usize;
    let mut host = vec![0u8; cap + 1];
    // SAFETY (below): the calls must fail before touching memory.
    unsafe {
        let e =
            err_of(sp1_gpu_sys::metal::copy::copy_d2h(host.as_mut_ptr() as _, a.ptr, cap + 1, &s));
        assert!(e.contains("run past the end"), "{e}");
        let e = err_of(sp1_gpu_sys::metal::copy::copy_d2h(
            host.as_mut_ptr() as _,
            0xdead_0000usize as *const c_void,
            4,
            &s,
        ));
        assert!(e.contains("0xdead0000") && e.contains("not device memory"), "{e}");
        let e = err_of(sp1_gpu_sys::metal::copy::fill(host.as_mut_ptr() as _, 0, 4, &s));
        assert!(e.contains("memset destination"), "{e}");
        let e = err_of(sp1_gpu_sys::metal::copy::copy_d2d(
            a.ptr,
            (a.ptr as *mut u8).add(cap - 100) as _,
            101,
            &s,
        ));
        assert!(e.contains("device-to-device copy source"), "{e}");
        // Zero bytes is nothing, even with bad pointers.
        must(sp1_gpu_sys::metal::copy::copy_d2d(std::ptr::null(), std::ptr::null(), 0, &s));
    }
}

#[test]
fn device_synchronize_waits_for_every_stream() {
    let n = 1u32 << 16;
    let mems: Vec<DeviceMem> = (0..4).map(|_| DeviceMem::new(n as usize * 4)).collect();
    let streams: Vec<Arc<Stream>> = (0..4).map(|_| new_stream()).collect();
    for (m, s) in mems.iter().zip(&streams) {
        m.write_u32(&vec![0; n as usize]);
        for _ in 0..20 {
            must(add(m.addr(), n, 1, s));
        }
        must(s.flush().map(|_| ()));
    }
    // SAFETY: no arguments.
    ok(unsafe { cuda_device_synchronize() });
    for m in &mems {
        assert!(m.read_u32(n as usize).iter().all(|&x| x == 20));
    }
}

unsafe extern "C" fn noop_callback(_: *mut c_void) {}

#[test]
fn profile_counts_host_callbacks_and_waits() {
    let s = new_stream();
    let h = into_handle(Arc::clone(&s));
    let n = 1u32 << 20;
    let a = DeviceMem::new(n as usize * 4);
    let before = profile::snapshot();
    // A kernel first, so that the synchronize below certainly blocks.
    must(add(a.addr(), n, 1, &s));
    // SAFETY: a live handle and a callback that does nothing.
    ok(unsafe { cuda_launch_host_function(h, Some(noop_callback), std::ptr::null()) });
    ok(unsafe { cuda_stream_synchronize(h) });
    let d = profile::snapshot().since(&before);
    assert!(d.host_callbacks >= 1 && d.stream_sync_waits >= 1 && d.host_waits >= 1, "{d:?}");
    assert!(profile::report().contains("host_callbacks="));
    // SAFETY: the handle holds one count.
    drop(unsafe { Arc::from_raw(h.0 as *const Stream) });
}

// ---- scenarios in a process of their own ---------------------------------------------------------

const FAULT_ARGS: &[ArgKind] = &[ArgKind::Ptr, ArgKind::U32, ArgKind::U32];

fn fault_launch(
    k: &Kernel,
    a: &DeviceMem,
    n: u32,
    bad: u32,
    s: &Arc<Stream>,
) -> Result<(), sp1_gpu_sys::runtime::CudaRustError> {
    let addr = a.addr();
    launch(k, Dim3::x(n.div_ceil(256)), Dim3::x(256), &[p(&addr), p(&n), p(&bad)], 0, s)
}

/// A kernel that raises its fault word fails the request with its name: at the stream's
/// synchronize, at a device synchronize, and at a copy that waits; a launch without a fault does
/// not (positive and negative control).
#[test]
fn fault_word_fails_the_request() {
    // WH1: once with the batched commit (one command buffer) and once with eager commit (the
    // default on the M5 Max), where the launch index counts across the eagerly committed command
    // buffers since the sync, so it is the same.
    for eager in ["0", "1"] {
        let (okay, out) = run_child("child_fault_word", &[("SP1_METAL_EAGER_COMMIT", eager)]);
        assert!(okay, "eager {eager}, child failed:\n{out}");
    }
}

/// WH1: the `launch N` index of a fault message.
fn fault_launch_index(message: &str) -> u32 {
    let rest = message.split("(launch ").nth(1).unwrap_or_else(|| panic!("no index: {message}"));
    rest.split(' ').next().unwrap().parse().unwrap_or_else(|_| panic!("no index: {message}"))
}

#[test]
#[ignore = "child process of fault_word_fails_the_request"]
fn child_fault_word() {
    assert!(is_child());
    let k = kernel("h1c_fault", FAULT_ARGS, false);
    let n = 4096u32;
    let a = DeviceMem::new(n as usize * 4);
    let s = new_stream();
    let h = into_handle(Arc::clone(&s));
    // No fault (bad >= n): 30 launches, a sync, no error.
    for _ in 0..30 {
        must(fault_launch(&k, &a, n, n, &s));
    }
    ok(unsafe { cuda_stream_synchronize(h) });
    assert!(device_error().is_none());
    // A fault in the 7th of 12 launches: the stream sync fails, naming the kernel and the bit.
    for i in 0..12 {
        must(fault_launch(&k, &a, n, if i == 6 { 5 } else { n }, &s));
    }
    let e = message_of(unsafe { cuda_stream_synchronize(h) }).unwrap();
    assert!(e.contains("h1c_fault") && e.contains("index clamped"), "{e}");
    // The 7th launch since the sync: index 6, in one batched command buffer or (WH1, eager
    // commit) counted across the eagerly committed ones since the sync; the first launch after
    // the sync finds the stream idle, so with eager commit the fault's command buffer is a later
    // one and the message says so.
    assert_eq!(fault_launch_index(&e), 6, "{e}");
    assert_eq!(
        e.contains("since the stream's last batched commit"),
        sp1_gpu_sys::metal::stream::eager_commit(),
        "{e}"
    );
    // Sticky: other calls fail too.
    assert!(device_error().is_some());
    clear_device_error();
    // At a device synchronize, from another stream.
    let s2 = new_stream();
    must(fault_launch(&k, &a, n, 0, &s2));
    let e = message_of(unsafe { cuda_device_synchronize() }).unwrap();
    assert!(e.contains("h1c_fault"), "{e}");
    clear_device_error();
    // At a readback into pageable memory.
    must(fault_launch(&k, &a, n, 1, &s2));
    let mut v = vec![0u32; 4];
    let e =
        err_of(unsafe { sp1_gpu_sys::metal::copy::copy_d2h(v.as_mut_ptr() as _, a.ptr, 16, &s2) });
    assert!(e.contains("h1c_fault"), "{e}");
    clear_device_error();
    // At a readback that finds the stream idle already: the GPU has signaled the faulting
    // command buffer, whose status may still lag; the readback must not return its data.
    for trial in 0..100 {
        must(fault_launch(&k, &a, n, 2, &s2));
        let Ok(value) = s2.flush() else { panic!("flush failed") };
        while s2.completed_value() < value {
            std::hint::spin_loop();
        }
        let e = err_of(unsafe {
            sp1_gpu_sys::metal::copy::copy_d2h(v.as_mut_ptr() as _, a.ptr, 16, &s2)
        });
        assert!(e.contains("h1c_fault"), "trial {trial}: {e}");
        clear_device_error();
    }
    // At an event synchronize.
    let ev = sp1_gpu_sys::metal::event::Event::new(false);
    must(fault_launch(&k, &a, n, 3, &s2));
    must(ev.record(&s2));
    let e = err_of(ev.synchronize());
    assert!(e.contains("h1c_fault"), "{e}");
    clear_device_error();
    // The pages are returned once checked.
    // SAFETY: no arguments.
    ok(unsafe { cuda_device_synchronize() });
    assert_eq!(launch::pending_fault_pages(), 0);
    // SAFETY: the handle holds one count.
    drop(unsafe { Arc::from_raw(h.0 as *const Stream) });
}

/// `SP1_METAL_DEBUG=1`: the packed pointers are checked (an unresolved one is refused, naming the
/// kernel and the argument), and a fault is returned by the failing launch itself.
#[test]
fn debug_mode_checks_pointers_and_faults() {
    let (okay, out) = run_child("child_debug_mode", &[("SP1_METAL_DEBUG", "1")]);
    assert!(okay, "child failed:\n{out}");
}

#[test]
#[ignore = "child process of debug_mode_checks_pointers_and_faults"]
fn child_debug_mode() {
    assert!(is_child());
    let s = new_stream();
    let n = 1024u32;
    let a = DeviceMem::new(n as usize * 4);
    a.write_u32(&vec![0; n as usize]);
    let e = err_of(add(0xdead_0000, n, 1, &s));
    assert!(
        e.contains("h1c_add")
            && e.contains("argument 0")
            && e.contains("not in any allocated region"),
        "{e}"
    );
    // A pointer into freed memory.
    let freed = DeviceMem::new(64);
    let gone = freed.addr();
    drop(freed);
    let e = err_of(add(gone, 16, 1, &s));
    assert!(e.contains("argument 0"), "{e}");
    must(add(a.addr(), n, 3, &s));
    // The launch waited: the result is there without a sync.
    assert!(a.read_u32(n as usize).iter().all(|&x| x == 3));
    let k = kernel("h1c_fault", FAULT_ARGS, false);
    must(fault_launch(&k, &a, n, n, &s));
    let e = err_of(fault_launch(&k, &a, n, 9, &s));
    assert!(e.contains("h1c_fault") && e.contains("launch 0"), "{e}");
}

/// `SP1_METAL_DISPATCHES_PER_CB` sets the dispatch cap.
#[test]
fn dispatch_cap_from_the_environment() {
    // WH1: eager commit off, so that only the cap commits (the exact counts), and on (the M5
    // Max default), where a command buffer may also be committed early but never holds more than
    // the cap.
    for eager in ["0", "1"] {
        let (okay, out) = run_child(
            "child_dispatch_cap",
            &[("SP1_METAL_DISPATCHES_PER_CB", "4"), ("SP1_METAL_EAGER_COMMIT", eager)],
        );
        assert!(okay, "eager {eager}, child failed:\n{out}");
    }
}

/// WH1: `SP1_METAL_EAGER_COMMIT=1` commits a launch's command buffer at once when the stream has
/// no work running (the GPU starts while the host encodes the rest), and batches the launches
/// encoded while that work runs; `0` keeps every launch open until a sync, as before. The results
/// are the same either way.
#[test]
fn eager_commit_commits_on_an_idle_stream_only() {
    let (okay, out) = run_child("child_eager_commit", &[("SP1_METAL_EAGER_COMMIT", "1")]);
    assert!(okay, "eager on, child failed:\n{out}");
    let (okay, out) = run_child("child_eager_commit", &[("SP1_METAL_EAGER_COMMIT", "0")]);
    assert!(okay, "eager off, child failed:\n{out}");
}

#[test]
#[ignore = "child process of eager_commit_commits_on_an_idle_stream_only"]
fn child_eager_commit() {
    assert!(is_child());
    let on = std::env::var("SP1_METAL_EAGER_COMMIT").unwrap() == "1";
    assert_eq!(sp1_gpu_sys::metal::stream::eager_commit(), on);
    let s = new_stream();
    let n = 1 << 16;
    let a = DeviceMem::new(n * 4);
    a.write_u32(&vec![0; n]);
    let before = profile::snapshot();
    // An idle stream: the first launch is committed by itself when eager commit is on.
    must(add(a.addr(), n as u32, 1, &s));
    if on {
        assert_eq!(s.pending_value(), 1, "the first launch was not committed");
        let start = Instant::now();
        while s.completed_value() < 1 {
            assert!(start.elapsed().as_secs() < 10, "the eager command buffer did not complete");
            std::thread::yield_now();
        }
    } else {
        // Still open: committing it now makes it the first command buffer.
        assert_eq!(s.pending_value(), 1);
        assert_eq!(s.completed_value(), 0);
    }
    // More launches, then one sync: every launch ran once, in order.
    for _ in 0..63 {
        must(add(a.addr(), n as u32, 1, &s));
    }
    must(s.synchronize());
    assert!(a.read_u32(n).iter().all(|&x| x == 64));
    let d = profile::snapshot().since(&before);
    assert_eq!(d.launches, 64);
    if on {
        // At least the first launch; at most one per launch (each commits only on an idle stream).
        assert!((1..=64).contains(&d.eager_flushes), "{d:?}");
    } else {
        assert_eq!(d.eager_flushes, 0, "{d:?}");
    }
}

/// WH1: the eager-commit choice for each `SP1_METAL_EAGER_COMMIT` value and device name.
#[test]
fn eager_commit_selection() {
    use sp1_gpu_sys::metal::stream::{select_eager_commit, EAGER_COMMIT_VERIFIED_CHIPS};
    assert_eq!(EAGER_COMMIT_VERIFIED_CHIPS, &["Apple M5 Max"]);
    for unset in [None, Some(""), Some("auto"), Some(" auto ")] {
        assert_eq!(select_eager_commit(unset, "Apple M5 Max"), Ok(true));
        for other in ["Apple M5", "Apple M5 Pro", "Apple M1", "Apple M4 Max", ""] {
            assert_eq!(select_eager_commit(unset, other), Ok(false), "{other}");
        }
    }
    assert_eq!(select_eager_commit(Some("1"), "Apple M1"), Ok(true));
    assert_eq!(select_eager_commit(Some("0"), "Apple M5 Max"), Ok(false));
    for bad in ["true", "2", "on"] {
        let e = select_eager_commit(Some(bad), "Apple M5 Max").unwrap_err();
        assert!(e.contains("SP1_METAL_EAGER_COMMIT") && e.contains(bad), "{e}");
    }
}

#[test]
#[ignore = "child process of dispatch_cap_from_the_environment"]
fn child_dispatch_cap() {
    assert!(is_child());
    assert_eq!(dispatches_per_command_buffer(), 4);
    if sp1_gpu_sys::metal::stream::eager_commit() {
        return child_dispatch_cap_eager();
    }
    let s = new_stream();
    let a = DeviceMem::new(256 * 4);
    a.write_u32(&[0; 256]);
    for _ in 0..8 {
        must(add(a.addr(), 256, 1, &s));
    }
    // Committed as soon as each command buffer is full, not at the next launch: both complete
    // with no flush or sync.
    let start = Instant::now();
    while s.completed_value() < 2 {
        assert!(start.elapsed().as_secs() < 10, "the full command buffers were not committed");
        std::thread::yield_now();
    }
    for _ in 0..2 {
        must(add(a.addr(), 256, 1, &s));
    }
    // 10 dispatches with a cap of 4: committed after 4 and 8, two left open.
    assert_eq!(s.pending_value(), 3);
    assert_eq!(profile::snapshot().full_flushes, 2);
    must(s.synchronize());
    assert!(a.read_u32(256).iter().all(|&x| x == 10));
}

/// WH1: the dispatch cap with eager commit on. Which launches commit early depends on when the
/// GPU finishes, so the checks are the invariants: every launch runs once, in order; the open
/// command buffer is committed by the cap or by an idle stream, never left behind (all complete
/// with no sync once the last launch fills or finds the stream idle); and no command buffer holds
/// more than the cap (at least ceil(launches / cap) of them).
fn child_dispatch_cap_eager() {
    let s = new_stream();
    let a = DeviceMem::new(256 * 4);
    a.write_u32(&[0; 256]);
    let before = profile::snapshot();
    for _ in 0..10 {
        must(add(a.addr(), 256, 1, &s));
    }
    let d = profile::snapshot().since(&before);
    assert_eq!(d.launches, 10, "{d:?}");
    assert!(d.eager_flushes >= 1, "the first launch on an idle stream was not committed: {d:?}");
    assert!(s.pending_value() >= 3, "a command buffer above the cap: {}", s.pending_value());
    assert!(d.full_flushes + d.eager_flushes <= s.pending_value(), "{d:?}");
    must(s.synchronize());
    assert!(a.read_u32(256).iter().all(|&x| x == 10));
}

/// `SP1_METAL_PROFILE`'s host waits are exact: one blocking wait counts once (however many
/// layers wait inside it), with the time of that one interval, and a wait that does not block
/// (an idle stream) does not count. In a process of its own: the counters are process-wide.
#[test]
fn host_wait_counts_are_exact() {
    let (okay, out) = run_child("child_exact_wait_counts", &[("SP1_METAL_PROFILE", "1")]);
    assert!(okay, "child failed:\n{out}");
    // The report is registered by the first counted event and written at exit.
    assert!(out.contains("sp1-gpu (Metal) profile, stage \"readback\""), "{out}");
}

/// Long enough that the stream is busy when the host reaches its wait: 8 passes over 16 MiB.
fn busy(a: &DeviceMem, s: &Arc<Stream>) {
    let n = (a.bytes / 4) as u32;
    for _ in 0..8 {
        must(add(a.addr(), n, 1, s));
    }
}

#[test]
#[ignore = "child process of host_wait_counts_are_exact"]
fn child_exact_wait_counts() {
    use sp1_gpu_sys::metal::event::Event;
    assert!(is_child());
    let a = DeviceMem::new(16 << 20);
    a.write_u32(&vec![0; 4 << 20]);
    let mut v = vec![0u32; 1024];
    let s = new_stream();
    let h = into_handle(Arc::clone(&s));
    let delta = |f: &mut dyn FnMut()| {
        let w = profile::snapshot();
        let t = Instant::now();
        f();
        let wall = t.elapsed().as_nanos() as u64;
        let d = profile::snapshot().since(&w);
        assert!(d.host_wait_nanos <= wall, "wait time {} > wall {wall}: {d:?}", d.host_wait_nanos);
        d
    };

    // One readback into pageable memory on a busy stream: one wait, of kind copy.
    profile::set_stage("readback");
    busy(&a, &s);
    let d = delta(&mut || {
        ok(unsafe { cuda_mem_copy_device_to_host_async(v.as_mut_ptr() as _, a.ptr, 4096, h) })
    });
    assert_eq!(
        (d.host_waits, d.copy_waits, d.stream_sync_waits, d.readbacks),
        (1, 1, 0, 1),
        "{d:?}"
    );
    assert!(d.host_wait_nanos > 0, "{d:?}");
    // The same readback on the now idle stream: no wait, still a readback.
    let d = delta(&mut || {
        ok(unsafe { cuda_mem_copy_device_to_host_async(v.as_mut_ptr() as _, a.ptr, 4096, h) })
    });
    assert_eq!((d.host_waits, d.host_wait_nanos, d.readbacks), (0, 0, 1), "{d:?}");

    // A synchronous readback with the default stream busy: one wait (its copy waits, the
    // synchronize after it finds the stream idle; the whole call is one wait).
    profile::set_stage("sync copy");
    busy(&a, Stream::default_stream());
    let d = delta(&mut || {
        ok(unsafe { cuda_mem_copy_device_to_host(v.as_mut_ptr() as _, a.ptr, 4096) })
    });
    assert_eq!((d.host_waits, d.copy_waits, d.stream_sync_waits), (1, 1, 0), "{d:?}");
    // A synchronous memset (a blit, then the stream's synchronize): one wait.
    let d = delta(&mut || ok(unsafe { cuda_mem_set(a.ptr, 0, 64) }));
    assert_eq!((d.host_waits, d.copy_waits), (1, 1), "{d:?}");

    // Synchronizes of an idle stream are not waits.
    profile::set_stage("idle");
    let d = delta(&mut || {
        for _ in 0..100 {
            ok(unsafe { cuda_stream_synchronize(h) });
        }
    });
    assert_eq!((d.host_waits, d.host_wait_nanos), (0, 0), "{d:?}");
    // A synchronize of a busy one is one.
    busy(&a, &s);
    let d = delta(&mut || ok(unsafe { cuda_stream_synchronize(h) }));
    assert_eq!((d.host_waits, d.stream_sync_waits), (1, 1), "{d:?}");

    // A device synchronize with 4 busy streams of 10: one wait, of kind device.
    profile::set_stage("device");
    let mems: Vec<DeviceMem> = (0..4).map(|_| DeviceMem::new(4 << 20)).collect();
    let streams: Vec<Arc<Stream>> = (0..10).map(|_| new_stream()).collect();
    ok(unsafe { cuda_device_synchronize() });
    for (m, st) in mems.iter().zip(&streams) {
        busy(m, st);
    }
    let d = delta(&mut || ok(unsafe { cuda_device_synchronize() }));
    assert_eq!((d.host_waits, d.device_sync_waits, d.stream_sync_waits), (1, 1, 0), "{d:?}");
    // ... and with every stream idle, none.
    let d = delta(&mut || ok(unsafe { cuda_device_synchronize() }));
    assert_eq!(d.host_waits, 0, "{d:?}");

    // An event synchronize on busy work is one wait of kind event; on done work none.
    profile::set_stage("event");
    let e = Event::new(false);
    busy(&a, &s);
    must(e.record(&s));
    let d = delta(&mut || must(e.synchronize()));
    assert_eq!((d.host_waits, d.event_sync_waits), (1, 1), "{d:?}");
    let d = delta(&mut || must(e.synchronize()));
    assert_eq!(d.host_waits, 0, "{d:?}");

    // A synchronous allocation that drains a busy stream is one wait of kind alloc (H1a's
    // synchronize_all); whether a given cuda_malloc drains depends on the allocator's state,
    // so only the kind of any wait it makes is checked.
    profile::set_stage("alloc");
    busy(&a, &s);
    let d = delta(&mut || drop(DeviceMem::new(1 << 20)));
    assert_eq!(d.host_waits, d.alloc_waits, "{d:?}");
    must(s.synchronize());

    // The per-stage table has the waits of each stage, and the staged uploads, fills and
    // launches too.
    let stages = profile::stage_report();
    let get = |name: &str| stages.iter().find(|(k, _)| k == name).map(|(_, c)| *c).unwrap();
    assert_eq!(get("readback").host_waits, 1);
    assert_eq!(get("readback").launches, 8);
    assert_eq!(get("sync copy").fills, 1);
    assert_eq!(get("device").device_sync_waits, 1);
    assert_eq!(get("event").event_sync_waits, 1);
    // SAFETY: the handle holds one count.
    drop(unsafe { Arc::from_raw(h.0 as *const Stream) });
}

/// Staged uploads into one uncommitted command buffer commit it once they reach
/// `STAGING_FLUSH_BYTES`, and the data arrive in order.
#[test]
fn staged_uploads_commit_at_the_byte_cap() {
    let (okay, out) = run_child("child_staging_flush", &[]);
    assert!(okay, "child failed:\n{out}");
}

#[test]
#[ignore = "child process of staged_uploads_commit_at_the_byte_cap"]
fn child_staging_flush() {
    use sp1_gpu_sys::metal::copy::{STAGING_FLUSH_BYTES, STAGING_MAX_BYTES};
    assert!(is_child());
    let chunk = STAGING_MAX_BYTES as usize;
    let per_cb = (STAGING_FLUSH_BYTES / STAGING_MAX_BYTES) as usize;
    let a = DeviceMem::new(16 << 20);
    let dst = DeviceMem::new(chunk);
    let s = new_stream();
    let h = into_handle(Arc::clone(&s));
    busy(&a, &s);
    let open = s.pending_value();
    let w = profile::snapshot();
    for i in 0..per_cb {
        if i > 0 {
            // Not committed yet, so the GPU cannot have signaled it.
            assert!(s.completed_value() < open, "committed before the cap, at upload {i}");
        }
        let src = pattern(chunk, i as u8);
        ok(unsafe { cuda_mem_copy_host_to_device_async(dst.ptr, src.as_ptr() as _, chunk, h) });
    }
    let d = profile::snapshot().since(&w);
    assert_eq!(d.staged_uploads, per_cb as u64, "{d:?}");
    // The upload that reached the cap committed the command buffer: it completes with no flush
    // or sync.
    let start = Instant::now();
    while s.completed_value() < open {
        assert!(start.elapsed().as_secs() < 10, "the staged command buffer was not committed");
        std::thread::yield_now();
    }
    let src = pattern(chunk, 200);
    ok(unsafe { cuda_mem_copy_host_to_device_async(dst.ptr, src.as_ptr() as _, chunk, h) });
    ok(unsafe { cuda_stream_synchronize(h) });
    // SAFETY: shared memory of `chunk` bytes, read after the sync.
    let got = unsafe { std::slice::from_raw_parts(dst.host(), chunk) };
    assert!(got == &src[..], "the last upload must win");
    // SAFETY: the handle holds one count.
    drop(unsafe { Arc::from_raw(h.0 as *const Stream) });
}

/// With a dispatch cap of 1, threads racing on one stream fill each command buffer between
/// another thread's flush and its retry: every launch must still succeed and run once.
#[test]
fn launches_under_contention_with_a_tiny_cap() {
    let (okay, out) = run_child("child_tiny_cap", &[("SP1_METAL_DISPATCHES_PER_CB", "1")]);
    assert!(okay, "child failed:\n{out}");
}

#[test]
#[ignore = "child process of launches_under_contention_with_a_tiny_cap"]
fn child_tiny_cap() {
    assert!(is_child());
    assert_eq!(dispatches_per_command_buffer(), 1);
    let k = kernel("h1c_count", &[ArgKind::Ptr], false);
    let c = DeviceMem::new(4);
    c.write_u32(&[0]);
    let s = new_stream();
    let (threads, per) = (8u32, 400u32);
    let addr = c.addr();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                for _ in 0..per {
                    must(launch(&k, Dim3::x(1), Dim3::x(32), &[p(&addr)], 0, &s));
                }
            });
        }
    });
    must(s.synchronize());
    assert_eq!(c.read_u32(1)[0], threads * per);
}

/// A getter whose kernel is not ported aborts the process, naming the kernel (PLAN 3.2).
#[test]
fn unported_getter_aborts_with_its_name() {
    let (okay, out) = run_child("child_unported_getter", &[]);
    assert!(!okay, "the child succeeded:\n{out}");
    assert!(
        out.contains("mle_fix_last_variable_koala_bear_base_base_constant_padding")
            && out.contains("not ported"),
        "{out}"
    );
}

#[test]
#[ignore = "child process of unported_getter_aborts_with_its_name"]
fn child_unported_getter() {
    assert!(is_child());
    // SAFETY: a getter; the launch aborts before reading any argument.
    unsafe {
        // Declared in Rust with no CUDA definition, so it stays unported (K1 note).
        let k = sp1_gpu_sys::kernels::mle_fix_last_variable_koala_bear_base_base_constant_padding();
        sp1_gpu_sys::runtime::cuda_launch_kernel(
            k,
            Dim3::x(1),
            Dim3::x(32),
            std::ptr::null_mut(),
            0,
            CudaStreamHandle(std::ptr::null_mut()),
        );
    }
}

// ---- measurements --------------------------------------------------------------------------------

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// The H1c note's numbers: host cost of encoding a launch, a staged upload, a readback round trip
/// and a sync with nothing to do. Release build, quiet machine, `gpu-run`.
#[test]
#[ignore = "measurement; run with --ignored --nocapture --test-threads=1"]
fn measure_launch_and_copy_costs() {
    let s = new_stream();
    let n = 64u32;
    let a = DeviceMem::new(1 << 20);
    a.write_u32(&vec![0; 1 << 18]);
    for _ in 0..2000 {
        must(add(a.addr(), n, 1, &s));
    }
    must(s.synchronize());
    let mut encode = Vec::new();
    let mut total = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        for _ in 0..10_000 {
            must(add(a.addr(), n, 1, &s));
        }
        let e = t.elapsed().as_secs_f64();
        must(s.synchronize());
        encode.push(e / 10_000.0 * 1e6);
        total.push(t.elapsed().as_secs_f64() / 10_000.0 * 1e6);
    }
    println!(
        "launch encode: median {:.3} us per launch (min {:.3}, max {:.3}); \
         with GPU and sync {:.3} us per launch",
        median(encode.clone()),
        encode.iter().cloned().fold(f64::MAX, f64::min),
        encode.iter().cloned().fold(0.0, f64::max),
        median(total)
    );
    let h = into_handle(Arc::clone(&s));
    for bytes in [64usize, 4096, 65536, 1 << 20] {
        let src = pattern(bytes, 1);
        let mut staged = Vec::new();
        let mut readback = Vec::new();
        let mut out = vec![0u8; bytes];
        for _ in 0..200 {
            must(add(a.addr(), 1, 1, &s)); // keep the stream busy so uploads are staged
            let t = Instant::now();
            ok(unsafe { cuda_mem_copy_host_to_device_async(a.ptr, src.as_ptr() as _, bytes, h) });
            staged.push(t.elapsed().as_secs_f64() * 1e6);
            let t = Instant::now();
            ok(unsafe {
                cuda_mem_copy_device_to_host_async(out.as_mut_ptr() as _, a.ptr, bytes, h)
            });
            readback.push(t.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "{bytes} B: staged upload {:.2} us median; readback after one launch {:.1} us median",
            median(staged),
            median(readback)
        );
    }
    let mut idle = Vec::new();
    for _ in 0..1000 {
        let t = Instant::now();
        ok(unsafe { cuda_stream_synchronize(h) });
        idle.push(t.elapsed().as_secs_f64() * 1e6);
    }
    println!("idle stream synchronize: {:.2} us median", median(idle));
    // SAFETY: the handle holds one count.
    drop(unsafe { Arc::from_raw(h.0 as *const Stream) });
}
