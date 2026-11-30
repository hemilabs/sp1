//! O1 (docs/metal-port/PLAN.md Wave 6): the per-kernel GPU time profile
//! (`SP1_GPU_KERNEL_PROFILE`) and the CPU/GPU timeline (`SP1_METAL_TIMELINE`).
//!
//! Each scenario runs in a child process of its own (the switches are read once per process):
//! - both on: every launch is in the kernel profile with its thread count; the profile's GPU time
//!   is no larger than the command buffers' GPU time; every command buffer's GPU interval lies
//!   between its commit and the end of the host wait that waited for it; every dispatch's
//!   interval (GPU timestamps converted to the host clock) lies inside its command buffer's; the
//!   stage, mark and wait events are there; the outputs are byte-equal to the profile-off run;
//! - both off: the same results, nothing recorded, nothing written;
//! - in both: an oversize launch is still refused, and a pinned readback (a blit) matches the buffer.
//!
//! Run under `gpu-run --light` (a few MiB).
#![cfg(all(target_os = "macos", metal_backend))]

mod metal_launch_common;

use std::ffi::c_void;
use std::process::Command;
use std::sync::Arc;

use metal_launch_common::*;
use sp1_gpu_sys::metal::launch::profile;
use sp1_gpu_sys::metal::stream::{into_handle, Stream, StreamConfig};
use sp1_gpu_sys::metal::timeline;
use sp1_gpu_sys::runtime::{cuda_mem_copy_device_to_host_async, Dim3};

fn is_child() -> bool {
    std::env::var("O1_CHILD").is_ok_and(|v| v == "1")
}

fn run_child(name: &str, env: &[(&str, &str)]) -> (bool, String) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1"]);
    cmd.env("O1_CHILD", "1");
    for k in [
        "SP1_METAL_DEBUG",
        "SP1_METAL_PROFILE",
        "SP1_METAL_DISPATCHES_PER_CB",
        timeline::KERNEL_PROFILE_ENV,
        timeline::TIMELINE_ENV,
    ] {
        cmd.env_remove(k);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run the child test");
    let text =
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

const N: u32 = 1 << 20;
const LAUNCHES: u32 = 300;

/// Runs the workload: `LAUNCHES` adds of 1 on `N` words, in two synchronized halves; returns the
/// words.
fn workload() -> Vec<u32> {
    let s = Stream::new(StreamConfig::default());
    let a = DeviceMem::new((N * 4) as usize);
    a.write_u32(&vec![7; N as usize]);
    profile::set_stage("o1-first-half");
    for _ in 0..LAUNCHES / 2 {
        must(add(a.addr(), N, 1, &s));
    }
    must(s.synchronize());
    timeline::mark("o1 half");
    profile::set_stage("o1-second-half");
    for _ in 0..LAUNCHES / 2 {
        must(add(a.addr(), N, 1, &s));
    }
    // An oversize block is still refused, and nothing is encoded for it.
    let (addr, n, v) = (a.addr(), N, 1u32);
    let args = [p(&addr), p(&n), p(&v)];
    let e = err_of(launch(add_kernel(), Dim3::x(1), Dim3::x(4096), &args, 0, &s));
    assert!(e.contains("h1c_add"), "{e}");
    // The words come back through pinned memory (a blit in the profiled stream).
    let mut out = PinnedMem::new((N * 4) as usize);
    out.bytes_mut().fill(0xFF);
    let h = into_handle(Arc::clone(&s));
    // SAFETY: device and pinned buffers of N words, live until the synchronize below.
    ok(unsafe {
        cuda_mem_copy_device_to_host_async(out.ptr, a.ptr as *const c_void, out.bytes, h)
    });
    must(s.synchronize());
    let words: Vec<u32> =
        out.bytes().as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    assert_eq!(words, a.read_u32(N as usize), "the pinned readback differs from the buffer");
    words
}

fn p<T>(v: &T) -> *const c_void {
    v as *const T as *const c_void
}

fn fields(line: &str) -> Vec<&str> {
    line.split('\t').collect()
}

#[test]
#[ignore = "child process of the_profile_and_timeline_record_what_ran"]
fn child_profile_on() {
    assert!(is_child());
    assert!(timeline::kernel_profile_enabled() && timeline::timeline_enabled());
    let words = workload();
    assert!(words.iter().all(|&w| w == 7 + LAUNCHES), "the profile changed the results");

    // The kernel profile.
    let rows = timeline::kernel_rows();
    let (_, ns, count, threads) =
        *rows.iter().find(|r| r.0 == "h1c_add").unwrap_or_else(|| panic!("no row: {rows:?}"));
    assert_eq!(count, u64::from(LAUNCHES), "{rows:?}");
    assert_eq!(threads, u64::from(LAUNCHES) * u64::from(N.div_ceil(256) * 256));
    assert!(ns > 0);

    // The timeline.
    let text = timeline::pending_timeline_text();
    let cbs: Vec<(u64, u64, u64)> = text
        .lines()
        .filter(|l| l.starts_with("C\t"))
        .map(|l| {
            let f = fields(l);
            (f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap())
        })
        .collect();
    let waits: Vec<(u64, u64)> = text
        .lines()
        .filter(|l| l.starts_with("W\t"))
        .map(|l| {
            let f = fields(l);
            (f[3].parse().unwrap(), f[4].parse().unwrap())
        })
        .collect();
    let disp: Vec<(u64, u64)> = text
        .lines()
        .filter(|l| l.starts_with("D\t") && l.contains("\th1c_add"))
        .map(|l| {
            let f = fields(l);
            (f[1].parse().unwrap(), f[2].parse().unwrap())
        })
        .collect();
    assert!(!cbs.is_empty() && !waits.is_empty(), "{text}");
    assert_eq!(disp.len(), LAUNCHES as usize);
    let last_wait_end = waits.iter().map(|w| w.1).max().unwrap();
    for &(commit, start, end) in &cbs {
        assert!(commit <= start + 1_000 && start <= end, "C {commit} {start} {end}");
        assert!(end <= last_wait_end, "C end {end} after the last wait {last_wait_end}");
    }
    // Every dispatch inside a command buffer's GPU interval (50 us slack for the clock fit).
    let slack = 50_000;
    let inside = disp
        .iter()
        .filter(|&&(a, b)| cbs.iter().any(|&(_, s, e)| a + slack >= s && b <= e + slack))
        .count();
    assert_eq!(inside, disp.len(), "dispatches outside their command buffers");
    let busy: u64 = cbs.iter().map(|c| c.2 - c.1).sum();
    assert!(ns <= busy + busy / 20, "kernel time {ns} > command buffer time {busy}");
    for needle in ["S\t", "\to1-first-half", "\to1-second-half", "M\t", "\to1 half", "A\t"] {
        assert!(text.contains(needle), "{needle:?} missing from the timeline");
    }
    // Each wait is labelled with its stage.
    assert!(text.lines().any(|l| l.starts_with("W\t") && l.ends_with("\to1-second-half\t0")));
    println!(
        "o1-probe: {} command buffers, {} waits, {} dispatches, kernel {:.3} ms, cb busy {:.3} ms",
        cbs.len(),
        waits.len(),
        disp.len(),
        ns as f64 / 1e6,
        busy as f64 / 1e6
    );
    // A stream destroyed with work in flight: its wait (uncounted by SP1_METAL_PROFILE) is on the
    // timeline.
    let s = Stream::new(StreamConfig::default());
    let a = DeviceMem::new((N * 4) as usize);
    for _ in 0..50 {
        must(add(a.addr(), N, 1, &s));
    }
    must(s.destroy());
    let text = timeline::pending_timeline_text();
    assert!(
        text.lines().any(|l| l.starts_with("W\t") && l.contains("\tdestroy\t")),
        "no destroy wait"
    );
    // The files: written by the flush.
    timeline::flush();
    let kp = std::env::var(timeline::KERNEL_PROFILE_ENV).unwrap();
    let report = std::fs::read_to_string(format!("{kp}.1")).unwrap();
    assert!(report.contains("h1c_add") && report.starts_with("# total GPU ms"), "{report}");
    let tl = std::fs::read_to_string(std::env::var(timeline::TIMELINE_ENV).unwrap()).unwrap();
    assert!(tl.contains("\nC\t") && tl.contains("\nD\t"), "timeline file incomplete");
}

#[test]
#[ignore = "child process of the_profile_and_timeline_record_what_ran"]
fn child_profile_off() {
    assert!(is_child());
    assert!(!timeline::kernel_profile_enabled() && !timeline::timeline_enabled());
    let words = workload();
    assert!(words.iter().all(|&w| w == 7 + LAUNCHES));
    timeline::mark("ignored");
    timeline::flush();
    assert!(timeline::kernel_rows().is_empty());
    assert_eq!(timeline::timeline_lines(), 0, "events recorded with the timeline off");
}

/// Two threads, each inside a shard task of its own, prove "shards" at the same time while
/// both keep calling `set_stage`; a third thread outside any task waits too.
fn two_tasks() -> Vec<String> {
    let run = |task: u64, stage: &'static str| {
        std::thread::spawn(move || {
            let t = sp1_gpu_sys::MetalTask::new(task);
            let _in = t.enter();
            let s = Stream::new(StreamConfig::default());
            let a = DeviceMem::new((N * 4) as usize);
            a.write_u32(&vec![0; N as usize]);
            for _ in 0..20 {
                profile::set_stage(stage);
                for _ in 0..4 {
                    must(add(a.addr(), N, 1, &s));
                }
                must(s.synchronize());
            }
            assert!(a.read_u32(N as usize).iter().all(|&w| w == 80));
        })
    };
    let (x, y) = (run(41, "o1-task-a"), run(42, "o1-task-b"));
    // Outside any task: the process-wide stage, task 0.
    let s = Stream::new(StreamConfig::default());
    let a = DeviceMem::new((N * 4) as usize);
    for _ in 0..10 {
        must(add(a.addr(), N, 1, &s));
        must(s.synchronize());
    }
    x.join().unwrap();
    y.join().unwrap();
    timeline::pending_timeline_text().lines().map(str::to_string).collect()
}

#[test]
#[ignore = "child process of shard_tasks_keep_their_own_stage"]
fn child_tasks() {
    assert!(is_child());
    let lines = two_tasks();
    let waits: Vec<Vec<&str>> =
        lines.iter().filter(|l| l.starts_with("W\t")).map(|l| fields(l)).collect();
    let of = |task: &str| waits.iter().filter(|f| f[6] == task).collect::<Vec<_>>();
    let (a, b) = (of("41"), of("42"));
    assert!(a.len() >= 10 && b.len() >= 10, "{waits:?}");
    // Every wait of a task carries that task's stage, however the two threads interleaved.
    assert!(a.iter().all(|f| f[5] == "o1-task-a"), "{a:?}");
    assert!(b.iter().all(|f| f[5] == "o1-task-b"), "{b:?}");
    assert!(!of("0").is_empty(), "no wait outside a task");
    // Stage changes and command buffers carry the task too.
    assert!(lines.iter().any(|l| l.starts_with("S\t") && l.ends_with("\to1-task-a\t41")));
    assert!(lines.iter().any(|l| l.starts_with("C\t") && l.ends_with("\t42")));
    // SP1_METAL_PROFILE's per-stage table counts each task's waits under its own stage.
    let table = profile::stage_report();
    let waits_in = |n: &str| table.iter().find(|r| r.0 == n).map_or(0, |r| r.1.host_waits);
    assert!(waits_in("o1-task-a") >= 10 && waits_in("o1-task-b") >= 10, "{table:?}");
    println!("o1-tasks: {} / {} waits", a.len(), b.len());
}

#[test]
#[ignore = "child process of shard_tasks_keep_their_own_stage"]
fn child_tasks_off() {
    assert!(is_child());
    assert!(two_tasks().is_empty());
    let _in = sp1_gpu_sys::MetalTask::new(1).enter();
    assert_eq!(profile::current_task(), 0, "a task exists with both recorders off");
}

#[test]
fn shard_tasks_keep_their_own_stage() {
    let dir = std::env::temp_dir().join(format!("o1-tasks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tl = dir.join("timeline.tsv");
    let (ok, out) = run_child(
        "child_tasks",
        &[(timeline::TIMELINE_ENV, tl.to_str().unwrap()), ("SP1_METAL_PROFILE", "1")],
    );
    assert!(ok && out.contains("o1-tasks:"), "tasks:\n{out}");
    let (ok, out) = run_child("child_tasks_off", &[]);
    assert!(ok, "tasks off:\n{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// More dispatches in one command buffer than a sample buffer holds: the ones past it are counted
/// as dispatches without valid samples, never silently left out.
#[test]
#[ignore = "child process of dispatches_past_the_sample_buffer_are_counted"]
fn child_big_command_buffer() {
    assert!(is_child());
    const MANY: u32 = 2500;
    let s = Stream::new(StreamConfig::default());
    let a = DeviceMem::new(4096);
    a.write_u32(&[0; 1024]);
    for _ in 0..MANY {
        must(add(a.addr(), 1024, 1, &s));
    }
    must(s.synchronize());
    assert!(a.read_u32(1024).iter().all(|&w| w == MANY));
    let rows = timeline::kernel_rows();
    let timed = rows.iter().find(|r| r.0 == "h1c_add").map_or(0, |r| r.2);
    let (dropped, _) = timeline::kernel_dropped();
    assert_eq!(timed + dropped, u64::from(MANY), "timed {timed} dropped {dropped}");
    // With eager commit (WH1, the M5 Max default) the launches are split over command buffers
    // as the GPU goes idle, so one may never pass the sample buffer; every dispatch is still
    // either timed or counted (above).
    if !sp1_gpu_sys::metal::stream::eager_commit() {
        assert!(dropped > 0, "the command buffer was split: nothing to check");
    }
    timeline::flush();
    let kp = std::env::var(timeline::KERNEL_PROFILE_ENV).unwrap();
    let report = std::fs::read_to_string(format!("{kp}.1")).unwrap();
    assert!(report.contains(&format!("; {dropped} dispatches without valid samples")), "{report}");
    println!("o1-big: timed {timed} dropped {dropped}");
}

#[test]
fn dispatches_past_the_sample_buffer_are_counted() {
    let dir = std::env::temp_dir().join(format!("o1-big-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let kp = dir.join("kernels.txt");
    // WH1: `0` puts all of them in one command buffer (eager commit would commit the first
    // alone); `1` (the M5 Max default) checks the count over the command buffers it makes.
    for eager in ["0", "1"] {
        let (ok, out) = run_child(
            "child_big_command_buffer",
            &[
                (timeline::KERNEL_PROFILE_ENV, kp.to_str().unwrap()),
                ("SP1_METAL_DISPATCHES_PER_CB", "4096"),
                ("SP1_METAL_EAGER_COMMIT", eager),
            ],
        );
        assert!(ok && out.contains("o1-big:"), "eager {eager}:\n{out}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_profile_and_timeline_record_what_ran() {
    let dir = std::env::temp_dir().join(format!("o1-profile-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let kp = dir.join("kernels.txt");
    let tl = dir.join("timeline.tsv");
    let (ok, out) = run_child(
        "child_profile_on",
        &[
            (timeline::KERNEL_PROFILE_ENV, kp.to_str().unwrap()),
            (timeline::TIMELINE_ENV, tl.to_str().unwrap()),
        ],
    );
    assert!(ok, "profile on:\n{out}");
    assert!(out.contains("o1-probe:"), "{out}");
    let (ok, out) = run_child("child_profile_off", &[]);
    assert!(ok, "profile off:\n{out}");
    // The atexit writer of the profile-on child wrote the final file.
    assert!(kp.exists(), "no final kernel profile");
    let _ = std::fs::remove_dir_all(&dir);
}
