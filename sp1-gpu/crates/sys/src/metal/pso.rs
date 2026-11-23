//! Compute pipeline (PSO) cache, prewarm thread and offline binary-archive loader (H1d; PLAN
//! section 3.6). Pattern source: risc0's `zkp/src/hal/metal/archive.rs` (its Z16/W7-Z1 offline
//! archive path), cut down to what PLAN 3.6 asks for: SP1 has no runtime-written archive.
//!
//! - **Cache.** One [`PsoCache`] per process ([`global`]) holds a PSO per kernel name of the
//!   embedded [`METALLIB`], created on first use. Two threads asking for the same kernel compile it
//!   once (the second waits for the first). Errors are cached too: a kernel missing from the
//!   library stays missing.
//! - **Prewarm.** With `SP1_METAL_PREWARM=1` the first call of [`super::info::device`] starts a
//!   background thread ([`start_prewarm_from_env`]) that creates every kernel's PSO on a few
//!   worker threads, so cold compiles overlap server setup instead of the first proof.
//! - **Offline archive.** `SP1_METAL_ARCHIVE_DIR` (default: the directory of the running
//!   executable, "beside the binary"; `off`, `0` or empty disables it) may hold read-only
//!   `MTLBinaryArchive`s built ahead of time (O8) for one GPU architecture and OS each, named
//!   `sp1-<digest(metallib)[..24]>-<MTLDevice.architecture.name>-<os key>-<checksum>.binarchive`
//!   with risc0's conventions: `digest` is [`parallel_digest`] (as `tools/metal_aot/build_archive.py`
//!   computes it), the OS key is `os<ProductBuildVersion>` (tried first) or `macos<major>`, and the
//!   checksum is the first 16 hex digits of the file's [`parallel_digest`].
//!   - **Pre-checksum.** The file's content is checked against the checksum in its name **before**
//!     Metal sees it: Metal loads some damaged archives and then aborts the process with an
//!     uncatchable C++ exception when a PSO is created from them (risc0 K8). A file that does not
//!     match is skipped (never deleted: the directory is read-only to us) and the next candidate
//!     is tried; with none left, every PSO is compiled from source.
//!   - **Fail on miss.** Every PSO is first created with the archive attached and
//!     `MTLPipelineOptionFailOnBinaryArchiveMiss`, so a hit loads the stored GPU binary and never
//!     compiles. A miss (kernel not in the archive, or a binary Metal cannot use) compiles from the
//!     library. The archive never makes a PSO fail that would have been created without it.
//!   - A file of another metallib, architecture or OS key is never opened.

use std::{
    collections::HashMap,
    ffi::{c_char, CStr},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use metal::{
    foreign_types::{ForeignType, ForeignTypeRef},
    objc::{
        rc::autoreleasepool,
        runtime::{Object, Sel},
        Message,
    },
    BinaryArchive, BinaryArchiveDescriptor, ComputePipelineDescriptor,
    ComputePipelineDescriptorRef, ComputePipelineState, DeviceRef, Library, MTLPipelineOption, URL,
};

use super::METALLIB;

/// `1` starts the prewarm thread at the first device use.
pub const PREWARM_ENV: &str = "SP1_METAL_PREWARM";
/// The offline archive directory; `off`, `0` or empty disables the archive.
pub const ARCHIVE_DIR_ENV: &str = "SP1_METAL_ARCHIVE_DIR";
/// The unit name offline archives of this library start with.
pub const ARCHIVE_UNIT: &str = "sp1";
/// The offline archive file extension.
pub const ARCHIVE_EXT: &str = "binarchive";
/// Hex digits of the metallib digest in an archive name.
pub const DIGEST_LEN: usize = 24;
/// Hex digits of the content checksum in an archive name.
pub const CHECKSUM_LEN: usize = 16;
/// Chunk size of [`parallel_digest`].
pub const DIGEST_CHUNK: usize = 1 << 20;
/// Worker threads of a prewarm (the compiler service compiles in parallel; risc0 used a few).
pub const PREWARM_THREADS: usize = 4;

/// Where a PSO came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoSource {
    /// Loaded from the offline archive (no GPU compile).
    Archive,
    /// Compiled from the library (the OS shader cache may still have served it).
    Compiled,
}

/// A kernel's pipeline and the limits the launch checks need (PLAN 3.1 "Launch").
pub struct Pipeline {
    /// The kernel's `[[host_name]]`.
    pub name: String,
    /// The pipeline state.
    pub state: ComputePipelineState,
    /// `maxTotalThreadsPerThreadgroup`: the PSO's real limit, which can be below the kernel's
    /// `[[max_total_threads_per_threadgroup]]` for register-heavy kernels.
    pub max_total_threads_per_threadgroup: u32,
    /// `threadExecutionWidth` (the SIMD-group width, 32 on Apple GPUs).
    pub thread_execution_width: u32,
    /// `staticThreadgroupMemoryLength` in bytes.
    pub static_threadgroup_memory_length: u32,
    /// Archive hit or compile.
    pub source: PsoSource,
    /// Wall time of the PSO's creation.
    pub create_time: Duration,
}

/// What happened to the offline archive when a cache was made.
#[derive(Clone, Debug, Default)]
pub struct ArchiveReport {
    /// The directory searched (None: disabled, or no executable directory).
    pub dir: Option<PathBuf>,
    /// The archive file that was loaded.
    pub path: Option<PathBuf>,
    /// Its size in bytes.
    pub bytes: u64,
    /// Candidate files that were rejected (checksum mismatch, unreadable, Metal refused them) and
    /// why. Each is also printed to stderr once.
    pub rejected: Vec<String>,
    /// The architecture and OS keys looked for, when an archive directory was searched.
    pub arch: Option<String>,
    /// The OS keys tried, in order.
    pub os_keys: Vec<String>,
}

/// Counters of a cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsoStats {
    /// PSOs loaded from the offline archive.
    pub archive_hits: u64,
    /// PSOs compiled from the library.
    pub compiled: u64,
    /// Kernels whose PSO could not be created.
    pub failed: u64,
    /// Sum of the creation times of every PSO, in nanoseconds.
    pub create_nanos: u64,
}

/// What a prewarm did.
#[derive(Clone, Debug, Default)]
pub struct PrewarmReport {
    /// Kernels prewarmed.
    pub kernels: usize,
    /// Kernels whose PSO could not be created, with the error.
    pub errors: Vec<String>,
    /// Wall time.
    pub elapsed: Duration,
}

type Slot = Arc<OnceLock<Result<Arc<Pipeline>, String>>>;

/// PSOs of one metallib on one device, created lazily (module docs).
pub struct PsoCache {
    device: metal::Device,
    library: Library,
    archive: Option<BinaryArchive>,
    report: ArchiveReport,
    slots: Mutex<HashMap<String, Slot>>,
    archive_hits: AtomicU64,
    compiled: AtomicU64,
    failed: AtomicU64,
    create_nanos: AtomicU64,
}

// SAFETY: Metal devices, libraries, binary archives and pipeline states are thread-safe objects
// (Apple's Metal threading guide); everything else is behind a Mutex or atomic. Concurrent use of
// one archive is read-only here (PSO lookups), never `addComputePipelineFunctions`.
unsafe impl Send for PsoCache {}
// SAFETY: as above.
unsafe impl Sync for PsoCache {}

impl PsoCache {
    /// A cache of `metallib` on `device`, with the offline archive of `archive_dir` if it has one
    /// for this GPU and OS ([`gpu_architecture`](super::info::gpu_architecture), [`os_keys`]).
    pub fn new(
        device: &DeviceRef,
        metallib: &[u8],
        archive_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let arch = super::info::gpu_architecture().map(str::to_owned);
        Self::new_for(device, metallib, archive_dir, arch.as_deref(), &os_keys())
    }

    /// [`PsoCache::new`] with the architecture and OS keys given (tests, and other GPUs' names).
    pub fn new_for(
        device: &DeviceRef,
        metallib: &[u8],
        archive_dir: Option<&Path>,
        arch: Option<&str>,
        os_keys: &[String],
    ) -> Result<Self, String> {
        let library = device
            .new_library_with_data(metallib)
            .map_err(|e| format!("the Metal kernel library does not load: {e}"))?;
        let mut report = ArchiveReport {
            dir: archive_dir.map(Path::to_path_buf),
            arch: arch.map(str::to_owned),
            os_keys: os_keys.to_vec(),
            ..Default::default()
        };
        let archive = match (archive_dir, arch) {
            (Some(dir), Some(arch)) => {
                open_offline_archive(dir, device, metallib, arch, os_keys, &mut report)
            }
            _ => None,
        };
        Ok(Self {
            device: device.to_owned(),
            library,
            archive,
            report,
            slots: Mutex::default(),
            archive_hits: AtomicU64::new(0),
            compiled: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            create_nanos: AtomicU64::new(0),
        })
    }

    /// The kernel library.
    pub fn library(&self) -> &metal::LibraryRef {
        &self.library
    }

    /// Every kernel name in the library, sorted.
    pub fn function_names(&self) -> Vec<String> {
        let mut names = self.library.function_names();
        names.sort();
        names
    }

    /// What happened to the offline archive.
    pub fn archive_report(&self) -> &ArchiveReport {
        &self.report
    }

    /// The counters so far.
    pub fn stats(&self) -> PsoStats {
        PsoStats {
            archive_hits: self.archive_hits.load(Ordering::Relaxed),
            compiled: self.compiled.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            create_nanos: self.create_nanos.load(Ordering::Relaxed),
        }
    }

    /// The PSO already created for `name`, without creating one.
    pub fn cached(&self, name: &str) -> Option<Arc<Pipeline>> {
        let slot = self.slots.lock().unwrap_or_else(|e| e.into_inner()).get(name).cloned()?;
        slot.get()?.as_ref().ok().cloned()
    }

    /// The PSO of kernel `name`, created on first use. The error names the kernel.
    pub fn get(&self, name: &str) -> Result<Arc<Pipeline>, String> {
        let slot = {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            slots.entry(name.to_owned()).or_default().clone()
        };
        // Created outside the map's lock: other kernels are not held up, and a second caller of
        // the same kernel waits in `get_or_init` for the first one's result.
        slot.get_or_init(|| autoreleasepool(|| self.create(name))).clone()
    }

    fn create(&self, name: &str) -> Result<Arc<Pipeline>, String> {
        let start = Instant::now();
        let result = self.create_state(name);
        let create_time = start.elapsed();
        self.create_nanos.fetch_add(create_time.as_nanos() as u64, Ordering::Relaxed);
        match result {
            Ok((state, source)) => {
                match source {
                    PsoSource::Archive => self.archive_hits.fetch_add(1, Ordering::Relaxed),
                    PsoSource::Compiled => self.compiled.fetch_add(1, Ordering::Relaxed),
                };
                Ok(Arc::new(Pipeline {
                    name: name.to_owned(),
                    max_total_threads_per_threadgroup: state.max_total_threads_per_threadgroup()
                        as u32,
                    thread_execution_width: state.thread_execution_width() as u32,
                    static_threadgroup_memory_length: state.static_threadgroup_memory_length()
                        as u32,
                    state,
                    source,
                    create_time,
                }))
            }
            Err(e) => {
                self.failed.fetch_add(1, Ordering::Relaxed);
                Err(e)
            }
        }
    }

    fn create_state(&self, name: &str) -> Result<(ComputePipelineState, PsoSource), String> {
        let function = self
            .library
            .get_function(name, None)
            .map_err(|e| format!("Metal kernel {name}: {e}"))?;
        let desc = ComputePipelineDescriptor::new();
        desc.set_compute_function(Some(&function));
        if let Some(archive) = &self.archive {
            desc.set_binary_archives(&[archive]);
            let hit = new_pso_with_options(
                &self.device,
                &desc,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
            );
            desc.set_binary_archives(&[]);
            if let Ok(state) = hit {
                return Ok((state, PsoSource::Archive));
            }
        }
        new_pso_with_options(&self.device, &desc, MTLPipelineOption::empty())
            .map(|state| (state, PsoSource::Compiled))
            .map_err(|e| format!("Metal kernel {name}: pipeline creation failed: {e}"))
    }

    /// Creates the PSO of every kernel in `names` on `threads` worker threads (at least one) and
    /// waits for them.
    pub fn prewarm(&self, names: &[String], threads: usize) -> PrewarmReport {
        let start = Instant::now();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let errors = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads.clamp(1, names.len().max(1)) {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(name) = names.get(i) else { break };
                    if let Err(e) = self.get(name) {
                        errors.lock().unwrap_or_else(|e| e.into_inner()).push(e);
                    }
                });
            }
        });
        PrewarmReport {
            kernels: names.len(),
            errors: errors.into_inner().unwrap_or_else(|e| e.into_inner()),
            elapsed: start.elapsed(),
        }
    }
}

/// The process's cache: the system device, the embedded [`METALLIB`] and the archive directory of
/// [`archive_dir`]. Made once; an error (no device, library does not load) is kept.
pub fn global() -> Result<&'static PsoCache, String> {
    static GLOBAL: OnceLock<Result<PsoCache, String>> = OnceLock::new();
    GLOBAL
        .get_or_init(|| {
            let device = super::info::device().ok_or_else(|| "no Metal device".to_owned())?;
            let dir = archive_dir();
            let cache = PsoCache::new(device, METALLIB, dir.as_deref())?;
            if let Some(path) = &cache.report.path {
                if debug_enabled() {
                    eprintln!("sp1-gpu Metal: offline binary archive {}", path.display());
                }
            }
            Ok(cache)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// The offline archive directory: `SP1_METAL_ARCHIVE_DIR`, else the running executable's
/// directory. None when the variable is `off`, `0` or empty, or there is no executable path.
pub fn archive_dir() -> Option<PathBuf> {
    match std::env::var_os(ARCHIVE_DIR_ENV) {
        Some(v) if v.is_empty() || v == "off" || v == "0" => None,
        Some(v) => Some(PathBuf::from(v)),
        None => std::env::current_exe().ok()?.parent().map(Path::to_path_buf),
    }
}

/// True when `SP1_METAL_DEBUG=1` (PLAN 3.7): the cache then reports its archive and prewarm.
fn debug_enabled() -> bool {
    std::env::var("SP1_METAL_DEBUG").is_ok_and(|v| v == "1")
}

/// True when `SP1_METAL_PREWARM=1`.
pub fn prewarm_enabled() -> bool {
    std::env::var(PREWARM_ENV).is_ok_and(|v| v == "1")
}

/// Starts the background prewarm of every kernel of the [`global`] cache when
/// `SP1_METAL_PREWARM=1`, once per process. The handle is also kept for [`wait_for_prewarm`].
pub fn start_prewarm_from_env() {
    if prewarm_enabled() {
        start_prewarm();
    }
}

static PREWARM: Mutex<Option<JoinHandle<Result<PrewarmReport, String>>>> = Mutex::new(None);
static PREWARM_STARTED: OnceLock<()> = OnceLock::new();

/// Starts the background prewarm of every kernel of the [`global`] cache (once per process; later
/// calls do nothing). Returns false when it was started before.
pub fn start_prewarm() -> bool {
    let mut first = false;
    PREWARM_STARTED.get_or_init(|| first = true);
    if !first {
        return false;
    }
    let spawned = std::thread::Builder::new().name("sp1-metal-prewarm".into()).spawn(|| {
        let cache = global()?;
        let report = cache.prewarm(&cache.function_names(), PREWARM_THREADS);
        for e in &report.errors {
            eprintln!("sp1-gpu Metal prewarm: {e}");
        }
        if debug_enabled() {
            eprintln!(
                "sp1-gpu Metal prewarm: {} kernels in {:.3} s ({:?})",
                report.kernels,
                report.elapsed.as_secs_f64(),
                cache.stats()
            );
        }
        Ok(report)
    });
    match spawned {
        Ok(handle) => *PREWARM.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle),
        Err(e) => eprintln!("sp1-gpu Metal: the prewarm thread did not start: {e}"),
    }
    true
}

/// Waits for the prewarm thread started by [`start_prewarm`] and returns its report (None: none
/// was started, or it was waited for already).
pub fn wait_for_prewarm() -> Option<Result<PrewarmReport, String>> {
    let handle = PREWARM.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    Some(handle.join().unwrap_or_else(|_| Err("the prewarm thread panicked".to_owned())))
}

/// The OS keys an offline archive may carry on this machine, in the order they are tried:
/// `os<ProductBuildVersion>`, then `macos<major>`.
pub fn os_keys() -> Vec<String> {
    os_keys_for(super::info::os_build(), super::info::os_version())
}

/// [`os_keys`] for the given OS build and product version (e.g. `25A354`, `27.2.1`).
pub fn os_keys_for(build: Option<&str>, version: Option<&str>) -> Vec<String> {
    let mut keys = Vec::new();
    if let Some(b) = build.filter(|b| is_name_part(b)) {
        keys.push(format!("os{b}"));
    }
    let major = version
        .and_then(|v| v.split('.').next())
        .filter(|m| !m.is_empty() && m.bytes().all(|c| c.is_ascii_digit()));
    if let Some(m) = major {
        keys.push(format!("macos{m}"));
    }
    keys
}

/// A name field must not contain the `-` that separates the fields.
fn is_name_part(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

/// risc0's `parallel_digest` (and `build_archive.py`'s `chunked_digest`): the hex SHA-256 of
/// `le64(len) || sha256(chunk_0) || sha256(chunk_1) || ...` over the [`DIGEST_CHUNK`]-byte chunks
/// of `bytes`, the chunks hashed on all cores.
pub fn parallel_digest(bytes: &[u8]) -> String {
    let chunks: Vec<&[u8]> = bytes.chunks(DIGEST_CHUNK).collect();
    let threads =
        std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, chunks.len().max(1));
    let per = chunks.len().div_ceil(threads).max(1);
    let mut list = Vec::with_capacity(8 + chunks.len() * 32);
    list.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    std::thread::scope(|scope| {
        let workers: Vec<_> = chunks
            .chunks(per)
            .map(|group| {
                scope.spawn(move || {
                    group.iter().map(|c| sp1_primitives::io::sha256_hash(c)).collect::<Vec<_>>()
                })
            })
            .collect();
        for worker in workers {
            for digest in worker.join().expect("archive digest worker") {
                list.extend_from_slice(&digest);
            }
        }
    });
    hex(&sp1_primitives::io::sha256_hash(&list))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `sp1-<digest(metallib)[..24]>-<arch>-<os_key>`: the stem of an offline archive name.
pub fn archive_stem(metallib_digest: &str, arch: &str, os_key: &str) -> String {
    format!("{ARCHIVE_UNIT}-{}-{arch}-{os_key}", &metallib_digest[..DIGEST_LEN])
}

/// The checksum of an archive file's content: the first [`CHECKSUM_LEN`] hex digits of its
/// [`parallel_digest`].
pub fn archive_checksum(content: &[u8]) -> String {
    parallel_digest(content)[..CHECKSUM_LEN].to_owned()
}

/// The file name of the offline archive of `metallib` for `arch` and `os_key` with `content`.
pub fn archive_file_name(metallib: &[u8], arch: &str, os_key: &str, content: &[u8]) -> String {
    let stem = archive_stem(&parallel_digest(metallib), arch, os_key);
    format!("{stem}-{}.{ARCHIVE_EXT}", archive_checksum(content))
}

/// The checksum field of `name` if it is `<stem>-<16 hex digits>.binarchive`.
fn checksum_in_name<'a>(stem: &str, name: &'a str) -> Option<&'a str> {
    let sum = name.strip_prefix(stem)?.strip_prefix('-')?.strip_suffix(ARCHIVE_EXT)?;
    let sum = sum.strip_suffix('.')?;
    (sum.len() == CHECKSUM_LEN && sum.bytes().all(|c| c.is_ascii_hexdigit())).then_some(sum)
}

/// Opens the offline archive of `metallib` for `arch` from `dir`: the first file, by OS key order,
/// whose content matches the checksum in its name and that Metal accepts. Never fatal, never
/// writes `dir`; rejected files are listed in `report` and printed to stderr.
fn open_offline_archive(
    dir: &Path,
    device: &DeviceRef,
    metallib: &[u8],
    arch: &str,
    os_keys: &[String],
    report: &mut ArchiveReport,
) -> Option<BinaryArchive> {
    if !is_name_part(arch) {
        return None;
    }
    let prefix = format!("{ARCHIVE_UNIT}-");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|e| e.file_name().to_str().map(str::to_owned))
        .filter(|n| n.starts_with(&prefix) && n.ends_with(ARCHIVE_EXT))
        .collect();
    if names.is_empty() {
        return None;
    }
    names.sort();
    let digest = parallel_digest(metallib);
    for os_key in os_keys {
        let stem = archive_stem(&digest, arch, os_key);
        for name in &names {
            let Some(sum) = checksum_in_name(&stem, name) else { continue };
            let path = dir.join(name);
            let content = match std::fs::read(&path) {
                Ok(c) => c,
                Err(e) => {
                    reject(report, format!("{}: unreadable ({e}); skipped", path.display()));
                    continue;
                }
            };
            if archive_checksum(&content) != sum {
                reject(
                    report,
                    format!(
                        "{}: content does not match the checksum in its name; skipped",
                        path.display()
                    ),
                );
                continue;
            }
            let desc = BinaryArchiveDescriptor::new();
            desc.set_url(&file_url(&path));
            match device.new_binary_archive_with_descriptor(&desc) {
                Ok(archive) => {
                    report.path = Some(path);
                    report.bytes = content.len() as u64;
                    return Some(archive);
                }
                Err(e) => reject(report, format!("{}: {e}; skipped", path.display())),
            }
        }
    }
    None
}

fn reject(report: &mut ArchiveReport, message: String) {
    eprintln!("sp1-gpu Metal binary archive: {message}");
    report.rejected.push(message);
}

fn sel(name: &CStr) -> Sel {
    Sel::register(name.to_str().expect("selector names are ASCII"))
}

/// A `file://` URL for `path` (percent-encoding everything but unreserved characters and `/`).
pub fn file_url(path: &Path) -> URL {
    let mut s = String::from("file://");
    for b in path.to_string_lossy().bytes() {
        if b.is_ascii_alphanumeric() || b"/-_.~".contains(&b) {
            s.push(b as char);
        } else {
            s.push_str(&format!("%{b:02X}"));
        }
    }
    let url = URL::new_with_string(&s);
    // metal-rs 0.29 wraps `+[NSURL URLWithString:]` (an autoreleased, +0 object) as an owned
    // `URL` that releases on drop: take the reference it will give back (risc0 `file_url`).
    // SAFETY: `url` is a live NSURL; `retain` returns it.
    unsafe {
        let _: *mut Object = (*url.as_ptr().cast::<Object>())
            .send_message(sel(c"retain"), ())
            .expect("NSURL responds to retain");
    }
    url
}

/// `newComputePipelineStateWithDescriptor:options:reflection:error:` with no reflection
/// (metal-rs 0.29 has no wrapper that takes options without asking for reflection).
pub fn new_pso_with_options(
    device: &DeviceRef,
    desc: &ComputePipelineDescriptorRef,
    options: MTLPipelineOption,
) -> Result<ComputePipelineState, String> {
    let device = device.as_ptr().cast::<Object>();
    let mut err: *mut Object = std::ptr::null_mut();
    let reflection: *mut Object = std::ptr::null_mut();
    // SAFETY: an Objective-C message to a live MTLDevice with a live descriptor; the selector's
    // argument types are (id, NSUInteger, MTLAutoreleasedComputePipelineReflection*, NSError**),
    // which is (pointer, u64, pointer, pointer) on arm64. The returned PSO is +1 (`new...`), and is
    // released on error.
    unsafe {
        let pso: *mut Object = (*device)
            .send_message(
                sel(c"newComputePipelineStateWithDescriptor:options:reflection:error:"),
                (desc.as_ptr().cast::<Object>(), options.bits(), reflection, &mut err as *mut _),
            )
            .map_err(|e| format!("{e:?}"))?;
        if !err.is_null() {
            let message = ns_error_message(err);
            if !pso.is_null() {
                let _: *mut Object = (*pso).send_message(sel(c"release"), ()).unwrap_or(pso);
            }
            return Err(message);
        }
        if pso.is_null() {
            return Err("nil pipeline state".into());
        }
        Ok(ComputePipelineState::from_ptr(pso.cast()))
    }
}

/// `error.localizedDescription.UTF8String`.
///
/// # Safety
///
/// `err` must be a live NSError.
unsafe fn ns_error_message(err: *mut Object) -> String {
    // SAFETY: by the contract; nil results are checked.
    unsafe {
        let desc: *mut Object =
            (*err).send_message(sel(c"localizedDescription"), ()).unwrap_or(std::ptr::null_mut());
        if desc.is_null() {
            return "unknown Metal error".into();
        }
        let c: *const c_char =
            (*desc).send_message(sel(c"UTF8String"), ()).unwrap_or(std::ptr::null());
        if c.is_null() {
            return "unknown Metal error".into();
        }
        CStr::from_ptr(c).to_string_lossy().into_owned()
    }
}
