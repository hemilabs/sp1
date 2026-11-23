//! The Apple Metal kernel build of `sp1-gpu-sys` (`docs/metal-port/PLAN.md` §3.0 and §4.1, item H0).
//!
//! Every `metal/kernels/**/*.metal` is compiled to an `.air` file with `-std=metal3.2 -O2
//! -mmacosx-version-min=<ZKMINER_MACOS_MIN>` (in parallel), and the `.air` files are linked into
//! `<OUT_DIR>/sp1_gpu.metallib`, which `src/metal/mod.rs` embeds with `include_bytes!`.
//!
//! The result is cached by a SHA-256 key over:
//! - the compiler (`metal --version` line 1, and a hash of the `metal` and `metallib`
//!   executables) and the SDK;
//! - the flags, which include the minimum macOS;
//! - by path and contents, every source, every file under the include directories, and every file
//!   a quoted `#include` reaches from a source, followed recursively.
//!
//! A key equal to the one in `OUT_DIR` reuses that library. A key found in the cache directory
//! copies the cached library. Otherwise the kernels are compiled and the cache is filled.
//!
//! Every reuse is checked against the library's SHA-256: the `OUT_DIR` key file records it, and a
//! cache entry starts with it. Before a new library is written to `OUT_DIR`, the old key file and
//! record are removed, and the key file is written last, so an interrupted or failed build never
//! leaves a key beside a library built from other sources.
//!
//! The minimum macOS goes into the flags, the key and the `.buildinfo` record. Before a library is
//! used, the AIR target triples it embeds are checked against that minimum (E14 and P1-R0MIN: a
//! default compile records the SDK's macOS 27.2 and AIR v29).
//!
//! This file is a module of `build.rs`, and `tests/metal_build.rs` includes it too. It uses `std`
//! only and reads no environment: `build.rs` passes every setting in.

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The file name of the kernel library in `OUT_DIR`.
pub const METALLIB_NAME: &str = "sp1_gpu.metallib";
/// The Metal language version (PLAN §4.1: MSL 3.2 only).
const METAL_STD: &str = "-std=metal3.2";
/// The optimisation level (PLAN §4.1).
const METAL_OPT: &str = "-O2";
/// The minimum macOS when `ZKMINER_MACOS_MIN` is unset: the zk-miner kit's (`assemble-macos.sh`).
const DEFAULT_MACOS_MIN: &str = "26.0";
/// Changes whenever the key's layout changes, so an old cache entry never matches.
const KEY_FORMAT: &str = "sp1-gpu-metal-build-v2";
/// The first line of a cache entry. The second is the SHA-256 of the library that follows.
const CACHE_MAGIC: &str = "sp1-gpu-metallib-cache-v1";

/// The minimum macOS the kernels are built for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MacosMin {
    /// `<major>.<minor>`, passed as `-mmacosx-version-min`.
    Version(String),
    /// `sdk`: no flag. The compiler targets the SDK's macOS, as the kit's `ZKMINER_MACOS_MIN=sdk`
    /// does.
    Sdk,
}

impl MacosMin {
    /// Parses `ZKMINER_MACOS_MIN`. When it is unset or empty the result is 26.0. Otherwise it must be
    /// `<major>.<minor>` or `sdk`.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        let value = value.map(str::trim).unwrap_or_default();
        if value.is_empty() {
            return Ok(Self::Version(DEFAULT_MACOS_MIN.to_string()));
        }
        if value == "sdk" {
            return Ok(Self::Sdk);
        }
        let mut parts = value.split('.');
        let valid = matches!(
            (parts.next(), parts.next(), parts.next()),
            (Some(major), Some(minor), None)
                if !major.is_empty()
                    && !minor.is_empty()
                    && major.bytes().all(|b| b.is_ascii_digit())
                    && minor.bytes().all(|b| b.is_ascii_digit())
        );
        if valid {
            Ok(Self::Version(value.to_string()))
        } else {
            Err(format!("ZKMINER_MACOS_MIN must be <major>.<minor> or sdk (got '{value}')"))
        }
    }

    /// `26.0`, or `sdk`.
    pub fn label(&self) -> &str {
        match self {
            Self::Version(v) => v,
            Self::Sdk => "sdk",
        }
    }

    /// The AIR target triple suffix every compiled function must carry, `apple-macosx26.0.0` for
    /// 26.0. `None` means any target is accepted (`sdk`).
    fn triple_suffix(&self) -> Option<String> {
        match self {
            Self::Version(v) => Some(format!("-apple-macosx{v}.0")),
            Self::Sdk => None,
        }
    }
}

/// The Metal shader compiler and linker that [`MetalToolchain::find`] found.
#[derive(Clone, Debug)]
pub struct MetalToolchain {
    /// The SDK the tools run against (`xcrun --sdk`).
    sdk: String,
    /// Absolute path of `metal`.
    metal: PathBuf,
    /// Absolute path of `metallib`.
    metallib: PathBuf,
    /// The first line of `metal --version` (`Apple metal version 32023.922 (...)`). The other lines
    /// name the install directory, which changes with where the toolchain is mounted.
    compiler: String,
    /// `xcrun --sdk <sdk> --show-sdk-version`.
    sdk_version: String,
    /// SHA-256 of the `metal` and `metallib` executables. A wrapper script (the zk-miner kit's
    /// `metal-tc.sh`, or any other that adds flags) keys apart from the compiler it wraps even when
    /// it reports the same `--version` line.
    fingerprint: String,
}

const TOOLCHAIN_HINT: &str = "put the Metal toolchain's `metal` on PATH (on the zk-miner Macs: \
     `source ~/zkminer/env.sh`, which mounts the offline toolchain), or set METAL_TC to a \
     Metal.xctoolchain directory; SP1_GPU_BACKEND=none builds sp1-gpu-sys without GPU kernels";

impl MetalToolchain {
    /// Finds the Metal toolchain, in this order:
    /// - `metal`: `<metal_tc>/usr/bin/metal` when `metal_tc` is given, else what
    ///   `xcrun --sdk macosx --find metal` finds (xcrun falls back to PATH), else `metal` on PATH;
    /// - `metallib`: the one beside `metal`, else via xcrun or PATH.
    ///
    /// This is the same search as risc0's `find_metal_toolchain`.
    pub fn find(metal_tc: Option<&Path>) -> Result<Self, String> {
        let sdk = "macosx".to_string();
        let xcrun_find = |tool: &str| -> Option<PathBuf> {
            let out = Command::new("xcrun").args(["--sdk", &sdk, "--find", tool]).output().ok()?;
            if !out.status.success() {
                return None;
            }
            let path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            path.is_file().then_some(path)
        };
        let on_path = |tool: &str| -> Option<PathBuf> {
            std::env::split_paths(&std::env::var_os("PATH")?)
                .map(|dir| dir.join(tool))
                .find(|p| p.is_file())
        };
        let metal = match metal_tc {
            Some(tc) => {
                let metal = tc.join("usr/bin/metal");
                if !metal.is_file() {
                    return Err(format!(
                        "METAL_TC={} has no usr/bin/metal: {TOOLCHAIN_HINT}",
                        tc.display()
                    ));
                }
                metal
            }
            None => xcrun_find("metal").or_else(|| on_path("metal")).ok_or_else(|| {
                format!(
                    "no Metal shader compiler (`xcrun --sdk macosx --find metal` failed and there \
                     is no `metal` on PATH): {TOOLCHAIN_HINT}"
                )
            })?,
        };
        let metallib = metal
            .parent()
            .map(|dir| dir.join("metallib"))
            .filter(|p| p.is_file())
            .or_else(|| xcrun_find("metallib"))
            .or_else(|| on_path("metallib"))
            .ok_or_else(|| {
                format!("no `metallib` next to {}: {TOOLCHAIN_HINT}", metal.display())
            })?;
        let mut tools = Vec::new();
        for tool in [&metal, &metallib] {
            let bytes = fs::read(tool).map_err(|e| format!("reading {}: {e}", tool.display()))?;
            tools.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            tools.extend_from_slice(&bytes);
        }
        let mut toolchain = Self {
            sdk,
            metal,
            metallib,
            compiler: String::new(),
            sdk_version: String::new(),
            fingerprint: sha256_hex(&tools),
        };
        let out = toolchain
            .command(&toolchain.metal)
            .arg("--version")
            .output()
            .map_err(|e| format!("could not run xcrun: {e}: {TOOLCHAIN_HINT}"))?;
        if !out.status.success() {
            return Err(format!(
                "`{} --version` failed ({}): {}\n{TOOLCHAIN_HINT}",
                toolchain.metal.display(),
                out.status,
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        toolchain.compiler =
            String::from_utf8_lossy(&out.stdout).lines().next().unwrap_or_default().to_string();
        toolchain.sdk_version = Command::new("xcrun")
            .args(["--sdk", &toolchain.sdk, "--show-sdk-version"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        Ok(toolchain)
    }

    /// Returns a command that runs `tool` through `xcrun --sdk <sdk>`, so it gets the SDK's settings
    /// exactly as `xcrun --sdk macosx metal` would.
    fn command(&self, tool: &Path) -> Command {
        let mut cmd = Command::new("xcrun");
        cmd.args(["--sdk", &self.sdk]).arg(tool);
        cmd
    }
}

/// Where a library came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// `OUT_DIR` already held the library for this key.
    OutDir,
    /// Copied from the cache directory.
    Cache,
    /// Compiled now (and stored in the cache directory, if there is one).
    Compiled,
}

/// One Metal kernel build: the inputs, where the result goes, and the settings.
#[derive(Clone, Debug)]
pub struct MetalBuild {
    /// The crate directory. Paths in the key are taken relative to it, so every checkout of the
    /// same sources gets the same key.
    pub crate_dir: PathBuf,
    /// The directory searched recursively for `*.metal` sources.
    pub kernels_dir: PathBuf,
    /// The `-I` directories. Every file under them is part of the key.
    pub include_dirs: Vec<PathBuf>,
    /// Where the `.air` files, the library, its key and its `.buildinfo` go.
    pub out_dir: PathBuf,
    /// The shared cache of libraries by key. `None` means no cache.
    pub cache_dir: Option<PathBuf>,
    /// The minimum macOS.
    pub macos_min: MacosMin,
    /// Records sources and line tables in the library (`-frecord-sources -gline-tables-only`) for
    /// GPU debugging and profiling. The recorded paths are absolute, so the key then includes the
    /// crate directory and another checkout never reuses the library.
    pub debug_sources: bool,
    /// How many `metal` processes run at once (cargo's `NUM_JOBS`). `None` means the available
    /// parallelism, at most 16.
    pub jobs: Option<usize>,
}

/// What [`MetalBuild::build`] produced.
#[derive(Clone, Debug)]
pub struct MetalBuildOutput {
    /// `<out_dir>/sp1_gpu.metallib`.
    pub metallib: PathBuf,
    /// `<out_dir>/sp1_gpu.metallib.buildinfo`: `key=value` lines that follow the zk-miner kit's
    /// `BUILDINFO` names (`metal_target`, `metal_compiler`, `metal_sdk`).
    pub buildinfo: PathBuf,
    /// The cache key (64 hex digits).
    pub key: String,
    /// Every file the key covers, canonicalized and sorted.
    pub inputs: Vec<PathBuf>,
    /// Where the library came from.
    pub origin: Origin,
}

impl MetalBuild {
    /// The compiler flags. They do not include the `-I` directories, which the key covers
    /// separately.
    fn flags(&self) -> Vec<String> {
        let mut flags = vec![METAL_STD.to_string(), METAL_OPT.to_string()];
        if let MacosMin::Version(v) = &self.macos_min {
            flags.push(format!("-mmacosx-version-min={v}"));
        }
        if self.debug_sources {
            flags.push("-frecord-sources".to_string());
            flags.push("-gline-tables-only".to_string());
        }
        flags
    }

    /// Every `*.metal` under the kernels directory, sorted. Hidden entries are skipped.
    fn sources(&self) -> Result<Vec<PathBuf>, String> {
        let mut sources: Vec<PathBuf> = files_under(&self.kernels_dir)?
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "metal"))
            .collect();
        sources.sort();
        if sources.is_empty() {
            return Err(format!("no *.metal kernel sources under {}", self.kernels_dir.display()));
        }
        Ok(sources)
    }

    /// Every file the build may read: the sources, every file under the include directories, and
    /// every file a quoted `#include` reaches from them, followed recursively. Each include is
    /// resolved against the including file's directory first, then the include directories, the
    /// way the compiler looks up `"..."` includes. An include that resolves nowhere is a system
    /// header or an error that the compile itself reports.
    fn input_files(&self, sources: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
        let mut inputs = BTreeSet::new();
        let mut queue = VecDeque::new();
        for dir in &self.include_dirs {
            for file in files_under(dir)? {
                queue.push_back(canonical(&file)?);
            }
        }
        for src in sources {
            queue.push_back(canonical(src)?);
        }
        while let Some(file) = queue.pop_front() {
            if !inputs.insert(file.clone()) {
                continue;
            }
            let text = fs::read(&file).map_err(|e| format!("reading {}: {e}", file.display()))?;
            for name in quoted_includes(&String::from_utf8_lossy(&text)) {
                let here = file.parent().map(|dir| dir.join(&name));
                let found = here
                    .into_iter()
                    .chain(self.include_dirs.iter().map(|dir| dir.join(&name)))
                    .find(|p| p.is_file());
                if let Some(found) = found {
                    let found = canonical(&found)?;
                    if !inputs.contains(&found) {
                        queue.push_back(found);
                    }
                }
            }
        }
        Ok(inputs.into_iter().collect())
    }

    /// Returns `path` relative to the crate directory with `/` separators, or the whole path when it
    /// lies outside the crate directory.
    fn label(&self, path: &Path) -> String {
        let crate_dir = canonical(&self.crate_dir).unwrap_or_else(|_| self.crate_dir.clone());
        path.strip_prefix(&crate_dir).unwrap_or(path).to_string_lossy().replace('\\', "/")
    }

    /// The cache key: SHA-256 (hex) over the key format, the compiler (its version line and the
    /// hash of its executables), the SDK, the flags (including the minimum macOS), the include
    /// directories, and the path and contents of every input.
    fn cache_key(&self, tc: &MetalToolchain, inputs: &[PathBuf]) -> Result<String, String> {
        let mut data = Vec::new();
        let mut add = |label: &str, contents: &[u8]| {
            data.extend_from_slice(&(label.len() as u64).to_le_bytes());
            data.extend_from_slice(label.as_bytes());
            data.extend_from_slice(&(contents.len() as u64).to_le_bytes());
            data.extend_from_slice(contents);
        };
        add("format", KEY_FORMAT.as_bytes());
        add("compiler", tc.compiler.as_bytes());
        add("tools", tc.fingerprint.as_bytes());
        add("sdk", format!("{} {}", tc.sdk, tc.sdk_version).as_bytes());
        add("macos_min", self.macos_min.label().as_bytes());
        if self.debug_sources {
            let crate_dir = canonical(&self.crate_dir)?;
            add("debug_crate_dir", crate_dir.to_string_lossy().as_bytes());
        }
        for flag in self.flags() {
            add("flag", flag.as_bytes());
        }
        for dir in &self.include_dirs {
            add("include_dir", self.label(&canonical(dir)?).as_bytes());
        }
        for file in inputs {
            let contents =
                fs::read(file).map_err(|e| format!("reading {}: {e}", file.display()))?;
            add(&format!("file:{}", self.label(file)), &contents);
        }
        Ok(sha256_hex(&data))
    }

    /// Builds `<out_dir>/sp1_gpu.metallib` and its `.buildinfo`. The library is reused from
    /// `out_dir` or copied from the cache when the key matches. Otherwise the kernels are compiled.
    pub fn build(&self, tc: &MetalToolchain) -> Result<MetalBuildOutput, String> {
        let sources = self.sources()?;
        let inputs = self.input_files(&sources)?;
        let key = self.cache_key(tc, &inputs)?;
        fs::create_dir_all(&self.out_dir)
            .map_err(|e| format!("creating {}: {e}", self.out_dir.display()))?;
        let metallib = self.out_dir.join(METALLIB_NAME);
        let key_file = self.out_dir.join(format!("{METALLIB_NAME}.key"));
        let buildinfo = self.out_dir.join(format!("{METALLIB_NAME}.buildinfo"));

        let cached = self.cache_dir.as_ref().map(|dir| dir.join(format!("{key}.metallib")));
        // OUT_DIR is reused only when its key file names this key and the hash of the library that
        // is there now.
        let record = if buildinfo.is_file() { fs::read_to_string(&key_file).ok() } else { None };
        let reusable = record
            .filter(|record| record.lines().next() == Some(key.as_str()))
            .and_then(|record| {
                let bytes = fs::read(&metallib).ok()?;
                (record.lines().nth(1) == Some(sha256_hex(&bytes).as_str())).then_some(bytes)
            });
        let (origin, bytes) = if let Some(bytes) = reusable {
            self.check_targets(&bytes, &metallib)?;
            (Origin::OutDir, bytes)
        } else {
            // The old key and record go first: from here until the new key is written, OUT_DIR
            // holds no key at all, so a build that stops in between is never reused.
            for stale in [&key_file, &buildinfo] {
                match fs::remove_file(stale) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(format!("removing {}: {e}", stale.display())),
                }
            }
            match cached.as_ref().and_then(|p| Some((read_cache_entry(p)?, p))) {
                Some((bytes, path)) => {
                    self.check_targets(&bytes, path)?;
                    write_atomically(&metallib, &bytes)?;
                    (Origin::Cache, bytes)
                }
                None => {
                    let bytes = self.compile(tc, &sources)?;
                    self.check_targets(&bytes, &metallib)?;
                    write_atomically(&metallib, &bytes)?;
                    if let Some(cached) = &cached {
                        write_cache_entry(cached, &bytes)?;
                    }
                    (Origin::Compiled, bytes)
                }
            }
        };
        if origin != Origin::OutDir {
            write_atomically(&buildinfo, self.buildinfo(tc, &key, &sources, &bytes).as_bytes())?;
            write_atomically(&key_file, format!("{key}\n{}\n", sha256_hex(&bytes)).as_bytes())?;
        }
        Ok(MetalBuildOutput { metallib, buildinfo, key, inputs, origin })
    }

    /// Compiles every source to `.air` in parallel, then links them. Returns the library's bytes.
    fn compile(&self, tc: &MetalToolchain, sources: &[PathBuf]) -> Result<Vec<u8>, String> {
        let flags = self.flags();
        let air_dir = self.out_dir.join("air");
        let _ = fs::remove_dir_all(&air_dir);
        let jobs = self
            .jobs
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16)
            })
            .clamp(1, sources.len().max(1));
        let queue = std::sync::Mutex::new(sources.iter().collect::<VecDeque<_>>());
        let failures = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..jobs {
                scope.spawn(|| loop {
                    let Some(src) = queue.lock().unwrap().pop_front() else { break };
                    let rel = src.strip_prefix(&self.kernels_dir).unwrap_or(src);
                    let air = air_dir.join(rel).with_extension("air");
                    if let Some(parent) = air.parent() {
                        if let Err(e) = fs::create_dir_all(parent) {
                            failures.lock().unwrap().push(format!("{}: {e}", parent.display()));
                            continue;
                        }
                    }
                    let mut cmd = tc.command(&tc.metal);
                    cmd.args(&flags);
                    for dir in &self.include_dirs {
                        cmd.arg("-I").arg(dir);
                    }
                    cmd.arg("-c").arg(src).arg("-o").arg(&air);
                    if let Err(e) = run(&mut cmd) {
                        failures.lock().unwrap().push(e);
                    }
                });
            }
        });
        let failures = failures.into_inner().unwrap();
        if !failures.is_empty() {
            return Err(format!(
                "the Metal compile failed for {} source(s):\n{}",
                failures.len(),
                failures.join("\n")
            ));
        }
        let airs: Vec<PathBuf> = sources
            .iter()
            .map(|src| {
                let rel = src.strip_prefix(&self.kernels_dir).unwrap_or(src);
                air_dir.join(rel).with_extension("air")
            })
            .collect();
        let linked = self.out_dir.join(format!("{METALLIB_NAME}.link"));
        let mut cmd = tc.command(&tc.metallib);
        cmd.args(&airs).arg("-o").arg(&linked);
        run(&mut cmd)?;
        let bytes = fs::read(&linked).map_err(|e| format!("reading {}: {e}", linked.display()))?;
        let _ = fs::remove_file(&linked);
        Ok(bytes)
    }

    /// Fails unless the library embeds at least one AIR target triple and, for a numeric minimum,
    /// every triple targets exactly that macOS.
    fn check_targets(&self, bytes: &[u8], path: &Path) -> Result<(), String> {
        let triples = air_targets(bytes);
        if triples.is_empty() {
            return Err(format!("{} embeds no AIR target triple", path.display()));
        }
        if let Some(suffix) = self.macos_min.triple_suffix() {
            let wrong: Vec<&String> = triples.iter().filter(|t| !t.ends_with(&suffix)).collect();
            if !wrong.is_empty() {
                return Err(format!(
                    "{} targets {wrong:?}, not macOS {} ({suffix}): is MACOSX_DEPLOYMENT_TARGET \
                     or a wrapper overriding -mmacosx-version-min?",
                    path.display(),
                    self.macos_min.label()
                ));
            }
        }
        Ok(())
    }

    /// The `.buildinfo` text. It is a function of the key's inputs and the library only, so a cached
    /// library gets the same record as a freshly compiled one.
    fn buildinfo(
        &self,
        tc: &MetalToolchain,
        key: &str,
        sources: &[PathBuf],
        metallib: &[u8],
    ) -> String {
        let triples: Vec<String> = air_targets(metallib).into_iter().collect();
        let target = match &self.macos_min {
            MacosMin::Version(v) => v.clone(),
            MacosMin::Sdk => triples
                .first()
                .and_then(|t| t.rsplit("apple-macosx").next())
                .map(|v| v.strip_suffix(".0").unwrap_or(v).to_string())
                .unwrap_or_default(),
        };
        let sources: Vec<String> = sources
            .iter()
            .map(|s| s.strip_prefix(&self.kernels_dir).unwrap_or(s).to_string_lossy().into_owned())
            .collect();
        format!(
            "min_macos={}\nmetal_target={target}\nmetal_triples={}\nmetal_compiler={}\n\
             metal_sdk={}\nmetal_flags={}\nkernel_sources={}\ncache_key={key}\n",
            self.macos_min.label(),
            triples.join(","),
            tc.compiler,
            tc.sdk_version,
            self.flags().join(" "),
            sources.join(","),
        )
    }
}

/// Runs `cmd` and returns an error with its output when it fails.
fn run(cmd: &mut Command) -> Result<(), String> {
    let out = cmd.output().map_err(|e| format!("could not run {cmd:?}: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{cmd:?} failed with {}:\n{}{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

/// Every regular file under `dir`, recursively. Hidden entries are skipped. A missing directory
/// gives an empty list.
fn files_under(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    if !dir.is_dir() {
        return Ok(files);
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir).map_err(|e| format!("reading {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("reading {}: {e}", dir.display()))?;
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn canonical(path: &Path) -> Result<PathBuf, String> {
    path.canonicalize().map_err(|e| format!("resolving {}: {e}", path.display()))
}

/// The names in the `#include "name"` lines of `text`. `<...>` includes are system headers and are
/// left out.
fn quoted_includes(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| {
            let rest = line.trim_start().strip_prefix('#')?.trim_start();
            let rest = rest.strip_prefix("include")?.trim_start().strip_prefix('"')?;
            let end = rest.find('"')?;
            Some(rest[..end].to_string())
        })
        .collect()
}

/// Writes `bytes` to `path` through a temporary file and a rename, so a concurrent build never
/// sees a partial file.
fn write_atomically(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("renaming to {}: {e}", path.display()))
}

/// Reads the cache entry at `path`: [`CACHE_MAGIC`], the SHA-256 of the library, and the library.
/// A missing, truncated or corrupt entry is `None`, a miss, and the compile that follows replaces
/// it.
fn read_cache_entry(path: &Path) -> Option<Vec<u8>> {
    let entry = fs::read(path).ok()?;
    let rest = entry.strip_prefix(CACHE_MAGIC.as_bytes())?.strip_prefix(b"\n")?;
    let (hash, bytes) = (rest.get(..64)?, rest.get(64..)?.strip_prefix(b"\n")?);
    (sha256_hex(bytes).as_bytes() == hash).then(|| bytes.to_vec())
}

/// Stores `bytes` as the cache entry at `path` (see [`read_cache_entry`]).
fn write_cache_entry(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    }
    let mut entry = format!("{CACHE_MAGIC}\n{}\n", sha256_hex(bytes)).into_bytes();
    entry.extend_from_slice(bytes);
    write_atomically(path, &entry)
}

/// The distinct AIR target triples (`air64_v28-apple-macosx26.0.0`) that `bytes` contains.
///
/// The library's string table is not separated: in a library with function constants the triple
/// is followed directly by `air.static_initair.fc_initializer`. So a triple ends after the OS
/// version (`macosx` followed by digits and dots), not at the first non-identifier byte (F2).
pub fn air_targets(bytes: &[u8]) -> BTreeSet<String> {
    const PREFIX: &[u8] = b"air64_v";
    const VENDOR: &[u8] = b"-apple-";
    let run = |from: usize, ok: fn(u8) -> bool| {
        bytes[from..].iter().position(|&b| !ok(b)).map_or(bytes.len(), |n| from + n)
    };
    let mut triples = BTreeSet::new();
    let mut i = 0;
    while i + PREFIX.len() <= bytes.len() {
        if &bytes[i..i + PREFIX.len()] != PREFIX {
            i += 1;
            continue;
        }
        // air64_v<digits>-apple-<os letters><version digits and dots>
        let arch_end = run(i + PREFIX.len(), |b| b.is_ascii_digit());
        if !bytes[arch_end..].starts_with(VENDOR) {
            i = arch_end;
            continue;
        }
        let os_end = run(arch_end + VENDOR.len(), |b| b.is_ascii_lowercase());
        let end = run(os_end, |b| b.is_ascii_digit() || b == b'.');
        let triple = String::from_utf8_lossy(&bytes[i..end]).into_owned();
        triples.insert(triple.trim_end_matches('.').to_string());
        i = end;
    }
    triples
}

/// SHA-256 of `data` as 64 lowercase hex digits (FIPS 180-4). It is written out here because the
/// fork adds no hashing crate.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (wt, word) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *wt = u32::from_be_bytes(*word);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16].wrapping_add(s0).wrapping_add(w[t - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for (k, wt) in K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(*k).wrapping_add(*wt);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (state, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *state = state.wrapping_add(v);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}
