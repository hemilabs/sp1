//! H0: the Metal kernel build (`build_metal.rs`, the module `build.rs` runs). It compiles throwaway
//! kernel trees with the real Metal toolchain and checks:
//! - the cache key follows the sources, recursively included headers, unrelated files and the
//!   minimum macOS;
//! - the AIR target triples and the build record;
//! - reuse from `OUT_DIR` and from the cache.
//!
//! Needs the Metal toolchain on PATH or in `METAL_TC`. That always holds in a Metal build, which is
//! the only build this test is compiled into.
#![cfg(all(target_os = "macos", metal_backend))]

#[path = "../build_metal.rs"]
mod build_metal;

use std::fs;
use std::path::{Path, PathBuf};

use build_metal::{air_targets, sha256_hex, MacosMin, MetalBuild, MetalToolchain, Origin};

fn toolchain() -> MetalToolchain {
    let metal_tc = std::env::var_os("METAL_TC").filter(|v| !v.is_empty()).map(PathBuf::from);
    MetalToolchain::find(metal_tc.as_deref()).expect("Metal toolchain")
}

/// A fresh directory under cargo's per-test temporary directory (inside the target directory).
fn fresh_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("metal_build").join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// A crate-like tree with these files:
/// - `kernels/a.metal` includes `"inner/x.h"`, which includes `"deep/y.h"` (both in `include/`);
/// - `kernels/sub/b.metal` includes `"../../extra/z.h"`, which is outside every include directory;
/// - `unrelated/u.h` is never included.
fn tree(root: &Path) -> MetalBuild {
    write(&root.join("include/inner/x.h"), "#pragma once\n#include \"deep/y.h\"\n");
    write(&root.join("include/inner/deep/y.h"), "#pragma once\n#define Y_SEED 7u\n");
    write(&root.join("extra/z.h"), "#pragma once\n#define Z_SEED 9u\n");
    write(&root.join("unrelated/u.h"), "#define U 1\n");
    write(
        &root.join("kernels/a.metal"),
        "#include <metal_stdlib>\n#include \"inner/x.h\"\nusing namespace metal;\n\
         kernel void ka(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) \
         { o[i] = i + Y_SEED; }\n",
    );
    write(
        &root.join("kernels/sub/b.metal"),
        "#include <metal_stdlib>\n  #  include \"../../extra/z.h\"\nusing namespace metal;\n\
         kernel void kb(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) \
         { o[i] = i * Z_SEED; }\n",
    );
    MetalBuild {
        crate_dir: root.to_path_buf(),
        kernels_dir: root.join("kernels"),
        include_dirs: vec![root.join("include")],
        out_dir: root.join("out"),
        cache_dir: Some(root.join("cache")),
        macos_min: MacosMin::parse(None).unwrap(),
        debug_sources: false,
    }
}

fn buildinfo_value(path: &Path, key: &str) -> String {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix('=').map(str::to_string))
        .unwrap_or_else(|| panic!("{key} missing from {}", path.display()))
}

#[test]
fn sha256_matches_fips_vectors() {
    assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // The 56-byte message above needs a second padding block; this one needs 15,625 blocks.
    assert_eq!(
        sha256_hex(&[b'a'; 1_000_000]),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn macos_min_parses_like_the_kit() {
    assert_eq!(MacosMin::parse(None).unwrap(), MacosMin::Version("26.0".into()));
    assert_eq!(MacosMin::parse(Some("")).unwrap().label(), "26.0");
    assert_eq!(MacosMin::parse(Some(" 26.1 ")).unwrap().label(), "26.1");
    assert_eq!(MacosMin::parse(Some("sdk")).unwrap(), MacosMin::Sdk);
    for bad in ["26", "26.", ".0", "26.0.1", "x.y", "26.0a", "macos26"] {
        assert!(MacosMin::parse(Some(bad)).is_err(), "{bad} accepted");
    }
}

#[test]
fn air_targets_reads_triples() {
    let bytes = b"\0\0air64_v28-apple-macosx26.0.0\0xx air64_v28-apple-macosx26.0.0\x01\
                  air64_v29-apple-macosx27.2.0\0air64_vbogus\0";
    let triples: Vec<String> = air_targets(bytes).into_iter().collect();
    assert_eq!(triples, ["air64_v28-apple-macosx26.0.0", "air64_v29-apple-macosx27.2.0"]);
}

#[test]
fn key_follows_sources_includes_and_min_macos() {
    let tc = toolchain();
    let root = fresh_dir("key");
    let build = tree(&root);
    let first = build.build(&tc).expect("first build");
    assert_eq!(first.origin, Origin::Compiled);
    assert_eq!(first.key.len(), 64);
    let canon = |p: &str| root.join(p).canonicalize().unwrap();
    for input in [
        "kernels/a.metal",
        "kernels/sub/b.metal",
        "include/inner/x.h",
        "include/inner/deep/y.h",
        "extra/z.h",
    ] {
        assert!(first.inputs.contains(&canon(input)), "{input} not in the key's inputs");
    }
    assert!(!first.inputs.contains(&canon("unrelated/u.h")));

    // The library targets macOS 26.0 only, and the record says so.
    let lib = fs::read(&first.metallib).unwrap();
    let triples = air_targets(&lib);
    assert!(!triples.is_empty());
    assert!(triples.iter().all(|t| t.ends_with("-apple-macosx26.0.0")), "{triples:?}");
    assert_eq!(buildinfo_value(&first.buildinfo, "metal_target"), "26.0");
    assert_eq!(buildinfo_value(&first.buildinfo, "min_macos"), "26.0");
    assert_eq!(
        buildinfo_value(&first.buildinfo, "metal_flags"),
        "-std=metal3.2 -O2 -mmacosx-version-min=26.0"
    );
    assert_eq!(buildinfo_value(&first.buildinfo, "kernel_sources"), "a.metal,sub/b.metal");
    assert_eq!(buildinfo_value(&first.buildinfo, "cache_key"), first.key);
    assert!(buildinfo_value(&first.buildinfo, "metal_compiler").starts_with("Apple metal"));

    // Unchanged: reused from OUT_DIR.
    let again = build.build(&tc).unwrap();
    assert_eq!((again.origin, &again.key), (Origin::OutDir, &first.key));

    // An unrelated file does not change the key.
    write(&root.join("unrelated/u.h"), "#define U 2\n");
    assert_eq!(build.build(&tc).unwrap().key, first.key);

    // A header two includes deep changes the key, and the change is compiled.
    write(&root.join("include/inner/deep/y.h"), "#pragma once\n#define Y_SEED 8u\n");
    let deep = build.build(&tc).unwrap();
    assert_ne!(deep.key, first.key);
    assert_eq!(deep.origin, Origin::Compiled);

    // A header outside the include directories, reached by a relative include, changes it too.
    write(&root.join("extra/z.h"), "#pragma once\n#define Z_SEED 10u\n");
    let outside = build.build(&tc).unwrap();
    assert_ne!(outside.key, deep.key);
    assert_eq!(outside.origin, Origin::Compiled);

    // Going back to the first sources: copied from the cache, with the same library and record.
    write(&root.join("include/inner/deep/y.h"), "#pragma once\n#define Y_SEED 7u\n");
    write(&root.join("extra/z.h"), "#pragma once\n#define Z_SEED 9u\n");
    let back = build.build(&tc).unwrap();
    assert_eq!((back.origin, &back.key), (Origin::Cache, &first.key));
    assert_eq!(fs::read(&back.metallib).unwrap(), lib);
    assert_eq!(buildinfo_value(&back.buildinfo, "cache_key"), first.key);

    // A new file under the include directory is part of the key even when nothing includes it.
    write(&root.join("include/new.h"), "#define NEW 1\n");
    assert_ne!(build.build(&tc).unwrap().key, first.key);
    fs::remove_file(root.join("include/new.h")).unwrap();

    // Another minimum macOS is another key and another target. `sdk` targets the SDK's macOS.
    let sdk = MetalBuild { macos_min: MacosMin::Sdk, ..build.clone() };
    let sdk_out = sdk.build(&tc).unwrap();
    assert_ne!(sdk_out.key, first.key);
    assert_eq!(sdk_out.origin, Origin::Compiled);
    let sdk_triples = air_targets(&fs::read(&sdk_out.metallib).unwrap());
    assert!(sdk_triples.iter().all(|t| !t.ends_with("-apple-macosx26.0.0")), "{sdk_triples:?}");
    assert_eq!(buildinfo_value(&sdk_out.buildinfo, "min_macos"), "sdk");
    assert_eq!(buildinfo_value(&sdk_out.buildinfo, "metal_flags"), "-std=metal3.2 -O2");

    // Debug sources are another key too.
    let dbg = MetalBuild { debug_sources: true, ..build.clone() };
    assert_ne!(dbg.build(&tc).unwrap().key, first.key);

    // The same sources in another directory get the same key (paths are crate-relative).
    let other = fresh_dir("key-copy");
    let copy = tree(&other);
    assert_eq!(MetalBuild { cache_dir: None, ..copy }.build(&tc).unwrap().key, first.key);
}

#[test]
fn compile_errors_and_empty_trees_fail() {
    let tc = toolchain();
    let root = fresh_dir("errors");
    let mut build = tree(&root);
    build.cache_dir = None;
    write(&root.join("kernels/bad.metal"), "kernel void broken( {\n");
    let err = build.build(&tc).unwrap_err();
    assert!(err.contains("bad.metal"), "{err}");

    let empty = fresh_dir("empty");
    fs::create_dir_all(empty.join("kernels")).unwrap();
    let err = MetalBuild { kernels_dir: empty.join("kernels"), ..build }.build(&tc).unwrap_err();
    assert!(err.contains("no *.metal"), "{err}");
}
