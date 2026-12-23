#![allow(unused)]

// The macOS arm64 arm (sp1-gpu docs/metal-port/PLAN.md V0, S1): start the Metal build of the
// server, which must already be installed (nothing to download). Every other target is unchanged.
#[cfg(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64")))]
mod native {
    use crate::CudaClientError;
    use std::{
        path::{Path, PathBuf},
        process::Stdio,
    };
    use tokio::{
        io::AsyncWriteExt,
        process::{Child, Command},
    };

    /// Install a systemd unit for the given CUDA device id, and try to start it.
    ///
    /// Note: This method may cause race conditions, it should be called in a critical section.
    pub(crate) async fn start_server(cuda_id: u32) -> Result<Child, CudaClientError> {
        // Get the path to where the server binary is located. Windows sets USERPROFILE, not HOME.
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .expect("$HOME is not set");
        let path = PathBuf::from(home).join(".sp1").join("bin").join(format!(
            "{}{}",
            server_name(),
            std::env::consts::EXE_SUFFIX
        ));

        // Download the server binary if it doesn't exist.
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        maybe_download_server(&path).await?;
        // On an Apple-silicon Mac, only check the one installed there: never download.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        check_installed_server(&path).await?;

        // Start the server binary.
        let child = start_binary(cuda_id, &path).await?;

        Ok(child)
    }

    /// The default server's name, the only one there is a release of to download.
    const DEFAULT_SERVER_NAME: &str = "sp1-gpu-server";

    /// The server build an Apple-silicon Mac runs by default: the Metal build of `sp1-gpu-server`
    /// (`SP1_GPU_BACKEND=metal`), installed under this name (PLAN V0).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) const METAL_SERVER_NAME: &str = "sp1-gpu-server-metal";

    /// This platform's default server name: [`DEFAULT_SERVER_NAME`], or [`METAL_SERVER_NAME`] on
    /// an Apple-silicon Mac, where no other build runs.
    fn platform_server_name() -> &'static str {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            METAL_SERVER_NAME
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            DEFAULT_SERVER_NAME
        }
    }

    /// The server binary's name in `~/.sp1/bin`: `sp1-gpu-server` (`sp1-gpu-server-metal` on an
    /// Apple-silicon Mac), unless `SP1_GPU_SERVER_NAME` names another build installed beside it,
    /// such as one for AMD (HIP) or Intel (SYCL) GPUs.
    fn server_name() -> String {
        std::env::var("SP1_GPU_SERVER_NAME")
            .ok()
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| platform_server_name().to_string())
    }

    /// Checks the server installed at `path` on an Apple-silicon Mac (PLAN V0, S1/S2): it must
    /// exist and its `--version` must be [`sp1_primitives::SP1_CRATE_VERSION`]. Nothing is
    /// downloaded (there is no macOS release, and a Linux binary would not run) and nothing is
    /// stopped; a missing or other-version server is an error that says how to install one.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) async fn check_installed_server(path: &Path) -> Result<(), CudaClientError> {
        let expected = sp1_primitives::SP1_CRATE_VERSION;
        let install = format!(
            "build the Metal server from source (`source sp1-gpu/scripts/metal-env.sh; cargo \
             build --release -p sp1-gpu-server`, with Go and the Metal toolchain on PATH; see \
             sp1-gpu/crates/server/README.md) and copy target/release/sp1-gpu-server to {} \
             (`mkdir -p` its directory first)",
            path.display()
        );
        if !path.exists() {
            return Err(CudaClientError::Unexpected(format!(
                "no `sp1-gpu-server` {expected} at {}: there is no release to download for \
                 macOS, so {install}",
                path.display()
            )));
        }
        let output = Command::new(path).arg("--version").output().await.map_err(|e| {
            CudaClientError::new_download_io(e, "Could not check `sp1-gpu-server` version")
        })?;
        let version = String::from_utf8_lossy(&output.stdout);
        tracing::debug!("sp1-gpu-server version: {}", version);
        // SEC1: macOS kills an unsigned (ad-hoc signed) binary that carries the download
        // quarantine before it prints anything. Say so, instead of "version \"\"": the fix is to
        // check where the file came from, never to strip the attribute here.
        if !output.status.success() && is_quarantined(path) {
            return Err(CudaClientError::Unexpected(format!(
                "the `sp1-gpu-server` at {} did not run ({}): it carries the macOS download \
                 quarantine (com.apple.quarantine), and Gatekeeper stops unsigned binaries that \
                 do. If you built or installed it yourself, remove the attribute with `xattr -d \
                 com.apple.quarantine {}`; otherwise {install}",
                path.display(),
                output.status,
                path.display()
            )));
        }
        if !output.status.success() || version.trim() != expected {
            return Err(CudaClientError::Unexpected(format!(
                "the `sp1-gpu-server` at {} reports version {:?} ({}), not {expected}: {install}",
                path.display(),
                version.trim(),
                output.status
            )));
        }
        Ok(())
    }

    /// Whether `path` carries the `com.apple.quarantine` extended attribute (SEC1).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn is_quarantined(path: &Path) -> bool {
        use std::os::unix::ffi::OsStrExt;
        extern "C" {
            fn getxattr(
                path: *const std::ffi::c_char,
                name: *const std::ffi::c_char,
                value: *mut std::ffi::c_void,
                size: usize,
                position: u32,
                options: std::ffi::c_int,
            ) -> isize;
        }
        let Ok(c_path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: both strings are NUL-terminated; a null value buffer of size 0 asks only for
        // the attribute's size.
        let size = unsafe {
            getxattr(
                c_path.as_ptr(),
                c"com.apple.quarantine".as_ptr(),
                std::ptr::null_mut(),
                0,
                0,
                0,
            )
        };
        size >= 0
    }

    /// Start the server binary, ideally with systemd-run. If systemd (--user) is not available,
    /// we will run the binary as a daemon.
    async fn start_binary(cuda_id: u32, path: &Path) -> Result<Child, CudaClientError> {
        let mut cmd = Command::new(path);
        cmd.env("CUDA_VISIBLE_DEVICES", cuda_id.to_string());

        // zk-miner: no stdin. The server reads none, and an inherited one is the caller's own (for
        // zk-miner's SP1 worker, the read end of the miner's command pipe), which another process
        // that can open the server could then duplicate out of it.
        cmd.kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| CudaClientError::new_connect(e, "Could not start `sp1-gpu-server`"))
    }

    // If the server binary is not found in the path, or if it the version is not compatible,
    // download the server binary from the release page.
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    async fn maybe_download_server(path: &Path) -> Result<(), CudaClientError> {
        // Check if the server binary is in the path.
        let mut download = false;
        if !path.exists() {
            // If the path doesnt exist then there shouldnt be any instances of the server running.
            download = true;
        } else {
            let version = Command::new(path).arg("--version").output().await.map_err(|e| {
                CudaClientError::new_download_io(e, "Could not check `sp1-gpu-server` version")
            })?;

            let version = String::from_utf8_lossy(&version.stdout);
            tracing::debug!("sp1-gpu-server version: {}", version);

            // If the version is not compatible, stop all instances of the server
            // and download the new version.
            if version.trim() != sp1_primitives::SP1_CRATE_VERSION {
                download = true;

                // Stop *ALL* services, so we can replace it with a new version.
                //
                // NOTE: If a user is running a CUDA prover, across different versions,
                // on the same machine, this will cause other instances to crash!
                #[cfg(target_os = "linux")]
                {
                    let mut cmd = Command::new("systemctl");
                    cmd.arg("--user").arg("stop").arg(r#"sp1-gpu-server-\*"#);

                    let _ = cmd.status().await.map_err(|e| {
                        CudaClientError::new_download_io(e, "Could not stop `sp1-gpu-server`")
                    })?;
                }
            }
        }

        // The release published for download is a Linux x86-64 CUDA build. Elsewhere, and for any
        // other build of the server, it must already be installed, built from source.
        if download && (!cfg!(target_os = "linux") || server_name() != DEFAULT_SERVER_NAME) {
            return Err(CudaClientError::Unexpected(format!(
                "no `sp1-gpu-server` {} at {}: there is no release to download for this \
                 platform, so build it from source (`cargo install sp1-gpu-server`) and place it \
                 there",
                sp1_primitives::SP1_CRATE_VERSION,
                path.display()
            )));
        }

        if download {
            tracing::debug!("Downloading `sp1-gpu-server`");

            let version = format!("v{}", sp1_primitives::SP1_CRATE_VERSION);
            let repo = "succinctlabs/sp1";
            let static_url = format!("https://github.com/{repo}/releases/download");
            let asset_name = format!("sp1_gpu_server_{version}_x86_64.tar.gz");

            // Create the tar file were going to extract from.
            let tar_file = path.with_extension("tar.gz");

            // Ensure that the `.sp1` directory exists.
            tokio::fs::create_dir_all(path.parent().expect("path has no parent")).await.map_err(
                |e| CudaClientError::new_download_io(e, "Could not create `.sp1` directory"),
            )?;

            let mut file = tokio::fs::File::create(&tar_file).await.map_err(|e| {
                CudaClientError::new_download_io(e, "Could not create `sp1-gpu-server` tar file")
            })?;

            // Download the release, use a token if it exists for private releases.
            let bytes = match std::env::var("DEV_GITHUB_TOKEN").ok() {
                Some(token) => download_with_auth(&version, repo, &token, &asset_name).await,
                None => {
                    // Create the static url of the release that we expect to exist.
                    let url = format!("{static_url}/{version}/{asset_name}");

                    // Download the release.
                    let client = reqwest::Client::new();
                    let response =
                        client.get(url).send().await.map_err(CudaClientError::Download)?;

                    if !response.status().is_success() {
                        return Err(CudaClientError::Unexpected(format!(
                            "Failed to download CUDA server: {}",
                            response.text().await.expect("failed to read response text")
                        )));
                    }

                    response.bytes().await.map_err(CudaClientError::Download)
                }
            }?;

            file.write_all(&bytes).await.map_err(|e| {
                CudaClientError::new_download_io(e, "Could not write `sp1-gpu-server` tar file")
            })?;

            // Extract the tar file.
            let mut cmd = Command::new("tar");
            cmd.arg("-xzf")
                .arg(&tar_file)
                .arg("-C")
                .arg(path.parent().expect("path has no parent"));

            cmd.status().await.map_err(|e| {
                CudaClientError::new_download_io(e, "Could not extract `sp1-gpu-server` tar file")
            })?;

            // Remove the tar file.
            tokio::fs::remove_file(tar_file).await.map_err(|e| {
                CudaClientError::new_download_io(e, "Could not remove `sp1-gpu-server` tar file")
            })?;
        }

        Ok(())
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    async fn download_with_auth(
        tag: &str,
        repo: &str,
        token: &str,
        asset_name: &str,
    ) -> Result<bytes::Bytes, CudaClientError> {
        tracing::trace!("downloading with auth");

        // 1. Find the release by tag
        #[derive(serde::Deserialize)]
        struct Release {
            assets: Vec<Asset>,
        }
        #[derive(serde::Deserialize)]
        struct Asset {
            id: u64,
            name: String,
        }

        let api = format!("https://api.github.com/repos/{repo}");
        let client = reqwest::Client::builder()
            .user_agent("sp1-cuda-downloader")
            .build()
            .expect("failed to build reqwest client");

        let release: Release = client
            .get(format!("{api}/releases/tags/{tag}"))
            .bearer_auth(token)
            .send()
            .await
            .map_err(CudaClientError::Download)?
            .error_for_status()
            .map_err(CudaClientError::Download)?
            .json()
            .await
            .map_err(CudaClientError::Download)?;

        let asset_id = release
            .assets
            .into_iter()
            .find(|a| a.name == asset_name)
            .ok_or_else(|| {
                CudaClientError::Unexpected(format!(
                    "asset {asset_name} not found in release {tag}"
                ))
            })?
            .id;

        // 2. Download the binary content
        let bytes = client
            .get(format!("{api}/releases/assets/{asset_id}"))
            .bearer_auth(token)
            .header(reqwest::header::ACCEPT, "application/octet-stream")
            .send()
            .await
            .map_err(CudaClientError::Download)?
            .error_for_status()
            .map_err(CudaClientError::Download)?
            .bytes()
            .await
            .map_err(CudaClientError::Download)?;

        Ok(bytes)
    }

    /// The name of the systemd unit for the given CUDA device id.
    fn unit_name(cuda_id: u32) -> String {
        format!("sp1-gpu-server-{cuda_id}")
    }
}

#[cfg(not(any(target_arch = "x86_64", all(target_os = "macos", target_arch = "aarch64"))))]
mod native {
    use crate::CudaClientError;
    use tokio::process::Child;

    pub(crate) async fn start_server(cuda_id: u32) -> Result<Child, CudaClientError> {
        panic!("Unsupported architecture for CUDA server: {}", std::env::consts::ARCH);
    }
}

pub(crate) use native::start_server;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use native::{check_installed_server, METAL_SERVER_NAME};

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::native::is_quarantined;
    use super::*;
    use std::{os::unix::fs::PermissionsExt, path::PathBuf};

    /// A directory of its own for each test, under the system temporary directory.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sp1-cuda-v0-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A stand-in server at `dir/name` whose `--version` prints `version`.
    fn fake_server(dir: &std::path::Path, version: &str) -> PathBuf {
        let path = dir.join(METAL_SERVER_NAME);
        std::fs::write(&path, format!("#!/bin/sh\necho '{version}'\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
    }

    #[test]
    fn missing_server_is_an_error_and_nothing_is_downloaded() {
        let dir = scratch("missing");
        let path = dir.join(METAL_SERVER_NAME);
        let err = rt().block_on(check_installed_server(&path)).unwrap_err().to_string();
        assert!(err.contains("no release to download for macOS"), "{err}");
        assert!(err.contains(&path.display().to_string()), "{err}");
        // No tarball or binary appeared: nothing was fetched.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn server_of_another_version_is_refused() {
        let dir = scratch("other-version");
        let path = fake_server(&dir, "0.0.0-not-this-one");
        let err = rt().block_on(check_installed_server(&path)).unwrap_err().to_string();
        assert!(err.contains("0.0.0-not-this-one"), "{err}");
        assert!(err.contains(sp1_primitives::SP1_CRATE_VERSION), "{err}");
        // Still the same one file: not replaced, not downloaded over.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// SEC1: a quarantined server is named as such (macOS kills it before it prints a
    /// version), and nothing strips the attribute.
    #[test]
    fn a_quarantined_server_is_reported_as_quarantined() {
        let dir = scratch("quarantined");
        // An ad-hoc signed Mach-O, as the server is: a copy of this test binary.
        let path = dir.join(METAL_SERVER_NAME);
        std::fs::copy(std::env::current_exe().unwrap(), &path).unwrap();
        let status = std::process::Command::new("/usr/bin/xattr")
            .args(["-w", "com.apple.quarantine", "0081;6b05b36a;Safari;"])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        assert!(is_quarantined(&path));
        let err = rt().block_on(check_installed_server(&path)).unwrap_err().to_string();
        assert!(err.contains("com.apple.quarantine"), "{err}");
        assert!(is_quarantined(&path), "the attribute must not be removed");
        std::fs::remove_dir_all(dir).unwrap();
        // A file without the attribute is not reported.
        let dir = scratch("not-quarantined");
        let path = fake_server(&dir, "x");
        assert!(!is_quarantined(&path));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn server_of_this_version_is_accepted() {
        let dir = scratch("this-version");
        let path = fake_server(&dir, sp1_primitives::SP1_CRATE_VERSION);
        rt().block_on(check_installed_server(&path)).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
