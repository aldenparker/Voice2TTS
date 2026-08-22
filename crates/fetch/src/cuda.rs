//! Fetching NVIDIA's runtime libraries, from NVIDIA's own wheel.
//!
//! The *probe* — whether the libraries actually open on this machine — lives
//! in `voice2tts-models`, beside the backend that will open them, because
//! answering it means calling the loader. What lives here is the acquisition
//! half: which package, how big, and how to get the libraries out of it.

use std::path::{Path, PathBuf};

use crate::fetch::{self, FetchFault, Wanted};

/// The package NVIDIA publishes the runtime library in.
///
/// # Why this comes from a Python package index
///
/// Because it is the only place NVIDIA publishes the runtime libraries on
/// their own as a plain download. The alternative is a nine-gigabyte toolkit
/// installer, or a driver bundle that varies by card. This is NVIDIA's own
/// wheel, from their own account, fetched over TLS and checked against the
/// digest the index publishes — the same arrangement the voices use.
///
/// It is also what `faster-whisper` tells its users to do, which matters: a
/// machine that works for them works for us, because it is the same
/// `CTranslate2` opening the same file name.
///
/// # There is no cuDNN here, and that was checked rather than assumed
///
/// `CTranslate2` can use cuDNN for exactly one thing: the two 1-D convolutions
/// at the front of Whisper's encoder. It is optional, and with it off the
/// library compiles `conv1d_gpu.cu` instead — im2col followed by a cuBLAS GEMM,
/// which is the standard way to do a convolution and not a stub.
///
/// Three things decided it, in this order:
///
/// 1. **It cannot be fetched.** The only automatable source of cuDNN for
///    Windows is `nvidia-cudnn-cu12`, and that wheel ships eight headers, ten
///    DLLs and **no import library**. `CTranslate2`'s `CMake` does
///    `find_library(cudnn)` and stops with a fatal error without one, so
///    building against it needs NVIDIA's login-gated developer archive — on
///    every machine that builds, for ever. There is no development package on
///    the index either.
/// 2. **It would cost 740 MB** of DLLs on top of cuBLAS, for two layers.
/// 3. **Those two layers are not where the time goes.** Everything after them
///    is attention and GEMM, which cuDNN does not touch — and measured without
///    it, a thirty-second buffer through `base.en` takes 212 ms on the card
///    against 805 ms on sixteen processor threads.
pub const WHEELS: &[&str] = &["nvidia-cublas-cu12"];

/// Roughly how much has to be downloaded, for saying so before it starts.
///
/// The cuBLAS wheel, on Windows, at the version current when this was written.
/// Still a lot, and somebody deserves to know before they agree to it rather
/// than after.
pub const MEGABYTES: u32 = 560;

/// Fetch NVIDIA's runtime libraries and put them beside the binary.
///
/// Beside the binary rather than in the data directory, because that is where
/// the loader looks first on Windows — the same rule `onnxruntime.dll` follows.
/// On Linux the packaged answer is better and this is a fallback: see the
/// README.
///
/// # What it takes, and why not by name
///
/// Every shared library in the wheel, rather than a list of names. The names
/// change with every CUDA release, and a list that is one name out of date
/// produces a library missing at the moment somebody puts a model on the GPU —
/// which is the worst place to find out. See [`fetch::from_zip_all`].
///
/// # Errors
///
/// [`FetchFault`] naming the package or the file. Nothing is left behind on
/// failure except what was already correct.
pub fn fetch(beside: &Path) -> Result<Vec<PathBuf>, FetchFault> {
    let mut written = Vec::new();
    for package in WHEELS {
        let (url, sha256, name) = newest(package)?;
        let archive = beside.join(&name);
        fetch::one(&Wanted::new(url, archive.clone(), &sha256))?;
        written.extend(fetch::from_zip_all(&archive, is_a_library, beside)?);
        // The wheel is half a gigabyte and its useful contents are now beside
        // it. Keeping it would double an install that is already large.
        let _ignored = std::fs::remove_file(&archive);
    }
    tracing::info!(count = written.len(), "CUDA runtime libraries installed");
    Ok(written)
}

/// Whether a file in a wheel is a shared library this platform loads.
fn is_a_library(name: &str) -> bool {
    let lowered = name.to_lowercase();
    if cfg!(target_os = "windows") {
        Path::new(&lowered)
            .extension()
            .is_some_and(|one| one == "dll")
    } else {
        // `libcublas.so.12`, so the extension is the version number. Matched on
        // the stem instead, which is the part that says what it is.
        lowered.contains(".so")
    }
}

/// The newest wheel for this platform: where it is, what it hashes to, and its
/// file name.
///
/// The digest comes from the index rather than from a table here, because a
/// table of hashes against a package that publishes a new version every few
/// weeks is a table that goes stale between releases and fails on a machine
/// nobody can reproduce.
fn newest(package: &str) -> Result<(String, String, String), FetchFault> {
    let body = fetch::text(&format!("https://pypi.org/pypi/{package}/json"))?;
    let index: serde_json::Value =
        serde_json::from_str(&body).map_err(|why| FetchFault::Network {
            url: package.to_owned(),
            why: why.to_string(),
        })?;

    // The tag the wheel's own file name carries. Matching on it is what stops a
    // Linux machine downloading half a gigabyte of Windows DLLs.
    let platform = if cfg!(target_os = "windows") {
        "win_amd64"
    } else {
        "manylinux"
    };

    let found = index
        .get("urls")
        .and_then(serde_json::Value::as_array)
        .and_then(|files| {
            files.iter().find(|file| {
                file.get("filename")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|name| {
                        name.contains(platform)
                            && (cfg!(target_os = "windows") || name.contains("x86_64"))
                    })
            })
        });

    let Some(file) = found else {
        return Err(FetchFault::Network {
            url: package.to_owned(),
            why: format!("no {platform} build is published"),
        });
    };
    let piece = |key: &str, from: &serde_json::Value| {
        from.get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    };
    let digests = file.get("digests").cloned().unwrap_or_default();
    let (Some(url), Some(sha256), Some(name)) = (
        piece("url", file),
        piece("sha256", &digests),
        piece("filename", file),
    ) else {
        return Err(FetchFault::Network {
            url: package.to_owned(),
            why: "the index does not publish a url, a digest and a name".to_owned(),
        });
    };
    Ok((url, sha256, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wheel ships a great deal that is not a library. Taking the wrong
    /// files would fill the install directory with Python.
    #[test]
    fn only_shared_libraries_are_taken() {
        if cfg!(target_os = "windows") {
            assert!(is_a_library("cublas64_12.dll"));
            assert!(is_a_library("CUDNN64_9.DLL"), "case is not a decision");
            assert!(!is_a_library("__init__.py"));
            assert!(!is_a_library("METADATA"));
            assert!(!is_a_library("libcublas.so.12"));
        } else {
            assert!(is_a_library("libcublas.so.12"));
            assert!(is_a_library("libcudnn.so.9"));
            assert!(!is_a_library("__init__.py"));
            assert!(!is_a_library("cublas64_12.dll"));
        }
    }

    /// cuBLAS is fetched and cuDNN is not — see [`WHEELS`] for the three
    /// reasons. A change that adds cuDNN has to change this test, and changing
    /// it means reading why it says what it says.
    #[test]
    fn cublas_is_fetched_and_cudnn_is_not() {
        assert!(
            WHEELS.iter().any(|one| one.contains("cublas")),
            "{WHEELS:?}"
        );
        assert!(
            !WHEELS.iter().any(|one| one.contains("cudnn")),
            "cuDNN cannot be built against from any package that can be fetched"
        );
    }
}
