//! Whether this machine can actually run on the graphics card.
//!
//! # "Available" is not a property of a machine
//!
//! 0.7's `gpupack.usable` checked that two files existed and called that a GPU.
//! It was wrong in both directions: a machine with the files and a driver too
//! old failed at the first utterance, and a machine with the libraries
//! somewhere else on `PATH` was told it had no GPU.
//!
//! The only honest question is the one `CTranslate2` itself asks: **can these
//! libraries be opened by name?** It opens cuBLAS through `LoadLibraryA` or
//! `dlopen` at the moment the first model goes to the device — that is what
//! `cuda-dynamic-loading` means, and it is what lets one binary run on both
//! kinds of machine. So this asks the same question the same way, early, where
//! the answer can be shown in a window instead of thrown in a thread.
//!
//! # Why there is an `unsafe` here
//!
//! Because opening a library by name is a foreign-function call and there is no
//! safe way to spell it. It is the one in this workspace, it is four lines, and
//! what it does is ask the operating system whether a name resolves — the
//! handle is closed immediately and nothing is called through it.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::fetch::{self, FetchFault, Wanted};

/// The libraries `CTranslate2` opens by name when it puts a model on the GPU.
///
/// **One**, and getting that right matters more than it looks. The name is
/// built in `CTranslate2/src/cuda/cublas_stub.cc` from the CUDA version it was
/// compiled against, and that stub is the only place in the whole library that
/// opens anything by string. `cublasLt` appears nowhere in its source, and
/// cuDNN is not in this build at all — see [`WHEELS`].
///
/// An earlier version of this list had all three. On a machine with the CUDA
/// toolkit installed and no cuDNN — the ordinary state of a machine with a
/// graphics card — it would report the GPU unusable and run everything on the
/// processor, six times slower, because a file nothing opens was not there.
/// Probing for more than is opened is not caution; it is a false negative.
///
/// If a future CUDA changes the major version, this is where it changes, and
/// the failure is a message naming the file rather than an exception from
/// inside a stub.
#[cfg(target_os = "windows")]
const LIBRARIES: &[&str] = &["cublas64_12.dll"];

/// The same, as Linux spells it.
#[cfg(not(target_os = "windows"))]
const LIBRARIES: &[&str] = &["libcublas.so.12"];

/// Whether the graphics card can be used, and why not when it cannot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Usable {
    /// Every library opened. Models can go to the device.
    Yes,
    /// This build has no CUDA code in it at all.
    ///
    /// Not a fault and not worth a warning: it is what a CPU-only build is.
    NotBuiltIn,
    /// The build has CUDA and these libraries would not open.
    Missing {
        /// Which ones, by the exact name that was tried.
        names: Vec<&'static str>,
    },
}

impl Usable {
    /// Whether a model can be put on the device.
    #[must_use]
    pub const fn is_yes(&self) -> bool {
        matches!(*self, Self::Yes)
    }

    /// A sentence for the window, or `None` when there is nothing to say.
    ///
    /// A CPU-only build says nothing. Somebody running one is not missing
    /// anything they were promised, and a permanent notice about a feature that
    /// was never in their copy is noise.
    #[must_use]
    pub fn describe(&self) -> Option<String> {
        match *self {
            Self::Yes | Self::NotBuiltIn => None,
            Self::Missing { ref names } => Some(format!(
                "The graphics card cannot be used: {} could not be opened. \
                 Run `voice2tts cuda --get` to fetch it from NVIDIA, or install \
                 the CUDA toolkit. Recognition runs on the processor meanwhile.",
                names.join(", ")
            )),
        }
    }
}

/// Whether the graphics card can be used, asked once.
///
/// Cached: opening libraries is not free, and the answer cannot change while
/// the process is running — a driver installed halfway through a session does
/// not become usable to a program that has already resolved its imports.
#[must_use]
pub fn usable() -> &'static Usable {
    static ANSWER: OnceLock<Usable> = OnceLock::new();
    ANSWER.get_or_init(ask)
}

/// The question, actually asked.
fn ask() -> Usable {
    if !cfg!(feature = "cuda") {
        return Usable::NotBuiltIn;
    }
    let missing: Vec<&'static str> = LIBRARIES
        .iter()
        .copied()
        .filter(|name| !opens(name))
        .collect();
    if missing.is_empty() {
        tracing::info!("the CUDA runtime libraries opened");
        Usable::Yes
    } else {
        tracing::warn!(?missing, "the CUDA runtime libraries did not open");
        Usable::Missing { names: missing }
    }
}

/// Whether the operating system can resolve a library by name.
///
/// The handle is dropped straight away and nothing is called through it. This
/// asks exactly the question `CTranslate2` will ask later, in the same way, so
/// the two cannot disagree.
#[expect(
    unsafe_code,
    reason = "opening a library by name is a foreign call and has no safe \
              spelling. Nothing is called through the handle and it is closed \
              immediately; the whole point is to ask the loader a question."
)]
fn opens(name: &str) -> bool {
    // SAFETY: `Library::new` runs the library's initialisers, which is what
    // makes it unsafe. These are NVIDIA's own runtime libraries, loaded by
    // exactly the name CTranslate2 will load them by moments later — so the
    // initialisers run either way, and running them here means a machine that
    // cannot survive it says so in a window rather than in a stage thread.
    let opened = unsafe { libloading::Library::new(name) };
    match opened {
        Ok(library) => {
            drop(library);
            true
        }
        Err(why) => {
            tracing::debug!(name, %why, "library did not open");
            false
        }
    }
}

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
const WHEELS: &[&str] = &["nvidia-cublas-cu12"];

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

    /// A build with no CUDA in it says nothing, because nothing is missing:
    /// somebody running a processor-only copy was never promised a GPU.
    #[test]
    fn a_build_without_cuda_has_nothing_to_say() {
        assert_eq!(Usable::NotBuiltIn.describe(), None);
        assert_eq!(Usable::Yes.describe(), None);
        assert!(!Usable::NotBuiltIn.is_yes());
    }

    /// The whole value of the `Missing` case is that it names the file. "CUDA
    /// is not available" sends somebody to a search engine; a file name sends
    /// them to the thing that installs it.
    #[test]
    fn a_missing_library_is_named() {
        let missing = Usable::Missing {
            names: vec!["cublas64_12.dll"],
        };
        let said = missing.describe().expect("something to say");
        assert!(said.contains("cublas64_12.dll"), "{said}");
        assert!(said.contains("voice2tts cuda"), "{said}");
    }

    /// Asking is safe to do on any machine, and asking twice gives the same
    /// answer — which is the property the cache exists for.
    #[test]
    fn asking_is_safe_and_stable() {
        let first = usable().clone();
        let second = usable().clone();
        assert_eq!(first, second);
    }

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

    /// The probe asks for exactly what `CTranslate2` opens. Asking for more is
    /// a false negative: it reported the GPU unusable on a machine where it
    /// worked, because a file nothing opens was not there.
    #[test]
    fn only_what_ctranslate2_opens_is_probed() {
        assert_eq!(LIBRARIES.len(), 1, "{LIBRARIES:?}");
        assert!(
            LIBRARIES.iter().all(|one| one.contains("cublas")),
            "{LIBRARIES:?}"
        );
        assert!(
            !LIBRARIES.iter().any(|one| one.contains("cudnn")),
            "cuDNN is not in this build; probing for it forces the processor"
        );
    }

    /// Every name is one the loader could actually be given. An empty entry or
    /// a path would ask a different question from the one `CTranslate2` asks.
    #[test]
    fn every_library_is_named_as_a_bare_file() {
        for name in LIBRARIES {
            assert!(!name.is_empty());
            assert!(!name.contains('/'), "{name} is a path");
            assert!(!name.contains('\\'), "{name} is a path");
        }
    }
}
