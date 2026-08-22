//! Getting the two engines off the ground, and saying so when they will not.
//!
//! # ONNX Runtime is opened, not linked
//!
//! M0 established that `ort` and `ct2rs` cannot both be linked statically:
//! `ort_sys` and `sentencepiece_sys` each embed protobuf, and they disagree
//! about the C runtime. So `ort` is built with `load-dynamic` and the shared
//! library is opened at startup.
//!
//! That has one sharp edge, also found in M0: **with no library to open, `ort`
//! hangs rather than failing.** The first call sits there using no CPU, and a
//! process that is doing nothing looks exactly like a process that is thinking.
//! It cost twenty minutes of watching Task Manager.
//!
//! [`Onnx::load`] is the answer. It opens the library itself, up front, with a
//! call that returns a `Result` — so a missing runtime is an error naming the
//! file and the places that were searched, before anything else runs.
//!
//! # The token
//!
//! [`Onnx`] is passed to everything that needs ONNX Runtime, and it can only be
//! obtained by successfully loading. It carries no data; it is a receipt.
//! "Somebody remembered to initialise the runtime" becomes a thing the compiler
//! checks rather than a comment at the top of `main`.

use std::env;
use std::path::{Path, PathBuf};

use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::modes::SttDevice;

use crate::fetch::{self, FetchFault, Wanted};

/// Why the ONNX Runtime library could not be opened.
///
/// Exhaustive, like every enum here: the two ways it can be wrong need two
/// different sentences from every caller, and a third way should break their
/// matches on the day it appears.
#[derive(Debug, thiserror::Error)]
pub enum OnnxFault {
    /// Nothing that looked like the library was anywhere we know to look.
    #[error("cannot find {name}. Looked in: {}", .searched.join(", "))]
    NotFound {
        /// The file name for this platform.
        name: &'static str,
        /// Every place that was tried, so the message names a fix.
        searched: Vec<String>,
    },
    /// It was there and would not open.
    #[error("{path} will not load: {why}")]
    WillNotLoad {
        /// The file that was found.
        path: String,
        /// What the loader said.
        why: String,
    },
}

/// Proof that ONNX Runtime is loaded and usable.
///
/// Zero-sized on purpose: it exists to be *required*, not to carry anything.
/// A function that needs the runtime takes one, so forgetting to load it is a
/// compile error instead of a hang.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Onnx;

/// The library file name on this platform.
#[cfg(target_os = "windows")]
const DYLIB: &str = "onnxruntime.dll";
/// The library file name on this platform.
#[cfg(target_os = "macos")]
const DYLIB: &str = "libonnxruntime.dylib";
/// The library file name on this platform.
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
const DYLIB: &str = "libonnxruntime.so";

impl Onnx {
    /// Open ONNX Runtime, looking in the places it is actually shipped.
    ///
    /// In order: `ORT_DYLIB_PATH`, beside the executable, `lib/` beside the
    /// executable, and the data directory the caller passes — which is where
    /// [`fetch()`] puts it on a machine where the installer did not.
    ///
    /// Deliberately **not** the system search path. A version we did not ship
    /// is a version we have not tested, and finding one by accident is how a
    /// working machine becomes an unreproducible bug report.
    ///
    /// # Errors
    ///
    /// [`OnnxFault::NotFound`] listing every place that was tried, or
    /// [`OnnxFault::WillNotLoad`] when a file was there and the loader refused
    /// it.
    pub fn load(also: Option<&Path>) -> Result<Self, OnnxFault> {
        let mut searched = Vec::new();
        for candidate in Self::candidates(also) {
            searched.push(candidate.display().to_string());
            if !candidate.is_file() {
                continue;
            }
            return Self::load_from(&candidate);
        }
        Err(OnnxFault::NotFound {
            name: DYLIB,
            searched,
        })
    }

    /// Open a specific copy of ONNX Runtime.
    ///
    /// # Errors
    ///
    /// [`OnnxFault::WillNotLoad`] when the file is not a usable ONNX Runtime.
    pub fn load_from(path: &Path) -> Result<Self, OnnxFault> {
        match ort::init_from(path) {
            Ok(builder) => {
                // `commit` returns false when an environment was already
                // committed, which is not a failure: the library is loaded
                // either way, and that is the whole claim this type makes.
                let _committed: bool = builder.with_name("voice2tts").commit();
                tracing::info!(runtime = %path.display(), "ONNX Runtime loaded");
                Ok(Self)
            }
            Err(error) => Err(OnnxFault::WillNotLoad {
                path: path.display().to_string(),
                why: error.to_string(),
            }),
        }
    }

    /// Where to look, in order.
    fn candidates(also: Option<&Path>) -> Vec<PathBuf> {
        let mut found = Vec::new();
        if let Some(from_env) =
            env::var_os("ORT_DYLIB_PATH").filter(|value| !value.is_empty())
        {
            found.push(PathBuf::from(from_env));
        }
        if let Some(beside) = env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
        {
            found.push(beside.join(DYLIB));
            found.push(beside.join("lib").join(DYLIB));
        }
        if let Some(alongside) = also {
            found.push(alongside.join(DYLIB));
        }
        found
    }
}

/// The ONNX Runtime release this build is tested against.
///
/// Pinned rather than "latest". `ort` asks the library for API version 17, so
/// anything from 1.17 upwards would answer — but "it should work" and "we ran
/// it" are different claims, and this app has already been bitten by the
/// difference. Moving it is a deliberate change with a test run behind it.
const ONNX_VERSION: &str = "1.27.1";

/// The archive to fetch on this platform, its checksum, and the file inside it.
///
/// The two platforms package the same library differently — Windows a `.zip`
/// with `lib/onnxruntime.dll`, Linux a `.tgz` whose real object is
/// `libonnxruntime.so.1.27.1` with two symlinks pointing at it. The asymmetry
/// is in the archive, not in what we do with it.
struct Release {
    /// The asset name on the release page.
    archive: &'static str,
    /// Its SHA-256, taken from the file that was actually downloaded and run.
    sha256: &'static str,
    /// The member inside it that is the shared library.
    member: &'static str,
}

/// What to fetch on this platform.
#[cfg(target_os = "windows")]
const RELEASE: Release = Release {
    archive: "onnxruntime-win-x64-1.27.1.zip",
    sha256: "2e00414a63fdef0914cd5a5ede6c707844878e0c08e1b6693842f0451b2df2a1",
    member: "onnxruntime.dll",
};

/// What to fetch on this platform.
#[cfg(not(target_os = "windows"))]
const RELEASE: Release = Release {
    archive: "onnxruntime-linux-x64-1.27.1.tgz",
    sha256: "25b1ef1fea1acd210d63f8f24dc870ad6e077795ce1f54876252c6d3803c15af",
    // The unversioned name is a symlink in the archive and a symlink is not a
    // library; the real object carries the version.
    member: "libonnxruntime.so.1.27.1",
};

/// Fetch ONNX Runtime into a directory, if it is not already there.
///
/// This exists because `ort`'s own `download-binaries` does nothing when
/// `load-dynamic` is on — its prebuilt distribution is a static `.lib`, and we
/// need a shared library precisely *because* we cannot link statically beside
/// `CTranslate2`. So the app fetches Microsoft's own release, which is the same
/// file the installer will carry.
///
/// Verified against a checksum taken from the archive that was downloaded and
/// run, not from a manifest beside it: 0.7's updater skipped verification
/// entirely when a `.sha256` was absent, and ran the installer anyway.
///
/// # Errors
///
/// [`FetchFault`] naming the URL or the path.
pub fn fetch(into: &Path) -> Result<PathBuf, FetchFault> {
    let library = into.join(DYLIB);
    if library.is_file() {
        tracing::debug!(file = %library.display(), "ONNX Runtime is already here");
        return Ok(library);
    }

    let url = format!(
        "https://github.com/microsoft/onnxruntime/releases/download/v{ONNX_VERSION}/{}",
        RELEASE.archive
    );
    let archive = into.join(RELEASE.archive);
    fetch::one(&Wanted::new(url, archive.clone(), RELEASE.sha256))?;

    if std::path::Path::new(RELEASE.archive)
        .extension()
        .is_some_and(|kind| kind.eq_ignore_ascii_case("zip"))
    {
        fetch::from_zip(&archive, RELEASE.member, &library)?;
    } else {
        fetch::from_tgz(&archive, RELEASE.member, &library)?;
    }

    // The archive is eighty megabytes and its one useful file is now beside
    // it. Keeping it would double the install for nothing.
    let _ignored = std::fs::remove_file(&archive);
    Ok(library)
}

/// Which device `CTranslate2` will actually use, and what to tell the user.
///
/// Not a question with a static answer. CUDA is "available" only in the sense
/// that the runtime libraries can be opened, and the only honest way to find
/// out is to try. 0.7 asked whether two files existed and called that a GPU.
///
/// Where a model runs.
///
/// This crate's own two-variant answer, so nothing outside `models` ever
/// names a `ct2rs` type: the backend is this crate's dependency, and the day
/// it changes, the damage stays one crate wide. Exhaustive on purpose — a
/// third kind of device is a decision every match site should be forced to
/// make, not inherit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// The processor.
    Cpu,
    /// An NVIDIA card, through the CUDA runtime libraries.
    Cuda,
}

impl Device {
    /// The backend's name for this device.
    ///
    /// `ct2rs::Device` is a `cxx` shim over a C++ enum — an `i32` with named
    /// constants and no exhaustive form — which is exactly why it does not
    /// appear in any signature of ours.
    pub(crate) const fn to_backend(self) -> ct2rs::Device {
        match self {
            Self::Cpu => ct2rs::Device::CPU,
            Self::Cuda => ct2rs::Device::CUDA,
        }
    }
}

/// Degrading is the design, not a fallback: [`SttDevice::Auto`] on a machine
/// with no CUDA runs on the CPU and says nothing, because nothing is wrong.
/// [`SttDevice::Cuda`] on the same machine runs on the CPU and says so loudly,
/// because the user asked for something they did not get.
#[must_use]
pub fn choose_device(asked: SttDevice, cuda_works: bool) -> (Device, Option<Advice>) {
    let wanted = match asked {
        SttDevice::Cpu => false,
        SttDevice::Auto | SttDevice::Cuda => true,
    };
    let on_gpu = wanted && cuda_works;

    // The difference between the two ways of wanting a GPU: `Auto` is a
    // preference and `Cuda` is a request. Only a request that was not honoured
    // is worth saying anything about.
    let insisted = matches!(asked, SttDevice::Cuda);
    let advice = (insisted && !cuda_works).then(|| {
        Advice::serious(
            "The GPU was asked for and the CUDA runtime libraries could not be loaded, so \
             recognition is running on the processor. It will work; it will be slower."
                .to_owned(),
            Where::Advanced,
        )
    });

    (if on_gpu { Device::Cuda } else { Device::Cpu }, advice)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The point of the whole `SttDevice` distinction: asking for the GPU and
    /// silently getting the CPU is the 0.7 behaviour this replaces.
    #[test]
    fn asking_for_cuda_and_not_getting_it_is_said_out_loud() {
        let (device, advice) = choose_device(SttDevice::Cuda, false);
        assert!(matches!(device, Device::Cpu));
        let advice = advice.expect("a request that was not honoured");
        assert!(advice.is_serious(), "{advice}");
    }

    /// And `auto` on the same machine says nothing, because nothing is wrong.
    #[test]
    fn auto_without_a_gpu_is_not_a_problem() {
        let (device, advice) = choose_device(SttDevice::Auto, false);
        assert!(matches!(device, Device::Cpu));
        assert!(advice.is_none(), "{advice:?}");
    }

    #[test]
    fn auto_with_a_gpu_uses_it() {
        let (device, advice) = choose_device(SttDevice::Auto, true);
        assert!(matches!(device, Device::Cuda));
        assert!(advice.is_none());
    }

    /// Choosing the processor is a choice, not a degradation.
    #[test]
    fn asking_for_the_processor_is_honoured_in_silence() {
        let (device, advice) = choose_device(SttDevice::Cpu, true);
        assert!(matches!(device, Device::Cpu), "the GPU was not asked for");
        assert!(advice.is_none());
    }

    /// A missing runtime has to name the places that were tried. "cannot find
    /// onnxruntime.dll" on its own is not something anybody can act on.
    #[test]
    fn a_missing_runtime_says_where_it_looked() {
        let fault = OnnxFault::NotFound {
            name: DYLIB,
            searched: vec!["/one".to_owned(), "/two".to_owned()],
        };
        let said = fault.to_string();
        assert!(said.contains(DYLIB), "{said}");
        assert!(said.contains("/one") && said.contains("/two"), "{said}");
    }
}
