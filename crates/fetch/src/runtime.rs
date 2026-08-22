//! Fetching ONNX Runtime, from Microsoft's own release.
//!
//! *Loading* it — and the token that proves it loaded — lives in
//! `voice2tts-models`, beside `ort`. What lives here is the acquisition
//! half: which release, what it hashes to, and which member of the archive
//! is the library.

use std::path::{Path, PathBuf};

use crate::fetch::{self, FetchFault, Progress, Wanted};

/// The library file name on this platform.
///
/// `pub` because it is the contract between the two halves of one fact: this
/// crate downloads to the name, and `voice2tts-models` opens the same name.
/// Two spellings of it would be a download the loader never finds.
#[cfg(target_os = "windows")]
pub const DYLIB: &str = "onnxruntime.dll";
/// The library file name on this platform.
#[cfg(target_os = "macos")]
pub const DYLIB: &str = "libonnxruntime.dylib";
/// The library file name on this platform.
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
pub const DYLIB: &str = "libonnxruntime.so";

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
    fetch_reporting(into, &|_progress| {})
}

/// [`fetch()`], reporting how far the archive has got.
///
/// # Errors
///
/// As [`fetch()`].
pub fn fetch_reporting(
    into: &Path,
    report: &dyn Fn(Progress),
) -> Result<PathBuf, FetchFault> {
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
    fetch::one_reporting(&Wanted::new(url, archive.clone(), RELEASE.sha256), report)?;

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
