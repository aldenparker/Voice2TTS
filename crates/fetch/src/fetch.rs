//! Downloading things, once, verifiably.
//!
//! Four kinds of thing arrive over the network in the life of an install:
//! Piper voices, the ONNX Runtime shared library, converted translation pairs
//! and — on Windows — the CUDA runtime. In 0.7 each had its own downloader, and
//! they disagreed about almost everything: two verified a checksum and two did
//! not, three wrote directly to the destination, and `updater.py:331` ran an
//! installer whose `.sha256` was simply absent.
//!
//! # The three rules
//!
//! **A checksum is not optional.** [`Wanted`] cannot be built without saying
//! how the file will be checked, so "it did not publish a hash so we skipped
//! verification" is not a sentence this codebase can say by accident. The one
//! file that genuinely has no usable digest -- a Piper voice config, which
//! Hugging Face stores as a git blob and reports a SHA-1 of -- goes through
//! [`Wanted::proved_by_use`], which requires naming the thing that proves it
//! instead. A `grep` for that constructor finds every such case; a `grep` for
//! an empty string would not.
//!
//! **Nothing is written where it will be read until it is whole.** Downloads go
//! to `<name>.part` and are renamed only after the hash matches, so an
//! interrupted fetch leaves nothing that looks installed. 0.7's voice download
//! wrote in place and a cancelled one left a truncated `.onnx` that passed its
//! is-it-there check for ever after.
//!
//! **Already correct is not a download.** A file whose hash already matches is
//! left alone and reported as such, which is what makes running setup twice
//! free.

use std::fs;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use md5::Md5;
use sha2::{Digest as _, Sha256};

/// How much is read from the network at a time.
///
/// Large enough that the syscall overhead disappears, small enough that a
/// progress line moves on a slow connection.
const CHUNK: usize = 64 * 1024;

/// How a downloaded file is known to be the right one.
///
/// # Why this is a type and not an empty string
///
/// Because an empty checksum is a hole that looks exactly like a checksum. The
/// only way to skip verification here is to name the thing that verifies it
/// instead, in a sentence that ends up in the log — so a reviewer sees a claim
/// rather than a blank, and a `grep` for the second variant finds every one of
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Checked {
    /// Against a published SHA-256. What almost everything uses.
    Against(String),
    /// Against a published MD5, because that is all the source publishes.
    ///
    /// Piper's `voices.json` is the case. MD5 is not a defence against a
    /// hostile mirror, and it was never meant as one here: it catches the
    /// truncated download and the proxy error page, which is what a digest
    /// check is for, and it is the digest the source actually publishes —
    /// better than none, honest about what it is.
    AgainstMd5(String),
    /// By using it, because no usable digest is published for this file.
    ///
    /// The Piper voice configs are the case: Hugging Face stores small files as
    /// ordinary git blobs and reports a SHA-**1** of the git object, which is a
    /// digest of something else entirely. They are proved by being parsed and
    /// then by the voice being loaded, which is a stronger claim than a hash —
    /// see [`crate::library`].
    ByUsing {
        /// What proves it, for the log and for whoever reads this next.
        how: &'static str,
    },
}

/// One file to fetch: where from, where to, and how it will be checked.
///
/// Built by [`Wanted::new`] or [`Wanted::proved_by_use`]. There is no
/// constructor that omits both, which is the whole point of the type.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Wanted {
    url: String,
    to: PathBuf,
    checked: Checked,
}

impl Wanted {
    /// Describe a file to fetch, and the digest it must have.
    ///
    /// `sha256` is the lowercase hex digest. Case and surrounding space are
    /// forgiven, because it is usually pasted from a release page.
    #[must_use]
    pub fn new<U: Into<String>>(url: U, to: PathBuf, sha256: &str) -> Self {
        Self {
            url: url.into(),
            to,
            checked: Checked::Against(sha256.trim().to_lowercase()),
        }
    }

    /// Describe a file to fetch, and the MD5 it must have.
    ///
    /// For sources that publish nothing stronger — see [`Checked::AgainstMd5`].
    #[must_use]
    pub fn new_md5<U: Into<String>>(url: U, to: PathBuf, md5: &str) -> Self {
        Self {
            url: url.into(),
            to,
            checked: Checked::AgainstMd5(md5.trim().to_lowercase()),
        }
    }

    /// Describe a file that no usable digest is published for.
    ///
    /// A second constructor rather than an empty string, so the only way to
    /// skip the hash is to write down what proves the file instead — and that
    /// sentence ends up in the log. See [`Checked::ByUsing`].
    #[must_use]
    pub fn proved_by_use<U: Into<String>>(url: U, to: PathBuf, how: &'static str) -> Self {
        Self {
            url: url.into(),
            to,
            checked: Checked::ByUsing { how },
        }
    }

    /// Where it comes from.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Where it goes.
    #[must_use]
    pub fn to(&self) -> &Path {
        &self.to
    }

    /// How it will be checked.
    #[must_use]
    pub const fn checked(&self) -> &Checked {
        &self.checked
    }

    /// What it must hash to, or the empty string when nothing does.
    #[must_use]
    pub fn sha256(&self) -> &str {
        match self.checked {
            Checked::Against(ref digest) => digest,
            Checked::AgainstMd5(_) | Checked::ByUsing { .. } => "",
        }
    }
}

/// How far a download has got.
///
/// Reported by [`one_reporting`] every megabyte or so, so a page can show a
/// number instead of a word. `total` is what the server said the file is,
/// when it said; a server that does not send a length still gets a count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Progress {
    done: u64,
    total: Option<u64>,
}

impl Progress {
    /// This many bytes so far, of this many in all when known.
    #[must_use]
    pub const fn new(done: u64, total: Option<u64>) -> Self {
        Self { done, total }
    }

    /// Bytes written so far.
    #[must_use]
    pub const fn done(&self) -> u64 {
        self.done
    }

    /// Bytes in all, when the server said.
    #[must_use]
    pub const fn total(&self) -> Option<u64> {
        self.total
    }
}

/// How often progress is reported: every megabyte, which is a few times a
/// second on a fast line and every few seconds on a slow one — a rate a
/// person can read without the number blurring.
const REPORT_EVERY: u64 = 1024 * 1024;

/// What happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fetched {
    /// It was already there and already correct.
    AlreadyHad,
    /// It was downloaded and verified.
    Downloaded,
}

/// Why a download did not produce a usable file.
#[derive(Debug, thiserror::Error)]
pub enum FetchFault {
    /// The request failed, or the server said no.
    #[error("cannot download {url}: {why}")]
    Network {
        /// What was asked for.
        url: String,
        /// What the client said.
        why: String,
    },
    /// Something on this machine would not let the file be written.
    #[error("{path} cannot be written: {why}")]
    Storage {
        /// Which file.
        path: String,
        /// What the filesystem said.
        why: String,
    },
    /// The bytes arrived and are not the bytes that were asked for.
    ///
    /// A truncated download, a proxy serving an error page as the file, or a
    /// mirror serving a different version. All three are indistinguishable
    /// without this check and all three produce a file that fails much later
    /// in a way nobody can trace back here.
    #[error(
        "{url} does not match its published checksum. Expected {wanted}, got {got}. \
         Nothing has been installed."
    )]
    WrongFile {
        /// What was asked for.
        url: String,
        /// The published digest.
        wanted: String,
        /// What actually arrived.
        got: String,
    },
    /// The archive arrived and does not contain what it was supposed to.
    #[error("{archive} does not contain {wanted}{damage}")]
    NotInArchive {
        /// Which archive.
        archive: String,
        /// What was being looked for.
        wanted: String,
        /// What could not even be looked at, as a sentence — empty when the
        /// archive read cleanly. A member the zip reader refused might have
        /// *been* the wanted file, and "does not contain" alone would send
        /// somebody looking at the wrong end of the problem.
        damage: String,
    },
}

/// Fetch one file, verify it, and put it where it belongs.
///
/// # Errors
///
/// [`FetchFault`] naming the URL or the path. A file that fails verification
/// is deleted rather than left as a `.part`, because a half-download somebody
/// finds later is a bug report about the wrong thing.
pub fn one(wanted: &Wanted) -> Result<Fetched, FetchFault> {
    one_reporting(wanted, &|_progress| {})
}

/// [`one`], reporting how far it has got as it goes.
///
/// `report` is called with the byte count every megabyte or so, and once at
/// the end. It is not called at all when the file was already here.
///
/// # Errors
///
/// As [`one`].
pub fn one_reporting(
    wanted: &Wanted,
    report: &dyn Fn(Progress),
) -> Result<Fetched, FetchFault> {
    match *wanted.checked() {
        Checked::Against(ref digest) => {
            if let Ok(existing) = digest_of(wanted.to())
                && existing.sha256 == *digest
            {
                tracing::debug!(file = %wanted.to().display(), "already have it");
                return Ok(Fetched::AlreadyHad);
            }
        }
        Checked::AgainstMd5(ref digest) => {
            if let Ok(existing) = digest_of(wanted.to())
                && existing.md5 == *digest
            {
                tracing::debug!(file = %wanted.to().display(), "already have it");
                return Ok(Fetched::AlreadyHad);
            }
        }
        // Nothing to compare against, so "is it there" is the only question
        // this function can answer. Whatever `how` names is what actually
        // proves it, and that happens after this returns.
        Checked::ByUsing { how } => {
            if wanted.to().is_file() {
                tracing::debug!(file = %wanted.to().display(), how, "already have it");
                return Ok(Fetched::AlreadyHad);
            }
        }
    }

    if let Some(parent) = wanted.to().parent() {
        fs::create_dir_all(parent).map_err(|why| FetchFault::Storage {
            path: parent.display().to_string(),
            why: why.to_string(),
        })?;
    }

    // A partial file must never be mistaken for an installed one, so it does
    // not have the installed one's name until it is whole and correct.
    let partial = wanted.to().with_extension("part");
    tracing::info!(url = wanted.url(), to = %wanted.to().display(), "downloading");

    let got = stream_to(wanted.url(), &partial, report)?;
    match *wanted.checked() {
        Checked::Against(ref digest) => {
            if got.sha256 != *digest {
                let _ignored = fs::remove_file(&partial);
                return Err(FetchFault::WrongFile {
                    url: wanted.url().to_owned(),
                    wanted: digest.clone(),
                    got: got.sha256,
                });
            }
        }
        Checked::AgainstMd5(ref digest) => {
            if got.md5 != *digest {
                let _ignored = fs::remove_file(&partial);
                return Err(FetchFault::WrongFile {
                    url: wanted.url().to_owned(),
                    wanted: digest.clone(),
                    got: got.md5,
                });
            }
        }
        Checked::ByUsing { how } => {
            tracing::info!(file = %wanted.to().display(), how, "no digest is published; \
                                                               proved by use instead");
        }
    }

    fs::rename(&partial, wanted.to()).map_err(|why| FetchFault::Storage {
        path: wanted.to().display().to_string(),
        why: why.to_string(),
    })?;
    tracing::info!(file = %wanted.to().display(), "installed");
    Ok(Fetched::Downloaded)
}

/// Pull one named member out of a zip archive.
///
/// Used for the ONNX Runtime, which Microsoft publishes as a zip containing a
/// directory tree of which we want exactly one file. The member is matched by
/// its *file name*, not its full path, because the containing directory
/// carries the version and changes every release.
///
/// # Errors
///
/// [`FetchFault`] when the archive cannot be read or does not hold the file.
pub fn from_zip(archive: &Path, name: &str, to: &Path) -> Result<(), FetchFault> {
    let file = fs::File::open(archive).map_err(|why| FetchFault::Storage {
        path: archive.display().to_string(),
        why: why.to_string(),
    })?;
    let mut zip = zip::ZipArchive::new(file).map_err(|why| FetchFault::Storage {
        path: archive.display().to_string(),
        why: why.to_string(),
    })?;

    let mut damaged = 0_usize;
    let mut first_damage = String::new();
    let found = (0..zip.len()).find(|at| match zip.by_index(*at) {
        Ok(member) => member
            .enclosed_name()
            .and_then(|path| path.file_name().map(|n| n == name))
            .unwrap_or(false),
        // Counted, not skipped in silence: a member the reader refuses might
        // have been the one being looked for.
        Err(why) => {
            if damaged == 0 {
                first_damage = why.to_string();
            }
            damaged += 1;
            false
        }
    });
    let Some(at) = found else {
        return Err(FetchFault::NotInArchive {
            archive: archive.display().to_string(),
            wanted: name.to_owned(),
            damage: damage_sentence(damaged, &first_damage),
        });
    };

    let mut member = zip.by_index(at).map_err(|why| FetchFault::Storage {
        path: archive.display().to_string(),
        why: why.to_string(),
    })?;

    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(|why| FetchFault::Storage {
            path: parent.display().to_string(),
            why: why.to_string(),
        })?;
    }
    // Same rule as a download: whole, then named.
    let partial = to.with_extension("part");
    let mut out = fs::File::create(&partial).map_err(|why| FetchFault::Storage {
        path: partial.display().to_string(),
        why: why.to_string(),
    })?;
    std::io::copy(&mut member, &mut out).map_err(|why| FetchFault::Storage {
        path: partial.display().to_string(),
        why: why.to_string(),
    })?;
    drop(out);

    fs::rename(&partial, to).map_err(|why| FetchFault::Storage {
        path: to.display().to_string(),
        why: why.to_string(),
    })?;
    tracing::info!(file = %to.display(), from = %archive.display(), "extracted");
    Ok(())
}

/// Pull every member a rule accepts out of a zip archive, keeping their names.
///
/// For NVIDIA's runtime wheels, which ship a directory of shared libraries
/// whose exact names change with every CUDA release. Naming them here would be
/// guessing, and a guess that is wrong produces a missing library at the moment
/// somebody puts a model on the GPU — which is the worst possible place to find
/// out.
///
/// Returns what was written, in the order it appeared.
///
/// # Errors
///
/// [`FetchFault`] when the archive cannot be read or a member cannot be
/// written. An archive that matched nothing is **not** an error here: the
/// caller knows what it was looking for and can say so better than this can.
pub fn from_zip_all<W: Fn(&str) -> bool>(
    archive: &Path,
    wanted: W,
    into: &Path,
) -> Result<Vec<PathBuf>, FetchFault> {
    let complain = |why: &dyn std::fmt::Display| FetchFault::Storage {
        path: archive.display().to_string(),
        why: why.to_string(),
    };
    let file = fs::File::open(archive).map_err(|why| complain(&why))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|why| complain(&why))?;

    fs::create_dir_all(into).map_err(|why| FetchFault::Storage {
        path: into.display().to_string(),
        why: why.to_string(),
    })?;

    let mut written = Vec::new();
    for at in 0..zip.len() {
        let mut member = zip.by_index(at).map_err(|why| complain(&why))?;
        // `enclosed_name` is what refuses `../` members. A zip that tries to
        // write outside the directory it was extracted into is a zip nobody
        // should be extracting.
        let Some(name) = member.enclosed_name().and_then(|path| {
            path.file_name()
                .map(|found| found.to_string_lossy().into_owned())
        }) else {
            continue;
        };
        if !wanted(&name) {
            continue;
        }

        // Same rule as a download: whole, then named.
        let to = into.join(&name);
        let partial = to.with_extension("part");
        let mut out = fs::File::create(&partial).map_err(|why| FetchFault::Storage {
            path: partial.display().to_string(),
            why: why.to_string(),
        })?;
        std::io::copy(&mut member, &mut out).map_err(|why| FetchFault::Storage {
            path: partial.display().to_string(),
            why: why.to_string(),
        })?;
        out.flush().map_err(|why| FetchFault::Storage {
            path: partial.display().to_string(),
            why: why.to_string(),
        })?;
        drop(out);
        fs::rename(&partial, &to).map_err(|why| FetchFault::Storage {
            path: to.display().to_string(),
            why: why.to_string(),
        })?;
        tracing::debug!(file = %to.display(), "extracted");
        written.push(to);
    }
    Ok(written)
}

/// Pull one named member out of a gzipped tar archive.
///
/// The Linux counterpart of [`from_zip`]. Matched by file name for the same
/// reason: the containing directory carries the version.
///
/// # Errors
///
/// [`FetchFault`] when the archive cannot be read or does not hold the file.
pub fn from_tgz(archive: &Path, name: &str, to: &Path) -> Result<(), FetchFault> {
    let unreadable = |why: std::io::Error| FetchFault::Storage {
        path: archive.display().to_string(),
        why: why.to_string(),
    };

    let file = fs::File::open(archive).map_err(unreadable)?;
    let mut tape = tar::Archive::new(flate2::read::GzDecoder::new(file));

    for member in tape.entries().map_err(unreadable)? {
        let mut member = member.map_err(unreadable)?;
        let matches = member
            .path()
            .ok()
            .and_then(|path| path.file_name().map(|found| found == name))
            .unwrap_or(false);
        if !matches {
            continue;
        }

        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent).map_err(|why| FetchFault::Storage {
                path: parent.display().to_string(),
                why: why.to_string(),
            })?;
        }
        let partial = to.with_extension("part");
        let mut out = fs::File::create(&partial).map_err(|why| FetchFault::Storage {
            path: partial.display().to_string(),
            why: why.to_string(),
        })?;
        std::io::copy(&mut member, &mut out).map_err(|why| FetchFault::Storage {
            path: partial.display().to_string(),
            why: why.to_string(),
        })?;
        drop(out);
        fs::rename(&partial, to).map_err(|why| FetchFault::Storage {
            path: to.display().to_string(),
            why: why.to_string(),
        })?;
        tracing::info!(file = %to.display(), from = %archive.display(), "extracted");
        return Ok(());
    }

    Err(FetchFault::NotInArchive {
        archive: archive.display().to_string(),
        wanted: name.to_owned(),
        damage: String::new(),
    })
}

/// The damage part of a `NotInArchive` message, or nothing.
fn damage_sentence(damaged: usize, first: &str) -> String {
    if damaged == 0 {
        String::new()
    } else {
        format!(" ({damaged} of its members could not be read; the first said: {first})")
    }
}

/// Fetch a small document into memory.
///
/// For the two things that are answers rather than files: a releases index and
/// a digest beside an installer. Bounded, because a URL that turns out to serve
/// a gigabyte should be a message rather than an app that swells until the
/// machine stops.
///
/// # Errors
///
/// [`FetchFault::Network`] naming the URL.
pub fn text(url: &str) -> Result<String, FetchFault> {
    let failed = |why: String| FetchFault::Network {
        url: url.to_owned(),
        why,
    };
    let response = ureq::get(url)
        // GitHub refuses a request with no user agent, and a request that does
        // not say who it is is a request nobody can rate-limit fairly.
        .header("User-Agent", USER_AGENT)
        .call()
        .map_err(|why| failed(why.to_string()))?;
    response
        .into_body()
        .read_to_string()
        .map_err(|why| failed(why.to_string()))
}

/// How this app introduces itself.
const USER_AGENT: &str = concat!("Voice2TTS/", env!("CARGO_PKG_VERSION"));

/// Both digests of what arrived, so whichever one the source publishes can
/// be compared. Computing both costs nothing next to the network.
#[derive(Debug, PartialEq, Eq)]
struct Digests {
    sha256: String,
    md5: String,
}

/// Download to a path, returning what it hashed to.
///
/// Hashed as it is written rather than read back afterwards: the point is to
/// know what arrived, and reading the file back would measure what the disk
/// gave us instead.
fn stream_to(
    url: &str,
    to: &Path,
    report: &dyn Fn(Progress),
) -> Result<Digests, FetchFault> {
    let failed = |why: String| FetchFault::Network {
        url: url.to_owned(),
        why,
    };

    let response = ureq::get(url)
        .call()
        .map_err(|why| failed(why.to_string()))?;
    // The size, when the server says. A redirect chain to a CDN usually does;
    // a chunked response does not, and the count still shows something.
    let total = response
        .headers()
        .get("content-length")
        .and_then(|length| length.to_str().ok())
        .and_then(|length| length.trim().parse::<u64>().ok());
    let mut body = response.into_body().into_reader();
    let mut reported_at = 0_u64;
    report(Progress::new(0, total));

    let mut out = fs::File::create(to).map_err(|why| FetchFault::Storage {
        path: to.display().to_string(),
        why: why.to_string(),
    })?;
    let mut hash = Sha256::new();
    let mut hash_md5 = Md5::new();
    let mut buffer = vec![0_u8; CHUNK];
    let mut done = 0_u64;

    loop {
        let read = body
            .read(&mut buffer)
            .map_err(|why| failed(why.to_string()))?;
        if read == 0 {
            break;
        }
        let chunk = buffer.get(..read).unwrap_or(&[]);
        hash.update(chunk);
        hash_md5.update(chunk);
        out.write_all(chunk).map_err(|why| FetchFault::Storage {
            path: to.display().to_string(),
            why: why.to_string(),
        })?;
        done = done.saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
        if done.saturating_sub(reported_at) >= REPORT_EVERY {
            reported_at = done;
            report(Progress::new(done, total));
        }
    }
    out.flush().map_err(|why| FetchFault::Storage {
        path: to.display().to_string(),
        why: why.to_string(),
    })?;
    report(Progress::new(done, total));

    tracing::debug!(bytes = done, url, "downloaded");
    Ok(Digests {
        sha256: hex(&hash.finalize()),
        md5: hex(&hash_md5.finalize()),
    })
}

/// The digests of a file that is already there, if it is.
fn digest_of(path: &Path) -> Result<Digests, std::io::Error> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut hash_md5 = Md5::new();
    let mut buffer = vec![0_u8; CHUNK];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hash.update(buffer.get(..read).unwrap_or(&[]));
        hash_md5.update(buffer.get(..read).unwrap_or(&[]));
    }
    Ok(Digests {
        sha256: hex(&hash.finalize()),
        md5: hex(&hash_md5.finalize()),
    })
}

/// Lowercase hex, which is how every release page writes a digest.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        // `write!` to a String cannot fail; the result is discarded rather
        // than unwrapped so no panic path exists at all.
        let _ignored = std::fmt::Write::write_fmt(&mut out, format_args!("{byte:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("voice2tts-tests").join("fetch");
        fs::create_dir_all(&dir).expect("a temporary directory");
        let path = dir.join(name);
        let _ignored = fs::remove_file(&path);
        path
    }

    /// The digest of an empty file, which is a constant everybody recognises.
    const EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    #[test]
    fn a_file_that_is_already_right_is_not_downloaded_again() {
        let path = scratch("already-had");
        fs::write(&path, b"").expect("writable");

        let wanted = Wanted::new("https://example.invalid/never-called", path, EMPTY);
        // The URL is unreachable on purpose: if this tried to download, the
        // test would fail rather than pass slowly.
        assert_eq!(
            one(&wanted).expect("no download needed"),
            Fetched::AlreadyHad
        );
    }

    /// A checksum is not optional, and it is not a `String` the caller may
    /// forget. This is the type-level version of `updater.py:331`, which ran an
    /// installer whose `.sha256` was absent.
    #[test]
    fn a_wanted_file_always_carries_its_checksum() {
        let wanted = Wanted::new("https://example.invalid/x", scratch("x"), "  ABCDEF  ");
        assert_eq!(wanted.sha256(), "abcdef", "trimmed and lowercased");
    }

    /// The message has to say that nothing was installed. A checksum failure
    /// that leaves somebody wondering whether the file is half-written is a
    /// checksum failure that will be ignored.
    #[test]
    fn a_wrong_file_says_nothing_was_installed() {
        let fault = FetchFault::WrongFile {
            url: "https://example.invalid/voice.onnx".to_owned(),
            wanted: EMPTY.to_owned(),
            got: "0000".to_owned(),
        };
        let said = fault.to_string();
        assert!(said.contains("Nothing has been installed"), "{said}");
        assert!(said.contains("voice.onnx"), "{said}");
    }

    #[test]
    fn hex_is_lowercase_and_padded() {
        assert_eq!(hex(&[0x00, 0x0f, 0xff]), "000fff");
    }

    #[test]
    fn the_digest_of_an_empty_file_is_the_one_everybody_knows() {
        let path = scratch("empty");
        fs::write(&path, b"").expect("writable");
        assert_eq!(digest_of(&path).expect("readable").sha256, EMPTY);
    }
}
