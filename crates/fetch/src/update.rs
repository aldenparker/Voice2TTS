//! Finding out whether there is a newer release, and fetching it safely.
//!
//! # The 0.7 bug this is written around
//!
//! `updater.py:331` skipped verification when a release had no `.sha256` file
//! beside its installer — and then ran the installer. The reasoning at the time
//! was that our own workflow always publishes one, so the branch could never be
//! taken. That is exactly the shape of assumption that stops being true: a
//! failed upload step, a hand-made release, a mirror that drops small files.
//!
//! Here a release with nothing to verify against is **not offered**, and the
//! reason is shown. An installer this app cannot check is one somebody can
//! download from the release page themselves, with their browser's own warnings
//! in front of them, and that is a better outcome than us running it quietly.
//!
//! # What is deliberately not automatic
//!
//! Running the installer. This app never elevates anything on its own: it
//! fetches, it verifies, and it tells the interface where the file is. An
//! unsigned program that downloads an executable and runs it elevated is
//! indistinguishable from malware if it does so without being asked.

use std::path::{Path, PathBuf};

use voice2tts_core::version::Version;

use crate::fetch::{self, FetchFault, Wanted};

/// Where releases are published.
const RELEASES: &str = "https://api.github.com/repos/aldenparker/Voice2TTS/releases/latest";

/// The file name suffix that carries a digest.
///
/// One convention, written once. A release asset `Voice2TTS-0.8.1.exe` is
/// verified against `Voice2TTS-0.8.1.exe.sha256`.
const DIGEST: &str = ".sha256";

/// What the check found.
///
/// Five outcomes, and everything past the second is the point: "nothing for
/// this platform", "there is a newer one but it cannot be verified" and "we
/// could not tell" are different from each other and from "no". 0.7 collapsed
/// all of this into a bool and a log line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Update {
    /// This is the newest release.
    UpToDate,
    /// There is a newer one, and it can be verified.
    Ready(Release),
    /// There is a newer one and no asset in it installs on this platform.
    ///
    /// Different from [`Update::Unverifiable`]: nothing went missing — the
    /// release simply carries nothing for this machine, so the sentence must
    /// not talk about checksums.
    NoInstaller {
        /// Which version.
        version: Version,
        /// Where to look by hand.
        page: String,
    },
    /// There is a newer one and it publishes no checksum, or no download
    /// link, for its installer.
    ///
    /// Not offered. The message names the page so somebody can fetch it
    /// themselves if they want to.
    Unverifiable {
        /// Which version.
        version: Version,
        /// Where to get it by hand.
        page: String,
    },
    /// The check could not be made.
    ///
    /// Being offline is the ordinary case and is not a failure worth
    /// interrupting anybody for.
    Unknown {
        /// What went wrong.
        why: String,
    },
}

impl Update {
    /// A sentence for the window.
    #[must_use]
    pub fn describe(&self) -> String {
        match *self {
            Self::UpToDate => "This is the newest release.".to_owned(),
            Self::Ready(ref release) => format!(
                "{} is available — about {} MB.",
                release.version(),
                release.megabytes()
            ),
            Self::NoInstaller { version, ref page } => format!(
                "{version} is available, but its release publishes no installer for \
                 this platform. See {page}."
            ),
            Self::Unverifiable { version, ref page } => format!(
                "{version} is available, and it publishes no checksum or download \
                 link this app can verify, so it will not download it. Get it from \
                 {page} if you want it."
            ),
            Self::Unknown { ref why } => format!("Could not check for updates: {why}"),
        }
    }
}

/// A release that can be fetched and verified.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Release {
    version: Version,
    megabytes: u64,
    url: String,
    digest_url: String,
    name: String,
}

impl Release {
    /// Which version this is.
    #[must_use]
    pub const fn version(&self) -> Version {
        self.version
    }

    /// Roughly how big the installer is.
    #[must_use]
    pub const fn megabytes(&self) -> u64 {
        self.megabytes
    }

    /// The file it installs as.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Download the installer and verify it.
    ///
    /// Returns where it was put. It is **not** run: see the module
    /// documentation.
    ///
    /// # Errors
    ///
    /// [`FetchFault`] naming the URL. A file whose digest does not match is
    /// deleted rather than left where somebody might double-click it.
    pub fn fetch(&self, into: &Path) -> Result<PathBuf, FetchFault> {
        let digest = fetch::text(&self.digest_url)?;
        let expected = first_word(&digest);
        let to = into.join(&self.name);
        fetch::one(&Wanted::new(self.url.clone(), to.clone(), expected))?;
        tracing::info!(version = %self.version, file = %to.display(), "update downloaded");
        Ok(to)
    }
}

/// The first whitespace-separated word of a digest file.
///
/// `sha256sum` writes `<digest>  <filename>`, and a file made by hand often has
/// only the digest. Both are read the same way rather than one of them being a
/// surprise on release day.
fn first_word(text: &str) -> &str {
    text.split_whitespace().next().unwrap_or("")
}

/// Ask whether there is anything newer than what is running.
///
/// Never fails: being offline is the ordinary case, and an app that interrupts
/// somebody mid-conversation because a web request timed out is an app they
/// turn the check off in.
#[must_use]
pub fn check(running: Version) -> Update {
    let body = match fetch::text(RELEASES) {
        Ok(body) => body,
        Err(why) => {
            return Update::Unknown {
                why: why.to_string(),
            };
        }
    };
    read(&body, running)
}

/// Read a releases response, with no network anywhere near it.
///
/// Separated from [`check`] so that every rule below — which asset is the
/// installer, what happens without a digest, how versions compare — is testable
/// against a fixture rather than against whatever is published today.
#[must_use]
pub fn read(body: &str, running: Version) -> Update {
    let release: serde_json::Value = match serde_json::from_str(body) {
        Ok(parsed) => parsed,
        Err(why) => {
            return Update::Unknown {
                why: why.to_string(),
            };
        }
    };

    let tag = release.get("tag_name").and_then(serde_json::Value::as_str);
    let Some(version) = tag.and_then(|text| Version::parse(text).ok()) else {
        return Update::Unknown {
            why: format!("the newest release is tagged {tag:?}, which is not a version"),
        };
    };
    if version <= running {
        return Update::UpToDate;
    }

    let page = release
        .get("html_url")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("the releases page")
        .to_owned();
    let assets: Vec<&serde_json::Value> = release
        .get("assets")
        .and_then(serde_json::Value::as_array)
        .map(|found| found.iter().collect())
        .unwrap_or_default();

    let Some((installer, name)) = assets.iter().copied().find_map(|one| {
        let name = named(one)?;
        is_installer(name).then_some((one, name))
    }) else {
        return Update::NoInstaller { version, page };
    };
    let wanted = format!("{name}{DIGEST}");

    // The rule 0.7 got wrong. No digest published means not offered -- not
    // "download it anyway because our workflow always publishes one".
    let Some(digest) = assets
        .iter()
        .copied()
        .find(|one| named(one) == Some(wanted.as_str()))
    else {
        return Update::Unverifiable { version, page };
    };

    let Some(url) = url_of(installer) else {
        return Update::Unverifiable { version, page };
    };
    let Some(digest_url) = url_of(digest) else {
        return Update::Unverifiable { version, page };
    };

    Update::Ready(Release {
        version,
        megabytes: installer
            .get("size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
            .saturating_div(1_000_000),
        url: url.to_owned(),
        digest_url: digest_url.to_owned(),
        name: name.to_owned(),
    })
}

/// An asset's file name.
fn named(asset: &serde_json::Value) -> Option<&str> {
    asset.get("name").and_then(serde_json::Value::as_str)
}

/// An asset's download URL.
fn url_of(asset: &serde_json::Value) -> Option<&str> {
    asset
        .get("browser_download_url")
        .and_then(serde_json::Value::as_str)
}

/// Whether a file of this name is the thing to install on this platform.
///
/// One rule per platform, and nothing that matches on both: a Linux machine
/// offered a `.exe` would download sixty megabytes it can do nothing with.
fn is_installer(name: &str) -> bool {
    // Through `Path::extension` rather than `ends_with`, so `.EXE` from a
    // hand-made release is still an installer and `Voice2TTS.exe.sha256` is
    // still a digest. A release asset is named by whoever uploaded it.
    let Some(extension) = Path::new(name).extension() else {
        return false;
    };
    let extension = extension.to_string_lossy().to_lowercase();
    if cfg!(target_os = "windows") {
        extension == "exe"
    } else {
        matches!(extension.as_str(), "appimage" | "deb" | "rpm")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(tag: &str, assets: &str) -> String {
        format!(
            r#"{{"tag_name": "{tag}",
                "html_url": "https://example.invalid/releases/{tag}",
                "assets": [{assets}]}}"#
        )
    }

    fn asset(name: &str, size: u64) -> String {
        format!(
            r#"{{"name": "{name}", "size": {size},
                "browser_download_url": "https://example.invalid/{name}"}}"#
        )
    }

    fn installer_name() -> &'static str {
        if cfg!(target_os = "windows") {
            "Voice2TTS-0.9.0.exe"
        } else {
            "Voice2TTS-0.9.0.AppImage"
        }
    }

    #[test]
    fn a_newer_release_with_a_digest_is_offered() {
        let body = release(
            "v0.9.0",
            &format!(
                "{}, {}",
                asset(installer_name(), 64_000_000),
                asset(&format!("{}{DIGEST}", installer_name()), 96)
            ),
        );
        let found = read(&body, Version::new(0, 8, 0));
        let Update::Ready(ready) = found else {
            panic!("a verifiable release should be offered: {found:?}");
        };
        assert_eq!(ready.version(), Version::new(0, 9, 0));
        assert_eq!(ready.megabytes(), 64);
        assert_eq!(ready.name(), installer_name());
    }

    /// The 0.7 bug, as a test. A release with no checksum beside its installer
    /// must not be downloaded — 0.7 skipped verification and ran it.
    #[test]
    fn a_release_with_no_checksum_is_not_offered() {
        let body = release("v0.9.0", &asset(installer_name(), 64_000_000));
        let found = read(&body, Version::new(0, 8, 0));
        assert!(matches!(found, Update::Unverifiable { .. }), "{found:?}");
        assert!(
            found.describe().contains("will not download"),
            "{}",
            found.describe()
        );
    }

    /// And it names where to get it by hand, because refusing to do something
    /// without saying what to do instead is just a dead end.
    #[test]
    fn the_refusal_names_the_page() {
        let body = release("v0.9.0", &asset(installer_name(), 1));
        let found = read(&body, Version::new(0, 8, 0));
        assert!(found.describe().contains("example.invalid"), "{found:?}");
    }

    #[test]
    fn the_current_version_is_up_to_date() {
        let body = release("v0.8.0", &asset(installer_name(), 1));
        assert_eq!(read(&body, Version::new(0, 8, 0)), Update::UpToDate);
    }

    /// An older release on the page — a re-tag, or a rollback — must not be
    /// offered as an update.
    #[test]
    fn an_older_release_is_not_an_update() {
        let body = release("v0.7.0", &asset(installer_name(), 1));
        assert_eq!(read(&body, Version::new(0, 8, 0)), Update::UpToDate);
    }

    /// The ten-versus-nine bug, through the whole path this time.
    #[test]
    fn zero_ten_is_newer_than_zero_nine() {
        let body = release(
            "v0.10.0",
            &format!(
                "{}, {}",
                asset(installer_name(), 1),
                asset(&format!("{}{DIGEST}", installer_name()), 96)
            ),
        );
        assert!(
            matches!(read(&body, Version::new(0, 9, 0)), Update::Ready(_)),
            "0.10.0 should be newer than 0.9.0"
        );
    }

    /// A tag nobody can read is "we could not tell", not "you are up to date".
    /// Telling somebody they are current when the check failed is the lie that
    /// keeps them on a broken version.
    #[test]
    fn an_unreadable_tag_is_unknown_rather_than_up_to_date() {
        let body = release("nightly", &asset(installer_name(), 1));
        let found = read(&body, Version::new(0, 8, 0));
        assert!(matches!(found, Update::Unknown { .. }), "{found:?}");
    }

    #[test]
    fn nonsense_is_unknown() {
        let found = read("not json at all", Version::new(0, 8, 0));
        assert!(matches!(found, Update::Unknown { .. }), "{found:?}");
    }

    /// A digest file is `<digest>  <filename>` from `sha256sum`, or just the
    /// digest when somebody made it by hand. Both have to work, or a release
    /// fails on the day it is published.
    #[test]
    fn a_digest_file_is_read_either_way() {
        let bare = "d11e403a02bdf5a670c877b3dc56e0e1c8cece6fb30289586314dffdc0a78cb0";
        assert_eq!(first_word(bare), bare);
        assert_eq!(first_word(&format!("{bare}  Voice2TTS.exe\n")), bare);
        assert_eq!(first_word("  \n"), "");
    }

    /// Nothing offers an installer for the other platform. A Linux machine
    /// handed a `.exe` would download sixty megabytes it can do nothing with —
    /// and the outcome is "nothing for this platform", not a complaint about
    /// checksums nobody omitted.
    #[test]
    fn only_this_platforms_installer_counts() {
        let others = if cfg!(target_os = "windows") {
            ["Voice2TTS.AppImage", "voice2tts.deb", "voice2tts.rpm"]
        } else {
            ["Voice2TTS.exe", "Voice2TTS.exe", "Voice2TTS.exe"]
        };
        for name in others {
            let body = release("v0.9.0", &asset(name, 1));
            let found = read(&body, Version::new(0, 8, 0));
            assert!(
                matches!(found, Update::NoInstaller { .. }),
                "{name} was taken for an installer: {found:?}"
            );
        }
    }

    /// A release with nothing for this platform is a different sentence from
    /// a missing checksum: nothing went wrong, there is just nothing to
    /// install here.
    #[test]
    fn a_release_with_no_installer_for_this_platform_says_so() {
        let body = release("v0.9.0", &asset("SHASUMS.txt", 1));
        let found = read(&body, Version::new(0, 8, 0));
        assert!(matches!(found, Update::NoInstaller { .. }), "{found:?}");
        let said = found.describe();
        assert!(said.contains("no installer for this platform"), "{said}");
        assert!(said.contains("example.invalid"), "{said}");
    }

    /// An installer with no download URL is as unfetchable as one with no
    /// digest, and the sentence has to cover both without lying about either.
    #[test]
    fn a_release_with_no_download_link_is_not_offered() {
        let no_url = format!(r#"{{"name": "{}", "size": 1}}"#, installer_name());
        let body = release(
            "v0.9.0",
            &format!(
                "{}, {}",
                no_url,
                asset(&format!("{}{DIGEST}", installer_name()), 96)
            ),
        );
        let found = read(&body, Version::new(0, 8, 0));
        assert!(matches!(found, Update::Unverifiable { .. }), "{found:?}");
        assert!(
            found.describe().contains("checksum or download link"),
            "{}",
            found.describe()
        );
    }

    /// A `.sha256` is never itself the installer, however the assets are
    /// ordered on the page.
    #[test]
    fn a_checksum_file_is_not_an_installer() {
        let body = release(
            "v0.9.0",
            &format!(
                "{}, {}",
                asset(&format!("{}{DIGEST}", installer_name()), 96),
                asset(installer_name(), 5_000_000)
            ),
        );
        let Update::Ready(ready) = read(&body, Version::new(0, 8, 0)) else {
            panic!("the installer should still be found");
        };
        assert_eq!(ready.megabytes(), 5);
    }
}
