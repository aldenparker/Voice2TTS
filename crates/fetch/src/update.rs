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
//!
//! # Why the package kind is an argument
//!
//! A release carries one installer per platform — a Windows setup, a Debian
//! package, an RPM — and only one of them is right for the machine asking. The
//! first version decided with `cfg!(target_os)` inside the matching rule, which
//! on Linux meant "whichever of `.deb` and `.rpm` GitHub lists first": a Fedora
//! machine could be handed the Debian package. Now [`Platform::here`] decides
//! once, at the edge, from `/etc/os-release`, and [`read`] is handed the answer
//! — so every rule in here is testable for every platform from any platform,
//! and the one file read is in one function.

use std::path::{Path, PathBuf};

use voice2tts_core::version::Version;

use crate::fetch::{self, FetchFault, Wanted};

/// Where releases are published.
const RELEASES: &str = "https://api.github.com/repos/aldenparker/Voice2TTS/releases/latest";

/// The file name suffix that carries a digest.
///
/// One convention, written once. A release asset `Voice2TTS-0.8.1-setup.exe`
/// is verified against `Voice2TTS-0.8.1-setup.exe.sha256`.
const DIGEST: &str = ".sha256";

/// Where a Linux says what it is.
const OS_RELEASE: &str = "/etc/os-release";

/// The one file in a release that installs on a machine.
///
/// Three, because the project publishes three: see `.github/workflows/release.yml`.
/// Adding a fourth here breaks [`Package::matches`], [`Package::install_hint`]
/// and [`Platform::from_os_release`], which is the point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Package {
    /// The Inno Setup installer, `*-setup.exe`.
    WindowsInstaller,
    /// A Debian package, for Ubuntu and its family.
    Deb,
    /// An RPM, for Fedora and its family.
    Rpm,
}

impl Package {
    /// Whether a release asset of this name is this kind of package.
    ///
    /// Through `Path::extension` rather than `ends_with`, so `.EXE` from a
    /// hand-made release is still an installer and `Voice2TTS.exe.sha256` is
    /// still a digest. A release asset is named by whoever uploaded it.
    fn matches(self, name: &str) -> bool {
        let Some(extension) = Path::new(name).extension() else {
            return false;
        };
        let extension = extension.to_string_lossy().to_lowercase();
        match self {
            Self::WindowsInstaller => extension == "exe",
            Self::Deb => extension == "deb",
            Self::Rpm => extension == "rpm",
        }
    }

    /// What to do with the downloaded file. This app never does it — see the
    /// module documentation — so the sentence has to be the one a person can
    /// act on, and on Linux that is a command.
    #[must_use]
    pub fn install_hint(self, file: &Path) -> String {
        let name = file.file_name().map_or_else(
            || file.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        match self {
            Self::WindowsInstaller => "Run it yourself when you are ready.".to_owned(),
            Self::Deb => format!("Install it with: sudo apt install ./{name}"),
            Self::Rpm => format!("Install it with: sudo dnf install ./{name}"),
        }
    }

    /// The kind, for a sentence.
    const fn describe(self) -> &'static str {
        match self {
            Self::WindowsInstaller => "a Windows installer",
            Self::Deb => "a Debian package",
            Self::Rpm => "an RPM package",
        }
    }
}

/// What this machine is, as far as installing goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Platform {
    /// One of the kinds the project publishes.
    Packaged(Package),
    /// A Linux the release carries nothing for. `id` is `ID` from
    /// `/etc/os-release` — or `unknown` when there was none — so that the
    /// sentence can name it rather than saying "this platform".
    Unpackaged {
        /// What the distribution calls itself.
        id: String,
    },
}

impl Platform {
    /// This machine, decided once.
    ///
    /// Windows gets the installer. A Linux is read from `/etc/os-release`;
    /// anything else, or a Linux without the file, is unpackaged. The only
    /// place in the app that reads that file.
    #[must_use]
    pub fn here() -> Self {
        if cfg!(target_os = "windows") {
            return Self::Packaged(Package::WindowsInstaller);
        }
        match std::fs::read_to_string(OS_RELEASE) {
            Ok(text) => Self::from_os_release(&text),
            Err(_absent) => Self::Unpackaged {
                id: "unknown".to_owned(),
            },
        }
    }

    /// Decide from the text of an `os-release` file. Pure, so it is tested.
    ///
    /// `ID` first, then each word of `ID_LIKE` in order — so Linux Mint
    /// (`ID_LIKE="ubuntu debian"`) and Rocky (`ID_LIKE="rhel centos fedora"`)
    /// land without being named, and a distribution that names neither family
    /// is reported as itself rather than guessed at.
    #[must_use]
    pub fn from_os_release(text: &str) -> Self {
        let field = |key: &str| -> Option<String> {
            text.lines()
                .filter_map(|line| line.split_once('='))
                .find(|(name, _value)| name.trim() == key)
                .map(|(_name, value)| {
                    value.trim().trim_matches('"').trim_matches('\'').to_owned()
                })
        };
        let id = field("ID").filter(|value| !value.is_empty());
        let like = field("ID_LIKE").unwrap_or_default();
        let candidates = id
            .iter()
            .map(String::as_str)
            .chain(like.split_whitespace())
            .map(str::to_lowercase);
        for name in candidates {
            match name.as_str() {
                "debian" | "ubuntu" => return Self::Packaged(Package::Deb),
                "fedora" | "rhel" | "centos" | "suse" | "opensuse" => {
                    return Self::Packaged(Package::Rpm);
                }
                _other => {}
            }
        }
        Self::Unpackaged {
            id: id.unwrap_or_else(|| "unknown".to_owned()),
        }
    }

    /// The platform, for the "nothing for this platform" sentence.
    fn describe(&self) -> String {
        match *self {
            Self::Packaged(kind) => kind.describe().to_owned(),
            Self::Unpackaged { ref id } => format!("{id} (no package is published for it)"),
        }
    }
}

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
        /// What was looked for, or what this machine is, for the sentence.
        platform: String,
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
            Self::NoInstaller {
                version,
                ref page,
                ref platform,
            } => format!(
                "{version} is available, but its release publishes no installer for this \
                 platform — {platform}. See {page}."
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
    package: Package,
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

    /// Which kind of package it is.
    #[must_use]
    pub const fn package(&self) -> Package {
        self.package
    }

    /// What to do with the file once [`Release::fetch`] has put it at `file`.
    #[must_use]
    pub fn install_hint(&self, file: &Path) -> String {
        self.package.install_hint(file)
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

/// Ask whether there is anything newer than what is running, for this machine.
///
/// Never fails: being offline is the ordinary case, and an app that interrupts
/// somebody mid-conversation because a web request timed out is an app they
/// turn the check off in.
#[must_use]
pub fn check(running: Version, platform: &Platform) -> Update {
    let body = match fetch::text(RELEASES) {
        Ok(body) => body,
        Err(why) => {
            return Update::Unknown {
                why: why.to_string(),
            };
        }
    };
    read(&body, running, platform)
}

/// Read a releases response, with no network anywhere near it.
///
/// Separated from [`check`] so that every rule below — which asset is the
/// installer, what happens without a digest, how versions compare — is testable
/// against a fixture rather than against whatever is published today, and for
/// every platform rather than the one the test happens to run on.
#[must_use]
pub fn read(body: &str, running: Version, platform: &Platform) -> Update {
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

    let Platform::Packaged(package) = *platform else {
        return Update::NoInstaller {
            version,
            page,
            platform: platform.describe(),
        };
    };
    let Some((installer, name)) = assets.iter().copied().find_map(|one| {
        let name = named(one)?;
        package.matches(name).then_some((one, name))
    }) else {
        return Update::NoInstaller {
            version,
            page,
            platform: platform.describe(),
        };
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
        package,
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

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOWS: Platform = Platform::Packaged(Package::WindowsInstaller);
    const UBUNTU: Platform = Platform::Packaged(Package::Deb);
    const FEDORA: Platform = Platform::Packaged(Package::Rpm);

    /// Every kind, with the asset name the release workflow gives it.
    const KINDS: [(Platform, &str); 3] = [
        (WINDOWS, "Voice2TTS-0.9.0-setup.exe"),
        (UBUNTU, "voice2tts_0.9.0-1_amd64.deb"),
        (FEDORA, "voice2tts-0.9.0-1.x86_64.rpm"),
    ];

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

    /// A release carrying all three installers and their digests.
    fn full_release(tag: &str) -> String {
        let assets: Vec<String> = KINDS
            .iter()
            .flat_map(|(_platform, name)| {
                [
                    asset(name, 64_000_000),
                    asset(&format!("{name}{DIGEST}"), 96),
                ]
            })
            .collect();
        release(tag, &assets.join(", "))
    }

    /// Each machine is offered its own kind, out of a release carrying all
    /// three — never the first one GitHub happens to list.
    #[test]
    fn each_platform_is_offered_its_own_package() {
        let body = full_release("v0.9.0");
        for (platform, name) in &KINDS {
            let found = read(&body, Version::new(0, 8, 0), platform);
            let Update::Ready(ready) = found else {
                panic!("{platform:?} should be offered a release: {found:?}");
            };
            assert_eq!(ready.version(), Version::new(0, 9, 0));
            assert_eq!(ready.megabytes(), 64);
            assert_eq!(ready.name(), *name, "{platform:?}");
        }
    }

    /// The 0.7 bug, as a test. A release with no checksum beside its installer
    /// must not be downloaded — 0.7 skipped verification and ran it.
    #[test]
    fn a_release_with_no_checksum_is_not_offered() {
        for (platform, name) in &KINDS {
            let body = release("v0.9.0", &asset(name, 64_000_000));
            let found = read(&body, Version::new(0, 8, 0), platform);
            assert!(matches!(found, Update::Unverifiable { .. }), "{found:?}");
            assert!(
                found.describe().contains("will not download"),
                "{}",
                found.describe()
            );
        }
    }

    /// And it names where to get it by hand, because refusing to do something
    /// without saying what to do instead is just a dead end.
    #[test]
    fn the_refusal_names_the_page() {
        let body = release("v0.9.0", &asset("Voice2TTS-0.9.0-setup.exe", 1));
        let found = read(&body, Version::new(0, 8, 0), &WINDOWS);
        assert!(found.describe().contains("example.invalid"), "{found:?}");
    }

    #[test]
    fn the_current_version_is_up_to_date() {
        let body = full_release("v0.8.0");
        assert_eq!(
            read(&body, Version::new(0, 8, 0), &WINDOWS),
            Update::UpToDate
        );
    }

    /// An older release on the page — a re-tag, or a rollback — must not be
    /// offered as an update.
    #[test]
    fn an_older_release_is_not_an_update() {
        let body = full_release("v0.7.0");
        assert_eq!(
            read(&body, Version::new(0, 8, 0), &UBUNTU),
            Update::UpToDate
        );
    }

    /// The ten-versus-nine bug, through the whole path this time.
    #[test]
    fn zero_ten_is_newer_than_zero_nine() {
        let body = full_release("v0.10.0");
        assert!(
            matches!(
                read(&body, Version::new(0, 9, 0), &FEDORA),
                Update::Ready(_)
            ),
            "0.10.0 should be newer than 0.9.0"
        );
    }

    /// A tag nobody can read is "we could not tell", not "you are up to date".
    /// Telling somebody they are current when the check failed is the lie that
    /// keeps them on a broken version.
    #[test]
    fn an_unreadable_tag_is_unknown_rather_than_up_to_date() {
        let body = release("nightly", &asset("Voice2TTS-0.9.0-setup.exe", 1));
        let found = read(&body, Version::new(0, 8, 0), &WINDOWS);
        assert!(matches!(found, Update::Unknown { .. }), "{found:?}");
    }

    #[test]
    fn nonsense_is_unknown() {
        let found = read("not json at all", Version::new(0, 8, 0), &WINDOWS);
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

    /// Nothing offers another platform's package. A Linux machine handed a
    /// `.exe` would download sixty megabytes it can do nothing with, and a
    /// Fedora machine handed the `.deb` would get an error from `dnf` — and
    /// the outcome is "nothing for this platform", not a complaint about
    /// checksums nobody omitted.
    #[test]
    fn only_this_platforms_package_counts() {
        for (platform, _own) in &KINDS {
            for (other, name) in &KINDS {
                if other == platform {
                    continue;
                }
                let body = release("v0.9.0", &asset(name, 1));
                let found = read(&body, Version::new(0, 8, 0), platform);
                assert!(
                    matches!(found, Update::NoInstaller { .. }),
                    "{name} was taken for {platform:?}'s package: {found:?}"
                );
            }
        }
    }

    /// A release with nothing for this platform is a different sentence from
    /// a missing checksum: nothing went wrong, there is just nothing to
    /// install here — and the sentence says what "here" is.
    #[test]
    fn a_release_with_no_package_for_this_platform_says_which() {
        let body = release("v0.9.0", &asset("SHASUMS.txt", 1));
        let found = read(&body, Version::new(0, 8, 0), &FEDORA);
        assert!(matches!(found, Update::NoInstaller { .. }), "{found:?}");
        let said = found.describe();
        assert!(said.contains("no installer for this platform"), "{said}");
        assert!(said.contains("RPM"), "{said}");
        assert!(said.contains("example.invalid"), "{said}");
    }

    /// A distribution the project does not package for is told so by name,
    /// not left to wonder what "this platform" meant.
    #[test]
    fn an_unpackaged_linux_is_told_what_it_is() {
        let arch = Platform::Unpackaged {
            id: "arch".to_owned(),
        };
        let found = read(&full_release("v0.9.0"), Version::new(0, 8, 0), &arch);
        assert!(matches!(found, Update::NoInstaller { .. }), "{found:?}");
        assert!(found.describe().contains("arch"), "{}", found.describe());
    }

    /// An installer with no download URL is as unfetchable as one with no
    /// digest, and the sentence has to cover both without lying about either.
    #[test]
    fn a_release_with_no_download_link_is_not_offered() {
        let name = "Voice2TTS-0.9.0-setup.exe";
        let no_url = format!(r#"{{"name": "{name}", "size": 1}}"#);
        let body = release(
            "v0.9.0",
            &format!("{}, {}", no_url, asset(&format!("{name}{DIGEST}"), 96)),
        );
        let found = read(&body, Version::new(0, 8, 0), &WINDOWS);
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
        let name = "voice2tts_0.9.0-1_amd64.deb";
        let body = release(
            "v0.9.0",
            &format!(
                "{}, {}",
                asset(&format!("{name}{DIGEST}"), 96),
                asset(name, 5_000_000)
            ),
        );
        let Update::Ready(ready) = read(&body, Version::new(0, 8, 0), &UBUNTU) else {
            panic!("the installer should still be found");
        };
        assert_eq!(ready.megabytes(), 5);
    }

    /// What the person is told to do with the file: nothing the app does for
    /// them, and on Linux the exact command.
    #[test]
    fn the_hint_is_a_command_on_linux_and_a_sentence_on_windows() {
        let file = Path::new("/home/x/.local/share/voice2tts/voice2tts_0.9.0-1_amd64.deb");
        assert_eq!(
            Package::Deb.install_hint(file),
            "Install it with: sudo apt install ./voice2tts_0.9.0-1_amd64.deb"
        );
        assert!(
            Package::Rpm
                .install_hint(Path::new("voice2tts-0.9.0-1.x86_64.rpm"))
                .contains("dnf install ./voice2tts-0.9.0-1.x86_64.rpm")
        );
        assert!(
            Package::WindowsInstaller
                .install_hint(Path::new(r"C:\x\Voice2TTS-0.9.0-setup.exe"))
                .contains("Run it yourself")
        );
    }

    /// `ID` first, then `ID_LIKE`, quoted or bare, any case; a family member
    /// lands with its family and a stranger is named as itself.
    #[test]
    fn a_distribution_is_read_from_os_release() {
        let cases = [
            ("ID=ubuntu\nID_LIKE=debian\n", UBUNTU),
            ("ID=debian\n", UBUNTU),
            ("ID=linuxmint\nID_LIKE=\"ubuntu debian\"\n", UBUNTU),
            ("ID=fedora\n", FEDORA),
            ("ID=\"rhel\"\nID_LIKE=\"fedora\"\n", FEDORA),
            ("ID=\"rocky\"\nID_LIKE=\"rhel centos fedora\"\n", FEDORA),
            (
                "ID=opensuse-tumbleweed\nID_LIKE=\"suse opensuse\"\n",
                FEDORA,
            ),
            ("ID=Ubuntu\n", UBUNTU),
            (
                "ID=arch\n",
                Platform::Unpackaged {
                    id: "arch".to_owned(),
                },
            ),
            (
                "",
                Platform::Unpackaged {
                    id: "unknown".to_owned(),
                },
            ),
        ];
        for (text, expected) in cases {
            assert_eq!(Platform::from_os_release(text), expected, "{text:?}");
        }
    }
}
