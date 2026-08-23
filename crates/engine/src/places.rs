//! Where the app keeps its things, on each platform.
//!
//! # A clean break from 0.7
//!
//! 0.8 reads nothing 0.7 wrote and writes nowhere 0.7 wrote. That is a
//! deliberate cost: nobody's voices or word lists carry over. It buys a settings
//! file with one schema and one parser, and an installer that can remove 0.7's
//! files by name without ever being able to touch ours.
//!
//! # Local, not Roaming — and why the tree ends in `data`
//!
//! On Windows the root is `%LOCALAPPDATA%\Voice2TTS\data`. Local rather than
//! Roaming because the models and voices under it run to hundreds of megabytes,
//! and a roaming profile would try to carry every byte of them from machine to
//! machine at each sign-in — 0.7 kept its caches under `%LOCALAPPDATA%` for
//! exactly that reason. The `data` leaf is not decoration: 0.7's caches were
//! `%LOCALAPPDATA%\Voice2TTS\{whisper,cuda,translate,…}`, so without the leaf
//! our `translate\` would sit where 0.7's translation models did, with a
//! different layout inside. As a sibling, the installer deletes 0.7's
//! directories by name and ours is never on the list.
//!
//! On Linux it is `$XDG_DATA_HOME/voice2tts` (`~/.local/share/voice2tts`).
//!
//! # One override, for everything
//!
//! `VOICE2TTS_DATA` moves the whole tree. That is what makes a portable install
//! possible, and it is what the tests use — a test that writes into the real
//! data directory is a test that behaves differently depending on who ran it
//! last.

use std::path::{Path, PathBuf};

use directories::ProjectDirs;

/// The environment variable that moves everything.
const OVERRIDE: &str = "VOICE2TTS_DATA";

/// Every directory the app uses, resolved once.
///
/// Resolved once and passed down rather than looked up wherever it is needed:
/// a function that consults the environment is a function whose behaviour
/// depends on something the caller cannot see, and there were eleven of those
/// in 0.7.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Places {
    root: PathBuf,
}

/// Why the app cannot work out where to put anything.
#[derive(Debug, thiserror::Error)]
pub enum PlacesFault {
    /// The platform has no user data directory, which on Windows means the
    /// profile is broken and on Linux means neither `$XDG_DATA_HOME` nor
    /// `$HOME` is set.
    #[error(
        "cannot work out where to keep settings and models on this system. \
         Set {OVERRIDE} to a directory the app may write to."
    )]
    Nowhere,
    /// The directory exists and cannot be created or written.
    #[error("{path} cannot be created: {why}")]
    Unwritable {
        /// Which directory.
        path: String,
        /// What the filesystem said.
        why: String,
    },
}

impl Places {
    /// Work out where everything goes, and make sure it is there.
    ///
    /// # Errors
    ///
    /// [`PlacesFault`] when the platform offers nowhere to write, or when what
    /// it offers cannot be created.
    pub fn find() -> Result<Self, PlacesFault> {
        // An empty override is treated as an absent one. Somebody clearing the
        // variable in a shell profile should get the default, not a data
        // directory at the root of the filesystem.
        let chosen = std::env::var_os(OVERRIDE).filter(|value| !value.is_empty());
        let root = match chosen {
            Some(path) => PathBuf::from(path),
            None => platform_default().ok_or(PlacesFault::Nowhere)?,
        };
        Self::at(root)
    }

    /// Use a specific directory as the root. What `VOICE2TTS_DATA` does, and
    /// what a test does.
    ///
    /// # Errors
    ///
    /// [`PlacesFault::Unwritable`] when the tree cannot be created.
    pub fn at(root: PathBuf) -> Result<Self, PlacesFault> {
        let places = Self { root };
        for directory in [
            places.root.clone(),
            places.voices(),
            places.models(),
            places.translations(),
            places.logs(),
        ] {
            std::fs::create_dir_all(&directory).map_err(|why| PlacesFault::Unwritable {
                path: directory.display().to_string(),
                why: why.to_string(),
            })?;
        }
        Ok(places)
    }

    /// The top of the tree. Everything else is under it, so a bug report can
    /// name one path and a support answer can say "delete that".
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The settings file.
    #[must_use]
    pub fn settings(&self) -> PathBuf {
        self.root.join("settings.toml")
    }

    /// Piper voices: `<key>.onnx` and `<key>.onnx.json` side by side.
    #[must_use]
    pub fn voices(&self) -> PathBuf {
        self.root.join("voices")
    }

    /// Converted Whisper models, one directory each.
    #[must_use]
    pub fn models(&self) -> PathBuf {
        self.root.join("models")
    }

    /// The speech detector's file.
    ///
    /// Built on the name `voice2tts-fetch` exports, so the file the first run
    /// fetches and the file the graph loads cannot be spelled differently —
    /// three hand-spelled copies of this string existed before this.
    #[must_use]
    pub fn detector(&self) -> PathBuf {
        self.root.join(voice2tts_fetch::vad::SILERO_FILE)
    }

    /// One directory per translation model.
    #[must_use]
    pub fn translations(&self) -> PathBuf {
        self.root.join("translate")
    }

    /// Where the rotating log goes.
    #[must_use]
    pub fn logs(&self) -> PathBuf {
        self.root.join("logs")
    }

    /// A named recognition model's directory. Does not check it is there —
    /// that is [`voice2tts_models::recognise::Recogniser::load`]'s job, and it
    /// finds out by loading rather than by looking.
    #[must_use]
    pub fn model(&self, name: &str) -> PathBuf {
        self.models().join(name)
    }
}

/// Where the platform says per-user, non-roaming application data goes, with
/// our name on it. See the module documentation for why not the roaming one.
fn platform_default() -> Option<PathBuf> {
    ProjectDirs::from("", "", "Voice2TTS").map(|dirs| dirs.data_local_dir().to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one-way door: once 0.8.0 ships, this is where people's models are.
    /// Local, not Roaming, and under a `data` leaf beside 0.7's caches — the
    /// module documentation says why; this says it has not drifted.
    #[test]
    #[cfg(windows)]
    fn the_default_is_local_app_data_under_a_data_leaf() {
        let root = platform_default().expect("Windows has a local app data folder");
        assert!(root.ends_with(r"Voice2TTS\data"), "{}", root.display());
        let local =
            std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA is set on Windows");
        assert!(
            root.starts_with(local),
            "{} is not under LOCALAPPDATA",
            root.display()
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn the_default_is_the_xdg_data_home() {
        let root = platform_default().expect("a home directory");
        assert!(root.ends_with("voice2tts"), "{}", root.display());
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("voice2tts-tests").join(name);
        let _ignored = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn everything_lives_under_one_root() {
        let root = scratch("places");
        let places = Places::at(root.clone()).expect("a writable temporary directory");

        for path in [
            places.settings(),
            places.voices(),
            places.models(),
            places.translations(),
            places.logs(),
        ] {
            assert!(
                path.starts_with(&root),
                "{} escaped the root",
                path.display()
            );
        }
    }

    /// A fresh install has to be usable, which means the directories exist
    /// before anything tries to write into one.
    #[test]
    fn the_tree_is_created_rather_than_assumed() {
        let root = scratch("places-fresh");
        assert!(!root.exists(), "the fixture starts clean");

        let places = Places::at(root).expect("a writable temporary directory");
        assert!(places.voices().is_dir());
        assert!(places.models().is_dir());
        assert!(places.logs().is_dir());
    }

    #[test]
    fn a_model_is_a_directory_under_models() {
        let places = Places::at(scratch("places-model")).expect("writable");
        assert_eq!(places.model("small.en"), places.models().join("small.en"));
    }

    /// The message has to say what to do. "cannot work out where to keep
    /// settings" on its own leaves somebody with nowhere to go.
    #[test]
    fn nowhere_to_write_names_the_way_out() {
        assert!(
            PlacesFault::Nowhere.to_string().contains(OVERRIDE),
            "{}",
            PlacesFault::Nowhere
        );
    }
}
