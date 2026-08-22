//! Where the app keeps its things, on each platform.
//!
//! # A clean break from 0.7
//!
//! 0.8 reads nothing 0.7 wrote and writes nowhere 0.7 wrote, so both can be
//! installed at once and neither can corrupt the other's settings. That is a
//! deliberate cost: nobody's voices carry over. It buys the ability to ship a
//! beta to somebody who is relying on 0.7 to talk to people.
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
#[non_exhaustive]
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
            None => ProjectDirs::from("", "", "Voice2TTS")
                .ok_or(PlacesFault::Nowhere)?
                .data_dir()
                .to_path_buf(),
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

#[cfg(test)]
mod tests {
    use super::*;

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
