//! Telling espeak-ng where its dictionaries are, rather than hoping.
//!
//! # Why this exists at all
//!
//! espeak-ng is compiled into the binary, but its pronunciation data is not:
//! twelve megabytes of dictionaries, phoneme tables and language definitions
//! that have to be on disk somewhere. `espeak-rs` looks in three places, in
//! this order: the `PIPER_ESPEAKNG_DATA_DIRECTORY` variable, **the current
//! working directory**, and the directory the executable is in.
//!
//! The middle one is a trap. An app started from a directory that happens to
//! contain an `espeak-ng-data` — an unpacked archive, a sibling checkout —
//! silently uses that one, and which copy is speaking depends on where somebody
//! double-clicked from.
//!
//! The third is not enough on Linux. A packaged binary lives in `/usr/bin`, and
//! nothing puts twelve megabytes of data there; it belongs under
//! `/usr/share/voice2tts`. So the search order has to include a place the
//! search order does not know about.
//!
//! # The answer is to decide, and then say so
//!
//! [`point_at_the_data`] works out which copy to use, sets the variable, and
//! returns the path. After it has run, the other two rules cannot fire: the
//! variable is checked first and it is now ours.
//!
//! # `phontab`, not "the directory exists"
//!
//! The check is for the file espeak opens before anything else. A directory
//! with `lang/` and `voices/` and no `phontab` looks complete and fails with
//! `Error processing file '...\phontab'` at the first word — which is what a
//! release build of this app did, while its debug twin worked, because the
//! build staged a different one of the three copies. Proved, not present.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The variable `espeak-rs` reads first.
const POINTER: &str = "PIPER_ESPEAKNG_DATA_DIRECTORY";

/// The directory name espeak looks for inside whatever it is pointed at.
const DIRECTORY: &str = "espeak-ng-data";

/// The file espeak opens before any other. Its absence is the failure.
const FIRST_FILE: &str = "phontab";

/// Why nothing can be pronounced.
#[derive(Debug, thiserror::Error)]
#[error(
    "espeak-ng's pronunciation data ({DIRECTORY}, about 12 MB) is not beside the \
     binary or anywhere else this build looks. Looked in: {searched}. \
     Reinstall, or set {POINTER} to the directory that contains it, then \
     restart Voice2TTS — the choice is made once, at startup."
)]
#[non_exhaustive]
pub struct NoEspeakData {
    /// Everywhere that was tried, in order.
    searched: String,
}

/// Work out which copy of the data to use and point espeak at it.
///
/// Called once, at startup, **before any stage thread exists** — it writes a
/// process-wide environment variable, and doing that while other threads are
/// reading the environment is not sound.
///
/// `also` is the app's own data directory, which is where a portable install
/// keeps everything.
///
/// # Errors
///
/// [`NoEspeakData`] listing everywhere it looked. Not a warning: without this,
/// nothing can be spoken at all, and finding out one utterance at a time is the
/// 0.7 failure this rewrite is named after. The decision is cached for the
/// life of the process — the env write is only sound before stage threads
/// exist — so installing the data after a failure takes effect at the next
/// start, and the message says so.
pub fn point_at_the_data(also: Option<&Path>) -> Result<&'static Path, NoEspeakData> {
    static CHOSEN: OnceLock<Option<PathBuf>> = OnceLock::new();

    let found = CHOSEN.get_or_init(|| {
        let chosen = candidates(also)
            .into_iter()
            .find(|path| holds_the_data(path));
        if let Some(ref path) = chosen {
            #[expect(
                unsafe_code,
                reason = "setting an environment variable is unsound only \
                          alongside other threads reading it; this runs before \
                          any of ours exist, and it is the only way to reach \
                          espeak-rs's own lookup"
            )]
            // SAFETY: called once, at startup, before any stage thread is
            // spawned -- see the doc comment. Nothing else in this process
            // writes the environment, and `espeak-rs` only reads it.
            unsafe {
                std::env::set_var(POINTER, path);
            }
            tracing::info!(data = %path.display(), "espeak-ng pointed at its data");
        }
        chosen
    });

    found.as_deref().ok_or_else(|| NoEspeakData {
        searched: searched_now(also),
    })
}

/// Everywhere the data could be, as one sentence for the failure message.
///
/// Recomputed on every call rather than captured when the choice was made:
/// the first version recorded the list inside the `OnceLock` closure, so
/// every failure after the first reported "nowhere it could reach".
fn searched_now(also: Option<&Path>) -> String {
    let looked: Vec<String> = candidates(also)
        .iter()
        .map(|path| path.display().to_string())
        .collect();
    if looked.is_empty() {
        "nowhere it could reach".to_owned()
    } else {
        looked.join(", ")
    }
}

/// Everywhere the data could be, best first.
fn candidates(also: Option<&Path>) -> Vec<PathBuf> {
    let mut looking = Vec::new();

    // An explicit choice wins. Somebody who set the variable has a reason, and
    // overriding it would be this module doing the thing it exists to prevent.
    if let Some(said) = std::env::var_os(POINTER) {
        looking.push(PathBuf::from(said));
    }

    if let Ok(binary) = std::env::current_exe()
        && let Some(beside) = binary.parent()
    {
        // Beside the binary: a portable copy, and what the Windows installer
        // lays down.
        looking.push(beside.to_path_buf());
        // `/usr/bin/voice2tts` -> `/usr/share/voice2tts`. Where a distribution
        // package puts twelve megabytes of data, and where `/usr/bin` never
        // does.
        if let Some(prefix) = beside.parent() {
            looking.push(prefix.join("share").join("voice2tts"));
        }
    }

    // The app's own data directory, for an install that keeps everything in
    // one place.
    looking.extend(also.map(Path::to_path_buf));
    looking
}

/// Whether this directory really holds usable espeak data.
fn holds_the_data(path: &Path) -> bool {
    let inside = path.join(DIRECTORY);
    inside.join(FIRST_FILE).is_file() && inside.join("lang").is_dir()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("voice2tts-tests").join(name);
        let _ignored = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        dir
    }

    /// The bug this module was written for. A directory with `lang/` and
    /// `voices/` and no `phontab` looks complete and fails at the first word.
    #[test]
    fn a_directory_without_phontab_is_not_the_data() {
        let root = scratch("espeak-incomplete");
        let inside = root.join(DIRECTORY);
        std::fs::create_dir_all(inside.join("lang")).expect("writable");
        std::fs::create_dir_all(inside.join("voices")).expect("writable");
        assert!(
            !holds_the_data(&root),
            "a copy with no phontab was taken for the real one"
        );

        std::fs::write(inside.join(FIRST_FILE), b"not really, but present")
            .expect("writable");
        assert!(holds_the_data(&root), "and with it, it is");
    }

    /// A directory with nothing in it is not the data either, and asking must
    /// not panic on a machine where nothing is installed.
    #[test]
    fn an_empty_directory_is_not_the_data() {
        assert!(!holds_the_data(&scratch("espeak-empty")));
    }

    /// The Linux layout has to be looked in, or a packaged binary in
    /// `/usr/bin` can never find twelve megabytes of data that nothing puts
    /// there.
    #[test]
    fn the_share_directory_is_looked_in() {
        let looked: Vec<String> = candidates(None)
            .iter()
            .map(|path| path.display().to_string().replace('\\', "/"))
            .collect();
        assert!(
            looked.iter().any(|path| path.contains("share/voice2tts")),
            "{looked:?}"
        );
    }

    /// The app's own data directory is a candidate, for a portable install
    /// that keeps everything under one root.
    #[test]
    fn the_data_directory_is_looked_in() {
        let root = scratch("espeak-also");
        let looked = candidates(Some(&root));
        assert!(looked.contains(&root), "{looked:?}");
    }

    /// The failure list is recomputed per call. The first version captured it
    /// inside the `OnceLock` closure, so every failure after the first said
    /// "nowhere it could reach" — a message that was true once, to somebody
    /// else.
    #[test]
    fn the_refusal_lists_real_paths_every_time() {
        let first = searched_now(None);
        let second = searched_now(None);
        assert!(!first.is_empty(), "an empty search list explains nothing");
        assert_ne!(first, "nowhere it could reach", "{first}");
        assert_eq!(
            first, second,
            "the list changed between two identical calls"
        );
    }

    /// The message has to list where it looked. "Not found" on its own is a
    /// dead end, and this is a failure somebody has to fix on their own
    /// machine.
    #[test]
    fn the_refusal_says_where_it_looked() {
        let refused = NoEspeakData {
            searched: "C:/one, C:/two".to_owned(),
        };
        let said = refused.to_string();
        assert!(said.contains("C:/one"), "{said}");
        assert!(said.contains(POINTER), "{said}");
    }
}
