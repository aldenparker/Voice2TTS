//! Fetching the Silero voice activity model.
//!
//! *Running* it lives in `voice2tts-models`, beside ONNX Runtime. What lives
//! here is the acquisition half: which release, what it hashes to, and the
//! one file name both halves — and the engine's `Places` — spell the same
//! way.

use std::path::{Path, PathBuf};

use crate::fetch::{self, FetchFault, Progress, Wanted};

/// The Silero release this build is tested against.
///
/// v5, not v6. The window size, the 64-sample context and the state shape the
/// detector in `voice2tts-models` relies on are all v5's, and v6 changes
/// them — so moving this pin means changing `WINDOW` in `core` too, and that
/// is a deliberate piece of work rather than a version bump.
const SILERO_TAG: &str = "v5.1.2";

/// The detector's file name, spelled once.
///
/// `pub` because [`fetch()`] writes it, `voice2tts-models` loads it, and the
/// engine's `Places` has to look for the same name — three hand-spelled
/// copies of this string existed before it was exported.
pub const SILERO_FILE: &str = "silero_vad.onnx";

/// Its SHA-256, taken from the file that was downloaded and run.
const SILERO_SHA256: &str =
    "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f";

/// Fetch the Silero model into a directory, if it is not already there.
///
/// Two megabytes, and the reason 0.7 used the raw ONNX model rather than the
/// `silero-vad` package: that package pulls in `PyTorch`, which is 2.5 GB to run
/// a 2 MB model.
///
/// # Errors
///
/// [`FetchFault`] naming the URL or the path.
pub fn fetch(into: &Path) -> Result<PathBuf, FetchFault> {
    fetch_reporting(into, &|_progress| {})
}

/// [`fetch()`], reporting how far it has got.
///
/// # Errors
///
/// As [`fetch()`].
pub fn fetch_reporting(
    into: &Path,
    report: &dyn Fn(Progress),
) -> Result<PathBuf, FetchFault> {
    let model = into.join(SILERO_FILE);
    let url = format!(
        "https://github.com/snakers4/silero-vad/raw/{SILERO_TAG}/src/silero_vad/data/{SILERO_FILE}"
    );
    fetch::one_reporting(&Wanted::new(url, model.clone(), SILERO_SHA256), report)?;
    Ok(model)
}
