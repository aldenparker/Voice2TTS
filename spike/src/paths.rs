//! Where the spike finds models. Overridable, because the whole point is that
//! this runs on Linux too, where none of these locations exist.
//!
//! 0.8 proper makes a clean break from 0.7's directories. The spike does not
//! care: these are files on a disk, and re-downloading 400 MB to answer "does
//! ct2rs link" would be a waste of an afternoon.

use std::env;
use std::path::PathBuf;

/// The bundled models the 0.7 checkout carries: `whisper/base.en`, `vad/`.
pub fn bundled() -> Option<PathBuf> {
    from_env("V2T_SPIKE_MODELS").or_else(|| exists(repo_root()?.join("legacy/models")))
}

/// Piper voices. `%APPDATA%/Voice2TTS/voices` on Windows.
pub fn voices() -> Option<PathBuf> {
    from_env("V2T_SPIKE_VOICES").or_else(|| {
        exists(dirs_roaming()?.join("Voice2TTS/voices"))
            .or_else(|| exists(bundled()?.join("voices")))
    })
}

/// Converted CTranslate2 Marian pairs, e.g. `en_de/`.
pub fn translate() -> Option<PathBuf> {
    from_env("V2T_SPIKE_TRANSLATE")
        .or_else(|| exists(dirs_local()?.join("Voice2TTS/translate")))
}

/// The CUDA runtime libraries, if a previous install left them lying around.
pub fn cuda_runtime() -> Option<PathBuf> {
    from_env("V2T_SPIKE_CUDA").or_else(|| exists(dirs_local()?.join("Voice2TTS/cuda")))
}

fn from_env(key: &str) -> Option<PathBuf> {
    exists(PathBuf::from(env::var_os(key)?))
}

fn exists(path: PathBuf) -> Option<PathBuf> {
    path.exists().then_some(path)
}

fn repo_root() -> Option<PathBuf> {
    // The spike lives at <repo>/spike, so its manifest dir's parent is the root.
    Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent()?.to_path_buf())
}

fn dirs_roaming() -> Option<PathBuf> {
    env::var_os("APPDATA").map(PathBuf::from)
}

fn dirs_local() -> Option<PathBuf> {
    env::var_os("LOCALAPPDATA").map(PathBuf::from)
}

/// Print what was found, so a run of skips explains itself before the checks do.
pub fn report() {
    for (label, found) in [
        ("bundled models", bundled()),
        ("piper voices", voices()),
        ("translation pairs", translate()),
        ("cuda runtime", cuda_runtime()),
    ] {
        match found {
            Some(path) => println!("  {label:<18} {}", path.display()),
            None => println!("  {label:<18} -- not found"),
        }
    }
}
