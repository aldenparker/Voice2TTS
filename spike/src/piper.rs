//! Does `piper-rs` synthesise through the voices 0.7 already downloaded?
//!
//! Same `.onnx` + `.onnx.json` pairs, so a wrong answer here is the runtime and
//! not the voice.
//!
//! Two voices on purpose. The English one goes through espeak-ng, which is what
//! `espeak-rs-sys` builds from source and the reason this check needs CMake and
//! libclang at all. The Japanese one is the case that broke 0.7 repeatedly --
//! and it is worth knowing early whether `piper-rs` routes Japanese through
//! espeak (wrong: it produces confident nonsense) or expects OpenJTalk phonemes
//! handed to it (right: that is what `jpreprocess` is for).

use std::path::Path;

use crate::{Outcome, paths};

const ENGLISH: &str = "en_US-amy-medium";
const JAPANESE: &str = "ja_JA-hi_fi_captain-medium";

pub fn check() -> Outcome {
    let Some(dir) = paths::voices() else {
        return Outcome::Skip("no voices directory; set V2T_SPIKE_VOICES".into());
    };

    let mut notes = Vec::new();

    // English first: this is the path that has to work for most of the world.
    match speak(&dir, ENGLISH, "The quick brown fox jumps over the lazy dog.") {
        Ok(note) => notes.push(note),
        Err(Missing) => {
            // Any English voice will do -- the machine may have a different one.
            let found = first_voice_starting(&dir, "en_");
            match found {
                Some(key) => match speak(&dir, &key, "Hello there.") {
                    Ok(note) => notes.push(note),
                    Err(Missing) => return Outcome::Skip("no English voice installed".into()),
                    Err(Failed(e)) => return Outcome::Fail(e),
                },
                None => return Outcome::Skip("no English voice installed".into()),
            }
        }
        Err(Failed(e)) => return Outcome::Fail(e),
    }

    // Japanese: informative rather than pass/fail. Whether this works through
    // espeak tells us how the real synth stage has to be shaped.
    match speak(&dir, JAPANESE, "こんにちは") {
        Ok(note) => notes.push(format!("{note} (via espeak)")),
        Err(Missing) => notes.push("no Japanese voice installed".into()),
        Err(Failed(e)) => {
            notes.push(format!("Japanese FAILED through espeak: {e} -- expected; jpreprocess feeds it phonemes instead"));
        }
    }

    Outcome::Pass(notes.join("; "))
}

enum Problem {
    Missing,
    Failed(String),
}
use Problem::{Failed, Missing};

fn speak(dir: &Path, key: &str, text: &str) -> Result<String, Problem> {
    let model = dir.join(format!("{key}.onnx"));
    let config = dir.join(format!("{key}.onnx.json"));
    if !model.is_file() || !config.is_file() {
        return Err(Missing);
    }

    let mut piper = piper_rs::Piper::new(&model, &config)
        .map_err(|e| Failed(format!("{key} will not load: {e}")))?;

    let (samples, rate) = piper
        .create(text, false, None, None, None, None)
        .map_err(|e| Failed(format!("{key} will not synthesise: {e}")))?;

    if samples.is_empty() {
        // The exact 0.7 failure mode: Piper caught an error and produced 0.0 s
        // of audio, silently. An empty buffer is a failure, not a short one.
        return Err(Failed(format!("{key} produced no audio at all")));
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(Failed(format!("{key} produced non-finite samples")));
    }

    Ok(format!(
        "{key} {:.2}s @ {rate} Hz",
        samples.len() as f32 / rate as f32
    ))
}

fn first_voice_starting(dir: &Path, prefix: &str) -> Option<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".onnx").map(str::to_owned))
        .filter(|n| n.starts_with(prefix))
        .collect();
    names.sort();
    names.into_iter().next()
}
