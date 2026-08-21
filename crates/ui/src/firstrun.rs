//! Fetching the pieces the binary cannot carry, from inside the window.
//!
//! # Why a fresh install must still open
//!
//! Because the alternative is what 0.7 did to anybody whose add-on had not
//! downloaded: an app that will not start, and a message about a file. The
//! window has to come up, say what is missing, and offer to get it — the one
//! moment where an app has to be at its most patient is the first one.
//!
//! # What is missing, and what it costs
//!
//! Four things, in the order they are needed:
//!
//! | | why | roughly |
//! |---|---|---|
//! | ONNX Runtime | the voice and the detector both run on it | 10 MB |
//! | Silero | decides when somebody is talking | 2 MB |
//! | a recognition model | turns speech into words | 145 MB |
//! | a voice | turns words back into speech | 63 MB |
//!
//! The binary carries neither the runtime (a platform-specific shared library
//! Microsoft and the ONNX project publish per architecture) nor the models
//! (which would make it a gigabyte and pin everybody to one language).
//!
//! # Everything is proved, not merely downloaded
//!
//! Each step loads what it fetched before saying it worked. "The file is
//! there" is the claim 0.7 made in five modules and it was wrong in all five.

use std::path::Path;

use voice2tts_core::language::Language;
use voice2tts_models::runtime::Onnx;

/// What the first run is doing, or has finished doing.
///
/// Sent from the worker thread one at a time, so the window can say which of
/// four downloads is running rather than sitting on "please wait".
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Step {
    /// Something is being fetched, and this is what.
    Fetching(String),
    /// Everything needed is here and loads.
    Ready,
    /// It stopped, and this is why.
    Stopped(String),
}

impl Step {
    /// A sentence for the window.
    pub(crate) fn describe(&self) -> String {
        match *self {
            Self::Fetching(ref what) => format!("Fetching {what}…"),
            Self::Ready => "Everything is here. Press Start.".to_owned(),
            Self::Stopped(ref why) => format!("Setting up stopped: {why}"),
        }
    }
}

/// What a fresh install is still missing, as a sentence.
///
/// `None` when nothing is. Deliberately checked by **loading**, not by looking
/// for files: a runtime that is present and will not load is the failure this
/// project exists to stop reporting as success.
pub(crate) fn missing(
    root: &Path,
    voices: usize,
    models: usize,
    model: &str,
) -> Option<String> {
    if Onnx::load(Some(root)).is_err() {
        return Some(
            "ONNX Runtime is not here yet. It is what the voice and the speech \
             detector both run on, and it is about 10 MB."
                .to_owned(),
        );
    }
    if !root.join("silero_vad.onnx").is_file() {
        return Some(
            "The speech detector is not here yet — about 2 MB. Without it the \
             app cannot tell when you have started talking."
                .to_owned(),
        );
    }
    if models == 0 {
        // The size comes from the catalogue rather than from a number typed
        // here, so it cannot go stale when the default model changes.
        let size = voice2tts_models::catalogue::offered(model)
            .map_or_else(String::new, |one| format!(", about {} MB", one.megabytes()));
        return Some(format!(
            "No recognition model is installed. Without one nothing you say can \
             be turned into words. The one the settings ask for is {model}{size}."
        ));
    }
    if voices == 0 {
        return Some(
            "No voice is installed. Without one there is nothing to speak with. \
             A voice is about 63 MB."
                .to_owned(),
        );
    }
    None
}

/// Fetch everything a fresh install needs, reporting each step.
///
/// Runs on a worker thread; `say` is how it reports. Every step is skipped if
/// what it fetches is already there and correct, so running it twice is nearly
/// free and running it after a partial failure resumes.
///
/// `speaks` is the language to fetch a voice for — whatever the settings say,
/// so somebody who has already chosen German is not handed an English voice to
/// replace.
pub(crate) fn fetch_everything<S: Fn(Step)>(
    root: &Path,
    speaks: Language,
    model: &str,
    say: &S,
) {
    say(Step::Fetching("ONNX Runtime".to_owned()));
    if let Err(why) = voice2tts_models::runtime::fetch(root) {
        say(Step::Stopped(why.to_string()));
        return;
    }
    // Loaded, not merely downloaded. Everything after this needs it working,
    // and finding out here names the right thing.
    let runtime = match Onnx::load(Some(root)) {
        Ok(runtime) => runtime,
        Err(why) => {
            say(Step::Stopped(why.to_string()));
            return;
        }
    };

    say(Step::Fetching("the speech detector".to_owned()));
    match voice2tts_models::vad::fetch(root) {
        Ok(at) => {
            if let Err(why) = voice2tts_models::vad::Silero::load(&at, runtime) {
                say(Step::Stopped(why.to_string()));
                return;
            }
        }
        Err(why) => {
            say(Step::Stopped(why.to_string()));
            return;
        }
    }

    // The model the settings actually name, not a hard-coded one. Somebody who
    // has already chosen `small` should get `small`.
    //
    // A model this build does not offer is said out loud rather than skipped:
    // skipping it is how a first run downloads everything except the one thing
    // it is configured to use and then sits there.
    match voice2tts_models::catalogue::offered(model) {
        Some(offered) => {
            say(Step::Fetching(format!(
                "the {} recognition model, about {} MB",
                offered.key(),
                offered.megabytes()
            )));
            if let Err(why) = offered.fetch(&root.join("models")) {
                say(Step::Stopped(why.to_string()));
                return;
            }
        }
        None => {
            say(Step::Stopped(format!(
                "the settings ask for the {model:?} recognition model, which this \
                 build cannot fetch. Choose one on the Recognition page, or put \
                 it in the models directory yourself."
            )));
            return;
        }
    }

    if let Some(voice) = voice2tts_models::library::best_for(speaks) {
        say(Step::Fetching(format!(
            "a {} voice, about {} MB",
            speaks.name(),
            voice.megabytes()
        )));
        let voices = root.join("voices");
        if let Err(why) = voice.fetch(&voices) {
            say(Step::Stopped(why.to_string()));
            return;
        }
        // Proved by loading, which is what verifies the config -- see
        // `voice2tts_models::library`.
        let (catalogue, _advice) = voice2tts_models::voices::Catalogue::scan(&voices);
        match catalogue.find(voice.key()) {
            Some(installed) => {
                if let Err(why) =
                    voice2tts_models::synth::Synthesiser::load(installed, runtime)
                {
                    say(Step::Stopped(why.to_string()));
                    return;
                }
            }
            None => {
                say(Step::Stopped(format!(
                    "{} downloaded and then would not scan",
                    voice.key()
                )));
                return;
            }
        }
    }

    say(Step::Ready);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each step has to say something different, or the window is a progress
    /// bar with no information in it.
    #[test]
    fn the_steps_say_different_things() {
        let fetching = Step::Fetching("a voice".to_owned()).describe();
        let ready = Step::Ready.describe();
        let stopped = Step::Stopped("no network".to_owned()).describe();
        assert!(fetching.contains("a voice"), "{fetching}");
        assert!(ready.contains("Start"), "{ready}");
        assert!(stopped.contains("no network"), "{stopped}");
    }

    /// A directory with nothing in it has to name the *first* thing missing,
    /// not all four at once: somebody reading four problems does not know
    /// which one to act on, and acting on the first fixes the shape of the
    /// rest anyway.
    #[test]
    fn an_empty_install_names_the_runtime_first() {
        let empty = std::env::temp_dir().join("voice2tts-tests").join("fresh");
        let _ignored = std::fs::remove_dir_all(&empty);
        std::fs::create_dir_all(&empty).expect("a temporary directory");

        let said =
            missing(&empty, 0, 0, "base").expect("a fresh install is missing things");
        assert!(said.contains("ONNX Runtime"), "{said}");
    }
}
