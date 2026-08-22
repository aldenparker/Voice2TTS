//! Fetching the pieces the binary cannot carry.
//!
//! # Why a fresh install must still open
//!
//! Because the alternative is what 0.7 did to anybody whose add-on had not
//! downloaded: an app that will not start, and a message about a file. The
//! window has to come up, say what is missing, and offer to get it — the one
//! moment where an app has to be at its most patient is the first one.
//!
//! # Why this lives in the engine, not the window
//!
//! What a fresh install needs, where each piece goes, and which voice to
//! fetch are policy — the same policy whichever interface asks. The window's
//! copy of this module hand-spelled three of [`crate::places::Places`]'s
//! paths, which is exactly the drift `Places` exists to prevent. The window
//! keeps what is genuinely its own: turning a [`Step`] into a sentence.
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

use voice2tts_core::language::Language;
use voice2tts_models::runtime::{Onnx, OnnxFault};

use crate::places::Places;

/// What the first run is doing, or has finished doing.
///
/// Sent from the worker thread one at a time, so the interface can say which
/// of four downloads is running rather than sitting on "please wait". Data
/// only — the sentence for each variant is the interface's own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// Something is being fetched, and this is what.
    Fetching(String),
    /// Everything needed is here and loads.
    Ready {
        /// The voice this run fetched and proved, when it fetched one.
        ///
        /// Carried here so *this module* decides which voice a fresh install
        /// gets, and the interface only applies the answer. The window used
        /// to pick "the first voice in the list" for itself afterwards,
        /// which happened to agree today and had no reason to keep agreeing.
        fetched_voice: Option<String>,
    },
    /// It stopped, and this is why.
    Stopped(String),
}

/// What a fresh install is still missing, as a sentence.
///
/// `None` when nothing is. Deliberately checked by **loading**, not by looking
/// for files: a runtime that is present and will not load is the failure this
/// project exists to stop reporting as success.
///
/// The runtime comes in as the boot result rather than being loaded again,
/// and the two ways it can be wrong are two different sentences: "not here
/// yet" means download it, but "here and will not load" has to name the file
/// to delete — a file that passes its checksum is never downloaded twice, so
/// "set up again" alone would loop forever on a broken one.
#[must_use]
pub fn missing(
    places: &Places,
    runtime: &Result<Onnx, OnnxFault>,
    voices: usize,
    models: usize,
    model: &str,
) -> Option<String> {
    match *runtime {
        Err(OnnxFault::NotFound { .. }) => {
            return Some(
                "ONNX Runtime is not here yet. It is what the voice and the speech \
                 detector both run on, and it is about 10 MB."
                    .to_owned(),
            );
        }
        Err(OnnxFault::WillNotLoad { ref path, ref why }) => {
            return Some(format!(
                "ONNX Runtime is here and will not load: {why}. Delete {path} and \
                 set up again to fetch a fresh copy."
            ));
        }
        Ok(_) => {}
    }
    if !places.detector().is_file() {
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
pub fn fetch_everything<S: Fn(Step)>(
    places: &Places,
    speaks: Language,
    model: &str,
    say: &S,
) {
    say(Step::Fetching("ONNX Runtime".to_owned()));
    if let Err(why) = voice2tts_models::runtime::fetch(places.root()) {
        say(Step::Stopped(why.to_string()));
        return;
    }
    // Loaded, not merely downloaded. Everything after this needs it working,
    // and finding out here names the right thing.
    let runtime = match Onnx::load(Some(places.root())) {
        Ok(runtime) => runtime,
        Err(why) => {
            say(Step::Stopped(why.to_string()));
            return;
        }
    };

    say(Step::Fetching("the speech detector".to_owned()));
    match voice2tts_models::vad::fetch(places.root()) {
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
            if let Err(why) = offered.fetch(&places.models()) {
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

    let mut fetched_voice = None;
    if let Some(voice) = voice2tts_models::library::best_for(speaks) {
        say(Step::Fetching(format!(
            "a {} voice, about {} MB",
            speaks.name(),
            voice.megabytes()
        )));
        let voices = places.voices();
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
                fetched_voice = Some(voice.key().to_owned());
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

    say(Step::Ready { fetched_voice });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> Places {
        let dir = std::env::temp_dir().join("voice2tts-tests").join(name);
        let _ignored = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary directory");
        Places::at(dir).expect("a writable root")
    }

    /// A directory with nothing in it has to name the *first* thing missing,
    /// not all four at once: somebody reading four problems does not know
    /// which one to act on, and acting on the first fixes the shape of the
    /// rest anyway.
    #[test]
    fn an_empty_install_names_the_runtime_first() {
        let places = scratch("fresh");
        let absent = Err(OnnxFault::NotFound {
            name: "onnxruntime.dll",
            searched: vec!["nowhere real".to_owned()],
        });
        let said = missing(&places, &absent, 0, 0, "base")
            .expect("a fresh install is missing things");
        assert!(said.contains("not here yet"), "{said}");
    }

    /// The two ways a runtime can be wrong are different problems with
    /// different fixes. A corrupt download reported as "not here yet" sends
    /// somebody to a downloader that checks the checksum, finds the file
    /// correct-looking, skips it, and loops.
    #[test]
    fn a_runtime_that_will_not_load_names_the_file_to_delete() {
        let places = scratch("fresh-corrupt");
        let broken = Err(OnnxFault::WillNotLoad {
            path: "C:/somewhere/onnxruntime.dll".to_owned(),
            why: "not a valid Win32 application".to_owned(),
        });
        let said =
            missing(&places, &broken, 0, 0, "base").expect("a broken runtime is a problem");
        assert!(said.contains("will not load"), "{said}");
        assert!(
            said.contains("Delete C:/somewhere/onnxruntime.dll"),
            "the fix was not named: {said}"
        );
    }
}
