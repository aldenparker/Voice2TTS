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

/// The progress report a first run sends — the same type every other fetch
/// in the app sends, because a first run is four of them in a row.
pub use crate::downloads::Step;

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
        let size = voice2tts_fetch::catalogue::offered(model)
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
    let got_runtime =
        voice2tts_fetch::runtime::fetch_reporting(places.root(), &|progress| {
            say(Step::Progress {
                what: "ONNX Runtime".to_owned(),
                done: progress.done(),
                total: progress.total(),
            });
        });
    if let Err(why) = got_runtime {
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
    let detector = voice2tts_fetch::vad::fetch_reporting(places.root(), &|progress| {
        say(Step::Progress {
            what: "the speech detector".to_owned(),
            done: progress.done(),
            total: progress.total(),
        });
    });
    match detector {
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
    let Some(offered) = voice2tts_fetch::catalogue::offered(model) else {
        say(Step::Stopped(format!(
            "the settings ask for the {model:?} recognition model, which this \
             build cannot fetch. Choose one on the Recognition page, or put \
             it in the models directory yourself."
        )));
        return;
    };
    let what = format!("the {} recognition model", offered.key());
    say(Step::Fetching(format!(
        "{what}, about {} MB",
        offered.megabytes()
    )));
    let got_model = offered.fetch_reporting(&places.models(), &|piece, progress| {
        say(Step::Progress {
            what: format!("{what} ({piece})"),
            done: progress.done(),
            total: progress.total(),
        });
    });
    if let Err(why) = got_model {
        say(Step::Stopped(why.to_string()));
        return;
    }
    // The same proof the Models page asks for, so the two ways of fetching a
    // model cannot disagree about what "fetched" means.
    if !crate::downloads::complete(&places.model(offered.key())) {
        say(Step::Stopped(format!(
            "{} downloaded and a file is still missing from {}",
            offered.key(),
            places.model(offered.key()).display()
        )));
        return;
    }

    // No voice for the language is a stop with a sentence, not a "ready"
    // with nothing to speak with: the first version said ready, the window
    // then said "no voice is installed", and "set up again" went round.
    let Some(voice) = voice2tts_fetch::library::best_for(speaks) else {
        say(Step::Stopped(format!(
            "no {} voice is offered by this build; choose one on the Models page",
            speaks.name()
        )));
        return;
    };
    let fetched_voice = match fetch_the_voice(places, speaks, voice, runtime, say) {
        Ok(key) => Some(key),
        Err(why) => {
            say(Step::Stopped(why));
            return;
        }
    };

    say(Step::Ready { fetched_voice });
}

/// Fetch one voice and prove it loads; the key of the voice, for choosing.
///
/// Proved by loading, which is what verifies the config -- see
/// `voice2tts_models::library`. A voice that downloaded and will not load is
/// a first run that ends with "ready" and nothing to say, which is the 0.7
/// failure the whole module exists to prevent.
///
/// # Errors
///
/// The sentence for [`Step::Stopped`]: the fetch failed, the download would
/// not scan, or it scanned and would not load.
fn fetch_the_voice<S: Fn(Step)>(
    places: &Places,
    speaks: Language,
    voice: &voice2tts_fetch::library::Offered,
    runtime: Onnx,
    say: &S,
) -> Result<String, String> {
    let what = format!("a {} voice", speaks.name());
    say(Step::Fetching(format!(
        "{what}, about {} MB",
        voice.megabytes()
    )));
    let voices = places.voices();
    voice
        .fetch_reporting(&voices, &|progress| {
            say(Step::Progress {
                what: what.clone(),
                done: progress.done(),
                total: progress.total(),
            });
        })
        .map_err(|why| why.to_string())?;
    let (catalogue, _advice) = voice2tts_models::voices::Catalogue::scan(&voices);
    let Some(installed) = catalogue.find(voice.key()) else {
        return Err(format!(
            "{} downloaded and then would not scan",
            voice.key()
        ));
    };
    voice2tts_models::synth::Synthesiser::load(installed, runtime)
        .map_err(|why| why.to_string())?;
    Ok(voice.key().to_owned())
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
