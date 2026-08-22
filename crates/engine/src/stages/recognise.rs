//! The recognition stage: whole utterances in, words out.

use voice2tts_core::language::Heard;
use voice2tts_core::modes::WhisperTask;
use voice2tts_core::units::BeamSize;
use voice2tts_models::recognise::{Recogniser, Transcript};

use super::{Captured, Reporter, Said, Shared, keep_going, wait_once};
use crate::events::{Doing, Event, Source, Stage};
use crate::link::{Handed, Inbox, Sender, Waited};

/// Everything the recognition stage needs to rebuild itself.
///
/// Six parts, so a builder rather than a constructor nobody can read at the
/// call site. `bon`'s is typestate: a missing one is a compile error.
#[derive(Debug, Clone, bon::Builder)]
#[non_exhaustive]
pub struct Recognising {
    /// The model's directory.
    pub(super) model: std::path::PathBuf,
    /// Where it runs.
    pub(super) device: voice2tts_models::runtime::Device,
    /// The same, with its why, for a sentence to the person. See
    /// [`voice2tts_core::plan::RunsOn`].
    pub(super) runs_on: voice2tts_core::plan::RunsOn,
    /// At what precision.
    pub(super) compute: voice2tts_core::modes::ComputeType,
    /// The language being spoken. `Heard`, not `Spoken` -- Whisper is told
    /// what is going IN.
    pub(super) language: Heard,
    /// What the recogniser is asked for.
    pub(super) task: WhisperTask,
    /// How many candidates it carries.
    pub(super) beam: BeamSize,
    /// How many threads the model may use.
    #[builder(default)]
    pub(super) threads: voice2tts_core::units::Threads,
}

/// Recognise utterances and hand on what was said.
pub fn recognise(
    what: &Recognising,
    shared: &Shared,
    tell: &Reporter,
    inbox: &Inbox<Captured>,
    out: &Sender<Said>,
) {
    keep_going(
        Stage::Recognise,
        shared,
        tell,
        || Recogniser::load(&what.model, what.device, what.compute, what.threads),
        |model| {
            while !shared.stopping() {
                let Waited::Got(captured) = wait_once(inbox, shared) else {
                    break;
                };
                // Dropped before it was recognised: there are no words to
                // report as not said, so the header carries the fact.
                if shared.is_discarded(captured.since()) {
                    tell.say(Event::HeardNothing {
                        why: "an utterance was dropped before it was recognised, at your \
                              request"
                            .to_owned(),
                    });
                    continue;
                }
                tell.say(Event::Now {
                    stage: Stage::Recognise,
                    doing: Doing::Thinking,
                });
                let heard = match model.hear(
                    captured.utterance().audio(),
                    what.language,
                    what.task,
                    what.beam,
                ) {
                    Ok(heard) => heard,
                    // The stage restarts; the utterance does not come back.
                    // Said so, and the indicator put down, before the fault
                    // goes up: the first version left "thinking" standing
                    // and the utterance vanished without a word.
                    Err(why) => {
                        tell.say(Event::HeardNothing {
                            why: format!("an utterance could not be recognised: {why}"),
                        });
                        tell.say(Event::Now {
                            stage: Stage::Recognise,
                            doing: Doing::Idle,
                        });
                        return Err(why);
                    }
                };
                match heard {
                    Transcript::Words(text) => {
                        tell.say(Event::Recognised {
                            text: text.clone(),
                            language: what.language,
                        });
                        if out.hand_on(Said::new(
                            text,
                            what.language,
                            Source::Microphone,
                            captured.since(),
                        )) == Handed::NobodyLeft
                        {
                            return Ok(());
                        }
                    }
                    // Not an empty string. Three outcomes, three messages.
                    Transcript::TooShort(_) | Transcript::Silence => {
                        tell.say(Event::HeardNothing {
                            why: heard.describe(),
                        });
                    }
                }
                // Resting is reported, not inferred: without this the window
                // said "thinking" until some other stage happened to speak.
                tell.say(Event::Now {
                    stage: Stage::Recognise,
                    doing: Doing::Idle,
                });
            }
            Ok(())
        },
    );
}
