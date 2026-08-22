//! What the engine tells whoever is watching.
//!
//! # Working state is not lifecycle
//!
//! 0.7 had one `State` enum set from eighteen sites across three threads,
//! covering both "is the app running" and "what is it doing right now",
//! policed by a transition table checked at runtime. Those are two different
//! things and they are separated here:
//!
//! - **Lifecycle is linear**, so it is typestate. See [`crate::session`]:
//!   submitting to a stopped session does not compile.
//! - **Working state genuinely varies** — idle, listening, thinking, speaking —
//!   so it stays a runtime value, published on this channel.
//!
//! # Everything the interface needs, on one channel
//!
//! The settings window, the tray icon, the history list and `voice2tts run` all
//! read the same stream. That is deliberate: a second way to find out what
//! happened is a second thing that can disagree, which is how 0.7's window came
//! to say "speaking" while the output device had been unplugged for a minute.

use std::fmt;
use std::time::Duration;

use voice2tts_core::advice::Advice;
use voice2tts_core::language::{Heard, Spoken};
use voice2tts_core::silence::Watch;

/// Which review an answer is about.
///
/// # Why an answer needs a name
///
/// Because "approve" on its own is ambiguous the moment two utterances are
/// close together. A click that lands a few milliseconds after its own review
/// timed out would otherwise approve the *next* thing said — which is a review
/// feature speaking something nobody looked at, in the one feature whose whole
/// purpose is that nothing unlooked-at is spoken.
///
/// Timing cannot fix that; only a name can. The stage stamps each review and
/// ignores every answer that is not about the one on screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ticket(u64);

impl Ticket {
    /// The first review of a session.
    ///
    /// `pub`, along with [`Ticket::next`], so a test outside this crate can
    /// fabricate the events an interface consumes. That costs nothing: the
    /// review stage only ever honours the name *it* stamped, so an invented
    /// ticket is at worst ignored — being unguessable was never the
    /// protection, being matched by name is.
    #[must_use]
    pub const fn first() -> Self {
        Self(0)
    }

    /// The next one.
    ///
    /// Wrapping, because the alternative is a panic after eighteen quintillion
    /// utterances and the failure it would cause -- two live reviews with the
    /// same name -- needs the previous one to still be on screen.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

/// What the engine is doing right now.
///
/// Reported, never inferred. A caller that works this out from a timer is a
/// caller that will be wrong the moment something takes longer than expected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Doing {
    /// Nothing. No microphone open.
    #[default]
    Idle,
    /// Listening, and nobody is talking.
    Listening,
    /// Somebody is talking right now.
    Hearing,
    /// Working out what was said, or what to say.
    Thinking,
    /// Speaking. Both modes keep listening meanwhile: the echo canceller
    /// takes the voice back out of what the microphone hears — see
    /// [`voice2tts_audio::echo`].
    Speaking,
}

impl fmt::Display for Doing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Self::Idle => "idle",
            Self::Listening => "listening",
            Self::Hearing => "hearing speech",
            Self::Thinking => "thinking",
            Self::Speaking => "speaking",
        })
    }
}

/// Where a piece of text came from.
///
/// An enum rather than a string. 0.7's `gui.py:2014` wrote `source="repeat"`,
/// which was outside the set its own pipeline documented — nothing checked, and
/// the history list showed a category that did not exist anywhere else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Source {
    /// Somebody spoke it.
    Microphone,
    /// Somebody typed it.
    Typed,
    /// It came from the clipboard.
    Clipboard,
    /// It was said before and is being said again.
    Repeated,
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Self::Microphone => "microphone",
            Self::Typed => "typed",
            Self::Clipboard => "clipboard",
            Self::Repeated => "repeated",
        })
    }
}

/// What a microphone is delivering, as far as the dead-device watch can
/// tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Delivering {
    /// Exact zeros, for long enough to mean a muted or taken device — not a
    /// quiet room. See [`voice2tts_core::silence`].
    Silence,
    /// Sound again, after silence was reported.
    Sound,
}

/// What a piece of running commentary is about.
///
/// The window shows one line per subject — the latest — and clears them when
/// the session ends: commentary describes the session that is running, and a
/// sentence about last session's pace under this session's is a lie in a
/// small font.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Commentary {
    /// How often streaming is managing to re-read the buffer, and on what
    /// device.
    StreamingPace,
    /// How many phrases are waiting for the voice, when that is worth saying.
    StreamingBacklog,
    /// How many utterances are waiting for the recogniser, when that is worth
    /// saying.
    ///
    /// Separate from [`Commentary::StreamingBacklog`], which is text waiting
    /// for the voice: this is audio waiting to be read, in sentence mode, and
    /// a person seeing it should reach for a smaller model rather than for
    /// the volume.
    RecognitionBacklog,
    /// How much audio the microphone has dropped, when it has dropped any.
    AudioDropped,
}

impl fmt::Display for Commentary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Self::StreamingPace => "the streaming pace",
            Self::StreamingBacklog => "the voice's backlog",
            Self::RecognitionBacklog => "the recogniser's backlog",
            Self::AudioDropped => "dropped audio",
        })
    }
}

/// Which stage of the graph an event is about.
///
/// A closed set, so an enum: the first version carried `&'static str` and the
/// interface dispatched on `== "review"`, which is the string-typed branch the
/// rewrite exists to remove. It is also where the graph's one piece of order
/// that matters outside the engine is written down — [`Stage::after_composing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    /// The microphone in, whole utterances out.
    Listen,
    /// Whole utterances in, words out.
    Recognise,
    /// Listening and recognising in one loop: the other recognition mode.
    Stream,
    /// Rules, translation, rules.
    Compose,
    /// Nothing unapproved reaches the voice.
    Review,
    /// Synthesis and playback.
    Speak,
}

impl Stage {
    /// Whether text this stage gives up on had already been announced as
    /// [`Event::Composed`].
    ///
    /// What the history needs in order to file an [`Event::NotSaid`]: a row
    /// exists from `Composed` on, so a `NotSaid` from the review or speak
    /// stage fills the oldest waiting row, and one from any earlier stage
    /// describes a sentence that never had a row and gets a new one. Filing
    /// every `NotSaid` into the oldest waiting row was a shipped bug: the
    /// translation failure of sentence two stamped "not said" on sentence
    /// one, and sentence one's `Spoke` then found no row to fill.
    #[must_use]
    pub const fn after_composing(self) -> bool {
        match self {
            Self::Review | Self::Speak => true,
            Self::Listen | Self::Recognise | Self::Stream | Self::Compose => false,
        }
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Self::Listen => "listen",
            Self::Recognise => "recognise",
            Self::Stream => "stream",
            Self::Compose => "compose",
            Self::Review => "review",
            Self::Speak => "speak",
        })
    }
}

/// Something worth telling the interface about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// One stage's working state changed.
    ///
    /// Named, because four stages report into one channel and the last
    /// writer used to win: interleaved "hearing" from the listener and
    /// "thinking" from the recogniser flapped, and `speak` announced
    /// "listening" on the listener's behalf. The interface keeps the latest
    /// value *per stage* and presents the most active one.
    Now {
        /// Which stage this is about.
        stage: Stage,
        /// What it is doing now — including resting, which is a report like
        /// any other rather than something inferred from silence.
        doing: Doing,
    },
    /// Words were recognised.
    Recognised {
        /// What was heard.
        text: String,
        /// The language it was heard in.
        language: Heard,
    },
    /// Words are ready to be spoken: recognised, corrected, translated.
    ///
    /// The moment the history can show them. Waiting for [`Event::Spoke`]
    /// meant a sentence appeared only after the voice had finished with it,
    /// which for a long sentence is seconds of a history that says nothing.
    Composed {
        /// What will be said.
        text: String,
        /// The language it will come out in.
        language: Spoken,
        /// Where it came from.
        source: Source,
        /// The words as they were recognised or typed, before rules and
        /// translation. Carried here rather than matched up by the window
        /// from the `Recognised` before it: with translation on, two phrases
        /// can be recognised before the first is composed, and a pairing by
        /// order put the second's words on the first's row and left the
        /// second with none. The stage that composed it knows what it
        /// composed it from; nobody has to guess.
        heard: String,
    },
    /// Words were spoken.
    Spoke {
        /// What was said.
        text: String,
        /// The language it was said in.
        language: Spoken,
        /// Where it came from.
        source: Source,
        /// From the end of the speech — or the typing — to the first sound
        /// out of the voice. The one number that says whether the app feels
        /// like a conversation or a queue. In streaming, from the pass that
        /// released the words: a stretch has no single end, and the words
        /// are as fresh as the last pass that settled them.
        latency: Duration,
    },
    /// Nothing was recognised, and this is which kind of nothing.
    ///
    /// A separate event rather than an empty [`Event::Recognised`]. 0.7
    /// returned `""` for three different situations and the caller could act on
    /// none of them, so the app simply did nothing, three different ways.
    HeardNothing {
        /// A sentence saying which kind.
        why: String,
    },
    /// Something is waiting to be approved before it is spoken.
    ///
    /// The interface's cue to show it. The *deadline* is not the interface's
    /// business: [`crate::stages::review()`] holds it, so a window that is
    /// closed, hidden or wedged cannot leave the graph waiting for ever —
    /// which is precisely what 0.7 did.
    Reviewing {
        /// Which review this is. An answer has to name it — see [`Ticket`].
        ticket: Ticket,
        /// What is about to be said, ready to be edited.
        text: String,
        /// The language it would come out in.
        language: Spoken,
    },
    /// Something was not spoken, and this is why.
    ///
    /// A separate event from [`Event::Spoke`] rather than its absence. 0.7 had
    /// two paths through review with opposite outcomes — a timeout discarded
    /// the text, a failing hook spoke it unreviewed — and neither said so.
    NotSaid {
        /// Which stage gave up on it.
        ///
        /// For the interface, not the sentence: the review stage's `NotSaid`
        /// closes the review modal, and without the name a stop pressed
        /// during playback would close a modal about a *different*
        /// utterance — one the review stage is still waiting on. And it says
        /// whether the sentence had a history row to fill — see
        /// [`Stage::after_composing`].
        stage: Stage,
        /// What was not said.
        text: String,
        /// Discarded, or nobody answered in time.
        why: String,
    },
    /// Running commentary: something worth a line while the graph runs, or
    /// the end of it.
    ///
    /// `about` names the subject, and the window keeps the latest sentence
    /// per subject — so a stage that measures its pace every session puts one
    /// line on the panel rather than one per session, which is what a list
    /// that only ever grew produced. `None` withdraws the line: the subject
    /// has nothing to say any more, as when a backlog has drained. New
    /// commentary means a new [`Commentary`] variant, and that is the point:
    /// the set of things the engine comments on is closed and written down.
    Commentary {
        /// What the line is about. One line per subject.
        about: Commentary,
        /// The line itself, or nothing more to say on the subject.
        line: Option<Advice>,
    },
    /// Whether the microphone is delivering anything at all.
    ///
    /// A *level*, reported when it changes, rather than an [`Event::Commentary`]
    /// that could never be taken back: the interface keeps one sentence for
    /// it and clears the sentence when sound returns — or when the session
    /// stops, because a new session watches afresh.
    Microphone {
        /// Which device.
        device: String,
        /// What it is delivering.
        delivering: Delivering,
    },
    /// A stage failed and is being restarted.
    ///
    /// Reported *and* recovered from. Principle 8: recovery is not the same as
    /// carrying on, and carrying on quietly is the bug.
    Recovering {
        /// Which stage.
        stage: Stage,
        /// What went wrong.
        why: String,
    },
    /// A stage failed and could not be restarted.
    Stopped {
        /// Which stage.
        stage: Stage,
        /// What went wrong.
        why: String,
    },
}

impl fmt::Display for Event {
    /// One line each, for `voice2tts run` and for a log. The interface renders
    /// these its own way; this is what somebody reading a terminal sees.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Now { stage, doing } => write!(f, "[{stage}: {doing}]"),
            Self::Recognised { ref text, language } => {
                write!(f, "heard ({}): {text}", language.language())
            }
            Self::Composed {
                ref text,
                language,
                source,
                heard: _,
            } => write!(f, "ready ({}, from {source}): {text}", language.language()),
            Self::Spoke {
                ref text,
                language,
                source,
                latency,
            } => {
                write!(
                    f,
                    "spoke ({}, from {source}, {:.1} s to voice): {text}",
                    language.language(),
                    latency.as_secs_f32()
                )
            }
            Self::HeardNothing { ref why } => write!(f, "nothing: {why}"),
            Self::Reviewing {
                ticket: _,
                ref text,
                language,
            } => write!(f, "waiting for approval ({}): {text}", language.language()),
            Self::NotSaid {
                stage: _,
                ref text,
                ref why,
            } => write!(f, "not said ({why}): {text}"),
            Self::Commentary {
                about,
                line: Some(ref advice),
            } => {
                let tag = if advice.is_serious() {
                    "problem"
                } else {
                    "note"
                };
                write!(f, "{tag} ({about}): {advice}")
            }
            Self::Commentary { about, line: None } => {
                write!(f, "nothing more to say about {about}")
            }
            Self::Microphone {
                ref device,
                delivering,
            } => match delivering {
                Delivering::Silence => write!(f, "problem: {}", Watch::describe(device)),
                Delivering::Sound => write!(f, "{device} is delivering sound again"),
            },
            Self::Recovering { stage, ref why } => {
                write!(f, "{stage} failed and is restarting: {why}")
            }
            Self::Stopped { stage, ref why } => write!(f, "{stage} has stopped: {why}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice2tts_core::advice::Where;
    use voice2tts_core::language::Language;

    #[test]
    fn every_event_reads_as_a_line_somebody_can_understand() {
        let events = [
            Event::Now {
                stage: Stage::Speak,
                doing: Doing::Speaking,
            },
            Event::Recognised {
                text: "hello there".to_owned(),
                language: Heard::new(Language::English),
            },
            Event::Composed {
                text: "hallo".to_owned(),
                heard: "hallo".to_owned(),
                language: Spoken::new(Language::German),
                source: Source::Microphone,
            },
            Event::Spoke {
                text: "hallo".to_owned(),
                language: Spoken::new(Language::German),
                source: Source::Microphone,
                latency: Duration::from_millis(1_200),
            },
            Event::HeardNothing {
                why: "the recording was 40 ms long".to_owned(),
            },
            Event::Commentary {
                about: Commentary::StreamingPace,
                line: Some(Advice::serious("no voice is chosen", Where::Voice)),
            },
            Event::Commentary {
                about: Commentary::StreamingBacklog,
                line: None,
            },
            Event::Recovering {
                stage: Stage::Listen,
                why: "the microphone was unplugged".to_owned(),
            },
            Event::Stopped {
                stage: Stage::Speak,
                why: "no output device".to_owned(),
            },
        ];
        for one in &events {
            let said = one.to_string();
            assert!(!said.is_empty(), "{one:?}");
            assert!(!said.contains("Event"), "it is a debug dump: {said}");
        }
    }

    /// A recovery and a stop must not read the same. One means "carry on
    /// talking", the other means "nothing you say will be heard".
    #[test]
    fn recovering_does_not_read_like_stopping() {
        let recovering = Event::Recovering {
            stage: Stage::Listen,
            why: "unplugged".to_owned(),
        };
        let stopped = Event::Stopped {
            stage: Stage::Listen,
            why: "unplugged".to_owned(),
        };
        assert_ne!(recovering.to_string(), stopped.to_string());
        assert!(
            recovering.to_string().contains("restarting"),
            "{recovering}"
        );
    }

    /// The 0.7 bug: `source="repeat"` was written into history and was outside
    /// the set the pipeline documented. Here there is no way to write one.
    #[test]
    fn a_source_is_one_of_four_and_nothing_else() {
        for source in [
            Source::Microphone,
            Source::Typed,
            Source::Clipboard,
            Source::Repeated,
        ] {
            assert!(!source.to_string().is_empty());
        }
    }
}
