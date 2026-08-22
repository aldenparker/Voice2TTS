//! Starting and stopping the whole graph, with the lifecycle in the type.
//!
//! # Lifecycle is typestate; working state is not
//!
//! 0.7 had one `State` enum covering both "is the app running" and "what is it
//! doing right now", set from eighteen sites across three threads, policed by a
//! transition table checked at runtime. It was checked at runtime because both
//! halves were in the same value, and one of them genuinely varies.
//!
//! Here they are separated:
//!
//! - **Lifecycle is linear.** [`Session`] builds, [`Session::start`] consumes
//!   it and returns a [`Running`], and [`Running::stop`] consumes that.
//!   Speaking into a stopped session is not a runtime check — it does not
//!   compile, because there is no `Running` left to call it on.
//! - **Working state varies**, so it stays a value on the event stream. See
//!   [`crate::events::Doing`].
//!
//! # Stopping is dropping
//!
//! [`Running::stop`] sets the flag, drops the first sender, and joins. Each
//! stage in turn finishes what it has, sees an empty closed inbox, and returns.
//! There is no order to get wrong and nothing to forget: a `Running` that is
//! simply dropped stops too, because its fields drop in the same way.

use std::thread::JoinHandle;
use std::time::Instant;

use voice2tts_core::language::Heard;

use crate::events::{Event, Source, Stage};
use crate::link::{self, Inbox, Offered, Sender, Waited};
use crate::stages::{
    self, Captured, Composing, Listening, Recognising, Reporter, Said, Shared, Speaking,
    ToSpeak, Verdict,
};

/// Everything the graph needs, before any of it is running.
///
/// Built with `bon`, because there are five parts and a missing one should be
/// a compile error rather than a thread that starts and immediately reports
/// that it has nothing to do.
#[derive(Debug, bon::Builder)]
#[non_exhaustive]
pub struct Session {
    /// The microphone, the detector and the endpointing rules.
    listening: Listening,
    /// The recognition model and what it is asked for.
    recognising: Recognising,
    /// The substitution rules and the translation chain.
    composing: Composing,
    /// The voice and the output device.
    speaking: Speaking,
    /// How to recognise: waiting for a pause, or while somebody is talking.
    ///
    /// `None` is sentence mode. `Some` is streaming, and it changes the *shape*
    /// of the graph rather than a flag inside it: listening and recognising
    /// become one stage, because streaming is a tight loop between a growing
    /// buffer and the model reading it.
    ///
    /// 0.6.1 tried to have both at once by cutting continuous speech into
    /// segments. It cut mid-thought, the app talked over itself, and it was
    /// reverted. Two shapes, chosen once, is the lesson from that.
    overlapping: Option<voice2tts_core::streaming::Streaming>,
    /// How long to wait for somebody to approve each utterance, or `None` when
    /// nothing is reviewed.
    ///
    /// `Option<ReviewTimeout>` rather than a flag and a number, because
    /// "review is on and there is no timeout" is the state that held 0.7's
    /// pipeline open until the app was killed. It is not expressible here, and
    /// [`voice2tts_core::units::ReviewTimeout`] cannot be zero.
    reviewing: Option<voice2tts_core::units::ReviewTimeout>,
}

/// A running graph.
///
/// Holding one means four threads are up. There is no way to hold one that has
/// stopped: [`Running::stop`] takes it by value.
#[derive(Debug)]
#[non_exhaustive]
pub struct Running {
    shared: Shared,
    /// The way in for text that was typed or pasted rather than spoken.
    ///
    /// It joins at the **composer**, not at the voice. That is the difference
    /// between typed text being translated, corrected and spoken exactly like
    /// speech, and it being a second path that quietly does none of those —
    /// which is what 0.7's type-to-speak was, and why it drifted.
    typed: Sender<Said>,
    /// What the stages have to say.
    events: Inbox<Event>,
    threads: Vec<(Stage, JoinHandle<()>)>,
    /// The head of the graph. Dropping it is what tells the stages to finish.
    utterances: Option<Sender<Captured>>,
    /// Where a person's answer about one utterance goes.
    ///
    /// `None` when nothing is being reviewed, and [`Running::decide`] says so
    /// rather than pretending the answer landed.
    verdicts: Option<Sender<Verdict>>,
}

impl Session {
    /// Start the graph.
    ///
    /// Four threads: listening, recognising, composing, speaking. Each owns its
    /// resource and none can reach another's.
    ///
    /// Consumes the session, because a `Session` that has been started is not a
    /// thing anybody should still be holding.
    #[must_use]
    pub fn start(self) -> Running {
        let shared = Shared::new();
        let (say, events) = link::news::<Event>();
        let tell = Reporter::new(say);

        let (utterances, heard_audio) = link::link::<Captured>();
        let (said, heard_words) = link::link::<Said>();
        let (to_speak, composed) = link::link::<ToSpeak>();
        // The typed path joins where recognised speech does: at the composer,
        // so it goes through the same rules, the same translation, the same
        // voice and the same device.
        let typed = said.clone();

        let mut threads = Vec::with_capacity(4);

        // One reference channel for the session: the speaking stage taps
        // every sample it plays, the listening side subtracts it from what
        // the microphone hears. Made here because this is the one place that
        // can see both ends -- and made unconditionally, because whether
        // anything is ever played through it is the speaking stage's business.
        let (tap, reference) = voice2tts_audio::echo::pair();

        // Two shapes, one call. Which one is `Session::overlapping`, and the
        // choice changes the shape of the graph rather than a flag inside it.
        hearing(
            Hearing {
                listening: self.listening.cancelling_echo(reference),
                recognising: self.recognising,
                overlapping: self.overlapping,
            },
            Wiring {
                shared: &shared,
                tell: &tell,
                utterances: &utterances,
                heard_audio,
                said,
            },
            &mut threads,
        );

        let composing = self.composing;
        let compose_shared = shared.clone();
        let compose_tell = tell.clone();
        started(
            &mut threads,
            &tell,
            Stage::Compose,
            spawn("voice2tts-compose", move || {
                stages::compose(
                    &composing,
                    &compose_shared,
                    &compose_tell,
                    &heard_words,
                    &to_speak,
                );
            }),
        );

        // Review, when it is on, is a stage between composing and speaking --
        // not a callback the speaking stage makes into an interface. That is
        // what puts the deadline inside the graph, where a closed window
        // cannot leave it waiting.
        let (verdicts, ready) = match self.reviewing {
            None => (None, composed),
            Some(patience) => {
                let (answered, answers) = link::link::<Verdict>();
                let (approved, waiting) = link::link::<ToSpeak>();
                let review_shared = shared.clone();
                let review_tell = tell.clone();
                started(
                    &mut threads,
                    &tell,
                    Stage::Review,
                    spawn("voice2tts-review", move || {
                        stages::review(
                            patience,
                            &review_shared,
                            &review_tell,
                            &composed,
                            &answers,
                            &approved,
                        );
                    }),
                );
                (Some(answered), waiting)
            }
        };

        let speaking = self.speaking.tapped(tap);
        let speak_shared = shared.clone();
        // The speak closure gets a clone rather than the reporter itself:
        // if this spawn is the one that fails, `started` still needs
        // something to say so through.
        let speak_tell = tell.clone();
        started(
            &mut threads,
            &tell,
            Stage::Speak,
            spawn("voice2tts-speak", move || {
                stages::speak(&speaking, &speak_shared, &speak_tell, &ready);
            }),
        );

        tracing::info!(stages = threads.len(), "the graph is running");
        Running {
            shared,
            typed,
            events,
            threads,
            utterances: Some(utterances),
            verdicts,
        }
    }
}

impl Running {
    /// Say something that was typed or pasted rather than spoken.
    ///
    /// The language is [`Heard`] rather than [`voice2tts_core::language::Spoken`]
    /// because this is text going IN: the composer will translate it if that is
    /// how the app is set up, exactly as it would speech. Taking `Spoken` here
    /// would be claiming the words are already in the output language, which is
    /// the assumption that made typed text bypass translation entirely.
    ///
    /// Never blocks. An interface that freezes while a sentence is being
    /// synthesised is an interface somebody force-quits.
    ///
    /// # Errors
    ///
    /// The text back, when the graph is busy. Handing it back rather than
    /// dropping it is what lets the interface say "busy" with the words still
    /// in the box.
    pub fn say(&self, text: &str, language: Heard, source: Source) -> Result<(), String> {
        // Stamped now: for typed text the wait the person feels starts at
        // the press of Enter.
        let wanted = Said::new(text.to_owned(), language, source, Instant::now());
        self.typed
            .offer(wanted)
            .map_err(|back| back.text().to_owned())
    }

    /// Whatever the stages have said since the last call.
    ///
    /// Never blocks. The interface polls this on its own timer, and an engine
    /// that is busy is an engine with nothing new to report rather than one
    /// that holds the window up.
    #[must_use]
    pub fn news(&self) -> Vec<Event> {
        self.events.take_ready()
    }

    /// Wait for the next thing a stage has to say.
    ///
    /// For `voice2tts run`, which has nothing else to do. `None` means every stage
    /// has finished.
    #[must_use]
    pub fn next_news(&self) -> Option<Event> {
        self.events.next()
    }

    /// Wait for the next thing a stage has to say, but not for ever.
    ///
    /// The bounded form is what a caller with a deadline needs. Waiting
    /// unbounded and checking the clock afterwards means the clock is only
    /// checked when something happens — so a session with nothing to report
    /// never notices that its time is up, which is a run that does not stop
    /// when it was told to.
    #[must_use]
    pub fn news_within(&self, patience: std::time::Duration) -> Waited<Event> {
        self.events.next_within(patience)
    }

    /// Answer the review that is waiting.
    ///
    /// [`Decided::NobodyReviewing`] when nothing is being reviewed, which is
    /// the honest answer to "approve what?" — an interface that has drifted
    /// out of step with the graph finds out rather than believing it spoke.
    /// [`Decided::Busy`] when the answer before this one has not been read
    /// yet: a different thing, and the first version folded the two into
    /// "nobody left", so a double click read as "that review had closed".
    ///
    /// The *deadline* is not here. It is in [`crate::stages::review()`], so a
    /// window that never answers cannot hold the graph open.
    pub fn decide(&self, verdict: Verdict) -> Decided {
        self.verdicts
            .as_ref()
            .map_or(Decided::NobodyReviewing, |to| {
                match to.try_hand_on(verdict) {
                    Offered::Taken => Decided::Taken,
                    Offered::Full(_back) => Decided::Busy,
                    Offered::NobodyLeft(_back) => Decided::NobodyReviewing,
                }
            })
    }

    /// Say whether the talk key is down.
    ///
    /// A level rather than a message: a stage that missed a "key went down"
    /// would record nothing and never find out. See
    /// [`crate::stages::Shared::hold`].
    pub fn hold(&self, down: bool) {
        self.shared.hold(down);
    }

    /// Stop the voice mid-sentence.
    ///
    /// The rest of the sentence is thrown away, including what the device is
    /// already holding, and the interface is told it was not said. It is the
    /// one feature whose whole value is how fast it is.
    pub fn hush(&self) {
        self.shared.hush();
    }

    /// Stop the voice mid-sentence **and** drop everything waiting to be said.
    ///
    /// The other stop. [`Running::hush`] cuts the sentence playing now and
    /// the next one follows; this cuts that sentence and empties every queue
    /// behind it — the streaming stage's outbox, the composer's and the
    /// voice's inboxes, the review on screen — so a misrecognition does not
    /// have to be sat through phrase by phrase. Each dropped item is reported
    /// as not said, by the stage that drops it. The graph keeps running:
    /// what is said next is heard and spoken as before.
    pub fn discard(&self) {
        self.shared.discard_pending();
        self.shared.hush();
    }

    /// Whether the app is speaking right now.
    #[must_use]
    pub fn is_speaking(&self) -> bool {
        self.shared.is_speaking()
    }

    /// Stop, wait for every stage to finish, and hand back their last words.
    ///
    /// Consumes the session: there is no such thing as a stopped `Running` that
    /// somebody might still call [`Running::say`] on.
    ///
    /// The returned events are everything said *while stopping* — most
    /// importantly the review stage reporting the utterance that was on
    /// screen as not said. They are emitted after the caller's last read of
    /// [`Running::news`], so returning them here is the only way they can be
    /// shown rather than silently dropped.
    #[must_use = "events emitted while stopping include the review's 'not said'; drop them and it vanished silently"]
    pub fn stop(mut self) -> Vec<Event> {
        tracing::info!("stopping");
        self.shared.stop();
        // Dropping the head of the graph is what tells each stage in turn to
        // finish. The flag alone would leave a stage blocked on its inbox.
        drop(self.utterances.take());
        // And the verdict sender, which is the review stage's OTHER inbox: a
        // review waiting for an answer waits on this channel, up to the full
        // review timeout. This is the only sender, so dropping it wakes that
        // wait immediately -- without it, Save and quit stall for up to ten
        // minutes behind a modal nobody is going to answer.
        drop(self.verdicts.take());

        for (name, handle) in self.threads.drain(..) {
            if handle.join().is_err() {
                // A panicked stage is a bug, and the app is stopping anyway.
                // Reported rather than propagated: taking the whole process
                // down while shutting it down helps nobody.
                tracing::error!(stage = %name, "a stage panicked");
            }
        }
        tracing::info!("stopped");
        self.events.take_ready()
    }
}

impl Drop for Running {
    /// A `Running` that is dropped rather than stopped still stops. `stop`
    /// exists so that a caller can *wait*; this exists so that forgetting to
    /// does not leave four threads holding a microphone open.
    fn drop(&mut self) {
        if self.threads.is_empty() {
            return;
        }
        self.shared.stop();
        drop(self.utterances.take());
        drop(self.verdicts.take());
        for (name, handle) in self.threads.drain(..) {
            if handle.join().is_err() {
                tracing::error!(stage = %name, "a stage panicked");
            }
        }
    }
}

/// What became of an answer to a review.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decided {
    /// The review stage has it.
    Taken,
    /// The previous answer has not been read yet; ask again in a moment.
    Busy,
    /// Nothing is being reviewed — the graph has no review stage, or it has
    /// gone.
    NobodyReviewing,
}

/// The two stage descriptions a microphone can be turned into words by, and
/// which shape was chosen.
///
/// A struct rather than three arguments, because they travel together and
/// always will: choosing streaming is choosing a different pair of stages, not
/// setting a flag on one.
struct Hearing {
    listening: Listening,
    recognising: Recognising,
    overlapping: Option<voice2tts_core::streaming::Streaming>,
}

/// The ends of the graph the hearing stages plug into.
///
/// Also a struct, and for the duller reason: five channels and flags is past
/// the number of arguments anybody reads at a call site.
struct Wiring<'a> {
    shared: &'a Shared,
    tell: &'a Reporter,
    utterances: &'a Sender<Captured>,
    heard_audio: Inbox<Captured>,
    said: Sender<Said>,
}

/// Spawn whichever stages turn a microphone into recognised words.
///
/// Extracted from [`Session::start`] because it is genuinely a separate
/// decision: everything downstream of it is identical either way. Sentence
/// mode is two stages passing finished utterances; streaming is one stage that
/// listens and recognises together, because the growing buffer and the model
/// reading it are in a tight loop and a channel between them would carry the
/// same audio back and forth twice a second for nothing.
fn hearing(what: Hearing, wiring: Wiring<'_>, threads: &mut Vec<(Stage, JoinHandle<()>)>) {
    let Hearing {
        listening,
        recognising,
        overlapping,
    } = what;
    let Wiring {
        shared,
        tell,
        utterances,
        heard_audio,
        said,
    } = wiring;
    // Two shapes, chosen here. Sentence mode has a listening stage handing
    // finished utterances to a recognising one; streaming has a single
    // stage that does both, because the buffer and the model reading it
    // are in a tight loop. See `Session::overlapping`.
    match overlapping {
        None => {
            let listen_shared = shared.clone();
            let listen_tell = tell.clone();
            let listen_out = utterances.clone();
            started(
                threads,
                tell,
                Stage::Listen,
                spawn("voice2tts-listen", move || {
                    stages::listen(&listening, &listen_shared, &listen_tell, &listen_out);
                }),
            );

            let recognise_shared = shared.clone();
            let recognise_tell = tell.clone();
            started(
                threads,
                tell,
                Stage::Recognise,
                spawn("voice2tts-recognise", move || {
                    stages::recognise(
                        &recognising,
                        &recognise_shared,
                        &recognise_tell,
                        &heard_audio,
                        &said,
                    );
                }),
            );
        }
        Some(pacing) => {
            let together = stages::Overlapping::builder()
                .listening(listening)
                .recognising(recognising)
                .pacing(pacing)
                .build();
            let stream_shared = shared.clone();
            let stream_tell = tell.clone();
            // The utterance link is unused in this shape. Dropping the
            // receiver here rather than leaving it open is what makes
            // "nobody is listening" true rather than merely unlikely.
            drop(heard_audio);
            started(
                threads,
                tell,
                Stage::Stream,
                spawn("voice2tts-stream", move || {
                    stages::stream(&together, &stream_shared, &stream_tell, &said);
                }),
            );
        }
    }
}

/// Start one named stage thread.
///
/// # Errors
///
/// The operating system's reason — it is out of threads, which is a state the
/// app cannot fix and must not pretend about. [`started`] is where the answer
/// goes; the fallback this used to have was a bare `std::thread::spawn` of
/// nothing, which can itself panic in exactly the situation this fails in.
fn spawn<W>(name: &str, work: W) -> Result<JoinHandle<()>, std::io::Error>
where
    W: FnOnce() + Send + 'static,
{
    std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(work)
}

/// Put a started stage on the join list, or say which one never started.
///
/// A stage that could not start is reported as [`Event::Stopped`] and its
/// closure is dropped — which closes the channel ends it owned, so the rest
/// of the graph winds down exactly as it does when a stage finishes on
/// purpose. What must not happen is the 0.7 shape: carrying on as if the
/// stage existed, and joining something that never ran.
fn started(
    threads: &mut Vec<(Stage, JoinHandle<()>)>,
    tell: &Reporter,
    stage: Stage,
    outcome: Result<JoinHandle<()>, std::io::Error>,
) {
    match outcome {
        Ok(handle) => threads.push((stage, handle)),
        Err(why) => {
            tracing::error!(%stage, %why, "a stage thread could not be started");
            tell.say(Event::Stopped {
                stage,
                why: why.to_string(),
            });
        }
    }
}

#[cfg(test)]
mod tests {

    /// The property the typestate buys, written down where a reader will see
    /// it. There is no test that can assert a line does not compile — only a
    /// reviewer, and the type system.
    #[test]
    fn a_stopped_session_cannot_be_spoken_into() {
        // This is the line that must NOT compile:
        //
        //     let running = session.start();
        //     running.stop();
        //     running.say("hello", ...);   // `running` was moved by `stop`
        //
        // 0.7 checked this at runtime, from eighteen call sites, with a
        // transition table.
    }
}
