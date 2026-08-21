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

use voice2tts_core::endpoint::Utterance;
use voice2tts_core::language::Heard;

use crate::events::{Event, Source};
use crate::link::{self, Inbox, Sender, Waited};
use crate::stages::{
    self, Composing, Listening, Recognising, Reporter, Said, Shared, Speaking, ToSpeak,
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
    /// The substitution rules.
    composing: Composing,
    /// The voice and the output device.
    speaking: Speaking,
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
    threads: Vec<(&'static str, JoinHandle<()>)>,
    /// The head of the graph. Dropping it is what tells the stages to finish.
    utterances: Option<Sender<Utterance>>,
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

        let (utterances, heard_audio) = link::link::<Utterance>();
        let (said, heard_words) = link::link::<Said>();
        let (to_speak, ready) = link::link::<ToSpeak>();
        // The typed path joins where recognised speech does: at the composer,
        // so it goes through the same rules, the same translation, the same
        // voice and the same device.
        let typed = said.clone();

        let mut threads = Vec::with_capacity(4);

        let listening = self.listening;
        let listen_shared = shared.clone();
        let listen_tell = tell.clone();
        let listen_out = utterances.clone();
        threads.push((
            "listen",
            spawn("voice2tts-listen", move || {
                stages::listen(&listening, &listen_shared, &listen_tell, &listen_out);
            }),
        ));

        let recognising = self.recognising;
        let recognise_shared = shared.clone();
        let recognise_tell = tell.clone();
        threads.push((
            "recognise",
            spawn("voice2tts-recognise", move || {
                stages::recognise(
                    &recognising,
                    &recognise_shared,
                    &recognise_tell,
                    &heard_audio,
                    &said,
                );
            }),
        ));

        let composing = self.composing;
        let compose_shared = shared.clone();
        let compose_tell = tell.clone();
        threads.push((
            "compose",
            spawn("voice2tts-compose", move || {
                stages::compose(
                    &composing,
                    &compose_shared,
                    &compose_tell,
                    &heard_words,
                    &to_speak,
                );
            }),
        ));

        let speaking = self.speaking;
        let speak_shared = shared.clone();
        threads.push((
            "speak",
            spawn("voice2tts-speak", move || {
                stages::speak(&speaking, &speak_shared, &tell, &ready);
            }),
        ));

        tracing::info!(stages = threads.len(), "the graph is running");
        Running {
            shared,
            typed,
            events,
            threads,
            utterances: Some(utterances),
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
        let wanted = Said::new(text.to_owned(), language, source);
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
    /// For `--headless`, which has nothing else to do. `None` means every stage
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

    /// Whether the app is speaking right now.
    #[must_use]
    pub fn is_speaking(&self) -> bool {
        self.shared.is_speaking()
    }

    /// Stop, and wait for every stage to finish.
    ///
    /// Consumes the session: there is no such thing as a stopped `Running` that
    /// somebody might still call [`Running::say`] on.
    pub fn stop(mut self) {
        tracing::info!("stopping");
        self.shared.stop();
        // Dropping the head of the graph is what tells each stage in turn to
        // finish. The flag alone would leave a stage blocked on its inbox.
        drop(self.utterances.take());

        for (name, handle) in self.threads.drain(..) {
            if handle.join().is_err() {
                // A panicked stage is a bug, and the app is stopping anyway.
                // Reported rather than propagated: taking the whole process
                // down while shutting it down helps nobody.
                tracing::error!(stage = name, "a stage panicked");
            }
        }
        tracing::info!("stopped");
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
        for (name, handle) in self.threads.drain(..) {
            if handle.join().is_err() {
                tracing::error!(stage = name, "a stage panicked");
            }
        }
    }
}

/// Start one named stage thread.
///
/// Spawning fails when the operating system is out of threads, which is a state
/// the app cannot fix and must not pretend about. A stage that could not start
/// becomes a thread that finishes immediately, so the graph shuts down cleanly
/// rather than joining something that never existed — and the log says which
/// one, which is the part somebody can act on.
fn spawn<W>(name: &str, work: W) -> JoinHandle<()>
where
    W: FnOnce() + Send + 'static,
{
    std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(work)
        .unwrap_or_else(|why| {
            tracing::error!(stage = name, %why, "a stage thread could not be started");
            std::thread::spawn(|| {})
        })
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
