//! The four threads, and what each of them owns.
//!
//! Every stage follows the same shape: it owns its resource, it reads one
//! typed inbox, it writes one typed outbox, and it finishes when its inbox
//! closes. None of them can reach another's state, because none of them has it.
//!
//! One file per stage — [`mod@listen`], [`mod@recognise`], [`mod@compose`],
//! [`mod@review`], [`mod@speak`], and the combined [`mod@stream`] — with that
//! stage's tests beside it. What lives here is what every stage shares: the
//! messages between them, the flags they can all see, and the restart loop.
//!
//! # Restart lives in the stage, not above it
//!
//! A supervisor that respawns threads has to own their channel ends, which
//! means the ends outlive the stage and "is this stage running" becomes a
//! question with two answers. Instead each stage keeps its own loop: build the
//! resource, run until it fails, report, wait, build again. The channel ends
//! never move, and a stage that gives up drops its outbox — which is how every
//! stage after it learns to finish.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use voice2tts_core::language::{Heard, Spoken};
use voice2tts_core::pcm::{Pcm, SampleRate};

use crate::events::{Event, Source};
use crate::link::{Inbox, Sender, Waited};

pub mod compose;
pub mod listen;
pub mod recognise;
pub mod review;
pub mod speak;
pub mod stream;

pub use compose::{Composing, compose};
pub use listen::{ListenFault, Listening, listen};
pub use recognise::{Recognising, recognise};
pub use review::{Verdict, review};
pub use speak::{SpeakFault, Speaking, speak};
pub use stream::{Overlapping, StreamFault, stream};

/// How long a stage waits before trying again after a failure.
///
/// Two seconds. Long enough that a device being re-enumerated has finished,
/// short enough that somebody who just plugged their headset back in does not
/// wonder whether it worked.
const BEFORE_RETRYING: Duration = Duration::from_secs(2);

/// How many times a stage rebuilds itself before giving up.
///
/// Not unlimited. A microphone that has genuinely gone needs somebody told, and
/// a stage retrying for ever is a stage that never says so.
const RETRIES: u32 = 5;

/// How long the listening stage waits between checks when nothing is arriving.
///
/// Half a window. Short enough that no audio waits noticeably; long enough that
/// an idle app is not a busy loop on somebody's laptop battery.
const LISTEN_TICK: Duration = Duration::from_millis(16);

/// Words that were recognised, on their way to being composed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Said {
    text: String,
    language: Heard,
    source: Source,
}

impl Said {
    /// Words somebody said, in the language they said them in.
    #[must_use]
    pub const fn new(text: String, language: Heard, source: Source) -> Self {
        Self {
            text,
            language,
            source,
        }
    }

    /// What was said.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The language it was said in.
    #[must_use]
    pub const fn language(&self) -> Heard {
        self.language
    }

    /// Where it came from.
    #[must_use]
    pub const fn source(&self) -> Source {
        self.source
    }
}

/// Words on their way to a voice.
///
/// [`Spoken`] rather than [`Heard`], and that is the whole point of the two
/// types: the composer produces one and the voice takes one, so text that has
/// not been through the composer cannot reach synthesis, and the language it
/// carries is the language of the *words* rather than of whatever was asked
/// for.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ToSpeak {
    text: String,
    language: Spoken,
    source: Source,
}

impl ToSpeak {
    /// Words ready to be spoken.
    #[must_use]
    pub const fn new(text: String, language: Spoken, source: Source) -> Self {
        Self {
            text,
            language,
            source,
        }
    }

    /// What will be said.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The language the words are actually in.
    #[must_use]
    pub const fn language(&self) -> Spoken {
        self.language
    }

    /// Where it came from.
    #[must_use]
    pub const fn source(&self) -> Source {
        self.source
    }
}

/// The three flags every stage can see.
///
/// Deliberately tiny. This is the only shared mutable state in the graph, it is
/// three booleans, and each is something a stage needs to *ask* rather than be
/// told: "should I stop", "is the app speaking right now", and "is the talk key
/// down".
///
/// The third one is a flag rather than a channel because it is a *level*, not
/// an event. A stage that missed a "key went down" message would record
/// nothing and never find out; a stage that reads the flag late records a few
/// milliseconds less. The interface writes it and the listener reads it, and
/// neither has to keep a state machine in step with the other.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Shared {
    stopping: Arc<AtomicBool>,
    speaking: Arc<AtomicBool>,
    holding: Arc<AtomicBool>,
    hushing: Arc<AtomicBool>,
}

impl Default for Shared {
    fn default() -> Self {
        Self::new()
    }
}

impl Shared {
    /// A fresh pair of flags, both false.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stopping: Arc::new(AtomicBool::new(false)),
            speaking: Arc::new(AtomicBool::new(false)),
            holding: Arc::new(AtomicBool::new(false)),
            hushing: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Ask every stage to finish.
    pub fn stop(&self) {
        self.stopping.store(true, Ordering::Relaxed);
    }

    /// Whether stages should finish.
    #[must_use]
    pub fn stopping(&self) -> bool {
        self.stopping.load(Ordering::Relaxed)
    }

    /// Whether the app is speaking right now.
    ///
    /// The listening stage reads this and stops feeding the detector: those
    /// windows are its own voice coming back, and without this the app talks to
    /// itself in a loop.
    #[must_use]
    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Relaxed)
    }

    /// Say whether the app is speaking.
    fn set_speaking(&self, yes: bool) {
        self.speaking.store(yes, Ordering::Relaxed);
    }

    /// Whether the talk key is down right now.
    ///
    /// Only meaningful under [`voice2tts_core::modes::TriggerMode::Ptt`] and
    /// `Both`. Under voice detection alone nothing writes it.
    #[must_use]
    pub fn is_holding(&self) -> bool {
        self.holding.load(Ordering::Relaxed)
    }

    /// Say whether the talk key is down.
    ///
    /// Written by whatever is watching the keyboard — the window, today. The
    /// graph never asks for it, which is what keeps the platform out of here.
    pub fn hold(&self, down: bool) {
        self.holding.store(down, Ordering::Relaxed);
    }

    /// Stop the voice mid-sentence.
    ///
    /// The feature everybody needs and nobody thinks about until the app is
    /// halfway through reading out something they did not mean to send.
    /// Cleared by the speaking stage once it has acted, so this is a message
    /// rather than a mode.
    pub fn hush(&self) {
        self.hushing.store(true, Ordering::Relaxed);
    }

    /// Whether the voice has been asked to stop.
    #[must_use]
    pub fn is_hushing(&self) -> bool {
        self.hushing.load(Ordering::Relaxed)
    }

    /// Take the request, so the next sentence is not cut too.
    fn heard_the_hush(&self) -> bool {
        self.hushing.swap(false, Ordering::Relaxed)
    }
}

/// Where a stage sends what it wants the interface to know.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Reporter {
    to: Sender<Event>,
}

impl Reporter {
    /// Report to this channel.
    #[must_use]
    pub const fn new(to: Sender<Event>) -> Self {
        Self { to }
    }

    /// Say something. Never blocks: an interface that has stopped reading must
    /// not be able to wedge the audio path.
    pub fn say(&self, event: Event) {
        if let Err(dropped) = self.to.offer(event) {
            // The one place an event is lost. Logged rather than queued,
            // because a queue in front of a stopped reader is a memory leak
            // that ends in the same place.
            tracing::debug!(event = %dropped, "nobody is reading events");
        }
    }
}

/// Run something that owns a resource, rebuilding it when it fails.
///
/// `build` makes the resource, `work` uses it until it returns. A `work` that
/// returns `Ok` has finished on purpose and is not restarted; one that returns
/// `Err` is a failure, and the stage tries again up to [`RETRIES`] times before
/// saying so and stopping.
///
/// This is principle 8 with a function signature: recover, and say so loudly.
fn keep_going<R, B, W, E>(
    name: &'static str,
    shared: &Shared,
    tell: &Reporter,
    build: B,
    work: W,
) where
    B: Fn() -> Result<R, E>,
    W: FnMut(R) -> Result<(), E>,
    E: std::fmt::Display,
{
    keep_going_every(name, shared, tell, BEFORE_RETRYING, build, work);
}

/// [`keep_going`] with the wait between attempts given, so a test does not
/// have to spend ten seconds proving a stage gives up.
fn keep_going_every<R, B, W, E>(
    name: &'static str,
    shared: &Shared,
    tell: &Reporter,
    patience: Duration,
    build: B,
    mut work: W,
) where
    B: Fn() -> Result<R, E>,
    W: FnMut(R) -> Result<(), E>,
    E: std::fmt::Display,
{
    let mut tries = 0_u32;
    while !shared.stopping() {
        let outcome = build().and_then(&mut work);
        match outcome {
            Ok(()) => {
                tracing::debug!(stage = name, "finished");
                return;
            }
            Err(why) => {
                tries = tries.saturating_add(1);
                if tries > RETRIES || shared.stopping() {
                    tracing::error!(stage = name, %why, "giving up");
                    tell.say(Event::Stopped {
                        stage: name,
                        why: why.to_string(),
                    });
                    return;
                }
                tracing::warn!(stage = name, %why, tries, "failed; restarting");
                tell.say(Event::Recovering {
                    stage: name,
                    why: why.to_string(),
                });
                std::thread::sleep(patience);
            }
        }
    }
}

/// Wait for one item, giving up when the app is stopping.
fn wait_once<T>(inbox: &Inbox<T>, shared: &Shared) -> Waited<T> {
    loop {
        match inbox.next_within(LISTEN_TICK) {
            Waited::Got(item) => return Waited::Got(item),
            Waited::Closed => return Waited::Closed,
            Waited::Nothing if shared.stopping() => return Waited::Closed,
            Waited::Nothing => {}
        }
    }
}

/// A silent block of audio, for a test that needs some.
#[must_use]
#[doc(hidden)]
pub fn silence(how_long: Duration) -> Pcm {
    let rate = SampleRate::recognition();
    let per_second = usize::try_from(rate.into_inner()).unwrap_or(16_000);
    let samples = usize::try_from(how_long.as_millis()).unwrap_or(0) * per_second / 1000;
    Pcm::new(vec![0.0; samples], rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice2tts_core::language::Language;

    use crate::events::Doing;

    #[test]
    fn stopping_is_visible_to_every_stage() {
        let shared = Shared::new();
        assert!(!shared.stopping());
        shared.stop();
        assert!(shared.stopping());
    }

    /// Half duplex. Without this the app hears its own voice and answers it.
    #[test]
    fn speaking_is_visible_to_the_listener() {
        let shared = Shared::new();
        assert!(!shared.is_speaking());
        shared.set_speaking(true);
        assert!(shared.is_speaking());
        // Cloning shares the flags -- each stage holds its own handle.
        let elsewhere = shared.clone();
        assert!(elsewhere.is_speaking());
        shared.set_speaking(false);
        assert!(!elsewhere.is_speaking());
    }

    /// `Heard` in, `Spoken` out. The types are the contract, and this is the
    /// line that would not compile if they were both `String`.
    #[test]
    fn what_flows_between_the_stages_carries_its_language() {
        let said = Said::new(
            "hello".to_owned(),
            Heard::new(Language::English),
            Source::Microphone,
        );
        let ready = ToSpeak::new(
            said.text().to_owned(),
            Spoken::new(said.language().language()),
            said.source(),
        );
        assert_eq!(ready.language().language(), Language::English);
        assert_eq!(ready.source(), Source::Microphone);
    }

    /// Typed text enters the graph as a `Said` — the same thing recognition
    /// produces — so it goes through the composer's rules and translation
    /// rather than straight to the voice. 0.7 had a second path and it drifted:
    /// typed text was never translated, and nothing said so.
    #[test]
    fn typed_text_enters_where_recognised_speech_does() {
        let typed = Said::new(
            "hello".to_owned(),
            Heard::new(Language::English),
            Source::Typed,
        );
        assert_eq!(typed.text(), "hello");
        assert_eq!(typed.source(), Source::Typed);
        // `Heard`, not `Spoken`: it has not been through the composer yet, and
        // the type is what says so.
        assert_eq!(typed.language().language(), Language::English);
    }

    /// A reporter nobody is reading must never block the audio path.
    #[test]
    fn reporting_into_the_void_does_not_wedge_a_stage() {
        let (to, inbox) = crate::link::news::<Event>();
        drop(inbox);
        let tell = Reporter::new(to);
        for _ignored in 0..100_u8 {
            tell.say(Event::Now(Doing::Listening));
        }
    }

    /// A stage that finishes on purpose is not restarted; one that fails is.
    #[test]
    fn a_stage_that_fails_is_rebuilt_and_a_stage_that_finishes_is_not() {
        use std::sync::atomic::AtomicU32;

        let shared = Shared::new();
        let (to, events) = crate::link::news::<Event>();
        let tell = Reporter::new(to);

        let built = Arc::new(AtomicU32::new(0));
        let counting = Arc::clone(&built);
        keep_going_every(
            "test",
            &shared,
            &tell,
            Duration::ZERO,
            move || {
                counting.fetch_add(1, Ordering::Relaxed);
                Ok::<u32, String>(counting.load(Ordering::Relaxed))
            },
            |attempt| {
                if attempt < 3 {
                    Err("not yet".to_owned())
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(built.load(Ordering::Relaxed), 3, "it did not retry");

        // ...and it said so each time rather than recovering in silence.
        let said = events.take_ready();
        assert!(
            said.iter()
                .filter(|one| matches!(**one, Event::Recovering { .. }))
                .count()
                >= 2,
            "recovery was silent: {said:?}"
        );
    }

    /// And a stage that keeps failing gives up, out loud, rather than retrying
    /// for ever with nobody told.
    #[test]
    fn a_stage_that_never_works_gives_up_and_says_so() {
        let shared = Shared::new();
        let (to, events) = crate::link::news::<Event>();
        let tell = Reporter::new(to);

        keep_going_every(
            "test",
            &shared,
            &tell,
            Duration::ZERO,
            || Ok::<(), String>(()),
            |()| Err("the device is gone".to_owned()),
        );

        let said = events.take_ready();
        assert!(
            said.iter().any(|one| matches!(*one, Event::Stopped { .. })),
            "it gave up in silence: {said:?}"
        );
    }
}
