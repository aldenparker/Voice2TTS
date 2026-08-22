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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use voice2tts_core::endpoint::Utterance;
use voice2tts_core::language::{Heard, Spoken};
use voice2tts_core::pcm::{Pcm, SampleRate};

use crate::events::{Doing, Event, Source, Stage};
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

/// How long a stage has to run before its earlier failures are forgiven.
///
/// A minute. The retry budget exists to stop a stage that can *never* build
/// itself from looping for ever — not to bill a laptop's nightly sleep/wake
/// glitch against a lifetime allowance of five. A stint that ran this long
/// means the resource genuinely worked, so the next failure counts from one.
const RECOVERED_AFTER: Duration = Duration::from_mins(1);

/// How long the listening stage waits between checks when nothing is arriving.
///
/// Half a window. Short enough that no audio waits noticeably; long enough that
/// an idle app is not a busy loop on somebody's laptop battery.
const LISTEN_TICK: Duration = Duration::from_millis(16);

/// An utterance and the moment it ended.
///
/// The stamp is taken where the listener hands the audio on, which is the
/// closest the engine can get to "the person stopped talking" — and it is the
/// start of the one latency anybody feels: from that moment to the voice.
/// `core`'s [`Utterance`] cannot carry it, because `core` has no clock.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Captured {
    utterance: Utterance,
    since: Instant,
}

impl Captured {
    /// An utterance, stamped with when it ended.
    #[must_use]
    pub const fn new(utterance: Utterance, since: Instant) -> Self {
        Self { utterance, since }
    }

    /// The audio.
    #[must_use]
    pub const fn utterance(&self) -> &Utterance {
        &self.utterance
    }

    /// When the speech ended.
    #[must_use]
    pub const fn since(&self) -> Instant {
        self.since
    }
}

/// Words that were recognised, on their way to being composed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Said {
    text: String,
    language: Heard,
    source: Source,
    /// When the speech ended, or the text was typed — the start of the
    /// latency the voice is measured against. Carried, not re-stamped, so
    /// every stage's wait is in the number.
    since: Instant,
}

impl Said {
    /// Words somebody said, in the language they said them in, stamped with
    /// when they finished saying them.
    #[must_use]
    pub const fn new(
        text: String,
        language: Heard,
        source: Source,
        since: Instant,
    ) -> Self {
        Self {
            text,
            language,
            source,
            since,
        }
    }

    /// When the speech ended, or the text was typed.
    #[must_use]
    pub const fn since(&self) -> Instant {
        self.since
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
    /// Carried from the [`Said`] this was composed from — see there.
    since: Instant,
}

impl ToSpeak {
    /// Words ready to be spoken, still carrying when they were asked for.
    #[must_use]
    pub const fn new(
        text: String,
        language: Spoken,
        source: Source,
        since: Instant,
    ) -> Self {
        Self {
            text,
            language,
            source,
            since,
        }
    }

    /// When the speech ended, or the text was typed.
    #[must_use]
    pub const fn since(&self) -> Instant {
        self.since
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

/// The flags every stage can see: two levels, one latch, a mark, and stop.
///
/// Deliberately tiny — this is the only shared mutable state in the graph.
/// `speaking` and `holding` are *levels*: a stage that reads one a tick late
/// reads a few milliseconds less, where a missed "key went down" message
/// would be silence for as long as the key stayed down. `hushing` is a
/// *latch*: the interface sets it, and the speaking stage consumes it
/// exactly once, so one press stops one sentence rather than every sentence
/// after it. `discarded` is a *mark in time*: everything that entered the
/// graph before it is dropped by whichever stage holds it, so "drop what is
/// waiting" empties every queue without a message to each — see
/// [`Shared::discard_pending`]. `stopping` is one-way and final.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Shared {
    stopping: Arc<AtomicBool>,
    speaking: Arc<AtomicBool>,
    holding: Arc<AtomicBool>,
    hushing: Arc<AtomicBool>,
    /// When the graph was built; the origin the discard mark is measured from.
    epoch: Instant,
    /// Nanoseconds after `epoch` of the latest discard, or zero for never.
    discarded: Arc<AtomicU64>,
}

impl Default for Shared {
    fn default() -> Self {
        Self::new()
    }
}

impl Shared {
    /// Every flag down.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stopping: Arc::new(AtomicBool::new(false)),
            speaking: Arc::new(AtomicBool::new(false)),
            holding: Arc::new(AtomicBool::new(false)),
            hushing: Arc::new(AtomicBool::new(false)),
            epoch: Instant::now(),
            discarded: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Drop everything that is waiting anywhere in the graph.
    ///
    /// The mechanism is a mark in time rather than a message to each stage:
    /// every item carries when it entered the graph (`since`), and every
    /// stage that takes one from its inbox checks it against the mark and
    /// reports it as not said instead of working on it. That covers the
    /// links, the outboxes the listening and streaming stages keep, and the
    /// review on screen with one
    /// rule, and it cannot miss an item that was in flight between two stages
    /// at the moment the button was pressed. Pair it with [`Shared::hush`]
    /// for the sentence being spoken right now — this is about what is
    /// waiting, that is about what is playing.
    pub fn discard_pending(&self) {
        let mark = u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX);
        // At least one, because zero means "never".
        self.discarded.store(mark.max(1), Ordering::Relaxed);
    }

    /// Whether something that entered the graph at `since` has been discarded.
    #[must_use]
    pub fn is_discarded(&self, since: Instant) -> bool {
        let mark = self.discarded.load(Ordering::Relaxed);
        if mark == 0 {
            return false;
        }
        let entered = u64::try_from(since.saturating_duration_since(self.epoch).as_nanos())
            .unwrap_or(u64::MAX);
        entered < mark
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
    /// For the interface to show, and nothing else. The listening stage used
    /// to read it and stop feeding the detector — those windows are its own
    /// voice coming back, and without that the app talked to itself in a
    /// loop — but that is [`voice2tts_audio::echo`]'s job now, and no stage
    /// changes what it does because this is true.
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
            tracing::warn!(event = %dropped, "nobody is reading events");
        }
    }
}

/// How a stage retries: the wait between attempts, and the stint length that
/// forgives earlier failures.
///
/// One value rather than two adjacent `Duration` parameters, because those
/// are swappable at every call site and the compiler would never notice.
#[derive(Debug, Clone, Copy)]
struct Retrying {
    /// How long to wait between attempts.
    wait: Duration,
    /// A stint that ran at least this long resets the count.
    forgiven_after: Duration,
}

impl Retrying {
    /// A retry policy: wait this long between attempts, forgive after that.
    const fn new(wait: Duration, forgiven_after: Duration) -> Self {
        Self {
            wait,
            forgiven_after,
        }
    }
}

/// Run something that owns a resource, rebuilding it when it fails.
///
/// `build` makes the resource, `work` uses it until it returns. A `work` that
/// returns `Ok` has finished on purpose and is not restarted; one that returns
/// `Err` is a failure, and the stage tries again up to [`RETRIES`] times before
/// saying so and stopping. A stint that ran [`RECOVERED_AFTER`] first gets a
/// fresh budget — see that constant for why.
///
/// This is principle 8 with a function signature: recover, and say so loudly.
fn keep_going<R, B, W, E>(stage: Stage, shared: &Shared, tell: &Reporter, build: B, work: W)
where
    B: Fn() -> Result<R, E>,
    W: FnMut(R) -> Result<(), E>,
    E: std::fmt::Display,
{
    keep_going_every(
        stage,
        shared,
        tell,
        Retrying::new(BEFORE_RETRYING, RECOVERED_AFTER),
        build,
        work,
    );
}

/// [`keep_going`] with the retry policy given, so a test does not have to
/// spend ten seconds proving a stage gives up, or a minute proving one is
/// forgiven.
fn keep_going_every<R, B, W, E>(
    stage: Stage,
    shared: &Shared,
    tell: &Reporter,
    retrying: Retrying,
    build: B,
    mut work: W,
) where
    B: Fn() -> Result<R, E>,
    W: FnMut(R) -> Result<(), E>,
    E: std::fmt::Display,
{
    let mut tries = 0_u32;
    while !shared.stopping() {
        let stint = Instant::now();
        let outcome = build().and_then(&mut work);
        match outcome {
            Ok(()) => {
                tracing::debug!(%stage, "finished");
                return;
            }
            Err(why) => {
                // Whatever the stage last said it was doing, it is not doing
                // it now. Said before the failure, so a listener that dies
                // after "listening" does not leave "listening" on the window
                // -- the 0.7 shape of an app that went deaf and said ready.
                tell.say(Event::Now {
                    stage,
                    doing: Doing::Idle,
                });
                if stint.elapsed() >= retrying.forgiven_after {
                    tries = 0;
                }
                tries = tries.saturating_add(1);
                if tries > RETRIES || shared.stopping() {
                    tracing::error!(%stage, %why, "giving up");
                    tell.say(Event::Stopped {
                        stage,
                        why: why.to_string(),
                    });
                    return;
                }
                tracing::warn!(%stage, %why, tries, "failed; restarting");
                tell.say(Event::Recovering {
                    stage,
                    why: why.to_string(),
                });
                std::thread::sleep(retrying.wait);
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

    /// For the window, and every stage sees the same flag. It used to gate the
    /// listener -- half duplex -- before echo cancellation took that job.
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
            Instant::now(),
        );
        let ready = ToSpeak::new(
            said.text().to_owned(),
            Spoken::new(said.language().language()),
            said.source(),
            said.since(),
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
            Instant::now(),
        );
        assert_eq!(typed.text(), "hello");
        assert_eq!(typed.source(), Source::Typed);
        // `Heard`, not `Spoken`: it has not been through the composer yet, and
        // the type is what says so.
        assert_eq!(typed.language().language(), Language::English);
    }

    /// The discard mark: what entered before it is dropped, what enters
    /// after it is not, and nothing is dropped before anybody asked.
    #[test]
    fn the_discard_mark_divides_before_from_after() {
        let shared = Shared::new();
        let before = Instant::now();
        assert!(!shared.is_discarded(before), "nothing was asked for yet");
        std::thread::sleep(Duration::from_millis(2));
        shared.discard_pending();
        std::thread::sleep(Duration::from_millis(2));
        let after = Instant::now();
        assert!(
            shared.is_discarded(before),
            "the item that was waiting survived"
        );
        assert!(
            !shared.is_discarded(after),
            "the item that came later was dropped"
        );
    }

    /// A reporter nobody is reading must never block the audio path.
    #[test]
    fn reporting_into_the_void_does_not_wedge_a_stage() {
        let (to, inbox) = crate::link::news::<Event>();
        drop(inbox);
        let tell = Reporter::new(to);
        for _ignored in 0..100_u8 {
            tell.say(Event::Now {
                stage: Stage::Listen,
                doing: Doing::Listening,
            });
        }
    }

    /// A stage that fails says it is idle before it says it is restarting or
    /// stopped: whatever it last claimed to be doing, it is not doing it now.
    #[test]
    fn a_failing_stage_puts_its_indicator_down_first() {
        let shared = Shared::new();
        let (to, events) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        keep_going_every(
            Stage::Listen,
            &shared,
            &tell,
            Retrying::new(Duration::ZERO, Duration::from_mins(1)),
            || Ok::<(), String>(()),
            |()| Err("the device went away".to_owned()),
        );
        let said = events.take_ready();
        let first_idle = said.iter().position(|one| {
            matches!(
                one,
                Event::Now {
                    stage: Stage::Listen,
                    doing: Doing::Idle
                }
            )
        });
        let first_fault = said.iter().position(|one| {
            matches!(one, Event::Recovering { .. } | Event::Stopped { .. })
        });
        assert!(first_idle.is_some(), "never said idle: {said:?}");
        assert!(
            first_idle < first_fault,
            "idle came after the fault: {said:?}"
        );
        assert!(
            matches!(said.last(), Some(Event::Stopped { .. })),
            "it did not give up: {said:?}"
        );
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
            Stage::Listen,
            &shared,
            &tell,
            Retrying::new(Duration::ZERO, Duration::from_mins(1)),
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
            Stage::Listen,
            &shared,
            &tell,
            Retrying::new(Duration::ZERO, Duration::from_mins(1)),
            || Ok::<(), String>(()),
            |()| Err("the device is gone".to_owned()),
        );

        let said = events.take_ready();
        assert!(
            said.iter().any(|one| matches!(*one, Event::Stopped { .. })),
            "it gave up in silence: {said:?}"
        );
    }

    /// A stage that runs healthily between failures gets its budget back.
    /// Without this the count was cumulative for the life of the process, and
    /// five sleep/wake glitches across a month added up to a permanent stop.
    #[test]
    fn a_long_stint_forgives_the_earlier_failures() {
        use std::sync::atomic::AtomicU32;

        let shared = Shared::new();
        let (to, events) = crate::link::news::<Event>();
        let tell = Reporter::new(to);

        // Every stint runs longer than the forgiveness threshold and then
        // fails -- twice the budget's worth of times -- before finishing.
        // If failures accumulated, it would give up half way.
        let stints = Arc::new(AtomicU32::new(0));
        let counting = Arc::clone(&stints);
        keep_going_every(
            Stage::Listen,
            &shared,
            &tell,
            Retrying::new(Duration::ZERO, Duration::from_millis(5)),
            || Ok::<(), String>(()),
            move |()| {
                std::thread::sleep(Duration::from_millis(10));
                let so_far = counting.fetch_add(1, Ordering::Relaxed) + 1;
                if so_far <= RETRIES * 2 {
                    Err("a nightly glitch".to_owned())
                } else {
                    Ok(())
                }
            },
        );

        assert_eq!(
            stints.load(Ordering::Relaxed),
            RETRIES * 2 + 1,
            "healthy stints were billed against the lifetime budget"
        );
        let said = events.take_ready();
        assert!(
            !said.iter().any(|one| matches!(*one, Event::Stopped { .. })),
            "it gave up despite recovering every time: {said:?}"
        );
    }
}
