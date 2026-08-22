//! The four threads, and what each of them owns.
//!
//! Every stage follows the same shape: it owns its resource, it reads one
//! typed inbox, it writes one typed outbox, and it finishes when its inbox
//! closes. None of them can reach another's state, because none of them has it.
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
use std::time::{Duration, Instant};

use voice2tts_audio::capture::Capture;
use voice2tts_audio::devices::{Chosen, Devices, Direction};
use voice2tts_audio::playback::{Played, Sink};
use voice2tts_audio::resample;
use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::endpoint::{Endpointing, Probability, Segmenter, WINDOW};
use voice2tts_core::language::{Heard, Spoken};
use voice2tts_core::modes::{TriggerMode, WhisperTask};
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::silence::{Hearing, Watch};
use voice2tts_core::substitutions::Substituter;
use voice2tts_core::units::{BeamSize, Gain, ReviewTimeout};
use voice2tts_models::recognise::{Recogniser, Transcript};
use voice2tts_models::runtime::Onnx;
use voice2tts_models::synth::Synthesiser;
use voice2tts_models::translate::Chain;
use voice2tts_models::vad::Silero;

use crate::events::{Doing, Event, Source, Ticket};
use crate::link::{Handed, Inbox, Sender, Waited};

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

/// Everything the listening stage needs to rebuild itself.
///
/// Private fields and one constructor, so a stage cannot be handed half its
/// parts and find out on the audio thread.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Listening {
    device: Chosen,
    rules: Endpointing,
    detector: std::path::PathBuf,
    runtime: Onnx,
    /// What starts an utterance: a held key, the detector, or either.
    trigger: TriggerMode,
}

impl Listening {
    /// A microphone, the rules for when speech starts and stops, the detector
    /// that decides, and what is allowed to start one.
    #[must_use]
    pub const fn new(
        device: Chosen,
        rules: Endpointing,
        detector: std::path::PathBuf,
        runtime: Onnx,
        trigger: TriggerMode,
    ) -> Self {
        Self {
            device,
            rules,
            detector,
            runtime,
            trigger,
        }
    }
}

/// Why listening stopped.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ListenFault {
    /// No microphone, or not the one that was asked for.
    #[error(transparent)]
    Device(#[from] voice2tts_audio::devices::DeviceFault),
    /// The microphone would not open, or went away.
    #[error(transparent)]
    Capture(#[from] voice2tts_audio::capture::CaptureFault),
    /// Voice detection would not load, or failed.
    #[error(transparent)]
    Detector(#[from] voice2tts_models::vad::VadFault),
    /// The audio could not be brought to the rate the detector needs.
    #[error(transparent)]
    Resample(#[from] voice2tts_audio::resample::ResampleFault),
}

/// Listen to a microphone and hand on whole utterances.
///
/// Owns the capture stream, the detector and its state machine. Runs until
/// [`Shared::stop`], rebuilding itself if the device goes away — which is the
/// case that matters, because a headset being unplugged is a Tuesday.
pub fn listen(
    what: &Listening,
    shared: &Shared,
    tell: &Reporter,
    out: &Sender<crate::Utterance>,
) {
    keep_going(
        "listen",
        shared,
        tell,
        || {
            let devices = Devices::list(Direction::Input)?;
            let chosen = devices.resolve(&what.device)?;
            let heard = Capture::open(chosen)?;
            let detector = Silero::load(&what.detector, what.runtime)?;
            Ok::<_, ListenFault>((heard, detector))
        },
        |(mut heard, mut detector)| {
            let mut segmenter = Segmenter::new(what.rules, SampleRate::recognition());
            // Built once, here, and fed every block. Building one per block
            // computes a sixty-five-thousand-entry sinc table sixty times a
            // second, which stalls the capture thread -- and the microphone
            // then reports "a buffer underrun or overrun occurred", which is
            // a message about the symptom. See `resample::Stream`.
            let mut converting =
                resample::Stream::new(heard.rate(), SampleRate::recognition())?;
            let mut pending: Vec<f32> = Vec::with_capacity(WINDOW * 4);
            let mut was_speaking = false;
            let mut saying = Doing::Listening;
            // A microphone delivering exact zeros looks, from in here, exactly
            // like a quiet room: the detector finds nothing, nothing is
            // recognised, and the window says "listening" for as long as
            // somebody keeps talking. See `voice2tts_core::silence`.
            let mut watch = Watch::new();
            tell.say(Event::Now(Doing::Listening));

            while !shared.stopping() {
                if let Some(why) = heard.stopped() {
                    return Err(ListenFault::Capture(why));
                }

                // Half duplex, on purpose. While the app is speaking, those
                // windows are its own voice coming back; feeding them in makes
                // it talk to itself. What was captured BEFORE it started is
                // real, so `suspend` hands it over rather than discarding it —
                // which is the 0.7 bug `reset()` had here.
                if shared.is_speaking() {
                    if !was_speaking {
                        was_speaking = true;
                        if let Some(pending_speech) = segmenter.suspend()
                            && out.hand_on(pending_speech) == Handed::NobodyLeft
                        {
                            return Ok(());
                        }
                        detector.reset();
                        pending.clear();
                    }
                    let _discarded = heard.take();
                    std::thread::sleep(LISTEN_TICK);
                    continue;
                }
                was_speaking = false;

                let arrived = heard.take();
                if arrived.is_empty() {
                    std::thread::sleep(LISTEN_TICK);
                    continue;
                }
                if watch.heard(arrived.samples(), arrived.duration())
                    == Hearing::NothingAtAll
                {
                    tell.say(Event::Advises(Advice::serious(
                        Watch::describe(heard.device()),
                        Where::Audio,
                    )));
                }
                pending.extend_from_slice(&converting.feed(arrived.samples())?);

                // Push-to-talk is the same segmenter with the answer supplied.
                // Held means certainly speech, released means certainly not,
                // and the endpointing rules then do what they always do -- so
                // the pre-roll, the hangover and the maximum length are the
                // same code in both modes rather than two that drift.
                let held = shared.is_holding();
                while pending.len() >= WINDOW {
                    let window: Vec<f32> = pending.drain(..WINDOW).collect();
                    let speech = decide(what.trigger, held, &mut detector, &window)?;
                    if let Some(utterance) = segmenter.push(&window, speech)
                        && out.hand_on(utterance) == Handed::NobodyLeft
                    {
                        return Ok(());
                    }
                }

                // Reported rather than inferred. An interface that works this
                // out from a level meter is an interface that lights up for a
                // door slamming.
                let now = if segmenter.is_speaking() {
                    Doing::Hearing
                } else {
                    Doing::Listening
                };
                if now != saying {
                    saying = now;
                    tell.say(Event::Now(now));
                }
            }

            // Stopping is not a reason to throw away a half-finished sentence.
            if let Some(last) = segmenter.flush() {
                let _handed = out.hand_on(last);
            }
            Ok(())
        },
    );
}

/// Whether this window is speech, according to whatever gets to say so.
///
/// # Three modes, one segmenter
///
/// Push-to-talk does not get its own loop. It supplies the answer the detector
/// would have given — certain while the key is down, certain-not while it is
/// up — and everything after that is the same code: the same pre-roll, the same
/// hangover, the same maximum length. Two loops would be two sets of those, and
/// they would drift.
///
/// `Both` is the union, which is what it says: the key forces speech on, and
/// the detector is still free to start one without it.
///
/// The detector is run even under push-to-talk, deliberately. It costs about
/// a millisecond per window and it means the mode can be changed without
/// reloading anything — and it is what makes `Both` a matter of an `||` rather
/// than a second code path.
fn decide(
    trigger: TriggerMode,
    held: bool,
    detector: &mut Silero,
    window: &[f32],
) -> Result<Probability, ListenFault> {
    let heard = detector.hear(window)?;
    Ok(match trigger {
        TriggerMode::Vad => heard,
        TriggerMode::Ptt => {
            if held {
                Probability::certain()
            } else {
                Probability::silent()
            }
        }
        TriggerMode::Both => {
            if held {
                Probability::certain()
            } else {
                heard
            }
        }
    })
}

/// Everything the recognition stage needs to rebuild itself.
///
/// Six parts, so a builder rather than a constructor nobody can read at the
/// call site. `bon`'s is typestate: a missing one is a compile error.
#[derive(Debug, Clone, bon::Builder)]
#[non_exhaustive]
pub struct Recognising {
    /// The model's directory.
    model: std::path::PathBuf,
    /// Where it runs.
    device: ct2rs::Device,
    /// At what precision.
    compute: voice2tts_core::modes::ComputeType,
    /// The language being spoken. `Heard`, not `Spoken` -- Whisper is told
    /// what is going IN.
    language: Heard,
    /// What the recogniser is asked for.
    task: WhisperTask,
    /// How many candidates it carries.
    beam: BeamSize,
    /// How many threads the model may use.
    #[builder(default)]
    threads: voice2tts_core::units::Threads,
}

/// Recognise utterances and hand on what was said.
pub fn recognise(
    what: &Recognising,
    shared: &Shared,
    tell: &Reporter,
    inbox: &Inbox<crate::Utterance>,
    out: &Sender<Said>,
) {
    keep_going(
        "recognise",
        shared,
        tell,
        || Recogniser::load(&what.model, what.device, what.compute, what.threads),
        |model| {
            while !shared.stopping() {
                let Waited::Got(utterance) = wait_once(inbox, shared) else {
                    break;
                };
                tell.say(Event::Now(Doing::Thinking));
                let heard =
                    model.hear(utterance.audio(), what.language, what.task, what.beam)?;
                match heard {
                    Transcript::Words(text) => {
                        tell.say(Event::Recognised {
                            text: text.clone(),
                            language: what.language,
                        });
                        if out.hand_on(Said::new(text, what.language, Source::Microphone))
                            == Handed::NobodyLeft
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
            }
            Ok(())
        },
    );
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

/// Everything the composing stage needs.
///
/// No models yet: translation arrives in M4, and until then this is the two
/// substitution lists and the fact that the words come out in the language they
/// went in.
#[derive(Debug)]
#[non_exhaustive]
pub struct Composing {
    source_rules: Substituter,
    target_rules: Substituter,
    /// The chain, when translation is by downloaded models.
    ///
    /// `None` covers both "translation is off" and "the recogniser does it" —
    /// which look identical from here, because in both cases the words arriving
    /// are already in the language they will be spoken in.
    chain: Option<Chain>,
    /// What language the words come out in.
    ///
    /// Worked out once, by the plan, rather than by this stage. Deciding it
    /// here would be a second place that reasons about languages, which is
    /// exactly what [`voice2tts_core::plan`] exists to prevent.
    speaking: Spoken,
}

impl Composing {
    /// The two rule lists and the chain, in the order they run: source rules
    /// correct what was misheard, translation carries the corrected words
    /// across, and target rules correct what the voice says badly.
    #[must_use]
    pub const fn new(
        source_rules: Substituter,
        target_rules: Substituter,
        chain: Option<Chain>,
        speaking: Spoken,
    ) -> Self {
        Self {
            source_rules,
            target_rules,
            chain,
            speaking,
        }
    }
}

/// Apply the rules and hand on something to say.
pub fn compose(
    what: &Composing,
    shared: &Shared,
    tell: &Reporter,
    inbox: &Inbox<Said>,
    out: &Sender<ToSpeak>,
) {
    while !shared.stopping() {
        let Waited::Got(said) = wait_once(inbox, shared) else {
            break;
        };

        // Source rules first: they correct the words that were actually said,
        // so they have to run before anything translates them. A translator
        // handed a misheard name carries the mistake across faithfully.
        let corrected = what.source_rules.apply(said.text());

        // Then translation, if that is how this is set up.
        let carried = match what.chain.as_ref() {
            None => corrected,
            Some(chain) => match chain.translate(&corrected) {
                Ok(translated) => translated,
                Err(why) => {
                    // One sentence lost, not a dead stage: the next may be
                    // fine. Said out loud rather than falling back to the
                    // source text, which is what 0.7's `pipeline.py:965` did —
                    // so a user heard their own words in the wrong language
                    // with no message at all.
                    tracing::warn!(%why, "nothing was translated");
                    tell.say(Event::Recovering {
                        stage: "compose",
                        why: why.to_string(),
                    });
                    continue;
                }
            },
        };

        // Target rules last: pronunciation is a property of the output
        // language, so an English list applied to German output is nonsense.
        let language = what.speaking;
        let ready = what.target_rules.apply(&carried);

        if ready.trim().is_empty() {
            tell.say(Event::HeardNothing {
                why: format!("the substitution rules removed all of {:?}", said.text()),
            });
            continue;
        }

        if out.hand_on(ToSpeak::new(ready, language, said.source())) == Handed::NobodyLeft {
            break;
        }
    }
}

/// What a person decided about one utterance.
///
/// An enum rather than an `Option<String>`: "no text" and "do not say it" are
/// different answers, and 0.7 conflated them — a review that timed out
/// discarded the words while a review whose hook *failed* spoke them
/// unreviewed. Two paths through one feature, opposite outcomes, neither
/// reported.
///
/// Both variants carry a [`Ticket`], because an answer that does not say which
/// review it is about can be applied to the wrong one. See [`Ticket`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Say this. Possibly edited, which is the point of showing it.
    Say {
        /// Which review this answers.
        ticket: Ticket,
        /// What to say, as the person left it.
        text: String,
    },
    /// Do not say it.
    Discard {
        /// Which review this answers.
        ticket: Ticket,
    },
}

impl Verdict {
    /// Which review this is about.
    #[must_use]
    pub const fn ticket(&self) -> Ticket {
        match *self {
            Self::Say { ticket, .. } | Self::Discard { ticket } => ticket,
        }
    }
}

/// Hold each utterance until somebody approves it, or the wait runs out.
///
/// # Why the deadline lives here and not in the window
///
/// Because a window can be closed, hidden behind a full-screen game, or
/// wedged, and the graph must not wait on it for ever. 0.7 put the wait in the
/// interface with `threading.Event.wait(timeout)`, and a `review_timeout_s` of
/// zero — which its own settings file allowed — meant *no timeout at all*. The
/// one feature whose purpose is that nothing unreviewed is spoken held the
/// whole pipeline open until the app was killed.
///
/// [`voice2tts_core::units::ReviewTimeout`] cannot be zero, and the wait is
/// here, in a stage that reports what it did either way.
///
/// # Silence means do not say it
///
/// A review nobody answered discards the text. That is the only safe default:
/// the feature exists for the case where saying the wrong thing matters, and
/// somebody who has walked away from the machine has not approved anything.
pub fn review(
    patience: ReviewTimeout,
    shared: &Shared,
    tell: &Reporter,
    inbox: &Inbox<ToSpeak>,
    verdicts: &Inbox<Verdict>,
    out: &Sender<ToSpeak>,
) {
    let waiting = Duration::from_secs(u64::from(patience.into_inner()));
    let mut ticket = Ticket::first();

    while !shared.stopping() {
        let Waited::Got(wanted) = wait_once(inbox, shared) else {
            break;
        };

        ticket = ticket.next();
        tell.say(Event::Reviewing {
            ticket,
            text: wanted.text().to_owned(),
            language: wanted.language(),
        });

        let deadline = Instant::now().checked_add(waiting);
        let decided = loop {
            let left = deadline
                .map_or(waiting, |end| end.saturating_duration_since(Instant::now()));
            if left.is_zero() {
                break None;
            }
            match verdicts.next_within(left) {
                // An answer about a review that is no longer on screen: a
                // double click, or a decision that landed just after its own
                // timeout. Ignored by NAME rather than by timing, because
                // timing cannot tell the two apart -- see `Ticket`.
                Waited::Got(one) if one.ticket() != ticket => {
                    tracing::debug!(
                        "an answer arrived about a review that had already passed"
                    );
                }
                Waited::Got(one) => break Some(one),
                Waited::Nothing => break None,
                // The interface is gone. Everything after this would wait the
                // full timeout and then discard, which is a slow shutdown.
                Waited::Closed => return,
            }
        };

        let Some(decided) = decided else {
            tell.say(Event::NotSaid {
                text: wanted.text().to_owned(),
                why: format!("nobody approved it within {} s", patience.into_inner()),
            });
            continue;
        };

        match decided {
            Verdict::Say { ticket: _, text } => {
                let handed =
                    out.hand_on(ToSpeak::new(text, wanted.language(), wanted.source()));
                if handed == Handed::NobodyLeft {
                    break;
                }
            }
            Verdict::Discard { ticket: _ } => {
                tell.say(Event::NotSaid {
                    text: wanted.text().to_owned(),
                    why: "discarded".to_owned(),
                });
            }
        }
    }
}

/// Everything the speaking stage needs to rebuild itself.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Speaking {
    voice: voice2tts_models::voices::Installed,
    device: Chosen,
    gain: Gain,
    runtime: Onnx,
}

impl Speaking {
    /// A voice that is already in the catalogue, and where to play it.
    #[must_use]
    pub const fn new(
        voice: voice2tts_models::voices::Installed,
        device: Chosen,
        gain: Gain,
        runtime: Onnx,
    ) -> Self {
        Self {
            voice,
            device,
            gain,
            runtime,
        }
    }
}

/// Why speaking stopped.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SpeakFault {
    /// No output device, or not the one that was asked for.
    #[error(transparent)]
    Device(#[from] voice2tts_audio::devices::DeviceFault),
    /// The device would not open, or went away.
    #[error(transparent)]
    Playback(#[from] voice2tts_audio::playback::PlaybackFault),
    /// The voice would not load.
    #[error(transparent)]
    Synth(#[from] voice2tts_models::synth::SynthFault),
}

/// Synthesise and play.
///
/// One stage rather than two: the moment audio exists it goes to the device, so
/// a channel between them would carry every buffer exactly once with nothing
/// ever waiting in it. The device's own ring is in
/// [`voice2tts_audio::playback`], where it belongs.
pub fn speak(what: &Speaking, shared: &Shared, tell: &Reporter, inbox: &Inbox<ToSpeak>) {
    keep_going(
        "speak",
        shared,
        tell,
        || {
            let devices = Devices::list(Direction::Output)?;
            let chosen = devices.resolve(&what.device)?;
            let sink = Sink::open(chosen, what.gain)?;
            let voice = Synthesiser::load(&what.voice, what.runtime)?;
            Ok::<_, SpeakFault>((sink, voice))
        },
        |(mut sink, mut voice)| {
            while !shared.stopping() {
                if let Some(why) = sink.stopped() {
                    // The check 0.7's output never had. Without it the app
                    // goes on transcribing into a device that is not there,
                    // and the window says "speaking".
                    return Err(SpeakFault::Playback(why));
                }
                let Waited::Got(wanted) = wait_once(inbox, shared) else {
                    break;
                };

                // Set before synthesis, not after: the listener has to stop
                // feeding the detector before any sound comes out, or the first
                // syllable of the app's own voice becomes the start of an
                // utterance.
                shared.set_speaking(true);
                tell.say(Event::Now(Doing::Speaking));

                // A stop pressed while the previous sentence was finishing is
                // about that sentence, not this one. Taken here so it cannot
                // silence something nobody asked it to.
                let _stale = shared.heard_the_hush();

                let spoken = voice.speak(wanted.text());
                match spoken {
                    Ok(audio) => {
                        match sink.play_while(&audio, || !shared.is_hushing()) {
                            Ok(Played::Whole) => {
                                tell.say(Event::Spoke {
                                    text: wanted.text().to_owned(),
                                    language: wanted.language(),
                                    source: wanted.source(),
                                });
                                wait_out(&sink, shared, audio.duration());
                            }
                            // Cut on purpose. NOT `Spoke` -- the far end heard
                            // part of a sentence, and a history that claims it
                            // was said is a history that lies about the one
                            // thing somebody pressed a key to prevent.
                            Ok(Played::Cut { left }) => {
                                let _taken = shared.heard_the_hush();
                                tell.say(Event::NotSaid {
                                    text: wanted.text().to_owned(),
                                    why: "stopped part way through".to_owned(),
                                });
                                tracing::info!(left, "the voice was stopped");
                            }
                            Err(why) => {
                                // An overflow is one lost sentence, not a dead
                                // device. Said out loud and carried on.
                                tracing::warn!(%why, "the output could not keep up");
                                tell.say(Event::Recovering {
                                    stage: "speak",
                                    why: why.to_string(),
                                });
                            }
                        }
                    }
                    Err(why) => {
                        // A voice that cannot say THIS is not a voice that
                        // cannot say anything: text in the wrong language for
                        // it reaches here, and the next sentence may be fine.
                        tracing::warn!(%why, text = wanted.text(), "nothing was spoken");
                        tell.say(Event::Recovering {
                            stage: "speak",
                            why: why.to_string(),
                        });
                    }
                }

                shared.set_speaking(false);
                tell.say(Event::Now(Doing::Listening));
            }
            Ok(())
        },
    );
}

/// Wait for the device to finish playing what it was given.
///
/// Bounded by the audio's own length plus a margin rather than trusting
/// `is_speaking` alone: a device that has gone away never drains, and waiting
/// for ever on one is how a stage stops responding to being stopped.
fn wait_out(sink: &Sink, shared: &Shared, how_long: Duration) {
    let deadline = how_long.saturating_add(Duration::from_secs(2));
    let mut waited = Duration::ZERO;
    while waited < deadline && sink.is_speaking() && !shared.stopping() {
        std::thread::sleep(LISTEN_TICK);
        waited = waited.saturating_add(LISTEN_TICK);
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

    /// Every end of a running review stage: what goes in, what the person
    /// answers, what comes out, what was said about it, the stop flag, and the
    /// thread to join.
    type Reviewing = (
        Sender<ToSpeak>,
        Sender<Verdict>,
        Inbox<ToSpeak>,
        Inbox<Event>,
        Shared,
        std::thread::JoinHandle<()>,
    );

    /// A review stage running on its own thread.
    fn reviewing(patience: u16) -> Reviewing {
        let shared = Shared::new();
        let (say, news) = crate::link::news::<Event>();
        let tell = Reporter::new(say);
        let (into, waiting) = crate::link::link::<ToSpeak>();
        let (answer, answers) = crate::link::link::<Verdict>();
        let (out, spoken) = crate::link::link::<ToSpeak>();
        let held = ReviewTimeout::try_new(patience).expect("a legal timeout");
        let running = shared.clone();
        let thread = std::thread::spawn(move || {
            review(held, &running, &tell, &waiting, &answers, &out);
        });
        (into, answer, spoken, news, shared, thread)
    }

    fn ready(text: &str) -> ToSpeak {
        ToSpeak::new(
            text.to_owned(),
            Spoken::new(Language::English),
            Source::Microphone,
        )
    }

    /// Wait for the review to appear, and take the ticket it was stamped with.
    ///
    /// The interface does exactly this: it does not invent a ticket, it keeps
    /// the one it was given.
    fn ticket_of(news: &Inbox<Event>) -> Ticket {
        for _attempt in 0_u8..50 {
            for one in news.take_ready() {
                if let Event::Reviewing { ticket, .. } = one {
                    return ticket;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("no review was ever announced");
    }

    /// The ordinary case, and the reason the text is editable: what comes out
    /// is what was approved, not what went in.
    #[test]
    fn approving_speaks_what_was_approved_rather_than_what_arrived() {
        let (into, answer, spoken, news, shared, thread) = reviewing(10);
        assert_eq!(into.hand_on(ready("teh cat")), Handed::On);
        let ticket = ticket_of(&news);
        assert_eq!(
            answer.hand_on(Verdict::Say {
                ticket,
                text: "the cat".to_owned(),
            }),
            Handed::On
        );

        let Waited::Got(said) = spoken.next_within(Duration::from_secs(2)) else {
            panic!("the approved text never reached the voice");
        };
        assert_eq!(said.text(), "the cat");

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }

    /// The 0.7 bug, as a test. A review nobody answers must discard the words
    /// **and say so** — not speak them, and not wait for ever. `wait(0)` meant
    /// no timeout at all, and the pipeline stayed open until the app was
    /// killed.
    #[test]
    fn a_review_nobody_answers_discards_the_words_and_says_so() {
        let (into, _answer, spoken, news, shared, thread) = reviewing(1);
        assert_eq!(into.hand_on(ready("something private")), Handed::On);

        assert_eq!(
            spoken.next_within(Duration::from_millis(1800)),
            Waited::Nothing,
            "an unanswered review must not reach the voice"
        );
        let said: Vec<String> = news.take_ready().iter().map(ToString::to_string).collect();
        assert!(
            said.iter().any(|line| line.contains("not said")),
            "silence has to be reported: {said:?}"
        );

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }

    /// Discarding is an answer, and a different one from a timeout. 0.7 had
    /// two paths through this feature with opposite outcomes and no message.
    #[test]
    fn discarding_reports_something_different_from_running_out_of_time() {
        let (into, answer, spoken, news, shared, thread) = reviewing(30);
        assert_eq!(into.hand_on(ready("no thanks")), Handed::On);
        let ticket = ticket_of(&news);
        assert_eq!(answer.hand_on(Verdict::Discard { ticket }), Handed::On);

        assert_eq!(
            spoken.next_within(Duration::from_millis(500)),
            Waited::Nothing,
            "a discarded utterance must not be spoken"
        );
        let said: Vec<String> = news.take_ready().iter().map(ToString::to_string).collect();
        assert!(
            said.iter().any(|line| line.contains("discarded")),
            "{said:?}"
        );

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }

    /// The reason answers are named. An answer about a review that has already
    /// passed must not approve the next utterance — and no amount of waiting
    /// or draining can tell those apart, which is why the ticket exists.
    #[test]
    fn an_answer_about_an_earlier_review_does_not_approve_this_one() {
        let (into, answer, spoken, news, shared, thread) = reviewing(1);
        assert_eq!(into.hand_on(ready("the first thing")), Handed::On);
        let first = ticket_of(&news);

        // Nobody answers, so the first review times out.
        assert_eq!(
            spoken.next_within(Duration::from_millis(1600)),
            Waited::Nothing
        );

        // The answer arrives late, naming a review that is no longer on
        // screen, just as the next utterance is being reviewed.
        assert_eq!(into.hand_on(ready("the second thing")), Handed::On);
        assert_eq!(
            answer.hand_on(Verdict::Say {
                ticket: first,
                text: "approved earlier".to_owned(),
            }),
            Handed::On
        );

        assert_eq!(
            spoken.next_within(Duration::from_millis(1600)),
            Waited::Nothing,
            "a stale answer approved an utterance nobody had looked at"
        );

        shared.stop();
        drop(into);
        let _joined = thread.join();
    }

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

/// Everything the streaming stage needs to rebuild itself.
///
/// It owns the microphone, the detector **and** the recogniser, which is one
/// more resource than any other stage. That is not the pattern breaking down —
/// it is the work: streaming is a tight loop between a growing buffer and the
/// model reading it, and a channel between the two would carry the same audio
/// back and forth twice a second for nothing.
#[derive(Debug, Clone, bon::Builder)]
#[non_exhaustive]
pub struct Overlapping {
    /// The microphone, the detector and the endpointing rules.
    listening: Listening,
    /// The model and what it is asked for.
    recognising: Recognising,
    /// How often to re-read, and how much to keep.
    pacing: voice2tts_core::streaming::Streaming,
}

/// Why streaming stopped.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StreamFault {
    /// The microphone, the detector, or the audio path.
    #[error(transparent)]
    Listen(#[from] ListenFault),
    /// The recogniser would not load, or failed.
    #[error(transparent)]
    Recognise(#[from] voice2tts_models::recognise::RecogniseFault),
}

/// The three resources the streaming stage owns.
///
/// One struct rather than three arguments: they are built together, they fail
/// together, and they are rebuilt together.
struct Ears {
    heard: Capture,
    detector: Silero,
    model: Recogniser,
}

/// Listen and recognise at the same time, releasing words as they settle.
///
/// The other recognition mode. Where [`listen`] hands a finished utterance to
/// [`recognise`], this re-reads a growing buffer every half second and releases
/// whatever two consecutive passes agree on — see
/// [`voice2tts_core::streaming`], where the rule and all its tests live.
///
/// # It gives up rather than falling behind
///
/// A machine that cannot read the buffer inside the interval falls further
/// behind on every phrase, until the mode is worse than the one it replaced.
/// After three over-budget passes this stage says so and finishes, and the
/// interface's job is to offer sentence mode.
pub fn stream(what: &Overlapping, shared: &Shared, tell: &Reporter, out: &Sender<Said>) {
    keep_going(
        "stream",
        shared,
        tell,
        || {
            let devices = Devices::list(Direction::Input).map_err(ListenFault::from)?;
            let chosen = devices
                .resolve(&what.listening.device)
                .map_err(ListenFault::from)?;
            let heard = Capture::open(chosen).map_err(ListenFault::from)?;
            let detector = Silero::load(&what.listening.detector, what.listening.runtime)
                .map_err(ListenFault::from)?;
            let model = Recogniser::load(
                &what.recognising.model,
                what.recognising.device,
                what.recognising.compute,
                what.recognising.threads,
            )?;
            Ok::<_, StreamFault>(Ears {
                heard,
                detector,
                model,
            })
        },
        |ears| streaming_loop(what, shared, tell, out, ears),
    );
}

/// The streaming loop, once its resources are built.
///
/// Split out of [`stream`] because a loop with a model, a detector, a buffer
/// and a deadline in it is long enough to hide something, and this codebase's
/// whole argument is that hidden things are the bugs.
fn streaming_loop(
    what: &Overlapping,
    shared: &Shared,
    tell: &Reporter,
    out: &Sender<Said>,
    ears: Ears,
) -> Result<(), StreamFault> {
    use voice2tts_core::streaming::Progressive;

    let Ears {
        mut heard,
        mut detector,
        model,
    } = ears;
    let language = what.recognising.language;
    let mut segmenter = Segmenter::new(what.listening.rules, SampleRate::recognition());
    let mut converting = resample::Stream::new(heard.rate(), SampleRate::recognition())
        .map_err(ListenFault::Resample)?;
    let mut pending: Vec<f32> = Vec::with_capacity(WINDOW * 4);
    let mut buffer: Vec<f32> = Vec::new();
    let mut progressive = Progressive::new(what.pacing);
    let mut last_pass = Instant::now();
    let mut was_speaking = false;
    tell.say(Event::Now(Doing::Listening));

    while !shared.stopping() {
        if let Some(why) = heard.stopped() {
            return Err(StreamFault::Listen(ListenFault::Capture(why)));
        }

        // Half duplex, exactly as in sentence mode: while the app is speaking,
        // those windows are its own voice coming back.
        if shared.is_speaking() {
            if !was_speaking {
                was_speaking = true;
                release(&mut progressive, language, out);
                let _pending = segmenter.suspend();
                detector.reset();
                pending.clear();
                buffer.clear();
            }
            let _discarded = heard.take();
            std::thread::sleep(LISTEN_TICK);
            continue;
        }
        was_speaking = false;

        let arrived = heard.take();
        if arrived.is_empty() {
            std::thread::sleep(LISTEN_TICK);
            continue;
        }
        pending.extend_from_slice(
            &converting
                .feed(arrived.samples())
                .map_err(ListenFault::Resample)?,
        );

        let mut ended =
            accumulate(&mut pending, &mut detector, &mut segmenter, &mut buffer)?;

        // The buffer grew past what can be re-read in time. Rather than cutting
        // into audio whose words may not have been spoken -- which is how a
        // word gets said twice -- the stretch is ended here and a new one
        // started. A monologue with no pause in it comes out in pieces, which
        // is honest, and is what 0.7's trimming amounted to anyway.
        let held = seconds_of(buffer.len());
        if !ended && progressive.should_trim(held) {
            tracing::info!(
                seconds = held.as_secs_f32(),
                "the buffer outgrew what can be re-read; ending this stretch"
            );
            ended = true;
        }

        let due = last_pass.elapsed() >= what.pacing.interval();
        if buffer.is_empty() || !(due || ended) {
            continue;
        }

        last_pass = Instant::now();
        let handed = one_pass(
            &buffer,
            &model,
            &what.recognising,
            &mut progressive,
            tell,
            out,
        )?;
        if handed == Handed::NobodyLeft {
            return Ok(());
        }

        if progressive.is_behind() {
            // Said out loud rather than quietly carrying on. An app chosen for
            // its low latency that silently has none is worse than one that
            // admits it cannot manage.
            tell.say(Event::Stopped {
                stage: "stream",
                why: format!(
                    "this machine cannot re-read the buffer in {} ms, so streaming falls \
                     further behind on every phrase. Choose sentence recognition, or a \
                     smaller model.",
                    what.pacing.interval().as_millis()
                ),
            });
            return Ok(());
        }

        if ended {
            release(&mut progressive, language, out);
            buffer.clear();
            tell.say(Event::Now(Doing::Listening));
        }
    }

    release(&mut progressive, language, out);
    Ok(())
}
fn seconds_of(samples: usize) -> Duration {
    let rate = u64::from(SampleRate::recognition().into_inner());
    Duration::from_millis(
        u64::try_from(samples).unwrap_or(0).saturating_mul(1000) / rate.max(1),
    )
}

/// Hand over whatever a session was holding back.
///
/// The last words of an utterance are the ones most likely to be waiting for a
/// full stop that never comes, so they are the ones that go missing without
/// this. `finish` also forgets the utterance, so the callers that reach here
/// without a fresh pass first (half duplex, loop exit) drop audio that
/// arrived after the last pass — the same as before the reset moved inside,
/// and the price of never speaking a word twice.
fn release(
    progressive: &mut voice2tts_core::streaming::Progressive,
    language: Heard,
    out: &Sender<Said>,
) {
    let last = progressive.finish();
    if last.trim().is_empty() {
        return;
    }
    tracing::debug!(text = %last, "releasing what was held back");
    let _handed = out.hand_on(Said::new(last, language, Source::Microphone));
}

/// Feed whole windows to the detector and keep the audio that is speech.
///
/// Returns whether an utterance ended in this batch. Split out of [`stream`]
/// because the loop it lives in is already long enough to hide something.
fn accumulate(
    pending: &mut Vec<f32>,
    detector: &mut Silero,
    segmenter: &mut Segmenter,
    buffer: &mut Vec<f32>,
) -> Result<bool, StreamFault> {
    let mut ended = false;
    while pending.len() >= WINDOW {
        let window: Vec<f32> = pending.drain(..WINDOW).collect();
        let speech = detector.hear(&window).map_err(ListenFault::Detector)?;
        // Kept when speech was in progress OR has just started: the segmenter
        // holds a pre-roll, and the window that triggers it is already speech.
        let was = segmenter.is_speaking();
        let finished = segmenter.push(&window, speech);
        if was || segmenter.is_speaking() {
            buffer.extend_from_slice(&window);
        }
        if finished.is_some() {
            ended = true;
        }
    }
    Ok(ended)
}

/// Re-read the buffer once and hand on whatever has settled.
///
/// The timing goes back into the measurement that decides how much audio can
/// be kept: a slow model has to keep a shorter buffer, and that is measured
/// rather than assumed because it varies fourfold between model sizes.
fn one_pass(
    buffer: &[f32],
    model: &Recogniser,
    what: &Recognising,
    progressive: &mut voice2tts_core::streaming::Progressive,
    tell: &Reporter,
    out: &Sender<Said>,
) -> Result<Handed, StreamFault> {
    let audio = Pcm::new(buffer.to_vec(), SampleRate::recognition());
    let started = Instant::now();
    let said = model.hear(&audio, what.language, what.task, what.beam)?;
    let took = started.elapsed();

    let passed = progressive.push(said.words().unwrap_or(""), took, audio.duration());
    if !passed.has_speech() {
        return Ok(Handed::On);
    }

    tell.say(Event::Recognised {
        text: passed.speakable().to_owned(),
        language: what.language,
    });
    Ok(out.hand_on(Said::new(
        passed.speakable().to_owned(),
        what.language,
        Source::Microphone,
    )))
}
