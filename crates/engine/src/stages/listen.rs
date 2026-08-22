//! The listening stage: a microphone in, whole utterances out.
//!
//! # It listens while the voice speaks
//!
//! It did not always. Until the echo canceller existed, this stage muted
//! itself for as long as the app was speaking, because the windows arriving
//! during playback are the app's own voice coming back and the utterance that
//! followed would be its own words. The cost of that was a conversation with a
//! hole in it: anything said while the voice was speaking was never heard, so
//! a correction had to wait for the sentence to finish playing.
//!
//! [`voice2tts_audio::echo`] takes the voice back out of what the microphone
//! hears, so the mute is gone and this stage keeps listening throughout. When
//! there is no reference to cancel against — nothing is playing into the same
//! room — the canceller is not built at all, and what the microphone hears is
//! passed through untouched.
//!
//! # It does not block on the recogniser
//!
//! The links between stages are bounded at two and blocking, which is right
//! for a stage that can afford to wait. This one cannot: while it waits, it is
//! not reading the microphone, and the ring behind the microphone overflows
//! and drops what somebody is still saying. With the mute gone that stopped
//! being rare — speaking a sentence back-pressures the whole chain, and the
//! person is now free to talk over it.
//!
//! So finished utterances wait here, in an outbox, and go to the recogniser
//! when it has room. The queue is deliberately visible rather than silent
//! (see [`Commentary::RecognitionBacklog`]): the 0.7 scar behind
//! [`crate::link`]'s "bounded matters as much as blocking" is a backlog nobody
//! could see. This one is counted and said, it holds audio bounded by
//! [`voice2tts_core::endpoint::Endpointing::longest`] per utterance, and when
//! the session stops what the recogniser could not take is reported rather
//! than quietly dropped.

use std::collections::VecDeque;

use voice2tts_audio::capture::Capture;
use voice2tts_audio::devices::{Chosen, Devices, Direction};
use voice2tts_audio::resample;
use voice2tts_core::advice::{Advice, Where};
use voice2tts_core::endpoint::{Endpointing, Probability, Segmenter, WINDOW};
use voice2tts_core::modes::TriggerMode;
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::silence::{Hearing, Watch};
use voice2tts_models::runtime::Onnx;
use voice2tts_models::vad::Silero;

use std::time::Instant;

use super::{Captured, LISTEN_TICK, Reporter, Shared, keep_going};
use crate::events::{Commentary, Delivering, Doing, Event, Stage};
use crate::link::{Handed, Offered, Sender};

/// How many utterances may wait for the recogniser before it is worth a line.
///
/// One is the recogniser working on the one before it. Three is the recogniser
/// falling behind the person talking, which is worth saying — not to stop
/// anything, but so that words arriving half a minute late are not a mystery.
const UTTERANCES_WORTH_A_LINE: usize = 3;

/// Everything the listening stage needs to rebuild itself.
///
/// Private fields and one constructor, so a stage cannot be handed half its
/// parts and find out on the audio thread.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Listening {
    pub(super) device: Chosen,
    pub(super) rules: Endpointing,
    pub(super) detector: std::path::PathBuf,
    pub(super) runtime: Onnx,
    /// What starts an utterance: a held key, the detector, or either.
    pub(super) trigger: TriggerMode,
    /// What the voice is playing, for taking back out of what the microphone
    /// hears. `None` when nothing is playing into the same room -- the
    /// canceller is then not built at all rather than fed silence.
    pub(super) echo: Option<voice2tts_audio::echo::Reference>,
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
            echo: None,
        }
    }

    /// Subtract what the voice plays from what this microphone hears.
    ///
    /// Consuming, for the same reason as
    /// [`super::Speaking::tapped`]: the wiring happens once, where both ends
    /// are in scope.
    #[must_use]
    pub fn cancelling_echo(mut self, reference: voice2tts_audio::echo::Reference) -> Self {
        self.echo = Some(reference);
        self
    }
}

/// Why listening stopped.
#[derive(Debug, thiserror::Error)]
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

/// Utterances that are finished, waiting for the recogniser to have room.
///
/// The whole point is that nothing here waits on the microphone thread. See
/// the module documentation for why this stage may not block, and why the
/// backlog is said out loud rather than merely held.
#[derive(Debug)]
struct Outbox {
    waiting: VecDeque<Captured>,
    /// The backlog last reported, so the line is re-said when the number
    /// changes and withdrawn exactly once when it drains.
    said: Option<usize>,
}

impl Outbox {
    /// An empty outbox, with nothing said about it yet.
    const fn new() -> Self {
        Self {
            waiting: VecDeque::new(),
            said: None,
        }
    }

    /// An utterance for the recogniser, when it has room.
    fn queue(&mut self, captured: Captured) {
        self.waiting.push_back(captured);
    }

    /// Hand the recogniser everything it has room for, without waiting.
    ///
    /// `NobodyLeft` when the recogniser has gone — the session is over — and
    /// the caller returns. Afterwards the backlog line is brought up to date:
    /// said when the outbox holds [`UTTERANCES_WORTH_A_LINE`] or more, re-said
    /// when the number changes, and withdrawn once it has drained.
    fn flush(
        &mut self,
        out: &Sender<Captured>,
        shared: &Shared,
        tell: &Reporter,
    ) -> Handed {
        while let Some(next) = self.waiting.pop_front() {
            // Dropped at the person's request while it waited here. There are
            // no words to report as not said — nothing has read it — so the
            // header carries the fact, exactly as `recognise` does for one
            // that was dropped after it left.
            if shared.is_discarded(next.since()) {
                tell.say(Event::HeardNothing {
                    why:
                        "an utterance was dropped before it was recognised, at your request"
                            .to_owned(),
                });
                continue;
            }
            match out.try_hand_on(next) {
                Offered::Taken => {}
                Offered::Full(back) => {
                    self.waiting.push_front(back);
                    break;
                }
                Offered::NobodyLeft(back) => {
                    self.waiting.push_front(back);
                    return Handed::NobodyLeft;
                }
            }
        }
        self.say_the_backlog(tell);
        Handed::On
    }

    /// The line about how far behind the recogniser is, kept true.
    fn say_the_backlog(&mut self, tell: &Reporter) {
        let waiting = self.waiting.len();
        if waiting >= UTTERANCES_WORTH_A_LINE && self.said != Some(waiting) {
            self.said = Some(waiting);
            tell.say(Event::Commentary {
                about: Commentary::RecognitionBacklog,
                line: Some(Advice::note(
                    format!(
                        "The recogniser is {waiting} utterances behind: it is reading more \
                         slowly than you are talking. Nothing is dropped; it catches up when \
                         you pause. A smaller model, or the graphics card, reads faster."
                    ),
                    Where::Recognition,
                )),
            });
        } else if waiting == 0 && self.said.is_some() {
            self.said = None;
            tell.say(Event::Commentary {
                about: Commentary::RecognitionBacklog,
                line: None,
            });
        }
    }

    /// The session is over: hand on what the recogniser can still take without
    /// waiting, and say what it cannot.
    ///
    /// Not waited for: the recogniser is stopping too, and a stage that blocks
    /// on a stopping stage is a shutdown that hangs.
    fn close(mut self, out: &Sender<Captured>, shared: &Shared, tell: &Reporter) {
        let _handed = self.flush(out, shared, tell);
        for _left in self.waiting.drain(..) {
            tell.say(Event::HeardNothing {
                why: "the app stopped before an utterance could be recognised".to_owned(),
            });
        }
    }
}

/// Listen to a microphone and hand on whole utterances.
///
/// Owns the capture stream, the detector, the echo canceller and the state
/// machine. Runs until [`Shared::stop`], rebuilding itself if the device goes
/// away — which is the case that matters, because a headset being unplugged is
/// a Tuesday.
pub fn listen(what: &Listening, shared: &Shared, tell: &Reporter, out: &Sender<Captured>) {
    keep_going(
        Stage::Listen,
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
            // Not being able to cancel is not a reason not to listen: it is a
            // reason to say so and go on half-deaf, which is what this stage
            // did for every build before the canceller existed.
            let mut cancelling = what.echo.clone().and_then(|reference| {
                match voice2tts_audio::echo::Canceller::new(reference) {
                    Ok(canceller) => Some(canceller),
                    Err(why) => {
                        tracing::error!(
                            %why,
                            "echo cancellation could not start; the microphone will hear the \
                             voice"
                        );
                        None
                    }
                }
            });
            let mut pending: Vec<f32> = Vec::with_capacity(WINDOW * 4);
            let mut outbox = Outbox::new();
            let mut drops = Drops::new();
            let mut saying = Doing::Listening;
            // A microphone delivering exact zeros looks, from in here, exactly
            // like a quiet room: the detector finds nothing, nothing is
            // recognised, and the window says "listening" for as long as
            // somebody keeps talking. See `voice2tts_core::silence`.
            let mut watch = Watch::new();
            tell.say(Event::Now {
                stage: Stage::Listen,
                doing: Doing::Listening,
            });

            // The loop in a closure, so that a fault inside it -- the device
            // going away, the resampler refusing a block -- still falls
            // through to the hand-over below. The first version returned the
            // fault straight out, and the utterances already queued in the
            // outbox went with it: captured, finished, and never recognised,
            // with nothing said about them.
            let mut lap = || -> Result<(), ListenFault> {
                while !shared.stopping() {
                    if let Some(why) = heard.stopped() {
                        return Err(ListenFault::Capture(why));
                    }

                    // First, and every lap: the backlog drains while the room is
                    // quiet, and nothing below this line ever waits for it.
                    if outbox.flush(out, shared, tell) == Handed::NobodyLeft {
                        return Ok(());
                    }

                    let arrived = heard.take();
                    drops.report(&heard, tell);
                    if arrived.is_empty() {
                        std::thread::sleep(LISTEN_TICK);
                        continue;
                    }
                    report_the_line(&mut watch, &arrived, heard.device(), tell);
                    let mut at_recognition = converting.feed(arrived.samples())?;
                    // Before the detector sees it, not after: the voice's own
                    // speech starting an utterance is the failure this exists to
                    // stop, and the detector is what starts one.
                    if let Some(canceller) = cancelling.as_mut() {
                        at_recognition = canceller.cancel(&at_recognition);
                    }
                    pending.extend_from_slice(&at_recognition);

                    // Push-to-talk is the same segmenter with the answer supplied.
                    // Held means certainly speech, released means certainly not,
                    // and the endpointing rules then do what they always do -- so
                    // the pre-roll, the hangover and the maximum length are the
                    // same code in both modes rather than two that drift.
                    let held = shared.is_holding();
                    while pending.len() >= WINDOW {
                        let window: Vec<f32> = pending.drain(..WINDOW).collect();
                        let speech = decide(what.trigger, held, &mut detector, &window)?;
                        if let Some(utterance) = segmenter.push(&window, speech) {
                            outbox.queue(Captured::new(utterance, Instant::now()));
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
                        tell.say(Event::Now {
                            stage: Stage::Listen,
                            doing: now,
                        });
                    }
                }
                Ok(())
            };
            let outcome = lap();

            // Neither stopping nor a fault is a reason to throw away a
            // half-finished sentence, or the finished ones waiting here.
            if let Some(last) = segmenter.flush() {
                outbox.queue(Captured::new(last, Instant::now()));
            }
            outbox.close(out, shared, tell);
            outcome
        },
    );
}

/// The microphone's dropped-sample count, watched for a climb.
///
/// The ring behind the microphone overflows when the listening thread is
/// held too long, and what it loses is words. A note on the panel with the
/// running total, rather than a missing word nobody can explain; the total,
/// not each loss, because the line is one per subject. Shared with the
/// streaming stage, which overflows the same ring for the same reason.
#[derive(Debug, Default)]
pub(super) struct Drops {
    /// What the microphone had reported dropped at the last check.
    before: u64,
}

impl Drops {
    /// Nothing noticed yet.
    pub(super) const fn new() -> Self {
        Self { before: 0 }
    }

    /// Say, once per change, how much audio the microphone has dropped.
    pub(super) fn report(&mut self, heard: &Capture, tell: &Reporter) {
        let dropped = heard.dropped();
        if dropped <= self.before {
            return;
        }
        self.before = dropped;
        let rate = u64::from(heard.rate().into_inner()).max(1);
        let lost = std::time::Duration::from_millis(dropped.saturating_mul(1000) / rate);
        tracing::warn!(samples = dropped, "the microphone dropped audio");
        tell.say(Event::Commentary {
            about: Commentary::AudioDropped,
            line: Some(Advice::note(
                format!(
                    "The microphone has dropped {:.1} s of audio so far: the recogniser held \
                     the listening thread for longer than the microphone's buffer. A smaller \
                     model, or the graphics card, reads faster.",
                    lost.as_secs_f32()
                ),
                Where::Recognition,
            )),
        });
    }
}

/// Say when the microphone goes dead, and say when it comes back.
///
/// Both halves, because the first without the second is a warning that
/// outlives the fault: somebody who fixes the mute switch should watch the
/// sentence go away. Shared with the streaming stage, which keeps the same
/// watch.
pub(super) fn report_the_line(
    watch: &mut Watch,
    arrived: &Pcm,
    device: &str,
    tell: &Reporter,
) {
    let delivering = match watch.heard(arrived.samples(), arrived.duration()) {
        Hearing::NothingAtAll => Delivering::Silence,
        Hearing::SomethingAgain => Delivering::Sound,
        Hearing::Something | Hearing::StillNothing => return,
    };
    tell.say(Event::Microphone {
        device: device.to_owned(),
        delivering,
    });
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
pub(super) fn decide(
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use voice2tts_core::endpoint::Utterance;

    use super::*;

    /// One finished utterance, built the only way there is: by driving a
    /// segmenter, because `core` gives `Utterance` no other constructor.
    fn utterance() -> Utterance {
        let rules = Endpointing::builder()
            .min_speech(Duration::from_millis(64))
            .preroll(Duration::from_millis(64))
            .min_silence(Duration::from_millis(64))
            .build();
        let mut segmenter = Segmenter::new(rules, SampleRate::recognition());
        let loud = vec![0.5_f32; WINDOW];
        let certain = Probability::certain();
        for _ in 0..4_usize {
            let _started = segmenter.push(&loud, certain);
        }
        let quiet = vec![0.0_f32; WINDOW];
        let silent = Probability::silent();
        for _ in 0..8_usize {
            if let Some(done) = segmenter.push(&quiet, silent) {
                return done;
            }
        }
        segmenter.flush().expect("something was said")
    }

    fn captured() -> Captured {
        Captured::new(utterance(), Instant::now())
    }

    /// The stage never waits for the recogniser: utterances it has no room for
    /// wait in the outbox, in order, and go when it has -- and the backlog is
    /// said when it is worth saying, and withdrawn when it has drained.
    ///
    /// Before this, the hand-off blocked. While it blocked, nobody was reading
    /// the microphone, and the ring behind it dropped what somebody was still
    /// saying -- which is the whole reason sentence mode could not listen and
    /// speak at once.
    #[test]
    fn utterances_wait_in_the_outbox_rather_than_blocking_the_microphone() {
        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        // A stage link holds two.
        let (out, recogniser) = crate::link::link::<Captured>();
        let mut outbox = Outbox::new();
        for _ in 0..5_usize {
            outbox.queue(captured());
        }

        assert_eq!(outbox.flush(&out, &Shared::new(), &tell), Handed::On);
        assert_eq!(outbox.waiting.len(), 3, "two went, three wait");
        let lines = news.take_ready();
        assert!(
            lines.iter().any(|line| matches!(
                line,
                Event::Commentary {
                    about: Commentary::RecognitionBacklog,
                    line: Some(_)
                }
            )),
            "three waiting utterances were not worth a line: {lines:?}"
        );

        // The recogniser takes its two; the next two go.
        assert!(recogniser.next().is_some());
        assert!(recogniser.next().is_some());
        assert_eq!(outbox.flush(&out, &Shared::new(), &tell), Handed::On);
        assert_eq!(outbox.waiting.len(), 1);
        assert!(recogniser.next().is_some());
        assert!(recogniser.next().is_some());
        assert_eq!(outbox.flush(&out, &Shared::new(), &tell), Handed::On);
        assert!(outbox.waiting.is_empty());
        let later = news.take_ready();
        assert!(
            later.iter().any(|line| matches!(
                line,
                Event::Commentary {
                    about: Commentary::RecognitionBacklog,
                    line: None
                }
            )),
            "the backlog drained and the line was not withdrawn: {later:?}"
        );
    }

    /// "Drop what is waiting" empties the outbox too: an utterance that
    /// entered before the mark is reported and dropped, one that entered
    /// after it goes on.
    #[test]
    fn a_discard_empties_the_outbox_and_says_so() {
        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        let (out, recogniser) = crate::link::link::<Captured>();
        let shared = Shared::new();
        let mut outbox = Outbox::new();
        let stale = captured();
        std::thread::sleep(Duration::from_millis(2));
        shared.discard_pending();
        std::thread::sleep(Duration::from_millis(2));
        let fresh = captured();
        let fresh_at = fresh.since();
        outbox.queue(stale);
        outbox.queue(fresh);

        assert_eq!(outbox.flush(&out, &shared, &tell), Handed::On);
        assert_eq!(
            recogniser.next().map(|taken| taken.since()),
            Some(fresh_at),
            "the fresh utterance did not go, or the stale one did"
        );
        assert!(
            matches!(
                recogniser.next_within(Duration::from_millis(1)),
                crate::link::Waited::Nothing
            ),
            "the stale one was handed on"
        );
        let lines = news.take_ready();
        assert!(
            lines
                .iter()
                .any(|line| matches!(line, Event::HeardNothing { why } if why.contains("request"))),
            "the stale utterance vanished without a word: {lines:?}"
        );
    }

    /// When the session ends, what the recogniser could not take is said --
    /// never dropped quietly, and never waited for.
    #[test]
    fn closing_says_what_could_not_be_handed_on() {
        let (to, news) = crate::link::news::<Event>();
        let tell = Reporter::new(to);
        let (out, recogniser) = crate::link::link::<Captured>();
        let mut outbox = Outbox::new();
        for _ in 0..3_usize {
            outbox.queue(captured());
        }
        outbox.close(&out, &Shared::new(), &tell);
        assert!(recogniser.next().is_some());
        assert!(recogniser.next().is_some());
        assert!(
            matches!(
                recogniser.next_within(Duration::from_millis(1)),
                crate::link::Waited::Nothing
            ),
            "the link holds two"
        );
        let lines = news.take_ready();
        assert!(
            lines
                .iter()
                .any(|line| matches!(line, Event::HeardNothing { why } if why.contains("stopped"))),
            "the third utterance vanished: {lines:?}"
        );
    }
}
