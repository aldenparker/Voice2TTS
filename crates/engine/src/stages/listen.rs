//! The listening stage: a microphone in, whole utterances out.

use voice2tts_audio::capture::Capture;
use voice2tts_audio::devices::{Chosen, Devices, Direction};
use voice2tts_audio::resample;
use voice2tts_core::endpoint::{Endpointing, Probability, Segmenter, WINDOW};
use voice2tts_core::modes::TriggerMode;
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::silence::{Hearing, Watch};
use voice2tts_models::runtime::Onnx;
use voice2tts_models::vad::Silero;

use std::time::Instant;

use super::{Captured, LISTEN_TICK, Reporter, Shared, keep_going};
use crate::events::{Delivering, Doing, Event};
use crate::link::{Handed, Sender};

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

/// Listen to a microphone and hand on whole utterances.
///
/// Owns the capture stream, the detector and its state machine. Runs until
/// [`Shared::stop`], rebuilding itself if the device goes away — which is the
/// case that matters, because a headset being unplugged is a Tuesday.
pub fn listen(what: &Listening, shared: &Shared, tell: &Reporter, out: &Sender<Captured>) {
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
            tell.say(Event::Now {
                stage: "listen",
                doing: Doing::Listening,
            });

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
                            && out.hand_on(Captured::new(pending_speech, Instant::now()))
                                == Handed::NobodyLeft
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
                report_the_line(&mut watch, &arrived, heard.device(), tell);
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
                        && out.hand_on(Captured::new(utterance, Instant::now()))
                            == Handed::NobodyLeft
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
                    tell.say(Event::Now {
                        stage: "listen",
                        doing: now,
                    });
                }
            }

            // Stopping is not a reason to throw away a half-finished sentence.
            if let Some(last) = segmenter.flush() {
                let _handed = out.hand_on(Captured::new(last, Instant::now()));
            }
            Ok(())
        },
    );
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
