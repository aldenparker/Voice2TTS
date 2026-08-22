//! The speaking stage: text in, sound out of a device.

use std::time::{Duration, Instant};

use voice2tts_audio::devices::{Chosen, Devices, Direction, Present};
use voice2tts_audio::echo::Tap;
use voice2tts_audio::playback::{PlaybackFault, Played, Sink};
use voice2tts_core::units::Gain;
use voice2tts_models::runtime::Onnx;
use voice2tts_models::synth::Synthesiser;

use super::{LISTEN_TICK, Reporter, Shared, ToSpeak, keep_going, wait_once};
use crate::events::{Doing, Event};
use crate::link::{Inbox, Waited};

/// Everything the speaking stage needs to rebuild itself.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Speaking {
    voice: voice2tts_models::voices::Installed,
    device: Chosen,
    gain: Gain,
    runtime: Onnx,
    /// Where to send a copy of everything played, so the microphone side can
    /// subtract it. `None` is a session with no cancellation, which is every
    /// session that was ever run before there was any.
    tap: Option<Tap>,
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
            tap: None,
        }
    }

    /// Send a copy of everything this stage plays to `tap`.
    ///
    /// Consuming rather than a setter: the stage is built once and handed to
    /// a thread, and a `Speaking` that is half wired is a state worth not
    /// being able to hold.
    #[must_use]
    pub fn tapped(mut self, tap: Tap) -> Self {
        self.tap = Some(tap);
        self
    }

    /// Open the device this stage plays through.
    ///
    /// The tap outlives every sink: a device that goes away and comes back is
    /// a new sink writing to the same reference, so the canceller on the
    /// other end never notices.
    fn open_sink(&self, chosen: &Present) -> Result<Sink, PlaybackFault> {
        self.tap.clone().map_or_else(
            || Sink::open(chosen, self.gain),
            |tap| Sink::open_tapped(chosen, self.gain, tap),
        )
    }
}

/// Why speaking stopped.
#[derive(Debug, thiserror::Error)]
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
            let sink = what.open_sink(chosen)?;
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
                // Dropped at the person's request while it waited. Said so,
                // and the voice moves on to whatever came after the request.
                if shared.is_discarded(wanted.since()) {
                    tell.say(Event::NotSaid {
                        stage: "speak",
                        text: wanted.text().to_owned(),
                        why: "dropped at your request".to_owned(),
                    });
                    continue;
                }

                // Set before synthesis, not after: the window shows the voice
                // at work from the moment the words reach it. The flag is for
                // the window only now -- the microphone listens straight
                // through the voice, see `Shared::is_speaking`.
                shared.set_speaking(true);
                tell.say(Event::Now {
                    stage: "speak",
                    doing: Doing::Speaking,
                });
                // Synthesis is part of the wait. The latency runs from the
                // end of the speech to the first sound out, and the first
                // sound out is after the voice has made it.
                let asked_at = wanted.since();

                // A stop pressed while the previous sentence was finishing is
                // about that sentence, not this one. Taken here so it cannot
                // silence something nobody asked it to.
                let _stale = shared.heard_the_hush();

                let spoken = voice.speak(wanted.text());
                match spoken {
                    Ok(audio) => {
                        let first_sound = Instant::now();
                        match sink.play_while(&audio, || !shared.is_hushing()) {
                            // Fed whole is not heard whole: a sentence shorter
                            // than the device ring is handed over in one call,
                            // and most of it plays during the drain. `Spoke`
                            // is claimed after the drain says nothing cut it —
                            // claimed before, it stood in the history while
                            // the stop key was silencing the rest.
                            Ok(Played::Whole) => {
                                match wait_out(&sink, shared, audio.duration()) {
                                    Drained::Whole => {
                                        tell.say(Event::Spoke {
                                            text: wanted.text().to_owned(),
                                            language: wanted.language(),
                                            source: wanted.source(),
                                            latency: first_sound
                                                .saturating_duration_since(asked_at),
                                        });
                                    }
                                    Drained::Hushed => {
                                        tell.say(Event::NotSaid {
                                            stage: "speak",
                                            text: wanted.text().to_owned(),
                                            why: "stopped part way through".to_owned(),
                                        });
                                    }
                                }
                            }
                            // Cut on purpose. NOT `Spoke` -- the far end heard
                            // part of a sentence, and a history that claims it
                            // was said is a history that lies about the one
                            // thing somebody pressed a key to prevent.
                            Ok(Played::Cut { left }) => {
                                let _taken = shared.heard_the_hush();
                                tell.say(Event::NotSaid {
                                    stage: "speak",
                                    text: wanted.text().to_owned(),
                                    why: "stopped part way through".to_owned(),
                                });
                                tracing::info!(left, "the voice was stopped");
                            }
                            Err(why) => {
                                // An overflow is one lost sentence, not a dead
                                // device -- and not a restart either, so it is
                                // `NotSaid` rather than `Recovering`.
                                tracing::warn!(%why, "the output could not keep up");
                                tell.say(Event::NotSaid {
                                    stage: "speak",
                                    text: wanted.text().to_owned(),
                                    why: format!(
                                        "the output device could not keep up: {why}"
                                    ),
                                });
                            }
                        }
                    }
                    Err(why) => {
                        // A voice that cannot say THIS is not a voice that
                        // cannot say anything: text in the wrong language for
                        // it reaches here, and the next sentence may be fine.
                        // Nothing restarts, so nothing claims to be.
                        tracing::warn!(%why, text = wanted.text(), "nothing was spoken");
                        tell.say(Event::NotSaid {
                            stage: "speak",
                            text: wanted.text().to_owned(),
                            why: format!("the voice could not say it: {why}"),
                        });
                    }
                }

                shared.set_speaking(false);
                // Its own resting state, not "listening" on the listener's
                // behalf: the listener reports for itself, and the interface
                // folds the two.
                tell.say(Event::Now {
                    stage: "speak",
                    doing: Doing::Idle,
                });
            }
            Ok(())
        },
    );
}

/// How a drain ended: everything played, or the stop key cut it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Drained {
    /// The device played everything it was given.
    ///
    /// Also the answer when the deadline expired or the app is stopping. A
    /// dead device is `sink.stopped()`'s to report on the next lap, and the
    /// caller has nothing different to do about either — a third variant
    /// here would be a distinction with no decision behind it.
    Whole,
    /// The stop key was pressed while the device was still playing.
    Hushed,
}

/// Wait for the device to finish playing what it was given, listening for
/// the stop key the whole time.
///
/// Bounded by the audio's own length plus a margin rather than trusting
/// `is_speaking` alone: a device that has gone away never drains, and waiting
/// for ever on one is how a stage stops responding to being stopped.
///
/// The hush check *here* is what makes the stop key work on short sentences
/// at all: anything shorter than the device ring is handed over in a single
/// `play_while` call, so by the time this runs, the feeding loop — the only
/// other place that checks — has already finished.
fn wait_out(sink: &Sink, shared: &Shared, how_long: Duration) -> Drained {
    let deadline = how_long.saturating_add(Duration::from_secs(2));
    let mut waited = Duration::ZERO;
    while waited < deadline && sink.is_speaking() && !shared.stopping() {
        if shared.heard_the_hush() {
            sink.hush();
            return Drained::Hushed;
        }
        std::thread::sleep(LISTEN_TICK);
        waited = waited.saturating_add(LISTEN_TICK);
    }
    Drained::Whole
}
