//! The speaking stage: text in, sound out of a device.

use std::time::Duration;

use voice2tts_audio::devices::{Chosen, Devices, Direction};
use voice2tts_audio::playback::{Played, Sink};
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
