//! Speaking into a device.
//!
//! # The check 0.7's output never had
//!
//! `MicCapture` had `check_alive`, `failed` and a recovery path. `OutputSink`
//! had none of the three. So unplugging the output device mid-session left the
//! app transcribing, translating and synthesising into nothing, while the
//! window said "speaking" — for as long as somebody kept talking.
//!
//! [`Sink::stopped`] is the symmetry. It costs one atomic and it is the
//! difference between a bug report that says "it stopped working" and one that
//! says which device went away.
//!
//! # Underrun is silence, and that is correct
//!
//! `cpal` pre-fills the output buffer with silence, so a callback that writes
//! nothing produces a gap rather than stale audio. That is the right failure:
//! a gap is a gap, where repeating the last buffer is a stutter that sounds
//! like a fault in the voice.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait as _, StreamTrait as _};
use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::units::Gain;

use crate::devices::Present;
use crate::echo::Tap;
use crate::resample::{self, ResampleFault};

/// How much audio the ring holds.
///
/// Four seconds: long enough to hold a whole synthesised sentence so the
/// speaking thread can hand it over and get on with the next one, short enough
/// that stopping mid-sentence does not leave seconds of speech still to come.
const RING_SECONDS: u32 = 4;

/// How long to wait when the ring is full before offering more.
///
/// Sixteen milliseconds, not a quarter of the ring: this wait is also how
/// often `play_while` rechecks its predicate, and a stop key that answers a
/// quarter of a second late on a long sentence feels broken. Sixty sleeps a
/// second on a thread that is otherwise idle is not a spin.
const BETWEEN_FEEDS: Duration = Duration::from_millis(16);

/// Why playback could not start, or has stopped.
#[derive(Debug, thiserror::Error)]
pub enum PlaybackFault {
    /// The device would not say what it can do.
    #[error("{device} will not report a playback format: {why}")]
    NoFormat {
        /// Which device.
        device: String,
        /// What `cpal` said.
        why: String,
    },
    /// The device reports a rate outside anything usable.
    #[error("{device} reports a sample rate of {rate} Hz, which is not one")]
    ImpossibleRate {
        /// Which device.
        device: String,
        /// What it said.
        rate: u32,
    },
    /// The stream would not open.
    #[error("{device} will not open for playback: {why}")]
    WillNotOpen {
        /// Which device.
        device: String,
        /// What `cpal` said.
        why: String,
    },
    /// The device went away while it was open.
    #[error("{device} stopped: {why}")]
    Stopped {
        /// Which device.
        device: String,
        /// What `cpal` said.
        why: String,
    },
    /// The audio could not be converted to the device's rate.
    #[error(transparent)]
    Resample(#[from] ResampleFault),
    /// The device stalled and the rest of a sentence could not be played.
    ///
    /// Reported rather than dropped quietly. A sentence that is missing its
    /// end sounds like a recognition failure, and somebody would go looking in
    /// the wrong place.
    #[error("{device} stopped taking audio; {lost} samples of speech were lost")]
    Overflowed {
        /// Which device.
        device: String,
        /// How much did not fit.
        lost: usize,
    },
}

/// How much of a sentence came out.
///
/// An enum rather than a `bool` or an ignored return: "it was cut short" is
/// something the interface has to be able to say, and in 0.7 the equivalent
/// was a log line nobody read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Played {
    /// All of it.
    Whole,
    /// It was stopped, and this many samples were never played.
    Cut {
        /// How many samples were dropped.
        left: usize,
    },
}

/// A device that is open and playing.
///
/// Dropping it closes the stream.
#[non_exhaustive]
pub struct Sink {
    device: String,
    rate: SampleRate,
    to_device: rtrb::Producer<f32>,
    gain: Gain,
    hushing: Arc<AtomicBool>,
    played: Arc<AtomicU64>,
    starved: Arc<AtomicU64>,
    failed: Arc<AtomicBool>,
    fault: Arc<std::sync::Mutex<Option<String>>>,
    /// Held to keep the stream alive; `cpal` stops on drop.
    _stream: cpal::Stream,
}

impl std::fmt::Debug for Sink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sink")
            .field("device", &self.device)
            .field("rate", &self.rate)
            .field("starved", &self.starved.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Sink {
    /// Open a device for playback at whatever rate it prefers.
    ///
    /// # Errors
    ///
    /// [`PlaybackFault`] naming the device.
    pub fn open(device: &Present, gain: Gain) -> Result<Self, PlaybackFault> {
        Self::open_with(device, gain, None)
    }

    /// Open a device for playback, and tap what it plays.
    ///
    /// The tap is fed from the real-time callback, one sample per frame the
    /// device asks for, including the zeros of a frame nothing filled -- so
    /// what comes out of it is a continuous record of what the speakers
    /// played, in real time. That is the reference an echo canceller needs
    /// and the only place it can honestly be taken: this ring holds four
    /// seconds, so tapping where audio is handed *in* would be four seconds
    /// early. See [`crate::echo`].
    ///
    /// # Errors
    ///
    /// [`PlaybackFault`] naming the device, exactly as [`Sink::open`].
    pub fn open_tapped(
        device: &Present,
        gain: Gain,
        tap: Tap,
    ) -> Result<Self, PlaybackFault> {
        Self::open_with(device, gain, Some(tap))
    }

    /// The one body behind [`Sink::open`] and [`Sink::open_tapped`].
    fn open_with(
        device: &Present,
        gain: Gain,
        tap: Option<Tap>,
    ) -> Result<Self, PlaybackFault> {
        let name = device.name().to_owned();
        let (rate, speakers) = wanted_format(device, &name)?;
        let channels = usize::from(speakers).max(1);
        // Before the stream is built, so every sample the callback pushes is
        // already described by a rate.
        if let Some(tap) = tap.as_ref() {
            tap.opened_at(rate);
        }

        let capacity = usize::try_from(rate.into_inner().saturating_mul(RING_SECONDS))
            .unwrap_or(192_000);
        let (to_device, mut from_us) = rtrb::RingBuffer::<f32>::new(capacity);

        // Read by the real-time callback. Set from `play_while` when the
        // caller stops early, and cleared by the callback once the ring is
        // empty -- so "stop talking" empties what the device is already
        // holding rather than only stopping the supply.
        let hushing = Arc::new(AtomicBool::new(false));

        let played = Arc::new(AtomicU64::new(0));
        let starved = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        let fault: Arc<std::sync::Mutex<Option<String>>> =
            Arc::new(std::sync::Mutex::new(None));

        let quiet = Arc::clone(&hushing);
        let counting = Arc::clone(&played);
        let hungry = Arc::clone(&starved);
        let broke = Arc::clone(&failed);
        let why_it_broke = Arc::clone(&fault);
        let told = name.clone();
        let tapping = tap;

        let config = cpal::StreamConfig {
            channels: speakers,
            sample_rate: rate.into_inner(),
            buffer_size: cpal::BufferSize::Default,
        };

        let stream = device
            .handle()
            .build_output_stream::<f32, _, _>(
                config,
                move |wanted: &mut [f32], _info: &cpal::OutputCallbackInfo| {
                    // THE REAL-TIME PATH. No allocation, no locks, no logging.
                    // The buffer arrives pre-filled with silence, so a frame we
                    // cannot fill is a gap rather than the previous one again.
                    //
                    // One lock try for the whole callback, not one per sample.
                    // A miss is a sink being rebuilt underneath us; the
                    // samples are counted as lost so the canceller's drift
                    // has a number beside it.
                    let mut writing = tapping.as_ref().and_then(Tap::begin);
                    if let Some(held) = tapping.as_ref().filter(|_taken| writing.is_none())
                    {
                        let frames = wanted.len() / channels;
                        held.missed_by(u64::try_from(frames).unwrap_or(u64::MAX));
                    }
                    // Asked to stop mid-sentence. Everything already handed to
                    // the device is thrown away here, on the real-time thread,
                    // because that is the only side of the ring that can.
                    if quiet.load(Ordering::Relaxed) {
                        while from_us.pop().is_ok() {}
                        quiet.store(false, Ordering::Relaxed);
                        // The device still plays this buffer -- as the silence
                        // it arrived as. The reference has to say so, or it
                        // drifts from the microphone by the length of the hush.
                        if let Some(writing) = writing.as_mut() {
                            for _frame in wanted.chunks(channels) {
                                writing.played(0.0_f32);
                            }
                        }
                        return;
                    }
                    for frame in wanted.chunks_mut(channels) {
                        let leaving = match from_us.pop() {
                            Ok(sample) => {
                                // Mono out to however many channels the device
                                // has: the same sample everywhere, which is
                                // what a voice should be.
                                for slot in frame.iter_mut() {
                                    *slot = sample;
                                }
                                counting.fetch_add(1, Ordering::Relaxed);
                                sample
                            }
                            Err(_empty) => {
                                hungry.fetch_add(1, Ordering::Relaxed);
                                0.0_f32
                            }
                        };
                        if let Some(writing) = writing.as_mut() {
                            writing.played(leaving);
                        }
                    }
                },
                note_faults(told, broke, why_it_broke),
                None,
            )
            .map_err(|why| PlaybackFault::WillNotOpen {
                device: name.clone(),
                why: why.to_string(),
            })?;

        stream.play().map_err(|why| PlaybackFault::WillNotOpen {
            device: name.clone(),
            why: why.to_string(),
        })?;

        tracing::info!(
            device = %name,
            rate = rate.into_inner(),
            channels,
            gain = gain.into_inner(),
            "playing"
        );
        Ok(Self {
            device: name,
            rate,
            to_device,
            gain,
            hushing,
            played,
            starved,
            failed,
            fault,
            _stream: stream,
        })
    }

    /// The device's name, for a report.
    #[must_use]
    pub fn device(&self) -> &str {
        &self.device
    }

    /// The rate this device wants.
    #[must_use]
    pub const fn rate(&self) -> SampleRate {
        self.rate
    }

    /// How loud, as a multiplier.
    #[must_use]
    pub const fn gain(&self) -> Gain {
        self.gain
    }

    /// Change the gain. Takes effect on the next audio handed over.
    pub const fn set_gain(&mut self, gain: Gain) {
        self.gain = gain;
    }

    /// Whether the device has gone away.
    ///
    /// The check 0.7's output never had. A query with no side effects.
    #[must_use]
    pub fn stopped(&self) -> Option<PlaybackFault> {
        if !self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let why = self
            .fault
            .lock()
            .ok()
            .and_then(|held| held.clone())
            .unwrap_or_else(|| "the device stopped without saying why".to_owned());
        Some(PlaybackFault::Stopped {
            device: self.device.clone(),
            why,
        })
    }

    /// Whether there is still audio waiting to be played.
    ///
    /// What "am I still speaking?" means, and the reason the working state can
    /// be reported honestly rather than guessed at from a timer.
    #[must_use]
    pub fn is_speaking(&self) -> bool {
        !self.to_device.is_abandoned()
            && self.to_device.slots() < self.to_device.buffer().capacity()
    }

    /// Hand over some audio to play, feeding it as the device takes it.
    ///
    /// Resampled to the device's rate here, and the gain applied here, so the
    /// real-time callback does neither.
    ///
    /// # This waits, and it has to
    ///
    /// The ring holds four seconds. A spoken sentence is often longer — the
    /// first one this app ever said through its own graph was seven — so
    /// pushing the whole thing at once loses the end of it. The first version
    /// of this did exactly that, and reported "49302 samples of speech were
    /// lost", which is at least the right complaint about the wrong design.
    ///
    /// So it feeds what fits and waits for room, which is what playing audio
    /// *is*. The stage calling it has nothing else to do meanwhile: it is one
    /// sentence at a time by design.
    ///
    /// # Errors
    ///
    /// [`PlaybackFault::Resample`] when the conversion fails, or
    /// [`PlaybackFault::Overflowed`] when the device stopped taking audio
    /// altogether — a stall rather than a backlog, and the one case where
    /// waiting longer would mean waiting for ever.
    pub fn play(&mut self, audio: &Pcm) -> Result<(), PlaybackFault> {
        let _finished = self.play_while(audio, || true)?;
        Ok(())
    }

    /// Play, and stop early if the caller says to.
    ///
    /// # Why stopping needs both halves
    ///
    /// Stopping the *supply* is not stopping the sound. The device is already
    /// holding whatever was handed to it, and on a machine with a generous
    /// buffer that is most of a second of somebody's voice still to come out.
    /// So this stops feeding **and** empties what the device has — the second
    /// part on the real-time thread, because that is the only side of the ring
    /// that can pop.
    ///
    /// `keep_going` is checked between feeds — every sixteen milliseconds while
    /// the ring is full — rather than per sample: a predicate on the audio
    /// thread would be a lock or an allocation in the one place neither is
    /// allowed.
    ///
    /// # Errors
    ///
    /// [`PlaybackFault::Overflowed`] when the device stops taking samples
    /// altogether, which is a device that has gone rather than a slow one.
    pub fn play_while<K: Fn() -> bool>(
        &mut self,
        audio: &Pcm,
        keep_going: K,
    ) -> Result<Played, PlaybackFault> {
        if audio.is_empty() {
            return Ok(Played::Whole);
        }
        // A stop belongs to the sentence it stopped. Left set, it would eat the
        // first few milliseconds of the next one -- the callback clears it on
        // its next run, and the next run is whenever the device asks.
        self.hushing.store(false, Ordering::Relaxed);
        let at_rate = resample::to(audio, self.rate)?;
        let loudness = self.gain.into_inner();

        // Generous: three times as long as the audio, plus two seconds. A
        // device that has not taken a sample in that long is not slow, it is
        // gone -- and the caller needs told rather than blocked for ever.
        let deadline = at_rate
            .duration()
            .saturating_mul(3)
            .saturating_add(Duration::from_secs(2));
        let started = Instant::now();

        let mut waiting = at_rate.samples();
        while !waiting.is_empty() {
            if !keep_going() {
                let left = waiting.len();
                self.hush();
                return Ok(Played::Cut { left });
            }

            let mut fed = 0_usize;
            for sample in waiting {
                // Clamped after the gain: a gain above one on a loud voice
                // would otherwise wrap on conversion and be heard as a click.
                let shaped = (sample * loudness).clamp(-1.0_f32, 1.0_f32);
                if self.to_device.push(shaped).is_err() {
                    break;
                }
                fed = fed.saturating_add(1);
            }
            waiting = waiting.get(fed..).unwrap_or(&[]);

            if waiting.is_empty() {
                break;
            }
            if started.elapsed() > deadline {
                return Err(PlaybackFault::Overflowed {
                    device: self.device.clone(),
                    lost: waiting.len(),
                });
            }
            // The ring is full, which means the device is playing. Wait for it
            // to take some rather than spinning on a full buffer.
            std::thread::sleep(BETWEEN_FEEDS);
        }
        Ok(Played::Whole)
    }

    /// Throw away whatever the device has not played yet.
    ///
    /// The flag is read by the callback, which is the only thing that can pop
    /// from the ring. It clears it once the ring is empty, so this is a
    /// one-shot rather than a mode.
    pub fn hush(&self) {
        self.hushing.store(true, Ordering::Relaxed);
    }

    /// How many samples have been played, in total.
    #[must_use]
    pub fn played(&self) -> u64 {
        self.played.load(Ordering::Relaxed)
    }

    /// How many frames the device asked for and found nothing to play.
    ///
    /// Some of this is normal — it is what the device does between sentences.
    /// A count that climbs *during* a sentence is a synthesis stage that cannot
    /// keep up, and it sounds like a stutter.
    #[must_use]
    pub fn starved(&self) -> u64 {
        self.starved.load(Ordering::Relaxed)
    }
}

/// What the device says it wants: its rate, and how many channels.
///
/// Split out of [`Sink::open_with`] because "ask the device what it can do"
/// is its own step with its own two failures, and because the body it came
/// from had grown past the point where it read as one thing.
fn wanted_format(
    device: &Present,
    name: &str,
) -> Result<(SampleRate, cpal::ChannelCount), PlaybackFault> {
    let format =
        device
            .handle()
            .default_output_config()
            .map_err(|why| PlaybackFault::NoFormat {
                device: name.to_owned(),
                why: why.to_string(),
            })?;
    let rate = SampleRate::try_new(format.sample_rate()).map_err(|_ignored| {
        PlaybackFault::ImpossibleRate {
            device: name.to_owned(),
            rate: format.sample_rate(),
        }
    })?;
    Ok((rate, format.channels()))
}

/// The stream's error callback: record a fatal fault, ignore a glitch.
///
/// A function returning the closure rather than the closure inline, so that
/// what it captures is written down once and [`Sink::open_with`] stays
/// readable as a sequence of steps.
fn note_faults(
    device: String,
    failed: Arc<AtomicBool>,
    fault: Arc<std::sync::Mutex<Option<String>>>,
) -> impl FnMut(cpal::Error) + Send + 'static {
    move |why: cpal::Error| {
        // A glitch is not a dead device. See `crate::capture::is_fatal` for
        // why the two must not be treated alike.
        if !crate::capture::is_fatal(why.kind()) {
            return;
        }
        if let Ok(mut held) = fault.lock() {
            *held = Some(format!("{device}: {why}"));
        }
        failed.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fault_names_the_device() {
        let faults = [
            PlaybackFault::NoFormat {
                device: "CABLE Input".to_owned(),
                why: "unsupported".to_owned(),
            },
            PlaybackFault::WillNotOpen {
                device: "CABLE Input".to_owned(),
                why: "in use".to_owned(),
            },
            PlaybackFault::Stopped {
                device: "CABLE Input".to_owned(),
                why: "unplugged".to_owned(),
            },
            PlaybackFault::Overflowed {
                device: "CABLE Input".to_owned(),
                lost: 4096,
            },
        ];
        for fault in faults {
            assert!(fault.to_string().contains("CABLE Input"), "{fault}");
        }
    }

    /// Losing the end of a sentence sounds like a recognition failure. The
    /// message has to say it was the output, and how much.
    #[test]
    fn an_overflow_says_how_much_speech_was_lost() {
        let fault = PlaybackFault::Overflowed {
            device: "Speakers".to_owned(),
            lost: 4096,
        };
        let said = fault.to_string();
        assert!(said.contains("4096"), "{said}");
        assert!(said.contains("lost"), "{said}");
    }

    /// Opens the real default output if there is one. A headless runner has
    /// none, and that is a skip.
    #[test]
    fn a_real_output_accepts_audio_or_is_absent() {
        use crate::devices::{Chosen, Devices, Direction};

        let Ok(devices) = Devices::list(Direction::Output) else {
            return;
        };
        let Ok(device) = devices.resolve(&Chosen::System) else {
            return;
        };
        // Silent on purpose: this runs on somebody's machine.
        let quiet = Gain::try_new(0.0).expect("muted is a legal gain");
        let Ok(mut sink) = Sink::open(device, quiet) else {
            return;
        };

        assert!(sink.stopped().is_none(), "it just opened");
        let tenth = usize::try_from(sink.rate().into_inner()).unwrap_or(48_000) / 10;
        let silence = Pcm::new(vec![0.0; tenth], sink.rate());
        sink.play(&silence)
            .expect("a tenth of a second fits in four seconds");

        std::thread::sleep(Duration::from_millis(200));
        assert!(sink.played() > 0, "the device never asked for anything");
    }
}
