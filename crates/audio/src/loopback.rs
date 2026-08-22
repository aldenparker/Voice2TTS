//! Proving a virtual cable actually carries audio, without opening a chat app.
//!
//! # The failure this exists to name
//!
//! A virtual cable is a loop: what is played into its playback endpoint comes
//! back out of its recording endpoint. So it can be tested — play a tone into
//! one, listen on the other, and know for certain whether the path somebody's
//! chat program will use is working.
//!
//! That turns "they can't hear me" from a mystery into a named failure. It also
//! catches the case that is otherwise invisible: the right cable but the wrong
//! *channel*, where audio flows perfectly into an endpoint nobody is listening
//! to. Nothing about that looks wrong from inside the app.
//!
//! # Why a tone and not loudness
//!
//! Because the recording endpoint might be a real microphone that somebody
//! chose by mistake, and a room is never silent. Loudness would call a
//! keyboard, a fan or a passing car a working cable.
//!
//! So this measures one frequency: `TONE`, which is 997 Hz — deliberately not a
//! round number and not a harmonic of 50 or 60 Hz mains hum, so nothing in an
//! ordinary room lands on it.

use std::f32::consts::TAU;
use std::time::{Duration, Instant};

use voice2tts_core::pcm::{Pcm, SampleRate};
use voice2tts_core::units::Gain;

use crate::capture::Capture;
use crate::devices::Present;
use crate::playback::Sink;

/// The frequency played and listened for.
///
/// 997 Hz: prime, so it is not a harmonic of mains hum at 50 or 60 Hz, and well
/// inside the band every device passes. A round number like 1000 Hz sits close
/// enough to harmonics of common sample rates to alias on cheap hardware.
const TONE: f32 = 997.0;

/// How long the tone is.
const LENGTH: Duration = Duration::from_millis(600);

/// How long to keep listening past the end of the tone.
///
/// A cable adds a buffer's worth of delay at each end, and a slow machine adds
/// more. Half a second is generous and costs nothing when it works.
///
/// It is measured from the moment the tone is *handed over*, not from when it
/// finishes: `Sink::play` returns as soon as the samples fit in the device
/// ring, which for a four-second ring is immediately. Listening for half a
/// second from there would capture a fraction of a tone that had barely
/// started -- and, worse, the sink would be dropped mid-tone.
const PATIENCE: Duration = Duration::from_millis(500);

/// How much stronger the tone must be than everything else to count.
///
/// Four to one. Set from what a real cable does — a working one comes back at
/// twenty or thirty to one, and a room with a fan in it manages barely more
/// than one. Anything in between is a cable carrying audio badly, and saying so
/// is more use than a yes or a no.
const CLEARLY: f32 = 4.0;

/// What the test found.
///
/// Three outcomes rather than a bool, because the middle one is real and the
/// advice for it is different: a cable that carries the tone quietly is usually
/// a volume set low somewhere, and telling somebody "it does not work" would
/// send them to reinstall a driver that is fine.
#[derive(Debug, Clone, PartialEq)]
pub enum Proof {
    /// The tone came back clearly. This path works.
    Carried {
        /// How much stronger the tone was than everything else.
        margin: f32,
    },
    /// Something came back, but not clearly enough to trust.
    Faint {
        /// How much stronger the tone was than everything else.
        margin: f32,
    },
    /// Nothing came back. This is not a loop, or not this pair of endpoints.
    Silent,
    /// The test could not be run.
    Untested {
        /// What went wrong.
        why: String,
    },
}

impl Proof {
    /// A sentence for the window.
    #[must_use]
    pub fn describe(&self) -> String {
        match *self {
            Self::Carried { margin } => format!(
                "The tone came back {margin:.0} times louder than anything else. \
                 This path works — point your chat program at the recording half."
            ),
            Self::Faint { margin } => format!(
                "The tone came back, but only {margin:.1} times louder than the noise. \
                 The cable is carrying audio quietly: check the volume on both halves \
                 of it in the system mixer."
            ),
            Self::Silent => "Nothing came back. Either these two endpoints are not \
                             two halves of the same cable, or the cable is not \
                             carrying audio at all."
                .to_owned(),
            Self::Untested { ref why } => format!("The test could not be run: {why}"),
        }
    }
}

/// Play a tone into one device and listen for it on another.
///
/// Both devices are opened, so this genuinely proves the path rather than
/// asking the system about it. It takes about a second.
///
/// Never returns an error: a test that could not be run is
/// [`Proof::Untested`], because "we could not tell" is a different answer from
/// "it does not work" and the two send somebody to different places.
#[must_use]
pub fn prove(speak_into: &Present, listen_on: &Present) -> Proof {
    // The recorder opens first. A cable that is opened for playback and not yet
    // for recording drops what is played into it, which would make a working
    // cable look silent -- and that is the answer this whole module exists to
    // get right.
    let mut ears = match Capture::open(listen_on) {
        Ok(ears) => ears,
        Err(why) => {
            return Proof::Untested {
                why: format!("{} would not open for recording: {why}", listen_on.name()),
            };
        }
    };
    let mut mouth = match Sink::open(speak_into, Gain::default()) {
        Ok(mouth) => mouth,
        Err(why) => {
            return Proof::Untested {
                why: format!("{} would not open for playback: {why}", speak_into.name()),
            };
        }
    };

    // Whatever was already in the recorder's ring is from before the tone.
    let _before = ears.take();

    if let Err(why) = mouth.play(&tone(mouth.rate())) {
        return Proof::Untested {
            why: format!("the tone could not be played: {why}"),
        };
    }

    let mut heard: Vec<f32> = Vec::new();
    let rate = ears.rate();
    let listen_for = LENGTH.saturating_add(PATIENCE);
    let until = Instant::now();
    while until.elapsed() < listen_for {
        heard.extend_from_slice(ears.take().samples());
        std::thread::sleep(Duration::from_millis(20));
    }
    if heard.is_empty() {
        return Proof::Silent;
    }

    let margin = strength(&heard, rate);
    if margin >= CLEARLY {
        Proof::Carried { margin }
    } else if margin > 1.5 {
        Proof::Faint { margin }
    } else {
        Proof::Silent
    }
}

/// Play a tone into one named device and listen for it on another.
///
/// The names rather than the handles, because this is what a worker thread can
/// be given: a `cpal` device handle belongs to the thread that enumerated it,
/// and a test that freezes the window for a second while it runs is a test
/// nobody presses twice.
///
/// # Errors
///
/// Never. A device that is not there is [`Proof::Untested`] naming it, which
/// is a different answer from "the cable does not work" and sends somebody
/// somewhere different.
#[must_use]
pub fn prove_named(speak_into: &str, listen_on: &str) -> Proof {
    let outputs = match crate::devices::Devices::list(crate::devices::Direction::Output) {
        Ok(found) => found,
        Err(why) => {
            return Proof::Untested {
                why: why.to_string(),
            };
        }
    };
    let inputs = match crate::devices::Devices::list(crate::devices::Direction::Input) {
        Ok(found) => found,
        Err(why) => {
            return Proof::Untested {
                why: why.to_string(),
            };
        }
    };
    let Some(mouth) = outputs
        .present()
        .iter()
        .find(|one| one.name() == speak_into)
    else {
        return Proof::Untested {
            why: format!("{speak_into} is not here any more"),
        };
    };
    let Some(ears) = inputs.present().iter().find(|one| one.name() == listen_on) else {
        return Proof::Untested {
            why: format!("{listen_on} is not here any more"),
        };
    };
    prove(mouth, ears)
}

/// The tone itself, at whatever rate the device wants.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "a sample rate is at most 192000 and a sample index at most a few \
              hundred thousand; both are exact in f32, and generating a \
              waveform IS integer-to-float arithmetic"
)]
fn tone(rate: SampleRate) -> Pcm {
    let hz = f64::from(rate.into_inner());
    let count = (hz * LENGTH.as_secs_f64()) as usize;
    let step = TONE / rate.into_inner() as f32;
    let samples: Vec<f32> = (0..count)
        .map(|at| {
            // Half amplitude: loud enough to measure, quiet enough that a
            // mis-chosen device is not somebody's speakers at full volume.
            0.5 * (TAU * step * at as f32).sin()
        })
        .collect();
    Pcm::new(samples, rate)
}

/// How much stronger the tone is than everything else in the recording.
///
/// A single-bin Goertzel: the cheapest honest answer to "is this exact
/// frequency present", and the reason this is not a loudness meter. Compared
/// against the total energy, so the answer is a ratio rather than a level and
/// does not depend on how loud anybody's mixer is.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "see `tone`: these are a sample rate and a sample count, both \
              exact in f32 at every size a recording of a one-second tone has"
)]
fn strength(samples: &[f32], rate: SampleRate) -> f32 {
    let count = samples.len();
    if count == 0 {
        return 0.0;
    }
    let omega = TAU * TONE / rate.into_inner() as f32;
    let coefficient = 2.0 * omega.cos();

    let mut previous = 0.0_f32;
    let mut before_that = 0.0_f32;
    let mut total = 0.0_f32;
    for sample in samples {
        let now = sample + coefficient * previous - before_that;
        before_that = previous;
        previous = now;
        total += sample * sample;
    }
    let at_tone = previous.mul_add(
        previous,
        before_that.mul_add(before_that, -(coefficient * previous * before_that)),
    );

    // Energy per sample either way, so a longer recording does not look
    // stronger than a short one.
    let everything = total / count as f32;
    if everything <= f32::EPSILON {
        return 0.0;
    }
    (at_tone / count as f32) / everything
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(rate: u32) -> SampleRate {
        SampleRate::try_new(rate).expect("a legal rate")
    }

    /// A pure note of some other frequency, for comparing against.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "see `tone`; this is the same arithmetic in a test"
    )]
    fn note(hz: f32, count: usize, rate: SampleRate) -> Vec<f32> {
        let step = hz / rate.into_inner() as f32;
        (0..count)
            .map(|at| 0.5 * (TAU * step * at as f32).sin())
            .collect()
    }

    /// The whole point: the measurement answers "is this frequency here",
    /// not "is this loud". A test that used loudness would call a fan a
    /// working cable.
    #[test]
    fn the_tone_reads_far_stronger_than_noise_does() {
        let rate = at(48_000);
        let pure = tone(rate);
        let clean = strength(pure.samples(), rate);

        // Something that is not the tone: a much lower note, at the same
        // loudness. A loudness meter cannot tell these apart at all.
        let other = note(120.0, pure.samples().len(), rate);
        let wrong = strength(&other, rate);

        assert!(clean > CLEARLY, "a pure tone should be obvious: {clean}");
        assert!(
            wrong < 1.0,
            "a different note should not read as the tone: {wrong}"
        );
    }

    /// Silence is silence, and must not divide by zero on the way to saying so.
    #[test]
    fn silence_measures_as_nothing() {
        let rate = at(16_000);
        assert!(strength(&[0.0; 1600], rate) < f32::EPSILON);
        assert!(strength(&[], rate) < f32::EPSILON);
    }

    /// Each outcome has to send somebody somewhere different, or there was no
    /// point having three.
    #[test]
    fn the_three_outcomes_say_different_things() {
        let carried = Proof::Carried { margin: 30.0 }.describe();
        let faint = Proof::Faint { margin: 2.0 }.describe();
        let silent = Proof::Silent.describe();
        assert!(carried.contains("works"), "{carried}");
        assert!(faint.contains("volume"), "{faint}");
        assert!(silent.contains("not"), "{silent}");
        assert_ne!(carried, faint);
        assert_ne!(faint, silent);
    }
}
